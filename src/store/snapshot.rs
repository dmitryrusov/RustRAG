//! Date-filtered snapshots of a workspace for graph/vector retrieval.

use std::collections::{HashMap, HashSet};

use crate::edition::Date;
use crate::error::{Error, Result};
use crate::pipeline::relation_vector_id;
use crate::retrieval::graph::{pair_key, Chunk, Entity, MemoryGraph, Relation, VectorIndex};
use crate::retrieval::{
    resolve_kg_search_queries, retrieve, select_kg, select_related_chunks, vector_quota, ChunkPick,
    KgSelection, RetrievalMode, RetrievalOptions, RetrievalQuery, RetrievalResult,
};
use crate::store::qdrant::QdrantStore;
use crate::store::records::{StoredChunk, StoredEntity, StoredRelation, VectorKind, VectorRecord};
use crate::store::workspace::Workspace;

/// Extra candidates requested per ANN hit before the local date filter.
///
/// Qdrant filters by the window envelope, and points written before the
/// payload had a window are not filtered at all, so some candidates can still
/// be invisible on the date; asking for a few times the limit keeps the
/// visible candidate set at roughly the requested size.
const ANN_OVERFETCH: usize = 4;

/// Hard bound on the points decoded for one ANN query, whatever the limit.
const ANN_MAX_FETCH: usize = 4096;

/// Extra related-chunk vectors fetched beyond the VECTOR quota.
///
/// Qdrant scores in `f32` on normalised vectors, the local pick in `f64`; the
/// margin keeps a near-tie at the quota boundary inside the fetched set.
const ANN_RELATED_SLACK: usize = 16;

/// Bound on the related chunk ids one branch sends to Qdrant.
///
/// The ids are taken in group rank order, so the bound only drops chunks of
/// the lowest-ranked groups of an extreme hub neighbourhood.
const ANN_RELATED_MAX_IDS: usize = 65_536;

/// Bound on one merged entity or relation description.
///
/// A hub is merged from every occurrence in the corpus. Its description would
/// grow past the entity token budget, and the context fit drops a record that
/// alone exceeds the budget together with everything after it, so one hub could
/// empty the whole entity list. The bound is a few thousand tokens.
const MAX_DESCRIPTION_BYTES: usize = 8192;

/// In-memory view of the records visible on one date.
pub struct Snapshot {
    /// Merged graph.
    pub graph: MemoryGraph,
    /// Entity vectors (only visible entities).
    pub entities: VectorIndex<Entity>,
    /// Relation vectors (only visible relations).
    pub relations: VectorIndex<Relation>,
    /// Chunk vectors (only visible chunks).
    pub chunks: VectorIndex<Chunk>,
}

impl Workspace {
    /// Build a snapshot of records in force on `as_of`.
    ///
    /// Entities are merged by name, relations by sorted endpoint pair. Only
    /// records whose inherited window contains the date participate, so an old
    /// edition cannot leak into a current answer through either branch.
    pub fn snapshot(&self, as_of: Date, threshold: f32) -> Snapshot {
        self.snapshot_with_vectors(as_of, threshold, &self.vectors)
    }

    /// Build a snapshot from an approximate candidate set for one query.
    ///
    /// This is the query-only counterpart of [`Workspace::snapshot`] for a
    /// workspace opened with [`ann_limit`](Workspace::ann_limit). It runs in
    /// three steps, each bounded by the candidate limit instead of the corpus:
    ///
    /// 1. Qdrant returns the top chunk, entity and relation candidates for
    ///    every query vector (`low`, `high`, `query`) among the points whose
    ///    payload window contains the date; the exact date filter is applied
    ///    locally to the records.
    /// 2. The vectors of the candidates are read by id and the graph rows are
    ///    fetched **by key**: the candidate entities; the incident edges of
    ///    the `top_k` entities the local branch selects among them, ranked by
    ///    edge degree and weight as that branch ranks them; candidate
    ///    relations by endpoint pair; and the entities at their ends, which
    ///    the global branch selects.
    /// 3. The entity/relation selection of [`retrieve`] is run on that slice
    ///    to learn which entities and relations reach the answer. For them,
    ///    the KG-related chunks are attached: with [`ChunkPick::Vector`] the
    ///    exact top chunks of the related union by similarity to the query
    ///    are fetched from Qdrant (enough to cover the VECTOR quota), and the
    ///    payload of every chunk the pick then selects is added from the
    ///    workspace records. The chunk index is marked
    ///    [partial](VectorIndex::mark_partial), so the pick ranks the fetched
    ///    vectors instead of falling back to weighted polling.
    ///
    /// Given the same candidates, the KG-related chunk selection equals the
    /// exact path's. The result is still approximate where the candidate set
    /// is: a vector or an edge that Qdrant and the one-hop fetch did not return
    /// cannot be selected. Node degrees are the stored graph's, not the
    /// slice's. The edges of one entity are bounded, so a hub's lowest-ranked
    /// edges (and their chunks) are not candidates.
    ///
    /// # Errors
    ///
    /// The workspace has no Qdrant store, `limit` is zero, or a store request
    /// fails.
    pub fn ann_snapshot(
        &self,
        as_of: Date,
        threshold: f32,
        options: &RetrievalOptions,
        query: &RetrievalQuery,
        limit: usize,
    ) -> Result<Snapshot> {
        let Some(store) = &self.qdrant else {
            return Err(Error::Message(
                "approximate retrieval needs a Qdrant vector store".into(),
            ));
        };
        if limit == 0 {
            return Err(Error::Message(
                "the ANN candidate limit must be at least 1".into(),
            ));
        }
        let mut unique: Vec<Vec<f32>> = Vec::new();
        for vector in [
            query.low_vector.as_deref(),
            query.high_vector.as_deref(),
            query.query_vector.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            if vector.is_empty() {
                continue;
            }
            if !unique.iter().any(|existing| existing.as_slice() == vector) {
                unique.push(vector.to_vec());
            }
        }
        if unique.is_empty() {
            return Ok(build_snapshot(as_of, threshold, &[], &[], &[], &[]));
        }

        // Qdrant filters by the window in the payload; the records are still
        // filtered here, because an entity or relation window is the envelope
        // of its occurrences and older points have no window. The search
        // transfers ids only: a several-times over-fetch costs a few hundred
        // kilobytes instead of tens of megabytes of float vectors.
        let fetch = limit.saturating_mul(ANN_OVERFETCH).min(ANN_MAX_FETCH);
        let candidates = store.search_ids(&unique, fetch, as_of.bound())?;

        // Candidates arrive best score first, so the limit keeps the closest
        // points of each kind. The requested limit bounds every branch, so a
        // hub entity cannot pull an unbounded neighbour set into the snapshot.
        let mut entity_names: Vec<(u64, String)> = Vec::new();
        let mut relation_ids: Vec<(u64, String)> = Vec::new();
        let mut chunk_ids: Vec<(u64, String)> = Vec::new();
        for candidate in candidates {
            let (kept, visible) = match candidate.kind {
                VectorKind::Chunk => (&mut chunk_ids, self.chunk_is_visible(&candidate.id, as_of)),
                VectorKind::Entity => (&mut entity_names, true),
                VectorKind::Relation => (&mut relation_ids, true),
            };
            if visible && kept.len() < limit {
                kept.push((candidate.ord, candidate.id));
            }
        }
        // The kept set is then laid out in insertion order, like the exact
        // snapshot, so equal similarities and graph ties resolve the same way.
        let by_ord = |mut kept: Vec<(u64, String)>| -> Vec<String> {
            kept.sort();
            kept.into_iter().map(|(_, id)| id).collect()
        };
        let chunk_ids = by_ord(chunk_ids);
        let entity_names = by_ord(entity_names);
        let relation_ids = by_ord(relation_ids);

        let keys: Vec<(VectorKind, String)> = chunk_ids
            .iter()
            .map(|id| (VectorKind::Chunk, id.clone()))
            .chain(
                entity_names
                    .iter()
                    .map(|name| (VectorKind::Entity, name.clone())),
            )
            .chain(
                relation_ids
                    .iter()
                    .map(|id| (VectorKind::Relation, id.clone())),
            )
            .collect();
        let records = store.load_visible(&keys)?;

        let (entities, relations, degrees) = match self.graph.as_ref() {
            Some(graph) => {
                let mut entities = if entity_names.is_empty() {
                    Vec::new()
                } else {
                    graph.load_names(&entity_names, as_of.bound())?
                };
                // Only the entities the local branch will select contribute
                // incident edges, and they get the edges it ranks highest.
                let local =
                    local_entity_names(&records, &entities, as_of, threshold, options, query);
                let (mut relations, degrees) = graph.load_ranked_incident(&local, as_of.bound())?;
                // A relation candidate whose pair is not among those edges is
                // read by pair, so it reaches the global branch complete.
                let loaded: HashSet<(String, String)> = relations
                    .iter()
                    .map(|relation| pair_key(&relation.src, &relation.tgt))
                    .collect();
                let candidate_pairs: Vec<(String, String)> = relation_ids
                    .iter()
                    .flat_map(|id| relation_id_pairs(id))
                    .collect();
                let pairs: Vec<(String, String)> = candidate_pairs
                    .iter()
                    .filter(|(left, right)| !loaded.contains(&pair_key(left, right)))
                    .cloned()
                    .collect();
                if !pairs.is_empty() {
                    relations.extend(graph.load_pairs(&pairs, as_of.bound())?);
                }
                // Entities are selected as candidates (the local branch) or as
                // the ends of relation candidates (the global branch); the far
                // ends of incident edges are never read as entities.
                let mut seen: HashSet<&str> = entity_names.iter().map(String::as_str).collect();
                let mut endpoints: Vec<String> = Vec::new();
                for (left, right) in &candidate_pairs {
                    for name in [left, right] {
                        if seen.insert(name.as_str()) {
                            endpoints.push(name.clone());
                        }
                    }
                }
                endpoints.sort();
                if !endpoints.is_empty() {
                    entities.extend(graph.load_names(&endpoints, as_of.bound())?);
                }
                // The slice holds only some edges of a node; the degrees of the
                // local entities and their neighbours, which the ranking uses,
                // come from the database.
                (entities, relations, degrees)
            }
            // A graph kept inside the record store was loaded with the
            // workspace; the candidate slice is the whole (small) graph.
            None => (self.entities.clone(), self.relations.clone(), Vec::new()),
        };

        let mut chunks: Vec<StoredChunk> = Vec::with_capacity(chunk_ids.len());
        for id in &chunk_ids {
            if let Some(chunk) = self.visible_chunk(id, as_of) {
                chunks.push(chunk.clone());
            }
        }

        let mut snapshot =
            build_snapshot(as_of, threshold, &records, &chunks, &entities, &relations);
        for (name, degree) in degrees {
            snapshot.graph.set_degree(&name, degree);
        }
        snapshot.chunks.mark_partial();
        if options.mode != RetrievalMode::Naive {
            self.attach_related_chunks(store, &mut snapshot, as_of, options, query)?;
        }
        Ok(snapshot)
    }

    /// Add the KG-related chunks the selection of `options`/`query` needs.
    ///
    /// The entity and relation selection does not depend on chunk vectors,
    /// so it is computed first. For VECTOR, the related union of each branch
    /// is searched in Qdrant for its exact top chunks: the entity quota for
    /// entities, the relation quota plus the entity quota for relations
    /// (relation groups exclude the entity picks). The top-`k` of a union is
    /// contained in the fetched vectors plus the vectors already present, so
    /// the pick over the partial index equals the pick over every vector.
    /// Then the chunk selection is run once more to learn the selected ids,
    /// and the payloads of those not yet in the index (WEIGHT picks, or a
    /// VECTOR fallback) are added without a vector.
    fn attach_related_chunks(
        &self,
        store: &QdrantStore,
        snapshot: &mut Snapshot,
        as_of: Date,
        options: &RetrievalOptions,
        query: &RetrievalQuery,
    ) -> Result<()> {
        let kg = select_kg(
            &snapshot.graph,
            &snapshot.entities,
            &snapshot.relations,
            options,
            query,
        );
        if kg.entities.is_empty() && kg.relations.is_empty() {
            return Ok(());
        }
        let query_vector = query
            .query_vector
            .as_deref()
            .filter(|vector| !vector.is_empty());
        if let (ChunkPick::Vector, Some(vector)) = (options.pick, query_vector) {
            let entity_quota = vector_quota(
                options.related_chunk_number,
                kg.entities
                    .iter()
                    .filter(|hit| !hit.entity.source_ids.is_empty())
                    .count(),
            );
            let relation_quota = vector_quota(
                options.related_chunk_number,
                kg.relations
                    .iter()
                    .filter(|hit| !hit.relation.source_ids.is_empty())
                    .count(),
            );
            if entity_quota > 0 {
                let ids = self.related_ids(
                    kg.entities.iter().map(|hit| &hit.entity.source_ids),
                    as_of,
                    &snapshot.chunks,
                );
                self.fetch_related(
                    store,
                    &mut snapshot.chunks,
                    vector,
                    &ids,
                    entity_quota + ANN_RELATED_SLACK,
                )?;
            }
            if relation_quota > 0 {
                let ids = self.related_ids(
                    kg.relations.iter().map(|hit| &hit.relation.source_ids),
                    as_of,
                    &snapshot.chunks,
                );
                self.fetch_related(
                    store,
                    &mut snapshot.chunks,
                    vector,
                    &ids,
                    relation_quota + entity_quota + ANN_RELATED_SLACK,
                )?;
            }
        }
        self.attach_selected_payloads(snapshot, as_of, options, query, &kg);
        Ok(())
    }

    /// Visible related chunk ids of `groups` that are not in `index` yet, in
    /// group order, bounded by [`ANN_RELATED_MAX_IDS`].
    fn related_ids<'a>(
        &self,
        groups: impl Iterator<Item = &'a Vec<String>>,
        as_of: Date,
        index: &VectorIndex<Chunk>,
    ) -> Vec<String> {
        let mut seen: HashSet<&str> = HashSet::new();
        let mut out = Vec::new();
        for group in groups {
            for id in group {
                if out.len() >= ANN_RELATED_MAX_IDS {
                    return out;
                }
                if seen.insert(id.as_str())
                    && !index.contains(id)
                    && self.chunk_is_visible(id, as_of)
                {
                    out.push(id.clone());
                }
            }
        }
        out
    }

    /// Fetch the exact top `limit` chunk vectors among `ids` and index them.
    fn fetch_related(
        &self,
        store: &QdrantStore,
        index: &mut VectorIndex<Chunk>,
        vector: &[f32],
        ids: &[String],
        limit: usize,
    ) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        for record in store.search_within(vector, VectorKind::Chunk, ids, limit)? {
            if index.contains(&record.id) {
                continue;
            }
            if let Some(&position) = self.chunk_positions.get(&record.id) {
                let chunk = self.chunks[position].to_chunk();
                index.insert(record.id, record.vector, chunk);
            }
        }
        Ok(())
    }

    /// Add, without a vector, the payload of every selected related chunk
    /// that the index does not hold yet.
    ///
    /// An entry without a vector is invisible to the similarity pick of a
    /// partial index and to vector search, so the selection is unchanged;
    /// only `resolve_chunks` can now find the text.
    fn attach_selected_payloads(
        &self,
        snapshot: &mut Snapshot,
        as_of: Date,
        options: &RetrievalOptions,
        query: &RetrievalQuery,
        kg: &KgSelection,
    ) {
        let (entity_selection, relation_selection) =
            select_related_chunks(&snapshot.chunks, options, query, kg);
        for id in entity_selection.ids.iter().chain(&relation_selection.ids) {
            if snapshot.chunks.contains(id) {
                continue;
            }
            if let Some(chunk) = self.visible_chunk(id, as_of) {
                snapshot
                    .chunks
                    .insert(id.clone(), Vec::new(), chunk.to_chunk());
            }
        }
    }

    /// The chunk record behind `id` when it is in force on `as_of`.
    fn visible_chunk(&self, id: &str, as_of: Date) -> Option<&StoredChunk> {
        self.chunk_positions
            .get(id)
            .map(|&position| &self.chunks[position])
            .filter(|chunk| chunk.window.is_valid_on(as_of))
    }

    /// Whether the chunk behind a candidate id is in force on `as_of`.
    fn chunk_is_visible(&self, id: &str, as_of: Date) -> bool {
        self.visible_chunk(id, as_of).is_some()
    }

    fn snapshot_with_vectors(
        &self,
        as_of: Date,
        threshold: f32,
        records: &[VectorRecord],
    ) -> Snapshot {
        build_snapshot(
            as_of,
            threshold,
            records,
            &self.chunks,
            &self.entities,
            &self.relations,
        )
    }
}

/// Build a snapshot from an explicit slice of records.
///
/// `chunks`, `entities` and `relations` are the visible records the caller
/// wants in the graph; `records` are the vectors that survived selection. A
/// vector whose payload record is absent from the slices is dropped, which is
/// how the candidate path limits itself to the fetched slice.
fn build_snapshot(
    as_of: Date,
    threshold: f32,
    records: &[VectorRecord],
    chunks: &[StoredChunk],
    entities: &[StoredEntity],
    relations: &[StoredRelation],
) -> Snapshot {
    let mut graph = MemoryGraph::new();
    let mut merged_entities: Vec<Entity> = Vec::new();
    let mut entity_positions: HashMap<String, usize> = HashMap::new();
    let mut entity_sources = SourceSets::default();
    for stored in entities {
        if !stored.window.is_valid_on(as_of) {
            continue;
        }
        if let Some(&position) = entity_positions.get(&stored.name) {
            merge_entity(
                &mut merged_entities[position],
                stored,
                position,
                &mut entity_sources,
            );
        } else {
            entity_positions.insert(stored.name.clone(), merged_entities.len());
            let mut entity = stored.to_entity();
            entity
                .description
                .truncate(truncate_description(&entity.description).len());
            merged_entities.push(entity);
        }
    }
    for entity in &merged_entities {
        graph.add_entity(entity.clone());
    }

    let mut merged_relations: Vec<Relation> = Vec::new();
    let mut relation_positions: HashMap<(String, String), usize> = HashMap::new();
    let mut relation_sources = SourceSets::default();
    for stored in relations {
        if !stored.window.is_valid_on(as_of) {
            continue;
        }
        let key = pair_key(&stored.src, &stored.tgt);
        if let Some(&position) = relation_positions.get(&key) {
            merge_relation(
                &mut merged_relations[position],
                stored,
                position,
                &mut relation_sources,
            );
        } else {
            relation_positions.insert(key, merged_relations.len());
            let mut relation = stored.to_relation();
            relation
                .description
                .truncate(truncate_description(&relation.description).len());
            merged_relations.push(relation);
        }
    }
    for relation in &merged_relations {
        graph.add_relation(relation.clone());
    }

    let mut chunks_by_id: HashMap<String, Chunk> = HashMap::new();
    for stored in chunks {
        if stored.window.is_valid_on(as_of) {
            chunks_by_id.insert(stored.id.clone(), stored.to_chunk());
        }
    }

    let mut entities_index = VectorIndex::new(threshold);
    let mut relations_index = VectorIndex::new(threshold);
    let mut chunks_index = VectorIndex::new(threshold);
    // Relation vectors are stored under the sorted endpoint pair
    // (`relation_vector_id`), while a merged relation keeps the direction of
    // its first record. Both spellings resolve, and the index key is the
    // sorted one, so a reversed first record no longer drops the vector.
    let mut relation_by_id: HashMap<String, &Relation> = HashMap::new();
    for relation in &merged_relations {
        relation_by_id.insert(relation_vector_id(&relation.src, &relation.tgt), relation);
    }
    for relation in &merged_relations {
        relation_by_id
            .entry(relation_id(relation))
            .or_insert(relation);
    }
    for record in records {
        match record.kind {
            VectorKind::Entity => {
                if let Some(&position) = entity_positions.get(&record.id) {
                    entities_index.insert(
                        record.id.clone(),
                        record.vector.clone(),
                        merged_entities[position].clone(),
                    );
                }
            }
            VectorKind::Relation => {
                if let Some(relation) = relation_by_id.get(&record.id) {
                    relations_index.insert(
                        relation_vector_id(&relation.src, &relation.tgt),
                        record.vector.clone(),
                        (*relation).clone(),
                    );
                }
            }
            VectorKind::Chunk => {
                if let Some(chunk) = chunks_by_id.get(&record.id) {
                    chunks_index.insert(record.id.clone(), record.vector.clone(), chunk.clone());
                }
            }
        }
    }

    Snapshot {
        graph,
        entities: entities_index,
        relations: relations_index,
        chunks: chunks_index,
    }
}

impl Workspace {
    /// Run the retrieval pipeline over the records visible on `as_of`.
    pub fn retrieve(
        &self,
        options: &RetrievalOptions,
        query: &RetrievalQuery,
        as_of: Date,
        threshold: f32,
    ) -> RetrievalResult {
        let snapshot = self.snapshot(as_of, threshold);
        retrieve(
            &snapshot.graph,
            &snapshot.entities,
            &snapshot.relations,
            &snapshot.chunks,
            options,
            query,
        )
    }

    /// Run retrieval over an already-built snapshot.
    ///
    /// Used by the API, which caches [`Workspace::snapshot`] per workspace and
    /// date: building it clones every visible record and vector.
    pub fn retrieve_snapshot(
        &self,
        snapshot: &Snapshot,
        options: &RetrievalOptions,
        query: &RetrievalQuery,
    ) -> RetrievalResult {
        retrieve(
            &snapshot.graph,
            &snapshot.entities,
            &snapshot.relations,
            &snapshot.chunks,
            options,
            query,
        )
    }
}

/// Stable storage id of a relation.
pub fn relation_id(relation: &Relation) -> String {
    format!("{}→{}", relation.src, relation.tgt)
}

/// Names the local branch of [`select_kg`] will pick from the candidate slice.
///
/// The entity index is built exactly as [`build_snapshot`] builds it (the
/// candidate vectors of visible entities, in record order) and queried with
/// the vector and `top_k` of the local branch, so the names are the ones the
/// selection on the finished snapshot returns.
fn local_entity_names(
    records: &[VectorRecord],
    entities: &[StoredEntity],
    as_of: Date,
    threshold: f32,
    options: &RetrievalOptions,
    query: &RetrievalQuery,
) -> Vec<String> {
    if options.mode == RetrievalMode::Naive {
        return Vec::new();
    }
    let (entity_query, _, uses_high, _) =
        resolve_kg_search_queries(options.mode, &query.low_keywords, &query.high_keywords);
    let vector = if uses_high {
        query.high_vector.as_deref()
    } else {
        query.low_vector.as_deref()
    };
    let Some(vector) = vector.filter(|_| !entity_query.is_empty()) else {
        return Vec::new();
    };
    let visible: HashSet<&str> = entities
        .iter()
        .filter(|entity| entity.window.is_valid_on(as_of))
        .map(|entity| entity.name.as_str())
        .collect();
    let mut index: VectorIndex<String> = VectorIndex::new(threshold);
    for record in records {
        if matches!(record.kind, VectorKind::Entity) && visible.contains(record.id.as_str()) {
            index.insert(record.id.clone(), record.vector.clone(), record.id.clone());
        }
    }
    index
        .query(vector, options.top_k)
        .into_iter()
        .map(|hit| hit.payload)
        .collect()
}

/// Every endpoint pair a relation vector id `left→right` can stand for.
///
/// An entity name may itself contain `→`, so each separator position yields
/// a candidate pair; pairs that name no stored relation simply match nothing.
fn relation_id_pairs(id: &str) -> Vec<(String, String)> {
    const SEPARATOR: &str = "→";
    id.match_indices(SEPARATOR)
        .filter_map(|(at, _)| {
            let left = &id[..at];
            let right = &id[at + SEPARATOR.len()..];
            (!left.is_empty() && !right.is_empty()).then(|| (left.to_string(), right.to_string()))
        })
        .collect()
}

/// Source ids of the merged records seen so far, by merged position.
///
/// Most records carry a handful of ids, where a linear scan is cheapest. A hub
/// entity merges thousands of occurrences; for it a set replaces the quadratic
/// `Vec::contains` scan. Only such records pay for a set.
#[derive(Default)]
struct SourceSets(HashMap<usize, HashSet<String>>);

impl SourceSets {
    /// Linear scans are used while a record holds at most this many ids.
    const LINEAR: usize = 32;

    fn merge(&mut self, position: usize, into: &mut Vec<String>, from: &[String]) {
        if from.is_empty() {
            return;
        }
        if !self.0.contains_key(&position) && into.len() + from.len() <= Self::LINEAR {
            for id in from {
                if !into.contains(id) {
                    into.push(id.clone());
                }
            }
            return;
        }
        let seen = self
            .0
            .entry(position)
            .or_insert_with(|| into.iter().cloned().collect());
        for id in from {
            if seen.insert(id.clone()) {
                into.push(id.clone());
            }
        }
    }
}

fn merge_entity(
    into: &mut Entity,
    stored: &StoredEntity,
    position: usize,
    sources: &mut SourceSets,
) {
    merge_description(&mut into.description, &stored.description);
    sources.merge(position, &mut into.source_ids, &stored.source_ids);
    if into.entity_type.is_empty() {
        into.entity_type = stored.entity_type.clone();
    }
    if into.file_path.is_empty() {
        into.file_path = stored.file_path.clone();
    }
}

fn merge_relation(
    into: &mut Relation,
    stored: &StoredRelation,
    position: usize,
    sources: &mut SourceSets,
) {
    merge_description(&mut into.description, &stored.description);
    sources.merge(position, &mut into.source_ids, &stored.source_ids);
    if into.weight < stored.weight {
        into.weight = stored.weight;
    }
    if into.file_path.is_empty() {
        into.file_path = stored.file_path.clone();
    }
    if into.keywords.is_empty() {
        into.keywords = stored.keywords.clone();
    }
}

/// Append `other` to a merged description while it stays under
/// [`MAX_DESCRIPTION_BYTES`]; further pieces are dropped, not cut.
fn merge_description(into: &mut String, other: &str) {
    if other.is_empty() || into.len() >= MAX_DESCRIPTION_BYTES || into.contains(other) {
        return;
    }
    if into.is_empty() {
        into.push_str(truncate_description(other));
    } else if into.len() + 1 + other.len() <= MAX_DESCRIPTION_BYTES {
        into.push('\n');
        into.push_str(other);
    }
}

/// `text` cut to [`MAX_DESCRIPTION_BYTES`] at a character boundary.
fn truncate_description(text: &str) -> &str {
    if text.len() <= MAX_DESCRIPTION_BYTES {
        return text;
    }
    let mut end = MAX_DESCRIPTION_BYTES;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// Chunk ids a snapshot can see on `as_of` (for tests and diagnostics).
pub fn visible_chunk_ids(workspace: &Workspace, as_of: Date) -> HashSet<String> {
    workspace
        .chunks()
        .iter()
        .filter(|chunk| chunk.window.is_valid_on(as_of))
        .map(|chunk: &StoredChunk| chunk.id.clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn date(value: &str) -> Date {
        Date::parse(value).unwrap()
    }

    fn window(from: &str) -> crate::store::records::Window {
        crate::store::records::Window {
            valid_from: Some(date(from)),
            valid_to: None,
        }
    }

    fn chunk(id: &str, from: &str) -> StoredChunk {
        StoredChunk {
            id: id.to_string(),
            content: id.to_string(),
            window: window(from),
            ..StoredChunk::default()
        }
    }

    fn entity(name: &str, from: &str, sources: &[&str]) -> StoredEntity {
        StoredEntity {
            name: name.to_string(),
            source_ids: sources.iter().map(|id| id.to_string()).collect(),
            window: window(from),
            ..StoredEntity::default()
        }
    }

    fn relation(src: &str, tgt: &str, from: &str, sources: &[&str]) -> StoredRelation {
        StoredRelation {
            src: src.to_string(),
            tgt: tgt.to_string(),
            source_ids: sources.iter().map(|id| id.to_string()).collect(),
            window: window(from),
            weight: 1.0,
            ..StoredRelation::default()
        }
    }

    fn vector(kind: VectorKind, id: &str, value: f32) -> VectorRecord {
        VectorRecord {
            kind,
            id: id.to_string(),
            vector: vec![value, 0.0],
        }
    }

    #[test]
    fn candidate_slices_drop_vectors_without_a_record() {
        // The slice holds one chunk, one entity and one relation. Vectors for a
        // chunk and an entity outside the slice must not reach the snapshot:
        // that is what keeps the candidate path bounded.
        let chunks = vec![chunk("chunk-1", "2020-01-01")];
        let entities = vec![entity("должник", "2020-01-01", &["chunk-1"])];
        let relations = vec![relation("должник", "кредитор", "2020-01-01", &["chunk-1"])];
        let records = vec![
            vector(VectorKind::Chunk, "chunk-1", 1.0),
            vector(VectorKind::Chunk, "chunk-outside", 1.0),
            vector(VectorKind::Entity, "должник", 1.0),
            vector(VectorKind::Entity, "кредитор", 1.0),
            vector(VectorKind::Relation, "должник→кредитор", 1.0),
        ];

        let snapshot = build_snapshot(
            date("2021-06-01"),
            0.0,
            &records,
            &chunks,
            &entities,
            &relations,
        );

        assert_eq!(snapshot.chunks.len(), 1);
        assert!(snapshot.chunks.get("chunk-1").is_some());
        assert!(snapshot.chunks.get("chunk-outside").is_none());
        assert_eq!(snapshot.entities.len(), 1);
        // The relation vector matches the merged relation id, so it survives
        // even though only its endpoints are named by the slice.
        assert_eq!(snapshot.relations.len(), 1);
        // Only the named entity is a graph node; the target exists as an edge
        // endpoint but is not loaded, which is what bounds the candidate path.
        assert_eq!(snapshot.graph.entity_count(), 1);
        assert_eq!(snapshot.graph.relation_count(), 1);
    }

    #[test]
    fn a_reversed_first_record_keeps_its_relation_vector() {
        // Vectors are stored under the sorted pair; the merged relation keeps
        // the direction of its first record ("кредитор" > "должник").
        let relations = vec![relation("кредитор", "должник", "2020-01-01", &[])];
        let records = vec![vector(VectorKind::Relation, "должник→кредитор", 1.0)];
        let snapshot = build_snapshot(date("2021-06-01"), 0.0, &records, &[], &[], &relations);
        assert_eq!(snapshot.relations.len(), 1);
        assert!(snapshot.relations.get("должник→кредитор").is_some());
    }

    #[test]
    fn relation_ids_split_at_every_separator() {
        assert_eq!(
            relation_id_pairs("должник→кредитор"),
            vec![("должник".to_string(), "кредитор".to_string())]
        );
        assert_eq!(
            relation_id_pairs("a→b→c"),
            vec![
                ("a".to_string(), "b→c".to_string()),
                ("a→b".to_string(), "c".to_string()),
            ]
        );
        assert!(relation_id_pairs("→x").is_empty());
        assert!(relation_id_pairs("plain").is_empty());
    }

    #[test]
    fn a_partial_chunk_index_keeps_vector_pick_for_a_hub() {
        // A hub entity names 2000 chunks; only the three closest carry vectors,
        // the rest are absent. VECTOR must rank those three instead of falling
        // back to weighted polling over the first ids.
        let sources: Vec<String> = (0..2000).map(|index| format!("c{index:04}")).collect();
        let source_refs: Vec<&str> = sources.iter().map(String::as_str).collect();
        let entities = vec![entity("сталь", "2020-01-01", &source_refs)];
        let mut records = vec![vector(VectorKind::Entity, "сталь", 1.0)];
        let mut chunks = Vec::new();
        for (id, value) in [("c1999", 1.0f32), ("c1500", 0.5), ("c0700", 0.1)] {
            chunks.push(chunk(id, "2020-01-01"));
            records.push(VectorRecord {
                kind: VectorKind::Chunk,
                id: id.to_string(),
                vector: vec![1.0, 1.0 - value],
            });
        }
        let mut snapshot =
            build_snapshot(date("2021-06-01"), 0.0, &records, &chunks, &entities, &[]);
        let options = RetrievalOptions {
            mode: crate::retrieval::RetrievalMode::Local,
            related_chunk_number: 2,
            pick: ChunkPick::Vector,
            ..RetrievalOptions::default()
        };
        let query = RetrievalQuery {
            low_keywords: "сталь".into(),
            low_vector: Some(vec![1.0, 0.0]),
            query_vector: Some(vec![1.0, 0.0]),
            ..RetrievalQuery::default()
        };
        let pick = |snapshot: &Snapshot| {
            let kg = select_kg(
                &snapshot.graph,
                &snapshot.entities,
                &snapshot.relations,
                &options,
                &query,
            );
            select_related_chunks(&snapshot.chunks, &options, &query, &kg).0
        };
        let exact = pick(&snapshot);
        assert_eq!(exact.method, Some(ChunkPick::Weighted));

        snapshot.chunks.mark_partial();
        let partial = pick(&snapshot);
        assert_eq!(partial.method, Some(ChunkPick::Vector));
        // Quota max(1, 2 * 1 / 2) = 1: the closest chunk.
        assert_eq!(partial.ids, vec!["c1999"]);
    }

    fn described(name: &str, description: &str, sources: &[String]) -> StoredEntity {
        StoredEntity {
            description: description.to_string(),
            source_ids: sources.to_vec(),
            ..entity(name, "2020-01-01", &[])
        }
    }

    #[test]
    fn a_hub_merges_thousands_of_occurrences_with_unique_ordered_sources() {
        // Every occurrence names its own chunk and repeats a shared one.
        let occurrences: Vec<StoredEntity> = (0..5000)
            .map(|index| {
                described(
                    "сталь",
                    &format!("occurrence {index}"),
                    &[format!("c{index:05}"), "shared".to_string()],
                )
            })
            .collect();
        let snapshot = build_snapshot(date("2021-06-01"), 0.0, &[], &[], &occurrences, &[]);
        let merged = snapshot.graph.entity("сталь").unwrap();
        assert_eq!(merged.source_ids.len(), 5001);
        assert_eq!(merged.source_ids[0], "c00000");
        assert_eq!(merged.source_ids[1], "shared");
        assert_eq!(merged.source_ids[2], "c00001");
        let unique: HashSet<&String> = merged.source_ids.iter().collect();
        assert_eq!(unique.len(), merged.source_ids.len());
    }

    #[test]
    fn a_hub_description_stays_bounded_and_keeps_whole_pieces() {
        let piece = "я".repeat(500);
        let occurrences: Vec<StoredEntity> = (0..100)
            .map(|index| described("сталь", &format!("{index}:{piece}"), &[]))
            .collect();
        let snapshot = build_snapshot(date("2021-06-01"), 0.0, &[], &[], &occurrences, &[]);
        let description = &snapshot.graph.entity("сталь").unwrap().description;
        assert!(description.len() <= MAX_DESCRIPTION_BYTES);
        assert!(description.starts_with("0:"));
        // Whole pieces only: the cut never lands inside a description.
        assert!(description.split('\n').all(|line| line.ends_with(&piece)));
    }

    #[test]
    fn one_huge_description_is_cut_at_a_character_boundary() {
        let huge = "ы".repeat(MAX_DESCRIPTION_BYTES);
        let entities = vec![described("сталь", &huge, &[])];
        let relations = vec![StoredRelation {
            description: huge.clone(),
            ..relation("сталь", "бетон", "2020-01-01", &[])
        }];
        let snapshot = build_snapshot(date("2021-06-01"), 0.0, &[], &[], &entities, &relations);
        let entity = snapshot.graph.entity("сталь").unwrap();
        assert!(entity.description.len() <= MAX_DESCRIPTION_BYTES);
        assert!(!entity.description.is_empty());
    }

    #[test]
    fn a_hub_does_not_empty_the_entity_context() {
        use crate::context::{fit_context, ContextEntity, ContextOptions};
        use crate::tokenizer::CharCount;

        // The first entity is a hub merged from many documents; without the
        // bound its description alone exceeds the budget and the fit keeps
        // none of the entities.
        let occurrences: Vec<StoredEntity> = (0..400)
            .map(|index| described("сталь", &format!("{index}:{}", "x".repeat(400)), &[]))
            .collect();
        let mut all = occurrences;
        all.push(described("бетон", "строительный материал", &[]));
        let snapshot = build_snapshot(date("2021-06-01"), 0.0, &[], &[], &all, &[]);
        let entities: Vec<ContextEntity> = ["сталь", "бетон"]
            .iter()
            .map(|name| {
                let entity = snapshot.graph.entity(name).unwrap();
                ContextEntity {
                    entity: entity.name.clone(),
                    entity_type: "UNKNOWN".into(),
                    description: entity.description.clone(),
                }
            })
            .collect();
        let options = ContextOptions {
            mode: RetrievalMode::Local,
            max_entity_tokens: 12_000,
            ..ContextOptions::default()
        };
        let output = fit_context(&entities, &[], &[], "query", &options, &CharCount).unwrap();
        assert_eq!(output.entities.len(), 2);
    }

    #[test]
    fn build_snapshot_applies_the_date_filter() {
        let chunks = vec![chunk("old", "2020-01-01"), chunk("new", "2022-01-01")];
        let records = vec![
            vector(VectorKind::Chunk, "old", 1.0),
            vector(VectorKind::Chunk, "new", 1.0),
        ];
        let snapshot = build_snapshot(date("2021-06-01"), 0.0, &records, &chunks, &[], &[]);
        assert_eq!(snapshot.chunks.len(), 1);
        assert!(snapshot.chunks.get("old").is_some());
    }

    #[test]
    fn the_all_dates_snapshot_keeps_every_edition() {
        let mut old = chunk("old", "2020-01-01");
        old.window.valid_to = Some(date("2022-01-01"));
        let chunks = vec![old, chunk("new", "2022-01-01")];
        let mut ended = entity("steel", "2020-01-01", &["old"]);
        ended.window.valid_to = Some(date("2022-01-01"));
        let entities = vec![ended, entity("steel", "2022-01-01", &["new"])];
        let records = vec![
            vector(VectorKind::Chunk, "old", 1.0),
            vector(VectorKind::Chunk, "new", 1.0),
        ];
        let today = build_snapshot(Date::today(), 0.0, &records, &chunks, &entities, &[]);
        assert_eq!(today.chunks.len(), 1);
        let all = build_snapshot(Date::ALL, 0.0, &records, &chunks, &entities, &[]);
        assert_eq!(all.chunks.len(), 2);
        assert_eq!(all.graph.entity("steel").unwrap().source_ids.len(), 2);
    }
}
