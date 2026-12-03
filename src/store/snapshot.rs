//! Date-filtered snapshots of a workspace for graph/vector retrieval.

use std::collections::{HashMap, HashSet};

use crate::edition::Date;
use crate::error::{Error, Result};
use crate::retrieval::graph::{pair_key, Chunk, Entity, MemoryGraph, Relation, VectorIndex};
use crate::retrieval::{retrieve, RetrievalOptions, RetrievalQuery, RetrievalResult};
use crate::store::records::{StoredChunk, StoredEntity, StoredRelation, VectorKind, VectorRecord};
use crate::store::workspace::Workspace;

/// Extra candidates requested per ANN hit before the local date filter.
///
/// The Qdrant payload carries no validity window, so superseded editions can
/// occupy the top of the result; asking for a few times the limit keeps the
/// visible candidate set at roughly the requested size.
const ANN_OVERFETCH: usize = 4;

/// Hard bound on the points decoded for one ANN query, whatever the limit.
const ANN_MAX_FETCH: usize = 4096;

/// Related chunks whose vectors are fetched for the entity/relation branches.
///
/// The exact path reranks a handful of chunks per group; on the candidate path
/// every fetched vector is a network transfer, so the list is bounded.
const ANN_RELATED_CHUNKS: usize = 512;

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

    /// Build a snapshot from an approximate candidate set.
    ///
    /// This is the query-only counterpart of [`Workspace::snapshot`] for a
    /// workspace opened with [`ann_limit`](Workspace::ann_limit). Qdrant returns
    /// the top candidates for every supplied query vector, the graph rows are
    /// then fetched **by key** (candidate entities, their incident relations and
    /// one hop of neighbours), and only that slice becomes a [`Snapshot`]. The
    /// cost follows the candidate limit instead of the corpus, so a full GOST
    /// collection can be queried in a fixed time and a fixed memory budget.
    ///
    /// The result is approximate: a vector or an edge that Qdrant and the
    /// one-hop fetch did not return cannot be selected. The date filter is
    /// applied locally, after the search, because the collection payload has no
    /// validity window; the search asks for a multiple of `limit` to survive it.
    ///
    /// # Errors
    ///
    /// The workspace has no Qdrant store, `limit` is zero, or a store request
    /// fails.
    pub fn ann_snapshot(
        &self,
        as_of: Date,
        threshold: f32,
        query_vectors: &[&[f32]],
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
        for vector in query_vectors {
            if vector.is_empty() {
                continue;
            }
            if !unique.iter().any(|existing| existing.as_slice() == *vector) {
                unique.push(vector.to_vec());
            }
        }
        if unique.is_empty() {
            return Ok(build_snapshot(as_of, threshold, &[], &[], &[], &[]));
        }

        // The payload carries no window, so the date filter runs here. The
        // search transfers ids only: a several-times over-fetch costs a few
        // hundred kilobytes instead of tens of megabytes of float vectors.
        let fetch = limit.saturating_mul(ANN_OVERFETCH).min(ANN_MAX_FETCH);
        let candidates = store.search_ids(&unique, fetch)?;

        let mut entity_names: Vec<String> = Vec::new();
        let mut relation_ids: Vec<String> = Vec::new();
        let mut chunk_ids: Vec<String> = Vec::new();
        for candidate in candidates {
            match candidate.kind {
                VectorKind::Chunk => {
                    if self.chunk_is_visible(&candidate.id, as_of) {
                        chunk_ids.push(candidate.id);
                    }
                }
                VectorKind::Entity => entity_names.push(candidate.id),
                VectorKind::Relation => relation_ids.push(candidate.id),
            }
        }
        // The requested limit bounds every branch, so a hub entity cannot pull
        // an unbounded neighbour set into the snapshot.
        chunk_ids.truncate(limit);
        entity_names.truncate(limit);
        relation_ids.truncate(limit);

        let (entities, relations) = match self.graph.as_ref() {
            Some(graph) => {
                // Candidate entities, then their one-hop edges, then the
                // entities those edges point at.
                let mut entities = graph.load_names(&entity_names, Some(as_of))?;
                let mut names: HashSet<String> = entity_names.iter().cloned().collect();
                names.extend(entities.iter().map(|entity| entity.name.clone()));
                let names: Vec<String> = names.into_iter().collect();
                let relations = graph.load_incident(&names, Some(as_of))?;
                let mut neighbours: Vec<String> = Vec::new();
                for relation in &relations {
                    for name in [&relation.src, &relation.tgt] {
                        if !names.contains(name) {
                            neighbours.push(name.clone());
                        }
                    }
                }
                neighbours.sort();
                neighbours.dedup();
                if !neighbours.is_empty() {
                    entities.extend(graph.load_names(&neighbours, Some(as_of))?);
                }
                (entities, relations)
            }
            // A graph kept inside the record store was loaded with the
            // workspace; the candidate slice is the whole (small) graph.
            None => (self.entities.clone(), self.relations.clone()),
        };

        // Chunks named by the selected entities and relations, plus the chunk
        // candidates themselves. Their vectors are fetched by id in one
        // filtered read, so the local reranker works on the same data as the
        // exact path. The related list is bounded: the exact path reranks a
        // handful of chunks per group, not every chunk a hub entity mentions.
        let mut related: Vec<String> = Vec::new();
        for entity in &entities {
            related.extend(entity.source_ids.iter().cloned());
        }
        for relation in &relations {
            related.extend(relation.source_ids.iter().cloned());
        }
        related.retain(|id| !chunk_ids.contains(id));
        related.sort();
        related.dedup();
        related.truncate(ANN_RELATED_CHUNKS);
        chunk_ids.extend(related);

        let mut wanted: HashSet<String> = chunk_ids.iter().cloned().collect();
        wanted.extend(entity_names.iter().cloned());
        wanted.extend(relation_ids);
        let records = if wanted.is_empty() {
            Vec::new()
        } else {
            store.load_visible(&wanted)?
        };

        let mut chunks: Vec<StoredChunk> = Vec::with_capacity(chunk_ids.len());
        for id in &chunk_ids {
            if let Some(&position) = self.chunk_positions.get(id) {
                let chunk = &self.chunks[position];
                if chunk.window.is_valid_on(as_of) {
                    chunks.push(chunk.clone());
                }
            }
        }

        Ok(build_snapshot(
            as_of,
            threshold,
            &records,
            &chunks,
            &entities,
            &relations,
        ))
    }

    /// Whether the chunk behind a candidate id is in force on `as_of`.
    fn chunk_is_visible(&self, id: &str, as_of: Date) -> bool {
        self.chunk_positions
            .get(id)
            .is_some_and(|&position| self.chunks[position].window.is_valid_on(as_of))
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
    for stored in entities {
        if !stored.window.is_valid_on(as_of) {
            continue;
        }
        if let Some(&position) = entity_positions.get(&stored.name) {
            merge_entity(&mut merged_entities[position], stored);
        } else {
            entity_positions.insert(stored.name.clone(), merged_entities.len());
            merged_entities.push(stored.to_entity());
        }
    }
    for entity in &merged_entities {
        graph.add_entity(entity.clone());
    }

    let mut merged_relations: Vec<Relation> = Vec::new();
    let mut relation_positions: HashMap<(String, String), usize> = HashMap::new();
    for stored in relations {
        if !stored.window.is_valid_on(as_of) {
            continue;
        }
        let key = pair_key(&stored.src, &stored.tgt);
        if let Some(&position) = relation_positions.get(&key) {
            merge_relation(&mut merged_relations[position], stored);
        } else {
            relation_positions.insert(key, merged_relations.len());
            merged_relations.push(stored.to_relation());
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
    let relation_by_id: HashMap<String, &Relation> = merged_relations
        .iter()
        .map(|relation| (relation_id(relation), relation))
        .collect();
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
                        record.id.clone(),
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

fn merge_entity(into: &mut Entity, stored: &StoredEntity) {
    merge_description(&mut into.description, &stored.description);
    for id in &stored.source_ids {
        if !into.source_ids.contains(id) {
            into.source_ids.push(id.clone());
        }
    }
    if into.entity_type.is_empty() {
        into.entity_type = stored.entity_type.clone();
    }
    if into.file_path.is_empty() {
        into.file_path = stored.file_path.clone();
    }
}

fn merge_relation(into: &mut Relation, stored: &StoredRelation) {
    merge_description(&mut into.description, &stored.description);
    for id in &stored.source_ids {
        if !into.source_ids.contains(id) {
            into.source_ids.push(id.clone());
        }
    }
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

fn merge_description(into: &mut String, other: &str) {
    if other.is_empty() || into.contains(other) {
        return;
    }
    if into.is_empty() {
        into.push_str(other);
    } else {
        into.push('\n');
        into.push_str(other);
    }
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
}
