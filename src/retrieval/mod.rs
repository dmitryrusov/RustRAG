//! Retrieval core: keyword-routed entity, relation and chunk selection.
//!
//! This is the port of the pure selection half of the source's `operate.py`:
//! `_perform_kg_search` (mode routing and round-robin merges),
//! `_get_node_data` / `_get_edge_data` (vector hits plus graph neighbours),
//! `_find_related_text_unit_from_*` (chunk attribution) and
//! `_merge_all_chunks` (final chunk order). Prompt construction and the LLM
//! call stay out of scope; this layer returns the records.
//!
//! # Modes
//!
//! | Mode | Entity store | Relation store | Chunk store |
//! |---|---|---|---|
//! | `local` | low-level keywords | — | entity chunks |
//! | `global` | — | high-level keywords | relation chunks |
//! | `hybrid` | low-level | high-level | both |
//! | `mix` | low-level | high-level | both + vector chunks |
//! | `naive` | — | — | vector chunks |
//!
//! Fallback follows `_resolve_kg_search_queries`: an empty low-level list still
//! queries the entity store with high-level keywords (local/hybrid/mix), and an
//! empty high-level list queries the relation store with low-level keywords
//! (global). A mode never falls through to the store it does not own.
//!
//! # Embeddings
//!
//! Keyword extraction and embedding are LLM-side steps and are not repeated
//! here: the caller supplies the query vectors. A missing vector means the
//! branch returns nothing, exactly like a failed embedding lookup.

pub mod fixture;
pub mod fuse;
pub mod graph;
pub mod select;
pub mod truncate;

use std::collections::{BTreeMap, HashMap, HashSet};

pub use fixture::RetrievalFixture;
pub use graph::{
    cosine_similarity, pair_key, Chunk, Entity, EntityHit, MemoryGraph, Relation, RelationHit,
    VectorHit, VectorIndex,
};
pub use select::{
    entity_chunk_selection, merge_chunks, pick_by_vector_similarity, py_round,
    relation_chunk_selection, vector_quota, weighted_polling, ChunkPick, ChunkSelection,
    ChunkSource, RetrievedChunk, VectorContext,
};
pub use truncate::truncate_list_by_token_size;

/// Retrieval mode, matching the source's `QueryParam.mode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RetrievalMode {
    /// Entities → incident relations → chunks.
    Local,
    /// Relations → endpoint entities → chunks.
    Global,
    /// Local + global.
    Hybrid,
    /// Hybrid + vector chunks.
    #[default]
    Mix,
    /// Vector chunks only.
    Naive,
}

impl RetrievalMode {
    /// Parse the reference implementation mode name (case-insensitive).
    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().as_str() {
            "local" => Some(Self::Local),
            "global" => Some(Self::Global),
            "hybrid" => Some(Self::Hybrid),
            "mix" => Some(Self::Mix),
            "naive" => Some(Self::Naive),
            _ => None,
        }
    }

    /// Lowercase name used in JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Global => "global",
            Self::Hybrid => "hybrid",
            Self::Mix => "mix",
            Self::Naive => "naive",
        }
    }
}

/// Retrieval knobs, defaulting to the source's constants.
#[derive(Clone, Copy, Debug)]
pub struct RetrievalOptions {
    /// Query mode.
    pub mode: RetrievalMode,
    /// Entities (local) or relations (global) retrieved per store.
    pub top_k: usize,
    /// Chunks retrieved by the vector branch.
    pub chunk_top_k: usize,
    /// Maximum chunks per entity/relation group.
    pub related_chunk_number: usize,
    /// KG chunk selection method.
    pub pick: ChunkPick,
    /// Entity context token budget (used by [`truncate_list_by_token_size`]).
    pub max_entity_tokens: usize,
    /// Relation context token budget.
    pub max_relation_tokens: usize,
    /// Total context token budget.
    pub max_total_tokens: usize,
}

impl Default for RetrievalOptions {
    fn default() -> Self {
        Self {
            mode: RetrievalMode::Mix,
            top_k: 40,
            chunk_top_k: 20,
            related_chunk_number: 5,
            pick: ChunkPick::Vector,
            max_entity_tokens: 6000,
            max_relation_tokens: 8000,
            max_total_tokens: 30_000,
        }
    }
}

/// Query text keywords and their pre-computed embeddings.
#[derive(Clone, Debug, Default)]
pub struct RetrievalQuery {
    /// Low-level keywords (named entities, terms).
    pub low_keywords: String,
    /// High-level keywords (themes, relations).
    pub high_keywords: String,
    /// Embedding of `low_keywords`.
    pub low_vector: Option<Vec<f32>>,
    /// Embedding of `high_keywords`.
    pub high_vector: Option<Vec<f32>>,
    /// Embedding of the original query, used by naive/vector chunks.
    pub query_vector: Option<Vec<f32>>,
}

/// Provenance of one selected chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkTracking {
    /// Source branch.
    pub source: ChunkSource,
    /// Times the chunk appeared across entity/relation groups.
    pub frequency: usize,
    /// 1-based order inside the branch before the final merge.
    pub order: usize,
}

/// Everything the retrieval stage selected, ready for prompt formatting.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RetrievalResult {
    /// Mode that produced the result.
    pub mode: RetrievalMode,
    /// Entities in final round-robin order.
    pub entities: Vec<EntityHit>,
    /// Relations in final round-robin order.
    pub relations: Vec<RelationHit>,
    /// Chunks in final round-robin order.
    pub chunks: Vec<RetrievedChunk>,
    /// Per-chunk provenance and frequency.
    pub tracking: BTreeMap<String, ChunkTracking>,
}

impl RetrievalResult {
    /// True when no entity, relation or chunk was selected.
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty() && self.relations.is_empty() && self.chunks.is_empty()
    }
}

/// `(entity_query, relation_query, entity_uses_high, relation_uses_low)`.
///
/// Port of `_resolve_kg_search_queries` including its two fallbacks.
pub fn resolve_kg_search_queries(
    mode: RetrievalMode,
    low_keywords: &str,
    high_keywords: &str,
) -> (String, String, bool, bool) {
    let owns_entities = matches!(
        mode,
        RetrievalMode::Local | RetrievalMode::Hybrid | RetrievalMode::Mix
    );
    let owns_relations = matches!(
        mode,
        RetrievalMode::Global | RetrievalMode::Hybrid | RetrievalMode::Mix
    );

    let mut entity_query = if owns_entities { low_keywords } else { "" };
    let mut relation_query = if owns_relations { high_keywords } else { "" };
    let mut entity_uses_high = false;
    let mut relation_uses_low = false;

    if entity_query.is_empty() && !high_keywords.is_empty() && owns_entities {
        entity_query = high_keywords;
        entity_uses_high = true;
    }
    if relation_query.is_empty() && !low_keywords.is_empty() && mode == RetrievalMode::Global {
        relation_query = low_keywords;
        relation_uses_low = true;
    }

    (
        entity_query.to_string(),
        relation_query.to_string(),
        entity_uses_high,
        relation_uses_low,
    )
}

/// Entities and relations chosen by the KG branches, before chunk lookup.
///
/// The selection depends only on the graph and the entity/relation vectors,
/// never on chunk vectors, so a caller can compute it first and then decide
/// which chunk vectors it needs (the candidate-scoped snapshot does).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KgSelection {
    /// Entities in final round-robin order.
    pub entities: Vec<EntityHit>,
    /// Relations in final round-robin order.
    pub relations: Vec<RelationHit>,
}

/// Run the retrieval selection pipeline.
///
/// `graph` supplies node data and adjacency, the vector indexes supply seeds,
/// and `chunks` supplies both vector hits and the text of KG-related chunks.
pub fn retrieve(
    graph: &MemoryGraph,
    entities: &VectorIndex<Entity>,
    relations: &VectorIndex<Relation>,
    chunks: &VectorIndex<Chunk>,
    options: &RetrievalOptions,
    query: &RetrievalQuery,
) -> RetrievalResult {
    if options.mode == RetrievalMode::Naive {
        return retrieve_naive(chunks, options, query);
    }

    let kg = select_kg(graph, entities, relations, options, query);

    let mut tracking = BTreeMap::new();
    let mut vector_chunks = Vec::new();
    if options.mode == RetrievalMode::Mix {
        if let Some(vector) = query.query_vector.as_deref() {
            vector_chunks = chunks
                .query(vector, chunk_limit(options))
                .into_iter()
                .map(|hit| hit.payload)
                .collect();
            for (index, chunk) in vector_chunks.iter().enumerate() {
                if !chunk.id.is_empty() {
                    tracking.insert(
                        chunk.id.clone(),
                        ChunkTracking {
                            source: ChunkSource::Vector,
                            frequency: 1,
                            order: index + 1,
                        },
                    );
                }
            }
        }
    }

    let (entity_selection, relation_selection) = select_related_chunks(chunks, options, query, &kg);
    let entity_chunks = resolve_chunks(chunks, &entity_selection.ids);
    record_tracking(
        &mut tracking,
        &entity_chunks,
        ChunkSource::Entity,
        &entity_selection,
    );
    let relation_chunks = resolve_chunks(chunks, &relation_selection.ids);
    record_tracking(
        &mut tracking,
        &relation_chunks,
        ChunkSource::Relation,
        &relation_selection,
    );

    let merged = merge_chunks(&vector_chunks, &entity_chunks, &relation_chunks);
    RetrievalResult {
        mode: options.mode,
        entities: kg.entities,
        relations: kg.relations,
        chunks: merged,
        tracking,
    }
}

/// Entity and relation selection of [`retrieve`] (empty for `naive`).
pub fn select_kg(
    graph: &MemoryGraph,
    entities: &VectorIndex<Entity>,
    relations: &VectorIndex<Relation>,
    options: &RetrievalOptions,
    query: &RetrievalQuery,
) -> KgSelection {
    if options.mode == RetrievalMode::Naive {
        return KgSelection::default();
    }
    let (entity_query, relation_query, entity_uses_high, relation_uses_low) =
        resolve_kg_search_queries(options.mode, &query.low_keywords, &query.high_keywords);

    let mut local_entities = Vec::new();
    let mut local_relations = Vec::new();
    if !entity_query.is_empty() {
        let vector = if entity_uses_high {
            query.high_vector.as_deref()
        } else {
            query.low_vector.as_deref()
        };
        if let Some(vector) = vector {
            // Phantoms take no part in the ranking (see `Entity::is_phantom`).
            let names: Vec<String> = entities
                .query_where(vector, options.top_k, |entity| !entity.is_phantom())
                .into_iter()
                .map(|hit| hit.payload.name)
                .collect();
            local_entities = graph.node_hits(&names);
            local_relations = graph.related_edges(&names);
        }
    }

    let mut global_relations = Vec::new();
    let mut global_entities = Vec::new();
    if !relation_query.is_empty() {
        let vector = if relation_uses_low {
            query.low_vector.as_deref()
        } else {
            query.high_vector.as_deref()
        };
        if let Some(vector) = vector {
            global_relations = relations
                .query(vector, options.top_k)
                .into_iter()
                .map(|hit| RelationHit {
                    relation: hit.payload,
                    rank: 0,
                })
                .collect();
            global_entities = graph
                .related_entities(&global_relations)
                .into_iter()
                .filter(|entity| !entity.is_phantom())
                .map(|entity| EntityHit { entity, rank: 0 })
                .collect();
        }
    }

    KgSelection {
        entities: round_robin_entities(local_entities, global_entities),
        relations: round_robin_relations(local_relations, global_relations),
    }
}

/// Chunk selection for the entity and the relation groups of `kg`.
///
/// Returns `(entity_selection, relation_selection)`; relation groups exclude
/// the chunks already selected for entities. A [partial](VectorIndex::mark_partial)
/// chunk index ranks the vectors it holds and skips the others.
pub fn select_related_chunks(
    chunks: &VectorIndex<Chunk>,
    options: &RetrievalOptions,
    query: &RetrievalQuery,
    kg: &KgSelection,
) -> (ChunkSelection, ChunkSelection) {
    let skip_missing = chunks.is_partial();
    let query_vector = query.query_vector.as_deref().unwrap_or(&[]);
    let entity_data: Vec<Entity> = kg.entities.iter().map(|hit| hit.entity.clone()).collect();
    let entity_vectors = chunk_vectors(
        chunks,
        options.pick,
        query_vector,
        entity_data
            .iter()
            .flat_map(|entity| entity.source_ids.iter()),
    );
    let entity_context = entity_vectors.as_ref().map(|vectors| VectorContext {
        query: query_vector,
        vectors,
    });
    let entity_selection = select::entity_chunk_selection_with(
        &entity_data,
        options.related_chunk_number,
        options.pick,
        entity_context.as_ref(),
        skip_missing,
    );

    let excluded: HashSet<String> = entity_selection.ids.iter().cloned().collect();
    let relation_vectors = chunk_vectors(
        chunks,
        options.pick,
        query_vector,
        kg.relations
            .iter()
            .flat_map(|hit| hit.relation.source_ids.iter()),
    );
    let relation_context = relation_vectors.as_ref().map(|vectors| VectorContext {
        query: query_vector,
        vectors,
    });
    let relation_selection = select::relation_chunk_selection_with(
        &kg.relations,
        options.related_chunk_number,
        options.pick,
        relation_context.as_ref(),
        &excluded,
        skip_missing,
    );
    (entity_selection, relation_selection)
}

/// the source's `chunk_top_k or top_k`: zero means "use `top_k`".
fn chunk_limit(options: &RetrievalOptions) -> usize {
    if options.chunk_top_k == 0 {
        options.top_k
    } else {
        options.chunk_top_k
    }
}

fn retrieve_naive(
    chunks: &VectorIndex<Chunk>,
    options: &RetrievalOptions,
    query: &RetrievalQuery,
) -> RetrievalResult {
    let mut result = RetrievalResult {
        mode: RetrievalMode::Naive,
        ..Default::default()
    };
    let Some(vector) = query.query_vector.as_deref() else {
        return result;
    };
    for (index, hit) in chunks
        .query(vector, chunk_limit(options))
        .into_iter()
        .enumerate()
    {
        let chunk = hit.payload;
        if chunk.id.is_empty() {
            continue;
        }
        result.tracking.insert(
            chunk.id.clone(),
            ChunkTracking {
                source: ChunkSource::Vector,
                frequency: 1,
                order: index + 1,
            },
        );
        result.chunks.push(RetrievedChunk {
            chunk,
            source: ChunkSource::Vector,
        });
    }
    result
}

fn chunk_vectors<'a>(
    chunks: &VectorIndex<Chunk>,
    pick: ChunkPick,
    query_vector: &[f32],
    ids: impl Iterator<Item = &'a String>,
) -> Option<HashMap<String, Vec<f32>>> {
    if pick != ChunkPick::Vector || query_vector.is_empty() {
        return None;
    }
    let mut unique = Vec::new();
    let mut seen = HashSet::new();
    for id in ids {
        if seen.insert(id.clone()) {
            unique.push(id.clone());
        }
    }
    chunks.vector_map(&unique)
}

fn resolve_chunks(chunks: &VectorIndex<Chunk>, ids: &[String]) -> Vec<Chunk> {
    ids.iter()
        .filter_map(|id| chunks.get(id).cloned())
        .collect()
}

fn record_tracking(
    tracking: &mut BTreeMap<String, ChunkTracking>,
    chunks: &[Chunk],
    source: ChunkSource,
    selection: &ChunkSelection,
) {
    for (index, chunk) in chunks.iter().enumerate() {
        tracking.insert(
            chunk.id.clone(),
            ChunkTracking {
                source,
                frequency: selection.frequency.get(&chunk.id).copied().unwrap_or(1),
                order: index + 1,
            },
        );
    }
}

fn round_robin_entities(local: Vec<EntityHit>, global: Vec<EntityHit>) -> Vec<EntityHit> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let max_len = local.len().max(global.len());
    for index in 0..max_len {
        for side in [&local, &global] {
            if let Some(hit) = side.get(index) {
                if seen.insert(hit.entity.name.clone()) {
                    out.push(hit.clone());
                }
            }
        }
    }
    out
}

fn round_robin_relations(local: Vec<RelationHit>, global: Vec<RelationHit>) -> Vec<RelationHit> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let max_len = local.len().max(global.len());
    for index in 0..max_len {
        for side in [&local, &global] {
            if let Some(hit) = side.get(index) {
                let key = pair_key(&hit.relation.src, &hit.relation.tgt);
                if seen.insert(key) {
                    out.push(hit.clone());
                }
            }
        }
    }
    out
}
#[cfg(test)]
mod phantom_tests {
    use super::*;
    use crate::entity::PHANTOM_ENTITY_TYPE;
    use crate::retrieval::graph::{Entity, MemoryGraph, VectorIndex};

    fn entity(name: &str, entity_type: &str) -> Entity {
        Entity {
            name: name.into(),
            entity_type: entity_type.into(),
            description: "описание".into(),
            source_ids: vec!["c1".into()],
            ..Entity::default()
        }
    }

    #[test]
    fn a_phantom_takes_no_place_in_the_entity_ranking() {
        let mut graph = MemoryGraph::new();
        graph.add_entity(entity("ЛИЛЬ", "concept"));
        let mut entities = VectorIndex::new(0.0);
        // The phantom is the closest vector: without the filter it would take the only place.
        entities.insert(
            "phantom",
            vec![1.0, 0.0],
            entity("я жь", PHANTOM_ENTITY_TYPE),
        );
        entities.insert("real", vec![0.9, 0.1], entity("ЛИЛЬ", "concept"));
        let options = RetrievalOptions {
            mode: RetrievalMode::Local,
            top_k: 1,
            ..RetrievalOptions::default()
        };
        let query = RetrievalQuery {
            low_keywords: "лиль".into(),
            low_vector: Some(vec![1.0, 0.0]),
            ..RetrievalQuery::default()
        };
        let kg = select_kg(&graph, &entities, &VectorIndex::new(0.0), &options, &query);
        let names: Vec<&str> = kg
            .entities
            .iter()
            .map(|hit| hit.entity.name.as_str())
            .collect();
        assert_eq!(names, vec!["ЛИЛЬ"]);
    }
}
