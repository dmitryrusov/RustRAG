//! Chunk selection: weighted polling, vector similarity and round-robin merge.
//!
//! These are the exact selection rules of the source's `utils.pick_by_weighted_polling`,
//! `utils.pick_by_vector_similarity`, `operate._find_related_text_unit_from_*`
//! and the merge loop of `operate._merge_all_chunks`. The Python reference is
//! exercised by `harness/retrieval.py`; golden files pin the results.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::retrieval::graph::{cosine_similarity, Chunk, Entity, RelationHit};

/// How KG-related chunks are selected.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChunkPick {
    /// Linear-gradient quota by group importance (`WEIGHT` in the reference implementation).
    #[default]
    Weighted,
    /// Cosine similarity between the query and candidate chunks (`VECTOR`).
    Vector,
}

impl ChunkPick {
    /// Parse `weight`/`weighted`/`vector` (case-insensitive).
    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().as_str() {
            "weight" | "weighted" | "weight_polling" => Some(Self::Weighted),
            "vector" | "similarity" => Some(Self::Vector),
            _ => None,
        }
    }

    /// Lowercase name used in JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Weighted => "weight",
            Self::Vector => "vector",
        }
    }
}

/// Query vector and the vectors of candidate chunks.
pub struct VectorContext<'a> {
    /// Embedding of the user query.
    pub query: &'a [f32],
    /// Candidate chunk vectors, keyed by chunk id.
    pub vectors: &'a HashMap<String, Vec<f32>>,
}

/// Result of one chunk-selection pass.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChunkSelection {
    /// Selected chunk ids, in final order.
    pub ids: Vec<String>,
    /// Occurrence count over all groups, including chunks dropped by dedup.
    pub frequency: BTreeMap<String, usize>,
    /// Selection method that actually ran (VECTOR may fall back to WEIGHT).
    pub method: Option<ChunkPick>,
}

impl ChunkSelection {
    /// True when nothing was selected.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// Python's `round`: halves go to the nearest even integer.
///
/// `f64::round` rounds half away from zero, which changes the quota gradient at
/// `.5` positions and breaks parity on lists of 5 or more groups.
pub fn py_round(value: f64) -> i64 {
    let floor = value.floor();
    let fraction = value - floor;
    if (fraction - 0.5).abs() < 1e-9 {
        let floor = floor as i64;
        if floor % 2 == 0 {
            floor
        } else {
            floor + 1
        }
    } else {
        value.round() as i64
    }
}

/// Linear-gradient weighted polling over groups ordered by importance.
///
/// The first group gets `max_related_chunks`, the last `min_related_chunks`;
/// unused quota is redistributed one chunk at a time, scanning groups from the
/// top. Port of `pick_by_weighted_polling`.
pub fn weighted_polling(
    groups: &[Vec<String>],
    max_related_chunks: usize,
    min_related_chunks: usize,
) -> Vec<String> {
    if groups.is_empty() || max_related_chunks == 0 {
        return Vec::new();
    }
    if groups.len() == 1 {
        return groups[0].iter().take(max_related_chunks).cloned().collect();
    }

    let n = groups.len();
    let mut expected = Vec::with_capacity(n);
    for index in 0..n {
        let ratio = index as f64 / (n - 1) as f64;
        let value = max_related_chunks as f64
            - ratio * (max_related_chunks as f64 - min_related_chunks as f64);
        expected.push(py_round(value).max(0) as usize);
    }

    let mut selected = Vec::new();
    let mut used = vec![0usize; n];
    let mut total_remaining = 0usize;
    for (index, group) in groups.iter().enumerate() {
        let actual = expected[index].min(group.len());
        selected.extend(group.iter().take(actual).cloned());
        used[index] = actual;
        total_remaining += expected[index].saturating_sub(actual);
    }

    for _ in 0..total_remaining {
        let mut allocated = false;
        for (index, group) in groups.iter().enumerate() {
            if used[index] < group.len() {
                selected.push(group[used[index]].clone());
                used[index] += 1;
                allocated = true;
                break;
            }
        }
        if !allocated {
            break;
        }
    }
    selected
}

/// Quota for VECTOR chunk selection: `max(1, max * groups / 2)`.
///
/// The floor restores parity with WEIGHT, which guarantees one chunk per group.
/// Port of `_vector_chunk_quota`.
pub fn vector_quota(max_related_chunks: usize, group_count: usize) -> usize {
    if max_related_chunks == 0 || group_count == 0 {
        return 0;
    }
    (max_related_chunks * group_count / 2).max(1)
}

/// Cosine-similarity selection over the unique chunks of all groups.
///
/// Returns an empty list when a referenced chunk has no vector or the query
/// vector does not match: the caller must fall back to WEIGHT, exactly as
/// The reference implementation does on a vector/text store mismatch.
pub fn pick_by_vector_similarity(
    groups: &[Vec<String>],
    num_of_chunks: usize,
    context: &VectorContext<'_>,
) -> Vec<String> {
    pick_vectors(groups, num_of_chunks, context, false)
}

/// [`pick_by_vector_similarity`] over a vector map that is known to hold only
/// the best-ranked candidates (`skip_missing`).
///
/// The candidate-scoped snapshot fetches the top chunks of the group union by
/// similarity; a chunk without a vector ranks below every fetched one, so it is
/// skipped instead of aborting the pick. As long as the fetch covers the quota,
/// the result equals the exact pick over the full union.
fn pick_vectors(
    groups: &[Vec<String>],
    num_of_chunks: usize,
    context: &VectorContext<'_>,
    skip_missing: bool,
) -> Vec<String> {
    if groups.is_empty() || num_of_chunks == 0 {
        return Vec::new();
    }
    let mut seen = HashSet::new();
    let mut ids = Vec::new();
    for group in groups {
        for id in group {
            if seen.insert(id.clone()) {
                ids.push(id.clone());
            }
        }
    }
    if ids.is_empty() {
        return Vec::new();
    }

    let mut scored = Vec::with_capacity(ids.len());
    for id in &ids {
        let Some(vector) = context.vectors.get(id) else {
            if skip_missing {
                continue;
            }
            return Vec::new();
        };
        let Some(similarity) = cosine_similarity(context.query, vector) else {
            return Vec::new();
        };
        scored.push((id, similarity));
    }
    // `sort_by` is stable, so equal similarities keep first-occurrence order.
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored
        .into_iter()
        .take(num_of_chunks)
        .map(|(id, _)| id.clone())
        .collect()
}

/// Chunks mentioned by the given entities.
///
/// Deduplication keeps a chunk in the first group that mentions it; within a
/// group, chunks are ordered by total occurrence count. Empty groups are
/// dropped so they do not inflate the polling quota.
pub fn entity_chunk_selection(
    entities: &[Entity],
    max_related_chunks: usize,
    pick: ChunkPick,
    context: Option<&VectorContext<'_>>,
) -> ChunkSelection {
    entity_chunk_selection_with(entities, max_related_chunks, pick, context, false)
}

pub(crate) fn entity_chunk_selection_with(
    entities: &[Entity],
    max_related_chunks: usize,
    pick: ChunkPick,
    context: Option<&VectorContext<'_>>,
    skip_missing: bool,
) -> ChunkSelection {
    let groups: Vec<Vec<String>> = entities
        .iter()
        .filter(|entity| !entity.source_ids.is_empty())
        .map(|entity| entity.source_ids.clone())
        .collect();
    select(groups, max_related_chunks, pick, context, skip_missing)
}

/// Chunks mentioned by the given relations, excluding chunks already selected
/// from entities (the source's relation path de-duplicates against entity chunks).
pub fn relation_chunk_selection(
    relations: &[RelationHit],
    max_related_chunks: usize,
    pick: ChunkPick,
    context: Option<&VectorContext<'_>>,
    exclude: &HashSet<String>,
) -> ChunkSelection {
    relation_chunk_selection_with(relations, max_related_chunks, pick, context, exclude, false)
}

pub(crate) fn relation_chunk_selection_with(
    relations: &[RelationHit],
    max_related_chunks: usize,
    pick: ChunkPick,
    context: Option<&VectorContext<'_>>,
    exclude: &HashSet<String>,
    skip_missing: bool,
) -> ChunkSelection {
    let groups: Vec<Vec<String>> = relations
        .iter()
        .filter(|hit| !hit.relation.source_ids.is_empty())
        .map(|hit| {
            hit.relation
                .source_ids
                .iter()
                .filter(|id| !exclude.contains(*id))
                .cloned()
                .collect()
        })
        .filter(|group: &Vec<String>| !group.is_empty())
        .collect();
    select(groups, max_related_chunks, pick, context, skip_missing)
}

fn select(
    raw_groups: Vec<Vec<String>>,
    max_related_chunks: usize,
    pick: ChunkPick,
    context: Option<&VectorContext<'_>>,
    skip_missing: bool,
) -> ChunkSelection {
    let (groups, frequency) = deduplicate_groups(raw_groups);
    if groups.is_empty() || max_related_chunks == 0 {
        return ChunkSelection {
            frequency,
            ..Default::default()
        };
    }

    if pick == ChunkPick::Vector {
        let quota = vector_quota(max_related_chunks, groups.len());
        if let Some(context) = context {
            let ids = pick_vectors(&groups, quota, context, skip_missing);
            if !ids.is_empty() {
                return ChunkSelection {
                    ids,
                    frequency,
                    method: Some(ChunkPick::Vector),
                };
            }
        }
    }

    ChunkSelection {
        ids: weighted_polling(&groups, max_related_chunks, 1),
        frequency,
        method: Some(ChunkPick::Weighted),
    }
}

fn deduplicate_groups(raw_groups: Vec<Vec<String>>) -> (Vec<Vec<String>>, BTreeMap<String, usize>) {
    let mut frequency: BTreeMap<String, usize> = BTreeMap::new();
    let mut groups = Vec::new();
    for raw in raw_groups {
        let mut kept = Vec::new();
        for id in raw {
            let count = frequency.entry(id.clone()).or_insert(0);
            *count += 1;
            if *count == 1 {
                kept.push(id);
            }
        }
        if !kept.is_empty() {
            groups.push(kept);
        }
    }
    for group in &mut groups {
        group.sort_by(|left, right| {
            frequency
                .get(right)
                .copied()
                .unwrap_or(0)
                .cmp(&frequency.get(left).copied().unwrap_or(0))
        });
    }
    (groups, frequency)
}

/// Where a retrieved chunk came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkSource {
    /// Vector search over chunks (`naive` / `mix`).
    Vector,
    /// Entity-related chunk.
    Entity,
    /// Relation-related chunk.
    Relation,
}

impl ChunkSource {
    /// Lowercase name used in JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vector => "vector",
            Self::Entity => "entity",
            Self::Relation => "relationship",
        }
    }
}

/// A chunk plus its retrieval source.
#[derive(Clone, Debug, PartialEq)]
pub struct RetrievedChunk {
    /// Chunk data.
    pub chunk: Chunk,
    /// Which branch delivered it.
    pub source: ChunkSource,
}

/// Round-robin merge of vector, entity and relation chunks.
///
/// Port of the merge loop in `_merge_all_chunks`: at each index take the vector
/// chunk first, then the entity chunk, then the relation chunk, skipping ids
/// already seen. Chunks without an id are dropped.
pub fn merge_chunks(vector: &[Chunk], entity: &[Chunk], relation: &[Chunk]) -> Vec<RetrievedChunk> {
    let mut merged = Vec::new();
    let mut seen = HashSet::new();
    let max_len = vector.len().max(entity.len()).max(relation.len());
    for index in 0..max_len {
        for (chunks, source) in [
            (vector, ChunkSource::Vector),
            (entity, ChunkSource::Entity),
            (relation, ChunkSource::Relation),
        ] {
            if let Some(chunk) = chunks.get(index) {
                if !chunk.id.is_empty() && seen.insert(chunk.id.clone()) {
                    merged.push(RetrievedChunk {
                        chunk: chunk.clone(),
                        source,
                    });
                }
            }
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group(ids: &[&str]) -> Vec<String> {
        ids.iter().map(|id| id.to_string()).collect()
    }

    #[test]
    fn single_group_takes_the_first_max() {
        let groups = [group(&["a", "b", "c"])];
        assert_eq!(weighted_polling(&groups, 2, 1), vec!["a", "b"]);
    }

    #[test]
    fn quota_decreases_linearly_and_redistributes() {
        let groups = [
            group(&["a1", "a2", "a3", "a4"]),
            group(&["b1"]),
            group(&["c1", "c2"]),
        ];
        // expected = [4, 2.5 -> 2 (half to even), 1]; first round 4 + 1 + 1,
        // the unused b quota and one c quota are redistributed.
        assert_eq!(
            weighted_polling(&groups, 4, 1),
            vec!["a1", "a2", "a3", "a4", "b1", "c1", "c2"]
        );
    }

    #[test]
    fn python_round_halves_go_to_even() {
        assert_eq!(py_round(2.5), 2);
        assert_eq!(py_round(3.5), 4);
        assert_eq!(py_round(2.4), 2);
        assert_eq!(py_round(-2.5), -2);
        assert_eq!(vector_quota(1, 1), 1);
        assert_eq!(vector_quota(5, 2), 5);
        assert_eq!(vector_quota(0, 3), 0);
    }

    #[test]
    fn dedup_keeps_the_first_group_and_counts_every_occurrence() {
        let entities = vec![
            Entity {
                name: "a".into(),
                source_ids: group(&["x", "y"]),
                ..Default::default()
            },
            Entity {
                name: "b".into(),
                source_ids: group(&["y", "z"]),
                ..Default::default()
            },
        ];
        let selection = entity_chunk_selection(&entities, 2, ChunkPick::Weighted, None);
        // Within the first group, `y` occurs in two entities and sorts first.
        assert_eq!(selection.ids, vec!["y", "x", "z"]);
        assert_eq!(selection.frequency.get("y"), Some(&2));
        assert_eq!(selection.method, Some(ChunkPick::Weighted));
    }

    #[test]
    fn vector_selection_sorts_by_similarity() {
        let groups = [group(&["a", "b", "c"])];
        let mut vectors = HashMap::new();
        vectors.insert("a".to_string(), vec![1.0, 0.0]);
        vectors.insert("b".to_string(), vec![0.9, 0.1]);
        vectors.insert("c".to_string(), vec![0.0, 1.0]);
        let query = [1.0, 0.0];
        let context = VectorContext {
            query: &query,
            vectors: &vectors,
        };
        let ids = pick_by_vector_similarity(&groups, 2, &context);
        assert_eq!(ids, vec!["a", "b"]);
    }

    #[test]
    fn missing_vector_aborts_vector_selection() {
        let groups = [group(&["a", "b"])];
        let mut vectors = HashMap::new();
        vectors.insert("a".to_string(), vec![1.0, 0.0]);
        let query = [1.0, 0.0];
        let context = VectorContext {
            query: &query,
            vectors: &vectors,
        };
        assert!(pick_by_vector_similarity(&groups, 1, &context).is_empty());
    }

    #[test]
    fn partial_vectors_rank_the_fetched_subset_and_keep_the_quota() {
        // Two groups, so the VECTOR quota is max(1, 2 * 2 / 2) = 2. Only the
        // best-ranked chunks carry vectors; the rest must not abort the pick.
        let entities = vec![
            Entity {
                name: "a".into(),
                source_ids: group(&["a1", "a2", "a3"]),
                ..Default::default()
            },
            Entity {
                name: "b".into(),
                source_ids: group(&["b1", "b2"]),
                ..Default::default()
            },
        ];
        let mut vectors = HashMap::new();
        vectors.insert("a3".to_string(), vec![1.0, 0.0]);
        vectors.insert("b2".to_string(), vec![0.8, 0.2]);
        let query = [1.0, 0.0];
        let context = VectorContext {
            query: &query,
            vectors: &vectors,
        };
        let exact = entity_chunk_selection(&entities, 2, ChunkPick::Vector, Some(&context));
        assert_eq!(exact.method, Some(ChunkPick::Weighted));
        let partial =
            entity_chunk_selection_with(&entities, 2, ChunkPick::Vector, Some(&context), true);
        assert_eq!(partial.method, Some(ChunkPick::Vector));
        assert_eq!(partial.ids, vec!["a3", "b2"]);
    }

    #[test]
    fn merge_is_round_robin_and_deduplicated() {
        let vector = vec![Chunk {
            id: "v1".into(),
            ..Default::default()
        }];
        let entity = vec![
            Chunk {
                id: "e1".into(),
                ..Default::default()
            },
            Chunk {
                id: "v1".into(),
                ..Default::default()
            },
        ];
        let relation = vec![Chunk {
            id: "r1".into(),
            ..Default::default()
        }];
        let merged = merge_chunks(&vector, &entity, &relation);
        let ids: Vec<_> = merged.iter().map(|c| c.chunk.id.as_str()).collect();
        assert_eq!(ids, vec!["v1", "e1", "r1"]);
    }
}
