//! Reciprocal rank fusion of the vector chunks with the BM25 chunks.
//!
//! A vector finds a passage by meaning but misses an exact token that is rare
//! in the embedding space: a designation such as `N80`, a unit, a number from a
//! table cell. BM25 finds exactly those. The two ranked lists are merged by
//! `Σ 1 / (K + rank)`, so a chunk both lists agree on rises above one only
//! either of them likes, and no score has to be normalised.

use std::collections::HashMap;

use super::select::{ChunkSource, RetrievedChunk};
use super::{ChunkTracking, RetrievalResult};

/// Rank offset of the fusion; 60 is the value the method was published with.
const RRF_K: f64 = 60.0;

struct Entry {
    chunk: RetrievedChunk,
    score: f64,
    position: usize,
}

/// Merge `keyword` (BM25 order) into `result.chunks` (vector and graph order).
///
/// The list keeps its length (or the keyword list's, if that is longer), so the
/// prompt does not grow; chunks the two lists both rank well move up and the
/// worst-ranked ones drop out. A chunk without an id is ignored, as in the
/// round-robin merge. Ties keep the existing order.
pub fn fuse_keyword_hits(result: &mut RetrievalResult, keyword: Vec<RetrievedChunk>) {
    if keyword.is_empty() {
        return;
    }
    let keep = result.chunks.len().max(keyword.len());
    let mut entries: Vec<Entry> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    for (rank, chunk) in result.chunks.drain(..).enumerate() {
        let position = entries.len();
        if !chunk.chunk.id.is_empty() {
            index.insert(chunk.chunk.id.clone(), position);
        }
        entries.push(Entry {
            chunk,
            score: 1.0 / (RRF_K + rank as f64 + 1.0),
            position,
        });
    }
    for (rank, chunk) in keyword.into_iter().enumerate() {
        if chunk.chunk.id.is_empty() {
            continue;
        }
        let score = 1.0 / (RRF_K + rank as f64 + 1.0);
        if let Some(&at) = index.get(&chunk.chunk.id) {
            entries[at].score += score;
            continue;
        }
        let position = entries.len();
        index.insert(chunk.chunk.id.clone(), position);
        result
            .tracking
            .entry(chunk.chunk.id.clone())
            .or_insert(ChunkTracking {
                source: ChunkSource::Vector,
                frequency: 1,
                order: rank + 1,
            });
        entries.push(Entry {
            chunk,
            score,
            position,
        });
    }
    entries.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.position.cmp(&right.position))
    });
    entries.truncate(keep);
    result.chunks = entries.into_iter().map(|entry| entry.chunk).collect();
    let kept: std::collections::HashSet<&str> = result
        .chunks
        .iter()
        .map(|chunk| chunk.chunk.id.as_str())
        .collect();
    result.tracking.retain(|id, _| kept.contains(id.as_str()));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retrieval::Chunk;

    fn chunk(id: &str) -> RetrievedChunk {
        RetrievedChunk {
            chunk: Chunk {
                id: id.into(),
                content: format!("text {id}"),
                ..Chunk::default()
            },
            source: ChunkSource::Vector,
        }
    }

    fn list(ids: &[&str]) -> Vec<RetrievedChunk> {
        ids.iter().map(|id| chunk(id)).collect()
    }

    fn result(ids: &[&str]) -> RetrievalResult {
        let mut out = RetrievalResult {
            chunks: list(ids),
            ..RetrievalResult::default()
        };
        for (index, id) in ids.iter().enumerate() {
            out.tracking.insert(
                (*id).to_string(),
                ChunkTracking {
                    source: ChunkSource::Vector,
                    frequency: 1,
                    order: index + 1,
                },
            );
        }
        out
    }

    fn ids(result: &RetrievalResult) -> Vec<&str> {
        result
            .chunks
            .iter()
            .map(|chunk| chunk.chunk.id.as_str())
            .collect()
    }

    #[test]
    fn no_keyword_hits_leave_the_result_untouched() {
        let mut value = result(&["a", "b", "c"]);
        let before = value.clone();
        fuse_keyword_hits(&mut value, Vec::new());
        assert_eq!(value, before);
    }

    #[test]
    fn a_chunk_only_keywords_find_enters_the_list() {
        // The vector never ranked "n80"; BM25 has it first.
        let mut value = result(&["a", "b", "c", "d"]);
        fuse_keyword_hits(&mut value, list(&["n80"]));
        assert_eq!(value.chunks.len(), 4, "the list does not grow");
        assert_eq!(ids(&value)[..2], ["a", "n80"]);
        assert!(value.tracking.contains_key("n80"));
        assert!(!value.tracking.contains_key("d"), "the dropped chunk");
    }

    #[test]
    fn a_chunk_both_lists_rank_rises() {
        let mut value = result(&["a", "b", "c"]);
        fuse_keyword_hits(&mut value, list(&["c", "x"]));
        assert_eq!(ids(&value), ["c", "a", "b"]);
    }

    #[test]
    fn a_duplicate_is_kept_once() {
        let mut value = result(&["a", "b"]);
        fuse_keyword_hits(&mut value, list(&["b", "a"]));
        assert_eq!(value.chunks.len(), 2);
        // Equal sums: the existing order wins.
        assert_eq!(ids(&value), ["a", "b"]);
    }

    #[test]
    fn a_longer_keyword_list_widens_the_result() {
        let mut value = result(&["a"]);
        fuse_keyword_hits(&mut value, list(&["x", "y", "z"]));
        assert_eq!(value.chunks.len(), 3);
        assert_eq!(ids(&value), ["a", "x", "y"]);
    }

    #[test]
    fn an_empty_vector_result_becomes_the_keyword_order() {
        let mut value = RetrievalResult::default();
        fuse_keyword_hits(&mut value, list(&["x", "y"]));
        assert_eq!(ids(&value), ["x", "y"]);
    }

    #[test]
    fn a_keyword_chunk_without_an_id_is_ignored() {
        let mut value = result(&["a"]);
        fuse_keyword_hits(&mut value, list(&[""]));
        assert_eq!(ids(&value), ["a"]);
    }
}
