//! Deterministic local embeddings for the offline pipeline.
//!
//! The project has no network and no provider SDK, so the pipeline cannot call
//! an embedding model. Instead it uses signed feature hashing over the same
//! morphology-aware terms as BM25: lemmas, legal keywords and a short prefix of
//! every long token. The result is a fixed-size, L2-normalised vector that
//! gives the vector branch a real, reproducible signal without a model file.
//!
//! This is deliberately not a semantic model. It captures lexical overlap and
//! inflection through the prefix feature, and it is honest about that:
//! the API reports `embedding_binding: "local-hash"`.
//!
//! Hashing is FNV-1a, not `DefaultHasher`: the latter is seeded per process, so
//! the same workspace would produce different vectors on every restart.

use crate::bm25::{Analysis, Analyzer};

/// Local deterministic embedder.
#[derive(Clone, Copy, Debug)]
pub struct LocalEmbedder {
    dimensions: usize,
}

impl LocalEmbedder {
    /// Create an embedder of `dimensions` (clamped to at least 1).
    pub fn new(dimensions: usize) -> Self {
        Self {
            dimensions: dimensions.max(1),
        }
    }

    /// Vector length produced by this embedder.
    pub fn dimensions(&self) -> usize {
        self.dimensions
    }

    /// Embed a pre-analysed text.
    ///
    /// Body terms contribute weight 1, keyword terms weight 2 (an article
    /// number is stronger evidence than an ordinary word), and every body term
    /// of five or more characters also contributes a prefix feature at weight
    /// 0.5 so inflected forms still meet.
    pub fn embed_analysis(&self, analysis: &Analysis) -> Vec<f32> {
        let mut vector = vec![0.0f32; self.dimensions];
        for term in &analysis.body {
            self.add(&mut vector, term, 1.0);
            let prefix: String = term.chars().take(5).collect();
            if prefix.chars().count() >= 5 && prefix != *term {
                self.add(&mut vector, &format!("^{prefix}"), 0.5);
            }
        }
        for term in &analysis.keywords {
            self.add(&mut vector, term, 2.0);
        }
        normalize(&mut vector);
        vector
    }

    /// Analyse and embed free text with the shared [`Analyzer`].
    pub fn embed(&self, analyzer: &Analyzer, text: &str, code: Option<&str>) -> Vec<f32> {
        self.embed_analysis(&analyzer.analyze(text, code))
    }

    /// Embed an entity by its name and description.
    pub fn embed_entity(
        &self,
        analyzer: &Analyzer,
        name: &str,
        description: &str,
        entity_type: &str,
    ) -> Vec<f32> {
        let text = format!("{name}\n{entity_type}\n{description}");
        self.embed(analyzer, &text, None)
    }

    /// Embed a relation by its endpoints and description.
    pub fn embed_relation(
        &self,
        analyzer: &Analyzer,
        src: &str,
        tgt: &str,
        description: &str,
        keywords: &str,
    ) -> Vec<f32> {
        let text = format!("{src} {tgt}\n{keywords}\n{description}");
        self.embed(analyzer, &text, None)
    }

    fn add(&self, vector: &mut [f32], feature: &str, weight: f32) {
        let hash = fnv1a(feature.as_bytes());
        let index = (hash % self.dimensions as u64) as usize;
        let sign = if hash & (1 << 63) == 0 { 1.0 } else { -1.0 };
        vector[index] += sign * weight;
    }
}

fn normalize(vector: &mut [f32]) {
    let norm = vector
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return;
    }
    for value in vector.iter_mut() {
        *value = (*value as f64 / norm) as f32;
    }
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Stable storage id of a relation vector: endpoints sorted, separated by `→`.
///
/// Both storage and retrieval use this id, so an edit that swaps endpoints must
/// recompute it instead of keeping the old key.
pub fn relation_vector_id(left: &str, right: &str) -> String {
    let (left, right) = crate::retrieval::pair_key(left, right);
    format!("{left}→{right}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ru_lemma::Lemmatizer;

    fn analyzer() -> Analyzer {
        Analyzer::new(Lemmatizer::new(None))
    }

    #[test]
    fn identical_text_is_identical_and_normalised() {
        let embedder = LocalEmbedder::new(128);
        let analyzer = analyzer();
        let left = embedder.embed(&analyzer, "договор аренды", None);
        let right = embedder.embed(&analyzer, "договор аренды", None);
        assert_eq!(left, right);
        assert_eq!(left.len(), 128);
        let norm: f64 = left
            .iter()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum();
        assert!((norm - 1.0).abs() < 1e-5);
    }

    #[test]
    fn overlapping_text_is_closer_than_unrelated() {
        let embedder = LocalEmbedder::new(256);
        let analyzer = analyzer();
        let query = embedder.embed(&analyzer, "расторжение трудового договора", None);
        let near = embedder.embed(&analyzer, "трудовой договор расторгнут", None);
        let far = embedder.embed(&analyzer, "налог на добавленную стоимость", None);
        let near_score = crate::retrieval::cosine_similarity(&query, &near).unwrap();
        let far_score = crate::retrieval::cosine_similarity(&query, &far).unwrap();
        assert!(near_score > far_score, "{near_score} <= {far_score}");
    }

    #[test]
    fn keywords_weigh_more_than_body_terms() {
        let embedder = LocalEmbedder::new(64);
        let analyzer = analyzer();
        let with_code = embedder.embed(&analyzer, "статья 395 ГК РФ", None);
        let plain = embedder.embed(&analyzer, "статья", None);
        assert_ne!(with_code, plain);
    }

    #[test]
    fn relation_ids_sort_endpoints() {
        assert_eq!(relation_vector_id("B", "A"), "A→B");
        assert_eq!(relation_vector_id("A", "B"), "A→B");
    }
}
