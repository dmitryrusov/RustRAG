//! Optional reranking of merged retrieval chunks.
//!
//! Retrieval produces a round-robin merge; a reranker reorders that fixed
//! candidate set by relevance to the question. It never adds or invents chunks:
//! a provider failure or a malformed answer leaves the original order in place,
//! and `min_score` only drops candidates that the provider scored below the
//! threshold.
//!
//! Protocols:
//!
//! | Kind | Request | Response |
//! |---|---|---|
//! | Cohere | `{model, query, documents, top_n}` at `POST /v2/rerank` | `results[].relevance_score` |
//! | Jina | same shape at `POST /v1/rerank` | `results[].relevance_score` |
//! | Ali | `{model, input:{query,documents}, parameters}` | `output.results[]` |
//! | Generic | Cohere shape at any endpoint (vLLM, TEI, Infinity) | `results[]` |
//!
//! [Cohere Rerank 4](https://cohere.com/blog/rerank-4) and Jina v3 lead the
//! managed multilingual rerankers in 2026 reviews. The generic shape also
//! reaches vLLM/TEI deployments, so the choice is a config value rather than a
//! code path.

use std::fmt;
use std::time::Duration;

use serde_json::{json, Value};

use crate::error::{Error, Result};
use crate::retrieval::RetrievalResult;

/// Largest candidate set sent to a reranker in one request.
pub const MAX_DOCUMENTS: usize = 256;

/// Which request/response shape to use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RerankKind {
    /// Cohere `POST /v2/rerank`.
    #[default]
    Cohere,
    /// Jina `POST /v1/rerank`.
    Jina,
    /// Alibaba DashScope text-rerank.
    Ali,
    /// Cohere-compatible endpoint (vLLM, TEI, Infinity).
    Generic,
}

impl RerankKind {
    /// Parse `RUSTRAG_RERANK_KIND` / `--rerank-kind`.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "cohere" => Some(Self::Cohere),
            "jina" => Some(Self::Jina),
            "ali" | "aliyun" | "dashscope" => Some(Self::Ali),
            "generic" | "vllm" | "tei" | "infinity" => Some(Self::Generic),
            _ => None,
        }
    }

    /// Stable name used in reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cohere => "cohere",
            Self::Jina => "jina",
            Self::Ali => "ali",
            Self::Generic => "generic",
        }
    }
}

/// Reranker endpoint and policy.
#[derive(Clone)]
pub struct RerankConfig {
    /// Full endpoint URL (`https://api.cohere.com/v2/rerank`, …).
    pub endpoint: String,
    /// Provider model name.
    pub model: String,
    /// Request/response shape.
    pub kind: RerankKind,
    /// Per-request timeout.
    pub timeout: Duration,
    /// Optional bearer token (`RUSTRAG_RERANK_API_KEY`).
    pub api_key: Option<String>,
    /// Drop chunks scored below this value (`0.0` keeps all).
    pub min_score: f64,
}

impl fmt::Debug for RerankConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RerankConfig")
            .field("endpoint", &self.endpoint)
            .field("model", &self.model)
            .field("kind", &self.kind)
            .field("timeout", &self.timeout)
            .field("min_score", &self.min_score)
            .field("api_key", &self.api_key.as_ref().map(|_| "***"))
            .finish()
    }
}

impl RerankConfig {
    /// Read `RUSTRAG_RERANK_URL`, `RUSTRAG_RERANK_MODEL`, `RUSTRAG_RERANK_KIND`,
    /// `RUSTRAG_RERANK_TIMEOUT`, `RUSTRAG_RERANK_MIN_SCORE` and
    /// `RUSTRAG_RERANK_API_KEY`.
    ///
    /// Returns `None` unless both the endpoint and the model are present.
    pub fn from_env() -> Option<Self> {
        let endpoint = std::env::var("RUSTRAG_RERANK_URL").ok()?;
        let model = std::env::var("RUSTRAG_RERANK_MODEL").ok()?;
        if endpoint.trim().is_empty() || model.trim().is_empty() {
            return None;
        }
        let mut config = Self {
            endpoint: endpoint.trim().to_string(),
            model: model.trim().to_string(),
            kind: RerankKind::default(),
            timeout: Duration::from_secs(30),
            api_key: std::env::var("RUSTRAG_RERANK_API_KEY")
                .ok()
                .filter(|key| !key.trim().is_empty()),
            min_score: 0.0,
        };
        if let Ok(kind) = std::env::var("RUSTRAG_RERANK_KIND") {
            if let Some(kind) = RerankKind::parse(&kind) {
                config.kind = kind;
            }
        }
        if let Ok(seconds) = std::env::var("RUSTRAG_RERANK_TIMEOUT") {
            if let Ok(seconds) = seconds.parse::<u64>() {
                config.timeout = Duration::from_secs(seconds.clamp(1, 600));
            }
        }
        if let Ok(score) = std::env::var("RUSTRAG_RERANK_MIN_SCORE") {
            if let Ok(score) = score.parse::<f64>() {
                config.min_score = score;
            }
        }
        Some(config)
    }
}

/// HTTP client for one rerank provider.
pub struct Reranker {
    config: RerankConfig,
    client: reqwest::Client,
}

impl Reranker {
    /// Build a client from the configuration.
    ///
    /// # Errors
    ///
    /// The HTTP client cannot be constructed.
    pub fn new(config: RerankConfig) -> Result<Self> {
        let client = reqwest::Client::builder()
            .timeout(config.timeout)
            .build()
            .map_err(|error| Error::Message(format!("cannot build the rerank client: {error}")))?;
        Ok(Self { config, client })
    }

    /// Provider configuration.
    pub fn config(&self) -> &RerankConfig {
        &self.config
    }

    /// Score documents against `query`, in input order.
    ///
    /// # Errors
    ///
    /// Network failures, a non-success status, or a response without the
    /// expected `results` array. The caller keeps the original order on error.
    pub async fn rerank(&self, query: &str, documents: &[&str]) -> Result<Vec<f64>> {
        let documents: Vec<&str> = documents.iter().copied().take(MAX_DOCUMENTS).collect();
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let body = match self.config.kind {
            RerankKind::Ali => json!({
                "model": self.config.model,
                "input": {
                    "query": query,
                    "documents": documents,
                },
                "parameters": {
                    "return_documents": false,
                    "top_n": documents.len(),
                }
            }),
            RerankKind::Cohere | RerankKind::Jina | RerankKind::Generic => json!({
                "model": self.config.model,
                "query": query,
                "documents": documents,
                "top_n": documents.len(),
                "return_documents": false,
            }),
        };
        let mut request = self.client.post(&self.config.endpoint).json(&body);
        if let Some(key) = &self.config.api_key {
            request = request.bearer_auth(key);
        }
        let response = request
            .send()
            .await
            .map_err(|error| Error::Message(format!("rerank request failed: {error}")))?;
        let status = response.status();
        if !status.is_success() {
            let detail = response
                .text()
                .await
                .unwrap_or_default()
                .chars()
                .take(300)
                .collect::<String>();
            return Err(Error::Message(format!(
                "rerank provider answered {status}: {detail}"
            )));
        }
        let value: Value = response
            .json()
            .await
            .map_err(|error| Error::Message(format!("rerank response is not JSON: {error}")))?;
        let results = value
            .pointer("/output/results")
            .or_else(|| value.get("results"))
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Message("rerank response has no results".into()))?;
        let mut scores = vec![f64::NAN; documents.len()];
        for result in results {
            let index = result
                .get("index")
                .and_then(Value::as_u64)
                .map(|index| index as usize);
            let score = result
                .get("relevance_score")
                .or_else(|| result.get("score"))
                .and_then(Value::as_f64);
            if let (Some(index), Some(score)) = (index, score) {
                if index < scores.len() {
                    scores[index] = score;
                }
            }
        }
        if scores.iter().any(|score| score.is_nan()) {
            return Err(Error::Message(
                "rerank response did not score every document".into(),
            ));
        }
        Ok(scores)
    }
}

impl fmt::Debug for Reranker {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Reranker")
            .field("config", &self.config)
            .finish()
    }
}

/// Reorder `result.chunks` by reranker scores and keep at most `keep`.
///
/// Sorting is stable on ties (original order wins) and `min_score` drops
/// low-relevance candidates. `tracking` is pruned to the chunks that survive.
///
/// `scores` cover the first chunks, in order: a provider takes at most
/// [`MAX_DOCUMENTS`] documents per call. Chunks past the scored ones were never
/// judged, so they keep their order and follow the scored ones.
pub fn apply(result: &mut RetrievalResult, scores: &[f64], keep: usize, min_score: f64) {
    if scores.len() > result.chunks.len() {
        return;
    }
    let mut ranked: Vec<(usize, f64)> = scores.iter().copied().enumerate().collect();
    ranked.retain(|(_, score)| score.is_finite() && *score >= min_score);
    ranked.sort_by(|(left_index, left), (right_index, right)| {
        right
            .partial_cmp(left)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left_index.cmp(right_index))
    });
    ranked.extend((scores.len()..result.chunks.len()).map(|index| (index, f64::NEG_INFINITY)));
    ranked.truncate(keep.max(1));
    let mut chunks = Vec::with_capacity(ranked.len());
    for (index, _) in &ranked {
        if let Some(chunk) = result.chunks.get(*index) {
            chunks.push(chunk.clone());
        }
    }
    let kept: std::collections::HashSet<String> =
        chunks.iter().map(|chunk| chunk.chunk.id.clone()).collect();
    result.tracking.retain(|id, _| kept.contains(id));
    result.chunks = chunks;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retrieval::{Chunk, ChunkSource, RetrievedChunk};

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

    fn result(ids: &[&str]) -> RetrievalResult {
        let mut out = RetrievalResult {
            chunks: ids.iter().map(|id| chunk(id)).collect(),
            ..RetrievalResult::default()
        };
        for (index, id) in ids.iter().enumerate() {
            out.tracking.insert(
                (*id).to_string(),
                crate::retrieval::ChunkTracking {
                    source: ChunkSource::Vector,
                    frequency: 1,
                    order: index + 1,
                },
            );
        }
        out
    }

    #[test]
    fn scores_reorder_and_ties_keep_original_order() {
        let mut value = result(&["a", "b", "c"]);
        apply(&mut value, &[0.2, 0.9, 0.9], 3, 0.0);
        let ids: Vec<&str> = value
            .chunks
            .iter()
            .map(|chunk| chunk.chunk.id.as_str())
            .collect();
        assert_eq!(ids, vec!["b", "c", "a"]);
        assert!(value.tracking.contains_key("a"));
    }

    #[test]
    fn min_score_and_keep_drop_candidates() {
        let mut value = result(&["a", "b", "c", "d"]);
        apply(&mut value, &[0.1, 0.8, 0.05, 0.6], 2, 0.2);
        let ids: Vec<&str> = value
            .chunks
            .iter()
            .map(|chunk| chunk.chunk.id.as_str())
            .collect();
        assert_eq!(ids, vec!["b", "d"]);
        assert_eq!(value.tracking.len(), 2);
    }

    #[test]
    fn chunks_past_the_scored_window_follow_in_order() {
        let ids: Vec<String> = (0..MAX_DOCUMENTS + 4)
            .map(|index| format!("c{index}"))
            .collect();
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        let mut scores = vec![0.1; MAX_DOCUMENTS];
        scores[MAX_DOCUMENTS - 1] = 0.9;
        let mut value = result(&refs);
        apply(&mut value, &scores, MAX_DOCUMENTS + 4, 0.0);
        assert_eq!(value.chunks.len(), MAX_DOCUMENTS + 4);
        assert_eq!(value.chunks[0].chunk.id, format!("c{}", MAX_DOCUMENTS - 1));
        assert_eq!(value.chunks[1].chunk.id, "c0");
        let tail: Vec<&str> = value.chunks[MAX_DOCUMENTS..]
            .iter()
            .map(|chunk| chunk.chunk.id.as_str())
            .collect();
        assert_eq!(
            tail,
            [
                format!("c{}", MAX_DOCUMENTS),
                format!("c{}", MAX_DOCUMENTS + 1),
                format!("c{}", MAX_DOCUMENTS + 2),
                format!("c{}", MAX_DOCUMENTS + 3)
            ]
        );
        // More scores than chunks cannot be matched and are ignored.
        let mut value = result(&["a"]);
        apply(&mut value, &[0.1, 0.9], 1, 0.0);
        assert_eq!(value.chunks[0].chunk.id, "a");
    }
}
