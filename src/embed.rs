//! Optional embedding provider (OpenAI-compatible or native Ollama).
//!
//! The local `LocalEmbedder` stays the offline default. When a provider is
//! configured, indexing and querying must use it on **both** sides: a workspace
//! whose vectors came from one model cannot be queried with another. The
//! dimension is taken from the provider's first response and recorded in the
//! pipeline metadata; a mismatch with an existing workspace is an error, not a
//! silent mixed collection.
//!
//! | Kind | Endpoint | Request | Response |
//! |---|---|---|---|
//! | OpenAI-compatible (`openai`, `jina`, `voyage`, `cohere`, …) | `…/embeddings` | `{model, input:[…]}` | `data[].embedding` |
//! | Ollama | `…/api/embed` | `{model, input:[…]}` | `embeddings[][]` |
//! | Azure OpenAI | resource base or `…/embeddings` | `{input:[…]}`, `api-key` | `data[].embedding` |
//!
//! `jina`, `voyage`/`voyageai`, `cohere`, `mistral` and `deepinfra` are aliases
//! for the OpenAI kind: they speak the same `/embeddings` request with Bearer
//! auth, so the operator supplies the provider's full endpoint
//! (`https://api.jina.ai/v1`, `https://api.voyageai.com/v1`). Do not fork the
//! request shape per provider.
//!
//! Azure accepts either a resource base (`https://res.openai.azure.com`) or a
//! full embeddings URL. A base expands to
//! `/openai/deployments/{model}/embeddings?api-version=2024-10-21`; an existing
//! query keeps its own parameters and gains `api-version` only when missing.
//! The deployment selects the model, so the body has no `model` field, and auth
//! is the `api-key` header, never Bearer.
//!
//! Batching (`RUSTRAG_EMBEDDING_BATCH`, 64 by default), retries on 429/5xx and a
//! timeout are shared by all kinds. The API key comes only from
//! `RUSTRAG_EMBEDDING_API_KEY` and is hidden by the manual `Debug`; it never
//! travels in the URL or an error message.

use std::fmt;
use std::time::Duration;

use serde_json::{json, Value};

use crate::error::{Error, Result};

/// Which embedding API to call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EmbedKind {
    /// OpenAI-compatible `/embeddings`.
    ///
    /// Also selected by the `jina`, `voyage`, `voyageai`, `cohere`, `mistral`
    /// and `deepinfra` aliases: those providers accept the same request and
    /// Bearer auth, so the operator only has to supply the full endpoint.
    #[default]
    OpenAi,
    /// Native Ollama `/api/embed`.
    Ollama,
    /// Azure OpenAI embeddings (deployment path, `api-key` header).
    Azure,
}

impl EmbedKind {
    /// Parse `RUSTRAG_EMBEDDING_KIND` / `--embedding-kind`.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "openai" | "openai-compatible" | "vllm" | "tei" => Some(Self::OpenAi),
            // OpenAI-compatible vendors: same `/embeddings` request and Bearer
            // auth, different host. The endpoint must be the full base URL.
            "jina" | "voyage" | "voyageai" | "cohere" | "mistral" | "deepinfra" => {
                Some(Self::OpenAi)
            }
            "ollama" => Some(Self::Ollama),
            "azure" | "azure-openai" => Some(Self::Azure),
            _ => None,
        }
    }

    /// Stable name used in reports and `meta.json`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Ollama => "ollama",
            Self::Azure => "azure",
        }
    }
}

/// Provider endpoint and batching policy.
#[derive(Clone)]
pub struct EmbeddingConfig {
    /// Base URL or full endpoint.
    pub endpoint: String,
    /// Provider model name.
    pub model: String,
    /// Protocol.
    pub kind: EmbedKind,
    /// Per-request timeout.
    pub timeout: Duration,
    /// Texts per request.
    pub batch_size: usize,
    /// Optional bearer token.
    pub api_key: Option<String>,
    /// Expected dimension, when the operator knows it.
    pub dimensions: Option<usize>,
}

impl fmt::Debug for EmbeddingConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EmbeddingConfig")
            .field("endpoint", &self.endpoint)
            .field("model", &self.model)
            .field("kind", &self.kind)
            .field("timeout", &self.timeout)
            .field("batch_size", &self.batch_size)
            .field("dimensions", &self.dimensions)
            .field("api_key", &self.api_key.as_ref().map(|_| "***"))
            .finish()
    }
}

impl EmbeddingConfig {
    /// Read `RUSTRAG_EMBEDDING_URL`, `RUSTRAG_EMBEDDING_MODEL`,
    /// `RUSTRAG_EMBEDDING_KIND`, `RUSTRAG_EMBEDDING_TIMEOUT`,
    /// `RUSTRAG_EMBEDDING_BATCH`, `RUSTRAG_EMBEDDING_DIM` and
    /// `RUSTRAG_EMBEDDING_API_KEY`.
    ///
    /// Returns `None` unless both the URL and the model are present.
    pub fn from_env() -> Option<Self> {
        let endpoint = std::env::var("RUSTRAG_EMBEDDING_URL").ok()?;
        let model = std::env::var("RUSTRAG_EMBEDDING_MODEL").ok()?;
        if endpoint.trim().is_empty() || model.trim().is_empty() {
            return None;
        }
        let mut config = Self {
            endpoint: endpoint.trim().to_string(),
            model: model.trim().to_string(),
            kind: EmbedKind::default(),
            timeout: Duration::from_secs(120),
            batch_size: 64,
            api_key: std::env::var("RUSTRAG_EMBEDDING_API_KEY")
                .ok()
                .filter(|key| !key.trim().is_empty()),
            dimensions: None,
        };
        if let Ok(kind) = std::env::var("RUSTRAG_EMBEDDING_KIND") {
            if let Some(kind) = EmbedKind::parse(&kind) {
                config.kind = kind;
            }
        }
        if let Ok(seconds) = std::env::var("RUSTRAG_EMBEDDING_TIMEOUT") {
            if let Ok(seconds) = seconds.parse::<u64>() {
                config.timeout = Duration::from_secs(seconds.clamp(1, 3600));
            }
        }
        if let Ok(batch) = std::env::var("RUSTRAG_EMBEDDING_BATCH") {
            if let Ok(batch) = batch.parse::<usize>() {
                config.batch_size = batch.clamp(1, 512);
            }
        }
        if let Ok(dimensions) = std::env::var("RUSTRAG_EMBEDDING_DIM") {
            if let Ok(dimensions) = dimensions.parse::<usize>() {
                config.dimensions = Some(dimensions.max(1));
            }
        }
        Some(config)
    }

    /// Full endpoint for the selected protocol.
    pub fn resolved_endpoint(&self) -> String {
        let base = self.endpoint.trim_end_matches('/');
        match self.kind {
            EmbedKind::OpenAi => {
                if base.ends_with("/embeddings") {
                    base.to_string()
                } else {
                    format!("{base}/embeddings")
                }
            }
            EmbedKind::Ollama => {
                if base.ends_with("/api/embed") {
                    base.to_string()
                } else {
                    format!("{base}/api/embed")
                }
            }
            EmbedKind::Azure => resolve_azure_endpoint(base, self.model.trim()),
        }
    }
}

/// Azure OpenAI API version used when the operator does not name one.
const AZURE_API_VERSION: &str = "2024-10-21";

/// Expand a resource base or keep a full Azure embeddings URL.
///
/// The `model` is the deployment name, so it belongs in the path rather than
/// in the request body.
fn resolve_azure_endpoint(base: &str, model: &str) -> String {
    let (path, query) = match base.split_once('?') {
        Some((path, query)) => (path.trim_end_matches('/'), Some(query)),
        None => (base, None),
    };
    let path = if path.ends_with("/embeddings") {
        path.to_string()
    } else {
        format!("{path}/openai/deployments/{model}/embeddings")
    };
    let has_version = query
        .map(|query| {
            query
                .split('&')
                .any(|pair| pair.split('=').next() == Some("api-version"))
        })
        .unwrap_or(false);
    match query {
        Some(query) if has_version => format!("{path}?{query}"),
        Some("") | None => format!("{path}?api-version={AZURE_API_VERSION}"),
        Some(query) => format!("{path}?{query}&api-version={AZURE_API_VERSION}"),
    }
}

/// HTTP client for one embedding provider.
pub struct EmbeddingClient {
    config: EmbeddingConfig,
    client: reqwest::Client,
}

impl EmbeddingClient {
    /// Build a client.
    ///
    /// # Errors
    ///
    /// The HTTP client cannot be constructed.
    pub fn new(config: EmbeddingConfig) -> Result<Self> {
        let client = reqwest::Client::builder()
            .timeout(config.timeout)
            .build()
            .map_err(|error| {
                Error::Message(format!("cannot build the embedding client: {error}"))
            })?;
        Ok(Self { config, client })
    }

    /// Provider configuration.
    pub fn config(&self) -> &EmbeddingConfig {
        &self.config
    }

    /// Embed texts, preserving input order.
    ///
    /// # Errors
    ///
    /// Network failures, non-success statuses, malformed responses, or vectors
    /// of inconsistent length/order.
    pub async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(texts.len());
        for batch in texts.chunks(self.config.batch_size.max(1)) {
            out.extend(self.embed_batch(batch).await?);
        }
        if out.len() != texts.len() {
            return Err(Error::Message(format!(
                "embedding provider returned {} vectors for {} inputs",
                out.len(),
                texts.len()
            )));
        }
        let dimension = out.first().map(Vec::len).unwrap_or(0);
        if out.iter().any(|vector| vector.len() != dimension) {
            return Err(Error::Message(
                "embedding provider returned inconsistent dimensions".into(),
            ));
        }
        if dimension == 0 {
            return Err(Error::Message(
                "embedding provider returned an empty vector".into(),
            ));
        }
        if let Some(expected) = self.config.dimensions {
            if expected != dimension {
                return Err(Error::Message(format!(
                    "embedding dimension {dimension} does not match RUSTRAG_EMBEDDING_DIM={expected}"
                )));
            }
        }
        Ok(out)
    }

    async fn embed_batch(&self, batch: &[String]) -> Result<Vec<Vec<f32>>> {
        // Azure selects the model through the deployment path, so the body has
        // no `model` field there.
        let body = if self.config.kind == EmbedKind::Azure {
            json!({ "input": batch })
        } else {
            json!({ "model": self.config.model, "input": batch })
        };
        let mut last_error = String::new();
        for attempt in 0..3u32 {
            if attempt > 0 {
                tokio::time::sleep(Duration::from_millis(250 * u64::from(attempt))).await;
            }
            let mut request = self
                .client
                .post(self.config.resolved_endpoint())
                .json(&body);
            if let Some(key) = &self.config.api_key {
                request = match self.config.kind {
                    EmbedKind::Azure => request.header("api-key", key),
                    EmbedKind::OpenAi | EmbedKind::Ollama => request.bearer_auth(key),
                };
            }
            let response = match request.send().await {
                Ok(response) => response,
                Err(error) => {
                    last_error = format!("embedding transport error: {error}");
                    continue;
                }
            };
            let status = response.status();
            if !status.is_success() {
                let detail = response
                    .text()
                    .await
                    .unwrap_or_default()
                    .chars()
                    .take(300)
                    .collect::<String>();
                last_error = format!("embedding provider answered {status}: {detail}");
                if status.as_u16() == 429 || status.is_server_error() {
                    continue;
                }
                return Err(Error::Message(last_error));
            }
            let value: Value = response.json().await.map_err(|error| {
                Error::Message(format!("embedding response is not JSON: {error}"))
            })?;
            return match self.config.kind {
                EmbedKind::OpenAi | EmbedKind::Azure => parse_openai(&value, batch.len()),
                EmbedKind::Ollama => parse_ollama(&value, batch.len()),
            };
        }
        Err(Error::Message(last_error))
    }
}

impl fmt::Debug for EmbeddingClient {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EmbeddingClient")
            .field("config", &self.config)
            .finish()
    }
}

fn parse_openai(value: &Value, expected: usize) -> Result<Vec<Vec<f32>>> {
    let data = value
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::Message("embedding response has no data".into()))?;
    let mut out: Vec<Option<Vec<f32>>> = vec![None; expected];
    for item in data {
        let index = item
            .get("index")
            .and_then(Value::as_u64)
            .map(|index| index as usize)
            .unwrap_or(0);
        let Some(vector) = item.get("embedding").and_then(Value::as_array) else {
            return Err(Error::Message("embedding item has no vector".into()));
        };
        let vector = vector
            .iter()
            .map(|value| value.as_f64().map(|value| value as f32))
            .collect::<Option<Vec<f32>>>()
            .ok_or_else(|| Error::Message("embedding vector contains a non-number".into()))?;
        if index >= out.len() {
            return Err(Error::Message("embedding index is out of range".into()));
        }
        out[index] = Some(vector);
    }
    out.into_iter()
        .map(|vector| {
            vector.ok_or_else(|| Error::Message("embedding response is incomplete".into()))
        })
        .collect()
}

fn parse_ollama(value: &Value, expected: usize) -> Result<Vec<Vec<f32>>> {
    let vectors: Vec<&Value> = match (
        value.get("embeddings").and_then(Value::as_array),
        value.get("embedding"),
    ) {
        (Some(list), _) => list.iter().collect(),
        (None, Some(single)) => vec![single],
        _ => return Err(Error::Message("Ollama response has no embeddings".into())),
    };
    if vectors.len() != expected {
        return Err(Error::Message(format!(
            "Ollama returned {} embeddings for {expected} inputs",
            vectors.len()
        )));
    }
    vectors
        .iter()
        .map(|vector| {
            vector
                .as_array()
                .ok_or_else(|| Error::Message("Ollama embedding is not an array".into()))?
                .iter()
                .map(|value| value.as_f64().map(|value| value as f32))
                .collect::<Option<Vec<f32>>>()
                .ok_or_else(|| Error::Message("Ollama vector contains a non-number".into()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_hides_the_key_and_resolves_the_endpoint() {
        let config = EmbeddingConfig {
            endpoint: "http://127.0.0.1:8080/v1".into(),
            model: "frida".into(),
            kind: EmbedKind::OpenAi,
            timeout: Duration::from_secs(10),
            batch_size: 8,
            api_key: Some("secret".into()),
            dimensions: Some(2048),
        };
        let debug = format!("{config:?}");
        assert!(!debug.contains("secret"));
        assert!(debug.contains("***"));
        assert_eq!(
            config.resolved_endpoint(),
            "http://127.0.0.1:8080/v1/embeddings"
        );
        let ollama = EmbeddingConfig {
            kind: EmbedKind::Ollama,
            endpoint: "http://127.0.0.1:11434".into(),
            ..config
        };
        assert_eq!(
            ollama.resolved_endpoint(),
            "http://127.0.0.1:11434/api/embed"
        );
    }

    #[test]
    fn openai_shapes_are_read_in_index_order() {
        let value = json!({"data": [
            {"index": 1, "embedding": [0.0, 1.0]},
            {"index": 0, "embedding": [1.0, 0.0]}
        ]});
        let vectors = parse_openai(&value, 2).unwrap();
        assert_eq!(vectors, vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
        assert!(parse_openai(&json!({"data": [{"index": 0, "embedding": [1.0]}]}), 2).is_err());
    }

    #[test]
    fn ollama_shapes_are_read() {
        let value = json!({"embeddings": [[1.0, 0.0], [0.0, 1.0]]});
        assert_eq!(
            parse_ollama(&value, 2).unwrap(),
            vec![vec![1.0, 0.0], vec![0.0, 1.0]]
        );
        let single = json!({"embedding": [1.0, 0.0]});
        assert_eq!(parse_ollama(&single, 1).unwrap(), vec![vec![1.0, 0.0]]);
    }

    fn config(endpoint: impl Into<String>, kind: EmbedKind) -> EmbeddingConfig {
        EmbeddingConfig {
            endpoint: endpoint.into(),
            model: "deploy-name".into(),
            kind,
            timeout: Duration::from_secs(5),
            batch_size: 8,
            api_key: Some("secret-key".into()),
            dimensions: Some(2),
        }
    }

    #[test]
    fn aliases_map_to_the_provider_kind() {
        for alias in ["azure", "Azure", "azure-openai"] {
            assert_eq!(EmbedKind::parse(alias), Some(EmbedKind::Azure), "{alias}");
        }
        for alias in [
            "openai",
            "openai-compatible",
            "vllm",
            "tei",
            "jina",
            "voyage",
            "voyageai",
            "cohere",
            "mistral",
            "deepinfra",
        ] {
            assert_eq!(EmbedKind::parse(alias), Some(EmbedKind::OpenAi), "{alias}");
        }
        assert_eq!(EmbedKind::parse("ollama"), Some(EmbedKind::Ollama));
        assert_eq!(EmbedKind::parse("unknown"), None);
        assert_eq!(EmbedKind::Azure.as_str(), "azure");
    }

    #[test]
    fn resolved_endpoint_handles_full_urls_and_queries() {
        let openai = config("https://api.jina.ai/v1", EmbedKind::OpenAi);
        assert_eq!(
            openai.resolved_endpoint(),
            "https://api.jina.ai/v1/embeddings"
        );
        let openai_full = config("https://api.voyageai.com/v1/embeddings", EmbedKind::OpenAi);
        assert_eq!(
            openai_full.resolved_endpoint(),
            "https://api.voyageai.com/v1/embeddings"
        );
        let ollama_full = EmbeddingConfig {
            model: "frida".into(),
            endpoint: "http://127.0.0.1:11434/api/embed".into(),
            kind: EmbedKind::Ollama,
            ..openai.clone()
        };
        assert_eq!(
            ollama_full.resolved_endpoint(),
            "http://127.0.0.1:11434/api/embed"
        );

        let azure_base = config("https://res.openai.azure.com/", EmbedKind::Azure);
        assert_eq!(
            azure_base.resolved_endpoint(),
            "https://res.openai.azure.com/openai/deployments/deploy-name/embeddings?api-version=2024-10-21"
        );

        let azure_full = config(
            "https://res.openai.azure.com/openai/deployments/other/embeddings",
            EmbedKind::Azure,
        );
        assert_eq!(
            azure_full.resolved_endpoint(),
            "https://res.openai.azure.com/openai/deployments/other/embeddings?api-version=2024-10-21"
        );

        let azure_query = config(
            "https://res.openai.azure.com/openai/deployments/other/embeddings?api-version=2024-06-01",
            EmbedKind::Azure,
        );
        assert_eq!(
            azure_query.resolved_endpoint(),
            "https://res.openai.azure.com/openai/deployments/other/embeddings?api-version=2024-06-01"
        );

        let azure_base_query = config(
            "https://res.openai.azure.com?api-version=2024-06-01",
            EmbedKind::Azure,
        );
        assert_eq!(
            azure_base_query.resolved_endpoint(),
            "https://res.openai.azure.com/openai/deployments/deploy-name/embeddings?api-version=2024-06-01"
        );

        let azure_extra_query = config(
            "https://res.openai.azure.com/openai/deployments/other/embeddings?x=1",
            EmbedKind::Azure,
        );
        assert_eq!(
            azure_extra_query.resolved_endpoint(),
            "https://res.openai.azure.com/openai/deployments/other/embeddings?x=1&api-version=2024-10-21"
        );
    }

    #[test]
    fn debug_hides_the_key_for_azure() {
        let config = config("https://res.openai.azure.com", EmbedKind::Azure);
        let debug = format!("{config:?}");
        assert!(!debug.contains("secret-key"));
        assert!(debug.contains("***"));
        let client = EmbeddingClient::new(config).unwrap();
        let debug = format!("{client:?}");
        assert!(!debug.contains("secret-key"));
        assert!(!debug.contains("api-key="));
    }

    /// One embeddings request as the mock saw it.
    #[derive(Clone, Default)]
    struct Recorded {
        uri: String,
        api_key: Option<String>,
        authorization: Option<String>,
        body: Value,
    }

    #[derive(Clone, Default)]
    struct Mock {
        requests: std::sync::Arc<std::sync::Mutex<Vec<Recorded>>>,
    }

    async fn embeddings(
        axum::extract::State(mock): axum::extract::State<Mock>,
        uri: axum::http::Uri,
        headers: axum::http::HeaderMap,
        axum::Json(body): axum::Json<Value>,
    ) -> axum::Json<Value> {
        let header = |name: &str| {
            headers
                .get(name)
                .and_then(|value| value.to_str().ok())
                .map(str::to_string)
        };
        mock.requests.lock().unwrap().push(Recorded {
            uri: uri.to_string(),
            api_key: header("api-key"),
            authorization: header("authorization"),
            body,
        });
        // Deliberately out of order: the client must sort by `index`.
        axum::Json(json!({"data": [
            {"index": 1, "embedding": [0.0, 2.0]},
            {"index": 0, "embedding": [1.0, 0.0]}
        ]}))
    }

    async fn spawn_mock() -> (String, Mock, tokio::task::JoinHandle<()>) {
        let mock = Mock::default();
        let app = axum::Router::new()
            .route(
                "/openai/deployments/{deployment}/embeddings",
                axum::routing::post(embeddings),
            )
            .route("/v1/embeddings", axum::routing::post(embeddings))
            .route("/embeddings", axum::routing::post(embeddings))
            .with_state(mock.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (format!("http://{address}"), mock, server)
    }

    #[tokio::test]
    async fn azure_request_uses_api_key_and_omits_model() {
        let (base, mock, server) = spawn_mock().await;
        let client = EmbeddingClient::new(config(base, EmbedKind::Azure)).unwrap();
        let vectors = client
            .embed(&["первый".into(), "второй".into()])
            .await
            .unwrap();
        assert_eq!(vectors, vec![vec![1.0, 0.0], vec![0.0, 2.0]]);

        let requests = mock.requests.lock().unwrap();
        assert_eq!(requests.len(), 1);
        let request = &requests[0];
        assert_eq!(
            request.uri,
            "/openai/deployments/deploy-name/embeddings?api-version=2024-10-21"
        );
        assert_eq!(request.api_key.as_deref(), Some("secret-key"));
        assert!(request.authorization.is_none());
        assert_eq!(request.body["input"].as_array().map(Vec::len), Some(2));
        assert!(request.body.get("model").is_none());
        drop(requests);
        server.abort();
    }

    #[tokio::test]
    async fn openai_compatible_providers_keep_bearer_and_model() {
        for alias in [
            "openai",
            "jina",
            "voyage",
            "voyageai",
            "cohere",
            "mistral",
            "deepinfra",
        ] {
            let (base, mock, server) = spawn_mock().await;
            let kind = EmbedKind::parse(alias).unwrap();
            let client = EmbeddingClient::new(config(format!("{base}/v1"), kind)).unwrap();
            let vectors = client
                .embed(&["первый".into(), "второй".into()])
                .await
                .unwrap();
            assert_eq!(vectors, vec![vec![1.0, 0.0], vec![0.0, 2.0]]);

            let requests = mock.requests.lock().unwrap();
            assert_eq!(requests.len(), 1, "{alias}");
            let request = &requests[0];
            assert_eq!(request.uri, "/v1/embeddings", "{alias}");
            assert_eq!(
                request.authorization.as_deref(),
                Some("Bearer secret-key"),
                "{alias}"
            );
            assert!(request.api_key.is_none(), "{alias}");
            assert_eq!(request.body["model"], json!("deploy-name"), "{alias}");
            assert_eq!(
                request.body["input"].as_array().map(Vec::len),
                Some(2),
                "{alias}"
            );
            drop(requests);
            server.abort();
        }
    }
}
