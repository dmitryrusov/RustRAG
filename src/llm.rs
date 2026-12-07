//! Optional chat provider client.
//!
//! The crate still works without a provider: this module is only used when the
//! user configures a base URL and model. It exists so the local rule pipeline
//! can be replaced by a real LLM for extraction and so the WebUI can return a
//! generated answer instead of retrieved context.
//!
//! Six chat protocols are implemented behind one client:
//!
//! * [`ChatKind::OpenAi`] — Chat Completions (`POST {base}/chat/completions`,
//!   `choices[0].message.content`). That also covers OpenAI-compatible servers
//!   (vLLM, LM Studio, Ollama's OpenAI endpoint, OpenRouter) and gateways such
//!   as Hugging Face, which only need a base URL and an API key.
//! * [`ChatKind::Ollama`] — native `/api/chat` NDJSON.
//! * [`ChatKind::Anthropic`] — Messages API (`POST {base}/v1/messages`,
//!   `content[]` text blocks).
//! * [`ChatKind::Gemini`] — `generateContent` / `streamGenerateContent`.
//! * [`ChatKind::Azure`] — OpenAI Chat Completions under an Azure deployment
//!   path, with the `api-key` header and without `model` in the body.
//! * [`ChatKind::Bedrock`] — AWS Bedrock Converse
//!   (`POST /model/{model}/converse`), signed with AWS Signature V4.
//!
//! Requests are retried on 429/5xx and transport errors, but never on 4xx other
//! than 429. The error body is truncated before it reaches a log or a response;
//! Anthropic, Gemini and Bedrock errors report the provider's message.
//!
//! [`ChatClient::stream_complete`] parses each provider's server-sent-events
//! stream and forwards every text delta. Bedrock's AWS event-stream framing is
//! out of scope: the client issues one non-streaming Converse call and emits
//! the whole answer as a single delta. A stream that breaks after the first
//! delta returns the partial text plus an error instead of discarding what the
//! user already saw.

use std::time::{Duration, Instant, SystemTime};

use serde_json::{json, Value};

use crate::aws_sigv4::AwsCredentials;
use crate::error::{Error, Result};

/// Prompt used for entity/relation extraction. The JSON shape matches
/// [`crate::extract::process_json_extraction`].
pub const EXTRACTION_SYSTEM: &str = r#"You extract a knowledge graph from text. Return ONLY a JSON object with this exact shape:
{"entities":[{"name":"...","type":"person|organization|document|legal_reference|concept","description":"..."}],"relationships":[{"source":"...","target":"...","description":"...","keywords":"..."}]}
Rules:
- Copy names exactly as they appear; write every description in Russian.
- Names must be mentions that occur in the text; do not invent or translate them.
- A relationship must connect two entities from the same text, and source/target must equal their names.
- Every source and target of a relationship must also be listed in entities, with its own description, even when it is a single letter, a sound, a number or a table cell. Use the same spelling in entities and relationships.
- Descriptions are one short sentence of evidence, not a summary of the whole text.
- Return an empty array instead of guessing. No markdown, no commentary.
- A table row looks like "Column > value; Column > value". Every cell of the row is a separate entity, including the column name: "Слова и словосочетания > A — chemisch" gives "Слова и словосочетания", "A" and "chemisch".
- Extract table cells even when they are numbers, single letters or language codes; never replace them with "???", "unknown" or "неизвестно"."#;

/// Prompt used for the optional second extraction pass (gleaning).
///
/// The model sees the text and the first extraction and returns only the
/// entities/relations that were missed; the caller merges them into the first
/// pass. The JSON shape is the same as [`EXTRACTION_SYSTEM`].
pub const GLEANING_SYSTEM: &str = r#"You improve a knowledge-graph extraction. You receive a text and an extraction already produced from it. Return ONLY a JSON object with this exact shape:
{"entities":[{"name":"...","type":"person|organization|document|legal_reference|concept","description":"..."}],"relationships":[{"source":"...","target":"...","description":"...","keywords":"..."}]}
Rules:
- Report only entities and relationships that are missing from the existing extraction.
- Copy names exactly as they appear; write every description in Russian.
- A relationship must connect two entities from the same text.
- Every source and target of a relationship must also be reported in entities (with its own description, if it is missing from the existing extraction), even when it is a single letter, a sound, a number or a table cell.
- Descriptions are one short sentence of evidence.
- Return empty arrays when nothing is missing. No markdown, no commentary.
- A table row looks like "Column > value; Column > value". Every cell of the row is a separate entity, including the column name.
- Extract table cells even when they are numbers, single letters or language codes; never replace them with "???", "unknown" or "неизвестно"."#;

/// Prompt used when the WebUI asks a question and a provider is configured.
pub const GENERATION_SYSTEM: &str = r#"You answer questions using only the supplied context. Cite evidence as [n] where n is the reference number. If the context is insufficient, say so explicitly instead of guessing. Answer in the language of the question, concisely."#;

/// Chat protocol spoken by the provider.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChatKind {
    /// OpenAI-compatible `/chat/completions`.
    #[default]
    OpenAi,
    /// Native Ollama `/api/chat` (NDJSON stream).
    Ollama,
    /// Anthropic Messages API (`/v1/messages`, SSE events).
    Anthropic,
    /// Google Gemini `generateContent` / `streamGenerateContent`.
    Gemini,
    /// Azure OpenAI deployment under `/openai/deployments/{model}`.
    Azure,
    /// AWS Bedrock Converse API, signed with AWS Signature V4.
    Bedrock,
}

/// Version header required by the Anthropic Messages API.
const ANTHROPIC_VERSION: &str = "2023-06-01";

/// Stable Azure OpenAI API version used when the URL does not name one.
const AZURE_API_VERSION: &str = "2024-10-21";

/// Region used for Bedrock when `AWS_REGION` / `AWS_DEFAULT_REGION` is unset.
const BEDROCK_DEFAULT_REGION: &str = "us-east-1";

/// Base-URL marker that selects the regional Bedrock endpoint.
const BEDROCK_DEFAULT_BASE: &str = "bedrock";

impl ChatKind {
    /// Parse `RUSTRAG_LLM_KIND` / `--llm-kind`.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "openai" | "openai-compatible" | "vllm" => Some(Self::OpenAi),
            "ollama" => Some(Self::Ollama),
            "anthropic" | "claude" => Some(Self::Anthropic),
            "gemini" | "google" => Some(Self::Gemini),
            "azure" | "azure-openai" => Some(Self::Azure),
            "bedrock" | "aws" | "aws-bedrock" => Some(Self::Bedrock),
            _ => None,
        }
    }

    /// Stable name used in `/health`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenAi => "openai-compatible",
            Self::Ollama => "ollama",
            Self::Anthropic => "anthropic",
            Self::Gemini => "gemini",
            Self::Azure => "azure",
            Self::Bedrock => "bedrock",
        }
    }
}

/// Connection settings for a chat provider.
#[derive(Clone, PartialEq, Eq)]
pub struct LlmConfig {
    /// Base URL ending at the API root, e.g. `http://127.0.0.1:11434/v1`.
    pub base_url: String,
    /// Model name sent in the request.
    pub model: String,
    /// Chat protocol.
    pub kind: ChatKind,
    /// Optional provider API key. Never printed by [`Debug`].
    pub api_key: Option<String>,
    /// Request timeout in seconds.
    pub timeout_secs: u64,
    /// Upper bound for generated tokens.
    pub max_tokens: u32,
    /// Context window of one request, in tokens, when the operator states it;
    /// otherwise a llama.cpp server is asked for it (see
    /// [`ChatClient::context_window`]).
    pub context_tokens: Option<u32>,
    /// AWS credentials for [`ChatKind::Bedrock`]; hidden by [`Debug`].
    bedrock: Option<AwsCredentials>,
    /// AWS region for the default Bedrock endpoint and the signing scope.
    region: String,
}

impl std::fmt::Debug for LlmConfig {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LlmConfig")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("kind", &self.kind)
            .field("api_key", &self.api_key.as_ref().map(|_| "***"))
            .field("timeout_secs", &self.timeout_secs)
            .field("max_tokens", &self.max_tokens)
            .field("context_tokens", &self.context_tokens)
            .field("bedrock", &self.bedrock)
            .field("region", &self.region)
            .finish()
    }
}

impl LlmConfig {
    /// Build a configuration with the default timeout (120 s) and 2048 tokens.
    ///
    /// The base URL may be empty for [`ChatKind::Bedrock`], where the default
    /// regional endpoint is derived from the region.
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            model: model.into(),
            kind: ChatKind::default(),
            api_key: None,
            timeout_secs: 120,
            max_tokens: 2048,
            context_tokens: None,
            bedrock: None,
            region: BEDROCK_DEFAULT_REGION.to_string(),
        }
    }

    /// Select the chat protocol.
    pub fn with_kind(mut self, kind: ChatKind) -> Self {
        self.kind = kind;
        self
    }

    /// Attach AWS credentials and a region for [`ChatKind::Bedrock`].
    ///
    /// `None` credentials are allowed: signing is then skipped for a custom
    /// host (local mock or gateway) and a request to an `amazonaws.com` host
    /// fails with a clear error instead of being sent unsigned. An empty
    /// region falls back to [`BEDROCK_DEFAULT_REGION`].
    pub(crate) fn with_bedrock(
        mut self,
        credentials: Option<AwsCredentials>,
        region: impl Into<String>,
    ) -> Self {
        self.bedrock = credentials;
        let region = region.into().trim().to_string();
        self.region = if region.is_empty() {
            BEDROCK_DEFAULT_REGION.to_string()
        } else {
            region
        };
        self
    }

    /// Attach a bearer token.
    pub fn with_api_key(mut self, api_key: Option<String>) -> Self {
        self.api_key = api_key.filter(|key| !key.trim().is_empty());
        self
    }

    /// Set the request timeout.
    pub fn with_timeout(mut self, seconds: u64) -> Self {
        self.timeout_secs = seconds.max(1);
        self
    }

    /// Set the generation limit.
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = max_tokens.max(1);
        self
    }

    /// State the context window of one request; 0 means "ask the server".
    pub fn with_context_tokens(mut self, tokens: u32) -> Self {
        self.context_tokens = (tokens > 0).then_some(tokens);
        self
    }

    /// Read `RUSTRAG_LLM_BASE_URL` / `RUSTRAG_LLM_MODEL` / `RUSTRAG_LLM_API_KEY`.
    ///
    /// Returns `None` unless both the base URL and the model are present, so an
    /// accidentally exported key alone does not enable the provider.
    pub fn from_env() -> Option<Self> {
        Self::from_env_named("RUSTRAG_LLM")
    }

    /// Read `{prefix}_BASE_URL`, `{prefix}_MODEL`, `{prefix}_API_KEY`,
    /// `{prefix}_KIND`, `{prefix}_TIMEOUT_SECS` and `{prefix}_MAX_TOKENS`.
    ///
    /// The prefix lets an operator configure a second endpoint, such as the
    /// citation judge (`RUSTRAG_JUDGE_*`), without touching the main provider.
    /// Returns `None` unless the model is present and, except for
    /// [`ChatKind::Bedrock`], the base URL as well.
    ///
    /// For Bedrock the base URL may be empty (the regional endpoint is derived
    /// from `AWS_REGION` / `AWS_DEFAULT_REGION`, default `us-east-1`) and the
    /// credentials come only from `AWS_ACCESS_KEY_ID`,
    /// `AWS_SECRET_ACCESS_KEY` and the optional `AWS_SESSION_TOKEN`.
    pub fn from_env_named(prefix: &str) -> Option<Self> {
        let base_url = std::env::var(format!("{prefix}_BASE_URL")).unwrap_or_default();
        let model = std::env::var(format!("{prefix}_MODEL")).ok()?;
        let kind = std::env::var(format!("{prefix}_KIND"))
            .ok()
            .and_then(|kind| ChatKind::parse(&kind))
            .unwrap_or_default();
        if model.trim().is_empty() || (base_url.trim().is_empty() && kind != ChatKind::Bedrock) {
            return None;
        }
        let mut config = Self::new(base_url, model)
            .with_kind(kind)
            .with_api_key(std::env::var(format!("{prefix}_API_KEY")).ok());
        if kind == ChatKind::Bedrock {
            config = config.with_bedrock(AwsCredentials::from_env(), aws_region_from_env());
        }
        if let Ok(timeout) = std::env::var(format!("{prefix}_TIMEOUT_SECS")) {
            if let Ok(seconds) = timeout.parse() {
                config = config.with_timeout(seconds);
            }
        }
        if let Ok(tokens) = std::env::var(format!("{prefix}_MAX_TOKENS")) {
            if let Ok(tokens) = tokens.parse() {
                config = config.with_max_tokens(tokens);
            }
        }
        if let Ok(tokens) = std::env::var(format!("{prefix}_CONTEXT_TOKENS")) {
            if let Ok(tokens) = tokens.trim().parse() {
                config = config.with_context_tokens(tokens);
            }
        }
        Some(config)
    }

    /// Full endpoint for the selected protocol.
    ///
    /// `stream` selects the streaming variant where the provider uses a
    /// different URL (Gemini); other protocols ignore it.
    ///
    /// For [`ChatKind::Bedrock`] an empty base URL or the marker `bedrock`
    /// selects `https://bedrock-runtime.{region}.amazonaws.com/model/{model}/converse`;
    /// a base URL that already contains `/converse` (a gateway or a full URL)
    /// is used unchanged; anything else is treated as the runtime root and
    /// gains `/model/{model}/converse`.
    pub fn endpoint(&self, stream: bool) -> String {
        let base = self.base_url.trim_end_matches('/');
        let model = self.model.trim();
        match self.kind {
            ChatKind::OpenAi => {
                if base.ends_with("/chat/completions") {
                    base.to_string()
                } else {
                    format!("{base}/chat/completions")
                }
            }
            ChatKind::Ollama => {
                if base.ends_with("/api/chat") {
                    base.to_string()
                } else {
                    format!("{base}/api/chat")
                }
            }
            ChatKind::Anthropic => {
                if base.ends_with("/messages") {
                    base.to_string()
                } else if base.ends_with("/v1") {
                    format!("{base}/messages")
                } else {
                    format!("{base}/v1/messages")
                }
            }
            ChatKind::Gemini => {
                if base.contains(":streamGenerateContent") {
                    base.to_string()
                } else if let Some(position) = base.find(":generateContent") {
                    if stream {
                        let mut url = String::with_capacity(base.len() + 16);
                        url.push_str(&base[..position]);
                        url.push_str(":streamGenerateContent?alt=sse");
                        url.push_str(&base[position + ":generateContent".len()..]);
                        url
                    } else {
                        base.to_string()
                    }
                } else {
                    let root = if base.ends_with("/v1beta")
                        || base.ends_with("/v1")
                        || base.ends_with("/v1alpha")
                    {
                        base.to_string()
                    } else {
                        format!("{base}/v1beta")
                    };
                    if stream {
                        format!("{root}/models/{model}:streamGenerateContent?alt=sse")
                    } else {
                        format!("{root}/models/{model}:generateContent")
                    }
                }
            }
            ChatKind::Azure => {
                let mut url = if base.contains("/chat/completions") {
                    base.to_string()
                } else if base.contains("/openai/deployments/") {
                    format!("{base}/chat/completions")
                } else if base.ends_with("/openai") {
                    format!("{base}/deployments/{model}/chat/completions")
                } else {
                    format!("{base}/openai/deployments/{model}/chat/completions")
                };
                if !url.contains("api-version=") {
                    url.push(if url.contains('?') { '&' } else { '?' });
                    url.push_str("api-version=");
                    url.push_str(AZURE_API_VERSION);
                }
                url
            }
            ChatKind::Bedrock => {
                // An empty base URL (or the `bedrock` marker) means "use the
                // AWS regional endpoint". A URL that already names `/converse`
                // is a gateway and is used unchanged; anything else is treated
                // as the Bedrock runtime root.
                let base = base.trim();
                if base.is_empty() || base == BEDROCK_DEFAULT_BASE {
                    format!(
                        "https://bedrock-runtime.{}.amazonaws.com/model/{model}/converse",
                        self.region
                    )
                } else if base.contains("/converse") {
                    base.to_string()
                } else {
                    format!("{base}/model/{model}/converse")
                }
            }
        }
    }

    /// Attach provider-specific authentication to a request.
    ///
    /// The key never appears in an error message or a log: only headers carry it.
    fn authorize(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match self.kind {
            ChatKind::Anthropic => {
                let request = if let Some(key) = &self.api_key {
                    request.header("x-api-key", key)
                } else {
                    request
                };
                request.header("anthropic-version", ANTHROPIC_VERSION)
            }
            ChatKind::Gemini => match &self.api_key {
                Some(key) => request.header("x-goog-api-key", key),
                None => request,
            },
            ChatKind::Azure => match &self.api_key {
                Some(key) => request.header("api-key", key),
                None => request,
            },
            // Bedrock needs the final URL and body; SigV4 is applied after the
            // request is built (see `sign_bedrock`), never here.
            ChatKind::Bedrock => request,
            ChatKind::OpenAi | ChatKind::Ollama => match &self.api_key {
                Some(key) => request.bearer_auth(key),
                None => request,
            },
        }
    }

    /// Provider body with an optional conversation prefix and per-request
    /// generation overrides.
    ///
    /// History is only forwarded by the direct-prompt path (`/bypass` and
    /// `/api/generate`), never by a RAG answer: the retrieval contract must not
    /// change because a client kept its chat window open.
    fn request_body_with(
        &self,
        system: &str,
        history: &[ChatTurn],
        user: &str,
        stream: bool,
        overrides: ChatOverrides,
    ) -> Value {
        let temperature = overrides.temperature.unwrap_or(0.0);
        let max_tokens = overrides.max_tokens.unwrap_or(self.max_tokens);
        let turns: Vec<&ChatTurn> = history
            .iter()
            .filter(|turn| {
                !turn.content.trim().is_empty()
                    && matches!(turn.role.as_str(), "user" | "assistant")
            })
            .take(MAX_HISTORY_TURNS)
            .collect();
        match self.kind {
            ChatKind::OpenAi | ChatKind::Azure => {
                let mut messages = vec![json!({"role": "system", "content": system})];
                for turn in &turns {
                    messages.push(json!({"role": turn.role, "content": turn.content}));
                }
                messages.push(json!({"role": "user", "content": user}));
                // Azure selects the deployment from the URL, not the body.
                if self.kind == ChatKind::Azure {
                    json!({
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "stream": stream
                    })
                } else {
                    json!({
                        "model": self.model,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "stream": stream
                    })
                }
            }
            ChatKind::Ollama => {
                let mut messages = vec![json!({"role": "system", "content": system})];
                for turn in &turns {
                    messages.push(json!({"role": turn.role, "content": turn.content}));
                }
                messages.push(json!({"role": "user", "content": user}));
                json!({
                    "model": self.model,
                    "messages": messages,
                    "stream": stream,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens
                    }
                })
            }
            ChatKind::Anthropic => {
                // Anthropic requires alternating roles and a leading user
                // message; a client's history is normalised instead of risking
                // a 400 on a duplicate assistant turn.
                let mut merged: Vec<(String, String)> = Vec::new();
                let turns = turns
                    .iter()
                    .map(|turn| (turn.role.clone(), turn.content.clone()))
                    .chain(std::iter::once(("user".to_string(), user.to_string())));
                for (role, content) in turns {
                    match merged.last_mut() {
                        Some((last_role, last_content)) if last_role == &role => {
                            last_content.push_str("\n\n");
                            last_content.push_str(&content);
                        }
                        _ => merged.push((role, content)),
                    }
                }
                while merged.first().is_some_and(|(role, _)| role != "user") {
                    merged.remove(0);
                }
                let values: Vec<Value> = merged
                    .iter()
                    .map(|(role, content)| json!({"role": role, "content": content}))
                    .collect();
                json!({
                    "model": self.model,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "system": system,
                    "messages": values,
                    "stream": stream
                })
            }
            ChatKind::Gemini => {
                let mut contents: Vec<Value> = turns
                    .iter()
                    .map(|turn| {
                        let role = if turn.role == "assistant" {
                            "model"
                        } else {
                            "user"
                        };
                        json!({"role": role, "parts": [{"text": turn.content}]})
                    })
                    .collect();
                contents.push(json!({"role": "user", "parts": [{"text": user}]}));
                let mut body = json!({
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": contents,
                    "generationConfig": {
                        "temperature": temperature,
                        "maxOutputTokens": max_tokens
                    }
                });
                if stream {
                    body["stream"] = Value::Bool(true);
                }
                body
            }
            ChatKind::Bedrock => {
                // The Converse API takes `content` blocks, requires a leading
                // user turn and alternating roles. Client history is merged
                // instead of risking a 400 on a duplicate role.
                let mut merged: Vec<(String, String)> = Vec::new();
                let turns = turns
                    .iter()
                    .map(|turn| (turn.role.clone(), turn.content.clone()))
                    .chain(std::iter::once(("user".to_string(), user.to_string())));
                for (role, content) in turns {
                    match merged.last_mut() {
                        Some((last_role, last_content)) if last_role == &role => {
                            last_content.push_str("\n\n");
                            last_content.push_str(&content);
                        }
                        _ => merged.push((role, content)),
                    }
                }
                while merged.first().is_some_and(|(role, _)| role != "user") {
                    merged.remove(0);
                }
                let messages: Vec<Value> = merged
                    .iter()
                    .map(|(role, content)| json!({"role": role, "content": [{"text": content}]}))
                    .collect();
                // The model is part of the URL and Converse has no `stream`
                // field; a streaming request still uses the non-stream body.
                json!({
                    "messages": messages,
                    "system": [{"text": system}],
                    "inferenceConfig": {
                        "maxTokens": max_tokens,
                        "temperature": temperature
                    }
                })
            }
        }
    }

    /// Add AWS Signature V4 headers to a built Bedrock request.
    ///
    /// Only hosts ending in `.amazonaws.com` are signed, so a local mock or a
    /// non-AWS gateway works without credentials. Missing credentials for an
    /// `amazonaws.com` host are an error: sending the request unsigned would
    /// only produce a confusing 403.
    fn sign_bedrock(&self, mut request: reqwest::Request) -> Result<reqwest::Request> {
        if !is_aws_host(request.url()) {
            return Ok(request);
        }
        let Some(credentials) = self.bedrock.as_ref() else {
            return Err(Error::Message(
                "AWS credentials are required for a Bedrock endpoint on amazonaws.com".into(),
            ));
        };
        let body = request
            .body()
            .and_then(reqwest::Body::as_bytes)
            .unwrap_or(&[]);
        let headers = credentials.sign_headers(
            request.method().as_str(),
            request.url().as_str(),
            None,
            body,
            &self.region,
            "bedrock",
            SystemTime::now(),
        )?;
        for (name, value) in headers {
            let name = reqwest::header::HeaderName::from_bytes(name.as_bytes())
                .map_err(|_| Error::Message("invalid AWS signing header name".into()))?;
            let value = reqwest::header::HeaderValue::from_str(&value)
                .map_err(|_| Error::Message("invalid AWS signing header value".into()))?;
            request.headers_mut().insert(name, value);
        }
        Ok(request)
    }
}

/// True for the AWS endpoints SigV4 must cover.
fn is_aws_host(url: &reqwest::Url) -> bool {
    url.host_str().is_some_and(|host| {
        let host = host.to_ascii_lowercase();
        host == "amazonaws.com" || host.ends_with(".amazonaws.com")
    })
}

/// Region for Bedrock: `AWS_REGION`, then `AWS_DEFAULT_REGION`, then
/// [`BEDROCK_DEFAULT_REGION`].
fn aws_region_from_env() -> String {
    std::env::var("AWS_REGION")
        .ok()
        .or_else(|| std::env::var("AWS_DEFAULT_REGION").ok())
        .map(|region| region.trim().to_string())
        .filter(|region| !region.is_empty())
        .unwrap_or_else(|| BEDROCK_DEFAULT_REGION.to_string())
}

/// Most prior turns forwarded to a direct prompt.
const MAX_HISTORY_TURNS: usize = 50;

/// One prior chat turn forwarded to a direct prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatTurn {
    /// `user` or `assistant`; any other role is ignored.
    pub role: String,
    /// Message text.
    pub content: String,
}

/// Per-request generation overrides for a direct prompt.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChatOverrides {
    /// Sampling temperature; `None` keeps the client default (`0.0`).
    pub temperature: Option<f64>,
    /// Output token cap; `None` keeps [`LlmConfig::max_tokens`].
    pub max_tokens: Option<u32>,
}

/// Chat client with retries and response parsing.
#[derive(Clone)]
pub struct ChatClient {
    config: LlmConfig,
    http: reqwest::Client,
    /// Requests in flight at once, shared by every clone of the client.
    slots: std::sync::Arc<tokio::sync::Semaphore>,
    /// What the server said about its window and tokenizer, shared by clones.
    server: std::sync::Arc<std::sync::Mutex<ServerFacts>>,
}

/// What a llama.cpp server reports about itself, remembered between queries.
#[derive(Default)]
struct ServerFacts {
    /// Window of one request, once the server has said it.
    window: Option<usize>,
    /// When the window was last asked for without an answer.
    window_missed: Option<Instant>,
    /// Whether `/tokenize` answered (`None` until the first try).
    tokenize: Option<bool>,
}

/// How long a server that did not report its window is left alone.
const WINDOW_RETRY: Duration = Duration::from_secs(60);
/// Longest wait for the window or a token count: a question must not hang on it.
const FACTS_TIMEOUT: Duration = Duration::from_secs(5);

/// `scheme://host[:port]` of an address: llama.cpp keeps `/props` and
/// `/tokenize` outside the `/v1` prefix.
fn origin_of(url: &str) -> String {
    match url.split_once("://") {
        Some((scheme, rest)) => {
            format!("{scheme}://{}", rest.split('/').next().unwrap_or_default())
        }
        None => url.to_string(),
    }
}

/// Text received before a streaming error, or a complete stream.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamedAnswer {
    /// Concatenated deltas.
    pub text: String,
    /// Set when the provider stream broke after at least one delta.
    pub error: Option<String>,
}

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Calls to one provider at once (`RUSTRAG_LLM_MAX_INFLIGHT`, 32): indexing,
/// answers, fact checks and judges share it, so a burst of requests queues
/// here instead of opening one connection each.
fn max_in_flight() -> usize {
    std::env::var("RUSTRAG_LLM_MAX_INFLIGHT")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| (1..=4096).contains(value))
        .unwrap_or(32)
}
const MAX_RETRY_AFTER: Duration = Duration::from_secs(30);

/// Seconds the provider asked to wait (`Retry-After`), if given as a number.
fn retry_after_header(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    let seconds: u64 = headers
        .get(reqwest::header::RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim()
        .parse()
        .ok()?;
    Some(Duration::from_secs(seconds))
}

/// Pause before attempt `attempt` (1-based): exponential backoff with jitter,
/// or the provider's `Retry-After` (capped) when that is longer.
fn retry_delay(attempt: u32, retry_after: Option<Duration>) -> Duration {
    retry_delay_with(attempt, retry_after, random_percent())
}

fn retry_delay_with(attempt: u32, retry_after: Option<Duration>, jitter_percent: u64) -> Duration {
    let base = 200u64 << attempt.saturating_sub(1).min(5);
    let backoff = Duration::from_millis(base * jitter_percent / 100);
    match retry_after {
        Some(asked) => asked.min(MAX_RETRY_AFTER).max(backoff),
        None => backoff,
    }
}

/// A factor in 50..150 so parallel clients do not retry in step.
fn random_percent() -> u64 {
    let mut byte = [0u8; 1];
    if getrandom::getrandom(&mut byte).is_err() {
        return 100;
    }
    50 + u64::from(byte[0]) * 100 / 255
}

impl ChatClient {
    /// Build a client, validating the endpoint.
    ///
    /// A [`ChatKind::Bedrock`] configuration may leave the base URL empty: the
    /// regional AWS endpoint is derived from the region. Every other protocol
    /// needs a base URL.
    ///
    /// # Errors
    ///
    /// A missing model, a missing base URL for a non-Bedrock protocol, an
    /// invalid URL or a failed TLS/client initialisation.
    pub fn new(config: LlmConfig) -> Result<Self> {
        if config.model.trim().is_empty()
            || (config.base_url.trim().is_empty() && config.kind != ChatKind::Bedrock)
        {
            return Err(Error::Message(
                "LLM base URL and model must not be empty".into(),
            ));
        }
        // A stream is bounded by the silence between two chunks, not by its
        // total length: a long answer that keeps producing text must not be cut
        // off. Requests that return one body also get a total limit.
        let timeout = Duration::from_secs(config.timeout_secs.max(1));
        let http = reqwest::Client::builder()
            .connect_timeout(CONNECT_TIMEOUT.min(timeout))
            .read_timeout(timeout)
            .build()
            .map_err(|error| Error::Message(format!("cannot build HTTP client: {error}")))?;
        let slots = std::sync::Arc::new(tokio::sync::Semaphore::new(max_in_flight()));
        Ok(Self {
            config,
            http,
            slots,
            server: std::sync::Arc::default(),
        })
    }

    /// Allow at most `limit` calls at once (tests; the default comes from the
    /// environment).
    pub fn with_max_in_flight(mut self, limit: usize) -> Self {
        self.slots = std::sync::Arc::new(tokio::sync::Semaphore::new(limit.max(1)));
        self
    }

    fn total_timeout(&self) -> Duration {
        Duration::from_secs(self.config.timeout_secs.max(1))
    }

    /// Configuration in use.
    pub fn config(&self) -> &LlmConfig {
        &self.config
    }

    /// True when both clients point at the same endpoint and model.
    ///
    /// Used to avoid retrying a failed judge against itself.
    pub fn same_provider(&self, other: &ChatClient) -> bool {
        self.config.kind == other.config.kind
            && self.config.base_url == other.config.base_url
            && self.config.model == other.config.model
            && self.config.region == other.config.region
    }

    /// Send a system/user pair and return the assistant text.
    ///
    /// # Errors
    ///
    /// Transport errors after retries, non-success statuses, and responses
    /// without a text choice.
    pub async fn complete(&self, system: &str, user: &str) -> Result<String> {
        self.complete_with_history(system, &[], user, ChatOverrides::default())
            .await
    }

    /// Send a system/history/user request and return the assistant text.
    ///
    /// Bedrock signs the exact serialized bytes: the JSON is encoded once and
    /// the same bytes are hashed and sent on every attempt.
    ///
    /// # Errors
    ///
    /// Same as [`ChatClient::complete`].
    pub async fn complete_with_history(
        &self,
        system: &str,
        history: &[ChatTurn],
        user: &str,
        overrides: ChatOverrides,
    ) -> Result<String> {
        let endpoint = self.config.endpoint(false);
        let body = self
            .config
            .request_body_with(system, history, user, false, overrides);
        let bedrock_body =
            if self.config.kind == ChatKind::Bedrock {
                Some(serde_json::to_vec(&body).map_err(|error| {
                    Error::Message(format!("cannot encode LLM request: {error}"))
                })?)
            } else {
                None
            };
        let mut last_error = String::new();
        let mut retry_after = None;
        for attempt in 0..3u32 {
            if attempt > 0 {
                tokio::time::sleep(retry_delay(attempt, retry_after.take())).await;
            }
            let _slot = self.slots.acquire().await;
            let timeout = self.total_timeout();
            let response = match &bedrock_body {
                Some(bytes) => {
                    let request = self
                        .http
                        .post(&endpoint)
                        .header(reqwest::header::CONTENT_TYPE, "application/json")
                        .timeout(timeout)
                        .body(bytes.clone())
                        .build()
                        .map_err(|error| {
                            Error::Message(format!("cannot build LLM request: {error}"))
                        })?;
                    self.http.execute(self.config.sign_bedrock(request)?).await
                }
                None => {
                    let request = self
                        .config
                        .authorize(self.http.post(&endpoint).timeout(timeout).json(&body));
                    request.send().await
                }
            };
            let response = match response {
                Ok(response) => response,
                Err(error) => {
                    last_error = format!("LLM transport error: {error}");
                    continue;
                }
            };
            let status = response.status();
            if !status.is_success() {
                retry_after = retry_after_header(response.headers());
                let text = response.text().await.unwrap_or_default();
                let text = error_detail(self.config.kind, &text);
                last_error = format!("LLM returned HTTP {status}: {text}");
                if status.as_u16() == 429 || status.is_server_error() {
                    continue;
                }
                return Err(Error::Message(last_error));
            }
            let payload: Value = response
                .json()
                .await
                .map_err(|error| Error::Message(format!("LLM response is not JSON: {error}")))?;
            let text = response_text(self.config.kind, &payload);
            return text
                .ok_or_else(|| Error::Message("LLM response has no message content".into()));
        }
        Err(Error::Message(last_error))
    }

    /// Stream a system/user pair and forward text deltas.
    ///
    /// Deltas arrive as the provider's server-sent events. If the provider fails
    /// before any text is delivered, failure is retried and then returned as
    /// `Err`, so the caller can fall back to retrieved context. If it fails
    /// mid-stream, the partial answer is returned in [`StreamedAnswer::text`]
    /// with the error in [`StreamedAnswer::error`] — the text the user already
    /// saw is never thrown away.
    ///
    /// # Errors
    ///
    /// Connection, status or parse failures before the first delta, after three
    /// attempts where the status is retryable.
    pub async fn stream_complete<F>(
        &self,
        system: &str,
        user: &str,
        on_delta: F,
    ) -> Result<StreamedAnswer>
    where
        F: FnMut(&str) + Send,
    {
        self.stream_complete_with_history(system, &[], user, ChatOverrides::default(), on_delta)
            .await
    }

    /// Streaming variant of [`ChatClient::complete_with_history`].
    ///
    /// For [`ChatKind::Bedrock`] the AWS event-stream framing is out of scope:
    /// one non-streaming Converse call is made and the complete answer is
    /// emitted as a single delta, with [`StreamedAnswer::error`] left `None`.
    ///
    /// # Errors
    ///
    /// Same as [`ChatClient::stream_complete`].
    pub async fn stream_complete_with_history<F>(
        &self,
        system: &str,
        history: &[ChatTurn],
        user: &str,
        overrides: ChatOverrides,
        mut on_delta: F,
    ) -> Result<StreamedAnswer>
    where
        F: FnMut(&str) + Send,
    {
        if self.config.kind == ChatKind::Bedrock {
            let text = self
                .complete_with_history(system, history, user, overrides)
                .await?;
            on_delta(&text);
            return Ok(StreamedAnswer { text, error: None });
        }
        let body = self
            .config
            .request_body_with(system, history, user, true, overrides);
        let mut full = String::new();
        let mut emitted = false;
        let mut last_error = String::new();
        let mut retry_after = None;
        for attempt in 0..3u32 {
            if attempt > 0 {
                tokio::time::sleep(retry_delay(attempt, retry_after.take())).await;
            }
            let _slot = self.slots.acquire().await;
            let mut request = self.http.post(self.config.endpoint(true)).json(&body);
            request = self.config.authorize(request);
            let response = match request.send().await {
                Ok(response) => response,
                Err(error) => {
                    last_error = format!("LLM transport error: {error}");
                    if emitted {
                        return Ok(StreamedAnswer {
                            text: full,
                            error: Some(last_error),
                        });
                    }
                    continue;
                }
            };
            let status = response.status();
            if !status.is_success() {
                retry_after = retry_after_header(response.headers());
                let text = response.text().await.unwrap_or_default();
                let text = error_detail(self.config.kind, &text);
                last_error = format!("LLM returned HTTP {status}: {text}");
                if emitted {
                    return Ok(StreamedAnswer {
                        text: full,
                        error: Some(last_error),
                    });
                }
                if status.as_u16() == 429 || status.is_server_error() {
                    continue;
                }
                return Err(Error::Message(last_error));
            }
            let mut response = response;
            let consumed = match self.config.kind {
                ChatKind::Ollama => {
                    consume_ollama(&mut response, &mut full, &mut emitted, &mut on_delta).await
                }
                kind => {
                    consume_sse(&mut response, kind, &mut full, &mut emitted, &mut on_delta).await
                }
            };
            match consumed {
                Ok(()) => {
                    if full.trim().is_empty() {
                        last_error = "LLM stream ended without content".into();
                        if emitted {
                            return Ok(StreamedAnswer {
                                text: full,
                                error: Some(last_error),
                            });
                        }
                        continue;
                    }
                    return Ok(StreamedAnswer {
                        text: full,
                        error: None,
                    });
                }
                Err(error) => {
                    last_error = format!("LLM stream error: {error}");
                    if emitted {
                        return Ok(StreamedAnswer {
                            text: full,
                            error: Some(last_error),
                        });
                    }
                }
            }
        }
        Err(Error::Message(last_error))
    }

    /// Extract a graph payload from one chunk.
    ///
    /// Returns the provider text unchanged; parsing is the caller's job so the
    /// existing tolerant JSON path is reused.
    pub async fn extract(&self, text: &str, code: Option<&str>) -> Result<String> {
        let mut prompt = String::new();
        if let Some(code) = code {
            prompt.push_str(&format!("Document code: {code}\n"));
        }
        prompt.push_str("Text:\n");
        prompt.push_str(text);
        self.complete(EXTRACTION_SYSTEM, &prompt).await
    }

    /// Run the second extraction pass over `text`, given the first answer.
    ///
    /// # Errors
    ///
    /// Provider failures; the caller keeps the first extraction.
    pub async fn glean(&self, text: &str, existing: &str, code: Option<&str>) -> Result<String> {
        let mut prompt = String::new();
        if let Some(code) = code {
            prompt.push_str(&format!("Document code: {code}\n"));
        }
        prompt.push_str("Text:\n");
        prompt.push_str(text);
        prompt.push_str("\n\nExisting extraction:\n");
        prompt.push_str(existing);
        self.complete(GLEANING_SYSTEM, &prompt).await
    }

    /// The user message of an answer request.
    pub fn answer_prompt(question: &str, context: &str) -> String {
        format!("Context:\n{context}\n\nQuestion: {question}")
    }

    /// Tokens one request may hold, prompt and answer together.
    ///
    /// The operator's `RUSTRAG_LLM_CONTEXT_TOKENS` wins. Otherwise a llama.cpp
    /// server is asked (`/props`, the window of one slot, not of the whole
    /// server); every other protocol, and a server that does not answer, give
    /// `None` and the caller sends what it has. A miss is not asked again for a
    /// minute, so a provider without `/props` costs one short request a minute.
    pub async fn context_window(&self) -> Option<usize> {
        if let Some(tokens) = self.config.context_tokens {
            return Some(tokens as usize);
        }
        if self.config.kind != ChatKind::OpenAi {
            return None;
        }
        {
            let facts = self.server.lock().unwrap_or_else(|e| e.into_inner());
            if facts.window.is_some() {
                return facts.window;
            }
            if facts
                .window_missed
                .is_some_and(|missed| missed.elapsed() < WINDOW_RETRY)
            {
                return None;
            }
        }
        let window = self.ask_window().await;
        let mut facts = self.server.lock().unwrap_or_else(|e| e.into_inner());
        match window {
            Some(window) => facts.window = Some(window),
            None => facts.window_missed = Some(Instant::now()),
        }
        window
    }

    async fn ask_window(&self) -> Option<usize> {
        let url = format!("{}/props", origin_of(&self.config.base_url));
        let mut request = self.http.get(url).timeout(FACTS_TIMEOUT);
        if let Some(key) = &self.config.api_key {
            request = request.bearer_auth(key);
        }
        let response = request.send().await.ok()?;
        if !response.status().is_success() {
            return None;
        }
        let props: Value = response.json().await.ok()?;
        props["default_generation_settings"]["n_ctx"]
            .as_u64()
            .filter(|window| *window > 0)
            .map(|window| window as usize)
    }

    /// Tokens of `text` as the server counts them (llama.cpp `/tokenize`).
    ///
    /// `None` when the server has no such endpoint or does not answer.
    pub async fn count_tokens(&self, text: &str) -> Option<usize> {
        if self.config.kind != ChatKind::OpenAi {
            return None;
        }
        if self
            .server
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .tokenize
            == Some(false)
        {
            return None;
        }
        let url = format!("{}/tokenize", origin_of(&self.config.base_url));
        let mut request = self
            .http
            .post(url)
            .timeout(FACTS_TIMEOUT)
            .json(&json!({"content": text}));
        if let Some(key) = &self.config.api_key {
            request = request.bearer_auth(key);
        }
        let counted = async {
            let response = request.send().await.ok()?;
            let status = response.status();
            if !status.is_success() {
                let missing = matches!(status.as_u16(), 404 | 405 | 501);
                return missing.then_some(None);
            }
            let body: Value = response.json().await.ok()?;
            Some(body["tokens"].as_array().map(Vec::len))
        }
        .await;
        match counted {
            Some(Some(count)) => {
                self.server
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .tokenize = Some(true);
                Some(count)
            }
            Some(None) => {
                self.server
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .tokenize = Some(false);
                None
            }
            None => None,
        }
    }

    /// Answer a question from retrieved context.
    pub async fn answer(&self, question: &str, context: &str) -> Result<String> {
        let prompt = Self::answer_prompt(question, context);
        self.complete(GENERATION_SYSTEM, &prompt).await
    }

    /// Answer a question from retrieved context, forwarding text deltas.
    ///
    /// Equivalent to [`Self::answer`] for the prompt, but returned text may be
    /// partial when [`StreamedAnswer::error`] is set.
    ///
    /// # Errors
    ///
    /// The provider failed before any text was delivered.
    pub async fn answer_stream<F>(
        &self,
        question: &str,
        context: &str,
        on_delta: F,
    ) -> Result<StreamedAnswer>
    where
        F: FnMut(&str) + Send,
    {
        let prompt = Self::answer_prompt(question, context);
        self.stream_complete(GENERATION_SYSTEM, &prompt, on_delta)
            .await
    }
}

/// Bytes of a streamed body, cut into lines before they are decoded.
///
/// A network chunk can end inside a multi-byte character, so a chunk is never
/// decoded on its own: a line is decoded once its `\n` has arrived.
#[derive(Default)]
struct LineBuffer(Vec<u8>);

impl LineBuffer {
    fn push(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }

    /// The next complete line, with its `\n`.
    fn next_line(&mut self) -> Option<String> {
        let position = self.0.iter().position(|byte| *byte == b'\n')?;
        let line: Vec<u8> = self.0.drain(..=position).collect();
        Some(String::from_utf8_lossy(&line).into_owned())
    }

    /// What is left after the last `\n`.
    fn rest(&mut self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut self.0)).into_owned()
    }
}

/// Read the response body as SSE and forward each text delta.
///
/// OpenAI and Azure share the `choices[].delta` shape; Anthropic and Gemini have
/// their own event payloads.
async fn consume_sse<F>(
    response: &mut reqwest::Response,
    kind: ChatKind,
    full: &mut String,
    emitted: &mut bool,
    on_delta: &mut F,
) -> std::result::Result<(), String>
where
    F: FnMut(&str),
{
    let mut buffer = LineBuffer::default();
    loop {
        let chunk = response.chunk().await.map_err(|error| error.to_string())?;
        let Some(bytes) = chunk else {
            break;
        };
        buffer.push(&bytes);
        while let Some(line) = buffer.next_line() {
            if process_stream_line(kind, &line, full, emitted, on_delta)? {
                return Ok(());
            }
        }
    }
    let rest = buffer.rest();
    if !rest.trim().is_empty() {
        process_stream_line(kind, &rest, full, emitted, on_delta)?;
    }
    Ok(())
}

/// Dispatch one SSE line to the parser of the provider's stream shape.
fn process_stream_line<F>(
    kind: ChatKind,
    line: &str,
    full: &mut String,
    emitted: &mut bool,
    on_delta: &mut F,
) -> std::result::Result<bool, String>
where
    F: FnMut(&str),
{
    match kind {
        ChatKind::Anthropic => process_anthropic_line(line, full, emitted, on_delta),
        ChatKind::Gemini => process_gemini_line(line, full, emitted, on_delta),
        // Bedrock is answered by one non-streaming call and never reaches an
        // SSE body; the arm keeps the dispatch exhaustive.
        ChatKind::Bedrock => Ok(false),
        // Azure reuses the OpenAI Chat Completions stream.
        ChatKind::OpenAi | ChatKind::Azure | ChatKind::Ollama => {
            Ok(process_sse_line(line, full, emitted, on_delta))
        }
    }
}

/// Read an Ollama NDJSON stream and forward each `message.content` delta.
async fn consume_ollama<F>(
    response: &mut reqwest::Response,
    full: &mut String,
    emitted: &mut bool,
    on_delta: &mut F,
) -> std::result::Result<(), String>
where
    F: FnMut(&str),
{
    let mut buffer = LineBuffer::default();
    loop {
        let chunk = response.chunk().await.map_err(|error| error.to_string())?;
        let Some(bytes) = chunk else {
            break;
        };
        buffer.push(&bytes);
        while let Some(line) = buffer.next_line() {
            if process_ollama_line(&line, full, emitted, on_delta)? {
                return Ok(());
            }
        }
    }
    let rest = buffer.rest();
    if !rest.trim().is_empty() {
        process_ollama_line(&rest, full, emitted, on_delta)?;
    }
    Ok(())
}

fn process_ollama_line<F>(
    line: &str,
    full: &mut String,
    emitted: &mut bool,
    on_delta: &mut F,
) -> std::result::Result<bool, String>
where
    F: FnMut(&str),
{
    let line = line.trim();
    if line.is_empty() {
        return Ok(false);
    }
    let payload: Value = serde_json::from_str(line)
        .map_err(|error| format!("Ollama stream is not JSON: {error}"))?;
    if let Some(error) = payload.get("error").and_then(Value::as_str) {
        return Err(error.to_string());
    }
    if let Some(text) = payload.pointer("/message/content").and_then(Value::as_str) {
        if !text.is_empty() {
            full.push_str(text);
            *emitted = true;
            on_delta(text);
        }
    }
    Ok(payload
        .get("done")
        .and_then(Value::as_bool)
        .unwrap_or(false))
}

fn ollama_text(payload: &Value) -> Option<String> {
    payload
        .pointer("/message/content")
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// Process one SSE line; returns `true` on the `[DONE]` marker.
fn process_sse_line<F>(line: &str, full: &mut String, emitted: &mut bool, on_delta: &mut F) -> bool
where
    F: FnMut(&str),
{
    let line = line.trim();
    if line.is_empty() || line.starts_with(':') {
        return false;
    }
    let Some(data) = line.strip_prefix("data:") else {
        return false;
    };
    let data = data.trim();
    if data == "[DONE]" {
        return true;
    }
    let Ok(payload) = serde_json::from_str::<Value>(data) else {
        return false;
    };
    if let Some(text) = delta_text(&payload) {
        full.push_str(&text);
        *emitted = true;
        on_delta(&text);
    }
    false
}

/// Process one Anthropic Messages SSE event.
///
/// Text arrives in `content_block_delta` events; `message_stop` (or the
/// `[DONE]` marker some proxies add) ends the stream. `ping`, `message_start`,
/// `content_block_start`/`content_block_stop` and other events are ignored.
fn process_anthropic_line<F>(
    line: &str,
    full: &mut String,
    emitted: &mut bool,
    on_delta: &mut F,
) -> std::result::Result<bool, String>
where
    F: FnMut(&str),
{
    let payload = match sse_payload(line) {
        SseLine::Ignore => return Ok(false),
        SseLine::Done => return Ok(true),
        SseLine::Payload(payload) => payload,
    };
    match payload.get("type").and_then(Value::as_str) {
        Some("content_block_delta") => {
            if let Some(text) = payload.pointer("/delta/text").and_then(Value::as_str) {
                if !text.is_empty() {
                    full.push_str(text);
                    *emitted = true;
                    on_delta(text);
                }
            }
            Ok(false)
        }
        Some("message_stop") => Ok(true),
        Some("error") => Err(payload
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or("Anthropic stream error")
            .to_string()),
        _ => Ok(false),
    }
}

/// Process one Gemini `streamGenerateContent` SSE event.
fn process_gemini_line<F>(
    line: &str,
    full: &mut String,
    emitted: &mut bool,
    on_delta: &mut F,
) -> std::result::Result<bool, String>
where
    F: FnMut(&str),
{
    let payload = match sse_payload(line) {
        SseLine::Ignore => return Ok(false),
        SseLine::Done => return Ok(true),
        SseLine::Payload(payload) => payload,
    };
    if let Some(message) = payload.pointer("/error/message").and_then(Value::as_str) {
        return Err(message.to_string());
    }
    if let Some(text) = gemini_text(&payload) {
        full.push_str(&text);
        *emitted = true;
        on_delta(&text);
    }
    Ok(false)
}

/// One decoded SSE line.
enum SseLine {
    /// Not a data line, or a malformed payload.
    Ignore,
    /// The `[DONE]` terminator.
    Done,
    /// A JSON event payload.
    Payload(Value),
}

/// Classify and decode an SSE line.
fn sse_payload(line: &str) -> SseLine {
    let line = line.trim();
    if line.is_empty() || line.starts_with(':') {
        return SseLine::Ignore;
    }
    let Some(data) = line.strip_prefix("data:") else {
        return SseLine::Ignore;
    };
    let data = data.trim();
    if data == "[DONE]" {
        return SseLine::Done;
    }
    match serde_json::from_str::<Value>(data) {
        Ok(payload) => SseLine::Payload(payload),
        Err(_) => SseLine::Ignore,
    }
}

fn anthropic_text(payload: &Value) -> Option<String> {
    let text = payload
        .get("content")?
        .as_array()?
        .iter()
        .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
        .filter_map(|block| block.get("text").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("");
    if text.trim().is_empty() {
        None
    } else {
        Some(text)
    }
}

fn gemini_text(payload: &Value) -> Option<String> {
    let parts = payload.pointer("/candidates/0/content/parts")?.as_array()?;
    let text = parts
        .iter()
        .filter_map(|part| part.get("text").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("");
    if text.trim().is_empty() {
        None
    } else {
        Some(text)
    }
}

/// Text of a Bedrock Converse response: `output.message.content[*].text`.
fn bedrock_text(payload: &Value) -> Option<String> {
    let content = payload.pointer("/output/message/content")?.as_array()?;
    let text = content
        .iter()
        .filter_map(|block| block.get("text").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("");
    if text.trim().is_empty() {
        None
    } else {
        Some(text)
    }
}

/// Text of a complete (non-stream) response for the selected protocol.
fn response_text(kind: ChatKind, payload: &Value) -> Option<String> {
    match kind {
        ChatKind::OpenAi | ChatKind::Azure => choice_text(payload),
        ChatKind::Ollama => ollama_text(payload),
        ChatKind::Anthropic => anthropic_text(payload),
        ChatKind::Gemini => gemini_text(payload),
        ChatKind::Bedrock => bedrock_text(payload),
    }
}

/// Error text for a failed response.
///
/// Anthropic and Gemini wrap failures in `{"error":{"message":"..."}}`;
/// Bedrock uses a flat `{"message": "..."}` (or `{"Message": "..."}`); other
/// providers return the raw body. Either way the text is truncated and the API
/// key, AWS credentials or request body is never included.
fn error_detail(kind: ChatKind, body: &str) -> String {
    if matches!(kind, ChatKind::Anthropic | ChatKind::Gemini) {
        if let Ok(payload) = serde_json::from_str::<Value>(body) {
            if let Some(message) = payload.pointer("/error/message").and_then(Value::as_str) {
                if !message.trim().is_empty() {
                    return message.chars().take(400).collect();
                }
            }
        }
    }
    if kind == ChatKind::Bedrock {
        if let Ok(payload) = serde_json::from_str::<Value>(body) {
            for pointer in ["/message", "/Message"] {
                if let Some(message) = payload.pointer(pointer).and_then(Value::as_str) {
                    if !message.trim().is_empty() {
                        return message.chars().take(400).collect();
                    }
                }
            }
        }
    }
    body.chars().take(400).collect()
}

fn delta_text(payload: &Value) -> Option<String> {
    let choice = payload.get("choices")?.get(0)?;
    if let Some(content) = choice.get("delta").and_then(|delta| delta.get("content")) {
        if let Some(text) = content_text(content) {
            return Some(text);
        }
    }
    if let Some(content) = choice
        .get("message")
        .and_then(|message| message.get("content"))
    {
        if let Some(text) = content_text(content) {
            return Some(text);
        }
    }
    choice
        .get("text")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
}

fn content_text(content: &Value) -> Option<String> {
    if let Some(text) = content.as_str() {
        if !text.trim().is_empty() {
            return Some(text.to_string());
        }
    }
    if let Some(parts) = content.as_array() {
        let text = parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("");
        if !text.trim().is_empty() {
            return Some(text);
        }
    }
    None
}

fn choice_text(payload: &Value) -> Option<String> {
    let choice = payload.get("choices")?.get(0)?;
    if let Some(content) = choice
        .get("message")
        .and_then(|message| message.get("content"))
    {
        if let Some(text) = content_text(content) {
            return Some(text);
        }
    }
    choice
        .get("text")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retries_wait_with_backoff_and_honour_retry_after() {
        let ms = Duration::from_millis;
        assert_eq!(retry_delay_with(1, None, 100), ms(200));
        assert_eq!(retry_delay_with(2, None, 100), ms(400));
        assert_eq!(retry_delay_with(1, None, 50), ms(100));
        assert_eq!(retry_delay_with(2, None, 150), ms(600));
        assert_eq!(
            retry_delay_with(1, Some(Duration::from_secs(3)), 100),
            Duration::from_secs(3)
        );
        assert_eq!(
            retry_delay_with(1, Some(Duration::from_secs(3600)), 100),
            MAX_RETRY_AFTER
        );
        assert_eq!(retry_delay_with(2, Some(Duration::ZERO), 100), ms(400));
        assert!((50..=150).contains(&random_percent()));

        let mut headers = reqwest::header::HeaderMap::new();
        assert_eq!(retry_after_header(&headers), None);
        headers.insert(reqwest::header::RETRY_AFTER, " 7 ".parse().unwrap());
        assert_eq!(retry_after_header(&headers), Some(Duration::from_secs(7)));
        headers.insert(
            reqwest::header::RETRY_AFTER,
            "Wed, 21 Oct 2026 07:28:00 GMT".parse().unwrap(),
        );
        assert_eq!(retry_after_header(&headers), None);
    }

    #[test]
    fn endpoint_appends_chat_completions_once() {
        let config = LlmConfig::new("http://localhost:11434/v1/", "qwen");
        assert_eq!(
            config.endpoint(false),
            "http://localhost:11434/v1/chat/completions"
        );
        let config = LlmConfig::new("http://localhost/v1/chat/completions", "qwen");
        assert_eq!(
            config.endpoint(false),
            "http://localhost/v1/chat/completions"
        );
    }

    #[test]
    fn history_and_overrides_reach_the_provider_bodies() {
        let history = vec![
            ChatTurn {
                role: "user".into(),
                content: "первый вопрос".into(),
            },
            ChatTurn {
                role: "assistant".into(),
                content: "первый ответ".into(),
            },
        ];
        let overrides = ChatOverrides {
            temperature: Some(0.4),
            max_tokens: Some(64),
        };

        let openai = LlmConfig::new("http://host/v1", "m");
        let body = openai.request_body_with("sys", &history, "второй вопрос", false, overrides);
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(messages[1]["content"], "первый вопрос");
        assert_eq!(messages[2]["role"], "assistant");
        assert_eq!(messages[3]["content"], "второй вопрос");
        assert_eq!(body["temperature"], 0.4);
        assert_eq!(body["max_tokens"], 64);

        let ollama = LlmConfig::new("http://host", "m").with_kind(ChatKind::Ollama);
        let body = ollama.request_body_with("sys", &history, "q", true, overrides);
        assert_eq!(body["options"]["temperature"], 0.4);
        assert_eq!(body["options"]["num_predict"], 64);
        assert_eq!(body["stream"], true);

        // Anthropic drops a leading assistant and merges adjacent same-role
        // turns (including the final user message) but keeps the order.
        let anthropic =
            LlmConfig::new("https://api.anthropic.com", "claude").with_kind(ChatKind::Anthropic);
        let history = vec![
            ChatTurn {
                role: "assistant".into(),
                content: "лишний".into(),
            },
            ChatTurn {
                role: "user".into(),
                content: "у1".into(),
            },
            ChatTurn {
                role: "user".into(),
                content: "у2".into(),
            },
        ];
        let body = anthropic.request_body_with("sys", &history, "у3", false, overrides);
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0]["role"], "user");
        assert_eq!(messages[0]["content"], "у1\n\nу2\n\nу3");

        let gemini = LlmConfig::new("https://host/v1beta", "g").with_kind(ChatKind::Gemini);
        let history = vec![
            ChatTurn {
                role: "user".into(),
                content: "у1".into(),
            },
            ChatTurn {
                role: "assistant".into(),
                content: "о1".into(),
            },
        ];
        let body = gemini.request_body_with("sys", &history, "q", false, overrides);
        let contents = body["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 3);
        assert_eq!(contents[0]["role"], "user");
        assert_eq!(contents[1]["role"], "model");
        assert_eq!(contents[2]["role"], "user");
        assert_eq!(body["generationConfig"]["maxOutputTokens"], 64);
    }

    #[test]
    fn anthropic_endpoint_keeps_v1_and_messages() {
        let config =
            LlmConfig::new("https://api.anthropic.com", "claude").with_kind(ChatKind::Anthropic);
        assert_eq!(
            config.endpoint(false),
            "https://api.anthropic.com/v1/messages"
        );
        let config =
            LlmConfig::new("https://proxy/anthropic/v1", "claude").with_kind(ChatKind::Anthropic);
        assert_eq!(
            config.endpoint(false),
            "https://proxy/anthropic/v1/messages"
        );
        let config = LlmConfig::new("https://proxy/anthropic/v1/messages", "claude")
            .with_kind(ChatKind::Anthropic);
        assert_eq!(
            config.endpoint(false),
            "https://proxy/anthropic/v1/messages"
        );
        assert_eq!(config.endpoint(true), config.endpoint(false));
    }

    #[test]
    fn gemini_endpoint_uses_model_and_stream_variant() {
        let config = LlmConfig::new(
            "https://generativelanguage.googleapis.com/v1beta",
            "gemini-2.0",
        )
        .with_kind(ChatKind::Gemini);
        assert_eq!(
            config.endpoint(false),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0:generateContent"
        );
        assert_eq!(
            config.endpoint(true),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0:streamGenerateContent?alt=sse"
        );
        let full = LlmConfig::new("https://host/v1beta/models/m:generateContent", "ignored")
            .with_kind(ChatKind::Gemini);
        assert_eq!(
            full.endpoint(false),
            "https://host/v1beta/models/m:generateContent"
        );
    }

    #[test]
    fn azure_endpoint_builds_a_deployment_url_once() {
        let config =
            LlmConfig::new("https://res.openai.azure.com", "deploy").with_kind(ChatKind::Azure);
        assert_eq!(
            config.endpoint(false),
            "https://res.openai.azure.com/openai/deployments/deploy/chat/completions?api-version=2024-10-21"
        );
        let deployment = LlmConfig::new(
            "https://res.openai.azure.com/openai/deployments/other",
            "deploy",
        )
        .with_kind(ChatKind::Azure);
        assert_eq!(
            deployment.endpoint(false),
            "https://res.openai.azure.com/openai/deployments/other/chat/completions?api-version=2024-10-21"
        );
        let full = LlmConfig::new(
            "https://res.openai.azure.com/openai/deployments/other/chat/completions?api-version=2025-01-01",
            "deploy",
        )
        .with_kind(ChatKind::Azure);
        assert_eq!(
            full.endpoint(false),
            "https://res.openai.azure.com/openai/deployments/other/chat/completions?api-version=2025-01-01"
        );
    }

    #[test]
    fn bedrock_endpoint_and_body_follow_converse() {
        let config = LlmConfig::new("", "m")
            .with_kind(ChatKind::Bedrock)
            .with_bedrock(None, "eu-central-1");
        assert_eq!(
            config.endpoint(false),
            "https://bedrock-runtime.eu-central-1.amazonaws.com/model/m/converse"
        );
        assert_eq!(config.endpoint(true), config.endpoint(false));
        assert!(ChatClient::new(config).is_ok());

        let marker = LlmConfig::new("bedrock", "m")
            .with_kind(ChatKind::Bedrock)
            .with_bedrock(None, "us-west-2");
        assert_eq!(
            marker.endpoint(false),
            "https://bedrock-runtime.us-west-2.amazonaws.com/model/m/converse"
        );

        let gateway = LlmConfig::new("https://gateway.example/model/m/converse", "ignored")
            .with_kind(ChatKind::Bedrock);
        assert_eq!(
            gateway.endpoint(false),
            "https://gateway.example/model/m/converse"
        );

        let root = LlmConfig::new("https://gateway.example", "m").with_kind(ChatKind::Bedrock);
        assert_eq!(
            root.endpoint(false),
            "https://gateway.example/model/m/converse"
        );

        let history = vec![
            ChatTurn {
                role: "assistant".into(),
                content: "dropped".into(),
            },
            ChatTurn {
                role: "user".into(),
                content: "u1".into(),
            },
            ChatTurn {
                role: "user".into(),
                content: "u2".into(),
            },
        ];
        let overrides = ChatOverrides {
            temperature: Some(0.2),
            max_tokens: Some(32),
        };
        let body = root.request_body_with("sys", &history, "u3", true, overrides);
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0]["role"], "user");
        assert_eq!(messages[0]["content"][0]["text"], "u1\n\nu2\n\nu3");
        assert_eq!(body["system"][0]["text"], "sys");
        assert_eq!(body["inferenceConfig"]["maxTokens"], 32);
        assert_eq!(body["inferenceConfig"]["temperature"], 0.2);
        assert!(body.get("model").is_none());
        assert!(body.get("stream").is_none());

        let payload = json!({"output":{"message":{"content":[{"text":"a"},{"text":"b"}]}}});
        assert_eq!(bedrock_text(&payload).as_deref(), Some("ab"));
        assert_eq!(
            error_detail(
                ChatKind::Bedrock,
                &json!({"message": "bad model"}).to_string()
            ),
            "bad model"
        );
        assert_eq!(
            error_detail(
                ChatKind::Bedrock,
                &json!({"Message": "Bad Model"}).to_string()
            ),
            "Bad Model"
        );
    }

    #[test]
    fn bedrock_debug_hides_credentials() {
        let credentials = AwsCredentials {
            access_key: "AKIDEXAMPLE".into(),
            secret_key: "top-secret".into(),
            session_token: Some("token-value".into()),
        };
        let config = LlmConfig::new("", "m")
            .with_kind(ChatKind::Bedrock)
            .with_bedrock(Some(credentials), "us-east-1");
        let rendered = format!("{config:?}");
        assert!(!rendered.contains("top-secret"), "{rendered}");
        assert!(!rendered.contains("token-value"), "{rendered}");
        assert!(rendered.contains("bedrock"), "{rendered}");
    }

    #[test]
    fn debug_hides_the_api_key() {
        let config =
            LlmConfig::new("http://localhost", "model").with_api_key(Some("secret".into()));
        let rendered = format!("{config:?}");
        assert!(!rendered.contains("secret"));
        assert!(rendered.contains("***"));
    }

    #[test]
    fn provider_text_parsers_concatenate_blocks() {
        let anthropic = json!({"content":[
            {"type":"text","text":"a"},
            {"type":"thinking","thinking":"x"},
            {"type":"text","text":"b"}
        ]});
        assert_eq!(anthropic_text(&anthropic).as_deref(), Some("ab"));
        let gemini = json!({"candidates":[{"content":{"parts":[{"text":"a"},{"text":"b"}]}}]});
        assert_eq!(gemini_text(&gemini).as_deref(), Some("ab"));
        assert!(gemini_text(&json!({"candidates":[]})).is_none());
    }

    #[test]
    fn provider_errors_report_the_message_without_the_key() {
        let body = json!({"error": {"message": "bad model", "api_key": "secret"}}).to_string();
        assert_eq!(error_detail(ChatKind::Anthropic, &body), "bad model");
        assert_eq!(error_detail(ChatKind::Gemini, &body), "bad model");
        assert_eq!(error_detail(ChatKind::OpenAi, &body), body);
    }

    #[test]
    fn text_can_come_from_string_or_parts() {
        let string = json!({"choices":[{"message":{"content":"hello"}}]});
        assert_eq!(choice_text(&string).as_deref(), Some("hello"));
        let parts = json!({"choices":[{"message":{"content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}}]});
        assert_eq!(choice_text(&parts).as_deref(), Some("ab"));
        let legacy = json!({"choices":[{"text":"old"}]});
        assert_eq!(choice_text(&legacy).as_deref(), Some("old"));
        assert!(choice_text(&json!({"choices":[]})).is_none());
    }

    #[test]
    fn empty_configuration_is_rejected() {
        let client = ChatClient::new(LlmConfig::new("", "model"));
        assert!(client.is_err());
        let client = ChatClient::new(LlmConfig::new("http://localhost", ""));
        assert!(client.is_err());
    }

    #[test]
    fn lines_survive_a_cut_at_any_byte() {
        let text = "data: Сталь, ЖЕЛЕЗО\n\ndata: Ещё строка\n";
        let bytes = text.as_bytes();
        for cut in 0..=bytes.len() {
            let mut buffer = LineBuffer::default();
            let mut lines = Vec::new();
            for part in [&bytes[..cut], &bytes[cut..]] {
                buffer.push(part);
                while let Some(line) = buffer.next_line() {
                    lines.push(line);
                }
            }
            assert_eq!(lines.concat(), text, "cut at {cut}");
            assert_eq!(lines.len(), 3, "cut at {cut}");
            assert!(buffer.rest().is_empty());
        }
        let mut buffer = LineBuffer::default();
        buffer.push("без перевода".as_bytes());
        assert!(buffer.next_line().is_none());
        assert_eq!(buffer.rest(), "без перевода");
    }

    #[test]
    fn sse_lines_forward_deltas_and_stop_on_done() {
        let mut full = String::new();
        let mut emitted = false;
        let mut deltas = Vec::new();
        let mut sink = |delta: &str| deltas.push(delta.to_string());
        assert!(!process_sse_line(
            "data: {\"choices\":[{\"delta\":{\"content\":\"При\"}}]}",
            &mut full,
            &mut emitted,
            &mut sink
        ));
        assert!(!process_sse_line(
            "data: {\"choices\":[{\"delta\":{\"content\":\"вет\"}}]}",
            &mut full,
            &mut emitted,
            &mut sink
        ));
        assert!(process_sse_line(
            "data: [DONE]",
            &mut full,
            &mut emitted,
            &mut sink
        ));
        assert_eq!(full, "Привет");
        assert_eq!(deltas, vec!["При".to_string(), "вет".to_string()]);
        assert!(emitted);
    }

    #[test]
    fn sse_ignores_keepalive_and_malformed_lines() {
        let mut full = String::new();
        let mut emitted = false;
        let mut sink = |_delta: &str| {};
        assert!(!process_sse_line(
            ": ping",
            &mut full,
            &mut emitted,
            &mut sink
        ));
        assert!(!process_sse_line(
            "event: message",
            &mut full,
            &mut emitted,
            &mut sink
        ));
        assert!(!process_sse_line(
            "data: not-json",
            &mut full,
            &mut emitted,
            &mut sink
        ));
        assert!(full.is_empty());
        assert!(!emitted);
    }

    #[test]
    fn streamed_content_can_arrive_in_parts_or_as_text() {
        let delta = json!({"choices":[{"delta":{"content":"a"}}]});
        assert_eq!(delta_text(&delta).as_deref(), Some("a"));
        let parts = json!({"choices":[{"delta":{"content":[{"text":"a"},{"text":"b"}]}}]});
        assert_eq!(delta_text(&parts).as_deref(), Some("ab"));
        let legacy = json!({"choices":[{"text":"old"}]});
        assert_eq!(delta_text(&legacy).as_deref(), Some("old"));
        assert!(delta_text(&json!({"choices":[{"delta":{"content":null}}]})).is_none());
    }
}
