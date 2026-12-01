//! Optional vision-model descriptions for images extracted from documents.
//!
//! A document often carries a scan, a seal, a chart or a photograph whose text
//! never reaches the chunker. When a vision provider is configured, each
//! extracted asset is described once and the description is appended to the
//! asset marker, so the ordinary text pipeline can retrieve it.
//!
//! The feature is fail-open: a provider error, an unsupported image or a
//! malformed answer leaves the marker with its alt text and never fails the
//! document. Descriptions are cached on the asset record together with the
//! binding that produced them; the same bytes are not described twice.
//!
//! Protocols:
//!
//! | Kind | Request | Image field |
//! |---|---|---|
//! | OpenAI-compatible | `POST {base}/v1/chat/completions` | `content[].image_url.url` as a data URI |
//! | Ollama | `POST {base}/api/chat` | `messages[].images[]` as raw base64 |
//! | Anthropic | `POST {base}/v1/messages` | `content[].source` base64 block |
//! | Gemini | `POST {base}/models/{model}:generateContent` | `contents[].parts[].inlineData` |
//! | Azure OpenAI | `POST {base}/openai/deployments/{model}/chat/completions` | `image_url` data URI |

use std::fmt;
use std::time::Duration;

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use serde_json::{json, Value};

use crate::error::{Error, Result};

/// Largest image sent to a vision provider.
pub const MAX_IMAGE_BYTES: usize = 8 * 1024 * 1024;

/// Which request/response shape to use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VlmKind {
    /// OpenAI-compatible Chat Completions with an `image_url` part.
    #[default]
    OpenAi,
    /// Native Ollama `/api/chat` with an `images` array.
    Ollama,
    /// Anthropic Messages API with base64 image blocks.
    Anthropic,
    /// Google Gemini `generateContent` with `inlineData` parts.
    Gemini,
    /// Azure OpenAI deployment using the OpenAI vision shape.
    Azure,
}

/// Version header required by the Anthropic Messages API.
const ANTHROPIC_VERSION: &str = "2023-06-01";

/// Stable Azure OpenAI API version used when the URL does not name one.
const AZURE_API_VERSION: &str = "2024-10-21";

impl VlmKind {
    /// Parse `RUSTRAG_VLM_KIND` / `--vlm-kind`.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "openai" | "openai-compatible" | "vllm" | "generic" => Some(Self::OpenAi),
            "ollama" => Some(Self::Ollama),
            "anthropic" | "claude" => Some(Self::Anthropic),
            "gemini" | "google" => Some(Self::Gemini),
            "azure" | "azure-openai" => Some(Self::Azure),
            _ => None,
        }
    }

    /// Stable name used in the asset binding.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Ollama => "ollama",
            Self::Anthropic => "anthropic",
            Self::Gemini => "gemini",
            Self::Azure => "azure",
        }
    }
}

/// Vision endpoint and policy.
#[derive(Clone)]
pub struct VlmConfig {
    /// Base URL or a full chat endpoint.
    pub endpoint: String,
    /// Provider model name.
    pub model: String,
    /// Request/response shape.
    pub kind: VlmKind,
    /// Per-request timeout.
    pub timeout: Duration,
    /// Optional bearer token (`RUSTRAG_VLM_API_KEY`).
    pub api_key: Option<String>,
    /// Maximum answer length.
    pub max_tokens: usize,
}

impl fmt::Debug for VlmConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VlmConfig")
            .field("endpoint", &self.endpoint)
            .field("model", &self.model)
            .field("kind", &self.kind)
            .field("timeout", &self.timeout)
            .field("max_tokens", &self.max_tokens)
            .field("api_key", &self.api_key.as_ref().map(|_| "***"))
            .finish()
    }
}

impl VlmConfig {
    /// Build a configuration from an endpoint and a model.
    pub fn new(endpoint: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            model: model.into(),
            kind: VlmKind::default(),
            timeout: Duration::from_secs(120),
            api_key: None,
            max_tokens: 320,
        }
    }

    /// Read `RUSTRAG_VLM_URL`, `RUSTRAG_VLM_MODEL`, `RUSTRAG_VLM_KIND`,
    /// `RUSTRAG_VLM_TIMEOUT`, `RUSTRAG_VLM_MAX_TOKENS` and `RUSTRAG_VLM_API_KEY`.
    ///
    /// Returns `None` unless both the endpoint and the model are present.
    pub fn from_env() -> Option<Self> {
        let endpoint = std::env::var("RUSTRAG_VLM_URL").ok()?;
        let model = std::env::var("RUSTRAG_VLM_MODEL").ok()?;
        if endpoint.trim().is_empty() || model.trim().is_empty() {
            return None;
        }
        let mut config = Self::new(endpoint.trim(), model.trim());
        if let Ok(kind) = std::env::var("RUSTRAG_VLM_KIND") {
            if let Some(kind) = VlmKind::parse(&kind) {
                config.kind = kind;
            }
        }
        if let Ok(seconds) = std::env::var("RUSTRAG_VLM_TIMEOUT") {
            if let Ok(seconds) = seconds.parse::<u64>() {
                config.timeout = Duration::from_secs(seconds.clamp(1, 600));
            }
        }
        if let Ok(tokens) = std::env::var("RUSTRAG_VLM_MAX_TOKENS") {
            if let Ok(tokens) = tokens.parse::<usize>() {
                config.max_tokens = tokens.clamp(32, 4096);
            }
        }
        config.api_key = std::env::var("RUSTRAG_VLM_API_KEY")
            .ok()
            .filter(|key| !key.trim().is_empty());
        Some(config)
    }

    /// Provider binding recorded on the asset (`openai:qwen2.5-vl`).
    pub fn binding(&self) -> String {
        format!("{}:{}", self.kind.as_str(), self.model)
    }

    /// Full endpoint for the selected protocol.
    pub fn resolved_endpoint(&self) -> String {
        let base = self.endpoint.trim_end_matches('/');
        let model = self.model.trim();
        match self.kind {
            VlmKind::OpenAi => {
                if base.ends_with("/chat/completions") {
                    base.to_string()
                } else if base.ends_with("/v1") {
                    format!("{base}/chat/completions")
                } else {
                    format!("{base}/v1/chat/completions")
                }
            }
            VlmKind::Ollama => {
                if base.ends_with("/api/chat") {
                    base.to_string()
                } else {
                    format!("{base}/api/chat")
                }
            }
            VlmKind::Anthropic => {
                if base.ends_with("/messages") {
                    base.to_string()
                } else if base.ends_with("/v1") {
                    format!("{base}/messages")
                } else {
                    format!("{base}/v1/messages")
                }
            }
            VlmKind::Gemini => {
                if base.contains(":generateContent") {
                    base.to_string()
                } else {
                    let root = if base.ends_with("/v1beta")
                        || base.ends_with("/v1")
                        || base.ends_with("/v1alpha")
                    {
                        base.to_string()
                    } else {
                        format!("{base}/v1beta")
                    };
                    format!("{root}/models/{model}:generateContent")
                }
            }
            VlmKind::Azure => {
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
        }
    }
}

/// HTTP client for one vision provider.
pub struct VisionClient {
    config: VlmConfig,
    client: reqwest::Client,
}

impl VisionClient {
    /// Build a client from the configuration.
    ///
    /// # Errors
    ///
    /// The HTTP client cannot be constructed.
    pub fn new(config: VlmConfig) -> Result<Self> {
        let client = reqwest::Client::builder()
            .timeout(config.timeout)
            .build()
            .map_err(|error| Error::Message(format!("cannot build the VLM client: {error}")))?;
        Ok(Self { config, client })
    }

    /// Provider configuration.
    pub fn config(&self) -> &VlmConfig {
        &self.config
    }

    /// Describe one image.
    ///
    /// `alt` is the caption or alternative text from the source document; it is
    /// passed as context, never as a substitute for looking at the image.
    ///
    /// # Errors
    ///
    /// An image above [`MAX_IMAGE_BYTES`], a network failure, a non-success
    /// status, or a response without a text answer. The caller keeps the marker
    /// without a description.
    pub async fn describe(&self, mime: &str, bytes: &[u8], alt: &str) -> Result<String> {
        if bytes.is_empty() {
            return Err(Error::Message("image is empty".into()));
        }
        if bytes.len() > MAX_IMAGE_BYTES {
            return Err(Error::Message(format!(
                "image is {} bytes, above the {MAX_IMAGE_BYTES}-byte VLM cap",
                bytes.len()
            )));
        }
        let prompt = prompt(alt);
        let encoded = BASE64.encode(bytes);
        let body = match self.config.kind {
            VlmKind::OpenAi => json!({
                "model": self.config.model,
                "max_tokens": self.config.max_tokens,
                "temperature": 0.1,
                "messages": [
                    { "role": "system", "content": SYSTEM },
                    { "role": "user", "content": [
                        { "type": "text", "text": prompt },
                        { "type": "image_url", "image_url": {
                            "url": format!("data:{mime};base64,{encoded}")
                        } }
                    ] }
                ]
            }),
            VlmKind::Ollama => json!({
                "model": self.config.model,
                "stream": false,
                "options": { "temperature": 0.1, "num_predict": self.config.max_tokens },
                "messages": [
                    { "role": "system", "content": SYSTEM },
                    { "role": "user", "content": prompt, "images": [encoded] }
                ]
            }),
            VlmKind::Anthropic => json!({
                "model": self.config.model,
                "max_tokens": self.config.max_tokens,
                "temperature": 0,
                "system": SYSTEM,
                "messages": [
                    { "role": "user", "content": [
                        { "type": "image", "source": {
                            "type": "base64",
                            "media_type": mime,
                            "data": encoded
                        } },
                        { "type": "text", "text": prompt }
                    ] }
                ]
            }),
            VlmKind::Gemini => json!({
                "systemInstruction": { "parts": [{ "text": SYSTEM }] },
                "contents": [
                    { "role": "user", "parts": [
                        { "inlineData": { "mimeType": mime, "data": encoded } },
                        { "text": prompt }
                    ] }
                ],
                "generationConfig": {
                    "temperature": 0,
                    "maxOutputTokens": self.config.max_tokens
                }
            }),
            // Azure selects the deployment from the URL, not the body.
            VlmKind::Azure => json!({
                "max_tokens": self.config.max_tokens,
                "temperature": 0.1,
                "messages": [
                    { "role": "system", "content": SYSTEM },
                    { "role": "user", "content": [
                        { "type": "text", "text": prompt },
                        { "type": "image_url", "image_url": {
                            "url": format!("data:{mime};base64,{encoded}")
                        } }
                    ] }
                ]
            }),
        };
        let mut request = self
            .client
            .post(self.config.resolved_endpoint())
            .json(&body);
        request = match self.config.kind {
            VlmKind::Anthropic => {
                let request = match &self.config.api_key {
                    Some(key) => request.header("x-api-key", key),
                    None => request,
                };
                request.header("anthropic-version", ANTHROPIC_VERSION)
            }
            VlmKind::Gemini => match &self.config.api_key {
                Some(key) => request.header("x-goog-api-key", key),
                None => request,
            },
            VlmKind::Azure => match &self.config.api_key {
                Some(key) => request.header("api-key", key),
                None => request,
            },
            VlmKind::OpenAi | VlmKind::Ollama => match &self.config.api_key {
                Some(key) => request.bearer_auth(key),
                None => request,
            },
        };
        let response = request.send().await.map_err(|error| {
            Error::Message(format!(
                "vlm request to {} failed: {}",
                self.config.resolved_endpoint(),
                error.without_url()
            ))
        })?;
        let status = response.status();
        let text = response
            .text()
            .await
            .map_err(|error| Error::Message(format!("vlm response could not be read: {error}")))?;
        if !status.is_success() {
            let preview: String = text.chars().take(400).collect();
            return Err(Error::Message(format!("vlm returned {status}: {preview}")));
        }
        parse_answer(self.config.kind, &text)
    }
}

const SYSTEM: &str = "You describe images from business and technical documents for a search \
index. Answer in 1-4 short sentences. State what the image shows (photograph, scan, print, stamp, \
signature, chart, diagram, table, logo), any visible names, dates and amounts, and for a chart its \
values. Do not invent what is not visible; if the image is unreadable, say so.";

fn prompt(alt: &str) -> String {
    let alt = alt.trim();
    if alt.is_empty() {
        "Describe this image for a search index.".to_string()
    } else {
        format!(
            "Describe this image for a search index. The document caption is: \"{alt}\". \
             Do not treat the caption as evidence of anything not visible in the image itself."
        )
    }
}

fn parse_answer(kind: VlmKind, body: &str) -> Result<String> {
    let value: Value = serde_json::from_str(body).map_err(|error| {
        let preview: String = body.chars().take(400).collect();
        Error::Message(format!("vlm response is not JSON ({error}): {preview}"))
    })?;
    let text = match kind {
        VlmKind::Anthropic => {
            // Messages API: content[*].text blocks.
            let blocks = value
                .get("content")
                .and_then(Value::as_array)
                .ok_or_else(|| Error::Message("vlm response has no content".into()))?;
            blocks
                .iter()
                .filter_map(|block| block.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("")
        }
        VlmKind::Gemini => {
            // generateContent: candidates[0].content.parts[*].text.
            let parts = value
                .pointer("/candidates/0/content/parts")
                .and_then(Value::as_array)
                .ok_or_else(|| Error::Message("vlm response has no parts".into()))?;
            parts
                .iter()
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("")
        }
        // OpenAI-compatible and Azure: choices[0].message.content.
        // Ollama: message.content.
        VlmKind::OpenAi | VlmKind::Ollama | VlmKind::Azure => {
            let message = value
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|choices| choices.first())
                .and_then(|choice| choice.get("message"))
                .or_else(|| value.get("message"))
                .ok_or_else(|| Error::Message("vlm response has no message".into()))?;
            let content = message
                .get("content")
                .ok_or_else(|| Error::Message("vlm response has no content".into()))?;
            match content {
                Value::String(text) => text.clone(),
                // Some OpenAI-compatible servers return content parts.
                Value::Array(parts) => parts
                    .iter()
                    .filter_map(|part| part.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join(" "),
                _ => String::new(),
            }
        }
    };
    let text = text.trim().to_string();
    if text.is_empty() {
        return Err(Error::Message("vlm returned an empty description".into()));
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_and_binding_are_stable() {
        let openai = VlmConfig::new("http://host:8000", "qwen2.5-vl");
        assert_eq!(
            openai.resolved_endpoint(),
            "http://host:8000/v1/chat/completions"
        );
        assert_eq!(openai.binding(), "openai:qwen2.5-vl");
        let full = VlmConfig::new("http://host/v1/chat/completions", "m");
        assert_eq!(full.resolved_endpoint(), "http://host/v1/chat/completions");

        let mut ollama = VlmConfig::new("http://host:11434", "llava");
        ollama.kind = VlmKind::Ollama;
        assert_eq!(ollama.resolved_endpoint(), "http://host:11434/api/chat");
        assert_eq!(ollama.binding(), "ollama:llava");
    }

    #[test]
    fn chat_provider_endpoints_are_built_once() {
        let mut anthropic = VlmConfig::new("https://api.anthropic.com", "claude-sonnet-4");
        anthropic.kind = VlmKind::Anthropic;
        assert_eq!(
            anthropic.resolved_endpoint(),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(anthropic.binding(), "anthropic:claude-sonnet-4");
        let mut anthropic_v1 = VlmConfig::new("https://proxy/v1", "m");
        anthropic_v1.kind = VlmKind::Anthropic;
        assert_eq!(
            anthropic_v1.resolved_endpoint(),
            "https://proxy/v1/messages"
        );
        let mut anthropic_full = VlmConfig::new("https://proxy/v1/messages/", "m");
        anthropic_full.kind = VlmKind::Anthropic;
        assert_eq!(
            anthropic_full.resolved_endpoint(),
            "https://proxy/v1/messages"
        );

        let mut gemini = VlmConfig::new("https://generativelanguage.googleapis.com", "gemini-2.0");
        gemini.kind = VlmKind::Gemini;
        assert_eq!(
            gemini.resolved_endpoint(),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0:generateContent"
        );
        assert_eq!(gemini.binding(), "gemini:gemini-2.0");
        let mut gemini_v1 = VlmConfig::new("https://host/v1", "m");
        gemini_v1.kind = VlmKind::Gemini;
        assert_eq!(
            gemini_v1.resolved_endpoint(),
            "https://host/v1/models/m:generateContent"
        );
        let mut gemini_full = VlmConfig::new("https://host/v1beta/models/m:generateContent", "m");
        gemini_full.kind = VlmKind::Gemini;
        assert_eq!(
            gemini_full.resolved_endpoint(),
            "https://host/v1beta/models/m:generateContent"
        );

        let mut azure = VlmConfig::new("https://res.openai.azure.com", "deploy");
        azure.kind = VlmKind::Azure;
        assert_eq!(
            azure.resolved_endpoint(),
            "https://res.openai.azure.com/openai/deployments/deploy/chat/completions?api-version=2024-10-21"
        );
        assert_eq!(azure.binding(), "azure:deploy");
        let mut azure_full = VlmConfig::new(
            "https://res.openai.azure.com/openai/deployments/x/chat/completions?api-version=2025-01-01",
            "deploy",
        );
        azure_full.kind = VlmKind::Azure;
        assert_eq!(
            azure_full.resolved_endpoint(),
            "https://res.openai.azure.com/openai/deployments/x/chat/completions?api-version=2025-01-01"
        );
    }

    #[test]
    fn debug_hides_the_key() {
        let mut config = VlmConfig::new("http://host", "m");
        config.api_key = Some("secret".into());
        let debug = format!("{config:?}");
        assert!(!debug.contains("secret"));
        assert!(debug.contains("***"));
    }

    #[test]
    fn answers_from_every_protocol_are_read() {
        assert_eq!(
            parse_answer(
                VlmKind::OpenAi,
                r#"{"choices":[{"message":{"content":"Печать"}}]}"#
            )
            .unwrap(),
            "Печать"
        );
        assert_eq!(
            parse_answer(VlmKind::Ollama, r#"{"message":{"content":"Схема"}}"#).unwrap(),
            "Схема"
        );
        assert_eq!(
            parse_answer(
                VlmKind::Azure,
                r#"{"choices":[{"message":{"content":"Дата"}}]}"#
            )
            .unwrap(),
            "Дата"
        );
        assert_eq!(
            parse_answer(
                VlmKind::Anthropic,
                r#"{"content":[{"type":"text","text":"Печать "},{"type":"text","text":"и подпись."}]}"#
            )
            .unwrap(),
            "Печать и подпись."
        );
        assert_eq!(
            parse_answer(
                VlmKind::Gemini,
                r#"{"candidates":[{"content":{"parts":[{"text":"Схема "},{"text":"зала."}]}}]}"#
            )
            .unwrap(),
            "Схема зала."
        );
        assert!(parse_answer(VlmKind::OpenAi, r#"{"choices":[]}"#).is_err());
        assert!(parse_answer(VlmKind::Anthropic, r#"{}"#).is_err());
        assert!(parse_answer(VlmKind::Gemini, r#"{"candidates":[]}"#).is_err());
    }
}
