//! Ollama-compatible API (`/api/*`) for clients such as Open WebUI.
//!
//! the reference implementation exposes itself as an Ollama model: `/api/version` and `/api/tags`
//! advertise it, `/api/chat` routes a chat through RAG, and `/api/generate`
//! forwards a raw prompt to the configured provider. The wire format below
//! matches Ollama's NDJSON responses; the RAG answer itself is the same one
//! `/query` returns, so `llm_generated` semantics are unchanged (an unconfigured
//! provider returns retrieved context, never a fabricated answer).

use std::convert::Infallible;
use std::time::Instant;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use super::query::{prepare, QueryRequest};
use super::{default_name, timestamp};
use crate::api::{ApiError, AppState};
use crate::retrieval::RetrievalMode;

/// Simulated Ollama version reported by `/api/version`.
const OLLAMA_VERSION: &str = "0.9.3";
const NO_CONTEXT: &str = "No relevant context found in this workspace.";

#[derive(Debug, Default, Deserialize)]
struct ChatMessage {
    #[serde(default)]
    role: String,
    #[serde(default)]
    content: String,
    /// Base64-encoded images attached by an Ollama client.
    #[serde(default)]
    images: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ChatBody {
    #[serde(default)]
    messages: Vec<ChatMessage>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    options: Option<ChatOptions>,
}

#[derive(Debug, Default, Deserialize)]
struct GenerateBody {
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    options: Option<ChatOptions>,
}

/// The subset of Ollama's `options` a direct prompt can honour.
///
/// RAG answers keep the configured generation settings: a client must not be
/// able to change retrieval or the answer budget through a compatibility field.
#[derive(Debug, Default, Deserialize)]
struct ChatOptions {
    #[serde(default)]
    temperature: Option<f64>,
    /// Ollama's name for the output-token cap.
    #[serde(default)]
    num_predict: Option<i64>,
}

impl ChatOptions {
    fn overrides(&self) -> crate::llm::ChatOverrides {
        crate::llm::ChatOverrides {
            temperature: self.temperature.map(|value| value.clamp(0.0, 2.0)),
            max_tokens: self
                .num_predict
                .filter(|value| *value > 0)
                .map(|value| value.min(8192) as u32),
        }
    }
}

/// At most this many images from one chat message are described.
const MAX_IMAGES: usize = 4;

pub(super) async fn version(State(_state): State<AppState>) -> Json<Value> {
    Json(json!({ "version": OLLAMA_VERSION }))
}

pub(super) async fn tags(State(state): State<AppState>) -> Json<Value> {
    Json(json!({ "models": [model_entry(&state, true)] }))
}

pub(super) async fn ps(State(state): State<AppState>) -> Json<Value> {
    Json(json!({ "models": [model_entry(&state, false)] }))
}

fn model_entry(state: &AppState, with_details: bool) -> Value {
    let model = state
        .llm
        .as_ref()
        .map(|client| client.config().model.clone())
        .unwrap_or_else(|| "rustrag".to_string());
    let mut entry = json!({
        "name": model,
        "model": model,
        "modified_at": timestamp(),
        "size": 0,
        "digest": "rustrag",
    });
    if with_details {
        entry["details"] = json!({
            "parent_model": "",
            "format": "gguf",
            "family": "rustrag",
            "families": ["rustrag"],
            "parameter_size": "unknown",
            "quantization_level": "unknown"
        });
    } else {
        entry["details"] = json!({
            "parent_model": "",
            "format": "gguf",
            "family": "rustrag",
            "families": ["rustrag"],
            "parameter_size": "unknown",
            "quantization_level": "unknown"
        });
        entry["expires_at"] = json!("2050-12-31T14:38:31Z");
        entry["size_vram"] = json!(0);
    }
    entry
}

/// Parse `/api/chat`.
///
/// The body is read as bytes because Ollama clients may send
/// `application/octet-stream` rather than `application/json`.
pub(super) async fn chat(State(state): State<AppState>, body: Bytes) -> Result<Response, ApiError> {
    let request: ChatBody = serde_json::from_slice(&body)
        .map_err(|error| ApiError::bad_request(format!("invalid request body: {error}")))?;
    let Some(last) = request.messages.last() else {
        return Err(ApiError::bad_request("No messages provided"));
    };
    if last.role != "user" {
        return Err(ApiError::bad_request("Last message must be from user role"));
    }
    let (text, mode, only_need_context, bypass) = parse_mode(&last.content);
    if text.trim().is_empty() {
        return Err(ApiError::bad_request("query must not be empty"));
    }
    // Everything before the final user turn is conversation history. Only a
    // direct prompt receives it; a RAG answer keeps its retrieval contract.
    let history: Vec<crate::llm::ChatTurn> = request.messages[..request.messages.len() - 1]
        .iter()
        .map(|message| crate::llm::ChatTurn {
            role: message.role.clone(),
            content: message.content.clone(),
        })
        .collect();
    let text = with_images(&state, &text, &last.images).await;
    let overrides = request
        .options
        .as_ref()
        .map(ChatOptions::overrides)
        .unwrap_or_default();
    if bypass {
        return forward_prompt(
            &state,
            &text,
            request.stream,
            request.system.as_deref(),
            true,
            &history,
            overrides,
        )
        .await;
    }
    let query = query_request(mode, only_need_context, request.stream);
    if request.stream {
        return stream_rag(&state, &query, &text, true).await;
    }
    let answer = answer_rag(&state, &query, &text).await?;
    Ok(Json(json!({
        "model": model_name(&state),
        "created_at": timestamp(),
        "message": {"role": "assistant", "content": answer},
        "done": true,
        "done_reason": "stop",
        "context": [],
        "total_duration": 0,
        "load_duration": 0,
        "prompt_eval_count": 0,
        "prompt_eval_duration": 0,
        "eval_count": 0,
        "eval_duration": 0
    }))
    .into_response())
}

/// Parse `/api/generate`: forward the prompt verbatim to the provider.
pub(super) async fn generate(
    State(state): State<AppState>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let request: GenerateBody = serde_json::from_slice(&body)
        .map_err(|error| ApiError::bad_request(format!("invalid request body: {error}")))?;
    if request.prompt.trim().is_empty() {
        return Err(ApiError::bad_request("prompt must not be empty"));
    }
    let overrides = request
        .options
        .as_ref()
        .map(ChatOptions::overrides)
        .unwrap_or_default();
    forward_prompt(
        &state,
        &request.prompt,
        request.stream,
        request.system.as_deref(),
        false,
        &[],
        overrides,
    )
    .await
}

/// Turn base64 images into a short text note for the prompt.
///
/// The chat client is text-only, so an image is described by the optional
/// vision model exactly like an asset; without one (or on a failure) a plain
/// placeholder keeps the model aware that an image was attached. Images never
/// make the request fail.
async fn with_images(state: &AppState, text: &str, images: &[String]) -> String {
    if images.is_empty() {
        return text.to_string();
    }
    let mut out = text.to_string();
    for (index, image) in images.iter().take(MAX_IMAGES).enumerate() {
        let note = describe_image(state, image).await;
        out.push_str(&format!("\n\n[Изображение {}: {note}]", index + 1));
    }
    out
}

async fn describe_image(state: &AppState, image: &str) -> String {
    let compact: String = image
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect();
    let Ok(bytes) = BASE64.decode(compact.as_bytes()) else {
        return "не удалось декодировать base64".to_string();
    };
    if bytes.is_empty() {
        return "пустое изображение".to_string();
    }
    let mime = crate::parse::external::sniff(&bytes).unwrap_or("application/octet-stream");
    let Some(vlm) = &state.vlm else {
        return "описание недоступно (VLM не настроен)".to_string();
    };
    match vlm.describe(mime, &bytes, "").await {
        Ok(description) if !description.trim().is_empty() => {
            description.split_whitespace().collect::<Vec<_>>().join(" ")
        }
        _ => "не удалось описать изображение".to_string(),
    }
}

fn model_name(state: &AppState) -> String {
    state
        .llm
        .as_ref()
        .map(|client| client.config().model.clone())
        .unwrap_or_else(|| "rustrag".to_string())
}

fn query_request(
    mode: Option<RetrievalMode>,
    only_need_context: bool,
    _stream: bool,
) -> QueryRequest {
    serde_json::from_value(json!({
        "mode": mode.map(RetrievalMode::as_str).unwrap_or("mix"),
        "only_need_context": only_need_context
    }))
    .unwrap_or_default()
}

/// Answer a RAG query the same way `/query` does.
async fn answer_rag(
    state: &AppState,
    request: &QueryRequest,
    text: &str,
) -> Result<String, ApiError> {
    let plan = prepare(state, request, text).await?;
    if request_only_context(request) || !plan.has_context {
        return Ok(if plan.has_context {
            plan.context
        } else {
            NO_CONTEXT.to_string()
        });
    }
    let Some(client) = &state.llm else {
        return Ok(format!(
            "**Retrieved context (no LLM is configured):**\n\n{}",
            plan.context
        ));
    };
    let name = default_name(state)?;
    let key = crate::ids::args_hash(&[
        client.config().model.as_str(),
        crate::llm::GENERATION_SYSTEM,
        text,
        plan.context.as_str(),
    ]);
    if let Ok(Some(answer)) = state.llm_cache_get(&name, &key).await {
        return Ok(answer);
    }
    let answer = client
        .answer(text, &plan.context)
        .await
        .map_err(ApiError::from)?;
    let _ = state.llm_cache_put(&name, key, answer.clone()).await;
    Ok(answer)
}

fn request_only_context(request: &QueryRequest) -> bool {
    request.only_need_context
}

/// Forward a raw prompt (Ollama `generate` or a `/bypass` chat).
async fn forward_prompt(
    state: &AppState,
    prompt: &str,
    stream: bool,
    system: Option<&str>,
    chat: bool,
    history: &[crate::llm::ChatTurn],
    overrides: crate::llm::ChatOverrides,
) -> Result<Response, ApiError> {
    let client = state
        .llm
        .as_ref()
        .ok_or_else(|| ApiError::bad_request("no LLM is configured for a direct prompt"))?;
    let prompt = match system {
        Some(system) if !system.trim().is_empty() => format!("{system}\n\n{prompt}"),
        _ => prompt.to_string(),
    };
    if stream {
        return stream_lines(state, client, &prompt, chat, history, overrides);
    }
    let text = client
        .complete_with_history(crate::llm::GENERATION_SYSTEM, history, &prompt, overrides)
        .await
        .map_err(ApiError::from)?;
    let text = if text.is_empty() {
        "No response generated".to_string()
    } else {
        text
    };
    let body = if chat {
        json!({
            "model": model_name(state),
            "created_at": timestamp(),
            "message": {"role": "assistant", "content": text},
            "done": true,
            "done_reason": "stop",
            "context": [],
            "total_duration": 0,
            "load_duration": 0,
            "prompt_eval_count": 0,
            "prompt_eval_duration": 0,
            "eval_count": 0,
            "eval_duration": 0
        })
    } else {
        json!({
            "model": model_name(state),
            "created_at": timestamp(),
            "response": text,
            "done": true,
            "done_reason": "stop",
            "context": [],
            "total_duration": 0,
            "load_duration": 0,
            "prompt_eval_count": 0,
            "prompt_eval_duration": 0,
            "eval_count": 0,
            "eval_duration": 0
        })
    };
    Ok(Json(body).into_response())
}

/// Real NDJSON streaming for a RAG answer.
async fn stream_rag(
    state: &AppState,
    request: &QueryRequest,
    text: &str,
    chat: bool,
) -> Result<Response, ApiError> {
    let started = Instant::now();
    let plan = prepare(state, request, text).await?;
    let content = if !plan.has_context {
        NO_CONTEXT.to_string()
    } else {
        plan.context
    };
    let context_mode = request_only_context(request);
    let client = if context_mode || !plan.has_context {
        None
    } else {
        state.llm.clone()
    };
    let model = model_name(state);
    let (tx, rx) = mpsc::unbounded_channel::<Result<Bytes, Infallible>>();
    let closed = tx.clone();
    let sink = tx.clone();
    let question = text.to_string();
    let task = async move {
        let mut send = |value: Value| {
            let _ = sink.send(Ok(Bytes::from(format!("{value}\n"))));
        };
        let finish = |send: &mut dyn FnMut(Value)| {
            send(if chat {
                json!({
                    "model": model,
                    "created_at": timestamp(),
                    "message": {"role": "assistant", "content": ""},
                    "done": true,
                    "done_reason": "stop",
                    "context": [],
                    "total_duration": started.elapsed().as_nanos() as u64,
                    "load_duration": 0,
                    "prompt_eval_count": 0,
                    "prompt_eval_duration": 0,
                    "eval_count": 0,
                    "eval_duration": 0
                })
            } else {
                json!({
                    "model": model,
                    "created_at": timestamp(),
                    "response": "",
                    "done": true,
                    "done_reason": "stop",
                    "context": [],
                    "total_duration": started.elapsed().as_nanos() as u64,
                    "load_duration": 0,
                    "prompt_eval_count": 0,
                    "prompt_eval_duration": 0,
                    "eval_count": 0,
                    "eval_duration": 0
                })
            });
        };
        let chunk = |send: &mut dyn FnMut(Value), delta: &str| {
            send(if chat {
                json!({
                    "model": model,
                    "created_at": timestamp(),
                    "message": {"role": "assistant", "content": delta},
                    "done": false
                })
            } else {
                json!({
                    "model": model,
                    "created_at": timestamp(),
                    "response": delta,
                    "done": false
                })
            });
        };
        let Some(client) = client else {
            chunk(&mut send, &content);
            finish(&mut send);
            return;
        };
        let mut announced = false;
        let outcome = {
            let deltas = tx.clone();
            let model = model.clone();
            client
                .answer_stream(&question, &content, |delta| {
                    announced = true;
                    let value = if chat {
                        json!({
                            "model": model,
                            "created_at": timestamp(),
                            "message": {"role": "assistant", "content": delta},
                            "done": false
                        })
                    } else {
                        json!({
                            "model": model,
                            "created_at": timestamp(),
                            "response": delta,
                            "done": false
                        })
                    };
                    let _ = deltas.send(Ok(Bytes::from(format!("{value}\n"))));
                })
                .await
        };
        match outcome {
            Ok(answer) if announced => {
                if let Some(error) = answer.error {
                    send(json!({"error": error}));
                }
            }
            Ok(_) | Err(_) => {
                // No delta arrived: one non-stream request still gets a chance.
                let fallback = match client.answer(&question, &content).await {
                    Ok(text) => text,
                    Err(error) => {
                        send(json!({"error": error.to_string()}));
                        content.clone()
                    }
                };
                chunk(&mut send, &fallback);
            }
        }
        finish(&mut send);
    };
    tokio::spawn(async move {
        tokio::select! {
            _ = closed.closed() => {}
            () = task => {}
        }
    });
    Ok((
        [
            (header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
            (header::CONNECTION, "keep-alive"),
        ],
        Body::from_stream(UnboundedReceiverStream::new(rx)),
    )
        .into_response())
}

/// Stream a raw provider completion for `generate` / `bypass`.
fn stream_lines(
    state: &AppState,
    client: &crate::llm::ChatClient,
    prompt: &str,
    chat: bool,
    history: &[crate::llm::ChatTurn],
    overrides: crate::llm::ChatOverrides,
) -> Result<Response, ApiError> {
    let started = Instant::now();
    let model = model_name(state);
    let (tx, rx) = mpsc::unbounded_channel::<Result<Bytes, Infallible>>();
    let closed = tx.clone();
    let sink = tx.clone();
    let prompt = prompt.to_string();
    let client = client.clone();
    let history = history.to_vec();
    let task = async move {
        let send = |value: Value| {
            let _ = sink.send(Ok(Bytes::from(format!("{value}\n"))));
        };
        let deltas = tx.clone();
        let stream_model = model.clone();
        let outcome = client
            .stream_complete_with_history(
                crate::llm::GENERATION_SYSTEM,
                &history,
                &prompt,
                overrides,
                move |delta| {
                    let value = if chat {
                        json!({
                            "model": stream_model,
                            "created_at": timestamp(),
                            "message": {"role": "assistant", "content": delta},
                            "done": false
                        })
                    } else {
                        json!({
                            "model": stream_model,
                            "created_at": timestamp(),
                            "response": delta,
                            "done": false
                        })
                    };
                    let _ = deltas.send(Ok(Bytes::from(format!("{value}\n"))));
                },
            )
            .await;
        if let Err(error) = &outcome {
            send(json!({"error": error.to_string()}));
        }
        send(if chat {
            json!({
                "model": model,
                "created_at": timestamp(),
                "message": {"role": "assistant", "content": ""},
                "done": true,
                "done_reason": "stop",
                "context": [],
                "total_duration": started.elapsed().as_nanos() as u64,
                "load_duration": 0,
                "prompt_eval_count": 0,
                "prompt_eval_duration": 0,
                "eval_count": 0,
                "eval_duration": 0
            })
        } else {
            json!({
                "model": model,
                "created_at": timestamp(),
                "response": "",
                "done": true,
                "done_reason": "stop",
                "context": [],
                "total_duration": started.elapsed().as_nanos() as u64,
                "load_duration": 0,
                "prompt_eval_count": 0,
                "prompt_eval_duration": 0,
                "eval_count": 0,
                "eval_duration": 0
            })
        });
    };
    tokio::spawn(async move {
        tokio::select! {
            _ = closed.closed() => {}
            () = task => {}
        }
    });
    Ok((
        [
            (header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        Body::from_stream(UnboundedReceiverStream::new(rx)),
    )
        .into_response())
}

/// Strip an Ollama mode prefix (`/local`, `/mixcontext`, …).
///
/// Returns `(query, mode, only_need_context, bypass)`. A prefix only matches at
/// a word boundary, and `/bypass` is reported separately because it skips RAG.
fn parse_mode(query: &str) -> (String, Option<RetrievalMode>, bool, bool) {
    let query = strip_bracket_prompt(query);
    let table: &[(&str, RetrievalMode, bool)] = &[
        ("/local", RetrievalMode::Local, false),
        ("/global", RetrievalMode::Global, false),
        ("/naive", RetrievalMode::Naive, false),
        ("/hybrid", RetrievalMode::Hybrid, false),
        ("/mix", RetrievalMode::Mix, false),
        ("/context", RetrievalMode::Mix, true),
        ("/localcontext", RetrievalMode::Local, true),
        ("/globalcontext", RetrievalMode::Global, true),
        ("/hybridcontext", RetrievalMode::Hybrid, true),
        ("/naivecontext", RetrievalMode::Naive, true),
        ("/mixcontext", RetrievalMode::Mix, true),
    ];
    if let Some(rest) = query.strip_prefix("/bypass") {
        if rest.is_empty() || rest.starts_with(char::is_whitespace) {
            return (rest.trim_start().to_string(), None, false, true);
        }
    }
    for (prefix, mode, only_context) in table {
        if let Some(rest) = query.strip_prefix(prefix) {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                return (
                    rest.trim_start().to_string(),
                    Some(*mode),
                    *only_context,
                    false,
                );
            }
        }
    }
    (query, Option::None, false, false)
}

/// Remove a leading `/[mode][user prompt]` bracket group.
fn strip_bracket_prompt(query: &str) -> String {
    let Some(open) = query.find('[') else {
        return query.to_string();
    };
    if !query.starts_with('/') {
        return query.to_string();
    }
    let Some(close) = query[open..].find(']') else {
        return query.to_string();
    };
    let mode = &query[1..open];
    if !mode.chars().all(|ch| ch.is_ascii_alphabetic()) {
        return query.to_string();
    }
    let rest = query[open + close + 1..].trim_start();
    if mode.is_empty() {
        rest.to_string()
    } else {
        format!("/{mode} {rest}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_prefixes_need_a_word_boundary() {
        let (text, mode, context, bypass) = parse_mode("/contextualize the law");
        assert_eq!(text, "/contextualize the law");
        assert!(mode.is_none());
        assert!(!context);
        assert!(!bypass);

        let (text, mode, context, bypass) = parse_mode("/local debtor");
        assert_eq!(text, "debtor");
        assert_eq!(mode, Some(RetrievalMode::Local));
        assert!(!context);
        assert!(!bypass);

        let (text, mode, context, _) = parse_mode("/mixcontext\nwho is the debtor");
        assert_eq!(text, "who is the debtor");
        assert_eq!(mode, Some(RetrievalMode::Mix));
        assert!(context);
    }

    #[test]
    fn bracket_prompt_keeps_the_mode_prefix() {
        let (text, mode, _, _) = parse_mode("/local[use mermaid] debtor table");
        assert_eq!(text, "debtor table");
        assert_eq!(mode, Some(RetrievalMode::Local));
    }
}
