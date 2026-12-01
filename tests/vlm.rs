//! Vision client protocols against a local HTTP mock.
//!
//! Every provider shape is pinned without a real model: Ollama raw base64, the
//! OpenAI-compatible data URI (also used by Azure), Anthropic base64 blocks and
//! Gemini `inlineData` parts. The fail-open error path is checked here too.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::routing::any;
use axum::{Json, Router};
use base64::Engine as _;
use serde_json::{json, Value};

use rustrag::{VisionClient, VlmConfig, VlmKind};

#[derive(Clone)]
struct Recorded {
    path: String,
    query: Option<String>,
    headers: HeaderMap,
    body: Value,
}

type Log = Arc<Mutex<Vec<Recorded>>>;

#[derive(Clone)]
struct Mock {
    log: Log,
    response: Value,
    fail: bool,
}

async fn record(
    State(mock): State<Mock>,
    uri: Uri,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Json<Value>, StatusCode> {
    mock.log.lock().unwrap().push(Recorded {
        path: uri.path().to_string(),
        query: uri.query().map(str::to_string),
        headers,
        body,
    });
    if mock.fail {
        return Err(StatusCode::BAD_GATEWAY);
    }
    Ok(Json(mock.response.clone()))
}

async fn spawn(response: Value, fail: bool) -> (String, Log, tokio::task::JoinHandle<()>) {
    let log: Log = Arc::new(Mutex::new(Vec::new()));
    let state = Mock {
        log: log.clone(),
        response,
        fail,
    };
    let app = Router::new().fallback(any(record)).with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{address}"), log, server)
}

fn client(endpoint: String, kind: VlmKind, model: &str) -> VisionClient {
    let mut config = VlmConfig::new(endpoint, model);
    config.kind = kind;
    config.timeout = Duration::from_secs(5);
    config.api_key = Some("test-key".into());
    VisionClient::new(config).unwrap()
}

fn encode(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|value| value.to_str().ok())
}

#[tokio::test]
async fn ollama_request_carries_raw_base64_images() {
    let (endpoint, log, server) = spawn(
        json!({ "message": { "content": "Схема проезда к офису." } }),
        false,
    )
    .await;
    let answer = client(endpoint, VlmKind::Ollama, "llava")
        .describe("image/png", b"image-bytes", "План офиса")
        .await
        .unwrap();
    assert_eq!(answer, "Схема проезда к офису.");

    let log = log.lock().unwrap();
    assert_eq!(log.len(), 1);
    let recorded = &log[0];
    assert_eq!(recorded.path, "/api/chat");
    assert_eq!(recorded.body["stream"], json!(false));
    assert_eq!(recorded.body["model"], "llava");
    assert_eq!(
        recorded.body["messages"][1]["images"][0],
        json!(encode(b"image-bytes"))
    );
    assert!(recorded.body["messages"][1]["content"]
        .as_str()
        .unwrap()
        .contains("План офиса"));
    drop(log);
    server.abort();
}

#[tokio::test]
async fn anthropic_messages_use_a_base64_block_and_version_header() {
    let (endpoint, log, server) = spawn(
        json!({
            "content": [
                { "type": "text", "text": "Печать организации, " },
                { "type": "text", "text": "дата 12.03.2024." }
            ]
        }),
        false,
    )
    .await;
    let answer = client(endpoint, VlmKind::Anthropic, "claude-sonnet-4")
        .describe("image/png", b"anthropic-image", "Печать")
        .await
        .unwrap();
    assert_eq!(answer, "Печать организации, дата 12.03.2024.");

    let log = log.lock().unwrap();
    assert_eq!(log.len(), 1);
    let recorded = &log[0];
    assert_eq!(recorded.path, "/v1/messages");
    assert_eq!(header(&recorded.headers, "x-api-key"), Some("test-key"));
    assert_eq!(
        header(&recorded.headers, "anthropic-version"),
        Some("2023-06-01")
    );
    assert_eq!(recorded.body["model"], "claude-sonnet-4");
    assert_eq!(recorded.body["max_tokens"], json!(320));
    assert_eq!(recorded.body["temperature"], json!(0));
    let content = &recorded.body["messages"][0]["content"];
    assert_eq!(content[0]["type"], "image");
    assert_eq!(content[0]["source"]["type"], "base64");
    assert_eq!(content[0]["source"]["media_type"], "image/png");
    assert_eq!(
        content[0]["source"]["data"],
        json!(encode(b"anthropic-image"))
    );
    assert_eq!(content[1]["type"], "text");
    assert!(content[1]["text"].as_str().unwrap().contains("Печать"));
    drop(log);
    server.abort();
}

#[tokio::test]
async fn gemini_generate_content_uses_inline_data_parts() {
    let (endpoint, log, server) = spawn(
        json!({
            "candidates": [
                { "content": { "parts": [
                    { "text": "График " },
                    { "text": "выручки растёт." }
                ] } }
            ]
        }),
        false,
    )
    .await;
    let answer = client(endpoint, VlmKind::Gemini, "gemini-2.0-flash")
        .describe("image/jpeg", b"gemini-image", "График")
        .await
        .unwrap();
    assert_eq!(answer, "График выручки растёт.");

    let log = log.lock().unwrap();
    assert_eq!(log.len(), 1);
    let recorded = &log[0];
    assert_eq!(
        recorded.path,
        "/v1beta/models/gemini-2.0-flash:generateContent"
    );
    assert_eq!(
        header(&recorded.headers, "x-goog-api-key"),
        Some("test-key")
    );
    let parts = &recorded.body["contents"][0]["parts"];
    assert_eq!(parts[0]["inlineData"]["mimeType"], "image/jpeg");
    assert_eq!(
        parts[0]["inlineData"]["data"],
        json!(encode(b"gemini-image"))
    );
    assert!(parts[1]["text"].as_str().unwrap().contains("График"));
    assert_eq!(recorded.body["generationConfig"]["temperature"], json!(0));
    assert_eq!(
        recorded.body["generationConfig"]["maxOutputTokens"],
        json!(320)
    );
    drop(log);
    server.abort();
}

#[tokio::test]
async fn azure_uses_a_deployment_url_and_the_openai_vision_shape() {
    let (endpoint, log, server) = spawn(
        json!({
            "choices": [
                { "message": { "content": "Печать и подпись." } }
            ]
        }),
        false,
    )
    .await;
    let answer = client(endpoint, VlmKind::Azure, "vision-deploy")
        .describe("image/png", b"azure-image", "Печать")
        .await
        .unwrap();
    assert_eq!(answer, "Печать и подпись.");

    let log = log.lock().unwrap();
    assert_eq!(log.len(), 1);
    let recorded = &log[0];
    assert_eq!(
        recorded.path,
        "/openai/deployments/vision-deploy/chat/completions"
    );
    assert_eq!(recorded.query.as_deref(), Some("api-version=2024-10-21"));
    assert_eq!(header(&recorded.headers, "api-key"), Some("test-key"));
    assert!(recorded.body.get("model").is_none());
    let url = recorded.body["messages"][1]["content"][1]["image_url"]["url"]
        .as_str()
        .unwrap();
    assert!(url.starts_with("data:image/png;base64,"), "{url}");
    assert!(url.ends_with(&encode(b"azure-image")), "{url}");
    assert!(recorded.body["messages"][1]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("Печать"));
    drop(log);
    server.abort();
}

#[tokio::test]
async fn provider_error_is_reported_and_not_retried() {
    let (endpoint, log, server) = spawn(json!({}), true).await;
    let error = client(endpoint, VlmKind::Ollama, "llava")
        .describe("image/png", b"image-bytes", "")
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("502"), "{error}");
    assert!(!error.contains("test-key"), "{error}");
    assert_eq!(log.lock().unwrap().len(), 1);
    server.abort();
}

#[test]
fn kind_aliases_and_debug_key_hiding() {
    assert_eq!(VlmKind::parse("anthropic"), Some(VlmKind::Anthropic));
    assert_eq!(VlmKind::parse("Claude"), Some(VlmKind::Anthropic));
    assert_eq!(VlmKind::parse("gemini"), Some(VlmKind::Gemini));
    assert_eq!(VlmKind::parse("google"), Some(VlmKind::Gemini));
    assert_eq!(VlmKind::parse("azure"), Some(VlmKind::Azure));
    assert_eq!(VlmKind::parse("azure-openai"), Some(VlmKind::Azure));
    assert_eq!(VlmKind::parse("openai"), Some(VlmKind::OpenAi));
    assert_eq!(VlmKind::parse("ollama"), Some(VlmKind::Ollama));
    assert_eq!(VlmKind::parse("unknown-provider"), None);

    let mut config = VlmConfig::new("http://host", "m");
    config.api_key = Some("secret-key".into());
    let debug = format!("{config:?}");
    assert!(!debug.contains("secret-key"));
    assert!(debug.contains("***"));
}
