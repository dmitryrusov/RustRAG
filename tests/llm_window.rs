//! A question must reach the model inside its context window.
//!
//! The mock answers like a llama.cpp server: `/props` reports the window of a
//! slot, `/tokenize` counts two characters per token, and a chat request whose
//! prompt does not fit is refused with HTTP 400.

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::task::JoinHandle;
use tower::ServiceExt;

use rustrag::api::{router, AppState};
use rustrag::llm::{ChatClient, LlmConfig};
use rustrag::store::WorkspaceRegistry;
use rustrag::{Analyzer, Lemmatizer};

#[derive(Clone)]
struct Server {
    /// Window of a slot, or `None` for a server without `/props`.
    window: Option<usize>,
    tokenize: bool,
    /// Tokens of every answer prompt that was sent.
    sent: Arc<Mutex<Vec<usize>>>,
}

fn tokens_of(text: &str) -> usize {
    text.chars().count() / 2
}

async fn props(State(server): State<Server>) -> Response {
    match server.window {
        Some(window) => {
            Json(json!({"default_generation_settings": {"n_ctx": window}})).into_response()
        }
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn tokenize(State(server): State<Server>, Json(body): Json<Value>) -> Response {
    if !server.tokenize {
        return StatusCode::NOT_FOUND.into_response();
    }
    let count = tokens_of(body["content"].as_str().unwrap_or_default());
    Json(json!({"tokens": vec![0; count]})).into_response()
}

async fn chat(State(server): State<Server>, Json(body): Json<Value>) -> Response {
    let system = body["messages"][0]["content"].as_str().unwrap_or_default();
    let user = body["messages"][1]["content"].as_str().unwrap_or_default();
    let reply = |text: &str| {
        Json(json!({"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}))
            .into_response()
    };
    if !system.contains("answer questions") {
        return reply("ok");
    }
    let prompt = tokens_of(system) + tokens_of(user);
    server.sent.lock().unwrap().push(prompt);
    if let Some(window) = server.window {
        if prompt > window {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"code": 400, "message": format!("request ({prompt} tokens) exceeds the available context size ({window} tokens)"), "type": "exceed_context_size_error"}})),
            )
                .into_response();
        }
    }
    reply("answer [1]")
}

async fn spawn(server: Server) -> (String, JoinHandle<()>) {
    let app = Router::new()
        .route("/props", get(props))
        .route("/tokenize", post(tokenize))
        .route("/v1/chat/completions", post(chat))
        .with_state(server);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{address}/v1"), handle)
}

fn root(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "rustrag-window-{}-{name}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&path).unwrap();
    path
}

async fn call(app: &Router, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, Value) {
    let mut builder = axum::http::Request::builder().method(method).uri(uri);
    let body = match body {
        Some(value) => {
            builder = builder.header("content-type", "application/json");
            axum::body::Body::from(value.to_string())
        }
        None => axum::body::Body::empty(),
    };
    let response = app
        .clone()
        .oneshot(builder.body(body).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 8 * 1024 * 1024)
        .await
        .unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

async fn wait_for(app: &Router, accepted: &Value) {
    let track = accepted["track_id"].as_str().expect("track id");
    for _ in 0..500 {
        let (_, body) = call(
            app,
            "GET",
            &format!("/documents/track_status/{track}"),
            None,
        )
        .await;
        let documents = body["documents"].as_array().cloned().unwrap_or_default();
        if !documents.is_empty()
            && documents
                .iter()
                .all(|document| document["status"] == "processed")
        {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    panic!("indexing did not finish");
}

/// An app over a workspace with enough text that a 30 000-token budget keeps
/// far more than a small window holds.
async fn app_with(
    server: Server,
    config: impl FnOnce(LlmConfig) -> LlmConfig,
) -> (Router, PathBuf, JoinHandle<()>) {
    let (base_url, handle) = spawn(server).await;
    let dir = root("query");
    let registry = WorkspaceRegistry::new(&dir).unwrap();
    registry.create("demo").unwrap();
    let client =
        ChatClient::new(config(LlmConfig::new(base_url, "m").with_max_tokens(100))).unwrap();
    let state = AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
        .with_default_workspace("demo")
        .with_llm(client);
    let app = router(state);
    for part in 0..12 {
        let text = (0..14)
            .map(|line| {
                format!(
                    "Требование {part}.{line} к огнестойкости строительных конструкций: предел огнестойкости несущих элементов здания проверяют испытанием образца."
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let (status, accepted) = call(
            &app,
            "POST",
            "/documents/text",
            Some(json!({"text": text, "file_source": format!("docs/part{part}.txt")})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        wait_for(&app, &accepted).await;
    }
    (app, dir, handle)
}

async fn ask(app: &Router, budget: usize) -> Value {
    let (status, answer) = call(
        app,
        "POST",
        "/query",
        Some(json!({"query": "огнестойкость конструкций", "mode": "naive", "max_total_tokens": budget, "chunk_top_k": 60})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    answer
}

#[tokio::test]
async fn a_budget_larger_than_the_window_is_narrowed_until_the_prompt_fits() {
    let server = Server {
        window: Some(1500),
        tokenize: true,
        sent: Arc::default(),
    };
    let (app, dir, handle) = app_with(server.clone(), |config| config).await;

    let answer = ask(&app, 30_000).await;
    assert_eq!(answer["llm_generated"], true, "{answer}");
    assert_eq!(answer["llm_error"], Value::Null);
    let fit = &answer["context_fit"];
    assert_eq!(fit["requested_max_total_tokens"], 30_000, "{answer}");
    assert_eq!(fit["model_window_tokens"], 1500);
    assert!(fit["used_max_total_tokens"].as_u64().unwrap() < 30_000);
    let sent = *server.sent.lock().unwrap().last().unwrap();
    assert!(sent <= 1500 - 100, "the prompt held {sent} tokens");
    assert!(
        sent > 300,
        "the context was cut far below the window: {sent}"
    );

    // A budget that already fits is left alone and says nothing.
    let small = ask(&app, 300).await;
    assert_eq!(small["context_fit"], Value::Null, "{small}");

    let _ = fs::remove_dir_all(dir);
    handle.abort();
}

#[tokio::test]
async fn a_server_that_cannot_count_still_gets_a_prompt_inside_the_window() {
    let server = Server {
        window: Some(1500),
        tokenize: false,
        sent: Arc::default(),
    };
    let (app, dir, handle) = app_with(server.clone(), |config| config).await;
    let answer = ask(&app, 30_000).await;
    assert_eq!(answer["llm_generated"], true, "{answer}");
    assert!(
        answer["context_fit"]["used_max_total_tokens"]
            .as_u64()
            .unwrap()
            <= 1500
    );
    assert!(*server.sent.lock().unwrap().last().unwrap() <= 1500);
    let _ = fs::remove_dir_all(dir);
    handle.abort();
}

#[tokio::test]
async fn the_window_stated_by_the_operator_wins_and_an_unknown_window_changes_nothing() {
    let server = Server {
        window: None,
        tokenize: true,
        sent: Arc::default(),
    };
    let (app, dir, handle) =
        app_with(server.clone(), |config| config.with_context_tokens(1500)).await;
    let answer = ask(&app, 30_000).await;
    assert_eq!(
        answer["context_fit"]["model_window_tokens"], 1500,
        "{answer}"
    );
    assert!(*server.sent.lock().unwrap().last().unwrap() <= 1500);
    let _ = fs::remove_dir_all(dir);
    handle.abort();

    let server = Server {
        window: None,
        tokenize: true,
        sent: Arc::default(),
    };
    let (app, dir, handle) = app_with(server, |config| config).await;
    let answer = ask(&app, 30_000).await;
    assert_eq!(answer["context_fit"], Value::Null, "{answer}");
    assert_eq!(answer["llm_generated"], true);
    let _ = fs::remove_dir_all(dir);
    handle.abort();
}
