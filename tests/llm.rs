//! LLM provider tests against a local OpenAI-compatible mock server.

use std::convert::Infallible;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::task::JoinHandle;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;
use tower::ServiceExt;

use rustrag::api::{router, AppState};
use rustrag::llm::{ChatClient, ChatKind, ChatOverrides, ChatTurn, LlmConfig};
use rustrag::pipeline::{extract_chunk_with_llm, PipelineConfig};
use rustrag::store::{IndexOptions, Workspace, WorkspaceRegistry};
use rustrag::{Analyzer, DocumentMeta, Lemmatizer};

#[derive(Clone)]
struct Mock {
    requests: Arc<Mutex<Vec<Value>>>,
    authorization: Arc<Mutex<Option<String>>>,
    failures: Arc<AtomicUsize>,
    active: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
    answer: Arc<String>,
    glean_answer: Arc<String>,
    delay_ms: u64,
    stream_delay_ms: u64,
    stream_deltas: Arc<AtomicUsize>,
    echo_first_word: bool,
    json_stream: bool,
    judge_verdict: Arc<Mutex<String>>,
    judge_failures: Arc<AtomicUsize>,
}

impl Mock {
    fn new() -> Self {
        Self {
            requests: Arc::new(Mutex::new(Vec::new())),
            authorization: Arc::new(Mutex::new(None)),
            failures: Arc::new(AtomicUsize::new(0)),
            active: Arc::new(AtomicUsize::new(0)),
            peak: Arc::new(AtomicUsize::new(0)),
            answer: Arc::new("Сгенерированный ответ [1]".to_string()),
            glean_answer: Arc::new(String::new()),
            delay_ms: 0,
            stream_delay_ms: 0,
            stream_deltas: Arc::new(AtomicUsize::new(0)),
            echo_first_word: false,
            json_stream: false,
            judge_verdict: Arc::new(Mutex::new("supported".to_string())),
            judge_failures: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn concurrent(answer: impl Into<String>, delay_ms: u64) -> Self {
        let mut mock = Self::new();
        mock.answer = Arc::new(answer.into());
        mock.delay_ms = delay_ms;
        mock.echo_first_word = true;
        mock
    }
}

async fn chat(State(mock): State<Mock>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    mock.requests.lock().unwrap().push(body.clone());
    *mock.authorization.lock().unwrap() = headers
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        .map(str::to_string);
    let system = body["messages"][0]["content"].as_str().unwrap_or_default();
    if system.contains("You verify citations") {
        let remaining = mock.judge_failures.load(Ordering::SeqCst);
        if remaining > 0
            && mock
                .judge_failures
                .compare_exchange(remaining, remaining - 1, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
        {
            return (StatusCode::INTERNAL_SERVER_ERROR, "judge down").into_response();
        }
        let verdict = mock.judge_verdict.lock().unwrap().clone();
        let content = json!({"verdict": verdict, "reason": "shared wording"}).to_string();
        return Json(json!({"choices": [{"message": {"content": content}}]})).into_response();
    }
    if system.contains("improve a knowledge-graph extraction") {
        let content = if mock.glean_answer.is_empty() {
            mock.answer.to_string()
        } else {
            mock.glean_answer.to_string()
        };
        return Json(json!({"choices": [{"message": {"content": content}}]})).into_response();
    }
    let remaining = mock.failures.load(Ordering::SeqCst);
    if remaining > 0
        && mock
            .failures
            .compare_exchange(remaining, remaining - 1, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    {
        return (StatusCode::INTERNAL_SERVER_ERROR, "provider down").into_response();
    }
    if mock.delay_ms > 0 {
        let active = mock.active.fetch_add(1, Ordering::SeqCst) + 1;
        mock.peak.fetch_max(active, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(mock.delay_ms)).await;
        mock.active.fetch_sub(1, Ordering::SeqCst);
    }
    let user = body["messages"][1]["content"].as_str().unwrap_or_default();
    if body["stream"].as_bool().unwrap_or(false) && !mock.json_stream {
        if mock.stream_delay_ms > 0 {
            let parts: Vec<String> = mock
                .answer
                .split_inclusive(' ')
                .map(str::to_string)
                .collect();
            let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, Infallible>>(1);
            let counter = mock.stream_deltas.clone();
            let delay = mock.stream_delay_ms;
            tokio::spawn(async move {
                for part in parts {
                    let payload = json!({"choices": [{"delta": {"content": part}}]});
                    let line = format!("data: {payload}\n\n");
                    if tx.send(Ok(Bytes::from(line))).await.is_err() {
                        return;
                    }
                    counter.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(delay)).await;
                }
                let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
            });
            return Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream")
                .body(Body::from_stream(ReceiverStream::new(rx)))
                .unwrap();
        }
        let mut sse = String::new();
        for part in mock.answer.split_inclusive(' ') {
            let payload = json!({"choices": [{"delta": {"content": part}}]});
            sse.push_str(&format!("data: {payload}\n\n"));
        }
        sse.push_str("data: [DONE]\n\n");
        return Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/event-stream")
            .body(Body::from(sse))
            .unwrap();
    }
    let content = if user.contains("Text:") {
        if mock.echo_first_word {
            let text = user.split("Text:\n").nth(1).unwrap_or_default();
            let name = first_words(text, 3);
            json!({
                "entities": [
                    {"name": name, "type": "concept", "description": "first words"}
                ],
                "relationships": []
            })
            .to_string()
        } else {
            json!({
                "entities": [
                    {"name": "ООО «Ромашка»", "type": "organization", "description": "должник"},
                    {"name": "Должник", "type": "person", "description": "не исполнил обязательство"}
                ],
                "relationships": [
                    {"source": "Должник", "target": "ООО «Ромашка»", "description": "обязательство", "keywords": "договор"}
                ]
            })
            .to_string()
        }
    } else {
        mock.answer.to_string()
    };
    Json(json!({"choices": [{"message": {"content": content}}]})).into_response()
}

/// First `count` whitespace tokens that contain a letter or digit.
fn first_words(text: &str, count: usize) -> String {
    text.split_whitespace()
        .filter(|word| word.chars().any(char::is_alphanumeric))
        .take(count)
        .collect::<Vec<_>>()
        .join(" ")
}

async fn ollama_chat(Json(body): Json<Value>) -> Response {
    if body["stream"].as_bool().unwrap_or(false) {
        let lines = concat!(
            "{\"message\":{\"content\":\"При\"},\"done\":false}\n",
            "{\"message\":{\"content\":\"вет\"},\"done\":true}\n"
        );
        Response::builder()
            .header("content-type", "application/x-ndjson")
            .body(Body::from(lines))
            .unwrap()
    } else {
        Json(json!({"message": {"content": "ollama answer"}, "done": true})).into_response()
    }
}

async fn spawn_ollama() -> (String, JoinHandle<()>) {
    let app = Router::new().route("/api/chat", post(ollama_chat));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{address}"), handle)
}

/// One request observed by a provider mock: full URI (path + query), headers and
/// the decoded JSON body.
#[derive(Clone)]
struct Call {
    uri: String,
    headers: HeaderMap,
    body: Value,
}

#[derive(Clone, Default)]
struct Capture {
    calls: Arc<Mutex<Vec<Call>>>,
}

impl Capture {
    fn push(&self, uri: Uri, headers: HeaderMap, body: Value) {
        self.calls.lock().unwrap().push(Call {
            uri: uri.to_string(),
            headers,
            body,
        });
    }

    fn calls(&self) -> Vec<Call> {
        self.calls.lock().unwrap().clone()
    }
}

fn header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|value| value.to_str().ok())
}

async fn anthropic_chat(
    State(mock): State<Capture>,
    uri: Uri,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    mock.push(uri, headers, body.clone());
    let user = body["messages"][0]["content"].as_str().unwrap_or_default();
    if user == "fail" {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": "bad key or model"}})),
        )
            .into_response();
    }
    if body["stream"].as_bool().unwrap_or(false) {
        let sse = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"content\":[]}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: ping\ndata: {\"type\":\"ping\"}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"При\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"вет\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
        );
        return Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/event-stream")
            .body(Body::from(sse))
            .unwrap();
    }
    Json(json!({
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Hello "},
            {"type": "thinking", "thinking": "ignored"},
            {"type": "text", "text": "world"}
        ],
        "stop_reason": "end_turn"
    }))
    .into_response()
}

async fn gemini_chat(
    State(mock): State<Capture>,
    uri: Uri,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    mock.push(uri, headers, body.clone());
    if body.get("stream").and_then(Value::as_bool).unwrap_or(false) {
        let sse = concat!(
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"При\"}],\"role\":\"model\"}}]}\n\n",
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"вет\"}],\"role\":\"model\"}}]}\n\n",
            "data: [DONE]\n\n"
        );
        return Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/event-stream")
            .body(Body::from(sse))
            .unwrap();
    }
    Json(json!({
        "candidates": [{
            "content": {
                "role": "model",
                "parts": [
                    {"text": "Gemini "},
                    {"text": "answer"}
                ]
            },
            "finishReason": "STOP"
        }]
    }))
    .into_response()
}

async fn azure_chat(
    State(mock): State<Capture>,
    uri: Uri,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    mock.push(uri, headers, body);
    Json(json!({
        "choices": [{"message": {"role": "assistant", "content": "azure answer"}}]
    }))
    .into_response()
}

/// Minimal Bedrock Converse mock: the request path is checked by the test, the
/// response follows `output.message.content[*].text`.
async fn bedrock_chat(
    State(mock): State<Capture>,
    uri: Uri,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    mock.push(uri, headers, body.clone());
    let user = body["messages"][0]["content"][0]["text"]
        .as_str()
        .unwrap_or_default();
    if user == "fail" {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"message": "bad model"})),
        )
            .into_response();
    }
    Json(json!({
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": "Bedrock "}, {"text": "answer"}]
            }
        },
        "stopReason": "end_turn",
        "usage": {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5}
    }))
    .into_response()
}

async fn spawn_router(app: Router) -> (String, JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{address}"), handle)
}

async fn spawn_mock(mock: Mock) -> (String, JoinHandle<()>) {
    let app = Router::new()
        .route("/v1/chat/completions", post(chat))
        .with_state(mock);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{address}/v1"), handle)
}

fn temp_root(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path =
        std::env::temp_dir().join(format!("rustrag-llm-{}-{name}-{nanos}", std::process::id()));
    fs::create_dir_all(&path).unwrap();
    path
}

fn analyzer() -> Analyzer {
    Analyzer::new(Lemmatizer::new(None))
}

#[tokio::test]
async fn ollama_chat_and_stream_are_supported() {
    let (base_url, server) = spawn_ollama().await;
    let client =
        ChatClient::new(LlmConfig::new(base_url, "llama3").with_kind(ChatKind::Ollama)).unwrap();
    assert_eq!(
        client.complete("system", "hello").await.unwrap(),
        "ollama answer"
    );

    let mut deltas = String::new();
    let streamed = client
        .answer_stream("q", "ctx", |delta| deltas.push_str(delta))
        .await
        .unwrap();
    assert_eq!(streamed.text, "Привет");
    assert_eq!(deltas, "Привет");
    assert!(streamed.error.is_none());
    server.abort();
}

#[tokio::test]
async fn client_retries_and_sends_the_bearer_token() {
    let mock = Mock::new();
    mock.failures.store(1, Ordering::SeqCst);
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let client =
        ChatClient::new(LlmConfig::new(base_url, "mock-model").with_api_key(Some("secret".into())))
            .unwrap();
    let answer = client.complete("system", "hello").await.unwrap();
    assert_eq!(answer, "Сгенерированный ответ [1]");
    assert_eq!(mock.requests.lock().unwrap().len(), 2);
    assert_eq!(
        mock.authorization.lock().unwrap().as_deref(),
        Some("Bearer secret")
    );
    server.abort();
}

#[tokio::test]
async fn llm_pipeline_builds_the_graph_from_the_provider() {
    let mock = Mock::new();
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let client = ChatClient::new(LlmConfig::new(base_url, "mock-model")).unwrap();
    let root = temp_root("pipeline");
    let mut workspace = Workspace::create(&root).unwrap();
    let report = rustrag::pipeline::llm::index_document(
        &mut workspace,
        "Должник ООО «Ромашка» не исполнил обязательство.",
        "docs/claim.txt",
        DocumentMeta::default(),
        &analyzer(),
        &IndexOptions::default(),
        PipelineConfig::new(true, 64),
        &client,
    )
    .await
    .unwrap();
    assert_eq!(report.llm_chunks, 1);
    assert_eq!(report.fallback_chunks, 0);
    assert!(report.errors.is_empty());
    assert!(report.pipeline.vectors > 0);
    assert!(workspace
        .entities()
        .iter()
        .any(|entity| entity.name.contains("Ромашка")));
    assert!(workspace
        .relations()
        .iter()
        .any(|relation| relation.keywords == "договор"));
    let _ = fs::remove_dir_all(root);
    server.abort();
}

#[tokio::test]
async fn provider_failure_falls_back_to_the_rule_extractor() {
    let mock = Mock::new();
    mock.failures.store(3, Ordering::SeqCst);
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let client = ChatClient::new(LlmConfig::new(base_url, "mock-model")).unwrap();
    let (extraction, used_llm, error) = extract_chunk_with_llm(
        &client,
        "chunk-1",
        "docs/claim.txt",
        "Должник ООО «Ромашка» не исполнил обязательство.",
        None,
    )
    .await;
    assert!(!used_llm);
    assert!(error.unwrap().contains("500"));
    assert!(!extraction.entities.is_empty());
    server.abort();
}

#[tokio::test]
async fn client_streams_text_deltas() {
    let mock = Mock::new();
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let client = ChatClient::new(LlmConfig::new(base_url, "mock-model")).unwrap();
    let mut deltas = Vec::new();
    let answer = client
        .stream_complete("system", "hello", |delta| {
            deltas.push(delta.to_string());
        })
        .await
        .unwrap();
    assert_eq!(answer.text, "Сгенерированный ответ [1]");
    assert!(answer.error.is_none());
    assert!(deltas.len() >= 2, "expected several deltas, got {deltas:?}");
    assert_eq!(deltas.concat(), answer.text);
    assert_eq!(
        mock.requests.lock().unwrap()[0]["stream"],
        Value::Bool(true)
    );
    server.abort();
}

/// A body split after the first byte of character.
async fn split_stream(body: String, character: &str) -> Response {
    let bytes = body.into_bytes();
    let cut = bytes
        .windows(character.len())
        .position(|window| window == character.as_bytes())
        .unwrap()
        + 1;
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, Infallible>>(1);
    tokio::spawn(async move {
        let _ = tx.send(Ok(Bytes::copy_from_slice(&bytes[..cut]))).await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        let _ = tx.send(Ok(Bytes::copy_from_slice(&bytes[cut..]))).await;
    });
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap()
}

#[tokio::test]
async fn a_character_split_between_network_chunks_is_kept() {
    let sse = |_: Json<Value>| async {
        let payload = json!({"choices": [{"delta": {"content": "Сталь"}}]});
        split_stream(format!("data: {payload}\n\ndata: [DONE]\n\n"), "\u{421}").await
    };
    let ndjson = |_: Json<Value>| async {
        let payload = json!({"message": {"content": "Сталь"}, "done": true});
        split_stream(format!("{payload}\n"), "\u{421}").await
    };
    let app = Router::new()
        .route("/v1/chat/completions", post(sse))
        .route("/api/chat", post(ndjson));
    let (base_url, server) = spawn_router(app).await;

    for (url, kind) in [
        (format!("{base_url}/v1"), ChatKind::OpenAi),
        (base_url.clone(), ChatKind::Ollama),
    ] {
        let client = ChatClient::new(LlmConfig::new(url, "mock-model").with_kind(kind)).unwrap();
        let mut deltas = String::new();
        let answer = client
            .stream_complete("system", "hello", |delta| deltas.push_str(delta))
            .await
            .unwrap();
        assert_eq!(answer.text, "Сталь", "{kind:?}");
        assert_eq!(deltas, "Сталь", "{kind:?}");
        assert!(answer.error.is_none(), "{kind:?}");
    }
    server.abort();
}

#[tokio::test]
async fn parallel_extraction_keeps_chunk_order() {
    let mock = Mock::concurrent("ok", 60);
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let client = ChatClient::new(LlmConfig::new(base_url, "mock-model")).unwrap();
    let text = "Альфа подготовила исковое заявление в суд. \
                Бета направила отзыв на иск. \
                Гамма вынесла решение по делу. \
                Дельта обжаловала решение в апелляции. \
                Эпсилон поддержал жалобу. \
                Дзета вернула дело на новое рассмотрение.";
    let options = IndexOptions {
        size: 16,
        overlap: 0,
        ..IndexOptions::default()
    };
    let prepared = rustrag::pipeline::llm::prepare(
        text,
        "docs/order.txt",
        DocumentMeta::default(),
        &analyzer(),
        &options,
        PipelineConfig::new(true, 0).with_llm_concurrency(2),
        &client,
    )
    .await
    .unwrap();
    assert!(prepared.chunks.len() >= 3, "{}", prepared.chunks.len());
    assert_eq!(
        prepared.llm_chunks,
        prepared.chunks.len(),
        "fallback={} errors={:?}",
        prepared.fallback_chunks,
        prepared.errors
    );
    assert_eq!(prepared.fallback_chunks, 0);
    assert!(
        mock.peak.load(Ordering::SeqCst) >= 2,
        "extraction never ran in parallel"
    );
    for (chunk, extraction) in prepared.chunks.iter().zip(&prepared.extractions) {
        assert_eq!(extraction.entities[0].name, first_words(&chunk.content, 3));
    }
    server.abort();
}

#[tokio::test]
async fn webui_query_returns_a_generated_answer_when_configured() {
    let mock = Mock::new();
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let root = temp_root("webui");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let client = ChatClient::new(LlmConfig::new(base_url, "mock-model")).unwrap();
    let state = AppState::new(registry, analyzer())
        .with_default_workspace("demo")
        .with_llm(client);
    let app = router(state);

    let (status, accepted) = json_call(
        &app,
        "POST",
        "/documents/text",
        Some(json!({"text": "Должник ООО «Ромашка» не исполнил обязательство."})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    wait_for_track(&app, &accepted).await;

    let (_, health) = json_call(&app, "GET", "/health", None).await;
    assert_eq!(health["configuration"]["llm_binding"], "openai-compatible");
    assert_eq!(health["configuration"]["extraction_binding"], "llm");

    let (status, answer) = json_call(
        &app,
        "POST",
        "/query",
        Some(json!({"query": "должник", "mode": "mix"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert_eq!(answer["llm_generated"], true);
    assert_eq!(answer["response"], "Сгенерированный ответ [1]");
    assert_eq!(answer["citations"]["verified"], true);
    assert_eq!(answer["citations"]["cited"], json!([1]));
    assert_eq!(answer["citations"]["content_checked"], true);
    assert_eq!(answer["citations"]["supported"], json!([]));
    assert_eq!(answer["citations"]["unsupported"], json!([1]));
    assert!(mock.requests.lock().unwrap().len() >= 2);

    let _ = fs::remove_dir_all(root);
    server.abort();
}

#[tokio::test]
async fn gleaning_adds_entities_missed_by_the_first_pass() {
    let mut mock = Mock::new();
    mock.answer = Arc::new(
        r#"{"entities":[{"name":"Должник","type":"concept","description":"должен"}],"relationships":[]}"#
            .to_string(),
    );
    mock.glean_answer = Arc::new(
        r#"{"entities":[{"name":"Кредитор","type":"concept","description":"требует"}],"relationships":[{"source":"Должник","target":"Кредитор","description":"долг","keywords":"долг"}]}"#
            .to_string(),
    );
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let client = ChatClient::new(LlmConfig::new(base_url, "mock-model")).unwrap();
    let root = temp_root("gleaning");
    let mut workspace = Workspace::create(&root).unwrap();
    let report = rustrag::pipeline::llm::index_document(
        &mut workspace,
        "Должник обязан вернуть долг кредитору.",
        "docs/claim.txt",
        DocumentMeta::default(),
        &analyzer(),
        &IndexOptions::default(),
        PipelineConfig::new(true, 64).with_gleaning(true),
        &client,
    )
    .await
    .unwrap();
    assert_eq!(report.llm_chunks, 1);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert!(workspace
        .entities()
        .iter()
        .any(|entity| entity.name == "Должник"));
    assert!(workspace
        .entities()
        .iter()
        .any(|entity| entity.name == "Кредитор"));
    assert!(workspace
        .relations()
        .iter()
        .any(|relation| relation.src == "Должник" && relation.tgt == "Кредитор"));
    let _ = fs::remove_dir_all(root);
    server.abort();
}

#[tokio::test]
async fn webui_llm_cache_avoids_a_second_provider_call() {
    let mock = Mock::new();
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let root = temp_root("llm-cache");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let client = ChatClient::new(LlmConfig::new(base_url.clone(), "mock-model")).unwrap();
    let state = AppState::new(registry, analyzer())
        .with_default_workspace("demo")
        .with_llm(client);
    let app = router(state);

    let (status, accepted) = json_call(
        &app,
        "POST",
        "/documents/text",
        Some(json!({"text": "Должник ООО «Ромашка» не исполнил обязательство."})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    wait_for_track(&app, &accepted).await;

    let (status, first) = json_call(
        &app,
        "POST",
        "/query",
        Some(json!({"query": "должник", "mode": "mix"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{first}");
    assert_eq!(first["llm_generated"], true);
    let requests_after_first = mock.requests.lock().unwrap().len();
    assert!(requests_after_first >= 2, "extraction + answer");
    let demo = root.join("demo");
    let meta: Value =
        serde_json::from_str(&fs::read_to_string(demo.join("meta.json")).unwrap()).unwrap();
    let generation = meta["generation"].as_str().unwrap();
    assert!(demo.join(generation).join("llm_cache.jsonl").exists());

    // A fresh server process over the same workspace must answer from the
    // persisted cache, without another provider request.
    let registry = WorkspaceRegistry::new(&root).unwrap();
    let client = ChatClient::new(LlmConfig::new(base_url, "mock-model")).unwrap();
    let state = AppState::new(registry, analyzer())
        .with_default_workspace("demo")
        .with_llm(client);
    let reopened = router(state);
    let (status, second) = json_call(
        &reopened,
        "POST",
        "/query",
        Some(json!({"query": "должник", "mode": "mix"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{second}");
    assert_eq!(second["llm_generated"], true);
    assert_eq!(second["response"], first["response"]);
    assert_eq!(mock.requests.lock().unwrap().len(), requests_after_first);

    let _ = fs::remove_dir_all(root);
    server.abort();
}

/// A sentence that shares a content word with its chunk is reported as
/// supported; the check remains a lexical hint, not a factual verdict.
#[tokio::test]
async fn webui_query_matches_a_citation_against_its_chunk() {
    let mut mock = Mock::new();
    mock.answer = Arc::new("Должник не исполнил обязательство [1].".to_string());
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let root = temp_root("webui-support");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let client = ChatClient::new(LlmConfig::new(base_url, "mock-model")).unwrap();
    let state = AppState::new(registry, analyzer())
        .with_default_workspace("demo")
        .with_llm(client);
    let app = router(state);

    let (status, accepted) = json_call(
        &app,
        "POST",
        "/documents/text",
        Some(json!({"text": "Должник ООО «Ромашка» не исполнил обязательство."})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    wait_for_track(&app, &accepted).await;

    let (status, answer) = json_call(
        &app,
        "POST",
        "/query",
        Some(json!({"query": "должник", "mode": "mix"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert_eq!(answer["citations"]["verified"], true);
    assert_eq!(answer["citations"]["content_checked"], true);
    assert_eq!(answer["citations"]["supported"], json!([1]));
    assert_eq!(answer["citations"]["unsupported"], json!([]));

    let _ = fs::remove_dir_all(root);
    server.abort();
}

#[tokio::test]
async fn webui_stream_forwards_deltas_and_verifies_citations() {
    let mock = Mock::new();
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let root = temp_root("webui-stream");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let client = ChatClient::new(LlmConfig::new(base_url, "mock-model")).unwrap();
    let state = AppState::new(registry, analyzer())
        .with_default_workspace("demo")
        .with_llm(client);
    let app = router(state);

    let (status, accepted) = json_call(
        &app,
        "POST",
        "/documents/text",
        Some(json!({"text": "Должник ООО «Ромашка» не исполнил обязательство."})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    wait_for_track(&app, &accepted).await;

    let response = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/query/stream")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"query": "должник", "mode": "mix"}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok()),
        Some("application/x-ndjson; charset=utf-8")
    );
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    let body = String::from_utf8(bytes.to_vec()).unwrap();
    let lines: Vec<Value> = body
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let deltas: String = lines
        .iter()
        .filter_map(|line| line["response"].as_str())
        .collect();
    assert_eq!(deltas, "Сгенерированный ответ [1]");
    assert_eq!(
        lines
            .iter()
            .filter(|line| line["response"].is_string())
            .count(),
        3
    );
    assert!(lines.iter().any(|line| line["llm_generated"] == true));
    let citations = lines
        .iter()
        .find_map(|line| line.get("citations"))
        .expect("citation line");
    assert_eq!(citations["verified"], true);
    assert_eq!(citations["cited"], json!([1]));
    assert_eq!(citations["uncited"], json!([]));
    assert_eq!(citations["content_checked"], true);
    assert_eq!(citations["unsupported"], json!([1]));
    assert!(lines.iter().any(|line| line["response_time"].is_number()));

    let _ = fs::remove_dir_all(root);
    server.abort();
}

#[tokio::test]
async fn webui_stream_falls_back_when_the_provider_is_down() {
    let mock = Mock::new();
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let root = temp_root("webui-stream-down");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let client = ChatClient::new(LlmConfig::new(base_url, "mock-model")).unwrap();
    let state = AppState::new(registry, analyzer())
        .with_default_workspace("demo")
        .with_llm(client);
    let app = router(state);
    let (status, accepted) = json_call(
        &app,
        "POST",
        "/documents/text",
        Some(json!({"text": "Должник ООО «Ромашка» не исполнил обязательство."})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    wait_for_track(&app, &accepted).await;

    mock.failures.store(6, Ordering::SeqCst);
    let response = app
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/query/stream")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"query": "должник", "mode": "mix"}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    let body = String::from_utf8(bytes.to_vec()).unwrap();
    let lines: Vec<Value> = body
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(lines.iter().any(|line| line["llm_generated"] == false));
    assert!(!lines.iter().any(|line| line["llm_generated"] == true));
    assert!(lines.iter().any(|line| line["response"]
        .as_str()
        .is_some_and(|text| text.contains("LLM request failed"))));
    assert!(lines.iter().any(|line| line["error"]
        .as_str()
        .is_some_and(|text| text.contains("500"))));
    assert!(lines.iter().any(|line| line["response_time"].is_number()));

    let _ = fs::remove_dir_all(root);
    server.abort();
}

#[tokio::test]
async fn streaming_endpoint_falls_back_to_a_single_completion() {
    let mut mock = Mock::new();
    mock.json_stream = true;
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let root = temp_root("webui-json-stream");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let client = ChatClient::new(LlmConfig::new(base_url, "mock-model")).unwrap();
    let state = AppState::new(registry, analyzer())
        .with_default_workspace("demo")
        .with_llm(client);
    let app = router(state);
    let (status, accepted) = json_call(
        &app,
        "POST",
        "/documents/text",
        Some(json!({"text": "Должник ООО «Ромашка» не исполнил обязательство."})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    wait_for_track(&app, &accepted).await;

    let response = app
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/query/stream")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"query": "должник", "mode": "mix"}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    let body = String::from_utf8(bytes.to_vec()).unwrap();
    let lines: Vec<Value> = body
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let responses: Vec<&Value> = lines
        .iter()
        .filter(|line| line["response"].is_string())
        .collect();
    assert_eq!(responses.len(), 1);
    assert_eq!(responses[0]["response"], "Сгенерированный ответ [1]");
    assert!(lines.iter().any(|line| line["llm_generated"] == true));
    assert!(!lines.iter().any(|line| line.get("error").is_some()));
    let citations = lines
        .iter()
        .find_map(|line| line.get("citations"))
        .expect("citation line");
    assert_eq!(citations["verified"], true);

    let _ = fs::remove_dir_all(root);
    server.abort();
}

/// Dropping the response body must cancel the provider request instead of
/// letting it generate tokens nobody reads.
#[tokio::test]
async fn dropping_the_stream_cancels_the_provider() {
    let mut mock = Mock::new();
    mock.stream_delay_ms = 100;
    mock.answer = Arc::new(
        (1..=40)
            .map(|part| format!("часть{part} "))
            .collect::<String>(),
    );
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let root = temp_root("stream-cancel");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    let mut workspace = registry.create("demo").unwrap();
    rustrag::index_document(
        &mut workspace,
        "Должник не исполнил обязательство по договору.",
        "act.txt",
        rustrag::DocumentMeta::default(),
        &analyzer(),
        &rustrag::IndexOptions::default(),
    )
    .unwrap();
    workspace.save().unwrap();
    let client = ChatClient::new(LlmConfig::new(base_url, "mock-model")).unwrap();
    let state = AppState::new(registry, analyzer())
        .with_default_workspace("demo")
        .with_llm(client);
    let app = router(state);

    let response = app
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/query/stream")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"query": "должник", "mode": "mix"}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body().into_data_stream();
    let first = body.next().await.expect("first line").unwrap();
    assert!(!first.is_empty());
    let before = mock.stream_deltas.load(Ordering::SeqCst);
    drop(body);

    tokio::time::sleep(Duration::from_millis(400)).await;
    let after = mock.stream_deltas.load(Ordering::SeqCst);
    assert!(
        after <= before + 2,
        "provider kept generating after the client went away: {before} -> {after}"
    );

    let _ = fs::remove_dir_all(root);
    server.abort();
}

async fn json_call(
    app: &Router,
    method: &str,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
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
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

/// Wait for a background upload/track to reach a terminal state.
async fn wait_for_track(app: &Router, accepted: &Value) {
    let track_id = accepted["track_id"].as_str().expect("track id");
    for _ in 0..500 {
        let (status, body) = json_call(
            app,
            "GET",
            &format!("/documents/track_status/{track_id}"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let documents = body["documents"].as_array().cloned().unwrap_or_default();
        let finished = !documents.is_empty()
            && documents.iter().all(|document| {
                matches!(document["status"].as_str(), Some("processed" | "failed"))
            });
        if finished {
            assert!(
                documents
                    .iter()
                    .all(|document| document["status"] == "processed"),
                "background indexing failed: {body}"
            );
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("track {track_id} did not finish");
}

#[tokio::test]
async fn webui_query_fact_checks_a_citation() {
    let mut mock = Mock::new();
    mock.judge_verdict = Arc::new(Mutex::new("contradicted".to_string()));
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let root = temp_root("webui-judge");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let client = ChatClient::new(LlmConfig::new(base_url, "mock-model")).unwrap();
    let state = AppState::new(registry, analyzer())
        .with_default_workspace("demo")
        .with_llm(client);
    let app = router(state);

    let (status, accepted) = json_call(
        &app,
        "POST",
        "/documents/text",
        Some(json!({"text": "Должник ООО «Ромашка» не исполнил обязательство."})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    wait_for_track(&app, &accepted).await;

    let (status, answer) = json_call(
        &app,
        "POST",
        "/query",
        Some(json!({"query": "должник", "mode": "mix", "fact_check": true})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert_eq!(answer["llm_generated"], true);
    assert_eq!(answer["response"], "Сгенерированный ответ [1]");
    let checks = answer["fact_check"]["checks"].as_array().unwrap();
    assert_eq!(checks.len(), 1, "{answer}");
    assert_eq!(checks[0]["reference"], 1);
    assert_eq!(checks[0]["verdict"], "contradicted");
    assert_eq!(checks[0]["reason"], "shared wording");
    assert!(
        checks[0]["sentence"].as_str().unwrap().contains("[1]"),
        "{answer}"
    );
    assert!(answer["fact_check"]["errors"]
        .as_array()
        .unwrap()
        .is_empty());

    let _ = fs::remove_dir_all(root);
    server.abort();
}

#[tokio::test]
async fn a_fact_check_failure_keeps_the_answer() {
    let mut mock = Mock::new();
    mock.judge_failures = Arc::new(AtomicUsize::new(10));
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let root = temp_root("webui-judge-fail");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let client = ChatClient::new(LlmConfig::new(base_url, "mock-model")).unwrap();
    let state = AppState::new(registry, analyzer())
        .with_default_workspace("demo")
        .with_llm(client);
    let app = router(state);

    let (status, accepted) = json_call(
        &app,
        "POST",
        "/documents/text",
        Some(json!({"text": "Должник ООО «Ромашка» не исполнил обязательство."})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    wait_for_track(&app, &accepted).await;

    let (status, answer) = json_call(
        &app,
        "POST",
        "/query",
        Some(json!({"query": "должник", "mode": "mix", "fact_check": true})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert_eq!(answer["response"], "Сгенерированный ответ [1]");
    assert_eq!(answer["llm_generated"], true);
    assert_eq!(answer["citations"]["verified"], true);
    assert!(answer["fact_check"]["checks"]
        .as_array()
        .unwrap()
        .is_empty());
    let errors = answer["fact_check"]["errors"].as_array().unwrap();
    assert_eq!(errors.len(), 1, "{answer}");
    assert!(
        errors[0].as_str().unwrap().contains("reference 1"),
        "{answer}"
    );

    let _ = fs::remove_dir_all(root);
    server.abort();
}

#[tokio::test]
async fn anthropic_completes_and_streams() {
    let mock = Capture::default();
    let app = Router::new()
        .route("/v1/messages", post(anthropic_chat))
        .with_state(mock.clone());
    let (base_url, server) = spawn_router(app).await;
    let client = ChatClient::new(
        LlmConfig::new(base_url, "claude-3-5-sonnet")
            .with_kind(ChatKind::Anthropic)
            .with_api_key(Some("anthropic-secret".into()))
            .with_max_tokens(512),
    )
    .unwrap();

    let answer = client
        .complete("You extract.", "Hello there.")
        .await
        .unwrap();
    assert_eq!(answer, "Hello world");
    let calls = mock.calls();
    assert_eq!(calls.len(), 1);
    let call = &calls[0];
    assert_eq!(call.uri, "/v1/messages");
    assert_eq!(header(&call.headers, "x-api-key"), Some("anthropic-secret"));
    assert_eq!(
        header(&call.headers, "anthropic-version"),
        Some("2023-06-01")
    );
    assert_eq!(call.headers.get("authorization"), None);
    assert_eq!(call.body["model"], "claude-3-5-sonnet");
    assert_eq!(call.body["max_tokens"], 512);
    assert_eq!(call.body["temperature"], 0.0);
    assert_eq!(call.body["system"], "You extract.");
    assert_eq!(call.body["messages"][0]["role"], "user");
    assert_eq!(call.body["messages"][0]["content"], "Hello there.");
    assert_eq!(call.body["stream"], Value::Bool(false));

    let mut deltas = String::new();
    let streamed = client
        .stream_complete("You extract.", "Hello there.", |delta| {
            deltas.push_str(delta);
        })
        .await
        .unwrap();
    assert_eq!(streamed.text, "Привет");
    assert_eq!(deltas, "Привет");
    assert!(streamed.error.is_none());
    let calls = mock.calls();
    assert_eq!(calls[1].body["stream"], Value::Bool(true));

    let error = client.complete("You extract.", "fail").await.unwrap_err();
    let text = error.to_string();
    assert!(text.contains("bad key or model"), "{text}");
    assert!(!text.contains("anthropic-secret"), "{text}");
    server.abort();
}

#[tokio::test]
async fn gemini_completes_and_streams() {
    let mock = Capture::default();
    let app = Router::new().fallback(gemini_chat).with_state(mock.clone());
    let (base_url, server) = spawn_router(app).await;
    let client = ChatClient::new(
        LlmConfig::new(format!("{base_url}/v1beta"), "gemini-test")
            .with_kind(ChatKind::Gemini)
            .with_api_key(Some("google-secret".into()))
            .with_max_tokens(256),
    )
    .unwrap();

    let answer = client
        .complete("You extract.", "Hello there.")
        .await
        .unwrap();
    assert_eq!(answer, "Gemini answer");
    let calls = mock.calls();
    let call = &calls[0];
    assert_eq!(call.uri, "/v1beta/models/gemini-test:generateContent");
    assert_eq!(
        header(&call.headers, "x-goog-api-key"),
        Some("google-secret")
    );
    assert_eq!(call.headers.get("authorization"), None);
    assert!(
        !call.uri.contains("key="),
        "key leaked into URL: {}",
        call.uri
    );
    assert_eq!(
        call.body["systemInstruction"]["parts"][0]["text"],
        "You extract."
    );
    assert_eq!(call.body["contents"][0]["role"], "user");
    assert_eq!(call.body["contents"][0]["parts"][0]["text"], "Hello there.");
    assert_eq!(call.body["generationConfig"]["temperature"], 0.0);
    assert_eq!(call.body["generationConfig"]["maxOutputTokens"], 256);
    assert!(call.body.get("model").is_none());

    let mut deltas = String::new();
    let streamed = client
        .stream_complete("You extract.", "Hello there.", |delta| {
            deltas.push_str(delta);
        })
        .await
        .unwrap();
    assert_eq!(streamed.text, "Привет");
    assert_eq!(deltas, "Привет");
    assert!(streamed.error.is_none());
    let calls = mock.calls();
    assert_eq!(
        calls[1].uri,
        "/v1beta/models/gemini-test:streamGenerateContent?alt=sse"
    );
    assert_eq!(calls[1].body["stream"], Value::Bool(true));
    server.abort();
}

#[tokio::test]
async fn azure_completes_against_a_deployment_url() {
    let mock = Capture::default();
    let app = Router::new().fallback(azure_chat).with_state(mock.clone());
    let (base_url, server) = spawn_router(app).await;
    let client = ChatClient::new(
        LlmConfig::new(base_url.clone(), "deploy")
            .with_kind(ChatKind::Azure)
            .with_api_key(Some("azure-key".into())),
    )
    .unwrap();

    let answer = client
        .complete("You extract.", "Hello there.")
        .await
        .unwrap();
    assert_eq!(answer, "azure answer");
    let calls = mock.calls();
    let call = &calls[0];
    assert_eq!(
        call.uri,
        "/openai/deployments/deploy/chat/completions?api-version=2024-10-21"
    );
    assert_eq!(header(&call.headers, "api-key"), Some("azure-key"));
    assert_eq!(call.headers.get("authorization"), None);
    assert!(call.body.get("model").is_none());
    assert_eq!(call.body["messages"][0]["content"], "You extract.");
    assert_eq!(call.body["messages"][1]["content"], "Hello there.");
    assert_eq!(call.body["max_tokens"], 2048);

    // A base URL that already names the full chat completions path is accepted
    // and never gains a second deployment segment.
    let full = format!("{base_url}/openai/deployments/other/chat/completions");
    let client = ChatClient::new(
        LlmConfig::new(full, "ignored-deployment")
            .with_kind(ChatKind::Azure)
            .with_api_key(Some("azure-key".into())),
    )
    .unwrap();
    assert_eq!(
        client
            .complete("You extract.", "Hello there.")
            .await
            .unwrap(),
        "azure answer"
    );
    let calls = mock.calls();
    assert_eq!(
        calls[1].uri,
        "/openai/deployments/other/chat/completions?api-version=2024-10-21"
    );
    assert!(calls[1].body.get("model").is_none());
    server.abort();
}

#[test]
fn chat_kind_parse_covers_aliases_and_rejects_unknown() {
    assert_eq!(ChatKind::parse("anthropic"), Some(ChatKind::Anthropic));
    assert_eq!(ChatKind::parse(" Claude "), Some(ChatKind::Anthropic));
    assert_eq!(ChatKind::parse("gemini"), Some(ChatKind::Gemini));
    assert_eq!(ChatKind::parse("google"), Some(ChatKind::Gemini));
    assert_eq!(ChatKind::parse("azure"), Some(ChatKind::Azure));
    assert_eq!(ChatKind::parse("azure-openai"), Some(ChatKind::Azure));
    assert_eq!(ChatKind::parse("openai"), Some(ChatKind::OpenAi));
    assert_eq!(ChatKind::parse("openai-compatible"), Some(ChatKind::OpenAi));
    assert_eq!(ChatKind::parse("ollama"), Some(ChatKind::Ollama));
    assert_eq!(ChatKind::parse("bedrock"), Some(ChatKind::Bedrock));
    assert_eq!(ChatKind::parse(""), None);
    for kind in [
        ChatKind::OpenAi,
        ChatKind::Ollama,
        ChatKind::Anthropic,
        ChatKind::Gemini,
        ChatKind::Azure,
        ChatKind::Bedrock,
    ] {
        assert_eq!(ChatKind::parse(kind.as_str()), Some(kind));
    }
}

#[tokio::test]
async fn judge_falls_back_to_the_main_provider() {
    let main = Mock::new();
    let mut judge = Mock::new();
    judge.failures = Arc::new(AtomicUsize::new(1_000));
    let (main_url, main_server) = spawn_mock(main.clone()).await;
    let (judge_url, judge_server) = spawn_mock(judge.clone()).await;
    let root = temp_root("judge-fallback");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let main_client = ChatClient::new(LlmConfig::new(main_url, "main-model")).unwrap();
    let judge_client = ChatClient::new(LlmConfig::new(judge_url, "judge-model")).unwrap();
    let state = AppState::new(registry, analyzer())
        .with_default_workspace("demo")
        .with_llm(main_client)
        .with_judge(judge_client);
    let app = router(state);

    let (status, accepted) = json_call(
        &app,
        "POST",
        "/documents/text",
        Some(json!({"text": "Должник обязан вернуть долг кредитору."})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    wait_for_track(&app, &accepted).await;

    let (status, answer) = json_call(
        &app,
        "POST",
        "/query",
        Some(json!({"query": "должник", "mode": "mix", "fact_check": true})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    let checks = answer["fact_check"]["checks"].as_array().unwrap();
    assert!(!checks.is_empty(), "the fallback judged nothing: {answer}");
    assert_eq!(checks[0]["verdict"], "supported", "{answer}");
    assert_eq!(
        answer["fact_check"]["errors"].as_array().unwrap().len(),
        0,
        "fallback was reported as an error: {answer}"
    );
    assert!(
        !judge.requests.lock().unwrap().is_empty(),
        "the dedicated judge was never called"
    );

    let _ = fs::remove_dir_all(root);
    judge_server.abort();
    main_server.abort();
}

#[tokio::test]
async fn ollama_chat_bypass_forwards_history_and_options() {
    let mock = Mock::new();
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let root = temp_root("bypass-history");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let client = ChatClient::new(LlmConfig::new(base_url, "mock-model")).unwrap();
    let state = AppState::new(registry, analyzer())
        .with_default_workspace("demo")
        .with_llm(client);
    let app = router(state);

    let (status, body) = json_call(
        &app,
        "POST",
        "/api/chat",
        Some(json!({
            "messages": [
                {"role": "user", "content": "первый вопрос"},
                {"role": "assistant", "content": "первый ответ"},
                {"role": "user", "content": "/bypass второй вопрос"}
            ],
            "stream": false,
            "options": {"temperature": 0.3, "num_predict": 64}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["message"]["content"], "Сгенерированный ответ [1]");

    let requests = mock.requests.lock().unwrap();
    let last = requests.last().expect("one provider call");
    let messages = last["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 4, "{last}");
    assert_eq!(messages[1]["content"], "первый вопрос");
    assert_eq!(messages[2]["role"], "assistant");
    assert_eq!(messages[3]["content"], "второй вопрос");
    assert_eq!(last["temperature"], 0.3);
    assert_eq!(last["max_tokens"], 64);
    drop(requests);

    let _ = fs::remove_dir_all(root);
    server.abort();
}

#[tokio::test]
async fn ollama_chat_rag_ignores_history() {
    let mock = Mock::new();
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let root = temp_root("rag-history");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let client = ChatClient::new(LlmConfig::new(base_url, "mock-model")).unwrap();
    let state = AppState::new(registry, analyzer())
        .with_default_workspace("demo")
        .with_llm(client);
    let app = router(state);

    let (status, accepted) = json_call(
        &app,
        "POST",
        "/documents/text",
        Some(json!({"text": "Должник обязан вернуть долг кредитору."})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    wait_for_track(&app, &accepted).await;
    mock.requests.lock().unwrap().clear();

    let (status, body) = json_call(
        &app,
        "POST",
        "/api/chat",
        Some(json!({
            "messages": [
                {"role": "user", "content": "старый вопрос"},
                {"role": "assistant", "content": "старый ответ"},
                {"role": "user", "content": "должник"}
            ],
            "stream": false
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["message"]["content"], "Сгенерированный ответ [1]");

    let requests = mock.requests.lock().unwrap();
    let last = requests.last().expect("one provider call");
    let messages = last["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2, "RAG keeps system + user only: {last}");
    assert!(
        !last.to_string().contains("старый вопрос"),
        "history leaked into a RAG answer: {last}"
    );
    drop(requests);

    let _ = fs::remove_dir_all(root);
    server.abort();
}

#[tokio::test]
async fn ollama_chat_accepts_images_without_a_vision_model() {
    let mock = Mock::new();
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let root = temp_root("chat-images");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let client = ChatClient::new(LlmConfig::new(base_url, "mock-model")).unwrap();
    let state = AppState::new(registry, analyzer())
        .with_default_workspace("demo")
        .with_llm(client);
    let app = router(state);

    let (status, body) = json_call(
        &app,
        "POST",
        "/api/chat",
        Some(json!({
            "messages": [{
                "role": "user",
                "content": "/bypass что на картинке",
                "images": ["iVBORw0KGgo="]
            }],
            "stream": false
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let requests = mock.requests.lock().unwrap();
    let last = requests.last().expect("one provider call");
    let prompt = last["messages"].as_array().unwrap().last().unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(prompt.contains("[Изображение 1:"), "{prompt}");
    assert!(prompt.contains("VLM не настроен"), "{prompt}");
    drop(requests);

    let _ = fs::remove_dir_all(root);
    server.abort();
}

#[tokio::test]
async fn bedrock_sends_a_converse_body_to_a_gateway() {
    let mock = Capture::default();
    let app = Router::new()
        .fallback(bedrock_chat)
        .with_state(mock.clone());
    let (base_url, server) = spawn_router(app).await;
    let client = ChatClient::new(
        LlmConfig::new(base_url, "m")
            .with_kind(ChatKind::Bedrock)
            .with_max_tokens(128),
    )
    .unwrap();

    let answer = client
        .complete("You extract.", "Hello there.")
        .await
        .unwrap();
    assert_eq!(answer, "Bedrock answer");

    let calls = mock.calls();
    assert_eq!(calls.len(), 1);
    let call = &calls[0];
    assert_eq!(call.uri, "/model/m/converse");
    // A non-AWS host is never signed: a local mock or gateway works without
    // AWS keys.
    assert_eq!(call.headers.get("authorization"), None);
    assert_eq!(call.headers.get("x-amz-date"), None);
    assert_eq!(call.body["messages"][0]["role"], "user");
    assert_eq!(
        call.body["messages"][0]["content"][0]["text"],
        "Hello there."
    );
    assert_eq!(call.body["system"][0]["text"], "You extract.");
    assert_eq!(call.body["inferenceConfig"]["maxTokens"], 128);
    assert_eq!(call.body["inferenceConfig"]["temperature"], 0.0);
    assert!(call.body.get("model").is_none());
    assert!(call.body.get("stream").is_none());
    server.abort();
}

#[tokio::test]
async fn bedrock_stream_emits_the_whole_answer_once() {
    let mock = Capture::default();
    let app = Router::new()
        .fallback(bedrock_chat)
        .with_state(mock.clone());
    let (base_url, server) = spawn_router(app).await;
    let client =
        ChatClient::new(LlmConfig::new(base_url, "m").with_kind(ChatKind::Bedrock)).unwrap();

    let mut deltas = Vec::new();
    let streamed = client
        .stream_complete("sys", "q", |delta| deltas.push(delta.to_string()))
        .await
        .unwrap();
    assert_eq!(streamed.text, "Bedrock answer");
    assert_eq!(deltas, vec!["Bedrock answer".to_string()]);
    assert!(streamed.error.is_none());

    // One non-streaming Converse call; the AWS event-stream framing is out of
    // scope.
    let calls = mock.calls();
    assert_eq!(calls.len(), 1);
    assert!(calls[0].body.get("stream").is_none());
    server.abort();
}

#[tokio::test]
async fn bedrock_merges_history_and_keeps_a_leading_user() {
    let mock = Capture::default();
    let app = Router::new()
        .fallback(bedrock_chat)
        .with_state(mock.clone());
    let (base_url, server) = spawn_router(app).await;
    let client =
        ChatClient::new(LlmConfig::new(base_url, "m").with_kind(ChatKind::Bedrock)).unwrap();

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
    let answer = client
        .complete_with_history("sys", &history, "у3", ChatOverrides::default())
        .await
        .unwrap();
    assert_eq!(answer, "Bedrock answer");

    let calls = mock.calls();
    let messages = calls[0].body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 1, "{:?}", calls[0].body);
    assert_eq!(messages[0]["role"], "user");
    assert_eq!(messages[0]["content"][0]["text"], "у1\n\nу2\n\nу3");
    server.abort();
}

#[tokio::test]
async fn bedrock_error_reports_the_message_without_secrets() {
    let mock = Capture::default();
    let app = Router::new()
        .fallback(bedrock_chat)
        .with_state(mock.clone());
    let (base_url, server) = spawn_router(app).await;
    let client =
        ChatClient::new(LlmConfig::new(base_url, "m").with_kind(ChatKind::Bedrock)).unwrap();

    let error = client
        .complete("sys", "fail")
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("bad model"), "{error}");
    assert!(error.contains("400"), "{error}");
    assert!(!error.contains("secret"), "{error}");
    assert!(!error.contains("AKIDEXAMPLE"), "{error}");
    server.abort();
}

#[test]
fn bedrock_kind_aliases_and_as_str() {
    for alias in ["bedrock", "aws", "aws-bedrock", " Bedrock "] {
        assert_eq!(ChatKind::parse(alias), Some(ChatKind::Bedrock), "{alias}");
    }
    assert_eq!(ChatKind::Bedrock.as_str(), "bedrock");
}

#[tokio::test]
async fn a_stream_longer_than_the_timeout_is_not_cut_while_text_keeps_coming() {
    let mut mock = Mock::new();
    mock.answer = Arc::new("раз два три четыре пять шесть семь".to_string());
    mock.stream_delay_ms = 450;
    let (base_url, server) = spawn_mock(mock).await;
    let client = ChatClient::new(LlmConfig::new(base_url, "m").with_timeout(1)).unwrap();

    let started = std::time::Instant::now();
    let streamed = client.stream_complete("sys", "q", |_| {}).await.unwrap();
    assert!(started.elapsed() > Duration::from_secs(2));
    assert_eq!(streamed.text, "раз два три четыре пять шесть семь");
    assert!(streamed.error.is_none());
    server.abort();
}

#[tokio::test]
async fn a_silent_stream_ends_after_the_timeout_and_keeps_the_text() {
    async fn stalls() -> Response {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, Infallible>>(1);
        tokio::spawn(async move {
            let payload = json!({"choices": [{"delta": {"content": "начало"}}]});
            let _ = tx
                .send(Ok(Bytes::from(format!("data: {payload}\n\n"))))
                .await;
            tokio::time::sleep(Duration::from_secs(30)).await;
        });
        Response::builder()
            .header("content-type", "text/event-stream")
            .body(Body::from_stream(ReceiverStream::new(rx)))
            .unwrap()
    }
    let (base_url, server) =
        spawn_router(Router::new().route("/v1/chat/completions", post(stalls))).await;
    let client =
        ChatClient::new(LlmConfig::new(format!("{base_url}/v1"), "m").with_timeout(1)).unwrap();

    let started = std::time::Instant::now();
    let streamed = client.stream_complete("sys", "q", |_| {}).await.unwrap();
    assert!(started.elapsed() < Duration::from_secs(10));
    assert_eq!(streamed.text, "начало");
    assert!(streamed.error.is_some());
    server.abort();
}

#[tokio::test]
async fn retry_after_delays_the_next_attempt() {
    #[derive(Clone)]
    struct Times(Arc<Mutex<Vec<std::time::Instant>>>);
    async fn limited(State(times): State<Times>) -> Response {
        let mut times = times.0.lock().unwrap();
        times.push(std::time::Instant::now());
        if times.len() == 1 {
            return Response::builder()
                .status(StatusCode::TOO_MANY_REQUESTS)
                .header("retry-after", "1")
                .body(Body::from("slow down"))
                .unwrap();
        }
        Json(json!({"choices": [{"message": {"content": "ok"}}]})).into_response()
    }
    let times = Times(Arc::new(Mutex::new(Vec::new())));
    let app = Router::new()
        .route("/v1/chat/completions", post(limited))
        .with_state(times.clone());
    let (base_url, server) = spawn_router(app).await;
    let client = ChatClient::new(LlmConfig::new(format!("{base_url}/v1"), "m")).unwrap();

    assert_eq!(client.complete("sys", "q").await.unwrap(), "ok");
    let times = times.0.lock().unwrap();
    assert_eq!(times.len(), 2);
    assert!(times[1] - times[0] >= Duration::from_millis(990));
    server.abort();
}

#[tokio::test]
async fn calls_to_one_provider_share_a_limit_of_requests_in_flight() {
    let mock = Mock::concurrent("ответ", 150);
    let (base_url, server) = spawn_mock(mock.clone()).await;
    let client = ChatClient::new(LlmConfig::new(base_url, "m"))
        .unwrap()
        .with_max_in_flight(2);
    let calls: Vec<_> = (0..6)
        .map(|_| {
            let client = client.clone();
            tokio::spawn(async move { client.complete("sys", "q").await.unwrap() })
        })
        .collect();
    for call in calls {
        call.await.unwrap();
    }
    assert_eq!(mock.peak.load(Ordering::SeqCst), 2);
    server.abort();
}
