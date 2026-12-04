//! compatible WebUI endpoints and embedded static assets.

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::task::JoinHandle;
use tower::ServiceExt;

use rustrag::api::{router, AppState};
use rustrag::store::{DocStatus, DocStatusRecord, WorkspaceRegistry};
use rustrag::{
    Analyzer, EmbedKind, EmbeddingClient, EmbeddingConfig, Lemmatizer, ParserConfig, ParserKind,
    RerankConfig, RerankKind, Reranker, VisionClient, VlmConfig, VlmKind,
};

fn temp_root(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "rustrag-webui-{}-{name}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&path).unwrap();
    path
}

fn app(name: &str) -> (Router, PathBuf) {
    let root = temp_root(name);
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let analyzer = Analyzer::new(Lemmatizer::new(None));
    let state = AppState::new(registry, analyzer).with_default_workspace("demo");
    (router(state), root)
}

async fn json_call(
    app: &Router,
    method: &str,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    let body = match body {
        Some(value) => {
            builder = builder.header("content-type", "application/json");
            Body::from(value.to_string())
        }
        None => Body::empty(),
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
    let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, value)
}

async fn raw_call(app: &Router, uri: &str) -> (StatusCode, String, String) {
    let response = app
        .clone()
        .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let content_type = response
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_string();
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    (
        status,
        content_type,
        String::from_utf8_lossy(&bytes).to_string(),
    )
}

/// Poll `/documents/track_status/{track}` until every document is terminal.
async fn wait_track(app: &Router, track_id: &str) -> Value {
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
        let terminal = !documents.is_empty()
            && documents.iter().all(|document| {
                matches!(document["status"].as_str(), Some("processed" | "failed"))
            });
        if terminal {
            return body;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("track {track_id} did not finish");
}

/// Rebuild a router over an existing registry root.
fn app_at(root: &PathBuf) -> Router {
    let registry = WorkspaceRegistry::new(root).unwrap();
    let state = AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
        .with_default_workspace("demo");
    router(state)
}

fn multipart_body(filename: &str, text: &str) -> (String, Vec<u8>) {
    multipart_body_bytes(filename, text.as_bytes())
}

fn multipart_body_bytes(filename: &str, bytes: &[u8]) -> (String, Vec<u8>) {
    let boundary = "rustrag-boundary";
    let mut body = Vec::new();
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        format!("Content-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n")
            .as_bytes(),
    );
    body.extend_from_slice(b"Content-Type: application/octet-stream\r\n\r\n");
    body.extend_from_slice(bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={boundary}"), body)
}

/// Minimal stored-entry DOCX fixture: `<w:body>…</w:body>` in one member.
fn docx(body: &str) -> Vec<u8> {
    let xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">
  <w:body>{body}</w:body>
</w:document>"#
    );
    let name = "word/document.xml";
    let data = xml.as_bytes();
    let mut out = Vec::new();
    out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&(name.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(name.as_bytes());
    out.extend_from_slice(data);
    let central = out.len();
    out.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&(name.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(name.as_bytes());
    let end = out.len();
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&((end - central) as u32).to_le_bytes());
    out.extend_from_slice(&(central as u32).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

/// A DOCX with one embedded PNG in `word/media`.
fn docx_with_image(media: &[u8]) -> Vec<u8> {
    let document = r#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
            xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
            xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
            xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
  <w:body>
    <w:p><w:r><w:t>Договор с печатью организации.</w:t></w:r></w:p>
    <w:p><w:r><w:t>Печать:</w:t></w:r>
      <w:r><w:drawing><wp:inline>
        <wp:docPr id="1" name="Picture 1" descr="Печать организации"/>
        <a:graphic><a:graphicData><pic:pic><pic:nvPicPr>
          <pic:cNvPr id="1" name="image1.png"/>
        </pic:nvPicPr><pic:blipFill><a:blip r:embed="rId5"/></pic:blipFill></pic:pic>
        </a:graphicData></a:graphic>
      </wp:inline></w:drawing></w:r>
    </w:p>
  </w:body>
</w:document>"#;
    let relationships = r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId5" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/image1.png"/>
</Relationships>"#;
    zip_entries(&[
        ("word/document.xml", document.as_bytes()),
        ("word/_rels/document.xml.rels", relationships.as_bytes()),
        ("word/media/image1.png", media),
    ])
}

/// Minimal stored-entry ZIP with several members.
fn zip_entries(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central_records = Vec::new();
    for (name, data) in entries {
        let local = out.len() as u32;
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);

        let mut record = Vec::new();
        record.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        record.extend_from_slice(&20u16.to_le_bytes());
        record.extend_from_slice(&20u16.to_le_bytes());
        record.extend_from_slice(&0u16.to_le_bytes());
        record.extend_from_slice(&0u16.to_le_bytes());
        record.extend_from_slice(&0u32.to_le_bytes());
        record.extend_from_slice(&0u32.to_le_bytes());
        record.extend_from_slice(&(data.len() as u32).to_le_bytes());
        record.extend_from_slice(&(data.len() as u32).to_le_bytes());
        record.extend_from_slice(&(name.len() as u16).to_le_bytes());
        record.extend_from_slice(&0u16.to_le_bytes());
        record.extend_from_slice(&0u16.to_le_bytes());
        record.extend_from_slice(&0u16.to_le_bytes());
        record.extend_from_slice(&0u16.to_le_bytes());
        record.extend_from_slice(&0u32.to_le_bytes());
        record.extend_from_slice(&local.to_le_bytes());
        record.extend_from_slice(name.as_bytes());
        central_records.push(record);
    }
    let central = out.len();
    for record in &central_records {
        out.extend_from_slice(record);
    }
    let end = out.len();
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&((end - central) as u32).to_le_bytes());
    out.extend_from_slice(&(central as u32).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

/// Mock OpenAI-compatible vision endpoint; `fail` makes every call 500.
async fn spawn_vlm(fail: bool) -> (String, Arc<Mutex<Vec<Value>>>, JoinHandle<()>) {
    let requests: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let state = requests.clone();
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let state = state.clone();
            async move {
                state.lock().unwrap().push(body);
                if fail {
                    return Err(StatusCode::INTERNAL_SERVER_ERROR);
                }
                Ok(Json(json!({
                    "choices": [{ "message": { "content": "Печать организации с гербом." } }]
                })))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{address}"), requests, server)
}

fn app_with_vlm(name: &str, endpoint: String) -> (Router, PathBuf) {
    let root = temp_root(name);
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let vlm = VisionClient::new(VlmConfig {
        endpoint,
        model: "mock-vl".into(),
        kind: VlmKind::OpenAi,
        timeout: Duration::from_secs(5),
        api_key: None,
        max_tokens: 100,
    })
    .unwrap();
    let state = AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
        .with_default_workspace("demo")
        .with_vlm(vlm);
    (router(state), root)
}

/// Mock OpenAI-compatible embeddings: four dimensions, deterministic by topic.
async fn spawn_embeddings() -> (String, JoinHandle<()>) {
    let app = Router::new().route(
        "/v1/embeddings",
        post(|Json(body): Json<Value>| async move {
            let inputs = body["input"].as_array().cloned().unwrap_or_default();
            let data: Vec<Value> = inputs
                .iter()
                .enumerate()
                .map(|(index, input)| {
                    let text = input.as_str().unwrap_or_default().to_lowercase();
                    let vector = if text.contains("должник") || text.contains("фигурант")
                    {
                        vec![1.0, 0.0, 0.0, 0.0]
                    } else if text.contains("погода") {
                        vec![0.0, 1.0, 0.0, 0.0]
                    } else {
                        vec![0.0, 0.0, 1.0, 0.0]
                    };
                    json!({"index": index, "embedding": vector})
                })
                .collect();
            Json(json!({"data": data}))
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{address}/v1"), server)
}

fn app_with_embedder(name: &str, endpoint: String) -> (Router, PathBuf) {
    let root = temp_root(name);
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let embedder = EmbeddingClient::new(EmbeddingConfig {
        endpoint,
        model: "mock-embed".into(),
        kind: EmbedKind::OpenAi,
        timeout: Duration::from_secs(5),
        batch_size: 8,
        api_key: None,
        dimensions: Some(4),
    })
    .unwrap();
    let state = AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
        .with_default_workspace("demo")
        .with_embedder(embedder);
    (router(state), root)
}

/// Mock Cohere-compatible reranker: the weather chunk wins regardless of BM25.
async fn spawn_reranker() -> (String, JoinHandle<()>) {
    let app = Router::new().route(
        "/v2/rerank",
        post(|Json(body): Json<Value>| async move {
            let documents = body["documents"].as_array().cloned().unwrap_or_default();
            let results: Vec<Value> = documents
                .iter()
                .enumerate()
                .map(|(index, document)| {
                    let score = if document.as_str().unwrap_or_default().contains("Погода") {
                        0.9
                    } else {
                        0.1
                    };
                    json!({"index": index, "relevance_score": score})
                })
                .collect();
            Json(json!({"results": results}))
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{address}/v2/rerank"), server)
}

fn app_with_reranker(name: &str, endpoint: String, min_score: f64) -> (Router, PathBuf) {
    let root = temp_root(name);
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let reranker = Reranker::new(RerankConfig {
        endpoint,
        model: "mock-rerank".into(),
        kind: RerankKind::Cohere,
        timeout: Duration::from_secs(5),
        api_key: None,
        min_score,
    })
    .unwrap();
    let state = AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
        .with_default_workspace("demo")
        .with_reranker(reranker);
    (router(state), root)
}

/// Mock Docling Serve answering `/v1/convert/file`.
async fn spawn_parser() -> (String, JoinHandle<()>) {
    let app = Router::new().route(
        "/v1/convert/file",
        post(|_body: axum::body::Bytes| async {
            Json(json!({
                "status": "success",
                "document": {
                    "md_content": "# Решение суда\n\nДолжник обязан возместить убытки кредитора."
                }
            }))
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{address}"), server)
}

#[tokio::test]
async fn webui_reports_health_auth_and_customization() {
    let (app, root) = app("health");
    let (status, body) = json_call(&app, "GET", "/health", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["status"], "healthy");
    assert_eq!(body["configuration"]["workspace"], "demo");
    assert_eq!(body["webui_available"], true);

    let (status, body) = json_call(&app, "GET", "/auth-status", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["auth_mode"], "disabled");
    assert_eq!(body["auth_configured"], false);

    let (status, body) = json_call(&app, "GET", "/ui/customization", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["brand"]["title"], "RustRAG");

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_can_index_query_and_list_documents() {
    let (app, root) = app("documents");
    let (status, body) = json_call(
        &app,
        "POST",
        "/documents/text",
        Some(json!({"text": "Debtor is liable for the debt."})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], "success");
    let track_id = body["track_id"].as_str().unwrap().to_string();
    let finished = wait_track(&app, &track_id).await;
    assert_eq!(finished["documents"][0]["status"], "processed");

    let (status, docs) = json_call(
        &app,
        "POST",
        "/documents/paginated",
        Some(json!({
            "page": 1,
            "page_size": 10,
            "sort_field": "id",
            "sort_direction": "asc"
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(docs["pagination"]["total_count"], 1);
    assert_eq!(docs["documents"][0]["status"], "processed");
    assert_eq!(
        docs["documents"][0]["file_path"],
        format!("webui/{track_id}")
    );

    let (status, track) = json_call(
        &app,
        "GET",
        &format!("/documents/track_status/{track_id}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(track["total_count"], 1);

    let (status, answer) = json_call(
        &app,
        "POST",
        "/query",
        Some(json!({"query": "debtor", "mode": "mix"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(answer["llm_generated"], false);
    assert!(answer["response"]
        .as_str()
        .unwrap()
        .contains("Debtor is liable"));

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/query/stream")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"query": "debtor", "mode": "mix"}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    let body = String::from_utf8(body.to_vec()).unwrap();
    assert!(body.contains("\"llm_generated\":false"));
    assert!(body.contains("\"response\""));

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_graph_endpoints_use_stored_records() {
    let (app, root) = app("graph");
    let (status, body) = json_call(
        &app,
        "POST",
        "/workspaces/demo/records",
        Some(json!({
            "entities": [
                {"name": "Debtor", "entity_type": "PERSON", "description": "owes"},
                {"name": "Creditor", "entity_type": "PERSON", "description": "is owed"}
            ],
            "relations": [
                {"src": "Debtor", "tgt": "Creditor", "description": "debt", "weight": 2.0}
            ],
            "vectors": []
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (status, graph) = json_call(&app, "GET", "/graphs?label=*", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(graph["nodes"].as_array().unwrap().len(), 2);
    assert_eq!(graph["edges"].as_array().unwrap().len(), 1);
    assert_eq!(graph["edges"][0]["source"], "Creditor");
    assert_eq!(graph["edges"][0]["target"], "Debtor");
    assert_eq!(graph["edges"][0]["properties"]["weight"], 2.0);

    let (status, labels) = json_call(&app, "GET", "/graph/label/list", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(labels, json!(["Creditor", "Debtor"]));

    let (status, labels) = json_call(&app, "GET", "/graph/label/search?q=deb", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(labels, json!(["Debtor"]));

    let (status, body) = json_call(&app, "GET", "/graph/entity/exists?name=Debtor", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["exists"], true);

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_static_assets_are_embedded() {
    let (app, root) = app("static");
    let (status, content_type, html) = raw_call(&app, "/").await;
    assert_eq!(status, StatusCode::OK);
    assert!(content_type.starts_with("text/html"));
    assert!(html.contains("RustRAG"));
    assert!(html.contains("__LIGHTRAG_CONFIG__"));

    let (status, _, html) = raw_call(&app, "/webui/").await;
    assert_eq!(status, StatusCode::OK);
    assert!(html.contains("assets/"));

    let (status, content_type, _) = raw_call(&app, "/favicon.png").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, "image/png");

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_upload_query_and_delete_documents() {
    let (app, root) = app("upload");
    let text = "Должник ООО «Ромашка» не исполнил обязательство по договору. \
                Суд применил ст. 395 ГК РФ и взыскал долг.";
    let (content_type, body) = multipart_body("claim.txt", text);
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/documents/upload")
                .header("content-type", content_type)
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["status"], "success");
    let track_id = body["track_id"].as_str().unwrap().to_string();
    wait_track(&app, &track_id).await;

    let (_, docs) = json_call(
        &app,
        "POST",
        "/documents/paginated",
        Some(json!({"page": 1, "page_size": 10})),
    )
    .await;
    assert_eq!(docs["pagination"]["total_count"], 1);
    assert_eq!(docs["documents"][0]["file_path"], "claim.txt");
    assert!(docs["documents"][0]["chunks_count"].as_u64().unwrap() > 0);
    let document_id = docs["documents"][0]["id"].as_str().unwrap().to_string();

    let (_, info) = json_call(&app, "GET", "/workspaces/demo", None).await;
    assert!(info["entities"].as_u64().unwrap() > 0, "{info}");
    assert!(info["relations"].as_u64().unwrap() > 0, "{info}");
    assert!(info["vectors"].as_u64().unwrap() > 0, "{info}");

    let (status, answer) = json_call(
        &app,
        "POST",
        "/query",
        Some(json!({"query": "должник", "mode": "mix"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(answer["response"].as_str().unwrap().contains("Ромашка"));

    let (status, deleted) = json_call(
        &app,
        "DELETE",
        "/documents/delete_document",
        Some(json!({"doc_ids": [document_id]})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{deleted}");
    assert_eq!(deleted["status"], "deletion_started");
    assert_eq!(deleted["deleted"]["documents"], 1);

    let (_, docs) = json_call(
        &app,
        "POST",
        "/documents/paginated",
        Some(json!({"page": 1, "page_size": 10})),
    )
    .await;
    assert_eq!(docs["pagination"]["total_count"], 0);
    let (_, info) = json_call(&app, "GET", "/workspaces/demo", None).await;
    assert_eq!(info["chunks"], 0);
    assert_eq!(info["entities"], 0);
    assert_eq!(info["relations"], 0);
    assert_eq!(info["vectors"], 0);

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_clear_and_unsupported_upload() {
    let (app, root) = app("clear");
    let (content_type, body) =
        multipart_body("doc.md", "Трудовой договор расторгнут по соглашению.");
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/documents/upload")
                .header("content-type", content_type)
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let accepted: Value = serde_json::from_slice(&bytes).unwrap();
    wait_track(&app, accepted["track_id"].as_str().unwrap()).await;
    let (status, cleared) =
        json_call(&app, "DELETE", "/documents?clear_llm_cache=false", None).await;
    assert_eq!(status, StatusCode::OK, "{cleared}");
    assert_eq!(cleared["deleted"]["documents"], 1);

    let (content_type, body) = multipart_body("scan.pdf", "%PDF-not-text");
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/documents/upload")
                .header("content-type", content_type)
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_tracks_background_statuses_and_survives_a_restart() {
    let (app, root) = app("statuses");
    let (status, body) = json_call(
        &app,
        "POST",
        "/documents/texts",
        Some(json!({
            "texts": [
                "Первый документ: должник обязан вернуть долг.",
                "Второй документ: суд рассмотрел спор."
            ]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let track_id = body["track_id"].as_str().unwrap().to_string();
    let finished = wait_track(&app, &track_id).await;
    assert_eq!(finished["total_count"], 2);
    assert_eq!(finished["status_summary"]["processed"], 2);

    let (_, counts) = json_call(&app, "GET", "/documents/status_counts", None).await;
    assert_eq!(counts["status_counts"]["processed"], 2);
    assert_eq!(counts["status_counts"]["failed"], 0);

    let (_, pipeline) = json_call(&app, "GET", "/documents/pipeline_status", None).await;
    assert_eq!(pipeline["busy"], false);
    assert_eq!(pipeline["docs"], 2);
    assert_eq!(pipeline["cur_batch"], 2);

    // Cancelling an idle pipeline must not poison the next batch.
    let (status, cancelled) = json_call(&app, "POST", "/documents/cancel_pipeline", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(cancelled["message"], "no pipeline is running");
    let (_, accepted) = json_call(
        &app,
        "POST",
        "/documents/text",
        Some(json!({"text": "Третий документ: стороны заключили мировое соглашение."})),
    )
    .await;
    let finished = wait_track(&app, accepted["track_id"].as_str().unwrap()).await;
    assert_eq!(finished["documents"][0]["status"], "processed");

    // Status rows are persisted next to the records, not kept in the process.
    let reopened = app_at(&root);
    let (_, counts) = json_call(&reopened, "GET", "/documents/status_counts", None).await;
    assert_eq!(counts["status_counts"]["processed"], 3);
    let (_, docs) = json_call(
        &reopened,
        "POST",
        "/documents/paginated",
        Some(json!({"page": 1, "page_size": 10, "sort_field": "id"})),
    )
    .await;
    assert_eq!(docs["pagination"]["total_count"], 3);
    assert_eq!(docs["documents"][0]["status"], "processed");
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_reranks_merged_chunks() {
    let (endpoint, server) = spawn_reranker().await;
    let (app, root) = app_with_reranker("rerank", endpoint, 0.0);
    for text in [
        "Должник обязан вернуть долг по договору поставки.",
        "Погода сегодня солнечная, осадков не ожидается.",
    ] {
        let (_, accepted) =
            json_call(&app, "POST", "/documents/text", Some(json!({"text": text}))).await;
        wait_track(&app, accepted["track_id"].as_str().unwrap()).await;
    }

    let (status, answer) = json_call(
        &app,
        "POST",
        "/query",
        Some(json!({"query": "должник", "mode": "mix", "chunk_top_k": 1})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    let response = answer["response"].as_str().unwrap();
    assert!(
        response.contains(r#""content": "Погода сегодня солнечная"#),
        "{response}"
    );
    assert!(
        !response.contains(r#""content": "Должник обязан"#),
        "the debt chunk should be reranked out: {response}"
    );
    assert_eq!(
        answer["llm_generated"], false,
        "no provider is configured; only the context is returned"
    );
    let _ = fs::remove_dir_all(&root);
    server.abort();
}

#[tokio::test]
async fn webui_rerank_failure_keeps_the_retrieval_order() {
    let (app, root) = app_with_reranker(
        "rerank-down",
        "http://127.0.0.1:1/v2/rerank".to_string(),
        0.0,
    );
    let (_, accepted) = json_call(
        &app,
        "POST",
        "/documents/text",
        Some(json!({"text": "Должник обязан вернуть долг по договору поставки."})),
    )
    .await;
    wait_track(&app, accepted["track_id"].as_str().unwrap()).await;

    let (status, answer) = json_call(
        &app,
        "POST",
        "/query",
        Some(json!({"query": "должник", "mode": "mix"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert!(answer["response"]
        .as_str()
        .unwrap()
        .contains("вернуть долг"));
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_provider_embeddings_drive_vector_retrieval() {
    let (endpoint, server) = spawn_embeddings().await;
    let (app, root) = app_with_embedder("embed", endpoint);
    for text in [
        "Должник обязан вернуть долг по договору поставки.",
        "Погода сегодня солнечная, осадков не ожидается.",
    ] {
        let (_, accepted) =
            json_call(&app, "POST", "/documents/text", Some(json!({"text": text}))).await;
        wait_track(&app, accepted["track_id"].as_str().unwrap()).await;
    }

    let workspace = WorkspaceRegistry::new(&root).unwrap().open("demo").unwrap();
    let config = workspace.pipeline_config().unwrap();
    assert_eq!(
        config.embedding_binding.as_deref(),
        Some("openai:mock-embed")
    );
    assert_eq!(workspace.embedding_dimensions(), Some(4));
    assert!(workspace
        .vectors()
        .iter()
        .all(|vector| vector.vector.len() == 4));

    // "фигурант" is absent from the chunk text, so BM25 cannot find it; the
    // provider maps it to the same vector as "должник".
    let (status, answer) = json_call(
        &app,
        "POST",
        "/query",
        Some(json!({"query": "фигурант", "mode": "mix", "chunk_top_k": 5})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    let response = answer["response"].as_str().unwrap();
    assert!(
        response.contains(r#""content": "Должник обязан"#),
        "{response}"
    );

    let _ = fs::remove_dir_all(&root);
    server.abort();
}

#[tokio::test]
async fn scoped_index_uses_the_provider_embedder() {
    let (endpoint, server) = spawn_embeddings().await;
    let (app, root) = app_with_embedder("scoped-embed", endpoint);

    let (status, body) = json_call(
        &app,
        "POST",
        "/workspaces/demo/index",
        Some(json!({
            "source": "docs/scoped.txt",
            "text": "Должник обязан вернуть долг по договору поставки.",
            "pipeline": true
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["documents"], 1);
    assert!(body["vectors"].as_u64().unwrap() >= 1, "{body}");

    let workspace = WorkspaceRegistry::new(&root).unwrap().open("demo").unwrap();
    assert_eq!(
        workspace
            .pipeline_config()
            .and_then(|config| config.embedding_binding)
            .as_deref(),
        Some("openai:mock-embed")
    );
    assert_eq!(workspace.embedding_dimensions(), Some(4));
    assert!(workspace
        .vectors()
        .iter()
        .all(|vector| vector.vector.len() == 4));

    let _ = fs::remove_dir_all(&root);
    server.abort();
}

#[tokio::test]
async fn provider_workspace_graph_edits_refresh_vectors() {
    let (endpoint, server) = spawn_embeddings().await;
    let (app, root) = app_with_embedder("provider-graph", endpoint);

    let (status, indexed) = json_call(
        &app,
        "POST",
        "/workspaces/demo/index",
        Some(json!({
            "source": "docs/graph.txt",
            "text": "Должник обязан кредитору вернуть долг. Кредитор требует исполнения.",
            "pipeline": true
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{indexed}");
    let (_, labels) = json_call(&app, "GET", "/graph/label/list", None).await;
    let labels = labels.as_array().cloned().unwrap_or_default();
    assert!(!labels.is_empty(), "{labels:?}");
    let entity = labels[0].as_str().unwrap().to_string();

    let (status, edited) = json_call(
        &app,
        "POST",
        "/graph/entity/edit",
        Some(json!({
            "entity_name": entity,
            "updated_data": {"description": "обновлённое описание обязательства"}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{edited}");

    let workspace = WorkspaceRegistry::new(&root).unwrap().open("demo").unwrap();
    let entity_vector = workspace.vectors().iter().find(|vector| {
        vector.kind == rustrag::store::records::VectorKind::Entity && vector.id == entity
    });
    assert!(
        entity_vector.is_some(),
        "missing entity vector for {entity}"
    );
    assert_eq!(entity_vector.unwrap().vector.len(), 4);

    let (status, renamed) = json_call(
        &app,
        "POST",
        "/graph/entity/edit",
        Some(json!({
            "entity_name": entity,
            "updated_data": {"entity_name": "Заёмщик"},
            "allow_rename": true
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{renamed}");
    let workspace = WorkspaceRegistry::new(&root).unwrap().open("demo").unwrap();
    assert!(
        workspace.vectors().iter().any(|vector| {
            vector.kind == rustrag::store::records::VectorKind::Entity && vector.id == "Заёмщик"
        }),
        "renamed entity has no vector"
    );
    assert!(
        !workspace.vectors().iter().any(|vector| {
            vector.kind == rustrag::store::records::VectorKind::Entity && vector.id == entity
        }),
        "old entity vector survived the rename"
    );

    let (_, graph) = json_call(&app, "GET", "/graphs?label=*", None).await;
    let edge = graph["edges"]
        .as_array()
        .and_then(|edges| edges.first())
        .cloned();
    if let Some(edge) = edge {
        let source = edge["source"].as_str().unwrap().to_string();
        let target = edge["target"].as_str().unwrap().to_string();
        let (status, edited) = json_call(
            &app,
            "POST",
            "/graph/relation/edit",
            Some(json!({
                "source_id": source,
                "target_id": target,
                "updated_data": {"description": "обновлённая связь", "weight": 2.0}
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{edited}");
        let key = rustrag::retrieval::pair_key(&source, &target);
        let id = format!("{}→{}", key.0, key.1);
        let workspace = WorkspaceRegistry::new(&root).unwrap().open("demo").unwrap();
        assert!(
            workspace.vectors().iter().any(|vector| {
                vector.kind == rustrag::store::records::VectorKind::Relation && vector.id == id
            }),
            "missing relation vector {id}"
        );
    }

    let _ = fs::remove_dir_all(&root);
    server.abort();
}

#[tokio::test]
async fn provider_workspace_graph_crud_refreshes_vectors() {
    let (endpoint, server) = spawn_embeddings().await;
    let (app, root) = app_with_embedder("provider-graph-crud", endpoint);
    let (status, indexed) = json_call(
        &app,
        "POST",
        "/workspaces/demo/index",
        Some(json!({
            "source": "docs/crud.txt",
            "text": "Должник обязан кредитору. Кредитор требует долг.",
            "pipeline": true
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{indexed}");
    let (_, labels) = json_call(&app, "GET", "/graph/label/list", None).await;
    let entity = labels[0].as_str().unwrap().to_string();

    let (status, created) = json_call(
        &app,
        "POST",
        "/graph/entity/create",
        Some(json!({
            "entity_name": "Гарант",
            "entity_data": {"description": "отвечает за должника", "entity_type": "PERSON"}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{created}");
    let workspace = WorkspaceRegistry::new(&root).unwrap().open("demo").unwrap();
    assert!(workspace.vectors().iter().any(|vector| {
        vector.kind == rustrag::store::records::VectorKind::Entity && vector.id == "Гарант"
    }));

    let (status, relation) = json_call(
        &app,
        "POST",
        "/graph/relation/create",
        Some(json!({
            "source_entity": "Гарант",
            "target_entity": entity,
            "relation_data": {"description": "поручительство", "weight": 1.0}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{relation}");
    let key = rustrag::retrieval::pair_key("Гарант", &entity);
    let id = format!("{}→{}", key.0, key.1);
    let workspace = WorkspaceRegistry::new(&root).unwrap().open("demo").unwrap();
    assert!(workspace.vectors().iter().any(|vector| {
        vector.kind == rustrag::store::records::VectorKind::Relation && vector.id == id
    }));

    let (status, merged) = json_call(
        &app,
        "POST",
        "/graph/entities/merge",
        Some(json!({
            "entities_to_change": ["Гарант"],
            "entity_to_change_into": "Поручитель"
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{merged}");
    let workspace = WorkspaceRegistry::new(&root).unwrap().open("demo").unwrap();
    assert!(workspace.vectors().iter().any(|vector| {
        vector.kind == rustrag::store::records::VectorKind::Entity && vector.id == "Поручитель"
    }));
    assert!(!workspace.vectors().iter().any(|vector| {
        vector.kind == rustrag::store::records::VectorKind::Entity && vector.id == "Гарант"
    }));

    let (status, deleted) = json_call(
        &app,
        "DELETE",
        "/graph/entity/delete",
        Some(json!({"entity_name": "Поручитель"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{deleted}");
    let workspace = WorkspaceRegistry::new(&root).unwrap().open("demo").unwrap();
    assert!(!workspace.vectors().iter().any(|vector| {
        vector.kind == rustrag::store::records::VectorKind::Entity && vector.id == "Поручитель"
    }));

    let _ = fs::remove_dir_all(&root);
    server.abort();
}

#[tokio::test]
async fn webui_provider_embedding_rejects_a_local_workspace() {
    let (endpoint, server) = spawn_embeddings().await;
    let (app, root) = app_with_embedder("embed-mismatch", endpoint);
    {
        let mut workspace = WorkspaceRegistry::new(&root).unwrap().open("demo").unwrap();
        rustrag::pipeline::index_document(
            &mut workspace,
            "Старый локальный документ про долг.",
            "old.txt",
            rustrag::DocumentMeta::default(),
            &Analyzer::new(Lemmatizer::new(None)),
            &rustrag::IndexOptions::default(),
            rustrag::PipelineConfig::new(true, 256),
        )
        .unwrap();
        workspace.save().unwrap();
    }

    let (_, accepted) = json_call(
        &app,
        "POST",
        "/documents/text",
        Some(json!({"text": "Новый документ про долг."})),
    )
    .await;
    let finished = wait_track(&app, accepted["track_id"].as_str().unwrap()).await;
    assert_eq!(finished["documents"][0]["status"], "failed");
    assert!(
        finished["documents"][0]["error_msg"]
            .as_str()
            .unwrap()
            .contains("local or migrated"),
        "{finished}"
    );
    let _ = fs::remove_dir_all(&root);
    server.abort();
}

#[tokio::test]
async fn webui_query_embedding_failure_falls_back_to_bm25() {
    let (endpoint, server) = spawn_embeddings().await;
    let (app, root) = app_with_embedder("embed-down", endpoint);
    let (_, accepted) = json_call(
        &app,
        "POST",
        "/documents/text",
        Some(json!({"text": "Должник обязан вернуть долг по договору поставки."})),
    )
    .await;
    wait_track(&app, accepted["track_id"].as_str().unwrap()).await;

    let registry = WorkspaceRegistry::new(&root).unwrap();
    let embedder = EmbeddingClient::new(EmbeddingConfig {
        endpoint: "http://127.0.0.1:1/v1".into(),
        model: "mock-embed".into(),
        kind: EmbedKind::OpenAi,
        timeout: Duration::from_secs(2),
        batch_size: 8,
        api_key: None,
        dimensions: Some(4),
    })
    .unwrap();
    let state = AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
        .with_default_workspace("demo")
        .with_embedder(embedder);
    let reopened = router(state);
    let (status, answer) = json_call(
        &reopened,
        "POST",
        "/query",
        Some(json!({"query": "должник", "mode": "mix"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert!(answer["response"]
        .as_str()
        .unwrap()
        .contains("вернуть долг"));
    let _ = fs::remove_dir_all(&root);
    server.abort();
}

#[tokio::test]
async fn webui_force_reset_marks_interrupted_documents_failed() {
    let (app, root) = app("reset");
    {
        let mut workspace = WorkspaceRegistry::new(&root).unwrap().open("demo").unwrap();
        workspace.upsert_doc_status(DocStatusRecord {
            id: "doc-stuck".into(),
            track_id: "track-stuck".into(),
            status: DocStatus::Processing,
            file_path: "stuck.txt".into(),
            ..DocStatusRecord::default()
        });
        workspace.persist_statuses().unwrap();
    }

    let (status, _) = json_call(
        &app,
        "POST",
        "/documents/recovery/force_reset",
        Some(json!({"confirm": false})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let (status, body) = json_call(
        &app,
        "POST",
        "/documents/recovery/force_reset",
        Some(json!({"confirm": true})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], "reset");
    assert_eq!(body["reset"], 1);

    let (_, track) = json_call(&app, "GET", "/documents/track_status/track-stuck", None).await;
    assert_eq!(track["documents"][0]["status"], "failed");
    assert!(track["documents"][0]["error_msg"]
        .as_str()
        .unwrap()
        .contains("operator"));
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_scan_queues_new_files_once() {
    let (app, root) = app("scan");
    fs::create_dir_all(root.join("docs")).unwrap();
    fs::write(
        root.join("docs").join("note.txt"),
        "Соглашение сторон расторгнуто по взаимному согласию.",
    )
    .unwrap();
    fs::write(root.join("demo").join("ignored.txt"), "workspace file").unwrap();

    let (status, body) = json_call(&app, "POST", "/documents/scan", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let track_id = body["track_id"].as_str().unwrap().to_string();
    assert!(!track_id.is_empty(), "{body}");
    let finished = wait_track(&app, &track_id).await;
    assert_eq!(finished["total_count"], 1);

    let (_, docs) = json_call(
        &app,
        "POST",
        "/documents/paginated",
        Some(json!({"page": 1, "page_size": 10})),
    )
    .await;
    assert_eq!(docs["pagination"]["total_count"], 1);
    assert_eq!(docs["documents"][0]["file_path"], "docs/note.txt");

    let (_, again) = json_call(&app, "POST", "/documents/scan", None).await;
    assert_eq!(again["track_id"], "");

    // A binary Office file goes through the parsing stage during scan too.
    let body = r#"<w:p><w:r><w:t>Дополнительное соглашение.</w:t></w:r></w:p>"#;
    fs::write(root.join("docs").join("extra.docx"), docx(body)).unwrap();
    let (status, scanned) = json_call(&app, "POST", "/documents/scan", None).await;
    assert_eq!(status, StatusCode::OK, "{scanned}");
    let track_id = scanned["track_id"].as_str().unwrap().to_string();
    assert!(!track_id.is_empty(), "{scanned}");
    let finished = wait_track(&app, &track_id).await;
    assert_eq!(finished["documents"][0]["status"], "processed");
    assert_eq!(
        finished["documents"][0]["metadata"]["parser"],
        "native-docx"
    );
    let (_, again) = json_call(&app, "POST", "/documents/scan", None).await;
    assert_eq!(again["track_id"], "", "the parsed DOCX was scanned twice");
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_detects_and_repairs_source_conflicts() {
    let (app, root) = app("conflicts");
    for text in [
        "Первая редакция: долг признан должником.",
        "Вторая редакция: долг оспорен должником.",
    ] {
        let (_, body) = json_call(
            &app,
            "POST",
            "/documents/text",
            Some(json!({"text": text, "file_source": "same.txt"})),
        )
        .await;
        wait_track(&app, body["track_id"].as_str().unwrap()).await;
    }

    let (status, conflicts) = json_call(&app, "GET", "/documents/source_conflicts", None).await;
    assert_eq!(status, StatusCode::OK, "{conflicts}");
    let entries = conflicts["conflicts"].as_array().unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0]["candidate_count"], 2);
    let ids = entries[0]["sample_doc_ids"].as_array().unwrap();
    let primary = ids[0].as_str().unwrap().to_string();

    let (status, dry) = json_call(
        &app,
        "POST",
        "/documents/source_conflicts/repair",
        Some(json!({
            "canonical_source_key": "same.txt",
            "primary_doc_id": primary
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{dry}");
    assert_eq!(dry["status"], "dry_run");
    assert_eq!(dry["candidate_count"], 2);
    let fingerprint = dry["fingerprint"].clone();

    let (status, repaired) = json_call(
        &app,
        "POST",
        "/documents/source_conflicts/repair",
        Some(json!({
            "canonical_source_key": "same.txt",
            "primary_doc_id": primary,
            "dry_run": false,
            "expected_candidate_count": 2,
            "expected_candidate_fingerprint": fingerprint
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{repaired}");
    assert_eq!(repaired["status"], "repaired");
    assert_eq!(repaired["demoted"], 1);

    let (_, conflicts) = json_call(&app, "GET", "/documents/source_conflicts", None).await;
    assert!(conflicts["conflicts"].as_array().unwrap().is_empty());
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_uploads_a_docx_with_merged_table_cells() {
    let (app, root) = app("docx");
    let body = r#"
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Договор поставки</w:t></w:r></w:p>
<w:p><w:r><w:t>Поставщик передаёт товар покупателю.</w:t></w:r></w:p>
<w:tbl>
  <w:tr>
    <w:tc><w:tcPr><w:gridSpan w:val="2"/></w:tcPr><w:p><w:r><w:t>Итого</w:t></w:r></w:p></w:tc>
    <w:tc><w:p><w:r><w:t>Сумма</w:t></w:r></w:p></w:tc>
  </w:tr>
  <w:tr>
    <w:tc><w:tcPr><w:vMerge w:val="restart"/></w:tcPr><w:p><w:r><w:t>Товар</w:t></w:r></w:p></w:tc>
    <w:tc><w:p><w:r><w:t>Цена</w:t></w:r></w:p></w:tc>
  </w:tr>
  <w:tr>
    <w:tc><w:tcPr><w:vMerge/></w:tcPr><w:p/></w:tc>
    <w:tc><w:p><w:r><w:t>100</w:t></w:r></w:p></w:tc>
  </w:tr>
</w:tbl>
"#;
    let (content_type, bytes) = multipart_body_bytes("dogovor.docx", &docx(body));
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/documents/upload")
                .header("content-type", content_type)
                .body(Body::from(bytes))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let accepted: Value = serde_json::from_slice(&bytes).unwrap();
    let finished = wait_track(&app, accepted["track_id"].as_str().unwrap()).await;
    assert_eq!(finished["documents"][0]["status"], "processed");
    assert_eq!(
        finished["documents"][0]["metadata"]["parser"],
        "native-docx"
    );

    let workspace = WorkspaceRegistry::new(&root).unwrap().open("demo").unwrap();
    let text: String = workspace
        .chunks()
        .iter()
        .map(|chunk| chunk.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("# Договор поставки"), "{text}");
    assert!(text.contains("| Итого |  | Сумма |"), "{text}");
    assert!(text.contains("| Товар | Цена |"), "{text}");
    assert!(text.contains("| Товар | 100 |"), "{text}");
    let _ = fs::remove_dir_all(&root);
}

/// Fetch a binary endpoint; returns status, content type and raw bytes.
async fn bytes_call(app: &Router, uri: &str) -> (StatusCode, String, Vec<u8>) {
    let response = app
        .clone()
        .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let content_type = response
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_string();
    let bytes = axum::body::to_bytes(response.into_body(), 8 * 1024 * 1024)
        .await
        .unwrap()
        .to_vec();
    (status, content_type, bytes)
}

#[tokio::test]
async fn webui_describes_image_assets_and_serves_them() {
    let (base, requests, server) = spawn_vlm(false).await;
    let (app, root) = app_with_vlm("assets", base);
    let media = b"\x89PNG\r\n\x1a\nfake-png-bytes";

    let (content_type, body) = multipart_body_bytes("dogovor.docx", &docx_with_image(media));
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/documents/upload")
                .header("content-type", content_type)
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let accepted: Value = serde_json::from_slice(&bytes).unwrap();
    let finished = wait_track(&app, accepted["track_id"].as_str().unwrap()).await;
    assert_eq!(
        finished["documents"][0]["status"], "processed",
        "{finished}"
    );
    assert_eq!(finished["documents"][0]["metadata"]["assets"], 1);
    assert_eq!(finished["documents"][0]["metadata"]["vlm_errors"], 0);
    assert_eq!(
        finished["documents"][0]["metadata"]["vlm"],
        "openai:mock-vl"
    );

    // The provider received the image as a data URI, not a local path.
    {
        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 1, "one image, one call");
        let content = requests[0]["messages"][1]["content"]
            .as_array()
            .expect("content parts");
        let image = content
            .iter()
            .find(|part| part["type"] == "image_url")
            .expect("image part");
        assert!(image["image_url"]["url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,"));
    }

    let (status, listing) = json_call(&app, "GET", "/workspaces/demo/assets", None).await;
    assert_eq!(status, StatusCode::OK, "{listing}");
    let assets = listing["assets"].as_array().unwrap();
    assert_eq!(assets.len(), 1);
    assert_eq!(assets[0]["mime"], "image/png");
    assert!(assets[0]["description"].as_str().unwrap().contains("герб"));
    let id = assets[0]["id"].as_str().unwrap().to_string();

    let (status, content_type, served) =
        bytes_call(&app, &format!("/workspaces/demo/assets/{id}")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, "image/png");
    assert_eq!(served, media);

    // A date filter keeps an asset whose document has no end date, rejects a
    // malformed date, and never drops the workspace-wide listing.
    let (status, dated) = json_call(
        &app,
        "GET",
        "/workspaces/demo/assets?as_of=2026-11-30",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{dated}");
    assert_eq!(dated["assets"].as_array().unwrap().len(), 1);
    let (status, _) = json_call(
        &app,
        "GET",
        "/workspaces/demo/assets?as_of=not-a-date",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _, dated_bytes) = bytes_call(
        &app,
        &format!("/workspaces/demo/assets/{id}?as_of=2026-11-30"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(dated_bytes, media);

    // The description is ordinary chunk text, so retrieval finds it.
    let (status, answer) = json_call(
        &app,
        "POST",
        "/query",
        Some(json!({"query": "печать герб", "mode": "mix"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert!(
        answer["response"].as_str().unwrap().contains("герб"),
        "{answer}"
    );

    drop(app);
    server.abort();
    let _ = fs::remove_dir_all(root);
}

#[tokio::test]
async fn webui_extracts_inline_markdown_images() {
    let (app, root) = app("markdown-assets");
    // "tiny" in base64, then an SVG that must be refused, not extracted.
    let text = "# Договор\n\n![Печать](data:image/png;base64,dGlueQ==)\n\n\
                ![Схема](data:image/svg+xml;base64,PHN2Zy8+)\n\nТекст договора.";
    let (content_type, body) = multipart_body_bytes("dogovor.md", text.as_bytes());
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/documents/upload")
                .header("content-type", content_type)
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let accepted: Value = serde_json::from_slice(&bytes).unwrap();
    let finished = wait_track(&app, accepted["track_id"].as_str().unwrap()).await;
    assert_eq!(
        finished["documents"][0]["status"], "processed",
        "{finished}"
    );
    assert_eq!(finished["documents"][0]["metadata"]["assets"], 1);
    assert_eq!(finished["documents"][0]["metadata"]["assets_skipped"], 1);
    assert_eq!(
        finished["documents"][0]["metadata"]["asset_skips"][0]["mime"],
        "image/svg+xml"
    );
    assert_eq!(
        finished["documents"][0]["metadata"]["asset_skips"][0]["count"],
        1
    );

    let (_, listing) = json_call(&app, "GET", "/workspaces/demo/assets", None).await;
    let assets = listing["assets"].as_array().unwrap();
    assert_eq!(assets.len(), 1);
    assert_eq!(assets[0]["mime"], "image/png");
    assert_eq!(assets[0]["alt"], "Печать");
    assert_eq!(assets[0]["description"], "");
    let id = assets[0]["id"].as_str().unwrap();
    let (status, content_type, served) =
        bytes_call(&app, &format!("/workspaces/demo/assets/{id}")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, "image/png");
    assert_eq!(served, b"tiny");

    drop(app);
    let _ = fs::remove_dir_all(root);
}

#[tokio::test]
async fn webui_keeps_the_document_when_the_vlm_fails() {
    let (base, requests, server) = spawn_vlm(true).await;
    let (app, root) = app_with_vlm("vlm-fail", base);
    let media = b"\x89PNG\r\n\x1a\nbroken-vlm";

    let (content_type, body) = multipart_body_bytes("dogovor.docx", &docx_with_image(media));
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/documents/upload")
                .header("content-type", content_type)
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let accepted: Value = serde_json::from_slice(&bytes).unwrap();
    let finished = wait_track(&app, accepted["track_id"].as_str().unwrap()).await;
    assert_eq!(
        finished["documents"][0]["status"], "processed",
        "{finished}"
    );
    assert_eq!(finished["documents"][0]["metadata"]["assets"], 1);
    assert_eq!(finished["documents"][0]["metadata"]["vlm_errors"], 1);
    assert_eq!(requests.lock().unwrap().len(), 1);

    let (_, listing) = json_call(&app, "GET", "/workspaces/demo/assets", None).await;
    let assets = listing["assets"].as_array().unwrap();
    assert_eq!(assets.len(), 1);
    assert_eq!(assets[0]["description"], "");
    assert_eq!(assets[0]["alt"], "Печать организации");

    drop(app);
    server.abort();
    let _ = fs::remove_dir_all(root);
}

#[tokio::test]
async fn webui_reprocesses_a_failed_docx() {
    let (app, root) = app("reprocess");
    fs::create_dir_all(root.join("docs")).unwrap();
    let body = r#"<w:p><w:r><w:t>Исправленное соглашение сторон.</w:t></w:r></w:p>"#;
    fs::write(root.join("docs").join("retry.docx"), docx(body)).unwrap();
    {
        let mut workspace = WorkspaceRegistry::new(&root).unwrap().open("demo").unwrap();
        workspace.upsert_doc_status(DocStatusRecord {
            id: "doc-broken".into(),
            track_id: "track-broken".into(),
            status: DocStatus::Failed,
            file_path: "docs/retry.docx".into(),
            error_msg: Some("old failure".into()),
            ..DocStatusRecord::default()
        });
        workspace.persist_statuses().unwrap();
    }

    let (status, retry) = json_call(&app, "POST", "/documents/reprocess_failed", None).await;
    assert_eq!(status, StatusCode::OK, "{retry}");
    let track_id = retry["track_id"].as_str().unwrap().to_string();
    assert!(!track_id.is_empty(), "{retry}");
    let finished = wait_track(&app, &track_id).await;
    assert_eq!(finished["documents"][0]["status"], "processed");
    assert_eq!(
        finished["documents"][0]["metadata"]["parser"],
        "native-docx"
    );
    let workspace = WorkspaceRegistry::new(&root).unwrap().open("demo").unwrap();
    assert!(workspace
        .chunks()
        .iter()
        .any(|chunk| chunk.content.contains("Исправленное соглашение")));
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_reprocess_reads_only_files_of_the_input_directory() {
    let (app, root) = app("reprocess-scope");
    let outside = temp_root("reprocess-outside");
    fs::write(outside.join("secret.txt"), "Секретное содержимое сервера.").unwrap();
    fs::write(
        root.join("users.json"),
        r#"{"admin":"Секретное хранилище"}"#,
    )
    .unwrap();
    fs::write(root.join("demo").join("notes.txt"), "Секретные заметки.").unwrap();
    fs::create_dir_all(root.join(".hidden")).unwrap();
    fs::write(
        root.join(".hidden").join("x.txt"),
        "Секретный скрытый файл.",
    )
    .unwrap();
    fs::write(root.join("good.txt"), "Обычный файл входного каталога.").unwrap();
    let escape = format!(
        "../{}/secret.txt",
        outside.file_name().unwrap().to_string_lossy()
    );
    let sources = [
        outside.join("secret.txt").to_string_lossy().into_owned(),
        escape,
        "users.json".to_string(),
        "demo/notes.txt".to_string(),
        ".hidden/x.txt".to_string(),
        "good.txt".to_string(),
    ];
    {
        let mut workspace = WorkspaceRegistry::new(&root).unwrap().open("demo").unwrap();
        for (index, source) in sources.iter().enumerate() {
            workspace.upsert_doc_status(DocStatusRecord {
                id: format!("doc-{index}"),
                track_id: "track-old".into(),
                status: DocStatus::Failed,
                file_path: source.clone(),
                ..DocStatusRecord::default()
            });
        }
        workspace.persist_statuses().unwrap();
    }

    let (status, retry) = json_call(&app, "POST", "/documents/reprocess_failed", None).await;
    assert_eq!(status, StatusCode::OK, "{retry}");
    assert!(
        retry["message"].as_str().unwrap().contains("skipped 5"),
        "{retry}"
    );
    let track_id = retry["track_id"].as_str().unwrap().to_string();
    assert!(!track_id.is_empty(), "{retry}");
    let finished = wait_track(&app, &track_id).await;
    assert_eq!(finished["documents"].as_array().unwrap().len(), 1);
    assert_eq!(finished["documents"][0]["status"], "processed");
    let workspace = WorkspaceRegistry::new(&root).unwrap().open("demo").unwrap();
    assert!(workspace
        .chunks()
        .iter()
        .any(|chunk| chunk.content.contains("Обычный файл")));
    assert!(workspace
        .chunks()
        .iter()
        .all(|chunk| !chunk.content.contains("Секретн")));
    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&outside);
}

#[tokio::test]
async fn webui_scan_skips_the_server_files() {
    let (app, root) = app("scan-server-files");
    fs::write(root.join("users.json"), r#"{"admin":"хэш пароля"}"#).unwrap();
    fs::write(root.join("settings.json"), r#"{"query":"настройки"}"#).unwrap();
    fs::write(root.join("note.txt"), "Обычная заметка входного каталога.").unwrap();
    let (status, scan) = json_call(&app, "POST", "/documents/scan", None).await;
    assert_eq!(status, StatusCode::OK, "{scan}");
    let finished = wait_track(&app, scan["track_id"].as_str().unwrap()).await;
    let documents = finished["documents"].as_array().unwrap();
    assert_eq!(documents.len(), 1, "{finished}");
    assert_eq!(documents[0]["file_path"], "note.txt");
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_parses_pdf_through_a_sidecar() {
    let (base_url, server) = spawn_parser().await;
    let root = temp_root("pdf");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let state = AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
        .with_default_workspace("demo")
        .with_parser(ParserConfig {
            url: Some(base_url),
            kind: ParserKind::Docling,
            ..ParserConfig::default()
        });
    let app = router(state);

    let (status, types) = json_call(&app, "GET", "/documents/supported_file_types", None).await;
    assert_eq!(status, StatusCode::OK);
    assert!(types["supported_extensions"]
        .as_array()
        .unwrap()
        .iter()
        .any(|value| value == ".pdf"));
    assert_eq!(types["engines"]["docling"], json!([".pdf"]));

    let (content_type, bytes) = multipart_body_bytes("reshenie.pdf", b"%PDF-1.7 fake");
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/documents/upload")
                .header("content-type", content_type)
                .body(Body::from(bytes))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let accepted: Value = serde_json::from_slice(&bytes).unwrap();
    let finished = wait_track(&app, accepted["track_id"].as_str().unwrap()).await;
    assert_eq!(finished["documents"][0]["status"], "processed");
    assert_eq!(finished["documents"][0]["metadata"]["parser"], "docling");

    let workspace = WorkspaceRegistry::new(&root).unwrap().open("demo").unwrap();
    let text: String = workspace
        .chunks()
        .iter()
        .map(|chunk| chunk.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("Решение суда"), "{text}");
    assert!(text.contains("возместить убытки"), "{text}");
    let _ = fs::remove_dir_all(&root);
    server.abort();
}

#[tokio::test]
async fn webui_graph_edits_update_stored_records() {
    let (app, root) = app("edits");
    let (status, body) = json_call(
        &app,
        "POST",
        "/workspaces/demo/records",
        Some(json!({
            "entities": [
                {"name": "Должник", "entity_type": "PERSON", "description": "должен"},
                {"name": "Кредитор", "entity_type": "PERSON", "description": "требует"}
            ],
            "relations": [
                {"src": "Должник", "tgt": "Кредитор", "description": "долг", "weight": 2.0, "source_ids": ["chunk-a"]}
            ]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (status, body) = json_call(
        &app,
        "POST",
        "/graph/entity/edit",
        Some(json!({
            "entity_name": "Должник",
            "updated_data": {"description": "не исполнил обязательство"}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], "success");

    let (status, body) = json_call(
        &app,
        "POST",
        "/graph/entity/edit",
        Some(json!({
            "entity_name": "Должник",
            "updated_data": {"entity_name": "Заёмщик"},
            "allow_rename": true
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["data"]["entity_name"], "Заёмщик");
    assert_eq!(body["operation_summary"]["renamed"], true);

    let (_, labels) = json_call(&app, "GET", "/graph/label/list", None).await;
    assert_eq!(labels, json!(["Заёмщик", "Кредитор"]));
    let (_, graph) = json_call(&app, "GET", "/graphs?label=*", None).await;
    assert_eq!(graph["edges"][0]["source"], "Заёмщик");
    assert_eq!(graph["edges"][0]["target"], "Кредитор");

    let (status, body) = json_call(
        &app,
        "POST",
        "/graph/relation/edit",
        Some(json!({
            "source_id": "Заёмщик",
            "target_id": "Кредитор",
            "updated_data": {"description": "обязательство", "weight": 3.0}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (_, graph) = json_call(&app, "GET", "/graphs?label=*", None).await;
    assert_eq!(graph["edges"][0]["properties"]["weight"], 3.0);
    assert_eq!(
        graph["edges"][0]["properties"]["description"],
        "обязательство"
    );

    let (status, _) = json_call(
        &app,
        "POST",
        "/graph/relation/edit",
        Some(json!({
            "source_id": "Заёмщик",
            "target_id": "Кредитор",
            "updated_data": {"weight": 0.1}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_graph_create_delete_and_merge() {
    let (app, root) = app("graph_crud");

    let (status, body) = json_call(
        &app,
        "POST",
        "/graph/entity/create",
        Some(json!({
            "entity_name": "Должник",
            "entity_data": {
                "description": "не исполнил обязательство",
                "entity_type": "PERSON",
                "source_id": "chunk-a<SEP>chunk-b"
            }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], "success");
    assert_eq!(body["data"]["entity_name"], "Должник");
    assert_eq!(body["data"]["source_id"], "chunk-a<SEP>chunk-b");

    let (status, body) = json_call(
        &app,
        "POST",
        "/graph/entity/create",
        Some(json!({"entity_name": "Должник", "entity_data": {}})),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");

    let (status, body) = json_call(
        &app,
        "POST",
        "/graph/entity/create",
        Some(json!({
            "entity_name": "Кредитор",
            "entity_data": {"description": "требует исполнения", "entity_type": "PERSON"}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (status, body) = json_call(
        &app,
        "POST",
        "/graph/relation/create",
        Some(json!({
            "source_entity": "Кредитор",
            "target_entity": "Должник",
            "relation_data": {
                "description": "требование к должнику",
                "keywords": "долг",
                "source_id": "chunk-a",
                "weight": 1.0
            }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["data"]["src_id"], "Должник");
    assert_eq!(body["data"]["tgt_id"], "Кредитор");

    let (status, body) = json_call(
        &app,
        "POST",
        "/graph/relation/create",
        Some(json!({
            "source_entity": "Должник",
            "target_entity": "Кредитор",
            "relation_data": {}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");

    let (status, body) = json_call(
        &app,
        "POST",
        "/graph/relation/create",
        Some(json!({
            "source_entity": "Должник",
            "target_entity": "Гарант",
            "relation_data": {}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");

    let (status, body) = json_call(
        &app,
        "POST",
        "/graph/entities/merge",
        Some(json!({
            "entities_to_change": ["Кредитор"],
            "entity_to_change_into": "Заимодавец"
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["data"]["merged_entity"], "Заимодавец");
    assert_eq!(body["data"]["relationships_transferred"], 1);

    let (_, labels) = json_call(&app, "GET", "/graph/label/list", None).await;
    assert_eq!(labels, json!(["Должник", "Заимодавец"]));
    let (_, graph) = json_call(&app, "GET", "/graphs?label=*", None).await;
    assert_eq!(
        graph["edges"][0]["properties"]["description"],
        "требование к должнику"
    );

    let (status, body) = json_call(
        &app,
        "DELETE",
        "/graph/relation/delete",
        Some(json!({"source_entity": "Заимодавец", "target_entity": "Должник"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], "success");
    assert_eq!(body["relations_removed"], 1);
    let (_, graph) = json_call(&app, "GET", "/graphs?label=*", None).await;
    assert_eq!(graph["edges"].as_array().unwrap().len(), 0);

    let (status, body) = json_call(
        &app,
        "DELETE",
        "/graph/entity/delete",
        Some(json!({"entity_name": "Должник"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["entities_removed"], 1);
    let (_, labels) = json_call(&app, "GET", "/graph/label/list", None).await;
    assert_eq!(labels, json!(["Заимодавец"]));

    let (status, _) = json_call(
        &app,
        "DELETE",
        "/graph/entity/delete",
        Some(json!({"entity_name": "Должник"})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_query_data_returns_structured_retrieval() {
    let (app, root) = app("query_data");
    let text = "Должник ООО «Ромашка» не исполнил обязательство по договору. \
                Суд применил ст. 395 ГК РФ и взыскал долг.";
    let (content_type, body) = multipart_body("claim.txt", text);
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/documents/upload")
                .header("content-type", content_type)
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    let track_id = body["track_id"].as_str().unwrap().to_string();
    wait_track(&app, &track_id).await;

    let (status, data) = json_call(
        &app,
        "POST",
        "/query/data",
        Some(json!({
            "query": "должник",
            "mode": "mix",
            "ll_keywords": ["должник"]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{data}");
    assert_eq!(data["status"], "success");
    assert_eq!(data["metadata"]["query_mode"], "mix");
    assert_eq!(
        data["metadata"]["keywords"]["low_level"],
        json!(["должник"])
    );
    let chunks = data["data"]["chunks"].as_array().unwrap();
    assert!(!chunks.is_empty(), "{data}");
    assert_eq!(chunks[0]["file_path"], "claim.txt");
    assert!(!chunks[0]["chunk_id"].as_str().unwrap().is_empty());
    assert_eq!(chunks[0]["reference_id"], "1");
    assert!(!data["data"]["references"].as_array().unwrap().is_empty());
    assert!(
        data["metadata"]["processing_info"]["final_chunks_count"]
            .as_u64()
            .unwrap()
            >= 1
    );

    let (status, bypass) = json_call(
        &app,
        "POST",
        "/query/data",
        Some(json!({"query": "что-то", "mode": "bypass"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{bypass}");
    assert_eq!(bypass["status"], "success");
    assert_eq!(bypass["data"]["chunks"], json!([]));

    let (status, body) =
        json_call(&app, "POST", "/query/data", Some(json!({"query": "   "}))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_scan_status_reports_progress() {
    let (app, root) = app("scan_status");
    fs::write(
        root.join("scanned.txt"),
        "Кредитор вправе требовать исполнения обязательства.",
    )
    .unwrap();
    let (status, body) = json_call(&app, "POST", "/documents/scan", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], "scanning_started");
    let track_id = body["track_id"].as_str().unwrap().to_string();
    assert!(!track_id.is_empty(), "{body}");

    let mut body = Value::Null;
    for _ in 0..500 {
        let (status, current) = json_call(
            &app,
            "GET",
            &format!("/documents/scan/status/{track_id}"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{current}");
        if current["status"] == "completed" {
            body = current;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(body["status"], "completed", "{body}");
    assert_eq!(body["counts"]["total"], 1);
    assert_eq!(body["counts"]["processed"], 1);
    assert_eq!(body["samples"]["processed"]["items"][0], "scanned.txt");
    assert!(body["created_at"].as_f64().unwrap() > 0.0);

    let (status, _) = json_call(&app, "GET", "/documents/scan/status/track-missing", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_workspace_header_selects_a_workspace() {
    let (app, root) = app("workspace_header");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("other").unwrap();

    let (status, body) = json_call(&app, "GET", "/health", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["configuration"]["workspace"], "demo");

    let request = Request::builder()
        .method("POST")
        .uri("/documents/text")
        .header("content-type", "application/json")
        .header("RUSTRAG-WORKSPACE", "other")
        .body(Body::from(
            json!({"text": "Гарант отвечает перед кредитором.", "file_source": "other.txt"})
                .to_string(),
        ))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    let track_id = body["track_id"].as_str().unwrap().to_string();
    for _ in 0..500 {
        let (_, docs) = json_call(
            &app,
            "GET",
            &format!("/documents/track_status/{track_id}"),
            None,
        )
        .await;
        let documents = docs["documents"].as_array().cloned().unwrap_or_default();
        if !documents.is_empty()
            && documents
                .iter()
                .all(|document| matches!(document["status"].as_str(), Some("processed" | "failed")))
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let (status, health) = json_call_with_header(
        &app,
        "GET",
        "/health",
        None,
        Some(("RUSTRAG-WORKSPACE", "other")),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{health}");
    assert_eq!(health["configuration"]["workspace"], "other");

    let (_, other_docs) = json_call_with_header(
        &app,
        "POST",
        "/documents/paginated",
        Some(json!({"page": 1, "page_size": 10})),
        Some(("RUSTRAG-WORKSPACE", "other")),
    )
    .await;
    assert_eq!(other_docs["pagination"]["total_count"], 1);
    let (_, demo_docs) = json_call(
        &app,
        "POST",
        "/documents/paginated",
        Some(json!({"page": 1, "page_size": 10})),
    )
    .await;
    assert_eq!(demo_docs["pagination"]["total_count"], 0);

    let (status, _) = json_call_with_header(
        &app,
        "GET",
        "/health",
        None,
        Some(("RUSTRAG-WORKSPACE", "missing")),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let _ = fs::remove_dir_all(&root);
}

async fn json_call_with_header(
    app: &Router,
    method: &str,
    uri: &str,
    body: Option<Value>,
    header: Option<(&str, &str)>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some((name, value)) = header {
        builder = builder.header(name, value);
    }
    let body = match body {
        Some(value) => {
            builder = builder.header("content-type", "application/json");
            Body::from(value.to_string())
        }
        None => Body::empty(),
    };
    let response = app
        .clone()
        .oneshot(builder.body(body).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let vary = response
        .headers()
        .get("vary")
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_string();
    assert!(vary.contains("RUSTRAG-WORKSPACE"), "{vary}");
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[tokio::test]
async fn webui_ollama_compatible_api() {
    let (app, root) = app("ollama");
    let (status, version) = json_call(&app, "GET", "/api/version", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(version["version"], "0.9.3");

    let (status, tags) = json_call(&app, "GET", "/api/tags", None).await;
    assert_eq!(status, StatusCode::OK, "{tags}");
    assert_eq!(tags["models"][0]["model"], "rustrag");

    let text = "Должник не исполнил обязательство по договору.";
    let (content_type, body) = multipart_body("ollama.txt", text);
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/documents/upload")
                .header("content-type", content_type)
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    let track_id = body["track_id"].as_str().unwrap().to_string();
    wait_track(&app, &track_id).await;

    let request = Request::builder()
        .method("POST")
        .uri("/api/chat")
        .header("content-type", "application/octet-stream")
        .body(Body::from(
            json!({
                "model": "rustrag",
                "messages": [{"role": "user", "content": "/naive должник"}]
            })
            .to_string(),
        ))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["done"], true);
    assert_eq!(body["message"]["role"], "assistant");
    assert!(
        body["message"]["content"]
            .as_str()
            .unwrap()
            .contains("обязательство"),
        "{body}"
    );

    let (status, body) = json_call(&app, "POST", "/api/chat", Some(json!({"messages": []}))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");

    let (status, body) = json_call(
        &app,
        "POST",
        "/api/chat",
        Some(json!({"messages": [{"role": "assistant", "content": "hello"}]})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");

    let request = Request::builder()
        .method("POST")
        .uri("/api/chat")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "rustrag",
                "stream": true,
                "messages": [{"role": "user", "content": "должник"}]
            })
            .to_string(),
        ))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default(),
        "application/x-ndjson; charset=utf-8"
    );
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let lines = String::from_utf8_lossy(&bytes);
    let done = lines
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|line| line["done"] == true)
        .expect("a final done line");
    assert_eq!(done["message"]["role"], "assistant");

    let (status, body) = json_call(
        &app,
        "POST",
        "/api/generate",
        Some(json!({"model": "rustrag", "prompt": "hello"})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_query_data_extracts_rule_based_keywords() {
    let (app, root) = app("query_data_keywords");
    let (status, body) = json_call(
        &app,
        "POST",
        "/documents/text",
        Some(json!({
            "text": "Должник ООО «Ромашка» не исполнил обязательство по договору займа."
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let track_id = body["track_id"].as_str().unwrap().to_string();
    wait_track(&app, &track_id).await;

    // No keyword fields: the server derives both lists from the local analyzer.
    let (status, data) = json_call(
        &app,
        "POST",
        "/query/data",
        Some(json!({"query": "должник не исполнил обязательство по договору"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{data}");
    assert_eq!(data["status"], "success", "{data}");
    assert!(
        !data["data"]["chunks"].as_array().unwrap().is_empty(),
        "{data}"
    );
    let high = data["metadata"]["keywords"]["high_level"]
        .as_array()
        .unwrap_or_else(|| panic!("{data}"));
    let low = data["metadata"]["keywords"]["low_level"]
        .as_array()
        .unwrap_or_else(|| panic!("{data}"));
    assert!(!high.is_empty(), "{data}");
    assert!(!low.is_empty(), "{data}");
    assert!(high.iter().all(Value::is_string), "{data}");
    assert!(low.iter().all(Value::is_string), "{data}");

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_query_data_echoes_supplied_keywords_verbatim() {
    let (app, root) = app("query_data_echo");
    let (status, body) = json_call(
        &app,
        "POST",
        "/documents/text",
        Some(json!({"text": "Должник не исполнил обязательство по договору."})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let track_id = body["track_id"].as_str().unwrap().to_string();
    wait_track(&app, &track_id).await;

    let (status, data) = json_call(
        &app,
        "POST",
        "/query/data",
        Some(json!({
            "query": "должник не исполнил обязательство по договору",
            "hl_keywords": ["Alpha", "alpha", "Beta"],
            "ll_keywords": ["должник"]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{data}");
    assert_eq!(data["status"], "success", "{data}");
    assert_eq!(
        data["metadata"]["keywords"]["high_level"],
        json!(["Alpha", "alpha", "Beta"])
    );
    assert_eq!(
        data["metadata"]["keywords"]["low_level"],
        json!(["должник"])
    );

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn webui_query_data_bypass_without_keywords_keeps_empty_arrays() {
    let (app, root) = app("query_data_bypass_keywords");
    let (status, data) = json_call(
        &app,
        "POST",
        "/query/data",
        Some(json!({"query": "что-то", "mode": "bypass"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{data}");
    assert_eq!(data["status"], "success");
    assert_eq!(data["metadata"]["keywords"]["high_level"], json!([]));
    assert_eq!(data["metadata"]["keywords"]["low_level"], json!([]));

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn admin_settings_are_the_defaults_of_the_compat_query() {
    let root = temp_root("settings_defaults");
    fs::create_dir_all(root.join(".rustrag")).unwrap();
    fs::write(
        root.join(".rustrag").join("settings.json"),
        json!({"query": {"mode": "naive", "top_k": 5, "chunk_top_k": 1, "threshold": 0.0}})
            .to_string(),
    )
    .unwrap();
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let app = router(
        AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
            .with_default_workspace("demo")
            .with_admin(&root),
    );
    let (status, body) = json_call(
        &app,
        "POST",
        "/documents/texts",
        Some(json!({"texts": [
            "Должник не исполнил обязательство по договору.",
            "Должник обязан вернуть долг кредитору по договору.",
            "Договор подписан обеими сторонами."
        ]})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    wait_track(&app, body["track_id"].as_str().unwrap()).await;

    let question = "должник договор";
    let (status, data) = json_call(
        &app,
        "POST",
        "/query/data",
        Some(json!({"query": question})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{data}");
    assert_eq!(data["metadata"]["query_mode"], "naive", "{data}");
    assert_eq!(
        data["data"]["chunks"].as_array().unwrap().len(),
        1,
        "{data}"
    );

    let (_, data) = json_call(
        &app,
        "POST",
        "/query/data",
        Some(json!({"query": question, "mode": "local", "chunk_top_k": 3})),
    )
    .await;
    assert_eq!(data["metadata"]["query_mode"], "local", "{data}");
    // The request's own chunk_top_k wins over the setting of 1.
    assert!(
        data["data"]["chunks"].as_array().unwrap().len() > 1,
        "{data}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn chunks_replace_drops_the_earlier_import_of_a_document() {
    let (endpoint, server) = spawn_embeddings().await;
    let (app, root) = app_with_embedder("chunks-replace", endpoint);
    let import = |text: &'static str, replace: bool| {
        let app = app.clone();
        async move {
            let (status, body) = json_call(
                &app,
                "POST",
                "/workspaces/demo/chunks",
                Some(json!({
                    "source": "docs/norm.txt",
                    "chunks": [{"text": text}],
                    "replace": replace
                })),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            body
        }
    };
    let hits = |query: &'static str| {
        let app = app.clone();
        async move {
            let (_, body) = json_call(
                &app,
                "POST",
                "/workspaces/demo/query",
                Some(json!({"query": query, "all_dates": true})),
            )
            .await;
            body["bm25"].as_array().unwrap().len()
        }
    };

    import("должник обязан вернуть долг", false).await;
    // A second batch of the same source joins the document.
    let body = import("кредитор вправе требовать долг", false).await;
    assert_eq!(body["documents"], 1, "{body}");
    assert_eq!(body["total_chunks"], 2, "{body}");

    // A corrected text sent as a whole document replaces both.
    let body = import("должник освобождён от долга", true).await;
    assert_eq!(body["documents"], 1, "{body}");
    assert_eq!(body["total_chunks"], 1, "{body}");
    assert_eq!(hits("кредитор").await, 0);
    assert_eq!(hits("обязан").await, 0);
    assert_eq!(hits("освобождён").await, 1);

    let _ = fs::remove_dir_all(&root);
    server.abort();
}
