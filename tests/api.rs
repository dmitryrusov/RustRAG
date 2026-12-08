//! REST API tests: indexing, date-filtered query, records and context.

use std::fs;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use serde_json::{json, Value};
use sqlx::postgres::PgPoolOptions;
use tower::ServiceExt;

const API_TOKEN: &str = "test-token-0123456789";

use rustrag::api::{router, AppState};
use rustrag::store::WorkspaceRegistry;
use rustrag::{Analyzer, Lemmatizer};

fn temp_workspace(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path =
        std::env::temp_dir().join(format!("rustrag-api-{}-{name}-{nanos}", std::process::id()));
    fs::create_dir_all(&path).unwrap();
    path
}

fn app(name: &str) -> (Router, PathBuf) {
    let root = temp_workspace(name);
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let analyzer = Analyzer::new(Lemmatizer::new(None));
    (
        router(AppState::new(registry, analyzer).with_default_workspace("demo")),
        root,
    )
}

fn app_with_token(name: &str) -> (Router, PathBuf) {
    let root = temp_workspace(name);
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let analyzer = Analyzer::new(Lemmatizer::new(None));
    let state = AppState::new(registry, analyzer)
        .with_default_workspace("demo")
        .with_api_token(Some(API_TOKEN.to_string()))
        .unwrap();
    (router(state), root)
}

async fn call_with_headers(
    app: &Router,
    method: &str,
    uri: &str,
    headers: &[(&str, &str)],
    body: Option<(&str, String)>,
) -> (StatusCode, Value, axum::http::HeaderMap) {
    let mut builder = Request::builder().method(method).uri(uri);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let body = match body {
        Some((content_type, body)) => {
            builder = builder.header("content-type", content_type);
            Body::from(body)
        }
        None => Body::empty(),
    };
    let response = app
        .clone()
        .oneshot(builder.body(body).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, value, headers)
}

async fn call(app: &Router, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, Value) {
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
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, value)
}

/// Poll `/documents/track_status/{track}` until every document is terminal.
///
/// Ingestion through the compat endpoints is asynchronous, so a write is not
/// visible to a query until the background worker commits it.
async fn wait_track(app: &Router, track_id: &str) {
    for _ in 0..500 {
        let (status, body) = call(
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
            assert!(
                documents
                    .iter()
                    .all(|document| document["status"] == "processed"),
                "{body}"
            );
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    panic!("track {track_id} did not finish");
}

#[tokio::test]
async fn ann_queries_reuse_one_open_workspace() {
    let root = temp_workspace("ann-open");
    let registry = WorkspaceRegistry::new(&root).unwrap().with_vector_ann(8);
    registry.create("demo").unwrap();
    let probe = registry.clone();
    let analyzer = Analyzer::new(Lemmatizer::new(None));
    let app = router(AppState::new(registry, analyzer).with_default_workspace("demo"));

    let (status, body) = call(
        &app,
        "POST",
        "/workspaces/demo/index",
        Some(json!({
            "source": "docs/a.txt",
            "text": "Статья 395. Должник подлежит ответственности.",
            "metadata": {"work": "gk_rf_395", "code": "gk_rf", "edition": "2020-01-01"}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let opened = probe.opened();

    // Three dates, all dates and the compatible endpoint: the file workspace
    // is read from the cached handle, never reopened per query.
    for request in [
        json!({"query": "должник подлежит", "as_of": "2021-01-01"}),
        json!({"query": "должник подлежит", "as_of": "2022-01-01"}),
        json!({"query": "должник подлежит", "as_of": "2023-01-01"}),
        json!({"query": "должник подлежит", "all_dates": true}),
    ] {
        let (status, body) = call(&app, "POST", "/workspaces/demo/query", Some(request)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["bm25"].as_array().unwrap().len(), 1, "{body}");
    }
    let (status, body) = call(
        &app,
        "POST",
        "/query",
        Some(json!({"query": "должник", "mode": "mix"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(probe.opened(), opened);
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn a_query_only_server_refuses_writes_before_touching_state() {
    let root = temp_workspace("query-only");
    let registry = WorkspaceRegistry::new(&root)
        .unwrap()
        .with_vectors(rustrag::store::VectorStoreConfig::new("http://127.0.0.1:1"))
        .with_vector_ann(8);
    let probe = registry.clone();
    let analyzer = Analyzer::new(Lemmatizer::new(None));
    let app = router(AppState::new(registry, analyzer).with_default_workspace("demo"));

    for (method, uri, body) in [
        ("POST", "/documents/text", Some(json!({"text": "Должник."}))),
        ("POST", "/documents/scan", None),
        ("POST", "/documents/reprocess_failed", None),
        ("DELETE", "/documents", None),
        (
            "POST",
            "/graph/entity/create",
            Some(json!({"entity_name": "A", "entity_data": {}})),
        ),
        (
            "POST",
            "/workspaces/demo/index",
            Some(json!({"source": "a.txt", "text": "Должник."})),
        ),
        ("POST", "/workspaces/demo/save", None),
    ] {
        let (status, body) = call(&app, method, uri, body).await;
        assert_eq!(status, StatusCode::CONFLICT, "{method} {uri}: {body}");
        assert!(
            body["error"].as_str().unwrap().contains("query-only"),
            "{body}"
        );
    }
    assert_eq!(probe.opened(), 0, "a refused write must not open anything");
    let (status, _) = call(&app, "GET", "/health", None).await;
    assert_eq!(status, StatusCode::OK);
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn a_save_by_another_process_is_seen_by_the_next_query() {
    let root = temp_workspace("external-writer");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let analyzer = Analyzer::new(Lemmatizer::new(None));
    let app = router(
        AppState::new(registry, analyzer)
            .with_default_workspace("demo")
            .with_cache_ttl(std::time::Duration::ZERO),
    );
    let query =
        |text: &'static str| json!({"query": text, "as_of": "2021-01-01", "all_dates": false});

    let (status, body) = call(
        &app,
        "POST",
        "/workspaces/demo/index",
        Some(json!({
            "source": "docs/a.txt",
            "text": "Статья 395. Должник подлежит ответственности.",
            "metadata": {"work": "gk_rf_395", "code": "gk_rf", "edition": "2020-01-01"}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (_, body) = call(
        &app,
        "POST",
        "/workspaces/demo/query",
        Some(query("должник")),
    )
    .await;
    assert_eq!(body["bm25"].as_array().unwrap().len(), 1, "{body}");
    let (_, body) = call(
        &app,
        "POST",
        "/workspaces/demo/query",
        Some(query("арендатор")),
    )
    .await;
    assert!(body["bm25"].as_array().unwrap().is_empty(), "{body}");

    // `rustrag-reindex` is another process: it opens the directory itself.
    let mut other = WorkspaceRegistry::new(&root).unwrap().open("demo").unwrap();
    rustrag::store::index_document(
        &mut other,
        "Статья 614. Арендатор обязан своевременно вносить арендную плату.",
        "docs/b.txt",
        rustrag::DocumentMeta {
            work: Some("gk_rf_614".into()),
            code: Some("gk_rf".into()),
            edition: Some(rustrag::Date::parse("2020-01-01").unwrap()),
            ..rustrag::DocumentMeta::default()
        },
        &Analyzer::new(Lemmatizer::new(None)),
        &rustrag::store::IndexOptions::default(),
    )
    .unwrap();
    other.save().unwrap();

    let (_, body) = call(
        &app,
        "POST",
        "/workspaces/demo/query",
        Some(query("арендатор")),
    )
    .await;
    assert_eq!(body["bm25"].as_array().unwrap().len(), 1, "{body}");
    let (_, body) = call(
        &app,
        "POST",
        "/workspaces/demo/query",
        Some(query("должник")),
    )
    .await;
    assert_eq!(body["bm25"].as_array().unwrap().len(), 1, "{body}");
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_first_requests_open_the_workspace_once() {
    let root = temp_workspace("open-once");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let probe = registry.clone();
    let analyzer = Analyzer::new(Lemmatizer::new(None));
    let app = router(AppState::new(registry, analyzer));
    let mut tasks = Vec::new();
    for _ in 0..8 {
        let app = app.clone();
        tasks.push(tokio::spawn(async move {
            let request = json!({"query": "должник", "as_of": "2021-01-01"});
            call(&app, "POST", "/workspaces/demo/query", Some(request))
                .await
                .0
        }));
    }
    for task in tasks {
        assert_eq!(task.await.unwrap(), StatusCode::OK);
    }
    assert_eq!(probe.opened(), 1);
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn health_and_workspace_info() {
    let (app, root) = app("health");
    let (status, body) = call(&app, "GET", "/health", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["status"], "healthy");
    assert_eq!(body["core_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(body["configuration"]["workspace"], "demo");

    let (status, body) = call(&app, "GET", "/workspaces/demo", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["documents"], 0);
    assert_eq!(body["chunks"], 0);
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn index_then_query_filters_by_edition_date() {
    let (app, root) = app("dates");
    for (source, edition, text) in [
        (
            "docs/old.txt",
            "2020-01-01",
            "Статья 395. Должник подлежит ответственности.",
        ),
        (
            "docs/new.txt",
            "2024-01-01",
            "Статья 395. Должник не подлежит ответственности.",
        ),
    ] {
        let (status, body) = call(
            &app,
            "POST",
            "/workspaces/demo/index",
            Some(json!({
                "source": source,
                "text": text,
                "metadata": {
                    "work": "gk_rf_395",
                    "code": "gk_rf",
                    "edition": edition
                },
                "size": 80,
                "overlap": 10
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["chunks"], 1);
    }

    let (status, old) = call(
        &app,
        "POST",
        "/workspaces/demo/query",
        Some(json!({"query": "должник подлежит", "as_of": "2020-06-01"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{old}");
    assert_eq!(old["bm25"].as_array().unwrap().len(), 1);
    assert_eq!(old["bm25"][0]["valid_from"], "2020-01-01");
    assert_eq!(old["bm25"][0]["valid_to"], "2024-01-01");

    let (status, new) = call(
        &app,
        "POST",
        "/workspaces/demo/query",
        Some(json!({"query": "должник подлежит", "as_of": "2026-06-01"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{new}");
    assert_eq!(new["bm25"].as_array().unwrap().len(), 1);
    assert_eq!(new["bm25"][0]["valid_from"], "2024-01-01");

    let (status, history) = call(
        &app,
        "POST",
        "/workspaces/demo/query",
        Some(json!({"query": "должник подлежит", "all_dates": true})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{history}");
    assert_eq!(history["bm25"].as_array().unwrap().len(), 2);

    let chunk_id = new["bm25"][0]["chunk_id"].as_str().unwrap().to_string();
    let (status, chunk) = call(
        &app,
        "GET",
        &format!("/workspaces/demo/chunks/{chunk_id}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{chunk}");
    assert!(chunk["content"].as_str().unwrap().contains("не подлежит"));

    let (status, missing) = call(&app, "GET", "/workspaces/demo/chunks/chunk-missing", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert!(missing["error"].as_str().unwrap().contains("not found"));

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn records_feed_vector_retrieval_and_context() {
    let (app, root) = app("records");
    let (status, _) = call(
        &app,
        "POST",
        "/workspaces/demo/index",
        Some(json!({
            "source": "docs/contract.md",
            "text": "Договор аренды заключён. Арендатор платит вовремя.",
            "metadata": {"work": "contract", "code": "gk_rf"},
            "size": 80,
            "overlap": 10
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (status, queried) = call(
        &app,
        "POST",
        "/workspaces/demo/query",
        Some(json!({"query": "договор", "all_dates": true})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let chunk_id = queried["bm25"][0]["chunk_id"].as_str().unwrap().to_string();

    let (status, records) = call(
        &app,
        "POST",
        "/workspaces/demo/records",
        Some(json!({
            "entities": [{
                "name": "договор",
                "entity_type": "Concept",
                "description": "Соглашение сторон",
                "source_ids": [chunk_id],
                "file_path": "docs/contract.md",
                "window": {"valid_from": null, "valid_to": null}
            }],
            "relations": [{
                "src": "договор",
                "tgt": "аренда",
                "description": "Аренда по договору",
                "weight": 2.0,
                "source_ids": [chunk_id],
                "file_path": "docs/contract.md",
                "window": {"valid_from": null, "valid_to": null}
            }],
            "vectors": [
                {"kind": "entity", "id": "договор", "vector": [1.0, 0.0]},
                {"kind": "relation", "id": "договор→аренда", "vector": [1.0, 0.0]},
                {"kind": "chunk", "id": chunk_id, "vector": [1.0, 0.0]}
            ]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{records}");
    assert_eq!(records["entities"], 1);
    assert_eq!(records["relations"], 1);
    assert_eq!(records["vectors"], 3);

    let (status, result) = call(
        &app,
        "POST",
        "/workspaces/demo/query",
        Some(json!({
            "query": "договор аренды",
            "mode": "local",
            "low_keywords": "договор",
            "low_vector": [1.0, 0.0],
            "query_vector": [1.0, 0.0],
            "include_context": true,
            "max_total_tokens": 4000
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{result}");
    assert_eq!(result["retrieval"]["entities"][0]["name"], "договор");
    assert_eq!(result["retrieval"]["relations"][0]["weight"], 2.0);
    assert!(!result["retrieval"]["chunks"].as_array().unwrap().is_empty());
    assert!(result["context"]["text"]
        .as_str()
        .unwrap()
        .contains("Knowledge Graph Data (Entity)"));
    assert!(!result["context"]["references"]
        .as_array()
        .unwrap()
        .is_empty());

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn workspaces_are_listed_created_and_isolated() {
    let (app, root) = app("multi");
    let response = app
        .clone()
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let html = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(html.contains("RustRAG"));
    assert!(html.contains("__RUSTRAG_CONFIG__"));

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/simple")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let html = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(html.contains("/workspaces"));

    let (status, list) = call(&app, "GET", "/workspaces", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(list.as_array().unwrap().len(), 1);
    assert_eq!(list[0]["name"], "demo");

    let (status, _) = call(&app, "POST", "/workspaces/other", None).await;
    assert_eq!(status, StatusCode::OK);
    let (status, list) = call(&app, "GET", "/workspaces", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(list.as_array().unwrap().len(), 2);

    for (name, text) in [
        ("demo", "Договор аренды заключён."),
        ("other", "Налоговый вычет за обучение."),
    ] {
        let (status, _) = call(
            &app,
            "POST",
            &format!("/workspaces/{name}/index"),
            Some(json!({"source": "doc.txt", "text": text, "size": 80, "overlap": 10})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }

    let (_, demo_hit) = call(
        &app,
        "POST",
        "/workspaces/demo/query",
        Some(json!({"query": "налоговый", "all_dates": true})),
    )
    .await;
    assert!(demo_hit["bm25"].as_array().unwrap().is_empty());

    let (_, other_hit) = call(
        &app,
        "POST",
        "/workspaces/other/query",
        Some(json!({"query": "налоговый", "all_dates": true})),
    )
    .await;
    assert_eq!(other_hit["bm25"].as_array().unwrap().len(), 1);

    let (status, error) = call(&app, "GET", "/workspaces/bad!name", None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(error["error"].as_str().unwrap().contains("name"));

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn invalid_input_is_reported_as_json() {
    let (app, root) = app("errors");
    let (status, body) = call(
        &app,
        "POST",
        "/workspaces/demo/query",
        Some(json!({"query": "x", "as_of": "not-a-date"})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(!body["error"].as_str().unwrap().is_empty());

    let (status, body) = call(
        &app,
        "POST",
        "/workspaces/demo/query",
        Some(json!({
            "query": "x",
            "mode": "nonsense",
            "low_vector": [1.0, 0.0]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body["error"].as_str().unwrap().contains("mode"));

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn pipeline_index_populates_graph_and_local_embedder_query() {
    let (app, root) = app("pipeline");
    let (status, body) = call(
        &app,
        "POST",
        "/workspaces/demo/index",
        Some(json!({
            "source": "docs/claim.txt",
            "text": "Должник ООО «Ромашка» не исполнил обязательство. Суд применил ст. 395 ГК РФ.",
            "pipeline": true,
            "embed_dim": 64
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body["chunks"].as_u64().unwrap() > 0);
    assert!(body["entities"].as_u64().unwrap() > 0, "{body}");
    assert!(body["relations"].as_u64().unwrap() > 0, "{body}");
    assert!(body["vectors"].as_u64().unwrap() > 0, "{body}");

    let (status, result) = call(
        &app,
        "POST",
        "/workspaces/demo/query",
        Some(json!({
            "query": "должник не исполнил обязательство",
            "all_dates": true,
            "use_local_embedder": true,
            "include_context": true,
            "top_k": 5,
            "chunk_top_k": 5
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{result}");
    assert!(!result["retrieval"]["chunks"].as_array().unwrap().is_empty());
    assert!(result["context"]["text"]
        .as_str()
        .unwrap()
        .contains("Ромашка"));

    let (_, info) = call(&app, "GET", "/workspaces/demo", None).await;
    assert_eq!(
        info["vectors"].as_u64().unwrap(),
        body["vectors"].as_u64().unwrap()
    );
    assert_eq!(
        info["entities"].as_u64().unwrap(),
        body["entities"].as_u64().unwrap()
    );
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn postgres_query_uses_the_date_filtered_view() {
    let Some((database, schema, url)) = live_schema("api").await else {
        return;
    };
    let registry = WorkspaceRegistry::postgres("postgres", &url);
    let app = router(
        AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
            .with_default_workspace("legal"),
    );
    let (status, body) = call(&app, "POST", "/workspaces/legal", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");

    for (source, edition, text) in [
        (
            "docs/old.txt",
            "2020-01-01",
            "Арендатор вправе расторгнуть договор.",
        ),
        (
            "docs/new.txt",
            "2022-01-01",
            "Арендатор не вправе расторгнуть договор без неустойки.",
        ),
    ] {
        let (status, body) = call(
            &app,
            "POST",
            "/workspaces/legal/index",
            Some(json!({
                "source": source,
                "text": text,
                "metadata": { "work": "договор", "edition": edition },
                "size": 80,
                "overlap": 10
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }

    let (status, old) = call(
        &app,
        "POST",
        "/workspaces/legal/query",
        Some(json!({
            "query": "арендатор вправе расторгнуть",
            "as_of": "2021-06-01",
            "top_k": 5
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{old}");
    let hits = old["bm25"].as_array().unwrap();
    assert_eq!(hits.len(), 1, "{old}");
    assert_eq!(hits[0]["file_path"], "docs/old.txt");

    let (status, all) = call(
        &app,
        "POST",
        "/workspaces/legal/query",
        Some(json!({
            "query": "арендатор вправе расторгнуть",
            "all_dates": true,
            "top_k": 5
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{all}");
    assert_eq!(all["bm25"].as_array().unwrap().len(), 2, "{all}");

    drop(app);
    drop_schema(&database, &schema).await;
}

/// Create a unique schema for a live PostgreSQL test, or `None` without a server.
async fn live_schema(prefix: &str) -> Option<(String, String, String)> {
    let database = std::env::var("RUSTRAG_TEST_PG_URL").ok()?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let schema = format!("rustrag_{prefix}_live_{}_{}", std::process::id(), nanos);
    let separator = if database.contains('?') { '&' } else { '?' };
    let url = format!("{database}{separator}options=-csearch_path%3D{schema}");
    let pool = PgPoolOptions::new().connect(&database).await.unwrap();
    sqlx::query(&format!("CREATE SCHEMA \"{schema}\""))
        .execute(&pool)
        .await
        .unwrap();
    drop(pool);
    Some((database, schema, url))
}

async fn drop_schema(database: &str, schema: &str) {
    let pool = PgPoolOptions::new().connect(database).await.unwrap();
    let _ = sqlx::query(&format!("DROP SCHEMA IF EXISTS \"{schema}\" CASCADE"))
        .execute(&pool)
        .await;
}

#[tokio::test]
async fn api_token_guards_data_endpoints() {
    let (app, root) = app_with_token("auth");

    let (status, body, _) = call_with_headers(&app, "GET", "/health", &[], None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["auth_mode"], "enabled");

    let (status, body, _) = call_with_headers(&app, "GET", "/auth-status", &[], None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["auth_configured"], true);
    assert_eq!(body["auth_mode"], "enabled");
    assert!(body["access_token"].is_null(), "{body}");

    let (status, body, headers) = call_with_headers(&app, "GET", "/workspaces", &[], None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{body}");
    assert_eq!(headers.get(header::WWW_AUTHENTICATE).unwrap(), "Bearer");

    for (name, value) in [
        ("authorization", format!("Bearer {API_TOKEN}")),
        ("x-api-key", API_TOKEN.to_string()),
        ("cookie", format!("rustrag_token={API_TOKEN}")),
    ] {
        let (status, body, _) =
            call_with_headers(&app, "GET", "/workspaces", &[(name, &value)], None).await;
        assert_eq!(status, StatusCode::OK, "{name}: {body}");
    }
    let (status, _, _) = call_with_headers(
        &app,
        "GET",
        "/workspaces",
        &[("authorization", "Bearer wrong-token-0123456789")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn login_exchanges_the_token_for_a_jwt_and_a_cookie() {
    let (app, root) = app_with_token("login");

    let (status, body, _) = call_with_headers(
        &app,
        "POST",
        "/login",
        &[],
        Some((
            "application/json",
            json!({"password": API_TOKEN}).to_string(),
        )),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let jwt = body["access_token"].as_str().unwrap().to_string();
    assert_eq!(jwt.split('.').count(), 3);
    assert_eq!(body["auth_mode"], "enabled");

    let (status, body, _) = call_with_headers(
        &app,
        "GET",
        "/workspaces",
        &[("authorization", &format!("Bearer {jwt}"))],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (status, body, headers) = call_with_headers(
        &app,
        "POST",
        "/login",
        &[],
        Some((
            "application/x-www-form-urlencoded",
            format!("username=api&password={API_TOKEN}"),
        )),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let cookie = headers.get(header::SET_COOKIE).unwrap().to_str().unwrap();
    assert!(cookie.starts_with("rustrag_token="), "{cookie}");
    assert!(cookie.contains("HttpOnly"), "{cookie}");

    let (status, _, _) = call_with_headers(
        &app,
        "POST",
        "/login",
        &[],
        Some(("application/json", json!({"password": "wrong"}).to_string())),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let _ = fs::remove_dir_all(&root);
}

fn bearer(token: &str) -> (&'static str, String) {
    ("authorization", format!("Bearer {token}"))
}

#[tokio::test]
async fn a_viewer_only_reads_and_a_disabled_user_is_logged_out() {
    let root = temp_workspace("roles");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let state = AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
        .with_default_workspace("demo")
        .with_admin(&root)
        .with_api_token(Some(API_TOKEN.to_string()))
        .unwrap();
    let app = router(state);
    let admin = bearer(API_TOKEN);
    let admin = [(admin.0, admin.1.as_str())];

    let (status, body, _) = call_with_headers(
        &app,
        "POST",
        "/admin/users",
        &admin,
        Some((
            "application/json",
            json!({"username": "reader", "password": "secret123", "role": "viewer"}).to_string(),
        )),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body, _) = call_with_headers(
        &app,
        "POST",
        "/login",
        &[],
        Some((
            "application/json",
            json!({"username": "reader", "password": "secret123"}).to_string(),
        )),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let jwt = bearer(body["access_token"].as_str().unwrap());
    let viewer = [(jwt.0, jwt.1.as_str())];

    let (status, body, _) = call_with_headers(&app, "GET", "/auth/verify", &viewer, None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["role"], "viewer");
    let (status, _, _) = call_with_headers(&app, "GET", "/workspaces", &viewer, None).await;
    assert_eq!(status, StatusCode::OK);
    let query = json!({"query": "договор", "as_of": "2021-01-01"}).to_string();
    let (status, body, _) = call_with_headers(
        &app,
        "POST",
        "/workspaces/demo/query",
        &viewer,
        Some(("application/json", query)),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    for (method, uri) in [
        ("DELETE", "/documents"),
        ("POST", "/workspaces/demo/index"),
        ("POST", "/documents/text"),
        ("POST", "/graph/entity/create"),
        ("PUT", "/settings"),
    ] {
        let (status, body, _) = call_with_headers(
            &app,
            method,
            uri,
            &viewer,
            Some(("application/json", "{}".to_string())),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{method} {uri}: {body}");
    }
    let (_, body, _) = call_with_headers(&app, "GET", "/settings", &viewer, None).await;
    assert_eq!(body["users"], json!([]), "{body}");
    assert!(body["server"].get("users_path").is_none(), "{body}");

    let (status, body, _) = call_with_headers(
        &app,
        "PATCH",
        "/admin/users/reader",
        &admin,
        Some(("application/json", json!({"disabled": true}).to_string())),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, _, _) = call_with_headers(&app, "GET", "/workspaces", &viewer, None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let (status, _, _) = call_with_headers(&app, "GET", "/auth/verify", &viewer, None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert!(root.join(".rustrag").join("users.json").is_file());
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn an_admin_starts_and_pauses_the_indexing_service() {
    let root = temp_workspace("indexing");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let state = AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
        .with_default_workspace("demo")
        .with_admin(&root)
        .with_api_token(Some(API_TOKEN.to_string()))
        .unwrap();
    let app = router(state);
    let admin = bearer(API_TOKEN);
    let admin = [(admin.0, admin.1.as_str())];

    // No file and no driver: the service is asked to run and nobody does.
    let (status, body, _) = call_with_headers(&app, "GET", "/admin/indexing", &admin, None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["desired"], "running", "{body}");
    assert_eq!(body["phase"], "offline", "{body}");
    assert_eq!(body["driver"]["alive"], false, "{body}");

    let (status, body, _) = call_with_headers(
        &app,
        "PUT",
        "/admin/indexing",
        &admin,
        Some(("application/json", json!({"desired": "paused"}).to_string())),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["desired"], "paused", "{body}");
    assert_eq!(body["changed_by"], "api", "{body}");
    assert!(root
        .join(".rustrag")
        .join("indexing")
        .join("control.json")
        .is_file());

    // A driver that reports itself running while a pause is asked for is
    // finishing its batch.
    let status_file = root.join(".rustrag").join("indexing").join("status.json");
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    fs::write(
        &status_file,
        json!({"state": "running", "updated_at": now, "saved_chunks": 400}).to_string(),
    )
    .unwrap();
    let (_, body, _) = call_with_headers(&app, "GET", "/admin/indexing", &admin, None).await;
    assert_eq!(body["phase"], "pausing", "{body}");
    assert_eq!(body["status"]["saved_chunks"], 400, "{body}");
    fs::write(
        &status_file,
        json!({"state": "paused", "updated_at": now}).to_string(),
    )
    .unwrap();
    let (_, body, _) = call_with_headers(&app, "GET", "/admin/indexing", &admin, None).await;
    assert_eq!(body["phase"], "paused", "{body}");

    let (status, body, _) = call_with_headers(
        &app,
        "PUT",
        "/admin/indexing",
        &admin,
        Some((
            "application/json",
            json!({"desired": "running"}).to_string(),
        )),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["phase"], "starting", "{body}");

    let (status, body, _) = call_with_headers(
        &app,
        "PUT",
        "/admin/indexing",
        &admin,
        Some(("application/json", json!({"desired": "sleep"}).to_string())),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn only_an_admin_controls_the_indexing_service() {
    let root = temp_workspace("indexing-roles");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let state = AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
        .with_default_workspace("demo")
        .with_admin(&root)
        .with_api_token(Some(API_TOKEN.to_string()))
        .unwrap();
    let app = router(state);
    let admin = bearer(API_TOKEN);
    let admin = [(admin.0, admin.1.as_str())];
    let (status, body, _) = call_with_headers(
        &app,
        "POST",
        "/admin/users",
        &admin,
        Some((
            "application/json",
            json!({"username": "reader", "password": "secret123", "role": "viewer"}).to_string(),
        )),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (_, body, _) = call_with_headers(
        &app,
        "POST",
        "/login",
        &[],
        Some((
            "application/json",
            json!({"username": "reader", "password": "secret123"}).to_string(),
        )),
    )
    .await;
    let jwt = bearer(body["access_token"].as_str().unwrap());
    let viewer = [(jwt.0, jwt.1.as_str())];
    let (status, _, _) = call_with_headers(&app, "GET", "/admin/indexing", &viewer, None).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _, _) = call_with_headers(
        &app,
        "PUT",
        "/admin/indexing",
        &viewer,
        Some(("application/json", json!({"desired": "paused"}).to_string())),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _, _) = call_with_headers(&app, "GET", "/admin/indexing", &[], None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert!(!root
        .join(".rustrag")
        .join("indexing")
        .join("control.json")
        .exists());
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn without_a_token_the_server_cannot_be_administered() {
    let root = temp_workspace("no-admin");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let app = router(
        AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
            .with_default_workspace("demo")
            .with_admin(&root),
    );
    let settings = json!({"query": {}}).to_string();
    let (status, body, _) = call_with_headers(
        &app,
        "PUT",
        "/settings",
        &[],
        Some(("application/json", settings)),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    let user = json!({"username": "mallory", "password": "secret123", "role": "admin"});
    let (status, body, _) = call_with_headers(
        &app,
        "POST",
        "/admin/users",
        &[],
        Some(("application/json", user.to_string())),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    let (status, body, _) = call_with_headers(&app, "GET", "/settings", &[], None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["principal"]["role"], "viewer");
    assert!(body["server"].get("settings_path").is_none(), "{body}");
    let (status, body, _) = call_with_headers(&app, "GET", "/auth/verify", &[], None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["role"], "guest");
    assert!(!root.join(".rustrag").join("users.json").exists());
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn a_page_of_another_site_cannot_change_data() {
    let (app, root) = app("cross-site");
    let text = json!({
        "source": "docs/a.txt",
        "text": "Статья 1. Текст.",
        "metadata": {"edition": "2020-01-01"}
    })
    .to_string();
    let (status, body, _) = call_with_headers(
        &app,
        "POST",
        "/workspaces/demo/index",
        &[
            ("host", "127.0.0.1:9621"),
            ("origin", "https://evil.example"),
        ],
        Some(("application/json", text.clone())),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    let (status, body, _) = call_with_headers(
        &app,
        "POST",
        "/workspaces/demo/index",
        &[
            ("host", "127.0.0.1:9621"),
            ("origin", "http://127.0.0.1:9621"),
        ],
        Some(("application/json", text)),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (_, _, headers) = call_with_headers(
        &app,
        "OPTIONS",
        "/workspaces/demo/index",
        &[
            ("origin", "https://evil.example"),
            ("access-control-request-method", "POST"),
        ],
        None,
    )
    .await;
    assert!(
        headers.get("access-control-allow-origin").is_none(),
        "{headers:?}"
    );
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn listed_origins_get_cors_headers() {
    let root = temp_workspace("cors");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let app = router(
        AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
            .with_default_workspace("demo")
            .with_allowed_origins(["https://chat.example/"]),
    );
    let (_, _, headers) = call_with_headers(
        &app,
        "OPTIONS",
        "/query",
        &[
            ("origin", "https://chat.example"),
            ("access-control-request-method", "POST"),
        ],
        None,
    )
    .await;
    assert_eq!(
        headers.get("access-control-allow-origin").unwrap(),
        "https://chat.example"
    );
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn health_hides_internal_addresses_from_anonymous_callers() {
    let (app, root) = app_with_token("health");
    let (_, body, _) = call_with_headers(&app, "GET", "/health", &[], None).await;
    assert_eq!(body["working_directory"], "", "{body}");
    let admin = bearer(API_TOKEN);
    let (_, body, _) =
        call_with_headers(&app, "GET", "/health", &[(admin.0, admin.1.as_str())], None).await;
    assert!(
        !body["working_directory"].as_str().unwrap().is_empty(),
        "{body}"
    );
    let (status, body, _) = call_with_headers(
        &app,
        "POST",
        "/login",
        &[],
        Some((
            "application/json",
            json!({"password": "", "api_key": API_TOKEN}).to_string(),
        )),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn auth_disabled_keeps_the_guest_token() {
    let (app, root) = app("guest");
    let (status, body, _) = call_with_headers(&app, "GET", "/auth-status", &[], None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["auth_configured"], false);
    assert_eq!(body["auth_mode"], "disabled");
    assert_eq!(body["access_token"].as_str().unwrap().split('.').count(), 3);
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn compat_query_uses_the_visible_view() {
    let Some((database, schema, url)) = live_schema("compat").await else {
        return;
    };
    let registry = WorkspaceRegistry::postgres("postgres", &url);
    let app = router(
        AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
            .with_default_workspace("legal"),
    );
    let (status, body) = call(&app, "POST", "/workspaces/legal", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");

    for (source, edition, text) in [
        (
            "docs/old.txt",
            "2020-01-01",
            "Арендатор вправе расторгнуть договор.",
        ),
        (
            "docs/future.txt",
            "2099-01-01",
            "Арендатор вправе расторгнуть договор бессрочно.",
        ),
    ] {
        let (status, body) = call(
            &app,
            "POST",
            "/workspaces/legal/index",
            Some(json!({
                "source": source,
                "text": text,
                "metadata": { "work": "договор", "edition": edition },
                "size": 80,
                "overlap": 10
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }

    let (status, body) = call(
        &app,
        "POST",
        "/query",
        Some(json!({
            "query": "арендатор вправе расторгнуть",
            "only_need_context": true,
            "chunk_top_k": 5
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let context = body["response"].as_str().unwrap();
    assert!(
        context.contains("Арендатор вправе расторгнуть договор."),
        "{context}"
    );
    assert!(!context.contains("бессрочно"), "{context}");

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/query/stream")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "query": "арендатор вправе расторгнуть",
                        "only_need_context": true,
                        "chunk_top_k": 5
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let stream = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(
        stream.contains("Арендатор вправе расторгнуть договор."),
        "{stream}"
    );
    assert!(!stream.contains("бессрочно"), "{stream}");

    drop(app);
    drop_schema(&database, &schema).await;
}

#[tokio::test]
async fn writes_invalidate_cached_visible_views() {
    let Some((database, schema, url)) = live_schema("cache").await else {
        return;
    };
    let registry = WorkspaceRegistry::postgres("postgres", &url);
    let app = router(
        AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
            .with_default_workspace("legal"),
    );
    let (status, body) = call(&app, "POST", "/workspaces/legal", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (status, body) = call(
        &app,
        "POST",
        "/workspaces/legal/index",
        Some(json!({
            "source": "docs/one.txt",
            "text": "Арендатор вправе расторгнуть договор номер один.",
            "metadata": { "work": "договор", "edition": "2020-01-01" },
            "size": 80,
            "overlap": 10
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let hits = |body: &Value| body["bm25"].as_array().unwrap().len();
    let as_of = || {
        json!({
            "query": "арендатор вправе расторгнуть",
            "as_of": "2021-01-01",
            "top_k": 10
        })
    };
    let (status, first) = call(&app, "POST", "/workspaces/legal/query", Some(as_of())).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    assert_eq!(hits(&first), 1, "{first}");

    // A compat write goes through WorkspaceHandle::write, which must drop the
    // view cached by the query above.
    let (status, body) = call(
        &app,
        "POST",
        "/documents/text",
        Some(json!({
            "text": "Арендатор вправе расторгнуть договор номер два.",
            "file_source": "webui/two.txt"
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    wait_track(&app, body["track_id"].as_str().unwrap()).await;

    let (status, second) = call(&app, "POST", "/workspaces/legal/query", Some(as_of())).await;
    assert_eq!(status, StatusCode::OK, "{second}");
    assert_eq!(hits(&second), 2, "{second}");

    // A scoped write invalidates the same cache.
    let (status, body) = call(
        &app,
        "POST",
        "/workspaces/legal/index",
        Some(json!({
            "source": "docs/three.txt",
            "text": "Арендатор вправе расторгнуть договор номер три.",
            "metadata": { "work": "контракт", "edition": "2020-02-01" },
            "size": 80,
            "overlap": 10
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (status, third) = call(&app, "POST", "/workspaces/legal/query", Some(as_of())).await;
    assert_eq!(status, StatusCode::OK, "{third}");
    assert_eq!(hits(&third), 3, "{third}");

    drop(app);
    drop_schema(&database, &schema).await;
}

#[tokio::test]
async fn workspace_info_reads_the_persisted_counters() {
    let Some((database, schema, url)) = live_schema("info").await else {
        return;
    };
    let registry = WorkspaceRegistry::postgres("postgres", &url);
    let app = router(
        AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
            .with_default_workspace("legal"),
    );
    let (status, body) = call(&app, "POST", "/workspaces/legal", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = call(
        &app,
        "POST",
        "/workspaces/legal/index",
        Some(json!({
            "source": "docs/one.txt",
            "text": "Арендатор вправе расторгнуть договор.",
            "metadata": { "work": "договор", "edition": "2020-01-01" },
            "size": 80,
            "overlap": 10
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (status, info) = call(&app, "GET", "/workspaces/legal", None).await;
    assert_eq!(status, StatusCode::OK, "{info}");
    assert_eq!(info["documents"], 1, "{info}");
    assert_eq!(info["chunks"], 1, "{info}");
    assert_eq!(info["earliest"], "2020-01-01", "{info}");

    // Overwrite the counters without touching the records: a metadata read
    // returns them, a full load would not.
    let pool = PgPoolOptions::new().connect(&url).await.unwrap();
    sqlx::query(
        "UPDATE rustrag_workspace SET documents = 99, chunks = 99 WHERE workspace = 'legal'",
    )
    .execute(&pool)
    .await
    .unwrap();
    let (status, info) = call(&app, "GET", "/workspaces/legal", None).await;
    assert_eq!(status, StatusCode::OK, "{info}");
    assert_eq!(info["documents"], 99, "{info}");
    assert_eq!(info["chunks"], 99, "{info}");
    let (status, list) = call(&app, "GET", "/workspaces", None).await;
    assert_eq!(status, StatusCode::OK, "{list}");
    assert_eq!(list[0]["name"], "legal");
    assert_eq!(list[0]["info"]["documents"], 99, "{list}");

    // A workspace saved before the counters existed has NULL and falls back to
    // the records.
    sqlx::query(
        "UPDATE rustrag_workspace SET documents = NULL, chunks = NULL, entities = NULL,
             relations = NULL, vectors = NULL, earliest = NULL, latest = NULL
         WHERE workspace = 'legal'",
    )
    .execute(&pool)
    .await
    .unwrap();
    let (status, info) = call(&app, "GET", "/workspaces/legal", None).await;
    assert_eq!(status, StatusCode::OK, "{info}");
    assert_eq!(info["documents"], 1, "{info}");
    assert_eq!(info["chunks"], 1, "{info}");
    assert_eq!(info["earliest"], "2020-01-01", "{info}");

    drop(pool);
    drop(app);
    drop_schema(&database, &schema).await;
}

#[tokio::test]
async fn file_workspace_info_reads_meta_json() {
    let (app, root) = app("fileinfo");
    let (status, body) = call(
        &app,
        "POST",
        "/workspaces/demo/index",
        Some(json!({
            "source": "docs/one.txt",
            "text": "Арендатор вправе расторгнуть договор.",
            "metadata": { "work": "договор", "edition": "2020-01-01" },
            "size": 80,
            "overlap": 10
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (status, info) = call(&app, "GET", "/workspaces/demo", None).await;
    assert_eq!(status, StatusCode::OK, "{info}");
    assert_eq!(info["documents"], 1, "{info}");
    assert_eq!(info["earliest"], "2020-01-01", "{info}");

    // The counters live in meta.json; overwriting them must change the answer
    // without touching documents.jsonl.
    let path = root.join("demo").join("meta.json");
    let mut meta: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    meta["info"]["documents"] = json!(99);
    fs::write(&path, serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    let (status, info) = call(&app, "GET", "/workspaces/demo", None).await;
    assert_eq!(status, StatusCode::OK, "{info}");
    assert_eq!(info["documents"], 99, "{info}");
    let (status, list) = call(&app, "GET", "/workspaces", None).await;
    assert_eq!(status, StatusCode::OK, "{list}");
    assert_eq!(list[0]["info"]["documents"], 99, "{list}");

    // A workspace written before the counters existed falls back to the
    // records.
    meta.as_object_mut().unwrap().remove("info");
    fs::write(&path, serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    let (status, info) = call(&app, "GET", "/workspaces/demo", None).await;
    assert_eq!(status, StatusCode::OK, "{info}");
    assert_eq!(info["documents"], 1, "{info}");
    assert_eq!(info["chunks"], 1, "{info}");

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn failed_logins_are_limited_and_do_not_block_the_server() {
    let root = temp_workspace("login-limit");
    let registry = WorkspaceRegistry::new(&root).unwrap();
    registry.create("demo").unwrap();
    let state = AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
        .with_default_workspace("demo")
        .with_admin(&root)
        .with_login_limit(3, Duration::from_secs(60))
        .with_api_token(Some(API_TOKEN.to_string()))
        .unwrap();
    let app = router(state);
    let admin = bearer(API_TOKEN);
    let admin = [(admin.0, admin.1.as_str())];
    for name in ["reader", "writer"] {
        let (status, body, _) = call_with_headers(
            &app,
            "POST",
            "/admin/users",
            &admin,
            Some((
                "application/json",
                json!({"username": name, "password": "secret123", "role": "viewer"}).to_string(),
            )),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }
    let login = |app: Router, name: String, password: &'static str| async move {
        call_with_headers(
            &app,
            "POST",
            "/login",
            &[],
            Some((
                "application/json",
                json!({"username": name, "password": password}).to_string(),
            )),
        )
        .await
    };

    // Hashing runs off the request workers: while a batch of wrong passwords
    // is being hashed, the server still answers.
    let guesses: Vec<_> = (0..6)
        .map(|index| tokio::spawn(login(app.clone(), format!("ghost{index}"), "wrong-pass")))
        .collect();
    for _ in 0..5 {
        tokio::task::yield_now().await;
    }
    let (status, _, _) = call_with_headers(&app, "GET", "/health", &[], None).await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        !guesses.last().unwrap().is_finished(),
        "the guesses finished before /health was answered"
    );
    for guess in guesses {
        assert_eq!(guess.await.unwrap().0, StatusCode::UNAUTHORIZED);
    }

    // An unknown name costs as much as a known one.
    let started = std::time::Instant::now();
    login(app.clone(), "reader".into(), "wrong-pass").await;
    let known = started.elapsed();
    let started = std::time::Instant::now();
    login(app.clone(), "nobody".into(), "wrong-pass").await;
    let unknown = started.elapsed();
    assert!(unknown * 3 > known, "known {known:?}, unknown {unknown:?}");

    // Three failures for one name (one is spent) lock it for a while.
    for _ in 0..2 {
        assert_eq!(
            login(app.clone(), "reader".into(), "wrong-pass").await.0,
            StatusCode::UNAUTHORIZED
        );
    }
    let (status, _, headers) = login(app.clone(), "reader".into(), "secret123").await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert!(headers.get(header::RETRY_AFTER).is_some());
    let (status, _, _) = login(app.clone(), "writer".into(), "secret123").await;
    assert_eq!(status, StatusCode::OK);
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn all_dates_retrieval_sees_every_edition() {
    let (app, root) = app("all-dates-retrieval");
    for (source, edition, text) in [
        (
            "docs/old.txt",
            "2020-01-01",
            "Статья 395. Должник платит проценты.",
        ),
        (
            "docs/new.txt",
            "2024-01-01",
            "Статья 395. Должник не платит проценты.",
        ),
    ] {
        let (status, body) = call(
            &app,
            "POST",
            "/workspaces/demo/index",
            Some(json!({
                "source": source,
                "text": text,
                "metadata": {"work": "gk_rf_395", "code": "gk_rf", "edition": edition},
                "size": 80,
                "overlap": 10
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }
    let (_, found) = call(
        &app,
        "POST",
        "/workspaces/demo/query",
        Some(json!({"query": "должник проценты", "all_dates": true})),
    )
    .await;
    let ids: Vec<String> = found["bm25"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["chunk_id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(ids.len(), 2, "{found}");
    let vectors: Vec<Value> = ids
        .iter()
        .map(|id| json!({"kind": "chunk", "id": id, "vector": [1.0, 0.0]}))
        .collect();
    let (status, body) = call(
        &app,
        "POST",
        "/workspaces/demo/records",
        Some(json!({"vectors": vectors})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let chunks = |all_dates: bool| {
        let app = app.clone();
        async move {
            let (status, result) = call(
                &app,
                "POST",
                "/workspaces/demo/query",
                Some(json!({
                    "query": "должник проценты",
                    "mode": "naive",
                    "query_vector": [1.0, 0.0],
                    "all_dates": all_dates
                })),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{result}");
            result["retrieval"]["chunks"].as_array().unwrap().len()
        }
    };
    assert_eq!(chunks(false).await, 1);
    assert_eq!(chunks(true).await, 2);
    let _ = fs::remove_dir_all(&root);
}
