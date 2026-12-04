//! Incremental Qdrant save.
//!
//! A local HTTP mock implements the subset of the Qdrant REST API used by the
//! store and counts mutating requests. The test proves that saving an unchanged
//! workspace sends no write, that one changed vector rewrites only that point,
//! and that appending a vector adds exactly one point. No Qdrant server is
//! required.

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::routing::{get, post, put};
use axum::{Json, Router};
use serde_json::{json, Value};

use rustrag::edition::{Date, DocumentMeta};
use rustrag::store::records::{VectorKind, VectorRecord};
use rustrag::store::{index_document, IndexOptions, VectorStoreConfig, Workspace};
use rustrag::{Analyzer, Lemmatizer};

#[derive(Default)]
struct MockState {
    points: Vec<Value>,
    dimension: Option<usize>,
    upsert_requests: usize,
    upsert_points: usize,
    delete_requests: usize,
    payload_requests: usize,
    /// Fields of the payload indexes created so far.
    indexes: Vec<String>,
}

impl MockState {
    fn mutations(&self) -> usize {
        self.upsert_requests + self.delete_requests + self.payload_requests
    }
}

type Shared = Arc<Mutex<MockState>>;

async fn get_collection(
    State(state): State<Shared>,
    Path(_collection): Path<String>,
) -> Result<Json<Value>, StatusCode> {
    let state = state.lock().unwrap();
    let Some(size) = state.dimension else {
        return Err(StatusCode::NOT_FOUND);
    };
    let mut schema = json!({ "id": { "data_type": "keyword" } });
    for field in &state.indexes {
        schema[field] = json!({ "data_type": "integer" });
    }
    Ok(Json(json!({
        "result": {
            "status": "green",
            "config": { "params": { "vectors": { "size": size, "distance": "Cosine" } } },
            "payload_schema": schema
        },
        "status": "ok",
        "time": 0.0
    })))
}

async fn put_collection(
    State(state): State<Shared>,
    Path(_collection): Path<String>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let mut state = state.lock().unwrap();
    state.dimension = body
        .get("vectors")
        .and_then(|vectors| vectors.get("size"))
        .and_then(Value::as_u64)
        .map(|size| size as usize);
    Json(json!({ "result": true, "status": "ok", "time": 0.0 }))
}

async fn put_index(
    State(state): State<Shared>,
    Path(_collection): Path<String>,
    Json(body): Json<Value>,
) -> Json<Value> {
    if let Some(field) = body.get("field_name").and_then(Value::as_str) {
        state.lock().unwrap().indexes.push(field.to_string());
    }
    Json(json!({ "result": true, "status": "ok", "time": 0.0 }))
}

async fn scroll(State(state): State<Shared>, Json(body): Json<Value>) -> Json<Value> {
    let with_vector = body
        .get("with_vector")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let points: Vec<Value> = state
        .lock()
        .unwrap()
        .points
        .iter()
        .map(|point| {
            let mut point = point.clone();
            if !with_vector {
                if let Some(object) = point.as_object_mut() {
                    object.remove("vector");
                }
            }
            point
        })
        .collect();
    Json(json!({
        "result": { "points": points, "next_page_offset": null },
        "status": "ok",
        "time": 0.0
    }))
}

async fn upsert(State(state): State<Shared>, Json(body): Json<Value>) -> Json<Value> {
    let points = body
        .get("points")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut state = state.lock().unwrap();
    state.upsert_requests += 1;
    state.upsert_points += points.len();
    for point in points {
        let id = point.get("id").cloned().unwrap_or(Value::Null);
        match state
            .points
            .iter_mut()
            .find(|existing| existing["id"] == id)
        {
            Some(existing) => *existing = point,
            None => state.points.push(point),
        }
    }
    Json(json!({ "result": { "status": "completed" }, "status": "ok", "time": 0.0 }))
}

async fn delete_points(State(state): State<Shared>, Json(body): Json<Value>) -> Json<Value> {
    let mut state = state.lock().unwrap();
    state.delete_requests += 1;
    match body.get("points").and_then(Value::as_array) {
        Some(ids) => state
            .points
            .retain(|point| !ids.contains(point.get("id").unwrap_or(&Value::Null))),
        None => state.points.clear(),
    }
    Json(json!({ "result": { "status": "completed" }, "status": "ok", "time": 0.0 }))
}

async fn set_payload(State(state): State<Shared>, Json(body): Json<Value>) -> Json<Value> {
    let mut state = state.lock().unwrap();
    state.payload_requests += 1;
    if let (Some(ids), Some(payload)) = (
        body.get("points").and_then(Value::as_array),
        body.get("payload").and_then(Value::as_object),
    ) {
        for point in &mut state.points {
            if ids.contains(point.get("id").unwrap_or(&Value::Null)) {
                if let Some(current) = point.get_mut("payload").and_then(Value::as_object_mut) {
                    for (key, value) in payload {
                        current.insert(key.clone(), value.clone());
                    }
                }
            }
        }
    }
    Json(json!({ "result": { "status": "completed" }, "status": "ok", "time": 0.0 }))
}

struct Mock {
    address: String,
    runtime: tokio::runtime::Runtime,
    handle: tokio::task::JoinHandle<()>,
    state: Shared,
}

impl Mock {
    fn start() -> Self {
        let state: Shared = Arc::new(Mutex::new(MockState::default()));
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        let (address, handle) = runtime.block_on(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = format!("http://{}", listener.local_addr().unwrap());
            let app = Router::new()
                .route(
                    "/collections/{collection}",
                    get(get_collection).put(put_collection),
                )
                .route("/collections/{collection}/index", put(put_index))
                .route("/collections/{collection}/points", put(upsert))
                .route("/collections/{collection}/points/scroll", post(scroll))
                .route(
                    "/collections/{collection}/points/delete",
                    post(delete_points),
                )
                .route(
                    "/collections/{collection}/points/payload",
                    post(set_payload),
                )
                .with_state(state.clone());
            let handle = tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            (address, handle)
        });
        Self {
            address,
            runtime,
            handle,
            state,
        }
    }

    fn mutations(&self) -> usize {
        self.state.lock().unwrap().mutations()
    }

    fn upsert_points(&self) -> usize {
        self.state.lock().unwrap().upsert_points
    }

    fn delete_requests(&self) -> usize {
        self.state.lock().unwrap().delete_requests
    }

    fn points(&self) -> Vec<Value> {
        self.state.lock().unwrap().points.clone()
    }

    fn payload_requests(&self) -> usize {
        self.state.lock().unwrap().payload_requests
    }

    fn indexes(&self) -> Vec<String> {
        self.state.lock().unwrap().indexes.clone()
    }

    /// Payload window of the point whose logical id is `id`.
    fn window(&self, id: &str) -> (Value, Value) {
        let points = self.points();
        let point = points
            .iter()
            .find(|point| point["payload"]["id"] == id)
            .unwrap_or_else(|| panic!("no point {id}"));
        (
            point["payload"]["valid_from"].clone(),
            point["payload"]["valid_to"].clone(),
        )
    }
}

impl Drop for Mock {
    fn drop(&mut self) {
        self.handle.abort();
        let _ = &self.runtime;
    }
}

fn temp_root(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "rustrag-qdrant-inc-{}-{label}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&root).unwrap();
    root
}

fn analyzer() -> Analyzer {
    Analyzer::new(Lemmatizer::new(None))
}

fn options() -> IndexOptions {
    IndexOptions {
        strategy: "r".into(),
        size: 120,
        overlap: 20,
        profile: "ru".into(),
        cascade: "ru".into(),
        code: None,
    }
}

fn vector(kind: VectorKind, id: &str, values: [f32; 3]) -> VectorRecord {
    VectorRecord {
        kind,
        id: id.into(),
        vector: values.to_vec(),
    }
}

#[test]
fn unchanged_save_writes_nothing_and_changes_stay_targeted() {
    let mock = Mock::start();
    let root = temp_root("incremental");
    let config = VectorStoreConfig::new(&mock.address).with_collection("rustrag_incremental");

    let mut workspace = Workspace::create_with_vectors(&root, Some(&config)).unwrap();
    index_document(
        &mut workspace,
        "Должник обязан возместить убытки кредитора.",
        "doc.txt",
        DocumentMeta::default(),
        &analyzer(),
        &options(),
    )
    .unwrap();
    let chunk = workspace.chunks()[0].id.clone();
    workspace
        .add_records(
            Vec::new(),
            Vec::new(),
            vec![
                vector(VectorKind::Chunk, &chunk, [1.0, 0.0, 0.0]),
                vector(VectorKind::Entity, "Должник", [0.0, 1.0, 0.0]),
                vector(VectorKind::Relation, "Должник→Кредитор", [0.0, 0.0, 1.0]),
            ],
        )
        .unwrap();
    workspace.save().unwrap();
    assert_eq!(mock.upsert_points(), 3);
    let after_first = mock.mutations();
    let stored = mock.points();
    assert_eq!(stored.len(), 3);
    assert!(
        stored
            .iter()
            .all(|point| point["payload"]["hash"].as_str().is_some()),
        "every point must carry its content hash: {stored:?}"
    );
    drop(workspace);

    // Re-opening and saving the same records must not issue one write.
    let reopened = Workspace::open_with_vectors(&root, Some(&config)).unwrap();
    assert_eq!(reopened.vectors().len(), 3);
    reopened.save().unwrap();
    assert_eq!(mock.mutations(), after_first, "unchanged save wrote");
    assert_eq!(mock.upsert_points(), 3);

    // Changing the last vector rewrites only that point.
    let mut changed = Workspace::open_with_vectors(&root, Some(&config)).unwrap();
    changed
        .add_records(
            Vec::new(),
            Vec::new(),
            vec![vector(
                VectorKind::Relation,
                "Должник→Кредитор",
                [0.25, 0.25, 0.5],
            )],
        )
        .unwrap();
    changed.save().unwrap();
    assert_eq!(mock.upsert_points(), 4);
    assert_eq!(mock.delete_requests(), 0);

    // Appending a vector adds exactly one point.
    changed
        .add_records(
            Vec::new(),
            Vec::new(),
            vec![vector(VectorKind::Entity, "Кредитор", [0.5, 0.5, 0.0])],
        )
        .unwrap();
    changed.save().unwrap();
    assert_eq!(mock.upsert_points(), 5);
    assert_eq!(mock.delete_requests(), 0);
    assert_eq!(mock.points().len(), 4);
    drop(changed);

    let reopened = Workspace::open_with_vectors(&root, Some(&config)).unwrap();
    assert_eq!(reopened.vectors().len(), 4);
    assert_eq!(
        reopened
            .vectors()
            .iter()
            .find(|record| record.id == "Кредитор")
            .unwrap()
            .vector,
        vec![0.5, 0.5, 0.0]
    );
    drop(reopened);
    let _ = fs::remove_dir_all(root);
}

fn edition(date: &str) -> DocumentMeta {
    DocumentMeta {
        work: Some("договор".into()),
        edition: Some(Date::parse(date).unwrap()),
        ..DocumentMeta::default()
    }
}

#[test]
fn windows_reach_the_payload_and_a_closed_edition_rewrites_no_vector() {
    let mock = Mock::start();
    let root = temp_root("windows");
    let config = VectorStoreConfig::new(&mock.address).with_collection("rustrag_windows");

    let mut workspace = Workspace::create_with_vectors(&root, Some(&config)).unwrap();
    index_document(
        &mut workspace,
        "Должник обязан возместить убытки кредитора.",
        "old.txt",
        edition("2020-01-01"),
        &analyzer(),
        &options(),
    )
    .unwrap();
    let old = workspace.chunks()[0].id.clone();
    workspace
        .add_records(
            Vec::new(),
            Vec::new(),
            vec![vector(VectorKind::Chunk, &old, [1.0, 0.0, 0.0])],
        )
        .unwrap();
    workspace.save().unwrap();
    assert_eq!(mock.window(&old), (json!(20200101), json!(99_999_999)));
    let mut indexes = mock.indexes();
    indexes.sort();
    assert_eq!(indexes, ["id", "kind", "rustrag", "valid_from", "valid_to"]);

    // The next edition closes the old one: its point gets a payload update,
    // the new chunk an upsert, and no vector is sent twice.
    index_document(
        &mut workspace,
        "Кредитор вправе требовать неустойку с должника.",
        "new.txt",
        edition("2022-01-01"),
        &analyzer(),
        &options(),
    )
    .unwrap();
    let new = workspace
        .chunks()
        .iter()
        .map(|chunk| chunk.id.clone())
        .find(|id| id != &old)
        .unwrap();
    workspace
        .add_records(
            Vec::new(),
            Vec::new(),
            vec![vector(VectorKind::Chunk, &new, [0.0, 1.0, 0.0])],
        )
        .unwrap();
    workspace.save().unwrap();
    assert_eq!(mock.upsert_points(), 2, "only the new chunk is upserted");
    assert_eq!(mock.payload_requests(), 1);
    assert_eq!(mock.window(&old), (json!(20200101), json!(20220101)));
    assert_eq!(mock.window(&new), (json!(20220101), json!(99_999_999)));
    assert_eq!(
        mock.indexes().len(),
        5,
        "existing indexes are not recreated"
    );
    drop(workspace);

    // A collection written before the window existed is upgraded from the
    // payloads alone, on a workspace opened for approximate queries.
    {
        let mut state = mock.state.lock().unwrap();
        for point in &mut state.points {
            let payload = point["payload"].as_object_mut().unwrap();
            payload.remove("valid_from");
            payload.remove("valid_to");
        }
    }
    let ann = config.clone().with_ann(true);
    let reader = Workspace::open_with_vectors(&root, Some(&ann)).unwrap();
    assert!(reader.vectors().is_empty());
    assert_eq!(reader.sync_vector_windows().unwrap(), 2);
    assert_eq!(mock.window(&old), (json!(20200101), json!(20220101)));
    assert_eq!(mock.window(&new), (json!(20220101), json!(99_999_999)));
    assert_eq!(mock.upsert_points(), 2, "the sync sends no vector");
    assert_eq!(
        reader.sync_vector_windows().unwrap(),
        0,
        "a second sync is a no-op"
    );
    drop(reader);
    let _ = fs::remove_dir_all(root);
}
