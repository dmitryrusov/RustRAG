//! Offline contract test for the opt-in Qdrant ANN candidate path.
//!
//! The mock implements `/points/search` and `/points/scroll`, so the test
//! proves that a query opened with `ann = true` asks for ids only (the vectors
//! of all visible points would be tens of megabytes), carries only the
//! workspace filter (a visible-id list would be corpus-sized), applies the date
//! filter locally and then reads the surviving vectors by id. No Qdrant server
//! is required.

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{Path, State};
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{json, Value};

use rustrag::edition::{Date, DocumentMeta};
use rustrag::store::records::{VectorKind, VectorRecord};
use rustrag::store::{index_document, IndexOptions, VectorStoreConfig, Workspace};
use rustrag::{Analyzer, Lemmatizer};

#[derive(Default)]
struct Recorded {
    searches: Vec<Value>,
    collections: Vec<String>,
    scrolls: usize,
}

struct MockState {
    recorded: Recorded,
    points: Vec<Value>,
}

type Shared = Arc<Mutex<MockState>>;

async fn search(
    State(state): State<Shared>,
    Path(collection): Path<String>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let mut state = state.lock().unwrap();
    state.recorded.searches.push(body.clone());
    state.recorded.collections.push(collection);
    let limit = body.get("limit").and_then(Value::as_u64).unwrap_or(0) as usize;
    let result: Vec<Value> = state.points.iter().take(limit).cloned().collect();
    Json(json!({ "result": result, "status": "ok", "time": 0.0 }))
}

async fn scroll(
    State(state): State<Shared>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let mut state = state.lock().unwrap();
    state.recorded.scrolls += 1;
    let ids: Vec<String> = body
        .get("filter")
        .and_then(|filter| filter.get("must"))
        .and_then(Value::as_array)
        .and_then(|must| {
            must.iter()
                .find(|clause| clause.get("key").and_then(Value::as_str) == Some("id"))
        })
        .and_then(|clause| clause.get("match"))
        .and_then(|matched| matched.get("any"))
        .and_then(Value::as_array)
        .map(|values| {
            values
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let limit = body.get("limit").and_then(Value::as_u64).unwrap_or(0) as usize;
    let points: Vec<Value> = state
        .points
        .iter()
        .filter(|point| {
            point
                .get("payload")
                .and_then(|payload| payload.get("id"))
                .and_then(Value::as_str)
                .is_some_and(|id| ids.iter().any(|wanted| wanted == id))
        })
        .take(limit)
        .cloned()
        .collect();
    Json(json!({ "result": { "points": points, "next_page_offset": null }, "status": "ok" }))
}

struct Mock {
    address: String,
    runtime: tokio::runtime::Runtime,
    handle: tokio::task::JoinHandle<()>,
    state: Shared,
}

impl Mock {
    fn start(points: Vec<Value>) -> Self {
        let state: Shared = Arc::new(Mutex::new(MockState {
            recorded: Recorded::default(),
            points,
        }));
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        let (address, handle) = runtime.block_on(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = format!("http://{}", listener.local_addr().unwrap());
            let app = Router::new()
                .route("/collections/{collection}/points/search", post(search))
                .route("/collections/{collection}/points/scroll", post(scroll))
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
        "rustrag-qdrant-ann-{}-{label}-{nanos}",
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

/// Build a file workspace with two editions, mark it Qdrant-backed and return
/// the chunk ids (older edition first) and the roots to clean up.
fn seeded_workspace(label: &str, collection: &str) -> (PathBuf, Vec<String>) {
    let root = temp_root(label);
    let mut workspace = Workspace::create(&root).unwrap();
    for (source, edition, text) in [
        (
            "old.txt",
            "2020-01-01",
            "Должник обязан возместить убытки кредитора в полном объёме.",
        ),
        (
            "new.txt",
            "2022-01-01",
            "Кредитор вправе требовать неустойку с должника по договору.",
        ),
    ] {
        index_document(
            &mut workspace,
            text,
            source,
            DocumentMeta {
                work: Some("договор".into()),
                edition: Some(Date::parse(edition).unwrap()),
                ..DocumentMeta::default()
            },
            &analyzer(),
            &options(),
        )
        .unwrap();
    }
    let ids: Vec<String> = workspace
        .chunks()
        .iter()
        .map(|chunk| chunk.id.clone())
        .collect();
    assert_eq!(ids.len(), 2, "expected one chunk per edition");
    workspace
        .add_records(
            Vec::new(),
            Vec::new(),
            vec![
                VectorRecord {
                    kind: VectorKind::Chunk,
                    id: ids[0].clone(),
                    vector: vec![1.0, 0.0],
                },
                VectorRecord {
                    kind: VectorKind::Chunk,
                    id: ids[1].clone(),
                    vector: vec![0.0, 1.0],
                },
            ],
        )
        .unwrap();
    workspace.save().unwrap();
    drop(workspace);

    let meta_path = root.join("meta.json");
    let mut meta: Value = serde_json::from_str(&fs::read_to_string(&meta_path).unwrap()).unwrap();
    meta["vector_store"] = json!("qdrant");
    meta["vector_collection"] = json!(collection);
    fs::write(&meta_path, serde_json::to_vec_pretty(&meta).unwrap()).unwrap();

    (root, ids)
}

fn point(id: &str, ord: u64, vector: [f32; 2]) -> Value {
    json!({
        "id": format!("00000000-0000-4000-8000-{ord:012}"),
        "score": 1.0,
        "payload": { "rustrag": true, "id": id, "kind": "chunk", "ord": ord },
        "vector": vector,
    })
}

#[test]
fn ann_query_searches_the_collection_and_filters_dates_locally() {
    let collection = "rustrag_ann_mock";
    let (root, ids) = seeded_workspace("search", collection);
    let mock = Mock::start(vec![
        point(&ids[0], 0, [1.0, 0.0]),
        point(&ids[1], 1, [0.0, 1.0]),
    ]);
    let config = VectorStoreConfig::new(&mock.address)
        .with_collection(collection)
        .with_ann(true)
        .with_ann_limit(2);

    let workspace = Workspace::open_with_vectors(&root, Some(&config)).unwrap();
    assert!(workspace.is_qdrant());
    assert_eq!(workspace.ann_limit(), Some(2));
    assert!(
        workspace.vectors().is_empty(),
        "an ANN open must not transfer vectors"
    );
    assert!(
        workspace.save().is_err(),
        "a deferred-vector workspace must refuse to save"
    );

    // The 2022 edition is closed on this date. Qdrant has no window in its
    // payload, so both editions come back and the local filter keeps one.
    let query = [1.0f32, 0.0];
    let snapshot = workspace
        .ann_snapshot(
            Date::parse("2021-06-01").unwrap(),
            0.0,
            &[query.as_slice()],
            2,
        )
        .unwrap();
    let hits = snapshot.chunks.query(&query, 10);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].payload.id, ids[0]);
    assert!(snapshot.entities.is_empty());
    assert!(snapshot.relations.is_empty());

    let recorded = mock.state.lock().unwrap();
    assert_eq!(
        recorded.recorded.scrolls, 1,
        "only the surviving vectors are read, by id"
    );
    assert_eq!(recorded.recorded.searches.len(), 1);
    assert_eq!(recorded.recorded.collections[0], collection);
    let body = &recorded.recorded.searches[0];
    // The search asks for a multiple of the limit so the local date filter
    // still leaves roughly `limit` candidates.
    assert_eq!(body["limit"], json!(8));
    assert_eq!(body["vector"], json!([1.0, 0.0]));
    assert_eq!(body["with_payload"], json!(true));
    assert_eq!(
        body["with_vector"],
        json!(false),
        "candidates must not transfer vectors"
    );
    let must = body["filter"]["must"].as_array().unwrap();
    assert_eq!(
        must.len(),
        1,
        "the corpus-sized visible-id filter must be gone"
    );
    assert_eq!(
        must[0],
        json!({ "key": "rustrag", "match": { "value": true } })
    );
    drop(recorded);

    drop(workspace);
    drop(mock);
    let _ = fs::remove_dir_all(root);
}
