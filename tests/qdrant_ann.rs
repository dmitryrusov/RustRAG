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
use rustrag::retrieval::ChunkPick;
use rustrag::store::records::{StoredEntity, Window};
use rustrag::store::records::{VectorKind, VectorRecord};
use rustrag::store::{index_document, IndexOptions, VectorStoreConfig, Workspace};
use rustrag::{Analyzer, Lemmatizer, RetrievalMode, RetrievalOptions, RetrievalQuery};

#[derive(Default)]
struct Recorded {
    searches: Vec<Value>,
    collections: Vec<String>,
    scrolls: usize,
    retrievals: Vec<Value>,
    batches: Vec<Value>,
}

struct MockState {
    recorded: Recorded,
    points: Vec<Value>,
    /// Points `/points/search` returns; `None` means every point.
    candidates: Option<Vec<Value>>,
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
    let query = floats(&body["vector"]);
    let source = state.candidates.as_ref().unwrap_or(&state.points);
    // Ranked by cosine like Qdrant (stable, so equal scores keep list order);
    // the response carries the score and, as requested, no vector.
    // Like Qdrant, honour a `kind` condition of the filter.
    let wanted_kind = body["filter"]["must"].as_array().and_then(|must| {
        must.iter()
            .find(|condition| condition["key"] == "kind")
            .and_then(|condition| condition["match"]["value"].as_str())
    });
    let mut hits: Vec<(f64, Value)> = source
        .iter()
        .filter(|point| wanted_kind.is_none_or(|kind| point["payload"]["kind"] == kind))
        .filter(|point| in_window(&body["filter"], &point["payload"]))
        .map(|point| {
            let score = cosine(&query, &floats(&point["vector"]));
            let mut hit = point.clone();
            hit["score"] = json!(score);
            hit.as_object_mut().unwrap().remove("vector");
            (score, hit)
        })
        .collect();
    hits.sort_by(|a, b| b.0.total_cmp(&a.0));
    let result: Vec<Value> = hits.into_iter().take(limit).map(|(_, hit)| hit).collect();
    Json(json!({ "result": result, "status": "ok", "time": 0.0 }))
}

/// Like Qdrant, honour the nested `should` window conditions of the filter:
/// `is_empty` (missing or null field) and an integer `range`.
fn in_window(filter: &Value, payload: &Value) -> bool {
    let Some(must) = filter["must"].as_array() else {
        return true;
    };
    must.iter()
        .filter_map(|condition| condition["should"].as_array())
        .all(|should| {
            should.iter().any(|condition| {
                if let Some(key) = condition["is_empty"]["key"].as_str() {
                    return payload.get(key).is_none_or(Value::is_null);
                }
                let key = condition["key"].as_str().unwrap();
                let range = &condition["range"];
                payload[key].as_u64().is_some_and(|value| {
                    range["lte"].as_u64().is_none_or(|bound| value <= bound)
                        && range["gt"].as_u64().is_none_or(|bound| value > bound)
                })
            })
        })
}

fn cosine(left: &[f64], right: &[f64]) -> f64 {
    let dot: f64 = left.iter().zip(right).map(|(a, b)| a * b).sum();
    let norm = |values: &[f64]| values.iter().map(|value| value * value).sum::<f64>().sqrt();
    dot / (norm(left) * norm(right))
}

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_f64().unwrap())
        .collect()
}

/// `/points/search/batch` restricted by `has_id`, ranked by cosine.
async fn search_batch(State(state): State<Shared>, Json(body): Json<Value>) -> Json<Value> {
    let mut state = state.lock().unwrap();
    state.recorded.batches.push(body.clone());
    let mut results = Vec::new();
    for search in body["searches"].as_array().unwrap() {
        let query = floats(&search["vector"]);
        let allowed: Vec<&str> = search["filter"]["must"][0]["has_id"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap())
            .collect();
        let limit = search["limit"].as_u64().unwrap() as usize;
        let mut hits: Vec<(f64, Value)> = state
            .points
            .iter()
            .filter(|point| allowed.contains(&point["id"].as_str().unwrap()))
            .map(|point| {
                let score = cosine(&query, &floats(&point["vector"]));
                let mut hit = point.clone();
                hit["score"] = json!(score);
                (score, hit)
            })
            .collect();
        hits.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        hits.truncate(limit);
        results.push(Value::Array(hits.into_iter().map(|(_, hit)| hit).collect()));
    }
    Json(json!({ "result": results, "status": "ok", "time": 0.0 }))
}

async fn scroll(State(state): State<Shared>, Json(body): Json<Value>) -> Json<Value> {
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

/// `POST /points`: the points of the listed physical ids. The mock derives each
/// stored point's id from its payload the way the store does.
async fn retrieve(State(state): State<Shared>, Json(body): Json<Value>) -> Json<Value> {
    let mut state = state.lock().unwrap();
    state.recorded.retrievals.push(body.clone());
    let ids: Vec<&str> = body["ids"]
        .as_array()
        .map(|ids| ids.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let points: Vec<Value> = state
        .points
        .iter()
        .filter(|point| {
            let payload = &point["payload"];
            match (payload["kind"].as_str(), payload["id"].as_str()) {
                (Some(kind), Some(id)) => ids.contains(&point_uuid(kind, id).as_str()),
                _ => false,
            }
        })
        .cloned()
        .collect();
    Json(json!({ "result": points, "status": "ok" }))
}

struct Mock {
    address: String,
    runtime: tokio::runtime::Runtime,
    handle: tokio::task::JoinHandle<()>,
    state: Shared,
}

impl Mock {
    fn start(points: Vec<Value>) -> Self {
        Self::start_with(points, None)
    }

    fn start_with(points: Vec<Value>, candidates: Option<Vec<Value>>) -> Self {
        let state: Shared = Arc::new(Mutex::new(MockState {
            recorded: Recorded::default(),
            points,
            candidates,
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
                .route("/collections/{collection}/points", post(retrieve))
                .route(
                    "/collections/{collection}/points/search/batch",
                    post(search_batch),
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

    // The 2022 edition is not in force yet on this date. These points have no
    // window in their payload (written before it existed), so both editions
    // come back and the local filter keeps one.
    let query = [1.0f32, 0.0];
    let retrieval_query = RetrievalQuery {
        query_vector: Some(query.to_vec()),
        ..Default::default()
    };
    let snapshot = workspace
        .ann_snapshot(
            Date::parse("2021-06-01").unwrap(),
            0.0,
            &RetrievalOptions::default(),
            &retrieval_query,
            2,
        )
        .unwrap();
    let hits = snapshot.chunks.query(&query, 10);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].payload.id, ids[0]);
    assert!(snapshot.entities.is_empty());
    assert!(snapshot.relations.is_empty());

    let recorded = mock.state.lock().unwrap();
    assert_eq!(recorded.recorded.scrolls, 0);
    assert_eq!(
        recorded.recorded.retrievals.len(),
        1,
        "only the surviving vectors are read, by id"
    );
    let asked = &recorded.recorded.retrievals[0];
    assert_eq!(asked["ids"], json!([point_uuid("chunk", &ids[0])]));
    assert!(
        asked.get("filter").is_none(),
        "a lookup by point id carries no payload filter"
    );
    assert_eq!(
        recorded.recorded.searches.len(),
        3,
        "one search per kind, so chunks cannot crowd out entities and relations"
    );
    assert!(recorded
        .recorded
        .collections
        .iter()
        .all(|name| name == collection));
    let mut kinds = Vec::new();
    for body in &recorded.recorded.searches {
        // The search asks for a multiple of the limit so the local date filter
        // still leaves roughly `limit` candidates.
        assert_eq!(body["limit"], json!(8));
        assert_eq!(
            body["params"]["hnsw_ef"],
            json!(16),
            "a beam wider than the limit"
        );
        assert_eq!(
            body["params"]["acorn"],
            json!({ "enable": true }),
            "a date-filtered search explores past excluded points"
        );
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
            3,
            "the kind and the two window ends; neither the workspace marker nor the \
             corpus-sized visible-id filter"
        );
        assert_eq!(must[0]["key"], "kind");
        assert_eq!(must[1]["should"][1]["range"]["lte"], json!(20210601));
        assert_eq!(must[2]["should"][1]["range"]["gt"], json!(20210601));
        kinds.push(must[0]["match"]["value"].as_str().unwrap().to_string());
    }
    kinds.sort();
    assert_eq!(kinds, ["chunk", "entity", "relation"]);
    drop(recorded);

    drop(workspace);
    drop(mock);
    let _ = fs::remove_dir_all(root);
}

/// The closest points of a past date can all be later editions. Without a
/// window in the payload they fill the over-fetch and the local filter leaves
/// nothing; with it Qdrant skips them and the edition in force is found.
#[test]
fn ann_past_date_is_filtered_in_qdrant_not_after_the_fetch() {
    let collection = "rustrag_ann_window";
    let (root, ids) = seeded_workspace("window", collection);
    let date = Date::parse("2021-06-01").unwrap();
    let query = [1.0f32, 0.0];
    let retrieval_query = RetrievalQuery {
        query_vector: Some(query.to_vec()),
        ..Default::default()
    };
    let points = |with_window: bool| -> Vec<Value> {
        // Later edition: six chunks closer to the query than the old one.
        let mut points: Vec<Value> = (0..6u64)
            .map(|index| {
                let mut later = point(&format!("chunk-later-{index}"), 10 + index, [1.0, 0.01]);
                if with_window {
                    later["payload"]["valid_from"] = json!(20220101);
                    later["payload"]["valid_to"] = json!(99_999_999);
                }
                later
            })
            .collect();
        let mut old = point(&ids[0], 0, [0.6, 0.8]);
        if with_window {
            old["payload"]["valid_from"] = json!(20200101);
            old["payload"]["valid_to"] = json!(20220101);
        }
        points.push(old);
        points
    };
    let chunk_ids = |points: Vec<Value>| -> Vec<String> {
        let mock = Mock::start(points);
        let config = VectorStoreConfig::new(&mock.address)
            .with_collection(collection)
            .with_ann(true)
            .with_ann_limit(1);
        let workspace = Workspace::open_with_vectors(&root, Some(&config)).unwrap();
        let snapshot = workspace
            .ann_snapshot(date, 0.0, &RetrievalOptions::default(), &retrieval_query, 1)
            .unwrap();
        snapshot
            .chunks
            .query(&query, 10)
            .into_iter()
            .map(|hit| hit.payload.id.clone())
            .collect()
    };
    assert!(
        chunk_ids(points(false)).is_empty(),
        "without a window the later edition fills the over-fetch"
    );
    assert_eq!(chunk_ids(points(true)), [ids[0].clone()]);
    let _ = fs::remove_dir_all(root);
}

/// Qdrant point id of a logical id, as the store derives it.
fn point_uuid(kind: &str, id: &str) -> String {
    let hash = rustrag::ids::md5_hex(format!("{kind}:{id}").as_bytes());
    format!(
        "{}-{}-{}-{}-{}",
        &hash[0..8],
        &hash[8..12],
        &hash[12..16],
        &hash[16..20],
        &hash[20..32]
    )
}

const RELATED: usize = 24;

/// A workspace whose only candidate entity mentions `RELATED` chunks; the
/// last chunk is the closest to the query `[1, 0]`, the first the farthest.
fn hub_workspace(label: &str, collection: &str) -> (PathBuf, Vec<String>, Vec<Value>) {
    let root = temp_root(label);
    let mut workspace = Workspace::create(&root).unwrap();
    for index in 0..RELATED {
        index_document(
            &mut workspace,
            &format!("Раздел {index}. Требования к арматурной стали класса A{index}."),
            &format!("doc-{index}.txt"),
            DocumentMeta::default(),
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
    assert_eq!(ids.len(), RELATED, "expected one chunk per document");
    workspace
        .add_records(
            vec![StoredEntity {
                name: "арматурная сталь".into(),
                entity_type: "material".into(),
                source_ids: ids.clone(),
                window: Window::default(),
                ..StoredEntity::default()
            }],
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
    workspace.save().unwrap();
    drop(workspace);

    let meta_path = root.join("meta.json");
    let mut meta: Value = serde_json::from_str(&fs::read_to_string(&meta_path).unwrap()).unwrap();
    meta["vector_store"] = json!("qdrant");
    meta["vector_collection"] = json!(collection);
    fs::write(&meta_path, serde_json::to_vec_pretty(&meta).unwrap()).unwrap();

    let mut points = vec![json!({
        "id": point_uuid("entity", "арматурная сталь"),
        "score": 1.0,
        "payload": { "rustrag": true, "id": "арматурная сталь", "kind": "entity", "ord": 0 },
        "vector": [1.0, 0.0],
    })];
    for (index, id) in ids.iter().enumerate() {
        let rank = (index + 1) as f64;
        points.push(json!({
            "id": point_uuid("chunk", id),
            "payload": { "rustrag": true, "id": id, "kind": "chunk", "ord": index + 1 },
            "vector": [rank, (RELATED + 1) as f64 - rank],
        }));
    }
    (root, ids, points)
}

#[test]
fn ann_related_chunks_follow_similarity_not_id_order() {
    let collection = "rustrag_ann_related";
    let (root, ids, points) = hub_workspace("related", collection);
    // Qdrant returns the entity only: every related chunk must come from the
    // restricted search, not from the candidate list.
    let candidates = vec![points[0].clone()];
    let mock = Mock::start_with(points, Some(candidates));
    let config = VectorStoreConfig::new(&mock.address)
        .with_collection(collection)
        .with_ann(true)
        .with_ann_limit(4);
    let workspace = Workspace::open_with_vectors(&root, Some(&config)).unwrap();

    let options = RetrievalOptions {
        mode: RetrievalMode::Local,
        top_k: 5,
        related_chunk_number: 1,
        pick: ChunkPick::Vector,
        ..Default::default()
    };
    let query = RetrievalQuery {
        low_keywords: "арматурная сталь".into(),
        low_vector: Some(vec![1.0, 0.0]),
        query_vector: Some(vec![1.0, 0.0]),
        ..Default::default()
    };
    let as_of = Date::parse("2024-01-01").unwrap();
    let snapshot = workspace
        .ann_snapshot(as_of, 0.0, &options, &query, 4)
        .unwrap();
    let result = workspace.retrieve_snapshot(&snapshot, &options, &query);
    assert_eq!(result.entities.len(), 1);
    let chosen: Vec<&str> = result
        .chunks
        .iter()
        .map(|item| item.chunk.id.as_str())
        .collect();
    // One group, quota 1: the exact VECTOR pick is the most similar chunk,
    // not the lexicographically first id and not a weighted fallback.
    assert_eq!(chosen, vec![ids[RELATED - 1].as_str()]);
    assert!(!result.chunks[0].chunk.content.is_empty());

    let recorded = mock.state.lock().unwrap();
    assert_eq!(recorded.recorded.batches.len(), 1);
    let search = &recorded.recorded.batches[0]["searches"][0];
    assert_eq!(
        search["filter"]["must"][0]["has_id"]
            .as_array()
            .unwrap()
            .len(),
        RELATED
    );
    assert_eq!(search["params"]["exact"], json!(true));
    // The quota plus the tie margin, not every related chunk.
    assert_eq!(search["limit"], json!(17));
    drop(recorded);
    drop(workspace);
    drop(mock);
    let _ = fs::remove_dir_all(root);
}

/// Chunk ids in an ANN snapshot built from chunk candidates only.
fn ann_chunk_ids(label: &str, limit: usize, query: RetrievalQuery) -> (Vec<String>, Vec<String>) {
    let collection = format!("rustrag_ann_{label}");
    let (root, ids, points) = hub_workspace(label, &collection);
    // Chunk points only: the closest chunks to `[1, 0]` are the newest.
    let candidates = points[1..].to_vec();
    let mock = Mock::start_with(points, Some(candidates));
    let config = VectorStoreConfig::new(&mock.address)
        .with_collection(&collection)
        .with_ann(true)
        .with_ann_limit(limit);
    let workspace = Workspace::open_with_vectors(&root, Some(&config)).unwrap();
    let options = RetrievalOptions {
        mode: RetrievalMode::Naive,
        ..Default::default()
    };
    let snapshot = workspace
        .ann_snapshot(
            Date::parse("2024-01-01").unwrap(),
            0.0,
            &options,
            &query,
            limit,
        )
        .unwrap();
    let mut found: Vec<String> = snapshot
        .chunks
        .query(&[1.0, 0.0], 100)
        .into_iter()
        .map(|hit| hit.payload.id.clone())
        .collect();
    found.sort();
    drop(workspace);
    drop(mock);
    let _ = fs::remove_dir_all(root);
    (found, ids)
}

#[test]
fn ann_candidates_keep_the_closest_points_not_the_oldest() {
    // Limit 4 asks Qdrant for 16 of 24 chunks; the snapshot must keep the
    // four best-scored (newest) ones, not the four lowest `ord` of the 16.
    let query = RetrievalQuery {
        query_vector: Some(vec![1.0, 0.0]),
        ..Default::default()
    };
    let (found, ids) = ann_chunk_ids("closest", 4, query);
    let mut expected: Vec<String> = ids[RELATED - 4..].to_vec();
    expected.sort();
    assert_eq!(found, expected);
}

#[test]
fn ann_candidates_take_the_best_score_over_query_vectors() {
    // `[0, 1]` is closest to the oldest chunk, `[1, 0]` to the newest; with
    // limit 2 each vector contributes its best point.
    let query = RetrievalQuery {
        low_vector: Some(vec![0.0, 1.0]),
        query_vector: Some(vec![1.0, 0.0]),
        ..Default::default()
    };
    let (found, ids) = ann_chunk_ids("maxscore", 2, query);
    let mut expected = vec![ids[0].clone(), ids[RELATED - 1].clone()];
    expected.sort();
    assert_eq!(found, expected);
}

#[test]
fn ann_weighted_pick_attaches_payloads_without_vector_fetch() {
    let collection = "rustrag_ann_weighted";
    let (root, ids, points) = hub_workspace("weighted", collection);
    let candidates = vec![points[0].clone()];
    let mock = Mock::start_with(points, Some(candidates));
    let config = VectorStoreConfig::new(&mock.address)
        .with_collection(collection)
        .with_ann(true)
        .with_ann_limit(4);
    let workspace = Workspace::open_with_vectors(&root, Some(&config)).unwrap();

    let options = RetrievalOptions {
        mode: RetrievalMode::Local,
        top_k: 5,
        related_chunk_number: 2,
        pick: ChunkPick::Weighted,
        ..Default::default()
    };
    let query = RetrievalQuery {
        low_keywords: "арматурная сталь".into(),
        low_vector: Some(vec![1.0, 0.0]),
        query_vector: Some(vec![1.0, 0.0]),
        ..Default::default()
    };
    let as_of = Date::parse("2024-01-01").unwrap();
    let snapshot = workspace
        .ann_snapshot(as_of, 0.0, &options, &query, 4)
        .unwrap();
    let result = workspace.retrieve_snapshot(&snapshot, &options, &query);
    let chosen: Vec<&str> = result
        .chunks
        .iter()
        .map(|item| item.chunk.id.as_str())
        .collect();
    // Weighted polling takes the group head in graph order, exactly like the
    // exact path; the texts come from the workspace records.
    assert_eq!(chosen, vec![ids[0].as_str(), ids[1].as_str()]);
    assert!(result
        .chunks
        .iter()
        .all(|item| !item.chunk.content.is_empty()));
    assert!(mock.state.lock().unwrap().recorded.batches.is_empty());
    drop(workspace);
    drop(mock);
    let _ = fs::remove_dir_all(root);
}
