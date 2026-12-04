//! Qdrant-backed vector storage.
//!
//! Skipped unless a Qdrant server and (for the PostgreSQL combination) a
//! PostgreSQL server are configured:
//!
//! ```text
//! docker run -d --rm --name rustrag-qdrant -p 56333:6333 qdrant/qdrant:latest
//! docker run -d --rm --name rustrag-pg -e POSTGRES_PASSWORD=rustrag -p 55432:5432 \
//!   pgvector/pgvector:pg18
//! $env:RUSTRAG_TEST_QDRANT_URL = "http://127.0.0.1:56333"
//! $env:RUSTRAG_TEST_PG_URL = "postgres://postgres:rustrag@127.0.0.1:55432/postgres"
//! cargo test --offline --test qdrant_store
//! ```
//!
//! Every run uses a unique collection (and schema for the PostgreSQL case) and
//! removes it afterwards.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use rustrag::edition::{Date, DocumentMeta};
use rustrag::store::records::{VectorKind, VectorRecord};
use rustrag::store::{index_document, IndexOptions, StoreConfigs, VectorStoreConfig, Workspace};
use rustrag::{Analyzer, Lemmatizer, RetrievalMode, RetrievalOptions, RetrievalQuery};
use sqlx::postgres::PgPoolOptions;
use sqlx::Row;

fn qdrant_url() -> Option<String> {
    std::env::var("RUSTRAG_TEST_QDRANT_URL").ok()
}

fn database() -> Option<String> {
    std::env::var("RUSTRAG_TEST_PG_URL").ok()
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

fn unique(prefix: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    format!("{prefix}_{}_{}", std::process::id(), nanos)
}

fn temp_root(label: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("rustrag-qdrant-{}-{label}", unique("ws")));
    std::fs::create_dir_all(&root).unwrap();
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

fn config(url: &str, collection: &str) -> VectorStoreConfig {
    VectorStoreConfig::new(url).with_collection(collection)
}

/// Physical point id and Qdrant version of every point in the collection.
///
/// Qdrant does not return `version` from a scroll, but it does from a search.
/// A search with a large limit against a fixed probe vector returns every point,
/// so two equal maps prove that a save did not touch the collection.
fn point_versions(url: &str, collection: &str) -> Vec<(String, u64)> {
    runtime().block_on(async {
        let http = reqwest::Client::new();
        let response = http
            .post(format!("{url}/collections/{collection}/points/search"))
            .json(&serde_json::json!({
                "vector": [1.0, 0.0, 0.0],
                "limit": 1000,
                "with_payload": false,
                "with_vector": false
            }))
            .send()
            .await
            .expect("qdrant search");
        let status = response.status();
        let text = response.text().await.expect("qdrant body");
        assert!(
            status.is_success(),
            "qdrant search returned {status}: {text}"
        );
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        let mut points: Vec<(String, u64)> = value["result"]
            .as_array()
            .expect("search result")
            .iter()
            .map(|point| {
                (
                    point["id"].as_str().expect("point id").to_string(),
                    point["version"].as_u64().expect("point version"),
                )
            })
            .collect();
        points.sort();
        points
    })
}

fn add_vectors(workspace: &mut Workspace) {
    let chunk = workspace.chunks()[0].id.clone();
    workspace
        .add_records(
            Vec::new(),
            Vec::new(),
            vec![
                VectorRecord {
                    kind: VectorKind::Chunk,
                    id: chunk.clone(),
                    vector: vec![1.0, 0.0, 0.0],
                },
                VectorRecord {
                    kind: VectorKind::Entity,
                    id: "Должник".into(),
                    vector: vec![0.0, 1.0, 0.0],
                },
                VectorRecord {
                    kind: VectorKind::Relation,
                    id: "Должник→Кредитор".into(),
                    vector: vec![0.0, 0.0, 1.0],
                },
            ],
        )
        .unwrap();
}

/// Removes the collection and the temporary directory even on failure.
struct Cleanup {
    config: Option<VectorStoreConfig>,
    collection: String,
    root: Option<PathBuf>,
}

impl Drop for Cleanup {
    fn drop(&mut self) {
        if let Some(config) = &self.config {
            let _ = Workspace::delete_vector_collection(config, &self.collection);
        }
        if let Some(root) = &self.root {
            let _ = std::fs::remove_dir_all(root);
        }
    }
}

#[test]
fn file_workspace_moves_vectors_to_qdrant() {
    let Some(url) = qdrant_url() else {
        return;
    };
    let collection = unique("rustrag_test_file");
    let config = config(&url, &collection);
    let root = temp_root("file");
    let mut cleanup = Cleanup {
        config: Some(config.clone()),
        collection: collection.clone(),
        root: Some(root.clone()),
    };

    let mut workspace = Workspace::create_with_vectors(&root, Some(&config)).unwrap();
    index_document(
        &mut workspace,
        "Должник обязан возместить убытки кредитора.",
        "doc.txt",
        rustrag::edition::DocumentMeta::default(),
        &analyzer(),
        &options(),
    )
    .unwrap();
    add_vectors(&mut workspace);
    workspace.save().unwrap();
    assert!(workspace.is_qdrant());
    assert!(!workspace.data_dir().join("vectors.bin").exists());

    assert!(Workspace::open_with_vectors(&root, None).is_err());
    let reopened = Workspace::open_with_vectors(&root, Some(&config)).unwrap();
    assert_eq!(reopened.vectors().len(), 3);
    assert_eq!(reopened.vectors()[0].vector, vec![1.0, 0.0, 0.0]);
    assert_eq!(reopened.vectors()[1].kind, VectorKind::Entity);
    assert_eq!(reopened.vectors()[2].id, "Должник→Кредитор");
    let analysis = analyzer().analyze("должник убытки", None);
    assert!(!reopened
        .search_bm25(&analysis, 5, Date::parse("2024-01-01").unwrap())
        .is_empty());

    // Deleting the document removes the chunk and its orphaned vectors.
    let id = reopened.documents()[0].id.clone();
    let mut reopened = reopened;
    reopened.remove_documents(&[id]).unwrap();
    reopened.save().unwrap();
    let empty = Workspace::open_with_vectors(&root, Some(&config)).unwrap();
    assert!(empty.documents().is_empty());
    assert!(empty.vectors().is_empty());
    assert!(empty.is_qdrant());

    cleanup.config = None; // `empty` already dropped its store
    cleanup.root = None;
    let _ = std::fs::remove_dir_all(&root);
    assert!(Workspace::delete_vector_collection(&config, &collection).unwrap());
    assert!(!Workspace::delete_vector_collection(&config, &collection).unwrap());
}

#[test]
fn incremental_save_does_not_rewrite_unchanged_points() {
    let Some(url) = qdrant_url() else {
        return;
    };
    let collection = unique("rustrag_test_incremental");
    let config = config(&url, &collection);
    let root = temp_root("incremental");
    let mut cleanup = Cleanup {
        config: Some(config.clone()),
        collection: collection.clone(),
        root: Some(root.clone()),
    };

    let mut workspace = Workspace::create_with_vectors(&root, Some(&config)).unwrap();
    index_document(
        &mut workspace,
        "Должник обязан возместить убытки кредитора.",
        "doc.txt",
        rustrag::edition::DocumentMeta::default(),
        &analyzer(),
        &options(),
    )
    .unwrap();
    add_vectors(&mut workspace);
    workspace.save().unwrap();
    drop(workspace);

    let before = point_versions(&url, &collection);
    assert_eq!(before.len(), 3);

    // An unchanged save must not bump a single point version.
    let unchanged = Workspace::open_with_vectors(&root, Some(&config)).unwrap();
    unchanged.save().unwrap();
    assert_eq!(point_versions(&url, &collection), before);
    drop(unchanged);

    // One changed vector bumps exactly its own version; the other two stay.
    let mut changed = Workspace::open_with_vectors(&root, Some(&config)).unwrap();
    changed
        .add_records(
            Vec::new(),
            Vec::new(),
            vec![VectorRecord {
                kind: VectorKind::Relation,
                id: "Должник→Кредитор".into(),
                vector: vec![0.2, 0.3, 0.5],
            }],
        )
        .unwrap();
    changed.save().unwrap();
    drop(changed);

    let after = point_versions(&url, &collection);
    assert_eq!(after.len(), 3);
    let changed_points: Vec<&(String, u64)> = before
        .iter()
        .filter(|point| !after.contains(point))
        .collect();
    assert_eq!(
        changed_points.len(),
        1,
        "expected exactly one rewritten point: {before:?} -> {after:?}"
    );

    cleanup.config = None;
    cleanup.root = None;
    let _ = std::fs::remove_dir_all(&root);
    let _ = Workspace::delete_vector_collection(&config, &collection);
}

#[test]
fn adopts_an_existing_file_workspace() {
    let Some(url) = qdrant_url() else {
        return;
    };
    let collection = unique("rustrag_test_adopt");
    let config = config(&url, &collection);
    let root = temp_root("adopt");
    let mut cleanup = Cleanup {
        config: Some(config.clone()),
        collection: collection.clone(),
        root: Some(root.clone()),
    };

    let mut plain = Workspace::create(&root).unwrap();
    index_document(
        &mut plain,
        "Арендатор вправе расторгнуть договор при неустойке.",
        "rent.txt",
        rustrag::edition::DocumentMeta::default(),
        &analyzer(),
        &options(),
    )
    .unwrap();
    add_vectors(&mut plain);
    plain.save().unwrap();
    assert!(plain.data_dir().join("vectors.bin").exists());

    let adopted = Workspace::open_with_vectors(&root, Some(&config)).unwrap();
    assert_eq!(adopted.vectors().len(), 3);
    adopted.save().unwrap();
    assert!(!adopted.data_dir().join("vectors.bin").exists());

    let reopened = Workspace::open_with_vectors(&root, Some(&config)).unwrap();
    assert_eq!(reopened.vectors(), plain.vectors());
    assert!(Workspace::open_with_vectors(&root, None).is_err());

    cleanup.config = None;
    cleanup.root = None;
    let _ = std::fs::remove_dir_all(&root);
    let _ = Workspace::delete_vector_collection(&config, &collection);
}

#[test]
fn delete_removes_the_workspace_and_its_collection() {
    let Some(url) = qdrant_url() else {
        return;
    };
    let collection = unique("rustrag_test_delete");
    let config = config(&url, &collection);
    let root = temp_root("delete");
    let mut cleanup = Cleanup {
        config: Some(config.clone()),
        collection: collection.clone(),
        root: Some(root.clone()),
    };

    let mut workspace = Workspace::create_with_vectors(&root, Some(&config)).unwrap();
    index_document(
        &mut workspace,
        "Должник обязан возместить убытки кредитора.",
        "doc.txt",
        rustrag::edition::DocumentMeta::default(),
        &analyzer(),
        &options(),
    )
    .unwrap();
    add_vectors(&mut workspace);
    workspace.save().unwrap();
    drop(workspace);

    // Without the Qdrant configuration the directory must survive.
    assert!(Workspace::delete_with_stores(&root, StoreConfigs::default()).is_err());
    assert!(root.exists());

    let report = Workspace::delete_with_stores(
        &root,
        StoreConfigs {
            vectors: Some(&config),
            graph: None,
        },
    )
    .unwrap();
    assert!(report.removed);
    assert_eq!(
        report.vector_collection.as_deref(),
        Some(collection.as_str())
    );
    assert!(!root.exists());
    assert!(!Workspace::delete_vector_collection(&config, &collection).unwrap());

    cleanup.config = None;
    cleanup.root = None;
}

#[test]
fn postgres_workspace_uses_qdrant() {
    let (Some(url), Some(database)) = (qdrant_url(), database()) else {
        return;
    };
    let schema = unique("rustrag_store");
    let pg_url = {
        let separator = if database.contains('?') { '&' } else { '?' };
        format!("{database}{separator}options=-csearch_path%3D{schema}")
    };
    runtime().block_on(async {
        let pool = PgPoolOptions::new().connect(&database).await.unwrap();
        sqlx::query(&format!("CREATE SCHEMA \"{schema}\""))
            .execute(&pool)
            .await
            .unwrap();
    });
    let collection = unique("rustrag_test_pg");
    let config = config(&url, &collection);
    let _cleanup = PgCleanup {
        database: database.clone(),
        schema: schema.clone(),
        config: Some(config.clone()),
        collection: collection.clone(),
    };

    let mut workspace =
        Workspace::create_postgres_with_vectors(&pg_url, "legal", Some(&config)).unwrap();
    index_document(
        &mut workspace,
        "Должник обязан возместить убытки кредитора.",
        "doc.txt",
        rustrag::edition::DocumentMeta::default(),
        &analyzer(),
        &options(),
    )
    .unwrap();
    add_vectors(&mut workspace);
    workspace.save().unwrap();

    // Vectors are not duplicated in PostgreSQL.
    let count: i64 = runtime().block_on(async {
        let pool = PgPoolOptions::new().connect(&pg_url).await.unwrap();
        let row = sqlx::query("SELECT count(*) AS rows FROM rustrag_vectors")
            .fetch_one(&pool)
            .await
            .unwrap();
        row.try_get::<i64, _>("rows").unwrap()
    });
    assert_eq!(count, 0);

    assert!(Workspace::open_postgres_with_vectors(&pg_url, "legal", None).is_err());
    let reopened = Workspace::open_postgres_with_vectors(&pg_url, "legal", Some(&config)).unwrap();
    assert_eq!(reopened.vectors().len(), 3);
    assert_eq!(reopened.vectors()[0].vector, vec![1.0, 0.0, 0.0]);
    assert_eq!(reopened.chunks().len(), 1);
    assert!(reopened.is_qdrant());
    assert!(reopened.is_postgres());
}

#[test]
fn postgres_visible_load_filters_qdrant_vectors() {
    let (Some(url), Some(database)) = (qdrant_url(), database()) else {
        return;
    };
    let schema = unique("rustrag_store_visible");
    let pg_url = {
        let separator = if database.contains('?') { '&' } else { '?' };
        format!("{database}{separator}options=-csearch_path%3D{schema}")
    };
    runtime().block_on(async {
        let pool = PgPoolOptions::new().connect(&database).await.unwrap();
        sqlx::query(&format!("CREATE SCHEMA \"{schema}\""))
            .execute(&pool)
            .await
            .unwrap();
    });
    let collection = unique("rustrag_test_visible");
    let config = config(&url, &collection);
    let _cleanup = PgCleanup {
        database: database.clone(),
        schema: schema.clone(),
        config: Some(config.clone()),
        collection: collection.clone(),
    };

    let mut workspace =
        Workspace::create_postgres_with_vectors(&pg_url, "legal", Some(&config)).unwrap();
    for (source, edition, content) in [
        (
            "old.txt",
            "2020-01-01",
            "Должник обязан возместить убытки кредитора.",
        ),
        (
            "new.txt",
            "2022-01-01",
            "Кредитор вправе требовать неустойку с должника.",
        ),
    ] {
        index_document(
            &mut workspace,
            content,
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
    assert_eq!(workspace.chunks().len(), 2);
    let ids: Vec<String> = workspace
        .chunks()
        .iter()
        .map(|chunk| chunk.id.clone())
        .collect();
    workspace
        .add_records(
            Vec::new(),
            Vec::new(),
            vec![
                VectorRecord {
                    kind: VectorKind::Chunk,
                    id: ids[0].clone(),
                    vector: vec![1.0, 0.0, 0.0],
                },
                VectorRecord {
                    kind: VectorKind::Chunk,
                    id: ids[1].clone(),
                    vector: vec![0.0, 1.0, 0.0],
                },
            ],
        )
        .unwrap();
    workspace.save().unwrap();

    let counters = Workspace::postgres_info(&pg_url, "legal").unwrap().unwrap();
    assert_eq!(counters.chunks, 2);
    assert_eq!(counters.vectors, 2, "Qdrant vectors must be counted");

    let visible = Workspace::open_postgres_visible_with_stores(
        &pg_url,
        "legal",
        Date::parse("2021-06-01").unwrap(),
        StoreConfigs {
            vectors: Some(&config),
            graph: None,
        },
    )
    .unwrap();
    assert!(visible.is_read_only());
    assert_eq!(visible.chunks().len(), 1);
    assert_eq!(visible.vectors().len(), 1, "the 2022 vector must not load");
    assert_eq!(visible.vectors()[0].id, ids[0]);
    assert_eq!(visible.vectors()[0].vector, vec![1.0, 0.0, 0.0]);

    // The full load still returns both points, in insertion order.
    let full = Workspace::open_postgres_with_vectors(&pg_url, "legal", Some(&config)).unwrap();
    assert_eq!(full.vectors().len(), 2);
    assert_eq!(full.vectors()[0].id, ids[0]);
    assert_eq!(full.vectors()[1].id, ids[1]);
}

#[test]
fn ann_candidates_match_the_exact_ranking_and_filter_closed_editions() {
    let Some(url) = qdrant_url() else {
        return;
    };
    let collection = unique("rustrag_test_ann");
    let config = config(&url, &collection);
    let root = temp_root("ann");
    let mut cleanup = Cleanup {
        config: Some(config.clone()),
        collection: collection.clone(),
        root: Some(root.clone()),
    };

    let mut workspace = Workspace::create_with_vectors(&root, Some(&config)).unwrap();
    for (source, work, edition, text) in [
        (
            "old.txt",
            Some("договор"),
            Some("2020-01-01"),
            "Должник обязан возместить убытки кредитора в полном объёме.",
        ),
        (
            "new.txt",
            Some("договор"),
            Some("2022-01-01"),
            "Кредитор вправе требовать неустойку с должника по договору.",
        ),
        (
            "third.txt",
            None,
            None,
            "Арендатор вправе расторгнуть договор при неустойке.",
        ),
    ] {
        index_document(
            &mut workspace,
            text,
            source,
            DocumentMeta {
                work: work.map(str::to_string),
                edition: edition.map(|date| Date::parse(date).unwrap()),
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
    assert_eq!(ids.len(), 3, "one chunk per document");
    workspace
        .add_records(
            Vec::new(),
            Vec::new(),
            vec![
                VectorRecord {
                    kind: VectorKind::Chunk,
                    id: ids[0].clone(),
                    vector: vec![1.0, 0.0, 0.0],
                },
                VectorRecord {
                    kind: VectorKind::Chunk,
                    id: ids[1].clone(),
                    vector: vec![0.0, 1.0, 0.0],
                },
                VectorRecord {
                    kind: VectorKind::Chunk,
                    id: ids[2].clone(),
                    vector: vec![0.8, 0.6, 0.0],
                },
            ],
        )
        .unwrap();
    workspace.save().unwrap();
    drop(workspace);

    let as_of = Date::parse("2023-01-01").unwrap();
    let query = [0.9f32, 0.1, 0.0];
    let exact = Workspace::open_with_vectors(&root, Some(&config)).unwrap();
    let exact_snapshot = exact.snapshot(as_of, 0.0);
    let exact_hits = exact_snapshot.chunks.query(&query, 10);
    assert_eq!(
        exact_hits.len(),
        2,
        "the 2020 edition is closed on this date"
    );

    // k >= the visible collection size, so Qdrant returns every candidate and
    // the local reranker must reproduce the exact order.
    let ann_config = config.clone().with_ann(true).with_ann_limit(3);
    let ann = Workspace::open_with_vectors(&root, Some(&ann_config)).unwrap();
    assert!(ann.vectors().is_empty(), "ANN open must not scroll vectors");
    assert_eq!(ann.ann_limit(), Some(3));
    // The retrieval contract is the same: naive mode ranks the same chunks.
    let options = RetrievalOptions {
        mode: RetrievalMode::Naive,
        top_k: 10,
        chunk_top_k: 10,
        ..Default::default()
    };
    let retrieval_query = RetrievalQuery {
        query_vector: Some(query.to_vec()),
        ..Default::default()
    };
    let ann_snapshot = ann
        .ann_snapshot(as_of, 0.0, &options, &retrieval_query, 3)
        .unwrap();
    let ann_hits = ann_snapshot.chunks.query(&query, 10);
    let exact_ids: Vec<&str> = exact_hits
        .iter()
        .map(|hit| hit.payload.id.as_str())
        .collect();
    let ann_ids: Vec<&str> = ann_hits.iter().map(|hit| hit.payload.id.as_str()).collect();
    assert_eq!(ann_ids, exact_ids);
    assert!(!ann_ids.contains(&ids[0].as_str()));

    let exact_result = exact.retrieve(&options, &retrieval_query, as_of, 0.0);
    let ann_result = ann.retrieve_snapshot(&ann_snapshot, &options, &retrieval_query);
    let exact_result_ids: Vec<&str> = exact_result
        .chunks
        .iter()
        .map(|chunk| chunk.chunk.id.as_str())
        .collect();
    let ann_result_ids: Vec<&str> = ann_result
        .chunks
        .iter()
        .map(|chunk| chunk.chunk.id.as_str())
        .collect();
    assert_eq!(ann_result_ids, exact_result_ids);

    drop(ann);
    drop(exact);
    cleanup.config = None;
    cleanup.root = None;
    let _ = std::fs::remove_dir_all(&root);
    let _ = Workspace::delete_vector_collection(&config, &collection);
}

struct PgCleanup {
    database: String,
    schema: String,
    config: Option<VectorStoreConfig>,
    collection: String,
}

impl Drop for PgCleanup {
    fn drop(&mut self) {
        if let Some(config) = &self.config {
            let _ = Workspace::delete_vector_collection(config, &self.collection);
        }
        let database = self.database.clone();
        let schema = self.schema.clone();
        runtime().block_on(async {
            if let Ok(pool) = PgPoolOptions::new().connect(&database).await {
                let _ = sqlx::query(&format!("DROP SCHEMA IF EXISTS \"{schema}\" CASCADE"))
                    .execute(&pool)
                    .await;
            }
        });
    }
}
