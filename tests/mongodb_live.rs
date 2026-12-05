//! MongoDB migration against a live server.
//!
//! Skipped unless `RUSTRAG_TEST_MONGO_URL` points at a MongoDB deployment:
//!
//! ```text
//! docker run -d --rm -p 27017:27017 mongo:7
//! $env:RUSTRAG_TEST_MONGO_URL = "mongodb://127.0.0.1:27017"
//! cargo test --offline --test mongodb_live
//! ```
//!
//! Every test uses its own database (`rustrag_migrate_<pid>_<nanos>`), so a
//! failure cannot collide with a concurrent run, and drops it at the end.
//! Needs `--features migrate-mongodb`.

#![cfg(feature = "migrate-mongodb")]

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use mongodb::bson::{doc, Document};
use mongodb::{Client, Database};

use rustrag::edition::Date;
use rustrag::store::records::{DocStatus, VectorKind};
use rustrag::store::Workspace;
use rustrag::{migrate_mongodb, Analyzer, Lemmatizer, MigrateOptions, MongoSource};

fn temp_root() -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "rustrag-mongodb-live-{}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&root).unwrap();
    root
}

fn analyzer() -> Analyzer {
    Analyzer::new(Lemmatizer::new(None))
}

/// Replaces the URL's path with `database`, keeping its query string.
fn database_url(base: &str, database: &str) -> String {
    let (head, query) = match base.split_once('?') {
        Some((head, query)) => (head, Some(query)),
        None => (base, None),
    };
    let head = head.trim_end_matches('/');
    let scheme_end = head.find("://").map(|index| index + 3).unwrap_or(0);
    let authority_end = head[scheme_end..]
        .find('/')
        .map(|index| scheme_end + index)
        .unwrap_or(head.len());
    let authority = &head[..authority_end];
    let query = match query {
        Some(query) => format!("?{query}&serverSelectionTimeoutMS=3000"),
        None => "?serverSelectionTimeoutMS=3000".to_string(),
    };
    format!("{authority}/{database}{query}")
}

/// A tiny workspace: one document, one chunk, two entities, one relation,
/// one chunk vector, one document-status row and one cache row.
async fn seed(database: &Database) {
    let full_docs = database.collection::<Document>("legal_full_docs");
    full_docs
        .insert_many([doc! {
            "_id": "doc-mongo-1",
            "content": "Должник подлежит ответственности.",
            "file_path": "docs/mongo.txt",
        }])
        .await
        .expect("insert full_docs");

    database
        .collection::<Document>("legal_text_chunks")
        .insert_many([doc! {
            "_id": "chunk-mongo-1",
            "content": "Должник подлежит ответственности.",
            "full_doc_id": "doc-mongo-1",
            "file_path": "docs/mongo.txt",
            "chunk_order_index": 0i32,
            "tokens": 5i32,
        }])
        .await
        .expect("insert text_chunks");

    database
        .collection::<Document>("legal_vdb_chunks")
        .insert_many([doc! {
            "_id": "chunk-mongo-1",
            "content": "Должник подлежит ответственности.",
            "full_doc_id": "doc-mongo-1",
            "file_path": "docs/mongo.txt",
            "embedding": [0.1f64, 0.2, 0.3, 0.4],
        }])
        .await
        .expect("insert vdb_chunks");

    database
        .collection::<Document>("legal_vdb_entities")
        .insert_many([
            doc! {
                "_id": "ent-1",
                "entity_name": "Должник",
                "entity_type": "PERSON",
                "description": "организация-должник",
                "source_id": "chunk-mongo-1",
                "file_path": "docs/mongo.txt",
                "vector": [1.0f64, 0.0, 0.0, 0.0],
            },
            doc! {
                "_id": "ent-2",
                "entity_name": "Кредитор",
                "content": "Кредитор\nтребует исполнения",
                "source_id": "chunk-mongo-1",
                "file_path": "docs/mongo.txt",
                "vector": [0.0f64, 1.0, 0.0, 0.0],
            },
        ])
        .await
        .expect("insert vdb_entities");

    database
        .collection::<Document>("legal_vdb_relationships")
        .insert_many([doc! {
            "_id": "rel-1",
            "src_id": "Кредитор",
            "tgt_id": "Должник",
            "source_id": "chunk-mongo-1",
            "content": "долг, обязательство\tКредитор\nДолжник\nтребование кредитора",
            "keywords": "долг, обязательство",
            "description": "требование кредитора",
            "weight": 2.0f64,
            "file_path": "docs/mongo.txt",
            "vector": [0.0f64, 0.0, 1.0, 0.0],
        }])
        .await
        .expect("insert vdb_relationships");

    database
        .collection::<Document>("legal_doc_status")
        .insert_many([doc! {
            "_id": "doc-mongo-1",
            "status": "processed",
            "track_id": "track-mongo-1",
            "chunks_list": ["chunk-mongo-1"],
            "chunks_count": 1i32,
            "content_summary": "Должник подлежит",
            "content_length": 30i32,
            "created_at": "2024-01-01T00:00:00+00:00",
            "updated_at": "2024-01-02T00:00:00+00:00",
            "file_path": "docs/mongo.txt",
            "metadata": {},
        }])
        .await
        .expect("insert doc_status");

    database
        .collection::<Document>("legal_llm_response_cache")
        .insert_many([doc! {
            "_id": "mix:extract:mongo",
            "return": "Ответ из MongoDB",
            "create_time": 1_700_000_000i64,
        }])
        .await
        .expect("insert llm_response_cache");

    // A second workspace in the same database: the prefix must keep it out.
    database
        .collection::<Document>("other_full_docs")
        .insert_many([doc! {
            "_id": "doc-other",
            "content": "Чужая рабочая область.",
            "file_path": "docs/other.txt",
        }])
        .await
        .expect("insert other_full_docs");
}

#[test]
fn migrates_a_live_source_workspace() {
    let Some(base) = std::env::var("RUSTRAG_TEST_MONGO_URL").ok() else {
        eprintln!("skipping: RUSTRAG_TEST_MONGO_URL is not set");
        return;
    };
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let database_name = format!("rustrag_migrate_{}_{nanos}", std::process::id());
    let url = database_url(&base, &database_name);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    let database = runtime.block_on(async {
        let client = match Client::with_uri_str(&url).await {
            Ok(client) => client,
            Err(error) => {
                eprintln!("skipping: cannot parse the MongoDB URL: {error}");
                return None;
            }
        };
        let database = client.database(&database_name);
        if let Err(error) = database.list_collection_names().await {
            eprintln!("skipping: MongoDB is not reachable: {error}");
            return None;
        }
        seed(&database).await;
        Some(database)
    });
    let Some(database) = database else {
        return;
    };

    let root = temp_root();
    let workspace_path = root.join("ws");
    let report = migrate_mongodb(
        &MongoSource {
            url: url.clone(),
            workspace: Some("legal".into()),
        },
        &workspace_path,
        &analyzer(),
        &MigrateOptions::default(),
    )
    .expect("migrate the live workspace");
    assert_eq!(report.documents, 1, "{report:?}");
    assert_eq!(report.chunks, 1, "{report:?}");
    assert_eq!(report.entities, 2, "{report:?}");
    assert_eq!(report.relations, 1, "{report:?}");
    assert_eq!(report.vectors.chunk, 1, "{report:?}");
    assert_eq!(report.vectors.entity, 2, "{report:?}");
    assert_eq!(report.vectors.relation, 1, "{report:?}");
    assert_eq!(report.doc_statuses, 1, "{report:?}");
    assert_eq!(report.llm_cache, 1, "{report:?}");

    let workspace = Workspace::open(&workspace_path).expect("open the migrated workspace");
    let info = workspace.info();
    assert_eq!(info.documents, 1);
    assert_eq!(info.chunks, 1);
    assert_eq!(info.entities, 2);
    assert_eq!(info.relations, 1);
    assert_eq!(info.vectors, 4);

    let chunk = workspace
        .chunk("chunk-mongo-1")
        .expect("chunk id is preserved");
    assert_eq!(chunk.document_id, "doc-mongo-1");
    assert_eq!(chunk.file_path, "docs/mongo.txt");
    assert!(!chunk.terms.is_empty(), "BM25 terms are rebuilt");
    assert!(chunk.window.valid_from.is_none());

    let entity = |name: &str| {
        workspace
            .entities()
            .iter()
            .find(|entity| entity.name == name)
            .unwrap_or_else(|| panic!("entity {name}"))
    };
    assert_eq!(entity("Должник").entity_type, "PERSON");
    assert_eq!(entity("Должник").description, "организация-должник");
    assert_eq!(entity("Кредитор").entity_type, "UNKNOWN");
    assert_eq!(entity("Кредитор").description, "требует исполнения");
    assert_eq!(entity("Кредитор").source_ids, ["chunk-mongo-1"]);

    let relation = &workspace.relations()[0];
    assert_eq!(relation.src, "Должник", "endpoints are sorted");
    assert_eq!(relation.tgt, "Кредитор");
    assert_eq!(relation.weight, 2.0);
    assert_eq!(relation.keywords, "долг, обязательство");
    assert_eq!(relation.description, "требование кредитора");

    for vector in workspace.vectors() {
        assert_eq!(vector.vector.len(), 4, "one dimension is kept");
        match vector.kind {
            VectorKind::Chunk => assert_eq!(vector.id, "chunk-mongo-1"),
            VectorKind::Entity => assert!(
                vector.id == "Должник" || vector.id == "Кредитор",
                "{}",
                vector.id
            ),
            VectorKind::Relation => assert_eq!(vector.id, "Должник→Кредитор"),
        }
    }

    let status = workspace
        .doc_status("doc-mongo-1")
        .expect("document status is imported");
    assert_eq!(status.status, DocStatus::Processed);
    assert_eq!(status.track_id, "track-mongo-1");
    assert_eq!(status.chunks_count, 1);
    assert_eq!(
        workspace.llm_cache_get("mix:extract:mongo"),
        Some("Ответ из MongoDB"),
        "cache keys stay verbatim"
    );

    let hits = workspace.search_bm25(
        &analyzer().analyze("ответственности", None),
        5,
        Date::parse("2026-01-01").unwrap(),
    );
    assert_eq!(hits.len(), 1);
    drop(workspace);

    runtime.block_on(async {
        let _ = database.drop().await;
    });
    let _ = std::fs::remove_dir_all(&root);
}
