//! Migration from the source's Qdrant vector stores.
//!
//! Needs a live Qdrant with the REST API and is skipped when
//! `RUSTRAG_TEST_QDRANT_URL` is unset:
//!
//! ```text
//! docker run -d --rm --name rustrag-qdrant -p 56333:6333 qdrant/qdrant:latest
//! $env:RUSTRAG_TEST_QDRANT_URL = "http://127.0.0.1:56333"
//! cargo test --offline --test qdrant
//! ```
//!
//! Every run creates uniquely suffixed `lightrag_vdb_*` collections, seeds
//! points for two workspaces and deletes the collections afterwards.

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use rustrag::store::records::VectorKind;
use rustrag::store::Workspace;
use rustrag::{migrate_qdrant, Analyzer, Lemmatizer, MigrateOptions, QdrantSource};
use serde_json::{json, Value};

fn temp_root(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "rustrag-qdrant-{}-{name}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&path).unwrap();
    path
}

fn analyzer() -> Analyzer {
    Analyzer::new(Lemmatizer::new(None))
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

async fn request(
    http: &reqwest::Client,
    base: &str,
    method: reqwest::Method,
    path: &str,
    body: Option<Value>,
) -> Value {
    let mut request = http.request(method, format!("{base}{path}"));
    if let Some(body) = body {
        request = request.json(&body);
    }
    let response = request.send().await.expect("qdrant request");
    let status = response.status();
    let text = response.text().await.expect("qdrant body");
    assert!(
        status.is_success(),
        "qdrant {path} returned {status}: {text}"
    );
    serde_json::from_str(&text).unwrap()
}

async fn seed(base: &str, suffix: &str) {
    let http = reqwest::Client::new();
    for namespace in ["chunks", "entities", "relationships"] {
        request(
            &http,
            base,
            reqwest::Method::PUT,
            &format!("/collections/lightrag_vdb_{namespace}_{suffix}"),
            Some(json!({"vectors": {"size": 4, "distance": "Cosine"}})),
        )
        .await;
    }

    let chunks = json!({"points": [
        {
            "id": "00000000-0000-4000-8000-000000000001",
            "vector": [0.1, 0.2, 0.3, 0.4],
            "payload": {
                "id": "chunk-q1", "workspace_id": "demo",
                "content": "Должник ООО «Ромашка» не исполнил обязательство.",
                "full_doc_id": "doc-q", "file_path": "acts/qdrant.txt"
            }
        },
        {
            "id": "00000000-0000-4000-8000-000000000002",
            "vector": [0.4, 0.3, 0.2, 0.1],
            "payload": {
                "id": "chunk-q2", "workspace_id": "demo",
                "content": "Суд взыскал неустойку по статье 395 ГК РФ.",
                "full_doc_id": "doc-q", "file_path": "acts/qdrant.txt"
            }
        },
        {
            "id": "00000000-0000-4000-8000-000000000003",
            "vector": [0.9, 0.9, 0.9, 0.9],
            "payload": {
                "id": "chunk-other", "workspace_id": "other",
                "content": "Чужой workspace.", "full_doc_id": "doc-other",
                "file_path": "other.txt"
            }
        }
    ]});
    request(
        &http,
        base,
        reqwest::Method::PUT,
        &format!("/collections/lightrag_vdb_chunks_{suffix}/points?wait=true"),
        Some(chunks),
    )
    .await;

    let entities = json!({"points": [
        {
            "id": "00000000-0000-4000-8000-000000000011",
            "vector": [0.1, 0.1, 0.1, 0.1],
            "payload": {
                "id": "ent-1", "workspace_id": "demo",
                "entity_name": "ООО «Ромашка»",
                "content": "ООО «Ромашка»\nорганизация-должник",
                "source_id": "chunk-q1", "file_path": "acts/qdrant.txt"
            }
        },
        {
            "id": "00000000-0000-4000-8000-000000000012",
            "vector": [0.2, 0.2, 0.2, 0.2],
            "payload": {
                "id": "ent-2", "workspace_id": "demo",
                "entity_name": "ИП Иванов",
                "content": "ИП Иванов\nкредитор",
                "source_id": "chunk-q2", "file_path": "acts/qdrant.txt"
            }
        },
        {
            "id": "00000000-0000-4000-8000-000000000013",
            "vector": [0.8, 0.8, 0.8, 0.8],
            "payload": {
                "id": "ent-other", "workspace_id": "other",
                "entity_name": "Чужой",
                "content": "Чужой\nне импортируется",
                "source_id": "chunk-other", "file_path": "other.txt"
            }
        }
    ]});
    request(
        &http,
        base,
        reqwest::Method::PUT,
        &format!("/collections/lightrag_vdb_entities_{suffix}/points?wait=true"),
        Some(entities),
    )
    .await;

    // Endpoints are stored reversed on purpose: the importer must sort them.
    let relations = json!({"points": [
        {
            "id": "00000000-0000-4000-8000-000000000021",
            "vector": [0.5, 0.5, 0.5, 0.5],
            "payload": {
                "id": "rel-1", "workspace_id": "demo",
                "src_id": "ООО «Ромашка»", "tgt_id": "ИП Иванов",
                "content": "долг\tООО «Ромашка»\nИП Иванов\nобязательство нарушено",
                "source_id": "chunk-q1<SEP>chunk-q2",
                "file_path": "acts/qdrant.txt"
            }
        }
    ]});
    request(
        &http,
        base,
        reqwest::Method::PUT,
        &format!("/collections/lightrag_vdb_relationships_{suffix}/points?wait=true"),
        Some(relations),
    )
    .await;
}

async fn drop_collections(base: &str, suffix: &str) {
    let http = reqwest::Client::new();
    for namespace in ["chunks", "entities", "relationships"] {
        let _ = http
            .delete(format!(
                "{base}/collections/lightrag_vdb_{namespace}_{suffix}"
            ))
            .send()
            .await;
    }
}

#[test]
fn migrates_a_source_qdrant_deployment() {
    let Ok(base) = std::env::var("RUSTRAG_TEST_QDRANT_URL") else {
        eprintln!("skipping: set RUSTRAG_TEST_QDRANT_URL to a Qdrant REST endpoint");
        return;
    };
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let suffix = format!("rustrag_{}_{nanos}", std::process::id());
    let runtime = runtime();
    runtime.block_on(seed(&base, &suffix));
    let root = temp_root("workspace");

    let mut source = QdrantSource::new(base.clone());
    source.workspace = Some("demo".to_string());
    source.collection_suffix = Some(suffix.clone());
    source.timeout_secs = 10;

    let report = migrate_qdrant(&source, &root, &analyzer(), &MigrateOptions::default()).unwrap();
    assert_eq!(report.documents, 1, "{report:?}");
    assert_eq!(report.chunks, 2, "{report:?}");
    assert_eq!(report.entities, 2, "{report:?}");
    assert_eq!(report.relations, 1, "{report:?}");
    assert_eq!(report.vectors.chunk, 2, "{report:?}");
    assert_eq!(report.vectors.entity, 2, "{report:?}");
    assert_eq!(report.vectors.relation, 1, "{report:?}");
    assert!(
        report
            .warnings
            .iter()
            .any(|warning| warning.contains("rebuilt from chunk payloads")),
        "{report:?}"
    );

    let workspace = Workspace::open(&root).unwrap();
    assert_eq!(workspace.documents().len(), 1);
    let document = &workspace.documents()[0];
    assert_eq!(document.id, "doc-q");
    assert_eq!(document.source, "acts/qdrant.txt");
    assert_eq!(workspace.chunks().len(), 2);

    let entity = workspace
        .entities()
        .iter()
        .find(|entity| entity.name == "ООО «Ромашка»")
        .expect("entity");
    assert_eq!(entity.description, "организация-должник");
    assert_eq!(entity.entity_type, "UNKNOWN");
    assert_eq!(entity.document_id.as_deref(), Some("doc-q"));

    let relation = workspace.relations().first().expect("relation");
    assert_eq!(relation.src, "ИП Иванов");
    assert_eq!(relation.tgt, "ООО «Ромашка»");
    assert_eq!(relation.keywords, "долг");
    assert_eq!(relation.description, "обязательство нарушено");
    assert_eq!(relation.weight, 2.0);

    let kinds: Vec<VectorKind> = workspace
        .vectors()
        .iter()
        .map(|vector| vector.kind)
        .collect();
    assert_eq!(
        kinds
            .iter()
            .filter(|kind| **kind == VectorKind::Chunk)
            .count(),
        2
    );
    assert_eq!(
        kinds
            .iter()
            .filter(|kind| **kind == VectorKind::Entity)
            .count(),
        2
    );
    assert_eq!(
        kinds
            .iter()
            .filter(|kind| **kind == VectorKind::Relation)
            .count(),
        1
    );

    let hits = workspace.search_terms_all_dates(&["неустойку".to_string()], 5);
    assert_eq!(hits.len(), 1, "{hits:?}");
    assert_eq!(hits[0].chunk.id, "chunk-q2");

    runtime.block_on(drop_collections(&base, &suffix));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn names_the_missing_collection_suffix() {
    let Ok(base) = std::env::var("RUSTRAG_TEST_QDRANT_URL") else {
        eprintln!("skipping: set RUSTRAG_TEST_QDRANT_URL to a Qdrant REST endpoint");
        return;
    };
    let root = temp_root("missing");
    let mut source = QdrantSource::new(base);
    source.collection_suffix = Some("does_not_exist_rustrag".to_string());
    let error = migrate_qdrant(&source, &root, &analyzer(), &MigrateOptions::default())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("does_not_exist_rustrag"),
        "unexpected error: {error}"
    );
    let _ = fs::remove_dir_all(root);
}
