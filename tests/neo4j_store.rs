//! Neo4j graph storage.
//!
//! The test runs against a local HTTP mock that implements the transactional
//! endpoint used by the store. A live Neo4j server is not required; the mock
//! stores the entity/relation parameters and replays them for load queries.
//!
//! The PostgreSQL combination additionally needs `RUSTRAG_TEST_PG_URL`; it is
//! skipped without it.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::routing::post;
use axum::{Json, Router};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use serde_json::{json, Value};
use sqlx::postgres::PgPoolOptions;
use sqlx::Row;

use rustrag::edition::{Date, DocumentMeta};
use rustrag::store::records::{StoredEntity, StoredRelation, Window};
use rustrag::store::{index_document, GraphStoreConfig, IndexOptions, StoreConfigs, Workspace};
use rustrag::{Analyzer, Lemmatizer};

#[derive(Default)]
struct Graph {
    entities: Vec<Value>,
    relations: Vec<Value>,
    /// Mutating statements that carried rows; a no-op save sends none.
    writes: usize,
}

type Shared = Arc<Mutex<Graph>>;

fn qdrant_style_config(url: &str) -> GraphStoreConfig {
    GraphStoreConfig::new(url).with_credentials(Some("neo4j".into()), Some("secret".into()))
}

async fn tx(
    State(state): State<Shared>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Json<Value>, (StatusCode, &'static str)> {
    let expected = format!("Basic {}", STANDARD.encode("neo4j:secret"));
    if headers
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        != Some(expected.as_str())
    {
        return Err((StatusCode::UNAUTHORIZED, "wrong auth"));
    }
    let statements = body
        .get("statements")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut results = Vec::with_capacity(statements.len());
    {
        let mut graph = state.lock().unwrap();
        for statement in &statements {
            let text = statement
                .get("statement")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let params = statement.get("parameters").cloned().unwrap_or(Value::Null);
            if text.contains("RETURN o.key AS key") {
                let data = graph
                    .entities
                    .iter()
                    .map(|value| {
                        json!({ "row": [
                            value.get("key").cloned().unwrap_or(Value::Null),
                            value.get("ord").cloned().unwrap_or(Value::Null),
                        ]})
                    })
                    .collect::<Vec<_>>();
                results.push(json!({ "columns": [], "data": data }));
                continue;
            }
            if text.contains("RETURN r.key AS key") {
                let data = graph
                    .relations
                    .iter()
                    .map(|value| {
                        json!({ "row": [
                            value.get("key").cloned().unwrap_or(Value::Null),
                            value.get("ord").cloned().unwrap_or(Value::Null),
                        ]})
                    })
                    .collect::<Vec<_>>();
                results.push(json!({ "columns": [], "data": data }));
                continue;
            }
            if text.contains("RETURN o.name") {
                let data = graph.entities.iter().map(entity_row).collect::<Vec<_>>();
                results.push(json!({ "columns": [], "data": data }));
                continue;
            }
            if text.contains("RETURN r.src") {
                let data = graph.relations.iter().map(relation_row).collect::<Vec<_>>();
                results.push(json!({ "columns": [], "data": data }));
                continue;
            }
            let keys = params
                .get("keys")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            if text.contains("WHERE o.key IN $keys") {
                graph
                    .entities
                    .retain(|row| row.get("key").is_none_or(|key| !keys.contains(key)));
                graph.writes += 1;
            } else if text.contains("WHERE r.key IN $keys") {
                graph
                    .relations
                    .retain(|row| row.get("key").is_none_or(|key| !keys.contains(key)));
                graph.writes += 1;
            } else if text.contains("SET o.ord = m.ord") {
                apply_moves(&mut graph.entities, &params);
                graph.writes += 1;
            } else if text.contains("SET r.ord = m.ord") {
                apply_moves(&mut graph.relations, &params);
                graph.writes += 1;
            } else if text.contains(
                "MATCH (o:RustRagEntityOccurrence {workspace: $workspace}) DETACH DELETE o",
            ) {
                graph.entities.clear();
                graph.writes += 1;
            } else if text
                .contains("MATCH (e:RustRagEntity {workspace: $workspace}) DETACH DELETE e")
            {
                graph.relations.clear();
                graph.writes += 1;
            } else if text.contains("DETACH DELETE e") {
                // Orphan canonical cleanup has no counterpart in this mock.
            } else if text.contains("CREATE (o:RustRagEntityOccurrence") {
                graph.entities.extend(
                    params
                        .get("entities")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default(),
                );
                graph.writes += 1;
            } else if text.contains("CREATE (a)-[r:RUSTRAG_REL") {
                graph.relations.extend(
                    params
                        .get("relations")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default(),
                );
                graph.writes += 1;
            }
            results.push(json!({ "columns": [], "data": [] }));
        }
    }
    Ok(Json(json!({ "results": results, "errors": [] })))
}

fn apply_moves(rows: &mut [Value], params: &Value) {
    let moves = params
        .get("moves")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    for row in rows.iter_mut() {
        if let Some(m) = moves.iter().find(|m| m.get("key") == row.get("key")) {
            row["ord"] = m.get("ord").cloned().unwrap_or(Value::Null);
        }
    }
}

fn entity_row(value: &Value) -> Value {
    json!({
        "row": [
            value.get("name").cloned().unwrap_or(Value::Null),
            value.get("document_id").cloned().unwrap_or(Value::Null),
            value.get("entity_type").cloned().unwrap_or(Value::Null),
            value.get("description").cloned().unwrap_or(Value::Null),
            value.get("source_ids").cloned().unwrap_or(Value::Null),
            value.get("file_path").cloned().unwrap_or(Value::Null),
            value.get("valid_from").cloned().unwrap_or(Value::Null),
            value.get("valid_to").cloned().unwrap_or(Value::Null),
            value.get("ord").cloned().unwrap_or(Value::Null),
        ]
    })
}

fn relation_row(value: &Value) -> Value {
    json!({
        "row": [
            value.get("src").cloned().unwrap_or(Value::Null),
            value.get("tgt").cloned().unwrap_or(Value::Null),
            value.get("document_id").cloned().unwrap_or(Value::Null),
            value.get("description").cloned().unwrap_or(Value::Null),
            value.get("keywords").cloned().unwrap_or(Value::Null),
            value.get("weight").cloned().unwrap_or(Value::Null),
            value.get("source_ids").cloned().unwrap_or(Value::Null),
            value.get("file_path").cloned().unwrap_or(Value::Null),
            value.get("valid_from").cloned().unwrap_or(Value::Null),
            value.get("valid_to").cloned().unwrap_or(Value::Null),
            value.get("ord").cloned().unwrap_or(Value::Null),
        ]
    })
}

struct Mock {
    address: String,
    runtime: tokio::runtime::Runtime,
    handle: tokio::task::JoinHandle<()>,
    graph: Shared,
}

impl Mock {
    fn start() -> Self {
        let graph: Shared = Arc::new(Mutex::new(Graph::default()));
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        let (address, handle) = runtime.block_on(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = format!("http://{}", listener.local_addr().unwrap());
            let app = Router::new()
                .route("/db/neo4j/tx/commit", post(tx))
                .with_state(graph.clone());
            let handle = tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            (address, handle)
        });
        Self {
            address,
            runtime,
            handle,
            graph,
        }
    }

    fn entities(&self) -> usize {
        self.graph.lock().unwrap().entities.len()
    }

    fn writes(&self) -> usize {
        self.graph.lock().unwrap().writes
    }
}

impl Drop for Mock {
    fn drop(&mut self) {
        self.handle.abort();
        // Make sure the runtime is not dropped inside an async context.
        let _ = &self.runtime;
    }
}

fn temp_root(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "rustrag-neo4j-store-{}-{label}-{nanos}",
        std::process::id()
    ));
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

fn entity(name: &str, document_id: &str, chunk: &str, description: &str) -> StoredEntity {
    StoredEntity {
        name: name.into(),
        document_id: Some(document_id.into()),
        entity_type: "person".into(),
        description: description.into(),
        source_ids: vec![chunk.into()],
        file_path: "doc.txt".into(),
        window: Window {
            valid_from: Some(Date::parse("2020-01-01").unwrap()),
            valid_to: Some(Date::parse("2025-01-01").unwrap()),
        },
    }
}

fn relation(src: &str, tgt: &str, document_id: &str, chunk: &str) -> StoredRelation {
    StoredRelation {
        src: src.into(),
        tgt: tgt.into(),
        document_id: Some(document_id.into()),
        description: "обязан возместить".into(),
        keywords: "убытки".into(),
        weight: 2.0,
        source_ids: vec![chunk.into()],
        file_path: "doc.txt".into(),
        window: Window {
            valid_from: Some(Date::parse("2020-01-01").unwrap()),
            valid_to: Some(Date::parse("2025-01-01").unwrap()),
        },
    }
}

#[test]
fn file_workspace_moves_its_graph_to_neo4j() {
    let mock = Mock::start();
    let config = qdrant_style_config(&mock.address);
    let root = temp_root("file");

    let stores = StoreConfigs {
        vectors: None,
        graph: Some(&config),
    };
    let mut workspace = Workspace::create_with_stores(&root, stores).unwrap();
    index_document(
        &mut workspace,
        "Должник обязан возместить убытки кредитора.",
        "doc.txt",
        DocumentMeta {
            work: Some("договор".into()),
            valid_from: Some(Date::parse("2020-01-01").unwrap()),
            valid_to: Some(Date::parse("2025-01-01").unwrap()),
            ..Default::default()
        },
        &analyzer(),
        &options(),
    )
    .unwrap();
    let document = workspace.documents()[0].id.clone();
    let chunk = workspace.chunks()[0].id.clone();
    workspace
        .add_records(
            vec![
                entity("Должник", &document, &chunk, "обязанное лицо"),
                entity("Кредитор", &document, &chunk, "потерпевшая сторона"),
            ],
            vec![relation("Должник", "Кредитор", &document, &chunk)],
            Vec::new(),
        )
        .unwrap();
    workspace.save().unwrap();

    assert!(workspace.is_neo4j());
    assert!(!workspace.data_dir().join("entities.jsonl").exists());
    assert!(!workspace.data_dir().join("relations.jsonl").exists());
    let meta: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("meta.json")).unwrap()).unwrap();
    assert_eq!(meta["graph_store"], "neo4j");

    assert!(Workspace::open_with_stores(&root, StoreConfigs::default()).is_err());
    let reopened = Workspace::open_with_stores(
        &root,
        StoreConfigs {
            vectors: None,
            graph: Some(&config),
        },
    )
    .unwrap();
    assert_eq!(reopened.entities().len(), 2);
    assert_eq!(reopened.entities()[0].name, "Должник");
    assert_eq!(
        reopened.entities()[0].document_id.as_deref(),
        Some(document.as_str())
    );
    assert_eq!(
        reopened.entities()[0].window.valid_to,
        Some(Date::parse("2025-01-01").unwrap())
    );
    assert_eq!(reopened.relations().len(), 1);
    assert_eq!(reopened.relations()[0].weight, 2.0);
    assert_eq!(reopened.documents().len(), 1);
    assert_eq!(reopened.chunks().len(), 1);
    let analysis = analyzer().analyze("должник убытки", None);
    assert!(!reopened
        .search_bm25(&analysis, 5, Date::parse("2024-01-01").unwrap())
        .is_empty());

    // Re-saving identical records must not send a single mutating statement.
    let writes = mock.writes();
    reopened.save().unwrap();
    assert_eq!(mock.writes(), writes, "unchanged re-save must not write");
    assert_eq!(mock.entities(), 2);

    // Changing one entity's content rewrites only that occurrence: one delete
    // and one create, not the whole graph.
    let mut edited = reopened;
    edited
        .edit_entity(
            &rustrag::store::EntityEdit {
                name: "Должник".into(),
                description: Some("изменённое лицо".into()),
                ..Default::default()
            },
            None,
            None,
        )
        .unwrap();
    edited.save().unwrap();
    assert_eq!(mock.writes(), writes + 2);
    let changed = Workspace::open_with_stores(
        &root,
        StoreConfigs {
            vectors: None,
            graph: Some(&config),
        },
    )
    .unwrap();
    assert_eq!(changed.entities().len(), 2);
    assert!(changed
        .entities()
        .iter()
        .any(|entity| entity.description == "изменённое лицо"));

    // The graph rows are gone from file storage, so deleting it from Neo4j
    // leaves documents and chunks intact.
    let key = root.file_name().unwrap().to_str().unwrap().to_string();
    Workspace::delete_graph(&config, &key).unwrap();
    let empty = Workspace::open_with_stores(
        &root,
        StoreConfigs {
            vectors: None,
            graph: Some(&config),
        },
    )
    .unwrap();
    assert!(empty.entities().is_empty());
    assert!(empty.relations().is_empty());
    assert_eq!(empty.documents().len(), 1);

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn delete_removes_the_workspace_and_its_graph() {
    let mock = Mock::start();
    let config = qdrant_style_config(&mock.address);
    let root = temp_root("delete");
    let stores = StoreConfigs {
        vectors: None,
        graph: Some(&config),
    };
    let mut workspace = Workspace::create_with_stores(&root, stores).unwrap();
    index_document(
        &mut workspace,
        "Должник обязан возместить убытки кредитора.",
        "doc.txt",
        DocumentMeta::default(),
        &analyzer(),
        &options(),
    )
    .unwrap();
    let document = workspace.documents()[0].id.clone();
    let chunk = workspace.chunks()[0].id.clone();
    workspace
        .add_records(
            vec![entity("Должник", &document, &chunk, "обязанное лицо")],
            vec![relation("Должник", "Кредитор", &document, &chunk)],
            Vec::new(),
        )
        .unwrap();
    workspace.save().unwrap();
    assert_eq!(mock.entities(), 1);
    drop(workspace);

    // Without the graph configuration the deletion must stop before the
    // directory disappears; otherwise the graph would be orphaned.
    assert!(Workspace::delete_with_stores(&root, StoreConfigs::default()).is_err());
    assert!(root.exists());

    let report = Workspace::delete_with_stores(&root, stores).unwrap();
    assert!(report.removed);
    assert_eq!(report.storage, "files");
    assert_eq!(
        report.graph_workspace.as_deref(),
        root.file_name().unwrap().to_str()
    );
    assert_eq!(mock.entities(), 0);
    assert!(!root.exists());
}

#[test]
fn rejects_a_password_in_the_url_and_bad_credentials() {
    let mock = Mock::start();
    let bad_url = format!(
        "http://neo4j:secret@{}/",
        mock.address.trim_start_matches("http://")
    );
    let config = GraphStoreConfig::new(bad_url);
    assert!(config.validate().is_err());

    let wrong = GraphStoreConfig::new(&mock.address)
        .with_credentials(Some("neo4j".into()), Some("wrong".into()));
    assert!(Workspace::delete_graph(&wrong, "legal").is_err());
}

#[test]
fn postgres_workspace_uses_neo4j() {
    let Ok(database) = std::env::var("RUSTRAG_TEST_PG_URL") else {
        return;
    };
    let mock = Mock::start();
    let config = qdrant_style_config(&mock.address);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let schema = format!("rustrag_neo4j_{}_{}", std::process::id(), nanos);
    let separator = if database.contains('?') { '&' } else { '?' };
    let url = format!("{database}{separator}options=-csearch_path%3D{schema}");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let pool = PgPoolOptions::new().connect(&database).await.unwrap();
        sqlx::query(&format!("CREATE SCHEMA \"{schema}\""))
            .execute(&pool)
            .await
            .unwrap();
    });

    let stores = StoreConfigs {
        vectors: None,
        graph: Some(&config),
    };
    let mut workspace = Workspace::create_postgres_with_stores(&url, "legal", stores).unwrap();
    index_document(
        &mut workspace,
        "Должник обязан возместить убытки кредитора.",
        "doc.txt",
        DocumentMeta::default(),
        &analyzer(),
        &options(),
    )
    .unwrap();
    let document = workspace.documents()[0].id.clone();
    let chunk = workspace.chunks()[0].id.clone();
    workspace
        .add_records(
            vec![entity("Должник", &document, &chunk, "обязанное лицо")],
            vec![relation("Должник", "Кредитор", &document, &chunk)],
            Vec::new(),
        )
        .unwrap();
    workspace.save().unwrap();

    let (entities, relations, marker): (i64, i64, Option<String>) = runtime.block_on(async {
        let pool = PgPoolOptions::new().connect(&url).await.unwrap();
        let row = sqlx::query(
            "SELECT (SELECT count(*) FROM rustrag_entities) AS entities,
                    (SELECT count(*) FROM rustrag_relations) AS relations,
                    (SELECT graph_store FROM rustrag_workspace LIMIT 1) AS marker",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        (
            row.try_get("entities").unwrap(),
            row.try_get("relations").unwrap(),
            row.try_get("marker").unwrap(),
        )
    });
    assert_eq!(entities, 0);
    assert_eq!(relations, 0);
    assert_eq!(marker.as_deref(), Some("neo4j"));

    assert!(Workspace::open_postgres_with_stores(&url, "legal", StoreConfigs::default()).is_err());
    let reopened = Workspace::open_postgres_with_stores(&url, "legal", stores).unwrap();
    assert_eq!(reopened.entities().len(), 1);
    assert_eq!(reopened.relations().len(), 1);
    assert!(reopened.is_neo4j());

    let report = Workspace::delete_postgres_with_stores(&url, "legal", stores).unwrap();
    assert!(report.removed);
    assert_eq!(report.storage, "postgres");
    assert_eq!(report.graph_workspace.as_deref(), Some("legal"));
    assert_eq!(mock.entities(), 0);
    drop(reopened);
    assert!(
        !Workspace::delete_postgres_with_stores(&url, "legal", stores)
            .unwrap()
            .removed
    );

    let schema = schema.clone();
    runtime.block_on(async {
        let pool = PgPoolOptions::new().connect(&database).await.unwrap();
        let _ = sqlx::query(&format!("DROP SCHEMA IF EXISTS \"{schema}\" CASCADE"))
            .execute(&pool)
            .await;
    });
}
