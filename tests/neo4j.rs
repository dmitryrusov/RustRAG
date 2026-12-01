//! Graph merge from a source Neo4j deployment.
//!
//! Neo4j is emulated by a local HTTP server that answers the transactional
//! endpoint with two result tables. The test never needs a real Neo4j: the
//! importer's job is to build records from those tables and merge them into an
//! existing workspace.

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::HeaderMap;
use axum::routing::post;
use axum::{Json, Router};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use serde_json::{json, Value};
use tokio::task::JoinHandle;

use rustrag::edition::Date;
use rustrag::store::records::{DocumentRecord, StoredChunk, Window};
use rustrag::store::Workspace;
use rustrag::{migrate_neo4j, MigrateOptions, Neo4jSource};

fn temp_root(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "rustrag-neo4j-{}-{name}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&path).unwrap();
    path
}

#[derive(Clone)]
struct Mock {
    nodes: Arc<Vec<Value>>,
    edges: Arc<Vec<Value>>,
    authorization: Arc<Mutex<Option<String>>>,
    statements: Arc<Mutex<Vec<String>>>,
}

impl Mock {
    fn new(nodes: Vec<Value>, edges: Vec<Value>) -> Self {
        Self {
            nodes: Arc::new(nodes),
            edges: Arc::new(edges),
            authorization: Arc::new(Mutex::new(None)),
            statements: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

async fn cypher(
    State(mock): State<Mock>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Json<Value> {
    *mock.authorization.lock().unwrap() = headers
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        .map(str::to_string);
    let statements: Vec<String> = body["statements"]
        .as_array()
        .expect("statements")
        .iter()
        .map(|statement| {
            statement["statement"]
                .as_str()
                .expect("statement text")
                .to_string()
        })
        .collect();
    mock.statements.lock().unwrap().extend(statements);
    let rows =
        |values: &[Value]| -> Vec<Value> { values.iter().map(|row| json!({"row": row})).collect() };
    Json(json!({
        "results": [
            {
                "columns": ["id", "entity_type", "description", "source_id", "file_path"],
                "data": rows(&mock.nodes)
            },
            {
                "columns": ["src", "tgt", "source_id", "description", "keywords", "weight", "file_path"],
                "data": rows(&mock.edges)
            }
        ],
        "errors": []
    }))
}

fn spawn(mock: Mock) -> (String, JoinHandle<()>, tokio::runtime::Runtime) {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let (url, handle) = runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new()
            .route("/db/neo4j/tx/commit", post(cypher))
            .with_state(mock);
        let handle = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (format!("http://{address}"), handle)
    });
    (url, handle, runtime)
}

/// A workspace with one chunk whose window must be inherited by the graph.
fn seed_workspace(root: &PathBuf) {
    let window = Window {
        valid_from: Some(Date::parse("2024-01-01").unwrap()),
        valid_to: None,
    };
    let mut workspace = Workspace::create(root).unwrap();
    let document = DocumentRecord {
        id: "doc-1".into(),
        source: "acts/legal.txt".into(),
        content_hash: "doc-1".into(),
        work: None,
        code: None,
        window,
        declared_to: None,
    };
    let chunk = StoredChunk {
        id: "chunk-1".into(),
        document_id: "doc-1".into(),
        content: "Суд рассмотрел дело.".into(),
        file_path: "acts/legal.txt".into(),
        window,
        shared: false,
        document_ids: vec!["doc-1".into()],
        terms: vec!["суд".into(), "рассмотреть".into(), "дело".into()],
        keywords: Vec::new(),
        content_headings: None,
    };
    workspace
        .add_document(document, vec![chunk], Vec::new(), Vec::new(), Vec::new())
        .unwrap();
    workspace.save().unwrap();
}

#[test]
fn merges_a_neo4j_graph_into_an_existing_workspace() {
    let mock = Mock::new(
        vec![
            json!([
                "ООО «Ромашка»",
                "ORGANIZATION",
                "организация-должник",
                "chunk-1",
                "acts/legal.txt"
            ]),
            json!([
                "ИП Иванов",
                "PERSON",
                "кредитор",
                "chunk-1",
                "acts/legal.txt"
            ]),
        ],
        // Both orientations of the undirected edge, plus a repeated pair that
        // must collapse into one relation.
        vec![
            json!([
                "ООО «Ромашка»",
                "ИП Иванов",
                "chunk-1",
                "обязательство нарушено",
                "долг",
                3.0,
                "acts/legal.txt"
            ]),
            json!([
                "ИП Иванов",
                "ООО «Ромашка»",
                "chunk-1",
                "обязательство нарушено",
                "долг",
                3.0,
                "acts/legal.txt"
            ]),
        ],
    );
    let (url, handle, _runtime) = spawn(mock.clone());
    let root = temp_root("workspace");
    seed_workspace(&root);

    let mut source = Neo4jSource::new(url);
    source.user = Some("neo4j".into());
    source.password = Some("secret".into());
    source.label = "legal".into();

    let report = migrate_neo4j(&source, &root, &MigrateOptions::default()).unwrap();
    assert_eq!(report.entities, 2, "{report:?}");
    assert_eq!(report.relations, 1, "{report:?}");
    assert_eq!(report.documents, 0, "{report:?}");
    assert_eq!(report.chunks, 0, "{report:?}");

    let expected = format!("Basic {}", STANDARD.encode("neo4j:secret"));
    assert_eq!(
        mock.authorization.lock().unwrap().as_deref(),
        Some(expected.as_str())
    );
    let statements = mock.statements.lock().unwrap().clone();
    assert_eq!(statements.len(), 2);
    assert!(statements[0].contains("`legal`"), "{statements:?}");
    assert!(statements[1].contains(":DIRECTED"), "{statements:?}");

    let workspace = Workspace::open(&root).unwrap();
    assert_eq!(workspace.entities().len(), 2);
    assert_eq!(workspace.relations().len(), 1);
    let entity = workspace
        .entities()
        .iter()
        .find(|entity| entity.name == "ООО «Ромашка»")
        .expect("entity");
    assert_eq!(entity.entity_type, "ORGANIZATION");
    assert_eq!(entity.description, "организация-должник");
    assert_eq!(entity.document_id.as_deref(), Some("doc-1"));
    assert_eq!(
        entity.window.valid_from,
        Some(Date::parse("2024-01-01").unwrap())
    );

    let relation = &workspace.relations()[0];
    assert_eq!(relation.src, "ИП Иванов");
    assert_eq!(relation.tgt, "ООО «Ромашка»");
    assert_eq!(relation.keywords, "долг");
    assert_eq!(relation.description, "обязательство нарушено");
    assert_eq!(relation.weight, 3.0);
    assert_eq!(relation.document_id.as_deref(), Some("doc-1"));

    // The graph merge must not disturb the chunk search path.
    let hits = workspace.search_terms_all_dates(&["суд".to_string()], 5);
    assert_eq!(hits.len(), 1, "{hits:?}");
    assert_eq!(hits[0].chunk.id, "chunk-1");

    // A second run is a no-op: names and endpoint pairs already exist.
    let again = migrate_neo4j(&source, &root, &MigrateOptions::default()).unwrap();
    assert_eq!(again.entities, 0, "{again:?}");
    assert_eq!(again.relations, 0, "{again:?}");
    let workspace = Workspace::open(&root).unwrap();
    assert_eq!(workspace.entities().len(), 2);
    assert_eq!(workspace.relations().len(), 1);

    handle.abort();
    let _ = fs::remove_dir_all(root);
}

#[test]
fn refuses_a_workspace_without_chunks() {
    let root = temp_root("empty");
    Workspace::create(&root).unwrap().save().unwrap();
    let source = Neo4jSource::new("http://127.0.0.1:1");
    let error = migrate_neo4j(&source, &root, &MigrateOptions::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("import chunks first"), "{error}");
    let _ = fs::remove_dir_all(root);
}

#[test]
fn refuses_credentials_in_the_url_before_connecting() {
    let root = temp_root("credentials");
    seed_workspace(&root);
    let source = Neo4jSource::new("http://neo4j:secret@127.0.0.1:1");
    let error = migrate_neo4j(&source, &root, &MigrateOptions::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("RUSTRAG_NEO4J_PASSWORD"), "{error}");
    let _ = fs::remove_dir_all(root);
}
