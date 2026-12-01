//! Neo4j graph storage against a live server.
//!
//! Skipped unless `RUSTRAG_TEST_NEO4J_URL` points at a Neo4j HTTP endpoint and
//! `RUSTRAG_NEO4J_USER`/`RUSTRAG_NEO4J_PASSWORD` are set:
//!
//! ```text
//! docker run -d --rm --name rustrag-neo4j -p 57474:7474 -p 57687:7687 \
//!   -e NEO4J_AUTH=neo4j/rustragpassword neo4j:5.26-community
//! $env:RUSTRAG_TEST_NEO4J_URL = "http://127.0.0.1:57474"
//! $env:RUSTRAG_NEO4J_USER = "neo4j"
//! $env:RUSTRAG_NEO4J_PASSWORD = "rustragpassword"
//! cargo test --offline --test neo4j_live
//! ```
//!
//! The PostgreSQL combination additionally needs `RUSTRAG_TEST_PG_URL`.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use sqlx::postgres::PgPoolOptions;
use sqlx::Row;

use rustrag::edition::{Date, DocumentMeta};
use rustrag::store::records::{StoredEntity, StoredRelation, Window};
use rustrag::store::{
    index_document, EntityEdit, GraphStoreConfig, IndexOptions, StoreConfigs, Workspace,
};
use rustrag::{Analyzer, Lemmatizer};

fn config() -> Option<GraphStoreConfig> {
    let url = std::env::var("RUSTRAG_TEST_NEO4J_URL").ok()?;
    let user = std::env::var("RUSTRAG_NEO4J_USER").ok();
    let password = std::env::var("RUSTRAG_NEO4J_PASSWORD").ok();
    Some(
        GraphStoreConfig::new(url)
            .with_credentials(user, password)
            .with_database("neo4j"),
    )
}

fn temp_root(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "rustrag-neo4j-live-{}-{label}-{nanos}",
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

/// Element ids of the occurrences, relations and canonical nodes.
///
/// Neo4j assigns a new element id whenever a row is recreated, so equal sets
/// prove that a save did not rewrite the graph.
fn element_ids(
    config: &GraphStoreConfig,
    workspace: &str,
) -> (Vec<String>, Vec<String>, Vec<String>) {
    let body = serde_json::json!({
        "statements": [
            { "statement": "MATCH (o:RustRagEntityOccurrence {workspace: $workspace}) \
                  RETURN elementId(o) AS id ORDER BY o.ord",
              "parameters": { "workspace": workspace } },
            { "statement": "MATCH (:RustRagEntity {workspace: $workspace})-\
                  [r:RUSTRAG_REL {workspace: $workspace}]->(:RustRagEntity) \
                  RETURN elementId(r) AS id ORDER BY r.ord",
              "parameters": { "workspace": workspace } },
            { "statement": "MATCH (e:RustRagEntity {workspace: $workspace}) \
                  RETURN elementId(e) AS id ORDER BY e.name",
              "parameters": { "workspace": workspace } }
        ]
    });
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let http = reqwest::Client::new();
        let mut request = http
            .post(format!(
                "{}/db/{}/tx/commit",
                config.url.trim_end_matches('/'),
                config.database
            ))
            .json(&body);
        if let Some(user) = &config.user {
            request = request.basic_auth(user, config.password.as_deref());
        }
        let response = request.send().await.unwrap();
        let value: serde_json::Value = response.json().await.unwrap();
        assert_eq!(value["errors"], serde_json::json!([]), "{value}");
        let ids = |index: usize| {
            value["results"][index]["data"]
                .as_array()
                .expect("result rows")
                .iter()
                .map(|row| row["row"][0].as_str().expect("element id").to_string())
                .collect::<Vec<_>>()
        };
        (ids(0), ids(1), ids(2))
    })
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
fn live_file_workspace_round_trip() {
    let Some(config) = config() else {
        return;
    };
    let root = temp_root("file");
    let key = root.file_name().unwrap().to_str().unwrap().to_string();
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
    let entities = vec![
        entity("Должник", &document, &chunk, "обязанное лицо"),
        entity("Кредитор", &document, &chunk, "потерпевшая сторона"),
    ];
    let relations = vec![relation("Должник", "Кредитор", &document, &chunk)];
    workspace
        .add_records(entities.clone(), relations.clone(), Vec::new())
        .unwrap();
    workspace.save().unwrap();
    assert!(!workspace.data_dir().join("entities.jsonl").exists());
    assert!(!workspace.data_dir().join("relations.jsonl").exists());
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("meta.json")).unwrap()).unwrap();
    assert_eq!(meta["graph_store"], "neo4j");

    let reopened = Workspace::open_with_stores(&root, stores).unwrap();
    assert_eq!(reopened.entities(), entities.as_slice());
    assert_eq!(reopened.relations(), relations.as_slice());
    assert_eq!(reopened.documents().len(), 1);
    assert_eq!(reopened.chunks().len(), 1);
    let analysis = analyzer().analyze("должник убытки", None);
    assert!(!reopened
        .search_bm25(&analysis, 5, Date::parse("2024-01-01").unwrap())
        .is_empty());

    // A second save of the same graph must not recreate a row.
    let before = element_ids(&config, &key);
    reopened.save().unwrap();
    assert_eq!(element_ids(&config, &key), before);
    let again = Workspace::open_with_stores(&root, stores).unwrap();
    assert_eq!(again.entities(), entities.as_slice());
    assert_eq!(again.relations(), relations.as_slice());

    Workspace::delete_graph(&config, &key).unwrap();
    let empty = Workspace::open_with_stores(&root, stores).unwrap();
    assert!(empty.entities().is_empty());
    assert!(empty.relations().is_empty());
    assert_eq!(empty.documents().len(), 1);

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn live_entity_edit_replaces_only_the_changed_occurrence() {
    let Some(config) = config() else {
        return;
    };
    let root = temp_root("incremental");
    let key = root.file_name().unwrap().to_str().unwrap().to_string();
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
            vec![
                entity("Должник", &document, &chunk, "обязанное лицо"),
                entity("Кредитор", &document, &chunk, "потерпевшая сторона"),
            ],
            vec![relation("Должник", "Кредитор", &document, &chunk)],
            Vec::new(),
        )
        .unwrap();
    workspace.save().unwrap();
    let before = element_ids(&config, &key);
    assert_eq!(before.0.len(), 2);
    assert_eq!(before.1.len(), 1);
    assert_eq!(before.2.len(), 2);
    drop(workspace);

    let mut reopened = Workspace::open_with_stores(&root, stores).unwrap();
    reopened
        .edit_entity(
            &EntityEdit {
                name: "Должник".into(),
                description: Some("изменённое лицо".into()),
                ..Default::default()
            },
            None,
            None,
        )
        .unwrap();
    reopened.save().unwrap();
    drop(reopened);

    let after = element_ids(&config, &key);
    assert_eq!(after.0.len(), 2, "one occurrence per entity");
    assert_eq!(after.1, before.1, "an unchanged relation must keep its id");
    assert_eq!(after.2, before.2, "canonical nodes must be preserved");
    let kept = before
        .0
        .iter()
        .filter(|identifier| after.0.contains(identifier))
        .count();
    assert_eq!(kept, 1, "only the untouched occurrence keeps its id");

    let loaded = Workspace::open_with_stores(&root, stores).unwrap();
    assert!(loaded
        .entities()
        .iter()
        .any(|entity| entity.description == "изменённое лицо"));

    Workspace::delete_graph(&config, &key).unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn live_postgres_workspace_keeps_the_graph_out_of_sql() {
    let (Some(config), Ok(database)) = (config(), std::env::var("RUSTRAG_TEST_PG_URL")) else {
        return;
    };
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let schema = format!("rustrag_neo4j_live_{}_{}", std::process::id(), nanos);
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
    let entities = vec![entity("Должник", &document, &chunk, "обязанное лицо")];
    workspace
        .add_records(
            entities.clone(),
            vec![relation("Должник", "Кредитор", &document, &chunk)],
            Vec::new(),
        )
        .unwrap();
    workspace.save().unwrap();

    let (entity_rows, relation_rows, marker): (i64, i64, Option<String>) =
        runtime.block_on(async {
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
    assert_eq!(entity_rows, 0);
    assert_eq!(relation_rows, 0);
    assert_eq!(marker.as_deref(), Some("neo4j"));

    let reopened = Workspace::open_postgres_with_stores(&url, "legal", stores).unwrap();
    assert_eq!(reopened.entities(), entities.as_slice());
    assert_eq!(reopened.relations().len(), 1);

    Workspace::delete_graph(&config, "legal").unwrap();
    let schema = schema.clone();
    runtime.block_on(async {
        let pool = PgPoolOptions::new().connect(&database).await.unwrap();
        let _ = sqlx::query(&format!("DROP SCHEMA IF EXISTS \"{schema}\" CASCADE"))
            .execute(&pool)
            .await;
    });
}

#[test]
fn live_visible_load_filters_postgres_and_neo4j() {
    let (Some(config), Ok(database)) = (config(), std::env::var("RUSTRAG_TEST_PG_URL")) else {
        return;
    };
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let schema = format!("rustrag_visible_live_{}_{}", std::process::id(), nanos);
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
    let name = format!("visible_{}_{}", std::process::id(), nanos);
    let mut workspace = Workspace::create_postgres_with_stores(&url, &name, stores).unwrap();
    index_document(
        &mut workspace,
        "Арендатор вправе расторгнуть договор.",
        "old.txt",
        DocumentMeta {
            work: Some("договор".into()),
            valid_from: Some(Date::parse("2020-01-01").unwrap()),
            valid_to: Some(Date::parse("2022-01-01").unwrap()),
            ..Default::default()
        },
        &analyzer(),
        &options(),
    )
    .unwrap();
    index_document(
        &mut workspace,
        "Арендатор не вправе расторгнуть договор без неустойки.",
        "new.txt",
        DocumentMeta {
            work: Some("договор".into()),
            valid_from: Some(Date::parse("2022-01-01").unwrap()),
            ..Default::default()
        },
        &analyzer(),
        &options(),
    )
    .unwrap();
    assert_eq!(workspace.chunks().len(), 2);
    let documents: Vec<String> = workspace
        .documents()
        .iter()
        .map(|document| document.id.clone())
        .collect();
    let chunks: Vec<String> = workspace
        .chunks()
        .iter()
        .map(|chunk| chunk.id.clone())
        .collect();
    let mut old = entity(
        "СтарыйДолжник",
        &documents[0],
        &chunks[0],
        "старая редакция",
    );
    old.window = Window {
        valid_from: Some(Date::parse("2020-01-01").unwrap()),
        valid_to: Some(Date::parse("2022-01-01").unwrap()),
    };
    let mut new = entity("НовыйДолжник", &documents[1], &chunks[1], "новая редакция");
    new.window = Window {
        valid_from: Some(Date::parse("2022-01-01").unwrap()),
        valid_to: None,
    };
    workspace
        .add_records(vec![old, new], Vec::new(), Vec::new())
        .unwrap();
    workspace.save().unwrap();

    let visible = Workspace::open_postgres_visible_with_stores(
        &url,
        &name,
        Date::parse("2021-01-01").unwrap(),
        stores,
    )
    .unwrap();
    assert!(visible.is_read_only());
    assert_eq!(visible.chunks().len(), 1);
    assert_eq!(visible.chunks()[0].file_path, "old.txt");
    assert_eq!(visible.entities().len(), 1);
    assert_eq!(visible.entities()[0].name, "СтарыйДолжник");
    assert!(visible.save().is_err());

    let current = Workspace::open_postgres_visible_with_stores(
        &url,
        &name,
        Date::parse("2023-01-01").unwrap(),
        stores,
    )
    .unwrap();
    assert_eq!(current.chunks().len(), 1);
    assert_eq!(current.entities().len(), 1);
    assert_eq!(current.entities()[0].name, "НовыйДолжник");

    let full = Workspace::open_postgres_with_stores(&url, &name, stores).unwrap();
    assert_eq!(full.chunks().len(), 2);
    assert_eq!(full.entities().len(), 2);

    drop(visible);
    drop(current);
    drop(full);
    let report = Workspace::delete_postgres_with_stores(&url, &name, stores).unwrap();
    assert!(report.removed);
    assert_eq!(report.graph_workspace.as_deref(), Some(name.as_str()));

    let schema = schema.clone();
    runtime.block_on(async {
        let pool = PgPoolOptions::new().connect(&database).await.unwrap();
        let _ = sqlx::query(&format!("DROP SCHEMA IF EXISTS \"{schema}\" CASCADE"))
            .execute(&pool)
            .await;
    });
}
