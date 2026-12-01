//! PostgreSQL-backed workspaces.
//!
//! Skipped unless `RUSTRAG_TEST_PG_URL` points at a PostgreSQL database:
//!
//! ```text
//! docker run -d --rm --name rustrag-pg -e POSTGRES_PASSWORD=rustrag -p 55432:5432 \
//!   pgvector/pgvector:pg18
//! $env:RUSTRAG_TEST_PG_URL = "postgres://postgres:rustrag@127.0.0.1:55432/postgres"
//! cargo test --offline --test postgres_store
//! ```
//!
//! Every test uses its own schema through `search_path` and drops it at the
//! end, so the database can be shared.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use rustrag::edition::{Date, DocumentMeta};
use rustrag::store::records::{
    StoredEntity, StoredRelation, VectorKind, VectorRecord, Window, ASSET_INLINE_LIMIT,
};
use rustrag::store::{index_document, AssetRecord, IndexOptions, Workspace};
use rustrag::{Analyzer, Lemmatizer};
use sqlx::postgres::PgPoolOptions;
use sqlx::Row;

fn database() -> Option<String> {
    std::env::var("RUSTRAG_TEST_PG_URL").ok()
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

fn with_search_path(base: &str, schema: &str) -> String {
    let separator = if base.contains('?') { '&' } else { '?' };
    format!("{base}{separator}options=-csearch_path%3D{schema}")
}

/// Creates a unique schema and drops it on panic as well.
struct Schema {
    url: String,
    name: String,
}

impl Schema {
    fn new(base: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let name = format!("rustrag_store_{}_{}", std::process::id(), nanos);
        let url = with_search_path(base, &name);
        let admin = base.to_string();
        let schema = name.clone();
        runtime().block_on(async move {
            let pool = PgPoolOptions::new().connect(&admin).await.unwrap();
            sqlx::query(&format!("CREATE SCHEMA \"{schema}\""))
                .execute(&pool)
                .await
                .unwrap();
        });
        Self { url, name }
    }
}

impl Drop for Schema {
    fn drop(&mut self) {
        let name = self.name.clone();
        let base = self.url.split('?').next().unwrap_or_default().to_string();
        runtime().block_on(async move {
            if let Ok(pool) = PgPoolOptions::new().connect(&base).await {
                let _ = sqlx::query(&format!("DROP SCHEMA IF EXISTS \"{name}\" CASCADE"))
                    .execute(&pool)
                    .await;
            }
        });
    }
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

fn meta(from: &str) -> DocumentMeta {
    DocumentMeta {
        work: Some("договор".into()),
        code: None,
        valid_from: Some(Date::parse(from).unwrap()),
        valid_to: None,
        edition: None,
        content_hash: None,
    }
}

#[test]
fn postgres_workspace_round_trip() {
    let Some(base) = database() else {
        return;
    };
    let schema = Schema::new(&base);
    let url = schema.url.clone();
    let analyzer = analyzer();

    let mut workspace = Workspace::create_postgres(&url, "legal").unwrap();
    let chunks = index_document(
        &mut workspace,
        "Должник обязан возместить убытки кредитора. Договор действует с 2020 года.",
        "doc.txt",
        meta("2020-01-01"),
        &analyzer,
        &options(),
    )
    .unwrap();
    assert!(chunks > 0);
    workspace
        .add_records(
            vec![StoredEntity {
                name: "Должник".into(),
                document_id: Some(workspace.documents()[0].id.clone()),
                entity_type: "person".into(),
                description: "обязанное лицо".into(),
                source_ids: vec![workspace.chunks()[0].id.clone()],
                file_path: "doc.txt".into(),
                window: Window {
                    valid_from: Some(Date::parse("2020-01-01").unwrap()),
                    valid_to: None,
                },
            }],
            vec![StoredRelation {
                src: "Должник".into(),
                tgt: "Кредитор".into(),
                document_id: Some(workspace.documents()[0].id.clone()),
                description: "обязан возместить".into(),
                keywords: "убытки".into(),
                weight: 2.0,
                source_ids: vec![workspace.chunks()[0].id.clone()],
                file_path: "doc.txt".into(),
                window: Window::default(),
            }],
            vec![VectorRecord {
                kind: VectorKind::Chunk,
                id: workspace.chunks()[0].id.clone(),
                vector: vec![0.5, -0.25, 1.0],
            }],
        )
        .unwrap();
    workspace.save().unwrap();

    // A second handle must see exactly the same records and order.
    let reopened = Workspace::open_postgres(&url, "legal").unwrap();
    assert!(reopened.is_postgres());
    assert_eq!(reopened.documents().len(), 1);
    assert_eq!(reopened.chunks().len(), workspace.chunks().len());
    let ids = |workspace: &Workspace| {
        workspace
            .chunks()
            .iter()
            .map(|chunk| chunk.id.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(ids(&reopened), ids(&workspace));
    assert_eq!(reopened.entities().len(), 1);
    assert_eq!(reopened.entities()[0].name, "Должник");
    assert_eq!(reopened.relations().len(), 1);
    assert_eq!(reopened.relations()[0].src, "Должник");
    assert_eq!(reopened.relations()[0].tgt, "Кредитор");
    assert_eq!(reopened.vectors().len(), 1);
    assert_eq!(reopened.vectors()[0].vector, vec![0.5, -0.25, 1.0]);

    // Indexing writes a processed status, and a status-only update survives a
    // reopen without touching the record tables.
    assert_eq!(reopened.doc_statuses().len(), 1);
    assert_eq!(
        reopened.doc_statuses()[0].status,
        rustrag::store::DocStatus::Processed
    );
    let id = reopened.documents()[0].id.clone();
    let mut reopened = reopened;
    assert!(reopened.set_doc_status(
        &id,
        rustrag::store::DocStatus::Failed,
        Some("test failure".into())
    ));
    reopened.persist_statuses().unwrap();
    let mut failed = Workspace::open_postgres(&url, "legal").unwrap();
    assert_eq!(failed.doc_statuses().len(), 1);
    assert_eq!(
        failed.doc_statuses()[0].status,
        rustrag::store::DocStatus::Failed
    );
    assert_eq!(
        failed.doc_statuses()[0].error_msg.as_deref(),
        Some("test failure")
    );

    let analysis = analyzer.analyze("должник убытки", None);
    let hits = failed.search_bm25(&analysis, 5, Date::parse("2024-01-01").unwrap());
    assert!(!hits.is_empty(), "BM25 must survive a reopen");
    assert_eq!(hits[0].chunk.id, workspace.chunks()[0].id);

    failed.llm_cache_put("cache-key".into(), "cached answer".into());
    failed.persist_llm_cache().unwrap();
    let cached = Workspace::open_postgres(&url, "legal").unwrap();
    assert_eq!(cached.llm_cache_get("cache-key"), Some("cached answer"));

    // Deleting and saving is reflected on the next load, including statuses.
    let mut failed = failed;
    let report = failed.remove_documents(&[id]).unwrap();
    assert_eq!(report.documents, 1);
    failed.save().unwrap();
    let empty = Workspace::open_postgres(&url, "legal").unwrap();
    assert!(empty.documents().is_empty());
    assert!(empty.doc_statuses().is_empty());
    assert!(empty.chunks().is_empty());
    assert!(empty.entities().is_empty());
    assert!(empty.relations().is_empty());
    assert!(empty.vectors().is_empty());
    assert_eq!(empty.info().documents, 0);
}

#[test]
fn visible_load_reads_only_the_edition_in_force() {
    let Some(base) = database() else {
        return;
    };
    let schema = Schema::new(&base);
    let url = schema.url.clone();
    let analyzer = analyzer();

    let mut workspace = Workspace::create_postgres(&url, "legal").unwrap();
    let mut earlier = meta("2020-01-01");
    earlier.valid_to = Some(Date::parse("2022-01-01").unwrap());
    index_document(
        &mut workspace,
        "Арендатор вправе расторгнуть договор.",
        "old.txt",
        earlier,
        &analyzer,
        &options(),
    )
    .unwrap();
    index_document(
        &mut workspace,
        "Арендатор не вправе расторгнуть договор без неустойки.",
        "new.txt",
        meta("2022-01-01"),
        &analyzer,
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
    workspace
        .add_records(
            vec![
                StoredEntity {
                    name: "Арендатор".into(),
                    document_id: Some(documents[0].clone()),
                    entity_type: "person".into(),
                    description: "старая редакция".into(),
                    source_ids: vec![chunks[0].clone()],
                    file_path: "old.txt".into(),
                    window: Window {
                        valid_from: Some(Date::parse("2020-01-01").unwrap()),
                        valid_to: Some(Date::parse("2022-01-01").unwrap()),
                    },
                },
                StoredEntity {
                    name: "Арендатор".into(),
                    document_id: Some(documents[1].clone()),
                    entity_type: "person".into(),
                    description: "новая редакция".into(),
                    source_ids: vec![chunks[1].clone()],
                    file_path: "new.txt".into(),
                    window: Window {
                        valid_from: Some(Date::parse("2022-01-01").unwrap()),
                        valid_to: None,
                    },
                },
            ],
            Vec::new(),
            vec![
                VectorRecord {
                    kind: VectorKind::Chunk,
                    id: chunks[0].clone(),
                    vector: vec![1.0, 0.0],
                },
                VectorRecord {
                    kind: VectorKind::Chunk,
                    id: chunks[1].clone(),
                    vector: vec![0.0, 1.0],
                },
            ],
        )
        .unwrap();
    workspace.save().unwrap();
    assert_eq!(workspace.chunks().len(), 2);

    let old = Workspace::open_postgres_visible(&url, "legal", Date::parse("2021-01-01").unwrap())
        .unwrap();
    assert!(old.is_read_only());
    assert!(old.is_postgres());
    assert_eq!(old.documents().len(), 1);
    assert_eq!(old.chunks().len(), 1);
    assert_eq!(old.chunks()[0].file_path, "old.txt");
    assert!(!old.chunks()[0].content.contains("не вправе"));
    assert_eq!(old.entities().len(), 1);
    assert_eq!(old.entities()[0].description, "старая редакция");
    assert_eq!(old.vectors().len(), 1);
    assert!(old.save().is_err());

    let analysis = analyzer.analyze("арендатор вправе расторгнуть", None);
    let hits = old.search_bm25(&analysis, 5, Date::parse("2021-01-01").unwrap());
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].chunk.file_path, "old.txt");

    let new = Workspace::open_postgres_visible(&url, "legal", Date::parse("2023-01-01").unwrap())
        .unwrap();
    assert_eq!(new.chunks().len(), 1);
    assert_eq!(new.chunks()[0].file_path, "new.txt");
    assert!(new.chunks()[0].content.contains("не вправе"));
    assert_eq!(new.entities()[0].description, "новая редакция");
    assert_eq!(new.vectors().len(), 1);
    assert_eq!(new.vectors()[0].id, chunks[1]);

    // The full load still sees both editions and both vectors.
    let full = Workspace::open_postgres(&url, "legal").unwrap();
    assert_eq!(full.chunks().len(), 2);
    assert_eq!(full.vectors().len(), 2);
}

#[test]
fn legacy_rows_are_backfilled_and_window_is_indexed() {
    let Some(base) = database() else {
        return;
    };
    let schema = Schema::new(&base);
    let url = schema.url.clone();

    // Simulate a workspace written before the window columns existed.
    runtime().block_on(async {
        let pool = PgPoolOptions::new().connect(&url).await.unwrap();
        sqlx::query(
            "CREATE TABLE rustrag_chunks (
                workspace TEXT NOT NULL,
                ord BIGINT NOT NULL,
                id TEXT NOT NULL,
                payload JSONB NOT NULL,
                PRIMARY KEY (workspace, ord),
                UNIQUE (workspace, id)
            )",
        )
        .execute(&pool)
        .await
        .unwrap();
        let payload = serde_json::json!({
            "id": "chunk-legacy",
            "document_id": "doc-legacy",
            "content": "старая редакция",
            "file_path": "old.txt",
            "window": { "valid_from": "2020-01-01", "valid_to": "2022-01-01" }
        });
        sqlx::query(
            "INSERT INTO rustrag_chunks (workspace, ord, id, payload)
             VALUES ($1, 0, $2, $3::jsonb)",
        )
        .bind("legacy")
        .bind("chunk-legacy")
        .bind(payload.to_string())
        .execute(&pool)
        .await
        .unwrap();
    });

    // Any workspace operation creates the missing tables and runs the one-time
    // backfill recorded in `rustrag_schema`.
    assert!(Workspace::postgres_names(&url).unwrap().is_empty());

    let (start, end, indexed): (Option<String>, Option<String>, bool) = runtime().block_on(async {
        let pool = PgPoolOptions::new().connect(&url).await.unwrap();
        let row = sqlx::query(
            "SELECT window_start::text AS start, window_end::text AS end,
                    EXISTS (SELECT 1 FROM pg_indexes
                            WHERE schemaname = current_schema()
                              AND indexname = 'rustrag_chunks_window') AS indexed
             FROM rustrag_chunks WHERE workspace = $1",
        )
        .bind("legacy")
        .fetch_one(&pool)
        .await
        .unwrap();
        (
            row.try_get("start").unwrap(),
            row.try_get("end").unwrap(),
            row.try_get("indexed").unwrap(),
        )
    });
    assert_eq!(start.as_deref(), Some("2020-01-01"));
    assert_eq!(end.as_deref(), Some("2022-01-01"));
    assert!(indexed);
}

#[test]
fn postgres_names_create_and_delete() {
    let Some(base) = database() else {
        return;
    };
    let schema = Schema::new(&base);
    let url = schema.url.clone();

    Workspace::create_postgres(&url, "alpha")
        .unwrap()
        .save()
        .unwrap();
    Workspace::create_postgres(&url, "beta")
        .unwrap()
        .save()
        .unwrap();
    assert_eq!(
        Workspace::postgres_names(&url).unwrap(),
        vec!["alpha".to_string(), "beta".to_string()]
    );
    assert!(Workspace::create_postgres(&url, "alpha").is_err());
    assert!(Workspace::open_postgres(&url, "missing").is_err());

    let opened = Workspace::open_or_create_postgres(&url, "gamma").unwrap();
    assert!(opened.is_postgres());
    opened.save().unwrap();
    assert_eq!(Workspace::postgres_names(&url).unwrap().len(), 3);

    assert!(Workspace::delete_postgres(&url, "alpha").unwrap());
    assert!(!Workspace::delete_postgres(&url, "alpha").unwrap());
    assert_eq!(
        Workspace::postgres_names(&url).unwrap(),
        vec!["beta".to_string(), "gamma".to_string()]
    );

    let registry = rustrag::store::WorkspaceRegistry::postgres("postgres", &url);
    assert!(registry.is_postgres());
    assert_eq!(
        registry.names().unwrap(),
        Workspace::postgres_names(&url).unwrap()
    );
    assert!(registry.open("beta").unwrap().is_postgres());
    assert!(registry.open("alpha").is_err());
    assert!(registry.open_or_create("delta").unwrap().is_postgres());
    assert_eq!(registry.list().unwrap().len(), 3);
}

#[test]
fn copies_a_file_workspace_into_postgres() {
    let Some(base) = database() else {
        return;
    };
    let schema = Schema::new(&base);
    let url = schema.url.clone();
    let analyzer = analyzer();
    let root = temp_root("copy");
    let mut file = Workspace::create(&root).unwrap();
    index_document(
        &mut file,
        "Арендатор вправе расторгнуть договор при неуплате.",
        "rent.txt",
        DocumentMeta::default(),
        &analyzer,
        &options(),
    )
    .unwrap();
    let big = vec![0x33u8; ASSET_INLINE_LIMIT + 3];
    let document = file.documents()[0].id.clone();
    let asset = AssetRecord::from_bytes(&big, "image/png", "media/scheme.png", "Схема");
    file.add_assets(vec![asset.clone()], &document);
    file.save().unwrap();
    // Reopen so the asset is blob-backed and its bytes must be materialized
    // from the source blob store, not from an in-memory record.
    drop(file);
    let file = Workspace::open(&root).unwrap();
    assert!(file.asset(&asset.id).unwrap().is_blob_backed());

    let mut target = Workspace::create_postgres(&url, "copy").unwrap();
    target.copy_records_from(&file).unwrap();
    target.save().unwrap();
    let loaded = Workspace::open_postgres(&url, "copy").unwrap();
    assert_eq!(loaded.documents().len(), 1);
    assert_eq!(loaded.chunks().len(), file.chunks().len());
    assert_eq!(loaded.chunks()[0].content, file.chunks()[0].content);
    assert_eq!(
        loaded.asset_bytes(&asset.id).unwrap(),
        big,
        "the copy must publish the source blob into the target backend"
    );
    let analysis = analyzer.analyze("арендатор расторгнуть", None);
    assert!(!loaded
        .search_bm25(&analysis, 5, Date::parse("2024-01-01").unwrap())
        .is_empty());

    std::fs::remove_dir_all(root).unwrap();
}

/// Raw `(ord, natural key, content hash, xmin)` rows of one table.
///
/// `key` is a SQL expression over the row (`id` or a payload field). `xmin`
/// changes whenever PostgreSQL rewrites a row, so an unchanged row keeps it.
fn raw_rows(url: &str, table: &str, key: &str) -> Vec<(i64, String, Option<String>, String)> {
    let sql = format!(
        "SELECT ord, {key} AS key, content_hash, xmin::text AS xmin \
         FROM {table} ORDER BY workspace, ord"
    );
    runtime().block_on(async move {
        let pool = PgPoolOptions::new().connect(url).await.unwrap();
        let rows = sqlx::query(&sql).fetch_all(&pool).await.unwrap();
        rows.iter()
            .map(|row| {
                (
                    row.try_get::<i64, _>("ord").unwrap(),
                    row.try_get::<String, _>("key").unwrap(),
                    row.try_get::<Option<String>, _>("content_hash").unwrap(),
                    row.try_get::<String, _>("xmin").unwrap(),
                )
            })
            .collect()
    })
}

fn dense_ords(rows: &[(i64, String, Option<String>, String)]) -> Vec<i64> {
    rows.iter().map(|row| row.0).collect()
}

#[test]
fn incremental_save_keeps_unchanged_rows_and_rewrites_only_the_difference() {
    let Some(base) = database() else {
        return;
    };
    let schema = Schema::new(&base);
    let url = schema.url.clone();
    let analyzer = analyzer();

    let mut workspace = Workspace::create_postgres(&url, "legal").unwrap();
    index_document(
        &mut workspace,
        "Первый документ. Должник обязан возместить убытки кредитора.",
        "one.txt",
        DocumentMeta::default(),
        &analyzer,
        &options(),
    )
    .unwrap();
    index_document(
        &mut workspace,
        "Второй документ. Кредитор вправе требовать неустойку.",
        "two.txt",
        DocumentMeta::default(),
        &analyzer,
        &options(),
    )
    .unwrap();
    assert_eq!(workspace.documents().len(), 2);
    let first_document = workspace.documents()[0].id.clone();
    let second_document = workspace.documents()[1].id.clone();
    let first_chunk = workspace
        .chunks()
        .iter()
        .find(|chunk| chunk.file_path == "one.txt")
        .unwrap()
        .id
        .clone();
    let second_chunk = workspace
        .chunks()
        .iter()
        .find(|chunk| chunk.file_path == "two.txt")
        .unwrap()
        .id
        .clone();

    workspace
        .add_records(
            vec![
                StoredEntity {
                    name: "Должник".into(),
                    document_id: Some(first_document.clone()),
                    entity_type: "person".into(),
                    description: "обязанное лицо".into(),
                    source_ids: vec![first_chunk.clone()],
                    file_path: "one.txt".into(),
                    window: Window::default(),
                },
                StoredEntity {
                    name: "Кредитор".into(),
                    document_id: Some(second_document.clone()),
                    entity_type: "person".into(),
                    description: "требующее лицо".into(),
                    source_ids: vec![second_chunk.clone()],
                    file_path: "two.txt".into(),
                    window: Window::default(),
                },
            ],
            vec![StoredRelation {
                src: "Должник".into(),
                tgt: "Кредитор".into(),
                document_id: Some(second_document.clone()),
                description: "обязан кредитору".into(),
                keywords: "убытки".into(),
                weight: 1.0,
                source_ids: vec![second_chunk.clone()],
                file_path: "two.txt".into(),
                window: Window::default(),
            }],
            vec![
                VectorRecord {
                    kind: VectorKind::Entity,
                    id: "Должник".into(),
                    vector: vec![0.1, 0.2],
                },
                VectorRecord {
                    kind: VectorKind::Entity,
                    id: "Кредитор".into(),
                    vector: vec![0.3, 0.4],
                },
                VectorRecord {
                    kind: VectorKind::Chunk,
                    id: first_chunk.clone(),
                    vector: vec![0.5, 0.6],
                },
                VectorRecord {
                    kind: VectorKind::Chunk,
                    id: second_chunk.clone(),
                    vector: vec![0.7, 0.8],
                },
            ],
        )
        .unwrap();
    workspace.save().unwrap();

    let tables = [
        ("rustrag_documents", "id"),
        ("rustrag_chunks", "id"),
        ("rustrag_entities", "payload->>'name'"),
        ("rustrag_relations", "payload->>'src'"),
        ("rustrag_vectors", "id"),
    ];
    let snapshot = || {
        tables
            .iter()
            .map(|(table, key)| raw_rows(&url, table, key))
            .collect::<Vec<_>>()
    };
    let before = snapshot();
    for rows in &before {
        assert!(!rows.is_empty());
        assert_eq!(dense_ords(rows), (0..rows.len() as i64).collect::<Vec<_>>());
        assert!(rows.iter().all(|row| row.2.is_some()));
    }

    // Saving an unchanged workspace must not touch a single row.
    let unchanged = Workspace::open_postgres(&url, "legal").unwrap();
    unchanged.save().unwrap();
    assert_eq!(snapshot(), before);

    let mut changed = Workspace::open_postgres(&url, "legal").unwrap();
    changed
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
    let report = changed
        .remove_documents(std::slice::from_ref(&second_document))
        .unwrap();
    assert_eq!(report.documents, 1);
    assert_eq!(report.entities, 1);
    assert_eq!(report.relations, 1);
    changed
        .add_records(
            vec![StoredEntity {
                name: "Поручитель".into(),
                document_id: None,
                entity_type: "person".into(),
                description: "новое лицо".into(),
                source_ids: Vec::new(),
                file_path: "manual".into(),
                window: Window::default(),
            }],
            Vec::new(),
            vec![VectorRecord {
                kind: VectorKind::Entity,
                id: "Поручитель".into(),
                vector: vec![0.9, 1.0],
            }],
        )
        .unwrap();
    changed.save().unwrap();

    let documents = raw_rows(&url, "rustrag_documents", "id");
    assert_eq!(dense_ords(&documents), vec![0]);
    assert_eq!(documents[0].1, first_document);

    let chunks = raw_rows(&url, "rustrag_chunks", "id");
    assert_eq!(dense_ords(&chunks), vec![0]);
    assert_eq!(chunks[0].1, first_chunk);

    let entities = raw_rows(&url, "rustrag_entities", "payload->>'name'");
    assert_eq!(dense_ords(&entities), vec![0, 1]);
    assert_eq!(
        entities
            .iter()
            .map(|row| row.1.as_str())
            .collect::<Vec<_>>(),
        vec!["Должник", "Поручитель"]
    );
    assert!(entities.iter().all(|row| row.2.is_some()));

    let relations = raw_rows(&url, "rustrag_relations", "payload->>'src'");
    assert!(relations.is_empty());

    let vectors = raw_rows(&url, "rustrag_vectors", "id");
    assert_eq!(dense_ords(&vectors), vec![0, 1, 2]);
    assert_eq!(
        vectors.iter().map(|row| row.1.as_str()).collect::<Vec<_>>(),
        vec!["Должник", first_chunk.as_str(), "Поручитель"]
    );

    let reopened = Workspace::open_postgres(&url, "legal").unwrap();
    assert_eq!(reopened.documents().len(), 1);
    assert_eq!(reopened.documents()[0].id, first_document);
    assert_eq!(reopened.chunks().len(), 1);
    assert_eq!(reopened.chunks()[0].id, first_chunk);
    assert_eq!(reopened.entities().len(), 2);
    assert_eq!(reopened.entities()[0].name, "Должник");
    assert_eq!(reopened.entities()[0].description, "изменённое лицо");
    assert_eq!(reopened.entities()[1].name, "Поручитель");
    assert!(reopened.relations().is_empty());
    assert_eq!(
        reopened
            .vectors()
            .iter()
            .map(|vector| (vector.kind, vector.id.as_str()))
            .collect::<Vec<_>>(),
        vec![
            (VectorKind::Entity, "Должник"),
            (VectorKind::Chunk, first_chunk.as_str()),
            (VectorKind::Entity, "Поручитель"),
        ]
    );
    assert_eq!(reopened.vectors()[0].vector, vec![0.1, 0.2]);
    assert_eq!(reopened.vectors()[1].vector, vec![0.5, 0.6]);
    assert_eq!(reopened.vectors()[2].vector, vec![0.9, 1.0]);
}

#[test]
fn assets_round_trip_descriptions_update_and_owners_remove_them() {
    let Some(base) = database() else {
        return;
    };
    let schema = Schema::new(&base);
    let url = schema.url.clone();
    let bytes = b"\x89PNG\r\n\x1a\nasset-bytes";

    let mut workspace = Workspace::create_postgres(&url, "legal").unwrap();
    index_document(
        &mut workspace,
        "Договор с печатью организации.",
        "doc.txt",
        DocumentMeta::default(),
        &analyzer(),
        &options(),
    )
    .unwrap();
    let document = workspace.documents()[0].id.clone();
    let asset = AssetRecord::from_bytes(bytes, "image/png", "media/image1.png", "Печать");
    assert_eq!(
        workspace.add_assets(vec![asset.clone()], &document),
        1,
        "a new asset is stored"
    );
    workspace.save().unwrap();
    drop(workspace);

    let reopened = Workspace::open_postgres(&url, "legal").unwrap();
    assert_eq!(reopened.assets().len(), 1);
    assert_eq!(reopened.assets()[0].id, asset.id);
    assert_eq!(reopened.assets()[0].bytes().unwrap(), bytes);
    assert_eq!(reopened.assets()[0].document_ids, vec![document.clone()]);
    // An unchanged save must not duplicate the asset row.
    reopened.save().unwrap();
    drop(reopened);

    let mut changed = Workspace::open_postgres(&url, "legal").unwrap();
    assert!(changed.set_asset_description(
        &asset.id,
        "Печать организации с гербом".into(),
        Some("openai:mock-vl".into())
    ));
    changed.save().unwrap();
    drop(changed);
    let after = Workspace::open_postgres(&url, "legal").unwrap();
    assert_eq!(
        after.asset(&asset.id).unwrap().description,
        "Печать организации с гербом"
    );
    drop(after);

    let mut deleted = Workspace::open_postgres(&url, "legal").unwrap();
    let report = deleted.remove_documents(&[document]).unwrap();
    assert_eq!(report.assets, 1);
    deleted.save().unwrap();
    drop(deleted);
    let empty = Workspace::open_postgres(&url, "legal").unwrap();
    assert!(empty.assets().is_empty());
}

#[test]
fn large_assets_use_the_postgres_blob_table() {
    let Some(base) = database() else {
        return;
    };
    let schema = Schema::new(&base);
    let url = schema.url.clone();
    let bytes = vec![0x5Au8; ASSET_INLINE_LIMIT + 11];

    let mut workspace = Workspace::create_postgres(&url, "legal").unwrap();
    index_document(
        &mut workspace,
        "План помещения с крупной схемой.",
        "plan.txt",
        DocumentMeta::default(),
        &analyzer(),
        &options(),
    )
    .unwrap();
    let document = workspace.documents()[0].id.clone();
    let asset = AssetRecord::from_bytes(&bytes, "image/png", "media/plan.png", "Схема");
    workspace.add_assets(vec![asset.clone()], &document);
    workspace.save().unwrap();
    drop(workspace);

    let reopened = Workspace::open_postgres(&url, "legal").unwrap();
    let stored = reopened.asset(&asset.id).expect("asset after reopen");
    assert!(
        stored.is_blob_backed(),
        "the record must not carry the bytes"
    );
    assert!(stored.data.is_empty());
    assert_eq!(reopened.asset_bytes(&asset.id).unwrap(), bytes);

    // An unchanged save keeps the row and the bytes readable.
    reopened.save().unwrap();
    drop(reopened);
    let again = Workspace::open_postgres(&url, "legal").unwrap();
    assert_eq!(again.asset_bytes(&asset.id).unwrap(), bytes);
}

fn temp_root(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "rustrag-pg-store-{}-{label}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&root).unwrap();
    root
}
