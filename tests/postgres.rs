//! Migration from the source's PostgreSQL backend.
//!
//! The test needs a real server with the `vector` extension and is skipped when
//! `RUSTRAG_TEST_PG_URL` is unset:
//!
//! ```text
//! docker run -d --rm --name rustrag-pg -e POSTGRES_PASSWORD=rustrag -p 55432:5432 \
//!   pgvector/pgvector:pg18
//! $env:RUSTRAG_TEST_PG_URL = "postgres://postgres:rustrag@127.0.0.1:55432/postgres"
//! cargo test --offline --test postgres
//! ```
//!
//! Every run creates a uniquely named schema, seeds a source-shaped store and
//! drops the schema afterwards.

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use rustrag::edition::Date;
use rustrag::store::records::{DocStatus, VectorKind};
use rustrag::store::Workspace;
use rustrag::{migrate_postgres, Analyzer, Lemmatizer, MigrateOptions};
use serde_json::{json, Value};
use sqlx::postgres::PgPoolOptions;

fn temp_root(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "rustrag-postgres-{}-{name}-{nanos}",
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

/// Adds `search_path` (or another option) to a PostgreSQL URL.
fn with_search_path(base: &str, schema: &str) -> String {
    let separator = if base.contains('?') { '&' } else { '?' };
    format!("{base}{separator}options=-csearch_path%3D{schema}")
}

async fn seed(url: &str, schema: &str) {
    let pool = PgPoolOptions::new()
        .max_connections(2)
        .connect(url)
        .await
        .unwrap();
    sqlx::query(&format!("DROP SCHEMA IF EXISTS \"{schema}\" CASCADE"))
        .execute(&pool)
        .await
        .unwrap();
    sqlx::query(&format!("CREATE SCHEMA \"{schema}\""))
        .execute(&pool)
        .await
        .unwrap();
    sqlx::query("CREATE EXTENSION IF NOT EXISTS vector")
        .execute(&pool)
        .await
        .expect("the test server needs pgvector");

    let ddl = format!(
        r#"
        CREATE TABLE "{schema}".LIGHTRAG_DOC_FULL (
            id VARCHAR(255), workspace VARCHAR(255), doc_name VARCHAR(1024),
            content TEXT, meta JSONB, PRIMARY KEY (workspace, id));
        CREATE TABLE "{schema}".LIGHTRAG_DOC_CHUNKS (
            id VARCHAR(255), workspace VARCHAR(255), full_doc_id VARCHAR(256),
            chunk_order_index INTEGER, tokens INTEGER, content TEXT, file_path TEXT,
            PRIMARY KEY (workspace, id));
        CREATE TABLE "{schema}".LIGHTRAG_VDB_CHUNKS (
            id VARCHAR(255), workspace VARCHAR(255), content_vector vector(4),
            PRIMARY KEY (workspace, id));
        CREATE TABLE "{schema}".LIGHTRAG_VDB_ENTITY (
            id VARCHAR(255), workspace VARCHAR(255), entity_name VARCHAR(512),
            content TEXT, content_vector VECTOR, chunk_ids VARCHAR(255)[],
            file_path TEXT, PRIMARY KEY (workspace, id));
        CREATE TABLE "{schema}".LIGHTRAG_VDB_RELATION (
            id VARCHAR(255), workspace VARCHAR(255), source_id VARCHAR(512),
            target_id VARCHAR(512), content TEXT, content_vector vector(4),
            chunk_ids VARCHAR(255)[], file_path TEXT, PRIMARY KEY (workspace, id));
        "#
    );
    for statement in ddl.split(';').map(str::trim).filter(|sql| !sql.is_empty()) {
        sqlx::query(statement).execute(&pool).await.unwrap();
    }

    // Two documents with edition metadata, one chunk each.
    sqlx::query(&format!(
        "INSERT INTO \"{schema}\".LIGHTRAG_DOC_FULL (id, workspace, doc_name, content, meta) VALUES
         ('doc-a', 'demo', 'acts/gk-395.txt', 'Полный текст редакции.', '{{\"work\":\"gk_rf_395\",\"edition\":\"2024-01-01\"}}'),
         ('doc-b', 'demo', 'acts/case.txt', 'Полный текст дела.', '{{\"valid_from\":\"2023-05-01\"}}')"
    ))
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query(&format!(
        "INSERT INTO \"{schema}\".LIGHTRAG_DOC_CHUNKS
         (id, workspace, full_doc_id, chunk_order_index, tokens, content, file_path) VALUES
         ('chunk-a1', 'demo', 'doc-a', 0, 12, 'Должник ООО «Ромашка» не исполнил обязательство.', 'acts/gk-395.txt'),
         ('chunk-b1', 'demo', 'doc-b', 0, 9, 'Суд взыскал неустойку по статье 395 ГК РФ.', 'acts/case.txt'),
         ('chunk-o1', 'other', 'doc-o', 0, 4, 'Чужой workspace.', 'other.txt')"
    ))
    .execute(&pool)
    .await
    .unwrap();

    sqlx::query(&format!(
        "INSERT INTO \"{schema}\".LIGHTRAG_VDB_CHUNKS (id, workspace, content_vector) VALUES
         ('chunk-a1', 'demo', '[0.1,0.2,0.3,0.4]'),
         ('chunk-b1', 'demo', '[0.4,0.3,0.2,0.1]')"
    ))
    .execute(&pool)
    .await
    .unwrap();

    // The entity description lives after the first newline; one entity carries
    // an 8-dimensional vector that must not poison the 4-dimensional store.
    sqlx::query(&format!(
        "INSERT INTO \"{schema}\".LIGHTRAG_VDB_ENTITY
         (id, workspace, entity_name, content, content_vector, chunk_ids, file_path) VALUES
         ('e1', 'demo', 'ООО «Ромашка»', 'ООО «Ромашка»\nорганизация-должник', '[0.1,0.1,0.1,0.1]',
          ARRAY['chunk-a1'], 'acts/gk-395.txt'),
         ('e2', 'demo', 'ИП Иванов', 'ИП Иванов\nкредитор', '[0.2,0.2,0.2,0.2]',
          ARRAY['chunk-b1'], 'acts/case.txt'),
         ('e3', 'demo', 'Суд', 'Суд\nорган', '[0.3,0.3,0.3,0.3,0.3,0.3,0.3,0.3]',
          ARRAY['chunk-b1'], 'acts/case.txt'),
         ('eo', 'other', 'Чужой', 'Чужой\nне импортируется', '[0.9,0.9,0.9,0.9]',
          ARRAY['chunk-o1'], 'other.txt')"
    ))
    .execute(&pool)
    .await
    .unwrap();

    // Endpoints are stored reversed on purpose: the importer must sort them.
    sqlx::query(&format!(
        "INSERT INTO \"{schema}\".LIGHTRAG_VDB_RELATION
         (id, workspace, source_id, target_id, content, content_vector, chunk_ids, file_path) VALUES
         ('r1', 'demo', 'ООО «Ромашка»', 'ИП Иванов',
          'долг\tООО «Ромашка»\nИП Иванов\nобязательство нарушено', '[0.5,0.5,0.5,0.5]',
          ARRAY['chunk-a1','chunk-b1'], 'acts/gk-395.txt')"
    ))
    .execute(&pool)
    .await
    .unwrap();

    pool.close().await;
}

async fn drop_schema(url: &str, schema: &str) {
    let Ok(pool) = PgPoolOptions::new().connect(url).await else {
        return;
    };
    let _ = sqlx::query(&format!("DROP SCHEMA IF EXISTS \"{schema}\" CASCADE"))
        .execute(&pool)
        .await;
    pool.close().await;
}

/// A schema with chunks plus the two optional the reference implementation stores. Two workspaces
/// are present so the `workspace` filter is exercised; the cache holds one empty
/// answer that the importer must skip.
async fn seed_sidecar_tables(url: &str, schema: &str) {
    let pool = PgPoolOptions::new()
        .max_connections(2)
        .connect(url)
        .await
        .unwrap();
    sqlx::query(&format!("DROP SCHEMA IF EXISTS \"{schema}\" CASCADE"))
        .execute(&pool)
        .await
        .unwrap();
    sqlx::query(&format!("CREATE SCHEMA \"{schema}\""))
        .execute(&pool)
        .await
        .unwrap();

    let ddl = format!(
        r#"
        CREATE TABLE "{schema}".LIGHTRAG_DOC_CHUNKS (
            id VARCHAR(255), workspace VARCHAR(255), full_doc_id VARCHAR(256),
            chunk_order_index INTEGER, content TEXT, file_path TEXT,
            PRIMARY KEY (workspace, id));
        CREATE TABLE "{schema}".LIGHTRAG_DOC_STATUS (
            workspace VARCHAR(255) NOT NULL, id VARCHAR(255) NOT NULL,
            content_summary VARCHAR(255), content_length INT4, chunks_count INT4,
            status VARCHAR(64), file_path TEXT, chunks_list JSONB DEFAULT '[]'::jsonb,
            track_id VARCHAR(255), metadata JSONB DEFAULT '{{}}'::jsonb,
            error_msg TEXT, created_at TIMESTAMP, updated_at TIMESTAMP,
            PRIMARY KEY (workspace, id));
        CREATE TABLE "{schema}".LIGHTRAG_LLM_CACHE (
            workspace VARCHAR(255) NOT NULL, id VARCHAR(255) NOT NULL,
            original_prompt TEXT, return_value TEXT, chunk_id VARCHAR(255),
            cache_type VARCHAR(32), queryparam JSONB, create_time TIMESTAMP,
            PRIMARY KEY (workspace, id));
        "#
    );
    for statement in ddl.split(';').map(str::trim).filter(|sql| !sql.is_empty()) {
        sqlx::query(statement).execute(&pool).await.unwrap();
    }

    sqlx::query(&format!(
        "INSERT INTO \"{schema}\".LIGHTRAG_DOC_CHUNKS
         (id, workspace, full_doc_id, chunk_order_index, content, file_path) VALUES
         ('chunk-1', 'demo', 'doc-1', 0, 'Текст документа.', 'a.txt')"
    ))
    .execute(&pool)
    .await
    .unwrap();

    sqlx::query(&format!(
        "INSERT INTO \"{schema}\".LIGHTRAG_DOC_STATUS
         (workspace, id, content_summary, content_length, chunks_count, status, file_path,
          chunks_list, track_id, metadata, error_msg, created_at, updated_at) VALUES
         ('demo', 'doc-1', 'Первый', 14, 1, 'processed', 'a.txt',
          '[\"chunk-1\"]', 'track-1', '{{\"work\":\"gk_rf_395\"}}', NULL,
          '2024-01-01 00:00:00', '2024-01-02 00:00:00'),
         ('demo', 'doc-2', NULL, NULL, NULL, 'failed', 'b.txt',
          '[]', NULL, NULL, 'boom', '2024-01-01 00:00:00', '2024-01-01 00:00:00'),
         ('other', 'doc-x', 'Чужой', 5, 0, 'processed', 'other.txt',
          '[]', NULL, '{{}}', NULL, '2024-01-01 00:00:00', '2024-01-01 00:00:00')"
    ))
    .execute(&pool)
    .await
    .unwrap();

    sqlx::query(&format!(
        "INSERT INTO \"{schema}\".LIGHTRAG_LLM_CACHE
         (workspace, id, original_prompt, return_value, chunk_id, cache_type, queryparam,
          create_time) VALUES
         ('demo', 'mix:extract:abc123', 'prompt', 'Ответ из кеша', 'chunk-1', 'extract',
          '{{\"mode\":\"mix\"}}', '2024-05-01 00:00:00'),
         ('demo', 'mix:extract:def456', 'prompt', '', 'chunk-1', 'extract', NULL,
          '2024-05-01 00:00:00'),
         ('other', 'mix:extract:abc123', 'prompt', 'Чужой ответ', 'chunk-x', 'extract',
          NULL, '2024-05-01 00:00:00')"
    ))
    .execute(&pool)
    .await
    .unwrap();

    pool.close().await;
}

#[test]
fn migrates_doc_status_and_llm_cache_tables() {
    let Ok(base) = std::env::var("RUSTRAG_TEST_PG_URL") else {
        eprintln!("skipping: set RUSTRAG_TEST_PG_URL to a PostgreSQL URL");
        return;
    };
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let schema = format!("rustrag_side_{}_{nanos}", std::process::id());
    let runtime = runtime();
    runtime.block_on(seed_sidecar_tables(&base, &schema));
    let url = with_search_path(&base, &schema);
    let root = temp_root("status-cache");

    let report = migrate_postgres(
        &url,
        Some("demo"),
        &root,
        &analyzer(),
        &MigrateOptions::default(),
    )
    .unwrap();
    assert_eq!(report.doc_statuses, 2, "{report:?}");
    assert_eq!(report.llm_cache, 1, "{report:?}");
    assert_eq!(
        report.skipped.get("llm_cache_without_return").copied(),
        Some(1),
        "{report:?}"
    );

    {
        let workspace = Workspace::open(&root).unwrap();
        assert_eq!(workspace.doc_statuses().len(), 2);

        let full = workspace.doc_status("doc-1").expect("doc-1 status");
        assert_eq!(full.status, DocStatus::Processed);
        assert_eq!(full.track_id, "track-1");
        assert_eq!(full.content_summary, "Первый");
        assert_eq!(full.content_length, 14);
        assert_eq!(full.chunks_count, 1);
        assert_eq!(full.file_path, "a.txt");
        assert_eq!(full.metadata, json!({"work": "gk_rf_395"}));
        assert!(
            full.created_at.starts_with("2024-01-01"),
            "unexpected timestamp: {}",
            full.created_at
        );

        let defaults = workspace.doc_status("doc-2").expect("doc-2 status");
        assert_eq!(defaults.status, DocStatus::Failed);
        assert_eq!(defaults.content_summary, "");
        assert_eq!(defaults.chunks_count, 0);
        assert_eq!(defaults.track_id, "");
        assert_eq!(defaults.metadata, Value::Null);
        assert_eq!(defaults.error_msg.as_deref(), Some("boom"));
        assert!(
            workspace.doc_status("doc-x").is_none(),
            "another workspace's rows must not be imported"
        );

        let entries = workspace.llm_cache_entries();
        assert_eq!(entries.len(), 1, "{entries:?}");
        assert_eq!(entries[0].key, "mix:extract:abc123");
        assert_eq!(entries[0].response, "Ответ из кеша");
        assert!(entries[0].created_at > 0, "{entries:?}");
    }

    // A forced re-run keeps the target's rows: same ids/keys, no duplicates.
    let report = migrate_postgres(
        &url,
        Some("demo"),
        &root,
        &analyzer(),
        &MigrateOptions {
            force: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(report.doc_statuses, 0, "{report:?}");
    assert_eq!(report.llm_cache, 0, "{report:?}");
    assert_eq!(report.skipped.get("doc_status_exists"), Some(&2));
    assert_eq!(report.skipped.get("llm_cache_exists"), Some(&1));

    let workspace = Workspace::open(&root).unwrap();
    assert_eq!(workspace.doc_statuses().len(), 2);
    assert_eq!(workspace.llm_cache_entries().len(), 1);

    runtime.block_on(drop_schema(&url, &schema));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn migrates_a_source_postgres_workspace() {
    let Ok(base) = std::env::var("RUSTRAG_TEST_PG_URL") else {
        eprintln!("skipping: set RUSTRAG_TEST_PG_URL to a PostgreSQL+pgvector URL");
        return;
    };
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let schema = format!("rustrag_mig_{}_{nanos}", std::process::id());
    let runtime = runtime();
    runtime.block_on(seed(&base, &schema));
    let url = with_search_path(&base, &schema);
    let root = temp_root("workspace");
    let options = MigrateOptions::default();

    // More than one workspace in the database needs an explicit choice.
    let ambiguous = migrate_postgres(&url, None, &root, &analyzer(), &options);
    let message = ambiguous.unwrap_err().to_string();
    assert!(
        message.contains("--source-workspace"),
        "unexpected ambiguity error: {message}"
    );

    let report = migrate_postgres(&url, Some("demo"), &root, &analyzer(), &options).unwrap();
    assert_eq!(report.documents, 2, "{report:?}");
    assert_eq!(report.chunks, 2, "{report:?}");
    assert_eq!(report.entities, 3, "{report:?}");
    assert_eq!(report.relations, 1, "{report:?}");
    assert_eq!(report.vectors.chunk, 2, "{report:?}");
    assert_eq!(report.vectors.entity, 2, "{report:?}");
    assert_eq!(report.vectors.relation, 1, "{report:?}");
    assert_eq!(
        report.skipped.get("vectors_with_other_dimensions").copied(),
        Some(1),
        "{report:?}"
    );
    assert!(
        report.source.contains("***@"),
        "the password must not leak: {}",
        report.source
    );

    let workspace = Workspace::open(&root).unwrap();
    assert_eq!(workspace.documents().len(), 2);
    assert_eq!(workspace.chunks().len(), 2);

    let doc_a = workspace
        .documents()
        .iter()
        .find(|document| document.id == "doc-a")
        .expect("doc-a");
    assert_eq!(doc_a.work.as_deref(), Some("gk_rf_395"));
    assert_eq!(
        doc_a.window.valid_from,
        Some(Date::parse("2024-01-01").unwrap())
    );
    let doc_b = workspace
        .documents()
        .iter()
        .find(|document| document.id == "doc-b")
        .expect("doc-b");
    assert_eq!(
        doc_b.window.valid_from,
        Some(Date::parse("2023-05-01").unwrap())
    );

    let entity = workspace
        .entities()
        .iter()
        .find(|entity| entity.name == "ООО «Ромашка»")
        .expect("entity");
    assert_eq!(entity.description, "организация-должник");
    assert_eq!(entity.entity_type, "UNKNOWN");
    assert_eq!(entity.document_id.as_deref(), Some("doc-a"));

    let relation = workspace.relations().first().expect("relation");
    assert_eq!(relation.src, "ИП Иванов");
    assert_eq!(relation.tgt, "ООО «Ромашка»");
    assert_eq!(relation.keywords, "долг");
    assert_eq!(relation.description, "обязательство нарушено");
    assert_eq!(relation.weight, 2.0);
    assert_eq!(relation.source_ids.len(), 2);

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
    assert_eq!(workspace.vectors()[0].vector.len(), 4);

    // BM25 terms were rebuilt, so the imported text is searchable immediately.
    let hits = workspace.search_terms_all_dates(&["неустойку".to_string()], 5);
    assert_eq!(hits.len(), 1, "{hits:?}");
    assert_eq!(hits[0].chunk.id, "chunk-b1");

    runtime.block_on(drop_schema(&url, &schema));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn refuses_a_source_without_the_chunk_table() {
    let Ok(base) = std::env::var("RUSTRAG_TEST_PG_URL") else {
        eprintln!("skipping: set RUSTRAG_TEST_PG_URL to a PostgreSQL+pgvector URL");
        return;
    };
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let schema = format!("rustrag_empty_{}_{nanos}", std::process::id());
    let runtime = runtime();
    runtime.block_on(async {
        let pool = PgPoolOptions::new()
            .max_connections(1)
            .connect(&base)
            .await
            .unwrap();
        let _ = sqlx::query(&format!("DROP SCHEMA IF EXISTS \"{schema}\" CASCADE"))
            .execute(&pool)
            .await;
        let _ = sqlx::query(&format!("CREATE SCHEMA \"{schema}\""))
            .execute(&pool)
            .await;
        pool.close().await;
    });
    let url = with_search_path(&base, &schema);
    let root = temp_root("empty");
    let error = migrate_postgres(&url, None, &root, &analyzer(), &MigrateOptions::default())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("LIGHTRAG_DOC_CHUNKS"),
        "unexpected error: {error}"
    );
    runtime.block_on(drop_schema(&url, &schema));
    let _ = fs::remove_dir_all(root);
}
