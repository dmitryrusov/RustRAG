//! Migration from the source's PostgreSQL backend.
//!
//! The reference implementation stores the same logical records as its JSON files, but in tables
//! whose names start with `LIGHTRAG_`:
//!
//! | Table | Content |
//! |---|---|
//! | `LIGHTRAG_DOC_FULL` | document id, `content`, `doc_name`, `meta` JSONB |
//! | `LIGHTRAG_DOC_CHUNKS` | chunk id, `full_doc_id`, `content`, `chunk_order_index` |
//! | `LIGHTRAG_VDB_ENTITY` | entity name, embedding text, `chunk_ids`, `content_vector` |
//! | `LIGHTRAG_VDB_RELATION` | `source_id`/`target_id`, embedding text, `chunk_ids`, vector |
//! | `LIGHTRAG_VDB_CHUNKS` | chunk embeddings, when a separate KV/vector split is used |
//! | `LIGHTRAG_DOC_STATUS` | document lifecycle rows (optional) |
//! | `LIGHTRAG_LLM_CACHE` | cached answers, keyed by the source's flattened key (optional) |
//!
//! Rows are filtered by the source's `workspace` column. A database that holds
//! more than one workspace is rejected unless [`migrate_postgres`] is
//! given one explicitly (CLI: `--source-workspace`).
//!
//! Entities and relations are rebuilt from the vector tables rather than from
//! `PGGraphStorage`/Apache AGE. Those tables carry the name, the embedding
//! text and the source chunk ids — everything retrieval needs — and they exist
//! in every PostgreSQL deployment, with or without the AGE graph extension.
//! Entity type is therefore `UNKNOWN`, and relation weight is
//! `max(1, distinct source chunks)` because the graph edge is not read.
//!
//! Embeddings are read as text (`content_vector::text`) and parsed here, so
//! the migration needs no `pgvector` client crate and accepts both the
//! `[1,2,3]` pgvector literal and the `{1,2,3}` array literal. Vectors must
//! share one dimension; a vector of another size is skipped and counted,
//! because a mixed-dimension store would silently disable the vector branch.
//!
//! The connection string is used as given (TLS is not negotiated) and is
//! redacted in the report: only the user name, host and database are shown.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Duration;

use serde_json::{json, Map, Value};
use sqlx::postgres::{PgPool, PgPoolOptions};
use sqlx::Row;

use super::documents::build_documents;
use super::graph::record_scope;
use super::{pair, relation_key, MigrateOptions, MigrationReport};
use crate::bm25::Analyzer;
use crate::error::{Error, Result};
use crate::store::records::{StoredEntity, StoredRelation, VectorKind, VectorRecord, Window};

use super::payload::{
    entity_description, json_string_array, merge_source_ids, parse_vector_literal,
    push_vector_record, redact_url, relation_content_parts, relation_weight, retain_one_dimension,
};

mod status;

/// Migrate a reference implementation PostgreSQL workspace into a workspace directory.
///
/// `url` is a `postgres://user:password@host:port/database` connection string;
/// the target tables are resolved through the connection's `search_path`, so a
/// non-default schema can be selected with `?options=-csearch_path%3Dname`.
/// `source_workspace` selects the source's `workspace` column; when `None`, the
/// database must contain exactly one workspace with chunks.
///
/// The function owns a current-thread Tokio runtime and therefore must not be
/// called from inside an async runtime; it is meant for the CLI and for
/// blocking worker threads.
///
/// # Errors
///
/// Connection failures, a missing `LIGHTRAG_DOC_CHUNKS` table, an ambiguous or
/// unknown source workspace, and the same destination rules as
/// [`migrate_source`](super::migrate_source): a non-empty workspace needs
/// [`MigrateOptions::force`]. Individually broken rows are skipped and counted.
pub fn migrate_postgres(
    url: &str,
    source_workspace: Option<&str>,
    workspace: impl AsRef<Path>,
    analyzer: &Analyzer,
    options: &MigrateOptions,
) -> Result<MigrationReport> {
    super::block_on_migration(
        "postgres",
        migrate_inner(url, source_workspace, workspace.as_ref(), analyzer, options),
    )
}

async fn migrate_inner(
    url: &str,
    source_workspace: Option<&str>,
    workspace: &Path,
    analyzer: &Analyzer,
    options: &MigrateOptions,
) -> Result<MigrationReport> {
    let mut report = MigrationReport {
        source: redact_url(url),
        workspace: workspace.display().to_string(),
        dry_run: options.dry_run,
        ..Default::default()
    };
    let pool = PgPoolOptions::new()
        .max_connections(2)
        .acquire_timeout(Duration::from_secs(15))
        .connect(url)
        .await
        .map_err(|error| Error::Message(format!("cannot connect to PostgreSQL: {error}")))?;

    if !table_exists(&pool, "lightrag_doc_chunks").await? {
        return Err(Error::Message(format!(
            "{}: LIGHTRAG_DOC_CHUNKS not found; is this a reference implementation PostgreSQL database?",
            report.source
        )));
    }
    let workspace_name = resolve_workspace(&pool, source_workspace).await?;

    let (docs_map, chunks_map) = read_documents(&pool, &workspace_name, &mut report).await?;
    let super::documents::BuiltDocuments {
        documents,
        doc_windows,
        chunk_doc,
        chunk_ids,
        chunk_count,
    } = build_documents(
        &chunks_map,
        docs_map.as_ref(),
        analyzer,
        options,
        &mut report,
    );

    let (entities, relations) = read_graph(
        &pool,
        &workspace_name,
        &chunk_doc,
        &doc_windows,
        options,
        &mut report,
    )
    .await?;
    let entity_names: HashSet<String> = entities.iter().map(|entity| entity.name.clone()).collect();
    let relation_ids: HashSet<String> = relations
        .iter()
        .map(|relation| relation_key(&relation.src, &relation.tgt))
        .collect();

    let mut vector_records = Vec::new();
    read_chunk_vectors(
        &pool,
        &workspace_name,
        &chunk_ids,
        &mut vector_records,
        &mut report,
    )
    .await?;
    read_entity_vectors(
        &pool,
        &workspace_name,
        &entity_names,
        &mut vector_records,
        &mut report,
    )
    .await?;
    read_relation_vectors(
        &pool,
        &workspace_name,
        &relation_ids,
        &mut vector_records,
        &mut report,
    )
    .await?;
    retain_one_dimension(&mut vector_records, &mut report);
    let (doc_statuses, llm_cache) =
        status::read_records(&pool, &workspace_name, &mut report).await?;

    report.documents = documents.len();
    report.chunks = chunk_count;
    report.entities = entities.len();
    report.relations = relations.len();
    report.doc_statuses = doc_statuses.len();
    report.llm_cache = llm_cache.len();
    for vector in &vector_records {
        match vector.kind {
            VectorKind::Chunk => report.vectors.chunk += 1,
            VectorKind::Entity => report.vectors.entity += 1,
            VectorKind::Relation => report.vectors.relation += 1,
        }
    }

    if options.dry_run {
        return Ok(report);
    }
    super::persist(
        workspace,
        documents,
        entities,
        relations,
        vector_records,
        doc_statuses,
        llm_cache,
        options,
        &mut report,
    )?;
    Ok(report)
}

/// Reads `LIGHTRAG_DOC_FULL` and `LIGHTRAG_DOC_CHUNKS` into the source's JSON
/// object shapes so the file-based document builder handles them unchanged.
async fn read_documents(
    pool: &PgPool,
    workspace: &str,
    report: &mut MigrationReport,
) -> Result<(Option<Map<String, Value>>, Map<String, Value>)> {
    let docs_map = if table_exists(pool, "lightrag_doc_full").await? {
        let rows = sqlx::query(
            "SELECT id, COALESCE(content, '') AS content, COALESCE(doc_name, '') AS doc_name, \
             COALESCE(meta::text, '{}') AS meta \
             FROM LIGHTRAG_DOC_FULL WHERE workspace = $1 ORDER BY id",
        )
        .bind(workspace)
        .fetch_all(pool)
        .await
        .map_err(|error| sql_error("reading LIGHTRAG_DOC_FULL", error))?;
        let mut map = Map::new();
        for row in rows {
            let id: String = row.get("id");
            let mut object = Map::new();
            object.insert("content".into(), Value::String(row.get("content")));
            object.insert("file_path".into(), Value::String(row.get("doc_name")));
            let meta: String = row.get("meta");
            match serde_json::from_str::<Value>(&meta) {
                Ok(Value::Object(meta)) => {
                    object.insert("metadata".into(), Value::Object(meta));
                }
                Ok(_) => {}
                Err(error) => {
                    report.warn(format!("document {id}: ignoring unreadable meta: {error}"));
                }
            }
            map.insert(id, Value::Object(object));
        }
        Some(map)
    } else {
        report.warn("LIGHTRAG_DOC_FULL not found; documents rebuilt from their chunks");
        None
    };

    let rows = sqlx::query(
        "SELECT id, COALESCE(content, '') AS content, COALESCE(full_doc_id, '') AS full_doc_id, \
         COALESCE(file_path, '') AS file_path, chunk_order_index \
         FROM LIGHTRAG_DOC_CHUNKS WHERE workspace = $1 ORDER BY id",
    )
    .bind(workspace)
    .fetch_all(pool)
    .await
    .map_err(|error| sql_error("reading LIGHTRAG_DOC_CHUNKS", error))?;
    let mut chunks_map = Map::new();
    for row in rows {
        let id: String = row.get("id");
        let mut object = Map::new();
        object.insert("content".into(), Value::String(row.get("content")));
        object.insert("full_doc_id".into(), Value::String(row.get("full_doc_id")));
        object.insert("file_path".into(), Value::String(row.get("file_path")));
        if let Some(order) = row.get::<Option<i32>, _>("chunk_order_index") {
            if order >= 0 {
                object.insert("chunk_order_index".into(), json!(order));
            }
        }
        chunks_map.insert(id, Value::Object(object));
    }
    Ok((docs_map, chunks_map))
}

/// Rebuilds entities and relations from the vector-store tables.
async fn read_graph(
    pool: &PgPool,
    workspace: &str,
    chunk_doc: &HashMap<String, String>,
    doc_windows: &HashMap<String, Window>,
    options: &MigrateOptions,
    report: &mut MigrationReport,
) -> Result<(Vec<StoredEntity>, Vec<StoredRelation>)> {
    let mut entities: Vec<StoredEntity> = Vec::new();
    let mut entity_index: HashMap<String, usize> = HashMap::new();
    if table_exists(pool, "lightrag_vdb_entity").await? {
        let rows = sqlx::query(
            "SELECT COALESCE(entity_name, '') AS name, COALESCE(content, '') AS content, \
             COALESCE(file_path, '') AS file_path, \
             COALESCE(to_jsonb(chunk_ids)::text, '[]') AS chunk_ids \
             FROM LIGHTRAG_VDB_ENTITY WHERE workspace = $1 ORDER BY entity_name, id",
        )
        .bind(workspace)
        .fetch_all(pool)
        .await
        .map_err(|error| sql_error("reading LIGHTRAG_VDB_ENTITY", error))?;
        for row in rows {
            let name = row.get::<String, _>("name").trim().to_string();
            if name.is_empty() {
                report.skip("entities_without_name", 1);
                continue;
            }
            let content: String = row.get("content");
            let source_ids = json_string_array(&row.get::<String, _>("chunk_ids"));
            if let Some(position) = entity_index.get(&name).copied() {
                merge_source_ids(&mut entities[position].source_ids, source_ids);
                continue;
            }
            let (document_id, window) =
                record_scope(&source_ids, chunk_doc, doc_windows, options.edition);
            entity_index.insert(name.clone(), entities.len());
            entities.push(StoredEntity {
                description: entity_description(&name, &content),
                name,
                document_id,
                entity_type: "UNKNOWN".to_string(),
                source_ids,
                file_path: row.get("file_path"),
                window,
            });
        }
    } else {
        report.warn("LIGHTRAG_VDB_ENTITY not found; entity records were not imported");
    }

    let mut relations: Vec<StoredRelation> = Vec::new();
    let mut relation_index: HashMap<(String, String), usize> = HashMap::new();
    if table_exists(pool, "lightrag_vdb_relation").await? {
        let rows = sqlx::query(
            "SELECT COALESCE(source_id, '') AS source_id, COALESCE(target_id, '') AS target_id, \
             COALESCE(content, '') AS content, COALESCE(file_path, '') AS file_path, \
             COALESCE(to_jsonb(chunk_ids)::text, '[]') AS chunk_ids \
             FROM LIGHTRAG_VDB_RELATION WHERE workspace = $1 ORDER BY source_id, target_id, id",
        )
        .bind(workspace)
        .fetch_all(pool)
        .await
        .map_err(|error| sql_error("reading LIGHTRAG_VDB_RELATION", error))?;
        for row in rows {
            let (src, tgt) = pair(
                row.get::<String, _>("source_id").trim(),
                row.get::<String, _>("target_id").trim(),
            );
            if src.is_empty() || tgt.is_empty() {
                report.skip("relations_without_endpoints", 1);
                continue;
            }
            let source_ids = json_string_array(&row.get::<String, _>("chunk_ids"));
            let key = (src.clone(), tgt.clone());
            if let Some(position) = relation_index.get(&key).copied() {
                merge_source_ids(&mut relations[position].source_ids, source_ids.clone());
                let weight = relation_weight(&relations[position].source_ids);
                relations[position].weight = weight;
                continue;
            }
            let (keywords, description) = relation_content_parts(&row.get::<String, _>("content"));
            let (document_id, window) =
                record_scope(&source_ids, chunk_doc, doc_windows, options.edition);
            relation_index.insert(key, relations.len());
            relations.push(StoredRelation {
                weight: relation_weight(&source_ids),
                src,
                tgt,
                document_id,
                description,
                keywords,
                source_ids,
                file_path: row.get("file_path"),
                window,
            });
        }
    } else {
        report.warn("LIGHTRAG_VDB_RELATION not found; relation records were not imported");
    }

    Ok((entities, relations))
}

async fn read_chunk_vectors(
    pool: &PgPool,
    workspace: &str,
    chunk_ids: &HashSet<String>,
    out: &mut Vec<VectorRecord>,
    report: &mut MigrationReport,
) -> Result<()> {
    if !table_has_column(pool, "lightrag_vdb_chunks", "content_vector").await? {
        return Ok(());
    }
    let rows = sqlx::query(
        "SELECT id, content_vector::text AS vector FROM LIGHTRAG_VDB_CHUNKS \
         WHERE workspace = $1 AND content_vector IS NOT NULL ORDER BY id",
    )
    .bind(workspace)
    .fetch_all(pool)
    .await
    .map_err(|error| sql_error("reading chunk vectors", error))?;
    for row in rows {
        let id: String = row.get("id");
        if !chunk_ids.contains(&id) {
            report.skip("vectors_without_record", 1);
            continue;
        }
        push_vector(
            out,
            report,
            VectorKind::Chunk,
            id,
            row.get::<String, _>("vector"),
        );
    }
    Ok(())
}

async fn read_entity_vectors(
    pool: &PgPool,
    workspace: &str,
    names: &HashSet<String>,
    out: &mut Vec<VectorRecord>,
    report: &mut MigrationReport,
) -> Result<()> {
    if !table_has_column(pool, "lightrag_vdb_entity", "content_vector").await? {
        return Ok(());
    }
    let rows = sqlx::query(
        "SELECT COALESCE(entity_name, '') AS name, content_vector::text AS vector \
         FROM LIGHTRAG_VDB_ENTITY WHERE workspace = $1 AND content_vector IS NOT NULL \
         ORDER BY entity_name, id",
    )
    .bind(workspace)
    .fetch_all(pool)
    .await
    .map_err(|error| sql_error("reading entity vectors", error))?;
    for row in rows {
        let name = row.get::<String, _>("name").trim().to_string();
        if !names.contains(&name) {
            report.skip("vectors_without_record", 1);
            continue;
        }
        push_vector(
            out,
            report,
            VectorKind::Entity,
            name,
            row.get::<String, _>("vector"),
        );
    }
    Ok(())
}

async fn read_relation_vectors(
    pool: &PgPool,
    workspace: &str,
    relation_ids: &HashSet<String>,
    out: &mut Vec<VectorRecord>,
    report: &mut MigrationReport,
) -> Result<()> {
    if !table_has_column(pool, "lightrag_vdb_relation", "content_vector").await? {
        return Ok(());
    }
    let rows = sqlx::query(
        "SELECT COALESCE(source_id, '') AS source_id, COALESCE(target_id, '') AS target_id, \
         content_vector::text AS vector FROM LIGHTRAG_VDB_RELATION \
         WHERE workspace = $1 AND content_vector IS NOT NULL ORDER BY source_id, target_id, id",
    )
    .bind(workspace)
    .fetch_all(pool)
    .await
    .map_err(|error| sql_error("reading relation vectors", error))?;
    for row in rows {
        let key = relation_key(
            row.get::<String, _>("source_id").trim(),
            row.get::<String, _>("target_id").trim(),
        );
        if !relation_ids.contains(&key) {
            report.skip("vectors_without_record", 1);
            continue;
        }
        push_vector(
            out,
            report,
            VectorKind::Relation,
            key,
            row.get::<String, _>("vector"),
        );
    }
    Ok(())
}

fn push_vector(
    out: &mut Vec<VectorRecord>,
    report: &mut MigrationReport,
    kind: VectorKind,
    id: String,
    raw: String,
) {
    match parse_vector_literal(&raw) {
        Some(vector) => push_vector_record(out, report, kind, id, vector),
        None => report.skip("unreadable_vectors", 1),
    }
}

/// Resolves the source's `workspace` column.
async fn resolve_workspace(pool: &PgPool, requested: Option<&str>) -> Result<String> {
    let rows = sqlx::query(
        "SELECT DISTINCT workspace FROM LIGHTRAG_DOC_CHUNKS \
         WHERE workspace IS NOT NULL ORDER BY workspace",
    )
    .fetch_all(pool)
    .await
    .map_err(|error| sql_error("listing workspaces", error))?;
    let workspaces: Vec<String> = rows.iter().map(|row| row.get("workspace")).collect();
    match requested {
        Some(name) => {
            if workspaces.iter().any(|workspace| workspace == name) {
                Ok(name.to_string())
            } else {
                Err(Error::Message(format!(
                    "workspace {name:?} has no chunks; available: {}",
                    list_or_none(&workspaces)
                )))
            }
        }
        None => match workspaces.as_slice() {
            [] => Err(Error::Message(
                "LIGHTRAG_DOC_CHUNKS has no rows to migrate".into(),
            )),
            [only] => Ok(only.clone()),
            many => Err(Error::Message(format!(
                "database holds {} workspaces ({}); pass --source-workspace",
                many.len(),
                list_or_none(many)
            ))),
        },
    }
}

fn list_or_none(workspaces: &[String]) -> String {
    if workspaces.is_empty() {
        "none".to_string()
    } else {
        workspaces.join(", ")
    }
}

async fn table_exists(pool: &PgPool, table: &str) -> Result<bool> {
    let row = sqlx::query("SELECT to_regclass($1) IS NOT NULL AS present")
        .bind(table)
        .fetch_one(pool)
        .await
        .map_err(|error| sql_error("checking a table", error))?;
    Ok(row.get::<bool, _>("present"))
}

async fn table_has_column(pool: &PgPool, table: &str, column: &str) -> Result<bool> {
    if !table_exists(pool, table).await? {
        return Ok(false);
    }
    let row = sqlx::query(
        "SELECT EXISTS (SELECT 1 FROM pg_attribute \
         WHERE attrelid = to_regclass($1) AND attname = $2 AND NOT attisdropped) AS present",
    )
    .bind(table)
    .bind(column)
    .fetch_one(pool)
    .await
    .map_err(|error| sql_error("checking a column", error))?;
    Ok(row.get::<bool, _>("present"))
}

fn sql_error(operation: &str, error: sqlx::Error) -> Error {
    Error::Message(format!("postgres {operation}: {error}"))
}
