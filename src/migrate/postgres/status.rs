//! Reads the source's PostgreSQL document status and LLM cache tables.
//!
//! Both tables are optional. An installation that predates them (or a hand-made
//! schema without them) migrates with an empty list instead of failing; the
//! columns `cache_type`, `chunk_id`, `original_prompt` and `create_time` are
//! probed too, because older variants may lack them.
//!
//! The rows are rebuilt in the JSON shapes the file importer reads, so the
//! conversion and skip policy stay in [`super::super::status`] and do not
//! branch on the backend. `LIGHTRAG_DOC_STATUS` is exported with `to_jsonb`, so
//! every column the reference implementation wrote keeps its own name; the cache table needs a
//! projection because `return_value` is the JSON `return` and `create_time` is
//! a `TIMESTAMP` that must become Unix seconds.

use serde_json::{json, Map, Value};
use sqlx::postgres::PgPool;
use sqlx::Row;

use super::{sql_error, table_exists, table_has_column};
use crate::error::Result;
use crate::migrate::status::{load_doc_statuses, load_llm_cache};
use crate::migrate::MigrationReport;
use crate::store::records::{DocStatusRecord, LlmCacheEntry};

/// Reads both optional stores for one the reference implementation workspace.
pub(super) async fn read_records(
    pool: &PgPool,
    workspace: &str,
    report: &mut MigrationReport,
) -> Result<(Vec<DocStatusRecord>, Vec<LlmCacheEntry>)> {
    let doc_statuses = read_doc_statuses(pool, workspace, report).await?;
    let llm_cache = read_llm_cache(pool, workspace, report).await?;
    Ok((doc_statuses, llm_cache))
}

async fn read_doc_statuses(
    pool: &PgPool,
    workspace: &str,
    report: &mut MigrationReport,
) -> Result<Vec<DocStatusRecord>> {
    if !table_exists(pool, "lightrag_doc_status").await? {
        return Ok(Vec::new());
    }
    let rows = sqlx::query(
        "SELECT to_jsonb(t)::text AS row FROM LIGHTRAG_DOC_STATUS t \
         WHERE t.workspace = $1 ORDER BY t.id",
    )
    .bind(workspace)
    .fetch_all(pool)
    .await
    .map_err(|error| sql_error("reading LIGHTRAG_DOC_STATUS", error))?;

    let mut map = Map::new();
    for row in rows {
        let raw: String = row.get("row");
        match serde_json::from_str::<Value>(&raw) {
            Ok(Value::Object(object)) => {
                let id = object
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                    .map(str::to_string);
                match id {
                    Some(id) => {
                        map.insert(id, Value::Object(object));
                    }
                    None => report.skip("doc_status_invalid_row", 1),
                }
            }
            Ok(_) => report.skip("doc_status_invalid_row", 1),
            Err(error) => {
                report.warn(format!(
                    "ignoring unreadable LIGHTRAG_DOC_STATUS row: {error}"
                ));
            }
        }
    }
    Ok(load_doc_statuses(Some(&map), report))
}

async fn read_llm_cache(
    pool: &PgPool,
    workspace: &str,
    report: &mut MigrationReport,
) -> Result<Vec<LlmCacheEntry>> {
    if !table_exists(pool, "lightrag_llm_cache").await? {
        return Ok(Vec::new());
    }

    let mut columns = vec![
        "id".to_string(),
        "COALESCE(return_value, '') AS return_value".to_string(),
    ];
    let has_cache_type = table_has_column(pool, "lightrag_llm_cache", "cache_type").await?;
    let has_chunk_id = table_has_column(pool, "lightrag_llm_cache", "chunk_id").await?;
    let has_original_prompt =
        table_has_column(pool, "lightrag_llm_cache", "original_prompt").await?;
    let has_queryparam = table_has_column(pool, "lightrag_llm_cache", "queryparam").await?;
    let has_create_time = table_has_column(pool, "lightrag_llm_cache", "create_time").await?;
    if has_cache_type {
        columns.push("COALESCE(cache_type, '') AS cache_type".to_string());
    }
    if has_chunk_id {
        columns.push("COALESCE(chunk_id, '') AS chunk_id".to_string());
    }
    if has_original_prompt {
        columns.push("COALESCE(original_prompt, '') AS original_prompt".to_string());
    }
    if has_queryparam {
        columns.push("COALESCE(to_jsonb(queryparam)::text, 'null') AS queryparam".to_string());
    }
    if has_create_time {
        columns.push("COALESCE(EXTRACT(EPOCH FROM create_time)::bigint, 0) AS create_time".into());
    }
    let sql = format!(
        "SELECT {} FROM LIGHTRAG_LLM_CACHE WHERE workspace = $1 ORDER BY id",
        columns.join(", ")
    );
    let rows = sqlx::query(&sql)
        .bind(workspace)
        .fetch_all(pool)
        .await
        .map_err(|error| sql_error("reading LIGHTRAG_LLM_CACHE", error))?;

    let mut map = Map::new();
    for row in rows {
        let id: String = row.get("id");
        if id.is_empty() {
            report.skip("llm_cache_invalid_row", 1);
            continue;
        }
        let mut object = Map::new();
        object.insert("return".into(), Value::String(row.get("return_value")));
        if has_cache_type {
            object.insert("cache_type".into(), Value::String(row.get("cache_type")));
        }
        if has_chunk_id {
            object.insert("chunk_id".into(), Value::String(row.get("chunk_id")));
        }
        if has_original_prompt {
            object.insert(
                "original_prompt".into(),
                Value::String(row.get("original_prompt")),
            );
        }
        if has_queryparam {
            let raw: String = row.get("queryparam");
            if let Ok(value) = serde_json::from_str::<Value>(&raw) {
                object.insert("queryparam".into(), value);
            }
        }
        if has_create_time {
            object.insert(
                "create_time".into(),
                json!(row.get::<i64, _>("create_time")),
            );
        }
        map.insert(id, Value::Object(object));
    }
    Ok(load_llm_cache(Some(&map), report))
}
