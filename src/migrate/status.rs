//! The reference implementation document statuses and the flattened LLM response cache.
//!
//! Two optional the reference implementation stores travel next to the documents:
//!
//! | File | PostgreSQL table | Content |
//! |---|---|---|
//! | `kv_store_doc_status.json` | `LIGHTRAG_DOC_STATUS` | one lifecycle row per document |
//! | `kv_store_llm_response_cache.json` | `LIGHTRAG_LLM_CACHE` | cached provider answers |
//!
//! Both are optional. The file importer treats a missing sibling as "nothing to
//! migrate", and the PostgreSQL importer skips an absent table, so an older
//! installation migrates without them.
//!
//! A status row keeps its map key as the document id. Missing fields are
//! defaulted (`track_id`/`file_path`/timestamps to `""`, counters to `0`,
//! metadata to JSON `null`), unknown fields are ignored, and a `status` outside
//! the source's vocabulary is skipped and counted rather than coerced to
//! `processed`. Timestamps stay strings; a numeric timestamp becomes its
//! decimal string.
//!
//! # Migrated cache keys are preserved data, not hits
//!
//! The reference implementation flattens its cache key as `{mode}:{cache_type}:{hash}`. This crate
//! serves an answer only when `args_hash(model, system, question, context)`
//! matches. A cache row carries no model, system prompt or context, so the new
//! key cannot be reconstructed. The reference implementation key is kept verbatim: the rows are
//! preserved data that keeps the migration lossless, but a new query will not
//! find them. [`load_llm_cache`] therefore emits a report warning; do not
//! report the imported rows as cache hits.

use serde_json::{Map, Value};

use crate::store::records::{DocStatus, DocStatusRecord, LlmCacheEntry};

use super::{integer_field, string_field, MigrationReport};

/// The reference implementation file holding the document status rows.
pub(super) const DOC_STATUS_FILE: &str = "kv_store_doc_status.json";
/// The reference implementation file holding the flattened LLM response cache.
pub(super) const LLM_CACHE_FILE: &str = "kv_store_llm_response_cache.json";

/// Converts the source's `doc_status` object into workspace status rows.
///
/// Malformed rows and unknown statuses are skipped and counted; a missing
/// store yields an empty list. The same builder consumes the file store and
/// the rows the PostgreSQL importer rebuilds, so both backends share one policy.
pub(super) fn load_doc_statuses(
    root: Option<&Map<String, Value>>,
    report: &mut MigrationReport,
) -> Vec<DocStatusRecord> {
    let Some(root) = root else {
        return Vec::new();
    };
    let mut records = Vec::with_capacity(root.len());
    for (id, row) in root {
        let Some(object) = row.as_object() else {
            report.skip("doc_status_invalid_row", 1);
            continue;
        };
        let Some(status) = parse_status(object.get("status")) else {
            report.skip("doc_status_unknown_status", 1);
            continue;
        };
        let chunks_count = integer_field(object, "chunks_count")
            .map(|count| count as usize)
            .or_else(|| {
                object
                    .get("chunks_list")
                    .and_then(Value::as_array)
                    .map(Vec::len)
            })
            .unwrap_or(0);
        records.push(DocStatusRecord {
            id: id.clone(),
            track_id: string_field(object, "track_id").unwrap_or_default(),
            status,
            content_summary: string_field(object, "content_summary").unwrap_or_default(),
            content_length: integer_field(object, "content_length").unwrap_or(0) as usize,
            chunks_count,
            created_at: timestamp(object.get("created_at")),
            updated_at: timestamp(object.get("updated_at")),
            file_path: string_field(object, "file_path").unwrap_or_default(),
            metadata: metadata(object.get("metadata")),
            error_msg: object
                .get("error_msg")
                .and_then(Value::as_str)
                .map(str::to_string),
        });
    }
    records
}

/// Converts the source's flattened cache object into workspace cache entries.
///
/// The key is preserved verbatim. A row without a non-empty string `return` is
/// skipped and counted; `create_time` is Unix seconds, tolerating milliseconds.
/// See the module docs for why these entries are not served to new queries.
pub(super) fn load_llm_cache(
    root: Option<&Map<String, Value>>,
    report: &mut MigrationReport,
) -> Vec<LlmCacheEntry> {
    let Some(root) = root else {
        return Vec::new();
    };
    let mut entries = Vec::with_capacity(root.len());
    for (key, row) in root {
        let Some(object) = row.as_object() else {
            report.skip("llm_cache_invalid_row", 1);
            continue;
        };
        let response = match object.get("return") {
            Some(Value::String(text)) if !text.trim().is_empty() => text.clone(),
            _ => {
                report.skip("llm_cache_without_return", 1);
                continue;
            }
        };
        entries.push(LlmCacheEntry {
            key: key.clone(),
            response,
            created_at: unix_seconds(object.get("create_time")),
        });
    }
    if !entries.is_empty() {
        report.warn(
            "imported LLM answers keep their original cache key; they are preserved data and are \
             not served for new queries (the source prompt, model and context cannot be \
             reconstructed)",
        );
    }
    entries
}

/// Maps the source's status vocabulary; `None` means "unknown, skip the row".
fn parse_status(value: Option<&Value>) -> Option<DocStatus> {
    match value {
        None | Some(Value::Null) => Some(DocStatus::default()),
        Some(Value::String(text)) => match text.as_str() {
            "pending" => Some(DocStatus::Pending),
            "parsing" => Some(DocStatus::Parsing),
            "processing" => Some(DocStatus::Processing),
            "analyzing" => Some(DocStatus::Analyzing),
            "processed" => Some(DocStatus::Processed),
            "failed" => Some(DocStatus::Failed),
            _ => None,
        },
        Some(_) => Some(DocStatus::default()),
    }
}

/// Keeps a timestamp as a string; a number becomes its decimal representation.
fn timestamp(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Number(number)) => number.to_string(),
        _ => String::new(),
    }
}

/// Metadata is either an object or JSON `null`.
fn metadata(value: Option<&Value>) -> Value {
    match value {
        Some(Value::Object(object)) => Value::Object(object.clone()),
        _ => Value::Null,
    }
}

/// Reads a Unix timestamp in seconds, accepting milliseconds and numeric text.
fn unix_seconds(value: Option<&Value>) -> i64 {
    let raw = match value {
        Some(Value::Number(number)) => number.as_f64(),
        Some(Value::String(text)) => text.trim().parse::<f64>().ok(),
        _ => None,
    };
    match raw {
        Some(value) if value.is_finite() && value >= 0.0 => {
            let seconds = if value >= 100_000_000_000.0 {
                value / 1_000.0
            } else {
                value
            };
            seconds as i64
        }
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn object(value: Value) -> Map<String, Value> {
        value.as_object().unwrap().clone()
    }

    #[test]
    fn defaults_missing_status_fields() {
        let mut report = MigrationReport::default();
        let records = load_doc_statuses(
            Some(&object(
                json!({"doc-1": {"status": "pending", "chunks_list": ["a", "b"]}}),
            )),
            &mut report,
        );
        assert_eq!(records.len(), 1);
        let record = &records[0];
        assert_eq!(record.id, "doc-1");
        assert_eq!(record.track_id, "");
        assert_eq!(record.chunks_count, 2);
        assert_eq!(record.created_at, "");
        assert_eq!(record.metadata, Value::Null);
        assert_eq!(record.error_msg, None);
    }

    #[test]
    fn skips_unknown_statuses_and_counts_them() {
        let mut report = MigrationReport::default();
        let records = load_doc_statuses(
            Some(&object(json!({"doc-1": {"status": "preprocessed"}}))),
            &mut report,
        );
        assert!(records.is_empty());
        assert_eq!(report.skipped.get("doc_status_unknown_status"), Some(&1));
    }

    #[test]
    fn numeric_timestamps_become_decimal_strings() {
        assert_eq!(timestamp(Some(&json!(1_700_000_000))), "1700000000");
        assert_eq!(
            timestamp(Some(&json!("2024-01-01T00:00:00Z"))),
            "2024-01-01T00:00:00Z"
        );
        assert_eq!(timestamp(None), "");
    }

    #[test]
    fn cache_times_tolerate_milliseconds() {
        assert_eq!(unix_seconds(Some(&json!(1_700_000_000))), 1_700_000_000);
        assert_eq!(
            unix_seconds(Some(&json!(1_700_000_000_000i64))),
            1_700_000_000
        );
        assert_eq!(unix_seconds(None), 0);
    }
}
