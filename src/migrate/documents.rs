//! Documents and chunks read from the source's JSON KV stores.

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value};

use super::{integer_field, string_field, value_date, MigrateOptions, MigrationReport};
use crate::bm25::Analyzer;
use crate::edition::Date;
use crate::ids::{chunk_id, content_id, document_id};
use crate::store::records::{DocumentRecord, StoredChunk, Window};

/// Documents, their chunks and the lookup maps built from the reference implementation storage.
pub(super) struct BuiltDocuments {
    pub(super) documents: Vec<(DocumentRecord, Vec<StoredChunk>)>,
    pub(super) doc_windows: HashMap<String, Window>,
    pub(super) chunk_doc: HashMap<String, String>,
    pub(super) chunk_ids: HashSet<String>,
    pub(super) chunk_count: usize,
}

/// A document as read from `kv_store_full_docs.json`, plus chunk-only fallbacks.
#[derive(Clone, Debug, Default)]
struct SourceDoc {
    content: Option<String>,
    file_path: Option<String>,
    work: Option<String>,
    code: Option<String>,
    window: Window,
}

/// Builds documents and their chunks and returns them with lookup maps.
pub(super) fn build_documents(
    chunks_map: &Map<String, Value>,
    docs_map: Option<&Map<String, Value>>,
    analyzer: &Analyzer,
    options: &MigrateOptions,
    report: &mut MigrationReport,
) -> BuiltDocuments {
    let mut docs: HashMap<String, SourceDoc> = HashMap::new();
    if let Some(docs_map) = docs_map {
        for (id, value) in docs_map {
            let Some(object) = value.as_object() else {
                report.skip("malformed_documents", 1);
                continue;
            };
            docs.insert(id.clone(), parse_document(object, options, report));
        }
    }

    let mut raw_chunks: Vec<(String, String, String, String, u64)> = Vec::new();
    for (id, value) in chunks_map {
        let Some(object) = value.as_object() else {
            report.skip("malformed_chunks", 1);
            continue;
        };
        let Some(content) = string_field(object, "content").filter(|text| !text.trim().is_empty())
        else {
            report.skip("chunks_without_content", 1);
            continue;
        };
        let file_path = string_field(object, "file_path").unwrap_or_default();
        let mut doc_id = string_field(object, "full_doc_id").unwrap_or_default();
        if doc_id.is_empty() {
            doc_id = document_id(&content);
            report.warn(format!(
                "chunk {id} has no full_doc_id; attached to its own document {doc_id}"
            ));
        }
        let order = integer_field(object, "chunk_order_index").unwrap_or(u64::MAX);
        let doc = docs.entry(doc_id.clone()).or_insert_with(|| SourceDoc {
            file_path: Some(file_path.clone()).filter(|path| !path.is_empty()),
            ..Default::default()
        });
        if doc.file_path.is_none() && !file_path.is_empty() {
            doc.file_path = Some(file_path.clone());
        }
        raw_chunks.push((id.clone(), doc_id, content, file_path, order));
    }
    raw_chunks
        .sort_by(|left, right| (&left.1, left.4, &left.0).cmp(&(&right.1, right.4, &right.0)));

    let mut chunk_doc: HashMap<String, String> = HashMap::new();
    let mut chunk_ids: HashSet<String> = HashSet::new();
    let mut chunks_by_doc: HashMap<String, Vec<StoredChunk>> = HashMap::new();
    let mut chunk_count = 0usize;
    for (raw_id, doc_id, content, file_path, _) in raw_chunks {
        let doc = docs.get(&doc_id).cloned().unwrap_or_default();
        let code = doc.code.clone().or_else(|| options.code.clone());
        let path = if file_path.is_empty() {
            doc.file_path
                .clone()
                .unwrap_or_else(|| format!("migrated/{doc_id}"))
        } else {
            file_path
        };
        let id = if raw_id.trim().is_empty() {
            chunk_id(&content)
        } else {
            raw_id
        };
        let analysis = analyzer.analyze(&content, code.as_deref());
        let chunk = StoredChunk {
            id: id.clone(),
            document_id: doc_id.clone(),
            content,
            file_path: path,
            window: doc.window,
            shared: false,
            document_ids: vec![doc_id.clone()],
            terms: analysis.body,
            keywords: analysis.keywords,
            content_headings: None,
        };
        chunk_ids.insert(id.clone());
        chunk_doc.insert(id, doc_id.clone());
        chunks_by_doc.entry(doc_id).or_default().push(chunk);
        chunk_count += 1;
    }

    let mut documents = Vec::with_capacity(docs.len());
    let mut doc_windows = HashMap::with_capacity(docs.len());
    let mut doc_ids: Vec<&String> = docs.keys().collect();
    doc_ids.sort();
    for id in doc_ids {
        let doc = &docs[id];
        let window = resolve_window(doc.window, options.edition);
        let code = doc.code.clone().or_else(|| options.code.clone());
        let source = doc
            .file_path
            .clone()
            .filter(|path| !path.is_empty())
            .unwrap_or_else(|| format!("migrated/{id}"));
        let content_hash = doc
            .content
            .as_deref()
            .map(|content| content_id(content, ""))
            .unwrap_or_else(|| id.clone());
        let record = DocumentRecord {
            id: id.clone(),
            source,
            content_hash,
            work: doc.work.clone().or_else(|| options.work.clone()),
            code,
            window,
            declared_to: window.valid_to,
        };
        doc_windows.insert(id.clone(), window);
        documents.push((record, chunks_by_doc.remove(id).unwrap_or_default()));
    }

    BuiltDocuments {
        documents,
        doc_windows,
        chunk_doc,
        chunk_ids,
        chunk_count,
    }
}

/// Reads the optional document metadata written by custom importers.
fn parse_document(
    object: &Map<String, Value>,
    options: &MigrateOptions,
    report: &mut MigrationReport,
) -> SourceDoc {
    let metadata = object.get("metadata").and_then(Value::as_object);
    let nested = |key: &str| {
        metadata
            .and_then(|map| map.get(key))
            .or_else(|| object.get(key))
    };
    let window = Window {
        valid_from: value_date(nested("edition"), report)
            .or_else(|| value_date(nested("valid_from"), report))
            .or(options.edition),
        valid_to: value_date(nested("valid_to"), report),
    };
    SourceDoc {
        content: string_field(object, "content"),
        file_path: string_field(object, "file_path"),
        work: nested("work").and_then(Value::as_str).map(str::to_string),
        code: nested("code").and_then(Value::as_str).map(str::to_string),
        window,
    }
}

/// Applies the CLI edition default without overwriting a document's own date.
fn resolve_window(window: Window, edition: Option<Date>) -> Window {
    Window {
        valid_from: window.valid_from.or(edition),
        valid_to: window.valid_to,
    }
}
