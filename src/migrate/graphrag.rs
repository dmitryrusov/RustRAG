//! Migration from GraphRAG's Parquet/CSV/JSON table exports.
//!
//! GraphRAG writes its knowledge model as a set of tables under `output/`:
//! `create_final_documents`, `create_final_text_units`,
//! `create_final_entities` and `create_final_relationships`. Parquet is the
//! default since v1 and is read directly through the `parquet` crate's record
//! API (no Arrow); CSV and JSON exports of the same tables are accepted too.
//! For each table the importer prefers `<stem>.parquet`, then `.csv`, then
//! `.json`, so a directory holding only Parquet works and a mixed directory
//! uses Parquet.
//!
//! GraphRAG ids are not the reference implementation content hashes, so document and chunk ids are
//! recomputed from the text with [`crate::ids`]. GraphRAG stores no edition
//! dates and no per-record vectors here: dates come from [`MigrateOptions`],
//! and embeddings must be added later through the API `/records` endpoint.
//! LanceDB embeddings remain out of scope: this crate does not read them.

#[cfg(feature = "migrate-parquet")]
#[path = "parquet.rs"]
mod parquet;

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use csv::Trim;
use serde_json::{Map, Value};

use super::graph::record_scope;
use super::{pair, persist, string_field, value_date, MigrateOptions, MigrationReport};
use crate::bm25::Analyzer;
use crate::error::{Error, Result};
use crate::ids::{chunk_id, content_id, document_id};
use crate::store::records::{DocumentRecord, StoredChunk, StoredEntity, StoredRelation, Window};

/// Table bases tried for each GraphRAG output.
const DOCUMENTS: &[&str] = &["create_final_documents", "documents"];
const TEXT_UNITS: &[&str] = &["create_final_text_units", "text_units"];
const ENTITIES: &[&str] = &["create_final_entities", "entities"];
const RELATIONSHIPS: &[&str] = &["create_final_relationships", "relationships"];

/// Migrate a GraphRAG output directory into a workspace.
///
/// `source` is the directory containing the table exports, or its parent when
/// the tables live in `output/`. Each table may be Parquet, CSV or JSON (in that
/// preference order). Text units are required; documents, entities and
/// relationships may be missing. Vectors are not imported: GraphRAG stores
/// them in LanceDB, which this crate does not read.
///
/// # Errors
///
/// Missing text units, malformed Parquet/CSV/JSON, unsupported workspace state
/// or I/O failures. Rows that are individually broken are skipped and counted
/// in [`MigrationReport::skipped`].
pub fn migrate_graphrag(
    source: impl AsRef<Path>,
    workspace: impl AsRef<Path>,
    analyzer: &Analyzer,
    options: &MigrateOptions,
) -> Result<MigrationReport> {
    let source = source.as_ref();
    let workspace = workspace.as_ref();
    let mut report = MigrationReport {
        source: source.display().to_string(),
        workspace: workspace.display().to_string(),
        dry_run: options.dry_run,
        ..Default::default()
    };

    let document_rows = read_table(source, DOCUMENTS)?.unwrap_or_default();
    let text_rows = read_table(source, TEXT_UNITS)?.ok_or_else(|| {
        Error::Message(format!(
            "{}: GraphRAG text units not found \
             (create_final_text_units.parquet/csv/json)",
            source.display()
        ))
    })?;
    let entity_rows = read_table(source, ENTITIES)?.unwrap_or_default();
    let relation_rows = read_table(source, RELATIONSHIPS)?.unwrap_or_default();

    let mut docs: HashMap<String, DocumentRecord> = HashMap::new();
    let mut graph_docs: HashMap<String, String> = HashMap::new();
    let mut doc_windows: HashMap<String, Window> = HashMap::new();
    for row in &document_rows {
        let graph_id = field(row, &["id", "document_id"]).unwrap_or_default();
        let text = field(row, &["text", "content"]).unwrap_or_default();
        let source_name = field(row, &["title", "file_path", "source"])
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| {
                if graph_id.is_empty() {
                    "graphrag/document".to_string()
                } else {
                    format!("graphrag/{graph_id}")
                }
            });
        let id = if text.trim().is_empty() {
            content_id(&graph_id, "doc-")
        } else {
            document_id(&text)
        };
        let window = document_window(row, options, &mut report);
        let record = DocumentRecord {
            id: id.clone(),
            source: source_name,
            content_hash: if text.is_empty() {
                graph_id.clone()
            } else {
                content_id(&text, "")
            },
            work: field(row, &["work"]).or_else(|| options.work.clone()),
            code: field(row, &["code"]).or_else(|| options.code.clone()),
            window,
            declared_to: window.valid_to,
        };
        if !graph_id.is_empty() {
            graph_docs.insert(graph_id, id.clone());
        }
        doc_windows.insert(id.clone(), window);
        docs.insert(id, record);
    }

    let mut chunk_doc: HashMap<String, String> = HashMap::new();
    let mut text_units: HashMap<String, String> = HashMap::new();
    let mut chunks_by_doc: HashMap<String, Vec<StoredChunk>> = HashMap::new();
    let mut chunk_count = 0usize;
    for row in &text_rows {
        let text = field(row, &["text", "content"]).unwrap_or_default();
        if text.trim().is_empty() {
            report.skip("text_units_without_text", 1);
            continue;
        }
        let graph_id = field(row, &["id", "text_unit_id"]).unwrap_or_default();
        let graph_doc_ids = list(row, &["document_ids", "documents", "document_id"]);
        let mut doc_id = graph_doc_ids
            .iter()
            .find_map(|graph_id| graph_docs.get(graph_id).cloned());
        if doc_id.is_none() {
            let synthetic_id = graph_doc_ids
                .first()
                .map(|graph_id| content_id(graph_id, "doc-"))
                .unwrap_or_else(|| document_id(&text));
            let source_name = graph_doc_ids
                .first()
                .map(|graph_id| format!("graphrag/{graph_id}"))
                .unwrap_or_else(|| {
                    if graph_id.is_empty() {
                        "graphrag/text-unit".to_string()
                    } else {
                        format!("graphrag/{graph_id}")
                    }
                });
            let window = Window {
                valid_from: options.edition,
                valid_to: None,
            };
            docs.entry(synthetic_id.clone())
                .or_insert_with(|| DocumentRecord {
                    id: synthetic_id.clone(),
                    source: source_name,
                    content_hash: graph_id.clone(),
                    work: options.work.clone(),
                    code: options.code.clone(),
                    window,
                    declared_to: window.valid_to,
                });
            doc_windows.entry(synthetic_id.clone()).or_insert(window);
            doc_id = Some(synthetic_id);
        }
        let Some(doc_id) = doc_id else {
            report.skip("text_units_without_document", 1);
            continue;
        };
        let Some(record) = docs.get(&doc_id).cloned() else {
            report.skip("text_units_without_document", 1);
            continue;
        };
        let code = record.code.clone().or_else(|| options.code.clone());
        let analysis = analyzer.analyze(&text, code.as_deref());
        let id = chunk_id(&text);
        let chunk = StoredChunk {
            id: id.clone(),
            document_id: doc_id.clone(),
            content: text,
            file_path: record.source.clone(),
            window: record.window,
            shared: false,
            document_ids: vec![doc_id.clone()],
            terms: analysis.body,
            keywords: analysis.keywords,
            content_headings: None,
        };
        if !graph_id.is_empty() {
            text_units.insert(graph_id, id.clone());
        }
        chunk_doc.insert(id, doc_id.clone());
        chunks_by_doc.entry(doc_id).or_default().push(chunk);
        chunk_count += 1;
    }

    let (entities, relations) = build_graph(
        &entity_rows,
        &relation_rows,
        &text_units,
        &chunk_doc,
        &doc_windows,
        options,
        &mut report,
    );

    let mut documents = Vec::with_capacity(docs.len());
    let mut doc_ids: Vec<&String> = docs.keys().collect();
    doc_ids.sort();
    for id in doc_ids {
        let record = docs[id].clone();
        documents.push((record, chunks_by_doc.remove(id).unwrap_or_default()));
    }

    report.documents = documents.len();
    report.chunks = chunk_count;
    report.entities = entities.len();
    report.relations = relations.len();
    report
        .warn("GraphRAG embeddings (LanceDB) are not imported; add vectors through POST /records");

    if options.dry_run {
        return Ok(report);
    }
    persist(
        workspace,
        documents,
        entities,
        relations,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        options,
        &mut report,
    )?;
    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn build_graph(
    entity_rows: &[Map<String, Value>],
    relation_rows: &[Map<String, Value>],
    text_units: &HashMap<String, String>,
    chunk_doc: &HashMap<String, String>,
    doc_windows: &HashMap<String, Window>,
    options: &MigrateOptions,
    report: &mut MigrationReport,
) -> (Vec<StoredEntity>, Vec<StoredRelation>) {
    let mut entities = Vec::new();
    let mut seen_entities = HashSet::new();
    for row in entity_rows {
        let Some(name) = field(row, &["title", "name", "entity"]).filter(|value| !value.is_empty())
        else {
            report.skip("entities_without_name", 1);
            continue;
        };
        if !seen_entities.insert(name.clone()) {
            report.skip("duplicate_entities", 1);
            continue;
        }
        let source_ids = mapped_ids(row, &["text_unit_ids", "text_units"], text_units);
        let (document_id, window) =
            record_scope(&source_ids, chunk_doc, doc_windows, options.edition);
        entities.push(StoredEntity {
            name,
            document_id,
            entity_type: field(row, &["type", "entity_type"])
                .filter(|value| !value.is_empty())
                .unwrap_or_else(|| "UNKNOWN".to_string()),
            description: joined_text(row, &["description"]),
            source_ids,
            file_path: field(row, &["file_path"]).unwrap_or_default(),
            window,
        });
    }

    let mut relations = Vec::new();
    let mut seen_relations = HashSet::new();
    for row in relation_rows {
        let (Some(source), Some(target)) = (
            field(row, &["source", "src", "source_id"]),
            field(row, &["target", "tgt", "target_id"]),
        ) else {
            report.skip("relations_without_endpoints", 1);
            continue;
        };
        let (src, tgt) = pair(source.trim(), target.trim());
        if src.is_empty() || tgt.is_empty() {
            report.skip("relations_without_endpoints", 1);
            continue;
        }
        if !seen_relations.insert((src.clone(), tgt.clone())) {
            report.skip("duplicate_relations", 1);
            continue;
        }
        let source_ids = mapped_ids(row, &["text_unit_ids", "text_units"], text_units);
        let (document_id, window) =
            record_scope(&source_ids, chunk_doc, doc_windows, options.edition);
        relations.push(StoredRelation {
            src,
            tgt,
            document_id,
            description: joined_text(row, &["description"]),
            keywords: String::new(),
            weight: number(row, &["weight"]).unwrap_or(1.0),
            source_ids,
            file_path: field(row, &["file_path"]).unwrap_or_default(),
            window,
        });
    }
    (entities, relations)
}

/// Resolves GraphRAG ids through the text-unit map, preserving first-seen order.
fn mapped_ids(
    row: &Map<String, Value>,
    keys: &[&str],
    text_units: &HashMap<String, String>,
) -> Vec<String> {
    let mut out = Vec::new();
    for id in list(row, keys) {
        if let Some(mapped) = text_units.get(&id) {
            if !out.contains(mapped) {
                out.push(mapped.clone());
            }
        }
    }
    out
}

fn document_window(
    row: &Map<String, Value>,
    options: &MigrateOptions,
    report: &mut MigrationReport,
) -> Window {
    Window {
        valid_from: value_date(row.get("edition"), report)
            .or_else(|| value_date(row.get("valid_from"), report))
            .or(options.edition),
        valid_to: value_date(row.get("valid_to"), report),
    }
}

/// Reads one table, preferring Parquet, then CSV, then JSON for every stem.
///
/// The base directory order is unchanged (`source`, then `source/output`), so a
/// table beside the source still wins over one in `output/`. Within a base,
/// every stem is tried for one extension before falling back to the next, which
/// keeps the old alias fallback (`create_final_*` before the bare name).
fn read_table(source: &Path, stems: &[&str]) -> Result<Option<Vec<Map<String, Value>>>> {
    let output = source.join("output");
    for base in [source, output.as_path()] {
        for stem in stems {
            let path = base.join(format!("{stem}.parquet"));
            if path.exists() {
                // Without Parquet support a CSV or JSON of the same table is
                // used; only a table that exists as Parquet alone is an error.
                if cfg!(feature = "migrate-parquet") || !has_text_table(base, stems) {
                    return read_parquet(&path).map(Some);
                }
            }
        }
        for stem in stems {
            let path = base.join(format!("{stem}.csv"));
            if path.exists() {
                return read_csv(&path).map(Some);
            }
        }
        for stem in stems {
            let path = base.join(format!("{stem}.json"));
            if path.exists() {
                return read_json(&path).map(Some);
            }
        }
    }
    Ok(None)
}

/// True when `base` holds the table as CSV or JSON.
fn has_text_table(base: &Path, stems: &[&str]) -> bool {
    stems.iter().any(|stem| {
        ["csv", "json"]
            .iter()
            .any(|extension| base.join(format!("{stem}.{extension}")).exists())
    })
}

#[cfg(not(feature = "migrate-parquet"))]
fn read_parquet(path: &Path) -> Result<Vec<Map<String, Value>>> {
    Err(Error::Message(format!(
        "{}: this build cannot read Parquet; export the table as CSV or JSON, or rebuild \
         with `--features migrate-parquet` (the release packages include it)",
        path.display()
    )))
}

/// Reads a Parquet table and feeds its rows through the CSV/JSON row mapping.
#[cfg(feature = "migrate-parquet")]
fn read_parquet(path: &Path) -> Result<Vec<Map<String, Value>>> {
    let mut rows = Vec::new();
    for value in parquet::read_table(path)? {
        let Value::Object(row) = value else {
            return Err(Error::Message(format!(
                "{}: a Parquet row is not a JSON object",
                path.display()
            )));
        };
        rows.push(row);
    }
    Ok(rows)
}

fn read_csv(path: &Path) -> Result<Vec<Map<String, Value>>> {
    let mut reader = csv::ReaderBuilder::new()
        .flexible(true)
        .trim(Trim::All)
        .from_path(path)
        .map_err(|error| Error::Message(format!("{}: {error}", path.display())))?;
    let headers: Vec<String> = reader
        .headers()
        .map_err(|error| Error::Message(format!("{}: {error}", path.display())))?
        .iter()
        .map(|header| header.trim_start_matches('\u{feff}').trim().to_string())
        .collect();
    let mut rows = Vec::new();
    for record in reader.records() {
        let record =
            record.map_err(|error| Error::Message(format!("{}: {error}", path.display())))?;
        let mut row = Map::new();
        for (index, header) in headers.iter().enumerate() {
            if let Some(value) = record.get(index) {
                row.insert(header.clone(), Value::String(value.to_string()));
            }
        }
        rows.push(row);
    }
    Ok(rows)
}

fn read_json(path: &Path) -> Result<Vec<Map<String, Value>>> {
    let text = fs::read_to_string(path)?;
    let value: Value = serde_json::from_str(&text)?;
    let rows = match value {
        Value::Array(rows) => rows,
        Value::Object(mut object) => object
            .remove("data")
            .and_then(|data| match data {
                Value::Array(rows) => Some(rows),
                _ => None,
            })
            .ok_or_else(|| {
                Error::Message(format!(
                    "{}: expected a JSON array of records or an object with `data`",
                    path.display()
                ))
            })?,
        other => {
            return Err(Error::Message(format!(
                "{}: expected a JSON array, got {}",
                path.display(),
                other
            )))
        }
    };
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        match row {
            Value::Object(map) => out.push(map),
            _ => {
                return Err(Error::Message(format!(
                    "{}: a table row is not a JSON object",
                    path.display()
                )))
            }
        }
    }
    Ok(out)
}

fn field(row: &Map<String, Value>, keys: &[&str]) -> Option<String> {
    for key in keys {
        if let Some(text) = string_field(row, key) {
            if !text.trim().is_empty() {
                return Some(text);
            }
        }
    }
    None
}

/// Description-like fields: arrays are joined with newlines in GraphRAG style.
fn joined_text(row: &Map<String, Value>, keys: &[&str]) -> String {
    for key in keys {
        match row.get(*key) {
            Some(Value::String(text)) => return text.clone(),
            Some(Value::Array(items)) => {
                let parts: Vec<&str> = items.iter().filter_map(Value::as_str).collect();
                if !parts.is_empty() {
                    return parts.join("\n");
                }
            }
            _ => {}
        }
    }
    String::new()
}

fn number(row: &Map<String, Value>, keys: &[&str]) -> Option<f64> {
    for key in keys {
        if let Some(value) = row.get(*key) {
            let parsed = match value {
                Value::Number(number) => number.as_f64(),
                Value::String(text) => text.trim().parse().ok(),
                _ => None,
            };
            if let Some(value) = parsed.filter(|value| value.is_finite()) {
                return Some(value);
            }
        }
    }
    None
}

/// Reads a list field given either as a JSON array or GraphRAG's CSV repr
/// (`['a', 'b']`, `a;b`).
fn list(row: &Map<String, Value>, keys: &[&str]) -> Vec<String> {
    for key in keys {
        match row.get(*key) {
            Some(Value::Array(items)) => {
                return items
                    .iter()
                    .filter_map(|item| match item {
                        Value::String(text) => Some(text.trim().to_string()),
                        Value::Number(number) => Some(number.to_string()),
                        _ => None,
                    })
                    .filter(|item| !item.is_empty())
                    .collect()
            }
            Some(Value::String(text)) => return parse_list(text),
            _ => {}
        }
    }
    Vec::new()
}

fn parse_list(text: &str) -> Vec<String> {
    let text = text.trim();
    if text.is_empty() || text == "[]" || text.eq_ignore_ascii_case("none") {
        return Vec::new();
    }
    let inner = text
        .strip_prefix('[')
        .and_then(|value| value.strip_suffix(']'))
        .unwrap_or(text);
    let mut out = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    for character in inner.chars() {
        if let Some(open) = quote {
            if character == open {
                quote = None;
            } else {
                current.push(character);
            }
            continue;
        }
        match character {
            '\'' | '"' => quote = Some(character),
            ',' | ';' => push_item(&mut out, &mut current),
            _ => current.push(character),
        }
    }
    push_item(&mut out, &mut current);
    out
}

fn push_item(out: &mut Vec<String>, current: &mut String) {
    let item = current.trim();
    if !item.is_empty() && !item.eq_ignore_ascii_case("none") && !item.eq_ignore_ascii_case("null")
    {
        out.push(item.to_string());
    }
    current.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_graphrag_csv_lists() {
        assert_eq!(parse_list("['a', 'b']"), vec!["a", "b"]);
        assert_eq!(parse_list("[a; b]"), vec!["a", "b"]);
        assert_eq!(parse_list("d1,d2"), vec!["d1", "d2"]);
        assert_eq!(parse_list("single"), vec!["single"]);
        assert!(parse_list("[]").is_empty());
        assert!(parse_list("None").is_empty());
    }
}
