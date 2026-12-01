//! Entities and relations reconstructed from GraphML or vector metadata.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use super::graphml::parse_graphml;
use super::{load_vdb_rows, pair, split_ids, MigrateOptions, MigrationReport};
use crate::edition::Date;
use crate::error::Result;
use crate::store::records::{StoredEntity, StoredRelation, Window};

/// Entities and relations from GraphML, or from vector-store metadata.
pub(super) fn build_graph(
    source: &Path,
    chunk_doc: &HashMap<String, String>,
    doc_windows: &HashMap<String, Window>,
    options: &MigrateOptions,
    report: &mut MigrationReport,
) -> Result<(Vec<StoredEntity>, Vec<StoredRelation>)> {
    let graph_path = source.join("graph_chunk_entity_relation.graphml");
    if graph_path.exists() {
        let text = fs::read_to_string(&graph_path)?;
        return from_graphml(&text, chunk_doc, doc_windows, options, report);
    }

    if source.join("vdb_entities.json").exists() || source.join("vdb_relationships.json").exists() {
        report.warn(format!(
            "{} not found; entities and relations taken from vector-store metadata",
            graph_path.display()
        ));
    }
    let entities = graph_entities_from_vdb(source, chunk_doc, doc_windows, options, report)?;
    let relations = graph_relations_from_vdb(source, chunk_doc, doc_windows, options, report)?;
    Ok((entities, relations))
}

fn from_graphml(
    text: &str,
    chunk_doc: &HashMap<String, String>,
    doc_windows: &HashMap<String, Window>,
    options: &MigrateOptions,
    report: &mut MigrationReport,
) -> Result<(Vec<StoredEntity>, Vec<StoredRelation>)> {
    let graph = parse_graphml(text, report)?;
    let mut entities = Vec::with_capacity(graph.nodes.len());
    let mut seen_entities = HashSet::new();
    for node in graph.nodes {
        let name = node.id.trim().to_string();
        if name.is_empty() {
            report.skip("entities_without_name", 1);
            continue;
        }
        if !seen_entities.insert(name.clone()) {
            report.skip("duplicate_entities", 1);
            continue;
        }
        let source_ids = split_ids(node.data.get("source_id").map(String::as_str));
        let (document_id, window) =
            record_scope(&source_ids, chunk_doc, doc_windows, options.edition);
        entities.push(StoredEntity {
            name,
            document_id,
            entity_type: node
                .data
                .get("entity_type")
                .cloned()
                .filter(|value| !value.is_empty())
                .unwrap_or_else(|| "UNKNOWN".to_string()),
            description: node.data.get("description").cloned().unwrap_or_default(),
            source_ids,
            file_path: node.data.get("file_path").cloned().unwrap_or_default(),
            window,
        });
    }

    let mut relations = Vec::with_capacity(graph.edges.len());
    let mut seen_relations = HashSet::new();
    for edge in graph.edges {
        let (src, tgt) = pair(edge.source.trim(), edge.target.trim());
        if src.is_empty() || tgt.is_empty() {
            report.skip("relations_without_endpoints", 1);
            continue;
        }
        if !seen_relations.insert((src.clone(), tgt.clone())) {
            report.skip("duplicate_relations", 1);
            continue;
        }
        let source_ids = split_ids(edge.data.get("source_id").map(String::as_str));
        let (document_id, window) =
            record_scope(&source_ids, chunk_doc, doc_windows, options.edition);
        relations.push(StoredRelation {
            src,
            tgt,
            document_id,
            description: edge.data.get("description").cloned().unwrap_or_default(),
            keywords: edge.data.get("keywords").cloned().unwrap_or_default(),
            weight: edge
                .data
                .get("weight")
                .and_then(|value| value.trim().parse::<f64>().ok())
                .filter(|value| value.is_finite())
                .unwrap_or(1.0),
            source_ids,
            file_path: edge.data.get("file_path").cloned().unwrap_or_default(),
            window,
        });
    }
    Ok((entities, relations))
}

/// Entity records reconstructed from `vdb_entities.json` when GraphML is absent.
fn graph_entities_from_vdb(
    source: &Path,
    chunk_doc: &HashMap<String, String>,
    doc_windows: &HashMap<String, Window>,
    options: &MigrateOptions,
    report: &mut MigrationReport,
) -> Result<Vec<StoredEntity>> {
    let Some(rows) = load_vdb_rows(&source.join("vdb_entities.json"))? else {
        return Ok(Vec::new());
    };
    let mut entities = Vec::new();
    let mut seen = HashSet::new();
    for row in rows {
        let Some(object) = row.as_object() else {
            report.skip("malformed_entities", 1);
            continue;
        };
        let Some(name) = super::string_field(object, "entity_name")
            .or_else(|| super::string_field(object, "__id__"))
            .filter(|value| !value.is_empty())
        else {
            report.skip("entities_without_name", 1);
            continue;
        };
        if !seen.insert(name.clone()) {
            report.skip("duplicate_entities", 1);
            continue;
        }
        let source_ids = split_ids(super::string_field(object, "source_id").as_deref());
        let (document_id, window) =
            record_scope(&source_ids, chunk_doc, doc_windows, options.edition);
        entities.push(StoredEntity {
            name,
            document_id,
            entity_type: super::string_field(object, "entity_type")
                .filter(|value| !value.is_empty())
                .unwrap_or_else(|| "UNKNOWN".to_string()),
            description: super::string_field(object, "description").unwrap_or_default(),
            source_ids,
            file_path: super::string_field(object, "file_path").unwrap_or_default(),
            window,
        });
    }
    Ok(entities)
}

/// Relation records reconstructed from `vdb_relationships.json`.
fn graph_relations_from_vdb(
    source: &Path,
    chunk_doc: &HashMap<String, String>,
    doc_windows: &HashMap<String, Window>,
    options: &MigrateOptions,
    report: &mut MigrationReport,
) -> Result<Vec<StoredRelation>> {
    let Some(rows) = load_vdb_rows(&source.join("vdb_relationships.json"))? else {
        return Ok(Vec::new());
    };
    let mut relations = Vec::new();
    let mut seen = HashSet::new();
    for row in rows {
        let Some(object) = row.as_object() else {
            report.skip("malformed_relations", 1);
            continue;
        };
        let (Some(src), Some(tgt)) = (
            super::string_field(object, "src_id"),
            super::string_field(object, "tgt_id"),
        ) else {
            report.skip("relations_without_endpoints", 1);
            continue;
        };
        let (src, tgt) = pair(src.trim(), tgt.trim());
        if src.is_empty() || tgt.is_empty() {
            report.skip("relations_without_endpoints", 1);
            continue;
        }
        if !seen.insert((src.clone(), tgt.clone())) {
            report.skip("duplicate_relations", 1);
            continue;
        }
        let source_ids = split_ids(super::string_field(object, "source_id").as_deref());
        let (document_id, window) =
            record_scope(&source_ids, chunk_doc, doc_windows, options.edition);
        relations.push(StoredRelation {
            src,
            tgt,
            document_id,
            description: super::string_field(object, "description").unwrap_or_default(),
            keywords: super::string_or_joined(object, "keywords").unwrap_or_default(),
            weight: object
                .get("weight")
                .and_then(serde_json::Value::as_f64)
                .filter(|value| value.is_finite())
                .unwrap_or(1.0),
            source_ids,
            file_path: super::string_field(object, "file_path").unwrap_or_default(),
            window,
        });
    }
    Ok(relations)
}

/// Document scope of a graph record: one owning document or none, plus the
/// union of the windows of all documents its source chunks belong to.
pub(super) fn record_scope(
    source_ids: &[String],
    chunk_doc: &HashMap<String, String>,
    doc_windows: &HashMap<String, Window>,
    edition: Option<Date>,
) -> (Option<String>, Window) {
    let mut documents: HashSet<&str> = HashSet::new();
    // Start from the first known window and union the rest. `Window::merge`
    // treats `None` as "unbounded", so merging into `Window::default()` would
    // erase every date and make imported graph records valid forever.
    let mut window: Option<Window> = None;
    for id in source_ids {
        if let Some(doc) = chunk_doc.get(id) {
            documents.insert(doc.as_str());
            if let Some(doc_window) = doc_windows.get(doc) {
                window = Some(match window {
                    Some(current) => {
                        let mut merged = current;
                        merged.merge(doc_window);
                        merged
                    }
                    None => *doc_window,
                });
            }
        }
    }
    let window = window.unwrap_or(Window {
        valid_from: edition,
        valid_to: None,
    });
    let document_id = if documents.len() == 1 {
        documents.iter().next().map(|doc| (*doc).to_string())
    } else {
        None
    };
    (document_id, window)
}
