//! Migration from a reference implementation Qdrant deployment.
//!
//! Qdrant holds only the three vector stores; documents and their chunks live
//! in whichever KV backend the deployment uses. The importer therefore:
//!
//! 1. finds the `lightrag_vdb_{chunks,entities,relationships}[_{model}]`
//!    collections (or `{workspace}_{namespace}` for legacy deployments),
//! 2. scrolls every point — optionally filtered by the source's `workspace_id`
//!    payload field — and treats the payload as the record,
//! 3. rebuilds documents from chunk payloads (`full_doc_id`, `content`,
//!    `file_path`), because no KV store is reachable through Qdrant.
//!
//! Entity payloads carry `entity_name`, `content` (`name\n description`),
//! `source_id` (`<SEP>`-joined chunk ids) and the vector. Relation payloads
//! carry `src_id`/`tgt_id` and `content` (`keywords\t<src>\n<tgt>\n<desc>`).
//! This is exactly what retrieval needs, so the graph is complete enough
//! without the original graph storage. `entity_type` becomes `UNKNOWN` and the
//! relation weight is `max(1, distinct source chunks)`.
//!
//! Recovered document ids come from `full_doc_id`; when a chunk lacks it,
//! [`super::documents::build_documents`] attaches the chunk to its own
//! content-hash document, as it does for the file importer. A chunk payload
//! without a reference implementation `id` falls back to the Qdrant point id (a UUID), which
//! keeps the record addressable but is not a content hash.
//!
//! The API key is supplied by the caller (CLI: `RUSTRAG_QDRANT_API_KEY`) and is
//! never printed; [`redact_url`] strips credentials from the reported source.

mod client;

use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde_json::{Map, Value};

use super::documents::build_documents;
use super::graph::record_scope;
use super::payload::{
    entity_description, push_vector_record, redact_url, relation_content_parts, relation_weight,
    retain_one_dimension,
};
use super::{block_on_migration, pair, relation_key, split_ids, MigrateOptions, MigrationReport};
use crate::bm25::Analyzer;
use crate::error::Result;
use crate::store::records::{StoredEntity, StoredRelation, VectorKind, VectorRecord, Window};

use client::{discover_collections, payload, point_id, point_vector, QdrantClient};

/// Connection details for a reference implementation Qdrant deployment.
#[derive(Clone, Debug)]
pub struct QdrantSource {
    /// Qdrant base URL, for example `http://127.0.0.1:6333`.
    pub url: String,
    /// API key sent as the `api-key` header. Read it from the environment, not
    /// from a command-line argument.
    pub api_key: Option<String>,
    /// The reference implementation `workspace_id` payload value to import. `None` imports every
    /// point in the selected collections.
    pub workspace: Option<String>,
    /// Model suffix of the three collections, for example
    /// `text_embedding_3_small_1536d`. Detected when the server holds exactly
    /// one complete triplet.
    pub collection_suffix: Option<String>,
    /// HTTP timeout in seconds.
    pub timeout_secs: u64,
}

impl QdrantSource {
    /// Base URL with the default timeout, no API key and no filters.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            api_key: None,
            workspace: None,
            collection_suffix: None,
            timeout_secs: 60,
        }
    }
}

/// Migrate a reference implementation Qdrant deployment into a workspace directory.
///
/// The function owns a current-thread Tokio runtime and therefore must not be
/// called from inside an async runtime; it is meant for the CLI and blocking
/// worker threads.
///
/// # Errors
///
/// Connection failures, missing or ambiguous collections, malformed responses,
/// and the same destination rules as [`migrate_source`](super::migrate_source):
/// a non-empty workspace needs [`MigrateOptions::force`]. Individually broken
/// points are skipped and counted.
pub fn migrate_qdrant(
    source: &QdrantSource,
    workspace: impl AsRef<Path>,
    analyzer: &Analyzer,
    options: &MigrateOptions,
) -> Result<MigrationReport> {
    block_on_migration(
        "qdrant",
        migrate_inner(source, workspace.as_ref(), analyzer, options),
    )
}

async fn migrate_inner(
    source: &QdrantSource,
    workspace: &Path,
    analyzer: &Analyzer,
    options: &MigrateOptions,
) -> Result<MigrationReport> {
    let client = QdrantClient::new(source)?;
    let names = client.collections().await?;
    let triplet = discover_collections(
        &names,
        source.collection_suffix.as_deref(),
        source.workspace.as_deref(),
    )?;

    let mut report = MigrationReport {
        source: redact_url(&source.url),
        workspace: workspace.display().to_string(),
        dry_run: options.dry_run,
        ..Default::default()
    };
    if source.workspace.is_none() {
        report
            .warn("no --source-workspace: importing every workspace_id present in the collections");
    }
    if triplet.suffix.is_empty() {
        report.warn("collections carry no model suffix; the embedding model is unknown");
    }
    report.warn("Qdrant stores vectors only; documents are rebuilt from chunk payloads");

    let chunk_points = client
        .scroll(&triplet.chunks, source.workspace.as_deref())
        .await?;
    let mut chunk_ids: HashSet<String> = HashSet::new();
    let chunks_map = collect_chunks(&chunk_points, &mut chunk_ids, &mut report);
    let super::documents::BuiltDocuments {
        documents,
        doc_windows,
        chunk_doc,
        chunk_count,
        ..
    } = build_documents(&chunks_map, None, analyzer, options, &mut report);

    let mut vector_records = Vec::new();
    collect_chunk_vectors(&chunk_points, &chunk_ids, &mut vector_records, &mut report);

    let entity_points = client
        .scroll(&triplet.entities, source.workspace.as_deref())
        .await?;
    let entities = collect_entities(
        &entity_points,
        &chunk_doc,
        &doc_windows,
        options,
        &mut report,
    );
    let entity_names: HashSet<String> = entities.iter().map(|entity| entity.name.clone()).collect();
    collect_entity_vectors(
        &entity_points,
        &entity_names,
        &mut vector_records,
        &mut report,
    );

    let relation_points = client
        .scroll(&triplet.relationships, source.workspace.as_deref())
        .await?;
    let relations = collect_relations(
        &relation_points,
        &chunk_doc,
        &doc_windows,
        options,
        &mut report,
    );
    let relation_ids: HashSet<String> = relations
        .iter()
        .map(|relation| relation_key(&relation.src, &relation.tgt))
        .collect();
    collect_relation_vectors(
        &relation_points,
        &relation_ids,
        &mut vector_records,
        &mut report,
    );

    retain_one_dimension(&mut vector_records, &mut report);

    report.documents = documents.len();
    report.chunks = chunk_count;
    report.entities = entities.len();
    report.relations = relations.len();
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
        Vec::new(),
        Vec::new(),
        options,
        &mut report,
    )?;
    Ok(report)
}

/// Chunk payloads in the JSON shape the shared document builder expects.
fn collect_chunks(
    points: &[Value],
    chunk_ids: &mut HashSet<String>,
    report: &mut MigrationReport,
) -> Map<String, Value> {
    let mut chunks = Map::new();
    for point in points {
        let Some(id) = point_id(point) else {
            report.skip("points_without_id", 1);
            continue;
        };
        let Some(content) = text(point, "content").filter(|text| !text.trim().is_empty()) else {
            report.skip("chunks_without_content", 1);
            continue;
        };
        if chunks.contains_key(&id) {
            report.skip("duplicate_chunks", 1);
        }
        let mut object = Map::new();
        object.insert("content".into(), Value::String(content.to_string()));
        object.insert(
            "file_path".into(),
            Value::String(text(point, "file_path").unwrap_or_default().to_string()),
        );
        object.insert(
            "full_doc_id".into(),
            Value::String(text(point, "full_doc_id").unwrap_or_default().to_string()),
        );
        if let Some(order) = payload(point)
            .and_then(|payload| payload.get("chunk_order_index"))
            .and_then(Value::as_u64)
        {
            object.insert("chunk_order_index".into(), Value::from(order));
        }
        chunk_ids.insert(id.clone());
        chunks.insert(id, Value::Object(object));
    }
    chunks
}

fn collect_entities(
    points: &[Value],
    chunk_doc: &HashMap<String, String>,
    doc_windows: &HashMap<String, Window>,
    options: &MigrateOptions,
    report: &mut MigrationReport,
) -> Vec<StoredEntity> {
    let mut entities: Vec<StoredEntity> = Vec::new();
    let mut positions: HashMap<String, usize> = HashMap::new();
    for point in points {
        let name = text(point, "entity_name")
            .map(str::trim)
            .filter(|name| !name.is_empty());
        let Some(name) = name else {
            report.skip("entities_without_name", 1);
            continue;
        };
        let source_ids = source_ids(
            payload(point)
                .and_then(|payload| payload.get("source_id"))
                .or_else(|| payload(point).and_then(|payload| payload.get("chunk_ids"))),
        );
        if let Some(position) = positions.get(name).copied() {
            merge_ids(&mut entities[position].source_ids, source_ids);
            continue;
        }
        let (document_id, window) =
            record_scope(&source_ids, chunk_doc, doc_windows, options.edition);
        positions.insert(name.to_string(), entities.len());
        entities.push(StoredEntity {
            name: name.to_string(),
            entity_type: "UNKNOWN".to_string(),
            description: entity_description(name, text(point, "content").unwrap_or_default()),
            source_ids,
            file_path: text(point, "file_path").unwrap_or_default().to_string(),
            document_id,
            window,
        });
    }
    entities.sort_by(|left, right| left.name.cmp(&right.name));
    entities
}

fn collect_relations(
    points: &[Value],
    chunk_doc: &HashMap<String, String>,
    doc_windows: &HashMap<String, Window>,
    options: &MigrateOptions,
    report: &mut MigrationReport,
) -> Vec<StoredRelation> {
    let mut relations: Vec<StoredRelation> = Vec::new();
    let mut positions: HashMap<(String, String), usize> = HashMap::new();
    for point in points {
        let (Some(left), Some(right)) = (text(point, "src_id"), text(point, "tgt_id")) else {
            report.skip("relations_without_endpoints", 1);
            continue;
        };
        let (src, tgt) = pair(left.trim(), right.trim());
        if src.is_empty() || tgt.is_empty() {
            report.skip("relations_without_endpoints", 1);
            continue;
        }
        let source_ids = source_ids(
            payload(point)
                .and_then(|payload| payload.get("source_id"))
                .or_else(|| payload(point).and_then(|payload| payload.get("chunk_ids"))),
        );
        let key = (src.clone(), tgt.clone());
        if let Some(position) = positions.get(&key).copied() {
            merge_ids(&mut relations[position].source_ids, source_ids);
            relations[position].weight = relation_weight(&relations[position].source_ids);
            continue;
        }
        let (keywords, description) =
            relation_content_parts(text(point, "content").unwrap_or_default());
        let (document_id, window) =
            record_scope(&source_ids, chunk_doc, doc_windows, options.edition);
        positions.insert(key, relations.len());
        relations.push(StoredRelation {
            weight: relation_weight(&source_ids),
            src,
            tgt,
            description,
            keywords,
            source_ids,
            file_path: text(point, "file_path").unwrap_or_default().to_string(),
            document_id,
            window,
        });
    }
    relations.sort_by(|left, right| (&left.src, &left.tgt).cmp(&(&right.src, &right.tgt)));
    relations
}

fn collect_chunk_vectors(
    points: &[Value],
    chunk_ids: &HashSet<String>,
    out: &mut Vec<VectorRecord>,
    report: &mut MigrationReport,
) {
    for point in points {
        let Some(id) = point_id(point) else {
            continue;
        };
        if !chunk_ids.contains(&id) {
            report.skip("vectors_without_record", 1);
            continue;
        }
        push_point_vector(out, report, VectorKind::Chunk, id, point);
    }
}

fn collect_entity_vectors(
    points: &[Value],
    names: &HashSet<String>,
    out: &mut Vec<VectorRecord>,
    report: &mut MigrationReport,
) {
    for point in points {
        let Some(name) = text(point, "entity_name").map(str::trim) else {
            continue;
        };
        if !names.contains(name) {
            report.skip("vectors_without_record", 1);
            continue;
        }
        push_point_vector(out, report, VectorKind::Entity, name.to_string(), point);
    }
}

fn collect_relation_vectors(
    points: &[Value],
    relation_ids: &HashSet<String>,
    out: &mut Vec<VectorRecord>,
    report: &mut MigrationReport,
) {
    for point in points {
        let (Some(left), Some(right)) = (text(point, "src_id"), text(point, "tgt_id")) else {
            continue;
        };
        let key = relation_key(left.trim(), right.trim());
        if !relation_ids.contains(&key) {
            report.skip("vectors_without_record", 1);
            continue;
        }
        push_point_vector(out, report, VectorKind::Relation, key, point);
    }
}

fn push_point_vector(
    out: &mut Vec<VectorRecord>,
    report: &mut MigrationReport,
    kind: VectorKind,
    id: String,
    point: &Value,
) {
    match point_vector(point) {
        Some(vector) => push_vector_record(out, report, kind, id, vector),
        None => report.skip("unreadable_vectors", 1),
    }
}

fn text<'a>(point: &'a Value, key: &str) -> Option<&'a str> {
    payload(point)?.get(key)?.as_str()
}

/// Source chunk ids as the reference implementation writes them (`<SEP>` string) or as arrays.
fn source_ids(value: Option<&Value>) -> Vec<String> {
    match value {
        Some(Value::String(text)) => split_ids(Some(text)),
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(str::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

fn merge_ids(target: &mut Vec<String>, extra: Vec<String>) {
    for id in extra {
        if !target.contains(&id) {
            target.push(id);
        }
    }
}
