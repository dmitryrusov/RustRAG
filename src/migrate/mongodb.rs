//! Migration from the source's MongoDB backend.
//!
//! The reference implementation keeps one collection per namespace and prefixes the name with the
//! business workspace, so a deployment with `workspace="legal"` writes:
//!
//! | Collection | Content |
//! |---|---|
//! | `legal_full_docs` | document id → `content`, `file_path` |
//! | `legal_text_chunks` | chunk id → `content`, `full_doc_id`, `file_path`, `chunk_order_index` |
//! | `legal_vdb_entities` | entity name, embedding text, `source_id`, `vector` |
//! | `legal_vdb_relationships` | `src_id`/`tgt_id`, embedding text, `source_id`, `vector` |
//! | `legal_vdb_chunks` | chunk embeddings and the chunk payload |
//! | `legal_doc_status` | document lifecycle rows (optional) |
//! | `legal_llm_response_cache` | cached answers, keyed by the source's flattened key (optional) |
//!
//! Without `--source-workspace` the unprefixed names (`full_docs`, …) are read.
//! The workspace is never taken from the URL: the source's `MONGODB_WORKSPACE`
//! override and a URL's database name address different things.
//!
//! Entities and relations are rebuilt from the vector collections, exactly as
//! the PostgreSQL importer rebuilds them from `LIGHTRAG_VDB_*`: the payload has
//! the name, the embedding text and the source chunk ids. `entity_type`
//! defaults to `UNKNOWN` when the collection has no such field, and the
//! relation weight is at least the number of distinct source chunks (the
//! relation-weight contract this crate enforces on its own writes).
//!
//! Embeddings live in `embedding` or, in the source's own MongoDB vector store,
//! `vector`. An array of BSON doubles/integers becomes `f32`. A BSON binary is
//! read as little-endian `f32`, the same convention the file importer uses for
//! NanoVectorDB matrices. Only one dimension is kept (the first non-empty
//! vector); vectors of another size are dropped and counted, because a mixed
//! dimension store would silently disable the vector branch.
//!
//! Documents come from `full_docs` and `text_chunks`, like the PostgreSQL
//! importer. A deployment that kept its chunks only in `vdb_chunks` still
//! migrates: those rows are added to the chunk set when the KV collection
//! lacks the id. Chunk ids are never recomputed, so a migrated chunk and one
//! re-indexed from the same source remain one record. BM25 terms are rebuilt
//! through the supplied [`Analyzer`].
//!
//! Dates come from an optional `metadata` object (or `edition`/`valid_from`/
//! `valid_to` fields) on the full-document row and from [`MigrateOptions`], as
//! for the other importers. Graph records inherit the union of their source
//! chunks' document windows through [`super::graph::record_scope`]; no
//! unbounded window is invented when the source carries no date.
//!
//! The connection URL is redacted in the report and in every error: a
//! connection failure never echoes the credentials. Documents are never
//! printed.
//!
//! A URL without a database name (`mongodb://host:27017`) reads the source's
//! default database, which is what the upstream `ClientManager` uses when
//! `MONGO_DATABASE` is unset; the report says so once.
//!
//! [`Analyzer`]: crate::bm25::Analyzer

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::Path;
use std::time::Duration;

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use mongodb::bson::{doc, Bson, Document};
use mongodb::options::ClientOptions;
use mongodb::{Client, Database};
use serde_json::{Map, Value};

use super::documents::build_documents;
use super::graph::record_scope;
use super::payload::{
    entity_description, push_vector_record, redact_url, relation_content_parts, relation_weight,
    retain_one_dimension,
};
use super::{pair, relation_key, split_ids, MigrateOptions, MigrationReport};
use crate::bm25::Analyzer;
use crate::error::{Error, Result};
use crate::store::records::{StoredEntity, StoredRelation, VectorKind, VectorRecord, Window};

/// The reference implementation vector collection for entities.
const VDB_ENTITIES: &str = "vdb_entities";
/// The reference implementation vector collection for relationships.
const VDB_RELATIONSHIPS: &str = "vdb_relationships";
/// The reference implementation vector collection for chunks.
const VDB_CHUNKS: &str = "vdb_chunks";
/// The reference implementation full-document KV collection.
const FULL_DOCS: &str = "full_docs";
/// The reference implementation chunk KV collection.
const TEXT_CHUNKS: &str = "text_chunks";
/// The reference implementation document-status collection.
const DOC_STATUS: &str = "doc_status";
/// The reference implementation LLM response cache collection.
const LLM_CACHE: &str = "llm_response_cache";
/// Database the source uses when the connection string names none.
const DEFAULT_DATABASE: &str = "lightrag";

/// Connection details for a reference implementation MongoDB deployment.
#[derive(Clone)]
pub struct MongoSource {
    /// MongoDB connection string. When the URL names a database
    /// (`mongodb://host:27017/lightrag`), that database is read; a URL
    /// without one falls back to the source's default database. A URL
    /// with a password is accepted but never printed.
    pub url: String,
    /// The reference implementation workspace whose collections are prefixed with `{workspace}_`.
    /// `None` reads the unprefixed names.
    pub workspace: Option<String>,
}

impl MongoSource {
    /// Connection string without a workspace prefix.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            workspace: None,
        }
    }
}

impl fmt::Debug for MongoSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MongoSource")
            .field("url", &redact_url(&self.url))
            .field("workspace", &self.workspace)
            .finish()
    }
}

/// Migrate a source MongoDB workspace into a workspace directory.
///
/// The function owns a current-thread Tokio runtime and therefore must not be
/// called from inside an async runtime; it is meant for the CLI and for
/// blocking worker threads.
///
/// # Errors
///
/// Connection failures, a database without any of the three `vdb_*`
/// collections, and the same destination rules as
/// [`migrate_source`](super::migrate_source): a non-empty workspace needs
/// [`MigrateOptions::force`]. Broken rows and collections are skipped and
/// counted in [`MigrationReport`].
pub fn migrate_mongodb(
    source: &MongoSource,
    workspace: impl AsRef<Path>,
    analyzer: &Analyzer,
    options: &MigrateOptions,
) -> Result<MigrationReport> {
    super::block_on_migration(
        "mongodb",
        migrate_inner(source, workspace.as_ref(), analyzer, options),
    )
}

async fn migrate_inner(
    source: &MongoSource,
    workspace: &Path,
    analyzer: &Analyzer,
    options: &MigrateOptions,
) -> Result<MigrationReport> {
    let mut report = MigrationReport {
        source: redact_url(&source.url),
        workspace: workspace.display().to_string(),
        dry_run: options.dry_run,
        ..Default::default()
    };
    let client = connect(source, &report.source).await?;
    let database = match client.default_database() {
        Some(database) => database,
        None => {
            report.warn(
                "the MongoDB URL names no database; using the source's default database \"lightrag\"",
            );
            client.database(DEFAULT_DATABASE)
        }
    };
    let names = database
        .list_collection_names()
        .await
        .map_err(|error| driver_error(&report.source, &source.url, "listing collections", error))?;

    let prefix = source
        .workspace
        .as_deref()
        .map(|name| format!("{name}_"))
        .unwrap_or_default();
    let expected = [
        VDB_ENTITIES,
        VDB_RELATIONSHIPS,
        VDB_CHUNKS,
        FULL_DOCS,
        TEXT_CHUNKS,
        DOC_STATUS,
        LLM_CACHE,
    ];
    let mut present: HashMap<&str, String> = HashMap::new();
    for name in expected {
        let collection = format!("{prefix}{name}");
        if names.iter().any(|candidate| candidate == &collection) {
            present.insert(name, collection);
        } else {
            report.skip("collections_missing", 1);
            if matches!(name, DOC_STATUS | LLM_CACHE) {
                report.warn(format!(
                    "collection {collection} not found; this sidecar is skipped"
                ));
            } else {
                report.warn(format!("collection {collection} not found; skipped"));
            }
        }
    }
    if !present.contains_key(VDB_ENTITIES)
        && !present.contains_key(VDB_RELATIONSHIPS)
        && !present.contains_key(VDB_CHUNKS)
    {
        return Err(Error::Message(format!(
            "{}: no source vector collections found (expected {prefix}vdb_entities, \
             {prefix}vdb_relationships or {prefix}vdb_chunks); is this a source MongoDB \
             database{}?",
            report.source,
            source
                .workspace
                .as_deref()
                .map(|name| format!(" for workspace {name:?}"))
                .unwrap_or_default()
        )));
    }

    let full_docs = read_optional(&database, &present, FULL_DOCS, &report, &source.url).await?;
    let text_chunks = read_optional(&database, &present, TEXT_CHUNKS, &report, &source.url).await?;
    let vdb_chunks = read_optional(&database, &present, VDB_CHUNKS, &report, &source.url).await?;
    let vdb_entities =
        read_optional(&database, &present, VDB_ENTITIES, &report, &source.url).await?;
    let vdb_relationships =
        read_optional(&database, &present, VDB_RELATIONSHIPS, &report, &source.url).await?;
    let doc_status = read_optional(&database, &present, DOC_STATUS, &report, &source.url).await?;
    let llm_cache = read_optional(&database, &present, LLM_CACHE, &report, &source.url).await?;

    let docs_map = full_docs
        .as_deref()
        .map(|rows| collect_documents(rows, &mut report));
    let chunks_map = collect_chunks(
        text_chunks.as_deref().unwrap_or_default(),
        vdb_chunks.as_deref().unwrap_or_default(),
        &mut report,
    );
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

    let entities = collect_entities(
        vdb_entities.as_deref().unwrap_or_default(),
        &chunk_doc,
        &doc_windows,
        options,
        &mut report,
    );
    let entity_names: HashSet<String> = entities.iter().map(|entity| entity.name.clone()).collect();
    let relations = collect_relations(
        vdb_relationships.as_deref().unwrap_or_default(),
        &chunk_doc,
        &doc_windows,
        options,
        &mut report,
    );
    let relation_ids: HashSet<String> = relations
        .iter()
        .map(|relation| relation_key(&relation.src, &relation.tgt))
        .collect();

    let mut vector_records = Vec::new();
    collect_chunk_vectors(
        vdb_chunks.as_deref().unwrap_or_default(),
        &chunk_ids,
        &mut vector_records,
        &mut report,
    );
    collect_entity_vectors(
        vdb_entities.as_deref().unwrap_or_default(),
        &entity_names,
        &mut vector_records,
        &mut report,
    );
    collect_relation_vectors(
        vdb_relationships.as_deref().unwrap_or_default(),
        &relation_ids,
        &mut vector_records,
        &mut report,
    );
    retain_one_dimension(&mut vector_records, &mut report);

    let doc_statuses = doc_status
        .as_deref()
        .map(|rows| sidecar_rows(rows, "doc_status_invalid_row", &mut report))
        .map(|rows| super::status::load_doc_statuses(Some(&rows), &mut report))
        .unwrap_or_default();
    let llm_cache = llm_cache
        .as_deref()
        .map(|rows| sidecar_rows(rows, "llm_cache_invalid_row", &mut report))
        .map(|rows| super::status::load_llm_cache(Some(&rows), &mut report))
        .unwrap_or_default();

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

/// Opens a client without echoing the connection string on failure.
async fn connect(source: &MongoSource, shown: &str) -> Result<Client> {
    let mut options = ClientOptions::parse(&source.url)
        .await
        .map_err(|error| driver_error(shown, &source.url, "parsing the connection URL", error))?;
    options.app_name = Some("rustrag".to_string());
    if options.server_selection_timeout.is_none() {
        options.server_selection_timeout = Some(Duration::from_secs(15));
    }
    Client::with_options(options)
        .map_err(|error| driver_error(shown, &source.url, "creating the client", error))
}

/// Reads one collection when it exists; a missing collection was already
/// counted by the caller.
async fn read_optional(
    database: &Database,
    present: &HashMap<&str, String>,
    name: &str,
    report: &MigrationReport,
    url: &str,
) -> Result<Option<Vec<Document>>> {
    let Some(collection) = present.get(name) else {
        return Ok(None);
    };
    let found = database.collection::<Document>(collection);
    let mut cursor = found
        .find(doc! {})
        .sort(doc! { "_id": 1 })
        .await
        .map_err(|error| driver_error(&report.source, url, "starting a query", error))?;
    let mut rows = Vec::new();
    while cursor
        .advance()
        .await
        .map_err(|error| driver_error(&report.source, url, "reading rows", error))?
    {
        rows.push(
            cursor
                .deserialize_current()
                .map_err(|error| driver_error(&report.source, url, "decoding a row", error))?,
        );
    }
    Ok(Some(rows))
}

/// Formats a driver error with the credentials removed.
fn driver_error(shown: &str, raw_url: &str, operation: &str, error: impl fmt::Display) -> Error {
    let mut text = error.to_string();
    if !raw_url.is_empty() {
        text = text.replace(raw_url, shown);
    }
    if let Some(password) = url_password(raw_url) {
        text = text.replace(password, "***");
    }
    Error::Message(format!("mongodb {operation} ({shown}): {text}"))
}

/// The password part of `scheme://user:password@host`, if there is one.
fn url_password(url: &str) -> Option<&str> {
    let (_, rest) = url.split_once("://")?;
    let authority_end = rest.find(['/', '?']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let (userinfo, _) = authority.rsplit_once('@')?;
    let (_, password) = userinfo.split_once(':')?;
    if password.is_empty() {
        None
    } else {
        Some(password)
    }
}

/// Builds the JSON objects the shared document builder expects from
/// `full_docs`. A document id comes from `_id` (or `id`).
fn collect_documents(rows: &[Document], report: &mut MigrationReport) -> Map<String, Value> {
    let mut documents = Map::new();
    for row in rows {
        let Some(id) = record_id(row) else {
            report.skip("documents_without_id", 1);
            continue;
        };
        let mut object = Map::new();
        object.insert(
            "content".into(),
            Value::String(field_str(row, "content").unwrap_or_default().to_string()),
        );
        if let Some(file_path) = field_str(row, "file_path") {
            object.insert("file_path".into(), Value::String(file_path.to_string()));
        }
        if let Some(metadata @ Bson::Document(_)) = row.get("metadata") {
            object.insert("metadata".into(), bson_to_json(metadata));
        }
        for key in ["work", "code", "edition", "valid_from", "valid_to"] {
            if let Some(value) = row.get(key) {
                object.insert(key.to_string(), bson_to_json(value));
            }
        }
        documents.insert(id, Value::Object(object));
    }
    documents
}

/// Chunk KV rows, plus `vdb_chunks` rows whose id the KV collection lacks.
fn collect_chunks(
    text_chunks: &[Document],
    vdb_chunks: &[Document],
    report: &mut MigrationReport,
) -> Map<String, Value> {
    let mut chunks = Map::new();
    for (rows, primary) in [(text_chunks, true), (vdb_chunks, false)] {
        for row in rows {
            let Some(id) = record_id(row) else {
                report.skip("chunks_without_id", 1);
                continue;
            };
            if chunks.contains_key(&id) {
                // A `vdb_chunks` row usually mirrors a `text_chunks` row; that
                // is normal, not a duplicate record.
                if primary {
                    report.skip("duplicate_chunks", 1);
                }
                continue;
            }
            match chunk_value(row) {
                Some(value) => {
                    chunks.insert(id, value);
                }
                None => report.skip("chunks_without_content", 1),
            }
        }
    }
    chunks
}

/// One chunk in the JSON shape [`build_documents`] reads.
fn chunk_value(row: &Document) -> Option<Value> {
    let content = field_str(row, "content")?;
    if content.trim().is_empty() {
        return None;
    }
    let mut object = Map::new();
    object.insert("content".into(), Value::String(content.to_string()));
    object.insert(
        "file_path".into(),
        Value::String(field_str(row, "file_path").unwrap_or_default().to_string()),
    );
    object.insert(
        "full_doc_id".into(),
        Value::String(
            field_str(row, "full_doc_id")
                .unwrap_or_default()
                .to_string(),
        ),
    );
    if let Some(order) = field_u64(row, "chunk_order_index") {
        object.insert("chunk_order_index".into(), Value::from(order));
    }
    if let Some(tokens) = field_u64(row, "tokens") {
        object.insert("tokens".into(), Value::from(tokens));
    }
    Some(Value::Object(object))
}

/// Entities from `vdb_entities`, merged by name.
fn collect_entities(
    rows: &[Document],
    chunk_doc: &HashMap<String, String>,
    doc_windows: &HashMap<String, Window>,
    options: &MigrateOptions,
    report: &mut MigrationReport,
) -> Vec<StoredEntity> {
    let mut entities: Vec<StoredEntity> = Vec::new();
    let mut positions: HashMap<String, usize> = HashMap::new();
    for row in rows {
        let Some(name) = entity_name(row) else {
            report.skip("entities_without_name", 1);
            continue;
        };
        let source_ids = source_ids(row);
        if let Some(position) = positions.get(&name).copied() {
            for id in source_ids {
                if !entities[position].source_ids.contains(&id) {
                    entities[position].source_ids.push(id);
                }
            }
            continue;
        }
        let (document_id, window) =
            record_scope(&source_ids, chunk_doc, doc_windows, options.edition);
        let description = field_str(row, "description")
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                entity_description(&name, field_str(row, "content").unwrap_or_default())
            });
        let entity_type = field_str(row, "entity_type")
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .unwrap_or("UNKNOWN");
        positions.insert(name.clone(), entities.len());
        entities.push(StoredEntity {
            name,
            document_id,
            entity_type: entity_type.to_string(),
            description,
            source_ids,
            file_path: field_str(row, "file_path").unwrap_or_default().to_string(),
            window,
        });
    }
    entities.sort_by(|left, right| left.name.cmp(&right.name));
    entities
}

/// Relations from `vdb_relationships`, merged by sorted endpoint pair.
fn collect_relations(
    rows: &[Document],
    chunk_doc: &HashMap<String, String>,
    doc_windows: &HashMap<String, Window>,
    options: &MigrateOptions,
    report: &mut MigrationReport,
) -> Vec<StoredRelation> {
    let mut relations: Vec<StoredRelation> = Vec::new();
    let mut positions: HashMap<(String, String), usize> = HashMap::new();
    for row in rows {
        let (Some(left), Some(right)) = (field_str(row, "src_id"), field_str(row, "tgt_id")) else {
            report.skip("relations_without_endpoints", 1);
            continue;
        };
        let (src, tgt) = pair(left.trim(), right.trim());
        if src.is_empty() || tgt.is_empty() {
            report.skip("relations_without_endpoints", 1);
            continue;
        }
        let source_ids = source_ids(row);
        let weight = row_weight(row).max(relation_weight(&source_ids));
        let key = (src.clone(), tgt.clone());
        if let Some(position) = positions.get(&key).copied() {
            for id in source_ids {
                if !relations[position].source_ids.contains(&id) {
                    relations[position].source_ids.push(id);
                }
            }
            relations[position].weight = relations[position]
                .weight
                .max(relation_weight(&relations[position].source_ids))
                .max(weight);
            continue;
        }
        let content = field_str(row, "content").unwrap_or_default();
        let (content_keywords, content_description) = relation_content_parts(content);
        let keywords = match row.get("keywords") {
            Some(Bson::String(text)) => text.clone(),
            Some(Bson::Array(items)) => items
                .iter()
                .filter_map(Bson::as_str)
                .collect::<Vec<_>>()
                .join(", "),
            _ => content_keywords,
        };
        let description = field_str(row, "description")
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_string)
            .unwrap_or(content_description);
        let (document_id, window) =
            record_scope(&source_ids, chunk_doc, doc_windows, options.edition);
        positions.insert(key, relations.len());
        relations.push(StoredRelation {
            src,
            tgt,
            document_id,
            description,
            keywords,
            weight,
            source_ids,
            file_path: field_str(row, "file_path").unwrap_or_default().to_string(),
            window,
        });
    }
    relations.sort_by(|left, right| (&left.src, &left.tgt).cmp(&(&right.src, &right.tgt)));
    relations
}

fn collect_chunk_vectors(
    rows: &[Document],
    chunk_ids: &HashSet<String>,
    out: &mut Vec<VectorRecord>,
    report: &mut MigrationReport,
) {
    let mut seen = HashSet::new();
    for row in rows {
        let Some(id) = record_id(row) else {
            continue;
        };
        if !chunk_ids.contains(&id) {
            report.skip("vectors_without_record", 1);
            continue;
        }
        if !seen.insert(id.clone()) {
            report.skip("duplicate_vectors", 1);
            continue;
        }
        push_row_vector(out, report, VectorKind::Chunk, id, row);
    }
}

fn collect_entity_vectors(
    rows: &[Document],
    names: &HashSet<String>,
    out: &mut Vec<VectorRecord>,
    report: &mut MigrationReport,
) {
    let mut seen = HashSet::new();
    for row in rows {
        let Some(name) = entity_name(row) else {
            continue;
        };
        if !names.contains(&name) {
            continue;
        }
        if !seen.insert(name.clone()) {
            report.skip("duplicate_vectors", 1);
            continue;
        }
        push_row_vector(out, report, VectorKind::Entity, name, row);
    }
}

fn collect_relation_vectors(
    rows: &[Document],
    relation_ids: &HashSet<String>,
    out: &mut Vec<VectorRecord>,
    report: &mut MigrationReport,
) {
    let mut seen = HashSet::new();
    for row in rows {
        let (Some(left), Some(right)) = (field_str(row, "src_id"), field_str(row, "tgt_id")) else {
            continue;
        };
        let key = relation_key(left.trim(), right.trim());
        if !relation_ids.contains(&key) {
            continue;
        }
        if !seen.insert(key.clone()) {
            report.skip("duplicate_vectors", 1);
            continue;
        }
        push_row_vector(out, report, VectorKind::Relation, key, row);
    }
}

fn push_row_vector(
    out: &mut Vec<VectorRecord>,
    report: &mut MigrationReport,
    kind: VectorKind,
    id: String,
    row: &Document,
) {
    let Some(value) = row.get("embedding").or_else(|| row.get("vector")) else {
        return;
    };
    match embedding_from_bson(value) {
        Some(vector) => push_vector_record(out, report, kind, id, vector),
        None => report.skip("unreadable_vectors", 1),
    }
}

/// Reads an embedding from a BSON array or a little-endian `f32` binary.
fn embedding_from_bson(value: &Bson) -> Option<Vec<f32>> {
    let vector: Vec<f32> = match value {
        Bson::Array(items) => {
            let mut vector = Vec::with_capacity(items.len());
            for item in items {
                let number = match item {
                    Bson::Double(number) => *number,
                    Bson::Int32(number) => f64::from(*number),
                    Bson::Int64(number) => *number as f64,
                    _ => return None,
                };
                if !number.is_finite() {
                    return None;
                }
                vector.push(number as f32);
            }
            vector
        }
        Bson::Binary(binary) => {
            if binary.bytes.is_empty() || binary.bytes.len() % 4 != 0 {
                return None;
            }
            binary
                .bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect()
        }
        _ => return None,
    };
    if vector.is_empty() || vector.iter().any(|value| !value.is_finite()) {
        return None;
    }
    Some(vector)
}

/// Rows of a sidecar collection in the JSON shape the shared loader reads.
fn sidecar_rows(
    rows: &[Document],
    invalid_reason: &str,
    report: &mut MigrationReport,
) -> Map<String, Value> {
    let mut map = Map::new();
    for row in rows {
        let Some(id) = record_id(row) else {
            report.skip(invalid_reason, 1);
            continue;
        };
        let mut object = Map::new();
        for (key, value) in row {
            if key.as_str() != "_id" {
                object.insert(key.clone(), bson_to_json(value));
            }
        }
        map.insert(id, Value::Object(object));
    }
    map
}

fn record_id(row: &Document) -> Option<String> {
    bson_id(row.get("_id").or_else(|| row.get("id"))?)
}

fn bson_id(value: &Bson) -> Option<String> {
    let id = match value {
        Bson::String(text) => text.trim().to_string(),
        Bson::ObjectId(oid) => oid.to_hex(),
        Bson::Int32(number) => number.to_string(),
        Bson::Int64(number) => number.to_string(),
        _ => return None,
    };
    if id.is_empty() {
        None
    } else {
        Some(id)
    }
}

fn entity_name(row: &Document) -> Option<String> {
    match field_str(row, "entity_name").map(str::trim) {
        Some(name) if !name.is_empty() => Some(name.to_string()),
        _ => record_id(row),
    }
}

fn field_str<'a>(row: &'a Document, key: &str) -> Option<&'a str> {
    match row.get(key) {
        Some(Bson::String(text)) => Some(text),
        Some(Bson::Symbol(text)) => Some(text),
        _ => None,
    }
}

fn field_u64(row: &Document, key: &str) -> Option<u64> {
    match row.get(key) {
        Some(Bson::Int32(number)) if *number >= 0 => Some(*number as u64),
        Some(Bson::Int64(number)) if *number >= 0 => Some(*number as u64),
        Some(Bson::Double(number)) if number.is_finite() && *number >= 0.0 => Some(*number as u64),
        Some(Bson::String(text)) => text.trim().parse().ok(),
        _ => None,
    }
}

fn row_weight(row: &Document) -> f64 {
    match row.get("weight") {
        Some(Bson::Double(number)) if number.is_finite() => *number,
        Some(Bson::Int32(number)) => f64::from(*number),
        Some(Bson::Int64(number)) => *number as f64,
        Some(Bson::String(text)) => text.trim().parse().unwrap_or(1.0),
        _ => 1.0,
    }
}

/// the source's `source_id` is `<SEP>`-joined; custom importers may write an
/// array (sometimes named `source_ids`).
fn source_ids(row: &Document) -> Vec<String> {
    let value = row.get("source_id").or_else(|| row.get("source_ids"));
    match value {
        Some(Bson::String(text)) => split_ids(Some(text)),
        Some(Bson::Array(items)) => items
            .iter()
            .filter_map(bson_id)
            .filter(|id| !id.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

/// Converts a BSON value to JSON for the shared sidecar loaders and the
/// document metadata object. Types without a JSON counterpart become strings
/// so nothing is silently dropped.
fn bson_to_json(value: &Bson) -> Value {
    match value {
        Bson::Double(number) => serde_json::Number::from_f64(*number)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        Bson::String(text) | Bson::Symbol(text) | Bson::JavaScriptCode(text) => {
            Value::String(text.clone())
        }
        Bson::Array(items) => Value::Array(items.iter().map(bson_to_json).collect()),
        Bson::Document(object) => Value::Object(
            object
                .iter()
                .map(|(key, value)| (key.clone(), bson_to_json(value)))
                .collect(),
        ),
        Bson::Boolean(flag) => Value::Bool(*flag),
        Bson::Null | Bson::Undefined => Value::Null,
        Bson::Int32(number) => Value::Number((*number).into()),
        Bson::Int64(number) => Value::Number((*number).into()),
        Bson::Timestamp(timestamp) => Value::Number(timestamp.time.into()),
        Bson::Binary(binary) => Value::String(STANDARD.encode(&binary.bytes)),
        Bson::ObjectId(oid) => Value::String(oid.to_hex()),
        Bson::DateTime(date) => Value::String(date.try_to_rfc3339_string().unwrap_or_default()),
        Bson::Decimal128(decimal) => Value::String(decimal.to_string()),
        Bson::RegularExpression(regex) => Value::String(regex.pattern.clone()),
        Bson::MaxKey | Bson::MinKey | Bson::DbPointer(_) | Bson::JavaScriptCodeWithScope(_) => {
            Value::Null
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bm25::Analyzer;
    use crate::edition::Date;
    use crate::ru_lemma::Lemmatizer;

    fn analyzer() -> Analyzer {
        Analyzer::new(Lemmatizer::new(None))
    }

    fn document(value: Value) -> Document {
        mongodb::bson::to_document(&value).expect("document")
    }

    fn empty_maps() -> (HashMap<String, String>, HashMap<String, Window>) {
        (HashMap::new(), HashMap::new())
    }

    fn options() -> MigrateOptions {
        MigrateOptions::default()
    }

    #[test]
    fn converts_entities_with_names_defaults_and_source_lists() {
        let rows = vec![
            document(serde_json::json!({
                "_id": "ent-1",
                "entity_name": "Должник",
                "entity_type": "PERSON",
                "description": "организация-должник",
                "source_id": "chunk-1<SEP>chunk-2",
                "file_path": "docs/old.txt",
                "embedding": [1.0, 0.0]
            })),
            document(serde_json::json!({
                "_id": "Кредитор",
                "content": "Кредитор\nтребует исполнения"
            })),
        ];
        let (chunk_doc, doc_windows) = empty_maps();
        let mut report = MigrationReport::default();
        let entities = collect_entities(&rows, &chunk_doc, &doc_windows, &options(), &mut report);
        assert_eq!(entities.len(), 2);
        assert_eq!(entities[0].name, "Должник");
        assert_eq!(entities[0].entity_type, "PERSON");
        assert_eq!(entities[0].description, "организация-должник");
        assert_eq!(entities[0].source_ids, ["chunk-1", "chunk-2"]);
        assert_eq!(entities[0].file_path, "docs/old.txt");
        assert_eq!(entities[1].name, "Кредитор");
        assert_eq!(entities[1].entity_type, "UNKNOWN");
        assert_eq!(
            entities[1].description, "требует исполнения",
            "the embedding text fallback is used"
        );
        assert!(report.skipped.is_empty(), "{report:?}");
    }

    #[test]
    fn entity_without_name_or_id_is_skipped_and_counted() {
        let rows = vec![document(serde_json::json!({"entity_type": "PERSON"}))];
        let (chunk_doc, doc_windows) = empty_maps();
        let mut report = MigrationReport::default();
        let entities = collect_entities(&rows, &chunk_doc, &doc_windows, &options(), &mut report);
        assert!(entities.is_empty());
        assert_eq!(report.skipped.get("entities_without_name"), Some(&1));
    }

    #[test]
    fn converts_relations_sorts_the_pair_and_keeps_the_evidence_weight() {
        let rows = vec![
            document(serde_json::json!({
                "_id": "rel-1",
                "src_id": "Кредитор",
                "tgt_id": "Должник",
                "keywords": "долг, обязательство",
                "description": "требование кредитора",
                "source_id": "chunk-1<SEP>chunk-2",
                "file_path": "docs/old.txt",
                "weight": 1.5
            })),
            document(serde_json::json!({
                "_id": "rel-2",
                "src_id": "A",
                "tgt_id": "B",
                "content": "k1, k2\tA\nB\nописание"
            })),
        ];
        let (chunk_doc, doc_windows) = empty_maps();
        let mut report = MigrationReport::default();
        let relations = collect_relations(&rows, &chunk_doc, &doc_windows, &options(), &mut report);
        assert_eq!(relations.len(), 2);
        let sorted = |src: &str| {
            relations
                .iter()
                .find(|relation| relation.src == src)
                .unwrap_or_else(|| panic!("relation {src}"))
        };
        let legal = sorted("Должник");
        assert_eq!(legal.tgt, "Кредитор");
        assert_eq!(legal.keywords, "долг, обязательство");
        assert_eq!(legal.description, "требование кредитора");
        assert_eq!(
            legal.weight, 2.0,
            "weight never falls below the distinct source count"
        );
        let plain = sorted("A");
        assert_eq!(plain.tgt, "B");
        assert_eq!(plain.keywords, "k1, k2");
        assert_eq!(plain.description, "описание");
        assert_eq!(plain.weight, 1.0);
    }

    #[test]
    fn relation_without_endpoints_is_counted() {
        let rows = vec![document(serde_json::json!({"_id": "rel-1", "src_id": "A"}))];
        let (chunk_doc, doc_windows) = empty_maps();
        let mut report = MigrationReport::default();
        let relations = collect_relations(&rows, &chunk_doc, &doc_windows, &options(), &mut report);
        assert!(relations.is_empty());
        assert_eq!(report.skipped.get("relations_without_endpoints"), Some(&1));
    }

    #[test]
    fn chunk_ids_are_preserved_and_bm25_is_rebuilt() {
        let chunks_map = collect_chunks(
            &[document(serde_json::json!({
                "_id": "chunk-mongo-1",
                "content": "Должник подлежит ответственности.",
                "full_doc_id": "doc-mongo-1",
                "file_path": "docs/mongo.txt",
                "chunk_order_index": 0,
                "tokens": 5
            }))],
            &[],
            &mut MigrationReport::default(),
        );
        assert_eq!(chunks_map.len(), 1);
        let mut report = MigrationReport::default();
        let built = build_documents(&chunks_map, None, &analyzer(), &options(), &mut report);
        assert_eq!(built.chunk_count, 1);
        assert_eq!(built.documents.len(), 1);
        assert_eq!(built.documents[0].0.id, "doc-mongo-1");
        assert_eq!(built.documents[0].1[0].id, "chunk-mongo-1");
        assert_eq!(built.documents[0].1[0].document_id, "doc-mongo-1");
        assert_eq!(built.documents[0].1[0].file_path, "docs/mongo.txt");
        assert!(
            !built.documents[0].1[0].terms.is_empty(),
            "BM25 terms must be rebuilt"
        );
    }

    #[test]
    fn vdb_only_chunks_still_build_documents() {
        let chunks_map = collect_chunks(
            &[],
            &[document(serde_json::json!({
                "_id": "chunk-only-vdb",
                "content": "Текст из векторной коллекции.",
                "full_doc_id": "doc-vdb",
                "file_path": "docs/vdb.txt",
                "embedding": [0.1, 0.2, 0.3, 0.4]
            }))],
            &mut MigrationReport::default(),
        );
        let mut report = MigrationReport::default();
        let built = build_documents(&chunks_map, None, &analyzer(), &options(), &mut report);
        assert_eq!(built.documents.len(), 1);
        assert_eq!(built.documents[0].0.id, "doc-vdb");
        assert_eq!(built.documents[0].1[0].id, "chunk-only-vdb");
        assert_eq!(built.documents[0].1[0].file_path, "docs/vdb.txt");
    }

    #[test]
    fn chunk_without_content_is_counted() {
        let mut report = MigrationReport::default();
        let chunks = collect_chunks(
            &[document(
                serde_json::json!({"_id": "chunk-blank", "content": "   "}),
            )],
            &[],
            &mut report,
        );
        assert!(chunks.is_empty());
        assert_eq!(report.skipped.get("chunks_without_content"), Some(&1));
    }

    #[test]
    fn documents_keep_ids_and_optional_metadata() {
        let rows = [
            document(serde_json::json!({
                "_id": "doc-1",
                "content": "Должник подлежит ответственности.",
                "file_path": "docs/old.txt",
                "metadata": {"work": "gk_rf_395", "edition": "2020-01-01"}
            })),
            document(serde_json::json!({"content": "no id"})),
        ];
        let mut report = MigrationReport::default();
        let documents = collect_documents(&rows, &mut report);
        assert_eq!(documents.len(), 1);
        assert_eq!(report.skipped.get("documents_without_id"), Some(&1));
        let doc = documents.get("doc-1").unwrap();
        assert_eq!(
            doc.get("file_path").and_then(Value::as_str),
            Some("docs/old.txt")
        );
        assert_eq!(
            doc.get("metadata")
                .and_then(|metadata| metadata.get("work"))
                .and_then(Value::as_str),
            Some("gk_rf_395")
        );
    }

    #[test]
    fn document_metadata_dates_reach_the_window() {
        let docs = collect_documents(
            &[document(serde_json::json!({
                "_id": "doc-1",
                "content": "Должник подлежит ответственности.",
                "file_path": "docs/old.txt",
                "metadata": {"edition": "2020-01-01"}
            }))],
            &mut MigrationReport::default(),
        );
        let chunks = collect_chunks(
            &[document(serde_json::json!({
                "_id": "chunk-1",
                "content": "Должник подлежит ответственности.",
                "full_doc_id": "doc-1"
            }))],
            &[],
            &mut MigrationReport::default(),
        );
        let mut report = MigrationReport::default();
        let built = build_documents(&chunks, Some(&docs), &analyzer(), &options(), &mut report);
        assert_eq!(
            built.documents[0].0.window.valid_from,
            Some(Date::parse("2020-01-01").unwrap())
        );
        assert_eq!(
            built.documents[0].1[0].window.valid_from,
            Some(Date::parse("2020-01-01").unwrap())
        );
    }

    #[test]
    fn embeddings_accept_arrays_and_little_endian_binary() {
        assert_eq!(
            embedding_from_bson(&Bson::Array(vec![
                Bson::Double(1.5),
                Bson::Int32(2),
                Bson::Int64(3)
            ])),
            Some(vec![1.5, 2.0, 3.0])
        );
        let bytes: Vec<u8> = [1.0f32, -2.5]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let binary = Bson::Binary(mongodb::bson::Binary {
            subtype: mongodb::bson::spec::BinarySubtype::Generic,
            bytes,
        });
        assert_eq!(embedding_from_bson(&binary), Some(vec![1.0, -2.5]));

        assert_eq!(embedding_from_bson(&Bson::Array(Vec::new())), None);
        assert_eq!(
            embedding_from_bson(&Bson::Array(vec![Bson::Double(f64::NAN)])),
            None
        );
        assert_eq!(
            embedding_from_bson(&Bson::Array(vec![Bson::String("1".into())])),
            None
        );
        let odd = Bson::Binary(mongodb::bson::Binary {
            subtype: mongodb::bson::spec::BinarySubtype::Generic,
            bytes: vec![1, 2, 3],
        });
        assert_eq!(embedding_from_bson(&odd), None);
    }

    #[test]
    fn row_embedding_prefers_the_embedding_field() {
        let row = document(serde_json::json!({
            "_id": "chunk-1",
            "embedding": [1.0, 2.0],
            "vector": [9.0]
        }));
        let mut out = Vec::new();
        let mut report = MigrationReport::default();
        push_row_vector(
            &mut out,
            &mut report,
            VectorKind::Chunk,
            "chunk-1".into(),
            &row,
        );
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].vector, vec![1.0, 2.0]);

        let legacy = document(serde_json::json!({"_id": "chunk-2", "vector": [3.0]}));
        push_row_vector(
            &mut out,
            &mut report,
            VectorKind::Chunk,
            "chunk-2".into(),
            &legacy,
        );
        assert_eq!(out.len(), 2);
        assert_eq!(out[1].vector, vec![3.0]);
    }

    #[test]
    fn vectors_are_keyed_by_the_record_ids() {
        let chunks = collect_chunks(
            &[document(serde_json::json!({
                "_id": "chunk-1",
                "content": "Текст",
                "full_doc_id": "doc-1"
            }))],
            &[],
            &mut MigrationReport::default(),
        );
        let mut report = MigrationReport::default();
        let built = build_documents(&chunks, None, &analyzer(), &options(), &mut report);
        let mut out = Vec::new();
        collect_chunk_vectors(
            &[document(serde_json::json!({
                "_id": "chunk-1",
                "embedding": [1.0, 0.0]
            }))],
            &built.chunk_ids,
            &mut out,
            &mut report,
        );
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].id, "chunk-1");
        assert_eq!(out[0].kind, VectorKind::Chunk);

        let entity_rows = [document(serde_json::json!({
            "_id": "ent-1",
            "entity_name": "Должник",
            "vector": [0.0, 1.0]
        }))];
        let names = HashSet::from(["Должник".to_string()]);
        collect_entity_vectors(&entity_rows, &names, &mut out, &mut report);
        assert_eq!(out[1].id, "Должник");
        assert_eq!(out[1].kind, VectorKind::Entity);

        let relation_rows = [document(serde_json::json!({
            "_id": "rel-1",
            "src_id": "Кредитор",
            "tgt_id": "Должник",
            "vector": [0.5, 0.5]
        }))];
        let ids = HashSet::from(["Должник→Кредитор".to_string()]);
        collect_relation_vectors(&relation_rows, &ids, &mut out, &mut report);
        assert_eq!(out[2].id, "Должник→Кредитор");
        assert_eq!(out[2].kind, VectorKind::Relation);
    }

    #[test]
    fn one_dimension_is_kept_and_the_rest_are_counted() {
        let mut out = Vec::new();
        let mut report = MigrationReport::default();
        for (id, vector) in [
            ("chunk-a", vec![1.0f32, 0.0]),
            ("chunk-b", vec![0.0f32, 1.0]),
            ("chunk-c", vec![1.0f32, 2.0, 3.0]),
        ] {
            push_vector_record(&mut out, &mut report, VectorKind::Chunk, id.into(), vector);
        }
        retain_one_dimension(&mut out, &mut report);
        assert_eq!(out.len(), 2);
        assert_eq!(
            report.skipped.get("vectors_with_other_dimensions"),
            Some(&1)
        );
    }

    #[test]
    fn source_ids_accept_sep_strings_and_arrays() {
        let joined = document(serde_json::json!({"source_id": "chunk-1<SEP>chunk-2"}));
        assert_eq!(source_ids(&joined), ["chunk-1", "chunk-2"]);
        let array = document(serde_json::json!({"source_ids": ["chunk-1", " chunk-2 "]}));
        assert_eq!(source_ids(&array), ["chunk-1", "chunk-2"]);
        assert!(source_ids(&document(serde_json::json!({}))).is_empty());
    }

    #[test]
    fn sidecar_rows_keep_their_ids_and_values() {
        let status = [document(serde_json::json!({
            "_id": "doc-1",
            "status": "processed",
            "chunks_list": ["chunk-1"],
            "track_id": "track-1",
            "created_at": "2024-01-01T00:00:00+00:00"
        }))];
        let mut report = MigrationReport::default();
        let rows = sidecar_rows(&status, "doc_status_invalid_row", &mut report);
        let records = super::super::status::load_doc_statuses(Some(&rows), &mut report);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].id, "doc-1");
        assert_eq!(records[0].track_id, "track-1");
        assert_eq!(records[0].chunks_count, 1);

        let cache = [document(serde_json::json!({
            "_id": "mix:extract:abc",
            "return": "Ответ",
            "create_time": 1_700_000_000i64
        }))];
        let rows = sidecar_rows(&cache, "llm_cache_invalid_row", &mut report);
        let entries = super::super::status::load_llm_cache(Some(&rows), &mut report);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].key, "mix:extract:abc");
        assert_eq!(entries[0].response, "Ответ");
        assert_eq!(entries[0].created_at, 1_700_000_000);
    }

    #[test]
    fn bson_json_keeps_common_types() {
        let object = doc! {
            "text": "строка",
            "number": 7i32,
            "float": 1.5f64,
            "flag": true,
            "list": [1i32, 2i32],
            "nested": {"a": "b"},
            "nothing": Bson::Null,
            "oid": mongodb::bson::oid::ObjectId::parse_str("507f1f77bcf86cd799439011").unwrap(),
        };
        let json = bson_to_json(&Bson::Document(object));
        assert_eq!(json.get("text").and_then(Value::as_str), Some("строка"));
        assert_eq!(json.get("number").and_then(Value::as_i64), Some(7));
        assert_eq!(json.get("float").and_then(Value::as_f64), Some(1.5));
        assert_eq!(json.get("flag").and_then(Value::as_bool), Some(true));
        assert_eq!(json.pointer("/list/1").and_then(Value::as_i64), Some(2));
        assert_eq!(json.pointer("/nested/a").and_then(Value::as_str), Some("b"));
        assert!(json.get("nothing").is_some_and(Value::is_null));
        assert_eq!(
            json.get("oid").and_then(Value::as_str),
            Some("507f1f77bcf86cd799439011")
        );
    }

    #[test]
    fn source_debug_redacts_the_password() {
        let source = MongoSource {
            url: "mongodb://rustrag:secret@127.0.0.1:27017/lightrag".into(),
            workspace: Some("legal".into()),
        };
        let debug = format!("{source:?}");
        assert!(!debug.contains("secret"), "{debug}");
        assert!(
            debug.contains("rustrag:***@127.0.0.1:27017/lightrag"),
            "{debug}"
        );
        assert!(debug.contains("legal"), "{debug}");
        assert_eq!(url_password(&source.url), Some("secret"));
    }
}
