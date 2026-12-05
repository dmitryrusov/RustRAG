//! Migration from a file-backed working directory.
//!
//! The default stores are three JSON shapes plus one GraphML file:
//!
//! | File | Content |
//! |---|---|
//! | `kv_store_full_docs.json` | document id → `{content, file_path, ...}` |
//! | `kv_store_text_chunks.json` | chunk id → `{content, full_doc_id, file_path, chunk_order_index, ...}` |
//! | `graph_chunk_entity_relation.graphml` | the entity/relation graph |
//! | `vdb_chunks.json`, `vdb_entities.json`, `vdb_relationships.json` | NanoVectorDB rows and an f32 matrix |
//! | `kv_store_doc_status.json` | document id → source lifecycle row |
//! | `kv_store_llm_response_cache.json` | flattened cache key → cached answer |
//!
//! The doc-status and cache stores are optional: an older installation may not
//! have written them, and their absence is not an error. A status row keeps its
//! id (the map key) verbatim; unknown fields are ignored and missing ones are
//! defaulted. A status value outside the source vocabulary is skipped and
//! counted, never coerced to `processed`.
//!
//! The ids are the same content hashes this crate computes ([`crate::ids`]), so
//! a migrated chunk keeps its `chunk-…` id, a document its `doc-…` id and a
//! relation its sorted `src→tgt` vector key. BM25 terms are not stored by
//! the source and are rebuilt here with the supplied [`Analyzer`].
//!
//! NanoVectorDB writes its vectors as one base64 matrix of little-endian
//! `float32`. Older source versions also left a per-record `vector` field
//! (base64 → zlib → little-endian `float16`); that field is used as a fallback
//! when the matrix is absent.
//!
//! GraphRAG output is handled by [`migrate_graphrag`]: it reads the CSV/JSON
//! exports of `create_final_documents`, `create_final_text_units`,
//! `create_final_entities` and `create_final_relationships`.
//!
//! The source PostgreSQL backend is handled by
//! [`migrate_postgres`]: it reads the same logical records from the
//! `LIGHTRAG_*` tables, filtered by the `workspace` column. The file and
//! database importers share the record builders, the duplicate policy and the
//! workspace writer, so an imported store behaves identically regardless of
//! where it came from. `LIGHTRAG_DOC_STATUS` and `LIGHTRAG_LLM_CACHE` are read
//! when present; an installation that predates them migrates without them.
//!
//! The source Qdrant backend is handled by [`migrate_qdrant`]: it
//! scrolls the `lightrag_vdb_{chunks,entities,relationships}` collections,
//! filters points by `workspace_id`, rebuilds documents from chunk payloads and
//! takes entities, relations and embeddings from the same points.
//!
//! The source MongoDB backend is handled by [`migrate_mongodb`] (feature
//! `migrate-mongodb`; a build without it reports how to enable it): it
//! reads the `{workspace}_`-prefixed collections (`full_docs`, `text_chunks`,
//! `vdb_*`, `doc_status`, `llm_response_cache`), rebuilds documents and graph
//! records from the stored payloads and keeps their ids.
//!
//! The source Neo4j backend is handled by [`migrate_neo4j`]: it merges
//! the nodes and `:DIRECTED` edges of one workspace label into a workspace that
//! already has chunks, because Neo4j stores the graph only.
//!
//! # What migration cannot recover
//!
//! The source has no notion of an edition window. Dates therefore come from
//! optional per-document `work`/`code`/`edition` fields (written by custom
//! importers) or from [`MigrateOptions`], and default to "always valid". Pass
//! `--edition` to date a whole import, or `--work` to make a later import of
//! the same act close the earlier one.
//!
//! Cached answers are preserved data, not hits. The source flattened key is
//! `{mode}:{cache_type}:{hash}`, while this crate serves an answer only when
//! `args_hash(model, system, question, context)` matches. A cache row does not
//! carry the model, system prompt or context, so the new key cannot be rebuilt;
//! the source key is kept verbatim and a new query will not find these rows.
//! The migration report says so once instead of reporting them as cache hits.

mod documents;
mod graph;
mod graphml;
mod graphrag;
mod mongodb_source;
mod neo4j;
mod payload;
mod postgres;
mod qdrant;
mod status;
mod vectors;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::future::Future;
use std::path::Path;

use serde::Serialize;
use serde_json::{Map, Value};

use crate::bm25::Analyzer;
use crate::edition::Date;
use crate::error::{Error, Result};
use crate::store::records::{
    DocStatusRecord, DocumentRecord, LlmCacheEntry, StoredChunk, StoredEntity, StoredRelation,
    VectorKind, VectorRecord,
};
use crate::store::Workspace;

use documents::{build_documents, BuiltDocuments};
use graph::build_graph;
pub use graphrag::migrate_graphrag;
#[cfg(feature = "migrate-mongodb")]
mod mongodb;
#[cfg(not(feature = "migrate-mongodb"))]
#[path = "mongodb_off.rs"]
mod mongodb;
pub use mongodb::migrate_mongodb;
pub use mongodb_source::MongoSource;
pub use neo4j::{migrate_neo4j, Neo4jSource};
pub use postgres::migrate_postgres;
pub use qdrant::{migrate_qdrant, QdrantSource};
use vectors::collect_vectors;

/// Options for [`migrate_source`].
#[derive(Clone, Debug, Default)]
pub struct MigrateOptions {
    /// Work identifier applied to documents without their own `work`.
    ///
    /// Documents of the same work are treated as editions, so a later
    /// `edition` closes the window of an earlier one.
    pub work: Option<String>,
    /// Default legal code alias for documents without their own `code`.
    pub code: Option<String>,
    /// Start of the validity window applied to documents without their own
    /// `edition`/`valid_from`.
    pub edition: Option<Date>,
    /// Parse and report without creating or modifying a workspace.
    pub dry_run: bool,
    /// Allow importing into a non-empty workspace.
    pub force: bool,
}

/// Number of migrated vectors per store.
#[derive(Clone, Debug, Default, Serialize)]
pub struct VectorCounts {
    /// Chunk embeddings.
    pub chunk: usize,
    /// Entity embeddings.
    pub entity: usize,
    /// Relation embeddings.
    pub relation: usize,
}

impl VectorCounts {
    /// Total number of vectors.
    pub fn total(&self) -> usize {
        self.chunk + self.entity + self.relation
    }
}

/// Result of a migration run.
#[derive(Clone, Debug, Default, Serialize)]
pub struct MigrationReport {
    /// Source directory as given.
    pub source: String,
    /// Destination workspace as given.
    pub workspace: String,
    /// True when nothing was written.
    pub dry_run: bool,
    /// Documents imported.
    pub documents: usize,
    /// Chunks imported (before workspace-level deduplication).
    pub chunks: usize,
    /// Entities imported.
    pub entities: usize,
    /// Relations imported.
    pub relations: usize,
    /// Vectors imported, by store.
    pub vectors: VectorCounts,
    /// Document status rows imported (after the target's own rows are kept).
    pub doc_statuses: usize,
    /// LLM response cache entries imported (preserved data, not query hits).
    pub llm_cache: usize,
    /// Counts of records that could not be imported, by reason.
    pub skipped: BTreeMap<String, usize>,
    /// Human-readable problems, capped at [`MAX_WARNINGS`].
    pub warnings: Vec<String>,
    /// Warnings omitted from `warnings` after the cap.
    pub suppressed_warnings: usize,
}

/// Maximum number of warnings kept in a [`MigrationReport`].
pub const MAX_WARNINGS: usize = 50;

impl MigrationReport {
    fn skip(&mut self, reason: &str, count: usize) {
        if count > 0 {
            *self.skipped.entry(reason.to_string()).or_insert(0) += count;
        }
    }

    fn warn(&mut self, message: impl Into<String>) {
        if self.warnings.len() < MAX_WARNINGS {
            self.warnings.push(message.into());
        } else {
            self.suppressed_warnings += 1;
        }
    }
}

/// Migrate a the source file-backed working directory into a workspace.
///
/// `source` is the directory that directly contains `kv_store_text_chunks.json`
/// (the source's working directory, or `WORKING_DIR/<workspace>` when namespaces
/// are used). `workspace` is created when absent. A non-empty workspace is
/// rejected unless [`MigrateOptions::force`] is set.
///
/// # Errors
///
/// Missing chunk storage, malformed JSON/GraphML, unsupported workspace state
/// or I/O failures. Records that are individually broken are skipped and
/// counted in [`MigrationReport::skipped`] instead.
pub fn migrate_source(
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

    let chunks_map = load_object(&source.join("kv_store_text_chunks.json"))?.ok_or_else(|| {
        Error::Message(format!(
            "{}: kv_store_text_chunks.json not found; is this a the source working directory?",
            source.display()
        ))
    })?;
    let docs_map = load_object(&source.join("kv_store_full_docs.json"))?;
    let status_map = load_object(&source.join(status::DOC_STATUS_FILE))?;
    let cache_map = load_object(&source.join(status::LLM_CACHE_FILE))?;
    let doc_statuses = status::load_doc_statuses(status_map.as_ref(), &mut report);
    let llm_cache = status::load_llm_cache(cache_map.as_ref(), &mut report);

    let BuiltDocuments {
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

    let (entities, relations) =
        build_graph(source, &chunk_doc, &doc_windows, options, &mut report)?;
    let entity_names: HashSet<String> = entities.iter().map(|entity| entity.name.clone()).collect();
    let relation_ids: HashSet<String> = relations
        .iter()
        .map(|relation| relation_key(&relation.src, &relation.tgt))
        .collect();

    let mut vector_records = Vec::new();
    collect_vectors(
        source,
        "vdb_chunks.json",
        VectorKind::Chunk,
        &chunk_ids,
        &mut vector_records,
        &mut report,
    )?;
    collect_vectors(
        source,
        "vdb_entities.json",
        VectorKind::Entity,
        &entity_names,
        &mut vector_records,
        &mut report,
    )?;
    collect_vectors(
        source,
        "vdb_relationships.json",
        VectorKind::Relation,
        &relation_ids,
        &mut vector_records,
        &mut report,
    )?;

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

    persist(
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

/// Writes imported records into a new or existing workspace.
///
/// Shared by the the source and GraphRAG importers so both get the same
/// non-empty guard, forced-run deduplication and bookkeeping.
#[allow(clippy::too_many_arguments)]
fn persist(
    workspace: &Path,
    documents: Vec<(DocumentRecord, Vec<StoredChunk>)>,
    mut entities: Vec<StoredEntity>,
    mut relations: Vec<StoredRelation>,
    vectors: Vec<VectorRecord>,
    doc_statuses: Vec<DocStatusRecord>,
    mut llm_cache: Vec<LlmCacheEntry>,
    options: &MigrateOptions,
    report: &mut MigrationReport,
) -> Result<()> {
    let mut workspace_handle = if workspace.join("meta.json").exists() {
        Workspace::open(workspace)?
    } else {
        Workspace::create(workspace)?
    };
    if !workspace_handle.documents().is_empty() && !options.force {
        return Err(Error::Message(format!(
            "{} already contains documents; pass --force to merge",
            workspace.display()
        )));
    }

    // A forced re-run must not duplicate graph records: chunks and vectors are
    // merged by id, but entities/relations are append-only in the workspace.
    let existing_entities: HashSet<String> = workspace_handle
        .entities()
        .iter()
        .map(|entity| entity.name.clone())
        .collect();
    let existing_relations: HashSet<String> = workspace_handle
        .relations()
        .iter()
        .map(|relation| relation_key(&relation.src, &relation.tgt))
        .collect();
    entities.retain(|entity| !existing_entities.contains(&entity.name));
    relations.retain(|relation| {
        !existing_relations.contains(&relation_key(&relation.src, &relation.tgt))
    });
    report.entities = entities.len();
    report.relations = relations.len();

    // Status rows and cached answers are keyed by source id. A forced re-run
    // must keep the target's row: a migrated answer is preserved data, not a
    // newer result, and a rescheduled status must not be rewound.
    //
    // `add_documents` below stamps a `processed` row for every imported
    // document, so status rows are installed after it. A target row that the
    // source also has is restored from this snapshot instead of being skipped
    // only in name: the write above would otherwise rewind it to `processed`.
    let existing_statuses: HashSet<String> = workspace_handle
        .doc_statuses()
        .iter()
        .map(|record| record.id.clone())
        .collect();
    let preserved: HashMap<String, DocStatusRecord> = workspace_handle
        .doc_statuses()
        .iter()
        .cloned()
        .map(|record| (record.id.clone(), record))
        .collect();
    let mut install: Vec<DocStatusRecord> = Vec::new();
    let mut skipped_ids: Vec<String> = Vec::new();
    for record in doc_statuses {
        if existing_statuses.contains(&record.id) {
            skipped_ids.push(record.id);
        } else {
            install.push(record);
        }
    }
    report.skip("doc_status_exists", skipped_ids.len());
    report.doc_statuses = install.len();
    let before = llm_cache.len();
    llm_cache.retain(|entry| workspace_handle.llm_cache_get(&entry.key).is_none());
    report.skip("llm_cache_exists", before - llm_cache.len());
    report.llm_cache = llm_cache.len();

    workspace_handle.add_documents(documents)?;
    workspace_handle.add_records(entities, relations, vectors)?;

    if !install.is_empty() || !skipped_ids.is_empty() {
        let mut touched: Vec<String> = install.iter().map(|record| record.id.clone()).collect();
        touched.extend(skipped_ids.iter().cloned());
        workspace_handle.remove_doc_statuses(&touched);
        workspace_handle.doc_statuses_mut().extend(
            install.into_iter().chain(
                skipped_ids
                    .iter()
                    .filter_map(|id| preserved.get(id).cloned()),
            ),
        );
    }

    workspace_handle.close_editions()?;
    workspace_handle.save()?;
    if !llm_cache.is_empty() {
        // Answers are persisted on their own schedule; `save` above only wrote
        // the entries the target already had.
        workspace_handle.import_llm_cache(llm_cache, false)?;
    }
    Ok(())
}

/// Runs an async importer on a dedicated current-thread runtime.
///
/// Migration is a CLI operation, while `sqlx` and `reqwest` are async. A
/// nested runtime would panic on `block_on`, so the helper refuses to start
/// inside one and asks the caller to use a blocking thread instead.
fn block_on_migration<F, T>(label: &str, future: F) -> Result<T>
where
    F: Future<Output = Result<T>>,
{
    if tokio::runtime::Handle::try_current().is_ok() {
        return Err(Error::Message(format!(
            "{label} migration is blocking; run it from the CLI or a blocking thread"
        )));
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| Error::Message(format!("cannot start async runtime: {error}")))?;
    runtime.block_on(future)
}

/// Reads a JSON object, treating a missing file as `None`.
fn load_object(path: &Path) -> Result<Option<Map<String, Value>>> {
    let raw = match fs::read_to_string(path) {
        Ok(raw) => raw,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(Error::from(error)),
    };
    match serde_json::from_str::<Value>(&raw)? {
        Value::Object(map) => Ok(Some(map)),
        other => Err(Error::Message(format!(
            "{}: expected a JSON object, got {}",
            path.display(),
            json_kind(&other)
        ))),
    }
}

/// Reads `vdb_*.json` and validates that it has a `data` array.
fn load_vdb(path: &Path) -> Result<Option<Map<String, Value>>> {
    let Some(root) = load_object(path)? else {
        return Ok(None);
    };
    if !root.get("data").is_some_and(Value::is_array) {
        return Err(Error::Message(format!(
            "{}: NanoVectorDB file has no `data` array",
            path.display()
        )));
    }
    Ok(Some(root))
}

/// Reads `vdb_*.json` rows without decoding their matrix.
fn load_vdb_rows(path: &Path) -> Result<Option<Vec<Value>>> {
    Ok(load_vdb(path)?.and_then(|root| root.get("data").and_then(Value::as_array).cloned()))
}

fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

fn string_field(object: &Map<String, Value>, key: &str) -> Option<String> {
    object.get(key).and_then(Value::as_str).map(str::to_string)
}

fn string_or_joined(object: &Map<String, Value>, key: &str) -> Option<String> {
    match object.get(key)? {
        Value::String(value) => Some(value.clone()),
        Value::Array(values) => Some(
            values
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(", "),
        ),
        _ => None,
    }
}

fn integer_field(object: &Map<String, Value>, key: &str) -> Option<u64> {
    object.get(key).and_then(|value| {
        value
            .as_u64()
            .or_else(|| value.as_str().and_then(|text| text.parse().ok()))
    })
}

/// Parses a document date given as `YYYY-MM-DD`, `DD.MM.YYYY` or `YYYYMMDD`.
fn value_date(value: Option<&Value>, report: &mut MigrationReport) -> Option<Date> {
    match value? {
        Value::String(text) => match Date::parse(text) {
            Ok(date) => Some(date),
            Err(error) => {
                report.warn(format!("ignoring invalid date {text:?}: {error}"));
                None
            }
        },
        Value::Number(number) => {
            let raw = number.as_u64().unwrap_or(0);
            let date = Date::new(
                (raw / 10_000) as u32,
                ((raw / 100) % 100) as u32,
                (raw % 100) as u32,
            );
            match date {
                Ok(date) => Some(date),
                Err(_) => {
                    report.warn(format!("ignoring invalid numeric date {raw}"));
                    None
                }
            }
        }
        _ => None,
    }
}

/// Splits the source's `<SEP>`-joined source-chunk list.
fn split_ids(value: Option<&str>) -> Vec<String> {
    value
        .map(|value| {
            value
                .split("<SEP>")
                .map(str::trim)
                .filter(|part| !part.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// Sorted endpoint pair, matching the source's relation vector identity.
fn pair(left: &str, right: &str) -> (String, String) {
    if left <= right {
        (left.to_string(), right.to_string())
    } else {
        (right.to_string(), left.to_string())
    }
}

/// Workspace identity of a relation vector (`src→tgt`, endpoints sorted).
fn relation_key(left: &str, right: &str) -> String {
    let (src, tgt) = pair(left, right);
    format!("{src}→{tgt}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_is_sorted() {
        assert_eq!(pair("b", "a"), ("a".to_string(), "b".to_string()));
        assert_eq!(pair("a", "b"), ("a".to_string(), "b".to_string()));
    }

    #[test]
    fn splits_source_ids() {
        assert_eq!(
            split_ids(Some("chunk-1<SEP>chunk-2")),
            vec!["chunk-1".to_string(), "chunk-2".to_string()]
        );
        assert!(split_ids(Some("")).is_empty());
        assert!(split_ids(None).is_empty());
    }
}
