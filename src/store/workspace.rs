//! File-backed workspace: records, BM25 index and on-disk format.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, RwLock};

use crate::bm25::{Analysis, Bm25Index, Bm25Params};
use crate::edition::{Date, DocumentMeta};
use crate::error::{Error, Result};
use crate::store::graph::GraphStore;
use crate::store::owner::Ownership;
use crate::store::postgres::{Loaded, PgStore, Snapshot};
use crate::store::qdrant::QdrantStore;
use crate::store::records::{
    AssetRecord, DocStatus, DocStatusRecord, DocumentRecord, LlmCacheEntry, StoredChunk,
    StoredEntity, StoredRelation, VectorRecord, Window,
};
use crate::store::vector_ledger::VectorLedger;

/// Maximum cached answers kept per workspace.
pub const MAX_LLM_CACHE_ENTRIES: usize = 5_000;

/// Counts and date coverage of a workspace.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WorkspaceInfo {
    /// Number of documents.
    pub documents: usize,
    /// Number of chunks.
    pub chunks: usize,
    /// Number of entity records.
    pub entities: usize,
    /// Number of relation records.
    pub relations: usize,
    /// Number of stored vectors.
    pub vectors: usize,
    /// Earliest declared validity start.
    pub earliest: Option<Date>,
    /// Latest declared validity end.
    pub latest: Option<Date>,
}

/// Compute [`WorkspaceInfo`] from record slices.
///
/// Shared by the in-memory workspace and the persisted metadata row, so the
/// counters written by `save` and the counters of an opened workspace agree.
pub(crate) fn workspace_info(
    documents: &[DocumentRecord],
    chunks: &[StoredChunk],
    entities: &[StoredEntity],
    relations: &[StoredRelation],
    vectors: &[VectorRecord],
) -> WorkspaceInfo {
    WorkspaceInfo {
        documents: documents.len(),
        chunks: chunks.len(),
        entities: entities.len(),
        relations: relations.len(),
        vectors: vectors.len(),
        earliest: documents
            .iter()
            .filter_map(|document| document.window.valid_from)
            .min(),
        latest: documents
            .iter()
            .filter_map(|document| document.window.valid_to)
            .max(),
    }
}

/// One BM25 hit resolved to its stored chunk.
#[derive(Clone, Debug, PartialEq)]
pub struct StoredHit {
    /// Chunk data.
    pub chunk: StoredChunk,
    /// BM25 score.
    pub score: f64,
}

/// A workspace with all records loaded in memory.
///
/// `root` is a directory for the file backend and a redacted
/// `postgres://…/db#name` location for the PostgreSQL backend. Records are
/// memory-resident either way; saving writes a committed generation directory
/// or one database transaction.
pub struct Workspace {
    pub(super) root: PathBuf,
    /// Directory holding the record files of the current generation.
    ///
    /// A file save writes a new generation directory and makes it current by
    /// replacing `meta.json`; the pointer follows the committed generation so a
    /// later status/cache write lands next to the records it describes.
    pub(super) records_dir: RwLock<PathBuf>,
    pub(super) documents: Vec<DocumentRecord>,
    pub(super) doc_status: Vec<DocStatusRecord>,
    pub(super) llm_cache: Vec<LlmCacheEntry>,
    pub(super) chunks: Vec<StoredChunk>,
    pub(super) chunk_positions: HashMap<String, usize>,
    /// Positions of the chunks of each document, in increasing order within
    /// one `insert_document` call. Kept next to `chunk_positions`.
    pub(super) document_chunks: HashMap<String, Vec<usize>>,
    pub(super) entities: Vec<StoredEntity>,
    pub(super) relations: Vec<StoredRelation>,
    pub(super) vectors: Vec<VectorRecord>,
    /// What the vector store holds of `vectors`; every change of the list
    /// goes through it.
    pub(super) vector_ledger: Mutex<VectorLedger>,
    /// Binary assets (images) extracted from documents, content-addressed.
    pub(super) assets: Vec<AssetRecord>,
    pub(super) bm25: Bm25Index,
    pub(super) pipeline: Option<crate::pipeline::PipelineConfig>,
    pub(super) postgres: Option<PgStore>,
    pub(super) qdrant: Option<QdrantStore>,
    pub(super) graph: Option<GraphStore>,
    /// The id that claims the external stores; set by the file backend only.
    pub(super) owner: Option<Ownership>,
    /// Candidate limit when the workspace was opened for an approximate query.
    ///
    /// `Some` means the vectors were deliberately not loaded; a query must use
    /// [`Workspace::ann_snapshot`] and `save` is refused.
    pub(super) ann_limit: Option<usize>,
    /// True for a date-filtered view opened only for reading.
    ///
    /// A view holds the records in force on one date; saving it would replace
    /// every other edition, so [`Workspace::save`] refuses.
    pub(super) read_only: bool,
}

impl Workspace {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn assemble(
        root: PathBuf,
        documents: Vec<DocumentRecord>,
        doc_status: Vec<DocStatusRecord>,
        chunks: Vec<StoredChunk>,
        entities: Vec<StoredEntity>,
        relations: Vec<StoredRelation>,
        vectors: Vec<VectorRecord>,
        pipeline: Option<crate::pipeline::PipelineConfig>,
    ) -> Result<Self> {
        let mut chunk_positions = HashMap::with_capacity(chunks.len());
        let mut bm25 = Bm25Index::new(Bm25Params::legal());
        for (index, chunk) in chunks.iter().enumerate() {
            chunk_positions.insert(chunk.id.clone(), index);
            bm25.add_document(&chunk.id, &chunk_analysis(chunk), &chunk_meta(chunk))?;
        }
        let document_chunks = index_documents(&chunks);
        Ok(Self {
            root: root.clone(),
            records_dir: RwLock::new(root),
            documents,
            doc_status,
            llm_cache: Vec::new(),
            chunks,
            chunk_positions,
            document_chunks,
            entities,
            relations,
            vectors,
            vector_ledger: Mutex::new(VectorLedger::default()),
            assets: Vec::new(),
            bm25,
            pipeline,
            postgres: None,
            qdrant: None,
            graph: None,
            owner: None,
            ann_limit: None,
            read_only: false,
        })
    }

    pub(super) fn from_postgres(store: PgStore, loaded: Loaded) -> Result<Self> {
        Self::from_postgres_inner(store, loaded, false)
    }

    pub(super) fn from_postgres_visible(store: PgStore, loaded: Loaded) -> Result<Self> {
        Self::from_postgres_inner(store, loaded, true)
    }

    fn from_postgres_inner(store: PgStore, loaded: Loaded, read_only: bool) -> Result<Self> {
        let root = PathBuf::from(store.location().to_string());
        let llm_cache = loaded.llm_cache;
        let assets = loaded.assets;
        let mut workspace = Self::assemble(
            root,
            loaded.documents,
            loaded.doc_status,
            loaded.chunks,
            loaded.entities,
            loaded.relations,
            loaded.vectors,
            loaded.pipeline,
        )?;
        workspace.llm_cache = llm_cache;
        workspace.assets = assets;
        workspace.postgres = Some(store);
        workspace.read_only = read_only;
        Ok(workspace)
    }

    pub(super) fn empty_postgres(store: PgStore) -> Result<Self> {
        let root = PathBuf::from(store.location().to_string());
        let mut workspace = Self::assemble(
            root,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            None,
        )?;
        workspace.postgres = Some(store);
        Ok(workspace)
    }

    /// Workspace location: a directory, or a redacted PostgreSQL location.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Directory holding the record files of the current generation.
    ///
    /// A file workspace never mixes generations: a save writes every record into
    /// a fresh directory and then atomically replaces `meta.json`, which names
    /// it. This returns the generation the metadata currently commits to, so
    /// callers (and tests) do not have to guess the directory name. A
    /// PostgreSQL workspace has no record directory and returns its location.
    pub fn data_dir(&self) -> PathBuf {
        self.records_dir
            .read()
            .map(|guard| guard.clone())
            .unwrap_or_else(|_| self.root.clone())
    }

    /// Point this handle at a freshly committed generation.
    pub(super) fn set_records_dir(&self, directory: PathBuf) {
        if let Ok(mut guard) = self.records_dir.write() {
            *guard = directory;
        }
    }

    /// Counts and date coverage.
    pub fn info(&self) -> WorkspaceInfo {
        workspace_info(
            &self.documents,
            &self.chunks,
            &self.entities,
            &self.relations,
            &self.vectors,
        )
    }

    /// Stored chunks in insertion order.
    pub fn chunks(&self) -> &[StoredChunk] {
        &self.chunks
    }

    /// One chunk by id.
    pub fn chunk(&self, id: &str) -> Option<&StoredChunk> {
        self.chunk_positions
            .get(id)
            .map(|&position| &self.chunks[position])
    }

    /// The chunks a document owns, in insertion order.
    pub fn document_chunks(&self, document_id: &str) -> Vec<&StoredChunk> {
        let Some(positions) = self.document_chunks.get(document_id) else {
            return Vec::new();
        };
        let mut positions = positions.clone();
        positions.sort_unstable();
        positions.dedup();
        positions
            .into_iter()
            .map(|position| &self.chunks[position])
            .filter(|chunk| chunk.owners().contains(&document_id))
            .collect()
    }

    /// Rebuild the chunk lookups after the chunk list was replaced.
    pub(super) fn reindex_chunks(&mut self) {
        self.chunk_positions = self
            .chunks
            .iter()
            .enumerate()
            .map(|(index, chunk)| (chunk.id.clone(), index))
            .collect();
        self.document_chunks = index_documents(&self.chunks);
    }

    /// Append graph records and vectors without a document.
    ///
    /// Used by the API/pipeline after extraction and embedding, where the
    /// chunks already exist. Windows are kept as supplied (default means always
    /// valid).
    ///
    /// # Errors
    ///
    /// Never fails today; the result is kept for a future backend that can
    /// reject inconsistent records.
    pub fn add_records(
        &mut self,
        entities: Vec<StoredEntity>,
        relations: Vec<StoredRelation>,
        vectors: Vec<VectorRecord>,
    ) -> Result<()> {
        self.entities.extend(entities);
        self.relations.extend(relations);
        VectorLedger::of(&mut self.vector_ledger).put(&mut self.vectors, vectors);
        Ok(())
    }

    /// Stored documents.
    pub fn documents(&self) -> &[DocumentRecord] {
        &self.documents
    }

    /// Processing status of every ingested document, in insertion order.
    pub fn doc_statuses(&self) -> &[DocStatusRecord] {
        &self.doc_status
    }

    /// Processing status of one document.
    pub fn doc_status(&self, id: &str) -> Option<&DocStatusRecord> {
        self.doc_status.iter().find(|record| record.id == id)
    }

    /// Mutable status rows.
    ///
    /// Used by the conflict-repair endpoint, which marks demoted documents with
    /// `metadata.is_duplicate`; the caller persists through
    /// [`Workspace::persist_statuses`].
    pub fn doc_statuses_mut(&mut self) -> &mut Vec<DocStatusRecord> {
        &mut self.doc_status
    }

    /// Insert or replace a status record, preserving its creation time.
    ///
    /// The caller owns the payload; the worker builds it on enqueue and updates
    /// `status`/`updated_at` on every transition.
    pub fn upsert_doc_status(&mut self, mut record: DocStatusRecord) {
        if record.created_at.is_empty() {
            record.created_at = now_rfc3339();
        }
        record.updated_at = now_rfc3339();
        match self
            .doc_status
            .iter_mut()
            .find(|existing| existing.id == record.id)
        {
            Some(existing) => {
                if !existing.created_at.is_empty() {
                    record.created_at = existing.created_at.clone();
                }
                *existing = record;
            }
            None => self.doc_status.push(record),
        }
    }

    /// Rename a status row after a file was parsed into its content id.
    ///
    /// A queued upload is keyed by a hash of its raw bytes; once the parser
    /// produces text, the document id becomes the text id used by chunks and
    /// vectors. Returns `false` when the old row is missing or `new_id` already
    /// exists (a duplicate upload).
    pub fn rename_doc_status(&mut self, old_id: &str, new_id: &str) -> bool {
        if old_id == new_id {
            return true;
        }
        if self.doc_status.iter().any(|record| record.id == new_id) {
            return false;
        }
        let Some(record) = self
            .doc_status
            .iter_mut()
            .find(|record| record.id == old_id)
        else {
            return false;
        };
        record.id = new_id.to_string();
        record.updated_at = now_rfc3339();
        true
    }

    /// Replace the preview and length of a status row.
    ///
    /// Used after a file parser produces the text: the queued row described the
    /// filename, the parsed row describes its content. `chunks_count` is left
    /// to the indexing step.
    pub fn describe_doc_status(
        &mut self,
        id: &str,
        content_summary: String,
        content_length: usize,
    ) {
        if let Some(record) = self.doc_status.iter_mut().find(|record| record.id == id) {
            record.content_summary = content_summary;
            record.content_length = content_length;
            record.updated_at = now_rfc3339();
        }
    }

    /// Merge parser bookkeeping into a status row without changing its state.
    pub fn annotate_doc_status(&mut self, id: &str, metadata: serde_json::Value) {
        if let Some(record) = self.doc_status.iter_mut().find(|record| record.id == id) {
            if let Some(target) = record.metadata.as_object_mut() {
                if let Some(source) = metadata.as_object() {
                    for (key, value) in source {
                        target.insert(key.clone(), value.clone());
                    }
                }
            } else {
                record.metadata = metadata;
            }
            record.updated_at = now_rfc3339();
        }
    }

    /// Remove status rows by id; returns how many disappeared.
    ///
    /// Used by `/documents/reprocess_failed` before a failed file is queued
    /// again: the retry may produce a different (text) id, and the old failed
    /// row must not be mistaken for a duplicate of the retry.
    pub fn remove_doc_statuses(&mut self, ids: &[String]) -> usize {
        let before = self.doc_status.len();
        self.doc_status.retain(|record| !ids.contains(&record.id));
        before - self.doc_status.len()
    }

    /// Move one document to `status`, keeping its summary and metadata.
    ///
    /// Returns `false` when the document has no status record (a workspace
    /// written by an older version); the caller may create one first.
    pub fn set_doc_status(
        &mut self,
        id: &str,
        status: DocStatus,
        error_msg: Option<String>,
    ) -> bool {
        let Some(record) = self.doc_status.iter_mut().find(|record| record.id == id) else {
            return false;
        };
        record.status = status;
        record.updated_at = now_rfc3339();
        record.error_msg = error_msg;
        true
    }

    /// Count documents by status, including `processed` for legacy rows.
    ///
    /// A document record without a status row was written by an older version,
    /// so it counts as `processed`; this keeps `/documents/status_counts`
    /// truthful for a workspace that predates status tracking.
    pub fn status_counts(&self) -> std::collections::BTreeMap<String, usize> {
        let mut counts = std::collections::BTreeMap::new();
        for status in [
            DocStatus::Pending,
            DocStatus::Parsing,
            DocStatus::Processing,
            DocStatus::Analyzing,
            DocStatus::Processed,
            DocStatus::Failed,
        ] {
            counts.insert(status.as_str().to_string(), 0);
        }
        let known: std::collections::HashSet<&str> = self
            .doc_status
            .iter()
            .map(|record| record.id.as_str())
            .collect();
        for record in &self.doc_status {
            *counts
                .entry(record.status.as_str().to_string())
                .or_insert(0) += 1;
        }
        for document in &self.documents {
            if !known.contains(document.id.as_str()) {
                *counts.entry("processed".to_string()).or_insert(0) += 1;
            }
        }
        counts
    }

    /// Mark every interrupted transition as `failed`.
    ///
    /// `processing` and `analyzing` cannot survive a process restart: the job
    /// that owned them is gone. `pending` is left alone because a fresh enqueue
    /// writes it before the worker starts, and `/documents/recovery/force_reset`
    /// clears the rest on explicit request. Returns the number changed.
    pub fn recover_stuck_statuses(&mut self) -> usize {
        let mut changed = 0;
        for record in &mut self.doc_status {
            if matches!(
                record.status,
                DocStatus::Parsing | DocStatus::Processing | DocStatus::Analyzing
            ) {
                record.status = DocStatus::Failed;
                record.updated_at = now_rfc3339();
                record.error_msg = Some(
                    "interrupted by a server restart; retry with /documents/reprocess_failed"
                        .to_string(),
                );
                changed += 1;
            }
        }
        changed
    }

    /// Force every non-terminal document to `failed` (manual recovery).
    ///
    /// Returns the number changed. The caller persists and reports it; this is
    /// what `/documents/recovery/force_reset` does after a `confirm=true`.
    pub fn force_reset_statuses(&mut self) -> usize {
        let mut changed = 0;
        for record in &mut self.doc_status {
            if !record.status.is_terminal() {
                record.status = DocStatus::Failed;
                record.updated_at = now_rfc3339();
                record.error_msg = Some("reset by the operator".to_string());
                changed += 1;
            }
        }
        changed
    }

    /// Cached answer for `key`, when present.
    pub fn llm_cache_get(&self, key: &str) -> Option<&str> {
        self.llm_cache
            .iter()
            .find(|entry| entry.key == key)
            .map(|entry| entry.response.as_str())
    }

    /// Every cached answer, in insertion order.
    pub fn llm_cache_entries(&self) -> &[LlmCacheEntry] {
        &self.llm_cache
    }

    /// Insert or replace a cached answer and prune the oldest entries.
    pub fn llm_cache_put(&mut self, key: String, response: String) {
        let created_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_secs() as i64)
            .unwrap_or(0);
        if let Some(entry) = self.llm_cache.iter_mut().find(|entry| entry.key == key) {
            entry.response = response;
            entry.created_at = created_at;
        } else {
            self.llm_cache.push(LlmCacheEntry {
                key,
                response,
                created_at,
            });
        }
        self.prune_llm_cache();
    }

    /// Import foreign cache entries, preserving their timestamps, and persist.
    ///
    /// Used by migration: [`Workspace::llm_cache_put`] stamps "now", while a
    /// migrated answer must keep its source `created_at` so pruning sees its
    /// real age. An entry whose key already exists keeps the target's answer
    /// (migrated rows are preserved data, not a fresher result) unless
    /// `replace_existing` is set. The cache stays bounded by
    /// [`MAX_LLM_CACHE_ENTRIES`] and is written once through
    /// [`Workspace::persist_llm_cache`].
    ///
    /// Returns how many entries were written.
    ///
    /// # Errors
    ///
    /// I/O and database failures, and a read-only or ANN view.
    pub fn import_llm_cache(
        &mut self,
        entries: Vec<LlmCacheEntry>,
        replace_existing: bool,
    ) -> Result<usize> {
        let mut written = 0;
        for entry in entries {
            match self
                .llm_cache
                .iter_mut()
                .find(|existing| existing.key == entry.key)
            {
                Some(existing) => {
                    if replace_existing {
                        *existing = entry;
                        written += 1;
                    }
                }
                None => {
                    self.llm_cache.push(entry);
                    written += 1;
                }
            }
        }
        if written > 0 {
            self.prune_llm_cache();
            self.persist_llm_cache()?;
        }
        Ok(written)
    }

    /// Drop the oldest entries until the cache fits its bound.
    fn prune_llm_cache(&mut self) {
        while self.llm_cache.len() > MAX_LLM_CACHE_ENTRIES {
            let oldest = self
                .llm_cache
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.created_at)
                .map(|(index, _)| index);
            match oldest {
                Some(index) => {
                    self.llm_cache.remove(index);
                }
                None => break,
            }
        }
    }

    /// Persist only the LLM answer cache.
    ///
    /// Answers are large and change on their own schedule, so they are not part
    /// of [`Workspace::save`]; the write is explicit after a provider call.
    ///
    /// # Errors
    ///
    /// I/O and database failures, and a read-only or ANN view.
    pub fn persist_llm_cache(&self) -> Result<()> {
        if self.ann_limit.is_some() {
            return Err(Error::Message(
                "--vector-ann is a query-only mode; reopen the workspace without it to save".into(),
            ));
        }
        if self.read_only {
            return Err(Error::Message(
                "this is a date-filtered read-only view; open the workspace without a date to save"
                    .into(),
            ));
        }
        if let Some(store) = &self.postgres {
            return store.save_llm_cache(&self.llm_cache);
        }
        crate::store::persist::write_jsonl(
            &self.data_dir().join(crate::store::file::LLM_CACHE),
            &self.llm_cache,
        )
    }

    /// Persist only the status records, without rewriting the records.
    ///
    /// Status transitions happen several times per document, so they must not
    /// trigger a full `save` (which would rewrite every JSONL file). The file
    /// backend atomically rewrites `doc_status.jsonl`; PostgreSQL replaces the
    /// `rustrag_doc_status` rows in one small transaction.
    ///
    /// # Errors
    ///
    /// I/O and database failures, and a read-only or ANN view.
    pub fn persist_statuses(&self) -> Result<()> {
        if self.ann_limit.is_some() {
            return Err(Error::Message(
                "--vector-ann is a query-only mode; reopen the workspace without it to save".into(),
            ));
        }
        if self.read_only {
            return Err(Error::Message(
                "this is a date-filtered read-only view; open the workspace without a date to save"
                    .into(),
            ));
        }
        if let Some(store) = &self.postgres {
            return store.save_statuses(&self.doc_status);
        }
        crate::store::persist::write_jsonl(
            &self.data_dir().join(crate::store::file::DOC_STATUS),
            &self.doc_status,
        )
    }

    /// Stored entities.
    pub fn entities(&self) -> &[StoredEntity] {
        &self.entities
    }

    /// Stored relations.
    pub fn relations(&self) -> &[StoredRelation] {
        &self.relations
    }

    /// Stored vectors.
    pub fn vectors(&self) -> &[VectorRecord] {
        &self.vectors
    }

    /// Stored binary assets, in insertion order.
    pub fn assets(&self) -> &[AssetRecord] {
        &self.assets
    }

    /// One asset by content id.
    pub fn asset(&self, id: &str) -> Option<&AssetRecord> {
        self.assets.iter().find(|asset| asset.id == id)
    }

    /// Add extracted assets and associate them with `document_id`.
    ///
    /// Assets are content-addressed: an identical image already in the
    /// workspace is not stored twice, it only gains the new owner. A later
    /// non-empty description fills an empty one, so a VLM result can be reused
    /// across documents without rewriting the bytes. Returns how many assets
    /// were new.
    pub fn add_assets(&mut self, assets: Vec<AssetRecord>, document_id: &str) -> usize {
        let mut added = 0;
        for mut asset in assets {
            if !asset.document_ids.contains(&document_id.to_string()) && !document_id.is_empty() {
                asset.document_ids.push(document_id.to_string());
            }
            match self
                .assets
                .iter_mut()
                .find(|existing| existing.id == asset.id)
            {
                Some(existing) => {
                    for owner in &asset.document_ids {
                        if !existing.document_ids.contains(owner) {
                            existing.document_ids.push(owner.clone());
                        }
                    }
                    if existing.alt.is_empty() && !asset.alt.is_empty() {
                        existing.alt = asset.alt;
                    }
                    // A new model's description replaces the old binding; an
                    // empty incoming description never erases a stored one.
                    if !asset.description.is_empty()
                        && (existing.description.is_empty()
                            || (asset.description_binding.is_some()
                                && existing.description_binding != asset.description_binding))
                    {
                        existing.description = asset.description;
                        existing.description_binding = asset.description_binding;
                    }
                }
                None => {
                    self.assets.push(asset);
                    added += 1;
                }
            }
        }
        added
    }

    /// Attach a VLM description to an asset, replacing an older binding.
    ///
    /// Returns `true` when the record changed.
    pub fn set_asset_description(
        &mut self,
        id: &str,
        description: String,
        binding: Option<String>,
    ) -> bool {
        let Some(asset) = self.assets.iter_mut().find(|asset| asset.id == id) else {
            return false;
        };
        if asset.description == description && asset.description_binding == binding {
            return false;
        }
        asset.description = description;
        asset.description_binding = binding;
        true
    }

    /// Pipeline settings recorded by the last pipelined index run.
    pub fn pipeline_config(&self) -> Option<crate::pipeline::PipelineConfig> {
        self.pipeline.clone()
    }

    /// Record pipeline settings (written to `meta.json` by [`Workspace::save`]).
    pub fn set_pipeline_config(&mut self, config: crate::pipeline::PipelineConfig) {
        self.pipeline = Some(config);
    }

    /// Embedding dimension used by stored vectors, if any.
    ///
    /// A migrated workspace may have vectors but no pipeline metadata; the
    /// first vector then defines the dimension.
    pub fn embedding_dimensions(&self) -> Option<usize> {
        self.pipeline
            .as_ref()
            .map(|config| config.embed_dimensions)
            .filter(|dimension| *dimension > 0)
            .or_else(|| self.vectors.first().map(|vector| vector.vector.len()))
    }

    /// Add a document with its records.
    ///
    /// Identical chunk ids are merged into the existing chunk (the window is
    /// extended) instead of being indexed twice, so two identical editions do
    /// not inflate `df`.
    ///
    /// # Errors
    ///
    /// Propagates BM25 indexing failures.
    pub fn add_document(
        &mut self,
        document: DocumentRecord,
        chunks: Vec<StoredChunk>,
        entities: Vec<StoredEntity>,
        relations: Vec<StoredRelation>,
        vectors: Vec<VectorRecord>,
    ) -> Result<()> {
        let window = self.insert_document(document.clone(), chunks)?;

        for mut entity in entities {
            if entity.window.valid_from.is_none() && entity.window.valid_to.is_none() {
                entity.window = window;
            }
            if entity.document_id.is_none() {
                entity.document_id = Some(document.id.clone());
            }
            self.entities.push(entity);
        }
        for mut relation in relations {
            if relation.window.valid_from.is_none() && relation.window.valid_to.is_none() {
                relation.window = window;
            }
            if relation.document_id.is_none() {
                relation.document_id = Some(document.id.clone());
            }
            self.relations.push(relation);
        }
        VectorLedger::of(&mut self.vector_ledger).put(&mut self.vectors, vectors);
        self.record_processed_status(&document.id, &document.source);
        if let Some(work) = &document.work {
            self.close_works(Some(work))?;
        }
        Ok(())
    }

    /// Create or refresh the `processed` status of a just-indexed document.
    ///
    /// CLI indexing does not go through the queue, so it must still leave a
    /// status row for the WebUI. The worker calls this through `add_document`
    /// and then stamps the final `chunks_count`.
    fn record_processed_status(&mut self, document_id: &str, source: &str) {
        let chunks = self.document_chunks(document_id);
        let content_length: usize = chunks
            .iter()
            .map(|chunk| chunk.content.chars().count())
            .sum();
        let summary: String = chunks
            .first()
            .map(|chunk| chunk.content.chars().take(160).collect())
            .unwrap_or_else(|| source.to_string());
        let existing = self
            .doc_status
            .iter()
            .find(|record| record.id == document_id)
            .cloned()
            .unwrap_or_default();
        self.upsert_doc_status(DocStatusRecord {
            id: document_id.to_string(),
            track_id: existing.track_id,
            status: DocStatus::Processed,
            content_summary: summary,
            content_length,
            chunks_count: chunks.len(),
            created_at: existing.created_at,
            updated_at: String::new(),
            file_path: source.to_string(),
            metadata: existing.metadata,
            error_msg: None,
        });
    }

    /// Add several documents in one pass.
    ///
    /// Same merging rules as [`Workspace::add_document`], but editions are
    /// closed once at the end instead of after every document. Bulk importers
    /// (migration, corpora) use it to avoid O(n²) window scans.
    ///
    /// # Errors
    ///
    /// Propagates BM25 indexing failures.
    pub fn add_documents(
        &mut self,
        documents: Vec<(DocumentRecord, Vec<StoredChunk>)>,
    ) -> Result<()> {
        for (document, chunks) in documents {
            let id = document.id.clone();
            let source = document.source.clone();
            self.insert_document(document, chunks)?;
            self.record_processed_status(&id, &source);
        }
        self.close_editions()
    }

    /// Insert a document and its chunks without touching edition windows.
    ///
    /// Returns the resolved window so the caller can apply it to records that
    /// do not carry their own dates.
    fn insert_document(
        &mut self,
        document: DocumentRecord,
        chunks: Vec<StoredChunk>,
    ) -> Result<Window> {
        let mut document = document;
        if document.declared_to.is_none() {
            document.declared_to = document.window.valid_to;
        }
        let mut window = document.window;
        if let Some(existing) = self
            .documents
            .iter_mut()
            .find(|existing| existing.id == document.id)
        {
            existing.window.merge(&window);
            if existing.work.is_none() {
                existing.work = document.work.clone();
            }
            if existing.code.is_none() {
                existing.code = document.code.clone();
            }
            if existing.declared_to.is_none() {
                existing.declared_to = document.declared_to;
            }
            window = existing.window;
        } else {
            self.documents.push(document);
        }

        for mut chunk in chunks {
            if chunk.window.valid_from.is_none() && chunk.window.valid_to.is_none() {
                chunk.window = window;
            }
            if chunk.document_ids.is_empty() {
                chunk.document_ids.push(chunk.document_id.clone());
            }
            if let Some(&position) = self.chunk_positions.get(&chunk.id) {
                let existing = &mut self.chunks[position];
                if existing.document_ids.is_empty() {
                    existing.document_ids.push(existing.document_id.clone());
                }
                if !existing.document_ids.contains(&chunk.document_id) {
                    existing.document_ids.push(chunk.document_id.clone());
                    self.document_chunks
                        .entry(chunk.document_id.clone())
                        .or_default()
                        .push(position);
                }
                existing.shared = existing.document_ids.len() > 1;
                existing.window.merge(&chunk.window);
                let meta = chunk_meta(existing);
                self.bm25.extend_window(&chunk.id, &meta)?;
                continue;
            }
            let meta = chunk_meta(&chunk);
            self.bm25
                .add_document(&chunk.id, &chunk_analysis(&chunk), &meta)?;
            let position = self.chunks.len();
            self.chunk_positions.insert(chunk.id.clone(), position);
            for owner in chunk.document_ids.iter().chain([&chunk.document_id]) {
                let positions = self.document_chunks.entry(owner.clone()).or_default();
                if positions.last() != Some(&position) {
                    positions.push(position);
                }
            }
            self.chunks.push(chunk);
        }
        Ok(window)
    }

    /// Close the window of an earlier edition when a later one arrives.
    ///
    /// `resolve_windows` does this for a batch of files; incremental indexing
    /// (API/pipeline) needs the same rule after each document. Shared chunks
    /// keep their union window: the text is identical, so closing it would make
    /// the current copy disappear with the superseded one.
    ///
    /// Editions may arrive in any order. An edition is closed at the nearest
    /// later start of its work, and an end set by an earlier call is moved
    /// back when an edition in between arrives (2010, 2020, then 2015 leaves
    /// 2010 open until 2015, not 2020). A declared end (`declared_to`) is kept
    /// as is. Editions with equal starts are not ordered among themselves, but
    /// all of them close at the next later start.
    ///
    /// # Errors
    ///
    /// Propagates BM25 window updates.
    pub fn close_editions(&mut self) -> Result<()> {
        self.close_works(None)
    }

    /// `close_editions` for one work, or for every work when `only` is `None`.
    ///
    /// Adding one document can only change the windows of its own work, so the
    /// per-document path leaves the other editions alone.
    fn close_works(&mut self, only: Option<&str>) -> Result<()> {
        let mut works: HashMap<String, Vec<usize>> = HashMap::new();
        for (index, document) in self.documents.iter().enumerate() {
            if let Some(work) = &document.work {
                if only.is_some_and(|only| only != work) {
                    continue;
                }
                works.entry(work.clone()).or_default().push(index);
            }
        }
        let mut changed: Vec<(String, Option<Date>)> = Vec::new();
        for indices in works.values_mut() {
            indices.sort_by_key(|&index| (self.documents[index].window.valid_from, index));
            // Walk from the latest start back, so `next` is always the nearest
            // start strictly after the current group.
            let mut next: Option<Date> = None;
            let mut end = indices.len();
            while end > 0 {
                let start = self.documents[indices[end - 1]].window.valid_from;
                let mut begin = end - 1;
                while begin > 0 && self.documents[indices[begin - 1]].window.valid_from == start {
                    begin -= 1;
                }
                if let Some(next) = next {
                    for &index in &indices[begin..end] {
                        let document = &mut self.documents[index];
                        // A window that is still open, or one closed by this
                        // rule (no declared end), follows the nearest start.
                        let derived =
                            document.declared_to.is_none() || document.window.valid_to.is_none();
                        if derived && document.window.valid_to.is_none_or(|to| next < to) {
                            document.window.valid_to = Some(next);
                            changed.push((document.id.clone(), Some(next)));
                        }
                    }
                }
                if start.is_some() {
                    next = start;
                }
                end = begin;
            }
        }
        if changed.is_empty() {
            return Ok(());
        }
        for (document_id, valid_to) in &changed {
            let Some(positions) = self.document_chunks.get(document_id) else {
                continue;
            };
            for &position in positions {
                let chunk = &mut self.chunks[position];
                if chunk.document_id != *document_id || chunk.shared {
                    continue;
                }
                chunk.window.valid_to = *valid_to;
                self.bm25
                    .set_window(&chunk.id, chunk.window.valid_from, chunk.window.valid_to)?;
            }
        }
        let closed: HashMap<&str, Option<Date>> = changed
            .iter()
            .map(|(id, valid_to)| (id.as_str(), *valid_to))
            .collect();
        for entity in &mut self.entities {
            if let Some(valid_to) = entity.document_id.as_deref().and_then(|id| closed.get(id)) {
                entity.window.valid_to = *valid_to;
            }
        }
        for relation in &mut self.relations {
            if let Some(valid_to) = relation
                .document_id
                .as_deref()
                .and_then(|id| closed.get(id))
            {
                relation.window.valid_to = *valid_to;
            }
        }
        Ok(())
    }

    /// BM25 search over chunks visible on `as_of`.
    pub fn search_bm25(&self, query: &Analysis, top_k: usize, as_of: Date) -> Vec<StoredHit> {
        let mut terms = query.body.clone();
        terms.extend(query.keywords.iter().cloned());
        self.vector_search_terms(&terms, top_k, as_of)
    }

    /// BM25 search by already-combined terms.
    pub fn search_terms(&self, terms: &[String], top_k: usize, as_of: Date) -> Vec<StoredHit> {
        self.vector_search_terms(terms, top_k, as_of)
    }

    /// BM25 search over every edition.
    pub fn search_terms_all_dates(&self, terms: &[String], top_k: usize) -> Vec<StoredHit> {
        let hits = self.bm25.search(terms, top_k);
        self.resolve_hits(hits)
    }

    /// True when embeddings live in Qdrant instead of the record store.
    pub fn is_qdrant(&self) -> bool {
        self.qdrant.is_some()
    }

    /// Candidate limit when this workspace was opened for an ANN query.
    ///
    /// `None` is the exact path. `Some(limit)` means the vector list was not
    /// loaded: build the retrieval snapshot with [`Workspace::ann_snapshot`]
    /// instead of [`Workspace::snapshot`], and do not save this workspace.
    pub fn ann_limit(&self) -> Option<usize> {
        self.ann_limit
    }

    /// Qdrant collection location, when vectors are external.
    pub fn vector_store_location(&self) -> Option<&str> {
        self.qdrant.as_ref().map(QdrantStore::location)
    }

    /// True when the graph lives in an external store instead of the record store.
    pub fn is_external_graph(&self) -> bool {
        self.graph.is_some()
    }

    /// True when an external graph store keeps the graph.
    ///
    /// Kept for callers written before PostgreSQL became an option; it means
    /// "the graph is not in the record store", not "the engine is Neo4j".
    pub fn is_neo4j(&self) -> bool {
        self.graph.is_some()
    }

    /// External graph store location, when the graph is external.
    pub fn graph_store_location(&self) -> Option<&str> {
        self.graph.as_ref().map(GraphStore::location)
    }

    /// The external graph store of a query-only (`--vector-ann`) workspace.
    ///
    /// Such a workspace does not load the graph into memory and reads it by
    /// key; every other workspace answers from its in-memory rows (which, for
    /// an external store, were loaded when it was opened).
    pub(super) fn graph_on_demand(&self) -> Option<&GraphStore> {
        self.ann_limit.and(self.graph.as_ref())
    }

    /// Graph rows for a bounded UI view.
    ///
    /// A workspace with an in-memory graph returns its rows in force on
    /// `as_of` (merged by name and pair). A query-only workspace with an external graph expands a bounded
    /// neighbourhood: the best-connected node in force on `as_of` for an
    /// overview, or `label` itself, for `max_depth` hops up to `max_nodes`.
    /// Every hop reads only the edges of the nodes it reached last, in force on
    /// `as_of` and bounded per node, so the cost follows the bounds and not
    /// the corpus.
    ///
    /// # Errors
    ///
    /// Graph store failures.
    pub fn graph_slice(
        &self,
        label: Option<&str>,
        max_depth: usize,
        max_nodes: usize,
        as_of: Date,
    ) -> Result<GraphSlice> {
        let Some(graph) = self.graph_on_demand() else {
            // Rows of other editions are dropped before the merge, which
            // would otherwise widen the window (and the description) of a
            // name with the rows of an edition no longer in force.
            return Ok(GraphSlice {
                entities: merge_entities(
                    self.entities
                        .iter()
                        .filter(|entity| entity.window.is_valid_on(as_of))
                        .cloned()
                        .collect(),
                ),
                relations: merge_relations(
                    self.relations
                        .iter()
                        .filter(|relation| relation.window.is_valid_on(as_of))
                        .cloned()
                        .collect(),
                ),
                truncated: false,
            });
        };
        let max_nodes = max_nodes.clamp(1, 5000);
        let root = match label {
            // The overview starts at the best-connected node: the top nodes
            // by degree rarely connect to each other, so a flat "top N"
            // slice would show nodes without edges.
            None | Some("") | Some("*") => match graph.top_names(1, as_of)?.into_iter().next() {
                Some(name) => name,
                None => return Ok(GraphSlice::default()),
            },
            Some(name) => name.to_string(),
        };

        let mut entities = graph.load_names(std::slice::from_ref(&root), Some(as_of))?;
        if entities.is_empty() {
            return Ok(GraphSlice::default());
        }
        let mut relations: Vec<StoredRelation> = Vec::new();
        let mut seen: std::collections::HashSet<String> = std::iter::once(root.clone()).collect();
        let mut frontier = vec![root];
        let mut truncated = false;
        for _ in 0..max_depth.clamp(1, 10) {
            let incident = graph.load_incident(&frontier, Some(as_of))?;
            let mut next = Vec::new();
            for relation in &incident {
                for neighbour in [&relation.src, &relation.tgt] {
                    if seen.contains(neighbour) {
                        continue;
                    }
                    if seen.len() >= max_nodes {
                        truncated = true;
                        continue;
                    }
                    seen.insert(neighbour.clone());
                    next.push(neighbour.clone());
                }
            }
            relations.extend(incident);
            if next.is_empty() {
                break;
            }
            entities.extend(graph.load_names(&next, Some(as_of))?);
            frontier = next;
        }
        Ok(GraphSlice {
            entities: merge_entities(entities),
            relations: merge_relations(relations),
            truncated,
        })
    }

    /// True for a date-filtered, read-only view.
    ///
    /// Such a view is opened by [`Workspace::open_postgres_visible`] for a
    /// query: it holds only the records in force on one date, and
    /// [`Workspace::save`] refuses to write it back.
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    /// Persist every record.
    ///
    /// A file workspace writes the records into a fresh generation directory and
    /// then atomically replaces `meta.json`, which names it; a PostgreSQL
    /// workspace reconciles its rows in one transaction. The latter may be called
    /// from an async handler because the database work happens on the store's own
    /// thread.
    ///
    /// # Errors
    ///
    /// I/O, serialization and database failures. A workspace opened for an
    /// approximate query (see [`Workspace::ann_limit`]) has no vector list and
    /// also refuses to save, because the record store would treat it as empty.
    pub fn save(&self) -> Result<()> {
        if self.ann_limit.is_some() {
            return Err(Error::Message(
                "--vector-ann is a query-only mode; reopen the workspace without it to save".into(),
            ));
        }
        if self.read_only {
            return Err(Error::Message(
                "this is a date-filtered read-only view; open the workspace without a date to save"
                    .into(),
            ));
        }
        // The graph and the vectors go first: if the record store then fails,
        // the old metadata still describes the old state, and the extra rows
        // only point at chunks that a reindex of the document writes again.
        // The other order loses data: records committed before a crash would
        // name entities the graph never received, and the next save writes the
        // graph back from that incomplete state.
        if self.qdrant.is_some()
            && self.vectors.is_empty()
            && !(self.chunks.is_empty() && self.entities.is_empty())
        {
            // Saving no vectors deletes every point of the collection. With
            // records in memory that is a failed load, not an empty workspace.
            return Err(Error::Message(
                "refusing to delete every Qdrant point: the workspace has records but no vectors"
                    .into(),
            ));
        }
        // Both stores are claimed before either is written: a workspace that
        // would overwrite another one's data must not leave half of it done.
        self.claim_stores()?;
        if let Some(graph) = &self.graph {
            graph.save(&self.entities, &self.relations)?;
        }
        if let Some(qdrant) = &self.qdrant {
            let windows = self.vector_windows(&self.vectors);
            let mut ledger = self
                .vector_ledger
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            qdrant.save(
                &self.vectors,
                &windows,
                self.embedding_dimensions(),
                &mut ledger,
            )?;
        }
        self.stamp_created_collection()?;
        if let Some(store) = &self.postgres {
            return store.save(Box::new(Snapshot::of(self)?));
        }
        self.save_files()
    }

    /// Check that the external stores belong to this workspace, and record the
    /// workspace id in the ones that have no owner yet (see `store::owner`).
    ///
    /// Done once per store and process; the id is first written to
    /// `meta.json`, so a crash after the stamp cannot lose it.
    fn claim_stores(&self) -> Result<()> {
        let Some(owner) = &self.owner else {
            return Ok(());
        };
        let graph_open = self.graph.is_some() && !owner.graph_claimed();
        let vectors_open = self.qdrant.is_some() && !owner.vectors_claimed();
        if !graph_open && !vectors_open {
            return Ok(());
        }
        super::file::persist_workspace_id(&self.root, owner)?;
        let id = owner.id();
        if let Some(graph) = &self.graph {
            if !owner.graph_claimed() {
                graph.claim(&id, owner.fresh_graph)?;
                owner.mark_graph_claimed();
            }
        }
        if let Some(qdrant) = &self.qdrant {
            if !owner.vectors_claimed() {
                // A collection that does not exist yet is stamped after the
                // save that creates it.
                if qdrant.claim(&id, owner.fresh_vectors)? {
                    owner.mark_vectors_claimed();
                }
            }
        }
        Ok(())
    }

    /// Record the workspace id in a collection that this save created.
    fn stamp_created_collection(&self) -> Result<()> {
        let (Some(owner), Some(qdrant)) = (&self.owner, &self.qdrant) else {
            return Ok(());
        };
        if owner.vectors_claimed() {
            return Ok(());
        }
        // The collection exists now unless the workspace has no vectors.
        if qdrant.claim(&owner.id(), false)? {
            owner.mark_vectors_claimed();
        }
        Ok(())
    }

    fn vector_search_terms(&self, terms: &[String], top_k: usize, as_of: Date) -> Vec<StoredHit> {
        let hits = self.bm25.search_as_of(terms, top_k, as_of);
        self.resolve_hits(hits)
    }

    fn resolve_hits(&self, hits: Vec<crate::bm25::Hit>) -> Vec<StoredHit> {
        hits.into_iter()
            .filter_map(|hit| {
                self.chunk_positions
                    .get(&hit.doc_id)
                    .map(|&position| StoredHit {
                        chunk: self.chunks[position].clone(),
                        score: hit.score,
                    })
            })
            .collect()
    }
}

pub(super) fn chunk_meta(chunk: &StoredChunk) -> DocumentMeta {
    DocumentMeta {
        work: None,
        code: None,
        valid_from: chunk.window.valid_from,
        valid_to: chunk.window.valid_to,
        edition: None,
        content_hash: None,
    }
}

pub(super) fn chunk_analysis(chunk: &StoredChunk) -> Analysis {
    Analysis {
        body: chunk.terms.clone(),
        keywords: chunk.keywords.clone(),
    }
}

/// Current UTC time as an RFC 3339 second-precision string.
///
/// The crate has no date-time dependency and the status timestamps only need
/// ordering and display, so the civil-date conversion is done locally.
pub(crate) fn now_rfc3339() -> String {
    let seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(0);
    format_unix_rfc3339(seconds)
}

/// Format seconds since the Unix epoch as `YYYY-MM-DDTHH:MM:SSZ`.
fn format_unix_rfc3339(seconds: i64) -> String {
    let days = seconds.div_euclid(86_400);
    let remainder = seconds.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = remainder / 3_600;
    let minute = (remainder % 3_600) / 60;
    let second = remainder % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Convert a day count since 1970-01-01 to a proleptic Gregorian date.
///
/// Howard Hinnant's `civil_from_days`, valid for the whole `i64` range; the
/// callers only pass realistic timestamps.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let shifted = days + 719_468;
    let era = if shifted >= 0 {
        shifted
    } else {
        shifted - 146_096
    } / 146_097;
    let day_of_era = shifted - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let mut year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
    let month = month_prime + if month_prime < 10 { 3 } else { -9 };
    if month <= 2 {
        year += 1;
    }
    (year, month as u32, day as u32)
}

/// Convert a stored window to the retrieval metadata shape.
pub fn window_meta(window: Window) -> DocumentMeta {
    DocumentMeta {
        work: None,
        code: None,
        valid_from: window.valid_from,
        valid_to: window.valid_to,
        edition: None,
        content_hash: None,
    }
}

/// Graph rows of a bounded UI view; see [`Workspace::graph_slice`].
#[derive(Debug, Default)]
pub struct GraphSlice {
    /// Entities, one row per name.
    pub entities: Vec<StoredEntity>,
    /// Relations, one row per endpoint pair.
    pub relations: Vec<StoredRelation>,
    /// True when the expansion stopped at the node limit.
    pub truncated: bool,
}

/// Collapse entity occurrences that share a name into one row.
fn merge_entities(rows: Vec<StoredEntity>) -> Vec<StoredEntity> {
    let mut merged: Vec<StoredEntity> = Vec::new();
    let mut sources: Vec<std::collections::HashSet<String>> = Vec::new();
    let mut positions: HashMap<String, usize> = HashMap::new();
    for mut row in rows {
        match positions.get(&row.name) {
            Some(&index) => {
                let existing = &mut merged[index];
                let known = &mut sources[index];
                if existing.description.is_empty() {
                    existing.description = std::mem::take(&mut row.description);
                }
                if existing.entity_type.is_empty() {
                    existing.entity_type = std::mem::take(&mut row.entity_type);
                }
                if existing.file_path.is_empty() {
                    existing.file_path = std::mem::take(&mut row.file_path);
                }
                for id in row.source_ids {
                    if known.insert(id.clone()) {
                        existing.source_ids.push(id);
                    }
                }
                existing.window.merge(&row.window);
            }
            None => {
                positions.insert(row.name.clone(), merged.len());
                sources.push(row.source_ids.iter().cloned().collect());
                merged.push(row);
            }
        }
    }
    merged
}

/// Collapse relation rows that share an endpoint pair into one row.
fn merge_relations(rows: Vec<StoredRelation>) -> Vec<StoredRelation> {
    let mut merged: Vec<StoredRelation> = Vec::new();
    let mut sources: Vec<std::collections::HashSet<String>> = Vec::new();
    let mut positions: HashMap<(String, String), usize> = HashMap::new();
    for mut row in rows {
        let key = crate::retrieval::graph::pair_key(&row.src, &row.tgt);
        match positions.get(&key) {
            Some(&index) => {
                let existing = &mut merged[index];
                let known = &mut sources[index];
                if existing.description.is_empty() {
                    existing.description = std::mem::take(&mut row.description);
                }
                if existing.keywords.is_empty() {
                    existing.keywords = std::mem::take(&mut row.keywords);
                }
                if existing.weight < row.weight {
                    existing.weight = row.weight;
                }
                for id in row.source_ids {
                    if known.insert(id.clone()) {
                        existing.source_ids.push(id);
                    }
                }
                existing.window.merge(&row.window);
            }
            None => {
                positions.insert(key, merged.len());
                sources.push(row.source_ids.iter().cloned().collect());
                merged.push(row);
            }
        }
    }
    merged
}

/// Positions of the chunks of each document, by every owner.
pub(super) fn index_documents(chunks: &[StoredChunk]) -> HashMap<String, Vec<usize>> {
    let mut by_document: HashMap<String, Vec<usize>> = HashMap::new();
    for (position, chunk) in chunks.iter().enumerate() {
        for owner in chunk.document_ids.iter().chain([&chunk.document_id]) {
            let positions = by_document.entry(owner.clone()).or_default();
            if positions.last() != Some(&position) {
                positions.push(position);
            }
        }
    }
    by_document
}

#[cfg(test)]
mod tests {
    use super::*;

    fn status(id: &str, state: DocStatus) -> DocStatusRecord {
        DocStatusRecord {
            id: id.into(),
            status: state,
            ..DocStatusRecord::default()
        }
    }

    fn workspace_with(documents: Vec<DocumentRecord>, statuses: Vec<DocStatusRecord>) -> Workspace {
        Workspace::assemble(
            PathBuf::from("unused"),
            documents,
            statuses,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            None,
        )
        .unwrap()
    }

    #[test]
    fn graph_slice_merges_only_rows_in_force() {
        let mut workspace = workspace_with(Vec::new(), Vec::new());
        let date = |text: &str| Some(Date::parse(text).unwrap());
        let row = |description: &str, from: &str, to: Option<&str>| StoredEntity {
            name: "steel".into(),
            description: description.into(),
            source_ids: vec![description.into()],
            window: Window {
                valid_from: date(from),
                valid_to: to.and_then(date),
            },
            ..StoredEntity::default()
        };
        workspace.entities = vec![
            row("old", "2000-01-01", Some("2010-01-01")),
            row("new", "2010-01-01", None),
        ];
        let slice = workspace
            .graph_slice(None, 1, 10, Date::parse("2024-01-01").unwrap())
            .unwrap();
        assert_eq!(slice.entities.len(), 1);
        assert_eq!(slice.entities[0].description, "new");
        assert_eq!(slice.entities[0].source_ids, ["new"]);
        assert_eq!(slice.entities[0].window.valid_from, date("2010-01-01"));
    }

    #[test]
    fn unix_time_formats_known_epochs() {
        assert_eq!(format_unix_rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_unix_rfc3339(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(format_unix_rfc3339(951_782_400), "2000-02-29T00:00:00Z");
    }

    #[test]
    fn llm_cache_replaces_and_prunes() {
        let mut workspace = workspace_with(Vec::new(), Vec::new());
        workspace.llm_cache_put("k1".into(), "one".into());
        assert_eq!(workspace.llm_cache_get("k1"), Some("one"));
        workspace.llm_cache_put("k1".into(), "two".into());
        assert_eq!(workspace.llm_cache_get("k1"), Some("two"));
        assert_eq!(workspace.llm_cache.len(), 1);
        for index in 0..(MAX_LLM_CACHE_ENTRIES + 5) {
            workspace.llm_cache_put(format!("k{index}"), "value".into());
        }
        assert_eq!(workspace.llm_cache.len(), MAX_LLM_CACHE_ENTRIES);
        assert_eq!(workspace.llm_cache_get("k1"), None);
    }

    #[test]
    fn doc_status_timestamps_are_filled_and_creation_time_is_preserved() {
        let mut workspace = workspace_with(Vec::new(), Vec::new());
        workspace.upsert_doc_status(status("doc", DocStatus::Pending));
        let created = workspace.doc_status("doc").unwrap().created_at.clone();
        assert_eq!(created.len(), 20, "{created}");
        assert!(created.ends_with('Z'), "{created}");
        assert_eq!(workspace.doc_status("doc").unwrap().updated_at, created);

        workspace.upsert_doc_status(status("doc", DocStatus::Processing));
        let record = workspace.doc_status("doc").unwrap();
        assert_eq!(record.created_at, created, "creation time is preserved");
        assert!(record.updated_at >= created);

        assert!(workspace.set_doc_status("doc", DocStatus::Failed, Some("ошибка".into())));
        assert!(workspace.doc_status("doc").unwrap().updated_at >= created);
    }

    #[test]
    fn status_counts_cover_legacy_documents_and_transitions() {
        let mut workspace = workspace_with(
            vec![DocumentRecord {
                id: "doc-legacy".into(),
                source: "old.txt".into(),
                ..DocumentRecord::default()
            }],
            vec![status("doc-queued", DocStatus::Pending)],
        );
        let counts = workspace.status_counts();
        assert_eq!(counts["processed"], 1);
        assert_eq!(counts["pending"], 1);
        assert_eq!(counts["failed"], 0);

        workspace.upsert_doc_status(status("doc-queued", DocStatus::Processing));
        assert_eq!(workspace.status_counts()["processing"], 1);
        assert_eq!(workspace.recover_stuck_statuses(), 1);
        let record = workspace.doc_status("doc-queued").unwrap();
        assert_eq!(record.status, DocStatus::Failed);
        assert!(record.error_msg.as_deref().unwrap().contains("restart"));

        workspace.upsert_doc_status(status("doc-queued", DocStatus::Pending));
        assert_eq!(workspace.force_reset_statuses(), 1);
        assert_eq!(
            workspace.doc_status("doc-queued").unwrap().status,
            DocStatus::Failed
        );
    }
}
