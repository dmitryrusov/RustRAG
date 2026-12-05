//! PostgreSQL-backed workspace records.
//!
//! The workspace keeps its in-memory representation; this module stores the
//! same documents, chunks, graph records and vectors in PostgreSQL instead of
//! the `*.jsonl` files. Rows are replaced as one transaction on
//! [`Workspace::save`](crate::store::Workspace::save), so a reader never sees a
//! half-written workspace.
//!
//! [`Workspace::open_postgres_visible_with_stores`](crate::store::Workspace::open_postgres_visible_with_stores)
//! reads only the rows whose stored window contains one date; the resulting view
//! is read-only because saving it would drop every other edition.
//!
//! The schema lives in the connection's `search_path`; select a schema with
//! `?options=-csearch_path%3Dname`, exactly like the source importer. Tables are
//! created on first use:
//!
//! | Table | Content |
//! |---|---|
//! | `rustrag_workspace` | format, version and pipeline settings |
//! | `rustrag_documents` | document records, ordered |
//! | `rustrag_doc_status` | processing status of every ingested document |
//! | `rustrag_chunks` | chunks with BM25 terms and windows, ordered |
//! | `rustrag_entities` | entity records, insertion order |
//! | `rustrag_relations` | relation records, insertion order |
//! | `rustrag_vectors` | `kind`, id and little-endian `f32` bytes |
//!
//! Vectors are stored as `BYTEA` rather than JSON: an embedding is 4 bytes per
//! dimension, and the binary form round-trips without decimal formatting.
//!
//! The worker owns a current-thread Tokio runtime on a dedicated thread. The
//! caller may be synchronous (CLI) or inside an async runtime (an axum handler
//! saving a workspace), and neither case can build a nested runtime. All
//! operations are therefore commands on a channel.

use std::sync::mpsc::{self, Sender};
use std::sync::Mutex;
use std::thread::JoinHandle;

use crate::bm25::{Bm25Index, Bm25Params};
use crate::edition::Date;
use crate::error::{Error, Result};
use crate::pipeline::PipelineConfig;
use crate::store::graph::GraphStore;
use crate::store::neo4j::GraphStoreConfig;
use crate::store::qdrant::{QdrantStore, VectorStoreConfig};
use crate::store::records::{
    AssetRecord, DocStatusRecord, DocumentRecord, LlmCacheEntry, StoredChunk, StoredEntity,
    StoredRelation, VectorKind, VectorRecord,
};
use crate::store::vector_ledger::VectorLedger;
use crate::store::workspace::{
    chunk_analysis, chunk_meta, workspace_info, Workspace, WorkspaceInfo,
};
use crate::store::StoreConfigs;

mod sql;

/// Records read from PostgreSQL, ready to become a [`Workspace`].
pub(super) struct Loaded {
    pub(super) pipeline: Option<PipelineConfig>,
    pub(super) vector_store: Option<String>,
    pub(super) vector_collection: Option<String>,
    pub(super) graph_store: Option<String>,
    pub(super) graph_workspace: Option<String>,
    pub(super) documents: Vec<DocumentRecord>,
    pub(super) doc_status: Vec<DocStatusRecord>,
    pub(super) llm_cache: Vec<LlmCacheEntry>,
    pub(super) chunks: Vec<StoredChunk>,
    pub(super) entities: Vec<StoredEntity>,
    pub(super) relations: Vec<StoredRelation>,
    pub(super) vectors: Vec<VectorRecord>,
    pub(super) assets: Vec<AssetRecord>,
}

/// Metadata of one workspace, read without any records.
pub(super) struct Metadata {
    pub(super) pipeline: Option<PipelineConfig>,
    pub(super) vector_store: Option<String>,
    pub(super) vector_collection: Option<String>,
    pub(super) graph_store: Option<String>,
    pub(super) graph_workspace: Option<String>,
    /// Time of the last `save`; it changes whenever another process writes.
    pub(super) stamp: String,
    /// Counters written by `save`; `None` for a workspace saved before they
    /// existed, which falls back to opening the records.
    pub(super) info: Option<WorkspaceInfo>,
}

/// A point-in-time copy of every record, sent to the writer thread.
pub(super) struct Snapshot {
    vector_store: Option<String>,
    vector_collection: Option<String>,
    graph_store: Option<String>,
    graph_workspace: Option<String>,
    documents: Vec<DocumentRecord>,
    doc_status: Vec<DocStatusRecord>,
    chunks: Vec<StoredChunk>,
    entities: Vec<StoredEntity>,
    relations: Vec<StoredRelation>,
    vectors: Vec<VectorRecord>,
    assets: Vec<AssetRecord>,
    /// Large-asset bytes this save has to write (`data` was still inline).
    blobs: Vec<(String, Vec<u8>)>,
    pipeline: Option<PipelineConfig>,
}

impl Snapshot {
    pub(super) fn of(workspace: &Workspace) -> Result<Self> {
        let persisted = workspace.persisted_assets()?;
        Ok(Self {
            vector_store: workspace.qdrant.as_ref().map(|_| "qdrant".to_string()),
            vector_collection: workspace
                .qdrant
                .as_ref()
                .map(|store| store.collection().to_string()),
            graph_store: workspace
                .graph
                .as_ref()
                .map(|store| store.kind().to_string()),
            graph_workspace: workspace
                .graph
                .as_ref()
                .map(|store| store.workspace_key().to_string()),
            documents: workspace.documents.clone(),
            doc_status: workspace.doc_status.clone(),
            chunks: workspace.chunks.clone(),
            entities: workspace.entities.clone(),
            relations: workspace.relations.clone(),
            vectors: workspace.vectors.clone(),
            assets: persisted.records,
            blobs: persisted.blobs,
            pipeline: workspace.pipeline.clone(),
        })
    }

    pub(super) fn info(&self) -> WorkspaceInfo {
        workspace_info(
            &self.documents,
            &self.chunks,
            &self.entities,
            &self.relations,
            &self.vectors,
        )
    }
}

enum Command {
    Init(Sender<Result<()>>),
    Load(Sender<Result<Option<Loaded>>>),
    LoadVisible(Date, Sender<Result<Option<Loaded>>>),
    Metadata(Sender<Result<Option<Metadata>>>),
    Save(Box<Snapshot>, Sender<Result<()>>),
    SaveStatuses(Vec<DocStatusRecord>, Sender<Result<()>>),
    SaveLlmCache(Vec<LlmCacheEntry>, Sender<Result<()>>),
    Names(Sender<Result<Vec<String>>>),
    Delete(Sender<Result<bool>>),
    AssetBytes(String, Sender<Result<Option<Vec<u8>>>>),
    Shutdown,
}

/// A workspace's connection to PostgreSQL.
///
/// Cheap to hold: the pool and runtime live on the writer thread. The type is
/// not `Clone`; one store belongs to one [`Workspace`].
pub(super) struct PgStore {
    location: String,
    tx: Mutex<Sender<Command>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl PgStore {
    /// Start the writer thread for `workspace`.
    pub(super) fn connect(url: &str, workspace: &str) -> Result<Self> {
        if !url.starts_with("postgres://") && !url.starts_with("postgresql://") {
            return Err(Error::Message(
                "store URL must start with postgres:// or postgresql://".into(),
            ));
        }
        if workspace.is_empty() {
            return Err(Error::Message("workspace name must not be empty".into()));
        }
        let (tx, rx) = mpsc::channel();
        let owned_url = url.to_string();
        let owned_workspace = workspace.to_string();
        let thread = std::thread::Builder::new()
            .name("rustrag-pg-store".into())
            .spawn(move || sql::worker(owned_url, owned_workspace, rx))
            .map_err(|error| Error::Message(format!("cannot start store thread: {error}")))?;
        Ok(Self {
            location: format!("{}#{workspace}", redact_url(url)),
            tx: Mutex::new(tx),
            thread: Mutex::new(Some(thread)),
        })
    }

    /// Human-readable, password-free location.
    pub(super) fn location(&self) -> &str {
        &self.location
    }

    fn send(&self, command: Command) -> Result<()> {
        let guard = self
            .tx
            .lock()
            .map_err(|_| Error::Message("PostgreSQL store lock poisoned".into()))?;
        guard
            .send(command)
            .map_err(|_| Error::Message("PostgreSQL store thread stopped".into()))
    }

    fn ask<T>(&self, command: impl FnOnce(Sender<Result<T>>) -> Command) -> Result<T> {
        let (reply, response) = mpsc::channel();
        self.send(command(reply))?;
        response
            .recv()
            .map_err(|_| Error::Message("PostgreSQL store thread stopped".into()))?
    }

    /// Write the workspace metadata row, creating the schema when needed.
    pub(super) fn init(&self) -> Result<()> {
        self.ask(Command::Init)
    }

    /// Read every record; `None` when the workspace does not exist.
    pub(super) fn load(&self) -> Result<Option<Loaded>> {
        self.ask(Command::Load)
    }

    /// Read only the records in force on `as_of`.
    pub(super) fn load_visible(&self, as_of: Date) -> Result<Option<Loaded>> {
        self.ask(|reply| Command::LoadVisible(as_of, reply))
    }

    /// Read only the metadata row; `None` when the workspace does not exist.
    pub(super) fn metadata(&self) -> Result<Option<Metadata>> {
        self.ask(Command::Metadata)
    }

    /// Replace every row of this workspace in one transaction.
    pub(super) fn save(&self, snapshot: Box<Snapshot>) -> Result<()> {
        self.ask(|reply| Command::Save(snapshot, reply))
    }

    /// Replace only the document-status rows.
    ///
    /// Status transitions happen several times per document, so they are
    /// persisted separately from the records to avoid rewriting chunks,
    /// vectors and graph rows on every step.
    pub(super) fn save_statuses(&self, statuses: &[DocStatusRecord]) -> Result<()> {
        let statuses = statuses.to_vec();
        self.ask(|reply| Command::SaveStatuses(statuses, reply))
    }

    /// Replace only the LLM answer cache rows.
    pub(super) fn save_llm_cache(&self, entries: &[LlmCacheEntry]) -> Result<()> {
        let entries = entries.to_vec();
        self.ask(|reply| Command::SaveLlmCache(entries, reply))
    }

    /// Bytes of one blob-backed asset; `None` when no row exists.
    pub(super) fn asset_bytes(&self, id: &str) -> Result<Option<Vec<u8>>> {
        let id = id.to_string();
        self.ask(|reply| Command::AssetBytes(id, reply))
    }

    /// Names of every workspace in the schema, sorted.
    pub(super) fn names(&self) -> Result<Vec<String>> {
        self.ask(Command::Names)
    }

    /// Remove the workspace; `true` when a metadata row existed.
    pub(super) fn delete(&self) -> Result<bool> {
        self.ask(Command::Delete)
    }
}

impl Drop for PgStore {
    fn drop(&mut self) {
        if let Ok(tx) = self.tx.lock() {
            let _ = tx.send(Command::Shutdown);
        }
        if let Some(handle) = self.thread.lock().ok().and_then(|mut guard| guard.take()) {
            let _ = crate::blocking::off_worker(|| handle.join());
        }
    }
}

impl Workspace {
    /// Open a workspace stored in PostgreSQL.
    ///
    /// `name` is a workspace name (`[A-Za-z0-9_-]`, 1..64 characters); `url` is
    /// a `postgres://` connection string for a database that may be shared with
    /// other workspaces. The `rustrag_*` tables are created on first use, in the
    /// schema selected by the connection's `search_path`.
    ///
    /// # Errors
    ///
    /// Invalid names or URLs, connection failures, and an unknown workspace.
    pub fn open_postgres(url: &str, name: &str) -> Result<Self> {
        Self::open_postgres_with_vectors(url, name, None)
    }

    /// Open a PostgreSQL workspace, optionally with Qdrant vectors.
    ///
    /// # Errors
    ///
    /// Invalid names or URLs, connection failures, an unknown workspace, a
    /// Qdrant-backed workspace without a configuration, and Qdrant failures.
    pub fn open_postgres_with_vectors(
        url: &str,
        name: &str,
        vectors: Option<&VectorStoreConfig>,
    ) -> Result<Self> {
        Self::open_postgres_with_stores(
            url,
            name,
            StoreConfigs {
                vectors,
                graph: None,
            },
        )
    }

    /// Open a PostgreSQL workspace with optional external stores.
    ///
    /// # Errors
    ///
    /// Invalid names or URLs, connection failures, an unknown workspace, an
    /// external store without a configuration, and store failures.
    pub fn open_postgres_with_stores(
        url: &str,
        name: &str,
        stores: StoreConfigs<'_>,
    ) -> Result<Self> {
        crate::store::registry::validate_name(name)?;
        let store = PgStore::connect(url, name)?;
        let loaded = store.load()?.ok_or_else(|| {
            Error::Message(format!(
                "workspace {name} not found in {}",
                store.location()
            ))
        })?;
        from_loaded(store, loaded, name, stores, None)
    }

    /// Open a read-only view of the PostgreSQL records in force on `as_of`.
    ///
    /// Only documents, chunks, entities, relations and vectors that belong to a
    /// record valid on that date are loaded; the BM25 statistics are then
    /// computed over exactly the visible set, which is what
    /// [`Bm25Index::search_as_of`](crate::bm25::Bm25Index::search_as_of) already
    /// does in memory. [`Workspace::save`] refuses such a view.
    ///
    /// # Errors
    ///
    /// Invalid names or URLs, connection failures, an unknown workspace, an
    /// external store without a configuration, and store failures.
    pub fn open_postgres_visible_with_stores(
        url: &str,
        name: &str,
        as_of: Date,
        stores: StoreConfigs<'_>,
    ) -> Result<Self> {
        crate::store::registry::validate_name(name)?;
        let store = PgStore::connect(url, name)?;
        let loaded = store.load_visible(as_of)?.ok_or_else(|| {
            Error::Message(format!(
                "workspace {name} not found in {}",
                store.location()
            ))
        })?;
        let workspace = from_loaded(store, loaded, name, stores, Some(as_of))?;
        Ok(workspace)
    }

    /// Open a read-only view of a PostgreSQL workspace.
    ///
    /// # Errors
    ///
    /// Same as [`Workspace::open_postgres_visible_with_stores`].
    pub fn open_postgres_visible(url: &str, name: &str, as_of: Date) -> Result<Self> {
        Self::open_postgres_visible_with_stores(url, name, as_of, StoreConfigs::default())
    }

    /// Create an empty workspace in PostgreSQL.
    ///
    /// # Errors
    ///
    /// Invalid names or URLs, connection failures, and an existing workspace.
    pub fn create_postgres(url: &str, name: &str) -> Result<Self> {
        Self::create_postgres_with_stores(url, name, StoreConfigs::default())
    }

    /// Create an empty PostgreSQL workspace with optional external stores.
    ///
    /// # Errors
    ///
    /// Invalid names or URLs, connection failures, an existing workspace, or an
    /// invalid store configuration.
    pub fn create_postgres_with_stores(
        url: &str,
        name: &str,
        stores: StoreConfigs<'_>,
    ) -> Result<Self> {
        crate::store::registry::validate_name(name)?;
        let store = PgStore::connect(url, name)?;
        if store.load()?.is_some() {
            return Err(Error::Message(format!(
                "workspace already exists: {name} in {}",
                store.location()
            )));
        }
        store.init()?;
        let mut workspace = Self::empty_postgres(store)?;
        attach_stores(&mut workspace, name, stores)?;
        Ok(workspace)
    }

    /// Create an empty PostgreSQL workspace with optional vectors.
    ///
    /// # Errors
    ///
    /// Same as [`Workspace::create_postgres_with_stores`].
    pub fn create_postgres_with_vectors(
        url: &str,
        name: &str,
        vectors: Option<&VectorStoreConfig>,
    ) -> Result<Self> {
        Self::create_postgres_with_stores(
            url,
            name,
            StoreConfigs {
                vectors,
                graph: None,
            },
        )
    }

    /// Open a PostgreSQL workspace, creating it when absent.
    ///
    /// # Errors
    ///
    /// Same as [`Workspace::open_postgres`] except for the missing-workspace
    /// case.
    pub fn open_or_create_postgres(url: &str, name: &str) -> Result<Self> {
        Self::open_or_create_postgres_with_stores(url, name, StoreConfigs::default())
    }

    /// Open or create a PostgreSQL workspace with optional external stores.
    ///
    /// # Errors
    ///
    /// Invalid names or URLs, connection or external-store failures.
    pub fn open_or_create_postgres_with_stores(
        url: &str,
        name: &str,
        stores: StoreConfigs<'_>,
    ) -> Result<Self> {
        crate::store::registry::validate_name(name)?;
        let store = PgStore::connect(url, name)?;
        match store.load()? {
            Some(loaded) => from_loaded(store, loaded, name, stores, None),
            None => {
                store.init()?;
                let mut workspace = Self::empty_postgres(store)?;
                attach_stores(&mut workspace, name, stores)?;
                Ok(workspace)
            }
        }
    }

    /// Open or create a PostgreSQL workspace with optional vectors.
    ///
    /// # Errors
    ///
    /// Same as [`Workspace::open_or_create_postgres_with_stores`].
    pub fn open_or_create_postgres_with_vectors(
        url: &str,
        name: &str,
        vectors: Option<&VectorStoreConfig>,
    ) -> Result<Self> {
        Self::open_or_create_postgres_with_stores(
            url,
            name,
            StoreConfigs {
                vectors,
                graph: None,
            },
        )
    }

    /// Remove a PostgreSQL workspace and every record in it.
    ///
    /// Returns `true` when it existed. The file backend has no equivalent; a
    /// directory is removed by the caller.
    ///
    /// # Errors
    ///
    /// Invalid names or URLs and connection failures.
    pub fn delete_postgres(url: &str, name: &str) -> Result<bool> {
        crate::store::registry::validate_name(name)?;
        let store = PgStore::connect(url, name)?;
        store.delete()
    }

    /// Names of every workspace stored in PostgreSQL, sorted.
    ///
    /// # Errors
    ///
    /// Invalid URL and connection failures.
    pub fn postgres_names(url: &str) -> Result<Vec<String>> {
        let store = PgStore::connect(url, "_")?;
        store.names()
    }

    /// Counts and date range of a PostgreSQL workspace, read from metadata.
    ///
    /// Returns `None` when the workspace was last saved before the counters
    /// existed; the caller then falls back to opening the records. This does not
    /// read documents, chunks, graph records or vectors.
    ///
    /// # Errors
    ///
    /// Invalid name or URL, connection failures, and an unknown workspace.
    pub fn postgres_info(url: &str, name: &str) -> Result<Option<WorkspaceInfo>> {
        crate::store::registry::validate_name(name)?;
        let store = PgStore::connect(url, name)?;
        let meta = store.metadata()?.ok_or_else(|| {
            Error::Message(format!(
                "workspace {name} not found in {}",
                store.location()
            ))
        })?;
        Ok(meta.info)
    }

    /// Time of the last save of a PostgreSQL workspace, read from metadata.
    ///
    /// It differs after every save by any process, so a server that caches the
    /// records compares it to learn that they changed.
    ///
    /// # Errors
    ///
    /// Invalid name or URL, connection failures, and an unknown workspace.
    pub fn postgres_stamp(url: &str, name: &str) -> Result<String> {
        crate::store::registry::validate_name(name)?;
        let store = PgStore::connect(url, name)?;
        let meta = store.metadata()?.ok_or_else(|| {
            Error::Message(format!(
                "workspace {name} not found in {}",
                store.location()
            ))
        })?;
        Ok(meta.stamp)
    }

    /// Copy every record from another workspace into this one.
    ///
    /// Used to publish a file workspace to PostgreSQL (`rustrag workspace copy`)
    /// and by tests. The source is untouched; the target's previous records are
    /// replaced only in memory, so [`Workspace::save`] writes the new state as
    /// one transaction. Blob-backed assets are re-inlined during the copy so the
    /// target backend can create its own blob entries.
    ///
    /// # Errors
    ///
    /// Propagates BM25 indexing failures while rebuilding the index and a
    /// missing/unreadable source blob.
    pub fn copy_records_from(&mut self, source: &Workspace) -> Result<()> {
        self.documents = source.documents.clone();
        self.chunks = source.chunks.clone();
        self.entities = source.entities.clone();
        self.relations = source.relations.clone();
        self.vectors = source.vectors.clone();
        VectorLedger::of(&mut self.vector_ledger).forget();
        self.assets = Vec::with_capacity(source.assets.len());
        for asset in &source.assets {
            let mut asset = asset.clone();
            if asset.is_blob_backed() {
                let bytes = source.asset_bytes(&asset.id)?;
                asset.set_bytes(&bytes);
            }
            self.assets.push(asset);
        }
        self.pipeline = source.pipeline.clone();
        let mut bm25 = Bm25Index::new(Bm25Params::legal());
        for chunk in &self.chunks {
            bm25.add_document(&chunk.id, &chunk_analysis(chunk), &chunk_meta(chunk))?;
        }
        self.reindex_chunks();
        self.bm25 = bm25;
        Ok(())
    }

    /// True when records are stored in PostgreSQL instead of a directory.
    pub fn is_postgres(&self) -> bool {
        self.postgres.is_some()
    }
}

fn from_loaded(
    store: PgStore,
    mut loaded: Loaded,
    name: &str,
    stores: StoreConfigs<'_>,
    as_of: Option<Date>,
) -> Result<Workspace> {
    let vector_marker = loaded.vector_store.clone();
    let vector_collection = loaded.vector_collection.clone();
    let graph_marker = loaded.graph_store.clone();
    let graph_key = loaded.graph_workspace.clone();

    match (vector_marker.as_deref(), stores.vectors) {
        (Some("qdrant"), None) => {
            return Err(Error::Message(format!(
                "workspace {name} stores vectors in Qdrant; pass --vector-url (and the API key in \
                 RUSTRAG_QDRANT_API_KEY)"
            )))
        }
        (Some("qdrant"), Some(config)) => {
            let collection = vector_collection.ok_or_else(|| {
                Error::Message(format!(
                    "workspace {name} names Qdrant but has no vector_collection row"
                ))
            })?;
            if let Some(explicit) = &config.collection {
                if explicit != &collection {
                    return Err(Error::Message(format!(
                        "workspace uses Qdrant collection {collection}, not {explicit}"
                    )));
                }
            }
            let qdrant = QdrantStore::connect(config, &collection)?;
            let mut ledger = VectorLedger::default();
            loaded.vectors = if config.ann {
                // Query-only mode: the candidate set is fetched after the query
                // vector is known. `Workspace::ann_limit` marks the workspace
                // and makes `save` refuse.
                Vec::new()
            } else {
                match as_of {
                    Some(_) => {
                        let keys = visible_vector_keys(
                            &loaded.chunks,
                            &loaded.entities,
                            &loaded.relations,
                        );
                        qdrant.load_visible(&keys)?
                    }
                    None => {
                        let (vectors, loaded_ledger) = qdrant.load()?;
                        ledger = loaded_ledger;
                        vectors
                    }
                }
            };
            let mut workspace = build_workspace(store, loaded, as_of)?;
            *VectorLedger::of(&mut workspace.vector_ledger) = ledger;
            if config.ann {
                workspace.ann_limit = Some(config.ann_limit.max(1));
            }
            workspace.qdrant = Some(qdrant);
            return finish_graph(workspace, name, stores, graph_marker, graph_key, as_of);
        }
        (Some(other), _) => {
            return Err(Error::Message(format!(
                "unsupported vector store {other:?}"
            )))
        }
        (None, _) => {}
    }

    let mut workspace = build_workspace(store, loaded, as_of)?;
    if let Some(config) = stores.vectors {
        let collection = config.collection_name(name)?;
        workspace.qdrant = Some(QdrantStore::connect(config, &collection)?);
    }
    finish_graph(workspace, name, stores, graph_marker, graph_key, as_of)
}

fn build_workspace(store: PgStore, loaded: Loaded, as_of: Option<Date>) -> Result<Workspace> {
    match as_of {
        Some(_) => Workspace::from_postgres_visible(store, loaded),
        None => Workspace::from_postgres(store, loaded),
    }
}

fn finish_graph(
    mut workspace: Workspace,
    name: &str,
    stores: StoreConfigs<'_>,
    marker: Option<String>,
    key: Option<String>,
    as_of: Option<Date>,
) -> Result<Workspace> {
    match (marker.as_deref(), stores.graph) {
        (Some("neo4j") | Some("postgres"), None) => Err(Error::Message(format!(
            "workspace {name} stores the graph in an external store; pass --graph-url"
        ))),
        (Some("neo4j") | Some("postgres"), Some(config)) => {
            let key = key.unwrap_or_else(|| name.to_string());
            let store = GraphStore::connect(config, &key)?;
            // A query-only ANN workspace fetches graph rows by key for the
            // candidate set; a full load here would cost the corpus on every
            // query.
            if workspace.ann_limit.is_none() {
                let (entities, relations) = match as_of {
                    Some(date) => store.load_visible(date)?,
                    None => store.load()?,
                };
                workspace.entities = entities;
                workspace.relations = relations;
            }
            workspace.graph = Some(store);
            Ok(workspace)
        }
        (Some(other), _) => Err(Error::Message(format!("unsupported graph store {other:?}"))),
        (None, _) => {
            attach_graph(&mut workspace, name, stores.graph)?;
            Ok(workspace)
        }
    }
}

pub(super) fn visible_vector_ids(
    chunks: &[StoredChunk],
    entities: &[StoredEntity],
    relations: &[StoredRelation],
) -> std::collections::HashSet<String> {
    let mut ids = std::collections::HashSet::new();
    for chunk in chunks {
        ids.insert(chunk.id.clone());
    }
    for entity in entities {
        ids.insert(entity.name.clone());
    }
    for relation in relations {
        ids.insert(format!("{}→{}", relation.src, relation.tgt));
        ids.insert(crate::pipeline::relation_vector_id(
            &relation.src,
            &relation.tgt,
        ));
    }
    ids
}

/// The `(kind, id)` of every vector a view over these records can need.
///
/// A relation vector is keyed by its endpoints joined in one of two ways, so
/// both keys are listed; a key without a point is skipped by the lookup.
pub(super) fn visible_vector_keys(
    chunks: &[StoredChunk],
    entities: &[StoredEntity],
    relations: &[StoredRelation],
) -> Vec<(VectorKind, String)> {
    let mut keys = Vec::with_capacity(chunks.len() + entities.len() + 2 * relations.len());
    keys.extend(
        chunks
            .iter()
            .map(|chunk| (VectorKind::Chunk, chunk.id.clone())),
    );
    keys.extend(
        entities
            .iter()
            .map(|entity| (VectorKind::Entity, entity.name.clone())),
    );
    for relation in relations {
        keys.push((
            VectorKind::Relation,
            format!("{}{}", relation.src, relation.tgt),
        ));
        keys.push((
            VectorKind::Relation,
            crate::pipeline::relation_vector_id(&relation.src, &relation.tgt),
        ));
    }
    keys
}

fn attach_stores(workspace: &mut Workspace, name: &str, stores: StoreConfigs<'_>) -> Result<()> {
    if let Some(config) = stores.vectors {
        let collection = config.collection_name(name)?;
        workspace.qdrant = Some(QdrantStore::connect(config, &collection)?);
    }
    attach_graph(workspace, name, stores.graph)
}

fn attach_graph(
    workspace: &mut Workspace,
    name: &str,
    config: Option<&GraphStoreConfig>,
) -> Result<()> {
    if let Some(config) = config {
        workspace.graph = Some(GraphStore::connect(config, name)?);
    }
    Ok(())
}

/// Removes the password from a driver error message.
///
/// `sqlx` does not normally echo the connection string, but a malformed URL or
/// a custom transport may. The password is extracted from the URL and replaced
/// before the message reaches a log.
fn redact_secret(message: &str, url: &str) -> String {
    match url_password(url) {
        Some(password) if !password.is_empty() => message.replace(password, "***"),
        _ => message.to_string(),
    }
}

fn url_password(url: &str) -> Option<&str> {
    let scheme_end = url.find("://")?;
    let rest = &url[scheme_end + 3..];
    let authority_end = rest.find(['/', '?']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let (userinfo, _) = authority.rsplit_once('@')?;
    userinfo.split_once(':').map(|(_, password)| password)
}

/// Hides the password of a connection URL.
///
/// A URL with `user:password@host` would otherwise leak the credential into
/// logs, CLI output and the WebUI's working-directory field.
fn redact_url(url: &str) -> String {
    let Some(scheme_end) = url.find("://") else {
        return url.to_string();
    };
    let prefix = &url[..scheme_end + 3];
    let rest = &url[scheme_end + 3..];
    let authority_end = rest.find(['/', '?']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let tail = &rest[authority_end..];
    match authority.rsplit_once('@') {
        Some((userinfo, host)) if userinfo.contains(':') => {
            let user = userinfo.split(':').next().unwrap_or("");
            format!("{prefix}{user}:***@{host}{tail}")
        }
        _ => format!("{prefix}{authority}{tail}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_a_password() {
        assert_eq!(
            redact_url("postgres://user:secret@host:5432/db?options=x"),
            "postgres://user:***@host:5432/db?options=x"
        );
        assert_eq!(redact_url("postgres://host/db"), "postgres://host/db");
    }

    #[test]
    fn redacts_a_password_from_driver_errors() {
        let url = "postgres://user:s3cret@host:5432/db";
        assert_eq!(
            redact_secret("could not connect with s3cret", url),
            "could not connect with ***"
        );
        assert_eq!(redact_secret("no secret here", url), "no secret here");
        assert_eq!(redact_secret("plain", "postgres://host/db"), "plain");
    }

    #[test]
    fn visible_vectors_cover_chunks_entities_and_both_relation_orders() {
        let chunk = StoredChunk {
            id: "chunk-1".into(),
            ..Default::default()
        };
        let entity = StoredEntity {
            name: "Должник".into(),
            ..Default::default()
        };
        let relation = StoredRelation {
            src: "Кредитор".into(),
            tgt: "Должник".into(),
            ..Default::default()
        };
        let ids = visible_vector_ids(&[chunk], &[entity], &[relation]);
        assert!(ids.contains("chunk-1"));
        assert!(ids.contains("Должник"));
        assert!(ids.contains("Кредитор→Должник"));
        assert!(ids.contains(&crate::pipeline::relation_vector_id("Кредитор", "Должник")));
        assert_eq!(ids.len(), 4);
    }
    #[test]
    fn visible_keys_carry_their_kind() {
        let chunk = StoredChunk {
            id: "chunk-1".into(),
            ..Default::default()
        };
        let entity = StoredEntity {
            name: "alpha".into(),
            ..Default::default()
        };
        let relation = StoredRelation {
            src: "alpha".into(),
            tgt: "beta".into(),
            ..Default::default()
        };
        let keys = visible_vector_keys(&[chunk], &[entity], &[relation]);
        assert_eq!(
            keys,
            [
                (VectorKind::Chunk, "chunk-1".to_string()),
                (VectorKind::Entity, "alpha".to_string()),
                (VectorKind::Relation, "alphabeta".to_string()),
                (
                    VectorKind::Relation,
                    crate::pipeline::relation_vector_id("alpha", "beta")
                ),
            ]
        );
    }
}
