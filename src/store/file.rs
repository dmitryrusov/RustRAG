//! File-backed workspace: metadata, JSONL records and the binary vector file.
//!
//! Split from `workspace.rs` so the in-memory model and the on-disk lifecycle
//! stay separate. A version 2 workspace is a directory with `meta.json` and a
//! committed generation directory (`gen-…`) holding the JSONL records and
//! `vectors.bin`; a save writes a fresh generation and atomically replaces the
//! metadata that names it, so a crash never exposes a half-written record set.
//! When vectors live in Qdrant the binary file is absent, and when the graph
//! lives in Neo4j the graph files are absent. The metadata names both external
//! stores.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::store::graph::GraphStore;
use crate::store::owner::{self, Ownership};
use crate::store::persist::{
    read_jsonl, read_jsonl_required, read_vectors, read_vectors_required, sync_dir, write_atomic,
    write_jsonl, write_vectors,
};
use crate::store::qdrant::{QdrantStore, VectorStoreConfig};
use crate::store::records::{
    AssetRecord, DocStatusRecord, DocumentRecord, LlmCacheEntry, StoredChunk, StoredEntity,
    StoredRelation, VectorRecord,
};
use crate::store::vector_ledger::VectorLedger;
use crate::store::workspace::{Workspace, WorkspaceInfo};
use crate::store::StoreConfigs;

pub(super) const FORMAT: &str = "rustrag-workspace";
/// Version written by this release. Version 1 (records at the workspace root)
/// still opens; version 2 commits records through a generation directory named
/// in `meta.json`.
pub(super) const VERSION: u32 = 2;
/// Oldest on-disk workspace version this release reads.
pub(super) const MIN_VERSION: u32 = 1;

const META: &str = "meta.json";
const DOCUMENTS: &str = "documents.jsonl";
pub(super) const DOC_STATUS: &str = "doc_status.jsonl";
pub(super) const LLM_CACHE: &str = "llm_cache.jsonl";
const CHUNKS: &str = "chunks.jsonl";
const ENTITIES: &str = "entities.jsonl";
const RELATIONS: &str = "relations.jsonl";
const VECTORS: &str = "vectors.bin";
const ASSETS: &str = "assets.jsonl";

/// Reads of a workspace that another process keeps saving before giving up.
const OPEN_ATTEMPTS: u32 = 5;

/// Prefix of a generation directory (`gen-<nanos>-<pid>`).
const GENERATION_PREFIX: &str = "gen-";

/// Record files that live beside `meta.json` before version 2.
const LEGACY_RECORDS: [&str; 8] = [
    DOCUMENTS, DOC_STATUS, LLM_CACHE, CHUNKS, ENTITIES, RELATIONS, VECTORS, ASSETS,
];

struct Records {
    documents: Vec<DocumentRecord>,
    doc_status: Vec<DocStatusRecord>,
    llm_cache: Vec<LlmCacheEntry>,
    chunks: Vec<StoredChunk>,
    entities: Vec<StoredEntity>,
    relations: Vec<StoredRelation>,
    vectors: Vec<VectorRecord>,
    assets: Vec<AssetRecord>,
}

/// Read the records of the generation `meta` names.
///
/// From version 2 every save writes all record files, so a missing one is an
/// error rather than an empty list: a generation removed under a reader, or
/// lost by a crash, must not open as an empty workspace that the next save
/// commits. A workspace created and never saved, and version 1 (optional files
/// at the root), are read leniently.
fn read_records(root: &Path, meta: &Meta, record_root: &Path) -> Result<Records> {
    if !record_root.is_dir() {
        return Err(Error::Message(format!(
            "{} names record generation {} but the directory is missing",
            root.display(),
            record_root.display()
        )));
    }
    let external_graph = matches!(meta.graph_store.as_deref(), Some("neo4j" | "postgres"));
    let external_vectors = meta.vector_store.as_deref() == Some("qdrant");
    // `info` is written by a save only: a workspace that was created and never
    // saved (statuses and cache may have been written into it) is lenient.
    let strict = meta.generation.is_some() && meta.info.is_some();
    fn jsonl<T: for<'de> Deserialize<'de>>(
        directory: &Path,
        name: &str,
        required: bool,
    ) -> Result<Vec<T>> {
        let path = directory.join(name);
        if required {
            read_jsonl_required(&path)
        } else {
            read_jsonl(&path)
        }
    }
    let entities = if meta.graph_store.as_deref() == Some("neo4j") {
        Vec::new()
    } else {
        jsonl(record_root, ENTITIES, strict && !external_graph)?
    };
    let relations = if meta.graph_store.as_deref() == Some("neo4j") {
        Vec::new()
    } else {
        jsonl(record_root, RELATIONS, strict && !external_graph)?
    };
    let vectors = if external_vectors {
        Vec::new()
    } else if strict {
        read_vectors_required(&record_root.join(VECTORS))?
    } else {
        read_vectors(&record_root.join(VECTORS))?
    };
    Ok(Records {
        documents: jsonl(record_root, DOCUMENTS, strict)?,
        doc_status: jsonl(record_root, DOC_STATUS, strict)?,
        // Written by every save, but older releases did not always do so.
        llm_cache: jsonl(record_root, LLM_CACHE, false)?,
        chunks: jsonl(record_root, CHUNKS, strict)?,
        assets: jsonl(record_root, ASSETS, false)?,
        entities,
        relations,
        vectors,
    })
}

impl Workspace {
    /// Create an empty workspace, replacing the metadata file if present.
    ///
    /// # Errors
    ///
    /// I/O failures.
    pub fn create(root: impl AsRef<Path>) -> Result<Self> {
        Self::create_with_stores(root, StoreConfigs::default())
    }

    /// Create an empty workspace and attach external stores.
    ///
    /// Collections and graph nodes are written only by [`Workspace::save`];
    /// until then the workspace has no external marker.
    ///
    /// # Errors
    ///
    /// I/O failures, an existing workspace, or an invalid store configuration.
    pub fn create_with_stores(root: impl AsRef<Path>, stores: StoreConfigs<'_>) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        if root.join(META).exists() {
            return Err(Error::Message(format!(
                "workspace already exists at {}; use Workspace::open",
                root.display()
            )));
        }
        fs::create_dir_all(&root)?;
        // Version 2 writes records into a generation directory so a later save
        // can commit a complete file set with one atomic `meta.json` replace.
        let generation = new_generation();
        fs::create_dir_all(root.join(&generation))?;
        let workspace_id = owner::new_id()?;
        let meta = Meta {
            format: FORMAT.to_string(),
            version: VERSION,
            generation: Some(generation),
            workspace_id: Some(workspace_id.clone()),
            pipeline: None,
            vector_store: None,
            vector_collection: None,
            graph_store: None,
            graph_workspace: None,
            info: None,
        };
        write_atomic(
            &root.join(META),
            serde_json::to_vec_pretty(&meta)?.as_slice(),
        )?;
        let mut workspace = Self::assemble(
            root.clone(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            None,
        )?;
        let record_root = generation_dir(&root, meta.generation.as_deref())?;
        workspace.set_records_dir(record_root);
        workspace.owner = Some(Ownership::new(workspace_id, true, true));
        if let Some(config) = stores.vectors {
            let collection = config.collection_name(&workspace_label(&root))?;
            workspace.qdrant = Some(QdrantStore::connect(config, &collection)?);
        }
        if let Some(config) = stores.graph {
            let key = workspace_label(&root);
            workspace.graph = Some(GraphStore::connect(config, &key)?);
        }
        Ok(workspace)
    }

    /// Create an empty workspace and attach a vector store.
    ///
    /// # Errors
    ///
    /// Same as [`Workspace::create_with_stores`].
    pub fn create_with_vectors(
        root: impl AsRef<Path>,
        config: Option<&VectorStoreConfig>,
    ) -> Result<Self> {
        Self::create_with_stores(
            root,
            StoreConfigs {
                vectors: config,
                graph: None,
            },
        )
    }

    /// Open an existing workspace.
    ///
    /// # Errors
    ///
    /// Missing or unsupported metadata, malformed records, I/O failures.
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_stores(root, StoreConfigs::default())
    }

    /// Open a workspace, optionally using external stores.
    ///
    /// A workspace whose metadata names Qdrant or Neo4j must be opened with the
    /// matching configuration: records are not duplicated in the record store,
    /// so silently opening it would disable a retrieval branch.
    ///
    /// # Errors
    ///
    /// Missing or unsupported metadata, malformed records, an external store
    /// without a configuration, I/O and store failures.
    pub fn open_with_stores(root: impl AsRef<Path>, stores: StoreConfigs<'_>) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        let mut attempt = 1;
        loop {
            let meta = read_meta(&root)?.ok_or_else(|| {
                Error::Message(format!(
                    "{} is not a workspace: {} is missing",
                    root.display(),
                    META
                ))
            })?;
            let record_root = generation_dir(&root, meta.generation.as_deref())?;
            let records = read_records(&root, &meta, &record_root);
            #[cfg(test)]
            tests::between_reads(&root);
            // Another process may have committed a new generation while these
            // files were read, and removed this one: a file read after that is
            // missing or empty. A changed `meta.json` says so; read again.
            if meta.generation.is_some() && attempt < OPEN_ATTEMPTS {
                let now = read_meta(&root)
                    .ok()
                    .flatten()
                    .and_then(|meta| meta.generation);
                if now != meta.generation {
                    attempt += 1;
                    continue;
                }
            }
            return Self::finish_open(root, meta, records?, stores, record_root);
        }
    }

    /// Open a workspace, optionally using an external vector store.
    ///
    /// # Errors
    ///
    /// Same as [`Workspace::open_with_stores`].
    pub fn open_with_vectors(
        root: impl AsRef<Path>,
        config: Option<&VectorStoreConfig>,
    ) -> Result<Self> {
        Self::open_with_stores(
            root,
            StoreConfigs {
                vectors: config,
                graph: None,
            },
        )
    }

    /// Open or create a file workspace.
    ///
    /// # Errors
    ///
    /// I/O, format or external-store failures.
    pub fn open_or_create_with_stores(
        root: impl AsRef<Path>,
        stores: StoreConfigs<'_>,
    ) -> Result<Self> {
        let root = root.as_ref();
        if root.join(META).exists() {
            Self::open_with_stores(root, stores)
        } else {
            Self::create_with_stores(root, stores)
        }
    }

    /// Open or create a file workspace with optional vectors.
    ///
    /// # Errors
    ///
    /// Same as [`Workspace::open_or_create_with_stores`].
    pub fn open_or_create_with_vectors(
        root: impl AsRef<Path>,
        config: Option<&VectorStoreConfig>,
    ) -> Result<Self> {
        Self::open_or_create_with_stores(
            root,
            StoreConfigs {
                vectors: config,
                graph: None,
            },
        )
    }

    fn finish_open(
        root: PathBuf,
        meta: Meta,
        records: Records,
        stores: StoreConfigs<'_>,
        record_root: PathBuf,
    ) -> Result<Self> {
        let llm_cache = records.llm_cache;
        let assets = records.assets;
        let mut workspace = Self::assemble(
            root.clone(),
            records.documents,
            records.doc_status,
            records.chunks,
            records.entities,
            records.relations,
            records.vectors,
            meta.pipeline,
        )?;
        workspace.llm_cache = llm_cache;
        workspace.assets = assets;
        workspace.set_records_dir(record_root);
        // A workspace written before the id existed gets one now; the first
        // save writes it to `meta.json` and claims its stores for it.
        let workspace_id = match meta.workspace_id.clone() {
            Some(id) => id,
            None => owner::new_id()?,
        };
        workspace.owner = Some(Ownership::new(
            workspace_id,
            meta.vector_store.is_none(),
            meta.graph_store.is_none(),
        ));

        match meta.vector_store.as_deref() {
            Some("qdrant") => {
                let config = stores.vectors.ok_or_else(|| {
                    Error::Message(format!(
                        "{} stores vectors in Qdrant; pass --vector-url (and the API key in \
                         RUSTRAG_QDRANT_API_KEY)",
                        root.display()
                    ))
                })?;
                let collection = meta.vector_collection.clone().ok_or_else(|| {
                    Error::Message(format!(
                        "{} names Qdrant but has no vector_collection in meta.json",
                        root.display()
                    ))
                })?;
                if let Some(explicit) = &config.collection {
                    if explicit != &collection {
                        return Err(Error::Message(format!(
                            "workspace uses Qdrant collection {collection}, not {explicit}"
                        )));
                    }
                }
                let store = QdrantStore::connect(config, &collection)?;
                if config.ann {
                    // Query-only mode: vectors are fetched from Qdrant after
                    // the query vector is known (`Workspace::ann_snapshot`).
                    workspace.ann_limit = Some(config.ann_limit.max(1));
                } else {
                    let (vectors, ledger) = store.load()?;
                    workspace.vectors = vectors;
                    *VectorLedger::of(&mut workspace.vector_ledger) = ledger;
                }
                workspace.qdrant = Some(store);
            }
            Some(other) => {
                return Err(Error::Message(format!(
                    "unsupported vector store {other:?}"
                )))
            }
            None => {
                if let Some(config) = stores.vectors {
                    let collection = config.collection_name(&workspace_label(&root))?;
                    workspace.qdrant = Some(QdrantStore::connect(config, &collection)?);
                }
            }
        }

        match meta.graph_store.as_deref() {
            Some("neo4j") | Some("postgres") => {
                let config = stores.graph.ok_or_else(|| {
                    Error::Message(format!(
                        "{} stores the graph in an external store; pass --graph-url",
                        root.display()
                    ))
                })?;
                let key = meta
                    .graph_workspace
                    .clone()
                    .unwrap_or_else(|| workspace_label(&root));
                let store = GraphStore::connect(config, &key)?;
                // A query-only ANN workspace fetches graph rows by key for the
                // candidate set; loading the whole graph here is exactly the
                // corpus-sized cost the candidate path removes.
                if workspace.ann_limit.is_none() {
                    let (entities, relations) = store.load()?;
                    workspace.entities = entities;
                    workspace.relations = relations;
                }
                workspace.graph = Some(store);
            }
            Some(other) => {
                return Err(Error::Message(format!("unsupported graph store {other:?}")))
            }
            None => {
                if let Some(config) = stores.graph {
                    let key = workspace_label(&root);
                    workspace.graph = Some(GraphStore::connect(config, &key)?);
                }
            }
        }

        Ok(workspace)
    }

    pub(super) fn save_files(&self) -> Result<()> {
        fs::create_dir_all(&self.root)?;
        // Write every record into a fresh generation first. Nothing a reader
        // looks at changes until `meta.json` is replaced, and that replace is a
        // single atomic rename, so a crash before it leaves the previous
        // committed generation in force.
        let generation = new_generation();
        let directory = self.root.join(&generation);
        fs::create_dir_all(&directory)?;
        write_jsonl(&directory.join(DOCUMENTS), &self.documents)?;
        write_jsonl(&directory.join(DOC_STATUS), &self.doc_status)?;
        // The answer cache is persisted separately, but it must move with the
        // records: the old generation is reclaimed after the commit.
        write_jsonl(&directory.join(LLM_CACHE), &self.llm_cache)?;
        write_jsonl(&directory.join(CHUNKS), &self.chunks)?;
        // Large images leave the JSONL payload: the blob is written (and kept)
        // under `blobs/`, the record keeps metadata only.
        let persisted = self.persisted_assets()?;
        self.write_asset_blobs(&persisted.blobs)?;
        write_jsonl(&directory.join(ASSETS), &persisted.records)?;
        if self.graph.is_some() {
            remove_if_present(&directory.join(ENTITIES))?;
            remove_if_present(&directory.join(RELATIONS))?;
        } else {
            write_jsonl(&directory.join(ENTITIES), &self.entities)?;
            write_jsonl(&directory.join(RELATIONS), &self.relations)?;
        }
        if self.qdrant.is_some() {
            remove_if_present(&directory.join(VECTORS))?;
        } else {
            write_vectors(&directory.join(VECTORS), &self.vectors)?;
        }
        // Every file and the generation directory itself are on disk before
        // `meta.json` names them.
        sync_dir(&directory)?;
        sync_dir(&self.root)?;
        let meta = Meta {
            format: FORMAT.to_string(),
            version: VERSION,
            generation: Some(generation.clone()),
            workspace_id: self.owner.as_ref().map(Ownership::id),
            pipeline: self.pipeline.clone(),
            vector_store: self.qdrant.as_ref().map(|_| "qdrant".to_string()),
            vector_collection: self
                .qdrant
                .as_ref()
                .map(|store| store.collection().to_string()),
            graph_store: self.graph.as_ref().map(|store| store.kind().to_string()),
            graph_workspace: self
                .graph
                .as_ref()
                .map(|store| store.workspace_key().to_string()),
            info: Some(self.info()),
        };
        write_atomic(
            &self.root.join(META),
            serde_json::to_vec_pretty(&meta)?.as_slice(),
        )?;
        // `meta.json` now commits to the new generation. Follow it so later
        // status/cache writes land next to the records they describe, then
        // reclaim the previous generations and legacy root-level files.
        self.set_records_dir(directory);
        cleanup_generations(&self.root, &generation);
        cleanup_legacy_records(&self.root);
        self.collect_blob_garbage();
        Ok(())
    }

    /// Counts and date range from `meta.json`, without loading records.
    ///
    /// `None` when the directory has no metadata or it was written before the
    /// counters existed; the registry then falls back to opening the records.
    ///
    /// # Errors
    ///
    /// I/O or metadata-format failures.
    pub(crate) fn file_info(root: impl AsRef<Path>) -> Result<Option<WorkspaceInfo>> {
        Ok(read_meta(root.as_ref())?.and_then(|meta| meta.info))
    }

    /// Name of the committed generation of a file workspace.
    ///
    /// Every save by any process writes a new one, so a server that caches the
    /// records compares it to learn that they changed. Empty for a version 1
    /// workspace, which has no generations.
    pub(crate) fn file_stamp(root: impl AsRef<Path>) -> Result<String> {
        let meta = read_meta(root.as_ref())?
            .ok_or_else(|| Error::Message("the directory is not a workspace".into()))?;
        Ok(meta.generation.unwrap_or_default())
    }
}

fn remove_if_present(path: &Path) -> Result<()> {
    if path.exists() {
        fs::remove_file(path)?;
    }
    Ok(())
}

/// A unique generation directory name.
///
/// Nanoseconds plus the process id keep two writers in one second apart; an
/// accidental collision only creates an unused directory, because the metadata
/// still names whichever generation finished its commit.
fn new_generation() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    format!("{GENERATION_PREFIX}{nanos}-{}", std::process::id())
}

/// Resolve the directory that holds the records named by `generation`.
///
/// `None` means a version 1 workspace whose records live at the root. A named
/// generation must be a single safe path component: it comes from `meta.json`,
/// which is not a trusted input.
fn generation_dir(root: &Path, generation: Option<&str>) -> Result<PathBuf> {
    let Some(name) = generation else {
        return Ok(root.to_path_buf());
    };
    if !is_safe_generation(name) {
        return Err(Error::Message(format!(
            "invalid workspace generation {name:?}: use letters, digits, `_` or `-`"
        )));
    }
    Ok(root.join(name))
}

fn is_safe_generation(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .chars()
            .next()
            .is_some_and(|character| character.is_ascii_alphanumeric())
        && name.chars().all(|character| {
            character.is_ascii_alphanumeric() || character == '_' || character == '-'
        })
}

/// True for the exact directory shape [`new_generation`] writes.
///
/// Cleanup uses this narrower test so an unrelated `gen-…` directory in the
/// workspace is never removed recursively.
fn is_generation_name(name: &str) -> bool {
    name.strip_prefix(GENERATION_PREFIX).is_some_and(|rest| {
        !rest.is_empty()
            && rest
                .chars()
                .all(|character| character.is_ascii_digit() || character == '-')
    })
}

/// Remove every generation except `current`, ignoring failures.
///
/// A generation that another process is still reading may resist deletion on
/// Windows; it is reclaimed on a later save.
fn cleanup_generations(root: &Path, current: &str) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if name != current && is_generation_name(name) && entry.path().is_dir() {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

/// Remove record files written at the workspace root by version 1.
///
/// After a version 2 commit they are unreachable (the metadata names a
/// generation) and would only confuse an operator inspecting the directory.
fn cleanup_legacy_records(root: &Path) {
    for name in LEGACY_RECORDS {
        let path = root.join(name);
        if path.is_file() {
            let _ = fs::remove_file(path);
        }
    }
}

/// Read and validate the metadata, without loading records.
///
/// `None` means the directory has no `meta.json` and is not a workspace; the
/// caller decides whether that is an error (`open`) or a no-op (`delete`).
pub(super) fn read_meta(root: &Path) -> Result<Option<Meta>> {
    let path = root.join(META);
    if !path.exists() {
        return Ok(None);
    }
    let bytes = fs::read(path)?;
    let meta: Meta = serde_json::from_slice(&bytes)?;
    validate_meta(&meta)?;
    Ok(Some(meta))
}

#[derive(Serialize, Deserialize)]
pub(super) struct Meta {
    pub(super) format: String,
    pub(super) version: u32,
    /// Directory holding the records from version 2 onward; absent in a
    /// version 1 workspace, whose records sit beside this file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) generation: Option<String>,
    /// Random id that claims the external stores (see `store::owner`); absent
    /// in a workspace written before the check.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) workspace_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) pipeline: Option<crate::pipeline::PipelineConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) vector_store: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) vector_collection: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) graph_store: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) graph_workspace: Option<String>,
    /// Counters written by the last save; absent in older workspaces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) info: Option<WorkspaceInfo>,
}

fn validate_meta(meta: &Meta) -> Result<()> {
    if meta.format != FORMAT {
        return Err(Error::Message(format!(
            "unsupported workspace format: {}",
            meta.format
        )));
    }
    if meta.version < MIN_VERSION || meta.version > VERSION {
        return Err(Error::Message(format!(
            "unsupported workspace version {} (expected {MIN_VERSION}..={VERSION})",
            meta.version
        )));
    }
    if meta.version >= 2 && meta.generation.is_none() {
        return Err(Error::Message(
            "workspace version 2 must name a record generation".into(),
        ));
    }
    Ok(())
}

/// Make sure `meta.json` carries the workspace id before a store is claimed
/// for it. When another process wrote a different id first, this workspace
/// takes that one, so every process names the same owner.
pub(super) fn persist_workspace_id(root: &Path, owner: &Ownership) -> Result<()> {
    let Some(mut meta) = read_meta(root)? else {
        return Ok(());
    };
    match meta.workspace_id.clone() {
        Some(id) if id == owner.id() => Ok(()),
        Some(id) => {
            owner.adopt(id);
            Ok(())
        }
        None => {
            meta.workspace_id = Some(owner.id());
            write_atomic(
                &root.join(META),
                serde_json::to_vec_pretty(&meta)?.as_slice(),
            )
        }
    }
}

pub(super) fn workspace_label(root: &Path) -> String {
    root.file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .unwrap_or("workspace")
        .to_string()
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::cell::RefCell;

    type Hook = Box<dyn FnMut(&Path)>;

    thread_local! {
        static BETWEEN_READS: RefCell<Option<Hook>> = RefCell::new(None);
    }

    /// Run the test hook after the records are read, before `meta.json` is
    /// checked again.
    pub(super) fn between_reads(root: &Path) {
        let hook = BETWEEN_READS.with(|cell| cell.borrow_mut().take());
        if let Some(mut hook) = hook {
            hook(root);
            BETWEEN_READS.with(|cell| *cell.borrow_mut() = Some(hook));
        }
    }

    fn temp(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "rustrag-file-{label}-{}-{nanos}",
            std::process::id()
        ))
    }

    fn saved_with_a_document(root: &Path) -> Workspace {
        let mut workspace = Workspace::create(root).unwrap();
        workspace.documents.push(DocumentRecord {
            id: "a".into(),
            ..DocumentRecord::default()
        });
        workspace.save_files().unwrap();
        workspace
    }

    #[test]
    fn a_missing_record_file_is_an_error_not_an_empty_workspace() {
        let root = temp("missing");
        saved_with_a_document(&root);
        let generation = read_meta(&root).unwrap().unwrap().generation.unwrap();
        fs::remove_file(root.join(&generation).join(CHUNKS)).unwrap();
        let error = Workspace::open(&root).err().unwrap();
        assert!(
            error.to_string().contains("chunks.jsonl is missing"),
            "{error}"
        );
        fs::remove_file(root.join(&generation).join(DOCUMENTS)).unwrap();
        assert!(Workspace::open(&root).is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_workspace_never_saved_opens_empty() {
        let root = temp("fresh");
        Workspace::create(&root).unwrap();
        let workspace = Workspace::open(&root).unwrap();
        assert!(workspace.documents.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_generation_replaced_during_the_read_is_read_again() {
        let root = temp("replaced");
        saved_with_a_document(&root);
        let mut fired = false;
        BETWEEN_READS.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move |root: &Path| {
                if fired {
                    return;
                }
                fired = true;
                // Another process saves two documents and removes the
                // generation this reader has just read.
                let mut other = Workspace::open(root).unwrap();
                other.documents.push(DocumentRecord {
                    id: "b".into(),
                    ..DocumentRecord::default()
                });
                other.save_files().unwrap();
            }));
        });
        let workspace = Workspace::open(&root).unwrap();
        BETWEEN_READS.with(|cell| *cell.borrow_mut() = None);
        assert_eq!(workspace.documents.len(), 2);
        let _ = fs::remove_dir_all(&root);
    }
}
