//! Qdrant-backed vector storage.
//!
//! A workspace can keep its embeddings in Qdrant instead of the record store
//! (the `vectors.bin` file or the `rustrag_vectors` table). Chunks, documents and
//! graph records stay where they were; only the vectors move. Retrieval still
//! loads vectors into memory, so the snapshot contract does not change.
//!
//! Each workspace owns one collection (`<prefix>_<slug>`), stored in the
//! workspace metadata so renaming the directory does not orphan the points.
//! `save` sends the difference since the last load or save, which the
//! workspace tracks in a [`VectorLedger`]: deleted points, changed windows and
//! appended points, after one exact count that confirms nobody else changed
//! the collection. Without a ledger, or when the count differs, it compares
//! the stored payload hashes with the workspace instead. An unchanged save
//! sends no request. Qdrant has no cross-point transaction, so a concurrent
//! reader may see a partially updated collection.
//!
//! The API key comes from `RUSTRAG_QDRANT_API_KEY` on the CLI path and is never
//! printed: [`QdrantStore::location`] shows the redacted URL and the collection
//! name.
//!
//! # Approximate candidates
//!
//! Loading a workspace transfers every vector. A query may instead opt in to
//! [`VectorStoreConfig::ann`]: the store then asks Qdrant `/points/search` for
//! a bounded candidate set (per query vector) and only those points are
//! decoded. The local cosine reranker then ranks the candidates exactly as it
//! ranks a full load, but the candidate set is **approximate**: a vector that
//! Qdrant did not return cannot reach the answer, so recall can be lower than
//! the exact path. The exact path stays the default and is never replaced
//! silently. A search that returns fewer points than the requested limit is
//! used as-is; the limit is a bound, not a target.

mod client;

use std::sync::mpsc::{self, Sender};
use std::sync::Mutex;
use std::thread::JoinHandle;

use serde::{Deserialize, Serialize};

use std::collections::{HashMap, HashSet};

use crate::error::{Error, Result};
use crate::store::ordinals;
use crate::store::records::{VectorKind, VectorRecord, Window};
use crate::store::vector_ledger::{LedgerState, StoredPoint, VectorLedger};
use crate::store::workspace::Workspace;

/// Default number of ANN candidates requested per query vector.
pub const DEFAULT_ANN_LIMIT: usize = 64;

/// Where to keep workspace embeddings.
///
/// The URL is an HTTP(S) Qdrant endpoint. `collection` overrides the generated
/// collection name; otherwise `<prefix>_<workspace>` is used, with characters
/// outside `[A-Za-z0-9_-]` replaced by `_`.
///
/// `ann` is a **query-only** option. When it is set, a workspace opened with
/// this configuration does not scroll the collection: the vectors are fetched
/// through `/points/search` after the query vector is known (see
/// [`Workspace::ann_snapshot`](crate::store::Workspace::ann_snapshot)). Such a
/// workspace refuses [`Workspace::save`](crate::store::Workspace::save), so a
/// write path must use a configuration with `ann = false`.
#[derive(Clone, Serialize, Deserialize)]
pub struct VectorStoreConfig {
    /// Qdrant base URL, for example `http://127.0.0.1:6333`.
    pub url: String,
    /// API key sent as the `api-key` header. Read it from the environment, not
    /// from a command-line argument.
    #[serde(skip_serializing)]
    pub api_key: Option<String>,
    /// Collection-name prefix.
    pub collection_prefix: String,
    /// Explicit collection name.
    pub collection: Option<String>,
    /// Ask Qdrant for a bounded candidate set at query time instead of loading
    /// every vector. Defaults to the exact path.
    #[serde(default)]
    pub ann: bool,
    /// Candidate points requested per query vector when [`ann`](Self::ann) is
    /// set. Bounds the transfer; Qdrant may return fewer points.
    #[serde(default = "default_ann_limit")]
    pub ann_limit: usize,
}

fn default_ann_limit() -> usize {
    DEFAULT_ANN_LIMIT
}

impl std::fmt::Debug for VectorStoreConfig {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("VectorStoreConfig")
            .field("url", &self.url)
            .field("api_key", &self.api_key.as_ref().map(|_| "***"))
            .field("collection_prefix", &self.collection_prefix)
            .field("collection", &self.collection)
            .field("ann", &self.ann)
            .field("ann_limit", &self.ann_limit)
            .finish()
    }
}

impl VectorStoreConfig {
    /// Qdrant URL with the default prefix and no credentials.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            api_key: None,
            collection_prefix: "rustrag".to_string(),
            collection: None,
            ann: false,
            ann_limit: DEFAULT_ANN_LIMIT,
        }
    }

    /// Opt in (or out) of the approximate query path.
    ///
    /// The default is `false`, which keeps the exact scroll-and-rerank path
    /// byte-identical to previous releases. ANN only changes what a query
    /// fetches; `save`, `workspace info` and every other write path must use an
    /// ordinary configuration.
    pub fn with_ann(mut self, ann: bool) -> Self {
        self.ann = ann;
        self
    }

    /// Candidate limit for [`ann`](Self::ann). Values below 1 are raised to 1
    /// when a workspace is opened for ANN queries.
    pub fn with_ann_limit(mut self, limit: usize) -> Self {
        self.ann_limit = limit;
        self
    }

    /// Set the API key (normally from `RUSTRAG_QDRANT_API_KEY`).
    pub fn with_api_key(mut self, api_key: Option<String>) -> Self {
        self.api_key = api_key.filter(|key| !key.is_empty());
        self
    }

    /// Replace the collection prefix.
    pub fn with_collection_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.collection_prefix = prefix.into();
        self
    }

    /// Use an explicit collection instead of `<prefix>_<workspace>`.
    pub fn with_collection(mut self, collection: impl Into<String>) -> Self {
        self.collection = Some(collection.into());
        self
    }

    /// Collection that belongs to `label` (a workspace name or directory name).
    ///
    /// # Errors
    ///
    /// An explicit collection or the prefix is not a valid Qdrant name.
    pub fn collection_name(&self, label: &str) -> Result<String> {
        if let Some(collection) = &self.collection {
            validate_collection(collection)?;
            return Ok(collection.clone());
        }
        validate_prefix(&self.collection_prefix)?;
        let mut slug: String = label
            .chars()
            .map(|character| {
                if character.is_ascii_alphanumeric() || character == '_' || character == '-' {
                    character
                } else {
                    '_'
                }
            })
            .collect();
        if slug.is_empty() {
            slug.push_str("workspace");
        }
        if !slug
            .chars()
            .next()
            .is_some_and(|character| character.is_ascii_alphanumeric())
        {
            slug.insert(0, 'w');
        }
        let mut name = format!("{}_{slug}", self.collection_prefix);
        name.truncate(255);
        validate_collection(&name)?;
        Ok(name)
    }
}

/// One approximate candidate: the point kind, its logical id, insertion order
/// and similarity. Returned by [`QdrantStore::search_ids`] without
/// transferring vectors.
#[derive(Clone, Debug)]
pub(super) struct Candidate {
    pub(super) kind: crate::store::records::VectorKind,
    pub(super) id: String,
    pub(super) ord: u64,
    /// Best Qdrant score over the query vectors.
    pub(super) score: f64,
}

/// A workspace's connection to one Qdrant collection.
pub(super) struct QdrantStore {
    collection: String,
    location: String,
    tx: Mutex<Sender<client::Command>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl QdrantStore {
    /// Start the writer thread for `collection`.
    pub(super) fn connect(config: &VectorStoreConfig, collection: &str) -> Result<Self> {
        if !config.url.starts_with("http://") && !config.url.starts_with("https://") {
            return Err(Error::Message(
                "vector store URL must start with http:// or https://".into(),
            ));
        }
        validate_collection(collection)?;
        let (tx, rx) = mpsc::channel();
        let thread = client::spawn(config, collection, rx)?;
        Ok(Self {
            collection: collection.to_string(),
            location: format!("{}#{}", client::redact_url(&config.url), collection),
            tx: Mutex::new(tx),
            thread: Mutex::new(Some(thread)),
        })
    }

    /// Human-readable, credential-free location.
    pub(super) fn location(&self) -> &str {
        &self.location
    }

    /// Collection name.
    pub(super) fn collection(&self) -> &str {
        &self.collection
    }

    /// Read every vector, ordered by the stored insertion index, with the
    /// ledger a later save starts from.
    pub(super) fn load(&self) -> Result<(Vec<VectorRecord>, VectorLedger)> {
        let loaded = self.ask(client::Command::Load)?;
        let ledger = match loaded.stored {
            Some(stored) => {
                let count = stored.len() as u64;
                VectorLedger::known(stored, count)
            }
            None => VectorLedger::default(),
        };
        Ok((loaded.records, ledger))
    }

    /// Read only the vectors of the listed keys, ordered like [`load`].
    ///
    /// The points are fetched by their derived ids, so a date-filtered view
    /// does not download the superseded editions' vectors.
    pub(super) fn load_visible(
        &self,
        keys: &[(crate::store::records::VectorKind, String)],
    ) -> Result<Vec<VectorRecord>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        self.ask(|reply| client::Command::LoadFiltered(keys.to_vec(), reply))
    }

    /// Approximate top candidates without vectors, best score first (a point
    /// found by several vectors keeps its best score; ties by `ord`).
    ///
    /// The over-fetch is cheap because the response carries only ids and kinds;
    /// the caller reads the surviving vectors in one filtered request. With
    /// `as_of`, Qdrant keeps only points whose stored window contains the date;
    /// the window of an entity or relation spans all its occurrences, so the
    /// caller still filters the records exactly.
    pub(super) fn search_ids(
        &self,
        vectors: &[Vec<f32>],
        limit: usize,
        as_of: Option<crate::edition::Date>,
    ) -> Result<Vec<Candidate>> {
        if vectors.is_empty() {
            return Ok(Vec::new());
        }
        self.ask(|reply| client::Command::SearchIds(vectors.to_vec(), limit, as_of, reply))
    }

    /// Exact top `limit` vectors of `kind` among `ids` by cosine similarity to
    /// `vector`, best first.
    ///
    /// Used to fetch only the KG-related chunk vectors that can win the
    /// similarity pick, instead of every chunk a hub entity mentions.
    pub(super) fn search_within(
        &self,
        vector: &[f32],
        kind: crate::store::records::VectorKind,
        ids: &[String],
        limit: usize,
    ) -> Result<Vec<VectorRecord>> {
        if vector.is_empty() || ids.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let vector = vector.to_vec();
        let ids = ids.to_vec();
        self.ask(|reply| client::Command::SearchWithin(vector, kind, ids, limit, reply))
    }

    /// Reconcile the collection with `vectors`; `windows` is parallel to them.
    ///
    /// Only new or changed points are upserted, and points whose logical id
    /// disappeared are deleted; an unchanged workspace issues no request. A
    /// point whose window alone changed gets a payload update, not an upsert.
    /// With a known `ledger` the cost follows the changes; the ledger is
    /// updated to the saved state, or forgotten when the save failed.
    pub(super) fn save(
        &self,
        vectors: &[VectorRecord],
        windows: &[Window],
        dimension: Option<usize>,
        ledger: &mut VectorLedger,
    ) -> Result<()> {
        let result = self.save_tracked(vectors, windows, dimension, ledger);
        if result.is_err() {
            ledger.forget();
        }
        result
    }

    fn save_tracked(
        &self,
        vectors: &[VectorRecord],
        windows: &[Window],
        dimension: Option<usize>,
        ledger: &mut VectorLedger,
    ) -> Result<()> {
        if windows.len() != vectors.len() {
            return Err(Error::Message(format!(
                "qdrant: {} windows for {} vectors",
                windows.len(),
                vectors.len()
            )));
        }
        let Some(size) = vector_size(vectors, dimension)? else {
            // No vectors: drop stale points, but keep the collection and its
            // dimension so a re-embedding does not need to recreate it.
            self.ask(client::Command::Clear)?;
            *ledger = VectorLedger::known(Vec::new(), 0);
            return Ok(());
        };
        if let Some(state) = ledger.state() {
            if let Some(next) = self.save_changes(vectors, windows, size, state)? {
                *ledger = next;
                return Ok(());
            }
        }
        *ledger = self.save_all(vectors, windows, size)?;
        Ok(())
    }

    /// Write what changed since the ledger's state; `None` when the collection
    /// no longer holds the points the ledger counts.
    fn save_changes(
        &self,
        vectors: &[VectorRecord],
        windows: &[Window],
        size: usize,
        state: &LedgerState,
    ) -> Result<Option<VectorLedger>> {
        let prefix = state.stored.len();
        if prefix > vectors.len() {
            return Ok(None);
        }
        // A removed key that is appended again is overwritten by its upsert.
        let appended: HashSet<(VectorKind, &str)> = vectors[prefix..]
            .iter()
            .map(|record| (record.kind, record.id.as_str()))
            .collect();
        let deletes: Vec<String> = state
            .removed
            .iter()
            .filter(|(kind, id)| !appended.contains(&(*kind, id.as_str())))
            .map(|(kind, id)| client::point_id(*kind, id))
            .collect();
        let mut stored = Vec::with_capacity(vectors.len());
        let mut moved_windows = Vec::new();
        for (index, point) in state.stored.iter().enumerate() {
            let window = client::stored_window(&windows[index]);
            if point.window != Some(window) {
                let record = &vectors[index];
                moved_windows.push((client::point_id(record.kind, &record.id), window));
            }
            stored.push(StoredPoint {
                ord: point.ord,
                window: Some(window),
            });
        }
        let first = state.stored.last().map_or(0, |point| point.ord + 1);
        let mut upserts = Vec::with_capacity(vectors.len() - prefix);
        for (offset, record) in vectors[prefix..].iter().enumerate() {
            let ord = first + offset as u64;
            let window = client::stored_window(&windows[prefix + offset]);
            upserts.push((record.clone(), ord, window));
            stored.push(StoredPoint {
                ord,
                window: Some(window),
            });
        }
        let count = state.count - state.removed.len() as u64 + upserts.len() as u64;
        if deletes.is_empty() && upserts.is_empty() && moved_windows.is_empty() {
            return Ok(Some(VectorLedger::known(stored, count)));
        }
        let request = client::ApplyRequest {
            expect_count: Some(state.count),
            size,
            deletes,
            upserts,
            windows: moved_windows,
        };
        if !self.ask(|reply| client::Command::Apply(Box::new(request), reply))? {
            return Ok(None);
        }
        Ok(Some(VectorLedger::known(stored, count)))
    }

    /// Compare the stored payloads with `vectors` and write the difference.
    fn save_all(
        &self,
        vectors: &[VectorRecord],
        windows: &[Window],
        size: usize,
    ) -> Result<VectorLedger> {
        let states = self.ask(client::Command::States)?;
        let existing: HashMap<(VectorKind, &str), &client::PointState> = states
            .iter()
            .map(|state| ((state.kind, state.id.as_str()), state))
            .collect();
        let desired: HashSet<(VectorKind, &str)> = vectors
            .iter()
            .map(|record| (record.kind, record.id.as_str()))
            .collect();
        let current: Vec<Option<u64>> = vectors
            .iter()
            .map(|record| {
                existing
                    .get(&(record.kind, record.id.as_str()))
                    .filter(|state| {
                        state.hash.as_deref() == Some(client::vector_hash(record).as_str())
                    })
                    .map(|state| state.ord)
            })
            .collect();
        let ords = ordinals::assign(&current);
        let mut upserts = Vec::new();
        let mut moved_windows = Vec::new();
        let mut stored = Vec::with_capacity(vectors.len());
        for (index, record) in vectors.iter().enumerate() {
            let window = client::stored_window(&windows[index]);
            let ord = ords[index];
            if current[index] == Some(ord) {
                let state = existing[&(record.kind, record.id.as_str())];
                if state.window != Some(window) {
                    moved_windows.push((state.uuid.clone(), window));
                }
            } else {
                upserts.push((record.clone(), ord, window));
            }
            stored.push(StoredPoint {
                ord,
                window: Some(window),
            });
        }
        let deletes: Vec<String> = states
            .iter()
            .filter(|state| !desired.contains(&(state.kind, state.id.as_str())))
            .map(|state| state.uuid.clone())
            .collect();
        if !deletes.is_empty() || !upserts.is_empty() || !moved_windows.is_empty() {
            let request = client::ApplyRequest {
                expect_count: None,
                size,
                deletes,
                upserts,
                windows: moved_windows,
            };
            self.ask(|reply| client::Command::Apply(Box::new(request), reply))?;
        }
        Ok(VectorLedger::known(stored, vectors.len() as u64))
    }

    /// Write the windows of the listed points that are stored, without their
    /// vectors; returns the number of points updated.
    pub(super) fn sync_windows(
        &self,
        entries: Vec<(
            crate::store::records::VectorKind,
            String,
            crate::store::records::Window,
        )>,
    ) -> Result<usize> {
        self.ask(|reply| client::Command::SyncWindows(entries, reply))
    }

    /// Check that the collection belongs to the workspace `owner` and record
    /// it when the collection has no owner; `false` when it does not exist.
    ///
    /// `fresh` is true when `meta.json` did not name the collection before.
    pub(super) fn claim(&self, owner: &str, fresh: bool) -> Result<bool> {
        let request = client::ClaimRequest {
            owner: owner.to_string(),
            fresh,
        };
        self.ask(|reply| client::Command::Claim(request, reply))
    }

    /// Drop the collection; `true` when it existed.
    pub(super) fn delete(&self) -> Result<bool> {
        self.ask(client::Command::Delete)
    }

    fn send(&self, command: client::Command) -> Result<()> {
        let guard = self
            .tx
            .lock()
            .map_err(|_| Error::Message("Qdrant store lock poisoned".into()))?;
        guard
            .send(command)
            .map_err(|_| Error::Message("Qdrant store thread stopped".into()))
    }

    fn ask<T>(&self, build: impl FnOnce(Sender<Result<T>>) -> client::Command) -> Result<T> {
        let (reply, response) = mpsc::channel();
        self.send(build(reply))?;
        response
            .recv()
            .map_err(|_| Error::Message("Qdrant store thread stopped".into()))?
    }
}

impl Drop for QdrantStore {
    fn drop(&mut self) {
        if let Ok(tx) = self.tx.lock() {
            let _ = tx.send(client::Command::Shutdown);
        }
        if let Some(handle) = self.thread.lock().ok().and_then(|mut guard| guard.take()) {
            let _ = crate::blocking::off_worker(|| handle.join());
        }
    }
}

/// The common dimension of `vectors`, checked against the configured one;
/// `None` without vectors.
fn vector_size(vectors: &[VectorRecord], dimension: Option<usize>) -> Result<Option<usize>> {
    let Some(size) = vectors.first().map(|record| record.vector.len()) else {
        return Ok(None);
    };
    if let Some(expected) = dimension {
        if size != expected {
            return Err(Error::Message(format!(
                "qdrant: workspace vectors have dimension {size}, collection expects {expected}"
            )));
        }
    }
    if vectors.iter().any(|record| record.vector.len() != size) {
        return Err(Error::Message(
            "qdrant: workspace vectors have mixed dimensions".into(),
        ));
    }
    Ok(Some(size))
}

fn validate_prefix(prefix: &str) -> Result<()> {
    if prefix.is_empty()
        || prefix.len() > 64
        || !prefix
            .chars()
            .next()
            .is_some_and(|character| character.is_ascii_alphanumeric())
        || !prefix.chars().all(|character| {
            character.is_ascii_alphanumeric() || character == '_' || character == '-'
        })
    {
        return Err(Error::Message(format!(
            "vector collection prefix must match [A-Za-z0-9][A-Za-z0-9_-]{{0,63}}: {prefix:?}"
        )));
    }
    Ok(())
}

fn validate_collection(collection: &str) -> Result<()> {
    if collection.is_empty()
        || collection.len() > 255
        || !collection
            .chars()
            .next()
            .is_some_and(|character| character.is_ascii_alphanumeric())
        || !collection.chars().all(|character| {
            character.is_ascii_alphanumeric() || character == '_' || character == '-'
        })
    {
        return Err(Error::Message(format!(
            "invalid Qdrant collection name {collection:?}: use [A-Za-z0-9_-], start with a letter or digit, at most 255 characters"
        )));
    }
    Ok(())
}

impl Workspace {
    /// Drop the Qdrant collection of a workspace.
    ///
    /// The caller names the collection because a workspace that never saved
    /// vectors has none; the name is stored in the workspace metadata.
    ///
    /// # Errors
    ///
    /// Invalid configuration and Qdrant failures.
    pub fn delete_vector_collection(config: &VectorStoreConfig, collection: &str) -> Result<bool> {
        QdrantStore::connect(config, collection)?.delete()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collection_name_is_safe_and_stable() {
        let config = VectorStoreConfig::new("http://127.0.0.1:6333");
        assert_eq!(config.collection_name("legal").unwrap(), "rustrag_legal");
        assert_eq!(
            config.collection_name("my ws/2026").unwrap(),
            "rustrag_my_ws_2026"
        );
        assert_eq!(config.collection_name("").unwrap(), "rustrag_workspace");
        assert_eq!(config.collection_name("_x").unwrap(), "rustrag_w_x");
    }

    #[test]
    fn explicit_collection_is_validated() {
        let config =
            VectorStoreConfig::new("http://127.0.0.1:6333").with_collection("legal_vectors");
        assert_eq!(config.collection_name("ignored").unwrap(), "legal_vectors");
        let bad = VectorStoreConfig::new("http://127.0.0.1:6333").with_collection("bad name");
        assert!(bad.collection_name("legal").is_err());
    }

    #[test]
    fn debug_hides_the_api_key() {
        let config = VectorStoreConfig::new("http://host:6333").with_api_key(Some("secret".into()));
        let debug = format!("{config:?}");
        assert!(!debug.contains("secret"));
        assert!(debug.contains("***"));
    }

    #[test]
    fn ann_is_opt_in_and_bounded() {
        let exact = VectorStoreConfig::new("http://127.0.0.1:6333");
        assert!(!exact.ann);
        assert_eq!(exact.ann_limit, DEFAULT_ANN_LIMIT);
        let ann = exact.clone().with_ann(true).with_ann_limit(8);
        assert!(ann.ann);
        assert_eq!(ann.ann_limit, 8);
        assert!(format!("{ann:?}").contains("ann_limit: 8"));
    }
}
