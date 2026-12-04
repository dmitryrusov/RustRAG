//! A directory of named workspaces, or a PostgreSQL database of them.
//!
//! The server exposes one workspace per name; the registry maps a safe name to
//! a subdirectory (file backend) or to the `workspace` column of the `rustrag_*`
//! tables. Names are case-sensitive and limited to ASCII letters, digits, `_`
//! and `-`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use serde::Serialize;

use crate::edition::Date;
use crate::error::{Error, Result};
use crate::store::neo4j::GraphStoreConfig;
use crate::store::qdrant::VectorStoreConfig;
use crate::store::workspace::{Workspace, WorkspaceInfo};
use crate::store::StoreConfigs;

/// One entry of `GET /workspaces`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct WorkspaceSummary {
    /// Workspace name (directory name).
    pub name: String,
    /// Counts and date range.
    pub info: WorkspaceInfo,
}

/// Root directory containing named workspace directories, or a PostgreSQL
/// store shared by named workspaces.
#[derive(Clone, Debug)]
pub struct WorkspaceRegistry {
    root: PathBuf,
    store_url: Option<String>,
    vectors: Option<VectorStoreConfig>,
    graph: Option<GraphStoreConfig>,
    /// ANN candidate limit for query-only opens; `None` keeps the exact path.
    ann: Option<usize>,
    /// Workspaces opened so far, shared by clones.
    opens: Arc<AtomicU64>,
}

impl WorkspaceRegistry {
    /// Open or create the registry root (file backend).
    ///
    /// # Errors
    ///
    /// I/O failures.
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        fs::create_dir_all(&root)?;
        Ok(Self {
            root,
            store_url: None,
            vectors: None,
            graph: None,
            ann: None,
            opens: Arc::default(),
        })
    }

    /// Use a PostgreSQL database instead of a directory.
    ///
    /// `root` is only informational (the WebUI reports it as the working
    /// directory); no directory is created. The database is contacted lazily by
    /// the first workspace operation.
    pub fn postgres(root: impl AsRef<Path>, url: impl Into<String>) -> Self {
        Self {
            root: root.as_ref().to_path_buf(),
            store_url: Some(url.into()),
            vectors: None,
            graph: None,
            ann: None,
            opens: Arc::default(),
        }
    }

    /// Keep embeddings in Qdrant for every workspace of this registry.
    #[must_use]
    pub fn with_vectors(mut self, config: VectorStoreConfig) -> Self {
        self.vectors = Some(config);
        self
    }

    /// Use approximate Qdrant candidates for queries of this registry.
    ///
    /// The cached workspace handles and every write still use the exact
    /// configuration: only [`WorkspaceRegistry::open_ann`] and
    /// [`WorkspaceRegistry::open_ann_visible`] defer the vector load.
    #[must_use]
    pub fn with_vector_ann(mut self, limit: usize) -> Self {
        self.ann = Some(limit.max(1));
        self
    }

    /// Candidate limit when queries should use the approximate path.
    pub fn ann_limit(&self) -> Option<usize> {
        self.ann
    }

    /// True when workspaces open without their vectors and cannot be saved.
    ///
    /// `--vector-ann` only defers the vector transfer when a vector store is
    /// configured; without one the workspaces open normally.
    pub fn query_only(&self) -> bool {
        self.ann.is_some() && self.vectors.is_some()
    }

    /// Keep the graph in Neo4j for every workspace of this registry.
    #[must_use]
    pub fn with_graph(mut self, config: GraphStoreConfig) -> Self {
        self.graph = Some(config);
        self
    }

    /// Existing workspaces opened through this registry and its clones
    /// (`open`, `open_visible`, `open_ann`, `open_ann_visible`).
    ///
    /// Every open reads a corpus-sized record set, so this is the cost the
    /// server's caches are checked against.
    pub fn opened(&self) -> u64 {
        self.opens.load(Ordering::Relaxed)
    }

    fn count_open(&self) {
        self.opens.fetch_add(1, Ordering::Relaxed);
    }

    fn stores(&self) -> StoreConfigs<'_> {
        StoreConfigs {
            vectors: self.vectors.as_ref(),
            graph: self.graph.as_ref(),
        }
    }

    /// Registry root (file backend) or the informational root (PostgreSQL).
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// PostgreSQL connection URL, when this registry uses one.
    pub fn store_url(&self) -> Option<&str> {
        self.store_url.as_deref()
    }

    /// True when workspaces live in PostgreSQL.
    pub fn is_postgres(&self) -> bool {
        self.store_url.is_some()
    }

    /// Absolute directory of a named workspace.
    ///
    /// # Errors
    ///
    /// Invalid names are rejected before touching the filesystem. This method
    /// is file-only; a PostgreSQL registry has no per-workspace directory.
    pub fn path(&self, name: &str) -> Result<PathBuf> {
        validate_name(name)?;
        if self.is_postgres() {
            return Err(Error::Message(
                "a PostgreSQL registry has no workspace directory".into(),
            ));
        }
        Ok(self.root.join(name))
    }

    /// Names of existing workspaces, sorted.
    ///
    /// Only directories with a `meta.json` are listed in file mode, so
    /// unrelated folders in the root are ignored.
    ///
    /// # Errors
    ///
    /// I/O or database failures.
    pub fn names(&self) -> Result<Vec<String>> {
        if let Some(url) = &self.store_url {
            return Workspace::postgres_names(url);
        }
        let mut names = Vec::new();
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            if !entry.file_type()?.is_dir() {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                continue;
            };
            if validate_name(&name).is_ok() && entry.path().join("meta.json").exists() {
                names.push(name);
            }
        }
        names.sort();
        Ok(names)
    }

    /// Open or create a named workspace.
    ///
    /// # Errors
    ///
    /// Invalid name, I/O, format or database failures.
    pub fn open_or_create(&self, name: &str) -> Result<Workspace> {
        if let Some(url) = &self.store_url {
            return Workspace::open_or_create_postgres_with_stores(url, name, self.stores());
        }
        let path = self.path(name)?;
        Workspace::open_or_create_with_stores(path, self.stores())
    }

    /// Open an existing named workspace.
    ///
    /// # Errors
    ///
    /// Invalid name, missing workspace, I/O, format or database failures.
    pub fn open(&self, name: &str) -> Result<Workspace> {
        self.count_open();
        if let Some(url) = &self.store_url {
            return Workspace::open_postgres_with_stores(url, name, self.stores());
        }
        Workspace::open_with_stores(self.path(name)?, self.stores())
    }

    /// Open a read-only view of the records in force on `as_of`.
    ///
    /// A PostgreSQL registry filters documents, chunks, graph records and
    /// vectors in the store, so only the edition in force is loaded. A file
    /// registry has no index to push the filter into and returns the normal
    /// workspace; retrieval still filters it by date in memory.
    ///
    /// # Errors
    ///
    /// Invalid name, missing workspace, I/O, format, external-store or database
    /// failures.
    pub fn open_visible(&self, name: &str, as_of: Date) -> Result<Workspace> {
        self.count_open();
        if let Some(url) = &self.store_url {
            return Workspace::open_postgres_visible_with_stores(url, name, as_of, self.stores());
        }
        Workspace::open_with_stores(self.path(name)?, self.stores())
    }

    /// Open a workspace for an approximate Qdrant query.
    ///
    /// Behaves like [`WorkspaceRegistry::open`] except that the vector list is
    /// not scrolled: the query must build its snapshot with
    /// [`Workspace::ann_snapshot`]. When [`WorkspaceRegistry::with_vector_ann`]
    /// was not called, this is exactly `open`.
    ///
    /// # Errors
    ///
    /// Same as [`WorkspaceRegistry::open`].
    pub fn open_ann(&self, name: &str) -> Result<Workspace> {
        let Some(limit) = self.ann else {
            return self.open(name);
        };
        self.count_open();
        let vectors = self
            .vectors
            .clone()
            .map(|config| config.with_ann(true).with_ann_limit(limit));
        let stores = StoreConfigs {
            vectors: vectors.as_ref(),
            graph: self.graph.as_ref(),
        };
        if let Some(url) = &self.store_url {
            return Workspace::open_postgres_with_stores(url, name, stores);
        }
        Workspace::open_with_stores(self.path(name)?, stores)
    }

    /// Open a date-filtered view for an approximate Qdrant query.
    ///
    /// The records are filtered by the backend exactly like
    /// [`WorkspaceRegistry::open_visible`]; only the vector transfer is
    /// deferred to [`Workspace::ann_snapshot`].
    ///
    /// # Errors
    ///
    /// Same as [`WorkspaceRegistry::open_visible`].
    pub fn open_ann_visible(&self, name: &str, as_of: Date) -> Result<Workspace> {
        let Some(limit) = self.ann else {
            return self.open_visible(name, as_of);
        };
        self.count_open();
        let vectors = self
            .vectors
            .clone()
            .map(|config| config.with_ann(true).with_ann_limit(limit));
        let stores = StoreConfigs {
            vectors: vectors.as_ref(),
            graph: self.graph.as_ref(),
        };
        if let Some(url) = &self.store_url {
            return Workspace::open_postgres_visible_with_stores(url, name, as_of, stores);
        }
        Workspace::open_with_stores(self.path(name)?, stores)
    }

    /// Create a new workspace; an existing name is an error.
    ///
    /// # Errors
    ///
    /// Invalid name, duplicate name, I/O or database failures.
    pub fn create(&self, name: &str) -> Result<Workspace> {
        if let Some(url) = &self.store_url {
            return Workspace::create_postgres_with_stores(url, name, self.stores());
        }
        let path = self.path(name)?;
        if path.join("meta.json").exists() {
            return Err(Error::Message(format!("workspace already exists: {name}")));
        }
        Workspace::create_with_stores(&path, self.stores())
    }

    /// Remove a named workspace, its external Qdrant collection and Neo4j graph.
    ///
    /// File workspaces are removed recursively. External stores are dropped
    /// before the records; a workspace that names a store but is removed without
    /// its configuration fails before anything is touched. Returns `true` when
    /// the workspace existed.
    ///
    /// # Errors
    ///
    /// Invalid name, missing external-store configuration, I/O, database or
    /// external-store failures.
    pub fn remove(&self, name: &str) -> Result<bool> {
        let report = if let Some(url) = &self.store_url {
            Workspace::delete_postgres_with_stores(url, name, self.stores())?
        } else {
            Workspace::delete_with_stores(self.path(name)?, self.stores())?
        };
        Ok(report.removed)
    }

    /// Counts and date range of one workspace.
    ///
    /// A workspace saved by this version answers from its metadata (the
    /// `rustrag_workspace` row or `meta.json`); one without counters falls back to
    /// opening the records. This is what keeps `workspace list` and
    /// `GET /workspaces` from loading every vector and graph record just to
    /// print counts.
    ///
    /// # Errors
    ///
    /// Invalid name, missing workspace, I/O, format, external-store or database
    /// failures.
    pub fn info(&self, name: &str) -> Result<WorkspaceInfo> {
        if let Some(url) = &self.store_url {
            if let Some(info) = Workspace::postgres_info(url, name)? {
                return Ok(info);
            }
            return Ok(self.open(name)?.info());
        }
        let path = self.path(name)?;
        if let Some(info) = Workspace::file_info(&path)? {
            return Ok(info);
        }
        Ok(Workspace::open_with_stores(path, self.stores())?.info())
    }

    /// A value that changes whenever any process saves the workspace.
    ///
    /// A file workspace reads `meta.json`; a PostgreSQL workspace reads the time
    /// of the last save. Nothing else is read, so a server that caches records
    /// can poll it.
    ///
    /// # Errors
    ///
    /// Invalid name, missing workspace, I/O or database failures.
    pub fn stamp(&self, name: &str) -> Result<String> {
        if let Some(url) = &self.store_url {
            return Workspace::postgres_stamp(url, name);
        }
        Workspace::file_stamp(self.path(name)?)
    }

    /// Counts for every workspace.
    ///
    /// # Errors
    ///
    /// Propagates listing or workspace-open failures.
    pub fn list(&self) -> Result<Vec<WorkspaceSummary>> {
        let mut out = Vec::new();
        for name in self.names()? {
            let info = self.info(&name).map_err(|error| {
                Error::Message(format!("cannot open workspace {name}: {error}"))
            })?;
            out.push(WorkspaceSummary { name, info });
        }
        Ok(out)
    }
}

/// Validate a workspace name.
///
/// # Errors
///
/// Empty names, names longer than 64 characters, and anything outside
/// `[A-Za-z0-9_-]` are rejected. This is what prevents `../` traversal.
pub fn validate_name(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 64 {
        return Err(Error::Message(format!(
            "workspace name must be 1..64 characters: {name:?}"
        )));
    }
    if !name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(Error::Message(format!(
            "workspace name may contain only letters, digits, `_` and `-`: {name:?}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_reject_traversal_and_empty_values() {
        assert!(validate_name("legal").is_ok());
        assert!(validate_name("legal-2026_v1").is_ok());
        assert!(validate_name("../etc").is_err());
        assert!(validate_name("a/b").is_err());
        assert!(validate_name("").is_err());
        assert!(validate_name(&"a".repeat(65)).is_err());
    }

    #[test]
    fn postgres_registry_has_no_path() {
        let registry = WorkspaceRegistry::postgres(".", "postgres://host/db");
        assert!(registry.is_postgres());
        assert!(registry.path("legal").is_err());
        let registry = registry.with_vectors(crate::store::VectorStoreConfig::new(
            "http://127.0.0.1:6333",
        ));
        assert!(registry.path("legal").is_err());
    }
}
