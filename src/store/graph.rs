//! Graph store selection.
//!
//! A workspace keeps its graph either in Neo4j or in PostgreSQL tables. Both
//! backends store the same records, use the same reconciliation keys and the
//! same delete contract, so nothing above this module knows which one is in
//! use; `meta.json` records the choice as `graph_store`.

use crate::edition::Date;
use crate::error::Result;
use crate::store::neo4j::{GraphStoreConfig, GraphStoreKind, Neo4jStore};
use crate::store::postgres_graph::PgGraphStore;
use crate::store::records::{StoredEntity, StoredRelation};

pub(super) enum GraphStore {
    Neo4j(Neo4jStore),
    Postgres(PgGraphStore),
}

impl GraphStore {
    /// Connect to the configured engine for `workspace`.
    pub(super) fn connect(config: &GraphStoreConfig, workspace: &str) -> Result<Self> {
        config.validate()?;
        match config.kind {
            GraphStoreKind::Neo4j => Ok(Self::Neo4j(Neo4jStore::connect(config, workspace)?)),
            GraphStoreKind::Postgres => Ok(Self::Postgres(PgGraphStore::connect(
                &config.url,
                workspace,
            )?)),
        }
    }

    /// Metadata marker: `neo4j` or `postgres`.
    pub(super) fn kind(&self) -> &'static str {
        match self {
            Self::Neo4j(_) => "neo4j",
            Self::Postgres(_) => "postgres",
        }
    }

    /// Human-readable, credential-free location.
    pub(super) fn location(&self) -> &str {
        match self {
            Self::Neo4j(store) => store.location(),
            Self::Postgres(store) => store.location(),
        }
    }

    /// Workspace key stored in the graph.
    pub(super) fn workspace_key(&self) -> &str {
        match self {
            Self::Neo4j(store) => store.workspace_key(),
            Self::Postgres(store) => store.workspace_key(),
        }
    }

    /// Read every entity record and relation.
    pub(super) fn load(&self) -> Result<(Vec<StoredEntity>, Vec<StoredRelation>)> {
        match self {
            Self::Neo4j(store) => store.load(),
            Self::Postgres(store) => store.load(),
        }
    }

    /// Read the records in force on `as_of`.
    pub(super) fn load_visible(
        &self,
        as_of: Date,
    ) -> Result<(Vec<StoredEntity>, Vec<StoredRelation>)> {
        match self {
            Self::Neo4j(store) => store.load_visible(as_of),
            Self::Postgres(store) => store.load_visible(as_of),
        }
    }

    /// Reconcile the workspace graph.
    pub(super) fn save(
        &self,
        entities: &[StoredEntity],
        relations: &[StoredRelation],
    ) -> Result<()> {
        match self {
            Self::Neo4j(store) => store.save(entities, relations),
            Self::Postgres(store) => store.save(entities, relations),
        }
    }

    /// Remove every row of the workspace graph.
    pub(super) fn delete(&self) -> Result<()> {
        match self {
            Self::Neo4j(store) => store.delete(),
            Self::Postgres(store) => store.delete(),
        }
    }
}

impl crate::store::workspace::Workspace {
    /// Remove a workspace graph from the configured engine.
    ///
    /// `workspace` is the key stored in the metadata (`graph_workspace`), not a
    /// path.
    ///
    /// # Errors
    ///
    /// Invalid configuration and store failures.
    pub fn delete_graph_with(config: &GraphStoreConfig, workspace: &str) -> Result<()> {
        GraphStore::connect(config, workspace)?.delete()
    }
}
