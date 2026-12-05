//! Neo4j graph storage.
//!
//! The workspace graph lives in Neo4j as canonical entity nodes with edges
//! between them, plus one occurrence node per stored entity record:
//!
//! ```text
//! (:RustRagEntity {workspace, name})
//! (:RustRagEntityOccurrence {workspace, ord, name, document_id, …})
//!     -[:RUSTRAG_INSTANCE_OF]-> (:RustRagEntity)
//! (:RustRagEntity {name: src})-[:RUSTRAG_REL {workspace, ord, …}]->(:RustRagEntity {name: tgt})
//! ```
//!
//! Canonical nodes give the graph its topology; occurrences keep every
//! per-chunk record (window, description, source ids) that the file/PostgreSQL
//! store would have kept. Relations are edges in insertion order. A relation
//! whose endpoint has no entity record still gets a canonical node, so no edge
//! is silently dropped.
//!
//! `load_visible` filters occurrences and edges by the stored validity window in
//! Cypher, so a date-filtered workspace view does not transfer the whole graph.
//!
//! `save` reconciles the workspace graph: it reads the stored occurrence and
//! relation keys, then deletes removed rows, creates new ones and moves rows
//! whose insertion order changed, all in one transactional HTTP request. An
//! unchanged save issues no mutating request. A graph written before the `key`
//! field existed has no keys and is rewritten once, which also records them.
//! A failed statement rolls the whole transaction back.
//!
//! Credentials come from `RUSTRAG_NEO4J_USER`/`RUSTRAG_NEO4J_PASSWORD` on the CLI
//! path. A URL containing `user:password@` is rejected before connecting, and
//! the password never appears in `Debug`, locations or error messages.

mod client;

use std::sync::mpsc::{self, Sender};
use std::sync::Mutex;
use std::thread::JoinHandle;

use serde::{Deserialize, Serialize};

use crate::edition::Date;
use crate::error::{Error, Result};
use crate::store::records::{StoredEntity, StoredRelation};

/// Which engine keeps the workspace graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GraphStoreKind {
    /// Neo4j over the HTTP transactional endpoint.
    #[default]
    Neo4j,
    /// PostgreSQL tables.
    Postgres,
}

/// Where to keep the workspace graph.
#[derive(Clone, Serialize, Deserialize)]
pub struct GraphStoreConfig {
    /// Engine that keeps the graph.
    #[serde(default)]
    pub kind: GraphStoreKind,
    /// Neo4j HTTP endpoint (`http://host:7474`) or a PostgreSQL URL.
    pub url: String,
    /// User name for HTTP Basic authentication.
    #[serde(skip_serializing)]
    pub user: Option<String>,
    /// Password for HTTP Basic authentication.
    #[serde(skip_serializing)]
    pub password: Option<String>,
    /// Neo4j database name.
    pub database: String,
}

impl std::fmt::Debug for GraphStoreConfig {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GraphStoreConfig")
            .field("url", &self.url)
            .field("user", &self.user)
            .field("password", &self.password.as_ref().map(|_| "***"))
            .field("database", &self.database)
            .finish()
    }
}

impl GraphStoreConfig {
    /// Graph store for `url`; the engine follows the URL scheme.
    pub fn new(url: impl Into<String>) -> Self {
        let url = url.into();
        let kind = if url.starts_with("postgres://") || url.starts_with("postgresql://") {
            GraphStoreKind::Postgres
        } else {
            GraphStoreKind::Neo4j
        };
        Self {
            kind,
            url,
            user: None,
            password: None,
            database: "neo4j".to_string(),
        }
    }

    /// Force an engine instead of inferring it from the URL.
    pub fn with_kind(mut self, kind: GraphStoreKind) -> Self {
        self.kind = kind;
        self
    }

    /// Set HTTP Basic credentials.
    pub fn with_credentials(mut self, user: Option<String>, password: Option<String>) -> Self {
        self.user = user.filter(|value| !value.is_empty());
        self.password = password.filter(|value| !value.is_empty());
        self
    }

    /// Replace the database name.
    pub fn with_database(mut self, database: impl Into<String>) -> Self {
        self.database = database.into();
        self
    }

    /// Check the URL, credentials and database name before connecting.
    ///
    /// # Errors
    ///
    /// A URL that does not match the engine, credentials in a Neo4j URL, a
    /// password without a user, or an unsafe database name.
    pub fn validate(&self) -> Result<()> {
        if self.kind == GraphStoreKind::Postgres {
            if !self.url.starts_with("postgres://") && !self.url.starts_with("postgresql://") {
                return Err(Error::Message(
                    "PostgreSQL graph store URL must start with postgres:// or postgresql://"
                        .into(),
                ));
            }
            return Ok(());
        }
        if !self.url.starts_with("http://") && !self.url.starts_with("https://") {
            return Err(Error::Message(
                "graph store URL must start with http:// or https://".into(),
            ));
        }
        if self.url.contains("://")
            && self.url.split("://").nth(1).is_some_and(|rest| {
                rest.split(['/', '?'])
                    .next()
                    .is_some_and(|authority| authority.contains('@'))
            })
        {
            return Err(Error::Message(
                "graph store URL must not contain user:password@; use \
                 RUSTRAG_NEO4J_USER and RUSTRAG_NEO4J_PASSWORD"
                    .into(),
            ));
        }
        if self.user.is_none() && self.password.is_some() {
            return Err(Error::Message(
                "RUSTRAG_NEO4J_PASSWORD requires RUSTRAG_NEO4J_USER".into(),
            ));
        }
        if self.database.is_empty()
            || self.database.len() > 64
            || !self.database.chars().all(|character| {
                character.is_ascii_alphanumeric() || character == '_' || character == '-'
            })
        {
            return Err(Error::Message(format!(
                "invalid Neo4j database name {:?}: use letters, digits, `_` or `-`",
                self.database
            )));
        }
        Ok(())
    }
}

/// A workspace's connection to Neo4j.
pub(super) struct Neo4jStore {
    workspace: String,
    location: String,
    tx: Mutex<Sender<client::Command>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Neo4jStore {
    /// Start the writer thread for `workspace`.
    pub(super) fn connect(config: &GraphStoreConfig, workspace: &str) -> Result<Self> {
        config.validate()?;
        if workspace.is_empty() {
            return Err(Error::Message(
                "graph workspace key must not be empty".into(),
            ));
        }
        let (tx, rx) = mpsc::channel();
        let thread = client::spawn(config, workspace, rx)?;
        Ok(Self {
            workspace: workspace.to_string(),
            location: format!("{}#{}", client::redact_url(&config.url), workspace),
            tx: Mutex::new(tx),
            thread: Mutex::new(Some(thread)),
        })
    }

    /// Workspace key stored in the graph.
    pub(super) fn workspace_key(&self) -> &str {
        &self.workspace
    }

    /// Human-readable, credential-free location.
    pub(super) fn location(&self) -> &str {
        &self.location
    }

    /// Read every entity record and relation, in insertion order.
    pub(super) fn load(&self) -> Result<(Vec<StoredEntity>, Vec<StoredRelation>)> {
        self.ask(client::Command::Load)
    }

    /// Read the entity records and relations in force on `as_of`.
    pub(super) fn load_visible(
        &self,
        as_of: Date,
    ) -> Result<(Vec<StoredEntity>, Vec<StoredRelation>)> {
        self.ask(|reply| client::Command::LoadVisible(as_of, reply))
    }

    /// Replace the whole workspace graph.
    pub(super) fn save(
        &self,
        entities: &[StoredEntity],
        relations: &[StoredRelation],
    ) -> Result<()> {
        let entities = entities.to_vec();
        let relations = relations.to_vec();
        self.ask(|reply| client::Command::Save(entities, relations, reply))
    }

    /// Remove every entity occurrence, canonical node and edge.
    pub(super) fn delete(&self) -> Result<()> {
        self.ask(client::Command::Delete)
    }

    fn send(&self, command: client::Command) -> Result<()> {
        let guard = self
            .tx
            .lock()
            .map_err(|_| Error::Message("Neo4j store lock poisoned".into()))?;
        guard
            .send(command)
            .map_err(|_| Error::Message("Neo4j store thread stopped".into()))
    }

    fn ask<T>(&self, build: impl FnOnce(Sender<Result<T>>) -> client::Command) -> Result<T> {
        let (reply, response) = mpsc::channel();
        self.send(build(reply))?;
        response
            .recv()
            .map_err(|_| Error::Message("Neo4j store thread stopped".into()))?
    }
}

impl Drop for Neo4jStore {
    fn drop(&mut self) {
        if let Ok(tx) = self.tx.lock() {
            let _ = tx.send(client::Command::Shutdown);
        }
        if let Some(handle) = self.thread.lock().ok().and_then(|mut guard| guard.take()) {
            let _ = crate::blocking::off_worker(|| handle.join());
        }
    }
}

impl crate::store::workspace::Workspace {
    /// Remove a workspace graph from Neo4j.
    ///
    /// `workspace` is the key stored in the metadata (`graph_workspace`), not a
    /// path.
    ///
    /// # Errors
    ///
    /// Invalid configuration and Neo4j failures.
    pub fn delete_graph(config: &GraphStoreConfig, workspace: &str) -> Result<()> {
        Neo4jStore::connect(config, workspace)?.delete()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_validates_urls_and_credentials() {
        assert!(GraphStoreConfig::new("http://127.0.0.1:7474")
            .validate()
            .is_ok());
        assert!(GraphStoreConfig::new("bolt://127.0.0.1:7687")
            .validate()
            .is_err());
        assert!(GraphStoreConfig::new("http://user:pass@127.0.0.1:7474")
            .validate()
            .is_err());
        assert!(GraphStoreConfig::new("http://host:7474")
            .with_credentials(None, Some("secret".into()))
            .validate()
            .is_err());
        assert!(GraphStoreConfig::new("http://host:7474")
            .with_database("bad/name")
            .validate()
            .is_err());
    }

    #[test]
    fn debug_hides_the_password() {
        let config = GraphStoreConfig::new("http://host:7474")
            .with_credentials(Some("neo4j".into()), Some("secret".into()));
        let debug = format!("{config:?}");
        assert!(!debug.contains("secret"));
        assert!(debug.contains("***"));
    }
}
