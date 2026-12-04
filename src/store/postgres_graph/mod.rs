//! PostgreSQL graph storage.
//!
//! The workspace graph is three tables instead of a graph database:
//!
//! | Table | Content |
//! |---|---|
//! | `rustrag_graph_entity` | canonical names (entity records and endpoints) |
//! | `rustrag_graph_occurrence` | one row per stored entity record |
//! | `rustrag_graph_relation` | one row per stored relation |
//!
//! This is exactly the access pattern the engine needs: the graph is read and
//! written by key, never traversed deeply. `save` reads the stored keys and
//! `ord`, then inserts, deletes and moves only the difference, so an unchanged
//! save sends no mutating statement. All writes of one save share a transaction.
//!
//! Rows are keyed by [`graph_keys`], the same keys the Neo4j store uses, so a
//! workspace can be migrated between the two stores without rewriting records.
//!
//! The worker owns a current-thread Tokio runtime on a dedicated thread: the
//! caller may be synchronous (CLI) or inside an async runtime (an axum handler),
//! and neither can build a nested runtime.

use std::sync::mpsc::{self, Sender};
use std::sync::Mutex;
use std::thread::JoinHandle;

use crate::edition::Date;
use crate::error::{Error, Result};
use crate::store::records::{StoredEntity, StoredRelation};

mod sql;

/// Ranked incident relations and the node degrees of their ends.
pub(super) type RankedIncident = (Vec<StoredRelation>, Vec<(String, usize)>);

enum Command {
    Load(Sender<Result<(Vec<StoredEntity>, Vec<StoredRelation>)>>),
    LoadVisible(
        Date,
        Sender<Result<(Vec<StoredEntity>, Vec<StoredRelation>)>>,
    ),
    /// Entity occurrences of the named entities only.
    LoadNames(Vec<String>, Option<Date>, Sender<Result<Vec<StoredEntity>>>),
    /// Relations with an endpoint among the named entities.
    LoadIncident(
        Vec<String>,
        Option<Date>,
        Sender<Result<Vec<StoredRelation>>>,
    ),
    /// Relations between the listed endpoint pairs, in either direction.
    LoadPairs(
        Vec<(String, String)>,
        Option<Date>,
        Sender<Result<Vec<StoredRelation>>>,
    ),
    /// Incident edges ranked like retrieval, with the degrees used.
    LoadRanked(Vec<String>, Option<Date>, Sender<Result<RankedIncident>>),
    /// Distinct-neighbour counts (node degrees) of the named entities.
    LoadDegrees(
        Vec<String>,
        Option<Date>,
        Sender<Result<Vec<(String, usize)>>>,
    ),
    /// Entity names in force on a date, best connected first.
    TopNames(usize, Date, Sender<Result<Vec<String>>>),
    /// Entity names in force on a date matching a normalized query and its
    /// words.
    SearchNames(
        String,
        Vec<String>,
        usize,
        Date,
        Sender<Result<Vec<String>>>,
    ),
    /// Distinct entity names in force on a date.
    Labels(Date, Sender<Result<Vec<String>>>),
    Save(Vec<StoredEntity>, Vec<StoredRelation>, Sender<Result<()>>),
    Delete(Sender<Result<()>>),
    Shutdown,
}

/// A workspace's connection to the PostgreSQL graph tables.
pub(super) struct PgGraphStore {
    workspace: String,
    location: String,
    tx: Mutex<Sender<Command>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl PgGraphStore {
    /// Start the writer thread for `workspace`.
    pub(super) fn connect(url: &str, workspace: &str) -> Result<Self> {
        if !url.starts_with("postgres://") && !url.starts_with("postgresql://") {
            return Err(Error::Message(
                "graph store URL must start with postgres:// or postgresql://".into(),
            ));
        }
        if workspace.is_empty() {
            return Err(Error::Message(
                "graph workspace key must not be empty".into(),
            ));
        }
        let (tx, rx) = mpsc::channel();
        let location = format!("{}#{workspace}", sql::redact_url(url));
        let owned_url = url.to_string();
        let key = workspace.to_string();
        let thread = std::thread::Builder::new()
            .name("rustrag-pg-graph".into())
            .spawn(move || sql::worker(owned_url, key, rx))
            .map_err(|error| Error::Message(format!("cannot start graph thread: {error}")))?;
        Ok(Self {
            workspace: workspace.to_string(),
            location,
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
        self.ask(Command::Load)
    }

    /// Read the entity records and relations in force on `as_of`.
    pub(super) fn load_visible(
        &self,
        as_of: Date,
    ) -> Result<(Vec<StoredEntity>, Vec<StoredRelation>)> {
        self.ask(|reply| Command::LoadVisible(as_of, reply))
    }

    /// Read the entity occurrences of `names` only.
    ///
    /// This is the candidate-scoped counterpart of [`load`]: the cost follows
    /// the name list, not the corpus.
    pub(super) fn load_names(
        &self,
        names: &[String],
        as_of: Option<Date>,
    ) -> Result<Vec<StoredEntity>> {
        let names = names.to_vec();
        self.ask(|reply| Command::LoadNames(names, as_of, reply))
    }

    /// Read the relations incident to any of `names`.
    pub(super) fn load_incident(
        &self,
        names: &[String],
        as_of: Option<Date>,
    ) -> Result<Vec<StoredRelation>> {
        let names = names.to_vec();
        self.ask(|reply| Command::LoadIncident(names, as_of, reply))
    }

    /// Read the best-ranked incident relations of `names` and the degrees of
    /// `names` and their neighbours.
    pub(super) fn load_ranked_incident(
        &self,
        names: &[String],
        as_of: Option<Date>,
    ) -> Result<RankedIncident> {
        let names = names.to_vec();
        self.ask(|reply| Command::LoadRanked(names, as_of, reply))
    }

    /// Read the relations between the listed endpoint pairs (either direction).
    pub(super) fn load_pairs(
        &self,
        pairs: &[(String, String)],
        as_of: Option<Date>,
    ) -> Result<Vec<StoredRelation>> {
        let pairs = pairs.to_vec();
        self.ask(|reply| Command::LoadPairs(pairs, as_of, reply))
    }

    /// Read the node degree (distinct neighbours) of each of `names`.
    pub(super) fn load_degrees(
        &self,
        names: &[String],
        as_of: Option<Date>,
    ) -> Result<Vec<(String, usize)>> {
        let names = names.to_vec();
        self.ask(|reply| Command::LoadDegrees(names, as_of, reply))
    }

    /// Entity names in force on `as_of`, by the stored degree.
    pub(super) fn top_names(&self, limit: usize, as_of: Date) -> Result<Vec<String>> {
        self.ask(|reply| Command::TopNames(limit, as_of, reply))
    }

    /// Entity names in force on `as_of` matching a WebUI search.
    pub(super) fn search_names(
        &self,
        query: &str,
        limit: usize,
        as_of: Date,
    ) -> Result<Vec<String>> {
        let query = crate::store::graph_names::normalize(query);
        let tokens = crate::store::graph_names::search_tokens(&query);
        self.ask(|reply| Command::SearchNames(query, tokens, limit, as_of, reply))
    }

    /// Distinct entity names in force on `as_of`.
    pub(super) fn labels(&self, as_of: Date) -> Result<Vec<String>> {
        self.ask(|reply| Command::Labels(as_of, reply))
    }

    /// Reconcile the workspace graph.
    pub(super) fn save(
        &self,
        entities: &[StoredEntity],
        relations: &[StoredRelation],
    ) -> Result<()> {
        let entities = entities.to_vec();
        let relations = relations.to_vec();
        self.ask(|reply| Command::Save(entities, relations, reply))
    }

    /// Remove every canonical name, occurrence and relation.
    pub(super) fn delete(&self) -> Result<()> {
        self.ask(Command::Delete)
    }

    fn send(&self, command: Command) -> Result<()> {
        let guard = self
            .tx
            .lock()
            .map_err(|_| Error::Message("PostgreSQL graph lock poisoned".into()))?;
        guard
            .send(command)
            .map_err(|_| Error::Message("PostgreSQL graph thread stopped".into()))
    }

    fn ask<T>(&self, build: impl FnOnce(Sender<Result<T>>) -> Command) -> Result<T> {
        let (reply, response) = mpsc::channel();
        self.send(build(reply))?;
        response
            .recv()
            .map_err(|_| Error::Message("PostgreSQL graph thread stopped".into()))?
    }
}

impl Drop for PgGraphStore {
    fn drop(&mut self) {
        if let Ok(tx) = self.tx.lock() {
            let _ = tx.send(Command::Shutdown);
        }
        if let Some(handle) = self.thread.lock().ok().and_then(|mut guard| guard.take()) {
            let _ = handle.join();
        }
    }
}

impl crate::store::workspace::Workspace {
    /// Remove a workspace graph from PostgreSQL.
    ///
    /// `workspace` is the key stored in the metadata (`graph_workspace`), not a
    /// path.
    ///
    /// # Errors
    ///
    /// Invalid configuration and PostgreSQL failures.
    pub fn delete_postgres_graph(url: &str, workspace: &str) -> Result<()> {
        PgGraphStore::connect(url, workspace)?.delete()
    }
}
