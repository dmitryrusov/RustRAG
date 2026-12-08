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
//! written by key, never traversed deeply. `save` inserts, deletes and moves
//! only the difference between the records and the stored keys and `ord`, so
//! an unchanged save sends no statement. The store remembers the keys it loaded
//! or saved ([`GraphBaseline`]) and plans against them; it reads every stored
//! key back only when `rustrag_graph_state` shows that another process saved
//! the graph since. All writes of one save share a transaction.
//!
//! Rows are keyed by [`graph_keys`], the same keys the Neo4j store uses, so a
//! workspace can be migrated between the two stores without rewriting records.
//!
//! The worker owns a current-thread Tokio runtime on a dedicated thread: the
//! caller may be synchronous (CLI) or inside an async runtime (an axum handler),
//! and neither can build a nested runtime.

use std::collections::{BTreeSet, HashMap};
use std::sync::mpsc::{self, Sender};
use std::sync::Mutex;
use std::thread::JoinHandle;

use crate::edition::Date;
use crate::error::{Error, Result};
use crate::store::graph_keys::{self, GraphPlan};
use crate::store::records::{StoredEntity, StoredRelation};

mod sql;

/// Ranked incident relations and the node degrees of their ends.
pub(super) type RankedIncident = (Vec<StoredRelation>, Vec<(String, usize)>);

/// Every record, with the stored keys when they were read.
type LoadedGraph = (
    Vec<StoredEntity>,
    Vec<StoredRelation>,
    Option<GraphBaseline>,
);

/// Stored keys and `ord` of the workspace graph as of the last load or save,
/// and the version of `rustrag_graph_state` they belong to.
struct GraphBaseline {
    /// 0 when the graph was never saved by this release: its keys are then
    /// read once more by the first save.
    version: i64,
    entities: HashMap<String, u64>,
    relations: HashMap<String, u64>,
}

impl GraphBaseline {
    /// Record the writes of an applied save.
    fn advance(
        &mut self,
        version: i64,
        (entity_keys, entity_plan): (&[(String, usize)], &GraphPlan),
        (relation_keys, relation_plan): (&[(String, usize)], &GraphPlan),
    ) {
        self.version = version;
        for (stored, keys, plan) in [
            (&mut self.entities, entity_keys, entity_plan),
            (&mut self.relations, relation_keys, relation_plan),
        ] {
            for key in &plan.deletes {
                stored.remove(key);
            }
            for &index in &plan.creates {
                stored.insert(keys[index].0.clone(), plan.ords[index]);
            }
            for (key, ord) in &plan.moves {
                stored.insert(key.clone(), *ord);
            }
        }
    }
}

/// The writes of one save.
#[derive(Default)]
struct GraphChanges {
    /// Version the writes were planned against.
    expect_version: Option<i64>,
    entity_deletes: Vec<String>,
    relation_deletes: Vec<String>,
    entity_creates: Vec<(String, u64, StoredEntity)>,
    relation_creates: Vec<(String, u64, StoredRelation)>,
    entity_moves: Vec<(String, u64)>,
    relation_moves: Vec<(String, u64)>,
    /// Canonical names the new rows need; the rows kept already have theirs.
    names: Vec<String>,
}

impl GraphChanges {
    fn from_plans(
        entities: &[StoredEntity],
        relations: &[StoredRelation],
        (entity_keys, entity_plan): (&[(String, usize)], &GraphPlan),
        (relation_keys, relation_plan): (&[(String, usize)], &GraphPlan),
    ) -> Self {
        let entity_creates: Vec<(String, u64, StoredEntity)> = entity_plan
            .creates
            .iter()
            .map(|&index| {
                (
                    entity_keys[index].0.clone(),
                    entity_plan.ords[index],
                    entities[index].clone(),
                )
            })
            .collect();
        let relation_creates: Vec<(String, u64, StoredRelation)> = relation_plan
            .creates
            .iter()
            .map(|&index| {
                (
                    relation_keys[index].0.clone(),
                    relation_plan.ords[index],
                    relations[index].clone(),
                )
            })
            .collect();
        let mut names = BTreeSet::new();
        for (_, _, entity) in &entity_creates {
            names.insert(entity.name.clone());
        }
        for (_, _, relation) in &relation_creates {
            names.insert(relation.src.clone());
            names.insert(relation.tgt.clone());
        }
        Self {
            expect_version: None,
            entity_deletes: entity_plan.deletes.clone(),
            relation_deletes: relation_plan.deletes.clone(),
            entity_creates,
            relation_creates,
            entity_moves: entity_plan.moves.clone(),
            relation_moves: relation_plan.moves.clone(),
            names: names.into_iter().collect(),
        }
    }
}

enum Command {
    Load(Sender<Result<LoadedGraph>>),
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
    /// Reconcile against the stored keys read back.
    Save(
        Vec<StoredEntity>,
        Vec<StoredRelation>,
        Sender<Result<GraphBaseline>>,
    ),
    /// Write changes planned against a baseline; `None` when its version is
    /// no longer the stored one.
    Apply(Box<GraphChanges>, Sender<Result<Option<i64>>>),
    Delete(Sender<Result<()>>),
    /// Check that the key belongs to the workspace with this id and record the
    /// id when the key has none; the flag is `fresh` (see `store::owner`).
    Claim(String, bool, Sender<Result<()>>),
    Shutdown,
}

/// A workspace's connection to the PostgreSQL graph tables.
pub(super) struct PgGraphStore {
    workspace: String,
    location: String,
    tx: Mutex<Sender<Command>>,
    thread: Mutex<Option<JoinHandle<()>>>,
    /// What the last load or save left in the tables.
    baseline: Mutex<Option<GraphBaseline>>,
    /// Saves that read every stored key back.
    full_saves: std::sync::atomic::AtomicUsize,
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
            baseline: Mutex::new(None),
            full_saves: std::sync::atomic::AtomicUsize::new(0),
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
        let (entities, relations, baseline) = self.ask(Command::Load)?;
        *self.baseline_guard()? = baseline;
        Ok((entities, relations))
    }

    fn baseline_guard(&self) -> Result<std::sync::MutexGuard<'_, Option<GraphBaseline>>> {
        self.baseline
            .lock()
            .map_err(|_| Error::Message("PostgreSQL graph baseline lock poisoned".into()))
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
    ///
    /// With a baseline the statements follow the changed records: the stored
    /// keys are not read and only the new rows are sent. Without one, or when
    /// another process saved the graph since, every stored key is read back.
    pub(super) fn save(
        &self,
        entities: &[StoredEntity],
        relations: &[StoredRelation],
    ) -> Result<()> {
        let mut baseline = self.baseline_guard()?;
        let result = match baseline.as_mut().filter(|current| current.version > 0) {
            Some(current) => self.save_changes(current, entities, relations),
            None => Ok(false),
        };
        match result {
            Ok(true) => return Ok(()),
            Ok(false) => {}
            Err(error) => {
                *baseline = None;
                return Err(error);
            }
        }
        self.full_saves
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let saved = self.ask(|reply| Command::Save(entities.to_vec(), relations.to_vec(), reply));
        *baseline = None;
        *baseline = Some(saved?);
        Ok(())
    }

    /// Plan against `current` and write; `false` when the stored graph is no
    /// longer the one `current` describes.
    fn save_changes(
        &self,
        current: &mut GraphBaseline,
        entities: &[StoredEntity],
        relations: &[StoredRelation],
    ) -> Result<bool> {
        let entity_keys = graph_keys::entity_keys(entities);
        let relation_keys = graph_keys::relation_keys(relations);
        let entity_plan = graph_keys::plan_against(&current.entities, &entity_keys);
        let relation_plan = graph_keys::plan_against(&current.relations, &relation_keys);
        if entity_plan.is_empty() && relation_plan.is_empty() {
            return Ok(true);
        }
        let mut changes = GraphChanges::from_plans(
            entities,
            relations,
            (&entity_keys, &entity_plan),
            (&relation_keys, &relation_plan),
        );
        changes.expect_version = Some(current.version);
        match self.ask(|reply| Command::Apply(Box::new(changes), reply))? {
            Some(version) => {
                current.advance(
                    version,
                    (&entity_keys, &entity_plan),
                    (&relation_keys, &relation_plan),
                );
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Check that the graph key belongs to the workspace `owner` and record it
    /// when the key has no owner.
    pub(super) fn claim(&self, owner: &str, fresh: bool) -> Result<()> {
        self.ask(|reply| Command::Claim(owner.to_string(), fresh, reply))
    }

    /// Remove every canonical name, occurrence and relation.
    pub(super) fn delete(&self) -> Result<()> {
        *self.baseline_guard()? = None;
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
            let _ = crate::blocking::off_worker(|| handle.join());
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

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::*;

    fn entity(name: &str, document: &str) -> StoredEntity {
        StoredEntity {
            name: name.into(),
            document_id: Some(document.into()),
            ..StoredEntity::default()
        }
    }

    fn relation(src: &str, tgt: &str, document: &str) -> StoredRelation {
        StoredRelation {
            src: src.into(),
            tgt: tgt.into(),
            document_id: Some(document.into()),
            ..StoredRelation::default()
        }
    }

    type Ords = Vec<(String, i64)>;

    /// `(name, ord)` of the stored occurrences and `(src, ord)` of the edges.
    fn stored_ords(url: &str, workspace: &str) -> (Ords, Ords) {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let pool = sqlx::PgPool::connect(url).await.unwrap();
            let entities = sqlx::query_as(
                "select name, ord from rustrag_graph_occurrence where workspace = $1 order by ord",
            )
            .bind(workspace)
            .fetch_all(&pool)
            .await
            .unwrap();
            let relations = sqlx::query_as(
                "select src, ord from rustrag_graph_relation where workspace = $1 order by ord",
            )
            .bind(workspace)
            .fetch_all(&pool)
            .await
            .unwrap();
            (entities, relations)
        })
    }

    fn names(entities: &[StoredEntity]) -> Vec<&str> {
        entities.iter().map(|entity| entity.name.as_str()).collect()
    }

    /// After a load the store plans against the keys it read: deleting the
    /// first document moves no row and adding one reads no key. A graph saved
    /// by another store in between is noticed by its version and compared in
    /// full.
    #[test]
    fn saves_follow_the_changes_and_notice_other_writers() {
        let Ok(url) = std::env::var("RUSTRAG_TEST_PG_URL") else {
            eprintln!("skipping: set RUSTRAG_TEST_PG_URL to a PostgreSQL URL");
            return;
        };
        let workspace = format!("baseline-test-{}", std::process::id());
        let store = PgGraphStore::connect(&url, &workspace).unwrap();
        store.delete().unwrap();
        let entities = vec![
            entity("a", "d1"),
            entity("b", "d1"),
            entity("c", "d2"),
            entity("d", "d3"),
        ];
        let relations = vec![
            relation("a", "b", "d1"),
            relation("c", "d", "d2"),
            relation("b", "d", "d3"),
        ];
        store.save(&entities, &relations).unwrap();
        assert_eq!(store.full_saves.load(Ordering::Relaxed), 1);
        drop(store);

        let store = PgGraphStore::connect(&url, &workspace).unwrap();
        let (mut entities, mut relations) = store.load().unwrap();
        let (before_entities, before_relations) = stored_ords(&url, &workspace);
        entities.retain(|entity| entity.document_id.as_deref() != Some("d1"));
        relations.retain(|relation| relation.document_id.as_deref() != Some("d1"));
        entities.push(entity("x", "d4"));
        relations.push(relation("x", "c", "d4"));
        store.save(&entities, &relations).unwrap();
        assert_eq!(store.full_saves.load(Ordering::Relaxed), 0);
        let (after_entities, after_relations) = stored_ords(&url, &workspace);
        for (row, before) in [
            (&after_entities, &before_entities),
            (&after_relations, &before_relations),
        ] {
            let last = before.iter().map(|(_, ord)| *ord).max().unwrap();
            for (name, ord) in row {
                match before.iter().find(|(other, _)| other == name) {
                    Some((_, old)) => assert_eq!(ord, old, "{name} moved"),
                    None => assert!(*ord > last, "{name} at {ord}"),
                }
            }
        }
        assert_eq!(names(&store.load().unwrap().0), ["c", "d", "x"]);
        // `a` lost its last row; `x` was added for the new rows.
        let all: Vec<String> = {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async {
                let pool = sqlx::PgPool::connect(&url).await.unwrap();
                sqlx::query_scalar(
                    "select name from rustrag_graph_entity where workspace = $1 order by name",
                )
                .bind(&workspace)
                .fetch_all(&pool)
                .await
                .unwrap()
            })
        };
        assert_eq!(all, ["b", "c", "d", "x"]);

        // Another store saves in between: the first one's next save sees the
        // version move and reads the keys again; its records win.
        let other = PgGraphStore::connect(&url, &workspace).unwrap();
        let (mut other_entities, other_relations) = other.load().unwrap();
        other_entities.push(entity("y", "d5"));
        other.save(&other_entities, &other_relations).unwrap();
        assert_eq!(other.full_saves.load(Ordering::Relaxed), 0);
        entities.push(entity("z", "d6"));
        store.save(&entities, &relations).unwrap();
        assert_eq!(store.full_saves.load(Ordering::Relaxed), 1);
        let (loaded, loaded_relations) = store.load().unwrap();
        assert_eq!(names(&loaded), ["c", "d", "x", "z"]);
        assert_eq!(loaded_relations.len(), 3);

        // An unchanged save sends nothing and needs no key read.
        store.save(&loaded, &loaded_relations).unwrap();
        assert_eq!(store.full_saves.load(Ordering::Relaxed), 1);
        store.delete().unwrap();
    }
}
