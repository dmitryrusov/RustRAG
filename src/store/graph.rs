//! Graph store selection.
//!
//! A workspace keeps its graph either in Neo4j or in PostgreSQL tables. Both
//! backends store the same records, use the same reconciliation keys and the
//! same delete contract, so nothing above this module knows which one is in
//! use; `meta.json` records the choice as `graph_store`.

use crate::edition::Date;
use crate::error::Result;
use crate::store::graph_names;
use crate::store::neo4j::{GraphStoreConfig, GraphStoreKind, Neo4jStore};
use crate::store::postgres_graph::{PgGraphStore, RankedIncident};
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

    /// Read the entity occurrences of `names` only.
    ///
    /// The PostgreSQL store answers with an indexed lookup; Neo4j has no keyed
    /// read in this crate, so it filters a full load and stays correct but
    /// slow. The approximate path is a PostgreSQL feature in practice.
    pub(super) fn load_names(
        &self,
        names: &[String],
        as_of: Option<Date>,
    ) -> Result<Vec<StoredEntity>> {
        match self {
            Self::Neo4j(store) => {
                let wanted: std::collections::HashSet<&str> =
                    names.iter().map(String::as_str).collect();
                let (entities, _) = match as_of {
                    Some(date) => store.load_visible(date)?,
                    None => store.load()?,
                };
                Ok(entities
                    .into_iter()
                    .filter(|entity| wanted.contains(entity.name.as_str()))
                    .collect())
            }
            Self::Postgres(store) => store.load_names(names, as_of),
        }
    }

    /// Read the relations incident to any of `names`.
    pub(super) fn load_incident(
        &self,
        names: &[String],
        as_of: Option<Date>,
    ) -> Result<Vec<StoredRelation>> {
        match self {
            Self::Neo4j(store) => {
                let wanted: std::collections::HashSet<&str> =
                    names.iter().map(String::as_str).collect();
                let (_, relations) = match as_of {
                    Some(date) => store.load_visible(date)?,
                    None => store.load()?,
                };
                Ok(relations
                    .into_iter()
                    .filter(|relation| {
                        wanted.contains(relation.src.as_str())
                            || wanted.contains(relation.tgt.as_str())
                    })
                    .collect())
            }
            Self::Postgres(store) => store.load_incident(names, as_of),
        }
    }

    /// Read the relations whose endpoints form one of `pairs`, in either
    /// direction.
    ///
    /// This is how the candidate-scoped snapshot loads relation candidates
    /// that Qdrant returned on their own, without an entity candidate at
    /// either end.
    pub(super) fn load_pairs(
        &self,
        pairs: &[(String, String)],
        as_of: Option<Date>,
    ) -> Result<Vec<StoredRelation>> {
        match self {
            Self::Neo4j(store) => {
                let wanted: std::collections::HashSet<(String, String)> = pairs
                    .iter()
                    .map(|(left, right)| crate::retrieval::pair_key(left, right))
                    .collect();
                let (_, relations) = match as_of {
                    Some(date) => store.load_visible(date)?,
                    None => store.load()?,
                };
                Ok(relations
                    .into_iter()
                    .filter(|relation| {
                        wanted.contains(&crate::retrieval::pair_key(&relation.src, &relation.tgt))
                    })
                    .collect())
            }
            Self::Postgres(store) => store.load_pairs(pairs, as_of),
        }
    }

    /// Node degree (distinct neighbours) of each of `names`, over the whole
    /// graph and not over a loaded slice. Names without an edge are omitted.
    pub(super) fn load_degrees(
        &self,
        names: &[String],
        as_of: Option<Date>,
    ) -> Result<Vec<(String, usize)>> {
        match self {
            Self::Neo4j(store) => {
                let wanted: std::collections::HashSet<&str> =
                    names.iter().map(String::as_str).collect();
                let (_, relations) = match as_of {
                    Some(date) => store.load_visible(date)?,
                    None => store.load()?,
                };
                let mut neighbours: std::collections::HashMap<
                    &str,
                    std::collections::HashSet<&str>,
                > = std::collections::HashMap::new();
                for relation in &relations {
                    for (node, other) in [
                        (relation.src.as_str(), relation.tgt.as_str()),
                        (relation.tgt.as_str(), relation.src.as_str()),
                    ] {
                        if wanted.contains(node) {
                            neighbours.entry(node).or_default().insert(other);
                        }
                    }
                }
                Ok(neighbours
                    .into_iter()
                    .map(|(name, others)| (name.to_string(), others.len()))
                    .collect())
            }
            Self::Postgres(store) => store.load_degrees(names, as_of),
        }
    }

    /// The incident relations of `names` that the local retrieval branch
    /// ranks highest, and the node degrees of `names` and their neighbours.
    ///
    /// PostgreSQL keeps the best pairs of every name (see `load_ranked_incident`
    /// in its SQL module). Neo4j returns every incident relation, which is the
    /// exact answer.
    pub(super) fn load_ranked_incident(
        &self,
        names: &[String],
        as_of: Option<Date>,
    ) -> Result<RankedIncident> {
        match self {
            Self::Neo4j(_) => {
                let relations = self.load_incident(names, as_of)?;
                let mut ends: Vec<String> = names.to_vec();
                let mut seen: std::collections::HashSet<&str> =
                    names.iter().map(String::as_str).collect();
                for relation in &relations {
                    for name in [&relation.src, &relation.tgt] {
                        if seen.insert(name.as_str()) {
                            ends.push(name.clone());
                        }
                    }
                }
                let degrees = self.load_degrees(&ends, as_of)?;
                Ok((relations, degrees))
            }
            Self::Postgres(store) => store.load_ranked_incident(names, as_of),
        }
    }

    /// Rows in force on `as_of` (or all of them), for the engines without a
    /// keyed read.
    fn load_on(&self, as_of: Option<Date>) -> Result<(Vec<StoredEntity>, Vec<StoredRelation>)> {
        match as_of {
            Some(date) => self.load_visible(date),
            None => self.load(),
        }
    }

    /// Entity names in force on `as_of`, best connected first.
    ///
    /// PostgreSQL reads the degree table it keeps up to date on every save.
    /// Neo4j has no degree index: its rows are loaded and ranked in memory.
    pub(super) fn top_names(&self, limit: usize, as_of: Date) -> Result<Vec<String>> {
        match self {
            Self::Postgres(store) => store.top_names(limit, as_of),
            Self::Neo4j(_) => {
                let (entities, relations) = self.load_on(Some(as_of))?;
                Ok(graph_names::popular(&entities, &relations, as_of, limit))
            }
        }
    }

    /// Entity names in force on `as_of` matching a WebUI search.
    pub(super) fn search_names(
        &self,
        query: &str,
        limit: usize,
        as_of: Date,
    ) -> Result<Vec<String>> {
        match self {
            Self::Postgres(store) => store.search_names(query, limit, as_of),
            Self::Neo4j(_) => {
                let (entities, _) = self.load_on(Some(as_of))?;
                Ok(graph_names::search(&entities, as_of, query, limit))
            }
        }
    }

    /// Distinct entity names in force on `as_of`, in byte order.
    pub(super) fn labels(&self, as_of: Date) -> Result<Vec<String>> {
        match self {
            Self::Postgres(store) => store.labels(as_of),
            Self::Neo4j(_) => {
                let (entities, _) = self.load_on(Some(as_of))?;
                Ok(graph_names::labels(&entities, as_of))
            }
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

    /// Check that the graph key belongs to the workspace `owner` and record it
    /// when the key has no owner.
    ///
    /// Neo4j keeps no owner record: two workspaces with one key still share
    /// their nodes there.
    pub(super) fn claim(&self, owner: &str, fresh: bool) -> Result<()> {
        match self {
            Self::Neo4j(_) => Ok(()),
            Self::Postgres(store) => store.claim(owner, fresh),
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
