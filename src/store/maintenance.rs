//! Destructive and edit operations on a workspace.
//!
//! Deletion has to keep four stores consistent: document rows, chunks (and the
//! BM25 index), graph records and vectors. The file backend has no transaction,
//! so the unit of work is the in-memory [`Workspace`]; callers save afterwards.
//!
//! Edition windows need special care. `close_editions` closes an older edition
//! at the start of a newer one; deleting that newer edition must reopen the
//! older one. `declared_to` keeps the endpoint the document itself declared, so
//! reopening does not invent a date.

use std::collections::{HashMap, HashSet};

use serde::Serialize;

use crate::bm25::{Analyzer, Bm25Index, Bm25Params};
use crate::error::{Error, Result};
use crate::pipeline::{relation_vector_id, LocalEmbedder};
use crate::store::records::{StoredEntity, StoredRelation, VectorKind, VectorRecord};
use crate::store::vector_ledger::VectorLedger;
use crate::store::workspace::{chunk_analysis, chunk_meta, Workspace};

/// What a delete or clear removed.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct RemovalReport {
    /// Documents removed.
    pub documents: usize,
    /// Chunks removed (shared chunks kept by another document are not counted).
    pub chunks: usize,
    /// Entity records removed.
    pub entities: usize,
    /// Relation records removed.
    pub relations: usize,
    /// Vectors removed.
    pub vectors: usize,
    /// Binary assets removed (an asset kept by another document is not counted).
    pub assets: usize,
    /// Requested ids that were not present.
    pub missing: usize,
}

/// Fields accepted by an entity edit.
#[derive(Clone, Debug, Default)]
pub struct EntityEdit {
    /// Current entity name.
    pub name: String,
    /// New name when renaming.
    pub rename_to: Option<String>,
    /// Replacement type.
    pub entity_type: Option<String>,
    /// Replacement description.
    pub description: Option<String>,
    /// Merge into an existing rename target instead of failing.
    pub allow_merge: bool,
}

/// Fields accepted by a relation edit.
#[derive(Clone, Debug, Default)]
pub struct RelationEdit {
    /// One endpoint.
    pub src: String,
    /// Other endpoint.
    pub tgt: String,
    /// Replacement description.
    pub description: Option<String>,
    /// Replacement keywords.
    pub keywords: Option<String>,
    /// Replacement weight.
    pub weight: Option<f64>,
}

/// Fields accepted by an entity create.
#[derive(Clone, Debug, Default)]
pub struct EntityCreate {
    /// Unique entity name.
    pub name: String,
    /// Entity type (`ORGANIZATION`, `PERSON`, …).
    pub entity_type: String,
    /// Description used for retrieval and the graph view.
    pub description: String,
    /// Evidence chunk ids.
    pub source_ids: Vec<String>,
    /// Source path.
    pub file_path: String,
}

/// Fields accepted by a relation create.
///
/// The stored edge is undirected and normalized to a sorted endpoint pair, so
/// the request order is accepted but never preserved.
#[derive(Clone, Debug, Default)]
pub struct RelationCreate {
    /// One endpoint; it must already exist.
    pub src: String,
    /// Other endpoint; it must already exist.
    pub tgt: String,
    /// Description.
    pub description: String,
    /// Keywords.
    pub keywords: String,
    /// Evidence chunk ids.
    pub source_ids: Vec<String>,
    /// Source path.
    pub file_path: String,
    /// Optional weight; defaults to the evidence floor.
    pub weight: Option<f64>,
}

/// What a graph delete or merge changed.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct GraphReport {
    /// Entity that was deleted or that received the merge.
    pub entity_name: String,
    /// Entity names removed by a merge.
    pub deleted_entities: Vec<String>,
    /// Relation records repointed by a merge.
    pub relationships_transferred: usize,
    /// Entity records removed by a delete.
    pub entities: usize,
    /// Relation records removed by a delete.
    pub relations: usize,
}

impl Workspace {
    /// Remove documents and everything that only they supported.
    ///
    /// # Errors
    ///
    /// BM25 rebuild failures after reopened windows changed chunk metadata.
    pub fn remove_documents(&mut self, ids: &[String]) -> Result<RemovalReport> {
        let mut report = RemovalReport::default();
        let mut removed_chunks: HashSet<String> = HashSet::new();
        let mut reopened: Vec<(String, Option<crate::edition::Date>)> = Vec::new();
        let requested: HashSet<&str> = ids.iter().map(String::as_str).collect();

        for id in ids {
            let Some(position) = self
                .documents
                .iter()
                .position(|document| &document.id == id)
            else {
                report.missing += 1;
                continue;
            };
            let document = self.documents.remove(position);
            report.documents += 1;
            if let (Some(work), Some(start)) = (document.work.clone(), document.window.valid_from) {
                reopened.push((work, Some(start)));
            }
        }

        // Shared chunks survive while a remaining document still owns them.
        let mut kept_chunks = Vec::with_capacity(self.chunks.len());
        for mut chunk in self.chunks.drain(..) {
            let owners: Vec<String> = chunk
                .owners()
                .into_iter()
                .filter(|owner| !requested.contains(owner))
                .map(str::to_string)
                .collect();
            if owners.is_empty() {
                report.chunks += 1;
                removed_chunks.insert(chunk.id.clone());
                continue;
            }
            let removed_owner = owners.len() != chunk.owners().len();
            if removed_owner {
                chunk.document_id = owners[0].clone();
                chunk.document_ids = owners.clone();
                chunk.shared = owners.len() > 1;
                let mut windows = self
                    .documents
                    .iter()
                    .filter(|document| owners.contains(&document.id))
                    .map(|document| document.window);
                if let Some(mut window) = windows.next() {
                    for other in windows {
                        window.merge(&other);
                    }
                    chunk.window = window;
                }
            }
            kept_chunks.push(chunk);
        }
        self.chunks = kept_chunks;
        self.chunk_positions = self
            .chunks
            .iter()
            .enumerate()
            .map(|(index, chunk)| (chunk.id.clone(), index))
            .collect();

        let entities_before = self.entities.len();
        self.entities.retain_mut(|entity| {
            if entity
                .document_id
                .as_deref()
                .is_some_and(|id| requested.contains(id))
            {
                return false;
            }
            entity.source_ids.retain(|id| !removed_chunks.contains(id));
            !entity.source_ids.is_empty() || entity.document_id.is_some()
        });
        report.entities = entities_before - self.entities.len();

        let relations_before = self.relations.len();
        self.relations.retain_mut(|relation| {
            if relation
                .document_id
                .as_deref()
                .is_some_and(|id| requested.contains(id))
            {
                return false;
            }
            relation
                .source_ids
                .retain(|id| !removed_chunks.contains(id));
            !relation.source_ids.is_empty() || relation.document_id.is_some()
        });
        report.relations = relations_before - self.relations.len();

        // Assets are content-addressed: an asset kept by a surviving document
        // stays; only an ownerless one disappears with its last owner.
        let assets_before = self.assets.len();
        self.assets.retain_mut(|asset| {
            asset
                .document_ids
                .retain(|owner| !requested.contains(owner.as_str()));
            !asset.document_ids.is_empty()
        });
        report.assets = assets_before - self.assets.len();

        self.remove_orphan_vectors(&mut report);

        // Reopen documents whose closing edition was deleted.
        let reopened_starts: HashSet<Option<crate::edition::Date>> =
            reopened.iter().map(|(_, start)| *start).collect();
        let reopened_documents: Vec<String> = self
            .documents
            .iter()
            .filter(|document| {
                document
                    .work
                    .as_ref()
                    .is_some_and(|work| reopened.iter().any(|(w, _)| w == work))
                    && reopened_starts.contains(&document.window.valid_to)
                    && document.declared_to != document.window.valid_to
            })
            .map(|document| document.id.clone())
            .collect();
        for id in &reopened_documents {
            if let Some(document) = self
                .documents
                .iter_mut()
                .find(|document| &document.id == id)
            {
                document.window.valid_to = document.declared_to;
            }
        }

        self.rebuild_bm25()?;
        self.close_editions()?;
        self.propagate_windows(&reopened_documents);
        self.rebuild_bm25()?;
        self.doc_status
            .retain(|status| !requested.contains(status.id.as_str()));
        // Cached answers were produced from the deleted context; keeping them
        // would let a later query cite a document that no longer exists.
        self.llm_cache.clear();
        Ok(report)
    }

    /// Remove every record, chunk, graph row and vector.
    pub fn clear(&mut self) -> Result<RemovalReport> {
        let report = RemovalReport {
            documents: self.documents.len(),
            chunks: self.chunks.len(),
            entities: self.entities.len(),
            relations: self.relations.len(),
            vectors: self.vectors.len(),
            assets: self.assets.len(),
            missing: 0,
        };
        self.documents.clear();
        self.doc_status.clear();
        self.llm_cache.clear();
        self.chunks.clear();
        self.chunk_positions.clear();
        self.entities.clear();
        self.relations.clear();
        self.vectors.clear();
        VectorLedger::of(&mut self.vector_ledger).forget();
        self.assets.clear();
        self.bm25 = Bm25Index::new(Bm25Params::legal());
        Ok(report)
    }

    /// Update or rename an entity.
    ///
    /// Every per-chunk record with the old name is updated; the graph view
    /// merges them by name, so one edit covers all mentions. When renaming, the
    /// target must not exist unless `allow_merge` is set; merging keeps the
    /// target's records and repoints relations.
    ///
    /// # Errors
    ///
    /// Unknown entity, rename conflict.
    pub fn edit_entity(
        &mut self,
        edit: &EntityEdit,
        analyzer: Option<&Analyzer>,
        embedder: Option<&LocalEmbedder>,
    ) -> Result<StoredEntity> {
        let name = edit.name.trim();
        if name.is_empty() {
            return Err(Error::Message("entity name must not be empty".into()));
        }
        if !self.entities.iter().any(|entity| entity.name == name) {
            return Err(Error::Message(format!("entity not found: {name}")));
        }
        let target = edit
            .rename_to
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty() && *value != name);
        if let Some(target) = target {
            if self.entities.iter().any(|entity| entity.name == target) && !edit.allow_merge {
                return Err(Error::Message(format!(
                    "entity already exists: {target}; set allow_merge to merge"
                )));
            }
            for entity in self
                .entities
                .iter_mut()
                .filter(|entity| entity.name == name)
            {
                entity.name = target.to_string();
            }
            for relation in self.relations.iter_mut() {
                if relation.src == name {
                    relation.src = target.to_string();
                }
                if relation.tgt == name {
                    relation.tgt = target.to_string();
                }
                if relation.src > relation.tgt {
                    std::mem::swap(&mut relation.src, &mut relation.tgt);
                }
            }
            self.relations
                .retain(|relation| relation.src != relation.tgt);
            VectorLedger::of(&mut self.vector_ledger).retain(&mut self.vectors, |vector| {
                !(vector.kind == VectorKind::Entity && vector.id == name)
            });
            self.prune_relation_vectors();
        }
        let final_name = target.unwrap_or(name).to_string();
        for entity in self
            .entities
            .iter_mut()
            .filter(|entity| entity.name == final_name)
        {
            if let Some(entity_type) = &edit.entity_type {
                entity.entity_type = entity_type.clone();
            }
            if let Some(description) = &edit.description {
                entity.description = description.clone();
            }
        }
        self.reembed_entity(&final_name, analyzer, embedder);
        if target.is_some() {
            self.reembed_relations_touching(&final_name, analyzer, embedder);
        }
        self.entities
            .iter()
            .find(|entity| entity.name == final_name)
            .cloned()
            .ok_or_else(|| Error::Message(format!("entity not found after edit: {final_name}")))
    }

    /// Update a relation in either endpoint order.
    ///
    /// # Errors
    ///
    /// Unknown relation or a weight below the distinct source count.
    pub fn edit_relation(
        &mut self,
        edit: &RelationEdit,
        analyzer: Option<&Analyzer>,
        embedder: Option<&LocalEmbedder>,
    ) -> Result<StoredRelation> {
        let key = crate::retrieval::pair_key(&edit.src, &edit.tgt);
        let positions: Vec<usize> = self
            .relations
            .iter()
            .enumerate()
            .filter(|(_, relation)| crate::retrieval::pair_key(&relation.src, &relation.tgt) == key)
            .map(|(index, _)| index)
            .collect();
        if positions.is_empty() {
            return Err(Error::Message(format!(
                "relation not found: {} -> {}",
                edit.src, edit.tgt
            )));
        }
        let evidence = self
            .relations
            .iter()
            .filter(|relation| crate::retrieval::pair_key(&relation.src, &relation.tgt) == key)
            .flat_map(|relation| relation.source_ids.iter())
            .filter(|id| !id.is_empty() && *id != "UNKNOWN" && *id != "manual_creation")
            .collect::<HashSet<_>>()
            .len() as f64;
        if let Some(weight) = edit.weight {
            if weight < evidence {
                return Err(Error::Message(format!(
                    "relation weight {weight} is below evidence count {evidence}"
                )));
            }
        }
        for &position in &positions {
            let relation = &mut self.relations[position];
            if let Some(description) = &edit.description {
                relation.description = description.clone();
            }
            if let Some(keywords) = &edit.keywords {
                relation.keywords = keywords.clone();
            }
            if let Some(weight) = edit.weight {
                relation.weight = weight;
            }
        }
        let first = self.relations[positions[0]].clone();
        self.reembed_relation(&first, analyzer, embedder);
        Ok(first)
    }

    /// Insert an entity that was not produced by document extraction.
    ///
    /// A manually created entity has no document owner and an unbounded window,
    /// so it is visible on every date. The name must be unique: an existing
    /// entity is a conflict, not an implicit edit.
    ///
    /// # Errors
    ///
    /// Empty name or an entity that already exists.
    pub fn create_entity(
        &mut self,
        create: &EntityCreate,
        analyzer: Option<&Analyzer>,
        embedder: Option<&LocalEmbedder>,
    ) -> Result<StoredEntity> {
        let name = create.name.trim();
        if name.is_empty() {
            return Err(Error::Message("entity name must not be empty".into()));
        }
        if self.entities.iter().any(|entity| entity.name == name) {
            return Err(Error::Message(format!("entity already exists: {name}")));
        }
        let entity = StoredEntity {
            name: name.to_string(),
            document_id: None,
            entity_type: if create.entity_type.trim().is_empty() {
                "UNKNOWN".to_string()
            } else {
                create.entity_type.trim().to_string()
            },
            description: create.description.clone(),
            source_ids: distinct_ids(&create.source_ids),
            file_path: create.file_path.clone(),
            window: crate::store::Window::default(),
        };
        self.entities.push(entity.clone());
        self.reembed_entity(name, analyzer, embedder);
        Ok(entity)
    }

    /// Insert an undirected relation between two existing entities.
    ///
    /// Both endpoints must already exist. The pair is stored sorted, matching
    /// the extraction path and [`crate::retrieval::pair_key`]. The weight
    /// defaults to the evidence floor and may never be smaller than the number
    /// of distinct real source ids.
    ///
    /// # Errors
    ///
    /// Empty endpoint, missing entity, duplicate relation, or a weight below
    /// the evidence count.
    pub fn create_relation(
        &mut self,
        create: &RelationCreate,
        analyzer: Option<&Analyzer>,
        embedder: Option<&LocalEmbedder>,
    ) -> Result<StoredRelation> {
        let src = create.src.trim();
        let tgt = create.tgt.trim();
        if src.is_empty() || tgt.is_empty() {
            return Err(Error::Message(
                "relation endpoints must not be empty".into(),
            ));
        }
        if src == tgt {
            return Err(Error::Message(
                "a relation needs two distinct entities".into(),
            ));
        }
        for endpoint in [src, tgt] {
            if !self.entities.iter().any(|entity| entity.name == endpoint) {
                return Err(Error::Message(format!("entity not found: {endpoint}")));
            }
        }
        let (src, tgt) = crate::retrieval::pair_key(src, tgt);
        if self.relations.iter().any(|relation| {
            crate::retrieval::pair_key(&relation.src, &relation.tgt) == (src.clone(), tgt.clone())
        }) {
            return Err(Error::Message(format!(
                "relation already exists: {src} -> {tgt}"
            )));
        }
        let source_ids = distinct_ids(&create.source_ids);
        let evidence = source_ids
            .iter()
            .filter(|id| !id.is_empty() && *id != "UNKNOWN" && *id != "manual_creation")
            .count() as f64;
        let weight = create.weight.unwrap_or_else(|| evidence.max(1.0));
        if !weight.is_finite() || weight < 0.0 || weight < evidence {
            return Err(Error::Message(format!(
                "relation weight {weight} is below evidence count {evidence}"
            )));
        }
        let relation = StoredRelation {
            src,
            tgt,
            document_id: None,
            description: create.description.clone(),
            keywords: create.keywords.clone(),
            weight,
            source_ids,
            file_path: create.file_path.clone(),
            window: crate::store::Window::default(),
        };
        self.relations.push(relation.clone());
        self.reembed_relation(&relation, analyzer, embedder);
        Ok(relation)
    }

    /// Delete one entity, every relation that touches it and their vectors.
    ///
    /// # Errors
    ///
    /// Unknown entity.
    pub fn delete_entity(&mut self, name: &str) -> Result<GraphReport> {
        let name = name.trim();
        if name.is_empty() {
            return Err(Error::Message("entity name must not be empty".into()));
        }
        let mut report = GraphReport {
            entity_name: name.to_string(),
            ..GraphReport::default()
        };
        let before = self.entities.len();
        self.entities.retain(|entity| entity.name != name);
        if self.entities.len() == before {
            return Err(Error::Message(format!("entity not found: {name}")));
        }
        report.entities = before - self.entities.len();
        let relations_before = self.relations.len();
        self.relations
            .retain(|relation| relation.src != name && relation.tgt != name);
        report.relations = relations_before - self.relations.len();
        VectorLedger::of(&mut self.vector_ledger).retain(&mut self.vectors, |vector| {
            !(vector.kind == VectorKind::Entity && vector.id == name)
        });
        self.prune_relation_vectors();
        Ok(report)
    }

    /// Delete one undirected relation in either endpoint order.
    ///
    /// # Errors
    ///
    /// Unknown relation.
    pub fn delete_relation(&mut self, src: &str, tgt: &str) -> Result<GraphReport> {
        let key = crate::retrieval::pair_key(src.trim(), tgt.trim());
        let before = self.relations.len();
        self.relations
            .retain(|relation| crate::retrieval::pair_key(&relation.src, &relation.tgt) != key);
        if self.relations.len() == before {
            return Err(Error::Message(format!(
                "relation not found: {} -> {}",
                key.0, key.1
            )));
        }
        let mut report = GraphReport {
            entity_name: format!("{}→{}", key.0, key.1),
            ..GraphReport::default()
        };
        report.relations = before - self.relations.len();
        self.prune_relation_vectors();
        Ok(report)
    }

    /// Merge source entities into one target name, keeping every record.
    ///
    /// Per-chunk entity records are renamed rather than collapsed, so the graph
    /// view still merges their descriptions and source ids. Relations are
    /// repointed and re-sorted; a relation whose endpoints collapse into one
    /// self-loop is removed. The target may be a new name and is then created
    /// from the first source record.
    ///
    /// # Errors
    ///
    /// Empty target, empty source list, or a source entity that does not exist.
    pub fn merge_entities(
        &mut self,
        sources: &[String],
        target: &str,
        analyzer: Option<&Analyzer>,
        embedder: Option<&LocalEmbedder>,
    ) -> Result<GraphReport> {
        let target = target.trim();
        if target.is_empty() {
            return Err(Error::Message("target entity must not be empty".into()));
        }
        if sources.is_empty() {
            return Err(Error::Message(
                "entities_to_change must not be empty".into(),
            ));
        }
        let sources: Vec<String> = sources
            .iter()
            .map(|name| name.trim().to_string())
            .filter(|name| !name.is_empty() && name != target)
            .collect();
        if sources.is_empty() {
            return Err(Error::Message(
                "entities_to_change must name at least one different entity".into(),
            ));
        }
        for name in &sources {
            if !self.entities.iter().any(|entity| entity.name == *name) {
                return Err(Error::Message(format!("entity not found: {name}")));
            }
        }
        let names: HashSet<String> = sources.iter().cloned().collect();
        for entity in &mut self.entities {
            if names.contains(&entity.name) {
                entity.name = target.to_string();
            }
        }
        let mut transferred = 0usize;
        for relation in &mut self.relations {
            let mut changed = false;
            if names.contains(&relation.src) {
                relation.src = target.to_string();
                changed = true;
            }
            if names.contains(&relation.tgt) {
                relation.tgt = target.to_string();
                changed = true;
            }
            if changed {
                transferred += 1;
                if relation.src > relation.tgt {
                    std::mem::swap(&mut relation.src, &mut relation.tgt);
                }
            }
        }
        self.relations
            .retain(|relation| relation.src != relation.tgt);
        VectorLedger::of(&mut self.vector_ledger).retain(&mut self.vectors, |vector| {
            !(vector.kind == VectorKind::Entity && names.contains(&vector.id))
        });
        self.prune_relation_vectors();
        self.reembed_entity(target, analyzer, embedder);
        self.reembed_relations_touching(target, analyzer, embedder);
        Ok(GraphReport {
            entity_name: target.to_string(),
            deleted_entities: sources,
            relationships_transferred: transferred,
            ..GraphReport::default()
        })
    }

    fn reembed_entity(
        &mut self,
        name: &str,
        analyzer: Option<&Analyzer>,
        embedder: Option<&LocalEmbedder>,
    ) {
        let (Some(analyzer), Some(embedder)) = (analyzer, embedder) else {
            return;
        };
        let Some(entity) = self
            .entities
            .iter()
            .find(|entity| entity.name == name)
            .cloned()
        else {
            return;
        };
        if self
            .entities
            .iter()
            .filter(|other| other.name == name)
            .count()
            > 1
        {
            let description = self
                .entities
                .iter()
                .filter(|other| other.name == name)
                .map(|other| other.description.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            let vector = embedder.embed_entity(analyzer, name, &description, &entity.entity_type);
            self.upsert_vector(VectorKind::Entity, name, vector);
            return;
        }
        let vector =
            embedder.embed_entity(analyzer, name, &entity.description, &entity.entity_type);
        self.upsert_vector(VectorKind::Entity, name, vector);
    }

    fn reembed_relation(
        &mut self,
        relation: &StoredRelation,
        analyzer: Option<&Analyzer>,
        embedder: Option<&LocalEmbedder>,
    ) {
        let (Some(analyzer), Some(embedder)) = (analyzer, embedder) else {
            return;
        };
        let id = relation_vector_id(&relation.src, &relation.tgt);
        let vector = embedder.embed_relation(
            analyzer,
            &relation.src,
            &relation.tgt,
            &relation.description,
            &relation.keywords,
        );
        self.upsert_vector(VectorKind::Relation, &id, vector);
    }

    fn upsert_vector(&mut self, kind: VectorKind, id: &str, vector: Vec<f32>) {
        VectorLedger::of(&mut self.vector_ledger).put(
            &mut self.vectors,
            vec![VectorRecord {
                kind,
                id: id.to_string(),
                vector,
            }],
        );
    }

    /// Replace or insert precomputed vectors by `(kind, id)`.
    ///
    /// Used after a provider graph edit: the vectors are computed outside the
    /// write lock and then installed in one batch. The caller is responsible
    /// for the keys matching the graph records that were just edited; stale
    /// relation vectors are pruned by the edit itself.
    pub fn put_vectors(&mut self, vectors: Vec<VectorRecord>) {
        VectorLedger::of(&mut self.vector_ledger).put(&mut self.vectors, vectors);
    }

    fn prune_relation_vectors(&mut self) {
        let ids: HashSet<String> = self
            .relations
            .iter()
            .map(|relation| relation_vector_id(&relation.src, &relation.tgt))
            .collect();
        VectorLedger::of(&mut self.vector_ledger).retain(&mut self.vectors, |vector| {
            vector.kind != VectorKind::Relation || ids.contains(&vector.id)
        });
    }

    fn reembed_relations_touching(
        &mut self,
        name: &str,
        analyzer: Option<&Analyzer>,
        embedder: Option<&LocalEmbedder>,
    ) {
        let (Some(analyzer), Some(embedder)) = (analyzer, embedder) else {
            return;
        };
        let mut seen = HashSet::new();
        let mut relations = Vec::new();
        for relation in &self.relations {
            if relation.src == name || relation.tgt == name {
                let id = relation_vector_id(&relation.src, &relation.tgt);
                if seen.insert(id) {
                    relations.push(relation.clone());
                }
            }
        }
        for relation in relations {
            self.reembed_relation(&relation, Some(analyzer), Some(embedder));
        }
    }

    fn remove_orphan_vectors(&mut self, report: &mut RemovalReport) {
        let entity_names: HashSet<&str> = self
            .entities
            .iter()
            .map(|entity| entity.name.as_str())
            .collect();
        let relation_ids: HashSet<String> = self
            .relations
            .iter()
            .map(|relation| relation_vector_id(&relation.src, &relation.tgt))
            .collect();
        let chunk_ids: HashSet<&str> = self.chunks.iter().map(|chunk| chunk.id.as_str()).collect();
        let before = self.vectors.len();
        VectorLedger::of(&mut self.vector_ledger).retain(&mut self.vectors, |vector| match vector
            .kind
        {
            VectorKind::Entity => entity_names.contains(vector.id.as_str()),
            VectorKind::Relation => relation_ids.contains(&vector.id),
            VectorKind::Chunk => chunk_ids.contains(vector.id.as_str()),
        });
        report.vectors += before - self.vectors.len();
    }

    fn rebuild_bm25(&mut self) -> Result<()> {
        let mut bm25 = Bm25Index::new(Bm25Params::legal());
        for chunk in &self.chunks {
            bm25.add_document(&chunk.id, &chunk_analysis(chunk), &chunk_meta(chunk))?;
        }
        self.bm25 = bm25;
        Ok(())
    }

    fn propagate_windows(&mut self, documents: &[String]) {
        for id in documents {
            let Some(window) = self
                .documents
                .iter()
                .find(|document| &document.id == id)
                .map(|document| document.window)
            else {
                continue;
            };
            for chunk in self
                .chunks
                .iter_mut()
                .filter(|chunk| &chunk.document_id == id && !chunk.shared)
            {
                chunk.window.valid_to = window.valid_to;
            }
            for entity in self
                .entities
                .iter_mut()
                .filter(|entity| entity.document_id.as_deref() == Some(id.as_str()))
            {
                entity.window.valid_to = window.valid_to;
            }
            for relation in self
                .relations
                .iter_mut()
                .filter(|relation| relation.document_id.as_deref() == Some(id.as_str()))
            {
                relation.window.valid_to = window.valid_to;
            }
        }
    }
}

/// Relation records by endpoint pair (stable copy), used by edit responses.
pub fn relation_records<'a>(
    relations: &'a [StoredRelation],
    left: &str,
    right: &str,
) -> Vec<&'a StoredRelation> {
    let key = crate::retrieval::pair_key(left, right);
    relations
        .iter()
        .filter(|relation| crate::retrieval::pair_key(&relation.src, &relation.tgt) == key)
        .collect()
}

/// Entity records by name (stable copy), used by edit responses.
pub fn entity_records<'a>(entities: &'a [StoredEntity], name: &str) -> Vec<&'a StoredEntity> {
    entities
        .iter()
        .filter(|entity| entity.name == name)
        .collect()
}

/// Count entities by name (diagnostics for edits).
pub fn entity_counts(entities: &[StoredEntity]) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    for entity in entities {
        *counts.entry(entity.name.clone()).or_insert(0) += 1;
    }
    counts
}

/// Trim and de-duplicate evidence ids, preserving order.
fn distinct_ids(ids: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    ids.iter()
        .map(|id| id.trim().to_string())
        .filter(|id| !id.is_empty() && seen.insert(id.clone()))
        .collect()
}

#[cfg(test)]
mod tests;
