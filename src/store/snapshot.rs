//! Date-filtered snapshots of a workspace for graph/vector retrieval.

use std::collections::{HashMap, HashSet};

use crate::edition::Date;
use crate::error::{Error, Result};
use crate::retrieval::graph::{pair_key, Chunk, Entity, MemoryGraph, Relation, VectorIndex};
use crate::retrieval::{retrieve, RetrievalOptions, RetrievalQuery, RetrievalResult};
use crate::store::records::{StoredChunk, StoredEntity, StoredRelation, VectorKind, VectorRecord};
use crate::store::workspace::Workspace;

/// In-memory view of the records visible on one date.
pub struct Snapshot {
    /// Merged graph.
    pub graph: MemoryGraph,
    /// Entity vectors (only visible entities).
    pub entities: VectorIndex<Entity>,
    /// Relation vectors (only visible relations).
    pub relations: VectorIndex<Relation>,
    /// Chunk vectors (only visible chunks).
    pub chunks: VectorIndex<Chunk>,
}

impl Workspace {
    /// Build a snapshot of records in force on `as_of`.
    ///
    /// Entities are merged by name, relations by sorted endpoint pair. Only
    /// records whose inherited window contains the date participate, so an old
    /// edition cannot leak into a current answer through either branch.
    pub fn snapshot(&self, as_of: Date, threshold: f32) -> Snapshot {
        self.snapshot_with_vectors(as_of, threshold, &self.vectors)
    }

    /// Build a snapshot from an approximate candidate set.
    ///
    /// This is the query-only counterpart of [`Workspace::snapshot`] for a
    /// workspace opened with [`ann_limit`](Workspace::ann_limit). Qdrant returns
    /// the top candidates for every supplied query vector (bounded by `limit`
    /// per vector and filtered to the ids visible on `as_of`), and the local
    /// cosine reranker then ranks exactly those points. The order and shape of
    /// the result are the same as the exact path, but the candidate set is
    /// approximate: a vector Qdrant did not return cannot be selected. Qdrant
    /// returning fewer points than `limit` is not an error.
    ///
    /// # Errors
    ///
    /// The workspace has no Qdrant store, `limit` is zero, or the Qdrant
    /// request fails.
    pub fn ann_snapshot(
        &self,
        as_of: Date,
        threshold: f32,
        query_vectors: &[&[f32]],
        limit: usize,
    ) -> Result<Snapshot> {
        let Some(store) = &self.qdrant else {
            return Err(Error::Message(
                "approximate retrieval needs a Qdrant vector store".into(),
            ));
        };
        if limit == 0 {
            return Err(Error::Message(
                "the ANN candidate limit must be at least 1".into(),
            ));
        }
        let mut unique: Vec<Vec<f32>> = Vec::new();
        for vector in query_vectors {
            if vector.is_empty() {
                continue;
            }
            if !unique.iter().any(|existing| existing.as_slice() == *vector) {
                unique.push(vector.to_vec());
            }
        }
        if unique.is_empty() {
            return Ok(self.snapshot_with_vectors(as_of, threshold, &[]));
        }
        let ids = super::postgres::visible_vector_ids_on(
            &self.chunks,
            &self.entities,
            &self.relations,
            as_of,
        );
        let vectors = store.search(&unique, limit, &ids)?;
        Ok(self.snapshot_with_vectors(as_of, threshold, &vectors))
    }

    fn snapshot_with_vectors(
        &self,
        as_of: Date,
        threshold: f32,
        records: &[VectorRecord],
    ) -> Snapshot {
        let mut graph = MemoryGraph::new();
        let mut merged_entities: Vec<Entity> = Vec::new();
        let mut entity_positions: HashMap<String, usize> = HashMap::new();
        for stored in &self.entities {
            if !stored.window.is_valid_on(as_of) {
                continue;
            }
            if let Some(&position) = entity_positions.get(&stored.name) {
                merge_entity(&mut merged_entities[position], stored);
            } else {
                entity_positions.insert(stored.name.clone(), merged_entities.len());
                merged_entities.push(stored.to_entity());
            }
        }
        for entity in &merged_entities {
            graph.add_entity(entity.clone());
        }

        let mut merged_relations: Vec<Relation> = Vec::new();
        let mut relation_positions: HashMap<(String, String), usize> = HashMap::new();
        for stored in &self.relations {
            if !stored.window.is_valid_on(as_of) {
                continue;
            }
            let key = pair_key(&stored.src, &stored.tgt);
            if let Some(&position) = relation_positions.get(&key) {
                merge_relation(&mut merged_relations[position], stored);
            } else {
                relation_positions.insert(key, merged_relations.len());
                merged_relations.push(stored.to_relation());
            }
        }
        for relation in &merged_relations {
            graph.add_relation(relation.clone());
        }

        let mut chunks_by_id: HashMap<String, Chunk> = HashMap::new();
        for stored in &self.chunks {
            if stored.window.is_valid_on(as_of) {
                chunks_by_id.insert(stored.id.clone(), stored.to_chunk());
            }
        }

        let mut entities = VectorIndex::new(threshold);
        let mut relations = VectorIndex::new(threshold);
        let mut chunks = VectorIndex::new(threshold);
        let relation_by_id: HashMap<String, &Relation> = merged_relations
            .iter()
            .map(|relation| (relation_id(relation), relation))
            .collect();
        for record in records {
            match record.kind {
                VectorKind::Entity => {
                    if let Some(&position) = entity_positions.get(&record.id) {
                        entities.insert(
                            record.id.clone(),
                            record.vector.clone(),
                            merged_entities[position].clone(),
                        );
                    }
                }
                VectorKind::Relation => {
                    if let Some(relation) = relation_by_id.get(&record.id) {
                        relations.insert(
                            record.id.clone(),
                            record.vector.clone(),
                            (*relation).clone(),
                        );
                    }
                }
                VectorKind::Chunk => {
                    if let Some(chunk) = chunks_by_id.get(&record.id) {
                        chunks.insert(record.id.clone(), record.vector.clone(), chunk.clone());
                    }
                }
            }
        }

        Snapshot {
            graph,
            entities,
            relations,
            chunks,
        }
    }

    /// Run the retrieval pipeline over the records visible on `as_of`.
    pub fn retrieve(
        &self,
        options: &RetrievalOptions,
        query: &RetrievalQuery,
        as_of: Date,
        threshold: f32,
    ) -> RetrievalResult {
        let snapshot = self.snapshot(as_of, threshold);
        retrieve(
            &snapshot.graph,
            &snapshot.entities,
            &snapshot.relations,
            &snapshot.chunks,
            options,
            query,
        )
    }

    /// Run retrieval over an already-built snapshot.
    ///
    /// Used by the API, which caches [`Workspace::snapshot`] per workspace and
    /// date: building it clones every visible record and vector.
    pub fn retrieve_snapshot(
        &self,
        snapshot: &Snapshot,
        options: &RetrievalOptions,
        query: &RetrievalQuery,
    ) -> RetrievalResult {
        retrieve(
            &snapshot.graph,
            &snapshot.entities,
            &snapshot.relations,
            &snapshot.chunks,
            options,
            query,
        )
    }
}

/// Stable storage id of a relation.
pub fn relation_id(relation: &Relation) -> String {
    format!("{}→{}", relation.src, relation.tgt)
}

fn merge_entity(into: &mut Entity, stored: &StoredEntity) {
    merge_description(&mut into.description, &stored.description);
    for id in &stored.source_ids {
        if !into.source_ids.contains(id) {
            into.source_ids.push(id.clone());
        }
    }
    if into.entity_type.is_empty() {
        into.entity_type = stored.entity_type.clone();
    }
    if into.file_path.is_empty() {
        into.file_path = stored.file_path.clone();
    }
}

fn merge_relation(into: &mut Relation, stored: &StoredRelation) {
    merge_description(&mut into.description, &stored.description);
    for id in &stored.source_ids {
        if !into.source_ids.contains(id) {
            into.source_ids.push(id.clone());
        }
    }
    if into.weight < stored.weight {
        into.weight = stored.weight;
    }
    if into.file_path.is_empty() {
        into.file_path = stored.file_path.clone();
    }
    if into.keywords.is_empty() {
        into.keywords = stored.keywords.clone();
    }
}

fn merge_description(into: &mut String, other: &str) {
    if other.is_empty() || into.contains(other) {
        return;
    }
    if into.is_empty() {
        into.push_str(other);
    } else {
        into.push('\n');
        into.push_str(other);
    }
}

/// Chunk ids a snapshot can see on `as_of` (for tests and diagnostics).
pub fn visible_chunk_ids(workspace: &Workspace, as_of: Date) -> HashSet<String> {
    workspace
        .chunks()
        .iter()
        .filter(|chunk| chunk.window.is_valid_on(as_of))
        .map(|chunk: &StoredChunk| chunk.id.clone())
        .collect()
}
