//! Validity windows of the records behind the vectors, for the Qdrant payload.
//!
//! A chunk point has the window of its chunk. An entity point stands for every
//! occurrence of the name and a relation point for every occurrence of the
//! endpoint pair, so their window is the envelope of the occurrence windows
//! ([`Window::merge`]). The envelope may cover a gap between two editions; the
//! date filter in Qdrant then only narrows the candidates, and the records are
//! still filtered exactly by date afterwards.

use std::collections::HashMap;

use crate::error::{Error, Result};
use crate::pipeline::relation_vector_id;
use crate::store::records::{StoredEntity, StoredRelation, VectorKind, VectorRecord, Window};
use crate::store::workspace::Workspace;

/// Envelope windows by entity name and by relation vector id.
struct Windows<'a> {
    entities: HashMap<&'a str, Window>,
    relations: HashMap<String, Window>,
}

impl<'a> Windows<'a> {
    fn new(entities: &'a [StoredEntity], relations: &[StoredRelation]) -> Self {
        let mut by_name: HashMap<&'a str, Window> = HashMap::with_capacity(entities.len());
        for entity in entities {
            by_name
                .entry(entity.name.as_str())
                .and_modify(|window| window.merge(&entity.window))
                .or_insert(entity.window);
        }
        let mut by_pair: HashMap<String, Window> = HashMap::with_capacity(relations.len());
        for relation in relations {
            by_pair
                .entry(relation_vector_id(&relation.src, &relation.tgt))
                .and_modify(|window| window.merge(&relation.window))
                .or_insert(relation.window);
        }
        Self {
            entities: by_name,
            relations: by_pair,
        }
    }
}

impl Workspace {
    /// Window of the record behind every vector, parallel to `vectors`.
    ///
    /// A vector without a record (an orphan the next cleanup removes) is open
    /// on both ends, so the date filter never hides more than before.
    pub(super) fn vector_windows(&self, vectors: &[VectorRecord]) -> Vec<Window> {
        let windows = Windows::new(&self.entities, &self.relations);
        vectors
            .iter()
            .map(|record| match record.kind {
                VectorKind::Chunk => self
                    .chunk_positions
                    .get(&record.id)
                    .map(|&position| self.chunks[position].window),
                VectorKind::Entity => windows.entities.get(record.id.as_str()).copied(),
                VectorKind::Relation => windows.relations.get(&record.id).copied(),
            })
            .map(Option::unwrap_or_default)
            .collect()
    }

    /// Write the validity windows into the payload of the stored Qdrant points.
    ///
    /// Only payloads are read and written, so this upgrades a collection
    /// written before the payload had a window without loading a vector; it
    /// works on a workspace opened for approximate queries, and loads the
    /// graph records for it. Returns the number of points updated.
    ///
    /// # Errors
    ///
    /// The workspace has no Qdrant store or is a date-filtered view (its
    /// records would give partial windows), or a store request fails.
    pub fn sync_vector_windows(&self) -> Result<usize> {
        let Some(qdrant) = &self.qdrant else {
            return Err(Error::Message(
                "the workspace stores no vectors in Qdrant".into(),
            ));
        };
        if self.read_only {
            return Err(Error::Message(
                "a date-filtered view has partial windows; open the workspace without a date"
                    .into(),
            ));
        }
        let loaded;
        let (entities, relations) = match (&self.graph, self.ann_limit) {
            // An approximate-query workspace reads graph rows by key only.
            (Some(graph), Some(_)) => {
                loaded = graph.load()?;
                (loaded.0.as_slice(), loaded.1.as_slice())
            }
            _ => (self.entities.as_slice(), self.relations.as_slice()),
        };
        let windows = Windows::new(entities, relations);
        let mut entries: Vec<(VectorKind, String, Window)> = Vec::with_capacity(
            self.chunks.len() + windows.entities.len() + windows.relations.len(),
        );
        for chunk in &self.chunks {
            entries.push((VectorKind::Chunk, chunk.id.clone(), chunk.window));
        }
        for (name, window) in windows.entities {
            entries.push((VectorKind::Entity, name.to_string(), window));
        }
        for (id, window) in windows.relations {
            entries.push((VectorKind::Relation, id, window));
        }
        qdrant.sync_windows(entries)
    }
}
