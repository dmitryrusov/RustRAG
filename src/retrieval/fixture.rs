//! JSON fixture for `rustrag retrieve` and end-to-end retrieval tests.
//!
//! The fixture is the storage snapshot: entities, relations and chunks with
//! their vectors. It lets the CLI exercise the full mode pipeline without a
//! database, and it is the format the Python reference can be fed as well.

use serde::Deserialize;

use crate::error::{Error, Result};
use crate::retrieval::graph::{Chunk, Entity, MemoryGraph, Relation, VectorIndex};
use crate::retrieval::select::ChunkPick;
use crate::retrieval::{
    retrieve, RetrievalMode, RetrievalOptions, RetrievalQuery, RetrievalResult,
};

/// One entity with its embedding.
#[derive(Clone, Debug, Deserialize)]
pub struct EntityFixture {
    /// Entity name.
    pub name: String,
    /// Entity type.
    #[serde(default)]
    pub entity_type: String,
    /// Description.
    #[serde(default)]
    pub description: String,
    /// Chunks that mention the entity.
    #[serde(default)]
    pub source_ids: Vec<String>,
    /// Source file.
    #[serde(default)]
    pub file_path: String,
    /// Entity embedding.
    #[serde(default)]
    pub vector: Vec<f32>,
}

/// One relation with its embedding.
#[derive(Clone, Debug, Deserialize)]
pub struct RelationFixture {
    /// Source entity.
    pub src: String,
    /// Target entity.
    pub tgt: String,
    /// Description.
    #[serde(default)]
    pub description: String,
    /// Keywords.
    #[serde(default)]
    pub keywords: String,
    /// Edge weight.
    #[serde(default = "one")]
    pub weight: f64,
    /// Chunks that mention the relation.
    #[serde(default)]
    pub source_ids: Vec<String>,
    /// Source file.
    #[serde(default)]
    pub file_path: String,
    /// Relation embedding.
    #[serde(default)]
    pub vector: Vec<f32>,
}

/// One chunk with its embedding.
#[derive(Clone, Debug, Deserialize)]
pub struct ChunkFixture {
    /// Chunk id.
    pub id: String,
    /// Chunk text.
    #[serde(default)]
    pub content: String,
    /// Source file.
    #[serde(default)]
    pub file_path: String,
    /// Chunk embedding.
    #[serde(default)]
    pub vector: Vec<f32>,
    /// Parent heading breadcrumb.
    #[serde(default)]
    pub content_headings: Option<String>,
}

/// A complete retrieval query over an in-memory store snapshot.
#[derive(Clone, Debug, Deserialize)]
pub struct RetrievalFixture {
    /// `local`, `global`, `hybrid`, `mix` or `naive`.
    pub mode: String,
    /// Entities/relations per store.
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    /// Vector chunks to retrieve.
    #[serde(default = "default_chunk_top_k")]
    pub chunk_top_k: usize,
    /// Chunks per KG group.
    #[serde(default = "default_related")]
    pub related_chunk_number: usize,
    /// `vector` or `weight`.
    #[serde(default = "default_pick")]
    pub pick: String,
    /// Low-level keywords.
    #[serde(default)]
    pub low_keywords: String,
    /// High-level keywords.
    #[serde(default)]
    pub high_keywords: String,
    /// Low-level keyword embedding.
    #[serde(default)]
    pub low_vector: Option<Vec<f32>>,
    /// High-level keyword embedding.
    #[serde(default)]
    pub high_vector: Option<Vec<f32>>,
    /// Query embedding.
    #[serde(default)]
    pub query_vector: Option<Vec<f32>>,
    /// Similarity threshold for all three stores.
    #[serde(default)]
    pub threshold: f32,
    /// Entities.
    #[serde(default)]
    pub entities: Vec<EntityFixture>,
    /// Relations.
    #[serde(default)]
    pub relations: Vec<RelationFixture>,
    /// Chunks.
    #[serde(default)]
    pub chunks: Vec<ChunkFixture>,
}

impl RetrievalFixture {
    /// Run the fixture against fresh in-memory stores.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Message`] for an unknown mode or pick method.
    pub fn run(&self) -> Result<RetrievalResult> {
        let mode = RetrievalMode::parse(&self.mode)
            .ok_or_else(|| Error::Message(format!("unknown retrieval mode: {}", self.mode)))?;
        let pick = ChunkPick::parse(&self.pick)
            .ok_or_else(|| Error::Message(format!("unknown chunk pick method: {}", self.pick)))?;

        let mut graph = MemoryGraph::new();
        let mut entity_index = VectorIndex::new(self.threshold);
        for item in &self.entities {
            let entity = Entity {
                name: item.name.clone(),
                entity_type: item.entity_type.clone(),
                description: item.description.clone(),
                source_ids: item.source_ids.clone(),
                file_path: item.file_path.clone(),
                created_at: None,
            };
            graph.add_entity(entity.clone());
            if !item.vector.is_empty() {
                entity_index.insert(item.name.clone(), item.vector.clone(), entity);
            }
        }

        let mut relation_index = VectorIndex::new(self.threshold);
        for item in &self.relations {
            let relation = Relation {
                src: item.src.clone(),
                tgt: item.tgt.clone(),
                description: item.description.clone(),
                keywords: item.keywords.clone(),
                weight: item.weight,
                source_ids: item.source_ids.clone(),
                file_path: item.file_path.clone(),
                created_at: None,
            };
            graph.add_relation(relation.clone());
            if !item.vector.is_empty() {
                let id = format!("{}→{}", item.src, item.tgt);
                relation_index.insert(id, item.vector.clone(), relation);
            }
        }

        let mut chunk_index = VectorIndex::new(self.threshold);
        for item in &self.chunks {
            let chunk = Chunk {
                id: item.id.clone(),
                content: item.content.clone(),
                file_path: item.file_path.clone(),
                created_at: None,
                content_headings: item.content_headings.clone(),
            };
            if !item.vector.is_empty() {
                chunk_index.insert(item.id.clone(), item.vector.clone(), chunk);
            }
        }

        let options = RetrievalOptions {
            mode,
            top_k: self.top_k,
            chunk_top_k: self.chunk_top_k,
            related_chunk_number: self.related_chunk_number,
            pick,
            ..Default::default()
        };
        let query = RetrievalQuery {
            low_keywords: self.low_keywords.clone(),
            high_keywords: self.high_keywords.clone(),
            low_vector: self.low_vector.clone(),
            high_vector: self.high_vector.clone(),
            query_vector: self.query_vector.clone(),
        };
        Ok(retrieve(
            &graph,
            &entity_index,
            &relation_index,
            &chunk_index,
            &options,
            &query,
        ))
    }
}

fn one() -> f64 {
    1.0
}

fn default_top_k() -> usize {
    40
}

fn default_chunk_top_k() -> usize {
    20
}

fn default_related() -> usize {
    5
}

fn default_pick() -> String {
    "vector".into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixture_runs_local_mode() {
        let raw = r#"{
            "mode": "local",
            "top_k": 4,
            "related_chunk_number": 2,
            "pick": "weight",
            "threshold": 0.5,
            "low_keywords": "договор",
            "low_vector": [1.0, 0.0],
            "entities": [
                {"name": "договор", "source_ids": ["c1"], "vector": [1.0, 0.0]},
                {"name": "аренда", "source_ids": ["c2"], "vector": [0.0, 1.0]}
            ],
            "relations": [
                {"src": "договор", "tgt": "аренда", "source_ids": ["c2"], "vector": [1.0, 0.0]}
            ],
            "chunks": [
                {"id": "c1", "content": "о договоре", "vector": [1.0, 0.0]},
                {"id": "c2", "content": "об аренде", "vector": [0.0, 1.0]}
            ]
        }"#;
        let fixture: RetrievalFixture = serde_json::from_str(raw).unwrap();
        let result = fixture.run().unwrap();
        assert_eq!(result.mode, RetrievalMode::Local);
        assert_eq!(result.entities.len(), 1);
        assert_eq!(result.relations.len(), 1);
        let ids: Vec<_> = result
            .chunks
            .iter()
            .map(|item| item.chunk.id.as_str())
            .collect();
        assert_eq!(ids, vec!["c1", "c2"]);
    }
}
