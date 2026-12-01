//! Mode-assembly tests for the retrieval core.
//!
//! The selection primitives have Python golden vectors (`tests/retrieval.rs`);
//! these tests pin how the modes wire them together: keyword fallbacks, branch
//! ownership and the final chunk order.

use rustrag::retrieval::graph::{Chunk, Entity, MemoryGraph, Relation, VectorIndex};
use rustrag::retrieval::select::{ChunkPick, ChunkSource};
use rustrag::retrieval::{
    resolve_kg_search_queries, retrieve, RetrievalMode, RetrievalOptions, RetrievalQuery,
};

fn chunk(id: &str) -> Chunk {
    Chunk {
        id: id.into(),
        content: format!("content of {id}"),
        ..Default::default()
    }
}

#[test]
fn keyword_fallbacks_match_reference() {
    let (entity, relation, from_high, from_low) =
        resolve_kg_search_queries(RetrievalMode::Local, "", "high");
    assert_eq!(entity, "high");
    assert!(relation.is_empty());
    assert!(from_high);
    assert!(!from_low);

    let (entity, relation, _, from_low) =
        resolve_kg_search_queries(RetrievalMode::Global, "low", "");
    assert!(entity.is_empty());
    assert_eq!(relation, "low");
    assert!(from_low);

    let (entity, relation, _, _) = resolve_kg_search_queries(RetrievalMode::Local, "low", "high");
    assert_eq!(entity, "low");
    assert!(relation.is_empty());
}

#[test]
fn naive_returns_vector_chunks_only() {
    let mut chunks = VectorIndex::new(0.0);
    chunks.insert("c1", vec![1.0, 0.0], chunk("c1"));
    let options = RetrievalOptions {
        mode: RetrievalMode::Naive,
        chunk_top_k: 1,
        ..Default::default()
    };
    let query = RetrievalQuery {
        query_vector: Some(vec![1.0, 0.0]),
        ..Default::default()
    };
    let graph = MemoryGraph::new();
    let entities = VectorIndex::new(0.0);
    let relations = VectorIndex::new(0.0);
    let result = retrieve(&graph, &entities, &relations, &chunks, &options, &query);
    assert_eq!(result.chunks.len(), 1);
    assert_eq!(result.chunks[0].chunk.id, "c1");
    assert_eq!(result.chunks[0].source, ChunkSource::Vector);
    assert!(result.entities.is_empty());
}

#[test]
fn local_mode_walks_entities_to_edges_to_chunks() {
    let mut graph = MemoryGraph::new();
    graph.add_entity(Entity {
        name: "договор".into(),
        description: "Договор".into(),
        source_ids: vec!["c1".into()],
        ..Default::default()
    });
    graph.add_entity(Entity {
        name: "аренда".into(),
        description: "Аренда".into(),
        source_ids: vec!["c2".into()],
        ..Default::default()
    });
    graph.add_relation(Relation {
        src: "договор".into(),
        tgt: "аренда".into(),
        description: "Аренда договора".into(),
        source_ids: vec!["c2".into()],
        ..Default::default()
    });

    let mut entities = VectorIndex::new(0.0);
    entities.insert(
        "договор",
        vec![1.0, 0.0],
        graph.entity("договор").unwrap().clone(),
    );
    let relations = VectorIndex::new(0.0);
    let mut chunks = VectorIndex::new(0.0);
    chunks.insert("c1", vec![1.0, 0.0], chunk("c1"));
    chunks.insert("c2", vec![0.0, 1.0], chunk("c2"));

    let options = RetrievalOptions {
        mode: RetrievalMode::Local,
        top_k: 5,
        related_chunk_number: 2,
        pick: ChunkPick::Weighted,
        ..Default::default()
    };
    let query = RetrievalQuery {
        low_keywords: "договор".into(),
        low_vector: Some(vec![1.0, 0.0]),
        ..Default::default()
    };
    let result = retrieve(&graph, &entities, &relations, &chunks, &options, &query);
    assert_eq!(result.entities.len(), 1);
    assert_eq!(result.relations.len(), 1);
    let ids: Vec<_> = result
        .chunks
        .iter()
        .map(|item| item.chunk.id.as_str())
        .collect();
    assert_eq!(ids, vec!["c1", "c2"]);
    assert_eq!(
        result.tracking.get("c1").map(|entry| entry.source),
        Some(ChunkSource::Entity)
    );
}

#[test]
fn mix_puts_vector_chunks_first() {
    let graph = MemoryGraph::new();
    let entities = VectorIndex::new(0.0);
    let relations = VectorIndex::new(0.0);
    let mut chunks = VectorIndex::new(0.0);
    chunks.insert("c1", vec![1.0, 0.0], chunk("c1"));
    chunks.insert("c2", vec![0.0, 1.0], chunk("c2"));
    let options = RetrievalOptions {
        mode: RetrievalMode::Mix,
        chunk_top_k: 2,
        ..Default::default()
    };
    let query = RetrievalQuery {
        query_vector: Some(vec![1.0, 0.0]),
        ..Default::default()
    };
    let result = retrieve(&graph, &entities, &relations, &chunks, &options, &query);
    let ids: Vec<_> = result
        .chunks
        .iter()
        .map(|item| item.chunk.id.as_str())
        .collect();
    assert_eq!(ids, vec!["c1", "c2"]);
    assert_eq!(
        result.tracking.get("c1").map(|entry| entry.source),
        Some(ChunkSource::Vector)
    );
}
