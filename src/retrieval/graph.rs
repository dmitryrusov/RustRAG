//! In-memory graph and vector indexes for the retrieval core.
//!
//! These are deliberately small reference implementations, not the final
//! storage layer: they make the selection algorithms testable before file,
//! Postgres, Neo4j or Qdrant backends exist. The shapes mirror what
//! `BaseGraphStorage` and `BaseVectorStorage` expose, so a real backend can
//! implement the same queries later.

use std::collections::{HashMap, HashSet};

/// A knowledge-graph entity.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Entity {
    /// Canonical entity name (the graph key).
    pub name: String,
    /// Entity type as extracted by the LLM.
    pub entity_type: String,
    /// Merged description.
    pub description: String,
    /// Chunks that mention the entity, in graph order.
    pub source_ids: Vec<String>,
    /// Source file path.
    pub file_path: String,
    /// Optional timestamp string from the extractor.
    pub created_at: Option<String>,
}

impl Entity {
    /// True for a phantom: a relation endpoint with no entity of its own.
    pub fn is_phantom(&self) -> bool {
        crate::entity::is_phantom_type(&self.entity_type)
    }
}

/// A knowledge-graph relation.
#[derive(Clone, Debug, PartialEq)]
pub struct Relation {
    /// Source entity name.
    pub src: String,
    /// Target entity name.
    pub tgt: String,
    /// Merged description.
    pub description: String,
    /// Relation keywords, if the extractor produced them.
    pub keywords: String,
    /// Edge weight (defaults to `1.0` in the reference implementation).
    pub weight: f64,
    /// Chunks that mention the relation.
    pub source_ids: Vec<String>,
    /// Source file path.
    pub file_path: String,
    /// Optional timestamp string from the extractor.
    pub created_at: Option<String>,
}

impl Default for Relation {
    fn default() -> Self {
        Self {
            src: String::new(),
            tgt: String::new(),
            description: String::new(),
            keywords: String::new(),
            weight: 1.0,
            source_ids: Vec::new(),
            file_path: String::new(),
            created_at: None,
        }
    }
}

/// A text chunk.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Chunk {
    /// Chunk id.
    pub id: String,
    /// Chunk text.
    pub content: String,
    /// Source file path.
    pub file_path: String,
    /// Optional timestamp string.
    pub created_at: Option<String>,
    /// Parent heading breadcrumb (`h1 → h2`), when the source had headings.
    pub content_headings: Option<String>,
}

/// An entity together with its graph degree, which the reference implementation calls `rank`.
#[derive(Clone, Debug, PartialEq)]
pub struct EntityHit {
    /// Entity data.
    pub entity: Entity,
    /// Degree of the entity node (`rank` in the reference implementation).
    pub rank: usize,
}

/// A relation together with its edge degree (`rank` in the reference implementation).
#[derive(Clone, Debug, PartialEq)]
pub struct RelationHit {
    /// Relation data.
    pub relation: Relation,
    /// Degree of the edge (`rank` in the reference implementation).
    pub rank: usize,
}

impl RelationHit {
    /// Edge weight, defaulting to `1.0`.
    pub fn weight(&self) -> f64 {
        self.relation.weight
    }
}

/// The unordered graph key of a relation.
///
/// The reference implementation de-duplicates edges by `tuple(sorted((src, tgt)))`, so the pair must
/// be normalized before it reaches a map.
pub fn pair_key(left: &str, right: &str) -> (String, String) {
    if left <= right {
        (left.to_string(), right.to_string())
    } else {
        (right.to_string(), left.to_string())
    }
}

/// A minimal in-memory knowledge graph.
///
/// Adjacency is stored in insertion order, and selection uses that order for
/// ties. That is what makes the result deterministic; a real backend must fix
/// its own iteration order and document it.
#[derive(Clone, Debug, Default)]
pub struct MemoryGraph {
    entities: HashMap<String, Entity>,
    relations: HashMap<(String, String), Relation>,
    adjacency: HashMap<String, Vec<String>>,
    degree: HashMap<String, usize>,
}

impl MemoryGraph {
    /// Create an empty graph.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or replace an entity.
    pub fn add_entity(&mut self, entity: Entity) {
        self.adjacency.entry(entity.name.clone()).or_default();
        self.entities.insert(entity.name.clone(), entity);
    }

    /// Insert or replace a relation.
    ///
    /// The pair is normalized, so `a -> b` and `b -> a` are the same edge; the
    /// first direction seen is preserved for provenance.
    pub fn add_relation(&mut self, relation: Relation) {
        let key = pair_key(&relation.src, &relation.tgt);
        let is_new = self.relations.insert(key, relation.clone()).is_none();
        if !is_new {
            return;
        }
        self.add_neighbour(&relation.src, &relation.tgt);
        if relation.src != relation.tgt {
            self.add_neighbour(&relation.tgt, &relation.src);
        }
        *self.degree.entry(relation.src.clone()).or_insert(0) += 1;
        if relation.src != relation.tgt {
            *self.degree.entry(relation.tgt.clone()).or_insert(0) += 1;
        }
    }

    /// Only a pair seen for the first time gets here, and a pair is one edge in
    /// both directions, so `neighbour` is not in the list yet: no scan.
    fn add_neighbour(&mut self, node: &str, neighbour: &str) {
        self.adjacency
            .entry(node.to_string())
            .or_default()
            .push(neighbour.to_string());
    }

    /// Number of entities.
    pub fn entity_count(&self) -> usize {
        self.entities.len()
    }

    /// Number of relations.
    pub fn relation_count(&self) -> usize {
        self.relations.len()
    }

    /// Entity by name.
    pub fn entity(&self, name: &str) -> Option<&Entity> {
        self.entities.get(name)
    }

    /// Override the degree of a node.
    ///
    /// A graph built from a slice of the stored graph counts only the edges
    /// it holds; the caller that knows the full degree sets it here, so the
    /// ranking by degree matches the full graph.
    pub fn set_degree(&mut self, name: &str, degree: usize) {
        self.degree.insert(name.to_string(), degree);
    }

    /// Graph degree of a node (`rank` in the reference implementation).
    pub fn degree(&self, name: &str) -> usize {
        self.degree.get(name).copied().unwrap_or(0)
    }

    /// Entities in the given order, skipping missing names, with their degrees.
    pub fn node_hits(&self, names: &[String]) -> Vec<EntityHit> {
        let mut out = Vec::new();
        for name in names {
            if let Some(entity) = self.entities.get(name) {
                out.push(EntityHit {
                    entity: entity.clone(),
                    rank: self.degree(name),
                });
            }
        }
        out
    }

    /// Edges incident to any of `entity_names`, de-duplicated and ranked.
    ///
    /// This is the port of `_find_most_related_edges_from_entities`: encounter
    /// order fixes ties, then `(rank, weight)` sorts descending.
    pub fn related_edges(&self, entity_names: &[String]) -> Vec<RelationHit> {
        let mut seen: HashSet<(String, String)> = HashSet::new();
        let mut pairs = Vec::new();
        for name in entity_names {
            if let Some(neighbours) = self.adjacency.get(name) {
                for neighbour in neighbours {
                    let pair = pair_key(name, neighbour);
                    if seen.insert(pair.clone()) {
                        pairs.push(pair);
                    }
                }
            }
        }

        let mut hits = Vec::new();
        for pair in pairs {
            if let Some(relation) = self.relations.get(&pair) {
                let mut relation = relation.clone();
                // the reference implementation reports `src_tgt` as the sorted pair, regardless of the
                // direction the extractor wrote.
                if relation.src != pair.0 {
                    std::mem::swap(&mut relation.src, &mut relation.tgt);
                }
                hits.push(RelationHit {
                    rank: self.degree.get(&relation.src).copied().unwrap_or(0)
                        + self.degree.get(&relation.tgt).copied().unwrap_or(0),
                    relation,
                });
            }
        }
        hits.sort_by(|a, b| {
            b.rank.cmp(&a.rank).then_with(|| {
                b.weight()
                    .partial_cmp(&a.weight())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        });
        hits
    }

    /// Entities named by the given relations, in first-mention order.
    ///
    /// The port of `_find_most_related_entities_from_relationships`: relations
    /// contribute `src` then `tgt`; missing nodes are skipped silently.
    pub fn related_entities(&self, relations: &[RelationHit]) -> Vec<Entity> {
        let mut seen: HashSet<&str> = HashSet::new();
        let mut out = Vec::new();
        for hit in relations {
            for name in [&hit.relation.src, &hit.relation.tgt] {
                if seen.insert(name.as_str()) {
                    if let Some(entity) = self.entities.get(name) {
                        out.push(entity.clone());
                    }
                }
            }
        }
        out
    }
}

/// One stored vector and its payload.
#[derive(Clone, Debug)]
struct VectorItem<T> {
    vector: Vec<f32>,
    payload: T,
}

/// One vector-search result.
#[derive(Clone, Debug)]
pub struct VectorHit<T> {
    /// Cosine similarity.
    pub similarity: f64,
    /// Stored payload.
    pub payload: T,
}

/// A tiny cosine-similarity vector index.
///
/// Ties keep insertion order, matching the source's stable Python sorts for the
/// vector stores used in the reference harness.
pub struct VectorIndex<T> {
    items: Vec<VectorItem<T>>,
    positions: HashMap<String, usize>,
    threshold: f32,
    partial: bool,
}

impl<T: Clone> VectorIndex<T> {
    /// Create an index that drops hits below `threshold`.
    pub fn new(threshold: f32) -> Self {
        Self {
            items: Vec::new(),
            positions: HashMap::new(),
            threshold,
            partial: false,
        }
    }

    /// Declare that the index holds vectors for a pre-ranked subset only.
    ///
    /// The candidate-scoped (ANN) snapshot fetches, for KG-related chunks,
    /// only the vectors that can win the similarity pick; the other related
    /// chunks are present as payloads with an empty vector. In a partial index
    /// a missing vector means "ranked below the fetched ones", not "store
    /// mismatch", so [`vector_map`](Self::vector_map) skips it instead of
    /// disabling VECTOR selection for the whole group list.
    pub fn mark_partial(&mut self) {
        self.partial = true;
    }

    /// Whether [`mark_partial`](Self::mark_partial) was called.
    pub fn is_partial(&self) -> bool {
        self.partial
    }

    /// True when an item with this id is stored (with or without a vector).
    pub fn contains(&self, id: &str) -> bool {
        self.positions.contains_key(id)
    }

    /// Number of stored vectors.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// True when no vector is stored.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Insert or replace a vector by id.
    pub fn insert(&mut self, id: impl Into<String>, vector: Vec<f32>, payload: T) {
        let id = id.into();
        if let Some(&position) = self.positions.get(&id) {
            self.items[position] = VectorItem { vector, payload };
            return;
        }
        let position = self.items.len();
        self.positions.insert(id, position);
        self.items.push(VectorItem { vector, payload });
    }

    /// Payload by id.
    pub fn get(&self, id: &str) -> Option<&T> {
        self.positions
            .get(id)
            .map(|&position| &self.items[position].payload)
    }

    /// Vectors for the requested ids, or `None` when any id is missing.
    ///
    /// `pick_by_vector_similarity` aborts and falls back to weighted polling when
    /// a referenced chunk has no vector, so the distinction between "empty" and
    /// "incomplete" must survive.
    ///
    /// A [partial](Self::mark_partial) index returns the vectors it has and
    /// omits ids that are missing or stored without a vector.
    pub fn vector_map(&self, ids: &[String]) -> Option<HashMap<String, Vec<f32>>> {
        let mut out = HashMap::with_capacity(ids.len());
        for id in ids {
            match self.positions.get(id) {
                Some(&position) => {
                    let vector = &self.items[position].vector;
                    if self.partial && vector.is_empty() {
                        continue;
                    }
                    out.insert(id.clone(), vector.clone());
                }
                None if self.partial => {}
                None => return None,
            }
        }
        Some(out)
    }

    /// Top hits for `vector`, ordered by similarity and then insertion order.
    pub fn query(&self, vector: &[f32], top_k: usize) -> Vec<VectorHit<T>> {
        self.query_where(vector, top_k, |_| true)
    }

    /// Top hits for `vector` among the payloads `keep` accepts.
    ///
    /// A payload that is not kept takes no place in the top `top_k`, so the order
    /// of the kept ones is the same as if the other payloads were not indexed.
    pub fn query_where(
        &self,
        vector: &[f32],
        top_k: usize,
        keep: impl Fn(&T) -> bool,
    ) -> Vec<VectorHit<T>> {
        if top_k == 0 || vector.is_empty() {
            return Vec::new();
        }
        let threshold = f64::from(self.threshold);
        let mut scored: Vec<(usize, f64)> = self
            .items
            .iter()
            .enumerate()
            .filter_map(|(index, item)| {
                if !keep(&item.payload) {
                    return None;
                }
                let similarity = cosine_similarity(vector, &item.vector)?;
                (similarity >= threshold).then_some((index, similarity))
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k);
        scored
            .into_iter()
            .map(|(index, similarity)| VectorHit {
                similarity,
                payload: self.items[index].payload.clone(),
            })
            .collect()
    }
}

/// Cosine similarity, or `None` for mismatched/empty/zero vectors.
pub fn cosine_similarity(left: &[f32], right: &[f32]) -> Option<f64> {
    if left.len() != right.len() || left.is_empty() {
        return None;
    }
    let mut dot = 0.0f64;
    let mut norm_left = 0.0f64;
    let mut norm_right = 0.0f64;
    for (&a, &b) in left.iter().zip(right) {
        let (a, b) = (f64::from(a), f64::from(b));
        dot += a * b;
        norm_left += a * a;
        norm_right += b * b;
    }
    let denominator = norm_left.sqrt() * norm_right.sqrt();
    if denominator == 0.0 || !denominator.is_finite() || !dot.is_finite() {
        return Some(0.0);
    }
    Some(dot / denominator)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entity(name: &str, sources: &[&str]) -> Entity {
        Entity {
            name: name.into(),
            source_ids: sources.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        }
    }

    fn relation(src: &str, tgt: &str, weight: f64, sources: &[&str]) -> Relation {
        Relation {
            src: src.into(),
            tgt: tgt.into(),
            weight,
            source_ids: sources.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn edges_are_deduplicated_and_ranked() {
        let mut graph = MemoryGraph::new();
        for name in ["a", "b", "c"] {
            graph.add_entity(entity(name, &[]));
        }
        graph.add_relation(relation("a", "b", 1.0, &["x"]));
        graph.add_relation(relation("a", "c", 5.0, &["y"]));
        graph.add_relation(relation("b", "c", 2.0, &["z"]));

        let hits = graph.related_edges(&["a".into(), "b".into()]);
        assert_eq!(hits.len(), 3);
        // All edges have degree 2, so weight decides.
        assert_eq!(hits[0].weight(), 5.0);
        assert_eq!(hits[1].weight(), 2.0);
        assert_eq!(hits[2].weight(), 1.0);
    }

    #[test]
    fn a_stored_degree_replaces_the_slice_degree_in_the_ranking() {
        // In the slice both edges have degree 2 and the heavier one wins;
        // `c` is a hub in the stored graph, which flips the order.
        let mut graph = MemoryGraph::new();
        for name in ["a", "b", "c"] {
            graph.add_entity(entity(name, &[]));
        }
        graph.add_relation(relation("a", "b", 5.0, &[]));
        graph.add_relation(relation("a", "c", 1.0, &[]));
        let heaviest = |graph: &MemoryGraph| graph.related_edges(&["a".into()])[0].weight();
        assert_eq!(heaviest(&graph), 5.0);

        graph.set_degree("c", 500);
        assert_eq!(graph.degree("c"), 500);
        let hits = graph.related_edges(&["a".into()]);
        assert_eq!(hits[0].weight(), 1.0);
        assert_eq!(hits[0].rank, 2 + 500);
        assert_eq!(graph.node_hits(&["c".into()])[0].rank, 500);
    }

    #[test]
    fn related_entities_keep_first_mention_order() {
        let mut graph = MemoryGraph::new();
        for name in ["a", "b", "c"] {
            graph.add_entity(entity(name, &[]));
        }
        graph.add_relation(relation("a", "b", 1.0, &[]));
        graph.add_relation(relation("b", "c", 1.0, &[]));
        let hits = graph.related_edges(&["a".into(), "b".into()]);
        let names: Vec<_> = graph
            .related_entities(&hits)
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert_eq!(names, vec!["a", "b", "c"]);
    }

    #[test]
    fn vector_search_is_ordered_and_thresholded() {
        let mut index = VectorIndex::new(0.5);
        index.insert("x", vec![1.0, 0.0], "x");
        index.insert("y", vec![0.0, 1.0], "y");
        index.insert("z", vec![0.9, 0.1], "z");
        let hits = index.query(&[1.0, 0.0], 10);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].payload, "x");
        assert_eq!(hits[1].payload, "z");
    }
}
