//! Offline ingestion pipeline: chunking, rule extraction and local embeddings.
//!
//! the source's server extracts entities with an LLM and embeds records with a
//! provider. This crate has neither, so the pipeline is a deterministic local
//! substitute:
//!
//! | Stage | Implementation | Honest label |
//! |---|---|---|
//! | entities/relations | capitalised runs, quotes, legal references | `extraction: "rules"` |
//! | embeddings | signed feature hashing over BM25 terms | `embedding: "local-hash"` |
//!
//! It exists so the bundled WebUI and the REST API can fill the graph and the
//! vector branch without an external service, and so upload/delete/edit stop
//! returning `501`. The contracts are the same as for an external pipeline: a
//! record inherits its chunk's window, vectors are keyed by chunk id, entity
//! name and sorted relation endpoints.

pub mod embed;
pub mod extract;
pub mod llm;

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::bm25::Analyzer;
use crate::error::Result;
use crate::store::records::{StoredEntity, StoredRelation, VectorKind, VectorRecord};
use crate::store::workspace::Workspace;
use crate::store::{chunk_document, IndexOptions};

pub use embed::{relation_vector_id, LocalEmbedder};
pub use extract::{extract_chunk, CandidateEntity, CandidateRelation, ChunkExtraction};
pub use llm::{extract_chunk_with_llm, LlmPipelineReport};

use crate::edition::DocumentMeta;

/// Default number of chunks sent to the provider at the same time.
pub const DEFAULT_LLM_CONCURRENCY: usize = 4;

/// Pipeline settings persisted in `meta.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineConfig {
    /// Run rule-based entity/relation extraction.
    pub extract: bool,
    /// Embedding dimension; `0` disables the vector branch.
    pub embed_dimensions: usize,
    /// Parallel provider requests per document; ignored by the rule extractor.
    ///
    /// Kept in the persisted config so reopening a workspace does not reset the
    /// value chosen for it. Older `meta.json` files default to
    /// [`DEFAULT_LLM_CONCURRENCY`].
    #[serde(default = "default_llm_concurrency")]
    pub llm_concurrency: usize,
    /// Run a second provider pass that adds missed entities/relations.
    #[serde(default)]
    pub gleaning: bool,
    /// Embedding provider identity (`openai:frida`, `ollama:bge-m3`).
    ///
    /// `None` means the local hash embedder. A workspace can only be queried
    /// with the binding that produced its vectors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_binding: Option<String>,
}

fn default_llm_concurrency() -> usize {
    DEFAULT_LLM_CONCURRENCY
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            extract: true,
            embed_dimensions: 256,
            llm_concurrency: DEFAULT_LLM_CONCURRENCY,
            gleaning: false,
            embedding_binding: None,
        }
    }
}

impl PipelineConfig {
    /// Extraction on, embeddings of `dimensions` (or off when zero).
    pub fn new(extract: bool, embed_dimensions: usize) -> Self {
        Self {
            extract,
            embed_dimensions,
            llm_concurrency: DEFAULT_LLM_CONCURRENCY,
            gleaning: false,
            embedding_binding: None,
        }
    }

    /// Record the embedding provider that produced this workspace's vectors.
    pub fn with_embedding_binding(mut self, binding: Option<String>) -> Self {
        self.embedding_binding = binding;
        self
    }

    /// Enable the second (gleaning) provider pass.
    pub fn with_gleaning(mut self, gleaning: bool) -> Self {
        self.gleaning = gleaning;
        self
    }

    /// Bound simultaneous provider requests for one document.
    ///
    /// Values outside `1..=32` are clamped. Extraction results are reordered by
    /// chunk index, so concurrency never changes the recorded graph.
    pub fn with_llm_concurrency(mut self, concurrency: usize) -> Self {
        self.llm_concurrency = concurrency.clamp(1, 32);
        self
    }
}

/// What one pipelined document added.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct PipelineReport {
    /// Chunks written (deduplicated chunks are not counted again by the store).
    pub chunks: usize,
    /// Entity records extracted.
    pub entities: usize,
    /// Relation records extracted.
    pub relations: usize,
    /// Vectors written.
    pub vectors: usize,
}

/// Index one document through the local pipeline.
///
/// The caller is responsible for [`Workspace::save`]; the API saves after every
/// request, bulk importers save once.
///
/// # Errors
///
/// Chunking, BM25 analysis or workspace insert failures.
pub fn index_document(
    workspace: &mut Workspace,
    text: &str,
    source: &str,
    meta: DocumentMeta,
    analyzer: &Analyzer,
    options: &IndexOptions,
    config: PipelineConfig,
) -> Result<PipelineReport> {
    if workspace
        .pipeline_config()
        .and_then(|config| config.embedding_binding)
        .is_some()
    {
        return Err(crate::error::Error::Message(
            "this workspace uses provider embeddings; index it through `serve` so the \
             provider produces the vectors"
                .into(),
        ));
    }
    let (document, chunks) = chunk_document(text, source, meta, analyzer, options)?;
    let extractions = if config.extract {
        chunks
            .iter()
            .map(|chunk| extract_chunk(&chunk.content, document.code.as_deref()))
            .collect()
    } else {
        vec![ChunkExtraction::default(); chunks.len()]
    };
    let (entities, relations, vectors) = assemble(
        workspace,
        &document,
        &chunks,
        extractions,
        analyzer,
        config.clone(),
        None,
    );
    let report = PipelineReport {
        chunks: chunks.len(),
        entities: entities.len(),
        relations: relations.len(),
        vectors: vectors.len(),
    };
    workspace.add_document(document, chunks, entities, relations, vectors)?;
    if config.extract || config.embed_dimensions > 0 {
        workspace.set_pipeline_config(config);
    }
    Ok(report)
}

/// Chunk and rule-extract a document without writing or embedding it.
///
/// The result has the same shape as [`llm::LlmPrepared`], so the worker can
/// embed it with a provider and commit it through
/// [`llm::commit_with_vectors`].
///
/// # Errors
///
/// Chunking, tokenizer or BM25 analysis failures.
pub fn prepare_rules(
    text: &str,
    source: &str,
    meta: DocumentMeta,
    analyzer: &Analyzer,
    options: &IndexOptions,
    config: PipelineConfig,
) -> Result<llm::LlmPrepared> {
    let (document, chunks) = chunk_document(text, source, meta, analyzer, options)?;
    let extractions = if config.extract {
        chunks
            .iter()
            .map(|chunk| extract_chunk(&chunk.content, document.code.as_deref()))
            .collect()
    } else {
        vec![ChunkExtraction::default(); chunks.len()]
    };
    Ok(llm::LlmPrepared {
        document,
        chunks,
        extractions,
        llm_chunks: 0,
        fallback_chunks: 0,
        errors: Vec::new(),
    })
}

/// Embed a prepared document with a provider before the write lock.
///
/// Keys match what [`assemble`] would use locally: chunk ids, entity names and
/// sorted relation endpoint ids. The order of the returned records is stable
/// (chunks, then entities, then relations) but callers key them by
/// `(kind, id)`, not by position.
///
/// # Errors
///
/// Provider failures or inconsistent vector dimensions.
pub async fn embed_prepared(
    prepared: &llm::LlmPrepared,
    client: &crate::embed::EmbeddingClient,
) -> Result<Vec<VectorRecord>> {
    let mut keys: Vec<(VectorKind, String)> = Vec::new();
    let mut texts: Vec<String> = Vec::new();
    for chunk in &prepared.chunks {
        keys.push((VectorKind::Chunk, chunk.id.clone()));
        texts.push(chunk.content.clone());
    }

    let mut entities: HashMap<String, (String, Vec<String>)> = HashMap::new();
    for extraction in &prepared.extractions {
        for candidate in &extraction.entities {
            entities
                .entry(candidate.name.clone())
                .or_insert_with(|| (candidate.entity_type.clone(), Vec::new()))
                .1
                .push(candidate.description.clone());
        }
    }
    for (name, (entity_type, descriptions)) in &entities {
        let joined = descriptions
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n");
        keys.push((VectorKind::Entity, name.clone()));
        texts.push(format!("{name}\n{entity_type}\n{joined}"));
    }

    let mut relations: HashMap<String, (String, String, String, String)> = HashMap::new();
    for extraction in &prepared.extractions {
        for candidate in &extraction.relations {
            relations
                .entry(relation_vector_id(&candidate.src, &candidate.tgt))
                .or_insert_with(|| {
                    (
                        candidate.src.clone(),
                        candidate.tgt.clone(),
                        candidate.description.clone(),
                        candidate.keywords.clone(),
                    )
                });
        }
    }
    for (id, (src, tgt, description, keywords)) in &relations {
        keys.push((VectorKind::Relation, id.clone()));
        texts.push(format!("{src} {tgt}\n{keywords}\n{description}"));
    }

    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let vectors = client.embed(&texts).await?;
    if vectors.len() != keys.len() {
        return Err(crate::error::Error::Message(format!(
            "embedding provider returned {} vectors for {} records",
            vectors.len(),
            keys.len()
        )));
    }
    Ok(keys
        .into_iter()
        .zip(vectors)
        .map(|((kind, id), vector)| VectorRecord { kind, id, vector })
        .collect())
}

/// Turn per-chunk extractions into records and vectors.
///
/// Shared by the rule pipeline and the LLM pipeline. `workspace` is read-only:
/// it is consulted to avoid duplicating graph rows when a document is
/// re-indexed.
#[allow(clippy::too_many_arguments)]
pub(super) fn assemble(
    workspace: &Workspace,
    document: &crate::store::DocumentRecord,
    chunks: &[crate::store::StoredChunk],
    extractions: Vec<ChunkExtraction>,
    analyzer: &Analyzer,
    config: PipelineConfig,
    precomputed: Option<Vec<VectorRecord>>,
) -> (Vec<StoredEntity>, Vec<StoredRelation>, Vec<VectorRecord>) {
    let code = document.code.as_deref();
    let embed_local = precomputed.is_none() && config.embed_dimensions > 0;
    let embedder = LocalEmbedder::new(config.embed_dimensions.max(1));
    let mut entities = Vec::new();
    let mut relations = Vec::new();
    let mut vectors = precomputed.unwrap_or_default();
    let mut entity_text: HashMap<String, (String, Vec<String>)> = HashMap::new();
    let mut relation_text: HashMap<String, (String, String, String, String)> = HashMap::new();

    for (chunk, extraction) in chunks.iter().zip(extractions) {
        for candidate in extraction.entities {
            entity_text
                .entry(candidate.name.clone())
                .or_insert_with(|| (candidate.entity_type.clone(), Vec::new()))
                .1
                .push(candidate.description.clone());
            entities.push(StoredEntity {
                name: candidate.name,
                document_id: Some(document.id.clone()),
                entity_type: candidate.entity_type,
                description: candidate.description,
                source_ids: vec![chunk.id.clone()],
                file_path: document.source.clone(),
                window: chunk.window,
            });
        }
        for candidate in extraction.relations {
            let id = relation_vector_id(&candidate.src, &candidate.tgt);
            relation_text.entry(id).or_insert_with(|| {
                (
                    candidate.src.clone(),
                    candidate.tgt.clone(),
                    candidate.description.clone(),
                    candidate.keywords.clone(),
                )
            });
            relations.push(StoredRelation {
                src: candidate.src,
                tgt: candidate.tgt,
                document_id: Some(document.id.clone()),
                description: candidate.description,
                keywords: candidate.keywords,
                weight: candidate.weight,
                source_ids: vec![chunk.id.clone()],
                file_path: document.source.clone(),
                window: chunk.window,
            });
        }
        if embed_local {
            vectors.push(VectorRecord {
                kind: VectorKind::Chunk,
                id: chunk.id.clone(),
                vector: embedder.embed(analyzer, &chunk.content, code),
            });
        }
    }

    if embed_local {
        for (name, (entity_type, descriptions)) in &entity_text {
            let joined = descriptions
                .iter()
                .take(3)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n");
            vectors.push(VectorRecord {
                kind: VectorKind::Entity,
                id: name.clone(),
                vector: embedder.embed_entity(analyzer, name, &joined, entity_type),
            });
        }
        for (id, (src, tgt, description, keywords)) in &relation_text {
            vectors.push(VectorRecord {
                kind: VectorKind::Relation,
                id: id.clone(),
                vector: embedder.embed_relation(analyzer, src, tgt, description, keywords),
            });
        }
    }

    // Re-indexing the same document must not duplicate its graph rows. A shared
    // chunk owned by a different document has a different document_id and is
    // kept.
    entities.retain(|entity| {
        !workspace.entities().iter().any(|existing| {
            existing.name == entity.name
                && existing.document_id == entity.document_id
                && existing.source_ids == entity.source_ids
        })
    });
    relations.retain(|relation| {
        !workspace.relations().iter().any(|existing| {
            existing.src == relation.src
                && existing.tgt == relation.tgt
                && existing.document_id == relation.document_id
                && existing.source_ids == relation.source_ids
        })
    });

    (entities, relations, vectors)
}

/// Embed a query with the workspace's recorded dimension.
///
/// Returns `None` when the workspace has no vectors; callers then stay on the
/// BM25 branch instead of silently querying an empty vector store.
pub fn embed_query(workspace: &Workspace, analyzer: &Analyzer, text: &str) -> Option<Vec<f32>> {
    if workspace
        .pipeline_config()
        .and_then(|config| config.embedding_binding)
        .is_some()
    {
        return None;
    }
    let dimensions = workspace.embedding_dimensions()?;
    Some(LocalEmbedder::new(dimensions).embed(analyzer, text, None))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edition::Date;
    use crate::ru_lemma::Lemmatizer;
    use crate::store::Workspace;

    fn analyzer() -> Analyzer {
        Analyzer::new(Lemmatizer::new(None))
    }

    fn temp(name: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "rustrag-pipeline-{}-{name}-{nanos}",
            std::process::id()
        ))
    }

    #[test]
    fn pipeline_fills_entities_relations_and_vectors() {
        let root = temp("fill");
        let mut workspace = Workspace::create(&root).unwrap();
        let report = index_document(
            &mut workspace,
            "Должник ООО «Ромашка» не исполнил обязательство. Суд применил ст. 395 ГК РФ.",
            "docs/claim.txt",
            DocumentMeta::default(),
            &analyzer(),
            &IndexOptions::default(),
            PipelineConfig::default(),
        )
        .unwrap();
        assert!(report.chunks > 0);
        assert!(report.entities > 0);
        assert!(report.relations > 0);
        assert!(report.vectors > 0);
        assert_eq!(workspace.entities().len(), report.entities);
        assert_eq!(workspace.pipeline_config(), Some(PipelineConfig::default()));

        let before = workspace.entities().len();
        index_document(
            &mut workspace,
            "Должник ООО «Ромашка» не исполнил обязательство. Суд применил ст. 395 ГК РФ.",
            "docs/claim.txt",
            DocumentMeta::default(),
            &analyzer(),
            &IndexOptions::default(),
            PipelineConfig::default(),
        )
        .unwrap();
        assert_eq!(workspace.entities().len(), before);

        let vector = embed_query(&workspace, &analyzer(), "должник не исполнил").unwrap();
        assert_eq!(vector.len(), 256);
        let result = workspace.retrieve(
            &crate::retrieval::RetrievalOptions::default(),
            &crate::retrieval::RetrievalQuery {
                low_keywords: "должник".into(),
                high_keywords: "должник".into(),
                low_vector: Some(vector.clone()),
                high_vector: Some(vector.clone()),
                query_vector: Some(vector),
            },
            Date::today(),
            0.0,
        );
        assert!(!result.is_empty());
        let _ = std::fs::remove_dir_all(root);
    }
}
