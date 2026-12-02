//! LLM-backed extraction, with the rule extractor as a fallback.
//!
//! The provider is optional: when it is configured, each chunk is sent to the
//! Chat Completions endpoint and the answer is parsed by the same tolerant JSON
//! path as any other extraction payload. A failed or empty answer falls back to
//! [`super::extract_chunk`] for that chunk, so a provider outage degrades the
//! graph instead of losing the document.

use std::sync::Arc;

use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::bm25::Analyzer;
use crate::edition::DocumentMeta;
use crate::error::{Error, Result};
use crate::extract::{process_json_extraction_from_text, Extraction};
use crate::llm::ChatClient;
use crate::store::records::{DocumentRecord, StoredChunk};
use crate::store::workspace::Workspace;
use crate::store::{chunk_document, IndexOptions};

use super::extract::{extract_chunk, CandidateEntity, CandidateRelation, ChunkExtraction};
use super::{assemble, PipelineConfig, PipelineReport};

/// Result of one LLM-pipelined document.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LlmPipelineReport {
    /// Chunk/entity/relation/vector counts.
    pub pipeline: PipelineReport,
    /// Chunks where the provider produced a parseable graph.
    pub llm_chunks: usize,
    /// Chunks that used the rule extractor.
    pub fallback_chunks: usize,
    /// Per-chunk provider errors; empty when every chunk succeeded.
    pub errors: Vec<String>,
}

/// Chunked and extracted document waiting for the workspace write lock.
///
/// `prepare` performs the network calls; `commit` only touches the workspace.
/// This split keeps a slow provider from holding a write guard over the whole
/// document.
#[derive(Clone, Debug)]
pub struct LlmPrepared {
    /// Document record.
    pub document: DocumentRecord,
    /// Chunks with BM25 terms.
    pub chunks: Vec<StoredChunk>,
    /// One extraction per chunk, in chunk order.
    pub extractions: Vec<ChunkExtraction>,
    /// Provider successes.
    pub llm_chunks: usize,
    /// Rule-extractor fallbacks.
    pub fallback_chunks: usize,
    /// Provider errors.
    pub errors: Vec<String>,
}

/// Run chunking and provider extraction without a workspace lock.
///
/// Chunks are sent with at most [`PipelineConfig::llm_concurrency`] requests in
/// flight. Completed results are put back in chunk order before assembly, so
/// parallelism cannot reorder nodes, edges or error reports.
///
/// # Errors
///
/// Chunking, tokenizer, or task failures. A provider error is not fatal: it
/// falls back to the rule extractor for that chunk.
#[allow(clippy::too_many_arguments)]
pub async fn prepare(
    text: &str,
    source: &str,
    meta: DocumentMeta,
    analyzer: &Analyzer,
    options: &IndexOptions,
    config: PipelineConfig,
    client: &ChatClient,
) -> Result<LlmPrepared> {
    let (document, chunks) = chunk_document(text, source, meta, analyzer, options)?;
    let (extractions, llm_chunks, fallback_chunks, errors) = if config.extract && !chunks.is_empty()
    {
        extract_chunks(&chunks, document.code.as_deref(), &config, client).await?
    } else {
        (
            vec![ChunkExtraction::default(); chunks.len()],
            0,
            0,
            Vec::new(),
        )
    };

    Ok(LlmPrepared {
        document,
        chunks,
        extractions,
        llm_chunks,
        fallback_chunks,
        errors,
    })
}

/// Extract every provided chunk through the provider, falling back to rules.
///
/// The returned vector is in chunk order. The tuple is
/// `(extractions, llm_chunks, fallback_chunks, errors)`.
///
/// Chunks are sent with at most [`PipelineConfig::llm_concurrency`] requests in
/// flight; the optional gleaning pass uses the same gate and runs concurrently
/// per chunk instead of serially after the first pass.
///
/// This is the pre-chunked counterpart of [`prepare`]: callers that must keep
/// exact chunk boundaries (for example table rows with merged cells) pass the
/// stored chunks instead of letting RustRAG re-chunk a joined document.
///
/// # Errors
///
/// A task join failure. Provider errors are not fatal: they fall back to the
/// rule extractor and are reported per chunk.
pub async fn extract_chunks(
    chunks: &[StoredChunk],
    code: Option<&str>,
    config: &PipelineConfig,
    client: &ChatClient,
) -> Result<(Vec<ChunkExtraction>, usize, usize, Vec<String>)> {
    let mut extractions = vec![ChunkExtraction::default(); chunks.len()];
    let mut llm_chunks = 0;
    let mut fallback_chunks = 0;
    let mut errors = Vec::new();
    if chunks.is_empty() {
        return Ok((extractions, llm_chunks, fallback_chunks, errors));
    }

    let concurrency = config.llm_concurrency.clamp(1, 32);
    let gate = Arc::new(Semaphore::new(concurrency));
    let mut tasks = JoinSet::new();
    for (index, chunk) in chunks.iter().enumerate() {
        let permit = gate
            .clone()
            .acquire_owned()
            .await
            .map_err(|error| Error::Message(format!("LLM concurrency gate closed: {error}")))?;
        let client = client.clone();
        let id = chunk.id.clone();
        let file_path = chunk.file_path.clone();
        let content = chunk.content.clone();
        let code = code.map(str::to_string);
        tasks.spawn(async move {
            let _permit = permit;
            let answer = client.extract(&content, code.as_deref()).await;
            (index, id, file_path, content, code, answer)
        });
    }
    let mut results = Vec::with_capacity(chunks.len());
    while let Some(joined) = tasks.join_next().await {
        let joined = joined
            .map_err(|error| Error::Message(format!("LLM extraction task failed: {error}")))?;
        results.push(joined);
    }
    results.sort_unstable_by_key(|(index, ..)| *index);
    // The second pass is independent per chunk, so it runs through the same
    // concurrency gate instead of one request at a time: a serial gleaning
    // loop left the provider idle and dominated batch time.
    let mut glean_tasks = JoinSet::new();
    for (index, id, file_path, content, code, answer) in results {
        match answer {
            Ok(answer) => {
                let parsed = process_json_extraction_from_text(&answer, &id, 0, &file_path);
                if parsed.is_empty() {
                    fallback_chunks += 1;
                    extractions[index] = extract_chunk(&content, code.as_deref());
                } else {
                    extractions[index] = convert(parsed);
                    llm_chunks += 1;
                    if config.gleaning {
                        let permit = gate.clone().acquire_owned().await.map_err(|error| {
                            Error::Message(format!("LLM concurrency gate closed: {error}"))
                        })?;
                        let client = client.clone();
                        glean_tasks.spawn(async move {
                            let _permit = permit;
                            let second = client.glean(&content, &answer, code.as_deref()).await;
                            (index, id, file_path, second)
                        });
                    }
                }
            }
            Err(error) => {
                fallback_chunks += 1;
                errors.push(format!("{id}: {error}"));
                extractions[index] = extract_chunk(&content, code.as_deref());
            }
        }
    }
    while let Some(joined) = glean_tasks.join_next().await {
        let (index, id, file_path, second) =
            joined.map_err(|error| Error::Message(format!("LLM gleaning task failed: {error}")))?;
        match second {
            Ok(second) => {
                let extra = process_json_extraction_from_text(&second, &id, 0, &file_path);
                if !extra.is_empty() {
                    merge_extraction(&mut extractions[index], convert(extra));
                }
            }
            Err(error) => errors.push(format!("{id} gleaning: {error}")),
        }
    }

    Ok((extractions, llm_chunks, fallback_chunks, errors))
}

/// Insert a prepared document and return the counts.
///
/// # Errors
///
/// BM25 analysis or workspace insert failures.
pub fn commit(
    workspace: &mut Workspace,
    prepared: LlmPrepared,
    analyzer: &Analyzer,
    config: PipelineConfig,
) -> Result<LlmPipelineReport> {
    commit_with_vectors(workspace, prepared, analyzer, config, None)
}

/// Insert a prepared document with vectors produced outside the write lock.
///
/// Provider embeddings are computed before this call; `vectors` must use the
/// same chunk ids, entity names and sorted relation ids that [`commit`] would
/// produce locally.
///
/// # Errors
///
/// BM25 analysis or workspace insert failures.
pub fn commit_with_vectors(
    workspace: &mut Workspace,
    prepared: LlmPrepared,
    analyzer: &Analyzer,
    config: PipelineConfig,
    vectors: Option<Vec<crate::store::records::VectorRecord>>,
) -> Result<LlmPipelineReport> {
    let LlmPrepared {
        document,
        chunks,
        extractions,
        llm_chunks,
        fallback_chunks,
        errors,
    } = prepared;
    let (entities, relations, vectors) = assemble(
        workspace,
        &document,
        &chunks,
        extractions,
        analyzer,
        config.clone(),
        vectors,
    );
    let report = LlmPipelineReport {
        pipeline: PipelineReport {
            chunks: chunks.len(),
            entities: entities.len(),
            relations: relations.len(),
            vectors: vectors.len(),
        },
        llm_chunks,
        fallback_chunks,
        errors,
    };
    workspace.add_document(document, chunks, entities, relations, vectors)?;
    if config.extract || config.embed_dimensions > 0 {
        workspace.set_pipeline_config(config);
    }
    Ok(report)
}

/// Index a document with LLM extraction and local embeddings.
///
/// Convenience wrapper around [`prepare`] + [`commit`]; callers that must not
/// hold the workspace lock during provider calls should use them separately.
///
/// # Errors
///
/// Chunking, BM25 analysis or workspace insert failures. Provider errors do not
/// abort the document; they are collected in [`LlmPipelineReport::errors`].
#[allow(clippy::too_many_arguments)]
pub async fn index_document(
    workspace: &mut Workspace,
    text: &str,
    source: &str,
    meta: DocumentMeta,
    analyzer: &Analyzer,
    options: &IndexOptions,
    config: PipelineConfig,
    client: &ChatClient,
) -> Result<LlmPipelineReport> {
    let prepared = prepare(
        text,
        source,
        meta,
        analyzer,
        options,
        config.clone(),
        client,
    )
    .await?;
    commit(workspace, prepared, analyzer, config)
}

/// Extract one chunk through the provider, falling back to rules.
///
/// Useful for tests and for callers that index chunks themselves.
pub async fn extract_chunk_with_llm(
    client: &ChatClient,
    chunk_id: &str,
    file_path: &str,
    text: &str,
    code: Option<&str>,
) -> (ChunkExtraction, bool, Option<String>) {
    match client.extract(text, code).await {
        Ok(answer) => {
            let parsed = process_json_extraction_from_text(&answer, chunk_id, 0, file_path);
            if parsed.is_empty() {
                (extract_chunk(text, code), false, None)
            } else {
                (convert(parsed), true, None)
            }
        }
        Err(error) => (extract_chunk(text, code), false, Some(error.to_string())),
    }
}

/// Add entities/relations from a second pass, keeping the first description.
fn merge_extraction(target: &mut ChunkExtraction, extra: ChunkExtraction) {
    for entity in extra.entities {
        if target
            .entities
            .iter()
            .any(|existing| existing.name.eq_ignore_ascii_case(&entity.name))
        {
            continue;
        }
        target.entities.push(entity);
    }
    for relation in extra.relations {
        if target
            .relations
            .iter()
            .any(|existing| existing.src == relation.src && existing.tgt == relation.tgt)
        {
            continue;
        }
        target.relations.push(relation);
    }
}

fn convert(parsed: Extraction) -> ChunkExtraction {
    let mut entities = Vec::with_capacity(parsed.nodes.len());
    for records in parsed.nodes.into_values() {
        if let Some(record) = records.into_iter().next() {
            entities.push(CandidateEntity {
                name: record.entity_name,
                entity_type: record.entity_type,
                description: record.description,
            });
        }
    }
    let mut relations = Vec::with_capacity(parsed.edges.len());
    for records in parsed.edges.into_values() {
        if let Some(record) = records.into_iter().next() {
            let (src, tgt) = crate::retrieval::pair_key(&record.src_id, &record.tgt_id);
            relations.push(CandidateRelation {
                src,
                tgt,
                description: record.description,
                keywords: record.keywords,
                weight: record.weight,
            });
        }
    }
    ChunkExtraction {
        entities,
        relations,
    }
}
