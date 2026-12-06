//! `/query` and `/query/stream` for the compatible WebUI API.
//!
//! Retrieval and context assembly are shared by both handlers. With a provider
//! configured, `/query` returns one generated answer and `/query/stream` relays
//! the provider's text deltas as NDJSON. Without one, both return the retrieved
//! context labelled `llm_generated: false`.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use super::{today, with_workspace};
use crate::api::{ApiError, AppState};
use crate::bm25::Analysis;
use crate::citations::verify_citations_with_content;
use crate::context::{build_context, ContextOptions};
use crate::edition::Date;
use crate::json::tokenizer_for;
use crate::pipeline::LocalEmbedder;
use crate::retrieval::fuse::fuse_keyword_hits;
use crate::retrieval::select::{ChunkSource, RetrievedChunk};
use crate::retrieval::{RetrievalMode, RetrievalOptions, RetrievalQuery, RetrievalResult};
use crate::store::Workspace;

const NO_CONTEXT: &str = "No relevant context found in this workspace.";
const FAILED_PREFIX: &str = "**Retrieved context (LLM request failed):**";

#[derive(Clone, Debug, Default, Deserialize)]
pub(super) struct QueryRequest {
    #[serde(default)]
    query: String,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    pub(super) only_need_context: bool,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    chunk_top_k: Option<usize>,
    #[serde(default)]
    max_total_tokens: Option<usize>,
    #[serde(default)]
    max_entity_tokens: Option<usize>,
    #[serde(default)]
    max_relation_tokens: Option<usize>,
    /// Ask the provider to judge each cited sentence against its chunk.
    #[serde(default)]
    fact_check: bool,
    /// High-level keywords supplied by the caller (echoed by `/query/data`).
    #[serde(default)]
    pub(super) hl_keywords: Option<Vec<String>>,
    /// Low-level keywords supplied by the caller (echoed by `/query/data`).
    #[serde(default)]
    pub(super) ll_keywords: Option<Vec<String>>,
}

/// Retrieved context ready for a provider or for a direct answer.
pub(super) struct AnswerPlan {
    pub(super) context: String,
    pub(super) references: usize,
    /// Chunk texts by reference number, for the lexical citation check.
    chunks: Vec<(usize, String)>,
    /// Chunk ids by reference number, for `/query/data`.
    chunk_ids: Vec<(usize, String)>,
    pub(super) has_context: bool,
    /// Entities that survived the context budget.
    entities: Vec<crate::retrieval::Entity>,
    /// Relations that survived the context budget.
    relations: Vec<crate::retrieval::Relation>,
    /// Reference document list as rendered into the prompt.
    reference_list: Vec<crate::context::ContextReference>,
    /// Mode that produced the plan.
    mode: RetrievalMode,
    /// Entities selected before truncation.
    total_entities: usize,
    /// Relations selected before truncation.
    total_relations: usize,
    /// Chunks merged before the final budget.
    total_chunks: usize,
    /// Set when the context was cut to fit the model's window.
    fit: Option<Value>,
}

impl AnswerPlan {
    fn empty(mode: RetrievalMode) -> Self {
        Self {
            context: NO_CONTEXT.to_string(),
            references: 0,
            chunks: Vec::new(),
            chunk_ids: Vec::new(),
            has_context: false,
            entities: Vec::new(),
            relations: Vec::new(),
            reference_list: Vec::new(),
            mode,
            total_entities: 0,
            total_relations: 0,
            total_chunks: 0,
            fit: None,
        }
    }

    /// Structured retrieval data for `/query/data`.
    fn data(&self) -> Value {
        let entities = self
            .entities
            .iter()
            .map(|entity| {
                json!({
                    "entity_name": entity.name,
                    "entity_type": if entity.entity_type.is_empty() { "UNKNOWN" } else { entity.entity_type.as_str() },
                    "description": entity.description,
                    "source_id": entity.source_ids.join("<SEP>"),
                    "file_path": entity.file_path,
                    "created_at": entity.created_at.clone().unwrap_or_default(),
                })
            })
            .collect::<Vec<_>>();
        let relationships = self
            .relations
            .iter()
            .map(|relation| {
                json!({
                    "src_id": relation.src,
                    "tgt_id": relation.tgt,
                    "description": relation.description,
                    "keywords": relation.keywords,
                    "weight": relation.weight,
                    "source_id": relation.source_ids.join("<SEP>"),
                    "file_path": relation.file_path,
                    "created_at": relation.created_at.clone().unwrap_or_default(),
                })
            })
            .collect::<Vec<_>>();
        let chunks = self
            .chunks
            .iter()
            .map(|(reference, content)| {
                json!({
                    "content": content,
                    "file_path": self.file_path_for(*reference),
                    "chunk_id": self.chunk_id_for(*reference),
                    "reference_id": reference.to_string(),
                })
            })
            .collect::<Vec<_>>();
        json!({
            "entities": entities,
            "relationships": relationships,
            "chunks": chunks,
            "references": self.reference_list
        })
    }

    fn file_path_for(&self, reference: usize) -> String {
        self.reference_list
            .iter()
            .find(|entry| entry.reference_id.parse::<usize>().ok() == Some(reference))
            .map(|entry| entry.file_path.clone())
            .unwrap_or_else(|| "unknown_source".to_string())
    }

    fn chunk_id_for(&self, reference: usize) -> String {
        self.chunk_ids
            .iter()
            .find(|(id, _)| *id == reference)
            .map(|(_, chunk)| chunk.clone())
            .unwrap_or_default()
    }
}

/// Retrieval output before reranking and context assembly.
struct RetrievalPlan {
    result: RetrievalResult,
    mode: RetrievalMode,
    chunk_top_k: usize,
}

/// Citation report with the chunk texts attached to the surviving references.
fn citation_report(answer: &str, plan: &AnswerPlan) -> crate::citations::CitationReport {
    let chunks: Vec<(usize, &str)> = plan
        .chunks
        .iter()
        .map(|(reference, content)| (*reference, content.as_str()))
        .collect();
    verify_citations_with_content(answer, plan.references, &chunks)
}

pub(super) async fn query(
    State(state): State<AppState>,
    Json(request): Json<QueryRequest>,
) -> Result<Json<Value>, ApiError> {
    let started = Instant::now();
    let text = request.query.trim();
    if text.is_empty() {
        return Ok(Json(json!({
            "response": "Empty query.",
            "response_time": started.elapsed().as_secs_f64(),
            "llm_generated": false,
            "llm_error": null,
            "citations": null,
            "fact_check": null
        })));
    }
    let plan = prepare(&state, &request, text).await?;
    if request.only_need_context || !plan.has_context {
        return Ok(Json(json!({
            "response": if plan.has_context { plan.context } else { NO_CONTEXT.to_string() },
            "response_time": started.elapsed().as_secs_f64(),
            "llm_generated": false,
            "llm_error": null,
            "citations": null,
            "fact_check": null
        })));
    }
    let name = super::default_name(&state)?;
    let mut fact_check = None;
    let (response, generated, llm_error, citations): (
        String,
        bool,
        Option<String>,
        Option<crate::citations::CitationReport>,
    ) = match &state.llm {
        Some(client) => {
            let key = crate::ids::args_hash(&[
                client.config().model.as_str(),
                crate::llm::GENERATION_SYSTEM,
                text,
                plan.context.as_str(),
            ]);
            let cached = state.llm_cache_get(&name, &key).await.unwrap_or(None);
            let answer = match cached {
                Some(answer) => answer,
                None => match client.answer(text, &plan.context).await {
                    Ok(answer) => {
                        let _ = state
                            .llm_cache_put(&name, key.clone(), answer.clone())
                            .await;
                        answer
                    }
                    Err(error) => {
                        return Ok(Json(json!({
                            "response": format!("{FAILED_PREFIX}\n\n{}", plan.context),
                            "response_time": started.elapsed().as_secs_f64(),
                            "llm_generated": false,
                            "llm_error": error.to_string(),
                            "citations": null,
                            "fact_check": null
                        })));
                    }
                },
            };
            let report = citation_report(&answer, &plan);
            if request.fact_check {
                let (judge, fallback) = match state.judge.as_deref() {
                    Some(judge) => (judge, Some(client.as_ref())),
                    None => (client.as_ref(), None),
                };
                fact_check = Some(
                    crate::factcheck::check_citations_with_fallback(
                        judge,
                        fallback,
                        &answer,
                        &plan.chunks,
                        state.llm_concurrency,
                    )
                    .await,
                );
            }
            (answer, true, None, Some(report))
        }
        None => (
            format!(
                "**Retrieved context (no LLM is configured):**\n\n{}",
                plan.context
            ),
            false,
            None,
            None,
        ),
    };
    Ok(Json(json!({
        "response": response,
        "response_time": started.elapsed().as_secs_f64(),
        "llm_generated": generated,
        "llm_error": llm_error,
        "citations": citations,
        "fact_check": fact_check,
        "context_fit": plan.fit
    })))
}

/// First ten distinct, non-empty, case-insensitively unique terms.
///
/// The order is the analyzer's own reading order, so the same query always
/// yields the same list.
fn distinct_terms(terms: &[String]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for term in terms {
        let term = term.trim();
        if term.is_empty() {
            continue;
        }
        if seen.insert(term.to_lowercase()) {
            out.push(term.to_string());
            if out.len() == 10 {
                break;
            }
        }
    }
    out
}

/// Resolve the two `/query/data` keyword lists without any provider call.
///
/// This is a deterministic, rule-based view of the query, not the source's LLM
/// keyword extraction: `high_level` comes from the analyzer's `body` terms
/// (lemmas, negation markers, optional bigrams) and `low_level` from its legal
/// identifiers and surnames. When the legal layer finds nothing, `low_level`
/// falls back to the same list as `high_level`. A caller-supplied list always
/// wins for its own level; only the missing one is derived. No provider is
/// called and `llm_generated` is never implied.
fn keywords_for(
    analyzer: &crate::Analyzer,
    text: &str,
    hl_keywords: Option<&[String]>,
    ll_keywords: Option<&[String]>,
) -> (Vec<String>, Vec<String>) {
    if let (Some(high), Some(low)) = (hl_keywords, ll_keywords) {
        return (high.to_vec(), low.to_vec());
    }
    let analysis = analyzer.analyze(text, None);
    let high_level = match hl_keywords {
        Some(high) => high.to_vec(),
        None => distinct_terms(&analysis.body),
    };
    let low_level = match ll_keywords {
        Some(low) => low.to_vec(),
        None => {
            let legal = distinct_terms(&analysis.keywords);
            if legal.is_empty() {
                high_level.clone()
            } else {
                legal
            }
        }
    };
    (high_level, low_level)
}

/// `/query/data`: structured retrieval, never a provider answer.
///
/// The response mirrors the reference implementation: `status`, `message`, `data` with entities,
/// relationships, chunks and references, and `metadata` with the mode, keywords
/// and processing counters. The keyword lists are rule-based (see
/// [`keywords_for`]), not the source's LLM keyword extraction; a caller-supplied
/// list is echoed verbatim. `bypass` short-circuits to empty arrays and echoes
/// only the lists the caller provided.
pub(super) async fn query_data(
    State(state): State<AppState>,
    Json(request): Json<QueryRequest>,
) -> Result<Json<Value>, ApiError> {
    let text = request.query.trim();
    if text.is_empty() {
        return Err(ApiError::bad_request("query must not be empty"));
    }
    let mode_name = request
        .mode
        .as_deref()
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| state.query_defaults().mode);
    if mode_name == "bypass" {
        return Ok(Json(json!({
            "status": "success",
            "message": "Query processed successfully",
            "data": {
                "entities": [],
                "relationships": [],
                "chunks": [],
                "references": []
            },
            "metadata": {
                "query_mode": "bypass",
                "keywords": {"high_level": request.hl_keywords.unwrap_or_default(), "low_level": request.ll_keywords.unwrap_or_default()},
                "processing_info": {}
            }
        })));
    }
    if RetrievalMode::parse(&mode_name).is_none() {
        return Err(ApiError::bad_request(format!(
            "unknown query mode: {mode_name}"
        )));
    }
    let (high_level, low_level) = keywords_for(
        &state.analyzer,
        text,
        request.hl_keywords.as_deref(),
        request.ll_keywords.as_deref(),
    );
    let keywords = json!({
        "high_level": high_level,
        "low_level": low_level
    });
    let plan = prepare_unfitted(&state, &request, text).await?;
    let data = plan.data();
    let empty = plan.entities.is_empty() && plan.relations.is_empty() && plan.chunks.is_empty();
    if empty {
        let message = if plan.mode == RetrievalMode::Naive {
            "No relevant document chunks found."
        } else {
            "Query returned no results"
        };
        return Ok(Json(json!({
            "status": "failure",
            "message": message,
            "data": {},
            "metadata": {
                "failure_reason": "no_results",
                "mode": plan.mode.as_str(),
                "keywords": keywords
            }
        })));
    }
    Ok(Json(json!({
        "status": "success",
        "message": "Query processed successfully",
        "data": data,
        "metadata": {
            "query_mode": plan.mode.as_str(),
            "keywords": keywords,
            "processing_info": {
                "total_entities_found": plan.total_entities,
                "total_relations_found": plan.total_relations,
                "entities_after_truncation": plan.entities.len(),
                "relations_after_truncation": plan.relations.len(),
                "merged_chunks_count": plan.total_chunks,
                "final_chunks_count": plan.chunks.len()
            }
        }
    })))
}

pub(super) async fn query_stream(
    State(state): State<AppState>,
    Json(request): Json<QueryRequest>,
) -> Result<Response, ApiError> {
    let started = Instant::now();
    if request.fact_check {
        return Err(ApiError::bad_request(
            "fact_check is available on /query only, not on /query/stream",
        ));
    }
    let text = request.query.trim();
    if text.is_empty() {
        return Ok(ndjson(vec![
            json!({"llm_generated": false}),
            json!({"response": "Empty query."}),
            json!({"response_time": started.elapsed().as_secs_f64()}),
        ]));
    }
    let plan = prepare(&state, &request, text).await?;
    let client = match (&state.llm, request.only_need_context, plan.has_context) {
        (Some(client), false, true) => Some(client.clone()),
        _ => None,
    };
    let Some(client) = client else {
        let response = if plan.has_context {
            plan.context
        } else {
            NO_CONTEXT.to_string()
        };
        return Ok(ndjson(vec![
            json!({"llm_generated": false}),
            json!({"response": response}),
            json!({"response_time": started.elapsed().as_secs_f64()}),
        ]));
    };

    // The provider runs in its own task: the handler must return the body
    // before the first delta exists. An unbounded channel is safe here because
    // the provider is bounded by `max_tokens`, and it lets the sink stay a
    // synchronous `FnMut` instead of an async stream.
    let (tx, rx) = mpsc::unbounded_channel::<Result<Bytes, Infallible>>();
    // `closed` observes the receiver: when the client disconnects, the body
    // (and with it `rx`) is dropped, `closed()` resolves and the provider future
    // is cancelled instead of generating tokens nobody will read.
    let closed = tx.clone();
    let deltas = tx.clone();
    let send = move |value: Value| {
        let _ = tx.send(Ok(Bytes::from(format!("{value}\n"))));
    };
    let question = text.to_string();
    let context = plan.context;
    let references = plan.references;
    let chunks = plan.chunks;
    let task = async move {
        let chunk_refs: Vec<(usize, &str)> = chunks
            .iter()
            .map(|(reference, content)| (*reference, content.as_str()))
            .collect();
        let report = |answer: &str| verify_citations_with_content(answer, references, &chunk_refs);
        let work = async {
            let mut announced = false;
            let outcome = client
                .answer_stream(&question, &context, |delta| {
                    if !announced {
                        announced = true;
                        let _ = deltas.send(Ok(Bytes::from(format!(
                            "{}\n",
                            json!({"llm_generated": true})
                        ))));
                    }
                    let _ =
                        deltas.send(Ok(Bytes::from(format!("{}\n", json!({"response": delta})))));
                })
                .await;
            match outcome {
                Ok(streamed) if announced => {
                    if let Some(error) = streamed.error {
                        send(json!({"error": error}));
                    }
                    send(json!({
                        "citations": report(&streamed.text)
                    }));
                }
                Ok(streamed) => {
                    // Nothing was streamed: a provider that ignores
                    // `"stream": true` still gets one chance to answer without
                    // streaming.
                    match client.answer(&question, &context).await {
                        Ok(answer) => {
                            send(json!({"llm_generated": true}));
                            send(json!({"response": answer}));
                            send(json!({
                                "citations": report(&answer)
                            }));
                        }
                        Err(error) => {
                            let error = streamed.error.unwrap_or_else(|| error.to_string());
                            send(json!({"llm_generated": false}));
                            send(json!({"response": format!("{FAILED_PREFIX}\n\n{context}")}));
                            send(json!({"error": error}));
                        }
                    }
                }
                Err(error) => {
                    // Streaming failed before any delta; a non-stream request
                    // may still succeed when the endpoint rejects the flag.
                    match client.answer(&question, &context).await {
                        Ok(answer) => {
                            send(json!({"llm_generated": true}));
                            send(json!({"response": answer}));
                            send(json!({
                                "citations": report(&answer)
                            }));
                        }
                        Err(_) => {
                            send(json!({"llm_generated": false}));
                            send(json!({"response": format!("{FAILED_PREFIX}\n\n{context}")}));
                            send(json!({"error": error.to_string()}));
                        }
                    }
                }
            }
            send(json!({"response_time": started.elapsed().as_secs_f64()}));
        };
        tokio::select! {
            _ = closed.closed() => {}
            () = work => {}
        }
    };
    tokio::spawn(task);

    Ok((
        [
            (header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        Body::from_stream(UnboundedReceiverStream::new(rx)),
    )
        .into_response())
}

fn ndjson(lines: Vec<Value>) -> Response {
    let mut body = String::new();
    for line in lines {
        body.push_str(&line.to_string());
        body.push('\n');
    }
    (
        [(header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8")],
        Body::from(body),
    )
        .into_response()
}

/// Run retrieval and render the context. No provider call happens here.
pub(super) async fn prepare(
    state: &AppState,
    request: &QueryRequest,
    text: &str,
) -> Result<AnswerPlan, ApiError> {
    prepare_plan(state, request, text, true).await
}

/// The plan as retrieved, without fitting it to a model window: for
/// `/query/data`, which hands the context to the caller instead of a model.
pub(super) async fn prepare_unfitted(
    state: &AppState,
    request: &QueryRequest,
    text: &str,
) -> Result<AnswerPlan, ApiError> {
    prepare_plan(state, request, text, false).await
}

async fn prepare_plan(
    state: &AppState,
    request: &QueryRequest,
    text: &str,
    fit: bool,
) -> Result<AnswerPlan, ApiError> {
    let mode = match request.mode.as_deref() {
        Some(value) => RetrievalMode::parse(value).unwrap_or(RetrievalMode::Mix),
        None => RetrievalMode::parse(&state.query_defaults().mode).unwrap_or(RetrievalMode::Mix),
    };
    let as_of = today();
    let name = super::default_name(state)?;
    // Provider embeddings are a network call, so they run before the workspace
    // guard. A failure falls back to BM25-only instead of failing the query.
    let provider = if let Some(embedder) = &state.embedder {
        let binding = format!(
            "{}:{}",
            embedder.config().kind.as_str(),
            embedder.config().model
        );
        match embedder.embed(&[text.to_string()]).await {
            Ok(mut vectors) => vectors
                .pop()
                .filter(|vector| !vector.is_empty())
                .map(|vector| (vector, binding)),
            Err(error) => {
                eprintln!("rustrag: query embedding failed, using BM25 only: {error}");
                None
            }
        }
    } else {
        None
    };
    let (provider_vector, provider_binding) = match provider {
        Some((vector, binding)) => (Some(vector), Some(binding)),
        None => (None, None),
    };
    // The approximate path reads the cached ANN workspace; only its candidate
    // snapshot is built per query, because it depends on the query vector.
    let mut plan = if state.registry.ann_limit().is_some() {
        let workspace = state.ann_workspace(&name, Some(as_of)).await?;
        let (state, request, text) = (state.clone(), request.clone(), text.to_string());
        workspace
            .read(move |workspace| {
                prepare_retrieval(
                    &state,
                    &name,
                    workspace,
                    &request,
                    &text,
                    mode,
                    as_of,
                    provider_vector.as_deref(),
                    provider_binding.as_deref(),
                )
            })
            .await??
    } else {
        with_workspace(state, as_of, |workspace| {
            prepare_retrieval(
                state,
                &name,
                workspace,
                request,
                text,
                mode,
                as_of,
                provider_vector.as_deref(),
                provider_binding.as_deref(),
            )
        })
        .await?
    };

    // Reranking runs outside the workspace guard: it is a network call and
    // must not hold a read lock. A provider failure keeps the deterministic
    // round-robin order instead of failing the query.
    if let Some(reranker) = &state.reranker {
        let documents: Vec<&str> = plan
            .result
            .chunks
            .iter()
            .map(|chunk| chunk.chunk.content.as_str())
            .collect();
        match reranker.rerank(text, &documents).await {
            Ok(scores) => crate::rerank::apply(
                &mut plan.result,
                &scores,
                plan.chunk_top_k,
                reranker.config().min_score,
            ),
            Err(error) => {
                eprintln!("rustrag: rerank failed, keeping retrieval order: {error}");
            }
        }
    }
    let defaults = state.query_defaults();
    if fit && !request.only_need_context {
        if let Some(client) = &state.llm {
            return fit_to_window(client, request, text, &plan, &defaults).await;
        }
    }
    build_plan(request, text, &plan, &defaults, None)
}

#[allow(clippy::too_many_arguments)]
fn prepare_retrieval(
    state: &AppState,
    name: &str,
    workspace: &Workspace,
    request: &QueryRequest,
    text: &str,
    mode: RetrievalMode,
    as_of: Date,
    provider_vector: Option<&[f32]>,
    provider_binding: Option<&str>,
) -> Result<RetrievalPlan, ApiError> {
    let analysis: Analysis = state.analyzer.analyze(text, None);
    let defaults = state.query_defaults();
    let chunk_top_k = request
        .chunk_top_k
        .or(request.top_k)
        .unwrap_or(defaults.chunk_top_k)
        .clamp(1, 200);
    let hits = workspace.search_bm25(&analysis, chunk_top_k, as_of);
    let keyword_chunks: Vec<RetrievedChunk> = hits
        .into_iter()
        .map(|hit| RetrievedChunk {
            chunk: hit.chunk.to_chunk(),
            source: ChunkSource::Vector,
        })
        .collect();
    let mut result = RetrievalResult {
        mode,
        entities: Vec::new(),
        relations: Vec::new(),
        chunks: keyword_chunks.clone(),
        tracking: BTreeMap::new(),
    };
    let workspace_binding = workspace
        .pipeline_config()
        .and_then(|config| config.embedding_binding);
    let dimensions = workspace.embedding_dimensions();
    let use_provider = provider_binding.is_some()
        && workspace_binding.as_deref() == provider_binding
        && provider_vector.is_some_and(|vector| Some(vector.len()) == dimensions);
    let vector = if use_provider {
        provider_vector.map(<[f32]>::to_vec)
    } else if workspace_binding.is_none() {
        // The workspace has local vectors; a provider vector would be in a
        // different space even when the dimensions happen to match.
        dimensions
            .map(|dimensions| LocalEmbedder::new(dimensions).embed(&state.analyzer, text, None))
    } else {
        None
    };
    if let Some(vector) = vector {
        let options = RetrievalOptions {
            mode,
            top_k: request.top_k.unwrap_or(defaults.top_k).clamp(1, 200),
            chunk_top_k,
            ..RetrievalOptions::default()
        };
        let retrieval_query = RetrievalQuery {
            low_keywords: text.to_string(),
            high_keywords: text.to_string(),
            low_vector: Some(vector.clone()),
            high_vector: Some(vector.clone()),
            query_vector: Some(vector),
        };
        let snapshot = match workspace.ann_limit() {
            Some(limit) => Arc::new(
                workspace
                    .ann_snapshot(as_of, defaults.threshold, &options, &retrieval_query, limit)
                    .map_err(ApiError::from)?,
            ),
            None => state.snapshot(name, as_of, defaults.threshold, workspace),
        };
        let retrieved = workspace.retrieve_snapshot(&snapshot, &options, &retrieval_query);
        if !retrieved.is_empty() {
            result = retrieved;
            // Only the modes that read chunks by similarity: `local` and
            // `global` take theirs from the graph by design.
            if defaults.hybrid_search && matches!(mode, RetrievalMode::Mix | RetrievalMode::Naive) {
                fuse_keyword_hits(&mut result, keyword_chunks);
            }
        }
    }
    Ok(RetrievalPlan {
        result,
        mode,
        chunk_top_k,
    })
}

fn build_plan(
    request: &QueryRequest,
    text: &str,
    plan: &RetrievalPlan,
    defaults: &crate::api::settings::QueryDefaults,
    budget: Option<usize>,
) -> Result<AnswerPlan, ApiError> {
    if plan.result.is_empty() {
        return Ok(AnswerPlan::empty(plan.mode));
    }
    let tokenizer = tokenizer_for(Some("ru"))?;
    let options = ContextOptions {
        mode: plan.mode,
        max_total_tokens: budget.unwrap_or_else(|| {
            request
                .max_total_tokens
                .unwrap_or(defaults.max_total_tokens)
                .clamp(256, 200_000)
        }),
        max_entity_tokens: request
            .max_entity_tokens
            .unwrap_or(defaults.max_entity_tokens)
            .clamp(64, 100_000),
        max_relation_tokens: request
            .max_relation_tokens
            .unwrap_or(defaults.max_relation_tokens)
            .clamp(64, 100_000),
        ..ContextOptions::default()
    };
    let total_entities = plan.result.entities.len();
    let total_relations = plan.result.relations.len();
    let total_chunks = plan.result.chunks.len();
    let built = build_context(&plan.result, text, &options, tokenizer.as_ref());
    let Some(output) = built else {
        let mut empty = AnswerPlan::empty(plan.mode);
        empty.total_entities = total_entities;
        empty.total_relations = total_relations;
        empty.total_chunks = total_chunks;
        return Ok(empty);
    };

    // The context only keeps the names that fit the budget. Map them back to
    // the retrieval records so `/query/data` can expose evidence ids and paths.
    let entity_names: std::collections::HashSet<&str> = output
        .entities
        .iter()
        .map(|entity| entity.entity.as_str())
        .collect();
    let relation_keys: std::collections::HashSet<(String, String)> = output
        .relations
        .iter()
        .map(|relation| crate::retrieval::pair_key(&relation.entity1, &relation.entity2))
        .collect();
    Ok(AnswerPlan {
        context: output.context,
        references: output.references.len(),
        chunks: output
            .chunks
            .iter()
            .filter_map(|chunk| {
                chunk
                    .reference_id
                    .parse::<usize>()
                    .ok()
                    .map(|reference| (reference, chunk.content.clone()))
            })
            .collect(),
        chunk_ids: output
            .chunks
            .iter()
            .filter_map(|chunk| {
                chunk
                    .reference_id
                    .parse::<usize>()
                    .ok()
                    .map(|reference| (reference, chunk.chunk_id.clone()))
            })
            .collect(),
        has_context: true,
        entities: plan
            .result
            .entities
            .iter()
            .filter(|hit| entity_names.contains(hit.entity.name.as_str()))
            .map(|hit| hit.entity.clone())
            .collect(),
        relations: plan
            .result
            .relations
            .iter()
            .filter(|hit| {
                relation_keys.contains(&crate::retrieval::pair_key(
                    &hit.relation.src,
                    &hit.relation.tgt,
                ))
            })
            .map(|hit| hit.relation.clone())
            .collect(),
        reference_list: output.references,
        mode: plan.mode,
        total_entities,
        total_relations,
        total_chunks,
        fit: None,
    })
}

/// Tokens kept free in a request for what is not counted: the template around
/// the context and a margin for the server's own special tokens.
const WINDOW_MARGIN: usize = 128;

/// Narrowing the budget again and again must end; three rounds are enough
/// because the context shrinks in proportion to the budget.
const FIT_ROUNDS: usize = 4;

/// Build the answer plan so that the prompt and the answer fit the window of
/// the model that will write it.
///
/// A request may ask for a budget larger than the window (the web UI asks for
/// 30 000 tokens, a llama.cpp slot holds 16 384): the server then refuses the
/// prompt and the user gets no answer. The budget is counted in the tokens of
/// RustRAG's own tokenizer, which are not the model's, so the prompt is counted
/// by the server (`/tokenize`) and the budget is narrowed in proportion until
/// it fits. Ranking is untouched: only the tail that does not fit is dropped.
/// Without a known window, or a server that cannot count, the plan is what the
/// request asked for.
async fn fit_to_window(
    client: &crate::llm::ChatClient,
    request: &QueryRequest,
    text: &str,
    plan: &RetrievalPlan,
    defaults: &crate::api::settings::QueryDefaults,
) -> Result<AnswerPlan, ApiError> {
    let mut answer = build_plan(request, text, plan, defaults, None)?;
    let Some(window) = client.context_window().await else {
        return Ok(answer);
    };
    let room = window.saturating_sub(client.config().max_tokens as usize + WINDOW_MARGIN);
    if room < 512 {
        return Ok(answer);
    }
    let requested = request
        .max_total_tokens
        .unwrap_or(defaults.max_total_tokens)
        .clamp(256, 200_000);
    let mut budget = requested;
    for _ in 0..FIT_ROUNDS {
        if !answer.has_context {
            break;
        }
        let prompt = crate::llm::ChatClient::answer_prompt(text, &answer.context);
        let used = client
            .count_tokens(&prompt)
            .await
            .map(|used| used + crate::llm::GENERATION_SYSTEM.len() / 3);
        let Some(used) = used else {
            // No server count: keep within the window by RustRAG's own count,
            // which over-counts, so the answer is safe if smaller than needed.
            if budget > room {
                budget = room;
                answer = build_plan(request, text, plan, defaults, Some(budget))?;
            }
            break;
        };
        if used <= room {
            break;
        }
        budget = (budget * room / used * 95 / 100).max(256);
        answer = build_plan(request, text, plan, defaults, Some(budget))?;
    }
    if budget < requested {
        eprintln!(
            "rustrag: query context cut from {requested} to {budget} budget tokens to fit the model window of {window} tokens"
        );
        answer.fit = Some(json!({
            "requested_max_total_tokens": requested,
            "used_max_total_tokens": budget,
            "model_window_tokens": window,
            "answer_tokens": client.config().max_tokens,
        }));
    }
    Ok(answer)
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;
    use crate::store::WorkspaceRegistry;
    use crate::{Analyzer, Lemmatizer};

    /// A PostgreSQL registry must answer `/query` from the read-only view, not
    /// from the cached full workspace loaded for writes.
    #[tokio::test]
    async fn postgres_queries_read_the_visible_view() {
        let Ok(database) = std::env::var("RUSTRAG_TEST_PG_URL") else {
            return;
        };
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let schema = format!("rustrag_compat_unit_{}_{}", std::process::id(), nanos);
        let separator = if database.contains('?') { '&' } else { '?' };
        let url = format!("{database}{separator}options=-csearch_path%3D{schema}");
        let pool = sqlx::postgres::PgPoolOptions::new()
            .connect(&database)
            .await
            .unwrap();
        sqlx::query(&format!("CREATE SCHEMA \"{schema}\""))
            .execute(&pool)
            .await
            .unwrap();

        let registry = WorkspaceRegistry::postgres("postgres", &url);
        let app = AppState::new(registry, Analyzer::new(Lemmatizer::new(None)))
            .with_default_workspace("legal");
        app.registry.open_or_create("legal").unwrap();
        let read_only =
            with_workspace(&app, today(), |workspace| Ok(workspace.is_read_only())).await;
        assert!(
            matches!(read_only, Ok(true)),
            "a PostgreSQL compat query must use open_visible"
        );

        drop(app);
        let _ = sqlx::query(&format!("DROP SCHEMA IF EXISTS \"{schema}\" CASCADE"))
            .execute(&pool)
            .await;
    }
}
