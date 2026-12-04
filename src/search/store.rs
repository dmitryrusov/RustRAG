//! Workspace-backed CLI commands: index, query and workspace info.
//!
//! Split from `search.rs` to keep argument definitions and the file-based
//! workspace commands separate.

use std::fs;
use std::time::Duration;

use rustrag::edition::{Date, DocumentMeta};
use rustrag::store::{IndexOptions, Workspace};
use rustrag::{EmbedKind, EmbeddingClient, EmbeddingConfig, Result};

use super::{IndexArgs, QueryArgs, WorkspaceArgs, WorkspaceCmd};

/// Build the provider embedding client from CLI flags and `RUSTRAG_EMBEDDING_*`.
///
/// When no flag is set and the environment has no endpoint/model, `Ok(None)`
/// keeps the local hash embedder. A partially specified provider is an error so
/// a typo cannot silently fall back to a different vector space.
#[allow(clippy::too_many_arguments)]
fn embedding_client(
    url: Option<String>,
    model: Option<String>,
    kind: Option<String>,
    timeout: u64,
    batch: usize,
    dimensions: Option<usize>,
) -> Result<Option<EmbeddingClient>> {
    let explicit = url.is_some() || model.is_some() || kind.is_some() || dimensions.is_some();
    let mut config = match EmbeddingConfig::from_env() {
        Some(config) => config,
        None if !explicit => return Ok(None),
        None => EmbeddingConfig {
            endpoint: String::new(),
            model: String::new(),
            kind: EmbedKind::default(),
            timeout: Duration::from_secs(120),
            batch_size: 64,
            api_key: std::env::var("RUSTRAG_EMBEDDING_API_KEY")
                .ok()
                .filter(|key| !key.trim().is_empty()),
            dimensions: None,
        },
    };
    if let Some(url) = url {
        config.endpoint = url.trim().to_string();
    }
    if let Some(model) = model {
        config.model = model.trim().to_string();
    }
    if let Some(kind) = kind {
        config.kind = EmbedKind::parse(&kind).ok_or_else(|| {
            rustrag::Error::Message(format!(
                "unknown embedding kind: {kind}; use openai, ollama or azure"
            ))
        })?;
    }
    config.timeout = Duration::from_secs(timeout.clamp(1, 3600));
    config.batch_size = batch.clamp(1, 512);
    if let Some(dim) = dimensions {
        config.dimensions = Some(dim.max(1));
    }
    if config.endpoint.trim().is_empty() || config.model.trim().is_empty() {
        return Err(rustrag::Error::Message(
            "provider embeddings need --embedding-url/--embedding-model or \
             RUSTRAG_EMBEDDING_URL/RUSTRAG_EMBEDDING_MODEL"
                .into(),
        ));
    }
    Ok(Some(EmbeddingClient::new(config)?))
}

fn embedding_binding(client: &EmbeddingClient) -> String {
    format!(
        "{}:{}",
        client.config().kind.as_str(),
        client.config().model
    )
}

/// Refuse provider vectors in a workspace created by another vector space.
fn check_provider_binding(
    workspace: &Workspace,
    binding: &str,
    dimensions: Option<usize>,
    allow_empty: bool,
) -> Result<()> {
    match workspace
        .pipeline_config()
        .and_then(|config| config.embedding_binding)
    {
        Some(existing) if existing != binding => Err(rustrag::Error::Message(format!(
            "workspace vectors were produced by {existing}, not {binding}; \
             use the same provider/model or a new workspace"
        ))),
        Some(_) => {
            if let Some(dim) = dimensions {
                if workspace.embedding_dimensions() != Some(dim) {
                    return Err(rustrag::Error::Message(format!(
                        "workspace vectors have dimension {:?}, provider returned {dim}",
                        workspace.embedding_dimensions()
                    )));
                }
            }
            Ok(())
        }
        None if allow_empty && workspace.info().vectors == 0 => Ok(()),
        None => Err(rustrag::Error::Message(
            "workspace has local or migrated vectors; provider vectors need an \
             empty workspace so the two spaces are not mixed"
                .into(),
        )),
    }
}

pub(crate) fn cmd_index(args: IndexArgs) -> Result<()> {
    let lemmatizer = rustrag::Lemmatizer::configured();
    let analyzer = rustrag::Analyzer::new(lemmatizer).with_phrases(args.phrases);

    let mut documents: Vec<(String, DocumentMeta, String)> = Vec::new();
    for path in &args.files {
        let raw = fs::read_to_string(path)?;
        let (mut meta, body) = DocumentMeta::parse_front_matter(&raw)?;
        if meta.code.is_none() {
            meta.code = args.code.clone();
        }
        documents.push((path.clone(), meta, body.to_string()));
    }

    let vectors = args.vector.config()?;
    let graph = args.graph.config()?;
    let stores = rustrag::store::StoreConfigs {
        vectors: vectors.as_ref(),
        graph: graph.as_ref(),
    };
    let mut workspace = match &args.store_url {
        Some(url) => rustrag::store::Workspace::open_or_create_postgres_with_stores(
            url,
            &args.workspace,
            stores,
        )?,
        None => Workspace::open_or_create_with_stores(&args.workspace, stores)?,
    };
    let options = IndexOptions {
        strategy: args.strategy.clone(),
        size: args.size,
        overlap: args.overlap,
        profile: args.profile.clone(),
        cascade: args.cascade.clone(),
        code: args.code.clone(),
    };

    let embedder = embedding_client(
        args.embedding_url.clone(),
        args.embedding_model.clone(),
        args.embedding_kind.clone(),
        args.embedding_timeout,
        args.embedding_batch,
        args.embedding_dim,
    )?;
    let binding = embedder.as_ref().map(embedding_binding);
    if let Some(binding) = &binding {
        check_provider_binding(&workspace, binding, args.embedding_dim, true)?;
        if !args.pipeline && !args.llm {
            return Err(rustrag::Error::Message(
                "provider embeddings need --pipeline (rule extraction) or --llm \
                 (provider extraction)"
                    .into(),
            ));
        }
    }

    let client = if args.llm {
        let config = match (&args.llm_base_url, &args.llm_model) {
            (Some(base_url), Some(model)) => rustrag::LlmConfig::new(base_url.clone(), model.clone())
                .with_api_key(std::env::var("RUSTRAG_LLM_API_KEY").ok()),
            (None, None) => rustrag::LlmConfig::from_env().ok_or_else(|| {
                rustrag::Error::Message(
                    "--llm needs --llm-base-url/--llm-model or RUSTRAG_LLM_BASE_URL/RUSTRAG_LLM_MODEL"
                        .into(),
                )
            })?,
            _ => {
                return Err(rustrag::Error::Message(
                    "--llm-base-url and --llm-model must be set together".into(),
                ))
            }
        };
        Some(rustrag::ChatClient::new(
            config
                .with_timeout(args.llm_timeout)
                .with_max_tokens(args.llm_max_tokens),
        )?)
    } else {
        None
    };
    let runtime = (client.is_some() || embedder.is_some())
        .then(|| {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .map_err(|error| rustrag::Error::Message(format!("runtime error: {error}")))
        })
        .transpose()?;

    let mut indexed = Vec::new();
    for (source, meta, body) in &documents {
        if let Some(embedder) = &embedder {
            let binding = binding.as_deref().expect("binding with embedder");
            let base_config = rustrag::PipelineConfig::new(true, args.embed_dim)
                .with_llm_concurrency(args.llm_concurrency)
                .with_gleaning(args.llm_gleaning);
            let runtime = runtime.as_ref().expect("runtime for embeddings");
            let (prepared, vectors) = runtime.block_on(async {
                let prepared = match &client {
                    Some(client) => {
                        rustrag::pipeline::llm::prepare(
                            body,
                            source,
                            meta.clone(),
                            &analyzer,
                            &options,
                            base_config.clone(),
                            client,
                        )
                        .await?
                    }
                    None => rustrag::pipeline::prepare_rules(
                        body,
                        source,
                        meta.clone(),
                        &analyzer,
                        &options,
                        base_config.clone(),
                    )?,
                };
                let vectors = rustrag::pipeline::embed_prepared(&prepared, embedder).await?;
                Ok::<_, rustrag::Error>((prepared, vectors))
            })?;
            let dimensions = vectors
                .first()
                .map(|vector| vector.vector.len())
                .unwrap_or(0);
            if dimensions == 0 {
                return Err(rustrag::Error::Message(
                    "the embedding provider returned no vectors".into(),
                ));
            }
            if let Some(expected) = args.embedding_dim {
                if dimensions != expected {
                    return Err(rustrag::Error::Message(format!(
                        "provider returned {dimensions}-dimensional vectors, not {expected}"
                    )));
                }
            }
            check_provider_binding(&workspace, binding, Some(dimensions), true)?;
            let config = rustrag::PipelineConfig::new(true, dimensions)
                .with_llm_concurrency(args.llm_concurrency)
                .with_gleaning(args.llm_gleaning)
                .with_embedding_binding(Some(binding.to_string()));
            let report = rustrag::pipeline::llm::commit_with_vectors(
                &mut workspace,
                prepared,
                &analyzer,
                config,
                Some(vectors),
            )?;
            indexed.push(serde_json::json!({
                "source": source,
                "chunks": report.pipeline.chunks,
                "entities": report.pipeline.entities,
                "relations": report.pipeline.relations,
                "vectors": report.pipeline.vectors,
                "embedding_binding": binding,
                "llm_chunks": report.llm_chunks,
                "fallback_chunks": report.fallback_chunks,
                "errors": report.errors,
            }));
        } else if let Some(client) = &client {
            let report = runtime.as_ref().expect("runtime for LLM").block_on(
                rustrag::pipeline::llm::index_document(
                    &mut workspace,
                    body,
                    source,
                    meta.clone(),
                    &analyzer,
                    &options,
                    rustrag::PipelineConfig::new(true, args.embed_dim)
                        .with_llm_concurrency(args.llm_concurrency)
                        .with_gleaning(args.llm_gleaning),
                    client,
                ),
            )?;
            indexed.push(serde_json::json!({
                "source": source,
                "chunks": report.pipeline.chunks,
                "entities": report.pipeline.entities,
                "relations": report.pipeline.relations,
                "vectors": report.pipeline.vectors,
                "llm_chunks": report.llm_chunks,
                "fallback_chunks": report.fallback_chunks,
                "errors": report.errors,
            }));
        } else if args.pipeline {
            let report = rustrag::index_document_pipeline(
                &mut workspace,
                body,
                source,
                meta.clone(),
                &analyzer,
                &options,
                rustrag::PipelineConfig::new(true, args.embed_dim)
                    .with_llm_concurrency(args.llm_concurrency),
            )?;
            indexed.push(serde_json::json!({
                "source": source,
                "chunks": report.chunks,
                "entities": report.entities,
                "relations": report.relations,
                "vectors": report.vectors,
            }));
        } else {
            let chunks = rustrag::index_document(
                &mut workspace,
                body,
                source,
                meta.clone(),
                &analyzer,
                &options,
            )?;
            indexed.push(serde_json::json!({"source": source, "chunks": chunks}));
        }
    }
    workspace.save()?;
    let info = workspace.info();
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "workspace": args.workspace,
            "documents": info.documents,
            "chunks": info.chunks,
            "entities": info.entities,
            "relations": info.relations,
            "vectors": info.vectors,
            "vector_store": workspace.vector_store_location(),
            "graph_store": workspace.graph_store_location(),
            "indexed": indexed,
        }))?
    );
    Ok(())
}

pub(crate) fn cmd_query(args: QueryArgs) -> Result<()> {
    let vectors = args.vector.config_for_query(&args.ann)?;
    let graph = args.graph.config()?;
    let stores = rustrag::store::StoreConfigs {
        vectors: vectors.as_ref(),
        graph: graph.as_ref(),
    };
    let as_of = if args.all_dates {
        None
    } else {
        Some(match &args.as_of {
            Some(date) => Date::parse(date)?,
            None => Date::today(),
        })
    };
    let workspace = match (&args.store_url, as_of) {
        (Some(url), Some(date)) => rustrag::store::Workspace::open_postgres_visible_with_stores(
            url,
            &args.workspace,
            date,
            stores,
        )?,
        (Some(url), None) => {
            rustrag::store::Workspace::open_postgres_with_stores(url, &args.workspace, stores)?
        }
        (None, _) => Workspace::open_with_stores(&args.workspace, stores)?,
    };
    let lemmatizer = rustrag::Lemmatizer::configured();
    let analyzer = rustrag::Analyzer::new(lemmatizer).with_phrases(args.phrases);
    let embedder = embedding_client(
        args.embedding_url.clone(),
        args.embedding_model.clone(),
        args.embedding_kind.clone(),
        args.embedding_timeout,
        args.embedding_batch,
        args.embedding_dim,
    )?;
    let provider_vector = if let Some(embedder) = &embedder {
        if !args.bm25_only && as_of.is_some() {
            let binding = embedding_binding(embedder);
            check_provider_binding(&workspace, &binding, args.embedding_dim, false)?;
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .map_err(|error| rustrag::Error::Message(format!("runtime error: {error}")))?;
            let mut vectors =
                runtime.block_on(embedder.embed(std::slice::from_ref(&args.query)))?;
            let vector = vectors
                .pop()
                .filter(|vector| !vector.is_empty())
                .ok_or_else(|| {
                    rustrag::Error::Message(
                        "the embedding provider returned an empty query vector".into(),
                    )
                })?;
            if let Some(expected) = args.embedding_dim {
                if vector.len() != expected {
                    return Err(rustrag::Error::Message(format!(
                        "provider returned a {}-dimensional query vector, not {expected}",
                        vector.len()
                    )));
                }
            }
            Some(vector)
        } else {
            None
        }
    } else {
        None
    };
    let analysis = analyzer.analyze(&args.query, None);
    let hits = if let Some(date) = as_of {
        workspace.search_bm25(&analysis, args.top, date)
    } else {
        let mut terms = analysis.body;
        terms.extend(analysis.keywords);
        workspace.search_terms_all_dates(&terms, args.top)
    };
    let rows: Vec<_> = hits
        .iter()
        .map(|hit| {
            serde_json::json!({
                "chunk_id": hit.chunk.id,
                "document_id": hit.chunk.document_id,
                "file_path": hit.chunk.file_path,
                "score": hit.score,
                "valid_from": hit.chunk.window.valid_from.map(|date| date.to_string()),
                "valid_to": hit.chunk.window.valid_to.map(|date| date.to_string()),
            })
        })
        .collect();

    let retrieval = if !args.bm25_only {
        match (
            as_of,
            provider_vector
                .clone()
                .or_else(|| rustrag::embed_query(&workspace, &analyzer, &args.query)),
        ) {
            (Some(date), Some(vector)) => {
                let mode = rustrag::RetrievalMode::parse(&args.mode).ok_or_else(|| {
                    rustrag::Error::Message(format!("unknown mode: {}", args.mode))
                })?;
                let options = rustrag::RetrievalOptions {
                    mode,
                    top_k: args.top,
                    chunk_top_k: args.top,
                    ..Default::default()
                };
                let query = rustrag::RetrievalQuery {
                    low_keywords: args.query.clone(),
                    high_keywords: args.query.clone(),
                    low_vector: Some(vector.clone()),
                    high_vector: Some(vector.clone()),
                    query_vector: Some(vector),
                };
                let result = match workspace.ann_limit() {
                    Some(limit) => {
                        let snapshot =
                            workspace.ann_snapshot(date, 0.0, &options, &query, limit)?;
                        workspace.retrieve_snapshot(&snapshot, &options, &query)
                    }
                    None => workspace.retrieve(&options, &query, date, 0.0),
                };
                Some(serde_json::json!({
                    "mode": result.mode.as_str(),
                    "entities": result.entities.iter().map(|hit| hit.entity.name.clone()).collect::<Vec<_>>(),
                    "relations": result.relations.iter().map(|hit| format!("{} -> {}", hit.relation.src, hit.relation.tgt)).collect::<Vec<_>>(),
                    "chunks": result.chunks.iter().map(|chunk| chunk.chunk.id.clone()).collect::<Vec<_>>(),
                }))
            }
            _ => None,
        }
    } else {
        None
    };
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "workspace": args.workspace,
            "query": args.query,
            "as_of": as_of.map(|date| date.to_string()),
            "hits": rows,
            "retrieval": retrieval,
        }))?
    );
    Ok(())
}

pub(crate) fn cmd_workspace(args: WorkspaceArgs) -> Result<()> {
    match args.cmd {
        WorkspaceCmd::Info(info) => {
            let vectors = info.vector.config()?;
            let graph = info.graph.config()?;
            let stores = rustrag::store::StoreConfigs {
                vectors: vectors.as_ref(),
                graph: graph.as_ref(),
            };
            let workspace = match &info.store_url {
                Some(url) => rustrag::store::Workspace::open_postgres_with_stores(
                    url,
                    &info.workspace,
                    stores,
                )?,
                None => Workspace::open_with_stores(&info.workspace, stores)?,
            };
            let counts = workspace.info();
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "workspace": info.workspace,
                    "storage": if workspace.is_postgres() { "postgres" } else { "files" },
                    "vector_store": workspace.vector_store_location(),
                    "graph_store": workspace.graph_store_location(),
                    "documents": counts.documents,
                    "chunks": counts.chunks,
                    "entities": counts.entities,
                    "relations": counts.relations,
                    "vectors": counts.vectors,
                    "earliest": counts.earliest.map(|date| date.to_string()),
                    "latest": counts.latest.map(|date| date.to_string()),
                }))?
            );
            Ok(())
        }
        WorkspaceCmd::List(list) => {
            let registry = registry_for(list.store_url.as_deref(), list.root.as_deref())?;
            println!("{}", serde_json::to_string(&registry.list()?)?);
            Ok(())
        }
        WorkspaceCmd::Create(create) => {
            let registry = registry_for(create.store_url.as_deref(), create.root.as_deref())?;
            let workspace = registry.create(&create.name)?;
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "workspace": create.name,
                    "storage": if workspace.is_postgres() { "postgres" } else { "files" },
                    "path": workspace.root(),
                    "documents": 0,
                }))?
            );
            Ok(())
        }
        WorkspaceCmd::Adopt(adopt) => {
            let vectors = adopt.vector.config()?;
            let graph = adopt.graph.config()?;
            if vectors.is_none() && graph.is_none() {
                return Err(rustrag::Error::Message(
                    "workspace adopt needs --vector-url and/or --graph-url".into(),
                ));
            }
            let stores = rustrag::store::StoreConfigs {
                vectors: vectors.as_ref(),
                graph: graph.as_ref(),
            };
            let workspace = match &adopt.store_url {
                Some(url) => rustrag::store::Workspace::open_postgres_with_stores(
                    url,
                    &adopt.workspace,
                    stores,
                )?,
                None => Workspace::open_with_stores(&adopt.workspace, stores)?,
            };
            workspace.save()?;
            let counts = workspace.info();
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "workspace": adopt.workspace,
                    "storage": if workspace.is_postgres() { "postgres" } else { "files" },
                    "vector_store": workspace.vector_store_location(),
                    "graph_store": workspace.graph_store_location(),
                    "vectors": counts.vectors,
                }))?
            );
            Ok(())
        }
        WorkspaceCmd::SyncWindows(sync) => {
            // Opened like an approximate-query workspace, so the vectors are
            // not downloaded; only the payloads are read and written.
            let vectors = sync.vector.config()?.map(|config| config.with_ann(true));
            if vectors.is_none() {
                return Err(rustrag::Error::Message(
                    "workspace sync-windows needs --vector-url".into(),
                ));
            }
            let graph = sync.graph.config()?;
            let stores = rustrag::store::StoreConfigs {
                vectors: vectors.as_ref(),
                graph: graph.as_ref(),
            };
            let workspace = match &sync.store_url {
                Some(url) => rustrag::store::Workspace::open_postgres_with_stores(
                    url,
                    &sync.workspace,
                    stores,
                )?,
                None => Workspace::open_with_stores(&sync.workspace, stores)?,
            };
            let updated = workspace.sync_vector_windows()?;
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "workspace": sync.workspace,
                    "vector_store": workspace.vector_store_location(),
                    "updated": updated,
                }))?
            );
            Ok(())
        }
        WorkspaceCmd::Delete(delete) => {
            if !delete.yes {
                return Err(rustrag::Error::Message(
                    "workspace delete is destructive; pass --yes to confirm".into(),
                ));
            }
            let vectors = delete.vector.config()?;
            let graph = delete.graph.config()?;
            let stores = rustrag::store::StoreConfigs {
                vectors: vectors.as_ref(),
                graph: graph.as_ref(),
            };
            let report = match &delete.store_url {
                Some(url) => rustrag::store::Workspace::delete_postgres_with_stores(
                    url,
                    &delete.workspace,
                    stores,
                )?,
                None => rustrag::store::Workspace::delete_with_stores(&delete.workspace, stores)?,
            };
            if !report.removed {
                return Err(rustrag::Error::Message(format!(
                    "workspace {} not found",
                    delete.workspace
                )));
            }
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "workspace": delete.workspace,
                    "storage": report.storage,
                    "location": report.location,
                    "removed": report.removed,
                    "vector_collection": report.vector_collection,
                    "graph_workspace": report.graph_workspace,
                }))?
            );
            Ok(())
        }
        WorkspaceCmd::Copy(copy) => {
            let vectors = copy.vector.config()?;
            let graph = copy.graph.config()?;
            let source_vectors = vectors.clone().map(|mut config| {
                config.collection = None;
                config
            });
            let source_stores = rustrag::store::StoreConfigs {
                vectors: source_vectors.as_ref(),
                graph: graph.as_ref(),
            };
            let source = Workspace::open_with_stores(&copy.source, source_stores)?;
            let target_stores = rustrag::store::StoreConfigs {
                vectors: vectors.as_ref(),
                graph: graph.as_ref(),
            };
            let mut target = rustrag::store::Workspace::open_or_create_postgres_with_stores(
                &copy.store_url,
                &copy.name,
                target_stores,
            )?;
            if !target.documents().is_empty() && !copy.force {
                return Err(rustrag::Error::Message(format!(
                    "workspace {} already contains documents; pass --force to replace",
                    copy.name
                )));
            }
            target.copy_records_from(&source)?;
            target.save()?;
            let counts = target.info();
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "workspace": copy.name,
                    "storage": "postgres",
                    "vector_store": target.vector_store_location(),
                    "graph_store": target.graph_store_location(),
                    "documents": counts.documents,
                    "chunks": counts.chunks,
                    "entities": counts.entities,
                    "relations": counts.relations,
                    "vectors": counts.vectors,
                }))?
            );
            Ok(())
        }
    }
}

fn registry_for(
    store_url: Option<&str>,
    root: Option<&str>,
) -> Result<rustrag::store::WorkspaceRegistry> {
    match (store_url, root) {
        (Some(url), _) => Ok(rustrag::store::WorkspaceRegistry::postgres("postgres", url)),
        (None, Some(root)) => rustrag::store::WorkspaceRegistry::new(root),
        (None, None) => Err(rustrag::Error::Message(
            "workspace command needs --root DIR or --store-url URL".into(),
        )),
    }
}
