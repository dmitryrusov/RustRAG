//! `search` and `refs` subcommands: legal BM25 over files and identifier dumps.
//!
//! The search path reads the whole set before indexing because edition windows
//! can only be resolved across documents: an older file must learn where its
//! successor starts regardless of argument order.

use std::fs;

use clap::{Args, Subcommand};

use rustrag::edition::{Date, DocumentMeta, SynonymTable};
use rustrag::legal::extract_refs;
use rustrag::retrieval::RetrievalFixture;
use rustrag::Result;

use crate::{read_input, write_output};

mod graph;
mod vector;
use graph::GraphArgs;
use vector::{AnnArgs, VectorArgs};

#[derive(Args, Debug)]
pub(crate) struct SearchArgs {
    /// Query text.
    query: String,
    /// Documents to rank (paths). Each file is one document, named by its path.
    /// Optional front matter declares `work`, `edition`, `valid_from`,
    /// `valid_to` and `code`.
    #[arg(required = true)]
    files: Vec<String>,
    /// How many hits to print.
    #[arg(long, default_value_t = 5)]
    top: usize,
    /// Default code alias for references without an explicit code.
    #[arg(long)]
    code: Option<String>,
    /// Search only documents in force on this date (`YYYY-MM-DD` or
    /// `DD.MM.YYYY`). Defaults to today.
    #[arg(long)]
    as_of: Option<String>,
    /// Ignore validity windows and search every edition.
    #[arg(long)]
    all_dates: bool,
    /// Emit adjacent-lemma bigrams (word-order sensitivity).
    #[arg(long)]
    phrases: bool,
    /// Thesaurus for query-side synonym expansion (`canonical<TAB>variant`).
    #[arg(long)]
    synonyms: Option<String>,
    /// BM25 length floor that dampens one-word chunks.
    #[arg(long, default_value_t = 32)]
    min_len: u32,
    /// Additive weight of a keyword-field match.
    #[arg(long, default_value_t = 2.0)]
    keyword_boost: f64,
    /// Index every edition even when the text repeats.
    #[arg(long)]
    no_dedup: bool,
}

#[derive(Args, Debug)]
pub(crate) struct RefsArgs {
    /// Input file, or `-` for stdin.
    #[arg(default_value = "-")]
    input: String,
    /// Write output here instead of stdout.
    #[arg(long, short)]
    out: Option<String>,
    /// Default code alias for references without an explicit code.
    #[arg(long)]
    code: Option<String>,
}

#[derive(Args, Debug)]
pub(crate) struct RetrieveArgs {
    /// JSON retrieval fixture, or `-` for stdin.
    #[arg(default_value = "-")]
    input: String,
    /// Write output here instead of stdout.
    #[arg(long, short)]
    out: Option<String>,
    /// Also build the LLM context for this query text.
    #[arg(long)]
    context: Option<String>,
    /// Total token budget for `--context`.
    #[arg(long, default_value_t = 30_000)]
    max_total_tokens: usize,
    /// Tokens reserved for the system prompt and framing.
    #[arg(long, default_value_t = 200)]
    reserved_tokens: usize,
    /// Tokenizer profile for the context budget: spec, en, ru, chars, tiktoken.
    #[arg(long, default_value = "spec")]
    profile: String,
}

#[derive(Args, Debug)]
pub(crate) struct IndexArgs {
    /// Workspace directory, or the workspace name with `--store-url`.
    #[arg(long)]
    workspace: String,
    /// Store records in PostgreSQL instead of a directory (`postgres://…`).
    #[arg(long)]
    store_url: Option<String>,
    #[command(flatten)]
    vector: VectorArgs,
    #[command(flatten)]
    graph: GraphArgs,
    /// Default code alias for references without an explicit code.
    #[arg(long)]
    code: Option<String>,
    /// `r` (recursive) or `f` (fixed windows).
    #[arg(long, short, default_value = "r")]
    strategy: String,
    /// Target chunk size in tokens.
    #[arg(long, short = 'z', default_value_t = 1200)]
    size: i64,
    /// Overlap in tokens.
    #[arg(long, short = 'o', default_value_t = 100)]
    overlap: i64,
    /// Tokenizer profile: spec, en, ru, chars.
    #[arg(long, short = 'p', default_value = "ru")]
    profile: String,
    /// Separator cascade for the recursive strategy.
    #[arg(long, short = 'c', default_value = "ru")]
    cascade: String,
    /// Emit adjacent-lemma bigrams in BM25 terms.
    #[arg(long)]
    phrases: bool,
    /// Run rule-based extraction and local embeddings after chunking.
    #[arg(long)]
    pipeline: bool,
    /// Embedding dimension for `--pipeline`.
    #[arg(long, default_value_t = 256)]
    embed_dim: usize,
    /// Use an OpenAI-compatible provider for extraction.
    #[arg(long)]
    llm: bool,
    /// Provider base URL (defaults to `RUSTRAG_LLM_BASE_URL`).
    #[arg(long)]
    llm_base_url: Option<String>,
    /// Provider model (defaults to `RUSTRAG_LLM_MODEL`).
    #[arg(long)]
    llm_model: Option<String>,
    /// Provider request timeout in seconds.
    #[arg(long, default_value_t = 120)]
    llm_timeout: u64,
    /// Upper bound for generated tokens.
    #[arg(long, default_value_t = 2048)]
    llm_max_tokens: u32,
    /// Simultaneous provider requests per document (1..=32).
    #[arg(long, default_value_t = 4)]
    llm_concurrency: usize,
    /// Run a second provider pass that adds entities missed by the first.
    #[arg(long)]
    llm_gleaning: bool,
    /// Provider embedding endpoint (OpenAI `/embeddings` or Ollama `/api/embed`).
    ///
    /// With `--pipeline`/`--llm`, vectors come from this provider and the
    /// workspace records `embedding_binding`; otherwise only local hashing is used.
    #[arg(long)]
    embedding_url: Option<String>,
    /// Provider embedding model.
    #[arg(long)]
    embedding_model: Option<String>,
    /// Embedding protocol: `openai` (default) or `ollama`.
    #[arg(long)]
    embedding_kind: Option<String>,
    /// Embedding request timeout in seconds.
    #[arg(long, default_value_t = 120)]
    embedding_timeout: u64,
    /// Texts per embedding request.
    #[arg(long, default_value_t = 64)]
    embedding_batch: usize,
    /// Expected embedding dimension (checked against the provider).
    #[arg(long)]
    embedding_dim: Option<usize>,
    /// Documents to index (front matter is honoured).
    #[arg(required = true)]
    files: Vec<String>,
}

#[derive(Args, Debug)]
pub(crate) struct QueryArgs {
    /// Workspace directory, or the workspace name with `--store-url`.
    #[arg(long)]
    workspace: String,
    /// Read records from PostgreSQL instead of a directory (`postgres://…`).
    #[arg(long)]
    store_url: Option<String>,
    #[command(flatten)]
    vector: VectorArgs,
    #[command(flatten)]
    ann: AnnArgs,
    #[command(flatten)]
    graph: GraphArgs,
    /// Query text.
    query: String,
    /// Filter by validity date (`YYYY-MM-DD` or `DD.MM.YYYY`). Defaults to today.
    #[arg(long)]
    as_of: Option<String>,
    /// Search every edition.
    #[arg(long)]
    all_dates: bool,
    /// How many hits to print.
    #[arg(long, default_value_t = 5)]
    top: usize,
    /// Emit adjacent-lemma bigrams in the query (must match indexing).
    #[arg(long)]
    phrases: bool,
    /// Hybrid retrieval mode when the workspace has vectors.
    #[arg(long, default_value = "mix")]
    mode: String,
    /// Only run BM25, ignoring stored vectors and the graph.
    #[arg(long)]
    bm25_only: bool,
    /// Provider embedding endpoint for a provider workspace (defaults to env).
    #[arg(long)]
    embedding_url: Option<String>,
    /// Provider embedding model.
    #[arg(long)]
    embedding_model: Option<String>,
    /// Embedding protocol: `openai` (default) or `ollama`.
    #[arg(long)]
    embedding_kind: Option<String>,
    /// Embedding request timeout in seconds.
    #[arg(long, default_value_t = 120)]
    embedding_timeout: u64,
    /// Texts per embedding request (a query is one text).
    #[arg(long, default_value_t = 64)]
    embedding_batch: usize,
    /// Expected embedding dimension (checked against the workspace).
    #[arg(long)]
    embedding_dim: Option<usize>,
}

#[derive(Args, Debug)]
pub(crate) struct WorkspaceArgs {
    #[command(subcommand)]
    cmd: WorkspaceCmd,
}

#[derive(Subcommand, Debug)]
pub(crate) enum WorkspaceCmd {
    /// Print counts and the declared date range.
    Info(WorkspaceInfoArgs),
    /// List workspaces under a registry root or in PostgreSQL.
    List(WorkspaceListArgs),
    /// Create a named workspace.
    Create(WorkspaceCreateArgs),
    /// Copy a file workspace into PostgreSQL.
    Copy(WorkspaceCopyArgs),
    /// Move vectors and/or the graph of a workspace into external stores.
    Adopt(WorkspaceAdoptArgs),
    /// Delete a workspace, its Qdrant collection and its Neo4j graph.
    Delete(WorkspaceDeleteArgs),
    /// Write the validity windows into the Qdrant payload (no vector is read).
    ///
    /// Needed once for a collection written before the payload had a window:
    /// without it an approximate query for a past date filters only locally.
    SyncWindows(WorkspaceAdoptArgs),
}

#[derive(Args, Debug)]
pub(crate) struct WorkspaceInfoArgs {
    /// Workspace directory, or the workspace name with `--store-url`.
    #[arg(long)]
    workspace: String,
    /// Read from PostgreSQL instead of a directory (`postgres://…`).
    #[arg(long)]
    store_url: Option<String>,
    #[command(flatten)]
    vector: VectorArgs,
    #[command(flatten)]
    graph: GraphArgs,
}

#[derive(Args, Debug)]
pub(crate) struct WorkspaceListArgs {
    /// Registry root containing named workspace directories.
    #[arg(long, required_unless_present = "store_url")]
    root: Option<String>,
    /// List the workspaces stored in PostgreSQL (`postgres://…`).
    #[arg(long)]
    store_url: Option<String>,
}

#[derive(Args, Debug)]
pub(crate) struct WorkspaceCreateArgs {
    /// Registry root containing named workspace directories.
    #[arg(long, required_unless_present = "store_url")]
    root: Option<String>,
    /// Create the workspace in PostgreSQL (`postgres://…`).
    #[arg(long)]
    store_url: Option<String>,
    /// Workspace name (letters, digits, `_`, `-`).
    #[arg(long)]
    name: String,
}

#[derive(Args, Debug)]
pub(crate) struct WorkspaceAdoptArgs {
    /// Workspace directory, or the workspace name with `--store-url`.
    #[arg(long)]
    workspace: String,
    /// Read records from PostgreSQL instead of a directory (`postgres://…`).
    #[arg(long)]
    store_url: Option<String>,
    #[command(flatten)]
    vector: VectorArgs,
    #[command(flatten)]
    graph: GraphArgs,
}

#[derive(Args, Debug)]
pub(crate) struct WorkspaceCopyArgs {
    /// Source file workspace directory.
    #[arg(long)]
    source: String,
    /// Target workspace name in PostgreSQL.
    #[arg(long)]
    name: String,
    /// Target PostgreSQL connection URL.
    #[arg(long)]
    store_url: String,
    /// Replace a non-empty target workspace.
    #[arg(long)]
    force: bool,
    #[command(flatten)]
    vector: VectorArgs,
    #[command(flatten)]
    graph: GraphArgs,
}

#[derive(Args, Debug)]
pub(crate) struct WorkspaceDeleteArgs {
    /// Workspace directory, or the workspace name with `--store-url`.
    #[arg(long)]
    workspace: String,
    /// Delete from PostgreSQL instead of a directory (`postgres://…`).
    #[arg(long)]
    store_url: Option<String>,
    #[command(flatten)]
    vector: VectorArgs,
    #[command(flatten)]
    graph: GraphArgs,
    /// Confirm the destructive deletion.
    #[arg(long)]
    yes: bool,
}

#[derive(Args, Debug)]
pub(crate) struct ServeArgs {
    /// Single existing workspace directory, or a workspace name with
    /// `--store-url`.
    #[arg(long)]
    workspace: Option<String>,
    /// Registry root with named workspace directories (file backend only).
    #[arg(long)]
    root: Option<String>,
    /// Serve workspaces from PostgreSQL (`postgres://…`) instead of a root
    /// directory. Names come from `--workspace` and `--compat-workspace`.
    #[arg(long)]
    store_url: Option<String>,
    #[command(flatten)]
    vector: VectorArgs,
    #[command(flatten)]
    ann: AnnArgs,
    #[command(flatten)]
    graph: GraphArgs,
    /// Workspace used by the React WebUI compatibility endpoints.
    ///
    /// Defaults to the directory name for `--workspace`, or the first
    /// workspace under `--root`. The scoped `/workspaces/{name}` API is always
    /// available for every workspace.
    #[arg(long)]
    compat_workspace: Option<String>,
    /// Bind address.
    #[arg(long, default_value = "127.0.0.1:8080")]
    addr: String,
    /// Emit adjacent-lemma bigrams in BM25 terms.
    #[arg(long)]
    phrases: bool,
    /// OpenAI-compatible base URL, e.g. `http://127.0.0.1:11434/v1`.
    ///
    /// When omitted, `RUSTRAG_LLM_BASE_URL` and `RUSTRAG_LLM_MODEL` are used.
    #[arg(long)]
    llm_base_url: Option<String>,
    /// Model name for the OpenAI-compatible provider.
    #[arg(long)]
    llm_model: Option<String>,
    /// Chat protocol: `openai` (default), `ollama`, `anthropic`, `gemini`, `azure` or `bedrock`.
    #[arg(long)]
    llm_kind: Option<String>,
    /// Provider request timeout in seconds.
    #[arg(long, default_value_t = 120)]
    llm_timeout: u64,
    /// Upper bound for generated tokens.
    #[arg(long, default_value_t = 2048)]
    llm_max_tokens: u32,
    /// Simultaneous provider requests per document (1..=32).
    #[arg(long, default_value_t = 4)]
    llm_concurrency: usize,
    /// Run a second provider pass that adds entities missed by the first.
    #[arg(long)]
    llm_gleaning: bool,
    /// Second provider base URL used only as the citation judge.
    ///
    /// Also `RUSTRAG_JUDGE_BASE_URL`. Without it the main LLM judges; a judge
    /// failure falls back to the main LLM.
    #[arg(long)]
    judge_base_url: Option<String>,
    /// Judge model name; also `RUSTRAG_JUDGE_MODEL`.
    #[arg(long)]
    judge_model: Option<String>,
    /// Judge protocol: `openai` (default), `ollama`, `anthropic`, `gemini` or `azure`.
    #[arg(long)]
    judge_kind: Option<String>,
    /// Judge request timeout in seconds.
    #[arg(long, default_value_t = 120)]
    judge_timeout: u64,
    /// Upper bound for judge output tokens.
    #[arg(long, default_value_t = 512)]
    judge_max_tokens: u32,
    /// Embedding endpoint (OpenAI `/embeddings` or Ollama `/api/embed`).
    #[arg(long)]
    embedding_url: Option<String>,
    /// Embedding model name.
    #[arg(long)]
    embedding_model: Option<String>,
    /// Embedding protocol: `openai` (default) or `ollama`.
    #[arg(long)]
    embedding_kind: Option<String>,
    /// Embedding request timeout in seconds.
    #[arg(long)]
    embedding_timeout: Option<u64>,
    /// Texts per embedding request.
    #[arg(long)]
    embedding_batch: Option<usize>,
    /// Expected embedding dimension.
    #[arg(long)]
    embedding_dim: Option<usize>,
    /// Docling/MinerU sidecar base URL for PDF parsing.
    ///
    /// Also `RUSTRAG_PARSER_URL`. Without it a PDF upload answers 415.
    #[arg(long)]
    parser_url: Option<String>,
    /// Sidecar protocol: `docling` (default) or `mineru`.
    #[arg(long)]
    parser_kind: Option<String>,
    /// Sidecar request timeout in seconds.
    #[arg(long)]
    parser_timeout: Option<u64>,
    /// Download images referenced by an external URL in Markdown/DOCX.
    ///
    /// Off by default (the reference stays `[image]`). Requests are
    /// SSRF-guarded: http/https only, private/loopback addresses refused,
    /// redirects re-validated, 8 MiB and the image-format check enforced.
    /// Also `RUSTRAG_EXTERNAL_IMAGES=1`.
    #[arg(long)]
    allow_external_images: bool,
    /// Full reranker endpoint URL (Cohere `/v2/rerank`, Jina, vLLM, TEI).
    #[arg(long)]
    rerank_url: Option<String>,
    /// Reranker model name.
    #[arg(long)]
    rerank_model: Option<String>,
    /// Reranker protocol: `cohere`, `jina`, `ali` or `generic`.
    #[arg(long)]
    rerank_kind: Option<String>,
    /// Reranker request timeout in seconds.
    #[arg(long)]
    rerank_timeout: Option<u64>,
    /// Drop chunks scored below this value.
    #[arg(long)]
    rerank_min_score: Option<f64>,
    /// Vision endpoint for image descriptions (`/v1/chat/completions` or Ollama
    /// `/api/chat`). Also `RUSTRAG_VLM_URL`.
    #[arg(long)]
    vlm_url: Option<String>,
    /// Vision model name. Also `RUSTRAG_VLM_MODEL`.
    #[arg(long)]
    vlm_model: Option<String>,
    /// Vision protocol: `openai` (default) or `ollama`.
    #[arg(long)]
    vlm_kind: Option<String>,
    /// Vision request timeout in seconds.
    #[arg(long)]
    vlm_timeout: Option<u64>,
    /// Upper bound for one image description.
    #[arg(long)]
    vlm_max_tokens: Option<usize>,
}

pub(crate) fn cmd_search(args: SearchArgs) -> Result<()> {
    let lemmatizer = rustrag::Lemmatizer::configured();
    let synonyms = match &args.synonyms {
        Some(path) => Some(SynonymTable::from_tsv(&fs::read_to_string(path)?)?),
        None => None,
    };
    let as_of = if args.all_dates {
        None
    } else {
        Some(match &args.as_of {
            Some(date) => Date::parse(date)?,
            None => Date::today(),
        })
    };

    let analyzer = rustrag::Analyzer::new(lemmatizer).with_phrases(args.phrases);
    let mut index = rustrag::Bm25Index::new(rustrag::Bm25Params {
        min_len: args.min_len,
        keyword_boost: args.keyword_boost,
        ..rustrag::Bm25Params::legal()
    });
    let mut documents: Vec<(String, DocumentMeta, String)> = Vec::new();
    for path in &args.files {
        let raw = fs::read_to_string(path)?;
        let (mut meta, body) = DocumentMeta::parse_front_matter(&raw)?;
        if meta.code.is_none() {
            meta.code = args.code.clone();
        }
        meta.content_hash = if args.no_dedup {
            None
        } else {
            Some(rustrag::content_id(body.trim(), ""))
        };
        documents.push((path.clone(), meta, body.to_string()));
    }
    let mut metas: Vec<DocumentMeta> = documents.iter().map(|(_, meta, _)| meta.clone()).collect();
    rustrag::resolve_windows(&mut metas);
    for ((path, _, body), meta) in documents.iter().zip(metas.iter()) {
        let analysis = analyzer.analyze(body, meta.code.as_deref());
        index.add_document(path, &analysis, meta)?;
    }

    let analysis = analyzer.analyze(&args.query, args.code.as_deref());
    let mut weighted: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
    for term in analysis.body.iter().chain(analysis.keywords.iter()) {
        weighted.insert(term.clone(), 1.0);
    }
    if let Some(table) = &synonyms {
        for term in analyzer.expand(&args.query, table) {
            weighted.entry(term).or_insert(0.5);
        }
    }
    let weighted: Vec<(String, f64)> = weighted.into_iter().collect();
    let hits = index.search_weighted(&weighted, args.top, as_of);
    let out: Vec<_> = hits
        .iter()
        .map(|h| serde_json::json!({"doc": h.doc_id, "score": h.score}))
        .collect();
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}

pub(crate) fn cmd_refs(args: RefsArgs) -> Result<()> {
    // A path is read; anything else is the literal text. `-` reads stdin.
    let text = if args.input == "-" || std::path::Path::new(&args.input).is_file() {
        read_input(&args.input)?
    } else {
        args.input.clone()
    };
    let references = extract_refs(&text, args.code.as_deref());
    let rows: Vec<_> = references
        .iter()
        .map(|reference| {
            serde_json::json!({
                "kind": reference.kind.as_str(),
                "number": reference.number,
                "code": reference.code,
                "start": reference.start,
                "end": reference.end,
                "raw": reference.raw,
                "terms": reference.terms,
            })
        })
        .collect();
    let payload = serde_json::json!({
        "refs": rows,
        "keywords": rustrag::keyword_terms(&text, args.code.as_deref()),
    });
    write_output(args.out.as_deref(), &serde_json::to_string(&payload)?)
}

pub(crate) fn cmd_retrieve(args: RetrieveArgs) -> Result<()> {
    let raw = read_input(&args.input)?;
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    let fixture: RetrievalFixture = serde_json::from_str(raw)?;
    let result = fixture.run()?;

    let entities: Vec<_> = result
        .entities
        .iter()
        .map(|hit| serde_json::json!({"name": hit.entity.name, "rank": hit.rank}))
        .collect();
    let relations: Vec<_> = result
        .relations
        .iter()
        .map(|hit| {
            serde_json::json!({
                "src": hit.relation.src,
                "tgt": hit.relation.tgt,
                "rank": hit.rank,
                "weight": hit.weight(),
            })
        })
        .collect();
    let chunks: Vec<_> = result
        .chunks
        .iter()
        .map(|item| serde_json::json!({"id": item.chunk.id, "source": item.source.as_str()}))
        .collect();
    let tracking: serde_json::Map<String, serde_json::Value> = result
        .tracking
        .iter()
        .map(|(id, entry)| {
            (
                id.clone(),
                serde_json::json!({
                    "source": entry.source.as_str(),
                    "frequency": entry.frequency,
                    "order": entry.order,
                }),
            )
        })
        .collect();

    let mut payload = serde_json::json!({
        "mode": result.mode.as_str(),
        "entities": entities,
        "relations": relations,
        "chunks": chunks,
        "tracking": tracking,
    });

    if let Some(query) = &args.context {
        let tokenizer = rustrag::json::tokenizer_for(Some(&args.profile))?;
        let options = rustrag::ContextOptions {
            mode: result.mode,
            max_total_tokens: args.max_total_tokens,
            reserved_tokens: args.reserved_tokens,
            ..Default::default()
        };
        payload["context"] = match rustrag::build_context(
            &result,
            query,
            &options,
            tokenizer.as_ref(),
        ) {
            Some(context) => serde_json::json!({
                "text": context.context,
                "entities": context.entities.len(),
                "relations": context.relations.len(),
                "chunks": context.chunks.iter().map(|chunk| chunk.chunk_id.clone()).collect::<Vec<_>>(),
                "references": context.references.iter().map(|reference| serde_json::json!({
                    "reference_id": reference.reference_id,
                    "file_path": reference.file_path,
                })).collect::<Vec<_>>(),
            }),
            None => serde_json::Value::Null,
        };
    }

    write_output(args.out.as_deref(), &serde_json::to_string(&payload)?)
}

pub(crate) fn cmd_serve(args: ServeArgs) -> Result<()> {
    let registry = if let Some(url) = &args.store_url {
        if args.root.is_some() {
            return Err(rustrag::Error::Message(
                "use --store-url without --root: PostgreSQL has no workspace directory".into(),
            ));
        }
        if let Some(name) = &args.workspace {
            rustrag::store::validate_name(name)?;
            // Only the metadata row: opening the records would read the whole
            // corpus and fail on the marker of an external vector store.
            rustrag::store::Workspace::postgres_stamp(url, name).map_err(|error| {
                rustrag::Error::Message(format!("cannot open workspace {name}: {error}"))
            })?;
        }
        rustrag::store::WorkspaceRegistry::postgres("postgres", url)
    } else {
        match (&args.workspace, &args.root) {
            (Some(_), Some(_)) => {
                return Err(rustrag::Error::Message(
                    "use either --workspace or --root, not both".into(),
                ))
            }
            (None, None) => {
                return Err(rustrag::Error::Message(
                    "serve needs --workspace DIR, --root DIR or --store-url URL".into(),
                ))
            }
            (Some(workspace), None) => {
                let path = std::path::Path::new(workspace);
                if !path.join("meta.json").exists() {
                    return Err(rustrag::Error::Message(format!(
                        "{} is not a workspace",
                        path.display()
                    )));
                }
                let parent = path
                    .parent()
                    .filter(|parent| !parent.as_os_str().is_empty())
                    .unwrap_or_else(|| std::path::Path::new("."));
                rustrag::store::WorkspaceRegistry::new(parent)?
            }
            (None, Some(root)) => rustrag::store::WorkspaceRegistry::new(root)?,
        }
    };
    let vectors = args.vector.config()?;
    let ann_limit = args.ann.limit()?;
    if ann_limit.is_some() && vectors.is_none() {
        return Err(rustrag::Error::Message(
            "--vector-ann / RUSTRAG_QDRANT_ANN requires --vector-url".into(),
        ));
    }
    let registry = match vectors {
        Some(vectors) => registry.with_vectors(vectors),
        None => registry,
    };
    let registry = match ann_limit {
        Some(limit) => registry.with_vector_ann(limit),
        None => registry,
    };
    let registry = match args.graph.config()? {
        Some(graph) => registry.with_graph(graph),
        None => registry,
    };
    let default_workspace = match (&args.workspace, &args.compat_workspace) {
        (Some(workspace), _) if args.store_url.is_some() => Some(workspace.clone()),
        (Some(workspace), _) => std::path::Path::new(workspace)
            .file_name()
            .and_then(|name| name.to_str())
            .map(str::to_string),
        (None, Some(name)) => Some(name.clone()),
        (None, None) => registry.list()?.first().map(|summary| summary.name.clone()),
    };
    let lemmatizer = rustrag::Lemmatizer::configured();
    let analyzer = rustrag::Analyzer::new(lemmatizer).with_phrases(args.phrases);
    let data_dir = std::env::var("RUSTRAG_DATA_DIR")
        .ok()
        .map(std::path::PathBuf::from)
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| registry.root().to_path_buf());
    let mut state = rustrag::api::AppState::new(registry, analyzer)
        .with_admin(&data_dir)
        .with_llm_concurrency(args.llm_concurrency)
        .with_gleaning(args.llm_gleaning)
        .with_api_token(rustrag::api::token_from_env()?)?
        .with_ldap(rustrag::api::ldap_from_env()?);
    if let Some(name) = default_workspace {
        state = state.with_default_workspace(name);
    }
    let llm = match (&args.llm_base_url, &args.llm_model) {
        (Some(base_url), Some(model)) => Some(
            rustrag::LlmConfig::new(base_url.clone(), model.clone())
                .with_api_key(std::env::var("RUSTRAG_LLM_API_KEY").ok()),
        ),
        (None, None) => rustrag::LlmConfig::from_env(),
        _ => {
            return Err(rustrag::Error::Message(
                "--llm-base-url and --llm-model must be set together".into(),
            ))
        }
    };
    if let Some(config) = llm {
        let kind = match args.llm_kind {
            Some(kind) => rustrag::ChatKind::parse(&kind).ok_or_else(|| {
                rustrag::Error::Message(format!(
                    "unknown LLM kind: {kind}; use openai, ollama, anthropic, gemini, azure or bedrock"
                ))
            })?,
            None => config.kind,
        };
        let config = match std::env::var("RUSTRAG_LLM_CONTEXT_TOKENS")
            .ok()
            .and_then(|tokens| tokens.trim().parse::<u32>().ok())
        {
            Some(tokens) => config.with_context_tokens(tokens),
            None => config,
        };
        let client = rustrag::ChatClient::new(
            config
                .with_kind(kind)
                .with_timeout(args.llm_timeout)
                .with_max_tokens(args.llm_max_tokens),
        )?;
        state = state.with_llm(client);
    }
    let judge = match (&args.judge_base_url, &args.judge_model) {
        (Some(base_url), Some(model)) => Some(
            rustrag::LlmConfig::new(base_url.clone(), model.clone())
                .with_api_key(std::env::var("RUSTRAG_JUDGE_API_KEY").ok()),
        ),
        (None, None) => rustrag::LlmConfig::from_env_named("RUSTRAG_JUDGE"),
        _ => {
            return Err(rustrag::Error::Message(
                "--judge-base-url and --judge-model must be set together".into(),
            ))
        }
    };
    if let Some(config) = judge {
        let kind = match args.judge_kind {
            Some(kind) => rustrag::ChatKind::parse(&kind).ok_or_else(|| {
                rustrag::Error::Message(format!(
                    "unknown judge kind: {kind}; use openai, ollama, anthropic, gemini, azure or bedrock"
                ))
            })?,
            None => config.kind,
        };
        let client = rustrag::ChatClient::new(
            config
                .with_kind(kind)
                .with_timeout(args.judge_timeout)
                .with_max_tokens(args.judge_max_tokens),
        )?;
        state = state.with_judge(client);
    }
    let mut parser = rustrag::ParserConfig::from_env();
    if let Some(url) = args.parser_url {
        let url = url.trim().trim_end_matches('/').to_string();
        if !url.is_empty() {
            parser.url = Some(url);
        }
    }
    if let Some(kind) = args.parser_kind {
        parser.kind = rustrag::ParserKind::parse(&kind).ok_or_else(|| {
            rustrag::Error::Message(format!(
                "unknown parser kind: {kind}; use docling or mineru"
            ))
        })?;
    }
    if let Some(timeout) = args.parser_timeout {
        parser.timeout = std::time::Duration::from_secs(timeout.clamp(1, 3600));
    }
    if args.allow_external_images {
        parser.external_images = true;
    }
    state = state.with_parser(parser);
    let mut embedding = rustrag::EmbeddingConfig::from_env();
    if let Some(config) = embedding.as_mut() {
        if let Some(url) = args.embedding_url {
            config.endpoint = url.trim().to_string();
        }
        if let Some(model) = args.embedding_model {
            config.model = model.trim().to_string();
        }
        if let Some(kind) = args.embedding_kind {
            config.kind = rustrag::EmbedKind::parse(&kind).ok_or_else(|| {
                rustrag::Error::Message(format!(
                    "unknown embedding kind: {kind}; use openai, ollama or azure"
                ))
            })?;
        }
        if let Some(timeout) = args.embedding_timeout {
            config.timeout = std::time::Duration::from_secs(timeout.clamp(1, 3600));
        }
        if let Some(batch) = args.embedding_batch {
            config.batch_size = batch.clamp(1, 512);
        }
        if let Some(dim) = args.embedding_dim {
            config.dimensions = Some(dim.max(1));
        }
    } else if args.embedding_url.is_some()
        || args.embedding_model.is_some()
        || args.embedding_kind.is_some()
    {
        let mut config = rustrag::EmbeddingConfig {
            endpoint: args.embedding_url.unwrap_or_default().trim().to_string(),
            model: args.embedding_model.unwrap_or_default().trim().to_string(),
            kind: rustrag::EmbedKind::default(),
            timeout: std::time::Duration::from_secs(120),
            batch_size: 64,
            api_key: std::env::var("RUSTRAG_EMBEDDING_API_KEY").ok(),
            dimensions: args.embedding_dim,
        };
        if let Some(kind) = args.embedding_kind {
            config.kind = rustrag::EmbedKind::parse(&kind).ok_or_else(|| {
                rustrag::Error::Message(format!(
                    "unknown embedding kind: {kind}; use openai, ollama or azure"
                ))
            })?;
        }
        if config.endpoint.is_empty() || config.model.is_empty() {
            return Err(rustrag::Error::Message(
                "embedding provider needs both --embedding-url/RUSTRAG_EMBEDDING_URL \
                 and --embedding-model/RUSTRAG_EMBEDDING_MODEL"
                    .into(),
            ));
        }
        embedding = Some(config);
    }
    if let Some(config) = embedding {
        if config.endpoint.trim().is_empty() || config.model.trim().is_empty() {
            return Err(rustrag::Error::Message(
                "embedding provider needs both --embedding-url/RUSTRAG_EMBEDDING_URL \
                 and --embedding-model/RUSTRAG_EMBEDDING_MODEL"
                    .into(),
            ));
        }
        state = state.with_embedder(rustrag::EmbeddingClient::new(config)?);
    }
    let mut rerank = rustrag::RerankConfig::from_env();
    if let Some(url) = args.rerank_url {
        let url = url.trim().to_string();
        if !url.is_empty() {
            rerank.get_or_insert_with(|| rustrag::RerankConfig {
                endpoint: url.clone(),
                model: String::new(),
                kind: rustrag::RerankKind::default(),
                timeout: std::time::Duration::from_secs(30),
                api_key: None,
                min_score: 0.0,
            });
            if let Some(config) = rerank.as_mut() {
                config.endpoint = url;
            }
        }
    }
    if let Some(model) = args.rerank_model {
        let model = model.trim().to_string();
        if !model.is_empty() {
            rerank.get_or_insert_with(|| rustrag::RerankConfig {
                endpoint: String::new(),
                model: model.clone(),
                kind: rustrag::RerankKind::default(),
                timeout: std::time::Duration::from_secs(30),
                api_key: None,
                min_score: 0.0,
            });
            if let Some(config) = rerank.as_mut() {
                config.model = model;
            }
        }
    }
    if let Some(kind) = args.rerank_kind {
        let kind = rustrag::RerankKind::parse(&kind).ok_or_else(|| {
            rustrag::Error::Message(format!(
                "unknown rerank kind: {kind}; use cohere, jina, ali or generic"
            ))
        })?;
        if let Some(config) = rerank.as_mut() {
            config.kind = kind;
        }
    }
    if let Some(timeout) = args.rerank_timeout {
        if let Some(config) = rerank.as_mut() {
            config.timeout = std::time::Duration::from_secs(timeout.clamp(1, 600));
        }
    }
    if let Some(score) = args.rerank_min_score {
        if let Some(config) = rerank.as_mut() {
            config.min_score = score;
        }
    }
    if let Some(config) = rerank {
        if config.endpoint.trim().is_empty() || config.model.trim().is_empty() {
            return Err(rustrag::Error::Message(
                "reranking needs both --rerank-url/RUSTRAG_RERANK_URL and \
                 --rerank-model/RUSTRAG_RERANK_MODEL"
                    .into(),
            ));
        }
        state = state.with_reranker(rustrag::Reranker::new(config)?);
    }
    let mut vlm = rustrag::VlmConfig::from_env();
    if let Some(url) = args.vlm_url.as_deref() {
        let url = url.trim().to_string();
        match vlm.as_mut() {
            Some(config) => config.endpoint = url,
            None => {
                if let Some(model) = args.vlm_model.as_deref() {
                    vlm = Some(rustrag::VlmConfig::new(url, model.trim()));
                }
            }
        }
    }
    if let Some(model) = args.vlm_model.as_deref() {
        let model = model.trim().to_string();
        match vlm.as_mut() {
            Some(config) => config.model = model,
            None => {
                if let Some(url) = args.vlm_url.as_deref() {
                    vlm = Some(rustrag::VlmConfig::new(url.trim(), model));
                }
            }
        }
    }
    if let Some(kind) = args.vlm_kind.as_deref() {
        let kind = rustrag::VlmKind::parse(kind).ok_or_else(|| {
            rustrag::Error::Message(format!("unknown VLM kind: {kind}; use openai or ollama"))
        })?;
        if let Some(config) = vlm.as_mut() {
            config.kind = kind;
        }
    }
    if let Some(timeout) = args.vlm_timeout {
        if let Some(config) = vlm.as_mut() {
            config.timeout = std::time::Duration::from_secs(timeout.clamp(1, 600));
        }
    }
    if let Some(tokens) = args.vlm_max_tokens {
        if let Some(config) = vlm.as_mut() {
            config.max_tokens = tokens.clamp(32, 4096);
        }
    }
    if (args.vlm_url.is_some() || args.vlm_model.is_some())
        && vlm.as_ref().is_none_or(|config| {
            config.endpoint.trim().is_empty() || config.model.trim().is_empty()
        })
    {
        return Err(rustrag::Error::Message(
            "image descriptions need both --vlm-url/RUSTRAG_VLM_URL and \
             --vlm-model/RUSTRAG_VLM_MODEL"
                .into(),
        ));
    }
    if let Some(config) = vlm {
        state = state.with_vlm(rustrag::VisionClient::new(config)?);
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|error| rustrag::Error::Message(format!("runtime error: {error}")))?;
    let result = runtime.block_on(async { rustrag::api::serve(state, &args.addr).await });
    // Leftover tasks (a streamed answer, a blocking query) must not hold the
    // exit after a graceful stop.
    runtime.shutdown_timeout(std::time::Duration::from_secs(5));
    result
}

mod migrate;
mod store;
pub(crate) use migrate::{cmd_migrate, MigrateArgs};
pub(crate) use store::{cmd_index, cmd_query, cmd_workspace};
