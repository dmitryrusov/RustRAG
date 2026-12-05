//! `rustrag` — one binary, several text-processing subcommands.
//!
//! The binary is intentionally a single executable with subcommands rather than
//! a family of small tools: packaging (`deb`, `rpm`, Windows MSI/zip) stays one
//! artifact per platform, and every capability is reachable from a shell.
//!
//! ```text
//! rustrag chunk  -s r -z 1200 -o 100 -c rustrag corpus.txt
//! rustrag jobs   --in jobs.jsonl --out results.jsonl
//! rustrag tokenize --profile spec --windows 1200 corpus.txt
//! rustrag segment corpus.txt
//! rustrag normalize --key "Everything, «well»"
//! rustrag retrieve fixture.json
//! rustrag bench --bytes 8388608 --iters 3
//! ```

use std::fs;
use std::io::{self, Read, Write};
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};

use rustrag::bench::run_matrix;
use rustrag::json::{
    run_job, run_job_envelope, tokenizer_for_with_vocab, ChunkJson, Job, JobResponse,
};
use rustrag::normalize::Normalizer;
use rustrag::recursive::cascade_by_name;
use rustrag::ru_text::split_sentences;
use rustrag::text::Doc;
use rustrag::{Error, Result};

mod search;

use search::{
    cmd_index, cmd_migrate, cmd_query, cmd_refs, cmd_retrieve, cmd_search, cmd_serve,
    cmd_workspace, IndexArgs, MigrateArgs, QueryArgs, RefsArgs, RetrieveArgs, SearchArgs,
    ServeArgs, WorkspaceArgs,
};

#[derive(Parser, Debug)]
#[command(
    name = "rustrag",
    version,
    about = "RustRAG core in Safe Rust: chunking, BM25, knowledge graph, retrieval modes",
    disable_help_subcommand = true
)]
struct Cli {
    /// Lemma dictionary (`.lrdict` or `.lrdict.gz`) for every subcommand.
    ///
    /// Also read from `RUSTRAG_DICT`. Without it only the out-of-vocabulary
    /// guesser runs.
    #[arg(long, global = true, value_name = "PATH")]
    dict: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
#[allow(clippy::large_enum_variant)]
enum Command {
    /// Chunk a document with the fixed-token (f) or recursive (r) strategy.
    Chunk(ChunkArgs),
    /// Run JSONL jobs — the A/B parity and batch interface.
    Jobs(JobsArgs),
    /// Count tokens and, optionally, show the windows for a size.
    Tokenize(TokenizeArgs),
    /// Split text into sentences.
    Segment(InputArgs),
    /// Normalize text (display form or lookup key).
    Normalize(NormalizeArgs),
    /// Lemmatize words (dictionary + OOV guesser).
    Lemma(LemmaArgs),
    /// Build and inspect `.lrdict` dictionaries.
    Dict(DictArgs),
    /// Compute a compatible content id (MD5).
    Id(IdArgs),
    /// Rank documents by BM25 over lemma terms.
    Search(SearchArgs),
    /// Extract legal references and keyword terms.
    Refs(RefsArgs),
    /// Run the retrieval selection pipeline over a JSON fixture.
    Retrieve(RetrieveArgs),
    /// Index documents into a file-backed workspace.
    Index(IndexArgs),
    /// Query a workspace with BM25 and the date filter.
    Query(QueryArgs),
    /// Inspect a workspace.
    Workspace(WorkspaceArgs),
    /// Migrate a supported source store into a workspace.
    Migrate(MigrateArgs),
    /// Serve the REST API over a workspace.
    Serve(ServeArgs),
    /// Run the deterministic micro-benchmark matrix.
    Bench(BenchArgs),
}

#[derive(Args, Debug)]
struct ChunkArgs {
    /// Input file, or `-` for stdin.
    #[arg(default_value = "-")]
    input: String,
    /// Write output here instead of stdout.
    #[arg(long, short)]
    out: Option<String>,
    /// `f` (fixed windows) or `r` (recursive character).
    #[arg(long, short, default_value = "r")]
    strategy: String,
    /// Target chunk size in tokens.
    #[arg(long, short = 'z', default_value_t = 1200)]
    size: i64,
    /// Overlap in tokens.
    #[arg(long, short = 'o', default_value_t = 100)]
    overlap: i64,
    /// Tokenizer profile: spec, en, ru, chars, tiktoken.
    #[arg(long, short = 'p', default_value = "ru")]
    profile: String,
    /// Vocabulary file for `--profile tiktoken`.
    #[arg(long, default_value = "data/cl100k_base.tiktoken")]
    vocab: String,
    /// Separator cascade: ru, rustrag, langchain, none.
    #[arg(long, short = 'c', default_value = "ru")]
    cascade: String,
    /// Emit `_source_span` for every chunk.
    #[arg(long)]
    source_span: bool,
    /// Segment on this delimiter first (fixed strategy).
    #[arg(long)]
    split_by_character: Option<String>,
    /// Fail instead of re-splitting an oversized segment.
    #[arg(long)]
    split_by_character_only: bool,
}

#[derive(Args, Debug)]
struct JobsArgs {
    /// JSONL input, or `-` for stdin.
    #[arg(long, default_value = "-")]
    r#in: String,
    /// Write results here instead of stdout.
    #[arg(long)]
    out: Option<String>,
}

#[derive(Args, Debug)]
struct TokenizeArgs {
    /// Input file, or `-` for stdin.
    #[arg(default_value = "-")]
    input: String,
    /// Tokenizer profile: spec, en, ru, chars, tiktoken.
    #[arg(long, short = 'p', default_value = "ru")]
    profile: String,
    /// Vocabulary file for `--profile tiktoken`.
    #[arg(long, default_value = "data/cl100k_base.tiktoken")]
    vocab: String,
    /// Also emit windows of this many tokens.
    #[arg(long)]
    windows: Option<usize>,
}

#[derive(Args, Debug)]
struct InputArgs {
    /// Input file, or `-` for stdin.
    #[arg(default_value = "-")]
    input: String,
    /// Write output here instead of stdout.
    #[arg(long, short)]
    out: Option<String>,
}

#[derive(Args, Debug)]
struct NormalizeArgs {
    /// Text to normalize, or `-` to read stdin.
    #[arg(default_value = "-")]
    input: String,
    /// Emit the lookup key instead of the display form.
    #[arg(long)]
    key: bool,
    /// Apply the entity-name contract (`normalize_entity_name`).
    #[arg(long)]
    entity: bool,
    /// Keep `ё` as written.
    #[arg(long)]
    keep_yo: bool,
}

#[derive(Args, Debug)]
struct LemmaArgs {
    /// Word or phrase to lemmatize, or `-` to read one per line from stdin/file.
    #[arg(default_value = "-")]
    input: String,
    /// Disable the out-of-vocabulary guesser.
    #[arg(long)]
    no_guess: bool,
    /// Maximum candidates per word.
    #[arg(long, default_value_t = 3)]
    max: usize,
    /// Write output here instead of stdout.
    #[arg(long, short)]
    out: Option<String>,
}

#[derive(Args, Debug)]
struct DictArgs {
    #[command(subcommand)]
    cmd: DictCmd,
}

#[derive(Subcommand, Debug)]
enum DictCmd {
    /// Build a `.lrdict` from TSV or an OpenCorpora XML dump.
    Build(DictBuildArgs),
    /// Print header statistics of a `.lrdict`.
    Info(DictInfoArgs),
}

#[derive(Args, Debug)]
struct DictBuildArgs {
    /// TSV source: form<TAB>lemma<TAB>POS.
    #[arg(long)]
    tsv: Option<String>,
    /// OpenCorpora dict.opcorpora.xml source (plain or `.gz`), repeatable.
    #[arg(long, num_args = 1..)]
    opencorpora: Vec<String>,
    /// Universal Dependencies CoNLL-U file or directory, repeatable.
    #[arg(long, num_args = 1..)]
    conllu: Vec<String>,
    /// Frequency TSV: `form<TAB>lemma<TAB>count`, used to order homonyms.
    #[arg(long)]
    freq: Option<String>,
    /// Output `.lrdict` path.
    #[arg(long)]
    out: String,
}

#[derive(Args, Debug)]
struct DictInfoArgs {
    /// `.lrdict` to inspect.
    #[arg(long)]
    dict: String,
}

#[derive(Args, Debug)]
struct IdArgs {
    /// Values to hash: one value is a content id, two or more use the
    /// length-prefixed cache-key form. `-` reads the whole stdin as one value.
    #[arg(required = true, num_args = 1..)]
    values: Vec<String>,
    /// Prefix prepended to the id (`doc-`, `chunk-`, `ent-`, `rel-`).
    #[arg(long, default_value = "")]
    prefix: String,
}

#[derive(Args, Debug)]
struct BenchArgs {
    /// Corpus size in bytes.
    #[arg(long, default_value_t = 4 * 1024 * 1024)]
    bytes: usize,
    /// Repetitions per configuration (best is reported).
    #[arg(long, default_value_t = 3)]
    iters: u32,
    /// Chunk size in tokens.
    #[arg(long, default_value_t = 1200)]
    size: i64,
    /// Overlap in tokens.
    #[arg(long, default_value_t = 100)]
    overlap: i64,
    /// Write the generated corpus here (for cross-language benchmarks).
    #[arg(long)]
    corpus_out: Option<String>,
}

fn main() -> ExitCode {
    let cli = Cli::parse_from(rustrag::api::prepare_server_args(
        std::env::args_os().collect(),
    ));
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("rustrag: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<()> {
    // Only the paths that build an `Analyzer` pay for decoding the dictionary.
    let needs_dictionary = matches!(
        cli.command,
        Command::Lemma(_)
            | Command::Search(_)
            | Command::Index(_)
            | Command::Query(_)
            | Command::Migrate(_)
            | Command::Serve(_)
    );
    let dictionary = if needs_dictionary {
        load_dictionary(cli.dict.as_deref())?
    } else {
        None
    };
    rustrag::ru_lemma::configure_dictionary(dictionary.clone());
    let context_model = if needs_dictionary {
        load_context_model(cli.dict.as_deref())?
    } else {
        None
    };
    rustrag::ru_lemma::configure_context_model(context_model);
    let perceptron = if needs_dictionary {
        load_perceptron_model(cli.dict.as_deref())?
    } else {
        None
    };
    rustrag::ru_lemma::configure_perceptron_model(perceptron);
    match cli.command {
        Command::Chunk(args) => cmd_chunk(args),
        Command::Jobs(args) => cmd_jobs(args),
        Command::Tokenize(args) => cmd_tokenize(args),
        Command::Segment(args) => cmd_segment(args),
        Command::Normalize(args) => cmd_normalize(args),
        Command::Lemma(args) => cmd_lemma(args, dictionary),
        Command::Dict(args) => cmd_dict(args),
        Command::Id(args) => cmd_id(args),
        Command::Search(args) => cmd_search(args),
        Command::Refs(args) => cmd_refs(args),
        Command::Retrieve(args) => cmd_retrieve(args),
        Command::Index(args) => cmd_index(args),
        Command::Query(args) => cmd_query(args),
        Command::Workspace(args) => cmd_workspace(args),
        Command::Migrate(args) => cmd_migrate(args),
        Command::Serve(args) => cmd_serve(args),
        Command::Bench(args) => cmd_bench(args),
    }
}

fn cmd_chunk(args: ChunkArgs) -> Result<()> {
    let text = read_input(&args.input)?;
    let job = Job {
        strategy: args.strategy,
        text,
        size: args.size,
        overlap: args.overlap,
        profile: Some(args.profile),
        separators: cascade_by_name(&args.cascade),
        emit_source_span: args.source_span,
        split_by_character: args.split_by_character,
        split_by_character_only: args.split_by_character_only,
        vocab: Some(args.vocab),
        allow_word_cuts: false,
    };
    let chunks: Vec<ChunkJson> = run_job(&job)?;
    let body = serde_json::to_string(&chunks)?;
    write_output(args.out.as_deref(), &body)
}

fn cmd_jobs(args: JobsArgs) -> Result<()> {
    let raw = read_input(&args.r#in)?;
    let mut out = String::with_capacity(raw.len());
    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<Job>(line) {
            Ok(job) => run_job_envelope(&job),
            Err(e) => JobResponse::Err {
                error: format!("json error: {e}"),
            },
        };
        out.push_str(&serde_json::to_string(&response)?);
        out.push('\n');
    }
    write_output(args.out.as_deref(), &out)
}

fn cmd_tokenize(args: TokenizeArgs) -> Result<()> {
    // A path is read; anything else is the literal text. `-` reads stdin.
    let text = if args.input == "-" || std::path::Path::new(&args.input).is_file() {
        read_input(&args.input)?
    } else {
        args.input.clone()
    };
    let tok =
        tokenizer_for_with_vocab(Some(&args.profile), Some(std::path::Path::new(&args.vocab)))?;
    let doc = Doc::new(&text);
    let tokens = tok.count(doc.all());
    let mut payload = serde_json::json!({
        "profile": tok.profile(),
        "chars": doc.len(),
        "bytes": text.len(),
        "tokens": tokens,
    });
    if let Some(window) = args.windows {
        let spans = tok
            .split_by_token_limit(doc.all(), window, 0)
            .map_err(|e| match e {
                Error::TokenBudget {
                    code_point_tokens,
                    preview,
                    ..
                } => Error::ChunkTokenLimitExceeded {
                    chunk_tokens: code_point_tokens,
                    chunk_token_limit: window as i64,
                    chunk_preview: preview,
                },
                other => other,
            })?;
        let spans: Vec<_> = spans
            .iter()
            .map(|s| serde_json::json!({"start": s.start, "end": s.end, "tokens": s.tokens}))
            .collect();
        payload["windows"] = serde_json::Value::Array(spans);
    }
    println!("{}", serde_json::to_string(&payload)?);
    Ok(())
}

fn cmd_segment(args: InputArgs) -> Result<()> {
    let text = read_input(&args.input)?;
    let doc = Doc::new(&text);
    let sentences: Vec<_> = split_sentences(&doc)
        .into_iter()
        .map(|s| {
            serde_json::json!({
                "start": s.start,
                "end": s.end,
                "text": s.text(&doc),
            })
        })
        .collect();
    let body = serde_json::to_string(&serde_json::json!({"sentences": sentences}))?;
    write_output(args.out.as_deref(), &body)
}

fn cmd_normalize(args: NormalizeArgs) -> Result<()> {
    // A path is read; anything else is the literal text. `-` reads stdin.
    let text = if args.input == "-" || std::path::Path::new(&args.input).is_file() {
        read_input(&args.input)?
    } else {
        args.input.clone()
    };
    let normalizer = Normalizer {
        fold_yo: !args.keep_yo,
        ..Default::default()
    };
    let out = if args.entity {
        rustrag::normalize_entity_name(&text, true)
    } else if args.key {
        normalizer.key(&text)
    } else {
        normalizer.text(&text)
    };
    println!("{out}");
    Ok(())
}

fn load_dictionary(explicit: Option<&str>) -> Result<Option<std::sync::Arc<rustrag::LemmaDb>>> {
    let path = explicit
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os(rustrag::ru_lemma::DICT_ENV).map(std::path::PathBuf::from))
        .or_else(default_dictionary_path);
    let Some(path) = path else {
        return Ok(None);
    };
    Ok(Some(std::sync::Arc::new(rustrag::LemmaDb::open(&path)?)))
}

/// Dictionary installed next to the binary or in the package data directory.
///
/// `dist` archives keep `data/ru.lrdict.gz` beside `rustrag.exe`; a Linux package
/// installs it to `/usr/share/rustrag`; a source checkout has it in `data/`.
/// An explicit `--dict` or `RUSTRAG_DICT` always wins.
fn default_dictionary_path() -> Option<std::path::PathBuf> {
    default_data_path("ru.lrdict.gz")
}

fn default_context_path() -> Option<std::path::PathBuf> {
    default_data_path("ru_context.tsv.gz")
}

fn default_perceptron_path() -> Option<std::path::PathBuf> {
    default_data_path("ru_context_perceptron.tsv.gz")
}

fn default_data_path(file: &str) -> Option<std::path::PathBuf> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(std::path::Path::to_path_buf));
    let mut candidates = Vec::with_capacity(3);
    if let Some(dir) = exe_dir {
        candidates.push(dir.join("data").join(file));
        candidates.push(dir.join("..").join("share").join("rustrag").join(file));
    }
    candidates.push(std::path::PathBuf::from("data").join(file));
    candidates.into_iter().find(|path| path.is_file())
}

/// Load the homonym-context model that ships beside the dictionary.
///
/// An explicit `--dict`/`RUSTRAG_DICT` selects the sibling
/// `ru_context.tsv.gz`; when that file is absent the model is simply disabled,
/// so a custom dictionary never picks up an unrelated model from the checkout.
fn load_context_model(
    explicit: Option<&str>,
) -> Result<Option<std::sync::Arc<rustrag::ContextModel>>> {
    let explicit_path = explicit
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os(rustrag::ru_lemma::DICT_ENV).map(std::path::PathBuf::from));
    let path = match explicit_path {
        Some(dictionary) => {
            let sibling = dictionary.with_file_name("ru_context.tsv.gz");
            sibling.is_file().then_some(sibling)
        }
        None => default_context_path(),
    };
    match path {
        Some(path) => Ok(Some(std::sync::Arc::new(rustrag::ContextModel::load(
            &path,
        )?))),
        None => Ok(None),
    }
}

/// Load the perceptron context model that ships beside the dictionary.
///
/// The model is optional and supersedes `ru_context.tsv.gz`: without it the
/// decision list (or frequency order) still works. An explicit `--dict` selects
/// its sibling `ru_context_perceptron.tsv.gz`, so a custom dictionary never
/// picks up a model from the checkout.
fn load_perceptron_model(
    explicit: Option<&str>,
) -> Result<Option<std::sync::Arc<rustrag::ru_context::PerceptronModel>>> {
    let explicit_path = explicit
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os(rustrag::ru_lemma::DICT_ENV).map(std::path::PathBuf::from));
    let path = match explicit_path {
        Some(dictionary) => {
            let sibling = dictionary.with_file_name("ru_context_perceptron.tsv.gz");
            sibling.is_file().then_some(sibling)
        }
        None => default_perceptron_path(),
    };
    match path {
        Some(path) => Ok(Some(std::sync::Arc::new(
            rustrag::ru_context::PerceptronModel::load(&path)?,
        ))),
        None => Ok(None),
    }
}

fn cmd_lemma(args: LemmaArgs, dictionary: Option<std::sync::Arc<rustrag::LemmaDb>>) -> Result<()> {
    let mut lemmatizer = rustrag::Lemmatizer::new_shared(dictionary);
    if args.no_guess {
        lemmatizer = lemmatizer.with_guessing(false);
    }
    lemmatizer = lemmatizer.with_max_candidates(args.max);

    let words: Vec<String> = if args.input == "-" {
        let raw = read_input("-")?;
        raw.lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().to_string())
            .collect()
    } else if std::path::Path::new(&args.input).is_file() {
        let raw = read_input(&args.input)?;
        raw.lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().to_string())
            .collect()
    } else {
        vec![args.input.clone()]
    };

    let mut out = String::new();
    for word in &words {
        let lemmas: Vec<_> = lemmatizer
            .lemmas(word)
            .into_iter()
            .map(|l| {
                serde_json::json!({
                    "text": l.text,
                    "pos": l.pos.as_str(),
                    "source": l.source.as_str(),
                    "weight": l.weight,
                })
            })
            .collect();
        let row = serde_json::json!({ "word": word, "lemmas": lemmas });
        out.push_str(&serde_json::to_string(&row)?);
        out.push('\n');
    }
    write_output(args.out.as_deref(), &out)
}

fn cmd_dict(args: DictArgs) -> Result<()> {
    match args.cmd {
        DictCmd::Build(build) => {
            let mut builder = rustrag::DictBuilder::new();
            let mut sources = 0;
            if let Some(path) = &build.tsv {
                let text = fs::read_to_string(path)?;
                sources += builder.import_tsv(&text)?;
            }
            for path in &build.opencorpora {
                sources += builder.import_opencorpora(std::path::Path::new(path))?;
            }
            for path in &build.conllu {
                sources += builder.import_conllu(std::path::Path::new(path))?;
            }
            if let Some(path) = &build.freq {
                builder.import_frequencies_file(std::path::Path::new(path))?;
            }
            if sources == 0 {
                return Err(Error::Message(
                    "dict build needs --tsv, --opencorpora or --conllu".into(),
                ));
            }
            let bytes = builder.build()?;
            fs::write(&build.out, &bytes)?;
            let info = rustrag::LemmaDb::from_bytes(bytes)?;
            println!(
                "{}: {} entries, {} lemmas, {} bytes",
                build.out,
                info.entries(),
                info.lemmas(),
                fs::metadata(&build.out)?.len()
            );
            Ok(())
        }
        DictCmd::Info(info) => {
            let db = rustrag::LemmaDb::open(std::path::Path::new(&info.dict))?;
            println!(
                "{}: {} entries, {} lemmas",
                info.dict,
                db.entries(),
                db.lemmas()
            );
            Ok(())
        }
    }
}

fn cmd_id(args: IdArgs) -> Result<()> {
    let values = if args.values.len() == 1 && args.values[0] == "-" {
        vec![read_input("-")?]
    } else {
        args.values
    };
    let id = if values.len() == 1 {
        rustrag::content_id(&values[0], &args.prefix)
    } else {
        format!("{}{}", args.prefix, rustrag::args_hash(&values))
    };
    println!("{id}");
    Ok(())
}

fn cmd_bench(args: BenchArgs) -> Result<()> {
    if let Some(path) = &args.corpus_out {
        fs::write(path, rustrag::bench::synthetic_text(args.bytes))?;
    }
    let rows = run_matrix(args.bytes, args.iters, args.size, args.overlap)?;
    for row in &rows {
        println!("{}", row.line());
    }
    Ok(())
}

pub(crate) fn read_input(path: &str) -> Result<String> {
    if path == "-" {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf)?;
        return Ok(buf);
    }
    Ok(fs::read_to_string(path)?)
}

pub(crate) fn write_output(path: Option<&str>, body: &str) -> Result<()> {
    match path {
        Some(p) if p != "-" => {
            fs::write(p, body)?;
            Ok(())
        }
        _ => {
            let mut stdout = io::stdout().lock();
            stdout.write_all(body.as_bytes())?;
            if !body.ends_with('\n') {
                stdout.write_all(b"\n")?;
            }
            stdout.flush()?;
            Ok(())
        }
    }
}
