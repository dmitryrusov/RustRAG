//! `migrate` subcommand: import a foreign store into a workspace.
//!
//! `--source` changes meaning with the format: a directory for the reference implementation files
//! and GraphRAG tables, a `postgres://` URL for the PostgreSQL backend, and a
//! base URL for Qdrant and Neo4j. The actual importers live in the library;
//! this module only maps CLI arguments onto them.

use clap::{Args, ValueEnum};

use rustrag::edition::Date;
use rustrag::Result;

#[derive(Args, Debug)]
pub(crate) struct MigrateArgs {
    /// Source format.
    #[arg(long, value_enum, default_value_t = MigrateFormat::Files)]
    pub(crate) format: MigrateFormat,
    /// The reference implementation working directory, GraphRAG output directory, a `postgres://`
    /// connection URL (`--format postgres`), a Qdrant base URL (`--format
    /// qdrant`), a Neo4j HTTP URL (`--format neo4j`) or a MongoDB connection
    /// URL (`--format mongodb`; the URL's database defaults to the source default).
    #[arg(long)]
    pub(crate) source: String,
    /// Source the reference implementation `workspace` column value (`--format postgres`),
    /// `workspace_id` payload value (`--format qdrant`), Neo4j node label
    /// (`--format neo4j`; defaults to `base`) or MongoDB collection prefix
    /// (`--format mongodb`; collections are `{workspace}_full_docs`, …).
    ///
    /// Optional when the source holds exactly one workspace / has no filter.
    #[arg(long)]
    pub(crate) source_workspace: Option<String>,
    /// Model suffix shared by the three Qdrant collections (`--format qdrant`).
    ///
    /// Detected when the server holds exactly one complete
    /// `lightrag_vdb_{chunks,entities,relationships}[_{suffix}]` triplet.
    #[arg(long)]
    pub(crate) collection_suffix: Option<String>,
    /// Neo4j database name (`--format neo4j`).
    #[arg(long, default_value = "neo4j")]
    pub(crate) neo4j_database: String,
    /// Destination workspace directory (created when absent).
    #[arg(long)]
    pub(crate) workspace: String,
    /// Work identifier for documents without their own.
    #[arg(long)]
    pub(crate) work: Option<String>,
    /// Default legal code alias for documents without their own.
    #[arg(long)]
    pub(crate) code: Option<String>,
    /// Validity start for documents without their own (`YYYY-MM-DD`).
    #[arg(long)]
    pub(crate) edition: Option<String>,
    /// Parse and report without writing.
    #[arg(long)]
    pub(crate) dry_run: bool,
    /// Merge into a non-empty workspace.
    #[arg(long)]
    pub(crate) force: bool,
    /// Emit adjacent-lemma bigrams in BM25 terms.
    #[arg(long)]
    pub(crate) phrases: bool,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum MigrateFormat {
    /// File-backed JSON KV, GraphML and NanoVectorDB stores.
    Files,
    /// The reference implementation PostgreSQL tables (`LIGHTRAG_*`, filtered by `workspace`).
    Postgres,
    /// The reference implementation Qdrant collections (`lightrag_vdb_*`).
    Qdrant,
    /// Merge a reference implementation Neo4j graph into an existing workspace.
    Neo4j,
    /// GraphRAG CSV/JSON/Parquet table exports (`create_final_*`).
    Graphrag,
    /// The reference implementation MongoDB collections (`{workspace}_vdb_*`, `full_docs`, …).
    Mongodb,
    /// GraphRAG Parquet exports (alias of `graphrag`; Parquet wins when present).
    Parquet,
}

pub(crate) fn cmd_migrate(args: MigrateArgs) -> Result<()> {
    let uses_workspace_flag = matches!(
        args.format,
        MigrateFormat::Postgres
            | MigrateFormat::Qdrant
            | MigrateFormat::Neo4j
            | MigrateFormat::Mongodb
    );
    if args.source_workspace.is_some() && !uses_workspace_flag {
        return Err(rustrag::Error::Message(
            "--source-workspace is only valid with --format postgres, qdrant, neo4j or mongodb"
                .into(),
        ));
    }
    if args.collection_suffix.is_some() && !matches!(args.format, MigrateFormat::Qdrant) {
        return Err(rustrag::Error::Message(
            "--collection-suffix is only valid with --format qdrant".into(),
        ));
    }
    if args.neo4j_database != "neo4j" && !matches!(args.format, MigrateFormat::Neo4j) {
        return Err(rustrag::Error::Message(
            "--neo4j-database is only valid with --format neo4j".into(),
        ));
    }
    let lemmatizer = rustrag::Lemmatizer::configured();
    let analyzer = rustrag::Analyzer::new(lemmatizer).with_phrases(args.phrases);
    let edition = match &args.edition {
        Some(value) => Some(Date::parse(value)?),
        None => None,
    };
    let options = rustrag::MigrateOptions {
        work: args.work,
        code: args.code,
        edition,
        dry_run: args.dry_run,
        force: args.force,
    };
    let report = match args.format {
        MigrateFormat::Files => {
            rustrag::migrate_source(&args.source, &args.workspace, &analyzer, &options)?
        }
        MigrateFormat::Postgres => rustrag::migrate_postgres(
            &args.source,
            args.source_workspace.as_deref(),
            &args.workspace,
            &analyzer,
            &options,
        )?,
        MigrateFormat::Qdrant => {
            let mut source = rustrag::QdrantSource::new(args.source.clone());
            source.api_key = std::env::var("RUSTRAG_QDRANT_API_KEY").ok();
            source.workspace = args.source_workspace.clone();
            source.collection_suffix = args.collection_suffix.clone();
            rustrag::migrate_qdrant(&source, &args.workspace, &analyzer, &options)?
        }
        MigrateFormat::Neo4j => {
            let mut source = rustrag::Neo4jSource::new(args.source.clone());
            source.user = std::env::var("RUSTRAG_NEO4J_USER").ok();
            source.password = std::env::var("RUSTRAG_NEO4J_PASSWORD").ok();
            source.database = args.neo4j_database.clone();
            source.label = args
                .source_workspace
                .clone()
                .unwrap_or_else(|| "base".to_string());
            rustrag::migrate_neo4j(&source, &args.workspace, &options)?
        }
        MigrateFormat::Graphrag | MigrateFormat::Parquet => {
            rustrag::migrate_graphrag(&args.source, &args.workspace, &analyzer, &options)?
        }
        MigrateFormat::Mongodb => {
            let source = rustrag::MongoSource {
                url: args.source.clone(),
                workspace: args.source_workspace.clone(),
            };
            rustrag::migrate_mongodb(&source, &args.workspace, &analyzer, &options)?
        }
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
