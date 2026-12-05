//! Chunking and analysis for workspace ingestion.

use crate::bm25::Analyzer;
use crate::chunk::{chunk_fixed, FixedOptions};
use crate::edition::DocumentMeta;
use crate::error::Result;
use crate::ids::{chunk_id, content_id, document_id};
use crate::json::tokenizer_for;
use crate::recursive::{cascade_by_name, chunk_recursive, RecursiveOptions};
use crate::store::records::{DocumentRecord, StoredChunk, Window};
use crate::store::workspace::Workspace;
use crate::text::Doc;

/// Chunking and analysis settings for `index_document`.
#[derive(Clone, Debug)]
pub struct IndexOptions {
    /// `r` (recursive) or `f` (fixed windows).
    pub strategy: String,
    /// Target chunk size in tokens.
    pub size: i64,
    /// Overlap in tokens.
    pub overlap: i64,
    /// Tokenizer profile.
    pub profile: String,
    /// Separator cascade for the recursive strategy.
    pub cascade: String,
    /// Default legal code alias.
    pub code: Option<String>,
}

impl IndexOptions {
    /// The options the server indexes with: the defaults, changed by
    /// `RUSTRAG_INDEX_STRATEGY`, `_SIZE`, `_OVERLAP`, `_PROFILE` and `_CASCADE`
    /// (set from the admin page). Read once; a value that does not make sense
    /// (an unknown word, an overlap not smaller than the size) keeps the default.
    pub fn configured() -> Self {
        static CONFIGURED: std::sync::OnceLock<IndexOptions> = std::sync::OnceLock::new();
        CONFIGURED.get_or_init(Self::from_env).clone()
    }

    fn from_env() -> Self {
        let mut options = Self::default();
        let var = |name: &str| {
            std::env::var(name)
                .ok()
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
        };
        if let Some(strategy) =
            var("RUSTRAG_INDEX_STRATEGY").filter(|value| value == "r" || value == "f")
        {
            options.strategy = strategy;
        }
        if let Some(profile) = var("RUSTRAG_INDEX_PROFILE")
            .filter(|value| ["spec", "en", "ru", "chars", "tiktoken"].contains(&value.as_str()))
        {
            options.profile = profile;
        }
        if let Some(cascade) = var("RUSTRAG_INDEX_CASCADE")
            .filter(|value| ["ru", "rustrag", "langchain", "none"].contains(&value.as_str()))
        {
            options.cascade = cascade;
        }
        let size = var("RUSTRAG_INDEX_SIZE")
            .and_then(|value| value.parse::<i64>().ok())
            .filter(|value| *value > 0)
            .unwrap_or(options.size);
        let overlap = var("RUSTRAG_INDEX_OVERLAP")
            .and_then(|value| value.parse::<i64>().ok())
            .filter(|value| *value >= 0)
            .unwrap_or(options.overlap);
        if overlap < size {
            options.size = size;
            options.overlap = overlap;
        }
        options
    }
}

impl Default for IndexOptions {
    fn default() -> Self {
        Self {
            strategy: "r".into(),
            size: 1200,
            overlap: 100,
            profile: "ru".into(),
            cascade: "ru".into(),
            code: None,
        }
    }
}

/// Chunk a document and analyze its chunks without touching a workspace.
///
/// Returns the document record and its deduplicated-by-caller chunks. The
/// extraction pipeline uses this to add entities, relations and vectors before
/// the records are inserted in one batch.
///
/// # Errors
///
/// Invalid chunking options, tokenizer profile or BM25 analysis failures.
pub fn chunk_document(
    text: &str,
    source: &str,
    mut meta: DocumentMeta,
    analyzer: &Analyzer,
    options: &IndexOptions,
) -> Result<(DocumentRecord, Vec<StoredChunk>)> {
    if meta.code.is_none() {
        meta.code = options.code.clone();
    }
    let tokenizer = tokenizer_for(Some(&options.profile))?;
    let doc = Doc::new(text);
    let chunks = if options.strategy.eq_ignore_ascii_case("f") {
        chunk_fixed(
            tokenizer.as_ref(),
            &doc,
            &FixedOptions {
                chunk_token_size: options.size,
                chunk_overlap_token_size: options.overlap,
                // Spans are needed for the heading breadcrumb; they are stored
                // on the chunk, not emitted to the JSON wire format.
                emit_source_span: true,
                ..Default::default()
            },
        )?
    } else {
        chunk_recursive(
            tokenizer.as_ref(),
            &doc,
            &RecursiveOptions {
                chunk_token_size: options.size,
                chunk_overlap_token_size: options.overlap,
                separators: cascade_by_name(&options.cascade),
                respect_words: true,
            },
        )?
    };

    let window = Window::from_meta(&meta);
    let document_id = document_id(text);
    let mut stored = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        if chunk.content.trim().is_empty() {
            continue;
        }
        let analysis = analyzer.analyze(&chunk.content, meta.code.as_deref());
        let content_headings = chunk
            .source_span
            .and_then(|(start, _)| crate::headings::heading_path(text, start));
        stored.push(StoredChunk {
            id: chunk_id(&chunk.content),
            document_id: document_id.clone(),
            content: chunk.content,
            file_path: source.to_string(),
            window,
            shared: false,
            document_ids: vec![document_id.clone()],
            terms: analysis.body,
            keywords: analysis.keywords,
            content_headings,
        });
    }
    let document = DocumentRecord {
        id: document_id,
        source: source.to_string(),
        content_hash: content_id(text, ""),
        work: meta.work.clone(),
        code: meta.code.clone(),
        window,
        declared_to: meta.valid_to,
    };
    Ok((document, stored))
}

/// Chunk a document, analyze its chunks and add it to the workspace.
///
/// Returns the number of chunks added (deduplicated chunks are merged into the
/// existing record and not counted).
///
/// # Errors
///
/// Invalid chunking options, tokenizer profile or I/O inside BM25 indexing.
pub fn index_document(
    workspace: &mut Workspace,
    text: &str,
    source: &str,
    meta: DocumentMeta,
    analyzer: &Analyzer,
    options: &IndexOptions,
) -> Result<usize> {
    let (document, stored) = chunk_document(text, source, meta, analyzer, options)?;
    let added = stored.len();
    workspace.add_document(document, stored, Vec::new(), Vec::new(), Vec::new())?;
    Ok(added)
}
