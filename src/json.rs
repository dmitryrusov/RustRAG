//! Wire types shared by the CLI and the parity harness.
//!
//! A *job* is one chunking request; a *result* is either a list of chunks or an
//! error. The JSON shapes here are the A/B contract with
//! `harness/pyref.py`: the Python golden generator emits the same objects, so a
//! byte-for-byte diff is meaningful.

use serde::{Deserialize, Serialize};

use crate::chunk::{chunk_fixed, Chunk, FixedOptions};
use crate::error::{Error, Result};
use crate::recursive::{chunk_recursive, RecursiveOptions};
use crate::text::Doc;
use crate::tokenizer::{CharCount, RateBpe, Tokenizer};

/// One chunking request.
#[derive(Clone, Debug, Deserialize)]
pub struct Job {
    /// `"f"` for fixed windows, `"r"` for recursive character.
    pub strategy: String,
    /// Source text.
    pub text: String,
    /// Target chunk size in tokens.
    pub size: i64,
    /// Overlap in tokens.
    pub overlap: i64,
    /// Tokenizer profile: `spec`, `en`, `ru`, `chars`.
    #[serde(default)]
    pub profile: Option<String>,
    /// Explicit separator cascade (recursive strategy only).
    #[serde(default)]
    pub separators: Option<Vec<String>>,
    /// Emit `_source_span`.
    #[serde(default)]
    pub emit_source_span: bool,
    /// Delimiter segmented first (fixed strategy only).
    #[serde(default)]
    pub split_by_character: Option<String>,
    /// Fail instead of re-splitting an oversized segment.
    #[serde(default)]
    pub split_by_character_only: bool,
    /// Vocabulary file for `profile = "tiktoken"`.
    #[serde(default)]
    pub vocab: Option<String>,
    /// Allow a cut inside a word, as the reference chunkers do. Off by default:
    /// only the golden-file comparison with the reference needs it.
    #[serde(default)]
    pub allow_word_cuts: bool,
}

/// `_source_span` as emitted by the Python chunkers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanJson {
    /// Inclusive character offset.
    pub start: usize,
    /// Exclusive character offset.
    pub end: usize,
}

/// One chunk as emitted by the Python chunkers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkJson {
    /// Tokens in `content`.
    pub tokens: usize,
    /// Chunk text.
    pub content: String,
    /// Position in the sequence.
    pub chunk_order_index: usize,
    /// Source range, when requested.
    #[serde(rename = "_source_span", skip_serializing_if = "Option::is_none")]
    pub source_span: Option<SpanJson>,
}

impl From<&Chunk> for ChunkJson {
    fn from(c: &Chunk) -> Self {
        Self {
            tokens: c.tokens,
            content: c.content.clone(),
            chunk_order_index: c.chunk_order_index,
            source_span: c.source_span.map(|(start, end)| SpanJson { start, end }),
        }
    }
}

/// One job's response line.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum JobResponse {
    /// Successful chunking.
    Ok {
        /// Emitted chunks, in order.
        chunks: Vec<ChunkJson>,
    },
    /// Failure, with the Python-compatible message.
    Err {
        /// Error text.
        error: String,
    },
}

/// Resolve a tokenizer by profile name.
pub fn tokenizer_for(profile: Option<&str>) -> Result<Box<dyn Tokenizer>> {
    tokenizer_for_with_vocab(profile, None)
}

/// Resolve a tokenizer, loading a BPE vocabulary when the profile needs one.
pub fn tokenizer_for_with_vocab(
    profile: Option<&str>,
    vocab: Option<&std::path::Path>,
) -> Result<Box<dyn Tokenizer>> {
    match profile.unwrap_or("spec") {
        "chars" => Ok(Box::new(CharCount)),
        "tiktoken" => {
            let path = vocab.ok_or_else(|| {
                Error::Message(
                    "profile `tiktoken` requires a vocabulary (--vocab data/cl100k_base.tiktoken)"
                        .into(),
                )
            })?;
            Ok(Box::new(crate::tiktoken::Cl100k::from_file(path)?))
        }
        name => RateBpe::from_name(name)
            .map(|r| Box::new(r) as Box<dyn Tokenizer>)
            .ok_or_else(|| Error::Message(format!("unknown tokenizer profile: {name}"))),
    }
}

/// Execute one job.
pub fn run_job(job: &Job) -> Result<Vec<ChunkJson>> {
    let vocab = job.vocab.as_deref().map(std::path::Path::new);
    let tok = tokenizer_for_with_vocab(job.profile.as_deref(), vocab)?;
    let doc = Doc::new(&job.text);
    let strategy = job.strategy.to_ascii_lowercase();
    let chunks = match strategy.as_str() {
        "f" | "fixed" => chunk_fixed(
            tok.as_ref(),
            &doc,
            &FixedOptions {
                chunk_token_size: job.size,
                chunk_overlap_token_size: job.overlap,
                split_by_character: job.split_by_character.as_ref().map(|s| s.chars().collect()),
                split_by_character_only: job.split_by_character_only,
                emit_source_span: job.emit_source_span,
                respect_words: !job.allow_word_cuts,
            },
        )?,
        "r" | "recursive" => chunk_recursive(
            tok.as_ref(),
            &doc,
            &RecursiveOptions {
                chunk_token_size: job.size,
                chunk_overlap_token_size: job.overlap,
                separators: job.separators.clone(),
                respect_words: !job.allow_word_cuts,
            },
        )?,
        other => {
            return Err(Error::Message(format!(
                "unknown strategy: {other} (expected f or r)"
            )))
        }
    };
    Ok(chunks.iter().map(ChunkJson::from).collect())
}

/// Execute a job and wrap the outcome in the response envelope.
pub fn run_job_envelope(job: &Job) -> JobResponse {
    match run_job(job) {
        Ok(chunks) => JobResponse::Ok { chunks },
        Err(e) => JobResponse::Err {
            error: e.to_string(),
        },
    }
}
