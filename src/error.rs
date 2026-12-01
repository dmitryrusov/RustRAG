//! Error type shared by the library and the CLI.
//!
//! The variants mirror the exceptions the Python reference implementation
//! raises, so a caller migrating from Python can keep its error handling:
//! validation errors carry the same field names and the same wording.

use std::fmt;

/// Result alias used across the crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Every failure mode the text pipeline can report.
#[derive(Debug)]
pub enum Error {
    /// `chunk_token_size` was below 1 (Python: `ValueError`).
    InvalidChunkSize(i64),
    /// `chunk_overlap_token_size` was negative (Python: `ValueError`).
    NegativeOverlap(i64),
    /// Overlap was not strictly smaller than the window size.
    OverlapNotLessThanSize {
        /// Requested overlap in tokens.
        overlap: i64,
        /// Requested window size in tokens.
        size: i64,
    },
    /// A token budget was zero or negative.
    NonPositiveBudget(i64),
    /// `overlap_tokens` was negative.
    NegativeOverlapTokens(i64),
    /// Not even one code point fits the budget (Python: `TokenBudgetError`).
    TokenBudget {
        /// Budget that was violated.
        max_tokens: usize,
        /// Tokens the first code point alone costs.
        code_point_tokens: usize,
        /// Bounded preview of the offending text.
        preview: String,
    },
    /// A `split_by_character` segment exceeded the limit and the caller asked
    /// for hard failure instead of re-splitting (Python:
    /// `ChunkTokenLimitExceededError`).
    ChunkTokenLimitExceeded {
        /// Tokens in the offending segment.
        chunk_tokens: usize,
        /// Configured limit.
        chunk_token_limit: i64,
        /// Bounded preview of the segment.
        chunk_preview: String,
    },
    /// I/O failure.
    Io(std::io::Error),
    /// JSON (de)serialization failure.
    Json(serde_json::Error),
    /// Any other message.
    Message(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidChunkSize(v) => {
                write!(f, "chunk_token_size must be >= 1, got {v}")
            }
            Error::NegativeOverlap(v) => {
                write!(f, "chunk_overlap_token_size must be non-negative, got {v}")
            }
            Error::OverlapNotLessThanSize { overlap, size } => write!(
                f,
                "chunk_overlap_token_size ({overlap}) must be < chunk_token_size ({size})"
            ),
            Error::NonPositiveBudget(v) => {
                write!(f, "max_tokens must be positive, got {v}")
            }
            Error::NegativeOverlapTokens(v) => {
                write!(f, "overlap_tokens must be non-negative, got {v}")
            }
            Error::TokenBudget {
                max_tokens,
                code_point_tokens,
                preview,
            } => write!(
                f,
                "Cannot fit content within max_tokens={max_tokens}: the first complete \
                 Unicode code point alone encodes to {code_point_tokens} token(s). \
                 Preview: {preview:?}"
            ),
            Error::ChunkTokenLimitExceeded {
                chunk_tokens,
                chunk_token_limit,
                chunk_preview,
            } => {
                let preview = chunk_preview.trim();
                let truncated: String = preview.chars().take(80).collect();
                write!(
                    f,
                    "Chunk token length {chunk_tokens} exceeds chunk_token_size \
                     {chunk_token_limit}."
                )?;
                if !truncated.is_empty() {
                    write!(f, " Preview: '{truncated}'")?;
                }
                Ok(())
            }
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::Json(e) => write!(f, "json error: {e}"),
            Error::Message(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            Error::Json(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

impl From<sqlx::Error> for Error {
    fn from(e: sqlx::Error) -> Self {
        Error::Message(format!("PostgreSQL: {e}"))
    }
}
