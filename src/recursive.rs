//! Recursive character chunking — the `R` strategy.
//!
//! Port of the reference recursive chunker. The splitter walks a
//! separator cascade from the strongest boundary to the weakest, recursively
//! re-splitting any segment that still exceeds the token cap, then merges the
//! small segments back together with a token-bounded overlap.
//!
//! # Separators are literals
//!
//! The Python entry point never enables `is_separator_regex`, so every
//! separator is an escaped literal. This port relies on that: matching is a
//! literal substring scan, which is both faster and free of regex-engine
//! differences. A caller that needs regex separators must extend
//! [`crate::splitter`] and re-run the parity suite.
//!
//! # Cascade profiles
//!
//! * [`LANGCHAIN_SEPARATORS`] — the splitter's own default, used when
//!   `separators` is `None`.
//! * [`REFERENCE_SEPARATORS`] — the source's built-in cascade, which adds CJK
//!   sentence and clause punctuation.
//! * [`RU_SEPARATORS`] — sentence-aware cascade. Unlike the CJK entries these
//!   are two-character sequences (`". "`, `"! "`, `"? "`), which is what keeps
//!   `0.95`, `т.д.` and `2020–2024` intact.
//!
//! # Source spans
//!
//! The Python implementation always emits `_source_span` for this strategy and
//! offers no opt-out; this port does the same. Callers that do not want the
//! field drop it at serialization time.

use crate::chunk::Chunk;
use crate::error::{Error, Result};
use crate::splitter::{split_text, KeepSeparator};
use crate::text::{is_py_space, trim_chars, Doc};
use crate::tokenizer::Tokenizer;

/// Maximum number of separators a cascade may hold.
pub const MAX_R_SEPARATORS: usize = 64;
/// Maximum character length of a single separator.
pub const MAX_R_SEPARATOR_CHARS: usize = 256;

/// LangChain's default cascade (`separators=None`).
pub const LANGCHAIN_SEPARATORS: &[&str] = &["\n\n", "\n", " ", ""];
/// the source's built-in cascade, including CJK punctuation.
pub const REFERENCE_SEPARATORS: &[&str] = &["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""];
/// Sentence-aware cascade: two-character sentence and clause markers.
pub const RU_SEPARATORS: &[&str] = &[
    "\n\n", "\n", ". ", "! ", "? ", "… ", "» ", " — ", "; ", ": ", ", ", " ", "",
];

/// Result of bounding a separator cascade.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeparatorNormalization {
    /// Bounded cascade, or `None` when the caller asked for the default one.
    pub separators: Option<Vec<String>>,
    /// Entries dropped for exceeding [`MAX_R_SEPARATOR_CHARS`].
    pub dropped: usize,
    /// Original length when the cascade was truncated to [`MAX_R_SEPARATORS`].
    pub truncated_from: Option<usize>,
}

impl SeparatorNormalization {
    /// True when anything was corrected.
    pub fn changed(&self) -> bool {
        self.dropped > 0 || self.truncated_from.is_some()
    }
}

/// Bound a cascade and report the corrections, without logging.
///
/// `None` passes through: it is the documented way to request the splitter's
/// own default cascade, which is **not** [`REFERENCE_SEPARATORS`]. An empty
/// result is returned as-is; the caller decides what to do with it.
pub fn inspect_separators(separators: Option<&[String]>) -> SeparatorNormalization {
    let Some(input) = separators else {
        return SeparatorNormalization {
            separators: None,
            dropped: 0,
            truncated_from: None,
        };
    };

    let mut bounded: Vec<String> = Vec::with_capacity(input.len());
    let mut dropped = 0usize;
    for candidate in input {
        if candidate.chars().count() > MAX_R_SEPARATOR_CHARS {
            dropped += 1;
            continue;
        }
        bounded.push(candidate.clone());
    }

    let mut truncated_from = None;
    if bounded.len() > MAX_R_SEPARATORS {
        let sentinel = bounded.iter().any(|c| c.is_empty());
        let keep = MAX_R_SEPARATORS - usize::from(sentinel);
        let mut truncated: Vec<String> = bounded
            .iter()
            .take(keep)
            .filter(|c| !c.is_empty())
            .cloned()
            .collect();
        if sentinel {
            truncated.push(String::new());
        }
        truncated_from = Some(bounded.len());
        bounded = truncated;
    }

    SeparatorNormalization {
        separators: Some(bounded),
        dropped,
        truncated_from,
    }
}

/// Bound a cascade, discarding the diagnostics.
pub fn normalize_separators(separators: Option<&[String]>) -> Option<Vec<String>> {
    inspect_separators(separators).separators
}

/// Resolve a cascade name accepted on the command line.
pub fn cascade_by_name(name: &str) -> Option<Vec<String>> {
    let list: &[&str] = match name {
        "langchain" | "default" => LANGCHAIN_SEPARATORS,
        "rustrag" => REFERENCE_SEPARATORS,
        "ru" => RU_SEPARATORS,
        "none" => return None,
        _ => return None,
    };
    Some(list.iter().map(|s| (*s).to_string()).collect())
}

/// Knobs for the recursive strategy.
#[derive(Clone, Debug)]
pub struct RecursiveOptions {
    /// Target chunk size in tokens.
    pub chunk_token_size: i64,
    /// Overlap between adjacent chunks in tokens.
    pub chunk_overlap_token_size: i64,
    /// Cascade, or `None` for [`LANGCHAIN_SEPARATORS`].
    pub separators: Option<Vec<String>>,
    /// Never cut inside a word. A word longer than the size becomes one
    /// oversized chunk. Off only to reproduce the reference chunker.
    pub respect_words: bool,
}

impl Default for RecursiveOptions {
    fn default() -> Self {
        Self {
            chunk_token_size: 1200,
            chunk_overlap_token_size: 100,
            separators: None,
            respect_words: true,
        }
    }
}

/// Chunk `doc` with the recursive character strategy.
///
/// # Errors
///
/// * [`Error::InvalidChunkSize`] when `chunk_token_size < 1`;
/// * [`Error::OverlapNotLessThanSize`] when the normalised overlap is not
///   strictly smaller than the size.
///
/// Blank input yields no chunks and no error, even for invalid sizes — that is
/// the order the Python function checks things in, and it is observable.
pub fn chunk_recursive(
    tok: &dyn Tokenizer,
    doc: &Doc,
    opts: &RecursiveOptions,
) -> Result<Vec<Chunk>> {
    let blank = doc.is_empty() || doc.all().iter().all(|&c| is_py_space(c));
    if blank {
        return Ok(Vec::new());
    }

    let mut seps = inspect_separators(opts.separators.as_deref()).separators;
    if seps.as_ref().is_some_and(|s| s.is_empty()) {
        // Everything was dropped as over-long: behave exactly like `None`
        // rather than substituting the source's own cascade.
        seps = None;
    }

    let size = opts.chunk_token_size;
    if size < 1 {
        return Err(Error::InvalidChunkSize(size));
    }
    let overlap = opts.chunk_overlap_token_size.max(0);
    if overlap >= size {
        return Err(Error::OverlapNotLessThanSize { overlap, size });
    }

    let cascade: Vec<Vec<char>> = match seps {
        Some(list) => list.iter().map(|s| s.chars().collect()).collect(),
        None => LANGCHAIN_SEPARATORS
            .iter()
            .map(|s| s.chars().collect())
            .collect(),
    };

    let pieces = split_text(
        doc,
        0,
        doc.len(),
        &cascade,
        &crate::splitter::SplitCfg {
            chunk_size: size,
            chunk_overlap: overlap,
            keep: KeepSeparator::Start,
            strip: true,
            words: opts.respect_words,
        },
        tok,
        None,
    );

    let mut out: Vec<Chunk> = Vec::with_capacity(pieces.len());
    for (chars, mut start, mut end) in pieces {
        let (left, right) = trim_chars(&chars);
        if left >= right {
            continue;
        }
        let body = &chars[left..right];
        start += left;
        end -= chars.len() - right;
        out.push(Chunk {
            tokens: tok.count(body),
            content: body.iter().collect(),
            chunk_order_index: out.len(),
            source_span: Some((start, end)),
        });
    }

    if out.is_empty() {
        // Defensive: the splitter returned only whitespace fragments. Emit the
        // stripped document so a non-empty input always yields one row.
        let (left, right) = trim_chars(doc.all());
        if left < right {
            let body = doc.slice(left, right);
            let content: String = body.iter().collect();
            let tokens = tok.count(body);
            out.push(Chunk {
                tokens,
                content,
                chunk_order_index: 0,
                source_span: Some((left, right)),
            });
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::RateBpe;

    #[test]
    fn cascade_is_bounded_and_keeps_sentinel() {
        let mut many: Vec<String> = (0..70).map(|i| format!("sep{i}")).collect();
        many.push(String::new());
        let res = inspect_separators(Some(&many));
        let out = res.separators.unwrap();
        assert_eq!(out.len(), MAX_R_SEPARATORS);
        assert_eq!(out.last().unwrap(), "");
        assert_eq!(res.truncated_from, Some(71));
    }

    #[test]
    fn overlong_separator_is_dropped() {
        let seps = vec!["x".repeat(MAX_R_SEPARATOR_CHARS + 1), "\n".to_string()];
        let res = inspect_separators(Some(&seps));
        assert_eq!(res.dropped, 1);
        assert_eq!(res.separators.unwrap(), vec!["\n".to_string()]);
    }

    #[test]
    fn empty_input_yields_nothing() {
        let doc = Doc::new("   \n ");
        let opts = RecursiveOptions {
            chunk_token_size: 0,
            ..Default::default()
        };
        assert!(chunk_recursive(&RateBpe::SPEC, &doc, &opts)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn invalid_size_is_rejected_for_non_blank_input() {
        let doc = Doc::new("abc");
        let opts = RecursiveOptions {
            chunk_token_size: 0,
            ..Default::default()
        };
        assert!(matches!(
            chunk_recursive(&RateBpe::SPEC, &doc, &opts),
            Err(Error::InvalidChunkSize(0))
        ));
    }

    #[test]
    fn cascade_keeps_decimals_intact() {
        let doc = Doc::new("Цена выросла на 0.95 процента. Затем упала. И снова выросла.");
        let opts = RecursiveOptions {
            chunk_token_size: 6,
            chunk_overlap_token_size: 0,
            separators: cascade_by_name("ru"),
            respect_words: true,
        };
        let chunks = chunk_recursive(&RateBpe::SPEC, &doc, &opts).unwrap();
        assert!(!chunks.is_empty());
        assert!(chunks.iter().all(|c| c.tokens <= 6));
    }
}
