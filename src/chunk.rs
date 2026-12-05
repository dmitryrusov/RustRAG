//! Fixed-token window chunking — the `F` strategy.
//!
//! Port of the reference token-size chunker. Windows are cut at character
//! boundaries, so a window never splits a scalar value, and the overlap is
//! derived from the tokenizer's own verified spans.
//!
//! # Token accounting
//!
//! `tokens` counts the **stored** content. Because a chunk is stripped, a
//! stripped chunk may cost a token more than the window it came from: a BPE
//! vocabulary attaches a leading space to the following word, and removing that
//! space can lengthen the encoding. The reported figure therefore describes what
//! is stored, not the window, and may exceed `chunk_token_size` by one or two.

use crate::error::{Error, Result};
use crate::text::Doc;
use crate::tokenizer::{Span, Tokenizer};

/// One emitted chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    /// Tokens in `content`, counted by the same tokenizer.
    pub tokens: usize,
    /// Stored text, already stripped.
    pub content: String,
    /// Position in the emitted sequence, starting at 0.
    pub chunk_order_index: usize,
    /// Character range in the source document, when requested.
    pub source_span: Option<(usize, usize)>,
}

/// Knobs for the fixed-token strategy.
#[derive(Clone, Debug)]
pub struct FixedOptions {
    /// Target window size in tokens.
    pub chunk_token_size: i64,
    /// Overlap between adjacent windows in tokens.
    pub chunk_overlap_token_size: i64,
    /// Optional delimiter segmented first (Python `split_by_character`).
    pub split_by_character: Option<Vec<char>>,
    /// When a segment exceeds the cap, fail instead of re-splitting it.
    pub split_by_character_only: bool,
    /// Emit `source_span` for every chunk.
    pub emit_source_span: bool,
    /// Never start or end a window inside a word. A word longer than the
    /// window becomes one oversized chunk. Off only to reproduce the reference.
    pub respect_words: bool,
}

impl Default for FixedOptions {
    fn default() -> Self {
        Self {
            chunk_token_size: 1200,
            chunk_overlap_token_size: 100,
            split_by_character: None,
            split_by_character_only: false,
            emit_source_span: false,
            respect_words: true,
        }
    }
}

/// Chunk `doc` into fixed token windows.
///
/// # Errors
///
/// * [`Error::NegativeOverlap`] when the overlap is negative;
/// * [`Error::OverlapNotLessThanSize`] when windowing is actually reached with
///   `overlap >= size`;
/// * [`Error::ChunkTokenLimitExceeded`] when `split_by_character_only` is set
///   and one segment does not fit;
/// * [`Error::TokenBudget`] as [`Error::ChunkTokenLimitExceeded`] when not even
///   one code point fits the window.
pub fn chunk_fixed(tok: &dyn Tokenizer, doc: &Doc, opts: &FixedOptions) -> Result<Vec<Chunk>> {
    if opts.chunk_overlap_token_size < 0 {
        return Err(Error::NegativeOverlap(opts.chunk_overlap_token_size));
    }

    // (tokens, start, end) — ranges are absolute character offsets into `doc`.
    let mut pieces: Vec<(usize, usize, usize)> = Vec::new();

    match opts.split_by_character.as_deref() {
        Some(sep) if !sep.is_empty() => {
            for (seg_start, seg_end) in doc.split_ranges(sep) {
                let segment = doc.slice(seg_start, seg_end);
                let segment_tokens = tok.count(segment);
                if segment_tokens as i64 <= opts.chunk_token_size {
                    pieces.push((segment_tokens, seg_start, seg_end));
                    continue;
                }
                if opts.split_by_character_only {
                    let preview: String = segment.iter().take(120).collect();
                    return Err(Error::ChunkTokenLimitExceeded {
                        chunk_tokens: segment_tokens,
                        chunk_token_limit: opts.chunk_token_size,
                        chunk_preview: preview,
                    });
                }
                for span in token_windows(
                    tok,
                    doc,
                    seg_start,
                    seg_end,
                    opts.chunk_token_size,
                    opts.chunk_overlap_token_size,
                    opts.respect_words,
                )? {
                    pieces.push((span.tokens, span.start, span.end));
                }
            }
        }
        _ => {
            for span in token_windows(
                tok,
                doc,
                0,
                doc.len(),
                opts.chunk_token_size,
                opts.chunk_overlap_token_size,
                opts.respect_words,
            )? {
                pieces.push((span.tokens, span.start, span.end));
            }
        }
    }

    let mut out = Vec::with_capacity(pieces.len());
    for (count, start, end) in pieces {
        let mut tokens = count;
        let piece = doc.slice(start, end);
        let (t_start, t_end) = crate::text::trim_chars(piece);
        let stripped_len = t_end - t_start;
        if stripped_len != piece.len() {
            tokens = tok.count(&piece[t_start..t_end]);
        }
        let content: String = piece[t_start..t_end].iter().collect();
        let source_span = if opts.emit_source_span {
            source_span_of(doc, start, start + piece.len())
        } else {
            None
        };
        out.push(Chunk {
            tokens,
            content,
            chunk_order_index: out.len(),
            source_span,
        });
    }
    Ok(out)
}

/// Windows covering `[start, end)` of `doc`, with their absolute start.
///
/// Mirrors `_token_windows`: validates the stride, then delegates to the
/// tokenizer's verified split and translates a budget failure into the chunker's
/// own error.
fn token_windows(
    tok: &dyn Tokenizer,
    doc: &Doc,
    start: usize,
    end: usize,
    chunk_token_size: i64,
    chunk_overlap_token_size: i64,
    respect_words: bool,
) -> Result<Vec<Span>> {
    if chunk_overlap_token_size >= chunk_token_size {
        return Err(Error::OverlapNotLessThanSize {
            overlap: chunk_overlap_token_size,
            size: chunk_token_size,
        });
    }
    let size = chunk_token_size.max(0) as usize;
    let overlap = chunk_overlap_token_size.max(0) as usize;
    let text = doc.slice(start, end);
    if text.is_empty() {
        return Ok(Vec::new());
    }
    let spans = tok
        .split_by_token_limit(text, size, overlap)
        .map_err(|e| match e {
            Error::TokenBudget {
                code_point_tokens,
                preview,
                ..
            } => Error::ChunkTokenLimitExceeded {
                chunk_tokens: code_point_tokens,
                chunk_token_limit: chunk_token_size,
                chunk_preview: preview,
            },
            other => other,
        })?;
    let spans: Vec<Span> = spans
        .into_iter()
        .map(|s| Span {
            start: s.start + start,
            end: s.end + start,
            tokens: s.tokens,
        })
        .collect();
    if respect_words {
        Ok(snap_to_words(tok, doc, start, end, size, spans))
    } else {
        Ok(spans)
    }
}

/// Move the edges of token windows to word boundaries.
///
/// A window end moves back to the nearest boundary (forward when the window
/// lies inside one word, which then makes an oversized chunk); a window start
/// moves forward, but never past the end of the previous window, so nothing is
/// left uncovered. A window that the previous one now covers is dropped. The
/// token count is recomputed, and an end is pulled back further while the
/// window no longer fits `max_tokens`.
fn snap_to_words(
    tok: &dyn Tokenizer,
    doc: &Doc,
    lo: usize,
    hi: usize,
    max_tokens: usize,
    spans: Vec<Span>,
) -> Vec<Span> {
    let chars = doc.all();
    let count = spans.len();
    let mut out: Vec<Span> = Vec::with_capacity(count);
    for (index, span) in spans.into_iter().enumerate() {
        let previous_end = out.last().map(|s: &Span| s.end);
        let start = match previous_end {
            None => lo,
            Some(previous) => {
                crate::words::boundary_at_or_after(chars, span.start, lo, hi).min(previous)
            }
        };
        let mut end = if index + 1 == count {
            hi
        } else {
            crate::words::boundary_at_or_before(chars, span.end, start, lo, hi)
                .unwrap_or_else(|| crate::words::boundary_at_or_after(chars, span.end, lo, hi))
        };
        let floor = previous_end.unwrap_or(lo);
        let mut tokens = tok.count(&chars[start..end]);
        while index + 1 != count && tokens > max_tokens && end > floor + 1 {
            match crate::words::boundary_at_or_before(chars, end - 1, start.max(floor), lo, hi) {
                Some(shorter) if shorter > floor => {
                    end = shorter;
                    tokens = tok.count(&chars[start..end]);
                }
                _ => break,
            }
        }
        if previous_end.is_some_and(|previous| end <= previous) {
            continue;
        }
        out.push(Span { start, end, tokens });
    }
    out
}

/// Trimmed source span, or `None` when nothing remains.
fn source_span_of(doc: &Doc, start: usize, end: usize) -> Option<(usize, usize)> {
    let (s, e) = doc.trim_span(start, end);
    (s < e).then_some((s, e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::RateBpe;

    #[test]
    fn windows_cover_document() {
        let doc = Doc::new("один два три четыре пять шесть семь восемь девять десять");
        let opts = FixedOptions {
            chunk_token_size: 5,
            chunk_overlap_token_size: 1,
            emit_source_span: true,
            ..Default::default()
        };
        let chunks = chunk_fixed(&RateBpe::SPEC, &doc, &opts).unwrap();
        assert!(!chunks.is_empty());
        assert_eq!(chunks.first().unwrap().source_span.unwrap().0, 0);
        assert_eq!(chunks.last().unwrap().source_span.unwrap().1, doc.len());
        for c in &chunks {
            assert!(!c.content.is_empty());
            assert!(!c.content.starts_with(' '));
            assert!(!c.content.ends_with(' '));
        }
    }

    #[test]
    fn negative_overlap_is_rejected_first() {
        let doc = Doc::new("abc");
        let opts = FixedOptions {
            chunk_overlap_token_size: -1,
            ..Default::default()
        };
        assert!(matches!(
            chunk_fixed(&RateBpe::SPEC, &doc, &opts),
            Err(Error::NegativeOverlap(-1))
        ));
    }

    #[test]
    fn split_by_character_only_rejects_oversized_segment() {
        let doc = Doc::new("abcdefghij,,b");
        let opts = FixedOptions {
            chunk_token_size: 2,
            chunk_overlap_token_size: 0,
            split_by_character: Some(vec![',', ',']),
            split_by_character_only: true,
            emit_source_span: false,
            respect_words: true,
        };
        assert!(matches!(
            chunk_fixed(&RateBpe::SPEC, &doc, &opts),
            Err(Error::ChunkTokenLimitExceeded { .. })
        ));
    }
}
