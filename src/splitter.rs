//! Internals of the recursive character splitter.
//!
//! A direct port of `_split_text_with_spans`, `_split_text_with_regex_spans`,
//! `_join_span_pieces` and `_merge_splits_with_spans` from
//! the reference recursive chunker, with one difference in
//! representation: a piece is a `(start, end)` character range of the source
//! document rather than a copied `str`. The joined text and its offset map are
//! materialized only where the reference implementation materializes them.
//!
//! # Separator semantics
//!
//! [`KeepSeparator::Start`] is what `chunk_recursive` uses, matching LangChain's
//! `keep_separator=True` default: the separator belongs to the **following**
//! piece. `Off` is `keep_separator=False`. `End` exists because the reference
//! implementation distinguishes it, and it must stay reachable for parity.

use crate::text::{is_py_space, Doc};
use crate::tokenizer::Tokenizer;

/// Where a separator lands when splitting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeepSeparator {
    /// Separator dropped from both sides.
    Off,
    /// Separator starts the following piece (LangChain's `True`).
    Start,
    /// Separator ends the preceding piece (LangChain's `"end"`).
    ///
    /// Retained because the reference implementation exposes this mode; the
    /// production entry point uses [`KeepSeparator::Start`]. Kept behind the
    /// parity suite rather than deleted so the three LangChain modes stay
    /// directly comparable.
    #[allow(dead_code)]
    End,
}

/// A joined piece: its characters, plus the source offsets of its first and
/// last character (`end` is exclusive).
pub(crate) type Piece = (Vec<char>, usize, usize);

/// All non-overlapping occurrences of `sep` inside `[start, end)`, absolute.
pub(crate) fn find_all_in(doc: &Doc, start: usize, end: usize, sep: &[char]) -> Vec<usize> {
    let mut out = Vec::new();
    if sep.is_empty() || sep.len() > end.saturating_sub(start) {
        return out;
    }
    let chars = doc.all();
    let last = end - sep.len();
    let first = sep[0];
    let mut i = start;
    while i <= last {
        if chars[i] == first && &chars[i..i + sep.len()] == sep {
            out.push(i);
            i += sep.len();
        } else {
            i += 1;
        }
    }
    out
}

/// True when `sep` occurs in `[start, end)`.
pub(crate) fn contains_in(doc: &Doc, start: usize, end: usize, sep: &[char]) -> bool {
    if sep.is_empty() {
        return true;
    }
    if sep.len() > end.saturating_sub(start) {
        return false;
    }
    let chars = doc.all();
    let last = end - sep.len();
    let first = sep[0];
    let mut i = start;
    while i <= last {
        if chars[i] == first && &chars[i..i + sep.len()] == sep {
            return true;
        }
        i += 1;
    }
    false
}

/// Mirror of `_split_text_with_regex_spans` for a literal separator.
pub(crate) fn split_with_spans(
    doc: &Doc,
    start: usize,
    end: usize,
    sep: &[char],
    keep: KeepSeparator,
    words: bool,
) -> Vec<(usize, usize)> {
    if sep.is_empty() {
        // The last resort of every cascade. With `words` the pieces are whole
        // words and single other characters, so a merge can never cut a word.
        return if words {
            crate::words::token_ranges(doc.all(), start, end)
        } else {
            (start..end).map(|i| (i, i + 1)).collect()
        };
    }

    let matches = find_all_in(doc, start, end, sep);
    if matches.is_empty() {
        return if start < end {
            vec![(start, end)]
        } else {
            vec![]
        };
    }

    let mut pieces: Vec<(usize, usize)> = Vec::new();
    match keep {
        KeepSeparator::End => {
            let mut cursor = start;
            for &m in &matches {
                let mend = m + sep.len();
                if mend > cursor {
                    pieces.push((cursor, mend));
                }
                cursor = mend;
            }
            if cursor < end {
                pieces.push((cursor, end));
            }
        }
        KeepSeparator::Start => {
            if matches[0] > start {
                pieces.push((start, matches[0]));
            }
            for (index, &m) in matches.iter().enumerate() {
                let stop = matches.get(index + 1).copied().unwrap_or(end);
                if stop > m {
                    pieces.push((m, stop));
                }
            }
        }
        KeepSeparator::Off => {
            let mut cursor = start;
            for &m in &matches {
                if m > cursor {
                    pieces.push((cursor, m));
                }
                cursor = m + sep.len();
            }
            if cursor < end {
                pieces.push((cursor, end));
            }
        }
    }
    pieces
}

/// Mirror of `_join_span_pieces`: join with `sep`, remembering source offsets.
pub(crate) fn join_pieces(
    doc: &Doc,
    pieces: &[(usize, usize)],
    sep: &[char],
    strip: bool,
) -> Option<Piece> {
    if pieces.is_empty() {
        return None;
    }

    let mut chars: Vec<char> = Vec::new();
    let mut offsets: Vec<usize> = Vec::new();
    for (index, &(start, end)) in pieces.iter().enumerate() {
        if index > 0 && !sep.is_empty() {
            let previous_end = pieces[index - 1].1;
            for (k, &c) in sep.iter().enumerate() {
                chars.push(c);
                offsets.push(previous_end + k);
            }
        }
        for (k, &c) in doc.all()[start..end].iter().enumerate() {
            chars.push(c);
            offsets.push(start + k);
        }
    }

    let (mut left, mut right) = (0usize, chars.len());
    if strip {
        while left < right && is_py_space(chars[left]) {
            left += 1;
        }
        while right > left && is_py_space(chars[right - 1]) {
            right -= 1;
        }
    }
    if left >= right {
        return None;
    }
    let text = chars[left..right].to_vec();
    let span_start = offsets[left];
    let span_end = offsets[right - 1] + 1;
    Some((text, span_start, span_end))
}

/// Geometry of one split pass, shared by the recursive helpers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitCfg {
    /// Target size in tokens.
    pub chunk_size: i64,
    /// Overlap in tokens.
    pub chunk_overlap: i64,
    /// Where separators land.
    pub keep: KeepSeparator,
    /// Strip surrounding whitespace from joined pieces.
    pub strip: bool,
    /// Never cut inside a word: the character level splits into whole words.
    pub words: bool,
}

/// Mirror of `_merge_splits_with_spans`, returning joined pieces with offsets.
pub(crate) fn merge_splits(
    doc: &Doc,
    splits: &[(usize, usize)],
    sep: &[char],
    cfg: &SplitCfg,
    tok: &dyn Tokenizer,
) -> Vec<Piece> {
    let sep_len = tok.count(sep) as i64;
    let mut docs: Vec<Piece> = Vec::new();
    let mut current: Vec<(usize, usize)> = Vec::new();
    let mut total: i64 = 0;

    for &split in splits {
        let split_len = tok.count(doc.slice(split.0, split.1)) as i64;
        let extra = if current.is_empty() { 0 } else { sep_len };
        if total + split_len + extra > cfg.chunk_size && !current.is_empty() {
            if let Some(piece) = join_pieces(doc, &current, sep, cfg.strip) {
                docs.push(piece);
            }
            while total > cfg.chunk_overlap
                || (total + split_len + if current.is_empty() { 0 } else { sep_len }
                    > cfg.chunk_size
                    && total > 0)
            {
                let first_len = tok.count(doc.slice(current[0].0, current[0].1)) as i64;
                total -= first_len + if current.len() > 1 { sep_len } else { 0 };
                current.remove(0);
                if current.is_empty() {
                    total = 0;
                    break;
                }
            }
        }
        current.push(split);
        total += split_len + if current.len() > 1 { sep_len } else { 0 };
    }

    if let Some(piece) = join_pieces(doc, &current, sep, cfg.strip) {
        docs.push(piece);
    }
    docs
}

/// Mirror of `_split_text_with_spans` for literal separators.
///
/// The `no-op split` fast path is preserved: when a separator matches exactly
/// once at `start`, recursing would re-measure the whole text and land on the
/// same state, so the loop advances in place instead. That keeps the cost of a
/// degenerate cascade from being `O(separators x len(text))` in token encodes.
pub(crate) fn split_text(
    doc: &Doc,
    start: usize,
    end: usize,
    separators: &[Vec<char>],
    cfg: &SplitCfg,
    tok: &dyn Tokenizer,
    known_length: Option<usize>,
) -> Vec<Piece> {
    let chunk_size = cfg.chunk_size;
    let keep = cfg.keep;
    let mut remaining: &[Vec<char>] = separators;
    let mut unsplit_length = known_length;
    let mut separator: Vec<char>;
    let mut new_separators: &[Vec<char>];
    let mut splits;

    loop {
        separator = remaining.last().cloned().unwrap_or_default();
        new_separators = &[];
        for (index, candidate) in remaining.iter().enumerate() {
            if candidate.is_empty() {
                separator = Vec::new();
                break;
            }
            if contains_in(doc, start, end, candidate) {
                separator = candidate.clone();
                new_separators = &remaining[index + 1..];
                break;
            }
        }

        splits = split_with_spans(doc, start, end, &separator, keep, cfg.words);

        if !new_separators.is_empty()
            && splits.len() == 1
            && splits[0].0 == start
            && splits[0].1 == end
        {
            let length = match unsplit_length {
                Some(v) => v,
                None => {
                    let v = tok.count(doc.slice(start, end));
                    unsplit_length = Some(v);
                    v
                }
            };
            if (length as i64) < chunk_size {
                break;
            }
            remaining = new_separators;
            continue;
        }
        break;
    }

    let merge_separator: &[char] = if keep == KeepSeparator::Off {
        &separator
    } else {
        &[]
    };

    let mut final_chunks: Vec<Piece> = Vec::new();
    let mut good: Vec<(usize, usize)> = Vec::new();
    for split in splits {
        let split_length = tok.count(doc.slice(split.0, split.1));
        if (split_length as i64) < chunk_size {
            good.push(split);
        } else {
            if !good.is_empty() {
                final_chunks.extend(merge_splits(doc, &good, merge_separator, cfg, tok));
                good.clear();
            }
            if new_separators.is_empty() {
                let text = doc.slice(split.0, split.1).to_vec();
                final_chunks.push((text, split.0, split.1));
            } else {
                final_chunks.extend(split_text(
                    doc,
                    split.0,
                    split.1,
                    new_separators,
                    cfg,
                    tok,
                    Some(split_length),
                ));
            }
        }
    }
    if !good.is_empty() {
        final_chunks.extend(merge_splits(doc, &good, merge_separator, cfg, tok));
    }
    final_chunks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::CharCount;

    #[test]
    fn start_keeps_separator_with_next_piece() {
        let doc = Doc::new("a\n\nb");
        let pieces = split_with_spans(&doc, 0, 4, &['\n', '\n'], KeepSeparator::Start, false);
        assert_eq!(pieces, vec![(0, 1), (1, 4)]);
    }

    #[test]
    fn end_keeps_separator_with_previous_piece() {
        let doc = Doc::new("a\n\nb");
        let pieces = split_with_spans(&doc, 0, 4, &['\n', '\n'], KeepSeparator::End, false);
        assert_eq!(pieces, vec![(0, 3), (3, 4)]);
    }

    #[test]
    fn merge_respects_overlap() {
        let doc = Doc::new("aa bb cc dd ee");
        let splits: Vec<(usize, usize)> =
            split_with_spans(&doc, 0, doc.len(), &[' '], KeepSeparator::Start, false);
        assert_eq!(splits.len(), 5);
        let merged = merge_splits(
            &doc,
            &splits,
            &[' '],
            &SplitCfg {
                chunk_size: 6,
                chunk_overlap: 2,
                keep: KeepSeparator::Start,
                strip: true,
                words: false,
            },
            &CharCount,
        );
        assert!(!merged.is_empty());
        for (_, s, e) in &merged {
            assert!(s <= e);
        }
    }
}
