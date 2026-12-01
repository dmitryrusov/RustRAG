//! Character-indexed documents.
//!
//! # Why a `Vec<char>` view
//!
//! The Python reference implementation indexes `str` by **code point**: every
//! offset it produces (`_source_span`, `TokenSpan`) is a character count, not a
//! byte count. To reproduce those offsets exactly — and to make them comparable
//! with the Python golden files — this crate carries a [`Doc`] that owns the
//! characters once and hands out `&[char]` slices.
//!
//! The cost is one `Vec<char>` per document (4 bytes per code point). It buys
//! O(1) random access, exact offset parity, and no per-slice allocation in the
//! splitter, which is the hot path. Callers that only need byte offsets can use
//! the plain `&str` APIs of [`crate::tokenizer`] instead.
//!
//! # Whitespace
//!
//! Python's `str.isspace()` differs from Rust's `char::is_whitespace` in exactly
//! one place: `U+001C..=U+001F` are whitespace for Python and not for Rust. Use
//! [`is_py_space`] everywhere the reference implementation calls `.isspace()`,
//! otherwise chunk boundaries drift by a character on control-character input.

/// Whitespace predicate matching Python's `str.isspace()`.
///
/// Python treats the C0 information separators (`U+001C..=U+001F`) as
/// whitespace; Rust's `char::is_whitespace` follows the Unicode `White_Space`
/// property and does not. Everything else agrees, including `U+0085` and
/// `U+00A0`.
#[inline]
pub fn is_py_space(c: char) -> bool {
    matches!(c, '\u{1c}'..='\u{1f}') || c.is_whitespace()
}

/// Trim a character slice the way `str.strip()` does, returning `[start, end)`.
#[inline]
pub fn trim_chars(chars: &[char]) -> (usize, usize) {
    let mut start = 0usize;
    let mut end = chars.len();
    while start < end && is_py_space(chars[start]) {
        start += 1;
    }
    while end > start && is_py_space(chars[end - 1]) {
        end -= 1;
    }
    (start, end)
}

/// A document held as Unicode scalar values, with Python-compatible offsets.
///
/// # Invariants
///
/// * Every offset accepted or returned is a character index, `0 <= i <= len()`.
/// * [`Doc::string`] never splits a scalar value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Doc {
    chars: Vec<char>,
}

impl Doc {
    /// Build a document from a string slice.
    pub fn new(text: &str) -> Self {
        Self {
            chars: text.chars().collect(),
        }
    }

    /// Number of Unicode scalar values (Python `len(str)`).
    #[inline]
    pub fn len(&self) -> usize {
        self.chars.len()
    }

    /// True when the document holds no characters.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    /// Borrow the whole document.
    #[inline]
    pub fn all(&self) -> &[char] {
        &self.chars
    }

    /// Borrow `[start, end)`.
    ///
    /// # Panics
    ///
    /// Panics when `start > end` or `end > len()`; both are programming errors
    /// inside the crate, never user input.
    #[inline]
    pub fn slice(&self, start: usize, end: usize) -> &[char] {
        &self.chars[start..end]
    }

    /// Materialize `[start, end)` as an owned `String`.
    #[inline]
    pub fn string(&self, start: usize, end: usize) -> String {
        self.chars[start..end].iter().collect()
    }

    /// Materialize the whole document.
    pub fn to_owned_string(&self) -> String {
        self.chars.iter().collect()
    }

    /// Apply Python's `str.strip()` to a range and return the trimmed range.
    ///
    /// `start` and `end` are clamped to the document, exactly as
    /// `_trimmed_span` does in the reference token-size chunker.
    pub fn trim_span(&self, start: usize, end: usize) -> (usize, usize) {
        let len = self.chars.len();
        let start = start.min(len);
        let end = end.min(len).max(start);
        let (left, right) = trim_chars(&self.chars[start..end]);
        (start + left, start + right)
    }

    /// First occurrence of `needle` at or after `from`, as a character index.
    pub fn find_from(&self, needle: &[char], from: usize) -> Option<usize> {
        if needle.is_empty() {
            return (from <= self.chars.len()).then_some(from);
        }
        if needle.len() > self.chars.len() {
            return None;
        }
        let last = self.chars.len() - needle.len();
        let first = needle[0];
        let mut i = from.min(self.chars.len());
        while i <= last {
            if self.chars[i] == first && &self.chars[i..i + needle.len()] == needle {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// All **non-overlapping** occurrences of `needle`, in ascending order.
    ///
    /// Matching is exactly `re.finditer`'s leftmost, non-overlapping scan of an
    /// escaped literal: after a hit the scan resumes at the hit's end.
    pub fn find_all(&self, needle: &[char]) -> Vec<usize> {
        let mut out = Vec::new();
        if needle.is_empty() || needle.len() > self.chars.len() {
            return out;
        }
        let last = self.chars.len() - needle.len();
        let first = needle[0];
        let mut i = 0usize;
        while i <= last {
            if self.chars[i] == first && &self.chars[i..i + needle.len()] == needle {
                out.push(i);
                i += needle.len();
            } else {
                i += 1;
            }
        }
        out
    }

    /// True when `needle` occurs at least once.
    #[inline]
    pub fn contains(&self, needle: &[char]) -> bool {
        self.find_from(needle, 0).is_some()
    }

    /// Split on a non-empty separator into `(start, end)` ranges.
    ///
    /// Emulates Python's `str.split(sep)`: empty segments are returned as
    /// zero-length ranges, and the number of ranges is `occurrences + 1`.
    pub fn split_ranges(&self, sep: &[char]) -> Vec<(usize, usize)> {
        debug_assert!(!sep.is_empty(), "empty separator is not supported");
        let mut out = Vec::new();
        let mut cursor = 0usize;
        for hit in self.find_all(sep) {
            out.push((cursor, hit));
            cursor = hit + sep.len();
        }
        out.push((cursor, self.chars.len()));
        out
    }

    /// Character index of the first occurrence of `needle`.
    ///
    /// Byte-offset aware: converts `str::find`'s byte offset into a character
    /// index so callers keep Python-comparable spans.
    pub fn find_str(&self, needle: &str) -> Option<usize> {
        if needle.is_empty() {
            return Some(0);
        }
        let hay = self.to_owned_string();
        let byte = hay.find(needle)?;
        Some(hay[..byte].chars().count())
    }

    /// Where a substring starts, given it is known to be a verbatim slice.
    ///
    /// Equivalent to Python's `content.find(body)` and used only by the
    /// defensive single-chunk fallback of the recursive splitter.
    pub fn find_sub(&self, sub: &[char]) -> Option<usize> {
        self.find_from(sub, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_are_characters_not_bytes() {
        let doc = Doc::new("Привет, мир");
        assert_eq!(doc.len(), 11);
        assert_eq!(doc.string(8, 11), "мир");
    }

    #[test]
    fn find_all_is_non_overlapping() {
        let doc = Doc::new("aaaa");
        assert_eq!(doc.find_all(&['a', 'a']), vec![0, 2]);
    }

    #[test]
    fn split_ranges_keeps_empty_segments() {
        let doc = Doc::new("a,,b");
        assert_eq!(doc.split_ranges(&[',']), vec![(0, 1), (2, 2), (3, 4)]);
    }

    #[test]
    fn python_space_covers_information_separators() {
        assert!(is_py_space('\u{1c}'));
        assert!(!'\u{1c}'.is_whitespace());
        assert!(is_py_space('\u{a0}'));
    }

    #[test]
    fn trim_span_clamps() {
        let doc = Doc::new("  ab  ");
        assert_eq!(doc.trim_span(0, 99), (2, 4));
    }
}
