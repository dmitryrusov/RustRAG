//! `cl100k_base` byte-level BPE, compatible with `tiktoken`.
//!
//! The vocabulary file (`data/cl100k_base.tiktoken`) is the public one: one
//! `base64 rank` pair per line, 100 256 entries. Encoding runs the two steps the
//! Python library runs:
//!
//! 1. **Pre-tokenization** with the `cl100k_base` pattern, which decides which
//!    byte runs may merge across. Getting this wrong changes token counts even
//!    when the merge table is right, so the port follows the alternation order
//!    exactly.
//! 2. **BPE merges**: start from single bytes and repeatedly merge the adjacent
//!    pair with the lowest rank until no pair is in the table.
//!
//! # Scope
//!
//! Only the text path is implemented. Special tokens are not reserved: text
//! containing `<|endoftext|>` is encoded as ordinary characters, which is what
//! the source's `Tokenizer.encode` does after its `disallowed_special=()` retry.
//!
//! # Cost
//!
//! The rank table is a `HashMap<Vec<u8>, u32>`: ~100 k entries, a few megabytes,
//! loaded once. Merging is O(len²) per pre-token; pre-tokens are short by
//! construction (the pattern caps digit runs at three and splits at word
//! boundaries), so this stays cheap and allocation-light compared with a BPE
//! crate.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Mutex;

use base64::Engine;

use crate::error::{Error, Result};
use crate::tokenizer::Tokenizer;

/// A loaded `cl100k_base` encoder.
///
/// Pre-token → ids results are memoized. Natural text repeats words heavily, so
/// the cache turns the O(len²) merge loop into a hash lookup for almost every
/// pre-token after the first occurrence; without it a 256 KiB corpus takes
/// seconds instead of milliseconds.
pub struct Cl100k {
    ranks: HashMap<Vec<u8>, u32>,
    cache: Mutex<HashMap<Box<str>, Vec<u32>>>,
}

impl Cl100k {
    /// Load from a `.tiktoken` vocabulary file.
    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_vocab(&fs::read(path)?)
    }

    /// Parse a `.tiktoken` vocabulary held in memory.
    pub fn from_vocab(data: &[u8]) -> Result<Self> {
        let text = std::str::from_utf8(data)
            .map_err(|_| Error::Message("vocabulary is not UTF-8".into()))?;
        let engine = base64::engine::general_purpose::STANDARD;
        let mut ranks = HashMap::with_capacity(110_000);
        for (line_no, line) in text.lines().enumerate() {
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let (Some(token), Some(rank)) = (parts.next(), parts.next()) else {
                return Err(Error::Message(format!(
                    "vocabulary line {} is not `base64 rank`",
                    line_no + 1
                )));
            };
            let bytes = engine
                .decode(token)
                .map_err(|e| Error::Message(format!("vocabulary line {}: {e}", line_no + 1)))?;
            let rank: u32 = rank.parse().map_err(|_| {
                Error::Message(format!("vocabulary line {}: bad rank", line_no + 1))
            })?;
            ranks.insert(bytes, rank);
        }
        if ranks.is_empty() {
            return Err(Error::Message("vocabulary is empty".into()));
        }
        Ok(Self {
            ranks,
            cache: Mutex::new(HashMap::new()),
        })
    }

    /// Number of entries in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.ranks.len()
    }

    /// Token ids for `text`.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        for piece in pretokenize(text) {
            if let Some(cached) = cache.get(piece) {
                out.extend_from_slice(cached);
                continue;
            }
            let ids = self.bpe(piece);
            cache.insert(piece.into(), ids.clone());
            out.extend_from_slice(&ids);
        }
        out
    }

    /// Number of tokens in `text`.
    pub fn count_text(&self, text: &str) -> usize {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let mut total = 0usize;
        for piece in pretokenize(text) {
            if let Some(cached) = cache.get(piece) {
                total += cached.len();
                continue;
            }
            let ids = self.bpe(piece);
            total += ids.len();
            cache.insert(piece.into(), ids);
        }
        total
    }

    fn bpe(&self, piece: &str) -> Vec<u32> {
        let mut parts: Vec<Vec<u8>> = piece.bytes().map(|byte| vec![byte]).collect();
        let mut key: Vec<u8> = Vec::with_capacity(64);
        loop {
            let mut best: Option<(usize, u32)> = None;
            for index in 0..parts.len().saturating_sub(1) {
                key.clear();
                key.extend_from_slice(&parts[index]);
                key.extend_from_slice(&parts[index + 1]);
                if let Some(&rank) = self.ranks.get(key.as_slice()) {
                    if best.is_none_or(|(_, current)| rank < current) {
                        best = Some((index, rank));
                    }
                }
            }
            let Some((index, _)) = best else {
                break;
            };
            let next = parts.remove(index + 1);
            parts[index].extend_from_slice(&next);
        }
        parts
            .iter()
            .map(|part| self.ranks.get(part).copied().unwrap_or(0))
            .collect()
    }
}

impl Tokenizer for Cl100k {
    fn profile(&self) -> &'static str {
        "tiktoken"
    }

    fn count(&self, text: &[char]) -> usize {
        let text: String = text.iter().collect();
        self.count_text(&text)
    }
}

/// Split text the way the `cl100k_base` pattern does.
///
/// The pattern, in alternation order:
///
/// ```text
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)
/// | [^\r\n\p{L}\p{N}]? \p{L}+
/// | \p{N}{1,3}
/// | \x20? [^\s\p{L}\p{N}]+ [\r\n]*
/// | \s* [\r\n]+
/// | \s+ (?!\S)
/// | \s+
/// ```
///
/// `regex` cannot express the lookahead, so the scanner implements it: the run
/// alternative only wins when the run reaches the end of the string.
fn pretokenize(text: &str) -> Pretokens<'_> {
    Pretokens {
        chars: text.chars().collect(),
        text,
        pos: 0,
        byte_pos: 0,
    }
}

struct Pretokens<'a> {
    chars: Vec<char>,
    text: &'a str,
    pos: usize,
    byte_pos: usize,
}

impl<'a> Iterator for Pretokens<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        if self.pos >= self.chars.len() {
            return None;
        }
        let start = self.pos;
        let end = self.match_at(start);
        let byte_end = self.byte_pos
            + self.chars[start..end]
                .iter()
                .map(|c| c.len_utf8())
                .sum::<usize>();
        let piece = &self.text[self.byte_pos..byte_end];
        self.pos = end;
        self.byte_pos = byte_end;
        Some(piece)
    }
}

impl Pretokens<'_> {
    fn at(&self, index: usize) -> Option<char> {
        self.chars.get(index).copied()
    }

    fn match_at(&self, start: usize) -> usize {
        let n = self.chars.len();
        // `regex` resolves this alternation to the longest match (verified
        // against tiktoken: `soup` is one piece, not `s` + `oup`), so every
        // alternative is evaluated and the farthest end wins.
        let mut best = start + 1;

        // 1. `(?i:[sdmt]|ll|ve|re)`
        if let Some(end) = self.match_contraction(start) {
            best = best.max(end);
        }

        // 2. `[^\r\n\p{L}\p{N}]?+ \p{L}++`
        {
            let mut i = start;
            let first = self.chars[i];
            if !matches!(first, '\r' | '\n')
                && !first.is_alphabetic()
                && !first.is_numeric()
                && self.at(i + 1).is_some_and(|c| c.is_alphabetic())
            {
                i += 1;
            }
            if self.at(i).is_some_and(|c| c.is_alphabetic()) {
                while self.at(i).is_some_and(|c| c.is_alphabetic()) {
                    i += 1;
                }
                best = best.max(i);
            }
        }

        // 3. `\p{N}{1,3}+`
        if self.chars[start].is_numeric() {
            let mut i = start;
            let mut count = 0;
            while count < 3 && self.at(i).is_some_and(|c| c.is_numeric()) {
                i += 1;
                count += 1;
            }
            best = best.max(i);
        }

        // 4. ` ?[^\s\p{L}\p{N}]++[\r\n]*+`
        {
            let mut i = start;
            if self.chars[start] == ' ' {
                i += 1;
            }
            let class_start = i;
            while self
                .at(i)
                .is_some_and(|c| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric())
            {
                i += 1;
            }
            if i > class_start {
                while matches!(self.at(i), Some('\r') | Some('\n')) {
                    i += 1;
                }
                best = best.max(i);
            }
        }

        if self.chars[start].is_whitespace() {
            let mut end = start;
            while self.at(end).is_some_and(|c| c.is_whitespace()) {
                end += 1;
            }
            // 5. `\s++$`
            if end == n {
                best = best.max(end);
            }
            // 6. `\s*[\r\n]`: greedy backtracking ends the match at the last
            //    CR/LF of the run.
            if let Some(last) = self.chars[start..end]
                .iter()
                .rposition(|c| matches!(c, '\r' | '\n'))
            {
                best = best.max(start + last + 1);
            }
            // 7. `\s+(?!\S)`: give back one character so the next one is not
            //    non-space; needs at least two whitespace characters.
            if end - start >= 2 {
                best = best.max(end - 1);
            }
            // 8. `\s`: a single whitespace character.
            best = best.max(start + 1);
        }

        best.min(n)
    }

    fn match_contraction(&self, start: usize) -> Option<usize> {
        let c = self.chars[start].to_ascii_lowercase();
        let next = self.at(start + 1).map(|c| c.to_ascii_lowercase());
        match c {
            'l' if next == Some('l') => Some(start + 2),
            'v' if next == Some('e') => Some(start + 2),
            'r' if next == Some('e') => Some(start + 2),
            's' | 'd' | 'm' | 't' => Some(start + 1),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encoder() -> Cl100k {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/cl100k_base.tiktoken");
        Cl100k::from_file(&path).expect("vocabulary must be present")
    }

    #[test]
    fn vocabulary_loads() {
        let enc = encoder();
        assert!(enc.vocab_size() > 100_000, "{}", enc.vocab_size());
    }

    #[test]
    fn english_and_non_ascii_counts() {
        let enc = encoder();
        assert_eq!(enc.count_text("hello world"), 2);
        // Reference values from tiktoken 0.14.0.
        assert_eq!(enc.count_text("Привет, мир!"), 7);
        assert_eq!(enc.count_text(""), 0);
    }

    #[test]
    fn pretokenization_splits_digits_and_punctuation() {
        let pieces: Vec<&str> = pretokenize("12345, ok!").collect();
        assert_eq!(pieces, vec!["123", "45", ",", " ok", "!"]);
    }

    #[test]
    fn whitespace_run_with_newline_keeps_the_break() {
        let pieces: Vec<&str> = pretokenize("a \n b").collect();
        assert_eq!(pieces, vec!["a", " \n", " b"]);
    }

    #[test]
    fn trailing_whitespace_is_its_own_piece() {
        let pieces: Vec<&str> = pretokenize("a  ").collect();
        assert_eq!(pieces, vec!["a", "  "]);
    }

    #[test]
    fn contractions_stay_with_the_word() {
        let pieces: Vec<&str> = pretokenize("it's we're").collect();
        assert_eq!(pieces, vec!["it", "'s", " we", "'re"]);
    }
}
