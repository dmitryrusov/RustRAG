//! Text normalization for mixed-script documents.
//!
//! Two entry points with different jobs:
//!
//! * [`Normalizer::text`] — canonical **display** form. NFC, invisible
//!   characters removed, non-breaking spaces turned into ordinary spaces, and
//!   `ё` optionally folded. Punctuation is preserved: a document keeps its
//!   author's quotes and dashes.
//! * [`Normalizer::key`] — canonical **lookup** form, used for dictionary
//!   lookups, entity de-duplication and BM25 terms. Lowercased, `ё` folded,
//!   punctuation removed, whitespace collapsed.
//!
//! # Why `ё` is folded by default
//!
//! The letters `ё` and `е` may spell the same word (`всё` / `все`, `её` / `ее`).
//! Folding makes both spellings collapse to one dictionary key. It is
//! lossy for display, which is why [`Normalizer::text`] exposes it as a flag
//! and [`Normalizer::key`] always applies it.
//!
//! # Order of operations
//!
//! NFC first, then per-character canonicalization, then whitespace collapsing.
//! Decomposing before mapping matters: `й` has a decomposed form, and mapping
//! before NFC would compare a base letter against a precomposed one.

use unicode_normalization::UnicodeNormalization;

/// Character-level canonicalization mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// Keep punctuation, only sanitize spaces and invisible characters.
    Display,
    /// Aggressive: used for keys.
    Key,
}

/// Configurable normalization policy.
#[derive(Clone, Copy, Debug)]
pub struct Normalizer {
    /// Fold `ё` to `е`.
    pub fold_yo: bool,
    /// Drop zero-width and other invisible characters.
    pub strip_invisible: bool,
    /// Replace non-breaking spaces with ordinary spaces.
    pub nbsp_to_space: bool,
    /// Collapse runs of whitespace into a single space and trim.
    pub collapse_spaces: bool,
}

impl Default for Normalizer {
    fn default() -> Self {
        Self {
            fold_yo: true,
            strip_invisible: true,
            nbsp_to_space: true,
            collapse_spaces: false,
        }
    }
}

impl Normalizer {
    /// Canonical display form.
    pub fn text(&self, input: &str) -> String {
        self.apply(input, Mode::Display)
    }

    /// Canonical lookup form (lowercase, punctuation removed, spaces collapsed).
    pub fn key(&self, input: &str) -> String {
        let normalizer = Normalizer {
            collapse_spaces: true,
            ..*self
        };
        normalizer.apply(input, Mode::Key)
    }

    fn apply(&self, input: &str, mode: Mode) -> String {
        let mut out = String::with_capacity(input.len());
        let mut pending_space = false;

        for c in input.nfc() {
            let Some(c) = self.map_char(c, mode) else {
                continue;
            };
            if c == ' ' {
                if self.collapse_spaces {
                    pending_space = !out.is_empty();
                } else {
                    out.push(' ');
                }
                continue;
            }
            if pending_space {
                out.push(' ');
                pending_space = false;
            }
            if mode == Mode::Key {
                out.extend(c.to_lowercase());
            } else {
                out.push(c);
            }
        }
        out
    }

    fn map_char(&self, c: char, mode: Mode) -> Option<char> {
        // Invisible characters are dropped before anything else: a zero-width
        // joiner inside a word otherwise defeats every dictionary lookup.
        if self.strip_invisible && is_invisible(c) {
            return None;
        }
        if self.nbsp_to_space && is_nbsp(c) {
            return Some(' ');
        }
        if c == '\t' || c == '\n' || c == '\r' {
            return Some(' ');
        }
        if self.fold_yo && (c == 'ё' || c == 'Ё') {
            return Some(if c == 'Ё' { 'Е' } else { 'е' });
        }

        if mode == Mode::Key {
            match c {
                // Dashes become an ASCII hyphen so `«Ромашка»` vs `-Ромашка-`
                // and en/em dash variants compare equal.
                '–' | '—' | '―' | '−' => Some('-'),
                // All quote forms disappear from keys.
                '«' | '»' | '„' | '“' | '”' | '‟' | '‘' | '’' | '‚' | '″' | '′' => {
                    None
                }
                '…' => None,
                ',' | ';' | ':' | '!' | '?' | '.' | '(' | ')' | '[' | ']' | '{' | '}' | '"'
                | '\'' | '/' | '\\' | '|' | '*' | '#' | '@' | '&' | '^' | '~' | '`' | '+' | '='
                | '<' | '>' => None,
                _ => Some(c),
            }
        } else {
            Some(c)
        }
    }
}

/// Characters that should never reach a tokenizer or a dictionary key.
#[inline]
pub fn is_invisible(c: char) -> bool {
    matches!(
        c,
        '\u{00ad}'
            | '\u{200b}'
            | '\u{200c}'
            | '\u{200d}'
            | '\u{200e}'
            | '\u{200f}'
            | '\u{2060}'
            | '\u{feff}'
    )
}

/// Non-breaking space variants.
#[inline]
pub fn is_nbsp(c: char) -> bool {
    matches!(c, '\u{00a0}' | '\u{2007}' | '\u{202f}' | '\u{2009}')
}

/// True when the text contains at least one Cyrillic letter.
pub fn has_cyrillic(input: &str) -> bool {
    input.chars().any(crate::tokenizer::is_cyrillic)
}

/// Share of Cyrillic letters among all alphabetic characters, in `[0, 1]`.
///
/// Returns `0.0` for text without letters. Used to pick a tokenizer profile and
/// to decide whether script-specific sentence rules apply.
pub fn cyrillic_ratio(input: &str) -> f32 {
    let mut letters = 0usize;
    let mut cyr = 0usize;
    for c in input.chars() {
        if c.is_alphabetic() {
            letters += 1;
            if crate::tokenizer::is_cyrillic(c) {
                cyr += 1;
            }
        }
    }
    if letters == 0 {
        0.0
    } else {
        cyr as f32 / letters as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_folds_yo_and_strips_punctuation() {
        let n = Normalizer::default();
        assert_eq!(n.key("  Всё, «хорошо»!  "), "все хорошо");
        assert_eq!(n.key("Москва—столица"), "москва-столица");
    }

    #[test]
    fn display_keeps_quotes_and_dashes() {
        let n = Normalizer::default();
        assert_eq!(n.text("«Ёлка» — да"), "«Елка» — да");
    }

    #[test]
    fn invisible_characters_disappear() {
        let n = Normalizer::default();
        assert_eq!(n.text("сло\u{200b}во"), "слово");
    }

    #[test]
    fn nbsp_becomes_space() {
        let n = Normalizer::default();
        assert_eq!(n.text("1\u{00a0}234"), "1 234");
    }

    #[test]
    fn cyrillic_ratio_counts_letters_only() {
        let ratio = cyrillic_ratio("Привет, world!");
        assert!((ratio - 6.0 / 11.0).abs() < 1e-6);
        assert_eq!(cyrillic_ratio("12345"), 0.0);
        assert!(has_cyrillic("тест"));
    }
}
