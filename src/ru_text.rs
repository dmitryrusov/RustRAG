//! Script-aware sentence segmentation.
//!
//! The English/CJK regex used by the Python implementation
//! (`(?<=[.?!])\s+|(?<=[。？！])`) is wrong for the target scripts in both
//! directions:
//!
//! * it never splits `Привет!Как дела?` — there is no whitespace after the
//!   terminator;
//! * it *does* split `т.е.`, `г. Москва`, `А. С. Пушкин` and `0.95`.
//!
//! This segmenter scans terminators, absorbs trailing closing quotes and
//! brackets, and then decides with three checks: decimal digit, abbreviation or
//! initial, and the case of the next meaningful character. It is deliberately
//! conservative — when in doubt it keeps sentences together, because an
//! over-long sentence degrades chunk boundaries while a false split destroys
//! meaning.
//!
//! # Boundaries
//!
//! A boundary is produced after `.`, `!`, `?`, `…` (and after a blank line) when
//! the next non-space character is uppercase, a digit, or an opening quote or
//! bracket. `!` and `?` never need the abbreviation check.

use std::collections::HashSet;

use once_cell::sync::Lazy;

use crate::text::{is_py_space, Doc};

/// A sentence as a character range in the source document.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sentence {
    /// Inclusive start.
    pub start: usize,
    /// Exclusive end.
    pub end: usize,
}

impl Sentence {
    /// Materialize the sentence text.
    pub fn text(&self, doc: &Doc) -> String {
        doc.string(self.start, self.end)
    }
}

/// Abbreviations that end with a dot but do not end a sentence.
static ABBREVIATIONS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    [
        "г",
        "гг",
        "ул",
        "руб",
        "млн",
        "млрд",
        "трлн",
        "тыс",
        "рис",
        "табл",
        "см",
        "напр",
        "др",
        "пр",
        "п",
        "пп",
        "ст",
        "кв",
        "корп",
        "оф",
        "им",
        "гр",
        "канд",
        "проф",
        "доц",
        "акад",
        "ср",
        "в",
        "вв",
        "англ",
        "рус",
        "нем",
        "франц",
        "ред",
        "изд",
        "соч",
        "гл",
        "стр",
        "долл",
        "коп",
        "чел",
        "абз",
        "прим",
        "прил",
        "разд",
        "подп",
        "пункт",
        "т.е",
        "т.к",
        "т.н",
        "т.о",
        "т.д",
        "т.п",
    ]
    .into_iter()
    .collect()
});

#[inline]
fn is_terminator(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '…')
}

#[inline]
fn is_closer(c: char) -> bool {
    matches!(c, '"' | '\'' | '»' | '”' | '’' | ')' | ']' | '}')
}

#[inline]
fn is_opener(c: char) -> bool {
    matches!(c, '"' | '«' | '„' | '“' | '‘' | '(' | '[' | '{')
}

#[inline]
fn is_digit(c: char) -> bool {
    c.is_ascii_digit()
}

/// The alphabetic token immediately before `pos` (exclusive end).
fn word_before(chars: &[char], pos: usize) -> String {
    let mut i = pos;
    while i > 0 && chars[i - 1].is_alphabetic() {
        i -= 1;
    }
    chars[i..pos]
        .iter()
        .flat_map(|c| c.to_lowercase())
        .collect()
}

/// True when the dot at `pos` closes an abbreviation or an initial.
fn is_abbreviation(chars: &[char], pos: usize) -> bool {
    if pos == 0 || !chars[pos - 1].is_alphabetic() {
        return false;
    }
    let word = word_before(chars, pos);
    if word.chars().count() == 1 {
        // An initial: `А. С. Пушкин`.
        return true;
    }
    ABBREVIATIONS.contains(word.as_str())
}

/// Split `doc` into sentences.
///
/// The returned ranges are trimmed and never empty; a document without any
/// punctuation yields one sentence covering the whole trimmed text.
pub fn split_sentences(doc: &Doc) -> Vec<Sentence> {
    let chars = doc.all();
    let len = chars.len();
    let mut out: Vec<Sentence> = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;

    while i < len {
        let c = chars[i];

        if c == '\n' {
            // A blank line is a hard boundary regardless of punctuation.
            let mut j = i + 1;
            let mut saw_newline = false;
            while j < len && (is_py_space(chars[j]) && chars[j] != '\n') {
                j += 1;
            }
            while j < len && chars[j] == '\n' {
                saw_newline = true;
                j += 1;
                while j < len && is_py_space(chars[j]) && chars[j] != '\n' {
                    j += 1;
                }
            }
            if saw_newline {
                push_sentence(doc, &mut out, start, i);
                start = j;
                i = j;
                continue;
            }
            i += 1;
            continue;
        }

        if !is_terminator(c) || i + 1 >= len {
            i += 1;
            continue;
        }

        // Absorb closing quotes/brackets that belong to this sentence.
        let mut j = i + 1;
        while j < len && is_closer(chars[j]) {
            j += 1;
        }

        if c == '.' {
            let next = chars.get(j).copied();
            if next.is_some_and(is_digit) && i > 0 && is_digit(chars[i - 1]) {
                // Decimal separator: 0.95, 12.5.
                i += 1;
                continue;
            }
            if is_abbreviation(chars, i) {
                i += 1;
                continue;
            }
        }

        // Where does the next meaningful character begin?
        let mut k = j;
        while k < len && is_py_space(chars[k]) {
            k += 1;
        }
        if k == len {
            push_sentence(doc, &mut out, start, j);
            start = len;
            break;
        }
        let next_ch = chars[k];
        if next_ch.is_uppercase() || is_digit(next_ch) || is_opener(next_ch) {
            push_sentence(doc, &mut out, start, j);
            start = k;
            i = k;
            continue;
        }
        i += 1;
    }

    if start < len {
        push_sentence(doc, &mut out, start, len);
    }
    out
}

fn push_sentence(doc: &Doc, out: &mut Vec<Sentence>, start: usize, end: usize) {
    let (s, e) = doc.trim_span(start, end);
    if s < e {
        out.push(Sentence { start: s, end: e });
    }
}

/// Convenience wrapper over [`split_sentences`] for a plain string.
pub fn split_sentences_str(text: &str) -> Vec<Sentence> {
    let doc = Doc::new(text);
    split_sentences(&doc)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(s: &str) -> Vec<String> {
        let doc = Doc::new(s);
        split_sentences(&doc)
            .into_iter()
            .map(|x| x.text(&doc))
            .collect()
    }

    #[test]
    fn splits_without_whitespace() {
        assert_eq!(texts("Привет!Как дела?"), vec!["Привет!", "Как дела?"]);
    }

    #[test]
    fn keeps_abbreviations_together() {
        assert_eq!(
            texts("Это т.е. пример. Потом ещё один."),
            vec!["Это т.е. пример.", "Потом ещё один."]
        );
        assert_eq!(texts("г. Москва большой."), vec!["г. Москва большой."]);
    }

    #[test]
    fn keeps_initials_together() {
        assert_eq!(
            texts("А. С. Пушкин писал. Он был поэтом."),
            vec!["А. С. Пушкин писал.", "Он был поэтом."]
        );
    }

    #[test]
    fn keeps_decimals_together() {
        assert_eq!(
            texts("Рост 0.95 процента. Это много."),
            vec!["Рост 0.95 процента.", "Это много."]
        );
    }

    #[test]
    fn splits_on_blank_line() {
        assert_eq!(
            texts("Заголовок\n\nПервый абзац."),
            vec!["Заголовок", "Первый абзац."]
        );
    }

    #[test]
    fn lowercase_continuation_is_not_split() {
        assert_eq!(texts("и т.д. и так далее"), vec!["и т.д. и так далее"]);
    }
}
