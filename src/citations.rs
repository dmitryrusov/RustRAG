//! Citation checking for generated answers.
//!
//! The generation prompt asks the model to cite context as `[n]`, where `n` is
//! the reference number printed by [`crate::context`]. This module answers a
//! narrower question than "is the answer true": do the bracket numbers point at
//! references that exist, which references were never cited, and — when the
//! caller supplies the chunk texts — does a citing sentence share any content
//! word with the chunk it cites?
//!
//! `verified` means **format and range only**. `supported`/`unsupported` are a
//! **lexical overlap hint**: one shared long word or number, compared by a
//! five-character prefix. That is not entailment and not proof; the server
//! never rewrites or truncates an answer because of this report. The report is
//! returned next to the text so a caller can decide.

use std::collections::{BTreeSet, HashSet};

use serde::Serialize;

/// Result of scanning one answer for `[n]` citations.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct CitationReport {
    /// Number of references available in the context.
    pub reference_count: usize,
    /// Cited reference numbers that exist, sorted and deduplicated.
    pub cited: Vec<usize>,
    /// Cited numbers outside `1..=reference_count`, sorted and deduplicated.
    pub invalid: Vec<usize>,
    /// Existing references never cited, sorted.
    pub uncited: Vec<usize>,
    /// Cited references whose chunk shares a content word with a citing
    /// sentence, sorted. Empty when no chunk texts were supplied.
    pub supported: Vec<usize>,
    /// Cited references whose chunk shares no content word with any citing
    /// sentence, sorted. Empty when no chunk texts were supplied.
    pub unsupported: Vec<usize>,
    /// True when at least one cited reference had its chunk text supplied.
    pub content_checked: bool,
    /// At least one valid citation and no invalid one.
    ///
    /// This is a format check, not a factual one.
    pub verified: bool,
}

/// Scan `text` for bracket citations and compare them with the context size.
///
/// Accepted groups are `[1]`, `[1,2]`, `[1, 2]`, `[1;2]` and ranges such as
/// `[1-3]` (an en or em dash also works). A bracket whose contents are not
/// numbers and separators (for example `[прим. 1]`) is ignored, not reported as
/// invalid: the model may quote bracketed prose.
///
/// This function performs the range check only. Use
/// [`verify_citations_with_content`] to add the lexical-overlap hint.
#[must_use]
pub fn verify_citations(text: &str, reference_count: usize) -> CitationReport {
    let numbers = collect_numbers(text);
    let mut cited = Vec::new();
    let mut invalid = Vec::new();
    for number in numbers {
        if number >= 1 && number <= reference_count {
            cited.push(number);
        } else {
            invalid.push(number);
        }
    }
    let cited_set: BTreeSet<usize> = cited.iter().copied().collect();
    let uncited = (1..=reference_count)
        .filter(|number| !cited_set.contains(number))
        .collect();
    let verified = !cited.is_empty() && invalid.is_empty();
    CitationReport {
        reference_count,
        cited,
        invalid,
        uncited,
        supported: Vec::new(),
        unsupported: Vec::new(),
        content_checked: false,
        verified,
    }
}

/// Range check plus a lexical-overlap hint against the cited chunk texts.
///
/// `chunks` maps a reference number to the chunk text that reference stands
/// for. A cited reference is `supported` when at least one answer sentence
/// citing it shares a long content word (five-character prefix) or a number
/// with its chunk, and `unsupported` when it does not. References without a
/// supplied chunk are neither; `content_checked` is true only when at least one
/// cited reference had text.
///
/// This is deliberately weak and language-agnostic: a shared prefix catches
/// inflection without a dictionary, but it cannot detect a correct paraphrase
/// or a contradiction. It is a warning for a human, not a verdict.
#[must_use]
pub fn verify_citations_with_content(
    text: &str,
    reference_count: usize,
    chunks: &[(usize, &str)],
) -> CitationReport {
    let mut report = verify_citations(text, reference_count);
    if chunks.is_empty() || report.cited.is_empty() {
        return report;
    }
    let available: std::collections::BTreeMap<usize, &str> = chunks
        .iter()
        .filter(|(number, _)| *number >= 1 && *number <= reference_count)
        .map(|(number, content)| (*number, *content))
        .collect();
    let sentences = split_sentences(text);
    let mut supported = BTreeSet::new();
    let mut unsupported = BTreeSet::new();
    let mut checked = false;
    for number in &report.cited {
        let Some(content) = available.get(number) else {
            continue;
        };
        checked = true;
        let chunk_tokens = content_tokens(content);
        let hit = sentences.iter().any(|sentence| {
            collect_numbers(sentence).contains(number)
                && !content_tokens(sentence).is_disjoint(&chunk_tokens)
        });
        if hit {
            supported.insert(*number);
        } else {
            unsupported.insert(*number);
        }
    }
    report.supported = supported.into_iter().collect();
    report.unsupported = unsupported.into_iter().collect();
    report.content_checked = checked;
    report
}

/// Pairs `(reference, sentence)` where the sentence cites an available chunk.
///
/// A pair is emitted once per sentence and reference, in sentence order. The
/// chunk text must be supplied for the reference, otherwise the pair cannot be
/// judged and is skipped. This is the input of the optional LLM fact-check.
#[must_use]
pub fn cited_sentences(text: &str, chunks: &[(usize, &str)]) -> Vec<(usize, String)> {
    let available: std::collections::BTreeMap<usize, &str> = chunks
        .iter()
        .filter(|(number, _)| *number >= 1)
        .map(|(number, content)| (*number, *content))
        .collect();
    if available.is_empty() {
        return Vec::new();
    }
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for sentence in split_sentences(text) {
        for number in collect_numbers(sentence) {
            if available.contains_key(&number) && seen.insert((number, sentence.to_string())) {
                out.push((number, sentence.to_string()));
            }
        }
    }
    out
}

/// Splits an answer into sentences on `.`, `!`, `?`, `;` and line breaks.
///
/// A citation usually sits at the end of the sentence it supports, so the
/// closing punctuation is included in the sentence text.
fn split_sentences(text: &str) -> Vec<&str> {
    let mut sentences = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0;
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if matches!(byte, b'.' | b'!' | b'?' | b';' | b'\n') {
            let end = index + 1;
            if !text[start..end].trim().is_empty() {
                sentences.push(&text[start..end]);
            }
            start = end;
        }
        index += 1;
    }
    if start < text.len() && !text[start..].trim().is_empty() {
        sentences.push(&text[start..]);
    }
    if sentences.is_empty() {
        sentences.push(text);
    }
    sentences
}

const MIN_PREFIX: usize = 5;

/// Long content words (five-character prefixes) and numbers of three digits.
fn content_tokens(text: &str) -> HashSet<String> {
    let mut tokens = HashSet::new();
    for word in text.to_lowercase().split(|ch: char| !ch.is_alphanumeric()) {
        if word.is_empty() {
            continue;
        }
        if word.chars().all(|ch| ch.is_ascii_digit()) {
            if word.len() >= 3 {
                tokens.insert(word.to_string());
            }
            continue;
        }
        let length = word.chars().count();
        if length < MIN_PREFIX {
            continue;
        }
        let prefix: String = word.chars().take(MIN_PREFIX).collect();
        if !STOPWORD_PREFIXES.contains(&prefix.as_str()) {
            tokens.insert(prefix);
        }
    }
    tokens
}

/// Frequent function words whose five-character prefixes carry no evidence.
/// Content stems that happen to be short (`debtor`, `liability`, `claim`) are
/// deliberately absent: they are exactly the words that make a citation
/// support plausible.
const STOPWORD_PREFIXES: &[&str] = &[
    "котор",
    "этого",
    "также",
    "может",
    "после",
    "перед",
    "между",
    "через",
    "тольк",
    "такой",
    "такие",
    "своих",
    "своег",
    "будет",
    "будут",
    "являе",
    "данны",
    "однак",
    "более",
    "менее",
    "какие",
    "подтв",
    "сообщ",
    "необх",
    "возмо",
    "позво",
    "which",
    "there",
    "their",
    "about",
    "would",
    "could",
    "shoul",
    "these",
    "those",
    "where",
    "after",
    "befor",
    "other",
    "being",
    "betwe",
    "withi",
    "while",
    "becau",
    "howev",
    "accor",
    "witho",
    "again",
    "durin",
    "throu",
];

/// Parses every valid citation group in `text`.
fn collect_numbers(text: &str) -> BTreeSet<usize> {
    let mut numbers = BTreeSet::new();
    let bytes = text.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] != b'[' {
            index += 1;
            continue;
        }
        let start = index + 1;
        let mut end = start;
        while end < bytes.len() && bytes[end] != b']' && end - start <= 64 {
            end += 1;
        }
        if end >= bytes.len() || bytes[end] != b']' {
            index = start;
            continue;
        }
        if let Some(parsed) = parse_group(&text[start..end]) {
            numbers.extend(parsed);
        }
        index = end + 1;
    }
    numbers
}

/// Parse the inside of one bracket group; `None` means "not a citation".
fn parse_group(group: &str) -> Option<Vec<usize>> {
    let mut numbers = Vec::new();
    for part in group.split([',', ';']) {
        let part = part.trim();
        if part.is_empty() {
            return None;
        }
        if let Some((from, to)) = split_range(part) {
            let from = parse_number(from)?;
            let to = parse_number(to)?;
            if from > to || to - from > 64 {
                return None;
            }
            numbers.extend(from..=to);
        } else {
            numbers.push(parse_number(part)?);
        }
    }
    Some(numbers)
}

fn split_range(part: &str) -> Option<(&str, &str)> {
    let position = part
        .char_indices()
        .find(|(_, ch)| matches!(ch, '-' | '\u{2013}' | '\u{2014}'))?;
    let (from, rest) = part.split_at(position.0);
    let to = &rest[position.1.len_utf8()..];
    Some((from, to))
}

fn parse_number(part: &str) -> Option<usize> {
    let part = part.trim();
    if part.is_empty() || !part.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    part.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_and_grouped_citations_are_collected() {
        let report = verify_citations("факт [1], другой [2, 3] и [3;4]", 4);
        assert_eq!(report.cited, vec![1, 2, 3, 4]);
        assert!(report.invalid.is_empty());
        assert!(report.uncited.is_empty());
        assert!(report.verified);
    }

    #[test]
    fn ranges_expand_and_report_uncited() {
        let report = verify_citations("см. [1-3]", 5);
        assert_eq!(report.cited, vec![1, 2, 3]);
        assert_eq!(report.uncited, vec![4, 5]);
        assert!(report.verified);
    }

    #[test]
    fn out_of_range_citations_are_reported_not_dropped() {
        let report = verify_citations("ответ [2] и [9]", 3);
        assert_eq!(report.cited, vec![2]);
        assert_eq!(report.invalid, vec![9]);
        assert_eq!(report.uncited, vec![1, 3]);
        assert!(!report.verified);
    }

    #[test]
    fn prose_brackets_and_missing_citations_are_not_invalid() {
        let report = verify_citations("фрагмент [прим. 1] без ссылки", 2);
        assert!(report.cited.is_empty());
        assert!(report.invalid.is_empty());
        assert_eq!(report.uncited, vec![1, 2]);
        assert!(!report.verified);
        assert!(!verify_citations("[1]", 0).verified);
    }

    #[test]
    fn content_check_confirms_a_shared_word_with_inflection() {
        let report = verify_citations_with_content(
            "Суд взыскал неустойку по договору [1].",
            1,
            &[(1, "Должник обязан уплатить неустойку за просрочку.")],
        );
        assert!(report.content_checked);
        assert_eq!(report.supported, vec![1]);
        assert!(report.unsupported.is_empty());
        assert!(report.verified);
    }

    #[test]
    fn content_check_reports_a_citation_without_overlap() {
        let report = verify_citations_with_content(
            "Погода была солнечной [1].",
            1,
            &[(1, "Должник обязан уплатить неустойку.")],
        );
        assert!(report.content_checked);
        assert!(report.supported.is_empty());
        assert_eq!(report.unsupported, vec![1]);
        assert!(report.verified, "range is still valid");
    }

    #[test]
    fn content_check_separates_supported_from_unsupported() {
        let report = verify_citations_with_content(
            "Должник нарушил обязательство [1]. Погода была солнечной [2].",
            2,
            &[
                (1, "Должник не исполнил обязательство."),
                (2, "Суд взыскал неустойку."),
            ],
        );
        assert_eq!(report.supported, vec![1]);
        assert_eq!(report.unsupported, vec![2]);
    }

    #[test]
    fn content_check_accepts_a_shared_number() {
        let report = verify_citations_with_content(
            "Применяется статья 395 [1].",
            1,
            &[(1, "Ответственность по статье 395 ГК РФ.")],
        );
        assert_eq!(report.supported, vec![1]);
    }

    #[test]
    fn content_check_is_skipped_without_chunk_texts() {
        let report = verify_citations_with_content("факт [1]", 1, &[]);
        assert!(!report.content_checked);
        assert!(report.supported.is_empty());
        assert!(report.unsupported.is_empty());
    }
}
