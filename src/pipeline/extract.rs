//! Rule-based entity and relation extraction for the offline pipeline.
//!
//! There is no LLM in this build, so extraction is deterministic and local:
//!
//! - legal references from [`crate::legal`] become `legal_reference` entities;
//! - quoted names (`«…»`, `"…"`) become organizations or documents;
//! - runs of capitalised words become concepts, persons or organizations;
//! - two entities in one sentence produce a relation whose description is the
//!   sentence itself.
//!
//! This is intentionally conservative. A missed entity is a weaker graph, but
//! an invented one is a false fact in retrieval, and the layer is documented as
//! rule-based everywhere it is exposed (`extraction: "rules"`).

use std::collections::{HashMap, HashSet};

use once_cell::sync::Lazy;

use crate::entity::normalize_entity_name;
use crate::legal::{extract_refs, RefKind};
use crate::ru_text::split_sentences;
use crate::surname::is_surname_like;
use crate::text::Doc;

const MAX_ENTITIES: usize = 32;
const MAX_RELATIONS: usize = 64;
const MAX_RUN_WORDS: usize = 5;
const MAX_PAIRS_PER_SENTENCE: usize = 28;
const DESCRIPTION_CHARS: usize = 240;

/// One extracted entity candidate, before it is attached to a chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateEntity {
    /// Normalised display name.
    pub name: String,
    /// Coarse type (`person`, `organization`, `document`, `legal_reference`, `concept`).
    pub entity_type: String,
    /// Sentence that mentions it.
    pub description: String,
}

/// One extracted relation candidate between two entity names.
#[derive(Clone, Debug, PartialEq)]
pub struct CandidateRelation {
    /// First endpoint (lexicographically smaller for stable storage).
    pub src: String,
    /// Second endpoint.
    pub tgt: String,
    /// Sentence that mentions both.
    pub description: String,
    /// Comma-separated keywords supplied by an LLM, empty for rule extraction.
    pub keywords: String,
    /// Co-occurrence count inside the chunk.
    pub weight: f64,
}

/// Everything extracted from one chunk.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChunkExtraction {
    /// Entities in first-mention order.
    pub entities: Vec<CandidateEntity>,
    /// Relations in first-mention order.
    pub relations: Vec<CandidateRelation>,
}

/// Extract entities and relations from one chunk.
///
/// `code` is the document's default legal code and is passed to
/// [`extract_refs`], so `ст. 395` in a Civil Code document becomes
/// `ст. 395 ГК РФ` in the graph as well.
pub fn extract_chunk(text: &str, code: Option<&str>) -> ChunkExtraction {
    let doc = Doc::new(text);
    let mut entities: Vec<CandidateEntity> = Vec::new();
    let mut by_name: HashMap<String, usize> = HashMap::new();
    let mut relations: Vec<CandidateRelation> = Vec::new();
    let mut relation_positions: HashMap<(String, String), usize> = HashMap::new();

    for sentence in split_sentences(&doc) {
        let sentence_text = doc.string(sentence.start, sentence.end);
        let description = truncate_chars(sentence_text.trim(), DESCRIPTION_CHARS);
        let mut local: Vec<String> = Vec::new();

        for name in sentence_names(&sentence_text, code) {
            let key = name_key(&name);
            if key.is_empty() {
                continue;
            }
            if !by_name.contains_key(&key) {
                if entities.len() >= MAX_ENTITIES {
                    continue;
                }
                let entity_type = classify(&name);
                by_name.insert(key.clone(), entities.len());
                entities.push(CandidateEntity {
                    name: name.clone(),
                    entity_type: entity_type.to_string(),
                    description: description.clone(),
                });
            }
            if by_name.contains_key(&key) && !local.iter().any(|existing| name_key(existing) == key)
            {
                local.push(name);
            }
        }

        let pairs = local.len().saturating_mul(local.len().saturating_sub(1)) / 2;
        if local.len() < 2 || pairs == 0 {
            continue;
        }
        let mut created = 0usize;
        for left in 0..local.len() {
            for right in (left + 1)..local.len() {
                if created >= MAX_PAIRS_PER_SENTENCE {
                    break;
                }
                let (src, tgt) = crate::retrieval::pair_key(&local[left], &local[right]);
                if src == tgt {
                    continue;
                }
                let left_type = by_name
                    .get(&name_key(&local[left]))
                    .map(|&index| entities[index].entity_type.as_str())
                    .unwrap_or("concept");
                let right_type = by_name
                    .get(&name_key(&local[right]))
                    .map(|&index| entities[index].entity_type.as_str())
                    .unwrap_or("concept");
                if left_type == "legal_reference" && right_type == "legal_reference" {
                    // An article and its code co-occur in every citation; a
                    // graph edge between them carries no evidence.
                    continue;
                }
                if let Some(&position) = relation_positions.get(&(src.clone(), tgt.clone())) {
                    relations[position].weight += 1.0;
                    created += 1;
                    continue;
                }
                if relations.len() >= MAX_RELATIONS {
                    continue;
                }
                relation_positions.insert((src.clone(), tgt.clone()), relations.len());
                relations.push(CandidateRelation {
                    src,
                    tgt,
                    description: description.clone(),
                    keywords: String::new(),
                    weight: 1.0,
                });
                created += 1;
            }
        }
    }

    ChunkExtraction {
        entities,
        relations,
    }
}

fn sentence_names(sentence: &str, code: Option<&str>) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    for reference in extract_refs(sentence, code) {
        let raw = reference.raw.trim();
        if raw.is_empty() {
            continue;
        }
        let name = clean(raw);
        if name.is_empty() {
            continue;
        }
        let key = name_key(&name);
        if seen.insert(key) {
            out.push(name);
        }
    }

    let mut quoted_inner: HashSet<String> = HashSet::new();
    for (display, inner) in quoted_names(sentence) {
        let name = clean(&display);
        if name.is_empty() {
            continue;
        }
        quoted_inner.insert(name_key(&inner));
        let key = name_key(&name);
        if seen.insert(key) {
            out.push(name);
        }
    }

    for run in capitalised_runs(sentence) {
        let name = clean(&run);
        if name.is_empty() {
            continue;
        }
        if quoted_inner.contains(&name_key(&name)) {
            // The same word was already captured as the inner part of a quoted
            // name; a bare duplicate creates a second node and duplicate edges.
            continue;
        }
        let key = name_key(&name);
        if seen.insert(key) {
            out.push(name);
        }
    }

    out
}

fn clean(raw: &str) -> String {
    normalize_entity_name(raw.trim(), true)
}

/// Case- and quote-insensitive dedup key: `ООО «Ромашка»` and `ООО Ромашка`
/// are one organization.
fn name_key(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.to_lowercase().chars() {
        if matches!(c, '«' | '»' | '"' | '“' | '”' | '„' | '‟') {
            continue;
        }
        out.push(c);
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn classify(name: &str) -> &'static str {
    let lower = name.to_lowercase();
    let first = lower.split_whitespace().next().unwrap_or("");
    if lower.starts_with("ст.")
        || lower.starts_with("ст ")
        || lower.starts_with("ч.")
        || lower.starts_with("п.")
        || lower.contains("№")
        || lower.starts_with("дело ")
        || (matches!(
            first,
            "гк" | "тк"
                | "нк"
                | "ук"
                | "гпк"
                | "апк"
                | "жк"
                | "ск"
                | "коап"
                | "бк"
                | "зк"
                | "лк"
                | "грк"
        ) && lower.contains("рф"))
    {
        return "legal_reference";
    }
    if lower.starts_with("ооо")
        || lower.starts_with("ао ")
        || lower.starts_with("пао")
        || lower.starts_with("зао")
        || lower.starts_with("оао")
        || lower.starts_with("ип ")
        || lower.contains("компания")
        || lower.contains("организация")
    {
        return "organization";
    }
    if lower.contains("закон")
        || lower.contains("кодекс")
        || lower.contains("постановление")
        || lower.contains("приказ")
        || lower.contains("договор")
        || lower.contains("конституция")
    {
        return "document";
    }
    let words: Vec<&str> = name.split_whitespace().collect();
    if words.len() == 1 && is_surname_like(name) {
        return "person";
    }
    "concept"
}

/// Quoted spans, keeping an organization prefix (`ООО «Ромашка»`).
///
/// Returns `(display_name, inner_text)`; the inner text is used to suppress a
/// bare capitalised duplicate of the same name.
fn quoted_names(sentence: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (open, close) in [('«', '»'), ('„', '“'), ('"', '"'), ('“', '”')] {
        let mut rest = sentence;
        while let Some(start) = rest.find(open) {
            let before = &rest[..start];
            let after = &rest[start + open.len_utf8()..];
            let Some(end) = after.find(close) else {
                break;
            };
            let inner = after[..end].trim();
            if inner.chars().count() >= 2 && inner.chars().count() <= 160 {
                let prefix = organization_prefix(before);
                if let Some(prefix) = prefix {
                    out.push((format!("{prefix} «{inner}»"), inner.to_string()));
                } else {
                    out.push((inner.to_string(), inner.to_string()));
                }
            }
            rest = &after[end + close.len_utf8()..];
        }
    }
    out
}

fn organization_prefix(before: &str) -> Option<&str> {
    let word = before.split_whitespace().last()?;
    is_organization_prefix(word).then_some(word)
}

#[derive(Clone, Copy)]
struct Word<'a> {
    start: usize,
    end: usize,
    text: &'a str,
    capitalized: bool,
}

fn capitalised_runs(sentence: &str) -> Vec<String> {
    let words = words(sentence);
    let mut out = Vec::new();
    let mut index = 0usize;
    while index < words.len() {
        let word = words[index];
        if !word.capitalized {
            index += 1;
            continue;
        }
        if is_organization_prefix(word.text) {
            // "ООО Ромашка" is an organization only when the next word follows
            // immediately; an isolated prefix is not an entity.
            if index + 1 < words.len()
                && words[index + 1].capitalized
                && joins(sentence, word.end, words[index + 1].start)
            {
                out.push(sentence[word.start..words[index + 1].end].to_string());
                index += 2;
                continue;
            }
            index += 1;
            continue;
        }
        if is_single_stopword(word.text) {
            index += 1;
            continue;
        }
        let start = word.start;
        let mut end = word.end;
        let mut next = index + 1;
        let mut taken = 1usize;
        while next < words.len() && taken < MAX_RUN_WORDS {
            let candidate = words[next];
            if !joins(sentence, end, candidate.start) {
                break;
            }
            if is_organization_prefix(candidate.text) {
                // A prefix in the middle ("Должник ООО Ромашка") starts a new
                // candidate instead of gluing the role and the company together.
                break;
            }
            if candidate.capitalized && !is_single_stopword(candidate.text) {
                end = candidate.end;
                next += 1;
                taken += 1;
                continue;
            }
            // A short lowercase connector is part of a name only when a
            // capitalised word follows it: "Министерство внутренних дел" still
            // yields "Министерство", but "Суд и Прокуратура" does not swallow
            // the conjunction.
            if is_connector(candidate.text)
                && next + 1 < words.len()
                && words[next + 1].capitalized
                && joins(sentence, candidate.end, words[next + 1].start)
            {
                end = words[next + 1].end;
                next += 2;
                taken += 2;
                continue;
            }
            break;
        }
        out.push(sentence[start..end].to_string());
        index = next.max(index + 1);
    }
    out
}

/// True when the two words are separated only by whitespace.
fn joins(sentence: &str, left_end: usize, right_start: usize) -> bool {
    sentence[left_end..right_start]
        .chars()
        .all(char::is_whitespace)
}

fn is_organization_prefix(word: &str) -> bool {
    matches!(
        word.to_lowercase().as_str(),
        "ооо" | "ао" | "пао" | "зао" | "оао" | "ип" | "нко" | "фонд"
    )
}

fn words(sentence: &str) -> Vec<Word<'_>> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (offset, c) in sentence.char_indices() {
        if c.is_alphanumeric() || c == '-' || c == '_' {
            start.get_or_insert(offset);
        } else if let Some(begin) = start.take() {
            out.push(word(sentence, begin, offset));
        }
    }
    if let Some(begin) = start {
        out.push(word(sentence, begin, sentence.len()));
    }
    out
}

fn word(sentence: &str, start: usize, end: usize) -> Word<'_> {
    let text = &sentence[start..end];
    let alphabetic = text.chars().any(char::is_alphabetic);
    let capitalized = alphabetic && text.chars().next().is_some_and(char::is_uppercase);
    Word {
        start,
        end,
        text,
        capitalized,
    }
}

fn is_connector(word: &str) -> bool {
    matches!(
        word.to_lowercase().as_str(),
        "и" | "по" | "для" | "в" | "на" | "от" | "до" | "с" | "при" | "о" | "об" | "де"
    )
}

static STOPWORDS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    [
        // Function words and sentence starters.
        "в",
        "во",
        "на",
        "по",
        "с",
        "со",
        "и",
        "а",
        "но",
        "или",
        "для",
        "от",
        "до",
        "при",
        "о",
        "об",
        "как",
        "что",
        "это",
        "этот",
        "эта",
        "эти",
        "если",
        "когда",
        "также",
        "таким",
        "такой",
        "настоящий",
        "настоящего",
        "настоящей",
        "статья",
        "статьи",
        "статье",
        "часть",
        "части",
        "пункт",
        "пункта",
        "глава",
        "раздел",
        "суд",
        "истец",
        "ответчик",
        "договор",
        "закон",
        "кодекс",
        "федеральный",
        // English function words.
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "if",
        "when",
        "in",
        "on",
        "for",
        "and",
        "or",
        "but",
        "however",
        "it",
        "he",
        "she",
        "they",
        "we",
        "you",
        "i",
    ]
    .into_iter()
    .collect()
});

fn is_single_stopword(word: &str) -> bool {
    STOPWORDS.contains(word.to_lowercase().as_str())
}

fn truncate_chars(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_string();
    }
    let mut out: String = text.chars().take(limit).collect();
    out.push('…');
    out
}

/// Entity type assigned to a normalised name (also used by graph edits).
pub fn type_for(name: &str) -> &'static str {
    classify(name)
}

/// Kind label of a legal reference, exposed for tests and diagnostics.
pub fn reference_kind(reference: &crate::legal::Reference) -> &'static str {
    match reference.kind {
        RefKind::Article
        | RefKind::Paragraph
        | RefKind::Subparagraph
        | RefKind::Part
        | RefKind::Law
        | RefKind::Case
        | RefKind::Sku
        | RefKind::Edition
        | RefKind::SubordinateAct
        | RefKind::Standard
        | RefKind::CourtAct => "legal_reference",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_names_and_legal_references() {
        let text = "Должник ООО «Ромашка» не исполнил обязательство. \
                    Суд применил ст. 395 ГК РФ и взыскал долг.";
        let extraction = extract_chunk(text, Some("gk_rf"));
        let names: Vec<&str> = extraction
            .entities
            .iter()
            .map(|entity| entity.name.as_str())
            .collect();
        assert!(
            names.iter().any(|name| name.contains("Ромашка")),
            "{names:?}"
        );
        assert!(names.iter().any(|name| name.contains("395")), "{names:?}");
        assert!(!extraction.relations.is_empty());
        assert!(extraction
            .entities
            .iter()
            .any(|entity| entity.entity_type == "organization"));
    }

    #[test]
    fn sentence_start_stopwords_are_not_entities() {
        let extraction = extract_chunk("Статья устанавливает порядок. Суд принял решение.", None);
        let names: Vec<&str> = extraction
            .entities
            .iter()
            .map(|entity| entity.name.as_str())
            .collect();
        assert!(!names.iter().any(|name| name.eq_ignore_ascii_case("статья")));
        assert!(!names.iter().any(|name| name.eq_ignore_ascii_case("суд")));
    }

    #[test]
    fn relations_are_sorted_and_counted() {
        let extraction = extract_chunk(
            "Иванов передал ООО «Ромашка» товар. Иванов потребовал оплату.",
            None,
        );
        assert!(!extraction.relations.is_empty());
        for relation in &extraction.relations {
            assert!(relation.src <= relation.tgt);
        }
        assert!(extraction
            .relations
            .iter()
            .any(|relation| relation.weight >= 1.0));
    }
}
