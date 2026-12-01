//! Legal identifiers: references, case numbers, SKUs and surnames.
//!
//! A general-purpose tokenizer destroys exactly the tokens that carry the most
//! signal in legal text. `ст. 395` becomes `ст` and `395`, `№ 14-ФЗ` becomes
//! `14` and `фз`, and `ГК РФ` never meets `Гражданский кодекс Российской
//! Федерации`. This module extracts those identifiers as whole terms, resolves
//! the code they belong to, and folds code names into one canonical term.
//!
//! # Terms
//!
//! | Source | Terms |
//! |---|---|
//! | `ст. 395 ГК РФ` | `art_395`, `gk_rf_395`, `gk_rf` |
//! | `п. 2 ч. 1 ст. 78 ТК РФ` | `art_78`, `tk_rf_78`, `tk_rf_78_ch1`, `tk_rf_78_p2` |
//! | `№ 14-ФЗ` | `fz_14` |
//! | `дело № А40-123456/2023` | `case_a40_123456_2023` |
//! | `артикул A-123` | `sku_a_123` |
//! | `в редакции от 01.01.2024` | `ed_20240101` |
//! | `Постановление Правительства РФ № 123` | `act_123`, `pp_rf_123` |
//! | `ГОСТ 1234-2020` | `std_1234_2020`, `gost_1234_2020` |
//! | `постановление суда по делу № А40-1/2023` | `court_a40_1_2023` |
//! | `Иванов` / `Иванова` | `surname_иванов` |
//!
//! Terms are produced both generically (`art_395`) and with the code
//! (`gk_rf_395`), so a query with and without the code can meet at the generic
//! term while a code-specific query still prefers the right document.
//!
//! # What this module does not do
//!
//! It does not stem the free text. Surnames are a heuristic: a capitalised word
//! with a surname-like ending, minus a stop list of capitalised legal terms.
//! The heuristic is deliberately conservative and documented as such.
//!
//! Edition windows and the query thesaurus live in [`crate::edition`].

use once_cell::sync::Lazy;
use regex::Regex;

use crate::edition::Date;
use crate::surname::surname_terms;

/// Kind of a legal reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RefKind {
    /// `ст. 395`, `статья 395.1`.
    Article,
    /// `п. 2`, `пункт 2`.
    Paragraph,
    /// `подп. «а»`, `подпункт а`.
    Subparagraph,
    /// `ч. 1`, `часть 1`.
    Part,
    /// `№ 14-ФЗ`.
    Law,
    /// `дело № А40-123456/2023`.
    Case,
    /// `артикул A-123`, `арт. 42`.
    Sku,
    /// `в редакции от 01.01.2024`.
    Edition,
    /// `Постановление Правительства РФ № 123`, `Указ Президента РФ № 45`,
    /// `приказ Минфина России № 10н`.
    SubordinateAct,
    /// `ГОСТ 1234-2020`, `СНиП 2.01.07-85`, `СП 20.13330.2016`.
    Standard,
    /// `определение Арбитражного суда ... по делу № А40-...`,
    /// `постановление суда апелляционной инстанции`.
    CourtAct,
}

impl RefKind {
    /// Lowercase name used in JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            RefKind::Article => "article",
            RefKind::Paragraph => "paragraph",
            RefKind::Subparagraph => "subparagraph",
            RefKind::Part => "part",
            RefKind::Law => "law",
            RefKind::Case => "case",
            RefKind::Sku => "sku",
            RefKind::Edition => "edition",
            RefKind::SubordinateAct => "subordinate_act",
            RefKind::Standard => "standard",
            RefKind::CourtAct => "court_act",
        }
    }
}

/// One extracted reference with its keyword-field terms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reference {
    /// Reference kind.
    pub kind: RefKind,
    /// Number as written (`395`, `1.1`, `а`, `14`, `А40-123456/2023`).
    pub number: String,
    /// Code alias resolved from context or from the document default; for
    /// subordinate and court acts this is the issuer or instance alias.
    pub code: Option<String>,
    /// Start offset in characters.
    pub start: usize,
    /// End offset in characters.
    pub end: usize,
    /// Matched source text.
    pub raw: String,
    /// Keyword terms, generic and code-qualified.
    pub terms: Vec<String>,
}

/// Code aliases understood by [`extract_refs`].
///
/// Every pattern is anchored on word boundaries and case-insensitive. Only
/// unambiguous abbreviations are listed: `ВК` is both the Air and the Water
/// code, so it is intentionally absent and the full names are used instead.
const CODES: &[(&str, &str)] = &[
    ("gk_rf", r"(?i)\bгк\s*рф\b|гражданск\w*\s+кодекс\w*"),
    ("tk_rf", r"(?i)\bтк\s*рф\b|трудов\w*\s+кодекс\w*"),
    ("nk_rf", r"(?i)\bнк\s*рф\b|налогов\w*\s+кодекс\w*"),
    ("uk_rf", r"(?i)\bук\s*рф\b|уголовн\w*\s+кодекс\w*"),
    (
        "gpk_rf",
        r"(?i)\bгпк\s*рф\b|гражданск\w*\s+процессуальн\w*\s+кодекс\w*",
    ),
    (
        "apk_rf",
        r"(?i)\bапк\s*рф\b|арбитражн\w*\s+процессуальн\w*\s+кодекс\w*",
    ),
    ("zhk_rf", r"(?i)\bжк\s*рф\b|жилищн\w*\s+кодекс\w*"),
    ("sk_rf", r"(?i)\bск\s*рф\b|семейн\w*\s+кодекс\w*"),
    (
        "koap_rf",
        r"(?i)\bкоап\s*рф\b|кодекс\w*\s+об\s+административн\w*\s+правонарушени\w*",
    ),
    ("bk_rf", r"(?i)\bбк\s*рф\b|бюджетн\w*\s+кодекс\w*"),
    ("zk_rf", r"(?i)\bзк\s*рф\b|земельн\w*\s+кодекс\w*"),
    ("lk_rf", r"(?i)\bлк\s*рф\b|лесн\w*\s+кодекс\w*"),
    ("grk_rf", r"(?i)\bгрк\s*рф\b|градостроительн\w*\s+кодекс\w*"),
    (
        "konst_rf",
        r"(?i)конституци\w*\s+(?:рф|российск\w*\s+федерации)",
    ),
    (
        "pp_rf",
        r"(?i)\bправительств\w*\s+(?:рф|российск\w*\s+федерации)",
    ),
    (
        "up_rf",
        r"(?i)\bуказ\w*\s+президент\w*|\bпрезидент\w*\s+(?:рф|российск\w*\s+федерации)",
    ),
    ("minfin", r"(?i)\bминфин\w*|\bминистерств\w*\s+финансов\w*"),
    ("minjust", r"(?i)\bмин\w*юст\w*|\bминистерств\w*\s+юстиции"),
    ("fns", r"(?i)\bфнс\b"),
    ("nalog", r"(?i)\bналогов\w*\s+служб\w*"),
    ("vs_rf", r"(?i)\bвс\s*рф\b|\bверховн\w*\s+суд\w*"),
    ("kas_sud", r"(?i)\bкассационн\w*\s+(?:инстанци\w*|суд\w*)"),
    ("apel_sud", r"(?i)\bапелляционн\w*\s+(?:инстанци\w*|суд\w*)"),
    ("arb_sud", r"(?i)\bарбитражн\w*\s+суд\w*"),
];

static CODE_PATTERNS: Lazy<Vec<(&'static str, Regex)>> = Lazy::new(|| {
    CODES
        .iter()
        .map(|(id, pattern)| (*id, Regex::new(pattern).expect("valid code pattern")))
        .collect()
});

/// Cheap first pass: does the text contain anything that can start a
/// reference or a code name?
///
/// The full scanners are 35 Unicode case-insensitive patterns and compiling them
/// costs more than scanning a small chunk. Most chunks of a non-legal corpus
/// contain none of the literals below, so one lowercase pass and a few
/// substring searches spare the whole set. A literal may produce a false
/// positive (any word ending in `ст`); that only costs compilation, never
/// correctness.
fn has_identifier_hint(text: &str) -> bool {
    const HINTS: &[&str] = &[
        "№",
        "стать",
        "пункт",
        "подп",
        "пп.",
        "част",
        "ч.",
        "п.",
        "дело",
        "артикул",
        "редакц",
        "ред.",
        "фз",
        "кодекс",
        "конституци",
        "постановл",
        "распоряж",
        "указ",
        "приказ",
        "письм",
        "гост",
        "снип",
        "сп ",
        "суд",
        "апелляц",
        "кассац",
        "определен",
        "решени",
        "арбитраж",
        "гк",
        "тк",
        "нк",
        "ук",
        "бк",
        "жк",
        "ск",
        "зк",
        "лк",
        "гпк",
        "апк",
        "коап",
        "грк",
        "ст",
    ];
    let lower = text.to_lowercase();
    HINTS.iter().any(|hint| lower.contains(hint))
}

/// Reference patterns, in `RefKind` order. One [`RegexSet`] pass decides whether
/// any of them occurs; a text with no references (the common case at indexing)
/// never runs the individual scanners.
const REF_SOURCES: &[(RefKind, &str)] = &[
    (
        RefKind::Article,
        r"(?i)(?:стать[яиюе][й]?\s+|\bст\.?\s*)(\d+(?:\.\d+)*)",
    ),
    (
        RefKind::Paragraph,
        r"(?i)(?:пункт[а-я]*\s+|\bп\.\s*)(\d+(?:\.\d+)*)",
    ),
    (
        RefKind::Subparagraph,
        r#"(?i)(?:подпункт[а-я]*\s+|\bподп\.\s*|\bпп\.\s*)[«"]?([а-яё])(?:[)»"]|\b)"#,
    ),
    (
        RefKind::Part,
        r"(?i)(?:част[ьию]\s+|\bч\.\s*)(\d+(?:\.\d+)*)",
    ),
    (RefKind::Law, r"(?i)(?:№\s*|номер\s+)?(\d+)\s*-\s*фз\b"),
    (
        RefKind::Case,
        r"(?i)(?:дело\s*№\s*|дело\s+|№\s*)([а-яёa-z]?\d[\p{L}\d-]*/\d{2,4})",
    ),
    (
        RefKind::Sku,
        r"(?i)артикул[а-я]*\s*[:№]?\s*([\p{L}\d][\p{L}\d_-]*)",
    ),
    (
        RefKind::Edition,
        r"(?i)(?:в\s+редакции|ред\.)\s+от\s+(\d{1,2}\.\d{1,2}\.\d{4})",
    ),
    (
        RefKind::SubordinateAct,
        r"(?i)(?:постановлени\w*\s+правительств\w*\s+(?:рф|российск\w*\s+федерации)|распоряжени\w*\s+правительств\w*\s+(?:рф|российск\w*\s+федерации)|указ\w*\s+президент\w*(?:\s+(?:рф|российск\w*\s+федерации))?|(?:приказ\w*|письм\w*)\s+(?:минфин\w*|мин\w*юст\w*|министерств\w*\s+(?:финансов|юстиции)\w*|фнс\b|федеральн\w*\s+налогов\w*\s+служб\w*|налогов\w*\s+служб\w*|министерств\w*\s+\p{L}+|ведомств\w*)(?:\s+(?:россии|рф))?)\s*(?:от\s+(?:\d{1,2}\.\d{1,2}\.\d{2,4}(?:\s*г\.?)?|\d{1,2}\s+[а-яё]+\s+\d{4}(?:\s*г\.?)?)\s*)?(?:№|n)\s*([\p{L}\d][\p{L}\d\-/]*)",
    ),
    (
        RefKind::Standard,
        r"(?i)\b(?:гост(?:\s+р)?|снип|сп)\s*(\d+(?:[.\-]\d+)*)",
    ),
    (
        RefKind::CourtAct,
        r"(?i)(?:(?:определени\w*|постановлени\w*|решени\w*)\s+(?:арбитражн\w*\s+)?суд\w*(?:\s+(?:апелляционн\w*|кассационн\w*|надзорн\w*)\s+инстанци\w*)?[^\n;]{0,120}?(?:дел[оау]?\s*)?№\s*([а-яёa-z]?\d[\p{L}\d-]*/\d{2,4})|(?:определени\w*|постановлени\w*|решени\w*)\s+(?:арбитражн\w*\s+)?суд\w*\s+(апелляционн\w*|кассационн\w*|надзорн\w*)\s+инстанци\w*)",
    ),
];

static REF_PATTERNS: Lazy<Vec<(RefKind, Regex)>> = Lazy::new(|| {
    REF_SOURCES
        .iter()
        .map(|(kind, pattern)| (*kind, Regex::new(pattern).expect("valid reference pattern")))
        .collect()
});

/// How far from a reference a code mention is still considered its context.
const CODE_WINDOW: usize = 64;
/// How far a part/paragraph may sit before the article it belongs to.
const HIERARCHY_GAP: usize = 48;

/// Aliases that qualify a subordinate act by the body that issued it.
const ACT_ISSUERS: &[&str] = &["pp_rf", "up_rf", "minfin", "minjust", "fns", "nalog"];
/// Aliases that qualify a court act by the court or instance.
const COURT_INSTANCES: &[&str] = &["vs_rf", "kas_sud", "apel_sud", "arb_sud"];

/// Map byte offsets to character offsets.
struct CharMap {
    starts: Vec<usize>,
}

impl CharMap {
    fn new(text: &str) -> Self {
        Self {
            starts: text.char_indices().map(|(i, _)| i).collect(),
        }
    }

    fn at(&self, byte: usize) -> usize {
        self.starts.partition_point(|&start| start < byte)
    }
}

/// Extract every legal reference and its keyword terms.
///
/// `default_code` is applied when no code is mentioned next to the reference;
/// it usually comes from the document front matter.
pub fn extract_refs(text: &str, default_code: Option<&str>) -> Vec<Reference> {
    extract_with_codes(text, default_code).0
}

/// Extract references and the canonical code ids found in the text.
///
/// One analysis pass feeds both the reference terms and the standalone code
/// terms; running the scanners twice was measurable at ingestion.
fn extract_with_codes(
    text: &str,
    default_code: Option<&str>,
) -> (Vec<Reference>, Vec<&'static str>) {
    let map = CharMap::new(text);
    if !has_identifier_hint(text) {
        return (Vec::new(), Vec::new());
    }
    let mut refs = Vec::new();
    for (kind, pattern) in REF_PATTERNS.iter() {
        collect(text, &map, pattern, *kind, &mut refs);
    }
    refs.sort_by_key(|reference| (reference.start, reference.end, reference.kind));

    let mentions = code_mentions(text, &map);

    // Only articles are code-scoped by the nearest mention. A federal-law
    // number, a case number, an SKU or an edition date must not inherit the
    // nearest code just because it happens to sit next to one inside the
    // 64-character window. Subordinate acts and court acts keep an issuer /
    // instance alias, but only from their own alias set and never from the
    // document default.
    for reference in &mut refs {
        reference.code = match reference.kind {
            RefKind::Article => nearest_code(&mentions, reference.start, reference.end)
                .map(str::to_string)
                .or_else(|| default_code.map(str::to_string)),
            RefKind::SubordinateAct => {
                nearest_code_in(&mentions, reference.start, reference.end, ACT_ISSUERS)
                    .map(str::to_string)
            }
            RefKind::CourtAct => {
                nearest_code_in(&mentions, reference.start, reference.end, COURT_INSTANCES)
                    .map(str::to_string)
            }
            _ => None,
        };
    }

    // A part/paragraph/subparagraph takes the code of the article it belongs to;
    // without an article, fall back to the nearest mention.
    for index in 0..refs.len() {
        let kind = refs[index].kind;
        if !matches!(
            kind,
            RefKind::Paragraph | RefKind::Subparagraph | RefKind::Part
        ) {
            continue;
        }
        let parent_code = refs[index]
            .parent_article(&refs)
            .and_then(|article| article.code.clone());
        refs[index].code = parent_code
            .or_else(|| {
                nearest_code(&mentions, refs[index].start, refs[index].end).map(str::to_string)
            })
            .or_else(|| default_code.map(str::to_string));
    }

    for index in 0..refs.len() {
        let parent = refs[index]
            .parent_article(&refs)
            .map(|article| (article.code.clone(), digits(&article.number)));
        let terms = build_terms(
            refs[index].kind,
            &refs[index].number,
            refs[index].code.as_deref(),
            &refs[index].raw,
            parent
                .as_ref()
                .map(|(code, art)| (code.as_deref(), art.as_str())),
        );
        refs[index].terms = terms;
    }
    let codes = mentions.iter().map(|&(_, _, id)| id).collect();
    (refs, codes)
}

impl Reference {
    fn parent_article<'a>(&self, refs: &'a [Reference]) -> Option<&'a Reference> {
        if self.kind == RefKind::Article {
            return None;
        }
        // Citations put the lower level first: `п. 2 ч. 1 ст. 78 ТК РФ`.
        // The article may also follow the paragraph (`ст. 78, п. 2`), so both
        // directions are tried, the following one first.
        if let Some(article) = refs.iter().find(|candidate| {
            candidate.kind == RefKind::Article
                && candidate.start >= self.end
                && candidate.start - self.end <= HIERARCHY_GAP
        }) {
            return Some(article);
        }
        refs.iter().rev().find(|candidate| {
            candidate.kind == RefKind::Article
                && candidate.end <= self.start
                && self.start - candidate.end <= HIERARCHY_GAP
        })
    }
}

fn collect(text: &str, map: &CharMap, pattern: &Regex, kind: RefKind, out: &mut Vec<Reference>) {
    for caps in pattern.captures_iter(text) {
        // Most scanners capture the number in group 1. The court-act scanner
        // has two branches (case number or instance), so take the first group
        // that actually matched.
        let Some(group) = caps.iter().skip(1).flatten().next() else {
            continue;
        };
        let full = caps
            .get(0)
            .expect("group 0 is always present when group 1 matched");
        out.push(Reference {
            kind,
            number: group.as_str().to_string(),
            code: None,
            start: map.at(full.start()),
            end: map.at(full.end()),
            raw: full.as_str().to_string(),
            terms: Vec::new(),
        });
    }
}

fn code_mentions(text: &str, map: &CharMap) -> Vec<(usize, usize, &'static str)> {
    let mut out = Vec::new();
    for (id, pattern) in CODE_PATTERNS.iter() {
        for found in pattern.find_iter(text) {
            out.push((map.at(found.start()), map.at(found.end()), *id));
        }
    }
    out.sort_by_key(|&(start, end, _)| (start, end));
    out
}

fn nearest_code(
    mentions: &[(usize, usize, &'static str)],
    start: usize,
    end: usize,
) -> Option<&'static str> {
    nearest_code_matching(mentions, start, end, |_| true)
}

fn nearest_code_in(
    mentions: &[(usize, usize, &'static str)],
    start: usize,
    end: usize,
    allowed: &[&str],
) -> Option<&'static str> {
    nearest_code_matching(mentions, start, end, |id| allowed.contains(&id))
}

fn nearest_code_matching(
    mentions: &[(usize, usize, &'static str)],
    start: usize,
    end: usize,
    accept: impl Fn(&'static str) -> bool,
) -> Option<&'static str> {
    let mut best: Option<(usize, &'static str)> = None;
    for &(mention_start, mention_end, id) in mentions {
        if !accept(id) {
            continue;
        }
        let distance = if mention_start >= end {
            mention_start - end
        } else if mention_end <= start {
            start.saturating_sub(mention_end)
        } else {
            0
        };
        if distance > CODE_WINDOW {
            continue;
        }
        if best.is_none_or(|(current, _)| distance < current) {
            best = Some((distance, id));
        }
    }
    best.map(|(_, id)| id)
}

fn build_terms(
    kind: RefKind,
    number: &str,
    code: Option<&str>,
    raw: &str,
    parent: Option<(Option<&str>, &str)>,
) -> Vec<String> {
    let mut terms = Vec::new();
    match kind {
        RefKind::Article => {
            let number = digits(number);
            terms.push(format!("art_{number}"));
            if let Some(code) = code {
                terms.push(format!("{code}_{number}"));
            }
        }
        RefKind::Paragraph => {
            let number = digits(number);
            terms.push(format!("p_{number}"));
            if let Some((parent_code, article)) = parent {
                let prefix = parent_code.unwrap_or("art");
                terms.push(format!("{prefix}_{article}_p{number}"));
            }
        }
        RefKind::Subparagraph => {
            let letter = letters(number);
            terms.push(format!("sub_{letter}"));
            if let Some((parent_code, article)) = parent {
                let prefix = parent_code.unwrap_or("art");
                terms.push(format!("{prefix}_{article}_sub{letter}"));
            }
        }
        RefKind::Part => {
            let number = digits(number);
            terms.push(format!("ch_{number}"));
            if let Some((parent_code, article)) = parent {
                let prefix = parent_code.unwrap_or("art");
                terms.push(format!("{prefix}_{article}_ch{number}"));
            }
        }
        RefKind::Law => terms.push(format!("fz_{}", digits(number))),
        RefKind::Case => terms.push(format!("case_{}", case_slug(number))),
        RefKind::Sku => terms.push(format!("sku_{}", case_slug(number))),
        RefKind::Edition => {
            let compact = Date::parse(number)
                .map(|date| date.compact().to_string())
                .unwrap_or_else(|_| slug(number));
            terms.push(format!("ed_{compact}"));
        }
        RefKind::SubordinateAct => {
            let number = slug(number);
            terms.push(format!("act_{number}"));
            if let Some(issuer) = code {
                terms.push(format!("{issuer}_{number}"));
            }
        }
        RefKind::Standard => {
            let number = slug(number);
            terms.push(format!("std_{number}"));
            terms.push(format!("{}_{number}", standard_family(raw)));
        }
        RefKind::CourtAct => {
            if number.contains('/') {
                let case = case_slug(number);
                terms.push(format!("court_{case}"));
                if let Some(instance) = code {
                    terms.push(format!("{instance}_{case}"));
                }
            } else {
                terms.push(format!("court_{}", court_tag(number)));
            }
        }
    }
    terms
}

fn standard_family(raw: &str) -> &'static str {
    let lower = raw.to_lowercase();
    if lower.contains("гост") {
        "gost"
    } else if lower.contains("снип") {
        "snip"
    } else {
        "sp"
    }
}

fn court_tag(number: &str) -> &'static str {
    let lower = number.to_lowercase();
    if lower.starts_with("апел") {
        "apel"
    } else if lower.starts_with("касс") {
        "kas"
    } else if lower.starts_with("надз") {
        "nadzor"
    } else {
        "act"
    }
}

fn digits(number: &str) -> String {
    number.replace('.', "_")
}

fn letters(number: &str) -> String {
    number
        .chars()
        .filter(|c| c.is_alphabetic())
        .flat_map(char::to_lowercase)
        .collect()
}

fn slug(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        if c.is_alphanumeric() {
            out.extend(c.to_lowercase());
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    out.trim_matches('_').to_string()
}

/// Case-number slug with non-ASCII homoglyphs folded to Latin.
///
/// Court numbers may use non-ASCII letters (`А40-123456/2023`) while people
/// often type the Latin lookalike (`A40-…`). Both must produce one
/// term, otherwise the exact-match channel silently misses half the queries.
fn case_slug(text: &str) -> String {
    let folded: String = text
        .to_lowercase()
        .chars()
        .map(|c| match c {
            'а' => 'a',
            'в' => 'b',
            'е' => 'e',
            'к' => 'k',
            'м' => 'm',
            'н' => 'h',
            'о' => 'o',
            'р' => 'p',
            'с' => 'c',
            'т' => 't',
            'у' => 'y',
            'х' => 'x',
            other => other,
        })
        .collect();
    slug(&folded)
}

/// All keyword-field terms for `text`.
///
/// The result is sorted and deduplicated so the index and JSON output do not
/// depend on scan order.
pub fn keyword_terms(text: &str, default_code: Option<&str>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let (refs, codes) = extract_with_codes(text, default_code);
    for code in codes {
        out.push(code.to_string());
    }
    for reference in refs {
        if let Some(code) = &reference.code {
            out.push(code.clone());
        }
        out.extend(reference.terms);
    }
    out.extend(surname_terms(text));
    out.sort();
    out.dedup();
    out
}
