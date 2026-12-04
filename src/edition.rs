//! Dates, edition windows and the query-thesaurus table.
//!
//! Legal corpora are versioned: the same work may have many editions, and their
//! text may directly contradict earlier ones (`подлежит` → `не подлежит`).
//! Mixing them in one index inflates `df`, deflates `idf`, and lets a superseded
//! wording win. [`DocumentMeta`] declares a validity window per edition and
//! [`resolve_windows`] closes the window of each edition at the start of the
//! next one, so a date-filtered search sees exactly one version of the work.
//!
//! # Front matter
//!
//! Documents opt in with a small YAML-like block at the top of the file:
//!
//! ```text
//! ---
//! work: gk_rf_395
//! edition: 2020-01-01
//! code: gk_rf
//! ---
//! Содержание редакции…
//! ```
//!
//! `valid_from`/`valid_to` declare an explicit window; `edition` is a shorthand
//! for `valid_from`. Without any metadata a document is always valid.
//!
//! # Thesaurus
//!
//! [`SynonymTable`] is the query-side expansion table used to bridge the
//! lexical gap (`уволить` ↔ `расторжение трудового договора`). It is data, not
//! logic: `canonical<TAB>variant` lines, normalized with
//! [`Normalizer::key`].

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{Error, Result};
use crate::normalize::Normalizer;

/// A calendar date packed as `YYYYMMDD`.
///
/// Ordering is chronological for every valid date, which is what the validity
/// filter needs. The packed form is also the suffix of an edition term
/// (`ed_20240101`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Date(u32);

impl Date {
    /// Stands for every date: a window is valid on it whatever its bounds, and
    /// a store is queried without a date filter (see [`Date::bound`]).
    pub const ALL: Date = Date(99_991_231);

    /// The date as a store filter: `None` for [`Date::ALL`].
    pub fn bound(self) -> Option<Date> {
        (self != Self::ALL).then_some(self)
    }

    /// Build a date, rejecting impossible values.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Message`] for month 0/13+ or a day outside the month.
    pub fn new(year: u32, month: u32, day: u32) -> Result<Self> {
        if !(1..=12).contains(&month) {
            return Err(Error::Message(format!("invalid month: {month}")));
        }
        if year == 0 || year > 9999 {
            return Err(Error::Message(format!("invalid year: {year}")));
        }
        let last = days_in_month(year, month);
        if day == 0 || day > last {
            return Err(Error::Message(format!(
                "invalid day {day} for {year:04}-{month:02}"
            )));
        }
        Ok(Self(year * 10_000 + month * 100 + day))
    }

    /// Parse `YYYY-MM-DD` or `DD.MM.YYYY`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Message`] when neither form matches or the date is
    /// impossible.
    pub fn parse(text: &str) -> Result<Self> {
        let text = text.trim();
        let parts: Vec<&str> = if text.contains('-') {
            text.split('-').collect()
        } else if text.contains('.') {
            let mut parts: Vec<&str> = text.split('.').collect();
            if parts.len() == 3 {
                parts.swap(0, 2);
            }
            parts
        } else {
            return Err(Error::Message(format!("not a date: {text:?}")));
        };
        if parts.len() != 3 {
            return Err(Error::Message(format!("not a date: {text:?}")));
        }
        let year = parse_number(parts[0], "year")?;
        let month = parse_number(parts[1], "month")?;
        let day = parse_number(parts[2], "day")?;
        Self::new(year, month, day)
    }

    /// Year component.
    pub fn year(self) -> u32 {
        self.0 / 10_000
    }

    /// Month component, `1..=12`.
    pub fn month(self) -> u32 {
        (self.0 / 100) % 100
    }

    /// Day component, `1..=31`.
    pub fn day(self) -> u32 {
        self.0 % 100
    }

    /// Packed `YYYYMMDD` value.
    pub fn compact(self) -> u32 {
        self.0
    }

    /// Today's UTC date (no time-zone database).
    pub fn today() -> Self {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let (y, m, d) = civil_from_days((secs / 86_400) as i64);
        Self::new(y as u32, m, d).unwrap_or(Self(19_700_101))
    }
}

impl fmt::Display for Date {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:04}-{:02}-{:02}",
            self.year(),
            self.month(),
            self.day()
        )
    }
}

impl serde::Serialize for Date {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> serde::Deserialize<'de> for Date {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct DateVisitor;

        impl serde::de::Visitor<'_> for DateVisitor {
            type Value = Date;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a date string (YYYY-MM-DD or DD.MM.YYYY) or YYYYMMDD")
            }

            fn visit_str<E: serde::de::Error>(
                self,
                value: &str,
            ) -> std::result::Result<Self::Value, E> {
                Date::parse(value).map_err(E::custom)
            }

            fn visit_u64<E: serde::de::Error>(
                self,
                value: u64,
            ) -> std::result::Result<Self::Value, E> {
                let value =
                    u32::try_from(value).map_err(|_| E::custom("date integer is out of range"))?;
                let year = value / 10_000;
                let month = (value / 100) % 100;
                let day = value % 100;
                Date::new(year, month, day).map_err(E::custom)
            }
        }

        deserializer.deserialize_any(DateVisitor)
    }
}

fn parse_number(text: &str, what: &str) -> Result<u32> {
    text.parse::<u32>()
        .map_err(|_| Error::Message(format!("invalid {what}: {text:?}")))
}

fn days_in_month(year: u32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap(year) => 29,
        _ => 28,
    }
}

fn is_leap(year: u32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

/// Days since 1970-01-01 to a civil date (Howard Hinnant's algorithm).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = if month <= 2 { y + 1 } else { y };
    (year, month, day)
}

/// Metadata that decides whether an edition belongs in a search.
///
/// All fields are optional: a document without metadata is always valid.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct DocumentMeta {
    /// Stable identifier of the work across editions.
    pub work: Option<String>,
    /// Default code alias for references without an explicit code.
    pub code: Option<String>,
    /// First day the edition is in force.
    pub valid_from: Option<Date>,
    /// First day the edition is no longer in force (exclusive).
    pub valid_to: Option<Date>,
    /// Edition date; used when `valid_from` is absent.
    pub edition: Option<Date>,
    /// Content hash used to drop duplicate chunks from the statistics.
    pub content_hash: Option<String>,
}

impl DocumentMeta {
    /// First day the edition is in force.
    pub fn effective_from(&self) -> Option<Date> {
        self.valid_from.or(self.edition)
    }

    /// True when `date` falls inside the declared window.
    pub fn is_valid_on(&self, date: Date) -> bool {
        date == Date::ALL
            || (self.effective_from().is_none_or(|from| from <= date)
                && self.valid_to.is_none_or(|to| date < to))
    }

    /// Split leading front matter from the body.
    ///
    /// A file without a leading `---` line is returned unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Message`] for an unterminated block, an unknown key, a
    /// malformed date or an invalid code slug.
    pub fn parse_front_matter(text: &str) -> Result<(Self, &str)> {
        // A UTF-8 BOM survives Windows editors and would hide the opening `---`.
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let mut seen_start = false;
        let mut closed = false;
        let mut pos = 0usize;
        let mut header: Vec<&str> = Vec::new();
        for line in text.split_inclusive('\n') {
            let trimmed = line.trim_end_matches(['\n', '\r']);
            if !seen_start {
                if trimmed.trim() != "---" {
                    return Ok((Self::default(), text));
                }
                seen_start = true;
                pos += line.len();
                continue;
            }
            pos += line.len();
            if trimmed.trim() == "---" {
                closed = true;
                break;
            }
            header.push(trimmed);
        }
        if !closed {
            return Err(Error::Message(
                "front matter is not terminated by `---`".into(),
            ));
        }

        let mut meta = Self::default();
        for line in header {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, value)) = line.split_once(':') else {
                return Err(Error::Message(format!("front matter line: {line:?}")));
            };
            let value = value.trim();
            match key.trim().to_ascii_lowercase().as_str() {
                "work" => meta.work = Some(non_empty(value)?.to_string()),
                "code" => meta.code = Some(parse_code_slug(value)?),
                "valid_from" => meta.valid_from = Some(Date::parse(value)?),
                "valid_to" => meta.valid_to = Some(Date::parse(value)?),
                "edition" => meta.edition = Some(Date::parse(value)?),
                "hash" => meta.content_hash = Some(non_empty(value)?.to_string()),
                other => {
                    return Err(Error::Message(format!(
                        "unknown front matter key: {other:?}"
                    )))
                }
            }
        }
        Ok((meta, &text[pos..]))
    }
}

fn non_empty(value: &str) -> Result<&str> {
    if value.is_empty() {
        Err(Error::Message(
            "front matter value must not be empty".into(),
        ))
    } else {
        Ok(value)
    }
}

fn parse_code_slug(value: &str) -> Result<String> {
    let slug = value.trim().to_ascii_lowercase();
    if slug.is_empty()
        || !slug
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(Error::Message(format!("invalid code alias: {value:?}")));
    }
    Ok(slug.replace('-', "_"))
}

/// Close the validity window of every edition at the start of the next one.
///
/// Editions are grouped by [`DocumentMeta::work`]; the order is the edition
/// date, not the position in the input. Only `valid_to: None` is filled, so an
/// explicitly declared end date always wins.
///
/// Equal starts carry no ordering evidence: such editions do not close each
/// other (that would make one vanish), but all of them close at the next
/// later start.
pub fn resolve_windows(metas: &mut [DocumentMeta]) {
    let mut works: HashMap<String, Vec<usize>> = HashMap::new();
    for (index, meta) in metas.iter().enumerate() {
        if let Some(work) = &meta.work {
            works.entry(work.clone()).or_default().push(index);
        }
    }
    for indices in works.values_mut() {
        indices.sort_by_key(|&i| (metas[i].effective_from(), i));
        // Walk from the latest start back; `next` is the nearest start
        // strictly after the current one.
        let mut next: Option<Date> = None;
        let mut seen: Option<Date> = None;
        for &index in indices.iter().rev() {
            let start = metas[index].effective_from();
            if start != seen {
                if seen.is_some() {
                    next = seen;
                }
                seen = start;
            }
            if next.is_some() && metas[index].valid_to.is_none() {
                metas[index].valid_to = next;
            }
        }
    }
}

/// A synonym group from a TSV file.
///
/// Each line is `canonical<TAB>variant<TAB>…`; repeated canonicals extend the
/// same group. Phrases are normalized with [`Normalizer::key`], so
/// `Гражданский кодекс` and `гражданского кодекса` are different entries on
/// purpose: this table is for domain thesaurus rows, not for morphology.
#[derive(Clone, Debug, Default)]
pub struct SynonymTable {
    groups: Vec<Vec<String>>,
    lookup: Vec<(Vec<String>, usize)>,
}

impl SynonymTable {
    /// Parse a thesaurus from tab-separated text.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Message`] for a line with fewer than two fields or an
    /// empty canonical form.
    pub fn from_tsv(tsv: &str) -> Result<Self> {
        let normalizer = Normalizer::default();
        let mut table = Self::default();
        let mut by_canonical: HashMap<String, usize> = HashMap::new();
        for (line_no, line) in tsv.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = line.split('\t').map(str::trim).collect();
            if fields.len() < 2 {
                return Err(Error::Message(format!(
                    "synonym line {} needs at least two tab-separated fields",
                    line_no + 1
                )));
            }
            let canonical = phrase_tokens(&normalizer, fields[0]);
            if canonical.is_empty() {
                return Err(Error::Message(format!(
                    "synonym line {} has an empty canonical form",
                    line_no + 1
                )));
            }
            let canonical_text = canonical.join(" ");
            let group = *by_canonical
                .entry(canonical_text.clone())
                .or_insert_with(|| {
                    table.groups.push(vec![canonical_text]);
                    table.groups.len() - 1
                });
            for variant in &fields[1..] {
                let tokens = phrase_tokens(&normalizer, variant);
                if tokens.is_empty() {
                    continue;
                }
                let text = tokens.join(" ");
                if !table.groups[group].contains(&text) {
                    table.groups[group].push(text);
                }
            }
        }
        for (group, members) in table.groups.iter().enumerate() {
            for member in members {
                table.lookup.push((
                    member.split_whitespace().map(str::to_string).collect(),
                    group,
                ));
            }
        }
        Ok(table)
    }

    /// Number of synonym groups.
    pub fn len(&self) -> usize {
        self.groups.len()
    }

    /// True when the table has no groups.
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    /// All members of every group that occurs in the normalized `key`.
    ///
    /// The matched member is included; callers subtract the query's own terms.
    pub fn variants_for_text(&self, key: &str) -> Vec<String> {
        let tokens: Vec<&str> = key.split_whitespace().collect();
        let mut groups: BTreeSet<usize> = BTreeSet::new();
        for (phrase, group) in &self.lookup {
            if phrase.len() <= tokens.len() && contains_phrase(&tokens, phrase) {
                groups.insert(*group);
            }
        }
        let mut out: BTreeSet<String> = BTreeSet::new();
        for group in groups {
            for member in &self.groups[group] {
                out.insert(member.clone());
            }
        }
        out.into_iter().collect()
    }
}

fn phrase_tokens(normalizer: &Normalizer, phrase: &str) -> Vec<String> {
    normalizer
        .key(phrase)
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

fn contains_phrase(tokens: &[&str], phrase: &[String]) -> bool {
    if phrase.is_empty() {
        return false;
    }
    tokens.windows(phrase.len()).any(|window| {
        window
            .iter()
            .zip(phrase)
            .all(|(left, right)| *left == right)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn document_meta_deserializes_dates_from_json() {
        let meta: DocumentMeta =
            serde_json::from_str(r#"{"work":"w","edition":"2024-01-01","code":"gk_rf"}"#).unwrap();
        assert_eq!(
            meta.effective_from(),
            Some(Date::parse("2024-01-01").unwrap())
        );
        assert_eq!(meta.code.as_deref(), Some("gk_rf"));
    }

    #[test]
    fn dates_parse_both_orders() {
        assert_eq!(Date::parse("2024-01-31").unwrap().compact(), 20_240_131);
        assert_eq!(Date::parse("31.01.2024").unwrap().compact(), 20_240_131);
        assert!(Date::parse("2024-02-30").is_err());
        assert!(Date::parse("31.13.2024").is_err());
    }

    #[test]
    fn date_ordering_is_chronological() {
        let early = Date::parse("2020-12-31").unwrap();
        let late = Date::parse("2021-01-01").unwrap();
        assert!(early < late);
    }

    #[test]
    fn front_matter_is_split_from_the_body() {
        let raw = "---\nwork: gk_rf_395\nedition: 2020-01-01\ncode: gk_rf\n---\nТекст редакции.";
        let (meta, body) = DocumentMeta::parse_front_matter(raw).unwrap();
        assert_eq!(meta.work.as_deref(), Some("gk_rf_395"));
        assert_eq!(
            meta.effective_from(),
            Some(Date::parse("2020-01-01").unwrap())
        );
        assert_eq!(meta.code.as_deref(), Some("gk_rf"));
        assert_eq!(body, "Текст редакции.");
    }

    #[test]
    fn front_matter_is_optional() {
        let (meta, body) = DocumentMeta::parse_front_matter("Просто текст без шапки.").unwrap();
        assert_eq!(meta, DocumentMeta::default());
        assert_eq!(body, "Просто текст без шапки.");
    }

    #[test]
    fn a_utf8_bom_does_not_hide_the_header() {
        let raw = "\u{feff}---\nwork: w\n---\nТело";
        let (meta, body) = DocumentMeta::parse_front_matter(raw).unwrap();
        assert_eq!(meta.work.as_deref(), Some("w"));
        assert_eq!(body, "Тело");
    }

    #[test]
    fn unknown_front_matter_keys_are_rejected() {
        let raw = "---\nvalid_form: 2020-01-01\n---\nТекст";
        assert!(DocumentMeta::parse_front_matter(raw).is_err());
    }

    #[test]
    fn equal_edition_dates_keep_both_documents_visible() {
        let mut metas = vec![
            DocumentMeta {
                work: Some("w".into()),
                edition: Some(Date::parse("2024-01-01").unwrap()),
                ..Default::default()
            },
            DocumentMeta {
                work: Some("w".into()),
                edition: Some(Date::parse("2024-01-01").unwrap()),
                ..Default::default()
            },
        ];
        resolve_windows(&mut metas);
        assert!(
            metas.iter().all(|meta| meta.valid_to.is_none()),
            "equal starts carry no ordering evidence, so neither window may close"
        );
    }

    #[test]
    fn equal_starts_close_at_the_next_later_edition() {
        let edition = |date: &str| DocumentMeta {
            work: Some("w".into()),
            edition: Some(Date::parse(date).unwrap()),
            ..Default::default()
        };
        let mut metas = vec![
            edition("2020-01-01"),
            edition("2010-01-01"),
            edition("2010-01-01"),
            edition("2015-01-01"),
        ];
        resolve_windows(&mut metas);
        assert_eq!(metas[0].valid_to, None);
        assert_eq!(metas[1].valid_to, Some(Date::parse("2015-01-01").unwrap()));
        assert_eq!(metas[2].valid_to, Some(Date::parse("2015-01-01").unwrap()));
        assert_eq!(metas[3].valid_to, Some(Date::parse("2020-01-01").unwrap()));
    }

    #[test]
    fn editions_close_each_others_windows() {
        let mut metas = vec![
            DocumentMeta {
                work: Some("w".into()),
                edition: Some(Date::parse("2024-01-01").unwrap()),
                ..Default::default()
            },
            DocumentMeta {
                work: Some("w".into()),
                edition: Some(Date::parse("2020-01-01").unwrap()),
                ..Default::default()
            },
        ];
        resolve_windows(&mut metas);
        assert_eq!(metas[1].valid_to, Some(Date::parse("2024-01-01").unwrap()));
        assert_eq!(metas[0].valid_to, None);
    }
}
