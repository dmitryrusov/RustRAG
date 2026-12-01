//! Context disambiguation for homonyms.
//!
//! The dictionary orders the lemmas of an ambiguous surface form by corpus
//! frequency, which is the best context-free guess but cannot separate
//! `из стали` (steel) from `они стали` (became). This module stores short
//! decision entries learned from Universal Dependencies train splits:
//! for one form, feature (`p` previous form, `n` next form, `q` previous lemma,
//! `r` next lemma), value and the winning lemma.
//!
//! An entry is only kept when it disagrees with the frequency-first lemma and
//! is supported by a clear majority, so applying it can reorder candidates but
//! never remove one: the any-candidate set is unchanged and a wrong entry costs
//! at most one rank, not a missing reading.
//!
//! The model is data, not code: `harness/gen_ru_context.py` builds it from the
//! UD treebanks (CC BY-SA 4.0), and `data/ru_context.tsv.gz` ships with the
//! binary. Without the file [`Lemmatizer`](crate::Lemmatizer) behaves exactly as
//! before.

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

use crate::error::{Error, Result};
use crate::ru_lemma::Lemma;

#[path = "ru_context_perceptron.rs"]
pub mod perceptron;

pub use perceptron::PerceptronModel;

/// One learned context entry.
#[derive(Clone, Debug, PartialEq)]
pub struct ContextEntry {
    /// Feature kind: `p`, `n`, `q` or `r`.
    pub feature: char,
    /// Feature value (normalized word form or lemma).
    pub value: String,
    /// Lemma preferred in this context.
    pub lemma: String,
    /// Number of training occurrences behind the entry.
    pub support: u32,
    /// Share of those occurrences that chose `lemma` (`0.0..=1.0`).
    pub share: f32,
}

/// Learned context entries grouped by surface form.
#[derive(Clone, Debug, Default)]
pub struct ContextModel {
    entries: HashMap<String, Vec<ContextEntry>>,
}

impl ContextModel {
    /// Parse the gzipped TSV produced by `harness/gen_ru_context.py`.
    ///
    /// Lines starting with `#` and empty lines are ignored. A malformed data
    /// line is an error with its line number, because a silently truncated
    /// model would quietly change retrieval order.
    ///
    /// # Errors
    ///
    /// A data line does not have six tab-separated fields, a count does not
    /// parse, or a share is outside `0.0..=1.0`.
    pub fn parse(text: &str) -> Result<Self> {
        let mut entries: HashMap<String, Vec<ContextEntry>> = HashMap::new();
        for (line_number, line) in text.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            if fields.len() != 6 {
                return Err(Error::Message(format!(
                    "context model line {}: expected 6 fields, got {}",
                    line_number + 1,
                    fields.len()
                )));
            }
            let feature = fields[1].chars().next().filter(|_| fields[1].len() == 1);
            let Some(feature) = feature.filter(|feature| matches!(feature, 'p' | 'n' | 'q' | 'r'))
            else {
                return Err(Error::Message(format!(
                    "context model line {}: unknown feature {:?}",
                    line_number + 1,
                    fields[1]
                )));
            };
            let support = fields[4].parse::<u32>().map_err(|error| {
                Error::Message(format!(
                    "context model line {}: bad support {:?}: {error}",
                    line_number + 1,
                    fields[4]
                ))
            })?;
            let share = fields[5].parse::<f32>().map_err(|error| {
                Error::Message(format!(
                    "context model line {}: bad share {:?}: {error}",
                    line_number + 1,
                    fields[5]
                ))
            })?;
            if !(0.0..=1.0).contains(&share) {
                return Err(Error::Message(format!(
                    "context model line {}: share {share} outside 0..=1",
                    line_number + 1
                )));
            }
            entries
                .entry(fields[0].to_string())
                .or_default()
                .push(ContextEntry {
                    feature,
                    value: fields[2].to_string(),
                    lemma: fields[3].to_string(),
                    support,
                    share,
                });
        }
        Ok(Self { entries })
    }

    /// Read a plain or `.gz` model file.
    ///
    /// # Errors
    ///
    /// The file cannot be read or decompressed, or it fails [`Self::parse`].
    pub fn load(path: &Path) -> Result<Self> {
        let mut bytes = Vec::new();
        if path.extension().and_then(|value| value.to_str()) == Some("gz") {
            let file = std::fs::File::open(path)?;
            flate2::read::GzDecoder::new(file).read_to_end(&mut bytes)?;
        } else {
            bytes = std::fs::read(path)?;
        }
        let text = String::from_utf8(bytes)
            .map_err(|error| Error::Message(format!("context model is not UTF-8: {error}")))?;
        Self::parse(&text)
    }

    /// Number of stored entries.
    pub fn len(&self) -> usize {
        self.entries.values().map(Vec::len).sum()
    }

    /// True when the model has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.values().all(Vec::is_empty)
    }

    /// Candidate indices ordered best first for this context.
    ///
    /// Every index is returned exactly once, so the caller keeps the whole
    /// candidate set; only the order changes. Ties keep the original
    /// (frequency) order because the sort is stable.
    pub fn reorder(
        &self,
        form: &str,
        prev_form: Option<&str>,
        next_form: Option<&str>,
        prev_lemma: Option<&str>,
        next_lemma: Option<&str>,
        candidates: &[Lemma],
    ) -> Vec<usize> {
        let mut order: Vec<usize> = (0..candidates.len()).collect();
        let Some(entries) = self.entries.get(form) else {
            return order;
        };
        let mut scores = vec![0.0f32; candidates.len()];
        for entry in entries {
            let weight = match entry.feature {
                'p' if Some(entry.value.as_str()) == prev_form => 3.0,
                'n' if Some(entry.value.as_str()) == next_form => 3.0,
                'q' if Some(entry.value.as_str()) == prev_lemma => 1.0,
                'r' if Some(entry.value.as_str()) == next_lemma => 1.0,
                _ => continue,
            };
            let Some(index) = candidates
                .iter()
                .position(|candidate| candidate.text == entry.lemma)
            else {
                continue;
            };
            scores[index] += weight * entry.share * (entry.support as f32 + 1.0).ln();
        }
        if scores.iter().all(|score| *score <= 0.0) {
            return order;
        }
        order.sort_by(|left, right| {
            scores[*right]
                .partial_cmp(&scores[*left])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        order
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ru_lemma::{Pos, Source};

    fn lemma(text: &str) -> Lemma {
        Lemma {
            text: text.to_string(),
            pos: Pos::Unknown,
            source: Source::Dictionary,
            weight: 100,
        }
    }

    #[test]
    fn parse_and_reorder_by_previous_form() {
        let model = ContextModel::parse(
            "# header\n\
             стали\tp\tиз\tсталь\t20\t0.950\n\
             стали\tp\tони\tстать\t20\t0.950\n",
        )
        .unwrap();
        assert_eq!(model.len(), 2);
        let candidates = vec![lemma("стать"), lemma("сталь")];
        let order = model.reorder("стали", Some("из"), None, None, None, &candidates);
        assert_eq!(order[0], 1);
        let order = model.reorder("стали", Some("они"), None, None, None, &candidates);
        assert_eq!(order[0], 0);
    }

    #[test]
    fn unknown_context_keeps_frequency_order() {
        let model = ContextModel::parse("стали\tp\tиз\tсталь\t20\t0.950\n").unwrap();
        let candidates = vec![lemma("стать"), lemma("сталь")];
        let order = model.reorder("стали", Some("в"), None, None, None, &candidates);
        assert_eq!(order, vec![0, 1]);
    }

    #[test]
    fn malformed_lines_are_rejected() {
        assert!(ContextModel::parse("стали\tx\tиз\tсталь\t20\t0.9\n").is_err());
        assert!(ContextModel::parse("стали\tp\tиз\tсталь\t20\t1.5\n").is_err());
        assert!(ContextModel::parse("стали\tp\tиз\n").is_err());
    }
}
