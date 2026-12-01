//! Averaged-perceptron context model for homonym lemmatization.
//!
//! The decision list in [`crate::ru_context`] is limited to surface forms where
//! a single neighbour predicts one reading for most occurrences. This model is
//! trained on the same UD train splits but scores every candidate with a
//! weighted combination of context features, so it generalises to forms the
//! decision list never covered. It still only **reorders** the candidate set:
//! every reading returned by [`Lemmatizer::lemmas`](crate::Lemmatizer::lemmas)
//! stays present, and a missing/empty model leaves the frequency order intact.
//!
//! The model is data, not code: `harness/train_ru_context.py` trains it and
//! writes `data/ru_context_perceptron.tsv.gz`; the format is documented in
//! `harness/ru_context_model.md`. Features are hashed with FNV-1a 64 (the same
//! function in Python and Rust), weights are quantised to thousandths in an
//! `i16`, and entries are sorted by `(hash, lemma id)` for a binary search.

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

use crate::error::{Error, Result};
use crate::ru_lemma::Lemma;

/// Header line of the model file.
pub const MODEL_HEADER: &str = "# RUSTRAG-PERCEPTRON 1";

/// Prepositions used by the `prep=` feature.
///
/// Kept in sync with `harness/train_ru_context.py`; changing the list changes
/// the feature hashes and requires retraining.
pub const PREPOSITIONS: &[&str] = &[
    "без",
    "в",
    "во",
    "для",
    "до",
    "за",
    "из",
    "изо",
    "к",
    "ко",
    "на",
    "над",
    "о",
    "об",
    "обо",
    "от",
    "ото",
    "по",
    "под",
    "подо",
    "при",
    "про",
    "с",
    "со",
    "у",
    "через",
    "между",
    "перед",
    "передо",
    "около",
    "после",
    "кроме",
    "ради",
    "сквозь",
    "среди",
    "возле",
    "мимо",
    "вдоль",
    "напротив",
    "согласно",
    "благодаря",
    "вопреки",
    "вследствие",
    "ввиду",
    "насчёт",
    "вместо",
    "сверх",
    "поверх",
];

/// One quantised weight: feature hash, candidate lemma id, thousandths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Weight {
    hash: u64,
    lemma: u32,
    milli: i16,
}

/// Surface context of one ambiguous token.
#[derive(Clone, Copy, Debug, Default)]
pub struct ContextWindow<'a> {
    /// Normalized key of the token itself.
    pub form: &'a str,
    /// Form two tokens back.
    pub prev2: Option<&'a str>,
    /// Previous form.
    pub prev: Option<&'a str>,
    /// Next form.
    pub next: Option<&'a str>,
    /// Form two tokens ahead.
    pub next2: Option<&'a str>,
    /// Frequency-first lemma of [`Self::prev`].
    pub prev_lemma: Option<&'a str>,
    /// Frequency-first lemma of [`Self::next`].
    pub next_lemma: Option<&'a str>,
}

/// A loaded perceptron model.
#[derive(Clone, Debug, Default)]
pub struct PerceptronModel {
    lemmas: Vec<String>,
    index: HashMap<String, u32>,
    weights: Vec<Weight>,
    bias: u64,
}

impl PerceptronModel {
    /// Parse the gzipped/plain TSV produced by `harness/train_ru_context.py`.
    ///
    /// # Errors
    ///
    /// A missing/unknown header, a malformed `L`/`W` line, non-contiguous lemma
    /// ids, an unknown lemma id, unsorted/duplicate weights, or an empty model.
    pub fn parse(text: &str) -> Result<Self> {
        let mut lines = text.lines();
        let header = lines.next().unwrap_or_default().trim_end_matches('\r');
        if header != MODEL_HEADER {
            return Err(Error::Message(format!(
                "perceptron model: expected header {MODEL_HEADER:?}, got {header:?}"
            )));
        }
        let mut lemmas: Vec<String> = Vec::new();
        let mut weights: Vec<Weight> = Vec::new();
        let mut in_weights = false;
        for (offset, line) in lines.enumerate() {
            let line = line.trim_end_matches('\r');
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            match fields.as_slice() {
                ["L", id, lemma] => {
                    if in_weights {
                        return Err(Error::Message(format!(
                            "perceptron model line {}: lemma after weights",
                            offset + 2
                        )));
                    }
                    let id = id.parse::<u32>().map_err(|error| {
                        Error::Message(format!(
                            "perceptron model line {}: bad lemma id {id:?}: {error}",
                            offset + 2
                        ))
                    })?;
                    if id as usize != lemmas.len() {
                        return Err(Error::Message(format!(
                            "perceptron model line {}: lemma ids must be contiguous from 0",
                            offset + 2
                        )));
                    }
                    if lemma.is_empty() {
                        return Err(Error::Message(format!(
                            "perceptron model line {}: empty lemma",
                            offset + 2
                        )));
                    }
                    lemmas.push((*lemma).to_string());
                }
                ["W", hash, id, milli] => {
                    in_weights = true;
                    let hash = hash.parse::<u64>().map_err(|error| {
                        Error::Message(format!(
                            "perceptron model line {}: bad hash {hash:?}: {error}",
                            offset + 2
                        ))
                    })?;
                    let id = id.parse::<u32>().map_err(|error| {
                        Error::Message(format!(
                            "perceptron model line {}: bad lemma id {id:?}: {error}",
                            offset + 2
                        ))
                    })?;
                    if id as usize >= lemmas.len() {
                        return Err(Error::Message(format!(
                            "perceptron model line {}: unknown lemma id {id}",
                            offset + 2
                        )));
                    }
                    let milli = milli.parse::<i16>().map_err(|error| {
                        Error::Message(format!(
                            "perceptron model line {}: bad weight {milli:?}: {error}",
                            offset + 2
                        ))
                    })?;
                    if milli == 0 {
                        continue;
                    }
                    if let Some(last) = weights.last() {
                        if (last.hash, last.lemma) >= (hash, id) {
                            return Err(Error::Message(format!(
                                "perceptron model line {}: weights must be sorted by (hash, id) \
                                 and unique",
                                offset + 2
                            )));
                        }
                    }
                    weights.push(Weight {
                        hash,
                        lemma: id,
                        milli,
                    });
                }
                _ => {
                    return Err(Error::Message(format!(
                        "perceptron model line {}: expected L or W with 3 fields, got {}",
                        offset + 2,
                        line.len()
                    )))
                }
            }
        }
        if lemmas.is_empty() || weights.is_empty() {
            return Err(Error::Message(
                "perceptron model: no lemmas or no weights".into(),
            ));
        }
        let mut index = HashMap::with_capacity(lemmas.len());
        for (id, lemma) in lemmas.iter().enumerate() {
            index.insert(lemma.clone(), id as u32);
        }
        Ok(Self {
            lemmas,
            index,
            weights,
            bias: fnv_bytes("bias"),
        })
    }

    /// Read a plain or gzipped model file.
    ///
    /// # Errors
    ///
    /// The file cannot be read/decompressed or fails [`Self::parse`].
    pub fn load(path: &Path) -> Result<Self> {
        let mut bytes = Vec::new();
        if path.extension().and_then(|value| value.to_str()) == Some("gz") {
            let file = std::fs::File::open(path)?;
            flate2::read::GzDecoder::new(file).read_to_end(&mut bytes)?;
        } else {
            bytes = std::fs::read(path)?;
        }
        let text = String::from_utf8(bytes)
            .map_err(|error| Error::Message(format!("perceptron model is not UTF-8: {error}")))?;
        Self::parse(&text)
    }

    /// Number of stored weights.
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// True when no weights were loaded.
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// Lemma id, when the lemma appears in the model table.
    pub fn lemma_id(&self, lemma: &str) -> Option<u32> {
        self.index.get(lemma).copied()
    }

    /// Lemma text of a stored id.
    pub fn lemma(&self, id: u32) -> Option<&str> {
        self.lemmas.get(id as usize).map(String::as_str)
    }

    /// Candidate indices ordered best first for this context.
    ///
    /// Every index is returned exactly once and ties keep the supplied
    /// (frequency) order, so the caller never loses a reading.
    pub fn reorder(&self, context: &ContextWindow<'_>, candidates: &[Lemma]) -> Vec<usize> {
        let ids: Vec<Option<u32>> = candidates
            .iter()
            .map(|lemma| self.lemma_id(&lemma.text))
            .collect();
        let mut scores = vec![0i64; candidates.len()];
        let mut add = |hash: u64| {
            let start = self.weights.partition_point(|weight| weight.hash < hash);
            for weight in &self.weights[start..] {
                if weight.hash != hash {
                    break;
                }
                if let Some(position) = ids.iter().position(|id| *id == Some(weight.lemma)) {
                    scores[position] += i64::from(weight.milli);
                }
            }
        };
        add(self.bias);
        if let Some(value) = context.prev {
            add(fnv_pair("prev=", value));
            add(fnv_pair("prev_suf3=", suffix(value, 3)));
            if PREPOSITIONS.contains(&value) {
                add(fnv_pair("prep=", value));
            }
        }
        if let Some(value) = context.next {
            add(fnv_pair("next=", value));
            add(fnv_pair("next_suf3=", suffix(value, 3)));
        }
        if let Some(value) = context.prev2 {
            add(fnv_pair("prev2=", value));
        }
        if let Some(value) = context.next2 {
            add(fnv_pair("next2=", value));
        }
        if let Some(value) = context.prev_lemma {
            add(fnv_pair("prev_lemma=", value));
        }
        if let Some(value) = context.next_lemma {
            add(fnv_pair("next_lemma=", value));
        }
        add(fnv_pair("suf3=", suffix(context.form, 3)));
        add(fnv_pair("suf4=", suffix(context.form, 4)));
        // `sort_by` is stable, so equal scores keep the frequency order and a
        // candidate without a model entry simply stays where frequency put it.
        let mut order: Vec<usize> = (0..candidates.len()).collect();
        order.sort_by(|left, right| scores[*right].cmp(&scores[*left]));
        order
    }
}

/// FNV-1a 64 over the UTF-8 bytes of `text`.
pub fn fnv_bytes(text: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn fnv_pair(prefix: &str, value: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in prefix.as_bytes().iter().chain(value.as_bytes()) {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn suffix(value: &str, count: usize) -> &str {
    let mut start = value.len();
    for _ in 0..count {
        match value[..start].char_indices().next_back() {
            Some((index, _)) => start = index,
            None => break,
        }
    }
    &value[start..]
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

    fn model(weights: &[(u64, u32, i16)]) -> PerceptronModel {
        let mut lines = vec![MODEL_HEADER.to_string()];
        for (id, lemma) in ["сталь", "стать"].iter().enumerate() {
            lines.push(format!("L\t{id}\t{lemma}"));
        }
        let mut sorted = weights.to_vec();
        sorted.sort_by_key(|(hash, id, _)| (*hash, *id));
        for (hash, id, milli) in sorted {
            lines.push(format!("W\t{hash}\t{id}\t{milli}"));
        }
        PerceptronModel::parse(&lines.join("\n")).unwrap()
    }

    #[test]
    fn fnv_matches_the_training_contract() {
        assert_eq!(fnv_bytes("bias"), 16_046_958_360_727_669_156);
        assert_eq!(fnv_pair("prev=", "из"), 2_593_191_444_806_934_822);
        assert_eq!(fnv_pair("cand=", "сталь"), 5_851_903_293_747_524_115);
    }

    #[test]
    fn reorders_by_context_and_keeps_every_candidate() {
        let model = model(&[
            (fnv_pair("prev=", "из"), 0, 2_000),
            (fnv_pair("prev=", "они"), 1, 2_000),
        ]);
        let candidates = vec![lemma("стать"), lemma("сталь")];
        let steel = ContextWindow {
            form: "стали",
            prev: Some("из"),
            ..ContextWindow::default()
        };
        assert_eq!(model.reorder(&steel, &candidates), vec![1, 0]);
        let became = ContextWindow {
            form: "стали",
            prev: Some("они"),
            ..ContextWindow::default()
        };
        assert_eq!(model.reorder(&became, &candidates), vec![0, 1]);
        let unknown = ContextWindow {
            form: "стали",
            prev: Some("вчера"),
            ..ContextWindow::default()
        };
        assert_eq!(
            model.reorder(&unknown, &candidates),
            vec![0, 1],
            "an unknown context keeps the frequency order"
        );
    }

    #[test]
    fn a_candidate_absent_from_the_table_stays_in_the_set() {
        let model = model(&[(fnv_pair("prev=", "из"), 0, 2_000)]);
        let candidates = vec![lemma("стать"), lemma("сталь"), lemma("сталой")];
        let context = ContextWindow {
            form: "стали",
            prev: Some("из"),
            ..ContextWindow::default()
        };
        assert_eq!(model.reorder(&context, &candidates), vec![1, 0, 2]);
    }

    #[test]
    fn malformed_models_are_rejected() {
        assert!(PerceptronModel::parse("nope").is_err());
        assert!(
            PerceptronModel::parse(&format!("{MODEL_HEADER}\nL\t0\tсталь\nW\t5\t1\t10")).is_err()
        );
        assert!(PerceptronModel::parse(&format!(
            "{MODEL_HEADER}\nL\t0\tсталь\nW\t9\t0\t10\nW\t5\t0\t10"
        ))
        .is_err());
        assert!(
            PerceptronModel::parse(&format!("{MODEL_HEADER}\nL\t0\tсталь\nW\t5\t0\t99999"))
                .is_err()
        );
        assert!(
            PerceptronModel::parse(&format!("{MODEL_HEADER}\nL\t1\tсталь\nW\t5\t0\t10")).is_err()
        );
    }
}
