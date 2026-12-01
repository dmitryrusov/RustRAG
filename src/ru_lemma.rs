//! Dictionary lemmatization plus an out-of-vocabulary guesser.
//!
//! # Why a dictionary is the primary source
//!
//! Inflection is not suffix stripping. `машины` is either genitive
//! singular of `машина` or nominative plural of `машина` — the same form, but
//! `документы` is nominative plural of `документ` while `документа` is genitive
//! singular of the same lemma. No ending table can decide that; a paradigm
//! dictionary can. So [`LemmaDb`](crate::ru_dict::LemmaDb) answers first, and the
//! [`Guesser`] only handles words the dictionary does not contain.
//!
//! # What the guesser is and is not
//!
//! It is a ranked candidate generator over a small, documented suffix table.
//! Where an ending is ambiguous it emits **both** readings instead of picking
//! one, because the caller (entity de-duplication, BM25 terms) can use a
//! candidate set but cannot recover a silently wrong single answer. Every
//! guessed lemma carries [`Source::Guessed`] so downstream code can weight it
//! lower than a dictionary hit.
//!
//! Quality ceiling: with a full OpenCorpora dictionary the guesser is reached
//! for names, neologisms and typos only. Without one it is the whole engine, and
//! then nouns are approximate by construction.

use std::sync::{Arc, OnceLock};

use crate::error::Result;
use crate::normalize::Normalizer;
use crate::ru_context::ContextModel;
use crate::ru_dict::LemmaDb;

/// Environment variable naming the `.lrdict` used for the whole process.
pub const DICT_ENV: &str = "RUSTRAG_DICT";

static CONFIGURED: OnceLock<Option<Arc<LemmaDb>>> = OnceLock::new();

static CONFIGURED_CONTEXT: OnceLock<Option<Arc<ContextModel>>> = OnceLock::new();

static CONFIGURED_PERCEPTRON: OnceLock<Option<Arc<crate::ru_context::PerceptronModel>>> =
    OnceLock::new();

/// Install the process-wide homonym-context model.
///
/// The CLI calls this once, next to [`configure_dictionary`], when
/// `data/ru_context.tsv.gz` ships beside the dictionary. [`Lemmatizer::configured`]
/// attaches it; an explicitly built [`Lemmatizer::new`] does not, which keeps
/// golden and dictionary tests free of model-dependent ordering.
pub fn configure_context_model(model: Option<Arc<ContextModel>>) -> bool {
    CONFIGURED_CONTEXT.set(model).is_ok()
}

/// True when a process-wide context model has been installed.
pub fn context_model_configured() -> bool {
    CONFIGURED_CONTEXT.get().is_some()
}

/// Install the process-wide perceptron context model.
///
/// The perceptron supersedes the decision list when both are installed: it
/// covers any ambiguous form, while the decision list only knows the forms it
/// was trained on. [`Lemmatizer::configured`] attaches it; an explicitly built
/// [`Lemmatizer::new`] stays frequency-ordered for golden/parity work.
pub fn configure_perceptron_model(model: Option<Arc<crate::ru_context::PerceptronModel>>) -> bool {
    CONFIGURED_PERCEPTRON.set(model).is_ok()
}

/// True when a process-wide perceptron model has been installed.
pub fn perceptron_model_configured() -> bool {
    CONFIGURED_PERCEPTRON.get().is_some()
}

/// Install the process-wide dictionary used by [`Lemmatizer::configured`].
///
/// The CLI calls this once after parsing `--dict`/`RUSTRAG_DICT`; a long-running
/// server then shares one decoded 40 MB dictionary instead of reopening the
/// file per analyzer. The first call wins, so a test harness can install its
/// own dictionary before running product code.
pub fn configure_dictionary(dictionary: Option<Arc<LemmaDb>>) -> bool {
    CONFIGURED.set(dictionary).is_ok()
}

/// True when a process-wide dictionary has been installed.
pub fn dictionary_configured() -> bool {
    CONFIGURED.get().is_some()
}

/// Part of speech, aligned with OpenCorpora's tag set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Pos {
    /// No information.
    #[default]
    Unknown = 0,
    /// Noun.
    Noun = 1,
    /// Adjective.
    Adjective = 2,
    /// Comparative adjective.
    Comparative = 3,
    /// Verb (finite form).
    Verb = 4,
    /// Infinitive.
    Infinitive = 5,
    /// Participle.
    Participle = 6,
    /// Gerund.
    Gerund = 7,
    /// Numeral.
    Numeral = 8,
    /// Adverb.
    Adverb = 9,
    /// Pronoun.
    Pronoun = 10,
    /// Predicative.
    Predicative = 11,
    /// Preposition.
    Preposition = 12,
    /// Conjunction.
    Conjunction = 13,
    /// Particle.
    Particle = 14,
    /// Interjection.
    Interjection = 15,
    /// Latin insertion.
    Latin = 16,
}

impl Pos {
    /// Map an OpenCorpora tag (or a plain English name) to a POS.
    pub fn from_tag(tag: &str) -> Pos {
        match tag.trim().to_ascii_uppercase().as_str() {
            "NOUN" => Pos::Noun,
            "ADJF" | "ADJS" => Pos::Adjective,
            "COMP" => Pos::Comparative,
            "VERB" => Pos::Verb,
            "INFN" => Pos::Infinitive,
            "PRTF" | "PRTS" => Pos::Participle,
            "GRND" => Pos::Gerund,
            "NUMR" => Pos::Numeral,
            "ADVB" => Pos::Adverb,
            "NPRO" => Pos::Pronoun,
            "PRED" => Pos::Predicative,
            "PREP" => Pos::Preposition,
            "CONJ" => Pos::Conjunction,
            "PRCL" => Pos::Particle,
            "INTJ" => Pos::Interjection,
            "LATN" => Pos::Latin,
            _ => Pos::Unknown,
        }
    }

    /// Map a Universal Dependencies UPOS tag to a POS.
    ///
    /// UD is coarser than OpenCorpora (`VERB` covers finite forms and
    /// infinitives, `AUX` is a verb, `PROPN` is a noun), so the importer keeps
    /// the UD lemma and only needs a sensible part of speech.
    pub fn from_upos(tag: &str) -> Pos {
        match tag.trim().to_ascii_uppercase().as_str() {
            "NOUN" | "PROPN" => Pos::Noun,
            "ADJ" => Pos::Adjective,
            "VERB" | "AUX" => Pos::Verb,
            "ADV" => Pos::Adverb,
            "PRON" | "DET" => Pos::Pronoun,
            "NUM" => Pos::Numeral,
            "ADP" => Pos::Preposition,
            "CCONJ" | "SCONJ" => Pos::Conjunction,
            "PART" => Pos::Particle,
            "INTJ" => Pos::Interjection,
            _ => Pos::Unknown,
        }
    }

    /// Inverse of [`Pos::from_tag`] for the stored byte.
    pub fn from_u8(value: u8) -> Pos {
        match value {
            1 => Pos::Noun,
            2 => Pos::Adjective,
            3 => Pos::Comparative,
            4 => Pos::Verb,
            5 => Pos::Infinitive,
            6 => Pos::Participle,
            7 => Pos::Gerund,
            8 => Pos::Numeral,
            9 => Pos::Adverb,
            10 => Pos::Pronoun,
            11 => Pos::Predicative,
            12 => Pos::Preposition,
            13 => Pos::Conjunction,
            14 => Pos::Particle,
            15 => Pos::Interjection,
            16 => Pos::Latin,
            _ => Pos::Unknown,
        }
    }

    /// Lowercase name used in JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            Pos::Unknown => "unknown",
            Pos::Noun => "noun",
            Pos::Adjective => "adjective",
            Pos::Comparative => "comparative",
            Pos::Verb => "verb",
            Pos::Infinitive => "infinitive",
            Pos::Participle => "participle",
            Pos::Gerund => "gerund",
            Pos::Numeral => "numeral",
            Pos::Adverb => "adverb",
            Pos::Pronoun => "pronoun",
            Pos::Predicative => "predicative",
            Pos::Preposition => "preposition",
            Pos::Conjunction => "conjunction",
            Pos::Particle => "particle",
            Pos::Interjection => "interjection",
            Pos::Latin => "latin",
        }
    }
}

/// Where a lemma came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// Confirmed by the dictionary.
    Dictionary,
    /// Produced by the suffix guesser.
    Guessed,
}

impl Source {
    /// Lowercase name used in JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            Source::Dictionary => "dictionary",
            Source::Guessed => "guessed",
        }
    }
}

/// One candidate lemma.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lemma {
    /// Lemma text, normalized (lowercase, `ё` folded).
    pub text: String,
    /// Part of speech.
    pub pos: Pos,
    /// Provenance.
    pub source: Source,
    /// Ranking weight: dictionary 100, specific guess 60, ambiguous 40.
    pub weight: u8,
}

/// Suffix rules for out-of-vocabulary words: `(ending, replacement, pos, weight)`.
///
/// Longest ending wins. Adjective and verb rules are near-deterministic;
/// nominative/genitive noun ambiguity is resolved by emitting both readings.
const RULES: &[(&str, &str, Pos, u8)] = &[
    // Adjectives: the ending determines the lemma form.
    ("ого", "ый", Pos::Adjective, 60),
    ("его", "ий", Pos::Adjective, 60),
    ("ому", "ый", Pos::Adjective, 60),
    ("ему", "ий", Pos::Adjective, 60),
    ("ыми", "ый", Pos::Adjective, 60),
    ("ими", "ий", Pos::Adjective, 60),
    ("ых", "ый", Pos::Adjective, 60),
    ("их", "ий", Pos::Adjective, 60),
    ("ым", "ый", Pos::Adjective, 60),
    ("им", "ий", Pos::Adjective, 60),
    ("ую", "ый", Pos::Adjective, 60),
    ("юю", "ий", Pos::Adjective, 60),
    ("ая", "ый", Pos::Adjective, 60),
    ("яя", "ий", Pos::Adjective, 60),
    ("ое", "ый", Pos::Adjective, 60),
    ("ее", "ий", Pos::Adjective, 60),
    ("ые", "ый", Pos::Adjective, 60),
    ("ие", "ий", Pos::Adjective, 60),
    // Verbs: finite forms and past tense to the infinitive.
    ("ешь", "ть", Pos::Infinitive, 60),
    ("ишь", "ть", Pos::Infinitive, 60),
    ("ете", "ть", Pos::Infinitive, 60),
    ("ите", "ть", Pos::Infinitive, 60),
    ("ют", "ть", Pos::Infinitive, 60),
    ("ят", "ть", Pos::Infinitive, 60),
    ("ет", "ть", Pos::Infinitive, 60),
    ("ит", "ть", Pos::Infinitive, 60),
    ("ем", "ть", Pos::Infinitive, 60),
    ("им", "ть", Pos::Infinitive, 60),
    ("ла", "ть", Pos::Infinitive, 60),
    ("ло", "ть", Pos::Infinitive, 60),
    ("ли", "ть", Pos::Infinitive, 60),
    ("ться", "ться", Pos::Infinitive, 60),
    ("ть", "ть", Pos::Infinitive, 60),
    // Nouns: unambiguous oblique cases first.
    ("ами", "", Pos::Noun, 50),
    ("ями", "", Pos::Noun, 50),
    ("ах", "", Pos::Noun, 50),
    ("ях", "", Pos::Noun, 50),
    ("ов", "", Pos::Noun, 50),
    ("ев", "", Pos::Noun, 50),
    ("ам", "", Pos::Noun, 50),
    ("ям", "", Pos::Noun, 50),
    ("ом", "", Pos::Noun, 50),
    ("ем", "", Pos::Noun, 50),
    // Ambiguous: nominative plural vs feminine stem.
    ("ы", "", Pos::Noun, 40),
    ("ы", "а", Pos::Noun, 40),
    ("и", "", Pos::Noun, 40),
    ("и", "я", Pos::Noun, 40),
    ("а", "", Pos::Noun, 40),
    ("я", "", Pos::Noun, 40),
];

/// Out-of-vocabulary suffix guesser.
#[derive(Clone, Copy, Debug, Default)]
pub struct Guesser;

impl Guesser {
    /// Candidate lemmas for `word`, best first.
    pub fn guess(&self, word: &str) -> Vec<Lemma> {
        if word.chars().count() < 3 {
            return Vec::new();
        }
        let mut out: Vec<Lemma> = Vec::new();
        // Longest matching ending wins; shorter matches are still tried when
        // their weight is equal, which is what produces the ambiguous pair.
        let mut best_len = 0usize;
        for &(ending, replacement, pos, weight) in RULES {
            if !word.ends_with(ending) {
                continue;
            }
            let stem_len = word.len() - ending.len();
            let stem = &word[..stem_len];
            if stem.chars().count() < 2 {
                continue;
            }
            if ending.len() < best_len {
                continue;
            }
            if ending.len() > best_len {
                best_len = ending.len();
                out.clear();
            }
            let candidate = format!("{stem}{replacement}");
            if out.iter().any(|l| l.text == candidate) {
                continue;
            }
            out.push(Lemma {
                text: candidate,
                pos,
                source: Source::Guessed,
                weight,
            });
            if best_len > 0 && out.len() >= 3 {
                break;
            }
        }
        // The unchanged form is a legitimate candidate for indeclinables.
        if out.is_empty() || out[0].text != word {
            out.push(Lemma {
                text: word.to_string(),
                pos: Pos::Unknown,
                source: Source::Guessed,
                weight: 30,
            });
        }
        out.sort_by(|a, b| b.weight.cmp(&a.weight).then_with(|| a.text.cmp(&b.text)));
        out
    }
}

/// Dictionary-backed lemmatizer with an optional guesser.
#[derive(Clone)]
pub struct Lemmatizer {
    db: Option<Arc<LemmaDb>>,
    normalizer: Normalizer,
    guess: bool,
    max_candidates: usize,
    context: Option<Arc<ContextModel>>,
    perceptron: Option<Arc<crate::ru_context::PerceptronModel>>,
}

impl Lemmatizer {
    /// Build from an optional dictionary.
    pub fn new(db: Option<LemmaDb>) -> Self {
        Self::new_shared(db.map(Arc::new))
    }

    /// Build from a dictionary shared with other lemmatizers.
    pub fn new_shared(db: Option<Arc<LemmaDb>>) -> Self {
        Self {
            db,
            normalizer: Normalizer::default(),
            guess: true,
            max_candidates: 3,
            context: None,
            perceptron: None,
        }
    }

    /// Build with the process-wide dictionary installed by
    /// [`configure_dictionary`], or without one when nothing was installed.
    ///
    /// This is what the indexing, query and server paths use: the full
    /// dictionary is ~40 MB decoded, so it must not be reopened per request.
    pub fn configured() -> Self {
        Self::new_shared(CONFIGURED.get().and_then(|dictionary| dictionary.clone()))
            .with_context_model_shared(CONFIGURED_CONTEXT.get().and_then(|model| model.clone()))
            .with_perceptron_shared(CONFIGURED_PERCEPTRON.get().and_then(|model| model.clone()))
    }

    /// Attach a perceptron context model (preferred over the decision list).
    pub fn with_perceptron(mut self, model: crate::ru_context::PerceptronModel) -> Self {
        self.perceptron = Some(Arc::new(model));
        self
    }

    /// Attach a shared perceptron context model.
    pub fn with_perceptron_shared(
        mut self,
        model: Option<Arc<crate::ru_context::PerceptronModel>>,
    ) -> Self {
        self.perceptron = model;
        self
    }

    /// True when a perceptron context model is attached.
    pub fn has_perceptron_model(&self) -> bool {
        self.perceptron.is_some()
    }

    /// Attach a homonym-context model.
    pub fn with_context_model(mut self, model: ContextModel) -> Self {
        self.context = Some(Arc::new(model));
        self
    }

    /// Attach a shared homonym-context model.
    pub fn with_context_model_shared(mut self, model: Option<Arc<ContextModel>>) -> Self {
        self.context = model;
        self
    }

    /// True when a context model is attached.
    pub fn has_context_model(&self) -> bool {
        self.context.is_some()
    }

    /// Enable or disable the out-of-vocabulary guesser.
    pub fn with_guessing(mut self, on: bool) -> Self {
        self.guess = on;
        self
    }

    /// Cap the number of candidates returned per word.
    pub fn with_max_candidates(mut self, max: usize) -> Self {
        self.max_candidates = max.max(1);
        self
    }

    /// Number of dictionary entries, or 0 when no dictionary is loaded.
    pub fn dictionary_entries(&self) -> usize {
        self.db.as_ref().map(|d| d.entries()).unwrap_or(0)
    }

    /// Candidate lemmas, best first. Empty for punctuation and single letters.
    ///
    /// A multi-word phrase is lemmatized token by token and returned as one
    /// joined lemma, which is what entity de-duplication needs for
    /// `ООО «Ромашка»` or `Иванов И. И.`.
    pub fn lemmas(&self, word: &str) -> Vec<Lemma> {
        let key = self.normalizer.key(word);
        if key.is_empty() {
            return Vec::new();
        }
        if key.contains(' ') {
            return self.phrase(&key);
        }
        let mut out: Vec<Lemma> = self
            .db
            .as_ref()
            .map(|db| {
                db.lookup(&key)
                    .into_iter()
                    .map(|(text, pos)| Lemma {
                        text,
                        pos,
                        source: Source::Dictionary,
                        weight: 100,
                    })
                    .collect()
            })
            .unwrap_or_default();
        if out.is_empty() && self.guess {
            out = Guesser.guess(&key);
        }
        // Stable: dictionary order is a ranking contract. `build()` orders
        // homonyms by corpus frequency (`Франции` → `франция`, then `франций`),
        // so re-sorting by text here would silently throw that away. The
        // guesser already returns its candidates best-first.
        out.sort_by_key(|lemma| std::cmp::Reverse(lemma.weight));
        out.dedup_by(|a, b| a.text == b.text && a.pos == b.pos);
        out.truncate(self.max_candidates);
        out
    }

    /// Single best lemma, if any.
    pub fn lemma(&self, word: &str) -> Option<Lemma> {
        self.lemmas(word).into_iter().next()
    }

    /// Candidate lemmas reordered by the surrounding words.
    ///
    /// The candidate *set* is identical to [`Self::lemmas`]: an entry only
    /// changes the order, never drops a reading. Without a context model, or
    /// when no entry matches, the frequency order is returned unchanged.
    ///
    /// `previous` and `next` are the neighbouring surface forms as written
    /// (`они`, `из`); the method normalizes them and derives their own
    /// frequency-first lemmas for the `q`/`r` features.
    pub fn lemmas_in_context(
        &self,
        previous: Option<&str>,
        word: &str,
        next: Option<&str>,
    ) -> Vec<Lemma> {
        self.lemmas_in_context_window(None, previous, word, next, None)
    }

    /// Candidate lemmas reordered by a two-token context window on each side.
    ///
    /// This is what the perceptron model needs: `prev2`/`next2` are the tokens
    /// before the previous and after the next one. The decision list ignores
    /// them, so passing `None` reproduces [`Self::lemmas_in_context`].
    pub fn lemmas_in_context_window(
        &self,
        previous2: Option<&str>,
        previous: Option<&str>,
        word: &str,
        next: Option<&str>,
        next2: Option<&str>,
    ) -> Vec<Lemma> {
        let mut out = self.lemmas(word);
        if out.len() < 2 {
            return out;
        }
        let key = self.normalizer.key(word);
        let previous2_key = self.context_key(previous2);
        let previous_key = self.context_key(previous);
        let next_key = self.context_key(next);
        let next2_key = self.context_key(next2);
        if let Some(model) = &self.perceptron {
            let previous_lemma = previous_key
                .as_deref()
                .and_then(|value| self.lemma(value).map(|lemma| lemma.text));
            let next_lemma = next_key
                .as_deref()
                .and_then(|value| self.lemma(value).map(|lemma| lemma.text));
            let context = crate::ru_context::perceptron::ContextWindow {
                form: &key,
                prev2: previous2_key.as_deref(),
                prev: previous_key.as_deref(),
                next: next_key.as_deref(),
                next2: next2_key.as_deref(),
                prev_lemma: previous_lemma.as_deref(),
                next_lemma: next_lemma.as_deref(),
            };
            let order = model.reorder(&context, &out);
            if order.len() == out.len() {
                out = order.into_iter().map(|index| out[index].clone()).collect();
            }
            return out;
        }
        let Some(model) = &self.context else {
            return out;
        };
        let previous_lemma = previous_key
            .as_deref()
            .and_then(|value| self.lemma(value).map(|lemma| lemma.text));
        let next_lemma = next_key
            .as_deref()
            .and_then(|value| self.lemma(value).map(|lemma| lemma.text));
        let order = model.reorder(
            &key,
            previous_key.as_deref(),
            next_key.as_deref(),
            previous_lemma.as_deref(),
            next_lemma.as_deref(),
            &out,
        );
        if order.len() == out.len() {
            out = order.into_iter().map(|index| out[index].clone()).collect();
        }
        out
    }

    fn context_key(&self, value: Option<&str>) -> Option<String> {
        value
            .map(|value| self.normalizer.key(value))
            .filter(|value| !value.is_empty())
    }

    fn phrase(&self, key: &str) -> Vec<Lemma> {
        let mut parts: Vec<String> = Vec::with_capacity(4);
        let mut sources = Source::Dictionary;
        for token in key.split_whitespace() {
            let Some(best) = self.lemmas(token).into_iter().next() else {
                parts.push(token.to_string());
                continue;
            };
            if best.source == Source::Guessed {
                sources = Source::Guessed;
            }
            parts.push(best.text);
        }
        vec![Lemma {
            text: parts.join(" "),
            pos: Pos::Unknown,
            source: sources,
            weight: if sources == Source::Dictionary {
                100
            } else {
                60
            },
        }]
    }
}

/// Load a dictionary and build a lemmatizer in one call.
pub fn open_lemmatizer(path: &std::path::Path) -> Result<Lemmatizer> {
    Ok(Lemmatizer::new(Some(LemmaDb::open(path)?)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ru_dict::DictBuilder;

    #[test]
    fn adjectives_are_recognised_by_ending() {
        let l = Lemmatizer::new(None);
        assert_eq!(l.lemma("красного").unwrap().text, "красный");
        assert_eq!(l.lemma("новыми").unwrap().text, "новый");
        assert_eq!(l.lemma("синюю").unwrap().text, "синий");
    }

    #[test]
    fn verbs_reach_the_infinitive() {
        let l = Lemmatizer::new(None);
        assert_eq!(l.lemma("делает").unwrap().text, "делать");
        assert_eq!(l.lemma("писали").unwrap().text, "писать");
        assert_eq!(l.lemma("работаешь").unwrap().text, "работать");
    }

    #[test]
    fn ambiguous_noun_emits_both_readings() {
        let l = Lemmatizer::new(None).with_max_candidates(4);
        let candidates: Vec<String> = l.lemmas("машины").into_iter().map(|x| x.text).collect();
        assert!(candidates.contains(&"машин".to_string()), "{candidates:?}");
        assert!(candidates.contains(&"машина".to_string()), "{candidates:?}");
    }

    #[test]
    fn dictionary_wins_and_marks_itself() {
        let mut builder = DictBuilder::new();
        builder
            .import_tsv("документами\tдокумент\tNOUN\nстали\tсталь\tNOUN\nстали\tстать\tVERB\n")
            .unwrap();
        let db = LemmaDb::from_bytes(builder.build().unwrap()).unwrap();
        let l = Lemmatizer::new(Some(db));
        let hit = l.lemma("Документами").unwrap();
        assert_eq!(hit.text, "документ");
        assert_eq!(hit.source, Source::Dictionary);
        assert_eq!(l.lemmas("стали").len(), 2);
    }

    #[test]
    fn dictionary_order_is_not_rewritten_alphabetically() {
        let mut builder = DictBuilder::new();
        builder
            .import_tsv("стали\tстать\tVERB\nстали\tсталь\tNOUN\n")
            .unwrap();
        let db = LemmaDb::from_bytes(builder.build().unwrap()).unwrap();
        let l = Lemmatizer::new(Some(db));
        assert_eq!(l.lemma("стали").unwrap().text, "стать");
    }

    #[test]
    fn phrases_are_lemmatized_token_by_token() {
        let mut builder = DictBuilder::new();
        builder
            .import_tsv("ромашка\tромашка\tNOUN\nромашки\tромашка\tNOUN\n")
            .unwrap();
        let db = LemmaDb::from_bytes(builder.build().unwrap()).unwrap();
        let l = Lemmatizer::new(Some(db));
        let lemma = l.lemma("ООО «Ромашки»").unwrap();
        assert_eq!(lemma.text, "ооо ромашка");
    }

    #[test]
    fn guessing_can_be_disabled() {
        let l = Lemmatizer::new(None).with_guessing(false);
        assert!(l.lemmas("неизвестноеслово").is_empty());
    }
}
