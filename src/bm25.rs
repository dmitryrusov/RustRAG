//! BM25 ranking over lemma terms, with a legal-domain keyword field.
//!
//! the reference implementation retrieves chunks by vector similarity; BM25 is added here for the
//! hybrid retrieval mode and because it is cheap, exact and explainable — a
//! useful counterweight to embeddings on names, codes and rare words, where an
//! embedding model may never have seen the inflected form.
//!
//! # Two fields
//!
//! [`Analyzer::analyze`] returns two term lists:
//!
//! * **body** — lemmas of the free text, plus negation markers (`не_подлежать`)
//!   and, optionally, adjacent-lemma bigrams (`трудовой+договор`). The particle
//!   `не` is never removed: dropping it turns `не подлежит` into `подлежит`,
//!   which is the opposite legal statement.
//! * **keywords** — whole legal identifiers (`gk_rf_395`, `fz_14`,
//!   `case_a40_123456_2023`, `surname_иванов`) extracted by [`crate::legal`].
//!
//! A keyword match is scored as a presence bonus rather than a term frequency:
//! `ст. 395` appears once in a citation and once in a table, and both are
//! equally strong evidence. Keyword terms do not contribute to document length,
//! so an identifier does not make a chunk look long.
//!
//! # Analysis
//!
//! [`Analyzer::terms`] is the plain lemma list used before this layer existed.
//! [`Analyzer::analyze`] adds the keyword field, negation and bigrams. The query
//! uses the same rules, so `документами` and `документ` meet at one term.
//!
//! # Formula
//!
//! ```text
//! idf(t)  = ln(1 + (N - df + 0.5) / (df + 0.5))
//! score   = Σ idf(t) · tf · (k1 + 1) / (tf + k1 · (1 - b + b · dl / avgdl))
//! ```
//!
//! `k1 = 1.2`, `b = 0.75` by default. Two additions are off by default so the
//! classic score stays reproducible:
//!
//! * `min_len` — a length floor. A one-word chunk containing a rare term beats
//!   every real paragraph, because `dl / avgdl` is tiny; treating its length as
//!   at least `min_len` removes that artefact. [`Bm25Params::legal`] sets it.
//! * `keyword_boost` — additive weight of a keyword-field match.
//!
//! Ties are broken by document id so results are deterministic — a property the
//! retrieval layer depends on for caching and for reproducible tests.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, PoisonError};

use crate::edition::{Date, DocumentMeta};
use crate::error::{Error, Result};
use crate::normalize::Normalizer;
use crate::ru_lemma::Lemmatizer;

/// BM25 parameters plus the two legal-profile corrections.
#[derive(Clone, Copy, Debug)]
pub struct Bm25Params {
    /// Term-frequency saturation. Larger values let repeats matter longer.
    pub k1: f64,
    /// Length normalisation strength, `0..=1`.
    pub b: f64,
    /// Minimum effective document length in terms; `0` disables the floor.
    pub min_len: u32,
    /// Additive weight of a keyword-field match; `0.0` disables the field.
    pub keyword_boost: f64,
}

impl Default for Bm25Params {
    fn default() -> Self {
        Self {
            k1: 1.2,
            b: 0.75,
            min_len: 0,
            keyword_boost: 1.0,
        }
    }
}

impl Bm25Params {
    /// Preset for legal corpora: weaker length normalisation, a 32-term floor
    /// against one-word noise chunks, and a keyword bonus for identifiers.
    pub fn legal() -> Self {
        Self {
            k1: 1.2,
            b: 0.5,
            min_len: 32,
            keyword_boost: 2.0,
        }
    }
}

/// Two term lists produced from one text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Analysis {
    /// Free-text terms: lemmas, negation markers and optional bigrams.
    pub body: Vec<String>,
    /// Whole legal identifiers and surname keys.
    pub keywords: Vec<String>,
}

/// Text → terms, using the morphology layer and the legal layer.
#[derive(Clone)]
pub struct Analyzer {
    normalizer: Normalizer,
    lemmatizer: Lemmatizer,
    max_candidates: usize,
    phrases: bool,
    context_homonymy: bool,
}

impl Analyzer {
    /// Build an analyzer around a lemmatizer.
    pub fn new(lemmatizer: Lemmatizer) -> Self {
        Self {
            normalizer: Normalizer::default(),
            lemmatizer,
            max_candidates: 2,
            phrases: false,
            // A lemmatizer without a context model is unaffected, so this is
            // safe for golden/parity tests that build `Lemmatizer::new(None)`.
            context_homonymy: true,
        }
    }

    /// Enable or disable context-based homonym ordering.
    pub fn with_context_homonymy(mut self, on: bool) -> Self {
        self.context_homonymy = on;
        self
    }

    /// Cap the number of lemma candidates indexed per token.
    pub fn with_max_candidates(mut self, max: usize) -> Self {
        self.max_candidates = max.max(1);
        self
    }

    /// Emit adjacent-lemma bigrams, making the index sensitive to word order.
    ///
    /// A bag of words cannot tell `трудовой договор` from `договор трудовой`
    /// once morphology has erased the inflection. Bigrams double the term count
    /// but distinguish the phrase.
    pub fn with_phrases(mut self, on: bool) -> Self {
        self.phrases = on;
        self
    }

    /// Terms of `text`, in reading order (repeats preserved).
    ///
    /// This is the pre-legal-layer contract: lemmas only, no negation markers,
    /// no bigrams, no keywords.
    pub fn terms(&self, text: &str) -> Vec<String> {
        let mut out = Vec::new();
        let tokens = split_tokens(&self.normalizer.key(text));
        for index in 0..tokens.len() {
            self.push_candidate_lemmas(&tokens, index, &mut out);
        }
        out
    }

    /// Full analysis: body terms plus legal keywords.
    ///
    /// `code` is the document's default code alias (from front matter); it is
    /// applied to references that do not name a code themselves.
    pub fn analyze(&self, text: &str, code: Option<&str>) -> Analysis {
        let key = self.normalizer.key(text);
        let tokens = split_tokens(&key);
        let mut body = Vec::new();
        let mut first_lemmas: Vec<Option<String>> = Vec::with_capacity(tokens.len());

        for (index, token) in tokens.iter().enumerate() {
            let lemmas = self.lemmas_at(&tokens, index);
            if lemmas.is_empty() {
                body.push(token.clone());
                first_lemmas.push(Some(token.clone()));
                continue;
            }
            let mut first = None;
            for lemma in lemmas.iter().take(self.max_candidates) {
                if first.is_none() {
                    first = Some(lemma.clone());
                }
                body.push(lemma.clone());
            }
            first_lemmas.push(first);
        }

        // Negation: keep `не`/`ни` and bind them to the next lemma. The plain
        // `не` token is already in the body; the marker makes the polarity
        // visible to the ranker.
        for (index, token) in tokens.iter().enumerate() {
            if token == "не" || token == "ни" {
                if let Some(Some(next)) = first_lemmas.get(index + 1) {
                    body.push(format!("не_{next}"));
                }
            }
        }

        if self.phrases {
            for pair in first_lemmas.windows(2) {
                if let (Some(left), Some(right)) = (&pair[0], &pair[1]) {
                    if !left.is_empty() && !right.is_empty() {
                        body.push(format!("{left}+{right}"));
                    }
                }
            }
        }

        Analysis {
            body,
            keywords: crate::legal::keyword_terms(text, code),
        }
    }

    /// Query-side thesaurus expansion.
    ///
    /// Every group that occurs in `text` contributes all of its members,
    /// lemmatized the same way as the query. The caller decides the weight;
    /// [`crate::edition::SynonymTable`] in the CLI uses `0.5`, because an expanded term is weaker
    /// evidence than a term the user actually typed.
    pub fn expand(&self, text: &str, synonyms: &crate::edition::SynonymTable) -> Vec<String> {
        let key = self.normalizer.key(text);
        let mut out = Vec::new();
        for phrase in synonyms.variants_for_text(&key) {
            for token in split_tokens(&phrase) {
                self.push_lemmas(&token, &mut out);
            }
        }
        out.sort();
        out.dedup();
        out
    }

    fn lemmas_at(&self, tokens: &[String], index: usize) -> Vec<String> {
        if !self.context_homonymy {
            return self
                .lemmatizer
                .lemmas(&tokens[index])
                .into_iter()
                .take(self.max_candidates)
                .map(|lemma| lemma.text)
                .collect();
        }
        let previous2 = index
            .checked_sub(2)
            .and_then(|position| tokens.get(position))
            .map(String::as_str);
        let previous = index
            .checked_sub(1)
            .and_then(|position| tokens.get(position))
            .map(String::as_str);
        let next = tokens.get(index + 1).map(String::as_str);
        let next2 = tokens.get(index + 2).map(String::as_str);
        self.lemmatizer
            .lemmas_in_context_window(previous2, previous, &tokens[index], next, next2)
            .into_iter()
            .take(self.max_candidates)
            .map(|lemma| lemma.text)
            .collect()
    }

    fn push_candidate_lemmas(&self, tokens: &[String], index: usize, out: &mut Vec<String>) {
        let lemmas = self.lemmas_at(tokens, index);
        if lemmas.is_empty() {
            out.push(tokens[index].clone());
            return;
        }
        out.extend(lemmas);
    }

    fn push_lemmas(&self, token: &str, out: &mut Vec<String>) {
        let lemmas = self.lemmatizer.lemmas(token);
        if lemmas.is_empty() {
            out.push(token.to_string());
            return;
        }
        for lemma in lemmas.into_iter().take(self.max_candidates) {
            out.push(lemma.text);
        }
    }
}

/// Split a normalized string on non-alphanumeric characters.
fn split_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for c in text.chars() {
        if c.is_alphanumeric() || c == '_' {
            current.push(c);
        } else if !current.is_empty() {
            out.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// Earliest of two optional starts; `None` means "always valid".
fn earliest(left: Option<Date>, right: Option<Date>) -> Option<Date> {
    match (left, right) {
        (Some(a), Some(b)) => Some(a.min(b)),
        _ => None,
    }
}

/// Latest of two optional ends; `None` means "no end".
fn latest(left: Option<Date>, right: Option<Date>) -> Option<Date> {
    match (left, right) {
        (Some(a), Some(b)) => Some(a.max(b)),
        _ => None,
    }
}

/// A posting: document index, body term frequency and keyword presence.
#[derive(Clone, Copy, Debug)]
struct Posting {
    doc: u32,
    tf: u32,
    kw: bool,
}
/// One ranked result.
#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    /// Document id as supplied to [`Bm25Index::add`].
    pub doc_id: String,
    /// BM25 score; strictly positive for every returned hit.
    pub score: f64,
}

/// In-memory inverted index with BM25 scoring.
pub struct Bm25Index {
    postings: HashMap<String, Vec<Posting>>,
    doc_ids: Vec<String>,
    doc_index: HashMap<String, u32>,
    doc_len: Vec<u32>,
    meta: Vec<DocumentMeta>,
    hashes: HashMap<String, u32>,
    total_len: u64,
    params: Bm25Params,
    /// What each searched date shows of the index; cleared by every change.
    views: Mutex<HashMap<Option<Date>, Arc<View>>>,
}

/// Dates kept in [`Bm25Index::views`] before the cache starts over.
const MAX_VIEWS: usize = 8;

/// Query terms with this many times fewer postings than documents are scored
/// in a hash map; more than that in an array of one score per document.
const SPARSE_RATIO: usize = 8;

/// The part of the index in force on one date, and the statistics BM25
/// recomputes over it, so a query does not scan every document for them.
struct View {
    /// `None` when every document is visible.
    visible: Option<Vec<bool>>,
    /// Visible documents.
    n: usize,
    /// Average effective length of the visible documents.
    avgdl: f64,
}

impl View {
    fn sees(&self, doc: usize) -> bool {
        self.visible.as_ref().is_none_or(|visible| visible[doc])
    }
}

/// Scores of the documents a query touches. Both forms add in the same order,
/// so they produce the same sums.
enum Scores {
    Dense(Vec<f64>),
    Sparse(HashMap<u32, f64>),
}

impl Scores {
    /// `postings` is the number of postings the query will walk.
    fn new(documents: usize, postings: usize) -> Self {
        if postings.saturating_mul(SPARSE_RATIO) < documents {
            Self::Sparse(HashMap::with_capacity(postings))
        } else {
            Self::Dense(vec![0.0; documents])
        }
    }

    fn add(&mut self, doc: usize, score: f64) {
        match self {
            Self::Dense(scores) => scores[doc] += score,
            Self::Sparse(scores) => *scores.entry(doc as u32).or_insert(0.0) += score,
        }
    }

    /// `(document, score)` of every document with a positive score.
    fn positive(self) -> Vec<(usize, f64)> {
        match self {
            Self::Dense(scores) => scores
                .into_iter()
                .enumerate()
                .filter(|(_, score)| *score > 0.0)
                .collect(),
            Self::Sparse(scores) => scores
                .into_iter()
                .filter(|(_, score)| *score > 0.0)
                .map(|(doc, score)| (doc as usize, score))
                .collect(),
        }
    }
}

impl Bm25Index {
    /// Create an empty index.
    pub fn new(params: Bm25Params) -> Self {
        Self {
            postings: HashMap::new(),
            doc_ids: Vec::new(),
            doc_index: HashMap::new(),
            doc_len: Vec::new(),
            meta: Vec::new(),
            hashes: HashMap::new(),
            total_len: 0,
            params,
            views: Mutex::new(HashMap::new()),
        }
    }

    /// Forget the cached views: the documents or their windows changed.
    fn invalidate(&mut self) {
        self.views
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    /// The view of `as_of`, built once per date until the index changes.
    fn view(&self, as_of: Option<Date>) -> Arc<View> {
        let lock = || self.views.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(view) = lock().get(&as_of) {
            return view.clone();
        }
        let visible = as_of.map(|date| {
            self.meta
                .iter()
                .map(|meta| meta.is_valid_on(date))
                .collect::<Vec<bool>>()
        });
        let n = visible.as_ref().map_or(self.doc_ids.len(), |visible| {
            visible.iter().filter(|keep| **keep).count()
        });
        let floor = self.params.min_len as f64;
        let total: f64 = (0..self.doc_ids.len())
            .filter(|&doc| visible.as_ref().is_none_or(|visible| visible[doc]))
            .map(|doc| (self.doc_len[doc] as f64).max(floor))
            .sum();
        let view = Arc::new(View {
            visible,
            n,
            avgdl: (total / n.max(1) as f64).max(f64::MIN_POSITIVE),
        });
        let mut views = lock();
        if views.len() >= MAX_VIEWS {
            views.clear();
        }
        views.insert(as_of, view.clone());
        view
    }

    /// Number of indexed documents.
    pub fn len(&self) -> usize {
        self.doc_ids.len()
    }

    /// True when nothing was indexed.
    pub fn is_empty(&self) -> bool {
        self.doc_ids.is_empty()
    }

    /// Number of distinct terms.
    pub fn terms(&self) -> usize {
        self.postings.len()
    }

    /// Average document length in body terms (`0.0` for an empty index).
    ///
    /// This is the raw average; scoring applies `min_len` on top.
    pub fn average_length(&self) -> f64 {
        if self.doc_ids.is_empty() {
            0.0
        } else {
            self.total_len as f64 / self.doc_ids.len() as f64
        }
    }

    /// Indexing parameters.
    pub fn params(&self) -> Bm25Params {
        self.params
    }

    /// Add one document with body terms only and no metadata.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Message`] when `doc_id` was already added. Replacing a
    /// document would require removing its postings, which the index does not
    /// do; rebuild instead.
    pub fn add(&mut self, doc_id: &str, terms: &[String]) -> Result<()> {
        let analysis = Analysis {
            body: terms.to_vec(),
            keywords: Vec::new(),
        };
        self.add_document(doc_id, &analysis, &DocumentMeta::default())?;
        Ok(())
    }

    /// Add one analysed document.
    ///
    /// Returns `false` without indexing when `meta.content_hash` is already
    /// present: the same text in five editions must not inflate `df` five
    /// times. Duplicate `doc_id` is an error, not a duplicate content hash.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Message`] when `doc_id` was already added.
    pub fn add_document(
        &mut self,
        doc_id: &str,
        analysis: &Analysis,
        meta: &DocumentMeta,
    ) -> Result<bool> {
        self.invalidate();
        if self.doc_index.contains_key(doc_id) {
            return Err(Error::Message(format!("duplicate document id: {doc_id}")));
        }
        if let Some(hash) = &meta.content_hash {
            if let Some(&doc) = self.hashes.get(hash) {
                // Identical text in several editions must be counted once for
                // `df`, but its validity is the union of the editions: dropping
                // the current copy because an older file came first would make
                // the work disappear from today's results.
                let existing = &mut self.meta[doc as usize];
                existing.valid_from = earliest(existing.effective_from(), meta.effective_from());
                existing.valid_to = latest(existing.valid_to, meta.valid_to);
                return Ok(false);
            }
        }
        let doc = self.doc_ids.len() as u32;
        self.doc_ids.push(doc_id.to_string());
        self.doc_index.insert(doc_id.to_string(), doc);
        self.doc_len.push(analysis.body.len() as u32);
        self.total_len += analysis.body.len() as u64;

        let mut frequencies: HashMap<&str, (u32, bool)> = HashMap::new();
        for term in &analysis.body {
            frequencies.entry(term.as_str()).or_insert((0, false)).0 += 1;
        }
        for term in &analysis.keywords {
            frequencies.entry(term.as_str()).or_insert((0, false)).1 = true;
        }
        for (term, (tf, kw)) in frequencies {
            self.postings
                .entry(term.to_string())
                .or_default()
                .push(Posting { doc, tf, kw });
        }

        if let Some(hash) = &meta.content_hash {
            self.hashes.insert(hash.clone(), doc);
        }
        self.meta.push(meta.clone());
        Ok(true)
    }

    /// Extend the validity window of an already indexed document.
    ///
    /// Used by the file-backed store when an identical chunk appears in several
    /// editions: the content is counted once, but it must remain visible for the
    /// union of the editions' windows.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Message`] when `doc_id` is not in the index.
    pub fn extend_window(&mut self, doc_id: &str, meta: &DocumentMeta) -> Result<()> {
        self.invalidate();
        let Some(&doc) = self.doc_index.get(doc_id) else {
            return Err(Error::Message(format!(
                "unknown document id for window merge: {doc_id}"
            )));
        };
        let existing = &mut self.meta[doc as usize];
        existing.valid_from = earliest(existing.effective_from(), meta.effective_from());
        existing.valid_to = latest(existing.valid_to, meta.valid_to);
        if existing.code.is_none() {
            existing.code = meta.code.clone();
        }
        Ok(())
    }

    /// Metadata of an indexed document.
    pub fn document_meta(&self, doc_id: &str) -> Option<&DocumentMeta> {
        self.doc_index
            .get(doc_id)
            .map(|&doc| &self.meta[doc as usize])
    }

    /// Replace the validity window of an indexed document.
    ///
    /// The store uses this when a later edition closes an earlier one after
    /// incremental ingestion; unlike [`Bm25Index::extend_window`], this can
    /// narrow the window.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Message`] when `doc_id` is not in the index.
    pub fn set_window(
        &mut self,
        doc_id: &str,
        valid_from: Option<Date>,
        valid_to: Option<Date>,
    ) -> Result<()> {
        self.invalidate();
        let Some(&doc) = self.doc_index.get(doc_id) else {
            return Err(Error::Message(format!(
                "unknown document id for window update: {doc_id}"
            )));
        };
        let meta = &mut self.meta[doc as usize];
        meta.valid_from = valid_from;
        meta.valid_to = valid_to;
        Ok(())
    }

    /// Inverse document frequency of a term with document frequency `df`.
    pub fn idf(&self, df: usize) -> f64 {
        Self::idf_with(self.doc_ids.len(), df)
    }

    fn idf_with(n: usize, df: usize) -> f64 {
        (1.0 + (n as f64 - df as f64 + 0.5) / (df as f64 + 0.5)).ln()
    }

    /// Rank documents for `query_terms` over every edition.
    ///
    /// Returns at most `top_k` hits with a positive score, ordered by score and
    /// then by document id.
    pub fn search(&self, query_terms: &[String], top_k: usize) -> Vec<Hit> {
        let weighted: Vec<(String, f64)> =
            query_terms.iter().map(|term| (term.clone(), 1.0)).collect();
        self.search_weighted(&weighted, top_k, None)
    }

    /// Rank documents that are in force on `date`.
    ///
    /// Document frequency and average length are recomputed over the visible
    /// subset, so a superseded edition does not lower the `idf` of the current
    /// one. Editions without a validity window are always visible.
    pub fn search_as_of(&self, query_terms: &[String], top_k: usize, date: Date) -> Vec<Hit> {
        let weighted: Vec<(String, f64)> =
            query_terms.iter().map(|term| (term.clone(), 1.0)).collect();
        self.search_weighted(&weighted, top_k, Some(date))
    }

    /// Rank documents that are in force today.
    pub fn search_current(&self, query_terms: &[String], top_k: usize) -> Vec<Hit> {
        self.search_as_of(query_terms, top_k, Date::today())
    }

    /// Rank documents for weighted terms, optionally restricted by date.
    ///
    /// `as_of = None` means "every edition"; pass a date (or use
    /// [`Bm25Index::search_as_of`]) for the safe legal default. Weights are
    /// summed per term, so a thesaurus expansion can carry a smaller weight
    /// than the user's own words.
    pub fn search_weighted(
        &self,
        query: &[(String, f64)],
        top_k: usize,
        as_of: Option<Date>,
    ) -> Vec<Hit> {
        if self.doc_ids.is_empty() || top_k == 0 || query.is_empty() {
            return Vec::new();
        }
        let view = self.view(as_of);
        let n = view.n;
        if n == 0 {
            return Vec::new();
        }
        let avgdl = view.avgdl;
        let floor = self.params.min_len as f64;
        let effective = |doc: usize| (self.doc_len[doc] as f64).max(floor);

        // BTreeMap keeps the accumulation order deterministic; float addition is
        // not associative and the tie-break test depends on exact scores.
        let mut weights: BTreeMap<&str, f64> = BTreeMap::new();
        for (term, weight) in query {
            *weights.entry(term.as_str()).or_insert(0.0) += *weight;
        }

        let walked: usize = weights
            .iter()
            .filter(|(_, weight)| **weight > 0.0)
            .filter_map(|(term, _)| self.postings.get(*term))
            .map(Vec::len)
            .sum();
        let mut scores = Scores::new(self.doc_ids.len(), walked);
        for (term, weight) in weights {
            if weight <= 0.0 {
                continue;
            }
            let Some(postings) = self.postings.get(term) else {
                continue;
            };
            let df = match &view.visible {
                None => postings.len(),
                Some(_) => postings
                    .iter()
                    .filter(|posting| view.sees(posting.doc as usize))
                    .count(),
            };
            if df == 0 {
                continue;
            }
            let idf = Self::idf_with(n, df);
            for posting in postings {
                let doc = posting.doc as usize;
                if !view.sees(doc) {
                    continue;
                }
                let mut score = 0.0;
                if posting.tf > 0 {
                    let tf = posting.tf as f64;
                    let dl = effective(doc);
                    let denom =
                        tf + self.params.k1 * (1.0 - self.params.b + self.params.b * dl / avgdl);
                    score += idf * tf * (self.params.k1 + 1.0) / denom;
                }
                if posting.kw {
                    score += idf * self.params.keyword_boost;
                }
                scores.add(doc, score * weight);
            }
        }

        // Best score first, then document id. Only the best `top_k` are sorted
        // and only they get a `String`.
        let best_first = |a: &(usize, f64), b: &(usize, f64)| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| self.doc_ids[a.0].cmp(&self.doc_ids[b.0]))
        };
        let mut matches = scores.positive();
        if matches.len() > top_k {
            matches.select_nth_unstable_by(top_k - 1, best_first);
            matches.truncate(top_k);
        }
        matches.sort_by(best_first);
        matches
            .into_iter()
            .map(|(doc, score)| Hit {
                doc_id: self.doc_ids[doc].clone(),
                score,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A query that walks few postings and one that walks many sum the same
    /// scores in the same order, so the form of the accumulator changes nothing.
    #[test]
    fn dense_and_sparse_scores_agree() {
        let adds = [
            (3usize, 0.1f64),
            (7, 0.2),
            (3, 0.30000000000000004),
            (9, 1e-9),
            (7, 0.7),
        ];
        let mut dense = Scores::Dense(vec![0.0; 10]);
        let mut sparse = Scores::Sparse(HashMap::new());
        for (doc, score) in adds {
            dense.add(doc, score);
            sparse.add(doc, score);
        }
        let mut dense = dense.positive();
        let mut sparse = sparse.positive();
        dense.sort_by_key(|(doc, _)| *doc);
        sparse.sort_by_key(|(doc, _)| *doc);
        assert_eq!(dense, sparse);
        assert_eq!(dense.len(), 3);
    }

    #[test]
    fn the_form_follows_the_number_of_postings() {
        assert!(matches!(Scores::new(1000, 10), Scores::Sparse(_)));
        assert!(matches!(Scores::new(1000, 200), Scores::Dense(_)));
        assert!(matches!(Scores::new(0, 0), Scores::Dense(_)));
    }
}
