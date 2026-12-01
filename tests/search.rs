//! BM25 integration tests over the public API.
//!
//! The index has no Python counterpart to compare against (the reference implementation retrieves by
//! vector similarity), so correctness is pinned by the formula itself, by
//! ranking invariants and by determinism. The dictionary is the committed seed,
//! so the tests exercise the real morphology path end to end.

use rustrag::bm25::{Analyzer, Bm25Index, Bm25Params};
use rustrag::{DictBuilder, LemmaDb, Lemmatizer};

const SEED: &str = include_str!("../data/ru_seed.tsv");

fn analyzer() -> Analyzer {
    let mut builder = DictBuilder::new();
    builder.import_tsv(SEED).unwrap();
    let db = LemmaDb::from_bytes(builder.build().unwrap()).unwrap();
    Analyzer::new(Lemmatizer::new(Some(db)))
}

fn build(analyzer: &Analyzer, docs: &[(&str, &str)]) -> Bm25Index {
    let mut index = Bm25Index::new(Bm25Params::default());
    for (id, text) in docs {
        index.add(id, &analyzer.terms(text)).unwrap();
    }
    index
}

#[test]
fn inflected_query_finds_the_document() {
    let analyzer = analyzer();
    let index = build(
        &analyzer,
        &[
            ("report", "Документами подтверждено, что система работает."),
            ("geo", "Москва и Московская область."),
            ("weather", "Совсем другой текст про погоду и природу."),
        ],
    );

    let by_lemma = index.search(&analyzer.terms("документ"), 3);
    assert_eq!(by_lemma.len(), 1);
    assert_eq!(by_lemma[0].doc_id, "report");

    let by_inflection = index.search(&analyzer.terms("документами"), 3);
    assert_eq!(by_inflection[0].doc_id, "report");

    let geo = index.search(&analyzer.terms("Москвы"), 3);
    assert_eq!(geo[0].doc_id, "geo");
}

#[test]
fn multi_term_query_prefers_documents_covering_more_terms() {
    let analyzer = analyzer();
    let index = build(
        &analyzer,
        &[
            ("both", "система и документ"),
            ("one", "система работает"),
            ("none", "погода"),
        ],
    );
    let hits = index.search(&analyzer.terms("система документ"), 3);
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].doc_id, "both");
    assert_eq!(hits[1].doc_id, "one");
}

#[test]
fn results_are_deterministic_and_scores_positive() {
    let analyzer = analyzer();
    let index = build(
        &analyzer,
        &[("a", "документ"), ("b", "документ"), ("c", "документ")],
    );
    let first = index.search(&analyzer.terms("документ"), 3);
    let second = index.search(&analyzer.terms("документ"), 3);
    assert_eq!(
        first, second,
        "ranking must not depend on hash iteration order"
    );
    assert!(first.iter().all(|h| h.score > 0.0));
    assert_eq!(
        first.iter().map(|h| h.doc_id.as_str()).collect::<Vec<_>>(),
        vec!["a", "b", "c"],
        "equal lengths and frequencies tie, so ids decide"
    );
}
