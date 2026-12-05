//! BM25 integration tests: formula, negation, bigrams, length floor, keywords.
//!
//! The index has no Python counterpart to compare against (the reference implementation retrieves by
//! vector similarity), so correctness is pinned by the formula itself, by
//! ranking invariants and by determinism. The dictionary in these tests is a
//! hand-written miniature so every case is readable.

use rustrag::bm25::{Analysis, Analyzer, Bm25Index, Bm25Params};
use rustrag::edition::{Date, DocumentMeta};
use rustrag::{DictBuilder, LemmaDb, Lemmatizer};

const LEGAL_TSV: &str = "\
документ\tдокумент\tNOUN\n\
документа\tдокумент\tNOUN\n\
документы\tдокумент\tNOUN\n\
документами\tдокумент\tNOUN\n\
москва\tмосква\tNOUN\n\
москвы\tмосква\tNOUN\n\
стали\tстать\tVERB\n\
стали\tсталь\tNOUN\n\
подлежит\tподлежать\tVERB\n\
подлежать\tподлежать\tVERB\n\
ответственность\tответственность\tNOUN\n\
применение\tприменение\tNOUN\n\
применению\tприменение\tNOUN\n\
трудового\tтрудовой\tADJF\n\
трудовой\tтрудовой\tADJF\n\
договора\tдоговор\tNOUN\n\
договор\tдоговор\tNOUN\n\
расторгнут\tрасторгнуть\tVERB\n\
";

fn analyzer() -> Analyzer {
    let mut builder = DictBuilder::new();
    builder.import_tsv(LEGAL_TSV).unwrap();
    let db = LemmaDb::from_bytes(builder.build().unwrap()).unwrap();
    Analyzer::new(Lemmatizer::new(Some(db)))
}

fn index(analyzer: &Analyzer, docs: &[(&str, &str)]) -> Bm25Index {
    let mut index = Bm25Index::new(Bm25Params::default());
    for (id, text) in docs {
        index.add(id, &analyzer.terms(text)).unwrap();
    }
    index
}

#[test]
fn idf_decreases_with_document_frequency() {
    let analyzer = analyzer();
    let index = index(&analyzer, &[("a", "x"), ("b", "x"), ("c", "y")]);
    assert!(index.idf(1) > index.idf(2));
    assert!(index.idf(3) > 0.0);
}

#[test]
fn search_matches_inflected_forms() {
    let analyzer = analyzer();
    let index = index(
        &analyzer,
        &[
            ("d1", "документами подтверждено"),
            ("d2", "Москвы и области"),
            ("d3", "совсем другой текст"),
        ],
    );
    let hits = index.search(&analyzer.terms("документ"), 10);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].doc_id, "d1");
    assert!(hits[0].score > 0.0);

    let hits = index.search(&analyzer.terms("москва"), 10);
    assert_eq!(hits[0].doc_id, "d2");
}

#[test]
fn more_occurrences_rank_higher() {
    let analyzer = analyzer();
    let index = index(
        &analyzer,
        &[
            ("once", "документ"),
            ("thrice", "документ документ документ"),
            ("other", "нечто иное"),
        ],
    );
    let hits = index.search(&analyzer.terms("документ"), 10);
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].doc_id, "thrice");
}

#[test]
fn score_matches_the_formula_on_a_tiny_corpus() {
    let mut index = Bm25Index::new(Bm25Params {
        k1: 1.2,
        b: 0.75,
        min_len: 0,
        keyword_boost: 1.0,
    });
    index.add("a", &["x".to_string()]).unwrap();
    index.add("b", &["x".to_string(), "y".to_string()]).unwrap();
    index.add("c", &["y".to_string()]).unwrap();
    // N = 3, df(x) = 2, avgdl = 4/3.
    // idf = ln(1 + (3 - 2 + 0.5)/(2 + 0.5)) = ln(1.6)
    let idf = (1.6f64).ln();
    let dl_a = 1.0;
    let avgdl = 4.0 / 3.0;
    let expected_a = idf * (1.0 * (1.2 + 1.0)) / (1.0 + 1.2 * (1.0 - 0.75 + 0.75 * dl_a / avgdl));
    let hits = index.search(&["x".to_string()], 1);
    assert_eq!(hits[0].doc_id, "a");
    assert!(
        (hits[0].score - expected_a).abs() < 1e-9,
        "{hits:?} vs {expected_a}"
    );
}

#[test]
fn ties_are_broken_by_document_id() {
    let mut index = Bm25Index::new(Bm25Params::default());
    index.add("b", &["x".to_string()]).unwrap();
    index.add("a", &["x".to_string()]).unwrap();
    let hits = index.search(&["x".to_string()], 10);
    assert_eq!(
        hits.iter().map(|h| h.doc_id.as_str()).collect::<Vec<_>>(),
        vec!["a", "b"]
    );
}

#[test]
fn empty_and_unknown_queries_yield_nothing() {
    let mut index = Bm25Index::new(Bm25Params::default());
    assert!(index.search(&["x".to_string()], 5).is_empty());
    index.add("a", &["x".to_string()]).unwrap();
    assert!(index.search(&["absent".to_string()], 5).is_empty());
    assert!(index.search(&[], 5).is_empty());
    assert!(index.search(&["x".to_string()], 0).is_empty());
}

#[test]
fn duplicate_document_id_is_rejected() {
    let mut index = Bm25Index::new(Bm25Params::default());
    index.add("a", &["x".to_string()]).unwrap();
    assert!(index.add("a", &["y".to_string()]).is_err());
}

#[test]
fn homonyms_are_both_indexed() {
    let analyzer = analyzer();
    let index = index(&analyzer, &[("d1", "стали")]);
    for term in ["стать", "сталь"] {
        assert_eq!(index.search(&analyzer.terms(term), 10)[0].doc_id, "d1");
    }
}

#[test]
fn negation_marker_keeps_polarity_visible() {
    let analyzer = analyzer();
    let negative = analyzer.analyze("ответственность не подлежит применению", None);
    assert!(negative.body.iter().any(|term| term.as_str() == "не"));
    assert!(
        negative
            .body
            .iter()
            .any(|term| term.as_str() == "не_подлежать"),
        "{:?}",
        negative.body
    );
    let positive = analyzer.analyze("ответственность подлежит применению", None);
    assert!(!positive
        .body
        .iter()
        .any(|term| term.as_str() == "не_подлежать"));

    let mut index = Bm25Index::new(Bm25Params::default());
    index
        .add_document("neg", &negative, &DocumentMeta::default())
        .unwrap();
    index
        .add_document("pos", &positive, &DocumentMeta::default())
        .unwrap();
    let query = analyzer.analyze("не подлежит", None);
    let hits = index.search(&query.body, 2);
    assert_eq!(hits[0].doc_id, "neg");
    assert!(hits[0].score > hits[1].score);
}

#[test]
fn phrase_bigrams_encode_word_order() {
    let analyzer = analyzer().with_phrases(true);
    let direct = analyzer.analyze("трудовой договор расторгнут", None);
    let reversed = analyzer.analyze("договор трудовой расторгнут", None);
    assert!(direct
        .body
        .iter()
        .any(|term| term.as_str() == "трудовой+договор"));
    assert!(reversed
        .body
        .iter()
        .any(|term| term.as_str() == "договор+трудовой"));

    let mut index = Bm25Index::new(Bm25Params::default());
    index
        .add_document("direct", &direct, &DocumentMeta::default())
        .unwrap();
    index
        .add_document("reversed", &reversed, &DocumentMeta::default())
        .unwrap();
    let query = analyzer.analyze("трудовой договор", None);
    let hits = index.search(&query.body, 2);
    assert_eq!(hits[0].doc_id, "direct");
}

#[test]
fn length_floor_dampens_one_word_chunks() {
    let rare = "электроотрицательность".to_string();
    let short = vec![rare.clone()];
    let mut long: Vec<String> = (0..96).map(|i| format!("w{i}")).collect();
    long.extend(std::iter::repeat_n(rare.clone(), 4));

    let hits = |params| {
        let mut index = Bm25Index::new(params);
        index.add("short", &short).unwrap();
        index.add("long", &long).unwrap();
        index.search(std::slice::from_ref(&rare), 2)
    };

    let without = hits(Bm25Params::default());
    assert_eq!(without[0].doc_id, "short");
    let with = hits(Bm25Params {
        min_len: 32,
        ..Bm25Params::default()
    });
    assert_eq!(with[0].doc_id, "long");
}

#[test]
fn keyword_field_outranks_a_plain_number() {
    let analyzer = analyzer();
    let citation = analyzer.analyze("В силу ст. 395 ГК РФ должник отвечает.", None);
    assert!(citation
        .keywords
        .iter()
        .any(|term| term.as_str() == "art_395"));
    assert!(citation
        .keywords
        .iter()
        .any(|term| term.as_str() == "gk_rf_395"));
    let price = analyzer.analyze("Цена 395 рублей за штуку.", None);
    assert!(!price.keywords.iter().any(|term| term.as_str() == "art_395"));

    let mut index = Bm25Index::new(Bm25Params::legal());
    index
        .add_document("citation", &citation, &DocumentMeta::default())
        .unwrap();
    index
        .add_document("price", &price, &DocumentMeta::default())
        .unwrap();
    let query = analyzer.analyze("ст. 395", None);
    let mut terms = query.body.clone();
    terms.extend(query.keywords.clone());
    let hits = index.search(&terms, 2);
    assert_eq!(hits[0].doc_id, "citation");
}

#[test]
fn duplicate_content_hash_is_not_indexed_twice() {
    let mut index = Bm25Index::new(Bm25Params::default());
    let analysis = Analysis {
        body: vec!["x".to_string()],
        keywords: Vec::new(),
    };
    let meta = DocumentMeta {
        content_hash: Some("h".into()),
        ..Default::default()
    };
    assert!(index.add_document("a", &analysis, &meta).unwrap());
    assert!(!index.add_document("b", &analysis, &meta).unwrap());
    assert_eq!(index.len(), 1);
}

fn terms(words: &[&str]) -> Vec<String> {
    words.iter().map(|word| word.to_string()).collect()
}

#[test]
fn the_top_hits_are_a_prefix_of_the_full_ranking() {
    let mut index = Bm25Index::new(Bm25Params::default());
    for number in 0..60 {
        // Several documents share each term frequency, so ties are common.
        let repeats = 1 + number % 4;
        let mut words = vec!["alpha"; repeats];
        words.extend(vec!["filler"; 3]);
        index
            .add(&format!("doc-{number:02}"), &terms(&words))
            .unwrap();
    }
    let query = terms(&["alpha"]);
    let full = index.search(&query, 100);
    assert_eq!(full.len(), 60);
    for top_k in [1, 2, 5, 17, 59, 60] {
        assert_eq!(index.search(&query, top_k), full[..top_k], "top {top_k}");
    }
    assert!(full.windows(2).all(|pair| {
        pair[0].score > pair[1].score
            || (pair[0].score == pair[1].score && pair[0].doc_id < pair[1].doc_id)
    }));
}

#[test]
fn a_change_to_the_index_is_seen_by_the_next_dated_search() {
    let date = Date::parse("2024-06-01").unwrap();
    let meta = |from: &str, to: Option<&str>| DocumentMeta {
        valid_from: Some(Date::parse(from).unwrap()),
        valid_to: to.map(|value| Date::parse(value).unwrap()),
        ..Default::default()
    };
    let analysis = |words: &[&str]| Analysis {
        body: terms(words),
        keywords: Vec::new(),
    };
    let mut index = Bm25Index::new(Bm25Params::default());
    index
        .add_document(
            "old",
            &analysis(&["rule", "text"]),
            &meta("2010-01-01", None),
        )
        .unwrap();
    index
        .add_document(
            "other",
            &analysis(&["something", "else"]),
            &meta("2010-01-01", None),
        )
        .unwrap();
    let query = terms(&["rule"]);
    let first = index.search_as_of(&query, 10, date);
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].doc_id, "old");
    // The same query again is answered from the cached view and agrees.
    assert_eq!(index.search_as_of(&query, 10, date), first);

    index
        .set_window(
            "old",
            Some(Date::parse("2010-01-01").unwrap()),
            Some(Date::parse("2020-01-01").unwrap()),
        )
        .unwrap();
    assert!(index.search_as_of(&query, 10, date).is_empty());

    index
        .add_document(
            "new",
            &analysis(&["rule", "text"]),
            &meta("2020-01-01", None),
        )
        .unwrap();
    let after = index.search_as_of(&query, 10, date);
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].doc_id, "new");
    // A date that still sees the old edition is unaffected by the new one.
    let early = index.search_as_of(&query, 10, Date::parse("2015-01-01").unwrap());
    assert_eq!(early.len(), 1);
    assert_eq!(early[0].doc_id, "old");
}
