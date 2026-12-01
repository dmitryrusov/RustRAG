//! Integration tests for the lemma dictionary and the lemmatizer.
//!
//! The dictionary is built in-memory from the committed seed file, so the test
//! exercises the real writer, the real reader and the real lookup path — not a
//! stub. A full OpenCorpora dump is not shipped (it is ~1 GB); `dict build
//! --opencorpora` covers that path and is documented in the README.

use rustrag::ru_lemma::Source;
use rustrag::{DictBuilder, LemmaDb, Lemmatizer, Pos};

const SEED: &str = include_str!("../data/ru_seed.tsv");

fn seed_db() -> LemmaDb {
    let mut builder = DictBuilder::new();
    let added = builder.import_tsv(SEED).unwrap();
    assert!(added > 80, "seed must stay substantial, got {added}");
    LemmaDb::from_bytes(builder.build().unwrap()).unwrap()
}

#[test]
fn seed_dictionary_covers_every_pos_class() {
    let db = seed_db();
    assert!(db.entries() >= 80);

    let cases = [
        ("документами", "документ", Pos::Noun),
        ("Москвы", "москва", Pos::Noun),
        ("красного", "красный", Pos::Adjective),
        ("новые", "новый", Pos::Adjective),
        ("делает", "делать", Pos::Verb),
        ("отчёты", "отчет", Pos::Noun), // ё folded on both sides
    ];
    for (form, expected, pos) in cases {
        let hit = db.lookup(form);
        assert_eq!(hit.len(), 1, "{form} -> {hit:?}");
        assert_eq!(hit[0].0, expected, "{form}");
        assert_eq!(hit[0].1, pos, "{form}");
    }
}

#[test]
fn suppletive_and_indeclinable_forms_resolve() {
    let db = seed_db();
    assert_eq!(db.lookup("люди")[0].0, "человек");
    assert_eq!(db.lookup("лет")[0].0, "год");
    assert_eq!(db.lookup("пальто")[0].0, "пальто");
}

#[test]
fn homonyms_are_all_returned() {
    let db = seed_db();
    let hits = db.lookup("стали");
    assert_eq!(hits.len(), 2, "{hits:?}");
    let lemmas: Vec<&str> = hits.iter().map(|(l, _)| l.as_str()).collect();
    assert!(lemmas.contains(&"стать"));
    assert!(lemmas.contains(&"сталь"));
}

#[test]
fn lemmatizer_prefers_dictionary_and_falls_back_to_guessing() {
    let lemmatizer = Lemmatizer::new(Some(seed_db()));

    let hit = lemmatizer.lemma("Документами").unwrap();
    assert_eq!(hit.text, "документ");
    assert_eq!(hit.source, Source::Dictionary);

    // Not in the seed: the suffix guesser must still produce a candidate and
    // mark it as guessed rather than pretending it is confirmed.
    let guessed = lemmatizer.lemma("телекоммуникациями").unwrap();
    assert_eq!(guessed.source, Source::Guessed);
    assert!(
        guessed.text.starts_with("телекоммуникаци"),
        "{}",
        guessed.text
    );
}

#[test]
fn phrase_entities_are_lemmatized_token_by_token() {
    let lemmatizer = Lemmatizer::new(Some(seed_db()));
    let lemma = lemmatizer.lemma("ООО «Ромашка»").unwrap();
    // `ромашка` is not in the seed, so this stays a guess; the point is that the
    // phrase is reduced token by token, not treated as one word.
    assert_eq!(lemma.text.split_whitespace().count(), 2);
    assert_eq!(lemma.text.split_whitespace().next().unwrap(), "ооо");
}

#[test]
fn empty_and_punctuation_input_is_safe() {
    let lemmatizer = Lemmatizer::new(Some(seed_db()));
    assert!(lemmatizer.lemmas("").is_empty());
    assert!(lemmatizer.lemmas("   ").is_empty());
    assert!(lemmatizer.lemmas("— !!!").is_empty());
}
