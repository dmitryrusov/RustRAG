//! Legal lexical layer: identifiers, synonyms, negation, editions.
//!
//! These tests pin the behaviour the retrieval stage depends on:
//!
//! * references survive tokenization as whole keyword terms;
//! * abbreviations and full code names meet at one canonical term;
//! * `не подлежит` does not degenerate into `подлежит`;
//! * word order is visible through bigrams;
//! * a one-word chunk cannot outrank a paragraph;
//! * superseded, contradictory editions are separated by date, not merged.

use std::collections::BTreeMap;

use rustrag::bm25::{Analysis, Analyzer, Bm25Index, Bm25Params};
use rustrag::edition::{resolve_windows, Date, DocumentMeta, SynonymTable};
use rustrag::legal::{extract_refs, keyword_terms, RefKind, Reference};
use rustrag::surname::surname_key;
use rustrag::{DictBuilder, LemmaDb, Lemmatizer};

const LEGAL_TSV: &str = "\
подлежит\tподлежать\tVERB\n\
подлежать\tподлежать\tVERB\n\
ответственность\tответственность\tNOUN\n\
применение\tприменение\tNOUN\n\
применению\tприменение\tNOUN\n\
трудового\tтрудовой\tADJF\n\
трудовой\tтрудовой\tADJF\n\
договора\tдоговор\tNOUN\n\
договор\tдоговор\tNOUN\n\
расторжение\tрасторжение\tNOUN\n\
расторжения\tрасторжение\tNOUN\n\
увольнение\tувольнение\tNOUN\n\
увольнения\tувольнение\tNOUN\n\
уволить\tуволить\tINFN\n\
работник\tработник\tNOUN\n\
работника\tработник\tNOUN\n\
инициативе\tинициатива\tNOUN\n\
работодателя\tработодатель\tNOUN\n\
";

fn analyzer() -> Analyzer {
    let mut builder = DictBuilder::new();
    builder.import_tsv(LEGAL_TSV).unwrap();
    let db = LemmaDb::from_bytes(builder.build().unwrap()).unwrap();
    Analyzer::new(Lemmatizer::new(Some(db)))
}

fn weighted(analysis: &Analysis) -> Vec<(String, f64)> {
    let mut map: BTreeMap<String, f64> = BTreeMap::new();
    for term in analysis.body.iter().chain(analysis.keywords.iter()) {
        map.insert(term.clone(), 1.0);
    }
    map.into_iter().collect()
}

fn contains(terms: &[String], expected: &str) -> bool {
    terms.iter().any(|term| term == expected)
}

#[test]
fn article_keeps_its_number_and_code() {
    let text = "В силу ст. 395 ГК РФ должник отвечает.";
    let refs = extract_refs(text, None);
    assert_eq!(refs.len(), 1);
    assert_eq!(refs[0].kind, RefKind::Article);
    assert_eq!(refs[0].number, "395");
    assert_eq!(refs[0].code.as_deref(), Some("gk_rf"));
    assert_eq!(refs[0].terms, vec!["art_395", "gk_rf_395"]);

    let keywords = keyword_terms(text, None);
    assert!(contains(&keywords, "art_395"), "{keywords:?}");
    assert!(contains(&keywords, "gk_rf_395"), "{keywords:?}");
    assert!(contains(&keywords, "gk_rf"), "{keywords:?}");
}

#[test]
fn abbreviation_and_full_name_collapse_to_one_term() {
    let short = keyword_terms("ГК РФ", None);
    let full = keyword_terms("Гражданский кодекс Российской Федерации", None);
    assert_eq!(short, vec!["gk_rf"]);
    assert_eq!(full, short);

    for (text, term) in [
        ("ГПК РФ", "gpk_rf"),
        ("АПК РФ", "apk_rf"),
        ("КоАП РФ", "koap_rf"),
        ("ЗК РФ", "zk_rf"),
        ("ЛК РФ", "lk_rf"),
        ("ГрК РФ", "grk_rf"),
    ] {
        assert_eq!(keyword_terms(text, None), vec![term], "{text}");
    }
}

#[test]
fn hierarchy_attaches_part_and_paragraph_to_the_article() {
    let keywords = keyword_terms("п. 2 ч. 1 ст. 78 ТК РФ", None);
    for expected in [
        "art_78",
        "tk_rf_78",
        "tk_rf_78_ch1",
        "tk_rf_78_p2",
        "p_2",
        "ch_1",
    ] {
        assert!(
            contains(&keywords, expected),
            "missing {expected}: {keywords:?}"
        );
    }
}

#[test]
fn only_hierarchical_references_inherit_a_code() {
    let text = "ст. 395 ГК РФ; п. 2 ч. 1 ст. 78 ТК РФ; № 14-ФЗ; \
                дело № А40-123456/2023; артикул A-123; в редакции от 01.01.2024";
    let refs = extract_refs(text, None);
    for reference in &refs {
        match reference.kind {
            RefKind::Article => assert!(reference.code.is_some(), "{reference:?}"),
            RefKind::Paragraph | RefKind::Part => {
                assert_eq!(reference.code.as_deref(), Some("tk_rf"), "{reference:?}")
            }
            RefKind::Law | RefKind::Case | RefKind::Sku | RefKind::Edition => {
                assert_eq!(reference.code, None, "{reference:?}")
            }
            RefKind::SubordinateAct | RefKind::Standard | RefKind::CourtAct => {}
            RefKind::Subparagraph => {}
        }
    }
}

#[test]
fn laws_cases_editions_and_decimal_articles_are_terms() {
    let law = keyword_terms("Федеральный закон от 26.12.1995 № 208-ФЗ", None);
    assert!(contains(&law, "fz_208"), "{law:?}");

    let short_law = keyword_terms("№ 14-ФЗ", None);
    assert!(contains(&short_law, "fz_14"), "{short_law:?}");

    let case = keyword_terms("дело № А40-123456/2023", None);
    assert!(contains(&case, "case_a40_123456_2023"), "{case:?}");

    let case_without_sign = keyword_terms("дело А40-123456/2023", None);
    assert!(
        contains(&case_without_sign, "case_a40_123456_2023"),
        "{case_without_sign:?}"
    );

    let latin_case = keyword_terms("№ A40-123456/2023", None);
    assert!(
        contains(&latin_case, "case_a40_123456_2023"),
        "{latin_case:?}"
    );

    let sku = keyword_terms("артикул A-123", None);
    assert!(contains(&sku, "sku_a_123"), "{sku:?}");

    let edition = keyword_terms("в редакции от 01.01.2024", None);
    assert!(contains(&edition, "ed_20240101"), "{edition:?}");

    let decimal = keyword_terms("ст. 5.1", None);
    assert!(contains(&decimal, "art_5_1"), "{decimal:?}");
}

#[test]
fn plain_numbers_are_not_mistaken_for_references() {
    let keywords = keyword_terms("Цена 395 рублей за штуку", None);
    assert!(!contains(&keywords, "art_395"), "{keywords:?}");
    assert!(keywords.is_empty(), "{keywords:?}");
}

#[test]
fn surname_forms_meet_at_one_keyword() {
    assert_eq!(surname_key("Иванов"), surname_key("Иванова"));
    let male = keyword_terms("Дело Иванова рассмотрено", None);
    let female = keyword_terms("Дело Ивановой рассмотрено", None);
    assert!(contains(&male, "surname_иванов"), "{male:?}");
    assert!(contains(&female, "surname_иванов"), "{female:?}");
}

#[test]
fn negation_survives_analysis_and_changes_the_ranking() {
    let analyzer = analyzer();
    let negative = analyzer.analyze("ответственность не подлежит применению", None);
    assert!(contains(&negative.body, "не"), "{:?}", negative.body);
    assert!(
        contains(&negative.body, "не_подлежать"),
        "{:?}",
        negative.body
    );

    let mut index = Bm25Index::new(Bm25Params::default());
    index
        .add_document("neg", &negative, &DocumentMeta::default())
        .unwrap();
    index
        .add_document(
            "pos",
            &analyzer.analyze("ответственность подлежит применению", None),
            &DocumentMeta::default(),
        )
        .unwrap();
    let hits = index.search(&analyzer.analyze("не подлежит", None).body, 2);
    assert_eq!(hits[0].doc_id, "neg");
    assert!(hits[0].score > hits[1].score);
}

#[test]
fn bigrams_make_word_order_visible() {
    let analyzer = analyzer().with_phrases(true);
    let direct = analyzer.analyze("трудовой договор расторгнут", None);
    let reversed = analyzer.analyze("договор трудовой расторгнут", None);
    assert!(contains(&direct.body, "трудовой+договор"));
    assert!(contains(&reversed.body, "договор+трудовой"));

    let mut index = Bm25Index::new(Bm25Params::default());
    index
        .add_document("direct", &direct, &DocumentMeta::default())
        .unwrap();
    index
        .add_document("reversed", &reversed, &DocumentMeta::default())
        .unwrap();
    let hits = index.search(&analyzer.analyze("трудовой договор", None).body, 2);
    assert_eq!(hits[0].doc_id, "direct");
}

#[test]
fn keyword_field_beats_a_plain_number() {
    let analyzer = analyzer();
    let citation = analyzer.analyze("В силу ст. 395 ГК РФ должник отвечает.", None);
    let price = analyzer.analyze("Цена 395 рублей за штуку.", None);

    let mut index = Bm25Index::new(Bm25Params::legal());
    index
        .add_document("citation", &citation, &DocumentMeta::default())
        .unwrap();
    index
        .add_document("price", &price, &DocumentMeta::default())
        .unwrap();
    let query = analyzer.analyze("ст. 395", None);
    let hits = index.search_weighted(&weighted(&query), 2, None);
    assert_eq!(hits[0].doc_id, "citation");
}

#[test]
fn length_floor_stops_one_word_chunks_from_winning() {
    let rare = "электроотрицательность".to_string();
    let short = vec![rare.clone()];
    let mut long: Vec<String> = (0..96).map(|i| format!("w{i}")).collect();
    long.extend(std::iter::repeat_n(rare.clone(), 4));

    let search = |params| {
        let mut index = Bm25Index::new(params);
        index.add("short", &short).unwrap();
        index.add("long", &long).unwrap();
        index.search(std::slice::from_ref(&rare), 2)
    };

    assert_eq!(search(Bm25Params::default())[0].doc_id, "short");
    assert_eq!(
        search(Bm25Params {
            min_len: 32,
            ..Bm25Params::default()
        })[0]
            .doc_id,
        "long"
    );
}

#[test]
fn contradictory_editions_are_separated_by_date() {
    let analyzer = analyzer();
    let mut metas = vec![
        DocumentMeta {
            work: Some("gk_rf_395".into()),
            edition: Some(Date::parse("2020-01-01").unwrap()),
            ..Default::default()
        },
        DocumentMeta {
            work: Some("gk_rf_395".into()),
            edition: Some(Date::parse("2024-01-01").unwrap()),
            ..Default::default()
        },
    ];
    resolve_windows(&mut metas);
    assert_eq!(metas[0].valid_to, Some(Date::parse("2024-01-01").unwrap()));
    assert_eq!(metas[1].valid_to, None);

    let old = analyzer.analyze(
        "Статья 395. Должник подлежит ответственности.",
        Some("gk_rf"),
    );
    let new = analyzer.analyze(
        "Статья 395. Должник не подлежит ответственности.",
        Some("gk_rf"),
    );
    let mut index = Bm25Index::new(Bm25Params::legal());
    index.add_document("old", &old, &metas[0]).unwrap();
    index.add_document("new", &new, &metas[1]).unwrap();

    let query = analyzer.analyze("не подлежит", None);
    let at_2020 = index.search_weighted(
        &weighted(&query),
        5,
        Some(Date::parse("2020-06-01").unwrap()),
    );
    let at_2024 = index.search_weighted(
        &weighted(&query),
        5,
        Some(Date::parse("2024-06-01").unwrap()),
    );
    assert_eq!(at_2020.len(), 1);
    assert_eq!(at_2020[0].doc_id, "old");
    assert_eq!(at_2024.len(), 1);
    assert_eq!(at_2024[0].doc_id, "new");
}

#[test]
fn repeated_edition_text_is_counted_once() {
    let analyzer = analyzer();
    let text = "Должник подлежит ответственности.";
    let analysis = analyzer.analyze(text, Some("gk_rf"));
    let mut index = Bm25Index::new(Bm25Params::default());
    let hash = rustrag::content_id(text, "");
    let old = DocumentMeta {
        work: Some("gk_rf_395".into()),
        edition: Some(Date::parse("2020-01-01").unwrap()),
        content_hash: Some(hash.clone()),
        ..Default::default()
    };
    let new = DocumentMeta {
        work: Some("gk_rf_395".into()),
        edition: Some(Date::parse("2024-01-01").unwrap()),
        content_hash: Some(hash),
        ..Default::default()
    };
    assert!(index.add_document("a", &analysis, &old).unwrap());
    assert!(!index.add_document("b", &analysis, &new).unwrap());
    assert_eq!(index.len(), 1);

    // The surviving copy carries the union of both windows, so the work does
    // not vanish from a current search just because the older file came first.
    let query = analyzer.analyze("подлежит", None).body;
    assert_eq!(
        index.search_as_of(&query, 1, Date::parse("2026-01-01").unwrap())[0].doc_id,
        "a"
    );
    assert_eq!(
        index.search_as_of(&query, 1, Date::parse("2021-01-01").unwrap())[0].doc_id,
        "a"
    );
}

#[test]
fn thesaurus_bridges_the_lexical_gap() {
    let analyzer = analyzer();
    let table = SynonymTable::from_tsv(
        "увольнение\tуволить\n\
         увольнение\tрасторжение трудового договора\n",
    )
    .unwrap();

    // Query "уволить" must reach a document that only says "расторжение
    // трудового договора".
    let mut index = Bm25Index::new(Bm25Params::default());
    index
        .add_document(
            "dismissal",
            &analyzer.analyze(
                "Расторжение трудового договора по инициативе работодателя.",
                None,
            ),
            &DocumentMeta::default(),
        )
        .unwrap();
    index
        .add_document(
            "weather",
            &analyzer.analyze("Погода в Москве.", None),
            &DocumentMeta::default(),
        )
        .unwrap();

    let query = analyzer.analyze("уволить", None);
    let mut weighted_terms: BTreeMap<String, f64> = BTreeMap::new();
    for term in query.body.iter().chain(query.keywords.iter()) {
        weighted_terms.insert(term.clone(), 1.0);
    }
    for term in analyzer.expand("уволить", &table) {
        weighted_terms.entry(term).or_insert(0.5);
    }
    let weighted_terms: Vec<(String, f64)> = weighted_terms.into_iter().collect();
    let hits = index.search_weighted(&weighted_terms, 2, None);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].doc_id, "dismissal");

    // And the opposite direction: the phrase expands to "увольнение".
    let reverse = analyzer.expand("расторжение трудового договора", &table);
    assert!(
        reverse.iter().any(|term| term == "увольнение"),
        "{reverse:?}"
    );
}

fn reference_of(refs: &[Reference], kind: RefKind) -> &Reference {
    refs.iter()
        .find(|reference| reference.kind == kind)
        .unwrap_or_else(|| panic!("no {kind:?} reference in {refs:?}"))
}

#[test]
fn subordinate_acts_capture_number_and_issuer() {
    // The non-ASCII prefix is longer in bytes than in characters: the span must
    // stay on char indices.
    let text = "Согласно Постановлению Правительства РФ от 01.01.2024 № 123 принят порядок.";
    let refs = extract_refs(text, None);
    let act = reference_of(&refs, RefKind::SubordinateAct);
    assert_eq!(act.number, "123");
    assert_eq!(act.code.as_deref(), Some("pp_rf"));
    assert_eq!(act.terms, vec!["act_123", "pp_rf_123"]);
    assert_eq!(act.start, "Согласно ".chars().count());
    assert_eq!(act.end, act.start + act.raw.chars().count());

    let keywords = keyword_terms(text, None);
    for expected in ["act_123", "pp_rf_123", "pp_rf"] {
        assert!(
            contains(&keywords, expected),
            "missing {expected}: {keywords:?}"
        );
    }

    let order_refs = extract_refs("Распоряжение Правительства РФ № 45-р", None);
    let order = reference_of(&order_refs, RefKind::SubordinateAct);
    assert_eq!(order.number, "45-р");
    assert_eq!(order.code.as_deref(), Some("pp_rf"));
    assert_eq!(order.terms, vec!["act_45_р", "pp_rf_45_р"]);

    let decree_refs = extract_refs("Указ Президента РФ от 15.03.2024 № 45", None);
    let decree = reference_of(&decree_refs, RefKind::SubordinateAct);
    assert_eq!(decree.number, "45");
    assert_eq!(decree.code.as_deref(), Some("up_rf"));
    assert_eq!(decree.terms, vec!["act_45", "up_rf_45"]);

    let minfin_refs = extract_refs("приказ Минфина России от 31.08.2018 г. № 41н", None);
    let minfin = reference_of(&minfin_refs, RefKind::SubordinateAct);
    assert_eq!(minfin.number, "41н");
    assert_eq!(minfin.code.as_deref(), Some("minfin"));
    assert_eq!(minfin.terms, vec!["act_41н", "minfin_41н"]);

    let fns_refs = extract_refs("письмо ФНС России № 123", None);
    let fns = reference_of(&fns_refs, RefKind::SubordinateAct);
    assert_eq!(fns.number, "123");
    assert_eq!(fns.code.as_deref(), Some("fns"));
    assert_eq!(fns.terms, vec!["act_123", "fns_123"]);
}

#[test]
fn standards_keep_their_family_and_number() {
    for (text, number, family, slug) in [
        ("ГОСТ 1234-2020", "1234-2020", "gost", "1234_2020"),
        ("СНиП 2.01.07-85", "2.01.07-85", "snip", "2_01_07_85"),
        ("СП 20.13330.2016", "20.13330.2016", "sp", "20_13330_2016"),
    ] {
        let refs = extract_refs(text, None);
        let standard = reference_of(&refs, RefKind::Standard);
        assert_eq!(standard.number, number, "{text}");
        assert_eq!(standard.code, None, "{text}");
        assert_eq!(
            standard.terms,
            vec![format!("std_{slug}"), format!("{family}_{slug}")],
            "{text}"
        );

        let keywords = keyword_terms(text, None);
        assert!(contains(&keywords, &format!("std_{slug}")), "{keywords:?}");
        assert!(
            contains(&keywords, &format!("{family}_{slug}")),
            "{keywords:?}"
        );
    }

    // A standard never inherits the document code.
    let guarded = extract_refs("Согласно ГОСТ 1234-2020 действует.", Some("gk_rf"));
    let standard = reference_of(&guarded, RefKind::Standard);
    assert_eq!(standard.code, None);
    assert_eq!(standard.start, "Согласно ".chars().count());
    assert_eq!(standard.end, standard.start + standard.raw.chars().count());
}

#[test]
fn court_acts_capture_case_or_instance() {
    let text = "Определение Арбитражного суда города Москвы от 01.01.2024 \
                по делу № А40-123456/2023";
    let refs = extract_refs(text, None);
    let arbitration = reference_of(&refs, RefKind::CourtAct);
    assert_eq!(arbitration.number, "А40-123456/2023");
    assert_eq!(arbitration.code.as_deref(), Some("arb_sud"));
    assert_eq!(
        arbitration.terms,
        vec!["court_a40_123456_2023", "arb_sud_a40_123456_2023"]
    );

    let appeal_refs = extract_refs(
        "Постановление суда апелляционной инстанции по делу № А40-77/2024",
        None,
    );
    let appeal = reference_of(&appeal_refs, RefKind::CourtAct);
    assert_eq!(appeal.number, "А40-77/2024");
    assert_eq!(appeal.code.as_deref(), Some("apel_sud"));
    assert_eq!(
        appeal.terms,
        vec!["court_a40_77_2024", "apel_sud_a40_77_2024"]
    );

    let cassation_text = "Постановление суда кассационной инстанции";
    let cassation_refs = extract_refs(cassation_text, None);
    let cassation = reference_of(&cassation_refs, RefKind::CourtAct);
    assert_eq!(cassation.number, "кассационной");
    assert_eq!(cassation.code.as_deref(), Some("kas_sud"));
    assert_eq!(cassation.terms, vec!["court_kas"]);
    let keywords = keyword_terms(cassation_text, None);
    for expected in ["court_kas", "kas_sud"] {
        assert!(
            contains(&keywords, expected),
            "missing {expected}: {keywords:?}"
        );
    }

    let decision_refs = extract_refs("Решение суда от 10.02.2025 по делу № 2-123/2025", None);
    let decision = reference_of(&decision_refs, RefKind::CourtAct);
    assert_eq!(decision.number, "2-123/2025");
    assert_eq!(decision.code, None);
    assert_eq!(decision.terms, vec!["court_2_123_2025"]);
}

#[test]
fn new_reference_kinds_are_legal_references_with_stable_names() {
    let text = "Постановление Правительства РФ № 123; ГОСТ 1234-2020; \
                постановление суда кассационной инстанции";
    let refs = extract_refs(text, None);
    let kinds: Vec<RefKind> = refs.iter().map(|reference| reference.kind).collect();
    for kind in [
        RefKind::SubordinateAct,
        RefKind::Standard,
        RefKind::CourtAct,
    ] {
        assert!(kinds.contains(&kind), "{kind:?} missing in {kinds:?}");
    }
    for reference in &refs {
        assert_eq!(
            rustrag::pipeline::extract::reference_kind(reference),
            "legal_reference"
        );
    }
    assert_eq!(RefKind::SubordinateAct.as_str(), "subordinate_act");
    assert_eq!(RefKind::Standard.as_str(), "standard");
    assert_eq!(RefKind::CourtAct.as_str(), "court_act");
}
