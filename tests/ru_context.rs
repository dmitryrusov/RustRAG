//! Contextual homonym ranking on a held-out UD sample.
//!
//! The frequency-first order is the baseline; the shipped `ru_context.tsv.gz`
//! must improve the top-1 choice on the contextual dev/test sample without
//! dropping any candidate. This is the measurement behind the 0.57.0 stage.

use std::path::PathBuf;

use rustrag::{ContextModel, LemmaDb, Lemmatizer};

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("data")
        .join(name)
}

/// The perceptron, when shipped, must beat the decision list on the same rows
/// and keep every candidate. Without the file the test is a no-op so a source
/// checkout without the trained model still builds.
#[test]
fn perceptron_context_model_improves_on_the_decision_list_if_shipped() {
    let path = data("ru_context_perceptron.tsv.gz");
    if !path.exists() {
        eprintln!("perceptron model not shipped; skipping");
        return;
    }
    let db = LemmaDb::open(&data("ru.lrdict.gz")).unwrap();
    let perceptron = rustrag::ru_context::PerceptronModel::load(&path).unwrap();
    assert!(!perceptron.is_empty());
    let baseline = Lemmatizer::new(Some(db));
    let decision = baseline
        .clone()
        .with_context_model(ContextModel::load(&data("ru_context.tsv.gz")).unwrap());
    let model = baseline.clone().with_perceptron(perceptron);

    let text = std::fs::read_to_string(data("ru_context_eval.tsv")).unwrap();
    let mut rows = 0usize;
    let mut baseline_top1 = 0usize;
    let mut decision_top1 = 0usize;
    let mut perceptron_top1 = 0usize;
    let mut perceptron_any = 0usize;
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(fields.len(), 4, "bad eval row: {line}");
        let (form, gold, previous, next) = (fields[0], fields[1], fields[2], fields[3]);
        let before = baseline.lemmas(form);
        if before.len() < 2 || !before.iter().any(|lemma| lemma.text == gold) {
            continue;
        }
        rows += 1;
        if before[0].text == gold {
            baseline_top1 += 1;
        }
        let previous = (!previous.is_empty()).then_some(previous);
        let next = (!next.is_empty()).then_some(next);
        let after_decision = decision.lemmas_in_context(previous, form, next);
        if after_decision[0].text == gold {
            decision_top1 += 1;
        }
        let after_model = model.lemmas_in_context(previous, form, next);
        assert_eq!(
            after_model.len(),
            before.len(),
            "candidate set changed for {form}"
        );
        if after_model[0].text == gold {
            perceptron_top1 += 1;
        }
        if after_model.iter().any(|lemma| lemma.text == gold) {
            perceptron_any += 1;
        }
    }
    assert!(rows >= 9_000, "too few contextual rows: {rows}");
    let baseline_rate = baseline_top1 as f64 / rows as f64;
    let decision_rate = decision_top1 as f64 / rows as f64;
    let model_rate = perceptron_top1 as f64 / rows as f64;
    eprintln!(
        "perceptron sample: rows={rows} baseline={baseline_rate:.4} \
         decision={decision_rate:.4} perceptron={model_rate:.4}"
    );
    assert!(
        model_rate >= 0.97,
        "perceptron top-1 {model_rate:.4} is below 0.97"
    );
    assert!(
        model_rate >= decision_rate,
        "perceptron {model_rate:.4} is worse than the decision list {decision_rate:.4}"
    );
    assert_eq!(perceptron_any, rows, "the perceptron dropped a candidate");
}

#[test]
fn context_model_improves_ambiguous_top1_without_losing_candidates() {
    let db = LemmaDb::open(&data("ru.lrdict.gz")).unwrap();
    let model = ContextModel::load(&data("ru_context.tsv.gz")).unwrap();
    assert!(!model.is_empty(), "context model must ship entries");
    assert!(
        model.len() >= 1_000,
        "unexpectedly small model: {}",
        model.len()
    );

    let baseline = Lemmatizer::new(Some(db));
    let contextual = baseline.clone().with_context_model(model);

    let text = std::fs::read_to_string(data("ru_context_eval.tsv")).unwrap();
    let mut rows = 0usize;
    let mut baseline_top1 = 0usize;
    let mut contextual_top1 = 0usize;
    let mut contextual_any = 0usize;
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(fields.len(), 4, "bad eval row: {line}");
        let (form, gold, previous, next) = (fields[0], fields[1], fields[2], fields[3]);
        let before = baseline.lemmas(form);
        if before.len() < 2 || !before.iter().any(|lemma| lemma.text == gold) {
            continue;
        }
        rows += 1;
        if before[0].text == gold {
            baseline_top1 += 1;
        }
        let after = contextual.lemmas_in_context(
            (!previous.is_empty()).then_some(previous),
            form,
            (!next.is_empty()).then_some(next),
        );
        assert_eq!(
            after.len(),
            before.len(),
            "candidate set changed for {form}"
        );
        if after[0].text == gold {
            contextual_top1 += 1;
        }
        if after.iter().any(|lemma| lemma.text == gold) {
            contextual_any += 1;
        }
    }
    assert!(rows >= 9_000, "too few contextual rows: {rows}");
    let baseline_rate = baseline_top1 as f64 / rows as f64;
    let contextual_rate = contextual_top1 as f64 / rows as f64;
    eprintln!(
        "contextual sample: rows={rows} baseline={baseline_rate:.4} context={contextual_rate:.4}"
    );
    assert!(
        baseline_rate >= 0.94,
        "frequency baseline dropped: {baseline_rate:.4}"
    );
    assert!(
        contextual_rate >= baseline_rate + 0.005,
        "context must improve top-1: {baseline_rate:.4} -> {contextual_rate:.4}"
    );
    assert_eq!(
        contextual_any, rows,
        "context ranking must keep the gold candidate"
    );

    // The canonical contrast the model exists for.
    let steel = contextual.lemmas_in_context(Some("из"), "стали", None);
    assert_eq!(steel[0].text, "сталь", "{steel:?}");
    let became = contextual.lemmas_in_context(Some("они"), "стали", None);
    assert_eq!(became[0].text, "стать", "{became:?}");

    // The BM25 analyzer must consume the same order, and the switch must be
    // able to turn it off for parity work.
    let analyzer = rustrag::Analyzer::new(
        baseline
            .clone()
            .with_context_model(ContextModel::load(&data("ru_context.tsv.gz")).unwrap()),
    );
    let terms = analyzer.terms("из стали");
    let steel = terms.iter().position(|term| term == "сталь").unwrap();
    let became = terms.iter().position(|term| term == "стать").unwrap();
    assert!(steel < became, "context order lost: {terms:?}");
    let plain = analyzer
        .clone()
        .with_context_homonymy(false)
        .terms("из стали");
    let steel = plain.iter().position(|term| term == "сталь").unwrap();
    let became = plain.iter().position(|term| term == "стать").unwrap();
    assert!(
        became < steel,
        "switch must restore frequency order: {plain:?}"
    );
}
