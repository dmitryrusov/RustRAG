//! Calibration of the optional LLM citation judge.
//!
//! This is a measurement harness, not a product test: it feeds
//! `data/factcheck_pairs.tsv` (hand-labelled sentence/chunk pairs) to the
//! real judge through [`rustrag::check_citations`] and compares the verdicts with
//! the human labels. The judge prompt, the answer-rewriting contract and the
//! product verdict semantics are untouched; nothing is written back.
//!
//! The test is skipped unless a provider is configured, exactly like
//! `tests/real_models.rs`:
//!
//! ```text
//! $env:RUSTRAG_TEST_LLM_URL   = "http://127.0.0.1:18081/v1"  # llama.cpp / Gemma
//! $env:RUSTRAG_TEST_LLM_MODEL = "gemma-4-e4b"
//! cargo test --offline --test factcheck_calibration -- --nocapture
//! ```
//!
//! It prints the confusion matrix and the per-category agreement and writes the
//! same data to `target/factcheck-calibration.json` (the path is printed).
//!
//! Every sentence and chunk in the TSV is original text written for this
//! harness; no source document was copied.
//!
//! The assertion floor is a regression guard, not a claim about the judge: the
//! judge is advisory, and a miss in any category is a warning for a human, not a
//! broken answer.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{json, Map, Value};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use rustrag::citations::verify_citations_with_content;
use rustrag::llm::{ChatClient, LlmConfig};
use rustrag::{check_citations, Verdict};

/// Minimum exact-agreement rate required of the judge on this set.
///
/// The original 42-pair set scored 41/42 = 0.976 with Gemma 4 E4B (Q4_K_M) on
/// llama.cpp. The floor stays at 0.90 after the set grew to 132 pairs so the
/// number remains comparable across stages: on the larger set it tolerates up
/// to 13 misses, while a real collapse still fails. It is deliberately not
/// lowered to the observed value: the judge is advisory and the point of the
/// floor is to catch a collapse, not to pin one model revision.
const MIN_AGREEMENT: f64 = 0.90;

/// One labelled pair from the TSV.
struct Pair {
    id: String,
    sentence: String,
    chunk: String,
    expected: Verdict,
    category: String,
}

/// One judged pair, ready for the report and the assertions.
struct Outcome {
    id: String,
    sentence: String,
    category: String,
    expected: Verdict,
    got: Option<Verdict>,
    reason: String,
}

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn parse_verdict(value: &str) -> Option<Verdict> {
    match value.trim() {
        "supported" => Some(Verdict::Supported),
        "contradicted" => Some(Verdict::Contradicted),
        "insufficient" => Some(Verdict::Insufficient),
        _ => None,
    }
}

fn verdict_name(verdict: Verdict) -> &'static str {
    match verdict {
        Verdict::Supported => "supported",
        Verdict::Contradicted => "contradicted",
        Verdict::Insufficient => "insufficient",
    }
}

/// Parse the TSV: `id`, `sentence`, `chunk`, `expected`, `note`.
///
/// The category is the part of `note` before the first colon, so the note stays
/// readable while the report can still group results.
fn load_pairs() -> Vec<Pair> {
    let path = manifest_dir().join("data/factcheck_pairs.tsv");
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
    let mut pairs = Vec::new();
    for (line_number, line) in text.lines().enumerate() {
        if line_number == 0 {
            assert!(
                line.starts_with("id\tsentence\tchunk\texpected\tnote"),
                "unexpected header in {}: {line}",
                path.display()
            );
            continue;
        }
        if line.trim().is_empty() {
            continue;
        }
        let columns: Vec<&str> = line.split('\t').collect();
        assert_eq!(
            columns.len(),
            5,
            "line {} of {} must have five tab-separated columns: {line}",
            line_number + 1,
            path.display()
        );
        let expected = parse_verdict(columns[3]).unwrap_or_else(|| {
            panic!(
                "line {} has an unknown expected verdict: {}",
                line_number + 1,
                columns[3]
            )
        });
        assert!(
            columns[1].contains("[1]"),
            "line {} has no [1] citation: {}",
            line_number + 1,
            columns[1]
        );
        let category = columns[4]
            .split(':')
            .next()
            .unwrap_or("uncategorised")
            .trim()
            .to_string();
        pairs.push(Pair {
            id: columns[0].trim().to_string(),
            sentence: columns[1].trim().to_string(),
            chunk: columns[2].trim().to_string(),
            expected,
            category,
        });
    }
    assert!(
        (120..=140).contains(&pairs.len()),
        "expected 120..=140 labelled pairs, found {}",
        pairs.len()
    );
    pairs
}

/// Offline shape check for the labelled set.
///
/// This is the only part of the harness that runs without a provider: the
/// agreement test below is env-gated, so `cargo test --offline --test
/// factcheck_calibration` would otherwise only parse the file inside the live
/// path. The check enforces the contract the live test relies on: the five
/// columns, unique ids, only the three verdicts, a balanced class count, one
/// unambiguous `[1]` citation per sentence, and prose in every row.
#[test]
fn factcheck_pairs_are_well_formed() {
    let path = manifest_dir().join("data/factcheck_pairs.tsv");
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));

    let mut lines = text.lines();
    assert_eq!(
        lines.next(),
        Some("id\tsentence\tchunk\texpected\tnote"),
        "unexpected header in {}",
        path.display()
    );

    let mut rows = 0usize;
    let mut ids = BTreeSet::new();
    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for (offset, line) in lines.enumerate() {
        let line_number = offset + 2;
        if line.trim().is_empty() {
            continue;
        }
        rows += 1;
        let columns: Vec<&str> = line.split('\t').collect();
        assert_eq!(
            columns.len(),
            5,
            "line {line_number} must have five tab-separated columns"
        );
        for (index, column) in columns.iter().enumerate() {
            assert!(
                !column.trim().is_empty(),
                "line {line_number} column {} is empty",
                index + 1
            );
        }
        let id = columns[0].trim();
        assert!(
            ids.insert(id.to_string()),
            "duplicate id {id} on line {line_number}"
        );
        let expected = parse_verdict(columns[3]).unwrap_or_else(|| {
            panic!(
                "line {line_number} has an unknown expected verdict: {}",
                columns[3]
            )
        });
        *counts.entry(verdict_name(expected)).or_insert(0) += 1;

        let sentence = columns[1];
        assert!(
            sentence.contains("[1]"),
            "line {line_number} has no [1] citation: {sentence}"
        );
        let without_citation = sentence.replace("[1]", "");
        assert!(
            !without_citation.contains('[') && !without_citation.contains(']'),
            "line {line_number} has brackets other than [1]: {sentence}"
        );
        assert!(
            sentence
                .chars()
                .any(|character| ('\u{0400}'..='\u{04FF}').contains(&character)),
            "line {line_number} does not contain prose: {sentence}"
        );
        assert!(
            !columns[2].contains('[') && !columns[2].contains(']'),
            "line {line_number} chunk must not contain citation brackets"
        );
    }

    assert!(
        (120..=140).contains(&rows),
        "expected 120..=140 labelled pairs, found {rows}"
    );
    for verdict in ["supported", "contradicted", "insufficient"] {
        let count = counts.get(verdict).copied().unwrap_or(0);
        assert!(
            (35..=50).contains(&count),
            "class {verdict} has {count} pairs, outside the balanced range 35..=50"
        );
    }
}

/// Judge every pair with `client` and return the verdict per pair, in order.
async fn judged_verdicts(
    client: &ChatClient,
    pairs: &[Pair],
    concurrency: usize,
) -> Vec<Option<Verdict>> {
    let semaphore = Arc::new(Semaphore::new(concurrency));
    let mut set = JoinSet::new();
    for (index, pair) in pairs.iter().enumerate() {
        let client = client.clone();
        let sentence = pair.sentence.clone();
        let chunk = pair.chunk.clone();
        let permit = semaphore.clone();
        set.spawn(async move {
            let _permit = permit.acquire_owned().await;
            let report = check_citations(&client, &sentence, &[(1, chunk)], concurrency).await;
            (index, report.checks.first().map(|check| check.verdict))
        });
    }
    let mut verdicts = vec![None; pairs.len()];
    while let Some(joined) = set.join_next().await {
        let (index, verdict) = joined.expect("judge task panicked");
        verdicts[index] = verdict;
    }
    verdicts
}

fn verdict_agreement(verdicts: &[Option<Verdict>], pairs: &[Pair]) -> (usize, f64) {
    let correct = verdicts
        .iter()
        .zip(pairs)
        .filter(|(got, pair)| **got == Some(pair.expected))
        .count();
    (correct, correct as f64 / pairs.len() as f64)
}

/// Live measurement of a second judge model (`RUSTRAG_TEST_JUDGE_URL`).
///
/// The product never requires two models: the judge falls back to the main LLM.
/// This harness exists to compare a second model with the same 132 labels and,
/// when `RUSTRAG_TEST_LLM_URL` also points at a provider, to report the
/// cross-model verdict agreement. It is skipped without a second endpoint.
#[tokio::test]
async fn second_judge_agrees_with_hand_labels() {
    let Ok(base_url) = std::env::var("RUSTRAG_TEST_JUDGE_URL") else {
        eprintln!("skipping second judge: RUSTRAG_TEST_JUDGE_URL is not set");
        return;
    };
    let model =
        std::env::var("RUSTRAG_TEST_JUDGE_MODEL").unwrap_or_else(|_| "second-judge".to_string());
    let concurrency = std::env::var("RUSTRAG_TEST_LLM_CONCURRENCY")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(4)
        .clamp(1, 8);
    let client = ChatClient::new(
        LlmConfig::new(base_url.clone(), model.clone())
            .with_timeout(120)
            .with_max_tokens(256),
    )
    .unwrap();
    let pairs = load_pairs();

    let verdicts = judged_verdicts(&client, &pairs, concurrency).await;
    let (correct, agreement) = verdict_agreement(&verdicts, &pairs);

    let mut categories: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (pair, got) in pairs.iter().zip(&verdicts) {
        let entry = categories.entry(pair.category.clone()).or_insert((0, 0));
        entry.0 += 1;
        if *got == Some(pair.expected) {
            entry.1 += 1;
        }
    }

    let mut table = String::new();
    let _ = writeln!(
        table,
        "second judge calibration: model={model} base_url={base_url} pairs={} concurrency={concurrency}",
        pairs.len()
    );
    let _ = writeln!(table, "category agreement:");
    for (category, (total, right)) in &categories {
        let _ = writeln!(
            table,
            "  {category:22} {right}/{total} = {:.3}",
            *right as f64 / *total as f64
        );
    }
    let _ = writeln!(table, "mismatches:");
    let mut mismatches = 0;
    for (pair, got) in pairs.iter().zip(&verdicts) {
        if *got == Some(pair.expected) {
            continue;
        }
        mismatches += 1;
        let _ = writeln!(
            table,
            "  {} [{}] expected={} got={}",
            pair.id,
            pair.category,
            verdict_name(pair.expected),
            got.map(verdict_name).unwrap_or("error")
        );
    }
    if mismatches == 0 {
        let _ = writeln!(table, "  (none)");
    }
    let _ = writeln!(
        table,
        "agreement = {correct}/{} = {agreement:.4} (floor {MIN_AGREEMENT:.2})",
        pairs.len()
    );

    // A second endpoint alone cannot compare models; when the main provider is
    // configured too, report how often the two judges reach the same verdict.
    if let Ok(main_url) = std::env::var("RUSTRAG_TEST_LLM_URL") {
        let main_model =
            std::env::var("RUSTRAG_TEST_LLM_MODEL").unwrap_or_else(|_| "gemma-4-e4b".to_string());
        if let Ok(main) = ChatClient::new(
            LlmConfig::new(main_url, main_model)
                .with_timeout(120)
                .with_max_tokens(256),
        ) {
            let main_verdicts = judged_verdicts(&main, &pairs, concurrency).await;
            let mut comparable = 0usize;
            let mut same = 0usize;
            for (left, right) in main_verdicts.iter().zip(&verdicts) {
                if let (Some(left), Some(right)) = (left, right) {
                    comparable += 1;
                    if left == right {
                        same += 1;
                    }
                }
            }
            let _ = writeln!(
                table,
                "cross-model exact agreement = {same}/{comparable} = {:.3}",
                same as f64 / comparable.max(1) as f64
            );
        }
    }

    println!("{table}");
    assert!(
        agreement >= MIN_AGREEMENT,
        "the second judge agreed with {correct}/{} pairs ({agreement:.4}), below the \
         {MIN_AGREEMENT:.2} floor",
        pairs.len()
    );
}

#[tokio::test]
async fn llm_judge_agrees_with_hand_labels() {
    let Ok(base_url) = std::env::var("RUSTRAG_TEST_LLM_URL") else {
        eprintln!("skipping fact-check calibration: RUSTRAG_TEST_LLM_URL is not set");
        return;
    };
    let model =
        std::env::var("RUSTRAG_TEST_LLM_MODEL").unwrap_or_else(|_| "gemma-4-e4b".to_string());
    let concurrency = std::env::var("RUSTRAG_TEST_LLM_CONCURRENCY")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(4)
        .clamp(1, 8);
    let client = ChatClient::new(
        LlmConfig::new(base_url.clone(), model.clone())
            .with_timeout(120)
            .with_max_tokens(256),
    )
    .unwrap();
    let pairs = load_pairs();

    // Build the same citation report the compat `/query` path builds: the
    // answer is the single citing sentence, one reference with its chunk text.
    // This proves the input is well-formed before anything is sent to a model.
    for pair in &pairs {
        let report = verify_citations_with_content(&pair.sentence, 1, &[(1, pair.chunk.as_str())]);
        assert!(report.verified, "{}: citation is not verified", pair.id);
        assert_eq!(report.cited, vec![1], "{}: expected [1]", pair.id);
        assert!(report.content_checked, "{}: chunk not checked", pair.id);
    }

    // One `check_citations` call per pair mirrors the compat path (`answer`
    // plus its cited chunk); the outer pool keeps the provider load at the same
    // concurrency that `check_citations` uses internally.
    let semaphore = Arc::new(Semaphore::new(concurrency));
    let mut set = JoinSet::new();
    for (index, pair) in pairs.iter().enumerate() {
        let client = client.clone();
        let sentence = pair.sentence.clone();
        let chunk = pair.chunk.clone();
        let permit = semaphore.clone();
        set.spawn(async move {
            let _permit = permit.acquire_owned().await;
            let report = check_citations(&client, &sentence, &[(1, chunk)], concurrency).await;
            (index, report)
        });
    }
    let mut reports: Vec<Option<rustrag::FactCheckReport>> = Vec::new();
    reports.resize_with(pairs.len(), || None);
    while let Some(joined) = set.join_next().await {
        let (index, report) = joined.expect("judge task panicked");
        reports[index] = Some(report);
    }

    let mut outcomes = Vec::with_capacity(pairs.len());
    for (pair, report) in pairs.iter().zip(reports) {
        let report = report.unwrap_or_default();
        let (got, reason) = match report.checks.first() {
            Some(check) => (Some(check.verdict), check.reason.clone()),
            None => (
                None,
                if report.errors.is_empty() {
                    "the judge returned no verdict".to_string()
                } else {
                    report.errors.join("; ")
                },
            ),
        };
        outcomes.push(Outcome {
            id: pair.id.clone(),
            sentence: pair.sentence.clone(),
            category: pair.category.clone(),
            expected: pair.expected,
            got,
            reason,
        });
    }

    let total = outcomes.len();
    let correct = outcomes
        .iter()
        .filter(|outcome| outcome.got == Some(outcome.expected))
        .count();
    let agreement = correct as f64 / total as f64;

    // Confusion matrix: expected (rows) -> got (columns), `error` for no verdict.
    let mut confusion: BTreeMap<&'static str, BTreeMap<String, usize>> = BTreeMap::new();
    for expected in ["supported", "contradicted", "insufficient"] {
        confusion.insert(expected, BTreeMap::new());
    }
    for outcome in &outcomes {
        let got = outcome.got.map_or_else(
            || "error".to_string(),
            |verdict| verdict_name(verdict).to_string(),
        );
        *confusion
            .get_mut(verdict_name(outcome.expected))
            .expect("expected verdict row")
            .entry(got)
            .or_insert(0) += 1;
    }

    // Per-category agreement: which kinds of claim the judge misses.
    let mut categories: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for outcome in &outcomes {
        let entry = categories.entry(outcome.category.clone()).or_insert((0, 0));
        entry.0 += 1;
        if outcome.got == Some(outcome.expected) {
            entry.1 += 1;
        }
    }

    let mut table = String::new();
    let _ = writeln!(
        table,
        "factcheck calibration: model={model} base_url={base_url} pairs={total} concurrency={concurrency}"
    );
    let _ = writeln!(table, "confusion matrix (rows expected, columns got):");
    let columns = ["supported", "contradicted", "insufficient", "error"];
    let _ = writeln!(
        table,
        "  {:14}{:>12}{:>14}{:>14}{:>8}",
        "", columns[0], columns[1], columns[2], columns[3]
    );
    for (expected, row) in &confusion {
        let _ = writeln!(
            table,
            "  {expected:14}{:>12}{:>14}{:>14}{:>8}",
            row.get("supported").copied().unwrap_or(0),
            row.get("contradicted").copied().unwrap_or(0),
            row.get("insufficient").copied().unwrap_or(0),
            row.get("error").copied().unwrap_or(0)
        );
    }
    let _ = writeln!(table, "category agreement:");
    for (category, (category_total, category_correct)) in &categories {
        let _ = writeln!(
            table,
            "  {category:22} {category_correct}/{category_total} = {:.3}",
            *category_correct as f64 / *category_total as f64
        );
    }
    let _ = writeln!(table, "mismatches:");
    let mut mismatches = 0;
    for outcome in &outcomes {
        if outcome.got == Some(outcome.expected) {
            continue;
        }
        mismatches += 1;
        let got = outcome.got.map_or_else(
            || "error".to_string(),
            |verdict| verdict_name(verdict).to_string(),
        );
        let _ = writeln!(
            table,
            "  {} [{}] expected={} got={} reason={}",
            outcome.id,
            outcome.category,
            verdict_name(outcome.expected),
            got,
            outcome.reason
        );
    }
    if mismatches == 0 {
        let _ = writeln!(table, "  (none)");
    }
    let _ = writeln!(
        table,
        "agreement = {correct}/{total} = {agreement:.4} (floor {MIN_AGREEMENT:.2})"
    );

    // The JSON report keeps the per-pair evidence for a human, not for a test.
    let pair_values: Vec<Value> = outcomes
        .iter()
        .map(|outcome| {
            json!({
                "id": outcome.id,
                "category": outcome.category,
                "sentence": outcome.sentence,
                "expected": verdict_name(outcome.expected),
                "got": outcome.got.map(verdict_name).unwrap_or("error"),
                "reason": outcome.reason,
                "agree": outcome.got == Some(outcome.expected),
            })
        })
        .collect();
    let mut category_values = Map::new();
    for (category, (category_total, category_correct)) in &categories {
        category_values.insert(
            category.clone(),
            json!({
                "total": category_total,
                "correct": category_correct,
                "agreement": *category_correct as f64 / *category_total as f64,
            }),
        );
    }
    let confusion_values: Map<String, Value> = confusion
        .iter()
        .map(|(expected, row)| {
            let row_values: Map<String, Value> =
                ["supported", "contradicted", "insufficient", "error"]
                    .iter()
                    .map(|got| {
                        (
                            (*got).to_string(),
                            json!(row.get(*got).copied().unwrap_or(0)),
                        )
                    })
                    .collect();
            (expected.to_string(), Value::Object(row_values))
        })
        .collect();
    let report = json!({
        "model": model,
        "base_url": base_url,
        "concurrency": concurrency,
        "total": total,
        "correct": correct,
        "agreement": agreement,
        "floor": MIN_AGREEMENT,
        "confusion": confusion_values,
        "categories": category_values,
        "pairs": pair_values,
    });
    let report_path = manifest_dir()
        .join("target")
        .join("factcheck-calibration.json");
    if let Some(parent) = report_path.parent() {
        fs::create_dir_all(parent).expect("cannot create the target directory");
    }
    fs::write(&report_path, format!("{report:#}\n")).expect("cannot write the calibration report");

    println!("{table}");
    println!("report: {}", report_path.display());

    assert!(
        agreement >= MIN_AGREEMENT,
        "the judge agreed with {correct}/{total} pairs ({agreement:.4}), below the \
         {MIN_AGREEMENT:.2} floor; see {}",
        report_path.display()
    );
}
