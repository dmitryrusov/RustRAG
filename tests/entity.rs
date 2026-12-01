//! Parity for the entity-name normalization contract.
//!
//! `tests/golden/entity.jsonl` is produced by the real
//! `normalize_extracted_info` (see `harness/gen_entity.py`). The corpus covers
//! tags, full-width characters, CJK spacing, quote pairs, non-breaking spaces,
//! line-break spellings and the numeric filters.
//!
//! One upstream layer is deliberately out of scope: `sanitize_text_for_encoding`
//! (HTML unescape, surrogate and control-character removal). The vectors avoid
//! HTML entities; that sanitizer is covered separately by the HTML tests.

use std::fs;
use std::path::PathBuf;

use rustrag::entity::{normalize_entity_name, normalize_extracted_info, NormalizeOptions};

fn golden(name: &str) -> Vec<serde_json::Value> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(name);
    let text =
        fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("golden row is valid JSON"))
        .collect()
}

#[test]
fn normalization_matches_python_golden_vectors() {
    let rows = golden("entity.jsonl");
    assert!(!rows.is_empty(), "entity.jsonl is empty");

    let mut failures = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        let text = row["text"].as_str().unwrap_or("");
        let opts = NormalizeOptions {
            remove_inner_quotes: row["remove_inner_quotes"].as_bool().unwrap_or(false),
            multiline: row["multiline"].as_bool().unwrap_or(false),
            final_space_pass: row["final_space_pass"].as_bool().unwrap_or(true),
        };
        let expected = row["out"].as_str().unwrap_or("");
        let actual = normalize_extracted_info(text, &opts);
        if actual != expected {
            failures.push(format!(
                "row {index} opts={opts:?}\n  input:    {text:?}\n  expected: {expected:?}\n  actual:   {actual:?}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} entity vectors diverged:\n\n{}",
        failures.len(),
        rows.len(),
        failures
            .iter()
            .take(8)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n\n")
    );
}

#[test]
fn entity_name_preset_is_single_line_with_inner_quote_removal() {
    // The preset is what entity ids are built from.
    let opts = NormalizeOptions::entity_name();
    assert!(opts.remove_inner_quotes);
    assert!(!opts.multiline);
    assert!(opts.final_space_pass);

    assert_eq!(
        normalize_entity_name("  ООО\t«Ромашка» ", true),
        "ООО «Ромашка»"
    );
    assert_eq!(normalize_entity_name("Apple \"苹果\"", true), "Apple苹果");
    assert_eq!(normalize_entity_name("42", true), "");
}

#[test]
fn merge_only_direction_is_documented_in_tests() {
    // Two spellings that differ only by a removed inner quote must normalize to
    // the same key: that is the direction the contract allows (merge, never
    // split). Swapping these would mean a rebuild splits a stored entity.
    let a = normalize_entity_name("Apple \"苹果\"", true);
    let b = normalize_entity_name("Apple 苹果", true);
    assert_eq!(a, b);
}

#[test]
fn html_unescape_matches_python_golden_vectors() {
    let rows = golden("html.jsonl");
    assert!(!rows.is_empty(), "html.jsonl is empty");

    let mut failures = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        let text = row["text"].as_str().unwrap_or("");
        let expected = row["out"].as_str().unwrap_or("");
        let actual = rustrag::html::unescape(text);
        if actual != expected {
            failures.push(format!(
                "row {index}\n  input:    {text:?}\n  expected: {expected:?}\n  actual:   {actual:?}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} html vectors diverged:\n\n{}",
        failures.len(),
        rows.len(),
        failures
            .iter()
            .take(8)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n\n")
    );
}

#[test]
fn sanitized_entity_name_matches_python_golden_vectors() {
    let rows = golden("entity_sanitized.jsonl");
    assert!(!rows.is_empty(), "entity_sanitized.jsonl is empty");

    let mut failures = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        let text = row["text"].as_str().unwrap_or("");
        let final_pass = row["final_space_pass"].as_bool().unwrap_or(true);
        let expected = row["out"].as_str().unwrap_or("");
        let actual = normalize_entity_name(text, final_pass);
        if actual != expected {
            failures.push(format!(
                "row {index} final_pass={final_pass}\n  input:    {text:?}\n  expected: {expected:?}\n  actual:   {actual:?}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} sanitized entity vectors diverged:\n\n{}",
        failures.len(),
        rows.len(),
        failures
            .iter()
            .take(8)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n\n")
    );
}
