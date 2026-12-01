//! Parity for the noisy-JSON recovery layer.
//!
//! * `tests/golden/jsonfix.jsonl` — the pure shape helpers
//!   (`strip_markdown_code_fence`, `_first_structural_opener`,
//!   `_first_balanced_object_slice`) against the real Python functions.
//! * `tests/golden/repair.jsonl` — the whole `tolerant_load_json_dict` against
//!   the real function **with `json_repair` installed**. It was generated in a
//!   container from the wheel in `vendor/`; see `harness/repair.py`.
//!
//! The second file is the one that pins the repair parser: where the port and
//! `json_repair` disagree, the vector says so.

use std::fs;
use std::path::PathBuf;

use rustrag::jsonfix::{
    first_balanced_object_slice, first_structural_opener, strip_markdown_code_fence,
    tolerant_load_json_dict,
};
use serde_json::Value;

fn rows(name: &str) -> Vec<Value> {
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
fn shape_helpers_match_python_golden_vectors() {
    let rows = rows("jsonfix.jsonl");
    assert!(!rows.is_empty(), "jsonfix.jsonl is empty");

    let mut failures = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        let text = row["text"].as_str().unwrap_or("");

        let fence = strip_markdown_code_fence(text);
        let (opener, at) = first_structural_opener(text);
        let slice = first_balanced_object_slice(text);

        let expected_fence = row["fence"].as_str().unwrap_or("");
        let expected_opener = row["opener"].as_str().and_then(|s| s.chars().next());
        let expected_index = row["index"].as_i64().unwrap_or(-1);
        let expected_slice = row["slice"].as_str().unwrap_or("");

        if fence != expected_fence
            || opener != expected_opener
            || i64::from(at) != expected_index
            || slice != expected_slice
        {
            failures.push(format!(
                "row {index} input={text:?}\n  fence:  {fence:?} vs {expected_fence:?}\n  opener: {opener:?}@{at} vs {expected_opener:?}@{expected_index}\n  slice:  {slice:?} vs {expected_slice:?}"
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "{} of {} shape vectors diverged:\n\n{}",
        failures.len(),
        rows.len(),
        failures
            .iter()
            .take(6)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n\n")
    );
}

/// Inputs where the port and `json_repair` are known to disagree.
///
/// All three are degenerate fragment noise rather than model output. They are
/// listed explicitly instead of being removed from the corpus so the divergence
/// stays visible: if a future change makes one match, the test fails and the
/// entry must be deleted.
const KNOWN_DIVERGENCES: &[&str] = &[
    // json_repair invents the key `None{"a` by scanning for the last colon.
    "````'\t{None{\"a\": 1,}",
    // Leading `{{` plus trailing prose: json_repair unwraps the brace pair,
    // this port rejects an unbalanced slice whose object is still empty. The
    // same rule is what keeps `{{"a":1,}[1]` rejected, which matters more.
    "{{\"a\": 1,}\tHere is the result: |",
    // Backtick runs after a nested object: json_repair strips them, this port
    // keeps the bare token as an array element.
    "~~~{\"entities\":[:{\"a\": 1}```{\"entities\":[",
];

#[test]
fn tolerant_load_matches_python_with_json_repair() {
    let rows = rows("repair.jsonl");
    assert!(!rows.is_empty(), "repair.jsonl is empty");

    let mut failures = Vec::new();
    let mut matched_known = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        let text = row["text"].as_str().unwrap_or("");
        let expected = &row["out"];
        let actual = Value::Object(tolerant_load_json_dict(text));
        let differs = &actual != expected;
        let known = KNOWN_DIVERGENCES.contains(&text);

        if differs && known {
            continue;
        }
        if !differs && known {
            matched_known.push(text.to_string());
            continue;
        }
        if differs {
            failures.push(format!(
                "row {index}\n  input:    {text:?}\n  expected: {expected}\n  actual:   {actual}"
            ));
        }
    }

    assert!(
        matched_known.is_empty(),
        "these inputs now match json_repair and must be removed from KNOWN_DIVERGENCES: {matched_known:?}"
    );
    assert!(
        failures.is_empty(),
        "{} of {} repair vectors diverged:\n\n{}",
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
