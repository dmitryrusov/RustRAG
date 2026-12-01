//! Parity for the identity and multi-marker helpers.
//!
//! Vectors in `tests/golden/ids.jsonl` and `tests/golden/splits.jsonl` are
//! produced by the **real** the reference implementation functions (`compute_mdhash_id`,
//! `compute_args_hash`, `split_string_by_multi_markers`) through
//! `harness/gen_helpers.py`. Regenerate after changing the corpus:
//!
//! ```text
//! python harness/gen_helpers.py --out tests/golden --count 200
//! ```

use std::fs;
use std::path::PathBuf;

use rustrag::ids::{args_hash, content_id};
use rustrag::markers::split_by_multi_markers;

fn golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

fn rows(name: &str) -> Vec<serde_json::Value> {
    let path = golden_dir().join(name);
    let text =
        fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("golden row is valid JSON"))
        .collect()
}

#[test]
fn ids_match_python_golden_vectors() {
    let rows = rows("ids.jsonl");
    assert!(!rows.is_empty(), "ids.jsonl is empty");

    let mut failures = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        let prefix = row["prefix"].as_str().unwrap_or("");
        let expected = row["id"].as_str().unwrap_or("");
        let actual = match row["kind"].as_str() {
            Some("args") => {
                let args: Vec<String> = row["args"]
                    .as_array()
                    .expect("args array")
                    .iter()
                    .map(|v| v.as_str().unwrap_or("").to_string())
                    .collect();
                format!("{prefix}{}", args_hash(&args))
            }
            _ => content_id(row["text"].as_str().unwrap_or(""), prefix),
        };
        if actual != expected {
            failures.push(format!("row {index}: expected {expected}, got {actual}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} id vectors diverged:\n{}",
        failures.len(),
        rows.len(),
        failures
            .iter()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn multi_marker_split_matches_python_golden_vectors() {
    let rows = rows("splits.jsonl");
    assert!(!rows.is_empty(), "splits.jsonl is empty");

    let mut failures = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        let content = row["content"].as_str().unwrap_or("");
        let markers: Vec<String> = row["markers"]
            .as_array()
            .expect("markers array")
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        let expected: Vec<String> = row["pieces"]
            .as_array()
            .expect("pieces array")
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        let actual = split_by_multi_markers(content, &markers);
        if actual != expected {
            failures.push(format!(
                "row {index} (markers={markers:?}): expected {expected:?}, got {actual:?}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} split vectors diverged:\n{}",
        failures.len(),
        rows.len(),
        failures
            .iter()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn ids_are_stable_across_runs() {
    // A stored id must survive a rebuild: this is the migration contract.
    let id = content_id("Постоянный текст", "doc-");
    assert_eq!(id, content_id("Постоянный текст", "doc-"));
    assert_eq!(id.len(), "doc-".len() + 32);
}
