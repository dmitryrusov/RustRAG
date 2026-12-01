//! Parity for the `cl100k_base` encoder against `tiktoken` itself.
//!
//! `tests/golden/tiktoken.jsonl` holds 280 texts with their real token counts
//! (see `harness/gen_tiktoken.py`). Counts are compared, not ids: a wrong
//! pre-tokenizer changes the count, so this pins both stages of the encoder.

use std::fs;
use std::path::{Path, PathBuf};

use rustrag::tiktoken::Cl100k;
use serde_json::Value;

fn encoder() -> Cl100k {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/cl100k_base.tiktoken");
    Cl100k::from_file(&path).unwrap_or_else(|e| panic!("cannot load {}: {e}", path.display()))
}

fn rows() -> Vec<Value> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/tiktoken.jsonl");
    let text =
        fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("golden row is valid JSON"))
        .collect()
}

#[test]
fn counts_match_tiktoken() {
    let enc = encoder();
    let rows = rows();
    assert!(!rows.is_empty(), "tiktoken.jsonl is empty");

    let mut failures = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        let text = row["text"].as_str().unwrap_or("");
        let expected = row["tokens"].as_u64().unwrap_or(0) as usize;
        let actual = enc.count_text(text);
        if actual != expected {
            failures.push(format!(
                "row {index}: expected {expected}, got {actual}\n  text: {text:?}"
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "{} of {} token counts diverged:\n\n{}",
        failures.len(),
        rows.len(),
        failures
            .iter()
            .take(10)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n\n")
    );
}
