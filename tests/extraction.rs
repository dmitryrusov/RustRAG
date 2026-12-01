//! Parity for JSON extraction record processing.
//!
//! Vectors in `tests/golden/extraction.jsonl` come from the real
//! `_process_json_extraction_result` in the reference operate module, called with an
//! already-parsed payload (see `harness/extraction.py`). The Rust port has the
//! same shape: it takes a `serde_json::Value` and returns records.
//!
//! Out of scope, documented: raw-model JSON recovery (`tolerant_load_json_dict`,
//! `json_repair`) and LaTeX `\f`/`\b` repair. Payloads here are clean.

use std::fs;
use std::path::PathBuf;

use rustrag::extract::process_json_extraction;
use serde_json::{json, Map, Value};

fn rows() -> Vec<Value> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/extraction.jsonl");
    let text =
        fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("golden row is valid JSON"))
        .collect()
}

fn entity_json(record: &rustrag::EntityRecord) -> Value {
    json!({
        "entity_name": record.entity_name,
        "entity_type": record.entity_type,
        "description": record.description,
        "source_id": record.source_id,
        "file_path": record.file_path,
        "timestamp": record.timestamp,
    })
}

fn relation_json(record: &rustrag::RelationRecord) -> Value {
    json!({
        "src_id": record.src_id,
        "tgt_id": record.tgt_id,
        "weight": record.weight,
        "description": record.description,
        "keywords": record.keywords,
        "source_id": record.source_id,
        "file_path": record.file_path,
        "timestamp": record.timestamp,
    })
}

fn serialize(extraction: &rustrag::Extraction) -> (Value, Value) {
    let mut nodes = Map::new();
    for (name, records) in &extraction.nodes {
        nodes.insert(
            name.clone(),
            Value::Array(records.iter().map(entity_json).collect()),
        );
    }
    let mut edges: Vec<Value> = extraction
        .edges
        .iter()
        .map(|((src, tgt), records)| {
            json!({
                "src": src,
                "tgt": tgt,
                "records": records.iter().map(relation_json).collect::<Vec<_>>(),
            })
        })
        .collect();
    edges.sort_by(|a, b| {
        (a["src"].as_str(), a["tgt"].as_str()).cmp(&(b["src"].as_str(), b["tgt"].as_str()))
    });
    (Value::Object(nodes), Value::Array(edges))
}

#[test]
fn extraction_matches_python_golden_vectors() {
    let rows = rows();
    assert!(!rows.is_empty(), "extraction.jsonl is empty");

    let mut failures = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        let parsed = &row["parsed"];
        let chunk_key = row["chunk_key"].as_str().unwrap_or("");
        let timestamp = row["timestamp"].as_i64().unwrap_or(0);
        let file_path = row["file_path"].as_str().unwrap_or("");

        let extraction = process_json_extraction(parsed, chunk_key, timestamp, file_path);
        let (nodes, edges) = serialize(&extraction);

        if nodes != row["nodes"] || edges != row["edges"] {
            failures.push(format!(
                "row {index} ({chunk_key})\n  payload:  {parsed}\n  expected nodes: {}\n  actual nodes:   {nodes}\n  expected edges: {}\n  actual edges:   {edges}",
                row["nodes"], row["edges"]
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "{} of {} extraction vectors diverged:\n\n{}",
        failures.len(),
        rows.len(),
        failures
            .iter()
            .take(4)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n\n")
    );
}

#[test]
fn empty_payload_yields_nothing() {
    let extraction = process_json_extraction(&json!({}), "c", 0, "f");
    assert!(extraction.is_empty());
}
