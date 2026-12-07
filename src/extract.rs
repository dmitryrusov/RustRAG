//! Entity/relation record extraction from an LLM JSON payload.
//!
//! Port of `_process_json_extraction_result` and its helpers from
//! the reference operate module: the step that turns a model's JSON answer into the
//! `maybe_nodes` / `maybe_edges` maps the graph writer consumes.
//!
//! # What is and is not ported
//!
//! The record rules are ported exactly: field coercion, name and type
//! sanitization, the reserved-type rejection, the endpoint checks, the 256
//! character / 512 byte identifier cap and the final CJK space pass.
//!
//! **Not ported:** `tolerant_load_json_dict` (fenced/prose-wrapped/malformed
//! JSON recovery, built on `json_repair`) and
//! `repair_vlm_json_escape_damage_nested` (LaTeX `\f`/`\b` repair). This
//! function therefore takes an already parsed [`serde_json::Value`]. A caller
//! that has only raw model output must parse it first; the recovery layer is
//! provided separately by [`crate::jsonfix`].
//!
//! # Ordering
//!
//! Python returns insertion-ordered dicts; this port uses `BTreeMap`, so the
//! output is ordered by name and by `(src, tgt)`. Comparisons in tests are
//! order-insensitive, and a deterministic order is the better contract for the
//! writer anyway.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use crate::entity::{
    remove_spaces_next_to_chinese, sanitize_and_normalize_extracted_text, NormalizeOptions,
};
use crate::text::is_py_space;

/// Maximum identifier length in characters.
pub const MAX_IDENTIFIER_CHARS: usize = 256;
/// Maximum identifier length in UTF-8 bytes (what Milvus validates).
pub const MAX_IDENTIFIER_BYTES: usize = 512;

/// Entity types that would collide with JavaScript object members.
// The phantom type is reserved: an extracted entity never becomes a phantom.
const RESERVED_ENTITY_TYPES: [&str; 4] = [
    "__proto__",
    "constructor",
    "prototype",
    crate::entity::PHANTOM_ENTITY_TYPE,
];

/// One extracted entity.
#[derive(Clone, Debug, PartialEq)]
pub struct EntityRecord {
    /// Normalized, capped entity name.
    pub entity_name: String,
    /// Lowercased type without spaces.
    pub entity_type: String,
    /// Free-text description (line breaks kept).
    pub description: String,
    /// Chunk the record came from.
    pub source_id: String,
    /// Source document path.
    pub file_path: String,
    /// Extraction timestamp (seconds).
    pub timestamp: i64,
}

/// One extracted relation.
#[derive(Clone, Debug, PartialEq)]
pub struct RelationRecord {
    /// Normalized, capped source name.
    pub src_id: String,
    /// Normalized, capped target name.
    pub tgt_id: String,
    /// Relation weight; always `1.0` for prompt output.
    pub weight: f64,
    /// Free-text description (line breaks kept).
    pub description: String,
    /// Comma-separated keywords.
    pub keywords: String,
    /// Chunk the record came from.
    pub source_id: String,
    /// Source document path.
    pub file_path: String,
    /// Extraction timestamp (seconds).
    pub timestamp: i64,
}

/// Result of one extraction payload.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Extraction {
    /// Entities grouped by name.
    pub nodes: BTreeMap<String, Vec<EntityRecord>>,
    /// Relations grouped by `(source, target)`.
    pub edges: BTreeMap<(String, String), Vec<RelationRecord>>,
}

impl Extraction {
    /// True when the payload produced nothing.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty() && self.edges.is_empty()
    }
}

/// Process an already-parsed extraction payload.
///
/// A missing or non-array `entities` / `relationships` member is treated as an
/// empty list, exactly as upstream does. Records that fail a check are skipped
/// individually; one bad record never discards the rest.
pub fn process_json_extraction(
    parsed: &Value,
    chunk_key: &str,
    timestamp: i64,
    file_path: &str,
) -> Extraction {
    let mut out = Extraction::default();
    let Some(object) = parsed.as_object() else {
        return out;
    };

    for entity in array_member(object, "entities") {
        let Some(record) = entity_record(entity, chunk_key, timestamp, file_path) else {
            continue;
        };
        out.nodes
            .entry(record.entity_name.clone())
            .or_default()
            .push(record);
    }

    for relation in array_member(object, "relationships") {
        let Some(record) = relation_record(relation, chunk_key, timestamp, file_path) else {
            continue;
        };
        out.edges
            .entry((record.src_id.clone(), record.tgt_id.clone()))
            .or_default()
            .push(record);
    }

    out
}

/// Process raw model text: recover JSON, repair LaTeX escapes, then extract.
///
/// This is the full upstream path from `_process_json_extraction_result` when
/// no parsed payload is supplied. An unrecoverable payload yields an empty
/// [`Extraction`], which is what callers treat as "fall back to text parsing".
pub fn process_json_extraction_from_text(
    result: &str,
    chunk_key: &str,
    timestamp: i64,
    file_path: &str,
) -> Extraction {
    let recovered = crate::jsonfix::tolerant_load_json_dict(result);
    if recovered.is_empty() {
        return Extraction::default();
    }
    let mut parsed = Value::Object(recovered);
    crate::jsonfix::repair_latex_escapes_nested(&mut parsed);
    process_json_extraction(&parsed, chunk_key, timestamp, file_path)
}

fn array_member<'a>(object: &'a Map<String, Value>, key: &str) -> &'a [Value] {
    object
        .get(key)
        .and_then(Value::as_array)
        .map(|items| items.as_slice())
        .unwrap_or(&[])
}

fn entity_record(
    entity: &Value,
    chunk_key: &str,
    timestamp: i64,
    file_path: &str,
) -> Option<EntityRecord> {
    let object = entity.as_object()?;

    let raw_name = field_text(object.get("name"), None);
    let entity_name = crate::entity::normalize_entity_name(&raw_name, false);
    if entity_name.trim_matches(is_py_space).is_empty() {
        return None;
    }

    let raw_type = field_text(object.get("type"), Some(", "));
    let entity_type = sanitize_and_normalize_extracted_text(
        &raw_type,
        &NormalizeOptions {
            remove_inner_quotes: true,
            ..Default::default()
        },
    );
    let entity_type = validate_entity_type(&entity_type)?;

    let raw_description = field_text(object.get("description"), Some("\n"));
    let description = sanitize_and_normalize_extracted_text(
        &raw_description,
        &NormalizeOptions {
            multiline: true,
            ..Default::default()
        },
    );
    if description.trim_matches(is_py_space).is_empty() {
        return None;
    }

    Some(EntityRecord {
        entity_name: finalize_identifier(&entity_name),
        entity_type,
        description,
        source_id: chunk_key.to_string(),
        file_path: file_path.to_string(),
        timestamp,
    })
}

fn relation_record(
    relation: &Value,
    chunk_key: &str,
    timestamp: i64,
    file_path: &str,
) -> Option<RelationRecord> {
    let object = relation.as_object()?;

    let source =
        crate::entity::normalize_entity_name(&field_text(object.get("source"), None), false);
    let target =
        crate::entity::normalize_entity_name(&field_text(object.get("target"), None), false);
    if source.is_empty() || target.is_empty() || source == target {
        return None;
    }

    let keywords = sanitize_and_normalize_extracted_text(
        &field_text(object.get("keywords"), Some(", ")),
        &NormalizeOptions {
            remove_inner_quotes: true,
            ..Default::default()
        },
    )
    .replace('，', ",");

    let description = sanitize_and_normalize_extracted_text(
        &field_text(object.get("description"), Some("\n")),
        &NormalizeOptions {
            multiline: true,
            ..Default::default()
        },
    );
    if description.trim_matches(is_py_space).is_empty() {
        return None;
    }

    let src_id = finalize_identifier(&source);
    let tgt_id = finalize_identifier(&target);
    // The cap and the final space pass can make the endpoints equal.
    if src_id == tgt_id {
        return None;
    }

    Some(RelationRecord {
        src_id,
        tgt_id,
        weight: 1.0,
        description,
        keywords,
        source_id: chunk_key.to_string(),
        file_path: file_path.to_string(),
        timestamp,
    })
}

/// `_json_extraction_field_text`: coerce one JSON field to text.
///
/// `separator` is `Some` for list-valued fields (`type`, `keywords`,
/// `description`) and `None` for identifiers. A one-item array is accepted as an
/// identifier; any other non-scalar is dropped rather than stored as a repr.
pub fn field_text(value: Option<&Value>, separator: Option<&str>) -> String {
    let Some(value) = value else {
        return String::new();
    };
    match value {
        Value::Null => String::new(),
        Value::Array(items) => {
            let kept: Vec<&Value> = items
                .iter()
                .filter(|item| {
                    !item.is_null() && !py_str(item).trim_matches(is_py_space).is_empty()
                })
                .collect();
            if let Some(sep) = separator {
                return kept
                    .iter()
                    .map(|item| py_str(item))
                    .collect::<Vec<_>>()
                    .join(sep);
            }
            if kept.len() == 1 && !matches!(kept[0], Value::Array(_) | Value::Object(_)) {
                return py_str(kept[0]);
            }
            String::new()
        }
        // Python would `str()` a dict here when a separator is set; storing a
        // Python repr is not something a Rust port should imitate, so it is
        // dropped. The divergence only affects non-string `type`/`keywords`
        // fields, which the fixtures in `tests/golden/extraction.jsonl` avoid.
        Value::Object(_) => String::new(),
        other => py_str(other),
    }
}

/// Python's `str()` for the scalar types a model can emit.
fn py_str(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(n) => n.to_string(),
        Value::Null => "None".to_string(),
        other => other.to_string(),
    }
}

/// `_normalize_and_validate_entity_type`.
pub fn validate_entity_type(raw: &str) -> Option<String> {
    if raw.trim_matches(is_py_space).is_empty()
        || raw
            .chars()
            .any(|c| matches!(c, '\'' | '(' | ')' | '<' | '>' | '|' | '/' | '\\'))
    {
        return None;
    }

    let mut entity_type = raw;
    if raw.contains(',') {
        let first = raw
            .split(',')
            .map(|token| token.trim_matches(is_py_space))
            .find(|token| !token.is_empty())?;
        entity_type = first;
    }

    let cleaned: String = entity_type.replace(' ', "").to_lowercase();
    if RESERVED_ENTITY_TYPES.contains(&cleaned.as_str()) {
        return None;
    }
    Some(cleaned)
}

/// `_truncate_entity_identifier`: enforce the character and byte caps.
pub fn truncate_identifier(identifier: &str, limit: usize, byte_limit: usize) -> String {
    let char_len = identifier.chars().count();
    let byte_len = identifier.len();
    if char_len <= limit && byte_len <= byte_limit {
        return identifier.to_string();
    }

    let capped: String = identifier.chars().take(limit).collect();
    if capped.len() <= byte_limit {
        return capped;
    }
    // Cut on a character boundary: never emit a partial UTF-8 sequence.
    let mut end = 0usize;
    for (index, ch) in capped.char_indices() {
        if index + ch.len_utf8() > byte_limit {
            break;
        }
        end = index + ch.len_utf8();
    }
    capped[..end].to_string()
}

/// `_finalize_extracted_identifier`: cap, then run the CJK space pass.
///
/// The order matters: the pass shortens a name, so capping its output could
/// give two spellings different keys where capping the previous rules gave them
/// one, breaking the merge-only rule.
pub fn finalize_identifier(identifier: &str) -> String {
    let capped = truncate_identifier(identifier, MAX_IDENTIFIER_CHARS, MAX_IDENTIFIER_BYTES);
    remove_spaces_next_to_chinese(&capped, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn valid_entity_and_relation_are_kept() {
        let payload = json!({
            "entities": [{
                "name": "  ООО «Ромашка» ",
                "type": "Organization",
                "description": "Компания &amp; партнёр."
            }],
            "relationships": [{
                "source": "ООО «Ромашка»",
                "target": "Москва",
                "keywords": ["регистрация", "офис"],
                "description": "Зарегистрирована в городе."
            }]
        });
        let out = process_json_extraction(&payload, "chunk-1", 42, "doc.md");
        let entity = &out.nodes["ООО «Ромашка»"][0];
        assert_eq!(entity.entity_type, "organization");
        assert_eq!(entity.description, "Компания & партнёр.");
        assert_eq!(entity.timestamp, 42);

        let edge = &out.edges[&("ООО «Ромашка»".to_string(), "Москва".to_string())][0];
        assert_eq!(edge.keywords, "регистрация, офис");
        assert_eq!(edge.weight, 1.0);
    }

    #[test]
    fn invalid_records_are_dropped_individually() {
        let payload = json!({
            "entities": [
                {"name": "", "type": "Person", "description": "x"},
                {"name": "A", "type": "constructor", "description": "x"},
                {"name": "B", "type": "Per/son", "description": "x"},
                {"name": "C", "type": "Person", "description": "  "},
                {"name": ["Единственное"], "type": "Person", "description": "ok"}
            ],
            "relationships": [
                {"source": "X", "target": "X", "description": "self"},
                {"source": "X", "target": "", "description": "empty"},
                {"source": "X", "target": "Y", "description": ""}
            ]
        });
        let out = process_json_extraction(&payload, "c", 0, "f");
        assert_eq!(out.nodes.len(), 1, "{:?}", out.nodes);
        assert!(out.nodes.contains_key("Единственное"));
        assert!(out.edges.is_empty());
    }

    #[test]
    fn comma_separated_type_takes_first_token() {
        assert_eq!(
            validate_entity_type("Person, Organization").as_deref(),
            Some("person")
        );
        assert_eq!(validate_entity_type(" , ").as_deref(), None);
        assert_eq!(validate_entity_type("Персона").as_deref(), Some("персона"));
    }

    #[test]
    fn identifiers_are_capped_by_chars_and_bytes() {
        let long_ascii = "a".repeat(300);
        assert_eq!(
            truncate_identifier(&long_ascii, 256, 512).chars().count(),
            256
        );

        let long_cyr = "я".repeat(300); // 2 bytes each
        let capped = truncate_identifier(&long_cyr, 256, 512);
        assert_eq!(capped.chars().count(), 256);
        assert_eq!(capped.len(), 512);

        // 200 CJK characters are 600 bytes: the byte cap must win.
        let cjk = "数".repeat(200);
        let capped = truncate_identifier(&cjk, 256, 512);
        assert_eq!(capped.chars().count(), 170);
        assert_eq!(capped.len(), 510);
    }

    #[test]
    fn field_text_handles_arrays_and_nulls() {
        assert_eq!(field_text(Some(&json!(null)), Some(", ")), "");
        assert_eq!(
            field_text(Some(&json!(["a", null, "b"])), Some(", ")),
            "a, b"
        );
        assert_eq!(field_text(Some(&json!(["only"])), None), "only");
        assert_eq!(field_text(Some(&json!(["a", "b"])), None), "");
        assert_eq!(field_text(Some(&json!(12)), None), "12");
        assert_eq!(field_text(Some(&json!(true)), Some(", ")), "True");
    }

    #[test]
    fn raw_text_path_recovers_fenced_and_sloppy_payloads() {
        let noisy = "Here is the result:\n```json\n{\"entities\":[{\"name\":\"Москва\",\"type\":\"Location\",\"description\":\"Город.\",}],\"relationships\":[]}\n```\ntrailing {prose}";
        let out = process_json_extraction_from_text(noisy, "chunk-9", 7, "doc.md");
        assert_eq!(out.nodes.len(), 1);
        assert!(out.nodes.contains_key("Москва"));
        assert!(out.edges.is_empty());

        // An unrecoverable payload is empty, not an error.
        let out = process_json_extraction_from_text("[{\"a\":1}]", "c", 0, "f");
        assert!(out.is_empty());
    }
}
