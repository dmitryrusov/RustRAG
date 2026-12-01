//! Parsers for payloads written by the source's database-backed stores.
//!
//! Both the PostgreSQL reader and the Qdrant reader receive the same logical
//! values in different wrappers: embeddings as text or JSON numbers, entity and
//! relation descriptions as the source's prefixed embedding text, and source
//! chunk lists either as `<SEP>` strings or JSON arrays. The parsers live here
//! so both importers agree on the meaning of a payload.

use std::collections::HashSet;

use serde_json::Value;

use crate::store::records::{VectorKind, VectorRecord};

use super::MigrationReport;

/// Appends a vector record, counting an empty vector as unreadable.
pub(super) fn push_vector_record(
    out: &mut Vec<VectorRecord>,
    report: &mut MigrationReport,
    kind: VectorKind,
    id: String,
    vector: Vec<f32>,
) {
    if vector.is_empty() {
        report.skip("unreadable_vectors", 1);
    } else {
        out.push(VectorRecord { kind, id, vector });
    }
}

/// Keeps one embedding dimension and drops the rest, so the vector branch does
/// not silently mix spaces.
pub(super) fn retain_one_dimension(vectors: &mut Vec<VectorRecord>, report: &mut MigrationReport) {
    let Some(expected) = vectors.first().map(|record| record.vector.len()) else {
        return;
    };
    let before = vectors.len();
    vectors.retain(|record| record.vector.len() == expected);
    let dropped = before - vectors.len();
    if dropped > 0 {
        report.skip("vectors_with_other_dimensions", dropped);
        report.warn(format!(
            "kept {expected}-dimensional vectors; dropped {dropped} vector(s) of another size"
        ));
    }
}

/// Parses a vector literal (`[1,2,3]` from pgvector or Qdrant JSON text,
/// `{1,2,3}` from a PostgreSQL array) into `f32`. Returns `None` for an empty or malformed vector and
/// for values that are not finite.
pub(super) fn parse_vector_literal(raw: &str) -> Option<Vec<f32>> {
    let inner = raw.trim();
    let inner = if let Some(body) = inner.strip_prefix('[') {
        body.strip_suffix(']')?
    } else if let Some(body) = inner.strip_prefix('{') {
        body.strip_suffix('}')?
    } else {
        inner
    };
    if inner.trim().is_empty() {
        return None;
    }
    let mut vector = Vec::new();
    for part in inner.split(',') {
        let value: f32 = part.trim().parse().ok()?;
        if !value.is_finite() {
            return None;
        }
        vector.push(value);
    }
    Some(vector)
}

/// Splits the source's relation embedding text (`keywords\t<src>\n<tgt>\n<desc>`).
pub(super) fn relation_content_parts(content: &str) -> (String, String) {
    if let Some((keywords, rest)) = content.split_once('\t') {
        let mut lines = rest.splitn(3, '\n');
        let _source = lines.next();
        let _target = lines.next();
        if let Some(description) = lines.next() {
            return (keywords.trim().to_string(), description.trim().to_string());
        }
    }
    (String::new(), content.trim().to_string())
}

/// Splits the source's entity embedding text (`<name>\n<description>`).
pub(super) fn entity_description(name: &str, content: &str) -> String {
    let text = content.trim_start();
    if let Some(rest) = text.strip_prefix(name) {
        if let Some(description) = rest.strip_prefix('\n') {
            return description.trim().to_string();
        }
    }
    content.trim().to_string()
}

/// Relation weight: the reference implementation keeps `weight >= distinct source ids`.
pub(super) fn relation_weight(source_ids: &[String]) -> f64 {
    let distinct: HashSet<&str> = source_ids.iter().map(String::as_str).collect();
    (distinct.len() as f64).max(1.0)
}

pub(super) fn merge_source_ids(target: &mut Vec<String>, extra: Vec<String>) {
    for id in extra {
        if !target.contains(&id) {
            target.push(id);
        }
    }
}

/// Decodes a JSON array of strings produced by `to_jsonb(chunk_ids)`.
pub(super) fn json_string_array(raw: &str) -> Vec<String> {
    match serde_json::from_str::<Value>(raw) {
        Ok(Value::Array(items)) => items
            .into_iter()
            .filter_map(|item| item.as_str().map(str::to_string))
            .collect(),
        _ => Vec::new(),
    }
}

/// Hides the password of a connection URL (or a token in its user info), so
/// a report can echo the source safely.
pub(super) fn redact_url(url: &str) -> String {
    let Some(scheme_end) = url.find("://") else {
        return url.to_string();
    };
    let prefix = &url[..scheme_end + 3];
    let rest = &url[scheme_end + 3..];
    let authority_end = rest.find(['/', '?']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let tail = &rest[authority_end..];
    match authority.rsplit_once('@') {
        Some((userinfo, host)) if userinfo.contains(':') => {
            let user = userinfo.split(':').next().unwrap_or("");
            format!("{prefix}{user}:***@{host}{tail}")
        }
        _ => format!("{prefix}{authority}{tail}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pgvector_and_array_literals() {
        assert_eq!(
            parse_vector_literal("[1, -2.5, 3]"),
            Some(vec![1.0, -2.5, 3.0])
        );
        assert_eq!(parse_vector_literal("{1,2,3}"), Some(vec![1.0, 2.0, 3.0]));
        assert_eq!(parse_vector_literal("[]"), None);
        assert_eq!(parse_vector_literal("{}"), None);
        assert_eq!(parse_vector_literal("[1,2"), None);
        assert_eq!(parse_vector_literal("[1,NaN]"), None);
        assert_eq!(parse_vector_literal("[1,inf]"), None);
    }

    #[test]
    fn splits_relation_embedding_text() {
        assert_eq!(
            relation_content_parts(
                "долг, договор\tООО «Ромашка»\nИП Иванов\nобязательство нарушено"
            ),
            (
                "долг, договор".to_string(),
                "обязательство нарушено".to_string()
            )
        );
        assert_eq!(
            relation_content_parts("plain description"),
            (String::new(), "plain description".to_string())
        );
        assert_eq!(
            relation_content_parts("keywords\tA\nB"),
            (String::new(), "keywords\tA\nB".to_string())
        );
    }

    #[test]
    fn splits_entity_embedding_text() {
        assert_eq!(
            entity_description("ООО «Ромашка»", "ООО «Ромашка»\nорганизация-должник"),
            "организация-должник"
        );
        assert_eq!(
            entity_description("Ромашка", "другое описание"),
            "другое описание"
        );
        assert_eq!(
            entity_description("Ромашка", "Ромашка, без перевода строки"),
            "Ромашка, без перевода строки"
        );
    }

    #[test]
    fn relation_weight_follows_distinct_sources() {
        assert_eq!(relation_weight(&[]), 1.0);
        assert_eq!(
            relation_weight(&["chunk-1".to_string(), "chunk-1".to_string()]),
            1.0
        );
        assert_eq!(
            relation_weight(&["chunk-1".to_string(), "chunk-2".to_string()]),
            2.0
        );
    }

    #[test]
    fn redacts_the_password() {
        assert_eq!(
            redact_url("postgres://rustrag:secret@db:5432/lightrag?sslmode=disable"),
            "postgres://rustrag:***@db:5432/lightrag?sslmode=disable"
        );
        assert_eq!(
            redact_url("postgres://db/lightrag"),
            "postgres://db/lightrag"
        );
        assert_eq!(redact_url("not a url"), "not a url");
    }

    #[test]
    fn decodes_chunk_id_arrays() {
        assert_eq!(
            json_string_array("[\"chunk-1\", \"chunk-2\"]"),
            vec!["chunk-1".to_string(), "chunk-2".to_string()]
        );
        assert!(json_string_array("null").is_empty());
        assert!(json_string_array("not json").is_empty());
    }
}
