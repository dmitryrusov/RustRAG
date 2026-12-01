//! HTTP access and collection discovery for a reference implementation Qdrant deployment.

use std::collections::BTreeMap;
use std::time::Duration;

use serde_json::{json, Map, Value};

use super::QdrantSource;
use crate::error::{Error, Result};

/// The three the reference implementation vector collections belonging to one embedding model.
#[derive(Clone, Debug)]
pub(super) struct Triplet {
    /// Text-chunk embeddings.
    pub(super) chunks: String,
    /// Entity embeddings.
    pub(super) entities: String,
    /// Relation embeddings.
    pub(super) relationships: String,
    /// Model suffix shared by the three names (empty for legacy names).
    pub(super) suffix: String,
}

const PREFIX: &str = "lightrag_vdb_";
const NAMESPACES: [&str; 3] = ["chunks", "entities", "relationships"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Chunks,
    Entities,
    Relationships,
}

/// Minimal Qdrant REST client: list collections and scroll points.
pub(super) struct QdrantClient {
    http: reqwest::Client,
    base: String,
    api_key: Option<String>,
}

impl QdrantClient {
    pub(super) fn new(source: &QdrantSource) -> Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(source.timeout_secs.max(1)))
            .build()
            .map_err(|error| Error::Message(format!("cannot build HTTP client: {error}")))?;
        Ok(Self {
            http,
            base: source.url.trim_end_matches('/').to_string(),
            api_key: source.api_key.clone(),
        })
    }

    /// Collection names currently present on the server.
    pub(super) async fn collections(&self) -> Result<Vec<String>> {
        let body = self.get("/collections").await?;
        let names = body
            .get("result")
            .and_then(|result| result.get("collections"))
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Message("qdrant: /collections has no result array".into()))?;
        Ok(names
            .iter()
            .filter_map(|item| item.get("name").and_then(Value::as_str))
            .map(str::to_string)
            .collect())
    }

    /// Every point of `collection`, optionally filtered by `workspace_id`.
    pub(super) async fn scroll(
        &self,
        collection: &str,
        workspace: Option<&str>,
    ) -> Result<Vec<Value>> {
        let mut points = Vec::new();
        let mut offset: Option<Value> = None;
        let mut pages = 0usize;
        loop {
            pages += 1;
            if pages > 1_000_000 {
                return Err(Error::Message(format!(
                    "qdrant: collection {collection} did not finish scrolling"
                )));
            }
            let mut body = json!({
                "limit": 256,
                "with_payload": true,
                "with_vector": true
            });
            if let Some(workspace) = workspace {
                body["filter"] = json!({
                    "must": [{ "key": "workspace_id", "match": { "value": workspace } }]
                });
            }
            if let Some(current) = &offset {
                body["offset"] = current.clone();
            }
            let path = format!("/collections/{}/points/scroll", encode_segment(collection));
            let response = self.post(&path, body).await?;
            let result = response.get("result").ok_or_else(|| {
                Error::Message(format!("qdrant: scroll of {collection} has no result"))
            })?;
            if let Some(page) = result.get("points").and_then(Value::as_array) {
                points.extend(page.iter().cloned());
            }
            match result
                .get("next_page_offset")
                .filter(|next| !next.is_null())
            {
                Some(next) => {
                    if offset.as_ref() == Some(next) {
                        return Err(Error::Message(format!(
                            "qdrant: scroll of {collection} returned the same offset twice"
                        )));
                    }
                    offset = Some(next.clone());
                }
                None => break,
            }
        }
        Ok(points)
    }

    async fn get(&self, path: &str) -> Result<Value> {
        let request = self.http.get(format!("{}{path}", self.base));
        self.send(self.authorize(request)).await
    }

    async fn post(&self, path: &str, body: Value) -> Result<Value> {
        let request = self.http.post(format!("{}{path}", self.base)).json(&body);
        self.send(self.authorize(request)).await
    }

    fn authorize(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.api_key {
            Some(key) => request.header("api-key", key),
            None => request,
        }
    }

    async fn send(&self, request: reqwest::RequestBuilder) -> Result<Value> {
        let response = request.send().await.map_err(|error| {
            Error::Message(format!("qdrant request failed: {}", error.without_url()))
        })?;
        let status = response.status();
        let body = response.text().await.map_err(|error| {
            Error::Message(format!("qdrant response could not be read: {error}"))
        })?;
        if !status.is_success() {
            let preview: String = body.chars().take(400).collect();
            return Err(Error::Message(format!(
                "qdrant returned {status}: {preview}"
            )));
        }
        serde_json::from_str(&body).map_err(|error| {
            let preview: String = body.chars().take(400).collect();
            Error::Message(format!("qdrant response is not JSON ({error}): {preview}"))
        })
    }
}

/// Picks the three collections that belong together.
///
/// The current the reference implementation naming scheme is
/// `lightrag_vdb_{chunks,entities,relationships}[_{model_suffix}]`. Without an
/// explicit suffix the server must hold exactly one complete triplet; when it
/// holds several (different embedding models) the caller has to choose.
/// Legacy deployments that named collections `{workspace}_{namespace}` are
/// recognised only when a workspace is supplied and no `lightrag_vdb_*`
/// triplet exists.
pub(super) fn discover_collections(
    names: &[String],
    suffix: Option<&str>,
    workspace: Option<&str>,
) -> Result<Triplet> {
    if let Some(suffix) = suffix {
        if !valid_suffix(suffix) {
            return Err(Error::Message(format!(
                "invalid --collection-suffix {suffix:?}: use letters, digits, '_', '-' or '.'"
            )));
        }
    }
    let mut triplets: BTreeMap<String, [Option<String>; 3]> = BTreeMap::new();
    for name in names {
        if let Some((kind, rest)) = split_prefixed(name) {
            triplets.entry(rest).or_insert_with(|| [None, None, None])[slot(kind)]
                .get_or_insert_with(|| name.clone());
        }
    }

    if triplets.is_empty() {
        if let Some(workspace) = workspace {
            if let Some(triplet) = legacy_triplet(names, workspace) {
                return Ok(triplet);
            }
        }
        if let Some(suffix) = suffix {
            return Err(Error::Message(format!(
                "no collections with suffix {suffix:?}; available: {}",
                list_or_none(names)
            )));
        }
        return Err(Error::Message(format!(
            "no lightrag_vdb_{{chunks,entities,relationships}} collections found; available: {}",
            list_or_none(names)
        )));
    }

    let chosen = match suffix {
        Some(suffix) => triplets
            .get(suffix)
            .cloned()
            .map(|slots| (suffix.to_string(), slots)),
        None => {
            let complete: Vec<(&String, &[Option<String>; 3])> = triplets
                .iter()
                .filter(|(_, slots)| slots.iter().all(Option::is_some))
                .collect();
            match complete.as_slice() {
                [(suffix, slots)] => Some(((*suffix).clone(), (*slots).clone())),
                [] => {
                    let (suffix, slots) = triplets.iter().next().expect("non-empty");
                    let missing: Vec<&str> = NAMESPACES
                        .iter()
                        .zip(slots.iter())
                        .filter(|(_, slot)| slot.is_none())
                        .map(|(name, _)| *name)
                        .collect();
                    return Err(Error::Message(format!(
                        "collection triplet {suffix:?} is incomplete: missing {}",
                        missing.join(", ")
                    )));
                }
                many => {
                    let suffixes: Vec<&str> =
                        many.iter().map(|(suffix, _)| suffix.as_str()).collect();
                    return Err(Error::Message(format!(
                        "several collection triplets found ({}); pass --collection-suffix",
                        suffixes.join(", ")
                    )));
                }
            }
        }
    };

    let Some((suffix, slots)) = chosen else {
        return Err(Error::Message(format!(
            "no collections with suffix {suffix:?}; available: {}",
            list_or_none(names)
        )));
    };
    let missing: Vec<&str> = NAMESPACES
        .iter()
        .zip(slots.iter())
        .filter(|(_, slot)| slot.is_none())
        .map(|(name, _)| *name)
        .collect();
    if !missing.is_empty() {
        return Err(Error::Message(format!(
            "collection triplet {suffix:?} is incomplete: missing {}",
            missing.join(", ")
        )));
    }
    let [chunks, entities, relationships] = slots;
    Ok(Triplet {
        chunks: chunks.expect("checked above"),
        entities: entities.expect("checked above"),
        relationships: relationships.expect("checked above"),
        suffix,
    })
}

fn split_prefixed(name: &str) -> Option<(Kind, String)> {
    let rest = name.strip_prefix(PREFIX)?;
    for (kind, label) in [
        (Kind::Chunks, "chunks"),
        (Kind::Entities, "entities"),
        (Kind::Relationships, "relationships"),
    ] {
        if let Some(tail) = rest.strip_prefix(label) {
            if tail.is_empty() || tail.starts_with('_') {
                return Some((kind, tail.trim_start_matches('_').to_string()));
            }
        }
    }
    None
}

fn legacy_triplet(names: &[String], workspace: &str) -> Option<Triplet> {
    let find = |label: &str| {
        let wanted = format!("{workspace}_{label}");
        names.iter().find(|name| **name == wanted).cloned()
    };
    Some(Triplet {
        chunks: find("chunks")?,
        entities: find("entities")?,
        relationships: find("relationships")?,
        suffix: String::new(),
    })
}

fn slot(kind: Kind) -> usize {
    match kind {
        Kind::Chunks => 0,
        Kind::Entities => 1,
        Kind::Relationships => 2,
    }
}

fn valid_suffix(suffix: &str) -> bool {
    suffix.len() <= 128
        && suffix
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.'))
}

fn list_or_none(names: &[String]) -> String {
    if names.is_empty() {
        "none".to_string()
    } else {
        names.join(", ")
    }
}

/// Percent-encodes a collection name for a URL path segment.
fn encode_segment(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push('%');
            out.push_str(&format!("{byte:02X}"));
        }
    }
    out
}

/// Payload object of a Qdrant point.
pub(super) fn payload(point: &Value) -> Option<&Map<String, Value>> {
    point.get("payload").and_then(Value::as_object)
}

/// The reference implementation id from the payload, falling back to the Qdrant point id.
pub(super) fn point_id(point: &Value) -> Option<String> {
    if let Some(id) = payload(point).and_then(|payload| payload.get("id")) {
        match id {
            Value::String(text) if !text.trim().is_empty() => return Some(text.clone()),
            Value::Number(number) => return Some(number.to_string()),
            _ => {}
        }
    }
    match point.get("id")? {
        Value::String(text) if !text.trim().is_empty() => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        _ => None,
    }
}

/// Embedding of a point; supports unnamed and single-named vectors.
pub(super) fn point_vector(point: &Value) -> Option<Vec<f32>> {
    let raw = point.get("vector")?;
    let values = match raw {
        Value::Array(values) => values,
        Value::Object(named) => named
            .get("")
            .or_else(|| named.get("default"))
            .or_else(|| named.values().next())
            .and_then(Value::as_array)?,
        _ => return None,
    };
    let mut vector = Vec::with_capacity(values.len());
    for value in values {
        let number = value.as_f64()?;
        if !number.is_finite() {
            return None;
        }
        vector.push(number as f32);
    }
    (!vector.is_empty()).then_some(vector)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| value.to_string()).collect()
    }

    #[test]
    fn discovers_the_only_triplet() {
        let triplet = discover_collections(
            &names(&[
                "lightrag_vdb_chunks_text_embedding_3_small_1536d",
                "lightrag_vdb_entities_text_embedding_3_small_1536d",
                "lightrag_vdb_relationships_text_embedding_3_small_1536d",
                "unrelated",
            ]),
            None,
            None,
        )
        .unwrap();
        assert_eq!(triplet.suffix, "text_embedding_3_small_1536d");
        assert_eq!(
            triplet.chunks,
            "lightrag_vdb_chunks_text_embedding_3_small_1536d"
        );
        assert_eq!(
            triplet.relationships,
            "lightrag_vdb_relationships_text_embedding_3_small_1536d"
        );
    }

    #[test]
    fn discovers_unsuffixed_legacy_names() {
        let triplet = discover_collections(
            &names(&[
                "lightrag_vdb_chunks",
                "lightrag_vdb_entities",
                "lightrag_vdb_relationships",
            ]),
            None,
            None,
        )
        .unwrap();
        assert_eq!(triplet.suffix, "");
        assert_eq!(triplet.chunks, "lightrag_vdb_chunks");
    }

    #[test]
    fn requires_a_suffix_when_several_models_are_present() {
        let error = discover_collections(
            &names(&[
                "lightrag_vdb_chunks_a_768d",
                "lightrag_vdb_entities_a_768d",
                "lightrag_vdb_relationships_a_768d",
                "lightrag_vdb_chunks_b_1024d",
                "lightrag_vdb_entities_b_1024d",
                "lightrag_vdb_relationships_b_1024d",
            ]),
            None,
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("--collection-suffix"), "{error}");
    }

    #[test]
    fn selects_an_explicit_suffix() {
        let triplet = discover_collections(
            &names(&[
                "lightrag_vdb_chunks_a_768d",
                "lightrag_vdb_entities_a_768d",
                "lightrag_vdb_relationships_a_768d",
                "lightrag_vdb_chunks_b_1024d",
                "lightrag_vdb_entities_b_1024d",
                "lightrag_vdb_relationships_b_1024d",
            ]),
            Some("b_1024d"),
            None,
        )
        .unwrap();
        assert_eq!(triplet.chunks, "lightrag_vdb_chunks_b_1024d");
    }

    #[test]
    fn reports_missing_collections_of_a_chosen_suffix() {
        let error = discover_collections(
            &names(&["lightrag_vdb_chunks_a_768d", "lightrag_vdb_entities_a_768d"]),
            Some("a_768d"),
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("relationships"), "{error}");
    }

    #[test]
    fn falls_back_to_workspace_prefixed_names() {
        let triplet = discover_collections(
            &names(&["demo_chunks", "demo_entities", "demo_relationships"]),
            None,
            Some("demo"),
        )
        .unwrap();
        assert_eq!(triplet.entities, "demo_entities");
    }

    #[test]
    fn rejects_path_like_suffixes() {
        let error = discover_collections(&[], Some("../etc"), None)
            .unwrap_err()
            .to_string();
        assert!(error.contains("invalid --collection-suffix"), "{error}");
    }

    #[test]
    fn reads_ids_vectors_and_payloads() {
        let point = serde_json::json!({
            "id": "11111111-1111-4111-8111-111111111111",
            "payload": {"id": "chunk-1", "content": "text"},
            "vector": [0.5, -0.25]
        });
        assert_eq!(point_id(&point).as_deref(), Some("chunk-1"));
        assert_eq!(point_vector(&point), Some(vec![0.5, -0.25]));
        assert_eq!(
            payload(&point)
                .and_then(|map| map.get("content"))
                .and_then(Value::as_str),
            Some("text")
        );

        let named = serde_json::json!({"vector": {"text": [1.0, 2.0]}});
        assert_eq!(point_vector(&named), Some(vec![1.0, 2.0]));
        let empty = serde_json::json!({"vector": []});
        assert_eq!(point_vector(&empty), None);
    }
}
