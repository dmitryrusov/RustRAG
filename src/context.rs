//! Deterministic context assembly with a total token budget.
//!
//! The retrieval layer returns ranked records; this layer renders them into the
//! text an LLM would receive and fits that text into the token budget. It is the
//! part of `operate._build_context_str` that does not depend on the prompt
//! library: entity/relation projection, reference ids, the `kg_query_context`
//! template, and the rank-interleaved prefix search of
//! `_fit_kg_context_to_total_budget`.
//!
//! # Budget
//!
//! `max_total_tokens` covers the rendered context, the query and
//! `reserved_tokens` (the caller's system prompt and message framing). The
//! system prompt text itself is not rendered here: its token cost is passed in
//! as `reserved_tokens`, which keeps this module independent of prompt
//! templates and provider-specific wrappers.
//!
//! # Ordering
//!
//! Entities and relations are truncated as prefixes of their ranked lists; when
//! both are present they are interleaved by rank during the prefix search, so a
//! smaller relation list cannot be starved by an oversized entity list. The
//! search itself is the same binary search plus exact re-render as the Python
//! fitter, because token counts are not monotonic at record boundaries.

use serde::Serialize;

use crate::error::{Error, Result};
use crate::retrieval::graph::Chunk;
use crate::retrieval::truncate::truncate_list_by_token_size;
use crate::retrieval::{RetrievalMode, RetrievalResult};
use crate::tokenizer::Tokenizer;

/// The context template used by `kg_query_context`.
pub const KG_QUERY_CONTEXT: &str = r#"
Knowledge Graph Data (Entity):

```json
{entities_str}
```

Knowledge Graph Data (Relationship):

```json
{relations_str}
```

Document Chunks (Each entry has a reference_id refer to the `Reference Document List`; the optional `content_headings` field gives the chunk's heading path within its source document, e.g. `Section 1 → Subsection 1.2`):

```json
{text_chunks_str}
```

Reference Document List (Each entry starts with a [reference_id] that corresponds to entries in the Document Chunks):

```
{reference_list_str}
```

"#;

/// The context template used by `naive_query_context`.
pub const NAIVE_QUERY_CONTEXT: &str = r#"
Document Chunks (Each entry has a reference_id refer to the `Reference Document List`; the optional `content_headings` field gives the chunk's heading path within its source document, e.g. `Section 1 → Subsection 1.2`):

```json
{text_chunks_str}
```

Reference Document List (Each entry starts with a [reference_id] that corresponds to entries in the Document Chunks):

```
{reference_list_str}
```

"#;

/// An entity as rendered into the prompt.
///
/// `file_path` and `created_at` are intentionally absent: the reference implementation removes them
/// before the per-list truncation that feeds this stage, so the prompt a real
/// query sends contains only these three fields.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ContextEntity {
    /// Entity name.
    pub entity: String,
    /// Entity type.
    #[serde(rename = "type")]
    pub entity_type: String,
    /// Description.
    pub description: String,
}

/// A relation as rendered into the prompt.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ContextRelation {
    /// First endpoint.
    pub entity1: String,
    /// Second endpoint.
    pub entity2: String,
    /// Description.
    pub description: String,
}

/// A chunk after reference-id assignment.
#[derive(Clone, Debug, PartialEq)]
pub struct ContextChunk {
    /// Chunk id.
    pub chunk_id: String,
    /// Chunk text.
    pub content: String,
    /// Source file path.
    pub file_path: String,
    /// Reference id (`"1"`, `"2"`, …), or empty when the path is unknown.
    pub reference_id: String,
    /// Parent heading breadcrumb, when the chunk has one.
    pub content_headings: Option<String>,
}

/// One entry of the reference document list.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ContextReference {
    /// Reference id.
    pub reference_id: String,
    /// Source file path.
    pub file_path: String,
}

/// Context budget and mode.
#[derive(Clone, Copy, Debug)]
pub struct ContextOptions {
    /// Mode that produced the records.
    pub mode: RetrievalMode,
    /// Total token budget for context + query + reserved prompt.
    pub max_total_tokens: usize,
    /// Tokens reserved for the system prompt and message framing.
    pub reserved_tokens: usize,
    /// Per-list entity budget.
    pub max_entity_tokens: usize,
    /// Per-list relation budget.
    pub max_relation_tokens: usize,
}

impl Default for ContextOptions {
    fn default() -> Self {
        Self {
            mode: RetrievalMode::Mix,
            max_total_tokens: 30_000,
            reserved_tokens: 200,
            max_entity_tokens: 6000,
            max_relation_tokens: 8000,
        }
    }
}

/// The fitted context plus the records that survived.
#[derive(Clone, Debug, PartialEq)]
pub struct ContextOutput {
    /// Rendered context template.
    pub context: String,
    /// Entities that survived the budget.
    pub entities: Vec<ContextEntity>,
    /// Relations that survived the budget.
    pub relations: Vec<ContextRelation>,
    /// Chunks that survived, with reference ids.
    pub chunks: Vec<ContextChunk>,
    /// Reference document list.
    pub references: Vec<ContextReference>,
}

/// Build a context from a retrieval result.
///
/// `query` is counted against the budget; `reserved_tokens` stands in for the
/// system prompt the caller will add.
pub fn build_context(
    result: &RetrievalResult,
    query: &str,
    options: &ContextOptions,
    tokenizer: &dyn Tokenizer,
) -> Option<ContextOutput> {
    let entities: Vec<ContextEntity> = result
        .entities
        .iter()
        .map(|hit| ContextEntity {
            entity: hit.entity.name.clone(),
            entity_type: non_empty(&hit.entity.entity_type, "UNKNOWN"),
            description: non_empty(&hit.entity.description, "UNKNOWN"),
        })
        .collect();
    let relations: Vec<ContextRelation> = result
        .relations
        .iter()
        .map(|hit| ContextRelation {
            entity1: hit.relation.src.clone(),
            entity2: hit.relation.tgt.clone(),
            description: non_empty(&hit.relation.description, "UNKNOWN"),
        })
        .collect();
    let chunks: Vec<Chunk> = result
        .chunks
        .iter()
        .map(|item| item.chunk.clone())
        .collect();
    fit_context(&entities, &relations, &chunks, query, options, tokenizer)
}

/// Fit already-projected records into the context budget.
///
/// This is the part that can be compared directly with
/// `_fit_kg_context_to_total_budget`: no storage, no prompt library, only
/// records, a query and a tokenizer.
pub fn fit_context(
    entities: &[ContextEntity],
    relations: &[ContextRelation],
    chunks: &[Chunk],
    query: &str,
    options: &ContextOptions,
    tokenizer: &dyn Tokenizer,
) -> Option<ContextOutput> {
    let entities = truncate_list_by_token_size(
        entities,
        entity_json,
        "\n",
        options.max_entity_tokens,
        tokenizer,
    );
    let relations = truncate_list_by_token_size(
        relations,
        relation_json,
        "\n",
        options.max_relation_tokens,
        tokenizer,
    );

    if options.mode == RetrievalMode::Naive {
        return fit_naive(chunks, query, options, tokenizer);
    }

    let entity_jsons: Vec<String> = entities.iter().map(entity_json).collect();
    let relation_jsons: Vec<String> = relations.iter().map(relation_json).collect();
    let query_tokens = tokenizer.count_str(query);

    let render = |entity_count: usize,
                  relation_count: usize,
                  chunk_slice: &[Chunk]|
     -> (bool, ContextOutput) {
        let (references, context_chunks) = generate_reference_list(chunk_slice);
        let context = render_kg(
            &entity_jsons[..entity_count],
            &relation_jsons[..relation_count],
            &context_chunks,
            &references,
        );
        let tokens = tokenizer.count_str(&context) + query_tokens + options.reserved_tokens;
        (
            tokens <= options.max_total_tokens,
            ContextOutput {
                context,
                entities: entities[..entity_count].to_vec(),
                relations: relations[..relation_count].to_vec(),
                chunks: context_chunks,
                references,
            },
        )
    };

    if !render(0, 0, &[]).0 {
        return None;
    }

    let ranked: Vec<bool> = (0..entities.len().max(relations.len()))
        .flat_map(|index| {
            let mut out = Vec::new();
            if index < entities.len() {
                out.push(true);
            }
            if index < relations.len() {
                out.push(false);
            }
            out
        })
        .collect();

    let prefix = |count: usize| -> (usize, usize) {
        let mut entity_count = 0;
        let mut relation_count = 0;
        for &is_entity in &ranked[..count] {
            if is_entity {
                entity_count += 1;
            } else {
                relation_count += 1;
            }
        }
        (entity_count, relation_count)
    };

    if !render(entities.len(), relations.len(), &[]).0 {
        let ranked_output = fit_prefix(ranked.len(), |count| {
            let (entity_count, relation_count) = prefix(count);
            render(entity_count, relation_count, &[])
        });
        let relation_count = ranked_output.relations.len();
        let entity_output = fit_prefix(entities.len(), |count| render(count, relation_count, &[]));
        let entity_count = entity_output.entities.len();
        let relation_output = fit_prefix(relations.len(), |count| render(entity_count, count, &[]));
        let relation_count = relation_output.relations.len();
        return Some(fit_prefix(chunks.len(), |count| {
            render(entity_count, relation_count, &chunks[..count])
        }));
    }

    Some(fit_prefix(chunks.len(), |count| {
        render(entities.len(), relations.len(), &chunks[..count])
    }))
}

fn fit_naive(
    chunks: &[Chunk],
    query: &str,
    options: &ContextOptions,
    tokenizer: &dyn Tokenizer,
) -> Option<ContextOutput> {
    if chunks.is_empty() {
        return None;
    }
    let query_tokens = tokenizer.count_str(query);
    let mut render = |count: usize| -> (bool, ContextOutput) {
        let (references, context_chunks) = generate_reference_list(&chunks[..count]);
        let context = render_naive(&context_chunks, &references);
        let tokens = tokenizer.count_str(&context) + query_tokens + options.reserved_tokens;
        (
            tokens <= options.max_total_tokens,
            ContextOutput {
                context,
                entities: Vec::new(),
                relations: Vec::new(),
                chunks: context_chunks,
                references,
            },
        )
    };
    if !render(0).0 {
        return None;
    }
    let output = fit_prefix(chunks.len(), &mut render);
    Some(output)
}

/// Binary-search the largest fitting prefix, then walk back until the exact
/// render fits.
fn fit_prefix(
    count: usize,
    mut candidate: impl FnMut(usize) -> (bool, ContextOutput),
) -> ContextOutput {
    let mut low = 0usize;
    let mut high = count;
    while low < high {
        let mid = (low + high).div_ceil(2);
        if candidate(mid).0 {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    let (mut fits, mut output) = candidate(low);
    while !fits && low > 0 {
        low -= 1;
        let (next_fits, next_output) = candidate(low);
        fits = next_fits;
        output = next_output;
    }
    output
}

fn generate_reference_list(chunks: &[Chunk]) -> (Vec<ContextReference>, Vec<ContextChunk>) {
    let mut counts: Vec<(String, usize, usize)> = Vec::new();
    for (index, chunk) in chunks.iter().enumerate() {
        let path = &chunk.file_path;
        if path.is_empty() || path == "unknown_source" {
            continue;
        }
        if let Some(entry) = counts.iter_mut().find(|entry| &entry.0 == path) {
            entry.1 += 1;
        } else {
            counts.push((path.clone(), 1, index));
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));

    let mut references = Vec::with_capacity(counts.len());
    for (index, (path, _, _)) in counts.iter().enumerate() {
        references.push(ContextReference {
            reference_id: (index + 1).to_string(),
            file_path: path.clone(),
        });
    }

    let context_chunks = chunks
        .iter()
        .map(|chunk| {
            let reference_id = references
                .iter()
                .find(|reference| reference.file_path == chunk.file_path)
                .map(|reference| reference.reference_id.clone())
                .unwrap_or_default();
            ContextChunk {
                chunk_id: chunk.id.clone(),
                content: chunk.content.clone(),
                file_path: chunk.file_path.clone(),
                reference_id,
                content_headings: chunk.content_headings.clone(),
            }
        })
        .collect();
    (references, context_chunks)
}

fn render_kg(
    entity_jsons: &[String],
    relation_jsons: &[String],
    chunks: &[ContextChunk],
    references: &[ContextReference],
) -> String {
    render_template(
        KG_QUERY_CONTEXT,
        &entity_jsons.join("\n"),
        &relation_jsons.join("\n"),
        &render_chunks_context_text(chunks),
        &render_reference_list(references),
    )
}

fn render_naive(chunks: &[ContextChunk], references: &[ContextReference]) -> String {
    NAIVE_QUERY_CONTEXT
        .replace("{text_chunks_str}", &render_chunks_context_text(chunks))
        .replace("{reference_list_str}", &render_reference_list(references))
}

fn render_template(
    template: &str,
    entities: &str,
    relations: &str,
    chunks: &str,
    references: &str,
) -> String {
    template
        .replace("{entities_str}", entities)
        .replace("{relations_str}", relations)
        .replace("{text_chunks_str}", chunks)
        .replace("{reference_list_str}", references)
}

fn render_reference_list(references: &[ContextReference]) -> String {
    references
        .iter()
        .map(|reference| format!("[{}] {}", reference.reference_id, reference.file_path))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Render chunks exactly as `render_chunks_context_text` does.
pub fn render_chunks_context_text(chunks: &[ContextChunk]) -> String {
    chunks
        .iter()
        .map(|chunk| match &chunk.content_headings {
            Some(headings) if !headings.is_empty() => format!(
                r#"{{"reference_id": {}, "content": {}, "content_headings": {}}}"#,
                py_quote(&chunk.reference_id),
                py_quote(&chunk.content),
                py_quote(headings)
            ),
            _ => format!(
                r#"{{"reference_id": {}, "content": {}}}"#,
                py_quote(&chunk.reference_id),
                py_quote(&chunk.content)
            ),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Python's `json.dumps` default separators are `", "` and `": "`.
///
/// `serde_json` emits the compact form; the golden files compare the rendered
/// context byte-for-byte, so the spacing has to match.
fn py_quote(value: &str) -> String {
    serde_json::to_string(value).unwrap_or_default()
}

fn entity_json(entity: &ContextEntity) -> String {
    format!(
        r#"{{"entity": {}, "type": {}, "description": {}}}"#,
        py_quote(&entity.entity),
        py_quote(&entity.entity_type),
        py_quote(&entity.description)
    )
}

fn relation_json(relation: &ContextRelation) -> String {
    format!(
        r#"{{"entity1": {}, "entity2": {}, "description": {}}}"#,
        py_quote(&relation.entity1),
        py_quote(&relation.entity2),
        py_quote(&relation.description)
    )
}

fn non_empty(value: &str, fallback: &str) -> String {
    if value.is_empty() {
        fallback.to_string()
    } else {
        value.to_string()
    }
}

/// Convert a JSON byte budget into a `usize`, rejecting negatives.
///
/// # Errors
///
/// Returns [`Error::Message`] for a negative value.
pub fn budget_from_i64(value: i64) -> Result<usize> {
    usize::try_from(value)
        .map_err(|_| Error::Message(format!("token budget must be non-negative: {value}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::CharCount;

    fn chunk(id: &str, content: &str, path: &str) -> Chunk {
        Chunk {
            id: id.into(),
            content: content.into(),
            file_path: path.into(),
            ..Default::default()
        }
    }

    #[test]
    fn references_prefer_frequent_paths_then_first_seen() {
        let chunks = vec![
            chunk("c1", "a", "b.md"),
            chunk("c2", "b", "a.md"),
            chunk("c3", "c", "b.md"),
        ];
        let (references, context_chunks) = generate_reference_list(&chunks);
        assert_eq!(references[0].file_path, "b.md");
        assert_eq!(references[0].reference_id, "1");
        assert_eq!(references[1].file_path, "a.md");
        assert_eq!(context_chunks[1].reference_id, "2");
    }

    #[test]
    fn heading_breadcrumb_is_rendered_when_present() {
        let mut source = chunk("c1", "текст", "f.md");
        source.content_headings = Some("Договор → Раздел 1".into());
        let (_, chunks) = generate_reference_list(&[source]);
        assert_eq!(
            render_chunks_context_text(&chunks),
            r#"{"reference_id": "1", "content": "текст", "content_headings": "Договор → Раздел 1"}"#
        );
    }

    #[test]
    fn unknown_paths_get_no_reference() {
        let chunks = vec![chunk("c1", "a", "unknown_source")];
        let (references, context_chunks) = generate_reference_list(&chunks);
        assert!(references.is_empty());
        assert_eq!(context_chunks[0].reference_id, "");
    }

    #[test]
    fn tiny_budget_drops_chunks_before_graph() {
        let entities = vec![ContextEntity {
            entity: "A".into(),
            entity_type: "T".into(),
            description: "d".into(),
        }];
        let relations = Vec::new();
        let chunks = vec![chunk("c1", &"длинный текст ".repeat(80), "f.md")];
        let options = ContextOptions {
            mode: RetrievalMode::Local,
            max_total_tokens: 900,
            reserved_tokens: 0,
            max_entity_tokens: 10_000,
            max_relation_tokens: 10_000,
        };
        let output = fit_context(&entities, &relations, &chunks, "q", &options, &CharCount)
            .expect("empty context fits");
        assert_eq!(output.entities.len(), 1);
        assert!(output.chunks.is_empty());
    }

    #[test]
    fn negative_budget_is_rejected() {
        assert!(budget_from_i64(-1).is_err());
    }
}
