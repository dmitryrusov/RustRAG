//! Merge a source Neo4j graph into an existing workspace.
//!
//! Neo4j is a graph backend only: documents, chunks and vectors live in other
//! stores. The importer therefore expects a non-empty destination workspace —
//! import chunks first with `--format files`, `postgres` or `qdrant`, then
//! merge the graph from `--format neo4j`.
//!
//! The reference implementation labels every node with the workspace name and identifies it by the
//! `entity_id` property; relations are `:DIRECTED` edges with `source_id`,
//! `description`, `keywords` and `weight`. Edges are undirected in Neo4j, so
//! both orientations are returned by one `MATCH` and are merged into one
//! relation with sorted endpoints, exactly as the rest of the crate keys them.
//!
//! The importer talks to Neo4j's transactional HTTP endpoint
//! (`POST /db/{database}/tx/commit`) and needs no Bolt driver. Credentials are
//! never taken from the URL: the user and password come from
//! `RUSTRAG_NEO4J_USER` / `RUSTRAG_NEO4J_PASSWORD` (CLI) or [`Neo4jSource`]. Without
//! a password the connection is unauthenticated.
//!
//! Existing entities and relations are kept: names and endpoint pairs already
//! in the workspace are skipped, so a repeated run is a no-op instead of a
//! duplicate graph. `--force` is not required because the destination is
//! supposed to be populated with chunks.
//!
//! # What this importer cannot recover
//!
//! Neo4j has no document metadata. Entity and relation windows are inherited
//! from the destination chunks through `source_id`; graph records whose chunks
//! are absent get the `--edition` default and no owning document. Vectors are
//! not touched — the graph merge leaves any embeddings imported earlier intact.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Duration;

use serde_json::{json, Value};

use super::graph::record_scope;
use super::payload::{merge_source_ids, redact_url, relation_weight};
use super::{block_on_migration, pair, relation_key, split_ids, MigrateOptions, MigrationReport};
use crate::error::{Error, Result};
use crate::store::records::{StoredEntity, StoredRelation, Window};
use crate::store::Workspace;

/// Connection details for a reference implementation Neo4j deployment.
#[derive(Clone, Debug)]
pub struct Neo4jSource {
    /// HTTP base URL, for example `http://127.0.0.1:7474`.
    pub url: String,
    /// Basic-auth user; defaults to `neo4j` when a password is present.
    pub user: Option<String>,
    /// Basic-auth password. Read it from the environment, not from a URL or a
    /// command-line argument.
    pub password: Option<String>,
    /// Neo4j database name (the HTTP path `/db/{database}/tx/commit`).
    pub database: String,
    /// Node label that the reference implementation uses for the workspace. Upstream uses `base`
    /// when the workspace is empty.
    pub label: String,
    /// HTTP timeout in seconds.
    pub timeout_secs: u64,
}

impl Neo4jSource {
    /// Base URL with the default database (`neo4j`), label (`base`) and a
    /// 60-second timeout, without credentials.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            user: None,
            password: None,
            database: "neo4j".to_string(),
            label: "base".to_string(),
            timeout_secs: 60,
        }
    }
}

/// Merge the Neo4j graph of `source.label` into an existing workspace.
///
/// The workspace must already contain chunks; otherwise the call fails with an
/// instruction to import documents first. `documents` and `chunks` in the
/// report are zero because nothing of either kind is imported — the target
/// totals are not part of a migration report.
///
/// # Errors
///
/// Missing or unchunked workspace, a URL carrying credentials, invalid
/// database/label names, HTTP or Cypher errors, and I/O failures while saving.
/// Rows that are individually broken are skipped and counted.
pub fn migrate_neo4j(
    source: &Neo4jSource,
    workspace: impl AsRef<Path>,
    options: &MigrateOptions,
) -> Result<MigrationReport> {
    block_on_migration("neo4j", migrate_inner(source, workspace.as_ref(), options))
}

async fn migrate_inner(
    source: &Neo4jSource,
    workspace_path: &Path,
    options: &MigrateOptions,
) -> Result<MigrationReport> {
    let mut workspace = Workspace::open(workspace_path).map_err(|error| {
        Error::Message(format!(
            "{}: {error}; Neo4j stores only the graph — import chunks first with \
             --format files, postgres or qdrant",
            workspace_path.display()
        ))
    })?;
    if workspace.chunks().is_empty() {
        return Err(Error::Message(format!(
            "{}: workspace has no chunks; Neo4j stores only the graph — import chunks first \
             with --format files, postgres or qdrant",
            workspace_path.display()
        )));
    }
    if has_credentials(&source.url) {
        return Err(Error::Message(
            "credentials must not be part of the Neo4j URL; use RUSTRAG_NEO4J_USER and \
             RUSTRAG_NEO4J_PASSWORD"
                .into(),
        ));
    }
    validate_identifier("Neo4j database", &source.database)?;
    validate_identifier("Neo4j workspace label", &source.label)?;

    let mut report = MigrationReport {
        source: redact_url(&source.url),
        workspace: workspace_path.display().to_string(),
        dry_run: options.dry_run,
        ..Default::default()
    };
    if source.password.is_none() {
        report.warn("no RUSTRAG_NEO4J_PASSWORD: connecting to Neo4j without authentication");
    }

    let client = Neo4jClient::new(source)?;
    let results = client.fetch_graph(&source.label).await?;

    let chunk_doc: HashMap<String, String> = workspace
        .chunks()
        .iter()
        .map(|chunk| (chunk.id.clone(), chunk.document_id.clone()))
        .collect();
    let doc_windows: HashMap<String, Window> = workspace
        .documents()
        .iter()
        .map(|document| (document.id.clone(), document.window))
        .collect();

    let nodes = rows_of(&results[0], &mut report);
    let mut entities: Vec<StoredEntity> = Vec::new();
    let mut positions: HashMap<String, usize> = HashMap::new();
    let existing_entities: HashSet<String> = workspace
        .entities()
        .iter()
        .map(|entity| entity.name.clone())
        .collect();
    for row in &nodes {
        let Some(name) = tables_text(&results[0], row, "id").map(str::trim) else {
            continue;
        };
        if name.is_empty() {
            report.skip("entities_without_name", 1);
            continue;
        }
        let source_ids = split_ids(tables_text(&results[0], row, "source_id"));
        if let Some(position) = positions.get(name).copied() {
            merge_source_ids(&mut entities[position].source_ids, source_ids);
            continue;
        }
        if existing_entities.contains(name) {
            report.skip("existing_entities", 1);
            continue;
        }
        let (document_id, window) =
            record_scope(&source_ids, &chunk_doc, &doc_windows, options.edition);
        positions.insert(name.to_string(), entities.len());
        entities.push(StoredEntity {
            entity_type: tables_text(&results[0], row, "entity_type")
                .filter(|value| !value.is_empty())
                .unwrap_or("UNKNOWN")
                .to_string(),
            description: tables_text(&results[0], row, "description")
                .unwrap_or_default()
                .to_string(),
            file_path: tables_text(&results[0], row, "file_path")
                .unwrap_or_default()
                .to_string(),
            name: name.to_string(),
            source_ids,
            document_id,
            window,
        });
    }
    if entities.is_empty() && existing_entities.is_empty() {
        report.warn(format!(
            "Neo4j label {:?} returned no entities; check --source-workspace",
            source.label
        ));
    }

    let edges = rows_of(&results[1], &mut report);
    let mut relations: Vec<StoredRelation> = Vec::new();
    let mut relation_positions: HashMap<(String, String), usize> = HashMap::new();
    let existing_relations: HashSet<String> = workspace
        .relations()
        .iter()
        .map(|relation| relation_key(&relation.src, &relation.tgt))
        .collect();
    for row in &edges {
        let (Some(left), Some(right)) = (
            tables_text(&results[1], row, "src"),
            tables_text(&results[1], row, "tgt"),
        ) else {
            report.skip("relations_without_endpoints", 1);
            continue;
        };
        let (src, tgt) = pair(left.trim(), right.trim());
        if src.is_empty() || tgt.is_empty() {
            report.skip("relations_without_endpoints", 1);
            continue;
        }
        let source_ids = split_ids(tables_text(&results[1], row, "source_id"));
        let key = (src.clone(), tgt.clone());
        if let Some(position) = relation_positions.get(&key).copied() {
            merge_source_ids(&mut relations[position].source_ids, source_ids);
            let floor = relation_weight(&relations[position].source_ids);
            relations[position].weight = relations[position].weight.max(floor);
            continue;
        }
        if existing_relations.contains(&relation_key(&src, &tgt)) {
            report.skip("existing_relations", 1);
            continue;
        }
        let (document_id, window) =
            record_scope(&source_ids, &chunk_doc, &doc_windows, options.edition);
        relation_positions.insert(key, relations.len());
        let stored_weight = tables_number(&results[1], row, "weight")
            .filter(|value| value.is_finite() && *value >= 0.0)
            .unwrap_or_else(|| relation_weight(&source_ids));
        relations.push(StoredRelation {
            weight: stored_weight.max(relation_weight(&source_ids)),
            src,
            tgt,
            description: tables_text(&results[1], row, "description")
                .unwrap_or_default()
                .to_string(),
            keywords: tables_text(&results[1], row, "keywords")
                .unwrap_or_default()
                .to_string(),
            source_ids,
            file_path: tables_text(&results[1], row, "file_path")
                .unwrap_or_default()
                .to_string(),
            document_id,
            window,
        });
    }

    report.entities = entities.len();
    report.relations = relations.len();
    if options.dry_run {
        return Ok(report);
    }
    if !entities.is_empty() || !relations.is_empty() {
        workspace.add_records(entities, relations, Vec::new())?;
        workspace.close_editions()?;
        workspace.save()?;
    }
    Ok(report)
}

/// Minimal Neo4j transactional-HTTP client.
struct Neo4jClient {
    http: reqwest::Client,
    url: String,
    database: String,
    user: Option<String>,
    password: Option<String>,
}

impl Neo4jClient {
    fn new(source: &Neo4jSource) -> Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(source.timeout_secs.max(1)))
            .build()
            .map_err(|error| Error::Message(format!("cannot build HTTP client: {error}")))?;
        Ok(Self {
            http,
            url: source.url.trim_end_matches('/').to_string(),
            database: source.database.clone(),
            user: Some(source.user.clone().unwrap_or_else(|| "neo4j".to_string())),
            password: source.password.clone(),
        })
    }

    /// Fetches nodes and `:DIRECTED` edges as two result tables.
    async fn fetch_graph(&self, label: &str) -> Result<Vec<Value>> {
        let nodes = format!(
            "MATCH (n:`{label}`) WHERE n.entity_id IS NOT NULL \
             RETURN n.entity_id AS id, n.entity_type AS entity_type, \
             n.description AS description, n.source_id AS source_id, \
             n.file_path AS file_path"
        );
        let edges = format!(
            "MATCH (a:`{label}`)-[r:DIRECTED]-(b:`{label}`) \
             RETURN a.entity_id AS src, b.entity_id AS tgt, r.source_id AS source_id, \
             r.description AS description, r.keywords AS keywords, r.weight AS weight, \
             r.file_path AS file_path"
        );
        let body = json!({
            "statements": [
                {"statement": nodes, "parameters": {}},
                {"statement": edges, "parameters": {}}
            ]
        });
        let path = format!("/db/{}/tx/commit", self.database);
        let mut request = self.http.post(format!("{}{path}", self.url)).json(&body);
        if let Some(password) = &self.password {
            request = request.basic_auth(self.user.clone().unwrap_or_default(), Some(password));
        }
        let response = request.send().await.map_err(|error| {
            Error::Message(format!("neo4j request failed: {}", error.without_url()))
        })?;
        let status = response.status();
        let text = response.text().await.map_err(|error| {
            Error::Message(format!("neo4j response could not be read: {error}"))
        })?;
        if !status.is_success() {
            let preview: String = text.chars().take(400).collect();
            return Err(Error::Message(format!(
                "neo4j returned {status}: {preview}"
            )));
        }
        let payload: Value = serde_json::from_str(&text).map_err(|error| {
            let preview: String = text.chars().take(400).collect();
            Error::Message(format!("neo4j response is not JSON ({error}): {preview}"))
        })?;
        if let Some(errors) = payload.get("errors").and_then(Value::as_array) {
            if let Some(first) = errors.first() {
                let code = first.get("code").and_then(Value::as_str).unwrap_or("?");
                let message = first
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown error");
                return Err(Error::Message(format!("neo4j {code}: {message}")));
            }
        }
        let results = payload
            .get("results")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Message("neo4j response has no results array".into()))?;
        if results.len() != 2 {
            return Err(Error::Message(format!(
                "neo4j returned {} result sets, expected 2",
                results.len()
            )));
        }
        Ok(results.clone())
    }
}

/// Rows of one Neo4j result table; columns are looked up by name.
fn rows_of(result: &Value, report: &mut MigrationReport) -> Vec<Vec<Value>> {
    if result.get("columns").and_then(Value::as_array).is_none() {
        report.warn("neo4j result has no columns array");
        return Vec::new();
    }
    let Some(data) = result.get("data").and_then(Value::as_array) else {
        report.warn("neo4j result has no data array");
        return Vec::new();
    };
    let mut rows = Vec::with_capacity(data.len());
    for item in data {
        match item.get("row").and_then(Value::as_array) {
            Some(row) => rows.push(row.clone()),
            None => report.skip("malformed_rows", 1),
        }
    }
    rows
}

fn tables_text<'a>(result: &Value, row: &'a [Value], column: &str) -> Option<&'a str> {
    let position = column_position(result, column)?;
    row.get(position)?.as_str()
}

fn tables_number(result: &Value, row: &[Value], column: &str) -> Option<f64> {
    let position = column_position(result, column)?;
    row.get(position)?.as_f64()
}

fn column_position(result: &Value, column: &str) -> Option<usize> {
    result
        .get("columns")?
        .as_array()?
        .iter()
        .position(|name| name.as_str() == Some(column))
}

/// True when the URL authority carries `user:password@`.
fn has_credentials(url: &str) -> bool {
    url.split_once("://")
        .map(|(_, rest)| {
            rest.split(['/', '?'])
                .next()
                .is_some_and(|authority| authority.contains('@'))
        })
        .unwrap_or(false)
}

fn validate_identifier(what: &str, value: &str) -> Result<()> {
    let valid = !value.is_empty()
        && value.len() <= 128
        && value
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.'));
    if valid {
        Ok(())
    } else {
        Err(Error::Message(format!(
            "{what} {value:?} must be 1..=128 characters of letters, digits, '_', '-' or '.'"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result() -> Value {
        json!({
            "columns": ["id", "description", "weight"],
            "data": [
                {"row": ["ООО «Ромашка»", "должник", 2.0]},
                {"row": [null, null, null]}
            ]
        })
    }

    #[test]
    fn reads_columns_by_name() {
        let value = result();
        let rows = rows_of(&value, &mut MigrationReport::default());
        assert_eq!(rows.len(), 2);
        assert_eq!(tables_text(&value, &rows[0], "id"), Some("ООО «Ромашка»"));
        assert_eq!(
            tables_text(&value, &rows[0], "description"),
            Some("должник")
        );
        assert_eq!(tables_number(&value, &rows[0], "weight"), Some(2.0));
        assert_eq!(tables_text(&value, &rows[1], "id"), None);
        assert_eq!(tables_text(&value, &rows[0], "missing"), None);
    }

    #[test]
    fn detects_url_credentials() {
        assert!(has_credentials("http://neo4j:secret@127.0.0.1:7474"));
        assert!(!has_credentials("http://127.0.0.1:7474"));
        assert!(!has_credentials("http://127.0.0.1:7474/db/neo4j"));
        assert!(!has_credentials("not a url"));
    }

    #[test]
    fn validates_database_and_label_names() {
        assert!(validate_identifier("label", "legal").is_ok());
        assert!(validate_identifier("label", "legal_2024.1").is_ok());
        assert!(validate_identifier("label", "").is_err());
        assert!(validate_identifier("label", "a`b").is_err());
        assert!(validate_identifier("label", "a/b").is_err());
    }
}
