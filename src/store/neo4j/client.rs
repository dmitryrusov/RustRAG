//! HTTP transaction access for the Neo4j graph store.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::mpsc::Receiver;
use std::time::Duration;

use serde_json::{json, Value};

use super::GraphStoreConfig;
use crate::edition::Date;
use crate::error::{Error, Result};
use crate::ids::md5_hex;
use crate::store::records::{StoredEntity, StoredRelation, Window};

const TIMEOUT: Duration = Duration::from_secs(60);

const DELETE_OCCURRENCES: &str =
    "MATCH (o:RustRagEntityOccurrence {workspace: $workspace}) DETACH DELETE o";
const DELETE_CANONICAL: &str = "MATCH (e:RustRagEntity {workspace: $workspace}) DETACH DELETE e";
const DELETE_OCCURRENCES_BY_KEY: &str =
    "MATCH (o:RustRagEntityOccurrence {workspace: $workspace}) WHERE o.key IN $keys DETACH DELETE o";
const DELETE_RELATIONS_BY_KEY: &str = "MATCH (:RustRagEntity {workspace: $workspace})-\
    [r:RUSTRAG_REL {workspace: $workspace}]->(:RustRagEntity) \
    WHERE r.key IN $keys DELETE r";
const UPDATE_OCCURRENCE_ORDINALS: &str = "UNWIND $moves AS m \
    MATCH (o:RustRagEntityOccurrence {workspace: $workspace, key: m.key}) SET o.ord = m.ord";
const UPDATE_RELATION_ORDINALS: &str = "UNWIND $moves AS m \
    MATCH (:RustRagEntity {workspace: $workspace})-\
    [r:RUSTRAG_REL {workspace: $workspace, key: m.key}]->(:RustRagEntity) SET r.ord = m.ord";
const DELETE_ORPHAN_ENTITIES: &str = "MATCH (e:RustRagEntity {workspace: $workspace}) \
    WHERE NOT (e)<-[:RUSTRAG_INSTANCE_OF]-(:RustRagEntityOccurrence) \
      AND NOT (e)-[:RUSTRAG_REL]-() DETACH DELETE e";
const MERGE_NAMES: &str = "UNWIND $names AS name \
    MERGE (e:RustRagEntity {workspace: $workspace, name: name})";
const CREATE_OCCURRENCES: &str = "UNWIND $entities AS x \
    MATCH (e:RustRagEntity {workspace: $workspace, name: x.name}) \
    CREATE (o:RustRagEntityOccurrence {workspace: $workspace, key: x.key, ord: x.ord, name: x.name, \
        document_id: x.document_id, entity_type: x.entity_type, description: x.description, \
        source_ids: x.source_ids, file_path: x.file_path, valid_from: x.valid_from, \
        valid_to: x.valid_to}) \
    CREATE (o)-[:RUSTRAG_INSTANCE_OF]->(e)";
const CREATE_RELATIONS: &str = "UNWIND $relations AS x \
    MATCH (a:RustRagEntity {workspace: $workspace, name: x.src}), \
          (b:RustRagEntity {workspace: $workspace, name: x.tgt}) \
    CREATE (a)-[r:RUSTRAG_REL {workspace: $workspace, key: x.key, ord: x.ord, src: x.src, tgt: x.tgt, \
        document_id: x.document_id, description: x.description, keywords: x.keywords, \
        weight: x.weight, source_ids: x.source_ids, file_path: x.file_path, \
        valid_from: x.valid_from, valid_to: x.valid_to}]->(b)";
const LOAD_ENTITIES: &str = "MATCH (o:RustRagEntityOccurrence {workspace: $workspace}) \
    RETURN o.name, o.document_id, o.entity_type, o.description, o.source_ids, o.file_path, \
        o.valid_from, o.valid_to, o.ord ORDER BY o.ord";
const LOAD_RELATIONS: &str = "MATCH (a:RustRagEntity {workspace: $workspace})-\
    [r:RUSTRAG_REL {workspace: $workspace}]->(b:RustRagEntity) \
    RETURN r.src, r.tgt, r.document_id, r.description, r.keywords, r.weight, r.source_ids, \
        r.file_path, r.valid_from, r.valid_to, r.ord ORDER BY r.ord";
const LOAD_ENTITIES_VISIBLE: &str = "MATCH (o:RustRagEntityOccurrence {workspace: $workspace}) \
    WHERE (o.valid_from IS NULL OR o.valid_from <= $as_of) \
      AND (o.valid_to IS NULL OR $as_of < o.valid_to) \
    RETURN o.name, o.document_id, o.entity_type, o.description, o.source_ids, o.file_path, \
        o.valid_from, o.valid_to, o.ord ORDER BY o.ord";
const LOAD_RELATIONS_VISIBLE: &str = "MATCH (a:RustRagEntity {workspace: $workspace})-\
    [r:RUSTRAG_REL {workspace: $workspace}]->(b:RustRagEntity) \
    WHERE (r.valid_from IS NULL OR r.valid_from <= $as_of) \
      AND (r.valid_to IS NULL OR $as_of < r.valid_to) \
    RETURN r.src, r.tgt, r.document_id, r.description, r.keywords, r.weight, r.source_ids, \
        r.file_path, r.valid_from, r.valid_to, r.ord ORDER BY r.ord";
const LOAD_STATE_ENTITIES: &str = "MATCH (o:RustRagEntityOccurrence {workspace: $workspace}) \
    RETURN o.key AS key, o.ord AS ord ORDER BY o.ord";
const LOAD_STATE_RELATIONS: &str = "MATCH (:RustRagEntity {workspace: $workspace})-\
    [r:RUSTRAG_REL {workspace: $workspace}]->(:RustRagEntity) \
    RETURN r.key AS key, r.ord AS ord ORDER BY r.ord";

/// Commands accepted by the writer thread.
pub(super) enum Command {
    /// Read every entity occurrence and relation.
    Load(std::sync::mpsc::Sender<Result<(Vec<StoredEntity>, Vec<StoredRelation>)>>),
    /// Read the occurrences and relations valid on one date.
    LoadVisible(
        Date,
        std::sync::mpsc::Sender<Result<(Vec<StoredEntity>, Vec<StoredRelation>)>>,
    ),
    /// Replace the graph.
    Save(
        Vec<StoredEntity>,
        Vec<StoredRelation>,
        std::sync::mpsc::Sender<Result<()>>,
    ),
    /// Delete the graph of the workspace.
    Delete(std::sync::mpsc::Sender<Result<()>>),
    /// Stop the thread.
    Shutdown,
}

pub(super) fn spawn(
    config: &GraphStoreConfig,
    workspace: &str,
    rx: Receiver<Command>,
) -> Result<std::thread::JoinHandle<()>> {
    let config = config.clone();
    let workspace = workspace.to_string();
    std::thread::Builder::new()
        .name("rustrag-neo4j-store".into())
        .spawn(move || worker(config, workspace, rx))
        .map_err(|error| Error::Message(format!("cannot start the Neo4j thread: {error}")))
}

struct Client {
    http: reqwest::Client,
    url: String,
    database: String,
    user: Option<String>,
    password: Option<String>,
    workspace: String,
}

impl Client {
    fn new(config: &GraphStoreConfig, workspace: &str) -> Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(TIMEOUT)
            .build()
            .map_err(|error| Error::Message(format!("cannot build the Neo4j client: {error}")))?;
        Ok(Self {
            http,
            url: config.url.trim_end_matches('/').to_string(),
            database: config.database.clone(),
            user: config.user.clone(),
            password: config.password.clone(),
            workspace: workspace.to_string(),
        })
    }

    fn endpoint(&self) -> String {
        format!("{}/db/{}/tx/commit", self.url, self.database)
    }

    async fn load(&self) -> Result<(Vec<StoredEntity>, Vec<StoredRelation>)> {
        let body = json!({
            "statements": [
                { "statement": LOAD_ENTITIES, "parameters": { "workspace": self.workspace } },
                { "statement": LOAD_RELATIONS, "parameters": { "workspace": self.workspace } }
            ]
        });
        let response = self.send(body).await?;
        let entities = parse_entities(&response)?;
        let relations = parse_relations(&response)?;
        Ok((entities, relations))
    }

    async fn load_visible(&self, as_of: Date) -> Result<(Vec<StoredEntity>, Vec<StoredRelation>)> {
        let body = json!({
            "statements": [
                { "statement": LOAD_ENTITIES_VISIBLE,
                  "parameters": { "workspace": self.workspace, "as_of": as_of.to_string() } },
                { "statement": LOAD_RELATIONS_VISIBLE,
                  "parameters": { "workspace": self.workspace, "as_of": as_of.to_string() } }
            ]
        });
        let response = self.send(body).await?;
        let entities = parse_entities(&response)?;
        let relations = parse_relations(&response)?;
        Ok((entities, relations))
    }

    async fn save(&self, entities: &[StoredEntity], relations: &[StoredRelation]) -> Result<()> {
        let entity_rows = keyed_entities(entities);
        let relation_rows = keyed_relations(relations);
        let names = collect_names(entities, relations);
        let (current_entities, current_relations) = self.read_state().await?;
        // A graph stored before the `key` property existed cannot be diffed;
        // rewrite it once and record the keys.
        let legacy = current_entities.iter().any(|(key, _)| key.is_none())
            || current_relations.iter().any(|(key, _)| key.is_none());
        if legacy {
            return self.rewrite(&names, &entity_rows, &relation_rows).await;
        }

        let entity_plan = plan(&current_entities, &entity_rows);
        let relation_plan = plan(&current_relations, &relation_rows);
        if entity_plan.is_empty() && relation_plan.is_empty() {
            return Ok(());
        }
        let mut statements = Vec::new();
        if !entity_plan.deletes.is_empty() {
            statements.push(json!({
                "statement": DELETE_OCCURRENCES_BY_KEY,
                "parameters": { "workspace": self.workspace, "keys": entity_plan.deletes },
            }));
        }
        if !relation_plan.deletes.is_empty() {
            statements.push(json!({
                "statement": DELETE_RELATIONS_BY_KEY,
                "parameters": { "workspace": self.workspace, "keys": relation_plan.deletes },
            }));
        }
        statements.push(json!({
            "statement": MERGE_NAMES,
            "parameters": { "workspace": self.workspace, "names": names },
        }));
        if !entity_plan.creates.is_empty() {
            statements.push(json!({
                "statement": CREATE_OCCURRENCES,
                "parameters": { "workspace": self.workspace, "entities": entity_plan.creates },
            }));
        }
        if !relation_plan.creates.is_empty() {
            statements.push(json!({
                "statement": CREATE_RELATIONS,
                "parameters": { "workspace": self.workspace, "relations": relation_plan.creates },
            }));
        }
        if !entity_plan.moves.is_empty() {
            statements.push(json!({
                "statement": UPDATE_OCCURRENCE_ORDINALS,
                "parameters": { "workspace": self.workspace, "moves": entity_plan.moves },
            }));
        }
        if !relation_plan.moves.is_empty() {
            statements.push(json!({
                "statement": UPDATE_RELATION_ORDINALS,
                "parameters": { "workspace": self.workspace, "moves": relation_plan.moves },
            }));
        }
        statements.push(json!({
            "statement": DELETE_ORPHAN_ENTITIES,
            "parameters": { "workspace": self.workspace },
        }));
        self.send(json!({ "statements": statements })).await?;
        Ok(())
    }

    /// Replace the whole graph in one transaction (legacy upgrade).
    async fn rewrite(
        &self,
        names: &[String],
        entities: &[(String, usize, Value)],
        relations: &[(String, usize, Value)],
    ) -> Result<()> {
        let entity_values: Vec<Value> =
            entities.iter().map(|(_, _, value)| value.clone()).collect();
        let relation_values: Vec<Value> = relations
            .iter()
            .map(|(_, _, value)| value.clone())
            .collect();
        let body = json!({
            "statements": [
                { "statement": DELETE_OCCURRENCES,
                  "parameters": { "workspace": self.workspace } },
                { "statement": DELETE_CANONICAL,
                  "parameters": { "workspace": self.workspace } },
                { "statement": MERGE_NAMES,
                  "parameters": { "workspace": self.workspace, "names": names } },
                { "statement": CREATE_OCCURRENCES,
                  "parameters": { "workspace": self.workspace, "entities": entity_values } },
                { "statement": CREATE_RELATIONS,
                  "parameters": { "workspace": self.workspace, "relations": relation_values } }
            ]
        });
        self.send(body).await?;
        Ok(())
    }

    /// Read the stored key and insertion order of every occurrence and edge.
    async fn read_state(&self) -> Result<(Vec<(Option<String>, u64)>, Vec<(Option<String>, u64)>)> {
        let body = json!({
            "statements": [
                { "statement": LOAD_STATE_ENTITIES,
                  "parameters": { "workspace": self.workspace } },
                { "statement": LOAD_STATE_RELATIONS,
                  "parameters": { "workspace": self.workspace } }
            ]
        });
        let response = self.send(body).await?;
        Ok((parse_state(&response, 0)?, parse_state(&response, 1)?))
    }

    async fn delete(&self) -> Result<()> {
        let body = json!({
            "statements": [
                { "statement": DELETE_OCCURRENCES,
                  "parameters": { "workspace": self.workspace } },
                { "statement": DELETE_CANONICAL,
                  "parameters": { "workspace": self.workspace } }
            ]
        });
        self.send(body).await?;
        Ok(())
    }

    async fn send(&self, body: Value) -> Result<Value> {
        let mut request = self.http.post(self.endpoint()).json(&body);
        if let Some(user) = &self.user {
            request = request.basic_auth(user, self.password.as_deref());
        }
        let response = request.send().await.map_err(|error| {
            Error::Message(format!(
                "neo4j request to {} failed: {}",
                redact_url(&self.url),
                error.without_url()
            ))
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
        let value: Value = serde_json::from_str(&text).map_err(|error| {
            let preview: String = text.chars().take(400).collect();
            Error::Message(format!("neo4j response is not JSON ({error}): {preview}"))
        })?;
        if let Some(errors) = value.get("errors").and_then(Value::as_array) {
            if let Some(first) = errors.first() {
                let message = first
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown error");
                let code = first
                    .get("code")
                    .and_then(Value::as_str)
                    .unwrap_or("Neo.ClientError");
                return Err(Error::Message(format!("neo4j {code}: {message}")));
            }
        }
        Ok(value)
    }
}

/// The difference between the stored graph rows and the desired ones.
#[derive(Default)]
struct GraphPlan {
    deletes: Vec<String>,
    creates: Vec<Value>,
    moves: Vec<Value>,
}

impl GraphPlan {
    fn is_empty(&self) -> bool {
        self.deletes.is_empty() && self.creates.is_empty() && self.moves.is_empty()
    }
}

/// Plan the minimal graph writes that turn `current` into `desired`.
///
/// Keys already carry an occurrence suffix for identical records, so a key is
/// unique within its kind. A row whose content changed has a new key and is
/// therefore deleted and recreated; a row that only moved gets an `ord` update.
fn plan(current: &[(Option<String>, u64)], desired: &[(String, usize, Value)]) -> GraphPlan {
    let current_by_key: HashMap<&str, u64> = current
        .iter()
        .filter_map(|(key, ord)| key.as_deref().map(|key| (key, *ord)))
        .collect();
    let desired_keys: HashSet<&str> = desired.iter().map(|(key, _, _)| key.as_str()).collect();
    let mut plan = GraphPlan {
        deletes: current
            .iter()
            .filter_map(|(key, _)| key.as_deref())
            .filter(|key| !desired_keys.contains(key))
            .map(str::to_string)
            .collect(),
        ..GraphPlan::default()
    };
    for (key, ord, value) in desired {
        match current_by_key.get(key.as_str()) {
            Some(existing) if *existing == *ord as u64 => {}
            Some(_) => plan.moves.push(json!({ "key": key, "ord": ord })),
            None => plan.creates.push(value.clone()),
        }
    }
    plan
}

fn parse_state(response: &Value, index: usize) -> Result<Vec<(Option<String>, u64)>> {
    let rows = rows(response, index)?;
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        out.push((
            row.get(0).and_then(Value::as_str).map(str::to_string),
            row.get(1).and_then(Value::as_u64).unwrap_or(0),
        ));
    }
    Ok(out)
}

fn collect_names(entities: &[StoredEntity], relations: &[StoredRelation]) -> Vec<String> {
    let mut names = BTreeSet::new();
    for entity in entities {
        names.insert(entity.name.clone());
    }
    for relation in relations {
        names.insert(relation.src.clone());
        names.insert(relation.tgt.clone());
    }
    names.into_iter().collect()
}

fn keyed_entities(entities: &[StoredEntity]) -> Vec<(String, usize, Value)> {
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut out = Vec::with_capacity(entities.len());
    for (ord, entity) in entities.iter().enumerate() {
        let base = entity_hash(entity);
        let count = seen.entry(base.clone()).or_insert(0);
        let key = format!("{base}-{count}");
        *count += 1;
        out.push((key.clone(), ord, entity_value(entity, ord, &key)));
    }
    out
}

fn keyed_relations(relations: &[StoredRelation]) -> Vec<(String, usize, Value)> {
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut out = Vec::with_capacity(relations.len());
    for (ord, relation) in relations.iter().enumerate() {
        let base = relation_hash(relation);
        let count = seen.entry(base.clone()).or_insert(0);
        let key = format!("{base}-{count}");
        *count += 1;
        out.push((key.clone(), ord, relation_value(relation, ord, &key)));
    }
    out
}

/// Content hash of an entity occurrence.
///
/// The window is part of the hash, so a record whose validity changed is
/// rewritten; the occurrence suffix added by [`keyed_entities`] keeps two
/// identical records apart.
fn entity_hash(entity: &StoredEntity) -> String {
    let canonical = json!({
        "name": entity.name,
        "document_id": entity.document_id,
        "entity_type": entity.entity_type,
        "description": entity.description,
        "source_ids": entity.source_ids,
        "file_path": entity.file_path,
        "valid_from": entity.window.valid_from.map(|date| date.to_string()),
        "valid_to": entity.window.valid_to.map(|date| date.to_string()),
    });
    md5_hex(canonical.to_string().as_bytes())
}

fn relation_hash(relation: &StoredRelation) -> String {
    let canonical = json!({
        "src": relation.src,
        "tgt": relation.tgt,
        "document_id": relation.document_id,
        "description": relation.description,
        "keywords": relation.keywords,
        "weight": relation.weight,
        "source_ids": relation.source_ids,
        "file_path": relation.file_path,
        "valid_from": relation.window.valid_from.map(|date| date.to_string()),
        "valid_to": relation.window.valid_to.map(|date| date.to_string()),
    });
    md5_hex(canonical.to_string().as_bytes())
}

fn entity_value(entity: &StoredEntity, ord: usize, key: &str) -> Value {
    json!({
        "key": key,
        "ord": ord,
        "name": entity.name,
        "document_id": entity.document_id,
        "entity_type": entity.entity_type,
        "description": entity.description,
        "source_ids": entity.source_ids,
        "file_path": entity.file_path,
        "valid_from": entity.window.valid_from.map(|date| date.to_string()),
        "valid_to": entity.window.valid_to.map(|date| date.to_string()),
    })
}

fn relation_value(relation: &StoredRelation, ord: usize, key: &str) -> Value {
    json!({
        "key": key,
        "ord": ord,
        "src": relation.src,
        "tgt": relation.tgt,
        "document_id": relation.document_id,
        "description": relation.description,
        "keywords": relation.keywords,
        "weight": relation.weight,
        "source_ids": relation.source_ids,
        "file_path": relation.file_path,
        "valid_from": relation.window.valid_from.map(|date| date.to_string()),
        "valid_to": relation.window.valid_to.map(|date| date.to_string()),
    })
}

fn parse_entities(response: &Value) -> Result<Vec<StoredEntity>> {
    let rows = rows(response, 0)?;
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let name = required_text(row, 0, "o.name")?;
        let window = Window {
            valid_from: optional_date(row, 6)?,
            valid_to: optional_date(row, 7)?,
        };
        out.push(StoredEntity {
            name,
            document_id: optional_text(row, 1),
            entity_type: optional_text(row, 2).unwrap_or_default(),
            description: optional_text(row, 3).unwrap_or_default(),
            source_ids: string_list(row, 4),
            file_path: optional_text(row, 5).unwrap_or_default(),
            window,
        });
    }
    Ok(out)
}

fn parse_relations(response: &Value) -> Result<Vec<StoredRelation>> {
    let rows = rows(response, 1)?;
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let window = Window {
            valid_from: optional_date(row, 8)?,
            valid_to: optional_date(row, 9)?,
        };
        out.push(StoredRelation {
            src: required_text(row, 0, "r.src")?,
            tgt: required_text(row, 1, "r.tgt")?,
            document_id: optional_text(row, 2),
            description: optional_text(row, 3).unwrap_or_default(),
            keywords: optional_text(row, 4).unwrap_or_default(),
            weight: row
                .get(5)
                .and_then(Value::as_f64)
                .filter(|value| value.is_finite())
                .unwrap_or(1.0),
            source_ids: string_list(row, 6),
            file_path: optional_text(row, 7).unwrap_or_default(),
            window,
        });
    }
    Ok(out)
}

fn rows(response: &Value, index: usize) -> Result<Vec<&Value>> {
    let result = response
        .get("results")
        .and_then(Value::as_array)
        .and_then(|results| results.get(index))
        .ok_or_else(|| Error::Message(format!("neo4j: response has no result {index}")))?;
    if let Some(error) = result.get("error").and_then(Value::as_str) {
        return Err(Error::Message(format!("neo4j: {error}")));
    }
    let data = result
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::Message("neo4j: result has no data array".into()))?;
    data.iter()
        .map(|item| {
            item.get("row")
                .ok_or_else(|| Error::Message("neo4j: row has no row field".into()))
        })
        .collect()
}

fn required_text(row: &Value, index: usize, field: &str) -> Result<String> {
    optional_text(row, index)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| Error::Message(format!("neo4j: {field} is empty")))
}

fn optional_text(row: &Value, index: usize) -> Option<String> {
    row.get(index).and_then(Value::as_str).map(str::to_string)
}

fn optional_date(row: &Value, index: usize) -> Result<Option<Date>> {
    match optional_text(row, index).filter(|value| !value.is_empty()) {
        Some(value) => Ok(Some(Date::parse(&value)?)),
        None => Ok(None),
    }
}

fn string_list(row: &Value, index: usize) -> Vec<String> {
    row.get(index)
        .and_then(Value::as_array)
        .map(|values| {
            values
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn worker(config: GraphStoreConfig, workspace: String, rx: Receiver<Command>) {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            let message = format!("cannot start the Neo4j runtime: {error}");
            while let Ok(command) = rx.recv() {
                reject(command, &message);
            }
            return;
        }
    };
    let client = match Client::new(&config, &workspace) {
        Ok(client) => client,
        Err(error) => {
            while let Ok(command) = rx.recv() {
                reject(command, &error.to_string());
            }
            return;
        }
    };
    while let Ok(command) = rx.recv() {
        match command {
            Command::Shutdown => break,
            Command::Load(reply) => {
                let _ = reply.send(runtime.block_on(client.load()));
            }
            Command::LoadVisible(as_of, reply) => {
                let _ = reply.send(runtime.block_on(client.load_visible(as_of)));
            }
            Command::Save(entities, relations, reply) => {
                let _ = reply.send(runtime.block_on(client.save(&entities, &relations)));
            }
            Command::Delete(reply) => {
                let _ = reply.send(runtime.block_on(client.delete()));
            }
        }
    }
}

fn reject(command: Command, message: &str) {
    let error = || Error::Message(message.to_string());
    match command {
        Command::Load(reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::LoadVisible(_, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Save(_, _, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Delete(reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Shutdown => {}
    }
}

/// Hides the password of an HTTP URL.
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
    fn entity_parameters_match_the_load_columns() {
        let entity = StoredEntity {
            name: "Должник".into(),
            document_id: Some("doc-1".into()),
            entity_type: "person".into(),
            description: "обязанное лицо".into(),
            source_ids: vec!["chunk-1".into()],
            file_path: "doc.txt".into(),
            window: Window {
                valid_from: Some(Date::parse("2020-01-01").unwrap()),
                valid_to: None,
            },
        };
        let value = entity_value(&entity, 3, "abc-0");
        assert_eq!(value["ord"], 3);
        assert_eq!(value["key"], "abc-0");
        assert_eq!(value["name"], "Должник");
        assert_eq!(value["valid_from"], "2020-01-01");
        assert!(value["valid_to"].is_null());
    }

    #[test]
    fn graph_keys_are_stable_and_identical_records_get_suffixes() {
        let entity = StoredEntity {
            name: "Должник".into(),
            ..Default::default()
        };
        let first = keyed_entities(std::slice::from_ref(&entity));
        let second = keyed_entities(std::slice::from_ref(&entity));
        assert_eq!(first[0].0, second[0].0, "same content, same key");

        let duplicated = keyed_entities(&[entity.clone(), entity]);
        assert_ne!(duplicated[0].0, duplicated[1].0);
        assert!(duplicated[0].0.ends_with("-0"));
        assert!(duplicated[1].0.ends_with("-1"));

        // A disappeared key is deleted; an unchanged one produces no request.
        let current = vec![(Some(first[0].0.clone()), 0), (Some("other-0".into()), 1)];
        let unchanged_plan = plan(&current, &first);
        assert_eq!(unchanged_plan.deletes, vec!["other-0".to_string()]);
        assert!(unchanged_plan.creates.is_empty());
        assert!(unchanged_plan.moves.is_empty());

        // Reordering the same content only moves the ordinals.
        let two = keyed_entities(&[
            StoredEntity {
                name: "Должник".into(),
                ..Default::default()
            },
            StoredEntity {
                name: "Кредитор".into(),
                ..Default::default()
            },
        ]);
        let reversed = keyed_entities(&[
            StoredEntity {
                name: "Кредитор".into(),
                ..Default::default()
            },
            StoredEntity {
                name: "Должник".into(),
                ..Default::default()
            },
        ]);
        let current: Vec<(Option<String>, u64)> = two
            .iter()
            .map(|(key, ord, _)| (Some(key.clone()), *ord as u64))
            .collect();
        let move_plan = plan(&current, &reversed);
        assert!(move_plan.deletes.is_empty());
        assert!(move_plan.creates.is_empty());
        assert_eq!(move_plan.moves.len(), 2);
    }

    #[test]
    fn parses_null_columns() {
        let row = json!([
            "Должник",
            null,
            null,
            null,
            ["chunk-1"],
            null,
            null,
            null,
            0
        ]);
        let entities = parse_entities(&json!({
            "results": [
                { "data": [{ "row": row }] },
                { "data": [] }
            ],
            "errors": []
        }))
        .unwrap();
        assert_eq!(entities.len(), 1);
        assert_eq!(entities[0].document_id, None);
        assert_eq!(entities[0].source_ids, vec!["chunk-1"]);
        assert_eq!(entities[0].window, Window::default());
    }

    #[test]
    fn redacts_a_password() {
        assert_eq!(
            redact_url("http://user:secret@host:7474"),
            "http://user:***@host:7474"
        );
    }
}
