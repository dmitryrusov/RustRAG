//! HTTP access and point encoding for the Qdrant vector store.
//!
//! One collection holds the vectors of one workspace. Points carry the logical
//! id, the vector kind and the insertion order in their payload; the physical
//! point id is a UUID derived from `kind` and the logical id, because Qdrant
//! accepts only UUIDs and unsigned integers as point ids.
//!
//! A save reconciles the collection with the workspace: it reads the stored
//! payloads, then upserts new or changed points and deletes points whose logical
//! id disappeared. Unchanged points are not rewritten, so a no-op save issues no
//! mutating request. Qdrant still has no transaction across points, so a reader
//! can observe a partial update; the record store stays the source of truth for
//! the next save.
//!
//! A point whose insertion order changed (for example after a document in the
//! middle was deleted) is re-upserted with its vector: Qdrant can update a
//! payload only for a whole point set, so a per-point `ord` move would be one
//! request per point. Re-upserting a moved point is cheaper than that and still
//! leaves every unmoved point untouched.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::mpsc::Receiver;
use std::time::Duration;

use serde_json::{json, Value};

use super::{Candidate, VectorStoreConfig};
use crate::error::{Error, Result};
use crate::ids::md5_hex;
use crate::store::records::{VectorKind, VectorRecord};

const TIMEOUT: Duration = Duration::from_secs(60);
const BATCH: usize = 256;
/// Visible ids per filtered scroll; bounds the JSON request body.
const FILTER_BATCH: usize = 2048;
/// Point ids per `has_id` sub-search of [`Client::search_within`].
const WITHIN_BATCH: usize = 4096;
/// Sub-searches per `/points/search/batch` request.
const WITHIN_SEARCHES: usize = 8;

/// A writer thread plus the collection it owns.
pub(super) fn spawn(
    config: &VectorStoreConfig,
    collection: &str,
    rx: Receiver<Command>,
) -> std::thread::JoinHandle<()> {
    let url = config.url.clone();
    let api_key = config.api_key.clone();
    let collection = collection.to_string();
    std::thread::Builder::new()
        .name("rustrag-qdrant-store".into())
        .spawn(move || worker(url, api_key, collection, rx))
        .expect("spawning the Qdrant store thread")
}

/// Commands accepted by the writer thread.
pub(super) enum Command {
    /// Read every point.
    Load(std::sync::mpsc::Sender<Result<Vec<VectorRecord>>>),
    /// Read only the points whose payload `id` is listed.
    LoadFiltered(
        Vec<String>,
        std::sync::mpsc::Sender<Result<Vec<VectorRecord>>>,
    ),
    /// Approximate top candidates without their vectors: ids and kinds only.
    SearchIds(
        Vec<Vec<f32>>,
        usize,
        std::sync::mpsc::Sender<Result<Vec<Candidate>>>,
    ),
    /// Exact top points among the listed logical ids, with their vectors.
    SearchWithin(
        Vec<f32>,
        VectorKind,
        Vec<String>,
        usize,
        std::sync::mpsc::Sender<Result<Vec<VectorRecord>>>,
    ),
    /// Replace every point; `None` means the workspace has no vectors.
    Save(
        Vec<VectorRecord>,
        Option<usize>,
        std::sync::mpsc::Sender<Result<()>>,
    ),
    /// Drop the collection; the reply says whether it existed.
    Delete(std::sync::mpsc::Sender<Result<bool>>),
    /// Stop the thread.
    Shutdown,
}

struct Client {
    http: reqwest::Client,
    base: String,
    api_key: Option<String>,
    collection: String,
}

impl Client {
    fn new(url: &str, api_key: Option<&str>, collection: &str) -> Result<Self> {
        // The client thread drives its runtime only inside `block_on`, and
        // Qdrant closes idle connections after about 5 seconds: a pooled
        // connection would be dead and unnoticed at the next command.
        let http = reqwest::Client::builder()
            .timeout(TIMEOUT)
            .pool_max_idle_per_host(0)
            .build()
            .map_err(|error| Error::Message(format!("cannot build the Qdrant client: {error}")))?;
        Ok(Self {
            http,
            base: url.trim_end_matches('/').to_string(),
            api_key: api_key.map(str::to_string),
            collection: collection.to_string(),
        })
    }

    fn collection_path(&self, suffix: &str) -> String {
        format!("/collections/{}{suffix}", self.collection)
    }

    async fn load(&self) -> Result<Vec<VectorRecord>> {
        let points = self.scroll(None).await?;
        Ok(points.into_iter().map(|(_, record)| record).collect())
    }

    /// Load only points whose payload `id` is in `ids`.
    ///
    /// Qdrant applies the filter while scrolling, so hidden editions never
    /// cross the network. The visible ids come from the PostgreSQL window
    /// filter; the result is sorted by payload `ord` exactly like a full load.
    /// Ids are sent in bounded batches to keep the request body small.
    async fn load_filtered(&self, ids: &[String]) -> Result<Vec<VectorRecord>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut points = Vec::new();
        for batch in ids.chunks(FILTER_BATCH) {
            points.extend(self.scroll(Some(visible_filter(batch))).await?);
        }
        // Each scroll batch is already sorted; the merged view must be too,
        // because retrieval relies on insertion order.
        points.sort_by_key(|(ord, _)| *ord);
        Ok(points.into_iter().map(|(_, record)| record).collect())
    }

    async fn scroll(&self, filter: Option<Value>) -> Result<Vec<(u64, VectorRecord)>> {
        let mut points = Vec::new();
        let mut offset: Option<Value> = None;
        loop {
            let mut body = json!({
                "limit": 256,
                "with_payload": true,
                "with_vector": true
            });
            if let Some(filter) = &filter {
                body["filter"] = filter.clone();
            }
            if let Some(current) = &offset {
                body["offset"] = current.clone();
            }
            let response = match self
                .post_optional(&self.collection_path("/points/scroll"), body)
                .await?
            {
                Some(response) => response,
                None => return Ok(Vec::new()),
            };
            let result = response
                .get("result")
                .ok_or_else(|| Error::Message("qdrant: scroll response has no result".into()))?;
            if let Some(page) = result.get("points").and_then(Value::as_array) {
                points.extend(page.iter().cloned());
            }
            match result
                .get("next_page_offset")
                .filter(|next| !next.is_null())
            {
                Some(next) => {
                    if offset.as_ref() == Some(next) {
                        return Err(Error::Message(
                            "qdrant: scroll returned the same offset twice".into(),
                        ));
                    }
                    offset = Some(next.clone());
                }
                None => break,
            }
        }
        decode_points(&points)
    }

    /// Approximate top candidates as payload-only hits.
    ///
    /// The search transfers no vectors, so a large over-fetch costs a few
    /// hundred kilobytes instead of tens of megabytes. The caller resolves the
    /// surviving ids into vectors with one filtered read.
    async fn search_ids(&self, vectors: &[Vec<f32>], limit: usize) -> Result<Vec<Candidate>> {
        if vectors.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let mut out: Vec<Candidate> = Vec::new();
        let mut seen: HashMap<(&'static str, String), usize> = HashMap::new();
        for vector in vectors {
            // One search per kind: in a single search the chunks crowd out the
            // entities and relations (1018 of the 1024 nearest points of a real
            // query were chunks), so a kind would reach the query with a
            // handful of candidates.
            for kind in [VectorKind::Chunk, VectorKind::Entity, VectorKind::Relation] {
                let body = json!({
                    "vector": vector,
                    "limit": limit,
                    "with_payload": true,
                    "with_vector": false,
                    "filter": kind_filter(kind),
                });
                let response = match self
                    .post_optional(&self.collection_path("/points/search"), body)
                    .await?
                {
                    Some(response) => response,
                    None => continue,
                };
                let result = response.get("result").ok_or_else(|| {
                    Error::Message("qdrant: search response has no result".into())
                })?;
                let Some(page) = result.as_array() else {
                    continue;
                };
                for point in page {
                    let state = decode_state(point)?;
                    let score = point.get("score").and_then(Value::as_f64).unwrap_or(0.0);
                    // A point found by several query vectors keeps its best score.
                    match seen.entry((kind_str(state.kind), state.id.clone())) {
                        Entry::Occupied(entry) => {
                            let best = &mut out[*entry.get()].score;
                            *best = best.max(score);
                        }
                        Entry::Vacant(entry) => {
                            entry.insert(out.len());
                            out.push(Candidate {
                                kind: state.kind,
                                id: state.id,
                                ord: state.ord,
                                score,
                            });
                        }
                    }
                }
            }
        }
        // Best first; equal scores fall back to insertion order so the result
        // is deterministic. The caller truncates this list, so it must not be
        // ordered by `ord` alone: that kept the oldest points, not the closest.
        out.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.ord.cmp(&b.ord)));
        Ok(out)
    }

    /// Exact top `limit` points of `kind` among the logical `ids`, by cosine
    /// similarity to `vector`, with their vectors; best first.
    ///
    /// The point ids are derived from `(kind, id)`, so the restriction is a
    /// `has_id` filter and needs no payload index. Large id sets are split into
    /// batches sent in one `/points/search/batch` request each; the top of
    /// the union is the top of the per-batch tops, so the result stays exact.
    async fn search_within(
        &self,
        vector: &[f32],
        kind: VectorKind,
        ids: &[String],
        limit: usize,
    ) -> Result<Vec<VectorRecord>> {
        if vector.is_empty() || ids.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let mut scored: Vec<(f64, VectorRecord)> = Vec::new();
        for group in ids.chunks(WITHIN_BATCH * WITHIN_SEARCHES) {
            let searches: Vec<Value> = group
                .chunks(WITHIN_BATCH)
                .map(|batch| {
                    let points: Vec<String> = batch.iter().map(|id| point_id(kind, id)).collect();
                    json!({
                        "vector": vector,
                        "limit": limit.min(batch.len()),
                        "filter": { "must": [{ "has_id": points }] },
                        "params": { "exact": true },
                        "with_payload": ["id", "kind"],
                        "with_vector": true,
                    })
                })
                .collect();
            let Some(response) = self
                .post_optional(
                    &self.collection_path("/points/search/batch"),
                    json!({ "searches": searches }),
                )
                .await?
            else {
                return Ok(Vec::new());
            };
            let result = response
                .get("result")
                .and_then(Value::as_array)
                .ok_or_else(|| Error::Message("qdrant: batch search has no result".into()))?;
            for page in result {
                let Some(page) = page.as_array() else {
                    continue;
                };
                for point in page {
                    let score = point.get("score").and_then(Value::as_f64).unwrap_or(0.0);
                    let (_, record) = decode_point(point, 0)?;
                    if record.kind == kind {
                        scored.push((score, record));
                    }
                }
            }
        }
        // Stable sort: equal scores keep the request order (the caller's rank).
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(limit);
        Ok(scored.into_iter().map(|(_, record)| record).collect())
    }

    async fn save(&self, vectors: &[VectorRecord], dimension: Option<usize>) -> Result<()> {
        let actual = vectors.first().map(|record| record.vector.len());
        if let Some(size) = dimension {
            if actual.is_some_and(|actual| actual != size) {
                return Err(Error::Message(format!(
                    "qdrant: workspace vectors have dimension {}, collection expects {size}",
                    actual.unwrap_or(0)
                )));
            }
        }
        let Some(size) = actual else {
            // No vectors: drop stale points, but keep the collection and its
            // dimension so a re-embedding does not need to recreate it.
            if self.collection_exists().await? {
                self.delete_points().await?;
            }
            return Ok(());
        };
        if vectors.iter().any(|record| record.vector.len() != size) {
            return Err(Error::Message(
                "qdrant: workspace vectors have mixed dimensions".into(),
            ));
        }
        self.ensure_collection(size).await?;

        let current = self.scroll_states().await?;
        let mut existing: HashMap<(String, String), PointState> =
            HashMap::with_capacity(current.len());
        for state in current {
            existing.insert((kind_str(state.kind).to_string(), state.id.clone()), state);
        }

        let mut desired: HashSet<(String, String)> = HashSet::with_capacity(vectors.len());
        let mut writes: Vec<usize> = Vec::new();
        for (index, record) in vectors.iter().enumerate() {
            let key = (kind_str(record.kind).to_string(), record.id.clone());
            desired.insert(key.clone());
            let hash = vector_hash(record);
            match existing.get(&key) {
                // Same content and same position: nothing to write.
                Some(state)
                    if state.hash.as_deref() == Some(hash.as_str())
                        && state.ord == index as u64 => {}
                // Same content, new position, or new/changed point: upsert.
                _ => writes.push(index),
            }
        }
        let deletes: Vec<String> = existing
            .iter()
            .filter(|(key, _)| !desired.contains(*key))
            .map(|(_, state)| state.uuid.clone())
            .collect();
        if !deletes.is_empty() {
            self.delete_point_ids(&deletes).await?;
        }
        for batch in writes.chunks(BATCH) {
            let points: Vec<Value> = batch
                .iter()
                .map(|&index| {
                    let record = &vectors[index];
                    json!({
                        "id": point_id(record.kind, &record.id),
                        "vector": record.vector,
                        "payload": {
                            "rustrag": true,
                            "id": record.id,
                            "kind": kind_str(record.kind),
                            "ord": index as u64,
                            "hash": vector_hash(record),
                        }
                    })
                })
                .collect();
            let response = self
                .put(
                    &format!("{}?wait=true", self.collection_path("/points")),
                    json!({ "points": points }),
                )
                .await?;
            if response.get("status").and_then(Value::as_str) == Some("error") {
                return Err(Error::Message("qdrant: point upsert failed".into()));
            }
        }
        Ok(())
    }

    /// Read the payload of every workspace point, without transferring vectors.
    ///
    /// The result is ordered by `ord`, like [`Client::load`]. Legacy points
    /// written before the `hash` field existed have `hash = None` and are
    /// rewritten once, which also populates the field.
    async fn scroll_states(&self) -> Result<Vec<PointState>> {
        let mut states = Vec::new();
        let mut offset: Option<Value> = None;
        loop {
            let mut body = json!({
                "limit": 256,
                "with_payload": true,
                "with_vector": false,
                "filter": workspace_filter(),
            });
            if let Some(current) = &offset {
                body["offset"] = current.clone();
            }
            let response = match self
                .post_optional(&self.collection_path("/points/scroll"), body)
                .await?
            {
                Some(response) => response,
                None => break,
            };
            let result = response
                .get("result")
                .ok_or_else(|| Error::Message("qdrant: scroll response has no result".into()))?;
            if let Some(page) = result.get("points").and_then(Value::as_array) {
                for point in page {
                    states.push(decode_state(point)?);
                }
            }
            match result
                .get("next_page_offset")
                .filter(|next| !next.is_null())
            {
                Some(next) => {
                    if offset.as_ref() == Some(next) {
                        return Err(Error::Message(
                            "qdrant: scroll returned the same offset twice".into(),
                        ));
                    }
                    offset = Some(next.clone());
                }
                None => break,
            }
        }
        states.sort_by_key(|state| state.ord);
        Ok(states)
    }

    /// Delete points by their physical Qdrant ids.
    async fn delete_point_ids(&self, ids: &[String]) -> Result<()> {
        for batch in ids.chunks(BATCH) {
            let response = self
                .post(
                    &format!("{}?wait=true", self.collection_path("/points/delete")),
                    json!({ "points": batch }),
                )
                .await?;
            if response.get("status").and_then(Value::as_str) == Some("error") {
                return Err(Error::Message("qdrant: point delete failed".into()));
            }
        }
        Ok(())
    }

    async fn delete_collection(&self) -> Result<bool> {
        if !self.collection_exists().await? {
            return Ok(false);
        }
        self.send(self.authorize(self.http.delete(format!(
            "{}{}",
            self.base,
            self.collection_path("")
        ))))
        .await?;
        Ok(true)
    }

    async fn collection_exists(&self) -> Result<bool> {
        Ok(self
            .send_optional(self.authorize(self.http.get(format!(
                "{}{}",
                self.base,
                self.collection_path("")
            ))))
            .await?
            .is_some())
    }

    async fn ensure_collection(&self, size: usize) -> Result<()> {
        let Some(info) = self
            .send_optional(self.authorize(self.http.get(format!(
                "{}{}",
                self.base,
                self.collection_path("")
            ))))
            .await?
        else {
            self.put(
                &self.collection_path(""),
                json!({ "vectors": { "size": size, "distance": "Cosine" } }),
            )
            .await?;
            self.create_id_index().await?;
            return Ok(());
        };
        let existing = info
            .get("result")
            .and_then(|result| result.get("config"))
            .and_then(|config| config.get("params"))
            .and_then(|params| params.get("vectors"))
            .and_then(|vectors| vectors.get("size"))
            .and_then(Value::as_u64);
        match existing {
            Some(existing) if existing as usize == size => {}
            Some(existing) => {
                return Err(Error::Message(format!(
                "qdrant collection {} stores dimension {existing}, workspace vectors have {size}; \
                     use another --vector-collection or delete the collection",
                self.collection
            )))
            }
            None => {
                return Err(Error::Message(format!(
                    "qdrant collection {} has no unnamed vector configuration",
                    self.collection
                )))
            }
        }
        let indexed = info
            .get("result")
            .and_then(|result| result.get("payload_schema"))
            .and_then(|schema| schema.get("id"))
            .is_some();
        if !indexed {
            self.create_id_index().await?;
        }
        Ok(())
    }

    /// Index the logical id so a visible scroll does not scan every point.
    ///
    /// Creating the keyword index is idempotent, so an older collection is
    /// upgraded on its next save. Without the index Qdrant still filters by
    /// scanning, but strict mode would reject the request.
    async fn create_id_index(&self) -> Result<()> {
        self.put(
            &format!("{}?wait=true", self.collection_path("/index")),
            json!({ "field_name": "id", "field_schema": "keyword" }),
        )
        .await?;
        Ok(())
    }

    async fn delete_points(&self) -> Result<()> {
        self.post(
            &format!("{}?wait=true", self.collection_path("/points/delete")),
            json!({ "filter": workspace_filter() }),
        )
        .await?;
        Ok(())
    }

    async fn post(&self, path: &str, body: Value) -> Result<Value> {
        let request = self.http.post(format!("{}{path}", self.base)).json(&body);
        self.send(self.authorize(request))
            .await?
            .ok_or_else(|| Error::Message(format!("qdrant: {path} returned 404")))
    }

    async fn post_optional(&self, path: &str, body: Value) -> Result<Option<Value>> {
        let request = self.http.post(format!("{}{path}", self.base)).json(&body);
        self.send_optional(self.authorize(request)).await
    }

    async fn put(&self, path: &str, body: Value) -> Result<Value> {
        let request = self.http.put(format!("{}{path}", self.base)).json(&body);
        self.send(self.authorize(request))
            .await?
            .ok_or_else(|| Error::Message(format!("qdrant: {path} returned 404")))
    }

    fn authorize(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.api_key {
            Some(key) => request.header("api-key", key),
            None => request,
        }
    }

    async fn send(&self, request: reqwest::RequestBuilder) -> Result<Option<Value>> {
        let response = request.send().await.map_err(|error| {
            Error::Message(format!(
                "qdrant request to {} failed: {}",
                redact_url(&self.base),
                error.without_url()
            ))
        })?;
        let status = response.status();
        let body = response.text().await.map_err(|error| {
            Error::Message(format!("qdrant response could not be read: {error}"))
        })?;
        parse_response(status, &body)
    }

    async fn send_optional(&self, request: reqwest::RequestBuilder) -> Result<Option<Value>> {
        let response = request.send().await.map_err(|error| {
            Error::Message(format!(
                "qdrant request to {} failed: {}",
                redact_url(&self.base),
                error.without_url()
            ))
        })?;
        let status = response.status();
        let body = response.text().await.map_err(|error| {
            Error::Message(format!("qdrant response could not be read: {error}"))
        })?;
        if status.as_u16() == 404 {
            return Ok(None);
        }
        parse_response(status, &body)
    }
}

fn parse_response(status: reqwest::StatusCode, body: &str) -> Result<Option<Value>> {
    if !status.is_success() {
        let preview: String = body.chars().take(400).collect();
        return Err(Error::Message(format!(
            "qdrant returned {status}: {preview}"
        )));
    }
    if body.trim().is_empty() {
        return Ok(Some(Value::Null));
    }
    serde_json::from_str(body).map(Some).map_err(|error| {
        let preview: String = body.chars().take(400).collect();
        Error::Message(format!("qdrant response is not JSON ({error}): {preview}"))
    })
}

fn worker(url: String, api_key: Option<String>, collection: String, rx: Receiver<Command>) {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            let message = format!("cannot start the Qdrant runtime: {error}");
            while let Ok(command) = rx.recv() {
                reject(command, &message);
            }
            return;
        }
    };
    let client = match Client::new(&url, api_key.as_deref(), &collection) {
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
            Command::LoadFiltered(ids, reply) => {
                let _ = reply.send(runtime.block_on(client.load_filtered(&ids)));
            }
            Command::SearchIds(vectors, limit, reply) => {
                let _ = reply.send(runtime.block_on(client.search_ids(&vectors, limit)));
            }
            Command::SearchWithin(vector, kind, ids, limit, reply) => {
                let _ =
                    reply.send(runtime.block_on(client.search_within(&vector, kind, &ids, limit)));
            }
            Command::Save(vectors, dimension, reply) => {
                let _ = reply.send(runtime.block_on(client.save(&vectors, dimension)));
            }
            Command::Delete(reply) => {
                let _ = reply.send(runtime.block_on(client.delete_collection()));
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
        Command::LoadFiltered(_, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::SearchIds(_, _, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::SearchWithin(_, _, _, _, reply) => {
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

fn kind_str(kind: VectorKind) -> &'static str {
    match kind {
        VectorKind::Entity => "entity",
        VectorKind::Relation => "relation",
        VectorKind::Chunk => "chunk",
    }
}

fn kind_from_str(value: &str) -> Result<VectorKind> {
    match value {
        "entity" => Ok(VectorKind::Entity),
        "relation" => Ok(VectorKind::Relation),
        "chunk" => Ok(VectorKind::Chunk),
        other => Err(Error::Message(format!(
            "qdrant: unknown vector kind {other:?}"
        ))),
    }
}

/// Filter for a visible-view scroll: payload `id` is one of `ids`.
fn visible_filter(ids: &[String]) -> Value {
    json!({
        "must": [{ "key": "id", "match": { "any": ids } }]
    })
}

/// Filter selecting only this workspace's points.
fn workspace_filter() -> Value {
    json!({ "must": [{ "key": "rustrag", "match": { "value": true } }] })
}

/// Filter selecting this workspace's points of one kind.
fn kind_filter(kind: VectorKind) -> Value {
    json!({ "must": [
        { "key": "rustrag", "match": { "value": true } },
        { "key": "kind", "match": { "value": kind_str(kind) } },
    ] })
}

/// Stored payload of one point, without its vector.
pub(super) struct PointState {
    uuid: String,
    kind: VectorKind,
    id: String,
    ord: u64,
    hash: Option<String>,
}

/// Decode a scroll page item into its payload state.
fn decode_state(point: &Value) -> Result<PointState> {
    let uuid = match point.get("id") {
        Some(Value::String(value)) => value.clone(),
        Some(Value::Number(value)) => value.to_string(),
        _ => return Err(Error::Message("qdrant: a point has no id to track".into())),
    };
    let payload = point.get("payload").cloned().unwrap_or(Value::Null);
    let id = payload
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Message("qdrant: a point has no payload id".into()))?;
    let kind = payload
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Message("qdrant: a point has no payload kind".into()))?;
    Ok(PointState {
        uuid,
        kind: kind_from_str(kind)?,
        id: id.to_string(),
        ord: payload.get("ord").and_then(Value::as_u64).unwrap_or(0),
        hash: payload
            .get("hash")
            .and_then(Value::as_str)
            .map(str::to_string),
    })
}

/// Content hash of a stored vector.
///
/// Covers the kind, the logical id and the raw little-endian values, so a
/// changed embedding, a renamed entity or a re-kindled record all require an
/// upsert while an identical one is skipped.
fn vector_hash(record: &VectorRecord) -> String {
    let kind = match record.kind {
        VectorKind::Entity => 0u8,
        VectorKind::Relation => 1,
        VectorKind::Chunk => 2,
    };
    let mut bytes = Vec::with_capacity(1 + record.id.len() + 4 + record.vector.len() * 4);
    bytes.push(kind);
    bytes.extend_from_slice(record.id.as_bytes());
    bytes.extend_from_slice(&(record.vector.len() as u32).to_le_bytes());
    for value in &record.vector {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    md5_hex(&bytes)
}

/// Decode scroll or search points into records, ordered by payload `ord`.
fn decode_points(points: &[Value]) -> Result<Vec<(u64, VectorRecord)>> {
    let mut out = Vec::with_capacity(points.len());
    for point in points {
        let decoded = decode_point(point, out.len() as u64)?;
        out.push(decoded);
    }
    out.sort_by_key(|(ord, _)| *ord);
    Ok(out)
}

/// Decode one point with its vector; `fallback_ord` is used without `ord`.
fn decode_point(point: &Value, fallback_ord: u64) -> Result<(u64, VectorRecord)> {
    let payload = point.get("payload").unwrap_or(&Value::Null);
    let id = payload
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Message("qdrant: a point has no payload id".into()))?;
    let kind = payload
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Message("qdrant: a point has no payload kind".into()))?;
    let kind = kind_from_str(kind)?;
    let ord = payload
        .get("ord")
        .and_then(Value::as_u64)
        .unwrap_or(fallback_ord);
    let values = point
        .get("vector")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::Message("qdrant: a point has no unnamed vector".into()))?;
    let mut vector = Vec::with_capacity(values.len());
    for value in values {
        vector.push(
            value
                .as_f64()
                .ok_or_else(|| Error::Message("qdrant: vector value is not a number".into()))?
                as f32,
        );
    }
    Ok((
        ord,
        VectorRecord {
            kind,
            id: id.to_string(),
            vector,
        },
    ))
}

/// Stable Qdrant point id for a logical vector id.
fn point_id(kind: VectorKind, id: &str) -> String {
    let hash = md5_hex(format!("{}:{id}", kind_str(kind)).as_bytes());
    format!(
        "{}-{}-{}-{}-{}",
        &hash[0..8],
        &hash[8..12],
        &hash[12..16],
        &hash[16..20],
        &hash[20..32]
    )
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

    fn read_request(stream: &mut std::net::TcpStream) {
        use std::io::Read;
        let mut data = Vec::new();
        let mut buffer = [0u8; 4096];
        loop {
            let read = stream.read(&mut buffer).unwrap_or(0);
            if read == 0 {
                return;
            }
            data.extend_from_slice(&buffer[..read]);
            let Some(end) = data.windows(4).position(|window| window == b"\r\n\r\n") else {
                continue;
            };
            let head = String::from_utf8_lossy(&data[..end]).to_ascii_lowercase();
            let length = head
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"))
                .and_then(|value| value.trim().parse::<usize>().ok())
                .unwrap_or(0);
            if data.len() >= end + 4 + length {
                return;
            }
        }
    }

    /// Qdrant closes idle connections after a few seconds. The client thread
    /// drives its runtime only inside `block_on`, so a pooled connection that
    /// the server closed in between is not noticed and the next request failed
    /// with "error sending request".
    #[test]
    fn a_connection_closed_while_idle_is_not_reused() {
        use std::io::Write;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { return };
                read_request(&mut stream);
                let body = r#"{"result":[],"status":"ok"}"#;
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                );
                std::thread::sleep(Duration::from_millis(50));
            }
        });
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let client = Client::new(&url, None, "c").unwrap();
        for _ in 0..3 {
            runtime
                .block_on(client.post("/ping", json!({ "a": 1 })))
                .unwrap();
            std::thread::sleep(Duration::from_millis(300));
        }
    }

    #[test]
    fn point_ids_are_stable_uuids() {
        let first = point_id(VectorKind::Chunk, "chunk-1");
        assert_eq!(first, point_id(VectorKind::Chunk, "chunk-1"));
        assert_eq!(first.len(), 36);
        assert_eq!(first.as_bytes()[8], b'-');
        assert_eq!(first.as_bytes()[13], b'-');
        assert_eq!(first.as_bytes()[18], b'-');
        assert_eq!(first.as_bytes()[23], b'-');
        assert_ne!(first, point_id(VectorKind::Entity, "chunk-1"));
    }

    #[test]
    fn kinds_round_trip() {
        for kind in [VectorKind::Chunk, VectorKind::Entity, VectorKind::Relation] {
            assert_eq!(kind_from_str(kind_str(kind)).unwrap(), kind);
        }
        assert!(kind_from_str("other").is_err());
    }

    #[test]
    fn a_visible_filter_matches_payload_ids() {
        let ids = vec!["chunk-1".to_string(), "договор".to_string()];
        let filter = visible_filter(&ids);
        assert_eq!(filter["must"][0]["key"], "id");
        assert_eq!(filter["must"][0]["match"]["any"], json!(ids));
    }

    #[test]
    fn vector_hash_covers_kind_id_and_values() {
        let base = VectorRecord {
            kind: VectorKind::Chunk,
            id: "chunk-1".into(),
            vector: vec![1.0, 2.0],
        };
        assert_eq!(vector_hash(&base), vector_hash(&base.clone()));

        let mut changed = base.clone();
        changed.vector[0] = 1.5;
        assert_ne!(vector_hash(&base), vector_hash(&changed));

        let mut renamed = base.clone();
        renamed.id = "chunk-2".into();
        assert_ne!(vector_hash(&base), vector_hash(&renamed));

        let other_kind = VectorRecord {
            kind: VectorKind::Entity,
            ..base.clone()
        };
        assert_ne!(vector_hash(&base), vector_hash(&other_kind));
    }
}
