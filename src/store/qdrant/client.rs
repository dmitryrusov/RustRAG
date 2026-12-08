//! HTTP access and point encoding for the Qdrant vector store.
//!
//! One collection holds the vectors of one workspace. Points carry the logical
//! id, the vector kind and the insertion order in their payload; the physical
//! point id is a UUID derived from `kind` and the logical id, because Qdrant
//! accepts only UUIDs and unsigned integers as point ids.
//!
//! A save sends only the difference: deleted points, changed windows and new or
//! changed points (see `QdrantStore::save`). Unchanged points are not rewritten,
//! so a no-op save issues no request. Qdrant still has no transaction across
//! points, so a reader can observe a partial update; the record store stays the
//! source of truth for the next save.
//!
//! `ord` only has to increase along the workspace list (see
//! `store::ordinals`), so deleting a document moves no other point. A point
//! that must move anyway is re-upserted with its vector: Qdrant can update a
//! payload only for a whole point set, so a per-point `ord` move would be one
//! request per point.
//!
//! The payload also carries the validity window of the record behind the point
//! (`valid_from`/`valid_to`, packed `YYYYMMDD`), so an approximate search can
//! filter by date inside Qdrant. An open end is stored as a sentinel; a point
//! written before the window existed has no such fields and passes the filter.
//! Many points share one window, so a window change is one payload request per
//! distinct window, without the vectors.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::sync::mpsc::Receiver;
use std::time::Duration;

use serde_json::{json, Value};

use super::{Candidate, VectorStoreConfig};
use crate::edition::Date;
use crate::error::{Error, Result};
use crate::ids::md5_hex;
use crate::store::records::{VectorKind, VectorRecord, Window};
use crate::store::vector_ledger::StoredPoint;

const TIMEOUT: Duration = Duration::from_secs(60);
const BATCH: usize = 256;
/// Points per scroll page with vectors (a 1024-dimension point is about 10 KB
/// of JSON).
const SCROLL_PAGE: usize = 1024;
/// Points per scroll page of payloads only.
const STATE_PAGE: usize = 4096;
/// HNSW beam width of a candidate search, as a multiple of its limit.
///
/// With Qdrant's default (`ef = limit`) a kind-filtered search on the GOST
/// corpus (165 thousand points) returned only 33 of the exact top 64 entities
/// for one query; twice the limit gave 64 of 64 at the same latency.
///
/// A wider beam does not help a date-filtered search: on 2008-01-01 the
/// filtered walk found 226 of the 240 exact top-40 entities of six queries
/// and 210 of the 240 chunks with `ef` = 2048, and no more with 8192; ACORN
/// raised it to 234 and 239 at the same latency (~45 ms).
const SEARCH_EF_FACTOR: usize = 2;
/// Point ids per set-payload request.
const PAYLOAD_BATCH: usize = 1024;
/// Stored `valid_from` of a window open at the start.
const OPEN_FROM: u64 = 0;
/// Stored `valid_to` of a window open at the end; above every packed date.
const OPEN_TO: u64 = 99_999_999;
/// Payload indexes a save makes sure of: the logical id (visible scroll), the
/// kind and the marker (per-kind search), and the window (date filter).
const PAYLOAD_INDEXES: [(&str, &str); 5] = [
    ("id", "keyword"),
    ("kind", "keyword"),
    ("rustrag", "bool"),
    ("valid_from", "integer"),
    ("valid_to", "integer"),
];
/// Collection metadata key that records the owning workspace id.
const OWNER_KEY: &str = "rustrag_workspace";
/// Visible ids per filtered scroll; bounds the JSON request body.
const RETRIEVE_BATCH: usize = 512;
/// Point ids per `has_id` sub-search of [`Client::search_within`].
const WITHIN_BATCH: usize = 4096;
/// Sub-searches per `/points/search/batch` request.
const WITHIN_SEARCHES: usize = 8;

/// A writer thread plus the collection it owns.
pub(super) fn spawn(
    config: &VectorStoreConfig,
    collection: &str,
    rx: Receiver<Command>,
) -> Result<std::thread::JoinHandle<()>> {
    let url = config.url.clone();
    let api_key = config.api_key.clone();
    let collection = collection.to_string();
    std::thread::Builder::new()
        .name("rustrag-qdrant-store".into())
        .spawn(move || worker(url, api_key, collection, rx))
        .map_err(|error| Error::Message(format!("cannot start the Qdrant thread: {error}")))
}

/// Commands accepted by the writer thread.
pub(super) enum Command {
    /// Read every point.
    Load(std::sync::mpsc::Sender<Result<LoadedVectors>>),
    /// Read only the points whose payload `id` is listed.
    LoadFiltered(
        Vec<(VectorKind, String)>,
        std::sync::mpsc::Sender<Result<Vec<VectorRecord>>>,
    ),
    /// Approximate top candidates without their vectors: ids and kinds only,
    /// restricted to points whose window contains the date.
    SearchIds(
        Vec<Vec<f32>>,
        usize,
        Option<Date>,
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
    /// Read the payload of every workspace point, without vectors.
    States(std::sync::mpsc::Sender<Result<Vec<PointState>>>),
    /// Write one save's difference; the reply is `false` when the collection
    /// does not hold the expected number of points and nothing was written.
    Apply(Box<ApplyRequest>, std::sync::mpsc::Sender<Result<bool>>),
    /// Delete every workspace point, keeping the collection.
    Clear(std::sync::mpsc::Sender<Result<()>>),
    /// Write the windows of existing points without touching their vectors;
    /// the reply is the number of points updated.
    SyncWindows(
        Vec<(VectorKind, String, Window)>,
        std::sync::mpsc::Sender<Result<usize>>,
    ),
    /// Drop the collection; the reply says whether it existed.
    Delete(std::sync::mpsc::Sender<Result<bool>>),
    /// Check that the collection belongs to the workspace with this id and
    /// record the id when it has no owner; `true` when the collection exists.
    Claim(ClaimRequest, std::sync::mpsc::Sender<Result<bool>>),
    /// Stop the thread.
    Shutdown,
}

/// The workspace that asks to own a collection.
pub(super) struct ClaimRequest {
    pub(super) owner: String,
    /// `meta.json` did not name the collection when the workspace was opened.
    pub(super) fresh: bool,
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

    /// Every point, in `ord` order, with the stored `ord` and window of each
    /// when every point has them in increasing order.
    async fn load(&self) -> Result<LoadedVectors> {
        let mut points = Vec::new();
        let mut trackable = true;
        // Each page is decoded and dropped before the next one is read, so the
        // peak is the decoded vectors plus one page, not every point as JSON.
        self.scroll_pages(|page| {
            for value in page {
                let payload = value.get("payload").unwrap_or(&Value::Null);
                trackable &= payload.get("ord").and_then(Value::as_u64).is_some()
                    && payload.get("rustrag").and_then(Value::as_bool) == Some(true);
                let (ord, record) = decode_point(value, points.len() as u64)?;
                points.push((ord, record, payload_window(payload)));
            }
            Ok(())
        })
        .await?;
        points.sort_by_key(|(ord, _, _)| *ord);
        let stored = trackable.then(|| {
            points
                .iter()
                .map(|(ord, _, window)| StoredPoint {
                    ord: *ord,
                    window: *window,
                })
                .collect()
        });
        Ok(LoadedVectors {
            records: points.into_iter().map(|(_, record, _)| record).collect(),
            stored,
        })
    }

    /// Load the points of the listed `(kind, logical id)` keys.
    ///
    /// The physical point id is derived from the key, so this is a lookup by
    /// id (`POST /points`), not a payload filter: no index is consulted and
    /// the request carries 36 bytes per key. Keys without a point are skipped;
    /// the result is sorted by payload `ord` exactly like a full load. Keys go
    /// in bounded batches to keep both bodies small.
    async fn load_filtered(&self, keys: &[(VectorKind, String)]) -> Result<Vec<VectorRecord>> {
        let mut points: Vec<(u64, VectorRecord)> = Vec::new();
        for batch in keys.chunks(RETRIEVE_BATCH) {
            let ids: Vec<String> = batch.iter().map(|(kind, id)| point_id(*kind, id)).collect();
            let body = json!({ "ids": ids, "with_payload": true, "with_vector": true });
            let Some(response) = self
                .post_optional(&self.collection_path("/points"), body)
                .await?
            else {
                return Ok(Vec::new());
            };
            let page = response
                .get("result")
                .and_then(Value::as_array)
                .ok_or_else(|| Error::Message("qdrant: retrieve response has no result".into()))?;
            for value in page {
                let decoded = decode_point(value, points.len() as u64)?;
                points.push(decoded);
            }
        }
        // Each batch is unordered; the merged view must follow insertion
        // order, because retrieval relies on it.
        points.sort_by_key(|(ord, _)| *ord);
        Ok(points.into_iter().map(|(_, record)| record).collect())
    }

    /// Read every point, one page at a time, and hand each page to `each`. A missing collection yields no page.
    async fn scroll_pages(&self, mut each: impl FnMut(&[Value]) -> Result<()>) -> Result<()> {
        let mut offset: Option<Value> = None;
        loop {
            let mut body = json!({
                "limit": SCROLL_PAGE,
                "with_payload": true,
                "with_vector": true
            });
            if let Some(current) = &offset {
                body["offset"] = current.clone();
            }
            let response = match self.scroll_page(body, offset.is_none()).await? {
                Some(response) => response,
                None => return Ok(()),
            };
            let result = response
                .get("result")
                .ok_or_else(|| Error::Message("qdrant: scroll response has no result".into()))?;
            if let Some(page) = result.get("points").and_then(Value::as_array) {
                each(page)?;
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
        Ok(())
    }

    /// Approximate top candidates as payload-only hits.
    ///
    /// The search transfers no vectors, so a large over-fetch costs a few
    /// hundred kilobytes instead of tens of megabytes. The caller resolves the
    /// surviving ids into vectors with one filtered read.
    ///
    /// With `as_of`, Qdrant drops the points whose window excludes the date
    /// before ranking: otherwise the closest points of a past date can all be
    /// later editions, and nothing survives the local filter.
    async fn search_ids(
        &self,
        vectors: &[Vec<f32>],
        limit: usize,
        as_of: Option<Date>,
    ) -> Result<Vec<Candidate>> {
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
                let mut params = json!({ "hnsw_ef": limit.saturating_mul(SEARCH_EF_FACTOR) });
                if as_of.is_some() {
                    // A past date excludes most of a query's nearest points, and
                    // the plain filtered HNSW walk loses the visible ones behind
                    // them; ACORN also explores the neighbours of excluded
                    // points (Qdrant 1.16+, only for selective filters).
                    params["acorn"] = json!({ "enable": true });
                }
                let body = json!({
                    "vector": vector,
                    "limit": limit,
                    "with_payload": true,
                    "with_vector": false,
                    "filter": search_filter(kind, as_of),
                    "params": params,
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

    /// Write one save's difference.
    ///
    /// With `expect_count` the collection must hold exactly that many
    /// workspace points first; otherwise nothing is written and the result is
    /// `false`, and the caller compares the whole collection instead.
    async fn apply(&self, request: &ApplyRequest) -> Result<bool> {
        if let Some(expected) = request.expect_count {
            if self.count().await? != expected {
                return Ok(false);
            }
        }
        if !request.upserts.is_empty() {
            self.ensure_collection(request.size).await?;
        }
        if !request.deletes.is_empty() {
            self.delete_point_ids(&request.deletes).await?;
        }
        for batch in request.upserts.chunks(BATCH) {
            let points: Vec<Value> = batch
                .iter()
                .map(|(record, ord, (valid_from, valid_to))| {
                    json!({
                        "id": point_id(record.kind, &record.id),
                        "vector": record.vector,
                        "payload": {
                            "rustrag": true,
                            "id": record.id,
                            "kind": kind_str(record.kind),
                            "ord": ord,
                            "hash": vector_hash(record),
                            "valid_from": valid_from,
                            "valid_to": valid_to,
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
        self.set_windows(request.windows.clone()).await?;
        Ok(true)
    }

    /// Exact number of workspace points; 0 without a collection.
    async fn count(&self) -> Result<u64> {
        let Some(response) = self
            .post_optional(
                &self.collection_path("/points/count"),
                json!({ "filter": workspace_filter(), "exact": true }),
            )
            .await?
        else {
            return Ok(0);
        };
        response
            .get("result")
            .and_then(|result| result.get("count"))
            .and_then(Value::as_u64)
            .ok_or_else(|| Error::Message("qdrant: count response has no count".into()))
    }

    /// Delete every workspace point but keep the collection and its
    /// dimension, so a re-embedding does not need to recreate it.
    async fn clear(&self) -> Result<()> {
        if self.collection_exists().await? {
            self.delete_points().await?;
        }
        Ok(())
    }

    /// Write the windows of the listed logical points that exist and differ.
    ///
    /// Reads the payloads only, so a collection written before the window
    /// existed is upgraded without loading or re-sending a vector. Listed
    /// points that are not stored are ignored.
    async fn sync_windows(&self, entries: &[(VectorKind, String, Window)]) -> Result<usize> {
        let Some(info) = self.collection_info().await? else {
            return Ok(0);
        };
        self.ensure_indexes(&info).await?;
        let wanted: HashMap<(&'static str, &str), (u64, u64)> = entries
            .iter()
            .map(|(kind, id, window)| ((kind_str(*kind), id.as_str()), stored_window(window)))
            .collect();
        let mut updates = Vec::new();
        for state in self.scroll_states().await? {
            let Some(&window) = wanted.get(&(kind_str(state.kind), state.id.as_str())) else {
                continue;
            };
            if state.window != Some(window) {
                updates.push((state.uuid, window));
            }
        }
        let updated = updates.len();
        self.set_windows(updates).await?;
        Ok(updated)
    }

    /// Set `valid_from`/`valid_to` of points by physical id, one request per
    /// distinct window and id batch.
    async fn set_windows(&self, updates: Vec<(String, (u64, u64))>) -> Result<()> {
        let mut groups: BTreeMap<(u64, u64), Vec<String>> = BTreeMap::new();
        for (uuid, window) in updates {
            groups.entry(window).or_default().push(uuid);
        }
        for ((valid_from, valid_to), points) in groups {
            for batch in points.chunks(PAYLOAD_BATCH) {
                let response = self
                    .post(
                        &format!("{}?wait=true", self.collection_path("/points/payload")),
                        json!({
                            "payload": { "valid_from": valid_from, "valid_to": valid_to },
                            "points": batch,
                        }),
                    )
                    .await?;
                if response.get("status").and_then(Value::as_str) == Some("error") {
                    return Err(Error::Message("qdrant: set payload failed".into()));
                }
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
                "limit": STATE_PAGE,
                "with_payload": true,
                "with_vector": false,
                "filter": workspace_filter(),
            });
            if let Some(current) = &offset {
                body["offset"] = current.clone();
            }
            let response = match self.scroll_page(body, offset.is_none()).await? {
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

    /// One scroll page; `None` when the collection does not exist.
    ///
    /// A 404 means "no collection" only on the first page and only when the
    /// collection is really gone. Anywhere else it is an error: reading it as
    /// an empty list made a workspace open with no vectors, and its next save
    /// deleted every point.
    async fn scroll_page(&self, body: Value, first: bool) -> Result<Option<Value>> {
        if let Some(response) = self
            .post_optional(&self.collection_path("/points/scroll"), body)
            .await?
        {
            return Ok(Some(response));
        }
        if first && !self.collection_exists().await? {
            return Ok(None);
        }
        Err(Error::Message(format!(
            "qdrant: collection {} answered 404 to a scroll {}",
            self.collection,
            if first {
                "but exists"
            } else {
                "after the first page"
            }
        )))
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

    /// Make sure this collection belongs to `request.owner`.
    ///
    /// The owner sits in the collection's own metadata, not in a point: a
    /// point needs a vector and would be one more record to load and skip.
    /// A collection that does not exist yet has no owner to protect; it is
    /// stamped after the save that creates it (a second claim).
    async fn claim(&self, request: &ClaimRequest) -> Result<bool> {
        let Some(info) = self.collection_info().await? else {
            return Ok(false);
        };
        let result = info.get("result");
        let recorded = result
            .and_then(|result| result.get("config"))
            .and_then(|config| config.get("metadata"))
            .and_then(|metadata| metadata.get(OWNER_KEY))
            .and_then(Value::as_str);
        let points = result
            .and_then(|result| result.get("points_count"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let store = format!("Qdrant collection {}", self.collection);
        if crate::store::owner::decide(&store, recorded, &request.owner, request.fresh, points > 0)?
            == crate::store::owner::Claim::Stamp
        {
            self.stamp(&request.owner).await?;
        }
        Ok(true)
    }

    /// Write the owner into the collection metadata.
    ///
    /// A server that predates collection metadata answers with a client
    /// error: the check then stays off for it, as it was.
    async fn stamp(&self, owner: &str) -> Result<()> {
        let request = self
            .http
            .patch(format!("{}{}", self.base, self.collection_path("")))
            .json(&json!({ "metadata": { OWNER_KEY: owner } }));
        let response = self.authorize(request).send().await.map_err(|error| {
            Error::Message(format!(
                "qdrant request to {} failed: {}",
                redact_url(&self.base),
                error.without_url()
            ))
        })?;
        let status = response.status();
        if status.is_success() || status.is_client_error() {
            return Ok(());
        }
        let body = response.text().await.unwrap_or_default();
        parse_response(status, &body).map(|_| ())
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

    async fn collection_info(&self) -> Result<Option<Value>> {
        self.send_optional(self.authorize(self.http.get(format!(
            "{}{}",
            self.base,
            self.collection_path("")
        ))))
        .await
    }

    async fn ensure_collection(&self, size: usize) -> Result<()> {
        let Some(info) = self.collection_info().await? else {
            self.put(
                &self.collection_path(""),
                json!({ "vectors": { "size": size, "distance": "Cosine" } }),
            )
            .await?;
            return self.ensure_indexes(&Value::Null).await;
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
        self.ensure_indexes(&info).await
    }

    /// Create the payload indexes that `info` (a collection description) does
    /// not list.
    ///
    /// Without them Qdrant still filters, by scanning, but strict mode would
    /// reject the request and a narrow window filter can starve the HNSW
    /// search. Creating an index is idempotent, so an older collection is
    /// upgraded on its next save.
    async fn ensure_indexes(&self, info: &Value) -> Result<()> {
        let schema = info
            .get("result")
            .and_then(|result| result.get("payload_schema"));
        for (field, kind) in PAYLOAD_INDEXES {
            if schema.and_then(|schema| schema.get(field)).is_some() {
                continue;
            }
            self.put(
                &format!("{}?wait=true", self.collection_path("/index")),
                json!({ "field_name": field, "field_schema": kind }),
            )
            .await?;
        }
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
            reject_until_shutdown(&rx, &message);
            return;
        }
    };
    let client = match Client::new(&url, api_key.as_deref(), &collection) {
        Ok(client) => client,
        Err(error) => {
            reject_until_shutdown(&rx, &error.to_string());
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
            Command::SearchIds(vectors, limit, as_of, reply) => {
                let _ = reply.send(runtime.block_on(client.search_ids(&vectors, limit, as_of)));
            }
            Command::SearchWithin(vector, kind, ids, limit, reply) => {
                let _ =
                    reply.send(runtime.block_on(client.search_within(&vector, kind, &ids, limit)));
            }
            Command::States(reply) => {
                let _ = reply.send(runtime.block_on(client.scroll_states()));
            }
            Command::Apply(request, reply) => {
                let _ = reply.send(runtime.block_on(client.apply(&request)));
            }
            Command::Clear(reply) => {
                let _ = reply.send(runtime.block_on(client.clear()));
            }
            Command::SyncWindows(entries, reply) => {
                let _ = reply.send(runtime.block_on(client.sync_windows(&entries)));
            }
            Command::Delete(reply) => {
                let _ = reply.send(runtime.block_on(client.delete_collection()));
            }
            Command::Claim(request, reply) => {
                let _ = reply.send(runtime.block_on(client.claim(&request)));
            }
        }
    }
}

/// Answer every command with `message` until the store shuts the thread down
/// (its `Drop` joins the thread while it still holds the sender).
fn reject_until_shutdown(rx: &Receiver<Command>, message: &str) {
    while let Ok(command) = rx.recv() {
        if matches!(command, Command::Shutdown) {
            break;
        }
        reject(command, message);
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
        Command::SearchIds(_, _, _, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::SearchWithin(_, _, _, _, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::States(reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Apply(_, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Clear(reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::SyncWindows(_, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Delete(reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Claim(_, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Shutdown => {}
    }
}

pub(super) fn kind_str(kind: VectorKind) -> &'static str {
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

/// Filter selecting only this workspace's points.
fn workspace_filter() -> Value {
    json!({ "must": [{ "key": "rustrag", "match": { "value": true } }] })
}

/// Filter selecting the points of one kind, and with `as_of` only those whose
/// window contains the date.
///
/// The collection belongs to the workspace, so no marker condition is needed:
/// every result is decoded by payload `kind` and `id` anyway. A point without
/// window fields (written before they existed) matches: it is filtered
/// locally, as before.
fn search_filter(kind: VectorKind, as_of: Option<Date>) -> Value {
    let mut must = vec![json!({ "key": "kind", "match": { "value": kind_str(kind) } })];
    if let Some(date) = as_of {
        let date = u64::from(date.compact());
        must.push(json!({ "should": [
            { "is_empty": { "key": "valid_from" } },
            { "key": "valid_from", "range": { "lte": date } },
        ] }));
        must.push(json!({ "should": [
            { "is_empty": { "key": "valid_to" } },
            { "key": "valid_to", "range": { "gt": date } },
        ] }));
    }
    json!({ "must": must })
}

/// Payload form of a window: packed dates, open ends as sentinels.
pub(super) fn stored_window(window: &Window) -> (u64, u64) {
    (
        window
            .valid_from
            .map_or(OPEN_FROM, |date| u64::from(date.compact())),
        window
            .valid_to
            .map_or(OPEN_TO, |date| u64::from(date.compact())),
    )
}

/// Stored payload of one point, without its vector.
pub(super) struct PointState {
    pub(super) uuid: String,
    pub(super) kind: VectorKind,
    pub(super) id: String,
    pub(super) ord: u64,
    pub(super) hash: Option<String>,
    /// Stored window; `None` for a point written before the window existed.
    pub(super) window: Option<(u64, u64)>,
}

/// Every point of a collection, in `ord` order.
#[derive(Debug)]
pub(super) struct LoadedVectors {
    pub(super) records: Vec<VectorRecord>,
    /// Stored `ord` and window per record; `None` when some point lacks the
    /// fields of this release, and the next save compares the collection.
    pub(super) stored: Option<Vec<StoredPoint>>,
}

/// The difference one save writes.
pub(super) struct ApplyRequest {
    /// Workspace points the collection must hold first; `None` writes
    /// unconditionally.
    pub(super) expect_count: Option<u64>,
    /// Vector dimension, for a collection that does not exist yet.
    pub(super) size: usize,
    /// Physical ids to delete.
    pub(super) deletes: Vec<String>,
    /// Points to write with their vectors: the record, its `ord` and window.
    pub(super) upserts: Vec<(VectorRecord, u64, (u64, u64))>,
    /// Physical ids whose window alone changed.
    pub(super) windows: Vec<(String, (u64, u64))>,
}

fn payload_window(payload: &Value) -> Option<(u64, u64)> {
    payload
        .get("valid_from")
        .and_then(Value::as_u64)
        .zip(payload.get("valid_to").and_then(Value::as_u64))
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
        window: payload_window(&payload),
    })
}

/// Content hash of a stored vector.
///
/// Covers the kind, the logical id and the raw little-endian values, so a
/// changed embedding, a renamed entity or a re-kindled record all require an
/// upsert while an identical one is skipped.
pub(super) fn vector_hash(record: &VectorRecord) -> String {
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
pub(super) fn point_id(kind: VectorKind, id: &str) -> String {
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

    /// Serve scripted answers: `(status, body)` per request, in order.
    fn scripted(answers: Vec<(u16, &'static str)>) -> String {
        use std::io::Write;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let mut answers = answers.into_iter();
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { return };
                read_request(&mut stream);
                let Some((status, body)) = answers.next() else {
                    return;
                };
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        url
    }

    const PAGE: &str = r#"{"status":"ok","result":{"points":[{"id":"00000000-0000-0000-0000-000000000001","vector":[1.0],"payload":{"rustrag":true,"id":"c1","kind":"chunk","ord":0}}],"next_page_offset":"00000000-0000-0000-0000-000000000002"}}"#;
    const MISSING: &str = r#"{"status":{"error":"Not found"}}"#;

    #[test]
    fn a_collection_lost_in_the_middle_of_a_scroll_is_an_error() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let url = scripted(vec![(200, PAGE), (404, MISSING)]);
        let client = Client::new(&url, None, "c").unwrap();
        let error = runtime.block_on(client.load()).unwrap_err();
        assert!(
            error.to_string().contains("after the first page"),
            "{error}"
        );

        // The first page answers 404 but the collection is there.
        let url = scripted(vec![
            (404, MISSING),
            (200, r#"{"status":"ok","result":{}}"#),
        ]);
        let client = Client::new(&url, None, "c").unwrap();
        let error = runtime.block_on(client.load()).unwrap_err();
        assert!(error.to_string().contains("but exists"), "{error}");

        // No collection at all: a new workspace, nothing stored yet.
        let url = scripted(vec![(404, MISSING), (404, MISSING)]);
        let client = Client::new(&url, None, "c").unwrap();
        assert!(runtime.block_on(client.load()).unwrap().records.is_empty());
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
    fn the_search_filter_keeps_points_in_force_and_points_without_a_window() {
        let plain = search_filter(VectorKind::Entity, None);
        assert_eq!(plain["must"].as_array().unwrap().len(), 1);
        assert_eq!(plain["must"][0]["match"]["value"], "entity");

        let dated = search_filter(VectorKind::Chunk, Some(Date::parse("2008-03-01").unwrap()));
        let must = dated["must"].as_array().unwrap();
        assert_eq!(must.len(), 3);
        assert_eq!(
            must[1]["should"],
            json!([
                { "is_empty": { "key": "valid_from" } },
                { "key": "valid_from", "range": { "lte": 20080301 } },
            ])
        );
        assert_eq!(
            must[2]["should"],
            json!([
                { "is_empty": { "key": "valid_to" } },
                { "key": "valid_to", "range": { "gt": 20080301 } },
            ])
        );
    }

    #[test]
    fn open_window_ends_are_stored_as_sentinels_around_every_date() {
        assert_eq!(stored_window(&Window::default()), (OPEN_FROM, OPEN_TO));
        let window = Window {
            valid_from: Some(Date::parse("2010-03-01").unwrap()),
            valid_to: Some(Date::parse("9999-12-31").unwrap()),
        };
        assert_eq!(stored_window(&window), (20100301, 99991231));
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
