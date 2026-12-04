//! `/documents/*` handlers for the compatible WebUI API.
//!
//! Ingesting endpoints accept a document and return a track id immediately; the
//! worker in [`crate::api::jobs`] indexes it in the background. The listing
//! endpoints merge persisted status rows with the documents themselves, so a
//! queued or failed document is visible before it has chunks.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use axum::body::Bytes;
use axum::extract::{Path as UrlPath, Query, State};
use axum::http::header::CONTENT_TYPE;
use axum::http::HeaderMap;
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::multipart;
use super::{default_name, timestamp, workspace};
use crate::api::jobs::{self, DocumentInput, PendingDocument};
use crate::api::{ApiError, AppState};
use crate::edition::DocumentMeta;
use crate::parse;
use crate::store::records::{DocStatus, DocStatusRecord, DocumentRecord};
use crate::store::{IndexOptions, Workspace};

const SCAN_SKIP_DIRS: &[&str] = &[
    "target",
    "dist",
    "vendor",
    "node_modules",
    ".git",
    ".pydeps",
];
/// Files of the server itself that may sit in the input directory.
const SERVER_FILES: &[&str] = &["settings.json", "users.json"];
const MAX_SCAN_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Default, Deserialize)]
pub(super) struct DocumentsRequest {
    #[serde(default)]
    status_filter: Option<String>,
    #[serde(default)]
    status_filters: Option<Vec<String>>,
    #[serde(default)]
    page: Option<usize>,
    #[serde(default)]
    page_size: Option<usize>,
    #[serde(default)]
    sort_field: Option<String>,
    #[serde(default)]
    sort_direction: Option<String>,
}

/// One document row in the WebUI shape.
#[derive(Clone, Debug, Serialize)]
pub(super) struct DocStatusView {
    id: String,
    content_summary: String,
    content_length: usize,
    status: &'static str,
    created_at: String,
    updated_at: String,
    track_id: String,
    chunks_count: usize,
    error_msg: Option<String>,
    metadata: Value,
    file_path: String,
}

impl DocStatusView {
    fn from_record(record: &DocStatusRecord) -> Self {
        Self {
            id: record.id.clone(),
            content_summary: record.content_summary.clone(),
            content_length: record.content_length,
            status: record.status.as_str(),
            created_at: record.created_at.clone(),
            updated_at: record.updated_at.clone(),
            track_id: record.track_id.clone(),
            chunks_count: record.chunks_count,
            error_msg: record.error_msg.clone(),
            metadata: record.metadata.clone(),
            file_path: record.file_path.clone(),
        }
    }

    fn legacy(document: &DocumentRecord, workspace: &Workspace) -> Self {
        let chunks: Vec<_> = workspace
            .chunks()
            .iter()
            .filter(|chunk| chunk.owners().contains(&document.id.as_str()))
            .collect();
        let content_length: usize = chunks
            .iter()
            .map(|chunk| chunk.content.chars().count())
            .sum();
        let summary: String = chunks
            .first()
            .map(|chunk| chunk.content.chars().take(160).collect())
            .unwrap_or_else(|| document.source.clone());
        Self {
            id: document.id.clone(),
            content_summary: summary,
            content_length,
            status: DocStatus::Processed.as_str(),
            created_at: timestamp(),
            updated_at: timestamp(),
            track_id: String::new(),
            chunks_count: chunks.len(),
            error_msg: None,
            metadata: json!({
                "work": document.work,
                "code": document.code,
                "valid_from": document.window.valid_from.map(|date| date.to_string()),
                "valid_to": document.window.valid_to.map(|date| date.to_string())
            }),
            file_path: document.source.clone(),
        }
    }
}

/// Status rows followed by documents written before statuses existed.
fn views(workspace: &Workspace) -> Vec<DocStatusView> {
    let mut out: Vec<DocStatusView> = workspace
        .doc_statuses()
        .iter()
        .map(DocStatusView::from_record)
        .collect();
    let known: std::collections::HashSet<&str> = workspace
        .doc_statuses()
        .iter()
        .map(|record| record.id.as_str())
        .collect();
    for document in workspace.documents() {
        if !known.contains(document.id.as_str()) {
            out.push(DocStatusView::legacy(document, workspace));
        }
    }
    out
}

fn count_statuses(views: &[DocStatusView]) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for status in [
        "pending",
        "parsing",
        "processing",
        "analyzing",
        "processed",
        "failed",
    ] {
        counts.insert(status.to_string(), 0);
    }
    for view in views {
        *counts.entry(view.status.to_string()).or_insert(0) += 1;
    }
    counts
}

pub(super) async fn documents_paginated(
    State(state): State<AppState>,
    Json(request): Json<DocumentsRequest>,
) -> Result<Json<Value>, ApiError> {
    let workspace = workspace(&state).await?;
    let workspace = workspace.read().await;
    let mut documents = views(&workspace);
    let counts = count_statuses(&documents);

    let filters: Vec<String> = match request.status_filters {
        Some(filters) if !filters.is_empty() => filters,
        _ => request.status_filter.into_iter().collect(),
    };
    if !filters.is_empty() {
        documents.retain(|document| filters.iter().any(|filter| filter == document.status));
    }
    let sort_field = request.sort_field.as_deref().unwrap_or("updated_at");
    match sort_field {
        "file_path" => documents.sort_by(|left, right| left.file_path.cmp(&right.file_path)),
        "created_at" => {
            documents.sort_by(|left, right| left.created_at.cmp(&right.created_at));
        }
        "updated_at" => {
            documents.sort_by(|left, right| left.updated_at.cmp(&right.updated_at));
        }
        _ => documents.sort_by(|left, right| left.id.cmp(&right.id)),
    }
    let descending = request.sort_direction.as_deref().unwrap_or("desc") == "desc";
    if descending {
        documents.reverse();
    }
    let total_count = documents.len();
    let page = request.page.unwrap_or(1).max(1);
    let page_size = request.page_size.unwrap_or(50).clamp(1, 200);
    let start = (page - 1).saturating_mul(page_size).min(total_count);
    let end = (start + page_size).min(total_count);
    let total_pages = total_count.div_ceil(page_size).max(1);
    Ok(Json(json!({
        "documents": documents[start..end],
        "pagination": {
            "page": page,
            "page_size": page_size,
            "total_count": total_count,
            "total_pages": total_pages,
            "has_next": page < total_pages,
            "has_prev": page > 1
        },
        "status_counts": counts
    })))
}

pub(super) async fn supported_file_types(State(state): State<AppState>) -> Json<Value> {
    let extensions: Vec<String> = parse::supported_extensions(&state.parser)
        .iter()
        .map(|extension| format!(".{extension}"))
        .collect();
    let native: Vec<String> = parse::NATIVE_EXTENSIONS
        .iter()
        .map(|extension| format!(".{extension}"))
        .collect();
    let mut engines = json!({ "native": native });
    if state.parser.enabled() {
        engines[state.parser.kind.as_str()] = json!([".pdf"]);
    }
    Json(json!({
        "supported_extensions": extensions,
        "engines": engines
    }))
}

pub(super) async fn pipeline_status(State(state): State<AppState>) -> Json<Value> {
    let status = state.pipeline_snapshot();
    Json(json!({
        "busy": status.busy,
        "job_name": status.job_name,
        "docs": status.docs,
        "batchs": status.batches,
        "cur_batch": status.cur_batch,
        "cancellation_requested": status.cancellation_requested,
        "latest_message": status.latest_message,
        "history_messages": status.history,
        "pipeline_busy": status.busy,
        "total_documents": status.docs,
        "processed_documents": status.cur_batch,
        "failed_documents": 0
    }))
}

pub(super) async fn status_counts(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let workspace = workspace(&state).await?;
    let workspace = workspace.read().await;
    let counts = count_statuses(&views(&workspace));
    Ok(Json(json!({ "status_counts": counts })))
}

#[derive(Debug, Deserialize)]
pub(super) struct TrackPath {
    id: String,
}

pub(super) async fn track_status(
    State(state): State<AppState>,
    UrlPath(path): UrlPath<TrackPath>,
) -> Result<Json<Value>, ApiError> {
    if path.id.trim().is_empty() {
        return Err(ApiError::bad_request("track id cannot be empty"));
    }
    let workspace = workspace(&state).await?;
    let workspace = workspace.read().await;
    let documents: Vec<DocStatusView> = views(&workspace)
        .into_iter()
        .filter(|document| document.track_id == path.id || document.id == path.id)
        .collect();
    let summary = count_statuses(&documents);
    let total = documents.len();
    Ok(Json(json!({
        "track_id": path.id,
        "documents": documents,
        "total_count": total,
        "status_summary": summary,
        "status_counts": summary
    })))
}

#[derive(Debug, Deserialize)]
pub(super) struct TextRequest {
    text: String,
    #[serde(default)]
    file_source: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(super) struct TextsRequest {
    texts: Vec<String>,
    #[serde(default)]
    file_sources: Option<Vec<String>>,
}

pub(super) async fn insert_text(
    State(state): State<AppState>,
    Json(request): Json<TextRequest>,
) -> Result<Json<Value>, ApiError> {
    let track_id = state.pipeline.track_id();
    let source = request
        .file_source
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| format!("webui/{track_id}"));
    enqueue(
        &state,
        track_id.clone(),
        vec![PendingDocument {
            input: DocumentInput::Text(request.text),
            source,
            metadata: DocumentMeta::default(),
            options: IndexOptions::default(),
        }],
    )
    .await?;
    Ok(Json(json!({
        "status": "success",
        "message": "Text accepted for background processing",
        "track_id": track_id
    })))
}

pub(super) async fn insert_texts(
    State(state): State<AppState>,
    Json(request): Json<TextsRequest>,
) -> Result<Json<Value>, ApiError> {
    let track_id = state.pipeline.track_id();
    let mut documents = Vec::with_capacity(request.texts.len());
    for (index, text) in request.texts.into_iter().enumerate() {
        let source = request
            .file_sources
            .as_ref()
            .and_then(|sources| sources.get(index))
            .filter(|value| !value.trim().is_empty())
            .cloned()
            .unwrap_or_else(|| format!("webui/{track_id}"));
        documents.push(PendingDocument {
            input: DocumentInput::Text(text),
            source,
            metadata: DocumentMeta::default(),
            options: IndexOptions::default(),
        });
    }
    enqueue(&state, track_id.clone(), documents).await?;
    Ok(Json(json!({
        "status": "success",
        "message": "Texts accepted for background processing",
        "track_id": track_id
    })))
}

async fn enqueue(
    state: &AppState,
    track_id: String,
    documents: Vec<PendingDocument>,
) -> Result<(), ApiError> {
    let name = default_name(state)?;
    let use_llm = state.llm.is_some();
    jobs::enqueue(state, &name, track_id, documents, use_llm).await?;
    Ok(())
}

/// Upload one file through the WebUI.
///
/// Text and Markdown are decoded here; DOCX and PDF keep their bytes until the
/// worker's `parsing` stage, so a large binary is never decoded as UTF-8.
pub(super) async fn upload(
    State(state): State<AppState>,
    _queue: jobs::QueueOpen,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let content_type = headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    let boundary = multipart::boundary(content_type).map_err(ApiError::bad_request)?;
    let parts = multipart::parse(&body, &boundary).map_err(ApiError::bad_request)?;
    drop(body);
    let part = parts
        .into_iter()
        .find(|part| part.name.as_deref() == Some("file") || part.filename.is_some())
        .ok_or_else(|| ApiError::bad_request("multipart body has no file part"))?;
    let filename = part
        .filename
        .filter(|name| !name.trim().is_empty())
        .unwrap_or_else(|| "upload.txt".to_string());
    let extension = filename
        .rsplit_once('.')
        .map(|(_, extension)| extension.to_ascii_lowercase())
        .unwrap_or_default();
    if !parse::accepts(&extension, &state.parser) {
        let message = if extension == "pdf" {
            "PDF parsing needs a sidecar: set RUSTRAG_PARSER_URL to a Docling \
             (/v1/convert/file) or MinerU (/file_parse) endpoint"
                .to_string()
        } else {
            format!(
                "unsupported file type '.{extension}'; supported: {}",
                parse::supported_extensions(&state.parser).join(", ")
            )
        };
        return Err(ApiError::unsupported_media(message));
    }
    let input = if parse::needs_parser(&extension) {
        DocumentInput::File {
            filename: filename.clone(),
            bytes: part.data,
        }
    } else {
        let text = String::from_utf8(part.data).map_err(|_| {
            ApiError::bad_request("uploaded file is not UTF-8 text; convert it before uploading")
        })?;
        let text = text.trim_start_matches('\u{feff}').to_string();
        if text.trim().is_empty() {
            return Err(ApiError::bad_request("uploaded file is empty"));
        }
        DocumentInput::Text(text)
    };

    let track_id = state.pipeline.track_id();
    enqueue(
        &state,
        track_id.clone(),
        vec![PendingDocument {
            input,
            source: filename.clone(),
            metadata: DocumentMeta::default(),
            options: IndexOptions::default(),
        }],
    )
    .await?;
    Ok(Json(json!({
        "status": "success",
        "message": format!("File '{filename}' accepted for background processing"),
        "track_id": track_id
    })))
}

#[derive(Debug, Deserialize)]
pub(super) struct DeleteRequest {
    #[serde(default)]
    doc_ids: Vec<String>,
    #[serde(default)]
    #[allow(dead_code)]
    delete_file: bool,
    #[serde(default)]
    #[allow(dead_code)]
    delete_llm_cache: bool,
}

/// Delete documents and every record only they supported.
pub(super) async fn delete_documents(
    State(state): State<AppState>,
    Json(request): Json<DeleteRequest>,
) -> Result<Json<Value>, ApiError> {
    if request.doc_ids.is_empty() {
        return Err(ApiError::bad_request("doc_ids must not be empty"));
    }
    let workspace = workspace(&state).await?;
    let mut workspace = workspace.write().await;
    let report = workspace.remove_documents(&request.doc_ids)?;
    workspace.save()?;
    workspace.persist_llm_cache()?;
    Ok(Json(json!({
        "status": "deletion_started",
        "message": format!(
            "Deleted {} of {} documents ({} chunks, {} entities, {} relations)",
            report.documents,
            request.doc_ids.len(),
            report.chunks,
            report.entities,
            report.relations
        ),
        "doc_id": request.doc_ids.first().cloned().unwrap_or_default(),
        "deleted": report
    })))
}

/// Clear every document from the workspace.
pub(super) async fn clear_documents(
    State(state): State<AppState>,
) -> Result<Json<Value>, ApiError> {
    let workspace = workspace(&state).await?;
    let mut workspace = workspace.write().await;
    let report = workspace.clear()?;
    workspace.save()?;
    workspace.persist_llm_cache()?;
    Ok(Json(json!({
        "status": "success",
        "message": format!("All documents cleared ({} documents)", report.documents),
        "deleted": report
    })))
}

/// Scan the registry root for supported files that are not indexed yet.
pub(super) async fn scan(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let name = default_name(&state)?.to_string();
    if state.registry.is_postgres() {
        return Ok(Json(json!({
            "status": "scanning_started",
            "message": "a PostgreSQL registry has no input directory to scan",
            "track_id": ""
        })));
    }
    state.recover_workspace(&name).await?;
    let root = state.registry.root().to_path_buf();
    let mut files = Vec::new();
    collect_files(&root, &mut files, 0, &state.parser);
    files.sort();

    let track_id = state.pipeline.track_id();
    let mut documents = Vec::new();
    let (mut known_ids, known_sources) = {
        let handle = state.handle(&name).await?;
        let workspace = handle.read().await;
        let mut ids: Vec<String> = workspace
            .documents()
            .iter()
            .map(|document| document.id.clone())
            .collect();
        ids.extend(
            workspace
                .doc_statuses()
                .iter()
                .map(|record| record.id.clone()),
        );
        ids.extend(
            workspace
                .doc_statuses()
                .iter()
                .filter_map(|record| record.metadata.get("input_raw_id"))
                .filter_map(|value| value.as_str())
                .map(str::to_string),
        );
        let sources = workspace
            .doc_statuses()
            .iter()
            .map(|record| record.file_path.clone())
            .chain(
                workspace
                    .documents()
                    .iter()
                    .map(|document| document.source.clone()),
            )
            .filter(|source| !source.is_empty())
            .collect::<std::collections::HashSet<String>>();
        (ids, sources)
    };
    let mut skipped = 0;
    for path in files {
        let Ok(metadata) = std::fs::metadata(&path) else {
            continue;
        };
        if metadata.len() > MAX_SCAN_BYTES {
            skipped += 1;
            continue;
        }
        let extension = path
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let source = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        if known_sources.contains(&source) {
            continue;
        }
        let Ok(bytes) = std::fs::read(&path) else {
            skipped += 1;
            continue;
        };
        let input = if parse::needs_parser(&extension) {
            DocumentInput::File {
                filename: path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("upload")
                    .to_string(),
                bytes,
            }
        } else {
            let Ok(text) = String::from_utf8(bytes) else {
                skipped += 1;
                continue;
            };
            let text = text.trim_start_matches('\u{feff}').to_string();
            if text.trim().is_empty() {
                continue;
            }
            DocumentInput::Text(text)
        };
        let id = input.id();
        if known_ids.iter().any(|known_id| known_id == &id) {
            continue;
        }
        known_ids.push(id);
        documents.push(PendingDocument {
            input,
            source,
            metadata: DocumentMeta::default(),
            options: IndexOptions::default(),
        });
    }

    if documents.is_empty() {
        return Ok(Json(json!({
            "status": "scanning_started",
            "message": format!("no new files found ({skipped} unreadable)"),
            "track_id": ""
        })));
    }
    let count = documents.len();
    enqueue_with_track(&state, name, track_id.clone(), documents).await?;
    Ok(Json(json!({
        "status": "scanning_started",
        "message": format!("queued {count} file(s), skipped {skipped}"),
        "track_id": track_id
    })))
}

/// Bounded progress of one scan job (`/documents/scan/status/{track_id}`).
///
/// The scan itself is synchronous, so the track's document rows are the source
/// of truth: a row that is still `pending`/`parsing`/`processing`/`analyzing`
/// means the job is running. The response mirrors the source's bounded schema
/// (aggregate counters plus three capped sample buckets), never the full file
/// list.
pub(super) async fn scan_status(
    State(state): State<AppState>,
    UrlPath(path): UrlPath<TrackPath>,
) -> Result<Json<Value>, ApiError> {
    if path.id.trim().is_empty() {
        return Err(ApiError::bad_request("track id cannot be empty"));
    }
    let workspace = workspace(&state).await?;
    let workspace = workspace.read().await;
    let documents: Vec<DocStatusView> = views(&workspace)
        .into_iter()
        .filter(|document| document.track_id == path.id)
        .collect();
    drop(workspace);
    if documents.is_empty() {
        return Err(ApiError::not_found(format!(
            "No scan job found for track_id {}",
            path.id
        )));
    }

    let mut counts = BTreeMap::new();
    counts.insert("total", documents.len());
    for status in [
        "pending",
        "parsing",
        "processing",
        "analyzing",
        "processed",
        "failed",
    ] {
        let count = documents
            .iter()
            .filter(|document| document.status == status)
            .count();
        counts.insert(status, count);
    }
    let non_terminal =
        counts["pending"] + counts["parsing"] + counts["processing"] + counts["analyzing"];
    let status = if non_terminal > 0 {
        "running"
    } else if counts["processed"] == 0 && counts["failed"] > 0 {
        "failed"
    } else {
        "completed"
    };
    let snapshot = state.pipeline.snapshot();
    let created = documents
        .iter()
        .map(|document| document.created_at.as_str())
        .min()
        .unwrap_or_default();
    let updated = documents
        .iter()
        .map(|document| document.updated_at.as_str())
        .max()
        .unwrap_or_default();
    let sample = |items: Vec<String>| {
        let total = items.len();
        let truncated = total > SCAN_SAMPLE_LIMIT;
        let dropped = total.saturating_sub(SCAN_SAMPLE_LIMIT);
        let mut items = items;
        items.truncate(SCAN_SAMPLE_LIMIT);
        json!({"items": items, "truncated": truncated, "dropped": dropped})
    };
    let processed = documents
        .iter()
        .filter(|document| document.status == "processed")
        .map(|document| document.file_path.clone())
        .collect::<Vec<_>>();
    let errors = documents
        .iter()
        .filter(|document| document.status == "failed")
        .map(|document| document.id.clone())
        .collect::<Vec<_>>();
    let message = if status == "running" && !snapshot.latest_message.is_empty() {
        snapshot.latest_message
    } else {
        format!(
            "{} processed, {} failed of {}",
            counts["processed"], counts["failed"], counts["total"]
        )
    };
    Ok(Json(json!({
        "track_id": path.id,
        "status": status,
        "counts": counts,
        "counters_dropped": 0,
        "samples": {
            "processed": sample(processed),
            "warning": sample(Vec::new()),
            "error": sample(errors)
        },
        "created_at": iso_epoch(created),
        "updated_at": iso_epoch(updated),
        "version": 1,
        "message": message
    })))
}

/// At most this many file ids are retained per sample bucket.
const SCAN_SAMPLE_LIMIT: usize = 20;

/// Convert an RFC 3339 UTC timestamp to epoch seconds without a date crate.
fn iso_epoch(value: &str) -> f64 {
    let parse = |range: std::ops::Range<usize>| value.get(range)?.parse::<i64>().ok();
    let (year, month, day) = (parse(0..4), parse(5..7), parse(8..10));
    let (Some(year), Some(month), Some(day)) = (year, month, day) else {
        return now_epoch();
    };
    let (hour, minute, second) = if value.len() >= 19 {
        (
            parse(11..13).unwrap_or(0),
            parse(14..16).unwrap_or(0),
            parse(17..19).unwrap_or(0),
        )
    } else {
        (0, 0, 0)
    };
    let days = days_from_civil(year, month as u32, day as u32);
    (days * 86_400 + hour * 3_600 + minute * 60 + second) as f64
}

/// Current epoch seconds, used when a status row has no usable timestamp.
fn now_epoch() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

/// Days since 1970-01-01 for a civil date (Howard Hinnant's algorithm).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let year_of_era = year - era * 400;
    let month_prime = (month as i64 + 9) % 12;
    let day_of_year = (153 * month_prime + 2) / 5 + day as i64 - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

async fn enqueue_with_track(
    state: &AppState,
    name: String,
    track_id: String,
    documents: Vec<PendingDocument>,
) -> Result<(), ApiError> {
    let use_llm = state.llm.is_some();
    jobs::enqueue(state, &name, track_id, documents, use_llm).await?;
    Ok(())
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>, depth: usize, config: &parse::ParserConfig) {
    if depth > 6 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with('.') {
            continue;
        }
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_dir() {
            if SCAN_SKIP_DIRS.contains(&name.as_ref()) || path.join("meta.json").exists() {
                continue;
            }
            collect_files(&path, out, depth + 1, config);
            continue;
        }
        if depth == 0 && SERVER_FILES.contains(&name.as_ref()) {
            continue;
        }
        let extension = path
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if parse::accepts(&extension, config) {
            out.push(path);
        }
    }
}

/// The file a failed document is retried from.
///
/// `file_path` is whatever the client sent as `file_source` or an upload name,
/// so it names a file only when it is a relative path of plain components to a
/// file a scan of the input directory would index too: not inside a hidden,
/// skipped or workspace directory, and not one of the server's own files. The
/// canonical path must stay under the root, which rules out symlinks that leave
/// it.
fn retry_path(root: &Path, file_path: &str) -> Option<PathBuf> {
    let relative = Path::new(file_path);
    let mut names = Vec::new();
    for component in relative.components() {
        let Component::Normal(name) = component else {
            return None;
        };
        let name = name.to_str()?;
        if name.starts_with('.') {
            return None;
        }
        names.push(name);
    }
    let (file, directories) = names.split_last()?;
    if directories.is_empty() && SERVER_FILES.contains(file) {
        return None;
    }
    let mut directory = root.to_path_buf();
    for name in directories {
        if SCAN_SKIP_DIRS.contains(name) {
            return None;
        }
        directory.push(name);
        if directory.join("meta.json").exists() {
            return None;
        }
    }
    let canonical = std::fs::canonicalize(directory.join(file)).ok()?;
    let inside = canonical.starts_with(std::fs::canonicalize(root).ok()?);
    (inside && canonical.is_file()).then_some(canonical)
}

/// Retry failed documents whose source file is still readable.
pub(super) async fn reprocess_failed(
    State(state): State<AppState>,
) -> Result<Json<Value>, ApiError> {
    let name = default_name(&state)?.to_string();
    let failed: Vec<(String, String)> = {
        let handle = state.handle(&name).await?;
        let workspace = handle.read().await;
        workspace
            .doc_statuses()
            .iter()
            .filter(|record| record.status == DocStatus::Failed)
            .map(|record| (record.id.clone(), record.file_path.clone()))
            .collect()
    };
    if failed.is_empty() {
        return Ok(Json(json!({
            "status": "reprocessing_started",
            "message": "no failed documents",
            "track_id": ""
        })));
    }
    let root = state.registry.root().to_path_buf();
    let mut documents = Vec::new();
    let mut retried = Vec::new();
    let mut missing = 0;
    for (id, file_path) in failed {
        let Some(candidate) = retry_path(&root, &file_path) else {
            missing += 1;
            continue;
        };
        let extension = candidate
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if !parse::accepts(&extension, &state.parser) {
            missing += 1;
            continue;
        }
        let Ok(bytes) = std::fs::read(&candidate) else {
            missing += 1;
            continue;
        };
        let input = if parse::needs_parser(&extension) {
            DocumentInput::File {
                filename: candidate
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("upload")
                    .to_string(),
                bytes,
            }
        } else {
            let Ok(text) = String::from_utf8(bytes) else {
                missing += 1;
                continue;
            };
            DocumentInput::Text(text.trim_start_matches('\u{feff}').to_string())
        };
        retried.push(id);
        documents.push(PendingDocument {
            input,
            source: file_path,
            metadata: DocumentMeta::default(),
            options: IndexOptions::default(),
        });
    }
    if !retried.is_empty() {
        let handle = state.handle(&name).await?;
        let mut workspace = handle.status_write().await;
        if workspace.remove_doc_statuses(&retried) > 0 {
            workspace.persist_statuses()?;
        }
    }
    if documents.is_empty() {
        return Ok(Json(json!({
            "status": "reprocessing_started",
            "message": format!("no retryable files: {missing} source file(s) are gone"),
            "track_id": ""
        })));
    }
    let track_id = state.pipeline.track_id();
    let count = documents.len();
    enqueue_with_track(&state, name, track_id.clone(), documents).await?;
    Ok(Json(json!({
        "status": "reprocessing_started",
        "message": format!("queued {count} failed document(s), skipped {missing}"),
        "track_id": track_id
    })))
}

/// Request cancellation of queued work.
pub(super) async fn cancel_pipeline(State(state): State<AppState>) -> Json<Value> {
    let busy = state.pipeline_snapshot().busy;
    if busy {
        state.pipeline.cancel();
    }
    Json(json!({
        "status": "cancelled",
        "message": if busy {
            "cancellation requested; the current document finishes first"
        } else {
            "no pipeline is running"
        }
    }))
}

#[derive(Debug, Deserialize)]
pub(super) struct ForceResetRequest {
    #[serde(default)]
    confirm: bool,
}

/// Force every non-terminal document to `failed`.
pub(super) async fn force_reset(
    State(state): State<AppState>,
    Json(request): Json<ForceResetRequest>,
) -> Result<Json<Value>, ApiError> {
    if !request.confirm {
        return Err(ApiError::bad_request(
            "set confirm=true to force-reset interrupted documents",
        ));
    }
    let workspace = workspace(&state).await?;
    let mut workspace = workspace.write().await;
    let changed = workspace.force_reset_statuses();
    if changed > 0 {
        workspace.persist_statuses()?;
    }
    Ok(Json(json!({
        "status": if changed > 0 { "reset" } else { "no_recovery_required" },
        "message": format!("{changed} document(s) moved to failed"),
        "reset": changed
    })))
}

#[derive(Debug, Deserialize)]
pub(super) struct ConflictQuery {
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    cursor: Option<String>,
}

/// Sources claimed by more than one document.
pub(super) async fn source_conflicts(
    State(state): State<AppState>,
    Query(query): Query<ConflictQuery>,
) -> Result<Json<Value>, ApiError> {
    let workspace = workspace(&state).await?;
    let workspace = workspace.read().await;
    let mut groups = source_groups(&workspace);
    groups.retain(|(_, ids)| ids.len() > 1);
    let offset = query
        .cursor
        .as_deref()
        .map(|cursor| cursor.parse::<usize>())
        .transpose()
        .map_err(|_| ApiError::bad_request("malformed cursor"))?
        .unwrap_or(0);
    let limit = query.limit.unwrap_or(50).clamp(1, 200);
    let total = groups.len();
    let end = (offset + limit).min(total);
    let conflicts: Vec<Value> = groups
        .get(offset..end)
        .unwrap_or_default()
        .iter()
        .map(|(source, ids)| {
            json!({
                "canonical_source_key": source,
                "candidate_count": ids.len(),
                "sample_doc_ids": ids.iter().take(20).collect::<Vec<_>>()
            })
        })
        .collect();
    let next_cursor = if end < total {
        Value::String(end.to_string())
    } else {
        Value::Null
    };
    Ok(Json(json!({
        "conflicts": conflicts,
        "next_cursor": next_cursor,
        "total": total
    })))
}

#[derive(Debug, Deserialize)]
pub(super) struct RepairRequest {
    canonical_source_key: String,
    primary_doc_id: String,
    #[serde(default = "default_true")]
    dry_run: bool,
    #[serde(default)]
    expected_candidate_count: Option<usize>,
    #[serde(default)]
    expected_candidate_fingerprint: Option<String>,
}

fn default_true() -> bool {
    true
}

/// Settle one source conflict by naming the primary document.
pub(super) async fn repair_source_conflict(
    State(state): State<AppState>,
    Json(request): Json<RepairRequest>,
) -> Result<Json<Value>, ApiError> {
    let workspace = workspace(&state).await?;
    let mut workspace = workspace.write().await;
    let groups = source_groups(&workspace);
    let Some((_, candidates)) = groups
        .iter()
        .find(|(source, _)| source == &request.canonical_source_key)
    else {
        return Err(ApiError::not_found(format!(
            "no documents claim source {}",
            request.canonical_source_key
        )));
    };
    if !candidates.contains(&request.primary_doc_id) {
        return Err(ApiError::conflict(
            "primary_doc_id is not one of the current candidates",
        ));
    }
    let fingerprint = fingerprint(candidates);
    if request.dry_run {
        return Ok(Json(json!({
            "status": "dry_run",
            "canonical_source_key": request.canonical_source_key,
            "candidate_count": candidates.len(),
            "fingerprint": fingerprint
        })));
    }
    if request
        .expected_candidate_count
        .is_some_and(|count| count != candidates.len())
        || request
            .expected_candidate_fingerprint
            .as_deref()
            .is_some_and(|expected| expected != fingerprint)
    {
        return Err(ApiError::conflict(
            "the candidate set changed; run a dry-run again",
        ));
    }
    let primary = request.primary_doc_id.clone();
    let mut demoted = 0;
    for record in workspace.doc_statuses_mut() {
        if record.file_path != request.canonical_source_key || record.id == primary {
            continue;
        }
        if let Some(metadata) = record.metadata.as_object_mut() {
            metadata.insert("is_duplicate".to_string(), Value::Bool(true));
            metadata.insert(
                "original_doc_id".to_string(),
                Value::String(primary.clone()),
            );
        }
        record.updated_at = crate::store::workspace::now_rfc3339();
        demoted += 1;
    }
    if demoted > 0 {
        workspace.persist_statuses()?;
    }
    Ok(Json(json!({
        "status": "repaired",
        "canonical_source_key": request.canonical_source_key,
        "primary_doc_id": primary,
        "candidate_count": candidates.len(),
        "demoted": demoted
    })))
}

/// Documents grouped by their declared source.
///
/// A demoted duplicate (`metadata.is_duplicate`) no longer claims its source, so
/// a repaired conflict disappears from this projection while its content and
/// status stay untouched.
fn source_groups(workspace: &Workspace) -> Vec<(String, Vec<String>)> {
    let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for record in workspace.doc_statuses() {
        if record.file_path.trim().is_empty() || is_duplicate(record) {
            continue;
        }
        let ids = groups.entry(record.file_path.clone()).or_default();
        if !ids.contains(&record.id) {
            ids.push(record.id.clone());
        }
    }
    let known: std::collections::HashSet<&str> = workspace
        .doc_statuses()
        .iter()
        .map(|record| record.id.as_str())
        .collect();
    for document in workspace.documents() {
        if known.contains(document.id.as_str()) || document.source.trim().is_empty() {
            continue;
        }
        let ids = groups.entry(document.source.clone()).or_default();
        if !ids.contains(&document.id) {
            ids.push(document.id.clone());
        }
    }
    let mut out: Vec<(String, Vec<String>)> = groups.into_iter().collect();
    for (_, ids) in &mut out {
        ids.sort();
    }
    out
}

fn is_duplicate(record: &DocStatusRecord) -> bool {
    record
        .metadata
        .get("is_duplicate")
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

fn fingerprint(ids: &[String]) -> String {
    let joined = ids.join("\n");
    crate::ids::md5_hex(joined.as_bytes())
}
