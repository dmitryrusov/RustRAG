//! Background document pipeline: queue, statuses and stage transitions.
//!
//! The WebUI expects `POST /documents/text|texts|upload` to return a track id
//! immediately and to expose progress through `/documents/pipeline_status` and
//! `/documents/track_status/{track_id}`. Indexing therefore runs on one worker
//! task per server process:
//!
//! `pending -> parsing -> processing -> analyzing -> processed | failed`
//!
//! `parsing` exists only for files (DOCX/PDF): the parser replaces the raw
//! bytes with text and the provisional content id with the text id.
//!
//! Every transition is persisted next to the workspace records, so a queued or
//! failed document survives a restart and is visible in `/documents/paginated`
//! before it has chunks. A job that was interrupted by a restart is marked
//! `failed` on the next status read; `/documents/reprocess_failed` can retry a
//! document whose source file is still readable.
//!
//! The worker is a single consumer: indexing writes one workspace at a time, so
//! there is no concurrent `save` from two jobs. Provider calls (`analyzing`) run
//! before the write guard is taken, exactly like the synchronous handlers.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

use once_cell::sync::Lazy;
use regex::Regex;
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::Notify;
use tokio::task::JoinHandle;

use crate::edition::DocumentMeta;
use crate::ids::md5_hex;
use crate::parse::{parse_upload, ParsedAsset};
use crate::pipeline::PipelineConfig;
use crate::store::records::{AssetRecord, DocStatus, DocStatusRecord};
use crate::store::IndexOptions;

use super::{ApiError, AppState};

/// Input of one accepted document.
#[derive(Clone, Debug)]
pub(crate) enum DocumentInput {
    /// Text inserted through the API.
    Text(String),
    /// A file whose parser has not run yet.
    File {
        /// Upload name, used for extension routing.
        filename: String,
        /// Raw bytes.
        bytes: Vec<u8>,
    },
}

impl DocumentInput {
    /// Provisional id: the text id, or a hash of the raw file bytes.
    ///
    /// A file's real id is the id of its parsed text; the provisional id keeps
    /// the `pending`/`parsing` row addressable until the parser runs.
    pub(crate) fn id(&self) -> String {
        match self {
            Self::Text(text) => crate::ids::document_id(text),
            Self::File { bytes, .. } => {
                format!("{}{}", crate::ids::PREFIX_DOC, crate::ids::md5_hex(bytes))
            }
        }
    }

    /// Preview and character length for the status row.
    pub(crate) fn preview(&self) -> (String, usize) {
        match self {
            Self::Text(text) => (summary(text), text.chars().count()),
            Self::File { filename, .. } => (filename.clone(), 0),
        }
    }

    /// Bytes the input holds in memory while it waits.
    fn size(&self) -> usize {
        match self {
            Self::Text(text) => text.len(),
            Self::File { bytes, .. } => bytes.len(),
        }
    }

    fn as_text(&self) -> &str {
        match self {
            Self::Text(text) => text,
            Self::File { .. } => "",
        }
    }

    fn is_file(&self) -> bool {
        matches!(self, Self::File { .. })
    }
}

/// One accepted document waiting for the worker.
#[derive(Clone, Debug)]
pub(crate) struct IndexJob {
    /// Workspace name the job belongs to.
    pub(crate) workspace: String,
    /// Document id (content hash; provisional until a file is parsed).
    pub(crate) id: String,
    /// Track id shared by one request.
    pub(crate) track_id: String,
    /// Text or raw file.
    pub(crate) input: DocumentInput,
    /// Source path or title.
    pub(crate) source: String,
    /// Validity/code metadata.
    pub(crate) metadata: DocumentMeta,
    /// Chunking options.
    pub(crate) options: IndexOptions,
    /// Use the configured provider for extraction.
    pub(crate) use_llm: bool,
    /// Cancellations requested before the job was queued; a later one cancels it.
    pub(crate) epoch: u64,
    /// Bytes counted against the queue limit while the job waits.
    pub(crate) queued_bytes: Option<usize>,
}

impl IndexJob {
    /// The job without its input, enough to write a status row.
    fn without_input(&self) -> Self {
        Self {
            input: DocumentInput::Text(String::new()),
            ..self.clone()
        }
    }
}

/// Snapshot of the pipeline counters returned by `/documents/pipeline_status`.
#[derive(Clone, Debug, Default)]
pub(crate) struct PipelineSnapshot {
    /// A job is running or queued.
    pub(crate) busy: bool,
    /// Source of the current job.
    pub(crate) job_name: String,
    /// Documents accepted in the current run.
    pub(crate) docs: usize,
    /// Batches in the current run (one document per batch).
    pub(crate) batches: usize,
    /// Batches finished in the current run.
    pub(crate) cur_batch: usize,
    /// A cancellation is waiting for the queued documents to be failed.
    pub(crate) cancellation_requested: bool,
    /// Last human-readable message.
    pub(crate) latest_message: String,
    /// Recent messages, oldest first.
    pub(crate) history: Vec<String>,
}

/// Shared counters of the background pipeline.
#[derive(Default)]
struct PipelineState {
    busy: bool,
    cancel_pending: bool,
    job_name: String,
    docs: usize,
    batches: usize,
    cur_batch: usize,
    latest_message: String,
    history: Vec<String>,
}

impl PipelineState {
    fn message(&mut self, message: impl Into<String>) {
        let message = message.into();
        self.latest_message.clone_from(&message);
        self.history.push(message);
        if self.history.len() > 20 {
            self.history.remove(0);
        }
    }
}

/// Queue and counters of the single background indexing worker.
pub(crate) struct PipelineQueue {
    sender: UnboundedSender<IndexJob>,
    receiver: Mutex<Option<UnboundedReceiver<IndexJob>>>,
    started: AtomicBool,
    cancels: AtomicU64,
    stopping: AtomicBool,
    wake: Notify,
    worker: Mutex<Option<JoinHandle<()>>>,
    state: Mutex<PipelineState>,
    sequence: AtomicU64,
    limits: QueueLimits,
    queued: Mutex<(usize, usize)>,
}

/// What may wait in the queue: documents and the bytes of their input.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QueueLimits {
    pub(crate) jobs: usize,
    pub(crate) bytes: usize,
}

impl QueueLimits {
    /// `RUSTRAG_QUEUE_JOBS` (256) and `RUSTRAG_QUEUE_MB` (512).
    pub(crate) fn from_env() -> Self {
        let number = |name: &str, default: usize| {
            std::env::var(name)
                .ok()
                .and_then(|value| value.trim().parse::<usize>().ok())
                .filter(|value| *value > 0)
                .unwrap_or(default)
        };
        Self {
            jobs: number("RUSTRAG_QUEUE_JOBS", 256),
            bytes: number("RUSTRAG_QUEUE_MB", 512) * 1024 * 1024,
        }
    }
}

impl PipelineQueue {
    /// Create an idle queue. The worker starts on the first submission.
    pub(crate) fn new() -> Self {
        Self::with_limits(QueueLimits::from_env())
    }

    /// Create an idle queue with explicit limits.
    pub(crate) fn with_limits(limits: QueueLimits) -> Self {
        let (sender, receiver) = mpsc::unbounded_channel();
        Self {
            limits,
            queued: Mutex::new((0, 0)),
            sender,
            receiver: Mutex::new(Some(receiver)),
            started: AtomicBool::new(false),
            cancels: AtomicU64::new(0),
            stopping: AtomicBool::new(false),
            wake: Notify::new(),
            worker: Mutex::new(None),
            state: Mutex::new(PipelineState::default()),
            sequence: AtomicU64::new(0),
        }
    }

    /// Start the worker exactly once, passing it the receiver.
    pub(crate) fn start(&self, spawn: impl FnOnce(UnboundedReceiver<IndexJob>) -> JoinHandle<()>) {
        if self.started.swap(true, Ordering::SeqCst) {
            return;
        }
        let receiver = self
            .receiver
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(receiver) = receiver {
            let handle = spawn(receiver);
            *self
                .worker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(handle);
        }
    }

    /// Ask the worker to finish the current document and fail the queued rest.
    ///
    /// The queued documents are marked `failed` (not left `pending`) because
    /// nothing re-queues a `pending` row after a restart.
    pub(crate) fn request_stop(&self) {
        self.stopping.store(true, Ordering::SeqCst);
        // A stored permit wakes the worker even if it is busy right now.
        self.wake.notify_one();
    }

    /// True once a shutdown has been requested.
    pub(crate) fn is_stopping(&self) -> bool {
        self.stopping.load(Ordering::SeqCst)
    }

    /// Wait for the worker to exit; `false` when `limit` elapsed first.
    pub(crate) async fn wait_stopped(&self, limit: std::time::Duration) -> bool {
        let handle = self
            .worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        match handle {
            Some(handle) => tokio::time::timeout(limit, handle).await.is_ok(),
            None => true,
        }
    }

    /// Count `jobs` documents of `bytes` input against the limits.
    ///
    /// A request that is alone in the queue is always taken, whatever its size:
    /// the body limit already bounds it, and refusing it would make it
    /// impossible to send.
    pub(crate) fn admit(&self, jobs: usize, bytes: usize) -> bool {
        let mut queued = self.lock_queued();
        let empty = queued.0 == 0;
        if !empty && (queued.0 + jobs > self.limits.jobs || queued.1 + bytes > self.limits.bytes) {
            return false;
        }
        queued.0 += jobs;
        queued.1 += bytes;
        true
    }

    /// Take back what [`PipelineQueue::admit`] counted.
    pub(crate) fn release(&self, jobs: usize, bytes: usize) {
        let mut queued = self.lock_queued();
        queued.0 = queued.0.saturating_sub(jobs);
        queued.1 = queued.1.saturating_sub(bytes);
    }

    /// A job left the queue (the worker took it or the queue was drained).
    pub(crate) fn dequeued(&self, job: &IndexJob) {
        if let Some(bytes) = job.queued_bytes {
            self.release(1, bytes);
        }
    }

    /// True when a new request would be refused: checked before a body is read.
    pub(crate) fn is_full(&self) -> bool {
        let queued = self.lock_queued();
        queued.0 >= self.limits.jobs || queued.1 >= self.limits.bytes
    }

    fn lock_queued(&self) -> std::sync::MutexGuard<'_, (usize, usize)> {
        self.queued
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Queue a job; `false` when the worker has stopped.
    pub(crate) fn submit(&self, mut job: IndexJob) -> bool {
        job.epoch = self.cancels.load(Ordering::SeqCst);
        self.sender.send(job).is_ok()
    }

    /// Allocate a track id unique within this process run.
    pub(crate) fn track_id(&self) -> String {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let sequence = self.sequence.fetch_add(1, Ordering::Relaxed);
        format!("track-{nanos:x}-{sequence:x}")
    }

    /// Cancel the documents queued so far; the one being processed finishes.
    ///
    /// Only jobs submitted before this call are cancelled. A flag would stay
    /// set when nothing is left to cancel and fail the next upload.
    pub(crate) fn cancel(&self) {
        self.cancels.fetch_add(1, Ordering::SeqCst);
        let mut state = self.lock_state();
        state.cancel_pending = state.busy;
        state.message("cancellation requested");
    }

    /// True when a cancellation was requested after `job` was queued.
    pub(crate) fn is_cancelled(&self, job: &IndexJob) -> bool {
        self.cancels.load(Ordering::SeqCst) > job.epoch
    }

    /// Record that a job started.
    pub(crate) fn begin(&self, source: &str) {
        let mut state = self.lock_state();
        state.busy = true;
        state.job_name = source.to_string();
        state.message(format!("processing {source}"));
    }

    /// Record that a job reached a terminal state.
    pub(crate) fn advance(&self, message: impl Into<String>) {
        let mut state = self.lock_state();
        state.cur_batch += 1;
        state.message(message);
        if state.cur_batch >= state.docs {
            state.busy = false;
            state.cancel_pending = false;
            state.job_name.clear();
        }
    }

    /// Register `count` accepted documents in the current run.
    pub(crate) fn accepted(&self, count: usize) {
        let mut state = self.lock_state();
        if !state.busy && state.cur_batch >= state.docs {
            state.docs = 0;
            state.batches = 0;
            state.cur_batch = 0;
        }
        state.docs += count;
        state.batches = state.docs;
        state.busy = true;
    }

    /// Notes a message without changing the counters.
    pub(crate) fn note(&self, message: impl Into<String>) {
        self.lock_state().message(message);
    }

    /// Current counters.
    pub(crate) fn snapshot(&self) -> PipelineSnapshot {
        let state = self.lock_state();
        PipelineSnapshot {
            busy: state.busy,
            job_name: state.job_name.clone(),
            docs: state.docs,
            batches: state.batches,
            cur_batch: state.cur_batch,
            cancellation_requested: state.cancel_pending,
            latest_message: state.latest_message.clone(),
            history: state.history.clone(),
        }
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, PipelineState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl Default for PipelineQueue {
    fn default() -> Self {
        Self::new()
    }
}

/// A document accepted for background indexing.
pub(crate) struct PendingDocument {
    /// Text or raw file.
    pub(crate) input: DocumentInput,
    /// Source path or title.
    pub(crate) source: String,
    /// Validity/code metadata.
    pub(crate) metadata: DocumentMeta,
    /// Chunking options.
    pub(crate) options: IndexOptions,
}

/// Persist `pending` rows and queue the jobs.
///
/// The status rows are written before the jobs reach the worker, so a client
/// that polls `/documents/track_status/{track_id}` immediately after the
/// response always sees every document of the request.
pub(crate) async fn enqueue(
    state: &AppState,
    workspace: &str,
    track_id: String,
    documents: Vec<PendingDocument>,
    use_llm: bool,
) -> Result<String, ApiError> {
    if documents.is_empty() {
        return Err(ApiError::bad_request("no documents to index"));
    }
    if state.pipeline.is_stopping() {
        return Err(ApiError::bad_request("the server is shutting down"));
    }
    let mut jobs = Vec::with_capacity(documents.len());
    for document in documents {
        match &document.input {
            DocumentInput::Text(text) if text.trim().is_empty() => {
                return Err(ApiError::bad_request("text must not be empty"));
            }
            DocumentInput::File { bytes, .. } if bytes.is_empty() => {
                return Err(ApiError::bad_request("uploaded file is empty"));
            }
            _ => {}
        }
        let id = document.input.id();
        jobs.push(IndexJob {
            workspace: workspace.to_string(),
            id,
            track_id: track_id.clone(),
            input: document.input,
            source: document.source,
            metadata: document.metadata,
            options: document.options,
            use_llm,
            epoch: 0,
            queued_bytes: None,
        });
    }

    let bytes: usize = jobs.iter().map(|job| job.input.size()).sum();
    if !state.pipeline.admit(jobs.len(), bytes) {
        return Err(ApiError::too_many_requests(
            "the indexing queue is full; retry when it has drained",
        ));
    }
    for job in &mut jobs {
        job.queued_bytes = Some(job.input.size());
    }
    let count = jobs.len();
    let result = queue(state, workspace, jobs).await;
    if result.is_err() {
        state.pipeline.release(count, bytes);
    }
    result?;
    Ok(track_id)
}

/// Write the `pending` rows and hand the jobs to the worker.
async fn queue(state: &AppState, workspace: &str, jobs: Vec<IndexJob>) -> Result<(), ApiError> {
    state.ensure_worker();
    state.recover_workspace(workspace).await?;

    {
        let handle = state.handle(workspace).await?;
        let mut guard = handle.status_write().await;
        for job in &jobs {
            let (content_summary, content_length) = job.input.preview();
            let mut metadata = metadata_json(&job.metadata);
            if let DocumentInput::File { filename, .. } = &job.input {
                metadata["input_file"] = serde_json::Value::String(filename.clone());
                // Keep the byte-hash id after the status is renamed to the text
                // id, so a later scan of the same file recognises it.
                metadata["input_raw_id"] = serde_json::Value::String(job.id.clone());
            }
            guard.upsert_doc_status(DocStatusRecord {
                id: job.id.clone(),
                track_id: job.track_id.clone(),
                status: DocStatus::Pending,
                content_summary,
                content_length,
                chunks_count: 0,
                created_at: String::new(),
                updated_at: String::new(),
                file_path: job.source.clone(),
                metadata,
                error_msg: None,
            });
        }
        guard.persist_statuses()?;
    }

    state.pipeline.accepted(jobs.len());
    for job in jobs {
        if !state.pipeline.submit(job) {
            return Err(ApiError::bad_request(
                "the background pipeline is not running",
            ));
        }
    }
    Ok(())
}

/// Refuses a request while the queue is full, before its body is read.
pub(crate) struct QueueOpen;

impl axum::extract::FromRequestParts<AppState> for QueueOpen {
    type Rejection = ApiError;

    async fn from_request_parts(
        _parts: &mut axum::http::request::Parts,
        state: &AppState,
    ) -> Result<Self, Self::Rejection> {
        if state.pipeline.is_full() {
            Err(ApiError::too_many_requests(
                "the indexing queue is full; retry when it has drained",
            ))
        } else {
            Ok(Self)
        }
    }
}

/// Worker loop; sees every job in submission order.
pub(crate) async fn run(state: AppState, mut receiver: UnboundedReceiver<IndexJob>) {
    loop {
        if state.pipeline.is_stopping() {
            drain_on_stop(&state, &mut receiver).await;
            return;
        }
        let job = tokio::select! {
            () = state.pipeline.wake.notified() => continue,
            job = receiver.recv() => match job {
                Some(job) => job,
                None => return,
            },
        };
        state.pipeline.dequeued(&job);
        if state.pipeline.is_stopping() {
            fail(&state, &job, STOPPED).await;
            state
                .pipeline
                .advance(format!("{}: server stopped", job.source));
            drain_on_stop(&state, &mut receiver).await;
            return;
        }
        if state.pipeline.is_cancelled(&job) {
            let source = job.source.clone();
            fail(&state, &job, "cancelled by user").await;
            state.pipeline.advance(format!("{source}: cancelled"));
            continue;
        }
        process(&state, job).await;
    }
}

const STOPPED: &str =
    "the server stopped before this document was processed; retry with /documents/reprocess_failed";

/// Fail every job still queued when the server shuts down.
async fn drain_on_stop(state: &AppState, receiver: &mut UnboundedReceiver<IndexJob>) {
    receiver.close();
    while let Ok(job) = receiver.try_recv() {
        state.pipeline.dequeued(&job);
        fail(state, &job, STOPPED).await;
        state
            .pipeline
            .advance(format!("{}: server stopped", job.source));
    }
}

/// Run one job and leave its status row and the counters settled.
///
/// The job always ends in `Processed` or `Failed` and `advance` runs once, so a
/// failing stage cannot leave the pipeline busy. A stage that panics is caught
/// at the task boundary and fails the job the same way.
async fn process(state: &AppState, job: IndexJob) {
    state.pipeline.begin(&job.source);
    let stub = job.without_input();
    let task = tokio::spawn({
        let state = state.clone();
        async move {
            let mut job = job;
            let result = stages(&state, &mut job).await;
            settle(&state, &job, result).await;
        }
    });
    if let Err(error) = task.await {
        let message = format!("indexing stopped unexpectedly: {error}");
        settle(state, &stub, Err(message)).await;
    }
}

/// Record how a job ended: the failure reason, or the chunk count.
async fn settle(state: &AppState, job: &IndexJob, result: Result<usize, String>) {
    match result {
        Ok(chunks) => state
            .pipeline
            .advance(format!("{}: {chunks} chunks", job.source)),
        Err(message) => {
            fail(state, job, &message).await;
            state.pipeline.advance(format!("{}: failed", job.source));
        }
    }
}
async fn stages(state: &AppState, job: &mut IndexJob) -> Result<usize, String> {
    if job.input.is_file() {
        transition(state, job, DocStatus::Parsing, None)
            .await
            .map_err(|error| error.to_string())?;
        parse_file(state, job).await?;
    }
    let job = &*job;
    transition(state, job, DocStatus::Processing, None)
        .await
        .map_err(|error| error.to_string())?;

    let text = job.input.as_text();
    let config = PipelineConfig::default()
        .with_llm_concurrency(state.llm_concurrency)
        .with_gleaning(state.gleaning);
    let result = if let Some(embedder) = state.embedder.clone() {
        index_with_provider(state, job, text, &config, &embedder).await
    } else if job.use_llm {
        index_with_llm(state, job, text, config).await
    } else {
        index_with_rules(state, job, text, config).await
    };
    let chunks = result.map_err(|error| error.to_string())?;
    if let Err(error) = transition(state, job, DocStatus::Processed, None).await {
        state.pipeline.note(format!(
            "{}: indexed, but the status was not saved: {error}",
            job.source
        ));
    }
    Ok(chunks)
}

async fn index_with_llm(
    state: &AppState,
    job: &IndexJob,
    text: &str,
    config: PipelineConfig,
) -> Result<usize, ApiError> {
    let Some(client) = state.llm.clone() else {
        return Err(ApiError::bad_request("LLM is not configured"));
    };
    transition(state, job, DocStatus::Analyzing, None).await?;
    let prepared = crate::pipeline::llm::prepare(
        text,
        &job.source,
        job.metadata.clone(),
        &state.analyzer,
        &job.options,
        config.clone(),
        &client,
    )
    .await?;
    let handle = state.handle(&job.workspace).await?;
    let mut workspace = handle.write().await;
    let report = crate::pipeline::llm::commit(&mut workspace, prepared, &state.analyzer, config)?;
    workspace.save()?;
    Ok(report.pipeline.chunks)
}

async fn index_with_rules(
    state: &AppState,
    job: &IndexJob,
    text: &str,
    config: PipelineConfig,
) -> Result<usize, ApiError> {
    let handle = state.handle(&job.workspace).await?;
    {
        let workspace = handle.read().await;
        crate::pipeline::ensure_local_vectors(&workspace)?;
    }
    // Chunking and rule extraction take the longest and need no workspace.
    let prepared = crate::blocking::off_worker(|| {
        crate::pipeline::prepare_rules(
            text,
            &job.source,
            job.metadata.clone(),
            &state.analyzer,
            &job.options,
            config.clone(),
        )
    })?;
    let mut workspace = handle.write().await;
    let report = crate::pipeline::llm::commit(&mut workspace, prepared, &state.analyzer, config)?;
    workspace.save()?;
    Ok(report.pipeline.chunks)
}
/// Run the configured parser and replace the raw input with its text.
///
/// The status row moves from the provisional byte-hash id to the text id. A
/// document whose text already exists is reported as a duplicate and failed,
/// matching the source's content-duplicate contract.
async fn parse_file(state: &AppState, job: &mut IndexJob) -> Result<(), String> {
    let DocumentInput::File { filename, bytes } = &job.input else {
        return Ok(());
    };
    let parsed = parse_upload(filename, bytes, &state.parser)
        .await
        .map_err(|error| error.to_string())?;
    let mut text = parsed.text;
    let parsed_assets = parsed.assets;
    let skipped = parsed.skipped;
    let mut asset_records = Vec::new();
    let mut vlm_errors = 0;
    let mut vlm_binding = None;

    if !parsed_assets.is_empty() {
        if let Some(client) = state.vlm.clone() {
            vlm_binding = Some(client.config().binding());
            // A vision call is network work: show it as analysis, not parsing,
            // and keep the status row under its provisional id until the final
            // text id is known.
            if let Err(error) = transition(state, job, DocStatus::Analyzing, None).await {
                state.pipeline.note(format!("{}: {error}", job.source));
            }
        }
        let existing = existing_descriptions(state, &job.workspace, &parsed_assets).await;
        let (records, errors) = describe_assets(state.vlm.clone(), &parsed_assets, &existing).await;
        vlm_errors = errors;
        text = append_descriptions(&text, &records);
        asset_records = records;
    }

    let new_id = crate::ids::document_id(&text);
    let handle = state
        .handle(&job.workspace)
        .await
        .map_err(|error| error.to_string())?;
    let mut workspace = handle.status_write().await;
    if new_id != job.id {
        let duplicate = workspace.doc_status(&new_id).is_some()
            || workspace
                .documents()
                .iter()
                .any(|document| document.id == new_id);
        if duplicate {
            let message = format!("Content already exists. Original doc_id: {new_id}");
            workspace.set_doc_status(&job.id, DocStatus::Failed, Some(message.clone()));
            workspace.annotate_doc_status(
                &job.id,
                serde_json::json!({
                    "is_duplicate": true,
                    "original_doc_id": new_id,
                    "parser": parsed.engine,
                }),
            );
            workspace
                .persist_statuses()
                .map_err(|error| error.to_string())?;
            return Err(message);
        }
        if !workspace.rename_doc_status(&job.id, &new_id) {
            let message = "the queued status row disappeared before parsing finished".to_string();
            workspace.set_doc_status(&job.id, DocStatus::Failed, Some(message.clone()));
            workspace
                .persist_statuses()
                .map_err(|error| error.to_string())?;
            return Err(message);
        }
    }
    if !asset_records.is_empty() {
        workspace.add_assets(asset_records, &new_id);
    }
    workspace.describe_doc_status(&new_id, summary(&text), text.chars().count());
    let mut metadata = serde_json::json!({
        "parser": parsed.engine,
        "input_file": filename,
        "assets": parsed_assets.len(),
        "vlm": vlm_binding,
        "vlm_errors": vlm_errors,
    });
    if !skipped.is_empty() {
        metadata["assets_skipped"] = serde_json::json!(skipped.len());
        metadata["asset_skips"] = skipped_summary(&skipped);
    }
    workspace.annotate_doc_status(&new_id, metadata);
    workspace
        .persist_statuses()
        .map_err(|error| error.to_string())?;
    drop(workspace);
    job.id = new_id;
    job.input = DocumentInput::Text(text);
    Ok(())
}

/// Descriptions already stored for the parsed images, keyed by content id.
async fn existing_descriptions(
    state: &AppState,
    workspace: &str,
    assets: &[ParsedAsset],
) -> HashMap<String, (String, Option<String>)> {
    let Ok(handle) = state.handle(workspace).await else {
        return HashMap::new();
    };
    let guard = handle.read().await;
    assets
        .iter()
        .filter_map(|asset| {
            let id = md5_hex(&asset.bytes);
            guard.asset(&id).map(|record| {
                (
                    id,
                    (
                        record.description.clone(),
                        record.description_binding.clone(),
                    ),
                )
            })
        })
        .collect()
}

/// Describe images with the optional vision provider.
///
/// Reuses a stored description when its binding matches, runs at most
/// [`VLM_CONCURRENCY`] requests at once and returns the records in input order.
/// A failed request leaves that record without a description and is counted;
/// it never fails the document.
async fn describe_assets(
    client: Option<std::sync::Arc<crate::vlm::VisionClient>>,
    assets: &[ParsedAsset],
    existing: &HashMap<String, (String, Option<String>)>,
) -> (Vec<AssetRecord>, usize) {
    let mut records: Vec<AssetRecord> = assets
        .iter()
        .map(|asset| {
            AssetRecord::from_bytes(&asset.bytes, &asset.mime, &asset.file_name, &asset.alt)
        })
        .collect();
    let Some(client) = client else {
        return (records, 0);
    };
    let binding = client.config().binding();
    let mut pending = Vec::new();
    for (index, record) in records.iter_mut().enumerate() {
        if let Some((description, Some(existing_binding))) = existing.get(&record.id) {
            if !description.is_empty() && existing_binding == &binding {
                record.description = description.clone();
                record.description_binding = Some(binding.clone());
                continue;
            }
        }
        pending.push(index);
    }

    let mut errors = 0;
    let mut tasks = tokio::task::JoinSet::new();
    let mut next = 0;
    while next < pending.len() || !tasks.is_empty() {
        while tasks.len() < VLM_CONCURRENCY && next < pending.len() {
            let index = pending[next];
            next += 1;
            let client = client.clone();
            let mime = assets[index].mime.clone();
            let bytes = assets[index].bytes.clone();
            let alt = assets[index].alt.clone();
            tasks.spawn(async move {
                let result = client.describe(&mime, &bytes, &alt).await;
                (index, result)
            });
        }
        let Some(joined) = tasks.join_next().await else {
            break;
        };
        match joined {
            Ok((index, Ok(description))) => {
                records[index].description = description;
                records[index].description_binding = Some(binding.clone());
            }
            Ok((index, Err(error))) => {
                errors += 1;
                eprintln!(
                    "rustrag: VLM failed for asset {}: {error}",
                    records[index].id
                );
            }
            Err(error) => {
                errors += 1;
                eprintln!("rustrag: VLM task failed: {error}");
            }
        }
    }
    (records, errors)
}

/// Append each description to its asset marker.
///
/// One pass over the markers: a description that happens to contain another
/// `rustrag-asset:` marker is appended verbatim and cannot trigger a second
/// replacement.
fn append_descriptions(text: &str, records: &[AssetRecord]) -> String {
    static MARKER: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"\]\(rustrag-asset:([0-9a-f]{32})\)").unwrap());
    let descriptions: HashMap<&str, &str> = records
        .iter()
        .filter(|record| !record.description.trim().is_empty())
        .map(|record| (record.id.as_str(), record.description.trim()))
        .collect();
    if descriptions.is_empty() {
        return text.to_string();
    }
    MARKER
        .replace_all(text, |captures: &regex::Captures<'_>| {
            let id = &captures[1];
            match descriptions.get(id) {
                Some(description) => {
                    // The description lands inside Markdown, possibly a table
                    // cell: one line, and `|` cannot split a cell.
                    let inline = description
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ")
                        .replace('|', "\\|");
                    format!("](rustrag-asset:{id}) {inline}")
                }
                None => captures[0].to_string(),
            }
        })
        .into_owned()
}

/// De-duplicated reasons for images the parser refused.
///
/// A document with fifty identical SVG icons must not produce fifty metadata
/// entries: the summary counts `(mime, reason)` pairs and keeps the first eight.
fn skipped_summary(skipped: &[crate::parse::SkippedAsset]) -> serde_json::Value {
    let mut counts: Vec<(String, String, usize)> = Vec::new();
    for skip in skipped {
        let position = counts
            .iter()
            .position(|(mime, reason, _)| *mime == skip.mime && *reason == skip.reason);
        match position {
            Some(index) => counts[index].2 += 1,
            None if counts.len() < 8 => {
                counts.push((skip.mime.clone(), skip.reason.clone(), 1));
            }
            None => {}
        }
    }
    serde_json::Value::Array(
        counts
            .into_iter()
            .map(|(mime, reason, count)| {
                serde_json::json!({"mime": mime, "reason": reason, "count": count})
            })
            .collect(),
    )
}

/// At most this many vision requests run at once for one document.
const VLM_CONCURRENCY: usize = 2;

/// Index a document with a provider embedder.
///
/// Provider calls happen before the write lock. The workspace's recorded
/// binding and dimension must match the provider, otherwise the vectors would
/// silently live in a different space and retrieval would be meaningless.
async fn index_with_provider(
    state: &AppState,
    job: &IndexJob,
    text: &str,
    config: &PipelineConfig,
    embedder: &crate::embed::EmbeddingClient,
) -> Result<usize, ApiError> {
    let prepared = if job.use_llm {
        let Some(client) = state.llm.clone() else {
            return Err(ApiError::bad_request("LLM is not configured"));
        };
        transition(state, job, DocStatus::Analyzing, None).await?;
        crate::pipeline::llm::prepare(
            text,
            &job.source,
            job.metadata.clone(),
            &state.analyzer,
            &job.options,
            config.clone(),
            &client,
        )
        .await
        .map_err(ApiError::from)?
    } else {
        crate::pipeline::prepare_rules(
            text,
            &job.source,
            job.metadata.clone(),
            &state.analyzer,
            &job.options,
            config.clone(),
        )
        .map_err(ApiError::from)?
    };

    let binding = format!(
        "{}:{}",
        embedder.config().kind.as_str(),
        embedder.config().model
    );
    let handle = state.handle(&job.workspace).await?;
    let (existing_dimension, existing_binding) = {
        let workspace = handle.read().await;
        (
            workspace.embedding_dimensions(),
            workspace
                .pipeline_config()
                .and_then(|config| config.embedding_binding),
        )
    };
    if let Some(existing) = existing_binding {
        if existing != binding {
            return Err(ApiError::bad_request(format!(
                "workspace vectors were produced by {existing}, not {binding}; \
                 re-index it or point the provider at the same model"
            )));
        }
    } else if existing_dimension.is_some() {
        return Err(ApiError::bad_request(
            "workspace has local or migrated vectors; provider indexing needs an \
             empty workspace so the vector spaces are not mixed",
        ));
    }
    let vectors = crate::pipeline::embed_prepared(&prepared, embedder)
        .await
        .map_err(ApiError::from)?;
    let dimension = vectors
        .first()
        .map(|record| record.vector.len())
        .filter(|dimension| *dimension > 0)
        .unwrap_or(config.embed_dimensions);
    if let Some(existing) = existing_dimension {
        if existing != dimension {
            return Err(ApiError::bad_request(format!(
                "workspace vectors have dimension {existing}, provider returned {dimension}; \
                 use a new workspace or the same model"
            )));
        }
    }
    let mut config = config.clone();
    config.embed_dimensions = dimension;
    config.embedding_binding = Some(binding);
    let mut workspace = handle.write().await;
    let report = crate::pipeline::llm::commit_with_vectors(
        &mut workspace,
        prepared,
        &state.analyzer,
        config,
        Some(vectors),
    )
    .map_err(ApiError::from)?;
    workspace.save()?;
    Ok(report.pipeline.chunks)
}

async fn transition(
    state: &AppState,
    job: &IndexJob,
    status: DocStatus,
    error_msg: Option<String>,
) -> Result<(), ApiError> {
    let handle = state.handle(&job.workspace).await?;
    let mut workspace = handle.status_write().await;
    if !workspace.set_doc_status(&job.id, status, error_msg.clone()) {
        let (content_summary, content_length) = job.input.preview();
        workspace.upsert_doc_status(DocStatusRecord {
            id: job.id.clone(),
            track_id: job.track_id.clone(),
            status,
            content_summary,
            content_length,
            chunks_count: 0,
            created_at: String::new(),
            updated_at: String::new(),
            file_path: job.source.clone(),
            metadata: metadata_json(&job.metadata),
            error_msg,
        });
    }
    workspace.persist_statuses()?;
    Ok(())
}

async fn fail(state: &AppState, job: &IndexJob, message: &str) {
    if let Err(error) = transition(state, job, DocStatus::Failed, Some(message.to_string())).await {
        state.pipeline.note(format!(
            "{}: failed ({message}); status write failed: {error}",
            job.source
        ));
    } else {
        state
            .pipeline
            .note(format!("{}: failed ({message})", job.source));
    }
}

fn summary(text: &str) -> String {
    text.chars().take(160).collect()
}

fn metadata_json(meta: &DocumentMeta) -> serde_json::Value {
    serde_json::json!({
        "work": meta.work,
        "code": meta.code,
        "valid_from": meta.valid_from.map(|date| date.to_string()),
        "valid_to": meta.valid_to.map(|date| date.to_string()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stop_state(name: &str) -> (AppState, std::path::PathBuf) {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "rustrag-jobs-{}-{name}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let registry = crate::store::WorkspaceRegistry::new(&root).unwrap();
        registry.create("demo").unwrap();
        let analyzer = crate::bm25::Analyzer::new(crate::Lemmatizer::new(None));
        (AppState::new(registry, analyzer), root)
    }

    fn queued(text: &str) -> IndexJob {
        let input = DocumentInput::Text(text.to_string());
        IndexJob {
            workspace: "demo".into(),
            id: input.id(),
            track_id: "track-stop".into(),
            input,
            source: format!("{text}.txt"),
            metadata: DocumentMeta::default(),
            options: IndexOptions::default(),
            use_llm: false,
            epoch: 0,
            queued_bytes: None,
        }
    }

    async fn wait_terminal(state: &AppState, id: &str) -> DocStatusRecord {
        for _ in 0..500 {
            let handle = state.handle("demo").await.ok().expect("workspace handle");
            let record = handle.read().await.doc_status(id).cloned();
            if let Some(record) = record {
                if matches!(record.status, DocStatus::Processed | DocStatus::Failed) {
                    return record;
                }
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("document {id} did not finish");
    }

    #[tokio::test]
    async fn a_cancel_cancels_only_the_jobs_queued_before_it() {
        let (state, root) = stop_state("epoch");
        let before = queued("before the cancel");
        let after = queued("after the cancel");
        let (before_id, after_id) = (before.id.clone(), after.id.clone());
        assert!(state.pipeline.submit(before));
        state.pipeline.cancel();
        assert!(state.pipeline.submit(after));
        state.ensure_worker();

        let cancelled = wait_terminal(&state, &before_id).await;
        assert_eq!(cancelled.status, DocStatus::Failed);
        assert_eq!(cancelled.error_msg.as_deref(), Some("cancelled by user"));
        let processed = wait_terminal(&state, &after_id).await;
        assert_eq!(processed.status, DocStatus::Processed, "{processed:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_cancel_with_nothing_queued_does_not_fail_the_next_upload() {
        let (state, root) = stop_state("late-cancel");
        state.ensure_worker();
        state.pipeline.cancel();
        let job = queued("uploaded after the cancel");
        let id = job.id.clone();
        assert!(state.pipeline.submit(job));
        let record = wait_terminal(&state, &id).await;
        assert_eq!(record.status, DocStatus::Processed, "{record:?}");
        assert!(!state.pipeline_snapshot().cancellation_requested);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_job_that_cannot_run_fails_and_frees_the_pipeline() {
        let (state, root) = stop_state("no-llm");
        let name = "demo";
        let track = state.pipeline.track_id();
        enqueue(
            &state,
            name,
            track,
            vec![PendingDocument {
                input: DocumentInput::Text("Нет клиента языковой модели.".into()),
                source: "llm.txt".into(),
                metadata: DocumentMeta::default(),
                options: IndexOptions::default(),
            }],
            true,
        )
        .await
        .ok()
        .expect("queued");
        let id = DocumentInput::Text("Нет клиента языковой модели.".into()).id();
        let record = wait_terminal(&state, &id).await;
        assert_eq!(record.status, DocStatus::Failed);
        assert!(record
            .error_msg
            .as_deref()
            .unwrap()
            .contains("LLM is not configured"));
        for _ in 0..200 {
            if !state.pipeline_snapshot().busy {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(!state.pipeline_snapshot().busy, "busy must not stay set");
        let _ = std::fs::remove_dir_all(&root);
    }
    #[tokio::test]
    async fn queued_documents_fail_when_the_server_stops() {
        let (state, root) = stop_state("stop");
        let jobs = [queued("первый"), queued("второй")];
        let ids: Vec<String> = jobs.iter().map(|job| job.id.clone()).collect();
        for job in jobs {
            assert!(state.pipeline.submit(job));
        }
        state.pipeline.request_stop();
        state.ensure_worker();
        assert!(
            state
                .pipeline
                .wait_stopped(std::time::Duration::from_secs(10))
                .await,
            "the worker must exit after a stop request"
        );
        let handle = state.handle("demo").await.ok().expect("workspace handle");
        let workspace = handle.read().await;
        for id in &ids {
            let record = workspace.doc_status(id).expect("status row");
            assert_eq!(record.status, DocStatus::Failed);
            assert!(record.error_msg.as_deref().unwrap().contains("stopped"));
        }
        assert!(workspace.documents().is_empty(), "nothing was indexed");
        drop(workspace);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn an_idle_worker_exits_on_a_stop_request() {
        let (state, root) = stop_state("idle");
        state.ensure_worker();
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        state.pipeline.request_stop();
        assert!(
            state
                .pipeline
                .wait_stopped(std::time::Duration::from_secs(5))
                .await
        );
        let rejected = enqueue(
            &state,
            "demo",
            "track-late".into(),
            vec![PendingDocument {
                input: DocumentInput::Text("поздний".into()),
                source: "late.txt".into(),
                metadata: DocumentMeta::default(),
                options: IndexOptions::default(),
            }],
            false,
        )
        .await;
        assert!(rejected.is_err(), "no new work after a stop request");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn descriptions_are_inlined_and_table_safe() {
        let id = "a".repeat(32);
        let records = vec![AssetRecord {
            id: id.clone(),
            description: "Печать | герб\nвторая строка".into(),
            ..AssetRecord::default()
        }];
        let text = format!("![alt](rustrag-asset:{id})");
        let out = append_descriptions(&text, &records);
        assert!(out.contains("Печать \\| герб вторая строка"), "{out}");
        assert!(!out.contains('\n'), "{out}");
    }

    #[test]
    fn the_queue_counts_documents_and_bytes() {
        let queue = PipelineQueue::with_limits(QueueLimits {
            jobs: 2,
            bytes: 100,
        });
        // A request alone in the queue is taken whatever its size.
        assert!(queue.admit(5, 1000));
        assert!(queue.is_full());
        assert!(!queue.admit(1, 1));
        let mut job = queued("a");
        job.queued_bytes = Some(1000);
        queue.release(4, 0);
        queue.dequeued(&job);
        assert!(!queue.is_full());
        assert!(queue.admit(1, 60));
        assert!(!queue.admit(1, 60), "bytes are over the limit");
        assert!(queue.admit(1, 40));
        assert!(!queue.admit(1, 0), "documents are over the limit");
        queue.release(2, 100);
        assert!(queue.admit(2, 100));
    }

    #[tokio::test]
    async fn a_full_queue_refuses_with_429_and_leaves_no_rows() {
        use axum::extract::FromRequestParts;
        use axum::response::IntoResponse;

        let (state, root) = stop_state("full-queue");
        let state = state.with_queue_limit(1, usize::MAX);
        // One document is waiting.
        assert!(state.pipeline.admit(1, 10));
        let documents = vec![PendingDocument {
            input: DocumentInput::Text("второй документ".into()),
            source: "second.txt".into(),
            metadata: DocumentMeta::default(),
            options: IndexOptions::default(),
        }];
        let error = enqueue(&state, "demo", "track-full".into(), documents, false)
            .await
            .expect_err("the queue is full");
        let response = error.into_response();
        assert_eq!(response.status(), axum::http::StatusCode::TOO_MANY_REQUESTS);
        assert!(response
            .headers()
            .contains_key(axum::http::header::RETRY_AFTER));
        let handle = state.handle("demo").await.ok().unwrap();
        assert!(handle.read().await.doc_statuses().is_empty());

        let (mut parts, ()) = axum::http::Request::new(()).into_parts();
        let gate = QueueOpen::from_request_parts(&mut parts, &state).await;
        assert!(gate.is_err());

        // Once the waiting document is taken, the same request is accepted and
        // its bytes are counted until the worker takes it.
        state.pipeline.release(1, 10);
        let documents = vec![PendingDocument {
            input: DocumentInput::Text("второй документ".into()),
            source: "second.txt".into(),
            metadata: DocumentMeta::default(),
            options: IndexOptions::default(),
        }];
        assert!(enqueue(&state, "demo", "track-ok".into(), documents, false)
            .await
            .is_ok());
        state.pipeline.request_stop();
        let _ = std::fs::remove_dir_all(root);
    }
}
