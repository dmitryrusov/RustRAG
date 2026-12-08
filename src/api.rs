//! REST API over a registry of file-backed workspaces.
//!
//! Every data endpoint is namespaced by workspace:
//! `/workspaces/{name}/index`, `/query`, `/records`, `/chunks/{id}`.
//! `GET /` serves the bundled React WebUI (compatible endpoints in
//! [`compat`]); `GET /simple` keeps the minimal dependency-free HTML page.
//!
//! The server holds one lock per open workspace, so unrelated workspaces can be
//! queried concurrently. Names are validated by
//! [`WorkspaceRegistry`](crate::store::WorkspaceRegistry) before any path is
//! built.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{header, HeaderValue};
use axum::response::{Html, IntoResponse};
use axum::routing::{get, patch, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;
use tower_http::cors::CorsLayer;
use tower_http::limit::RequestBodyLimitLayer;

use crate::bm25::Analyzer;
use crate::context::{build_context, ContextOptions};
use crate::edition::{Date, DocumentMeta};
use crate::error::Error;
use crate::json::tokenizer_for;
use crate::llm::ChatClient;
use crate::retrieval::select::ChunkPick;
use crate::retrieval::{RetrievalMode, RetrievalOptions, RetrievalQuery};
use crate::store::records::{
    DocumentRecord, StoredChunk, StoredEntity, StoredRelation, VectorKind, VectorRecord, Window,
};
use crate::store::{
    validate_name, IndexOptions, Snapshot, Workspace, WorkspaceInfo, WorkspaceRegistry,
    WorkspaceSummary,
};

const UI: &str = include_str!("api/ui.html");

mod admin;
mod auth;
mod cache;
mod compat;
mod error;
mod fileio;
mod indexing;
mod jobs;
mod ldap;
mod limiter;
mod probe;
mod readonly;
mod serversettings;
mod settings;
mod users;
mod webui;

use cache::{AnnCache, Freshness, SnapshotCache, VisibleCache, WorkspaceHandle, FRESHNESS_TTL};
pub(crate) use error::ApiError;
pub(crate) use jobs::PipelineSnapshot;
pub use ldap::{LdapConfig, LdapFailure, LdapUser};
pub use serversettings::prepare_args as prepare_server_args;

/// Read the optional server token from `RUSTRAG_API_TOKEN` or
/// `RUSTRAG_API_TOKEN_FILE` (first non-empty line).
///
/// The value is meant for [`AppState::with_api_token`]; it is never logged.
/// An empty variable disables authentication.
///
/// # Errors
///
/// An unreadable token file or a file without a non-empty line.
pub fn token_from_env() -> crate::Result<Option<String>> {
    auth::token_from_env()
}

/// Read the optional LDAP sign-in settings from `RUSTRAG_LDAP_*`.
///
/// # Errors
///
/// A value the server cannot use; see [`LdapConfig::from_env`].
pub fn ldap_from_env() -> crate::Result<Option<LdapConfig>> {
    LdapConfig::from_env()
}

/// Shared server state.
#[derive(Clone)]
pub struct AppState {
    /// Named workspace registry.
    pub registry: Arc<WorkspaceRegistry>,
    /// Analyzer used for indexing and BM25 queries.
    pub analyzer: Arc<Analyzer>,
    /// Workspace exposed through the compatible WebUI endpoints.
    pub(crate) default_workspace: Option<String>,
    /// Optional LLM provider for extraction and generated answers.
    pub(crate) llm: Option<Arc<ChatClient>>,
    /// Optional second provider used as the citation judge, with `llm` as its
    /// fallback. `None` judges with `llm`.
    pub(crate) judge: Option<Arc<ChatClient>>,
    /// Simultaneous provider requests used by the bundled WebUI and scoped API.
    pub(crate) llm_concurrency: usize,
    /// Run the second (gleaning) extraction pass.
    pub(crate) gleaning: bool,
    /// Date-filtered read-only views reused across queries.
    pub(crate) visible: Arc<VisibleCache>,
    /// Approximate (ANN) views of a PostgreSQL registry, by date; `None` is
    /// the `all_dates` view. A file registry serves ANN queries from its
    /// workspace handle instead.
    ///
    /// They hold records only: vectors stay in Qdrant and graph rows are
    /// fetched by key per query.
    pub(crate) ann_visible: Arc<AnnCache>,
    /// Retrieval snapshots reused across queries on one date.
    pub(crate) snapshots: Arc<SnapshotCache>,
    /// Save stamps of the workspaces, to notice a write by another process.
    pub(crate) freshness: Arc<Freshness>,
    /// Server settings edited from the admin page.
    pub(crate) settings: settings::SharedSettings,
    /// Users for the admin page.
    pub(crate) users: users::SharedUsers,
    /// Failed-login limit by username and client address.
    pub(crate) login_limiter: Arc<limiter::AttemptLimiter>,
    /// Background indexing queue and its counters.
    pub(crate) pipeline: Arc<jobs::PipelineQueue>,
    /// Optional DOCX/PDF parser configuration.
    pub(crate) parser: Arc<crate::parse::ParserConfig>,
    /// Optional chunk reranker.
    pub(crate) reranker: Option<Arc<crate::rerank::Reranker>>,
    /// Optional embedding provider; `None` keeps the local hash embedder.
    pub(crate) embedder: Option<Arc<crate::embed::EmbeddingClient>>,
    /// Optional vision model for image descriptions.
    pub(crate) vlm: Option<Arc<crate::vlm::VisionClient>>,
    /// Optional bearer token guarding the data endpoints.
    pub(crate) auth: Option<Arc<auth::AuthConfig>>,
    /// Optional LDAP / Active Directory sign-in.
    pub(crate) ldap: Option<Arc<ldap::LdapConfig>>,
    /// Browser origins allowed besides the server's own.
    pub(crate) origins: Arc<[String]>,
    /// Workspaces whose interrupted statuses were already repaired.
    recovered: Arc<tokio::sync::Mutex<HashSet<String>>>,
    handles: Arc<RwLock<HashMap<String, Arc<WorkspaceHandle>>>>,
    /// Handles being opened; concurrent first requests share one open.
    opening: Arc<std::sync::Mutex<HashMap<String, OpeningHandle>>>,
}

type OpeningHandle = Arc<tokio::sync::OnceCell<Arc<WorkspaceHandle>>>;

/// The workspace an approximate query reads; see [`AppState::ann_workspace`].
pub(crate) enum AnnWorkspace {
    Handle(Arc<WorkspaceHandle>),
    View(Arc<Workspace>),
}

impl AnnWorkspace {
    /// Run `read` on the workspace on the blocking pool.
    ///
    /// An approximate query makes blocking Qdrant and PostgreSQL round trips
    /// (candidate search, graph rows by key, vectors by id), so it must not
    /// occupy an async worker. A handle stays read-locked only for `read`.
    pub(crate) async fn read<T, F>(self, read: F) -> Result<T, ApiError>
    where
        F: FnOnce(&Workspace) -> T + Send + 'static,
        T: Send + 'static,
    {
        let task = match self {
            Self::Handle(handle) => {
                let guard = handle.read_owned().await;
                tokio::task::spawn_blocking(move || read(&guard))
            }
            Self::View(view) => tokio::task::spawn_blocking(move || read(&view)),
        };
        task.await
            .map_err(|error| ApiError::internal(format!("query failed: {error}")))
    }
}

impl AppState {
    /// Build state from a registry and an analyzer.
    pub fn new(registry: WorkspaceRegistry, analyzer: Analyzer) -> Self {
        Self {
            registry: Arc::new(registry),
            analyzer: Arc::new(analyzer),
            default_workspace: None,
            llm: None,
            judge: None,
            llm_concurrency: crate::pipeline::DEFAULT_LLM_CONCURRENCY,
            gleaning: false,
            visible: Arc::new(VisibleCache::new()),
            ann_visible: Arc::new(AnnCache::new()),
            snapshots: Arc::new(SnapshotCache::new()),
            freshness: Arc::new(Freshness::new(FRESHNESS_TTL)),
            settings: Arc::new(std::sync::RwLock::new(settings::SettingsStore::load(
                std::path::PathBuf::from("settings.json"),
            ))),
            users: Arc::new(std::sync::RwLock::new(users::UserStore::load(
                std::path::PathBuf::from("users.json"),
            ))),
            login_limiter: Arc::new(limiter::AttemptLimiter::new(
                env_number("RUSTRAG_LOGIN_ATTEMPTS", 10, 1, 1000) as u32,
                std::time::Duration::from_secs(env_number("RUSTRAG_LOGIN_REFILL_SECS", 6, 1, 3600)),
            )),
            pipeline: Arc::new(jobs::PipelineQueue::new()),
            parser: Arc::new(crate::parse::ParserConfig::default()),
            reranker: None,
            embedder: None,
            vlm: None,
            auth: None,
            ldap: None,
            origins: auth::origins_from_env().into(),
            recovered: Arc::new(tokio::sync::Mutex::new(HashSet::new())),
            handles: Arc::new(RwLock::new(HashMap::new())),
            opening: Arc::new(std::sync::Mutex::new(HashMap::new())),
        }
    }

    /// Require a bearer token on the data endpoints.
    ///
    /// The token comes from `RUSTRAG_API_TOKEN` or `RUSTRAG_API_TOKEN_FILE` when the
    /// server starts. A short token is refused; `None` keeps the server open.
    /// `POST /login` exchanges it for a short-lived JWT, and the same token is
    /// accepted directly as `Authorization: Bearer` / `X-API-Key`.
    ///
    /// # Errors
    ///
    /// A token shorter than 16 characters.
    pub fn with_api_token(self, token: Option<String>) -> crate::Result<Self> {
        match token
            .as_deref()
            .map(str::trim)
            .filter(|token| !token.is_empty())
        {
            Some(token) => {
                let config = auth::AuthConfig::new(token)?;
                Ok(self.with_auth_config(config))
            }
            None => Ok(self),
        }
    }

    /// Let people sign in with their LDAP or Active Directory account.
    ///
    /// The directory is only asked while authentication is on (a token is set):
    /// without it every request is open and there is nothing to sign in to.
    /// See [`LdapConfig::from_env`] for the settings.
    pub fn with_ldap(mut self, config: Option<LdapConfig>) -> Self {
        if config.is_some() && self.auth.is_none() {
            eprintln!(
                "rustrag: LDAP is configured but authentication is off; \
                 set RUSTRAG_API_TOKEN or RUSTRAG_API_TOKEN_FILE to use it"
            );
        }
        self.ldap = config.map(Arc::new);
        self
    }

    fn with_auth_config(mut self, config: auth::AuthConfig) -> Self {
        self.auth = Some(Arc::new(config));
        self
    }

    /// Allow browser requests from these origins (`https://host:port`).
    ///
    /// The default comes from `RUSTRAG_CORS_ORIGINS`; `*` allows any origin.
    /// Without an entry only the server's own pages may change data from a
    /// browser, and no CORS headers are sent.
    pub fn with_allowed_origins<I, S>(mut self, origins: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.origins = origins
            .into_iter()
            .map(|origin| {
                origin
                    .into()
                    .trim()
                    .trim_end_matches('/')
                    .to_ascii_lowercase()
            })
            .filter(|origin| !origin.is_empty())
            .collect::<Vec<_>>()
            .into();
        self
    }

    /// Select the workspace used by the React WebUI compatibility endpoints.
    pub fn with_default_workspace(mut self, name: impl Into<String>) -> Self {
        self.default_workspace = Some(name.into());
        self
    }

    /// Query defaults from the admin page (the built-in ones when the lock is poisoned).
    pub(crate) fn query_defaults(&self) -> settings::QueryDefaults {
        self.settings
            .read()
            .map(|store| store.get().query.clone())
            .unwrap_or_default()
    }

    /// Limit what waits for the indexing worker: `jobs` documents and `bytes`
    /// of input (`RUSTRAG_QUEUE_JOBS` and `RUSTRAG_QUEUE_MB` by default).
    pub fn with_queue_limit(mut self, jobs: usize, bytes: usize) -> Self {
        self.pipeline = Arc::new(jobs::PipelineQueue::with_limits(jobs::QueueLimits {
            jobs,
            bytes,
        }));
        self
    }

    /// Allow `attempts` failed logins at once for a username or an address and
    /// one more every `refill` (10 and 6 s by default).
    pub fn with_login_limit(mut self, attempts: u32, refill: std::time::Duration) -> Self {
        self.login_limiter = Arc::new(limiter::AttemptLimiter::new(attempts, refill));
        self
    }

    /// Load the admin-page settings and users from `data_dir`.
    ///
    /// Both files are optional: a server that never opened the admin page keeps
    /// the built-in defaults and an empty user list.
    pub fn with_admin(mut self, data_dir: impl AsRef<std::path::Path>) -> Self {
        let (settings, users) = admin::shared(data_dir.as_ref());
        self.settings = settings;
        self.users = users;
        self
    }

    /// Enable an OpenAI-compatible provider for extraction and answers.
    pub fn with_llm(mut self, client: ChatClient) -> Self {
        self.llm = Some(Arc::new(client));
        self
    }

    /// Use a separate provider for the citation judge.
    ///
    /// The main `llm` becomes the fallback when the judge call fails. The
    /// judge prompt and verdict contract are unchanged.
    pub fn with_judge(mut self, client: ChatClient) -> Self {
        self.judge = Some(Arc::new(client));
        self
    }

    /// Provider that judges citations: the dedicated judge, else the main LLM.
    pub(crate) fn factcheck_judge(&self) -> Option<&ChatClient> {
        self.judge.as_deref().or(self.llm.as_deref())
    }

    /// Bound simultaneous provider requests for one document (`1..=32`).
    pub fn with_llm_concurrency(mut self, concurrency: usize) -> Self {
        self.llm_concurrency = concurrency.clamp(1, 32);
        self
    }

    /// Attach the optional DOCX/PDF parser sidecar configuration.
    pub fn with_parser(mut self, parser: crate::parse::ParserConfig) -> Self {
        self.parser = Arc::new(parser);
        self
    }

    /// Attach an optional chunk reranker.
    pub fn with_reranker(mut self, reranker: crate::rerank::Reranker) -> Self {
        self.reranker = Some(Arc::new(reranker));
        self
    }

    /// How often a workspace is checked for a save by another process.
    ///
    /// The server caches records and views; a `rustrag-reindex` that saves the
    /// same workspace is noticed on the first request after this interval and
    /// every cache of the workspace is dropped. The default is two seconds.
    pub fn with_cache_ttl(mut self, ttl: std::time::Duration) -> Self {
        self.freshness = Arc::new(Freshness::new(ttl));
        self
    }

    /// Enable the second provider extraction pass.
    pub fn with_gleaning(mut self, gleaning: bool) -> Self {
        self.gleaning = gleaning;
        self
    }

    /// Use a provider for ingestion and query embeddings.
    pub fn with_embedder(mut self, embedder: crate::embed::EmbeddingClient) -> Self {
        self.embedder = Some(Arc::new(embedder));
        self
    }

    /// Attach an optional vision model for image descriptions.
    pub fn with_vlm(mut self, vlm: crate::vlm::VisionClient) -> Self {
        self.vlm = Some(Arc::new(vlm));
        self
    }

    /// Drop every cache of `name` if another process saved it since the last look.
    ///
    /// The stamp is read at most once per interval (see
    /// [`AppState::with_cache_ttl`]). A failed read keeps the caches.
    async fn refresh(&self, name: &str) {
        if !self.freshness.due(name) {
            return;
        }
        // A file workspace's stamp is a few bytes of `meta.json`: read it
        // inline, so a request does not yield to the blocking pool for it.
        let stamp = if self.registry.is_postgres() {
            let registry = self.registry.clone();
            let owned = name.to_string();
            tokio::task::spawn_blocking(move || registry.stamp(&owned))
                .await
                .unwrap_or_else(|error| Err(Error::Message(error.to_string())))
        } else {
            self.registry.stamp(name)
        };
        match stamp {
            Ok(stamp) => {
                if self.freshness.record(name, stamp) {
                    self.drop_caches(name).await;
                }
            }
            Err(_) => self.freshness.drop_entry(name),
        }
    }

    /// Forget the open handle and every cached view of `name`.
    async fn drop_caches(&self, name: &str) {
        self.handles.write().await.remove(name);
        self.visible.invalidate(name);
        self.ann_visible.invalidate(name);
        self.snapshots.invalidate(name);
    }

    async fn handle(&self, name: &str) -> Result<Arc<WorkspaceHandle>, ApiError> {
        validate_name(name).map_err(|error| ApiError::bad_request(error.to_string()))?;
        self.refresh(name).await;
        if let Some(handle) = self.handles.read().await.get(name).cloned() {
            return Ok(handle);
        }
        // Opening reads the whole workspace: run it once on the blocking pool
        // and let concurrent first requests wait for the same handle. Two
        // separate opens would leave one request writing to a dropped handle.
        let cell = self
            .opening
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(name.to_string())
            .or_default()
            .clone();
        let result = cell
            .get_or_try_init(|| async {
                if let Some(handle) = self.handles.read().await.get(name).cloned() {
                    return Ok(handle);
                }
                let registry = self.registry.clone();
                let owned = name.to_string();
                let workspace = tokio::task::spawn_blocking(move || registry.open_ann(&owned))
                    .await
                    .map_err(|error| ApiError::internal(format!("workspace open failed: {error}")))?
                    .map_err(|_| ApiError::not_found(format!("workspace not found: {name}")))?;
                let handle = Arc::new(WorkspaceHandle::new(
                    name.to_string(),
                    workspace,
                    self.visible.clone(),
                    self.ann_visible.clone(),
                    self.snapshots.clone(),
                    self.freshness.clone(),
                ));
                // `create_workspace` may have installed a handle meanwhile; keep it.
                Ok(self
                    .handles
                    .write()
                    .await
                    .entry(name.to_string())
                    .or_insert(handle)
                    .clone())
            })
            .await
            .cloned();
        let mut opening = self
            .opening
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if opening
            .get(name)
            .is_some_and(|pending| Arc::ptr_eq(pending, &cell))
        {
            opening.remove(name);
        }
        result
    }

    /// Cached read-only view of a PostgreSQL workspace on `as_of`.
    ///
    /// A file registry never calls this: its normal workspace is already cached
    /// and the date filter has no index to use. Invalidation happens in
    /// [`WorkspaceHandle::write`], so every in-process write drops all dates of
    /// that workspace; a view read while a save was committing is returned but
    /// not cached.
    pub(crate) async fn visible_view(
        &self,
        name: &str,
        as_of: Date,
    ) -> Result<Arc<Workspace>, ApiError> {
        validate_name(name).map_err(|error| ApiError::bad_request(error.to_string()))?;
        self.refresh(name).await;
        let registry = self.registry.clone();
        let owned = name.to_string();
        self.visible
            .get_or_open(name, as_of, move || registry.open_visible(&owned, as_of))
            .await
    }

    /// Workspace an approximate (`--vector-ann`) query reads.
    ///
    /// A file registry has no index to push the date filter into, so every
    /// date and `all_dates` read the cached workspace handle (opened with the
    /// ANN configuration) instead of a per-query copy of the corpus. A
    /// PostgreSQL registry reads a cached view filtered in the store; `None`
    /// is the view of every edition. Writes invalidate the views through the
    /// same write guard as the exact views.
    pub(crate) async fn ann_workspace(
        &self,
        name: &str,
        as_of: Option<Date>,
    ) -> Result<AnnWorkspace, ApiError> {
        if !self.registry.is_postgres() {
            return Ok(AnnWorkspace::Handle(self.handle(name).await?));
        }
        validate_name(name).map_err(|error| ApiError::bad_request(error.to_string()))?;
        self.refresh(name).await;
        let registry = self.registry.clone();
        let owned = name.to_string();
        let view = self
            .ann_visible
            .get_or_open(name, as_of, move || match as_of {
                Some(date) => registry.open_ann_visible(&owned, date),
                None => registry.open_ann(&owned),
            })
            .await?;
        Ok(AnnWorkspace::View(view))
    }

    /// Cached retrieval snapshot for `(workspace, date, threshold)`.
    ///
    /// Building a snapshot clones every visible record and rebuilds the graph
    /// and vector indexes, so repeated queries on one date reuse it. The write
    /// guard drops all snapshots of the workspace, and the epoch refuses a
    /// snapshot built while a save was committing.
    pub(crate) fn snapshot(
        &self,
        name: &str,
        date: Date,
        threshold: f32,
        workspace: &Workspace,
    ) -> Arc<Snapshot> {
        self.snapshots.get_or_build(name, date, threshold, || {
            workspace.snapshot(date, threshold)
        })
    }

    /// Start the background worker if it is not running.
    ///
    /// Called by the first enqueue and by [`serve`]; a test that builds the
    /// router directly gets a worker on its first document.
    pub(crate) fn ensure_worker(&self) {
        let state = self.clone();
        self.pipeline
            .start(move |receiver| tokio::spawn(jobs::run(state, receiver)));
    }

    /// Mark interrupted `processing`/`analyzing` rows of one workspace failed.
    ///
    /// Runs once per workspace per process. It is invoked before the first
    /// enqueue (where the new rows do not exist yet) and at server start, so a
    /// status read never repairs a job that is legitimately running.
    pub(crate) async fn recover_workspace(&self, name: &str) -> Result<(), ApiError> {
        let handle = self.handle(name).await?;
        {
            let mut recovered = self.recovered.lock().await;
            if !recovered.insert(name.to_string()) {
                return Ok(());
            }
        }
        let mut workspace = handle.status_write().await;
        if workspace.recover_stuck_statuses() > 0 {
            workspace.persist_statuses()?;
        }
        Ok(())
    }

    /// Repair the default workspace at server start.
    ///
    /// A query-only server (`--vector-ann`) skips this: it cannot persist
    /// statuses, and opening the default workspace for a write would load the
    /// corpus it deliberately keeps out of memory.
    pub(crate) async fn recover_default(&self) {
        if self.registry.ann_limit().is_some() {
            return;
        }
        if let Some(name) = self.default_workspace.clone() {
            if self.recover_workspace(&name).await.is_err() {
                eprintln!("rustrag: cannot recover document statuses of {name}");
            }
        }
    }

    /// Current background-pipeline counters.
    pub(crate) fn pipeline_snapshot(&self) -> PipelineSnapshot {
        self.pipeline.snapshot()
    }

    /// Read a cached LLM answer for one workspace.
    pub(crate) async fn llm_cache_get(
        &self,
        name: &str,
        key: &str,
    ) -> Result<Option<String>, ApiError> {
        let handle = self.handle(name).await?;
        let workspace = handle.read().await;
        Ok(workspace.llm_cache_get(key).map(str::to_string))
    }

    /// Store an LLM answer in the workspace cache.
    pub(crate) async fn llm_cache_put(
        &self,
        name: &str,
        key: String,
        response: String,
    ) -> Result<(), ApiError> {
        let handle = self.handle(name).await?;
        let mut workspace = handle.status_write().await;
        workspace.llm_cache_put(key, response);
        workspace.persist_llm_cache()?;
        Ok(())
    }
}

/// A whole number from the environment inside `min..=max`, else `default`.
fn env_number(name: &str, default: u64, min: u64, max: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|value| (min..=max).contains(value))
        .unwrap_or(default)
}

/// Build the router for `state`.
pub fn router(state: AppState) -> Router {
    let body_limit_mb = std::env::var("RUSTRAG_BODY_LIMIT_MB")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(64);
    let cors = cors_layer(&state.origins);
    Router::new()
        .merge(webui::router())
        .merge(compat::router())
        .route("/workspaces", get(list_workspaces))
        .route(
            "/workspaces/{name}",
            get(workspace_info).post(create_workspace),
        )
        .route("/workspaces/{name}/index", post(index))
        .route("/workspaces/{name}/chunks", post(index_chunks))
        .route("/workspaces/{name}/save", post(save_workspace))
        .route("/workspaces/{name}/close", post(close_workspace))
        .route("/workspaces/{name}/records", post(records))
        .route("/workspaces/{name}/query", post(query))
        .route("/workspaces/{name}/chunks/{id}", get(chunk))
        .route("/workspaces/{name}/assets", get(list_assets))
        .route("/workspaces/{name}/assets/{id}", get(asset_content))
        .route("/admin", get(admin::page))
        .route("/admin/", get(admin::page))
        .route(
            "/settings",
            get(admin::get_settings).put(admin::put_settings),
        )
        .route(
            "/settings/server",
            get(admin::get_server_settings).put(admin::put_server_settings),
        )
        .route("/settings/server/check", post(admin::check_server_settings))
        .route("/settings/server/probe", post(admin::probe_server))
        .route("/admin/restart", post(admin::restart_server))
        .route(
            "/admin/indexing",
            get(indexing::get_indexing).put(indexing::put_indexing),
        )
        .route(
            "/admin/users",
            get(admin::list_users).post(admin::create_user),
        )
        .route(
            "/admin/users/{name}",
            patch(admin::update_user).delete(admin::delete_user),
        )
        .layer(RequestBodyLimitLayer::new(body_limit_mb * 1024 * 1024))
        // The `Json` extractor has its own 2 MiB default, independent of the
        // transport layer; large pre-chunked table documents need both.
        .layer(DefaultBodyLimit::max(body_limit_mb * 1024 * 1024))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            readonly::refuse_writes,
        ))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            auth::require_token,
        ))
        .layer(cors)
        .with_state(state)
}

/// CORS for the allowed origins; none means same-origin only.
fn cors_layer(origins: &[String]) -> CorsLayer {
    if origins.iter().any(|origin| origin == "*") {
        return CorsLayer::permissive();
    }
    let origins: Vec<axum::http::HeaderValue> = origins
        .iter()
        .filter_map(|origin| axum::http::HeaderValue::from_str(origin).ok())
        .collect();
    if origins.is_empty() {
        return CorsLayer::new();
    }
    CorsLayer::new()
        .allow_origin(tower_http::cors::AllowOrigin::list(origins))
        .allow_methods(tower_http::cors::Any)
        .allow_headers(tower_http::cors::Any)
}

/// Seconds a stopping server waits for running requests and the current
/// document before it exits anyway (`RUSTRAG_SHUTDOWN_TIMEOUT_SECS`).
const DEFAULT_SHUTDOWN_SECS: u64 = 30;

fn shutdown_grace() -> std::time::Duration {
    let seconds = std::env::var("RUSTRAG_SHUTDOWN_TIMEOUT_SECS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(DEFAULT_SHUTDOWN_SECS);
    std::time::Duration::from_secs(seconds)
}

/// Resolve on SIGTERM or Ctrl+C.
///
/// A container runs the server as PID 1, which ignores SIGTERM unless the
/// process installs a handler, so `docker stop` would otherwise wait for the
/// grace period and kill it (exit code 137).
async fn shutdown_signal() {
    let interrupt = async {
        if tokio::signal::ctrl_c().await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    {
        let terminate = async {
            match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
                Ok(mut signal) => {
                    signal.recv().await;
                }
                Err(_) => std::future::pending::<()>().await,
            }
        };
        tokio::select! {
            () = interrupt => {}
            () = terminate => {}
            () = serversettings::restart_requested() => {}
        }
    }
    #[cfg(not(unix))]
    tokio::select! {
        () = interrupt => {}
        () = serversettings::restart_requested() => {}
    }
}

/// Serve the API on `address` until SIGTERM or Ctrl+C.
///
/// On a signal the server stops accepting connections, lets running requests
/// and the document being indexed finish (at most
/// `RUSTRAG_SHUTDOWN_TIMEOUT_SECS`, 30 by default), marks the queued documents
/// `failed` and returns. A document still running at the deadline is marked
/// `failed` by the recovery of the next start.
///
/// # Errors
///
/// Binding or server failures.
pub async fn serve(state: AppState, address: &str) -> crate::Result<()> {
    state.recover_default().await;
    let listener = tokio::net::TcpListener::bind(address).await?;
    serve_until(state, listener, shutdown_signal()).await
}

/// Serve on `listener` until `shutdown` resolves, then stop gracefully.
///
/// # Errors
///
/// Server failures.
pub async fn serve_until(
    state: AppState,
    listener: tokio::net::TcpListener,
    shutdown: impl std::future::Future<Output = ()>,
) -> crate::Result<()> {
    use std::future::IntoFuture;

    state.ensure_worker();
    state.recover_default().await;
    let pipeline = state.pipeline.clone();
    let release = Arc::new(tokio::sync::Notify::new());
    let gate = release.clone();
    let mut server = Box::pin(
        axum::serve(
            listener,
            router(state).into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .with_graceful_shutdown(async move { gate.notified().await })
        .into_future(),
    );
    let grace = shutdown_grace();
    tokio::select! {
        result = &mut server => {
            return result.map_err(|error| Error::Message(format!("server error: {error}")));
        }
        () = shutdown => {}
    }
    eprintln!(
        "rustrag: shutting down, waiting up to {}s for running work",
        grace.as_secs()
    );
    let deadline = tokio::time::Instant::now() + grace;
    pipeline.request_stop();
    release.notify_one();
    let result = match tokio::time::timeout_at(deadline, &mut server).await {
        Ok(result) => result.map_err(|error| Error::Message(format!("server error: {error}"))),
        Err(_) => {
            eprintln!("rustrag: connections still open at the deadline, closing them");
            Ok(())
        }
    };
    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
    if !pipeline.wait_stopped(remaining).await {
        eprintln!("rustrag: a document is still indexing at the deadline; it is marked failed on the next start");
    }
    result
}

async fn ui() -> Html<&'static str> {
    Html(UI)
}

async fn list_workspaces(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
) -> Result<Json<Vec<WorkspaceSummary>>, ApiError> {
    let mut list = state.registry.list()?;
    // An account with workspace rules sees only the workspaces it may read.
    list.retain(|summary| auth::may_read(&state, &headers, &summary.name));
    Ok(Json(list))
}

async fn create_workspace(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<WorkspaceInfo>, ApiError> {
    let workspace = state.registry.create(&name)?;
    let info = workspace.info();
    state.visible.invalidate(&name);
    state.ann_visible.invalidate(&name);
    state.snapshots.invalidate(&name);
    state.freshness.forget(&name);
    let handle = Arc::new(WorkspaceHandle::new(
        name.clone(),
        workspace,
        state.visible.clone(),
        state.ann_visible.clone(),
        state.snapshots.clone(),
        state.freshness.clone(),
    ));
    state.handles.write().await.insert(name, handle);
    Ok(Json(info))
}

#[derive(Serialize)]
struct InfoResponse {
    name: String,
    documents: usize,
    chunks: usize,
    entities: usize,
    relations: usize,
    vectors: usize,
    earliest: Option<String>,
    latest: Option<String>,
}

async fn workspace_info(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<InfoResponse>, ApiError> {
    validate_name(&name).map_err(|error| ApiError::bad_request(error.to_string()))?;
    let info = match state.registry.info(&name) {
        Ok(info) => info,
        Err(error) => {
            return Err(
                if state.registry.names()?.iter().any(|known| known == &name) {
                    ApiError::from(error)
                } else {
                    ApiError::not_found(format!("workspace not found: {name}"))
                },
            )
        }
    };
    Ok(Json(InfoResponse {
        name,
        documents: info.documents,
        chunks: info.chunks,
        entities: info.entities,
        relations: info.relations,
        vectors: info.vectors,
        earliest: info.earliest.map(|date| date.to_string()),
        latest: info.latest.map(|date| date.to_string()),
    }))
}

#[derive(Deserialize)]
struct IndexRequest {
    source: String,
    text: String,
    #[serde(default)]
    metadata: DocumentMeta,
    #[serde(default)]
    strategy: Option<String>,
    size: Option<i64>,
    overlap: Option<i64>,
    profile: Option<String>,
    cascade: Option<String>,
    /// Run rule-based extraction and local embeddings after chunking.
    #[serde(default)]
    pipeline: Option<bool>,
    /// Embedding dimension for the local pipeline (default 256).
    #[serde(default)]
    embed_dim: Option<usize>,
    /// Use the configured LLM for extraction instead of the rule extractor.
    #[serde(default)]
    llm: Option<bool>,
    /// Commit the generation after this document. Bulk importers set it to
    /// `false` and call `/workspaces/{name}/save` once per batch.
    #[serde(default = "default_true")]
    save: bool,
}

#[derive(Serialize)]
struct IndexResponse {
    chunks: usize,
    documents: usize,
    total_chunks: usize,
    entities: usize,
    relations: usize,
    vectors: usize,
}

/// Refuse local/hash vectors when the workspace was built by a provider.
fn ensure_local_workspace(workspace: &Workspace) -> Result<(), ApiError> {
    if workspace
        .pipeline_config()
        .and_then(|config| config.embedding_binding)
        .is_some()
    {
        return Err(ApiError::bad_request(
            "workspace uses provider embeddings; configure the server embedding provider \
             (--embedding-url/--embedding-model) or use /documents/* so the vectors match",
        ));
    }
    Ok(())
}

async fn index(
    State(state): State<AppState>,
    Path(name): Path<String>,
    Json(request): Json<IndexRequest>,
) -> Result<Json<IndexResponse>, ApiError> {
    let handle = state.handle(&name).await?;
    let save = request.save;
    let options = IndexOptions {
        strategy: request.strategy.unwrap_or_else(|| "r".into()),
        size: request.size.unwrap_or(1200),
        overlap: request.overlap.unwrap_or(100),
        profile: request.profile.unwrap_or_else(|| "ru".into()),
        cascade: request.cascade.unwrap_or_else(|| "ru".into()),
        code: request.metadata.code.clone(),
    };
    let base_config = crate::pipeline::PipelineConfig::new(true, request.embed_dim.unwrap_or(256))
        .with_llm_concurrency(state.llm_concurrency)
        .with_gleaning(state.gleaning);
    let chunks = if let Some(embedder) = &state.embedder {
        let binding = format!(
            "{}:{}",
            embedder.config().kind.as_str(),
            embedder.config().model
        );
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
        // Provider calls run before the write lock.
        let prepared = if request.llm.unwrap_or(false) {
            let client = state
                .llm
                .as_ref()
                .ok_or_else(|| ApiError::bad_request("LLM is not configured on this server"))?;
            crate::pipeline::llm::prepare(
                &request.text,
                &request.source,
                request.metadata,
                &state.analyzer,
                &options,
                base_config.clone(),
                client,
            )
            .await?
        } else {
            crate::pipeline::prepare_rules(
                &request.text,
                &request.source,
                request.metadata,
                &state.analyzer,
                &options,
                base_config,
            )?
        };
        let vectors = crate::pipeline::embed_prepared(&prepared, embedder).await?;
        let dimension = vectors
            .first()
            .map(|record| record.vector.len())
            .filter(|dimension| *dimension > 0)
            .ok_or_else(|| ApiError::bad_request("the embedding provider returned no vectors"))?;
        if let Some(existing) = existing_dimension {
            if existing != dimension {
                return Err(ApiError::bad_request(format!(
                    "workspace vectors have dimension {existing}, provider returned {dimension}; \
                     use a new workspace or the same model"
                )));
            }
        }
        let config = crate::pipeline::PipelineConfig::new(true, dimension)
            .with_llm_concurrency(state.llm_concurrency)
            .with_gleaning(state.gleaning)
            .with_embedding_binding(Some(binding));
        let mut workspace = handle.write().await;
        let report = crate::pipeline::llm::commit_with_vectors(
            &mut workspace,
            prepared,
            &state.analyzer,
            config,
            Some(vectors),
        )?;
        if save {
            workspace.save()?;
        }
        report.pipeline.chunks
    } else if request.llm.unwrap_or(false) {
        let client = state
            .llm
            .as_ref()
            .ok_or_else(|| ApiError::bad_request("LLM is not configured on this server"))?;
        // Provider calls run before the write lock is taken.
        let prepared = crate::pipeline::llm::prepare(
            &request.text,
            &request.source,
            request.metadata,
            &state.analyzer,
            &options,
            base_config.clone(),
            client,
        )
        .await?;
        let mut workspace = handle.write().await;
        ensure_local_workspace(&workspace)?;
        let report =
            crate::pipeline::llm::commit(&mut workspace, prepared, &state.analyzer, base_config)?;
        if save {
            workspace.save()?;
        }
        report.pipeline.chunks
    } else {
        {
            let workspace = handle.read().await;
            ensure_local_workspace(&workspace)?;
        }
        // Chunking and rule extraction run before the write lock.
        let chunks = if request.pipeline.unwrap_or(false) {
            let prepared = crate::blocking::off_worker(|| {
                crate::pipeline::prepare_rules(
                    &request.text,
                    &request.source,
                    request.metadata,
                    &state.analyzer,
                    &options,
                    base_config.clone(),
                )
            })?;
            let mut workspace = handle.write().await;
            ensure_local_workspace(&workspace)?;
            let report = crate::pipeline::llm::commit(
                &mut workspace,
                prepared,
                &state.analyzer,
                base_config,
            )?;
            if save {
                workspace.save()?;
            }
            report.pipeline.chunks
        } else {
            let (document, stored) = crate::blocking::off_worker(|| {
                crate::store::chunk_document(
                    &request.text,
                    &request.source,
                    request.metadata,
                    &state.analyzer,
                    &options,
                )
            })?;
            let added = stored.len();
            let mut workspace = handle.write().await;
            ensure_local_workspace(&workspace)?;
            workspace.add_document(document, stored, Vec::new(), Vec::new(), Vec::new())?;
            if save {
                workspace.save()?;
            }
            added
        };
        chunks
    };
    let workspace = handle.read().await;
    let info = workspace.info();
    Ok(Json(IndexResponse {
        chunks,
        documents: info.documents,
        total_chunks: info.chunks,
        entities: info.entities,
        relations: info.relations,
        vectors: info.vectors,
    }))
}

#[derive(Deserialize)]
struct ChunkInput {
    text: String,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    section: Option<String>,
}

#[derive(Deserialize)]
struct ChunksRequest {
    source: String,
    #[serde(default)]
    metadata: DocumentMeta,
    chunks: Vec<ChunkInput>,
    /// Run LLM extraction over the provided chunks without re-chunking.
    ///
    /// The table rows keep the exact boundaries produced by the HTML chunker;
    /// entities and relations point at those chunk ids.
    #[serde(default)]
    llm: bool,
    /// Commit the generation after this request. Bulk importers set it to
    /// `false` and call `/workspaces/{name}/save` once per batch.
    #[serde(default = "default_true")]
    save: bool,
    /// The request carries the whole document: records of an earlier import of
    /// the same document (same source and dates) are removed first.
    ///
    /// Without it the batch is added to the document, which is what a bulk
    /// importer sending one document in several requests needs; importing a
    /// corrected text of a source without dates then leaves the old chunks in
    /// force next to the new ones.
    #[serde(default)]
    replace: bool,
}

fn default_true() -> bool {
    true
}

/// Index pre-chunked text without re-chunking or graph extraction.
///
/// The GOST importer uses this endpoint so table rows keep their exact
/// boundaries: the release pipeline would otherwise merge them into larger
/// chunks. Each input text becomes one stored chunk, is analyzed for BM25, and
/// is embedded with the configured provider; entities and relations stay empty.
async fn index_chunks(
    State(state): State<AppState>,
    Path(name): Path<String>,
    Json(request): Json<ChunksRequest>,
) -> Result<Json<IndexResponse>, ApiError> {
    let handle = state.handle(&name).await?;
    let embedder = state
        .embedder
        .as_ref()
        .ok_or_else(|| ApiError::bad_request("embedding provider is not configured"))?;
    let binding = format!(
        "{}:{}",
        embedder.config().kind.as_str(),
        embedder.config().model
    );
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

    let window = Window::from_meta(&request.metadata);
    let code = request.metadata.code.clone();
    let mut joined = String::new();
    let mut texts = Vec::new();
    let mut chunks = Vec::new();
    for input in request.chunks {
        let ChunkInput { text, id, section } = input;
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        let id = id.unwrap_or_else(|| crate::content_id(text, "chunk-"));
        let analysis = state.analyzer.analyze(text, code.as_deref());
        if !joined.is_empty() {
            joined.push_str("\n\n");
        }
        joined.push_str(text);
        texts.push(text.to_string());
        chunks.push(StoredChunk {
            id,
            document_id: String::new(),
            content: text.to_string(),
            file_path: request.source.clone(),
            window,
            shared: false,
            document_ids: Vec::new(),
            terms: analysis.body,
            keywords: analysis.keywords,
            content_headings: section,
        });
    }
    if chunks.is_empty() {
        return Err(ApiError::bad_request("the request has no non-empty chunks"));
    }

    // One document record per source edition, not per imported batch: a bulk
    // importer posts a large document in several requests, and hashing the
    // batch text would create a new document for every batch. `insert_document`
    // merges records with the same id, so the id is derived from the source
    // and its validity window instead.
    let document = DocumentRecord {
        id: crate::content_id(
            &format!(
                "{}|{}|{}",
                request.source,
                window
                    .valid_from
                    .map(|date| date.to_string())
                    .unwrap_or_default(),
                window
                    .valid_to
                    .map(|date| date.to_string())
                    .unwrap_or_default()
            ),
            "doc-",
        ),
        source: request.source.clone(),
        // A document sent in several requests may name the hash of the whole
        // text; the hash of one batch would describe only the first of them.
        content_hash: request
            .metadata
            .content_hash
            .clone()
            .unwrap_or_else(|| crate::content_id(&joined, "")),
        work: request.metadata.work.clone(),
        code: code.clone(),
        window,
        declared_to: request.metadata.valid_to,
    };
    for chunk in &mut chunks {
        chunk.document_id = document.id.clone();
    }

    let prepared = if request.llm {
        let client = state.llm.as_ref().ok_or_else(|| {
            ApiError::bad_request("LLM extraction was requested, but no LLM is configured")
        })?;
        let extract_config = crate::pipeline::PipelineConfig::new(true, 0)
            .with_llm_concurrency(state.llm_concurrency)
            .with_gleaning(state.gleaning);
        let (extractions, llm_chunks, fallback_chunks, errors) =
            crate::pipeline::llm::extract_chunks(&chunks, code.as_deref(), &extract_config, client)
                .await?;
        crate::pipeline::llm::LlmPrepared {
            document,
            chunks,
            extractions,
            llm_chunks,
            fallback_chunks,
            errors,
        }
    } else {
        crate::pipeline::llm::LlmPrepared {
            document,
            chunks,
            extractions: Vec::new(),
            llm_chunks: 0,
            fallback_chunks: 0,
            errors: Vec::new(),
        }
    };

    let vectors = if request.llm {
        crate::pipeline::embed_prepared(&prepared, embedder).await?
    } else {
        let vectors = embedder.embed(&texts).await?;
        prepared
            .chunks
            .iter()
            .zip(vectors)
            .map(|(chunk, vector)| VectorRecord {
                kind: VectorKind::Chunk,
                id: chunk.id.clone(),
                vector,
            })
            .collect()
    };
    let dimension = vectors
        .first()
        .map(|record| record.vector.len())
        .filter(|dimension| *dimension > 0)
        .ok_or_else(|| ApiError::bad_request("the embedding provider returned no vectors"))?;
    if let Some(existing) = existing_dimension {
        if existing != dimension {
            return Err(ApiError::bad_request(format!(
                "workspace vectors have dimension {existing}, provider returned {dimension}; \
                 use a new workspace or the same model"
            )));
        }
    }
    let config = crate::pipeline::PipelineConfig::new(request.llm, dimension)
        .with_llm_concurrency(state.llm_concurrency)
        .with_gleaning(state.gleaning)
        .with_embedding_binding(Some(binding));
    let mut workspace = handle.write().await;
    if request.replace
        && workspace
            .documents()
            .iter()
            .any(|document| document.id == prepared.document.id)
    {
        workspace.remove_documents(std::slice::from_ref(&prepared.document.id))?;
    }
    let report = crate::pipeline::llm::commit_with_vectors(
        &mut workspace,
        prepared,
        &state.analyzer,
        config,
        Some(vectors),
    )?;
    if request.save {
        workspace.save()?;
    }
    drop(workspace);
    let info = handle.read().await.info();
    Ok(Json(IndexResponse {
        chunks: report.pipeline.chunks,
        documents: info.documents,
        total_chunks: info.chunks,
        entities: info.entities,
        relations: info.relations,
        vectors: info.vectors,
    }))
}

/// Commit a workspace generation after a bulk chunk import.
async fn save_workspace(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<InfoResponse>, ApiError> {
    let handle = state.handle(&name).await?;
    let mut workspace = handle.write().await;
    workspace.save()?;
    let info = workspace.info();
    Ok(Json(InfoResponse {
        name,
        documents: info.documents,
        chunks: info.chunks,
        entities: info.entities,
        relations: info.relations,
        vectors: info.vectors,
        earliest: info.earliest.map(|date| date.to_string()),
        latest: info.latest.map(|date| date.to_string()),
    }))
}

/// Drop a workspace handle so a bulk importer can free its in-memory chunks.
async fn close_workspace(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    state.drop_caches(&name).await;
    Ok(Json(serde_json::json!({ "closed": name })))
}

#[derive(Deserialize, Default)]
struct RecordsRequest {
    #[serde(default)]
    entities: Vec<StoredEntity>,
    #[serde(default)]
    relations: Vec<StoredRelation>,
    #[serde(default)]
    vectors: Vec<VectorRecord>,
}

#[derive(Serialize)]
struct RecordsResponse {
    entities: usize,
    relations: usize,
    vectors: usize,
}

async fn records(
    State(state): State<AppState>,
    Path(name): Path<String>,
    Json(request): Json<RecordsRequest>,
) -> Result<Json<RecordsResponse>, ApiError> {
    let handle = state.handle(&name).await?;
    let mut workspace = handle.write().await;
    workspace.add_records(request.entities, request.relations, request.vectors)?;
    workspace.save()?;
    let info = workspace.info();
    Ok(Json(RecordsResponse {
        entities: info.entities,
        relations: info.relations,
        vectors: info.vectors,
    }))
}

#[derive(Deserialize)]
struct QueryRequest {
    query: String,
    #[serde(default)]
    as_of: Option<String>,
    #[serde(default)]
    all_dates: bool,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    chunk_top_k: Option<usize>,
    #[serde(default)]
    related_chunk_number: Option<usize>,
    #[serde(default)]
    pick: Option<String>,
    #[serde(default)]
    low_keywords: Option<String>,
    #[serde(default)]
    high_keywords: Option<String>,
    #[serde(default)]
    low_vector: Option<Vec<f32>>,
    #[serde(default)]
    high_vector: Option<Vec<f32>>,
    #[serde(default)]
    query_vector: Option<Vec<f32>>,
    /// Embed the query with the workspace's local embedder when no vectors are supplied.
    #[serde(default)]
    use_local_embedder: bool,
    #[serde(default)]
    threshold: Option<f32>,
    #[serde(default)]
    include_context: bool,
    #[serde(default)]
    max_total_tokens: Option<usize>,
    #[serde(default)]
    reserved_tokens: Option<usize>,
    #[serde(default)]
    profile: Option<String>,
}

#[derive(Serialize)]
struct Bm25Row {
    chunk_id: String,
    document_id: String,
    file_path: String,
    score: f64,
    valid_from: Option<String>,
    valid_to: Option<String>,
}

#[derive(Serialize)]
struct RetrievalEntity {
    name: String,
    rank: usize,
}

#[derive(Serialize)]
struct RetrievalRelation {
    src: String,
    tgt: String,
    rank: usize,
    weight: f64,
}

#[derive(Serialize)]
struct RetrievalChunk {
    chunk_id: String,
    source: String,
    content: String,
}

#[derive(Serialize)]
struct RetrievalResponse {
    entities: Vec<RetrievalEntity>,
    relations: Vec<RetrievalRelation>,
    chunks: Vec<RetrievalChunk>,
}

#[derive(Serialize)]
struct ContextChunkResponse {
    chunk_id: String,
    reference_id: String,
}

#[derive(Serialize)]
struct ContextResponse {
    text: String,
    entities: usize,
    relations: usize,
    chunks: Vec<ContextChunkResponse>,
    references: Vec<ReferenceResponse>,
}

#[derive(Serialize)]
struct ReferenceResponse {
    reference_id: String,
    file_path: String,
}

#[derive(Serialize)]
struct QueryResponse {
    as_of: Option<String>,
    bm25: Vec<Bm25Row>,
    #[serde(skip_serializing_if = "Option::is_none")]
    retrieval: Option<RetrievalResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    context: Option<ContextResponse>,
}

async fn query(
    State(state): State<AppState>,
    Path(name): Path<String>,
    Json(request): Json<QueryRequest>,
) -> Result<Json<QueryResponse>, ApiError> {
    let as_of = if request.all_dates {
        None
    } else {
        Some(match &request.as_of {
            Some(value) => Date::parse(value).map_err(ApiError::from)?,
            None => Date::today(),
        })
    };

    // A provider embedding is a network call; do it before taking a workspace
    // guard and fall back to BM25 if the provider is down.
    let provider = if let Some(embedder) = &state.embedder {
        let binding = format!(
            "{}:{}",
            embedder.config().kind.as_str(),
            embedder.config().model
        );
        match embedder.embed(std::slice::from_ref(&request.query)).await {
            Ok(mut vectors) => vectors
                .pop()
                .filter(|vector| !vector.is_empty())
                .map(|vector| (vector, binding)),
            Err(error) => {
                eprintln!("rustrag: query embedding failed, using BM25 only: {error}");
                None
            }
        }
    } else {
        None
    };
    let (provider_vector, provider_binding) = match provider {
        Some((vector, binding)) => (Some(vector), Some(binding)),
        None => (None, None),
    };

    // A PostgreSQL workspace is queried through the date-filtered view, so the
    // whole edition history is not loaded for one date. Views are cached until
    // the workspace is written. The cached full workspace stays the source for
    // `all_dates` and for file-backed registries.
    //
    // The approximate path shares the workspace records too; only its
    // candidate snapshot is per query (it depends on the query vector).
    if state.registry.ann_limit().is_some() {
        let workspace = state.ann_workspace(&name, as_of).await?;
        return workspace
            .read(move |workspace| {
                query_view(
                    &state,
                    &name,
                    workspace,
                    &request,
                    as_of,
                    provider_vector.as_deref(),
                    provider_binding.as_deref(),
                )
            })
            .await?
            .map(Json);
    }

    if let (true, Some(date)) = (state.registry.is_postgres(), as_of) {
        let workspace = state.visible_view(&name, date).await?;
        return Ok(Json(query_view(
            &state,
            &name,
            &workspace,
            &request,
            as_of,
            provider_vector.as_deref(),
            provider_binding.as_deref(),
        )?));
    }

    let handle = state.handle(&name).await?;
    let workspace = handle.read().await;
    Ok(Json(query_view(
        &state,
        &name,
        &workspace,
        &request,
        as_of,
        provider_vector.as_deref(),
        provider_binding.as_deref(),
    )?))
}

#[allow(clippy::too_many_arguments)]
fn query_view(
    state: &AppState,
    name: &str,
    workspace: &Workspace,
    request: &QueryRequest,
    as_of: Option<Date>,
    provider_vector: Option<&[f32]>,
    provider_binding: Option<&str>,
) -> Result<QueryResponse, ApiError> {
    let analysis = state.analyzer.analyze(&request.query, None);

    let hits = if let Some(date) = as_of {
        workspace.search_bm25(&analysis, request.top_k.unwrap_or(5), date)
    } else {
        let mut terms = analysis.body.clone();
        terms.extend(analysis.keywords.clone());
        workspace.search_terms_all_dates(&terms, request.top_k.unwrap_or(5))
    };
    let bm25 = hits
        .into_iter()
        .map(|hit| Bm25Row {
            chunk_id: hit.chunk.id,
            document_id: hit.chunk.document_id,
            file_path: hit.chunk.file_path,
            score: hit.score,
            valid_from: hit.chunk.window.valid_from.map(|date| date.to_string()),
            valid_to: hit.chunk.window.valid_to.map(|date| date.to_string()),
        })
        .collect();

    let date = if request.all_dates {
        Date::ALL
    } else {
        as_of.unwrap_or_else(Date::today)
    };
    let explicit_vectors = request.query_vector.is_some()
        || request.low_vector.is_some()
        || request.high_vector.is_some();
    let workspace_binding = workspace
        .pipeline_config()
        .and_then(|config| config.embedding_binding);
    let dimensions = workspace.embedding_dimensions();
    let use_provider = provider_binding.is_some()
        && workspace_binding.as_deref() == provider_binding
        && provider_vector.is_some_and(|vector| Some(vector.len()) == dimensions);
    let embedded = if explicit_vectors {
        None
    } else if use_provider {
        provider_vector.map(<[f32]>::to_vec)
    } else if workspace_binding.is_none() && request.use_local_embedder {
        crate::pipeline::embed_query(workspace, &state.analyzer, &request.query)
    } else {
        None
    };
    let has_vectors = request.query_vector.is_some()
        || request.low_vector.is_some()
        || request.high_vector.is_some()
        || embedded.is_some();
    if !has_vectors {
        return Ok(QueryResponse {
            as_of: as_of.map(|date| date.to_string()),
            bm25,
            retrieval: None,
            context: None,
        });
    }

    let defaults = state.query_defaults();
    let mode = match request.mode.as_deref() {
        Some(value) => RetrievalMode::parse(value)
            .ok_or_else(|| ApiError::bad_request(format!("unknown mode: {value}")))?,
        None => RetrievalMode::parse(&defaults.mode).unwrap_or(RetrievalMode::Mix),
    };
    let pick = match request.pick.as_deref() {
        Some(value) => ChunkPick::parse(value)
            .ok_or_else(|| ApiError::bad_request(format!("unknown pick method: {value}")))?,
        None => ChunkPick::Vector,
    };
    let options = RetrievalOptions {
        mode,
        top_k: request.top_k.unwrap_or(defaults.top_k),
        chunk_top_k: request.chunk_top_k.unwrap_or(defaults.chunk_top_k),
        related_chunk_number: request.related_chunk_number.unwrap_or(5),
        pick,
        ..Default::default()
    };
    let retrieval_query = RetrievalQuery {
        low_keywords: request
            .low_keywords
            .clone()
            .unwrap_or_else(|| request.query.clone()),
        high_keywords: request.high_keywords.clone().unwrap_or_default(),
        low_vector: request.low_vector.clone().or_else(|| embedded.clone()),
        high_vector: request.high_vector.clone().or_else(|| embedded.clone()),
        query_vector: request.query_vector.clone().or(embedded),
    };
    let threshold = request.threshold.unwrap_or(defaults.threshold);
    let snapshot = match workspace.ann_limit() {
        Some(limit) => Arc::new(
            workspace
                .ann_snapshot(date, threshold, &options, &retrieval_query, limit)
                .map_err(ApiError::from)?,
        ),
        None => state.snapshot(name, date, threshold, workspace),
    };
    let result = workspace.retrieve_snapshot(&snapshot, &options, &retrieval_query);
    let retrieval = RetrievalResponse {
        entities: result
            .entities
            .iter()
            .map(|hit| RetrievalEntity {
                name: hit.entity.name.clone(),
                rank: hit.rank,
            })
            .collect(),
        relations: result
            .relations
            .iter()
            .map(|hit| RetrievalRelation {
                src: hit.relation.src.clone(),
                tgt: hit.relation.tgt.clone(),
                rank: hit.rank,
                weight: hit.weight(),
            })
            .collect(),
        chunks: result
            .chunks
            .iter()
            .map(|item| RetrievalChunk {
                chunk_id: item.chunk.id.clone(),
                source: item.source.as_str().to_string(),
                content: item.chunk.content.clone(),
            })
            .collect(),
    };

    let context = if request.include_context {
        let tokenizer = tokenizer_for(Some(request.profile.as_deref().unwrap_or("ru")))
            .map_err(ApiError::from)?;
        let context_options = ContextOptions {
            mode,
            max_total_tokens: request.max_total_tokens.unwrap_or(30_000),
            reserved_tokens: request.reserved_tokens.unwrap_or(200),
            ..Default::default()
        };
        build_context(
            &result,
            &request.query,
            &context_options,
            tokenizer.as_ref(),
        )
        .map(|output| ContextResponse {
            text: output.context,
            entities: output.entities.len(),
            relations: output.relations.len(),
            chunks: output
                .chunks
                .iter()
                .map(|chunk| ContextChunkResponse {
                    chunk_id: chunk.chunk_id.clone(),
                    reference_id: chunk.reference_id.clone(),
                })
                .collect(),
            references: output
                .references
                .iter()
                .map(|reference| ReferenceResponse {
                    reference_id: reference.reference_id.clone(),
                    file_path: reference.file_path.clone(),
                })
                .collect(),
        })
    } else {
        None
    };

    Ok(QueryResponse {
        as_of: as_of.map(|date| date.to_string()),
        bm25,
        retrieval: Some(retrieval),
        context,
    })
}

async fn chunk(
    State(state): State<AppState>,
    Path((name, id)): Path<(String, String)>,
) -> Result<Json<StoredChunk>, ApiError> {
    let handle = state.handle(&name).await?;
    let workspace = handle.read().await;
    workspace
        .chunk(&id)
        .cloned()
        .map(Json)
        .ok_or_else(|| ApiError::not_found(format!("chunk not found: {id}")))
}

/// Optional date filter for the asset endpoints.
#[derive(Debug, Default, Deserialize)]
struct AssetQuery {
    /// Serve only assets referenced by a document in force on this date.
    as_of: Option<String>,
}

impl AssetQuery {
    fn date(&self) -> Result<Option<Date>, ApiError> {
        match self.as_of.as_deref() {
            Some(text) => Date::parse(text)
                .map(Some)
                .map_err(|error| ApiError::bad_request(error.to_string())),
            None => Ok(None),
        }
    }
}

/// List extracted images without their bytes.
///
/// `?as_of=YYYY-MM-DD` restricts the list to assets whose owner document is in
/// force on that date; without it the workspace-wide list is returned.
async fn list_assets(
    State(state): State<AppState>,
    Path(name): Path<String>,
    Query(query): Query<AssetQuery>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let as_of = query.date()?;
    let handle = state.handle(&name).await?;
    let workspace = handle.read().await;
    let visible = match as_of {
        Some(date) => workspace.visible_assets(date),
        None => workspace.assets().iter().collect(),
    };
    let assets = visible
        .into_iter()
        .map(|asset| {
            serde_json::json!({
                "id": asset.id,
                "mime": asset.mime,
                "file_name": asset.file_name,
                "alt": asset.alt,
                "description": asset.description,
                "description_binding": asset.description_binding,
                "size": asset.size,
                "document_ids": asset.document_ids,
            })
        })
        .collect::<Vec<_>>();
    Ok(Json(serde_json::json!({ "assets": assets })))
}

/// Serve the bytes of one content-addressed image.
///
/// `?as_of=YYYY-MM-DD` answers 404 when no document in force on that date owns
/// the asset, so an edition deleted from the view cannot leak an image.
async fn asset_content(
    State(state): State<AppState>,
    Path((name, id)): Path<(String, String)>,
    Query(query): Query<AssetQuery>,
) -> Result<axum::response::Response, ApiError> {
    if id.len() != 32 || !id.chars().all(|character| character.is_ascii_hexdigit()) {
        return Err(ApiError::not_found(format!("asset not found: {id}")));
    }
    let as_of = query.date()?;
    let handle = state.handle(&name).await?;
    let workspace = handle.read().await;
    let asset = match as_of {
        Some(date) => workspace.visible_asset(&id, date),
        None => workspace.asset(&id),
    }
    .ok_or_else(|| ApiError::not_found(format!("asset not found: {id}")))?;
    // Never serve a non-image inline: a manually written record or a migration
    // must not turn this endpoint into an HTML/script origin.
    if !matches!(
        asset.mime.as_str(),
        "image/png" | "image/jpeg" | "image/gif" | "image/webp" | "image/bmp" | "image/tiff"
    ) {
        return Err(ApiError::unsupported_media(format!(
            "asset {id} has unsupported MIME type {}",
            asset.mime
        )));
    }
    let bytes = workspace
        .asset_bytes(&id)
        .map_err(|error| ApiError::internal(error.to_string()))?;
    let mime = asset.mime.clone();
    let file_name: String = asset
        .file_name
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("image")
        .chars()
        .filter(|character| !character.is_control() && *character != '"')
        .collect();
    let file_name = if file_name.is_empty() {
        "image".to_string()
    } else {
        file_name
    };
    drop(workspace);
    let mut response = axum::body::Body::from(bytes).into_response();
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_str(&mime)
            .unwrap_or_else(|_| HeaderValue::from_static("application/octet-stream")),
    );
    if let Ok(value) = HeaderValue::from_str(&format!("inline; filename=\"{file_name}\"")) {
        headers.insert(header::CONTENT_DISPOSITION, value);
    }
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("private, max-age=31536000, immutable"),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    Ok(response)
}
