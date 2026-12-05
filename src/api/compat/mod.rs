//! Compatible endpoints for the bundled React WebUI.
//!
//! The WebUI speaks the upstream API (`/documents/*`, `/query`, `/graphs`,
//! `/graph/*`) against a single selected workspace. These handlers translate
//! that surface onto the file-backed workspace: documents are listed from
//! `documents.jsonl`, uploads and text insertion run the local pipeline,
//! deletion removes records, queries run hybrid retrieval + context assembly,
//! and the graph view is built from the stored entities and relations.
//!
//! No LLM runs here: extraction is rule-based, embeddings are local feature
//! hashing, and a query returns retrieved context with `llm_generated: false`.

mod documents;
mod graph;
mod multipart;
mod ollama;
mod query;

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::header::{self, VARY};
use axum::http::HeaderMap;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

use super::auth;
use super::{ApiError, AppState};
use crate::api::cache::WorkspaceHandle;
use crate::edition::Date;
use crate::store::Workspace;

// Per-request workspace selection from the `RUSTRAG-WORKSPACE` header.
//
// axum handlers run in one task, so a task-local survives every `.await` in
// the handler while staying invisible to other requests. Outside the
// middleware (unit tests call handlers directly) the lookup falls back to the
// configured default.
tokio::task_local! {
    static REQUEST_WORKSPACE: Option<String>;
}

const WORKSPACE_HEADER: &str = "rustrag-workspace";

/// Workspace selected for the current request, if any.
pub(super) fn selected_workspace() -> Option<String> {
    REQUEST_WORKSPACE.try_with(Clone::clone).ok().flatten()
}

/// Read `RUSTRAG-WORKSPACE`, sanitize it and scope the downstream handler.
pub(super) async fn workspace_header(request: axum::extract::Request, next: Next) -> Response {
    let selection = request
        .headers()
        .get(WORKSPACE_HEADER)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(sanitize_workspace);
    let mut response = REQUEST_WORKSPACE.scope(selection, next.run(request)).await;
    response.headers_mut().append(
        VARY,
        axum::http::HeaderValue::from_static("RUSTRAG-WORKSPACE"),
    );
    response
}

/// The workspace a request names in `RUSTRAG-WORKSPACE`, sanitized.
pub(super) fn requested_workspace(headers: &HeaderMap) -> Option<String> {
    headers
        .get(WORKSPACE_HEADER)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(sanitize_workspace)
}

/// Keep only the characters `validate_name` accepts.
fn sanitize_workspace(value: &str) -> String {
    let mut name: String = value
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    name.truncate(64);
    name
}

/// Routes merged into the main router.
pub(super) fn router() -> axum::Router<AppState> {
    use axum::routing::{delete, get, post};
    axum::Router::new()
        .route("/health", get(health))
        .route("/auth-status", get(auth_status))
        .route("/auth/verify", get(auth_verify))
        .route("/login", post(login))
        .route("/ui/customization", get(customization))
        .route("/documents/paginated", post(documents::documents_paginated))
        .route(
            "/documents/supported_file_types",
            get(documents::supported_file_types),
        )
        .route(
            "/documents/pipeline_status",
            get(documents::pipeline_status),
        )
        .route("/documents/status_counts", get(documents::status_counts))
        .route("/documents/track_status/{id}", get(documents::track_status))
        .route("/documents/scan/status/{id}", get(documents::scan_status))
        .route("/documents/text", post(documents::insert_text))
        .route("/documents/texts", post(documents::insert_texts))
        .route("/documents/scan", post(documents::scan))
        .route(
            "/documents/reprocess_failed",
            post(documents::reprocess_failed),
        )
        .route(
            "/documents/cancel_pipeline",
            post(documents::cancel_pipeline),
        )
        .route(
            "/documents/recovery/force_reset",
            post(documents::force_reset),
        )
        .route(
            "/documents/source_conflicts",
            get(documents::source_conflicts),
        )
        .route(
            "/documents/source_conflicts/repair",
            post(documents::repair_source_conflict),
        )
        .route("/documents/upload", post(documents::upload))
        .route("/documents", delete(documents::clear_documents))
        .route(
            "/documents/delete_document",
            delete(documents::delete_documents),
        )
        .route("/query", post(query::query))
        .route("/query/data", post(query::query_data))
        .route("/query/stream", post(query::query_stream))
        .route("/graphs", get(graph::graphs))
        .route("/graph/label/list", get(graph::labels))
        .route("/graph/label/popular", get(graph::popular_labels))
        .route("/graph/label/search", get(graph::search_labels))
        .route("/graph/entity/exists", get(graph::entity_exists))
        .route("/graph/entity/edit", post(graph::edit_entity))
        .route("/graph/relation/edit", post(graph::edit_relation))
        .route("/graph/entity/create", post(graph::create_entity))
        .route("/graph/relation/create", post(graph::create_relation))
        .route("/graph/entities/merge", post(graph::merge_entities))
        .route("/graph/entity/delete", delete(graph::delete_entity))
        .route("/graph/relation/delete", delete(graph::delete_relation))
        .route("/api/version", get(ollama::version))
        .route("/api/tags", get(ollama::tags))
        .route("/api/ps", get(ollama::ps))
        .route("/api/chat", post(ollama::chat))
        .route("/api/generate", post(ollama::generate))
        .layer(axum::middleware::from_fn(workspace_header))
}

/// Workspace selected for the WebUI compatibility layer.
pub(super) async fn workspace(state: &AppState) -> Result<Arc<WorkspaceHandle>, ApiError> {
    let name = default_name(state)?;
    state.handle(&name).await
}

/// Run `read` on the workspace as of `as_of`.
///
/// A PostgreSQL registry opens a cached read-only view filtered by the indexed
/// edition window, so a query never loads the whole edition history. A file
/// registry has no index to push the date filter into and reuses the cached
/// workspace; retrieval still filters it in memory. The workspace is released
/// before the caller awaits a provider, so no read guard crosses an `.await`.
pub(super) async fn with_workspace<T>(
    state: &AppState,
    as_of: Date,
    read: impl FnOnce(&Workspace) -> Result<T, ApiError>,
) -> Result<T, ApiError> {
    let name = default_name(state)?;
    if state.registry.is_postgres() {
        let view = state.visible_view(&name, as_of).await?;
        return crate::blocking::off_worker(|| read(&view));
    }
    let handle = state.handle(&name).await?;
    let workspace = handle.read().await;
    crate::blocking::off_worker(|| read(&workspace))
}

/// Resolve the workspace for this request.
///
/// The `RUSTRAG-WORKSPACE` selection wins over the configured default; the
/// header middleware has already sanitized it, and `AppState::handle` still
/// validates the name and refuses an unknown workspace.
fn default_name(state: &AppState) -> Result<String, ApiError> {
    if let Some(name) = selected_workspace() {
        return Ok(name);
    }
    state.default_workspace.clone().ok_or_else(|| {
        ApiError::bad_request(
            "no default workspace: start with --workspace DIR or --compat-workspace NAME",
        )
    })
}

pub(super) fn today() -> Date {
    Date::today()
}

pub(super) fn timestamp() -> String {
    format!("{}T00:00:00Z", today())
}

const GUEST_TOKEN: &str =
    "eyJhbGciOiJub25lIiwidHlwIjoiSldUIn0.eyJzdWIiOiJndWVzdCIsInJvbGUiOiJndWVzdCIsImV4cCI6NDEwMjQ0NDgwMH0.";

/// Valid three-part guest JWT returned while authentication is disabled.
pub(super) fn guest_token() -> &'static str {
    GUEST_TOKEN
}

async fn health(State(state): State<AppState>, headers: HeaderMap) -> Json<Value> {
    // `/health` is public: an anonymous caller of a server with a token does
    // not learn its directories and provider addresses, and nobody gets the
    // credentials or query string of a provider URL.
    let reveal = state.auth.is_none() || auth::is_admin(&state, &headers);
    let host = |url: String| {
        if reveal {
            redact_url(&url)
        } else {
            String::new()
        }
    };
    let directory = if reveal {
        state.registry.root().display().to_string()
    } else {
        String::new()
    };
    let workspace = selected_workspace()
        .or_else(|| state.default_workspace.clone())
        .unwrap_or_default();
    let (llm_binding, llm_model) = match &state.llm {
        Some(client) => (client.config().kind.as_str(), client.config().model.clone()),
        None => ("none", "none".to_string()),
    };
    let judge = state.factcheck_judge();
    Json(json!({
        "status": "healthy",
        "working_directory": directory,
        "input_directory": directory,
        "configuration": {
            "llm_binding": llm_binding,
            "llm_binding_host": host(state.llm.as_ref().map(|client| client.config().base_url.clone()).unwrap_or_default()),
            "llm_model": llm_model,
            "judge_binding": judge.map(|client| client.config().kind.as_str()).unwrap_or("none"),
            "judge_model": judge.map(|client| client.config().model.clone()).unwrap_or_else(|| "none".to_string()),
            "judge_binding_host": host(judge.map(|client| client.config().base_url.clone()).unwrap_or_default()),
            "extraction_binding": if state.llm.is_some() { "llm" } else { "rules" },
            "parser_binding": if state.parser.enabled() { state.parser.kind.as_str() } else { "none" },
            "parser_binding_host": host(state.parser.url.clone().unwrap_or_default()),
            "embedding_binding": state.embedder.as_ref().map(|embedder| embedder.config().kind.as_str()).unwrap_or("local-hash"),
            "embedding_binding_host": host(state.embedder.as_ref().map(|embedder| embedder.config().resolved_endpoint()).unwrap_or_default()),
            "embedding_model": state.embedder.as_ref().map(|embedder| embedder.config().model.clone()).unwrap_or_else(|| "rustrag-hash-256".to_string()),
            "kv_storage": "JSON",
            "doc_status_storage": "JSON",
            "graph_storage": "JSON",
            "vector_storage": "SDRV",
            "workspace": workspace,
            "max_graph_nodes": "1000",
            "enable_rerank": state.reranker.is_some(),
            "rerank_binding": state.reranker.as_ref().map(|reranker| reranker.config().kind.as_str()),
            "rerank_model": state.reranker.as_ref().map(|reranker| reranker.config().model.clone()),
            "rerank_binding_host": state.reranker.as_ref().map(|reranker| host(reranker.config().endpoint.clone())),
            "rerank_max_async": 1,
            "rerank_timeout": state.reranker.as_ref().map(|reranker| reranker.config().timeout.as_secs()).unwrap_or(0),
            "min_rerank_score": state.reranker.as_ref().map(|reranker| reranker.config().min_score).unwrap_or(0.0),
            "summary_language": "auto",
            "force_llm_summary_on_merge": false,
            "max_parallel_insert": 1,
            "max_async": 1,
            "llm_timeout": 0,
            "embedding_func_max_async": 1,
            "embedding_batch_num": 1,
            "embedding_timeout": 0,
            "cosine_threshold": 0.2,
            "min_rerank_score": 0.0,
            "related_chunk_number": 5,
            "vlm_process_enable": state.vlm.is_some(),
            "parser_routing": "legacy"
        },
        "core_version": crate::version(),
        "api_version": crate::version(),
        "webui_available": true,
        "api_docs_available": false,
        "auth_mode": if state.auth.is_some() { "enabled" } else { "disabled" },
        "server_mode": "uvicorn",
        "workers": 1,
        "pipeline_busy": false,
        "pipeline_active": false,
        "pipeline_scanning": false,
        "pipeline_destructive_busy": false,
        "pipeline_pending_enqueues": 0
    }))
}

async fn auth_status(State(state): State<AppState>) -> Json<Value> {
    Json(auth::status_body(&state))
}

async fn auth_verify(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if state.auth.is_none() {
        return Json(json!({"status": "ok", "auth_mode": "disabled", "role": "guest"}))
            .into_response();
    }
    match auth::principal(&state, &headers) {
        Some(principal) => Json(json!({
            "status": "ok",
            "auth_mode": "enabled",
            "username": principal.username,
            "role": principal.role.as_str(),
            "access": principal.access
        }))
        .into_response(),
        None => ApiError::unauthorized("Not authenticated").into_response(),
    }
}

/// `url` without user info, query string and fragment.
fn redact_url(url: &str) -> String {
    let url = url.split(['?', '#']).next().unwrap_or_default();
    let Some((scheme, rest)) = url.split_once("://") else {
        return url.to_string();
    };
    let (authority, path) = match rest.find('/') {
        Some(index) => rest.split_at(index),
        None => (rest, ""),
    };
    let host = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host)| host);
    format!("{scheme}://{host}{path}")
}

/// Exchange the API token for a JWT.
///
/// Accepts a JSON body (`password`, `api_key` or `token`) and the OAuth2 form
/// the upstream WebUI posts (`username`/`password`). A valid login also sets an
/// HttpOnly `rustrag_token` cookie, so the bundled bundle works without a
/// frontend change; an invalid one is a 401 without the secret in the body.
async fn login(State(state): State<AppState>, request: Request) -> Response {
    if state.auth.is_none() {
        return auth::login_response(&state, "");
    }
    let address = request
        .extensions()
        .get::<axum::extract::ConnectInfo<std::net::SocketAddr>>()
        .map(|info| info.0);
    let body = match axum::body::to_bytes(request.into_body(), 64 * 1024).await {
        Ok(body) => body,
        Err(_) => return ApiError::bad_request("login body is too large").into_response(),
    };
    let (username, credential) = login_credentials(&body);
    let mut keys = Vec::new();
    if let Some(username) = &username {
        keys.push(format!("user:{}", username.to_lowercase()));
    }
    if let Some(address) = address {
        keys.push(format!("ip:{}", address.ip()));
    }
    if let Err(wait) = state
        .login_limiter
        .acquire(&keys, std::time::Instant::now())
    {
        return too_many_attempts(wait);
    }
    let response = 'attempt: {
        if let Some(username) = &username {
            if username != "api" {
                if let Some(response) = auth::login_user(&state, username, &credential).await {
                    break 'attempt response;
                }
            }
        }
        match credential.is_empty() {
            false => auth::login_response(&state, &credential),
            true => ApiError::unauthorized("credential is required").into_response(),
        }
    };
    if response.status().is_success() {
        state.login_limiter.refund(&keys);
    }
    response
}

fn too_many_attempts(wait: std::time::Duration) -> Response {
    let seconds = wait.as_secs() + 1;
    let mut response = (
        axum::http::StatusCode::TOO_MANY_REQUESTS,
        Json(json!({"error": "too many failed logins; try again later"})),
    )
        .into_response();
    if let Ok(value) = header::HeaderValue::from_str(&seconds.to_string()) {
        response.headers_mut().insert(header::RETRY_AFTER, value);
    }
    response
}

/// Pull the optional username and the password/API key out of a login body.
fn login_credentials(body: &[u8]) -> (Option<String>, String) {
    if let Ok(value) = serde_json::from_slice::<Value>(body) {
        let username = value
            .get("username")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string);
        let credential = ["password", "api_key", "token", "access_token"]
            .iter()
            .filter_map(|key| value.get(*key).and_then(Value::as_str))
            .map(str::trim)
            .find(|value| !value.is_empty())
            .unwrap_or_default()
            .to_string();
        return (username, credential);
    }
    let text = String::from_utf8_lossy(body);
    let mut username = None;
    let mut credential = String::new();
    for pair in text.split('&') {
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        let key = form_decode(key);
        let value = form_decode(value);
        match key.as_str() {
            "password" | "api_key" | "token" if !value.is_empty() => credential = value,
            "username" if !value.is_empty() => username = Some(value),
            _ => {}
        }
    }
    (username, credential)
}

/// Decode one `application/x-www-form-urlencoded` component.
fn form_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'+' => {
                out.push(b' ');
                index += 1;
            }
            b'%' if index + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[index + 1..index + 3]).ok();
                match hex.and_then(|hex| u8::from_str_radix(hex, 16).ok()) {
                    Some(byte) => {
                        out.push(byte);
                        index += 3;
                    }
                    None => {
                        out.push(bytes[index]);
                        index += 1;
                    }
                }
            }
            byte => {
                out.push(byte);
                index += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

async fn customization() -> Json<Value> {
    Json(json!({
        "customized": false,
        "brand": {
            "title": "RustRAG",
            "description": "RustRAG core in Safe Rust",
            "logo_url": null,
            "logo_alt": "RustRAG"
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_urls_lose_credentials_and_query() {
        assert_eq!(
            redact_url("https://user:secret@llm.example:8443/v1?key=abc#x"),
            "https://llm.example:8443/v1"
        );
        assert_eq!(redact_url("http://embed:8000/v1"), "http://embed:8000/v1");
        assert_eq!(redact_url("http://a@b"), "http://b");
        assert_eq!(redact_url(""), "");
    }

    #[test]
    fn an_empty_credential_does_not_hide_the_next_one() {
        let (_, credential) = login_credentials(br#"{"password": " ", "api_key": "k"}"#);
        assert_eq!(credential, "k");
    }
}
