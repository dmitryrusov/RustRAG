//! Admin page: server settings and user management.
//!
//! The page is a single static document served from the binary; the data
//! endpoints behind it require an admin session. Settings apply to every
//! workspace, users are stored next to them in the data directory.

use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::HeaderMap;
use axum::response::Html;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use super::settings::Settings;
use super::users::{Role, SharedUsers, UserStore};
use super::{ApiError, AppState};

/// The whole page: markup, styles and script in one document.
const PAGE: &str = include_str!("admin.html");

/// Serve the admin page.
pub(super) async fn page() -> Html<&'static str> {
    Html(PAGE)
}

/// Body of a settings update.
#[derive(Debug, Deserialize)]
pub(super) struct SettingsUpdate {
    pub query: super::settings::QueryDefaults,
}

/// Current settings plus read-only server information.
pub(super) async fn get_settings(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let principal = super::auth::require_principal(&state, &headers)?;
    let settings = state
        .settings
        .read()
        .map_err(|_| ApiError::internal("settings lock is poisoned"))?
        .get()
        .clone();
    let users = state
        .users
        .read()
        .map_err(|_| ApiError::internal("users lock is poisoned"))?
        .list();
    Ok(Json(json!({
        "settings": settings,
        "principal": { "username": principal.username, "role": principal.role.as_str() },
        "server": server_info(&state),
        "users": users,
    })))
}

/// Replace the settings; admin only.
pub(super) async fn put_settings(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(update): Json<SettingsUpdate>,
) -> Result<Json<Value>, ApiError> {
    super::auth::require_admin(&state, &headers)?;
    let settings = Settings {
        query: update.query,
    };
    let mut store = state
        .settings
        .write()
        .map_err(|_| ApiError::internal("settings lock is poisoned"))?;
    store
        .update(settings.clone())
        .map_err(|error| ApiError::bad_request(error.to_string()))?;
    Ok(Json(json!({ "settings": settings })))
}

/// Create a user; admin only.
#[derive(Debug, Deserialize)]
pub(super) struct CreateUser {
    pub username: String,
    pub password: String,
    pub role: String,
}

/// Update a user (password and/or disabled flag); admin only.
#[derive(Debug, Deserialize)]
pub(super) struct UpdateUser {
    #[serde(default)]
    pub password: Option<String>,
    #[serde(default)]
    pub disabled: Option<bool>,
}

/// List users; admin only.
pub(super) async fn list_users(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    super::auth::require_admin(&state, &headers)?;
    let store = state
        .users
        .read()
        .map_err(|_| ApiError::internal("users lock is poisoned"))?;
    Ok(Json(json!({ "users": store.list() })))
}

/// Add a user; admin only.
pub(super) async fn create_user(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<CreateUser>,
) -> Result<Json<Value>, ApiError> {
    super::auth::require_admin(&state, &headers)?;
    let role = Role::parse(&request.role)
        .ok_or_else(|| ApiError::bad_request("role must be admin or viewer"))?;
    let mut store = state
        .users
        .write()
        .map_err(|_| ApiError::internal("users lock is poisoned"))?;
    store
        .create(&request.username, &request.password, role)
        .map_err(|error| ApiError::bad_request(error.to_string()))?;
    Ok(Json(json!({ "users": store.list() })))
}

/// Change a user's password or enabled flag; admin only.
pub(super) async fn update_user(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(username): Path<String>,
    Json(request): Json<UpdateUser>,
) -> Result<Json<Value>, ApiError> {
    super::auth::require_admin(&state, &headers)?;
    let mut store = state
        .users
        .write()
        .map_err(|_| ApiError::internal("users lock is poisoned"))?;
    let mut found = false;
    if let Some(password) = &request.password {
        found |= store
            .set_password(&username, password)
            .map_err(|error| ApiError::bad_request(error.to_string()))?;
    }
    if let Some(disabled) = request.disabled {
        found |= store
            .set_disabled(&username, disabled)
            .map_err(|error| ApiError::bad_request(error.to_string()))?;
    }
    if !found {
        return Err(ApiError::not_found(format!("user not found: {username}")));
    }
    Ok(Json(json!({ "users": store.list() })))
}

/// Remove a user; admin only.
pub(super) async fn delete_user(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(username): Path<String>,
) -> Result<Json<Value>, ApiError> {
    super::auth::require_admin(&state, &headers)?;
    let mut store = state
        .users
        .write()
        .map_err(|_| ApiError::internal("users lock is poisoned"))?;
    if store
        .delete(&username)
        .map_err(|error| ApiError::internal(error.to_string()))?
    {
        Ok(Json(json!({ "users": store.list() })))
    } else {
        Err(ApiError::not_found(format!("user not found: {username}")))
    }
}

/// Build the shared stores for a data directory.
pub(super) fn shared(data_dir: &std::path::Path) -> (super::settings::SharedSettings, SharedUsers) {
    let settings = super::settings::SettingsStore::load(data_dir.join("settings.json"));
    let users = UserStore::load(data_dir.join("users.json"));
    (
        Arc::new(std::sync::RwLock::new(settings)),
        Arc::new(std::sync::RwLock::new(users)),
    )
}

fn server_info(state: &AppState) -> Value {
    let auth = state.auth.is_some();
    json!({
        "version": crate::version(),
        "auth_configured": auth,
        "users": state.users.read().map(|store| store.list().len()).unwrap_or(0),
        "workspaces": state.registry.list().map(|list| list.len()).unwrap_or(0),
        "settings_path": state.settings.read().ok().map(|store| store.path().display().to_string()),
        "users_path": state.users.read().ok().map(|store| store.path().display().to_string()),
    })
}
