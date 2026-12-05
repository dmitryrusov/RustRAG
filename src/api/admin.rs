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
use super::users::{validate_grants, Grant, Role, SharedUsers, UserStore};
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
    let admin = principal.role == Role::Admin;
    let settings = state
        .settings
        .read()
        .map_err(|_| ApiError::internal("settings lock is poisoned"))?
        .get()
        .clone();
    // The user list and the file paths are for admins only.
    let users = if admin {
        state
            .users
            .read()
            .map_err(|_| ApiError::internal("users lock is poisoned"))?
            .list()
    } else {
        Vec::new()
    };
    Ok(Json(json!({
        "settings": settings,
        "principal": { "username": principal.username, "role": principal.role.as_str() },
        "server": server_info(&state, admin),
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
    #[serde(default)]
    pub access: Vec<Grant>,
}

/// Update a user (password and/or disabled flag); admin only.
#[derive(Debug, Deserialize)]
pub(super) struct UpdateUser {
    #[serde(default)]
    pub password: Option<String>,
    #[serde(default)]
    pub disabled: Option<bool>,
    #[serde(default)]
    pub access: Option<Vec<Grant>>,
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
    super::users::validate_username(&request.username)
        .map_err(|error| ApiError::bad_request(error.to_string()))?;
    let access = validate_grants(request.access)
        .map_err(|error| ApiError::bad_request(error.to_string()))?;
    let hash = super::users::hash_blocking(request.password)
        .await
        .map_err(|error| ApiError::bad_request(error.to_string()))?;
    let mut store = state
        .users
        .write()
        .map_err(|_| ApiError::internal("users lock is poisoned"))?;
    store
        .create_hashed(&request.username, hash, role, access)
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
    let hash = match request.password.clone() {
        Some(password) => Some(
            super::users::hash_blocking(password)
                .await
                .map_err(|error| ApiError::bad_request(error.to_string()))?,
        ),
        None => None,
    };
    let access = match request.access.clone() {
        Some(access) => Some(
            validate_grants(access).map_err(|error| ApiError::bad_request(error.to_string()))?,
        ),
        None => None,
    };
    let mut store = state
        .users
        .write()
        .map_err(|_| ApiError::internal("users lock is poisoned"))?;
    let mut found = false;
    if let Some(access) = access {
        found |= store
            .set_access(&username, access)
            .map_err(|error| ApiError::bad_request(error.to_string()))?;
    }
    if let Some(hash) = hash {
        found |= store
            .set_password_hash(&username, hash)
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

/// Hidden directory of the server's own files inside the data directory.
///
/// A scan of the input directory skips hidden directories, so the password
/// hashes in `users.json` never reach the index.
pub(crate) const SERVER_DIR: &str = ".rustrag";

/// Build the shared stores for a data directory.
pub(super) fn shared(data_dir: &std::path::Path) -> (super::settings::SharedSettings, SharedUsers) {
    let settings = super::settings::SettingsStore::load(server_file(data_dir, "settings.json"));
    let users = UserStore::load(server_file(data_dir, "users.json"));
    (
        Arc::new(std::sync::RwLock::new(settings)),
        Arc::new(std::sync::RwLock::new(users)),
    )
}

fn server_info(state: &AppState, admin: bool) -> Value {
    let auth = state.auth.is_some();
    let mut info = json!({
        "version": crate::version(),
        "auth_configured": auth,
        "ldap_enabled": state.ldap.is_some(),
        "workspaces": state.registry.list().map(|list| list.len()).unwrap_or(0),
    });
    if admin {
        info["users"] = json!(state
            .users
            .read()
            .map(|store| store.list().len())
            .unwrap_or(0));
        info["ldap_url"] = json!(state.ldap.as_ref().map(|ldap| ldap.url().to_string()));
        info["settings_path"] = json!(state
            .settings
            .read()
            .ok()
            .map(|store| store.path().display().to_string()));
        info["users_path"] = json!(state
            .users
            .read()
            .ok()
            .map(|store| store.path().display().to_string()));
    }
    info
}

/// Path of a server file, moving it from the data directory root where
/// versions before 0.65.1 kept it.
///
/// When the move fails (a read-only mount) the old location is kept.
fn server_file(data_dir: &std::path::Path, name: &str) -> std::path::PathBuf {
    let path = data_dir.join(SERVER_DIR).join(name);
    let legacy = data_dir.join(name);
    if path.exists() || !legacy.is_file() {
        return path;
    }
    let moved = std::fs::create_dir_all(data_dir.join(SERVER_DIR))
        .and_then(|()| std::fs::rename(&legacy, &path));
    match moved {
        Ok(()) => path,
        Err(error) => {
            eprintln!(
                "rustrag: cannot move {} to {}: {error}",
                legacy.display(),
                path.display()
            );
            legacy
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_files_move_into_the_hidden_directory() {
        let root = std::env::temp_dir().join(format!(
            "rustrag-admin-move-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("users.json"), r#"{"users":[]}"#).unwrap();

        let (settings, users) = shared(&root);
        assert_eq!(
            users.read().unwrap().path(),
            root.join(SERVER_DIR).join("users.json")
        );
        assert!(!root.join("users.json").exists());
        assert!(root.join(SERVER_DIR).join("users.json").is_file());
        assert_eq!(
            settings.read().unwrap().path(),
            root.join(SERVER_DIR).join("settings.json")
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
