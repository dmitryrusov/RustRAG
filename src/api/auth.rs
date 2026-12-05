//! Optional bearer-token authentication for the HTTP server.
//!
//! A token is enabled by `RUSTRAG_API_TOKEN` or `RUSTRAG_API_TOKEN_FILE` (the first
//! non-empty line). With no token the server keeps the old behaviour: every
//! endpoint is open and `/auth-status` reports `auth_mode: "disabled"` with the
//! upstream guest token, so the bundled WebUI works without a login.
//!
//! With a token configured, all data endpoints require
//! `Authorization: Bearer <token>`, `X-API-Key: <token>` or the `rustrag_token`
//! cookie. `POST /login` exchanges the token for an HS256 JWT (the WebUI's
//! expected three-part token) and sets the cookie, so a browser session works
//! without a frontend rebuild. Liveness and the static UI stay public:
//! `/health`, `/auth-status`, `/login`, `/`, `/workspace`, `/webui`, `/assets`,
//! `/favicon.png` and `/simple`. Everything else, including `/workspaces` and
//! the compat endpoints, is protected.
//!
//! The token is never logged and never appears in a response: the login answer
//! contains a derived JWT, not the secret. JWT validation is a signed
//! HMAC-SHA256 check with an expiry, and every comparison is constant time.
//!
//! A JWT of a named user is checked against the user list on every request: a
//! disabled or deleted user gets 401, and a `viewer` may only read and query
//! (anything else is 403). Without a token the admin endpoints (`PUT /settings`,
//! `/admin/users`) are closed, since anyone who can reach the port would be
//! the admin.
//!
//! A browser request that changes something is refused when its `Origin` is
//! another site, so a page on the internet cannot post to a server on
//! `127.0.0.1`. Other origins are allowed by `RUSTRAG_CORS_ORIGINS`.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use hmac::{Hmac, Mac};
use serde_json::{json, Value};
use sha2::Sha256;

use super::{ApiError, AppState};
use crate::api::ldap::LdapFailure;
use crate::api::users::{best_grant, Action, Grant, Role, Source};
use crate::error::Error;

/// Environment variable holding the server token.
pub(crate) const TOKEN_ENV: &str = "RUSTRAG_API_TOKEN";
/// Environment variable naming a file whose first line is the server token.
pub(crate) const TOKEN_FILE_ENV: &str = "RUSTRAG_API_TOKEN_FILE";
/// Cookie used to carry the JWT for the browser WebUI.
const COOKIE: &str = "rustrag_token";
/// Lifetime of one issued JWT.
const TOKEN_TTL_SECONDS: u64 = 8 * 60 * 60;
/// Minimum accepted token length; shorter values are refused at startup.
const MIN_TOKEN_LENGTH: usize = 16;

/// A configured server token with its JWT helpers.
#[derive(Clone)]
pub(crate) struct AuthConfig {
    token: Arc<str>,
}

impl std::fmt::Debug for AuthConfig {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AuthConfig")
            .field("token", &"***")
            .finish()
    }
}

impl AuthConfig {
    /// Build a configuration, refusing a token that is too short.
    pub(crate) fn new(token: &str) -> Result<Self, Error> {
        let token = token.trim();
        if token.len() < MIN_TOKEN_LENGTH {
            return Err(Error::Message(format!(
                "{TOKEN_ENV} must be at least {MIN_TOKEN_LENGTH} characters"
            )));
        }
        Ok(Self {
            token: Arc::from(token),
        })
    }

    /// Whether `candidate` is exactly the configured token.
    fn matches(&self, candidate: &str) -> bool {
        constant_time_eq(candidate.as_bytes(), self.token.as_bytes())
    }

    /// Issue a signed JWT valid from `now` for [`TOKEN_TTL_SECONDS`].
    fn issue(&self, now: u64) -> String {
        let header = URL_SAFE_NO_PAD.encode(br#"{"alg":"HS256","typ":"JWT"}"#);
        let payload = URL_SAFE_NO_PAD.encode(
            format!(
                r#"{{"sub":"api","role":"admin","iat":{now},"exp":{}}}"#,
                now.saturating_add(TOKEN_TTL_SECONDS)
            )
            .as_bytes(),
        );
        let signing_input = format!("{header}.{payload}");
        let signature = self.sign(signing_input.as_bytes());
        format!("{signing_input}.{}", URL_SAFE_NO_PAD.encode(signature))
    }

    /// HMAC-SHA256 over `data` with the token as the key.
    fn sign(&self, data: &[u8]) -> Vec<u8> {
        let mut mac = Hmac::<Sha256>::new_from_slice(self.token.as_bytes())
            .expect("HMAC accepts keys of any length");
        mac.update(data);
        mac.finalize().into_bytes().to_vec()
    }

    /// Accept the raw token or a valid, unexpired JWT signed with it.
    #[cfg(test)]
    fn accepts(&self, candidate: &str, now: u64) -> bool {
        if self.matches(candidate) {
            return true;
        }
        self.verify_jwt(candidate, now)
    }

    /// Verify the signature and expiry of a JWT.
    #[cfg(test)]
    fn verify_jwt(&self, token: &str, now: u64) -> bool {
        let mut parts = token.split('.');
        let (Some(header), Some(payload), Some(signature), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return false;
        };
        let signing_input = format!("{header}.{payload}");
        let Ok(signature) = URL_SAFE_NO_PAD.decode(signature) else {
            return false;
        };
        if !constant_time_eq(&signature, &self.sign(signing_input.as_bytes())) {
            return false;
        }
        let Ok(decoded) = URL_SAFE_NO_PAD.decode(payload) else {
            return false;
        };
        let Ok(claims) = serde_json::from_slice::<Value>(&decoded) else {
            return false;
        };
        let Some(expiry) = claims.get("exp").and_then(Value::as_u64) else {
            return false;
        };
        expiry > now
    }
}

/// Read the token from `RUSTRAG_API_TOKEN` or `RUSTRAG_API_TOKEN_FILE`.
///
/// Both empty or unset disables authentication, which keeps the previous
/// behaviour for existing deployments. An empty `RUSTRAG_API_TOKEN` falls back
/// to the file, so a compose file can pass both through.
pub(crate) fn token_from_env() -> Result<Option<String>, Error> {
    if let Ok(token) = std::env::var(TOKEN_ENV) {
        let token = token.trim();
        if !token.is_empty() {
            return Ok(Some(token.to_string()));
        }
    }
    let Ok(path) = std::env::var(TOKEN_FILE_ENV) else {
        return Ok(None);
    };
    let path = path.trim();
    if path.is_empty() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(path)
        .map_err(|error| Error::Message(format!("cannot read {TOKEN_FILE_ENV} {path}: {error}")))?;
    match text.lines().map(str::trim).find(|line| !line.is_empty()) {
        Some(token) => Ok(Some(token.to_string())),
        None => Err(Error::Message(format!(
            "{TOKEN_FILE_ENV} {path} has no non-empty line"
        ))),
    }
}

/// Middleware enforcing the configured token and the caller's role.
pub(super) async fn require_token(
    State(state): State<AppState>,
    request: Request,
    next: Next,
) -> Response {
    let (method, path) = (request.method(), request.uri().path());
    if !is_safe(method) && is_cross_site(request.headers(), &state.origins) {
        return forbidden("cross-site request refused; allow the origin in RUSTRAG_CORS_ORIGINS");
    }
    if state.auth.is_none() || is_public(path) {
        return next.run(request).await;
    }
    let Some(principal) = principal(&state, request.headers()) else {
        return unauthorized();
    };
    let default = state.default_workspace.as_deref();
    if let Err(message) = authorize(default, &principal, method, path, request.headers()) {
        return forbidden(&message);
    }
    next.run(request).await
}

/// What a request needs from the account that makes it.
#[derive(Debug, PartialEq, Eq)]
enum Need {
    /// Any signed-in account.
    Anywhere,
    /// An administrator.
    Admin,
    /// The workspace list: the handler keeps what the account may read.
    Listing,
    /// An action on a workspace; `None` is the default one.
    Workspace(Option<String>, Action),
    /// A request the workspace rules do not describe.
    Unknown,
}

/// Decide whether `principal` may make the request.
///
/// An admin may do anything. An account without workspace rules keeps what its
/// role gave it (a viewer reads and queries everywhere). An account with rules
/// is held to them: the request is sorted into create, read, update or delete
/// of one workspace, and the most specific rule for that workspace decides.
fn authorize(
    default: Option<&str>,
    principal: &Principal,
    method: &Method,
    path: &str,
    headers: &HeaderMap,
) -> Result<(), String> {
    if principal.role == Role::Admin {
        return Ok(());
    }
    if principal.access.is_empty() {
        return if is_read(method, path) {
            Ok(())
        } else {
            Err("admin role required".to_string())
        };
    }
    match classify(method, path, headers, default) {
        Need::Anywhere | Need::Listing => Ok(()),
        Need::Admin => Err("admin role required".to_string()),
        Need::Unknown => {
            Err("this request is not open to an account with workspace rules".to_string())
        }
        Need::Workspace(name, action) => {
            let name = name.unwrap_or_default();
            if best_grant(&principal.access, &name).is_some_and(|grant| grant.allows(action)) {
                Ok(())
            } else {
                Err(format!(
                    "no {} access to workspace {}",
                    action.as_str(),
                    if name.is_empty() { "(default)" } else { &name }
                ))
            }
        }
    }
}

/// Sort a request into what it needs. The compatibility endpoints work on the
/// workspace of the `RUSTRAG-WORKSPACE` header, else the default one.
fn classify(method: &Method, path: &str, headers: &HeaderMap, default: Option<&str>) -> Need {
    let segments: Vec<&str> = path.trim_matches('/').split('/').collect();
    let get = *method == Method::GET;
    let post = *method == Method::POST;
    let delete = *method == Method::DELETE;
    let scoped = |action: Action| {
        let name =
            super::compat::requested_workspace(headers).or_else(|| default.map(str::to_string));
        Need::Workspace(name, action)
    };
    match segments.as_slice() {
        ["workspaces"] if get => Need::Listing,
        ["workspaces", name] if get => Need::Workspace(Some((*name).to_string()), Action::Read),
        ["workspaces", name] if post => Need::Workspace(Some((*name).to_string()), Action::Create),
        ["workspaces", name, rest @ ..] => {
            let name = Some((*name).to_string());
            match rest {
                ["index" | "chunks" | "records"] if post => Need::Workspace(name, Action::Create),
                ["save" | "close"] if post => Need::Workspace(name, Action::Update),
                ["query"] if post => Need::Workspace(name, Action::Read),
                ["chunks", _] | ["assets"] | ["assets", _] if get => {
                    Need::Workspace(name, Action::Read)
                }
                _ => Need::Unknown,
            }
        }
        ["settings", ..] | ["admin", ..] => Need::Admin,
        ["auth", "verify"]
        | ["ui", "customization"]
        | ["api", "version" | "tags" | "ps"]
        | ["documents", "supported_file_types"]
            if get =>
        {
            Need::Anywhere
        }
        ["documents", "pipeline_status" | "status_counts" | "source_conflicts"]
        | ["documents", "track_status", _]
        | ["documents", "scan", "status", _]
        | ["graphs"]
        | ["graph", "label", _]
        | ["graph", "entity", "exists"]
            if get =>
        {
            scoped(Action::Read)
        }
        ["documents", "paginated"]
        | ["query"]
        | ["query", "data" | "stream"]
        | ["api", "chat" | "generate"]
            if post =>
        {
            scoped(Action::Read)
        }
        ["documents", "text" | "texts" | "scan" | "upload"]
        | ["graph", "entity" | "relation", "create"]
            if post =>
        {
            scoped(Action::Create)
        }
        ["documents", "reprocess_failed" | "cancel_pipeline"]
        | ["documents", "recovery", "force_reset"]
        | ["documents", "source_conflicts", "repair"]
        | ["graph", "entity" | "relation", "edit"]
        | ["graph", "entities", "merge"]
            if post =>
        {
            scoped(Action::Update)
        }
        ["documents"]
        | ["documents", "delete_document"]
        | ["graph", "entity" | "relation", "delete"]
            if delete =>
        {
            scoped(Action::Delete)
        }
        _ => Need::Unknown,
    }
}

/// Whether the account may read `workspace`: its rules, or the role when it has none.
pub(super) fn may_read(state: &AppState, headers: &HeaderMap, workspace: &str) -> bool {
    if state.auth.is_none() {
        return true;
    }
    match principal(state, headers) {
        None => false,
        Some(principal) if principal.role == Role::Admin || principal.access.is_empty() => true,
        Some(principal) => best_grant(&principal.access, workspace).is_some_and(|grant| grant.read),
    }
}

/// Methods that do not change anything.
fn is_safe(method: &Method) -> bool {
    matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS)
}

/// Requests a `viewer` may make: reads and queries.
fn is_read(method: &Method, path: &str) -> bool {
    if is_safe(method) {
        return true;
    }
    if *method != Method::POST {
        return false;
    }
    let segments: Vec<&str> = path.trim_matches('/').split('/').collect();
    matches!(
        segments.as_slice(),
        ["query"]
            | ["query", "data" | "stream"]
            | ["api", "chat" | "generate"]
            | ["documents", "paginated"]
            | ["workspaces", _, "query"]
            | ["login"]
    )
}

/// Origins allowed besides the server's own (`RUSTRAG_CORS_ORIGINS`).
pub(crate) const ORIGINS_ENV: &str = "RUSTRAG_CORS_ORIGINS";

/// Comma-separated origins from `RUSTRAG_CORS_ORIGINS`; `*` allows any.
pub(crate) fn origins_from_env() -> Vec<String> {
    std::env::var(ORIGINS_ENV)
        .map(|value| parse_origins(&value))
        .unwrap_or_default()
}

fn parse_origins(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(|origin| origin.trim().trim_end_matches('/').to_ascii_lowercase())
        .filter(|origin| !origin.is_empty())
        .collect()
}

/// True when a browser sent the request from another site.
///
/// A request without `Origin` comes from a non-browser client or a same-origin
/// navigation. The server's own origin is the `Host` (or `X-Forwarded-Host`
/// behind a proxy) of the request.
fn is_cross_site(headers: &HeaderMap, allowed: &[String]) -> bool {
    let Some(origin) = headers
        .get(header::ORIGIN)
        .and_then(|value| value.to_str().ok())
    else {
        return false;
    };
    let origin = origin.trim().trim_end_matches('/').to_ascii_lowercase();
    if allowed
        .iter()
        .any(|allowed| allowed == "*" || *allowed == origin)
    {
        return false;
    }
    let Some(authority) = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"))
    else {
        return true;
    };
    let own = [header::HOST.as_str(), "x-forwarded-host"]
        .into_iter()
        .filter_map(|name| headers.get(name).and_then(|value| value.to_str().ok()))
        .flat_map(|value| value.split(','))
        .map(|host| host.trim().to_ascii_lowercase());
    !own.into_iter().any(|host| host == authority)
}

fn forbidden(message: &str) -> Response {
    (
        StatusCode::FORBIDDEN,
        Json(json!({"detail": message, "status": "error"})),
    )
        .into_response()
}

/// Paths that stay reachable without a token.
fn is_public(path: &str) -> bool {
    matches!(
        path,
        "/" | "/health"
            | "/auth-status"
            | "/login"
            | "/simple"
            | "/admin"
            | "/admin/"
            | "/workspace"
            | "/workspace/"
            | "/webui"
            | "/webui/"
            | "/favicon.png"
    ) || path.starts_with("/assets/")
        || path.starts_with("/webui/")
}

/// Every credential a request may carry, in priority order.
fn candidates(headers: &HeaderMap) -> Vec<String> {
    let mut values = Vec::new();
    if let Some(value) = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
    {
        let value = value.trim();
        if let Some(token) = value
            .strip_prefix("Bearer ")
            .or_else(|| value.strip_prefix("bearer "))
        {
            values.push(token.trim().to_string());
        } else {
            values.push(value.to_string());
        }
    }
    if let Some(value) = headers
        .get("x-api-key")
        .and_then(|value| value.to_str().ok())
    {
        values.push(value.trim().to_string());
    }
    if let Some(value) = headers
        .get(header::COOKIE)
        .and_then(|value| value.to_str().ok())
    {
        for part in value.split(';') {
            if let Some(token) = part.trim().strip_prefix(&format!("{COOKIE}=")) {
                values.push(token.trim().to_string());
            }
        }
    }
    values.retain(|value| !value.is_empty());
    values
}

fn unauthorized() -> Response {
    let mut response = (
        StatusCode::UNAUTHORIZED,
        Json(json!({"detail": "Not authenticated", "status": "error"})),
    )
        .into_response();
    response.headers_mut().insert(
        header::WWW_AUTHENTICATE,
        header::HeaderValue::from_static("Bearer"),
    );
    response
}

/// Current Unix time in seconds.
pub(super) fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

/// Constant-time equality for two byte strings.
fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut difference = 0u8;
    for (a, b) in left.iter().zip(right) {
        difference |= a ^ b;
    }
    difference == 0
}

/// `/auth-status` answer for the configured mode.
pub(super) fn status_body(state: &AppState) -> Value {
    let enabled = state.auth.is_some();
    json!({
        "auth_configured": enabled,
        "api_key_configured": enabled,
        "access_token": if enabled { Value::Null } else { json!(super::compat::guest_token()) },
        "token_type": "bearer",
        "auth_mode": if enabled { "enabled" } else { "disabled" },
        "ldap_enabled": state.ldap.is_some(),
        "core_version": crate::version(),
        "api_version": crate::version(),
        "webui_title": "RustRAG",
        "webui_description": "RustRAG core in Safe Rust"
    })
}

/// Who a request is authenticated as.
#[derive(Clone, Debug)]
pub(crate) struct Principal {
    /// Login name (`api` for the legacy token, `guest` when auth is off).
    pub username: String,
    /// Effective role.
    pub role: crate::api::users::Role,
    /// Workspace rules of the account; empty keeps the access of the role.
    pub access: Vec<Grant>,
}

impl AuthConfig {
    /// Issue a JWT for a named user with a role.
    fn issue_for(&self, username: &str, role: crate::api::users::Role, now: u64) -> String {
        let header = URL_SAFE_NO_PAD.encode(br#"{"alg":"HS256","typ":"JWT"}"#);
        let payload = URL_SAFE_NO_PAD.encode(
            format!(
                r#"{{"sub":{},"role":"{}","iat":{now},"exp":{}}}"#,
                serde_json::to_string(username).unwrap_or_else(|_| "\"\"".to_string()),
                role.as_str(),
                now.saturating_add(TOKEN_TTL_SECONDS)
            )
            .as_bytes(),
        );
        let signing_input = format!("{header}.{payload}");
        let signature = self.sign(signing_input.as_bytes());
        format!("{signing_input}.{}", URL_SAFE_NO_PAD.encode(signature))
    }

    /// Verify a JWT and return its subject and role.
    fn claims(&self, token: &str, now: u64) -> Option<(String, crate::api::users::Role)> {
        let mut parts = token.split('.');
        let (Some(header), Some(payload), Some(signature), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return None;
        };
        let signing_input = format!("{header}.{payload}");
        let signature = URL_SAFE_NO_PAD.decode(signature).ok()?;
        if !constant_time_eq(&signature, &self.sign(signing_input.as_bytes())) {
            return None;
        }
        let decoded = URL_SAFE_NO_PAD.decode(payload).ok()?;
        let claims = serde_json::from_slice::<Value>(&decoded).ok()?;
        if claims.get("exp").and_then(Value::as_u64)? <= now {
            return None;
        }
        let subject = claims.get("sub").and_then(Value::as_str)?.to_string();
        let role = claims
            .get("role")
            .and_then(Value::as_str)
            .and_then(Role::parse)?;
        Some((subject, role))
    }
}

/// The authenticated principal of a request, if any.
///
/// The legacy token is the `api` admin. A user JWT is re-checked against the
/// user list on every request, so disabling a user ends their sessions.
pub(super) fn principal(state: &AppState, headers: &HeaderMap) -> Option<Principal> {
    let auth = state.auth.as_deref()?;
    let now = unix_now();
    for candidate in candidates(headers) {
        if auth.matches(&candidate) {
            return Some(Principal {
                username: "api".to_string(),
                role: Role::Admin,
                access: Vec::new(),
            });
        }
        if let Some((subject, _role)) = auth.claims(&candidate, now) {
            if subject == "api" {
                return Some(Principal {
                    username: "api".to_string(),
                    role: Role::Admin,
                    access: Vec::new(),
                });
            }
            let users = state.users.read().ok()?;
            let (current, access) = users.session_of(&subject)?;
            return Some(Principal {
                username: subject,
                role: current,
                access,
            });
        }
    }
    None
}

/// Require a valid session.
///
/// With authentication disabled the caller is an anonymous `guest` viewer:
/// whoever can reach the port may read and index, but not manage the server.
pub(super) fn require_principal(
    state: &AppState,
    headers: &HeaderMap,
) -> Result<Principal, ApiError> {
    if state.auth.is_none() {
        return Ok(Principal {
            username: "guest".to_string(),
            role: Role::Viewer,
            access: Vec::new(),
        });
    }
    principal(state, headers).ok_or_else(|| ApiError::unauthorized("Not authenticated"))
}

/// Require an admin session; refused while authentication is disabled.
pub(super) fn require_admin(state: &AppState, headers: &HeaderMap) -> Result<Principal, ApiError> {
    if state.auth.is_none() {
        return Err(ApiError::forbidden(
            "server administration needs RUSTRAG_API_TOKEN or RUSTRAG_API_TOKEN_FILE",
        ));
    }
    let principal = require_principal(state, headers)?;
    if principal.role == Role::Admin {
        Ok(principal)
    } else {
        Err(ApiError::forbidden("admin role required"))
    }
}

/// Whether the request is from an admin of a server with authentication on.
pub(super) fn is_admin(state: &AppState, headers: &HeaderMap) -> bool {
    state.auth.is_some()
        && principal(state, headers).is_some_and(|principal| principal.role == Role::Admin)
}

/// Password hashes computed at the same time by logins.
static HASH_SLOTS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(2);

/// Directory sign-ins running at the same time.
static DIRECTORY_SLOTS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(8);

/// Log in a named user. `None` when the name or password does not match.
///
/// A local account is checked against its hash. A name the list does not know,
/// or one that came from the directory, is checked there when LDAP is set up.
/// A local account is never handed to the directory, so the directory cannot
/// take over a name an administrator made.
pub(super) async fn login_user(
    state: &AppState,
    username: &str,
    password: &str,
) -> Option<Response> {
    let auth = state.auth.as_deref()?;
    let known = state.users.read().ok()?.lookup(username);
    match (known, state.ldap.as_deref()) {
        (Some((Source::Local, _)), _) | (None, None) => {
            local_login(state, auth, username, password).await
        }
        (Some((Source::Ldap, true)), _) | (Some((Source::Ldap, false)), None) => None,
        (Some((Source::Ldap, false)) | None, Some(ldap)) => {
            directory_login(state, auth, ldap, username, password).await
        }
    }
}

async fn local_login(
    state: &AppState,
    auth: &AuthConfig,
    username: &str,
    password: &str,
) -> Option<Response> {
    let (role, hash) = {
        let users = state.users.read().ok()?;
        users.login_material(username)
    };
    // The hash costs ~100 ms of CPU: it runs on the blocking pool, a few at a
    // time, so parallel guesses cannot starve the request workers.
    let _slot = HASH_SLOTS.acquire().await.ok()?;
    let password = password.to_string();
    let verified =
        tokio::task::spawn_blocking(move || crate::api::users::verify_password(&password, &hash))
            .await
            .ok()?;
    let role = role.filter(|_| verified)?;
    Some(session_response(auth, username, role))
}

async fn directory_login(
    state: &AppState,
    auth: &AuthConfig,
    ldap: &crate::api::ldap::LdapConfig,
    username: &str,
    password: &str,
) -> Option<Response> {
    let _slot = DIRECTORY_SLOTS.acquire().await.ok()?;
    match ldap.authenticate(username, password).await {
        Ok(user) => {
            let allowed = state
                .users
                .write()
                .ok()?
                .upsert_directory_user(&user.username, user.role, user.access.clone())
                .unwrap_or(false);
            allowed.then(|| session_response(auth, &user.username, user.role))
        }
        Err(LdapFailure::Rejected) => None,
        Err(LdapFailure::Unavailable(reason)) => {
            eprintln!("rustrag: LDAP sign-in failed: {reason}");
            Some(
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({
                        "detail": "The directory is not available; try again later",
                        "status": "error"
                    })),
                )
                    .into_response(),
            )
        }
    }
}

/// The answer to a successful sign-in: a JWT in the body and in the cookie.
fn session_response(auth: &AuthConfig, username: &str, role: Role) -> Response {
    let now = unix_now();
    let token = auth.issue_for(username, role, now);
    let cookie =
        format!("{COOKIE}={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age={TOKEN_TTL_SECONDS}");
    let mut response = Json(json!({
        "access_token": token,
        "token_type": "bearer",
        "expires_in": TOKEN_TTL_SECONDS,
        "auth_mode": "enabled",
        "username": username,
        "role": role.as_str(),
        "core_version": crate::version(),
        "api_version": crate::version(),
        "webui_title": "RustRAG"
    }))
    .into_response();
    if let Ok(value) = header::HeaderValue::from_str(&cookie) {
        response.headers_mut().append(header::SET_COOKIE, value);
    }
    response
}

/// Issue a JWT for a valid password/API key, or return the guest token when
/// authentication is disabled.
pub(super) fn login_response(state: &AppState, password: &str) -> Response {
    let Some(auth) = state.auth.as_deref() else {
        return Json(json!({
            "access_token": super::compat::guest_token(),
            "token_type": "bearer",
            "auth_mode": "disabled",
            "message": "authentication is disabled",
            "core_version": crate::version(),
            "api_version": crate::version(),
            "webui_title": "RustRAG"
        }))
        .into_response();
    };
    if !auth.matches(password) {
        return unauthorized();
    }
    let token = auth.issue(unix_now());
    let cookie =
        format!("{COOKIE}={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age={TOKEN_TTL_SECONDS}");
    let mut response = Json(json!({
        "access_token": token,
        "token_type": "bearer",
        "expires_in": TOKEN_TTL_SECONDS,
        "auth_mode": "enabled",
        "username": "api",
        "role": "admin",
        "core_version": crate::version(),
        "api_version": crate::version(),
        "webui_title": "RustRAG"
    }))
    .into_response();
    if let Ok(value) = header::HeaderValue::from_str(&cookie) {
        response.headers_mut().append(header::SET_COOKIE, value);
    }
    response
}

#[cfg(test)]
mod access_tests {
    use super::*;

    fn account(rules: &[(&str, &str)]) -> Principal {
        // "crud" letters switch the four actions on.
        let access = rules
            .iter()
            .map(|(workspace, letters)| Grant {
                workspace: (*workspace).to_string(),
                create: letters.contains('c'),
                read: letters.contains('r'),
                update: letters.contains('u'),
                delete: letters.contains('d'),
            })
            .collect();
        Principal {
            username: "editor".into(),
            role: Role::Viewer,
            access,
        }
    }

    fn headers(workspace: Option<&str>) -> HeaderMap {
        let mut map = HeaderMap::new();
        if let Some(name) = workspace {
            map.insert("rustrag-workspace", name.parse().unwrap());
        }
        map
    }

    fn allowed(who: &Principal, method: Method, path: &str, workspace: Option<&str>) -> bool {
        authorize(Some("gost"), who, &method, path, &headers(workspace)).is_ok()
    }

    #[test]
    fn an_admin_may_do_anything() {
        let admin = Principal {
            username: "root".into(),
            role: Role::Admin,
            access: Vec::new(),
        };
        assert!(allowed(&admin, Method::DELETE, "/documents", None));
        assert!(allowed(&admin, Method::PATCH, "/admin/users/x", None));
    }

    #[test]
    fn an_account_without_rules_keeps_the_role() {
        let viewer = account(&[]);
        assert!(allowed(&viewer, Method::POST, "/query", Some("anything")));
        assert!(allowed(&viewer, Method::GET, "/workspaces", None));
        assert!(!allowed(&viewer, Method::POST, "/documents/text", None));
        assert!(!allowed(&viewer, Method::DELETE, "/documents", None));
    }

    #[test]
    fn each_action_needs_its_own_flag() {
        let who = account(&[("gost", "r"), ("notes", "rcud")]);
        // Read-only on gost: the default workspace.
        assert!(allowed(&who, Method::POST, "/query", None));
        assert!(allowed(&who, Method::GET, "/graphs", None));
        assert!(allowed(&who, Method::POST, "/documents/paginated", None));
        assert!(!allowed(&who, Method::POST, "/documents/text", None));
        assert!(!allowed(&who, Method::POST, "/graph/entity/edit", None));
        assert!(!allowed(
            &who,
            Method::DELETE,
            "/documents/delete_document",
            None
        ));
        // Everything on notes, chosen by the header.
        for (method, path) in [
            (Method::POST, "/documents/upload"),
            (Method::POST, "/graph/entity/create"),
            (Method::POST, "/graph/entities/merge"),
            (Method::DELETE, "/graph/relation/delete"),
            (Method::DELETE, "/documents"),
        ] {
            assert!(allowed(&who, method, path, Some("notes")), "{path}");
            // The same request on another workspace is refused.
            assert!(!allowed(&who, Method::POST, "/query", Some("other")));
        }
    }

    #[test]
    fn the_scoped_api_follows_the_name_in_the_path() {
        let who = account(&[("gost*", "r"), ("gost_g001", "rcu")]);
        assert!(allowed(
            &who,
            Method::POST,
            "/workspaces/gost_g000/query",
            None
        ));
        assert!(allowed(&who, Method::GET, "/workspaces/gost_g000", None));
        assert!(!allowed(
            &who,
            Method::POST,
            "/workspaces/gost_g000/chunks",
            None
        ));
        assert!(allowed(
            &who,
            Method::POST,
            "/workspaces/gost_g001/chunks",
            None
        ));
        assert!(allowed(
            &who,
            Method::POST,
            "/workspaces/gost_g001/save",
            None
        ));
        assert!(allowed(
            &who,
            Method::POST,
            "/workspaces/gost_g001/close",
            Some("x")
        ));
        assert!(!allowed(
            &who,
            Method::POST,
            "/workspaces/private/query",
            None
        ));
        // Creating a workspace is a create on its name.
        assert!(!allowed(&who, Method::POST, "/workspaces/gost_new", None));
        let maker = account(&[("team_*", "rc")]);
        assert!(allowed(&maker, Method::POST, "/workspaces/team_a", None));
        assert!(!allowed(&maker, Method::POST, "/workspaces/other", None));
    }

    #[test]
    fn a_rule_without_flags_hides_a_workspace_the_wildcard_opens() {
        let who = account(&[("*", "r"), ("secret", "")]);
        assert!(allowed(&who, Method::POST, "/query", Some("public")));
        assert!(!allowed(&who, Method::POST, "/query", Some("secret")));
        assert!(!allowed(&who, Method::GET, "/workspaces/secret", None));
    }

    #[test]
    fn administration_and_unknown_requests_stay_closed() {
        let who = account(&[("*", "rcud")]);
        assert!(!allowed(&who, Method::PUT, "/settings", None));
        assert!(!allowed(&who, Method::GET, "/admin/users", None));
        assert!(!allowed(&who, Method::PATCH, "/admin/users/x", None));
        assert!(!allowed(&who, Method::POST, "/something/new", None));
        assert!(!allowed(&who, Method::PUT, "/workspaces/x/query", None));
        assert!(allowed(&who, Method::GET, "/auth/verify", None));
        assert!(allowed(&who, Method::GET, "/workspaces", None));
    }

    #[test]
    fn without_a_default_workspace_only_a_wildcard_rule_applies() {
        let named = account(&[("gost", "r")]);
        let all = account(&[("*", "r")]);
        let ask =
            |who: &Principal| authorize(None, who, &Method::POST, "/query", &headers(None)).is_ok();
        assert!(!ask(&named));
        assert!(ask(&all));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> AuthConfig {
        AuthConfig::new("0123456789abcdef").unwrap()
    }

    #[test]
    fn short_tokens_are_refused() {
        assert!(AuthConfig::new("short").is_err());
        assert!(AuthConfig::new("                ").is_err());
    }

    #[test]
    fn constant_time_equality_is_length_aware() {
        assert!(constant_time_eq(b"abc", b"abc"));
        assert!(!constant_time_eq(b"abc", b"abd"));
        assert!(!constant_time_eq(b"abc", b"ab"));
    }

    #[test]
    fn raw_token_and_issued_jwt_are_accepted() {
        let auth = config();
        assert!(auth.accepts("0123456789abcdef", 100));
        assert!(!auth.accepts("0123456789abcdee", 100));
        let jwt = auth.issue(100);
        assert_eq!(jwt.split('.').count(), 3);
        assert!(auth.accepts(&jwt, 100));
        assert!(auth.accepts(&jwt, 100 + TOKEN_TTL_SECONDS - 1));
        assert!(!auth.accepts(&jwt, 100 + TOKEN_TTL_SECONDS));
    }

    #[test]
    fn tampered_jwt_is_rejected() {
        let auth = config();
        let jwt = auth.issue(100);
        let mut parts: Vec<&str> = jwt.split('.').collect();
        let forged = URL_SAFE_NO_PAD.encode(br#"{"sub":"api","role":"admin","exp":9999999999}"#);
        parts[1] = &forged;
        assert!(!auth.accepts(&parts.join("."), 100));
        let mut other = config();
        other.token = Arc::from("fedcba9876543210");
        assert!(!other.accepts(&jwt, 100));
    }

    #[test]
    fn every_candidate_header_is_read() {
        let mut headers = HeaderMap::new();
        headers.insert(header::AUTHORIZATION, "Bearer abc".parse().unwrap());
        headers.insert("x-api-key", "def".parse().unwrap());
        headers.insert(
            header::COOKIE,
            format!("a=b; {COOKIE}=ghi; c=d").parse().unwrap(),
        );
        assert_eq!(candidates(&headers), vec!["abc", "def", "ghi"]);
    }

    #[test]
    fn a_viewer_may_read_and_query_only() {
        for (method, path) in [
            (Method::GET, "/documents/paginated"),
            (Method::POST, "/documents/paginated"),
            (Method::POST, "/query"),
            (Method::POST, "/query/stream"),
            (Method::POST, "/api/chat"),
            (Method::POST, "/workspaces/x/query"),
        ] {
            assert!(is_read(&method, path), "{method} {path}");
        }
        for (method, path) in [
            (Method::POST, "/documents/text"),
            (Method::DELETE, "/documents"),
            (Method::POST, "/workspaces/x/index"),
            (Method::POST, "/workspaces/x/close"),
            (Method::PUT, "/settings"),
            (Method::POST, "/graph/entity/edit"),
        ] {
            assert!(!is_read(&method, path), "{method} {path}");
        }
    }

    #[test]
    fn origins_of_other_sites_are_told_apart() {
        let mut headers = HeaderMap::new();
        assert!(!is_cross_site(&headers, &[]));
        headers.insert(header::HOST, "127.0.0.1:9621".parse().unwrap());
        headers.insert(header::ORIGIN, "http://127.0.0.1:9621".parse().unwrap());
        assert!(!is_cross_site(&headers, &[]));
        headers.insert(header::ORIGIN, "https://evil.example".parse().unwrap());
        assert!(is_cross_site(&headers, &[]));
        assert!(!is_cross_site(
            &headers,
            &parse_origins("https://evil.example/")
        ));
        assert!(!is_cross_site(&headers, &parse_origins("*")));
        headers.insert("x-forwarded-host", "evil.example".parse().unwrap());
        assert!(!is_cross_site(&headers, &[]));
        headers.insert(header::ORIGIN, "null".parse().unwrap());
        assert!(is_cross_site(&headers, &[]));
    }

    #[test]
    fn public_paths_are_minimal() {
        for path in [
            "/",
            "/health",
            "/auth-status",
            "/login",
            "/webui/",
            "/assets/a.js",
        ] {
            assert!(is_public(path), "{path}");
        }
        for path in [
            "/workspaces",
            "/documents/text",
            "/query",
            "/api/chat",
            "/workspaces/x",
        ] {
            assert!(!is_public(path), "{path}");
        }
    }
}
