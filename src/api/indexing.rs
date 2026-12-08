//! Start and pause of the indexing service.
//!
//! The service is a separate process (the corpus driver in its own container)
//! that feeds pre-chunked documents to `rustrag-reindex`. It shares the data
//! directory with the servers and talks to them through two small files in
//! `<data dir>/.rustrag/indexing/`:
//!
//! * `control.json` is written here: the state an administrator wants,
//!   `running` or `paused`. The driver reads it between two batches, so a
//!   pause takes effect after the batch in flight is saved and nothing is lost.
//!   A missing file means `running`: the service starts by itself.
//! * `status.json` is written by the driver: what it is doing and how far it
//!   has come, refreshed every few seconds. A status that is not refreshed
//!   means the driver is not running.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::HeaderMap;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use super::{ApiError, AppState};

/// A status older than this (seconds) belongs to a driver that is not running.
const ALIVE_SECONDS: f64 = 90.0;

const RUNNING: &str = "running";
const PAUSED: &str = "paused";

/// What an administrator asked for.
#[derive(Clone, Debug, PartialEq)]
struct Control {
    desired: &'static str,
    changed_at: Option<u64>,
    changed_by: Option<String>,
}

fn directory(state: &AppState) -> Result<PathBuf, ApiError> {
    let store = state
        .settings
        .read()
        .map_err(|_| ApiError::internal("settings lock is poisoned"))?;
    Ok(store.path().with_file_name("indexing"))
}

fn seconds_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |elapsed| elapsed.as_secs_f64())
}

/// The stored request; a missing or unreadable file asks for `running`.
fn read_control(dir: &Path) -> Control {
    let default = Control {
        desired: RUNNING,
        changed_at: None,
        changed_by: None,
    };
    let Ok(text) = std::fs::read_to_string(dir.join("control.json")) else {
        return default;
    };
    let Ok(Value::Object(file)) = serde_json::from_str::<Value>(&text) else {
        return default;
    };
    Control {
        desired: if file.get("desired").and_then(Value::as_str) == Some(PAUSED) {
            PAUSED
        } else {
            RUNNING
        },
        changed_at: file.get("changed_at").and_then(Value::as_u64),
        changed_by: file
            .get("changed_by")
            .and_then(Value::as_str)
            .map(str::to_string),
    }
}

fn write_control(dir: &Path, desired: &str, by: &str, now: f64) -> Result<(), ApiError> {
    let path = dir.join("control.json");
    let _lock = super::fileio::FileLock::acquire(&path)
        .map_err(|error| ApiError::internal(format!("cannot lock control.json: {error}")))?;
    let mut text = serde_json::to_string_pretty(&json!({
        "desired": desired,
        "changed_at": now as u64,
        "changed_by": by,
    }))
    .map_err(|error| ApiError::internal(error.to_string()))?;
    text.push('\n');
    super::fileio::write_atomic(&path, &text)
        .map_err(|error| ApiError::internal(format!("cannot write control.json: {error}")))
}

/// The status of the driver; a missing or unreadable file is no status.
fn read_status(dir: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(dir.join("status.json")).ok()?;
    let value = serde_json::from_str::<Value>(&text).ok()?;
    value.is_object().then_some(value)
}

/// The phase to show: what the driver does set against what was asked.
fn phase(desired: &str, alive: bool, state: Option<&str>) -> &'static str {
    if !alive {
        return "offline";
    }
    match (desired, state) {
        (PAUSED, Some(PAUSED)) => "paused",
        (PAUSED, _) => "pausing",
        (_, Some(PAUSED)) => "starting",
        (_, Some("waiting")) => "waiting",
        (_, Some("error")) => "error",
        (_, Some("done")) => "done",
        _ => "running",
    }
}

fn snapshot(dir: &Path, now: f64) -> Value {
    let control = read_control(dir);
    let status = read_status(dir);
    let age = status
        .as_ref()
        .and_then(|status| status.get("updated_at"))
        .and_then(Value::as_f64)
        .map(|updated| (now - updated).max(0.0));
    let alive = age.is_some_and(|age| age <= ALIVE_SECONDS);
    let state = status
        .as_ref()
        .and_then(|status| status.get("state"))
        .and_then(Value::as_str);
    json!({
        "desired": control.desired,
        "changed_at": control.changed_at,
        "changed_by": control.changed_by,
        "phase": phase(control.desired, alive, state),
        "driver": { "alive": alive, "age_seconds": age.map(|age| age.round() as u64) },
        "status": status,
    })
}

/// The wish and the progress of the indexing service; admin only.
pub(super) async fn get_indexing(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    super::auth::require_admin(&state, &headers)?;
    Ok(Json(snapshot(&directory(&state)?, seconds_now())))
}

/// Body of a start or pause request.
#[derive(Debug, Deserialize)]
pub(super) struct IndexingUpdate {
    pub desired: String,
}

/// Start or pause the indexing service; admin only.
pub(super) async fn put_indexing(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(update): Json<IndexingUpdate>,
) -> Result<Json<Value>, ApiError> {
    let principal = super::auth::require_admin(&state, &headers)?;
    let desired = match update.desired.as_str() {
        RUNNING => RUNNING,
        PAUSED => PAUSED,
        other => {
            return Err(ApiError::bad_request(format!(
                "desired must be \"running\" or \"paused\", not \"{other}\""
            )))
        }
    };
    let dir = directory(&state)?;
    let now = seconds_now();
    write_control(&dir, desired, &principal.username, now)?;
    Ok(Json(snapshot(&dir, now)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rustrag-indexing-{name}-{}-{}",
            std::process::id(),
            seconds_now() as u64
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn without_a_file_the_service_is_asked_to_run() {
        let dir = temp("default");
        let control = read_control(&dir);
        assert_eq!(control.desired, RUNNING);
        assert_eq!(control.changed_at, None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_request_survives_a_restart_and_a_broken_file_asks_to_run() {
        let dir = temp("round-trip");
        assert!(write_control(&dir, PAUSED, "root", 1_700_000_000.0).is_ok());
        let control = read_control(&dir);
        assert_eq!(control.desired, PAUSED);
        assert_eq!(control.changed_at, Some(1_700_000_000));
        assert_eq!(control.changed_by.as_deref(), Some("root"));
        assert!(write_control(&dir, RUNNING, "root", 1_700_000_100.0).is_ok());
        assert_eq!(read_control(&dir).desired, RUNNING);
        std::fs::write(dir.join("control.json"), "{broken").unwrap();
        assert_eq!(read_control(&dir).desired, RUNNING);
        std::fs::write(dir.join("control.json"), r#"{"desired":"banana"}"#).unwrap();
        assert_eq!(read_control(&dir).desired, RUNNING);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_phase_sets_the_wish_against_the_driver() {
        assert_eq!(phase(RUNNING, false, Some("running")), "offline");
        assert_eq!(phase(PAUSED, false, None), "offline");
        assert_eq!(phase(RUNNING, true, Some("running")), "running");
        assert_eq!(phase(PAUSED, true, Some("running")), "pausing");
        assert_eq!(phase(PAUSED, true, Some("waiting")), "pausing");
        assert_eq!(phase(PAUSED, true, Some("paused")), "paused");
        assert_eq!(phase(RUNNING, true, Some("paused")), "starting");
        assert_eq!(phase(RUNNING, true, Some("waiting")), "waiting");
        assert_eq!(phase(RUNNING, true, Some("error")), "error");
        assert_eq!(phase(RUNNING, true, Some("done")), "done");
        assert_eq!(phase(RUNNING, true, None), "running");
    }

    #[test]
    fn a_status_that_is_not_refreshed_means_the_driver_is_gone() {
        let dir = temp("stale");
        assert_eq!(snapshot(&dir, 1000.0)["phase"], "offline");
        std::fs::write(
            dir.join("status.json"),
            r#"{"state":"running","updated_at":950.0,"saved_chunks":10}"#,
        )
        .unwrap();
        let fresh = snapshot(&dir, 1000.0);
        assert_eq!(fresh["phase"], "running");
        assert_eq!(fresh["driver"]["alive"], true);
        assert_eq!(fresh["driver"]["age_seconds"], 50);
        assert_eq!(fresh["status"]["saved_chunks"], 10);
        let stale = snapshot(&dir, 1000.0 + ALIVE_SECONDS + 5.0);
        assert_eq!(stale["phase"], "offline");
        assert_eq!(stale["driver"]["alive"], false);
        std::fs::write(dir.join("status.json"), "[1, 2]").unwrap();
        assert_eq!(snapshot(&dir, 1000.0)["status"], Value::Null);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
