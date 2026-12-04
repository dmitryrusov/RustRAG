//! Server settings editable from the admin page.
//!
//! The settings live in `<data dir>/.rustrag/settings.json` and are loaded once at
//! startup. They only supply defaults: a request that names a mode or a limit
//! keeps its own value, so existing clients are unaffected.

use std::path::{Path, PathBuf};
use std::sync::RwLock;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Defaults applied to a query request that does not name them.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct QueryDefaults {
    /// Retrieval mode (`mix`, `local`, `global`, `hybrid`, `naive`).
    pub mode: String,
    /// Entity/relation candidate count.
    pub top_k: usize,
    /// Chunk candidate count.
    pub chunk_top_k: usize,
    /// Minimum score a relation or chunk must reach.
    pub threshold: f32,
}

impl Default for QueryDefaults {
    fn default() -> Self {
        Self {
            mode: "mix".to_string(),
            top_k: 40,
            chunk_top_k: 20,
            threshold: 0.0,
        }
    }
}

impl QueryDefaults {
    /// Reject values the retrieval pipeline cannot use.
    fn validate(&self) -> Result<()> {
        const MODES: [&str; 5] = ["local", "global", "hybrid", "mix", "naive"];
        if !MODES.contains(&self.mode.as_str()) {
            return Err(Error::Message(format!(
                "unknown query mode {:?}; use one of {}",
                self.mode,
                MODES.join(", ")
            )));
        }
        if self.top_k == 0 || self.top_k > 500 {
            return Err(Error::Message("top_k must be between 1 and 500".into()));
        }
        if self.chunk_top_k > 500 {
            return Err(Error::Message("chunk_top_k must be at most 500".into()));
        }
        if !(0.0..=1.0).contains(&self.threshold) {
            return Err(Error::Message(
                "threshold must be between 0.0 and 1.0".into(),
            ));
        }
        Ok(())
    }
}

/// Everything the admin page can change.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Settings {
    /// Query defaults.
    pub query: QueryDefaults,
}

/// File-backed, atomically written settings.
pub struct SettingsStore {
    path: PathBuf,
    settings: Settings,
}

impl SettingsStore {
    /// Load the settings next to the workspaces, falling back to defaults.
    ///
    /// A malformed file is reported and replaced by defaults rather than
    /// refusing to start: the server must keep serving queries.
    pub fn load(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let settings = std::fs::read_to_string(&path)
            .ok()
            .and_then(|text| serde_json::from_str::<Settings>(&text).ok())
            .unwrap_or_default();
        Self { path, settings }
    }

    /// Current settings.
    pub fn get(&self) -> &Settings {
        &self.settings
    }

    /// Where the settings are stored.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Validate, persist and apply new settings.
    pub fn update(&mut self, settings: Settings) -> Result<()> {
        settings.query.validate()?;
        if let Some(directory) = self.path.parent() {
            std::fs::create_dir_all(directory)?;
        }
        let temporary = self.path.with_extension("json.tmp");
        let mut text = serde_json::to_string_pretty(&settings)?;
        text.push('\n');
        std::fs::write(&temporary, text)?;
        std::fs::rename(&temporary, &self.path)?;
        self.settings = settings;
        Ok(())
    }
}

/// Shared, read-mostly settings handle.
pub type SharedSettings = std::sync::Arc<RwLock<SettingsStore>>;

#[cfg(test)]
mod tests {
    use super::*;

    fn store(label: &str) -> SettingsStore {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("rustrag-settings-{label}-{nanos}.json"));
        SettingsStore::load(path)
    }

    #[test]
    fn defaults_are_valid() {
        assert!(QueryDefaults::default().validate().is_ok());
        assert_eq!(SettingsStore::load("missing.json").get().query.mode, "mix");
    }

    #[test]
    fn update_persists_and_reloads() {
        let mut store = store("update");
        let settings = Settings {
            query: QueryDefaults {
                mode: "hybrid".into(),
                top_k: 12,
                chunk_top_k: 4,
                threshold: 0.25,
            },
        };
        store.update(settings.clone()).unwrap();
        let reloaded = SettingsStore::load(store.path());
        assert_eq!(reloaded.get(), &settings);
        let _ = std::fs::remove_file(store.path());
    }

    #[test]
    fn invalid_values_are_refused() {
        let mut store = store("invalid");
        let mut settings = Settings::default();
        settings.query.mode = "bogus".into();
        assert!(store.update(settings).is_err());
        let mut settings = Settings::default();
        settings.query.threshold = 2.0;
        assert!(store.update(settings).is_err());
    }
}
