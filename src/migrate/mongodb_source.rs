//! Connection details of the MongoDB source.
//!
//! Compiled in every build, so the CLI and the library API are the same with and
//! without the `migrate-mongodb` feature; only the import itself needs it.

use std::fmt;

use super::payload::redact_url;

/// Connection details for a reference implementation MongoDB deployment.
#[derive(Clone)]
pub struct MongoSource {
    /// MongoDB connection string. When the URL names a database
    /// (`mongodb://host:27017/lightrag`), that database is read; a URL
    /// without one falls back to the source's default database. A URL
    /// with a password is accepted but never printed.
    pub url: String,
    /// The reference implementation workspace whose collections are prefixed with `{workspace}_`.
    /// `None` reads the unprefixed names.
    pub workspace: Option<String>,
}

impl MongoSource {
    /// Connection string without a workspace prefix.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            workspace: None,
        }
    }
}

impl fmt::Debug for MongoSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MongoSource")
            .field("url", &redact_url(&self.url))
            .field("workspace", &self.workspace)
            .finish()
    }
}
