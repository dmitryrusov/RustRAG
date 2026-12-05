//! The MongoDB import in a build without the `migrate-mongodb` feature.

use std::path::Path;

use super::mongodb_source::MongoSource;
use super::{MigrateOptions, MigrationReport};
use crate::bm25::Analyzer;
use crate::error::{Error, Result};

/// Always fails: this build was made without MongoDB support.
///
/// # Errors
///
/// Every call, with the instruction to rebuild with `--features migrate-mongodb`.
pub fn migrate_mongodb(
    _source: &MongoSource,
    _workspace: impl AsRef<Path>,
    _analyzer: &Analyzer,
    _options: &MigrateOptions,
) -> Result<MigrationReport> {
    Err(Error::Message(
        "this build has no MongoDB import; rebuild with `cargo build --release --features \
         migrate-mongodb` (the release packages include it)"
            .into(),
    ))
}
