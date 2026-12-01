//! Shared `--vector-url` flags for commands that open a workspace.

use clap::Args;

use rustrag::Result;

/// Environment switch for the approximate Qdrant query path.
pub(crate) const ANN_ENV: &str = "RUSTRAG_QDRANT_ANN";

/// Approximate-query flags, query paths only.
///
/// They are deliberately not part of [`VectorArgs`]: a write path must never
/// open a workspace with the vector list deferred, because the record store
/// would then see an empty vector set.
#[derive(Args, Debug, Clone)]
pub(crate) struct AnnArgs {
    /// Ask Qdrant for a bounded ANN candidate set instead of loading every
    /// vector. Query only; the exact path stays the default.
    #[arg(long)]
    pub(crate) vector_ann: bool,
    /// Candidate points requested per query vector when `--vector-ann` is set.
    #[arg(long, default_value_t = 64)]
    pub(crate) vector_ann_limit: usize,
}

impl AnnArgs {
    /// Candidate limit when the approximate path is enabled.
    ///
    /// `RUSTRAG_QDRANT_ANN=1` enables it without the flag; `0`, an empty value and
    /// `false` do not.
    pub(crate) fn limit(&self) -> Result<Option<usize>> {
        let enabled = self.vector_ann || enabled_flag(std::env::var(ANN_ENV).ok().as_deref());
        if !enabled {
            return Ok(None);
        }
        if self.vector_ann_limit == 0 {
            return Err(rustrag::Error::Message(
                "--vector-ann-limit must be at least 1".into(),
            ));
        }
        Ok(Some(self.vector_ann_limit))
    }
}

fn enabled_flag(value: Option<&str>) -> bool {
    value.is_some_and(|value| {
        let value = value.trim();
        !value.is_empty() && value != "0" && !value.eq_ignore_ascii_case("false")
    })
}

#[derive(Args, Debug, Clone)]
pub(crate) struct VectorArgs {
    /// Keep embeddings in Qdrant (`http://…`) instead of the record store.
    #[arg(long)]
    vector_url: Option<String>,
    /// Qdrant collection prefix (`<prefix>_<workspace>`).
    #[arg(long, default_value = "rustrag")]
    vector_prefix: String,
    /// Explicit Qdrant collection name.
    #[arg(long)]
    vector_collection: Option<String>,
}

impl VectorArgs {
    /// Build the configuration, reading the API key only from the environment.
    pub(crate) fn config(&self) -> Result<Option<rustrag::store::VectorStoreConfig>> {
        let Some(url) = &self.vector_url else {
            if self.vector_collection.is_some() {
                return Err(rustrag::Error::Message(
                    "--vector-collection requires --vector-url".into(),
                ));
            }
            return Ok(None);
        };
        let mut config = rustrag::store::VectorStoreConfig::new(url.clone())
            .with_api_key(std::env::var("RUSTRAG_QDRANT_API_KEY").ok())
            .with_collection_prefix(self.vector_prefix.clone());
        if let Some(collection) = &self.vector_collection {
            config = config.with_collection(collection.clone());
        }
        Ok(Some(config))
    }

    /// Build the query configuration, applying the approximate-query flags.
    ///
    /// `--vector-ann` and `RUSTRAG_QDRANT_ANN` require `--vector-url`: without a
    /// Qdrant endpoint there is nothing to search approximately.
    pub(crate) fn config_for_query(
        &self,
        ann: &AnnArgs,
    ) -> Result<Option<rustrag::store::VectorStoreConfig>> {
        let mut config = self.config()?;
        if let Some(limit) = ann.limit()? {
            let Some(config) = config.as_mut() else {
                return Err(rustrag::Error::Message(
                    "--vector-ann / RUSTRAG_QDRANT_ANN requires --vector-url".into(),
                ));
            };
            config.ann = true;
            config.ann_limit = limit;
        }
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_environment_switch_is_explicit() {
        assert!(enabled_flag(Some("1")));
        assert!(enabled_flag(Some("true")));
        assert!(!enabled_flag(Some("0")));
        assert!(!enabled_flag(Some("false")));
        assert!(!enabled_flag(Some("")));
        assert!(!enabled_flag(None));
    }
}
