//! Shared `--graph-url` flags for commands that open a workspace.

use clap::Args;

use rustrag::store::GraphStoreConfig;
use rustrag::Result;

/// Neo4j flags shared by every workspace command.
#[derive(Args, Debug, Clone)]
pub(crate) struct GraphArgs {
    /// Keep the graph in Neo4j (`http://…`) instead of the record store.
    #[arg(long)]
    graph_url: Option<String>,
    /// Neo4j database name.
    #[arg(long, default_value = "neo4j")]
    graph_database: String,
}

impl GraphArgs {
    /// Build the configuration; credentials come only from the environment.
    pub(crate) fn config(&self) -> Result<Option<GraphStoreConfig>> {
        let Some(url) = &self.graph_url else {
            if self.graph_database != "neo4j" {
                return Err(rustrag::Error::Message(
                    "--graph-database requires --graph-url".into(),
                ));
            }
            return Ok(None);
        };
        Ok(Some(
            GraphStoreConfig::new(url.clone())
                .with_database(self.graph_database.clone())
                .with_credentials(
                    std::env::var("RUSTRAG_NEO4J_USER").ok(),
                    std::env::var("RUSTRAG_NEO4J_PASSWORD").ok(),
                ),
        ))
    }
}
