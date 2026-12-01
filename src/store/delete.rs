//! Workspace deletion across the record store and the external stores.
//!
//! Deletion reads only the workspace metadata first, so a large workspace is
//! never loaded just to be removed. External stores are dropped before the
//! records: if Qdrant or Neo4j fails, the metadata still names them and the
//! command can be retried. When an external store is named in the metadata but
//! its configuration is missing, deletion stops before touching anything —
//! otherwise the collection or graph would be orphaned without a way to find it.
//!
//! A configuration that is supplied for a store the metadata does not name is
//! ignored: `workspace delete` removes what the workspace owns, not an arbitrary
//! collection chosen by a mistyped flag.

use std::fs;
use std::path::Path;

use serde::Serialize;

use crate::error::{Error, Result};
use crate::store::file::{read_meta, workspace_label};
use crate::store::postgres::PgStore;
use crate::store::workspace::Workspace;
use crate::store::StoreConfigs;

/// What a workspace deletion removed.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct DeletionReport {
    /// Backend: `files` or `postgres`.
    pub storage: String,
    /// Directory or password-free PostgreSQL location.
    pub location: String,
    /// `false` when the workspace did not exist.
    pub removed: bool,
    /// Qdrant collection that was dropped.
    pub vector_collection: Option<String>,
    /// Neo4j graph workspace that was dropped.
    pub graph_workspace: Option<String>,
}

/// Store markers read from one workspace metadata record.
struct Markers<'a> {
    label: &'a str,
    vector_store: Option<&'a str>,
    vector_collection: Option<&'a str>,
    graph_store: Option<&'a str>,
    graph_workspace: Option<&'a str>,
    /// Key used when an old record names Neo4j without storing the key.
    default_graph_workspace: &'a str,
}

impl Workspace {
    /// Delete a file workspace and the external stores named in its metadata.
    ///
    /// A directory without `meta.json` is left untouched and reported as
    /// `removed: false`, so a mistyped path cannot erase unrelated files.
    ///
    /// # Errors
    ///
    /// Unsupported metadata, an external store without its configuration, a
    /// failing Qdrant/Neo4j request, or an I/O failure while removing the
    /// directory.
    pub fn delete_with_stores(
        root: impl AsRef<Path>,
        stores: StoreConfigs<'_>,
    ) -> Result<DeletionReport> {
        let root = root.as_ref();
        let location = root.display().to_string();
        let Some(meta) = read_meta(root)? else {
            return Ok(DeletionReport {
                storage: "files".to_string(),
                location,
                ..DeletionReport::default()
            });
        };
        let default_key = workspace_label(root);
        let (vector_collection, graph_workspace) = remove_external(
            Markers {
                label: &location,
                vector_store: meta.vector_store.as_deref(),
                vector_collection: meta.vector_collection.as_deref(),
                graph_store: meta.graph_store.as_deref(),
                graph_workspace: meta.graph_workspace.as_deref(),
                default_graph_workspace: &default_key,
            },
            stores,
        )?;
        fs::remove_dir_all(root)?;
        Ok(DeletionReport {
            storage: "files".to_string(),
            location,
            removed: true,
            vector_collection,
            graph_workspace,
        })
    }

    /// Delete a PostgreSQL workspace and the external stores it names.
    ///
    /// The rows and the metadata row are removed last, after Qdrant and Neo4j,
    /// so a failure in an external store leaves a workspace that can be found
    /// and deleted again.
    ///
    /// # Errors
    ///
    /// Invalid names or URLs, connection failures, an external store without
    /// its configuration, and Qdrant/Neo4j failures.
    pub fn delete_postgres_with_stores(
        url: &str,
        name: &str,
        stores: StoreConfigs<'_>,
    ) -> Result<DeletionReport> {
        crate::store::registry::validate_name(name)?;
        let store = PgStore::connect(url, name)?;
        let location = store.location().to_string();
        let Some(meta) = store.metadata()? else {
            return Ok(DeletionReport {
                storage: "postgres".to_string(),
                location,
                ..DeletionReport::default()
            });
        };
        let label = format!("workspace {name}");
        let (vector_collection, graph_workspace) = remove_external(
            Markers {
                label: &label,
                vector_store: meta.vector_store.as_deref(),
                vector_collection: meta.vector_collection.as_deref(),
                graph_store: meta.graph_store.as_deref(),
                graph_workspace: meta.graph_workspace.as_deref(),
                default_graph_workspace: name,
            },
            stores,
        )?;
        let removed = store.delete()?;
        Ok(DeletionReport {
            storage: "postgres".to_string(),
            location,
            removed,
            vector_collection,
            graph_workspace,
        })
    }
}

fn remove_external(
    markers: Markers<'_>,
    stores: StoreConfigs<'_>,
) -> Result<(Option<String>, Option<String>)> {
    let graph_workspace = match markers.graph_store {
        None => None,
        Some("neo4j") => {
            let config = stores.graph.ok_or_else(|| {
                Error::Message(format!(
                    "`{}` stores the graph in Neo4j; pass --graph-url (and \
                     RUSTRAG_NEO4J_USER/RUSTRAG_NEO4J_PASSWORD)",
                    markers.label
                ))
            })?;
            let key = markers
                .graph_workspace
                .unwrap_or(markers.default_graph_workspace);
            Workspace::delete_graph(config, key)?;
            Some(key.to_string())
        }
        Some(other) => return Err(Error::Message(format!("unsupported graph store {other:?}"))),
    };

    let vector_collection = match markers.vector_store {
        None => None,
        Some("qdrant") => {
            let config = stores.vectors.ok_or_else(|| {
                Error::Message(format!(
                    "`{}` stores vectors in Qdrant; pass --vector-url (and the API key in \
                     RUSTRAG_QDRANT_API_KEY)",
                    markers.label
                ))
            })?;
            let collection = markers.vector_collection.ok_or_else(|| {
                Error::Message(format!(
                    "`{}` names Qdrant but has no stored collection",
                    markers.label
                ))
            })?;
            if let Some(explicit) = &config.collection {
                if explicit != collection {
                    return Err(Error::Message(format!(
                        "workspace uses Qdrant collection {collection}, not {explicit}"
                    )));
                }
            }
            Workspace::delete_vector_collection(config, collection)?;
            Some(collection.to_string())
        }
        Some(other) => {
            return Err(Error::Message(format!(
                "unsupported vector store {other:?}"
            )))
        }
    };

    Ok((vector_collection, graph_workspace))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use crate::store::VectorStoreConfig;

    use super::*;

    fn temp_root(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "rustrag-delete-{}-{label}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn leaves_a_directory_without_metadata_alone() {
        let root = temp_root("missing");
        std::fs::write(root.join("notes.txt"), "не workspace").unwrap();
        let report = Workspace::delete_with_stores(&root, StoreConfigs::default()).unwrap();
        assert!(!report.removed);
        assert_eq!(report.storage, "files");
        assert!(root.join("notes.txt").exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn deletes_a_file_workspace() {
        let root = temp_root("files");
        let workspace = Workspace::create(&root).unwrap();
        assert!(workspace.root().exists());
        drop(workspace);
        let report = Workspace::delete_with_stores(&root, StoreConfigs::default()).unwrap();
        assert!(report.removed);
        assert_eq!(report.storage, "files");
        assert_eq!(report.vector_collection, None);
        assert_eq!(report.graph_workspace, None);
        assert!(!root.exists());
    }

    #[test]
    fn refuses_a_marked_workspace_before_touching_anything() {
        let root = temp_root("marked");
        let workspace = Workspace::create(&root).unwrap();
        drop(workspace);
        let meta_path = root.join("meta.json");
        let mut meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&meta_path).unwrap()).unwrap();
        meta["vector_store"] = serde_json::json!("qdrant");
        meta["vector_collection"] = serde_json::json!("legal_vectors");
        std::fs::write(&meta_path, serde_json::to_vec_pretty(&meta).unwrap()).unwrap();

        let error = Workspace::delete_with_stores(&root, StoreConfigs::default()).unwrap_err();
        assert!(error.to_string().contains("--vector-url"), "{error}");
        assert!(root.exists());

        let wrong = VectorStoreConfig::new("http://127.0.0.1:1").with_collection("other");
        let error = Workspace::delete_with_stores(
            &root,
            StoreConfigs {
                vectors: Some(&wrong),
                graph: None,
            },
        )
        .unwrap_err();
        assert!(error.to_string().contains("not other"), "{error}");
        assert!(root.exists());
        std::fs::remove_dir_all(root).unwrap();
    }
}
