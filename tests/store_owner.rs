//! One external store belongs to one workspace.
//!
//! Skipped unless the servers are configured (see `tests/qdrant_store.rs` for
//! the commands):
//!
//! ```text
//! $env:RUSTRAG_TEST_QDRANT_URL = "http://127.0.0.1:56333"
//! $env:RUSTRAG_TEST_PG_URL = "postgres://postgres:rustrag@127.0.0.1:55432/postgres"
//! cargo test --offline --test store_owner
//! ```
//!
//! Every test uses a unique collection and graph key and removes them.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rustrag::edition::DocumentMeta;
use rustrag::store::records::{StoredEntity, StoredRelation, VectorKind, VectorRecord, Window};
use rustrag::store::{
    index_document, GraphStoreConfig, IndexOptions, StoreConfigs, VectorStoreConfig, Workspace,
};
use rustrag::{Analyzer, Lemmatizer};
use serde_json::{json, Value};

fn qdrant_url() -> Option<String> {
    std::env::var("RUSTRAG_TEST_QDRANT_URL").ok()
}

fn database() -> Option<String> {
    std::env::var("RUSTRAG_TEST_PG_URL").ok()
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

fn unique(prefix: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    format!("{prefix}_{}_{}", std::process::id(), nanos)
}

fn analyzer() -> Analyzer {
    Analyzer::new(Lemmatizer::new(None))
}

fn options() -> IndexOptions {
    IndexOptions {
        strategy: "r".into(),
        size: 120,
        overlap: 20,
        profile: "ru".into(),
        cascade: "ru".into(),
        code: None,
    }
}

/// A fresh directory `<temp>/<parent>/<name>`; two roots with one `name` and
/// different parents are two workspaces with the same base name.
fn root_in(parent: &str, name: &str) -> PathBuf {
    let root = std::env::temp_dir()
        .join(format!("rustrag-owner-{}", unique(parent)))
        .join(name);
    std::fs::create_dir_all(&root).unwrap();
    root
}

fn remove_root(root: &Path) {
    if let Some(parent) = root.parent() {
        let _ = std::fs::remove_dir_all(parent);
    }
}

fn edit_meta(root: &Path, change: impl FnOnce(&mut Value)) {
    let path = root.join("meta.json");
    let mut meta: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    change(&mut meta);
    std::fs::write(&path, serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
}

fn read_meta(root: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(root.join("meta.json")).unwrap()).unwrap()
}

fn index(workspace: &mut Workspace) {
    index_document(
        workspace,
        "Должник обязан возместить убытки кредитора.",
        "doc.txt",
        DocumentMeta::default(),
        &analyzer(),
        &options(),
    )
    .unwrap();
}

fn add_vectors(workspace: &mut Workspace) {
    let chunk = workspace.chunks()[0].id.clone();
    workspace
        .add_records(
            Vec::new(),
            Vec::new(),
            vec![
                VectorRecord {
                    kind: VectorKind::Chunk,
                    id: chunk,
                    vector: vec![1.0, 0.0, 0.0],
                },
                VectorRecord {
                    kind: VectorKind::Entity,
                    id: "Должник".into(),
                    vector: vec![0.0, 1.0, 0.0],
                },
            ],
        )
        .unwrap();
}

fn entity(name: &str, document_id: &str, chunk: &str) -> StoredEntity {
    StoredEntity {
        name: name.into(),
        document_id: Some(document_id.into()),
        entity_type: "person".into(),
        description: "описание".into(),
        source_ids: vec![chunk.into()],
        file_path: "doc.txt".into(),
        window: Window::default(),
    }
}

fn relation(src: &str, tgt: &str, document_id: &str, chunk: &str) -> StoredRelation {
    StoredRelation {
        src: src.into(),
        tgt: tgt.into(),
        document_id: Some(document_id.into()),
        description: "обязан возместить".into(),
        keywords: "убытки".into(),
        weight: 1.0,
        source_ids: vec![chunk.into()],
        file_path: "doc.txt".into(),
        window: Window::default(),
    }
}

fn add_graph(workspace: &mut Workspace) {
    let document = workspace.documents()[0].id.clone();
    let chunk = workspace.chunks()[0].id.clone();
    workspace
        .add_records(
            vec![
                entity("Должник", &document, &chunk),
                entity("Кредитор", &document, &chunk),
            ],
            vec![relation("Должник", "Кредитор", &document, &chunk)],
            Vec::new(),
        )
        .unwrap();
}

fn collection_metadata(url: &str, collection: &str) -> Value {
    runtime().block_on(async {
        let response = reqwest::Client::new()
            .get(format!("{url}/collections/{collection}"))
            .send()
            .await
            .unwrap();
        let value: Value = response.json().await.unwrap();
        value["result"]["config"]["metadata"].clone()
    })
}

/// Make the collection look like one written before the owner record existed.
fn forget_collection_owner(url: &str, collection: &str) {
    runtime().block_on(async {
        let response = reqwest::Client::new()
            .patch(format!("{url}/collections/{collection}"))
            .json(&json!({ "metadata": { "rustrag_workspace": null } }))
            .send()
            .await
            .unwrap();
        assert!(response.status().is_success());
    });
}

struct CollectionCleanup {
    config: VectorStoreConfig,
    collection: String,
}

impl Drop for CollectionCleanup {
    fn drop(&mut self) {
        let _ = Workspace::delete_vector_collection(&self.config, &self.collection);
    }
}

struct GraphCleanup {
    url: String,
    key: String,
}

impl Drop for GraphCleanup {
    fn drop(&mut self) {
        let _ = Workspace::delete_postgres_graph(&self.url, &self.key);
    }
}

fn save_vectors(config: &VectorStoreConfig, root: &Path) -> rustrag::Result<Workspace> {
    let mut workspace = Workspace::create_with_vectors(root, Some(config))?;
    index(&mut workspace);
    add_vectors(&mut workspace);
    workspace.save()?;
    Ok(workspace)
}

#[test]
fn a_second_workspace_cannot_take_over_a_collection() {
    let Some(url) = qdrant_url() else {
        return;
    };
    let collection = unique("rustrag_test_owner");
    let config = VectorStoreConfig::new(&url).with_collection(&collection);
    let _cleanup = CollectionCleanup {
        config: config.clone(),
        collection: collection.clone(),
    };
    let first = root_in("first", "docs");
    let second = root_in("second", "docs");

    drop(save_vectors(&config, &first).unwrap());
    let id = read_meta(&first)["workspace_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(id.len(), 32);
    assert_eq!(
        collection_metadata(&url, &collection)["rustrag_workspace"],
        id
    );

    let error = save_vectors(&config, &second)
        .err()
        .expect("the takeover is refused");
    let text = error.to_string();
    assert!(text.contains("belongs to workspace"), "{text}");
    assert!(text.contains(&id), "{text}");

    // The refused save wrote nothing: the first workspace still has its points.
    let reopened = Workspace::open_with_vectors(&first, Some(&config)).unwrap();
    assert_eq!(reopened.vectors().len(), 2);
    assert_eq!(
        collection_metadata(&url, &collection)["rustrag_workspace"],
        id
    );
    drop(reopened);
    remove_root(&first);
    remove_root(&second);
}

#[test]
fn a_new_workspace_cannot_use_a_collection_with_data_and_no_owner() {
    let Some(url) = qdrant_url() else {
        return;
    };
    let collection = unique("rustrag_test_legacy");
    let config = VectorStoreConfig::new(&url).with_collection(&collection);
    let _cleanup = CollectionCleanup {
        config: config.clone(),
        collection: collection.clone(),
    };
    let first = root_in("first", "docs");
    let second = root_in("second", "docs");

    drop(save_vectors(&config, &first).unwrap());
    forget_collection_owner(&url, &collection);

    let error = save_vectors(&config, &second).err().expect("refused");
    let text = error.to_string();
    assert!(text.contains("no owner record"), "{text}");
    assert!(collection_metadata(&url, &collection)
        .get("rustrag_workspace")
        .is_none());
    let reopened = Workspace::open_with_vectors(&first, Some(&config)).unwrap();
    assert_eq!(reopened.vectors().len(), 2);
    drop(reopened);
    remove_root(&first);
    remove_root(&second);
}

#[test]
fn a_workspace_that_named_its_collection_adopts_it() {
    let Some(url) = qdrant_url() else {
        return;
    };
    let collection = unique("rustrag_test_adopt");
    let config = VectorStoreConfig::new(&url).with_collection(&collection);
    let _cleanup = CollectionCleanup {
        config: config.clone(),
        collection: collection.clone(),
    };
    let first = root_in("first", "docs");
    let second = root_in("second", "docs");

    drop(save_vectors(&config, &first).unwrap());
    // A workspace saved by a release without the owner record.
    forget_collection_owner(&url, &collection);
    edit_meta(&first, |meta| {
        meta.as_object_mut().unwrap().remove("workspace_id");
    });

    let reopened = Workspace::open_with_vectors(&first, Some(&config)).unwrap();
    reopened.save().unwrap();
    drop(reopened);
    let id = read_meta(&first)["workspace_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        collection_metadata(&url, &collection)["rustrag_workspace"],
        id
    );

    // The adopted collection now protects the workspace.
    let error = save_vectors(&config, &second).err().expect("refused");
    assert!(
        error.to_string().contains("belongs to workspace"),
        "{error}"
    );
    remove_root(&first);
    remove_root(&second);
}

#[test]
fn an_empty_collection_is_free_for_a_new_workspace() {
    let Some(url) = qdrant_url() else {
        return;
    };
    let collection = unique("rustrag_test_empty");
    let config = VectorStoreConfig::new(&url).with_collection(&collection);
    let _cleanup = CollectionCleanup {
        config: config.clone(),
        collection: collection.clone(),
    };
    let first = root_in("first", "docs");
    let second = root_in("second", "docs");

    // The first workspace had its vectors removed: an empty, owned collection.
    let mut workspace = save_vectors(&config, &first).unwrap();
    let document = workspace.documents()[0].id.clone();
    workspace.remove_documents(&[document]).unwrap();
    workspace.save().unwrap();
    drop(workspace);
    forget_collection_owner(&url, &collection);

    let taken = save_vectors(&config, &second).unwrap();
    assert_eq!(taken.vectors().len(), 2);
    drop(taken);
    remove_root(&first);
    remove_root(&second);
}

fn graph_stores(config: &GraphStoreConfig) -> StoreConfigs<'_> {
    StoreConfigs {
        vectors: None,
        graph: Some(config),
    }
}

fn save_graph(config: &GraphStoreConfig, root: &Path) -> rustrag::Result<Workspace> {
    let mut workspace = Workspace::create_with_stores(root, graph_stores(config))?;
    index(&mut workspace);
    add_graph(&mut workspace);
    workspace.save()?;
    Ok(workspace)
}

fn forget_graph_owner(url: &str, key: &str) {
    runtime().block_on(async {
        let pool = sqlx::postgres::PgPoolOptions::new()
            .max_connections(1)
            .connect(url)
            .await
            .unwrap();
        sqlx::query("update rustrag_graph_state set owner = null where workspace = $1")
            .bind(key)
            .execute(&pool)
            .await
            .unwrap();
    });
}

fn graph_owner(url: &str, key: &str) -> Option<String> {
    runtime().block_on(async {
        let pool = sqlx::postgres::PgPoolOptions::new()
            .max_connections(1)
            .connect(url)
            .await
            .unwrap();
        sqlx::query_scalar::<_, Option<String>>(
            "select owner from rustrag_graph_state where workspace = $1",
        )
        .bind(key)
        .fetch_optional(&pool)
        .await
        .unwrap()
        .flatten()
    })
}

#[test]
fn a_second_workspace_cannot_take_over_a_graph_key() {
    let Some(url) = database() else {
        return;
    };
    let name = unique("owner_graph");
    let config = GraphStoreConfig::new(&url);
    let _cleanup = GraphCleanup {
        url: url.clone(),
        key: name.clone(),
    };
    let first = root_in("first", &name);
    let second = root_in("second", &name);

    drop(save_graph(&config, &first).unwrap());
    let id = read_meta(&first)["workspace_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(graph_owner(&url, &name).as_deref(), Some(id.as_str()));

    let error = save_graph(&config, &second).err().expect("refused");
    let text = error.to_string();
    assert!(text.contains("belongs to workspace"), "{text}");
    assert!(text.contains(&id), "{text}");

    let reopened = Workspace::open_with_stores(&first, graph_stores(&config)).unwrap();
    assert_eq!(reopened.entities().len(), 2);
    assert_eq!(reopened.relations().len(), 1);
    drop(reopened);
    remove_root(&first);
    remove_root(&second);
}

#[test]
fn a_new_workspace_cannot_use_a_graph_with_data_and_no_owner() {
    let Some(url) = database() else {
        return;
    };
    let name = unique("owner_legacy_graph");
    let config = GraphStoreConfig::new(&url);
    let _cleanup = GraphCleanup {
        url: url.clone(),
        key: name.clone(),
    };
    let first = root_in("first", &name);
    let second = root_in("second", &name);

    drop(save_graph(&config, &first).unwrap());
    forget_graph_owner(&url, &name);

    let error = save_graph(&config, &second).err().expect("refused");
    assert!(error.to_string().contains("no owner record"), "{error}");
    assert_eq!(graph_owner(&url, &name), None);
    let reopened = Workspace::open_with_stores(&first, graph_stores(&config)).unwrap();
    assert_eq!(reopened.entities().len(), 2);
    drop(reopened);
    remove_root(&first);
    remove_root(&second);
}

#[test]
fn a_workspace_that_named_its_graph_adopts_it() {
    let Some(url) = database() else {
        return;
    };
    let name = unique("owner_adopt_graph");
    let config = GraphStoreConfig::new(&url);
    let _cleanup = GraphCleanup {
        url: url.clone(),
        key: name.clone(),
    };
    let first = root_in("first", &name);
    let second = root_in("second", &name);

    drop(save_graph(&config, &first).unwrap());
    forget_graph_owner(&url, &name);
    edit_meta(&first, |meta| {
        meta.as_object_mut().unwrap().remove("workspace_id");
    });

    let reopened = Workspace::open_with_stores(&first, graph_stores(&config)).unwrap();
    reopened.save().unwrap();
    drop(reopened);
    let id = read_meta(&first)["workspace_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(graph_owner(&url, &name).as_deref(), Some(id.as_str()));

    let error = save_graph(&config, &second).err().expect("refused");
    assert!(
        error.to_string().contains("belongs to workspace"),
        "{error}"
    );
    remove_root(&first);
    remove_root(&second);
}

#[test]
fn the_first_save_of_a_new_graph_key_records_its_owner() {
    let Some(url) = database() else {
        return;
    };
    let name = unique("owner_new_graph");
    let config = GraphStoreConfig::new(&url);
    let _cleanup = GraphCleanup {
        url: url.clone(),
        key: name.clone(),
    };
    let root = root_in("only", &name);
    let workspace = save_graph(&config, &root).unwrap();
    // Saving again keeps the owner and the data.
    workspace.save().unwrap();
    drop(workspace);
    let id = read_meta(&root)["workspace_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(graph_owner(&url, &name).as_deref(), Some(id.as_str()));
    let reopened = Workspace::open_with_stores(&root, graph_stores(&config)).unwrap();
    assert_eq!(reopened.entities().len(), 2);
    drop(reopened);
    remove_root(&root);
}
