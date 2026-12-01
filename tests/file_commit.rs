//! Atomic commit of a file workspace.
//!
//! A save writes every record into a fresh generation directory and then
//! replaces `meta.json`, which names the generation. A crash before that replace
//! leaves the previous generation in force; this test simulates the unfinished
//! directory and proves it is ignored. It also checks that a version 1
//! workspace (records at the root) still opens and migrates on its next save.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

use rustrag::edition::{Date, DocumentMeta};
use rustrag::store::records::DocStatus;
use rustrag::store::{index_document, AssetRecord, IndexOptions, Workspace};
use rustrag::{Analyzer, Lemmatizer};

fn temp_root(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "rustrag-file-commit-{}-{label}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&root).unwrap();
    root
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

fn meta(root: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(root.join("meta.json")).unwrap()).unwrap()
}

fn generation(meta: &Value) -> String {
    meta["generation"].as_str().unwrap().to_string()
}

#[test]
fn commits_through_a_generation_and_ignores_an_unfinished_one() {
    let root = temp_root("generation");
    let mut workspace = Workspace::create(&root).unwrap();
    index_document(
        &mut workspace,
        "Должник обязан возместить убытки кредитора.",
        "doc.txt",
        DocumentMeta::default(),
        &analyzer(),
        &options(),
    )
    .unwrap();
    workspace.save().unwrap();

    let first = meta(&root);
    assert_eq!(first["version"], 2);
    let first_generation = generation(&first);
    assert!(root.join(&first_generation).is_dir());
    assert!(root.join(&first_generation).join("chunks.jsonl").exists());
    assert!(!root.join("chunks.jsonl").exists());
    assert_eq!(workspace.data_dir(), root.join(&first_generation));

    // Simulate a save that wrote its generation and then crashed before the
    // metadata replace: the half-written directory must not be observed.
    let crash = root.join("gen-999999999999-1");
    fs::create_dir_all(&crash).unwrap();
    fs::write(crash.join("chunks.jsonl"), b"not json\n").unwrap();
    fs::write(crash.join("documents.jsonl"), b"not json\n").unwrap();
    // A directory that merely starts with `gen-` is not ours to remove.
    let unrelated = root.join("gen-notes");
    fs::create_dir_all(&unrelated).unwrap();
    fs::write(unrelated.join("readme.txt"), b"keep me").unwrap();
    drop(workspace);

    let mut reopened = Workspace::open(&root).unwrap();
    assert_eq!(reopened.documents().len(), 1);
    assert_eq!(reopened.chunks().len(), 1);
    assert_eq!(reopened.data_dir(), root.join(&first_generation));

    // The next save commits a new generation, removes the old one and the
    // unfinished directory, and points the live handle at the new generation.
    index_document(
        &mut reopened,
        "Кредитор вправе требовать неустойку с должника.",
        "second.txt",
        DocumentMeta::default(),
        &analyzer(),
        &options(),
    )
    .unwrap();
    // The answer cache is persisted separately, but a generation commit must
    // carry it forward instead of reclaiming it with the old directory.
    reopened.llm_cache_put("cache-key".into(), "cached answer".into());
    reopened.persist_llm_cache().unwrap();
    reopened.save().unwrap();
    let second_generation = generation(&meta(&root));
    assert_ne!(second_generation, first_generation);
    assert_eq!(reopened.data_dir(), root.join(&second_generation));
    assert!(!root.join(&first_generation).exists());
    assert!(!crash.exists());
    assert!(
        unrelated.exists(),
        "an unrelated gen- directory must survive"
    );

    // A status write after the save must land in the committed generation,
    // not in the reclaimed one.
    let document = reopened.documents()[0].id.clone();
    assert!(reopened.set_doc_status(&document, DocStatus::Failed, Some("test".into())));
    reopened.persist_statuses().unwrap();
    drop(reopened);

    let inspected = Workspace::open(&root).unwrap();
    assert_eq!(
        inspected.doc_status(&document).unwrap().status,
        DocStatus::Failed
    );
    assert_eq!(inspected.llm_cache_get("cache-key"), Some("cached answer"));
    assert_eq!(inspected.data_dir(), root.join(&second_generation));
    drop(inspected);

    let _ = fs::remove_dir_all(root);
}

#[test]
fn opens_a_version_one_workspace_and_migrates_it_on_save() {
    let root = temp_root("legacy");
    let mut workspace = Workspace::create(&root).unwrap();
    index_document(
        &mut workspace,
        "Арендатор вправе расторгнуть договор при неустойке.",
        "rent.txt",
        DocumentMeta {
            work: Some("договор".into()),
            edition: Some(Date::parse("2020-01-01").unwrap()),
            ..Default::default()
        },
        &analyzer(),
        &options(),
    )
    .unwrap();
    workspace.save().unwrap();
    let data = workspace.data_dir();
    drop(workspace);

    // Rebuild the pre-0.53 layout: records at the root, version 1, no
    // generation pointer.
    for name in [
        "documents.jsonl",
        "doc_status.jsonl",
        "llm_cache.jsonl",
        "chunks.jsonl",
        "entities.jsonl",
        "relations.jsonl",
        "vectors.bin",
    ] {
        let source = data.join(name);
        if source.exists() {
            fs::copy(&source, root.join(name)).unwrap();
        }
    }
    let mut legacy = meta(&root);
    legacy["version"] = serde_json::json!(1);
    legacy.as_object_mut().unwrap().remove("generation");
    fs::write(
        root.join("meta.json"),
        serde_json::to_vec_pretty(&legacy).unwrap(),
    )
    .unwrap();
    fs::remove_dir_all(&data).unwrap();

    let reopened = Workspace::open(&root).unwrap();
    assert_eq!(reopened.documents().len(), 1);
    assert_eq!(reopened.chunks().len(), 1);
    assert_eq!(reopened.data_dir(), root);
    reopened.save().unwrap();
    let migrated = meta(&root);
    assert_eq!(migrated["version"], 2);
    let new_generation = generation(&migrated);
    assert!(root.join(&new_generation).join("chunks.jsonl").exists());
    assert!(!root.join("chunks.jsonl").exists());

    let _ = fs::remove_dir_all(root);
}

#[test]
fn assets_survive_a_generation_commit() {
    let root = temp_root("assets");
    let mut workspace = Workspace::create(&root).unwrap();
    index_document(
        &mut workspace,
        "Договор с печатью организации.",
        "doc.txt",
        DocumentMeta::default(),
        &analyzer(),
        &options(),
    )
    .unwrap();
    let document = workspace.documents()[0].id.clone();
    let bytes = b"\x89PNG\r\n\x1a\nfile-asset";
    let asset = AssetRecord::from_bytes(bytes, "image/png", "media/image1.png", "Печать");
    assert_eq!(workspace.add_assets(vec![asset.clone()], &document), 1);
    assert!(workspace.set_asset_description(
        &asset.id,
        "Печать организации".into(),
        Some("openai:mock-vl".into())
    ));
    workspace.save().unwrap();
    drop(workspace);

    let reopened = Workspace::open(&root).unwrap();
    assert_eq!(reopened.assets().len(), 1);
    let stored = reopened.asset(&asset.id).unwrap();
    assert_eq!(stored.bytes().unwrap(), bytes);
    assert_eq!(stored.description, "Печать организации");
    assert_eq!(stored.document_ids, vec![document]);
    drop(reopened);

    let mut cleared = Workspace::open(&root).unwrap();
    cleared.clear().unwrap();
    cleared.save().unwrap();
    drop(cleared);
    assert!(Workspace::open(&root).unwrap().assets().is_empty());
    let _ = fs::remove_dir_all(root);
}

#[test]
fn refuses_a_generation_that_escapes_the_workspace() {
    let root = temp_root("unsafe");
    let workspace = Workspace::create(&root).unwrap();
    drop(workspace);
    let mut broken = meta(&root);
    broken["generation"] = serde_json::json!("../outside");
    fs::write(
        root.join("meta.json"),
        serde_json::to_vec_pretty(&broken).unwrap(),
    )
    .unwrap();

    let error = match Workspace::open(&root) {
        Ok(_) => panic!("a generation that escapes the workspace must be refused"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("invalid workspace generation"), "{error}");
    let _ = fs::remove_dir_all(root);
}
