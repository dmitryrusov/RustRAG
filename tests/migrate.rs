//! Migration from a source file-backed working directory.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use rustrag::edition::Date;
use rustrag::store::records::{DocStatus, VectorKind};
use rustrag::store::Workspace;
use rustrag::{migrate_mongodb, migrate_source, Analyzer, Lemmatizer, MigrateOptions, MongoSource};
use serde_json::{json, Value};

fn temp_root(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "rustrag-migrate-{}-{name}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&path).unwrap();
    path
}

fn date(value: &str) -> Date {
    Date::parse(value).unwrap()
}

fn analyzer() -> Analyzer {
    Analyzer::new(Lemmatizer::new(None))
}

fn write_json(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_string_pretty(value).unwrap()).unwrap();
}

/// A NanoVectorDB file with `dim`-dimensional vectors.
fn vector_file(dim: usize, rows: Vec<Value>, vectors: &[Vec<f32>]) -> Value {
    let mut bytes = Vec::with_capacity(dim * 4 * vectors.len());
    for vector in vectors {
        assert_eq!(vector.len(), dim);
        for value in vector {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    json!({
        "embedding_dim": dim,
        "data": rows,
        "matrix": STANDARD.encode(bytes),
    })
}

/// Writes a small but complete the reference implementation store.
fn write_fixture(source: &Path, editions: Option<(&str, &str)>) {
    fs::create_dir_all(source).unwrap();
    let (old_extra, new_extra) = match editions {
        Some((old, new)) => (
            json!({"work": "gk_rf_395", "edition": old}),
            json!({"work": "gk_rf_395", "edition": new}),
        ),
        None => (json!({}), json!({})),
    };
    let mut old_doc = json!({
        "content": "Должник подлежит ответственности.",
        "file_path": "docs/old.txt"
    });
    let mut new_doc = json!({
        "content": "Должник не подлежит ответственности.",
        "file_path": "docs/new.txt"
    });
    merge(&mut old_doc, &old_extra);
    merge(&mut new_doc, &new_extra);
    write_json(
        &source.join("kv_store_full_docs.json"),
        &json!({"doc-old": old_doc, "doc-new": new_doc}),
    );
    write_json(
        &source.join("kv_store_text_chunks.json"),
        &json!({
            "chunk-old": {
                "content": "Должник подлежит ответственности.",
                "full_doc_id": "doc-old",
                "file_path": "docs/old.txt",
                "chunk_order_index": 0,
                "tokens": 6
            },
            "chunk-new": {
                "content": "Должник не подлежит ответственности.",
                "full_doc_id": "doc-new",
                "file_path": "docs/new.txt",
                "chunk_order_index": 0,
                "tokens": 6
            }
        }),
    );

    let graphml = r#"<?xml version="1.0" encoding="utf-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
  <key id="n0" for="node" attr.name="entity_type" attr.type="string"/>
  <key id="n1" for="node" attr.name="description" attr.type="string"/>
  <key id="n2" for="node" attr.name="source_id" attr.type="string"/>
  <key id="n3" for="node" attr.name="file_path" attr.type="string"/>
  <key id="e0" for="edge" attr.name="description" attr.type="string"/>
  <key id="e1" for="edge" attr.name="keywords" attr.type="string"/>
  <key id="e2" for="edge" attr.name="weight" attr.type="double"/>
  <key id="e3" for="edge" attr.name="source_id" attr.type="string"/>
  <key id="e4" for="edge" attr.name="file_path" attr.type="string"/>
  <graph edgedefault="undirected">
    <node id="Должник">
      <data key="n0">PERSON</data>
      <data key="n1">Должник по обязательству &amp; ответчик</data>
      <data key="n2">chunk-old&lt;SEP&gt;chunk-new</data>
      <data key="n3">docs/old.txt</data>
    </node>
    <node id="Кредитор">
      <data key="n0">PERSON</data>
      <data key="n1">Кредитор по обязательству</data>
      <data key="n2">chunk-new</data>
      <data key="n3">docs/new.txt</data>
    </node>
    <edge source="Кредитор" target="Должник">
      <data key="e0">требование кредитора</data>
      <data key="e1">долг, обязательство</data>
      <data key="e2">2.5</data>
      <data key="e3">chunk-old</data>
      <data key="e4">docs/old.txt</data>
    </edge>
  </graph>
</graphml>"#;
    fs::write(source.join("graph_chunk_entity_relation.graphml"), graphml).unwrap();

    write_json(
        &source.join("vdb_chunks.json"),
        &vector_file(
            2,
            vec![
                json!({"__id__": "chunk-old"}),
                json!({"__id__": "chunk-new"}),
            ],
            &[vec![1.0, 0.0], vec![0.0, 1.0]],
        ),
    );
    write_json(
        &source.join("vdb_entities.json"),
        &vector_file(
            2,
            vec![
                json!({"__id__": "ent-old", "entity_name": "Должник"}),
                json!({"__id__": "ent-new", "entity_name": "Кредитор"}),
            ],
            &[vec![1.0, 0.0], vec![0.0, 1.0]],
        ),
    );
    write_json(
        &source.join("vdb_relationships.json"),
        &vector_file(
            2,
            vec![json!({
                "__id__": "rel-old",
                "src_id": "Должник",
                "tgt_id": "Кредитор"
            })],
            &[vec![0.5, 0.5]],
        ),
    );
}

fn merge(target: &mut Value, extra: &Value) {
    let target = target.as_object_mut().unwrap();
    for (key, value) in extra.as_object().unwrap() {
        target.insert(key.clone(), value.clone());
    }
}

/// Two status rows (one full, one relying on defaults, one unknown) and three
/// cache rows (seconds, missing `return`, milliseconds).
fn write_sidecar_fixture(source: &Path) {
    write_json(
        &source.join("kv_store_doc_status.json"),
        &json!({
            "doc-old": {
                "track_id": "track-1",
                "chunks_list": ["chunk-old"],
                "status": "processed",
                "content_summary": "Должник подлежит",
                "content_length": 30,
                "chunks_count": 1,
                "created_at": "2024-01-01T00:00:00+00:00",
                "updated_at": "2024-01-02T00:00:00+00:00",
                "file_path": "docs/old.txt",
                "metadata": {"work": "gk_rf_395"},
                "error_msg": null
            },
            "doc-new": {
                "status": "failed",
                "chunks_list": ["chunk-new", "chunk-extra"],
                "error_msg": "parser exploded"
            },
            "doc-unknown": {
                "status": "preprocessed",
                "chunks_list": []
            }
        }),
    );
    write_json(
        &source.join("kv_store_llm_response_cache.json"),
        &json!({
            "mix:extract:abc123": {
                "return": "Ответ из кеша",
                "cache_type": "extract",
                "chunk_id": "chunk-old",
                "original_prompt": "Найди стороны",
                "queryparam": {"mode": "mix"},
                "create_time": 1_700_000_000i64
            },
            "mix:extract:def456": {
                "return": "",
                "cache_type": "extract"
            },
            "mix:query:ghi789": {
                "return": "Второй ответ",
                "create_time": 1_700_000_000_000i64
            }
        }),
    );
}

#[test]
fn migrates_doc_status_and_llm_cache() {
    let root = temp_root("status-cache");
    let source = root.join("source");
    write_fixture(&source, None);
    write_sidecar_fixture(&source);

    // A dry run counts the sidecar rows but creates nothing.
    let dry = root.join("dry-ws");
    let report = migrate_source(
        &source,
        &dry,
        &analyzer(),
        &MigrateOptions {
            dry_run: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(report.doc_statuses, 2, "{report:?}");
    assert_eq!(report.llm_cache, 2, "{report:?}");
    assert!(!dry.exists(), "dry run must not write anything");

    let workspace = root.join("ws");
    let report =
        migrate_source(&source, &workspace, &analyzer(), &MigrateOptions::default()).unwrap();
    assert_eq!(report.doc_statuses, 2, "{report:?}");
    assert_eq!(report.llm_cache, 2, "{report:?}");
    assert_eq!(report.skipped.get("doc_status_unknown_status"), Some(&1));
    assert_eq!(report.skipped.get("llm_cache_without_return"), Some(&1));
    assert!(
        report
            .warnings
            .iter()
            .any(|warning| warning.contains("not served for new queries")),
        "the non-servable key must be reported: {report:?}"
    );

    let workspace = Workspace::open(&workspace).unwrap();
    assert_eq!(workspace.doc_statuses().len(), 2);

    let full = workspace.doc_status("doc-old").expect("doc-old status");
    assert_eq!(full.track_id, "track-1");
    assert_eq!(full.status, DocStatus::Processed);
    assert_eq!(full.content_summary, "Должник подлежит");
    assert_eq!(full.content_length, 30);
    assert_eq!(full.chunks_count, 1);
    assert_eq!(full.created_at, "2024-01-01T00:00:00+00:00");
    assert_eq!(full.updated_at, "2024-01-02T00:00:00+00:00");
    assert_eq!(full.file_path, "docs/old.txt");
    assert_eq!(full.metadata, json!({"work": "gk_rf_395"}));
    assert_eq!(full.error_msg, None);

    let defaults = workspace.doc_status("doc-new").expect("doc-new status");
    assert_eq!(defaults.track_id, "");
    assert_eq!(defaults.status, DocStatus::Failed);
    assert_eq!(defaults.content_summary, "");
    assert_eq!(defaults.content_length, 0);
    assert_eq!(
        defaults.chunks_count, 2,
        "chunks_count falls back to the list"
    );
    assert_eq!(defaults.created_at, "");
    assert_eq!(defaults.updated_at, "");
    assert_eq!(defaults.file_path, "");
    assert_eq!(defaults.metadata, Value::Null);
    assert_eq!(defaults.error_msg.as_deref(), Some("parser exploded"));
    assert!(
        workspace.doc_status("doc-unknown").is_none(),
        "unknown statuses are skipped, not mapped to processed"
    );

    assert_eq!(
        workspace.llm_cache_get("mix:extract:abc123"),
        Some("Ответ из кеша")
    );
    assert_eq!(
        workspace.llm_cache_get("mix:query:ghi789"),
        Some("Второй ответ")
    );
    assert_eq!(workspace.llm_cache_get("mix:extract:def456"), None);
    let entries = workspace.llm_cache_entries();
    assert_eq!(entries.len(), 2);
    let seconds = entries
        .iter()
        .find(|entry| entry.key == "mix:extract:abc123")
        .unwrap();
    assert_eq!(seconds.created_at, 1_700_000_000);
    let millis = entries
        .iter()
        .find(|entry| entry.key == "mix:query:ghi789")
        .unwrap();
    assert_eq!(
        millis.created_at, 1_700_000_000,
        "milliseconds are normalized to seconds"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn forced_rerun_keeps_existing_status_rows_and_answers() {
    let root = temp_root("status-cache-force");
    let source = root.join("source");
    write_fixture(&source, None);
    write_sidecar_fixture(&source);
    let workspace = root.join("ws");
    let analyzer = analyzer();

    migrate_source(&source, &workspace, &analyzer, &MigrateOptions::default()).unwrap();

    // Make the target distinguish its own rows from the source fixture.
    let mut target = Workspace::open(&workspace).unwrap();
    target.llm_cache_put("mix:extract:abc123".into(), "TARGET".into());
    target.persist_llm_cache().unwrap();
    target.set_doc_status("doc-old", DocStatus::Failed, Some("target".into()));
    target.persist_statuses().unwrap();
    drop(target);

    let report = migrate_source(
        &source,
        &workspace,
        &analyzer,
        &MigrateOptions {
            force: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(report.doc_statuses, 0, "{report:?}");
    assert_eq!(report.llm_cache, 0, "{report:?}");
    assert_eq!(report.skipped.get("doc_status_exists"), Some(&2));
    assert_eq!(report.skipped.get("llm_cache_exists"), Some(&2));

    let workspace = Workspace::open(&workspace).unwrap();
    assert_eq!(workspace.doc_statuses().len(), 2);
    assert_eq!(workspace.llm_cache_entries().len(), 2);
    assert_eq!(
        workspace.llm_cache_get("mix:extract:abc123"),
        Some("TARGET"),
        "the target's answer wins over the migrated row"
    );
    let status = workspace.doc_status("doc-old").unwrap();
    assert_eq!(status.status, DocStatus::Failed);
    assert_eq!(status.error_msg.as_deref(), Some("target"));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn migrates_documents_chunks_graph_and_vectors() {
    let root = temp_root("full");
    let source = root.join("source");
    write_fixture(&source, None);
    let workspace = root.join("ws");

    let report =
        migrate_source(&source, &workspace, &analyzer(), &MigrateOptions::default()).unwrap();
    assert_eq!(report.documents, 2);
    assert_eq!(report.chunks, 2);
    assert_eq!(report.entities, 2);
    assert_eq!(report.relations, 1);
    assert_eq!(report.vectors.chunk, 2);
    assert_eq!(report.vectors.entity, 2);
    assert_eq!(report.vectors.relation, 1);
    assert_eq!(report.vectors.total(), 5);

    let workspace = Workspace::open(&workspace).unwrap();
    let info = workspace.info();
    assert_eq!(info.documents, 2);
    assert_eq!(info.chunks, 2);
    assert_eq!(info.entities, 2);
    assert_eq!(info.relations, 1);
    assert_eq!(info.vectors, 5);

    let chunk = workspace.chunk("chunk-old").unwrap();
    assert_eq!(chunk.document_id, "doc-old");
    assert!(!chunk.terms.is_empty(), "BM25 terms must be rebuilt");

    let entity = workspace
        .entities()
        .iter()
        .find(|entity| entity.name == "Должник")
        .unwrap();
    assert_eq!(entity.entity_type, "PERSON");
    assert_eq!(entity.description, "Должник по обязательству & ответчик");
    assert_eq!(entity.source_ids, ["chunk-old", "chunk-new"]);

    let relation = &workspace.relations()[0];
    assert_eq!(relation.src, "Должник");
    assert_eq!(relation.tgt, "Кредитор");
    assert_eq!(relation.weight, 2.5);
    assert_eq!(relation.keywords, "долг, обязательство");

    let relation_vector = workspace
        .vectors()
        .iter()
        .find(|vector| vector.kind == VectorKind::Relation)
        .unwrap();
    assert_eq!(relation_vector.id, "Должник→Кредитор");
    assert_eq!(relation_vector.vector, vec![0.5, 0.5]);

    let hits = workspace.search_bm25(
        &analyzer().analyze("ответственности", None),
        5,
        date("2026-01-01"),
    );
    assert_eq!(hits.len(), 2, "both chunks are visible without editions");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn dry_run_parses_without_creating_a_workspace() {
    let root = temp_root("dry");
    let source = root.join("source");
    write_fixture(&source, None);
    let workspace = root.join("ws");
    let options = MigrateOptions {
        dry_run: true,
        ..Default::default()
    };

    let report = migrate_source(&source, &workspace, &analyzer(), &options).unwrap();
    assert!(report.dry_run);
    assert_eq!(report.chunks, 2);
    assert_eq!(report.vectors.total(), 5);
    assert!(!workspace.exists(), "dry run must not write anything");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn rejects_a_directory_without_source_chunks() {
    let root = temp_root("missing");
    let workspace = root.join("ws");
    let error =
        migrate_source(&root, &workspace, &analyzer(), &MigrateOptions::default()).unwrap_err();
    assert!(error.to_string().contains("kv_store_text_chunks.json"));
    assert!(!workspace.exists());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn edition_metadata_closes_the_older_document() {
    let root = temp_root("editions");
    let source = root.join("source");
    write_fixture(&source, Some(("2020-01-01", "2024-01-01")));
    let workspace = root.join("ws");

    migrate_source(&source, &workspace, &analyzer(), &MigrateOptions::default()).unwrap();
    let workspace = Workspace::open(&workspace).unwrap();
    let analyzer = analyzer();
    let negation = analyzer
        .analyze("не подлежит", None)
        .body
        .into_iter()
        .find(|term| term.starts_with("не_"))
        .expect("negation marker");

    let old = workspace.search_terms(std::slice::from_ref(&negation), 5, date("2020-06-01"));
    assert!(old.is_empty(), "the 2020 edition has no negation");
    let new = workspace.search_terms(&[negation], 5, date("2024-06-01"));
    assert_eq!(new.len(), 1, "the 2024 edition is the current one");

    // Graph records inherit the windows of their source chunks. A shared
    // entity is visible from the earliest edition; a newer-only entity and
    // the edge scoped to the old chunk keep their own start dates.
    let entity = |name: &str| {
        workspace
            .entities()
            .iter()
            .find(|entity| entity.name == name)
            .unwrap_or_else(|| panic!("entity {name}"))
    };
    assert_eq!(
        entity("Должник").window.valid_from,
        Some(date("2020-01-01"))
    );
    assert_eq!(
        entity("Кредитор").window.valid_from,
        Some(date("2024-01-01"))
    );
    assert_eq!(
        workspace.relations()[0].window.valid_from,
        Some(date("2020-01-01"))
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn equal_import_dates_do_not_hide_documents() {
    let root = temp_root("equal");
    let source = root.join("source");
    write_fixture(&source, None);
    let workspace = root.join("ws");
    let options = MigrateOptions {
        work: Some("gk_rf_395".into()),
        edition: Some(date("2024-01-01")),
        ..Default::default()
    };

    migrate_source(&source, &workspace, &analyzer(), &options).unwrap();
    let workspace = Workspace::open(&workspace).unwrap();
    assert!(workspace.documents().iter().all(|document| {
        document.work.as_deref() == Some("gk_rf_395")
            && document.window.valid_from == Some(date("2024-01-01"))
            && document.window.valid_to.is_none()
    }));
    let hits = workspace.search_bm25(
        &analyzer().analyze("ответственности", None),
        5,
        date("2024-06-01"),
    );
    assert_eq!(hits.len(), 2);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn reads_the_legacy_f16_zlib_vector_field() {
    let root = temp_root("legacy");
    let source = root.join("source");
    fs::create_dir_all(&source).unwrap();
    write_json(
        &source.join("kv_store_text_chunks.json"),
        &json!({
            "chunk-old": {
                "content": "Должник подлежит ответственности.",
                "full_doc_id": "doc-old",
                "file_path": "docs/old.txt",
                "chunk_order_index": 0
            },
            "chunk-empty": {"content": "   "}
        }),
    );

    let mut compressed = Vec::new();
    for bits in [0x3c00u16, 0x3800u16] {
        compressed.extend_from_slice(&bits.to_le_bytes());
    }
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&compressed).unwrap();
    let encoded = STANDARD.encode(encoder.finish().unwrap());
    write_json(
        &source.join("vdb_chunks.json"),
        &json!({
            "embedding_dim": 2,
            "data": [{"__id__": "chunk-old", "vector": encoded}]
        }),
    );

    let workspace = root.join("ws");
    let report =
        migrate_source(&source, &workspace, &analyzer(), &MigrateOptions::default()).unwrap();
    assert_eq!(report.chunks, 1);
    assert_eq!(report.skipped.get("chunks_without_content"), Some(&1));
    assert_eq!(report.vectors.chunk, 1);

    let workspace = Workspace::open(&workspace).unwrap();
    let vector = &workspace.vectors()[0];
    assert_eq!(vector.kind, VectorKind::Chunk);
    assert_eq!(vector.id, "chunk-old");
    assert_eq!(vector.vector, vec![1.0, 0.5]);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn falls_back_to_vector_metadata_without_graphml() {
    let root = temp_root("no-graphml");
    let source = root.join("source");
    write_fixture(&source, None);
    fs::remove_file(source.join("graph_chunk_entity_relation.graphml")).unwrap();
    let workspace = root.join("ws");

    let report =
        migrate_source(&source, &workspace, &analyzer(), &MigrateOptions::default()).unwrap();
    assert_eq!(report.entities, 2);
    assert_eq!(report.relations, 1);
    assert!(
        report
            .warnings
            .iter()
            .any(|warning| warning.contains("vector-store metadata")),
        "the fallback must be visible in the report"
    );

    let workspace = Workspace::open(&workspace).unwrap();
    assert!(workspace
        .entities()
        .iter()
        .any(|entity| entity.name == "Должник"));
    assert_eq!(workspace.relations()[0].src, "Должник");
    assert_eq!(workspace.relations()[0].tgt, "Кредитор");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_forced_second_run_does_not_duplicate_graph_records() {
    let root = temp_root("force");
    let source = root.join("source");
    write_fixture(&source, None);
    let workspace = root.join("ws");
    let analyzer = analyzer();

    migrate_source(&source, &workspace, &analyzer, &MigrateOptions::default()).unwrap();
    let error =
        migrate_source(&source, &workspace, &analyzer, &MigrateOptions::default()).unwrap_err();
    assert!(error.to_string().contains("--force"));

    let options = MigrateOptions {
        force: true,
        ..Default::default()
    };
    let report = migrate_source(&source, &workspace, &analyzer, &options).unwrap();
    assert_eq!(report.entities, 0, "existing entities are not duplicated");
    assert_eq!(report.relations, 0);

    let workspace = Workspace::open(&workspace).unwrap();
    assert_eq!(workspace.entities().len(), 2);
    assert_eq!(workspace.relations().len(), 1);
    assert_eq!(workspace.chunks().len(), 2);
    assert_eq!(workspace.vectors().len(), 5);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn mongo_source_debug_hides_the_password() {
    let source = MongoSource {
        url: "mongodb://rustrag:secret@127.0.0.1:27017/lightrag".into(),
        workspace: Some("legal".into()),
    };
    let debug = format!("{source:?}");
    assert!(!debug.contains("secret"), "{debug}");
    assert!(
        debug.contains("rustrag:***@127.0.0.1:27017/lightrag"),
        "{debug}"
    );
    assert!(debug.contains("legal"), "{debug}");

    let plain = MongoSource::new("mongodb://127.0.0.1:27017/lightrag");
    assert_eq!(plain.workspace, None);
    assert!(format!("{plain:?}").contains("mongodb://127.0.0.1:27017/lightrag"));
}

#[cfg(not(feature = "migrate-mongodb"))]
#[test]
fn mongo_import_names_the_feature_without_it() {
    let root = temp_root("mongo-off");
    let workspace = root.join("ws");
    let error = migrate_mongodb(
        &MongoSource::new("mongodb://127.0.0.1:1/lightrag"),
        &workspace,
        &analyzer(),
        &MigrateOptions::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("migrate-mongodb"), "{error}");
    assert!(!workspace.exists());
    let _ = fs::remove_dir_all(&root);
}

#[cfg(feature = "migrate-mongodb")]
#[tokio::test]
async fn mongo_import_refuses_a_nested_async_runtime() {
    let root = temp_root("mongo-runtime");
    let workspace = root.join("ws");
    let error = migrate_mongodb(
        &MongoSource::new("mongodb://127.0.0.1:1/lightrag"),
        &workspace,
        &analyzer(),
        &MigrateOptions::default(),
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("blocking"),
        "the importer must refuse an async caller before connecting: {error}"
    );
    assert!(
        !workspace.exists(),
        "the refusal must not create a workspace"
    );

    let _ = fs::remove_dir_all(&root);
}
