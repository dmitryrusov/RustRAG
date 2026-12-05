//! Tests for deletion, reopening and graph edits.
//!
//! Split from the implementation so `maintenance.rs` stays under the project's
//! file-size ceiling and the public API is easier to scan.

use super::*;

use crate::edition::{Date, DocumentMeta};
use crate::store::records::DocumentRecord;
use crate::store::{IndexOptions, StoredChunk, Workspace};

fn temp(name: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "rustrag-maint-{}-{name}-{nanos}",
        std::process::id()
    ))
}

fn meta(from: &str, to: Option<&str>) -> DocumentMeta {
    DocumentMeta {
        valid_from: Some(Date::parse(from).unwrap()),
        valid_to: to.map(|value| Date::parse(value).unwrap()),
        ..Default::default()
    }
}

#[test]
fn deleting_a_document_removes_its_records_and_reopens_the_older_edition() {
    let root = temp("delete");
    let mut workspace = Workspace::create(&root).unwrap();
    let analyzer = Analyzer::new(crate::ru_lemma::Lemmatizer::new(None));
    let options = IndexOptions::default();
    crate::store::index_document(
        &mut workspace,
        "Редакция первая, долг подлежит взысканию.",
        "docs/old.txt",
        DocumentMeta {
            work: Some("gk_rf_395".into()),
            ..meta("2020-01-01", None)
        },
        &analyzer,
        &options,
    )
    .unwrap();
    crate::store::index_document(
        &mut workspace,
        "Редакция вторая, долг не подлежит взысканию.",
        "docs/new.txt",
        DocumentMeta {
            work: Some("gk_rf_395".into()),
            ..meta("2024-01-01", None)
        },
        &analyzer,
        &options,
    )
    .unwrap();
    assert_eq!(workspace.documents().len(), 2);
    let old = workspace
        .documents()
        .iter()
        .find(|document| document.source == "docs/old.txt")
        .unwrap()
        .clone();
    assert_eq!(
        old.window.valid_to,
        Some(Date::parse("2024-01-01").unwrap())
    );

    let new = workspace
        .documents()
        .iter()
        .find(|document| document.source == "docs/new.txt")
        .unwrap()
        .id
        .clone();
    let report = workspace.remove_documents(&[new]).unwrap();
    assert_eq!(report.documents, 1);
    assert!(report.chunks >= 1);
    let old = workspace
        .documents()
        .iter()
        .find(|document| document.source == "docs/old.txt")
        .unwrap();
    assert_eq!(old.window.valid_to, None);
    assert!(workspace
        .chunks()
        .iter()
        .all(|chunk| chunk.window.valid_to.is_none()));
    assert!(workspace
        .search_bm25(&analyzer.analyze("подлежит", None), 1, Date::today())
        .iter()
        .any(|hit| hit.chunk.document_id == old.id));
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn shared_chunk_and_vector_survive_deleting_one_owner() {
    let root = temp("shared");
    let mut workspace = Workspace::create(&root).unwrap();
    let shared = StoredChunk {
        id: "chunk-shared".into(),
        document_id: "doc-a".into(),
        content: "Общая норма права.".into(),
        file_path: "docs/shared.txt".into(),
        document_ids: vec!["doc-a".into(), "doc-b".into()],
        terms: vec!["общий".into(), "норма".into(), "право".into()],
        ..Default::default()
    };
    let mut first = shared.clone();
    first.id = "chunk-a".into();
    first.document_ids = vec!["doc-a".into()];
    let mut second = shared.clone();
    second.id = "chunk-b".into();
    second.document_ids = vec!["doc-b".into()];
    let vector = VectorRecord {
        kind: VectorKind::Chunk,
        id: "chunk-shared".into(),
        vector: vec![1.0, 0.0],
    };
    workspace
        .add_document(
            DocumentRecord {
                id: "doc-a".into(),
                source: "docs/a.txt".into(),
                content_hash: "a".into(),
                declared_to: None,
                ..Default::default()
            },
            vec![first, shared.clone()],
            Vec::new(),
            Vec::new(),
            vec![vector.clone()],
        )
        .unwrap();
    workspace
        .add_document(
            DocumentRecord {
                id: "doc-b".into(),
                source: "docs/b.txt".into(),
                content_hash: "b".into(),
                declared_to: None,
                ..Default::default()
            },
            vec![second, shared],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
    let ids = |workspace: &Workspace, document: &str| -> Vec<String> {
        workspace
            .document_chunks(document)
            .iter()
            .map(|chunk| chunk.id.clone())
            .collect()
    };
    assert_eq!(ids(&workspace, "doc-a"), ["chunk-a", "chunk-shared"]);
    assert_eq!(ids(&workspace, "doc-b"), ["chunk-shared", "chunk-b"]);
    assert_eq!(workspace.doc_status("doc-a").unwrap().chunks_count, 2);
    let report = workspace.remove_documents(&["doc-a".to_string()]).unwrap();
    assert_eq!(report.documents, 1);
    assert!(ids(&workspace, "doc-a").is_empty());
    assert_eq!(ids(&workspace, "doc-b"), ["chunk-shared", "chunk-b"]);
    let kept = workspace.chunk("chunk-shared").unwrap();
    assert_eq!(kept.document_id, "doc-b");
    assert!(!kept.shared);
    assert_eq!(kept.document_ids, vec!["doc-b".to_string()]);
    assert!(workspace
        .vectors()
        .iter()
        .any(|record| record.kind == VectorKind::Chunk && record.id == "chunk-shared"));
    assert!(workspace.chunk("chunk-a").is_none());
    assert!(workspace.chunk("chunk-b").is_some());
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn clear_removes_everything() {
    let root = temp("clear");
    let mut workspace = Workspace::create(&root).unwrap();
    crate::store::index_document(
        &mut workspace,
        "Текст для очистки.",
        "docs/a.txt",
        DocumentMeta::default(),
        &Analyzer::new(crate::ru_lemma::Lemmatizer::new(None)),
        &IndexOptions::default(),
    )
    .unwrap();
    let report = workspace.clear().unwrap();
    assert_eq!(report.documents, 1);
    assert_eq!(workspace.info().chunks, 0);
    assert_eq!(workspace.info().documents, 0);
    assert!(workspace
        .search_bm25(&crate::bm25::Analysis::default(), 5, Date::today())
        .is_empty());
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn graph_create_delete_and_merge_keep_the_store_consistent() {
    let root = temp("graph_crud");
    let mut workspace = Workspace::create(&root).unwrap();
    let analyzer = Analyzer::new(crate::ru_lemma::Lemmatizer::new(None));

    let debtor = workspace
        .create_entity(
            &EntityCreate {
                name: "Должник".into(),
                entity_type: "PERSON".into(),
                description: "не исполнил обязательство".into(),
                source_ids: vec!["chunk-a".into(), " chunk-a ".into(), "chunk-b".into()],
                ..EntityCreate::default()
            },
            Some(&analyzer),
            None,
        )
        .unwrap();
    assert_eq!(debtor.source_ids, ["chunk-a", "chunk-b"]);

    let duplicate = workspace.create_entity(
        &EntityCreate {
            name: "Должник".into(),
            ..EntityCreate::default()
        },
        Some(&analyzer),
        None,
    );
    assert!(duplicate.is_err());

    let creditor = workspace
        .create_entity(
            &EntityCreate {
                name: "Кредитор".into(),
                description: "требует исполнения".into(),
                ..EntityCreate::default()
            },
            Some(&analyzer),
            None,
        )
        .unwrap();
    assert_eq!(creditor.entity_type, "UNKNOWN");

    let relation = workspace
        .create_relation(
            &RelationCreate {
                src: "Кредитор".into(),
                tgt: "Должник".into(),
                description: "требование".into(),
                source_ids: vec!["chunk-a".into()],
                ..RelationCreate::default()
            },
            Some(&analyzer),
            None,
        )
        .unwrap();
    // Undirected edges are stored as a sorted pair.
    assert_eq!(relation.src, "Должник");
    assert_eq!(relation.tgt, "Кредитор");
    assert_eq!(relation.weight, 1.0);

    let missing = workspace.create_relation(
        &RelationCreate {
            src: "Должник".into(),
            tgt: "Гарант".into(),
            ..RelationCreate::default()
        },
        Some(&analyzer),
        None,
    );
    assert!(missing.is_err());

    let merge = workspace
        .merge_entities(
            &["Кредитор".to_string()],
            "Заимодавец",
            Some(&analyzer),
            None,
        )
        .unwrap();
    assert_eq!(merge.entity_name, "Заимодавец");
    assert_eq!(merge.deleted_entities, ["Кредитор"]);
    assert_eq!(merge.relationships_transferred, 1);
    assert!(workspace
        .relations()
        .iter()
        .any(|relation| relation.src == "Должник" && relation.tgt == "Заимодавец"));

    let deleted = workspace.delete_relation("Заимодавец", "Должник").unwrap();
    assert_eq!(deleted.relations, 1);
    assert!(workspace.relations().is_empty());

    let deleted = workspace.delete_entity("Должник").unwrap();
    assert_eq!(deleted.entities, 1);
    assert!(workspace.delete_entity("Должник").is_err());

    let _ = std::fs::remove_dir_all(root);
}
