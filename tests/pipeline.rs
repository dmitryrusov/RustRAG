//! Pipeline round-trip, persistence and graph edits.

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use rustrag::pipeline::{embed_query, index_document, LocalEmbedder, PipelineConfig};
use rustrag::retrieval::{RetrievalMode, RetrievalOptions, RetrievalQuery};
use rustrag::store::records::VectorKind;
use rustrag::store::{EntityEdit, IndexOptions, RelationEdit, Workspace};
use rustrag::{Analyzer, Date, DocumentMeta, Lemmatizer};

fn temp_root(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "rustrag-pipeline-{}-{name}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&path).unwrap();
    path
}

fn analyzer() -> Analyzer {
    Analyzer::new(Lemmatizer::new(None))
}

const TEXT: &str = "Должник ООО «Ромашка» не исполнил обязательство по договору поставки. \
                    Суд применил ст. 395 ГК РФ и взыскал задолженность.";

#[test]
fn chunk_document_attaches_heading_paths() {
    let text = "# Договор\n\n## Раздел 1\n\nДолжник обязан вернуть долг по договору поставки. \
                Суд рассмотрел спор и взыскал задолженность.";
    let (_, chunks) = rustrag::store::chunk_document(
        text,
        "docs/dogovor.md",
        DocumentMeta::default(),
        &analyzer(),
        &IndexOptions {
            size: 40,
            overlap: 0,
            ..IndexOptions::default()
        },
    )
    .unwrap();
    assert!(
        chunks
            .iter()
            .any(|chunk| chunk.content_headings.as_deref() == Some("Договор → Раздел 1")),
        "{:?}",
        chunks
            .iter()
            .map(|chunk| (&chunk.content, &chunk.content_headings))
            .collect::<Vec<_>>()
    );
}

#[test]
fn pipeline_settings_and_vectors_survive_reopen() {
    let root = temp_root("reopen");
    let mut workspace = Workspace::create(&root).unwrap();
    let config = PipelineConfig::new(true, 128);
    let report = index_document(
        &mut workspace,
        TEXT,
        "docs/claim.txt",
        DocumentMeta::default(),
        &analyzer(),
        &IndexOptions::default(),
        config.clone(),
    )
    .unwrap();
    assert!(report.entities > 0);
    assert!(report.relations > 0);
    assert_eq!(workspace.entities().len(), report.entities);
    workspace.save().unwrap();

    let workspace = Workspace::open(&root).unwrap();
    assert_eq!(workspace.pipeline_config(), Some(config));
    assert!(workspace
        .vectors()
        .iter()
        .any(|vector| vector.kind == VectorKind::Chunk));
    let query = embed_query(&workspace, &analyzer(), "должник не исполнил").unwrap();
    assert_eq!(query.len(), 128);
    let result = workspace.retrieve(
        &RetrievalOptions {
            mode: RetrievalMode::Mix,
            top_k: 10,
            chunk_top_k: 10,
            ..Default::default()
        },
        &RetrievalQuery {
            low_keywords: "должник".into(),
            high_keywords: "должник".into(),
            low_vector: Some(query.clone()),
            high_vector: Some(query.clone()),
            query_vector: Some(query),
        },
        Date::today(),
        0.0,
    );
    assert!(!result.chunks.is_empty());
    assert!(result.chunks[0].chunk.content.contains("Ромашка"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn entity_rename_repoints_relations_and_vectors() {
    let root = temp_root("rename");
    let mut workspace = Workspace::create(&root).unwrap();
    let config = PipelineConfig::new(true, 96);
    index_document(
        &mut workspace,
        TEXT,
        "docs/claim.txt",
        DocumentMeta::default(),
        &analyzer(),
        &IndexOptions::default(),
        config,
    )
    .unwrap();
    let entity = workspace
        .entities()
        .iter()
        .find(|entity| entity.name.contains("Ромашка"))
        .unwrap()
        .clone();
    let old_name = entity.name.clone();
    let embedder = LocalEmbedder::new(96);

    let edited = workspace
        .edit_entity(
            &EntityEdit {
                name: old_name.clone(),
                rename_to: Some("Ромашка".into()),
                description: Some("организация-должник".into()),
                allow_merge: true,
                ..Default::default()
            },
            Some(&analyzer()),
            Some(&embedder),
        )
        .unwrap();
    assert_eq!(edited.name, "Ромашка");
    assert!(edited.description.contains("организация-должник"));
    assert!(!workspace
        .entities()
        .iter()
        .any(|entity| entity.name == old_name));
    assert!(workspace
        .entities()
        .iter()
        .any(|entity| entity.name == "Ромашка"));
    assert!(!workspace
        .relations()
        .iter()
        .any(|relation| relation.src == old_name || relation.tgt == old_name));
    assert!(!workspace
        .vectors()
        .iter()
        .any(|vector| vector.kind == VectorKind::Entity && vector.id == old_name));
    assert!(workspace
        .vectors()
        .iter()
        .any(|vector| vector.kind == VectorKind::Entity && vector.id == "Ромашка"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn relation_edit_enforces_evidence_floor_and_reembeds() {
    let root = temp_root("relation");
    let mut workspace = Workspace::create(&root).unwrap();
    index_document(
        &mut workspace,
        TEXT,
        "docs/claim.txt",
        DocumentMeta::default(),
        &analyzer(),
        &IndexOptions::default(),
        PipelineConfig::new(true, 64),
    )
    .unwrap();
    let relation = workspace.relations().first().unwrap().clone();
    let embedder = LocalEmbedder::new(64);
    let edited = workspace
        .edit_relation(
            &RelationEdit {
                src: relation.src.clone(),
                tgt: relation.tgt.clone(),
                description: Some("проверенная связь".into()),
                keywords: Some("договор".into()),
                weight: Some(2.0),
            },
            Some(&analyzer()),
            Some(&embedder),
        )
        .unwrap();
    assert_eq!(edited.description, "проверенная связь");
    assert_eq!(edited.keywords, "договор");
    assert_eq!(edited.weight, 2.0);
    let error = workspace
        .edit_relation(
            &RelationEdit {
                src: relation.src.clone(),
                tgt: relation.tgt.clone(),
                weight: Some(0.1),
                ..Default::default()
            },
            None,
            None,
        )
        .unwrap_err();
    assert!(error.to_string().contains("below evidence"), "{error}");
    let _ = fs::remove_dir_all(root);
}

#[test]
fn pipeline_can_embed_without_extracting() {
    let root = temp_root("embed-only");
    let mut workspace = Workspace::create(&root).unwrap();
    let report = index_document(
        &mut workspace,
        "Трудовой договор расторгнут по соглашению сторон.",
        "docs/labor.txt",
        DocumentMeta::default(),
        &analyzer(),
        &IndexOptions::default(),
        PipelineConfig::new(false, 32),
    )
    .unwrap();
    assert!(report.chunks > 0);
    assert_eq!(report.entities, 0);
    assert_eq!(report.relations, 0);
    assert!(workspace.entities().is_empty());
    assert!(workspace
        .vectors()
        .iter()
        .all(|vector| vector.kind == VectorKind::Chunk));
    let _ = fs::remove_dir_all(root);
}
