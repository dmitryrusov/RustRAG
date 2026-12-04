//! File-backed workspace: round-trip, date filter, dedup and retrieval.

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use rustrag::bm25::Analysis;
use rustrag::edition::{Date, DocumentMeta};
use rustrag::retrieval::select::ChunkPick;
use rustrag::retrieval::{RetrievalMode, RetrievalOptions, RetrievalQuery};
use rustrag::store::records::{
    DocumentRecord, StoredChunk, StoredEntity, StoredRelation, VectorKind, VectorRecord, Window,
};
use rustrag::store::Workspace;

fn temp_workspace(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "rustrag-store-{}-{name}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&path).unwrap();
    path
}

fn date(value: &str) -> Date {
    Date::parse(value).unwrap()
}

fn window(from: Option<&str>, to: Option<&str>) -> Window {
    Window {
        valid_from: from.map(date),
        valid_to: to.map(date),
    }
}

fn chunk(
    id: &str,
    content: &str,
    terms: &[&str],
    keywords: &[&str],
    window: Window,
) -> StoredChunk {
    StoredChunk {
        id: id.into(),
        document_id: format!("doc-{id}"),
        content: content.into(),
        file_path: "docs/legal.md".into(),
        window,
        shared: false,
        document_ids: vec![format!("doc-{id}")],
        terms: terms.iter().map(|term| term.to_string()).collect(),
        keywords: keywords.iter().map(|term| term.to_string()).collect(),
        content_headings: None,
    }
}

fn document(id: &str, window: Window) -> DocumentRecord {
    DocumentRecord {
        id: id.into(),
        source: "docs/legal.md".into(),
        content_hash: id.into(),
        work: Some("gk_rf_395".into()),
        code: Some("gk_rf".into()),
        window,
        declared_to: window.valid_to,
    }
}

fn analysis(terms: &[&str]) -> Analysis {
    Analysis {
        body: terms.iter().map(|term| term.to_string()).collect(),
        keywords: Vec::new(),
    }
}

#[test]
fn workspace_round_trip_and_bm25_date_filter() {
    let root = temp_workspace("roundtrip");
    let old_window = window(Some("2020-01-01"), Some("2024-01-01"));
    let new_window = window(Some("2024-01-01"), None);

    let mut workspace = Workspace::create(&root).unwrap();
    workspace
        .add_document(
            document("doc-old", old_window),
            vec![chunk(
                "chunk-old",
                "Должник подлежит ответственности.",
                &["должник", "подлежать", "ответственность"],
                &["art_395", "gk_rf_395"],
                old_window,
            )],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
    workspace
        .add_document(
            document("doc-new", new_window),
            vec![chunk(
                "chunk-new",
                "Должник не подлежит ответственности.",
                &["должник", "не", "подлежать", "не_подлежать"],
                &["art_395", "gk_rf_395"],
                new_window,
            )],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
    workspace.save().unwrap();

    let reopened = Workspace::open(&root).unwrap();
    let info = reopened.info();
    assert_eq!(info.documents, 2);
    assert_eq!(info.chunks, 2);
    assert_eq!(info.earliest, Some(date("2020-01-01")));
    assert_eq!(info.latest, Some(date("2024-01-01")));

    let old = reopened.search_bm25(&analysis(&["подлежать"]), 5, date("2021-06-01"));
    assert_eq!(old.len(), 1);
    assert_eq!(old[0].chunk.id, "chunk-old");

    let new = reopened.search_bm25(&analysis(&["подлежать"]), 5, date("2026-06-01"));
    assert_eq!(new.len(), 1);
    assert_eq!(new[0].chunk.id, "chunk-new");

    let negation = reopened.search_bm25(&analysis(&["не_подлежать"]), 5, date("2021-06-01"));
    assert!(negation.is_empty(), "old edition has no negation marker");
    let negation = reopened.search_bm25(&analysis(&["не_подлежать"]), 5, date("2026-06-01"));
    assert_eq!(negation[0].chunk.id, "chunk-new");

    let history = reopened.search_terms_all_dates(&["подлежать".into()], 5);
    assert_eq!(
        history.len(),
        2,
        "all editions are visible with --all-dates"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn identical_chunk_is_stored_once_and_keeps_the_union_window() {
    let root = temp_workspace("dedup");
    let mut workspace = Workspace::create(&root).unwrap();
    let first = window(Some("2020-01-01"), Some("2024-01-01"));
    let second = window(Some("2024-01-01"), None);
    let content = "Идентичная редакция статьи.";
    for (id, window) in [("doc-a", first), ("doc-b", second)] {
        workspace
            .add_document(
                document(id, window),
                vec![chunk("chunk-same", content, &["редакция"], &[], window)],
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
            .unwrap();
    }
    assert_eq!(workspace.info().chunks, 1);
    assert_eq!(
        workspace.chunks()[0].window.valid_from,
        Some(date("2020-01-01"))
    );
    assert_eq!(workspace.chunks()[0].window.valid_to, None);
    assert_eq!(
        workspace
            .search_bm25(&analysis(&["редакция"]), 5, date("2026-01-01"))
            .len(),
        1
    );
    assert_eq!(
        workspace
            .search_bm25(&analysis(&["редакция"]), 5, date("2021-01-01"))
            .len(),
        1
    );
    let _ = fs::remove_dir_all(&root);
}

/// Add one open edition per year of the same work, in the given order.
fn add_editions(workspace: &mut Workspace, years: &[&str]) {
    for year in years {
        let edition = window(Some(&format!("{year}-01-01")), None);
        let chunk_id = format!("c{year}");
        let entity = StoredEntity {
            name: "должник".into(),
            entity_type: "Person".into(),
            description: format!("редакция {year}"),
            source_ids: vec![chunk_id.clone()],
            file_path: "docs/legal.md".into(),
            ..Default::default()
        };
        workspace
            .add_document(
                document(&format!("doc-{chunk_id}"), edition),
                vec![chunk(
                    &chunk_id,
                    &format!("Редакция статьи {year} года."),
                    &["редакция"],
                    &[],
                    edition,
                )],
                vec![entity],
                Vec::new(),
                Vec::new(),
            )
            .unwrap();
    }
}

fn visible(workspace: &Workspace, on: &str) -> Vec<String> {
    let mut ids: Vec<String> = workspace
        .search_bm25(&analysis(&["редакция"]), 10, date(on))
        .into_iter()
        .map(|hit| hit.chunk.id)
        .collect();
    ids.sort();
    ids
}

#[test]
fn editions_added_out_of_order_do_not_overlap() {
    let root = temp_workspace("out-of-order");
    let mut workspace = Workspace::create(&root).unwrap();
    add_editions(&mut workspace, &["2010", "2020", "2015"]);

    assert_eq!(visible(&workspace, "2012-06-01"), ["c2010"]);
    assert_eq!(visible(&workspace, "2016-06-01"), ["c2015"]);
    assert_eq!(visible(&workspace, "2021-06-01"), ["c2020"]);
    let end_of = |workspace: &Workspace, id: &str| {
        workspace
            .documents()
            .iter()
            .find(|document| document.id == id)
            .unwrap()
            .window
            .valid_to
    };
    assert_eq!(end_of(&workspace, "doc-c2010"), Some(date("2015-01-01")));
    assert_eq!(end_of(&workspace, "doc-c2015"), Some(date("2020-01-01")));
    assert_eq!(end_of(&workspace, "doc-c2020"), None);
    // Graph records of the document follow its window.
    let entity_2010 = workspace
        .entities()
        .iter()
        .find(|entity| entity.document_id.as_deref() == Some("doc-c2010"))
        .unwrap();
    assert_eq!(entity_2010.window.valid_to, Some(date("2015-01-01")));

    // Deleting the edition in between reopens the earlier one up to the next.
    workspace.remove_documents(&["doc-c2015".into()]).unwrap();
    assert_eq!(visible(&workspace, "2016-06-01"), ["c2010"]);
    assert_eq!(end_of(&workspace, "doc-c2010"), Some(date("2020-01-01")));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_declared_end_is_kept_when_an_earlier_edition_arrives() {
    let root = temp_workspace("declared");
    let mut workspace = Workspace::create(&root).unwrap();
    let declared = window(Some("2010-01-01"), Some("2018-01-01"));
    workspace
        .add_document(
            document("doc-c2010", declared),
            vec![chunk(
                "c2010",
                "Редакция статьи с концом.",
                &["редакция"],
                &[],
                declared,
            )],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
    add_editions(&mut workspace, &["2005", "2015"]);
    // The declared end wins over the later start; the earlier edition closes
    // at the nearest later start.
    assert_eq!(visible(&workspace, "2016-06-01"), ["c2010", "c2015"]);
    assert_eq!(visible(&workspace, "2007-06-01"), ["c2005"]);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn snapshot_retrieval_respects_edition_windows() {
    let root = temp_workspace("snapshot");
    let old_window = window(Some("2020-01-01"), Some("2024-01-01"));
    let new_window = window(Some("2024-01-01"), None);
    let mut workspace = Workspace::create(&root).unwrap();

    for (suffix, window, description) in [
        ("old", old_window, "Должник подлежит ответственности."),
        ("new", new_window, "Должник не подлежит ответственности."),
    ] {
        let chunk_id = format!("chunk-{suffix}");
        let entity = StoredEntity {
            name: "должник".into(),
            document_id: None,
            entity_type: "Person".into(),
            description: description.into(),
            source_ids: vec![chunk_id.clone()],
            file_path: "docs/legal.md".into(),
            window,
        };
        let relation = StoredRelation {
            src: "должник".into(),
            tgt: "ответственность".into(),
            description: description.into(),
            weight: 1.0,
            source_ids: vec![chunk_id.clone()],
            file_path: "docs/legal.md".into(),
            window,
            ..Default::default()
        };
        let chunk = chunk(&chunk_id, description, &["должник"], &[], window);
        let vectors = vec![
            VectorRecord {
                kind: VectorKind::Entity,
                id: "должник".into(),
                vector: vec![1.0, 0.0],
            },
            VectorRecord {
                kind: VectorKind::Relation,
                id: "должник→ответственность".into(),
                vector: vec![1.0, 0.0],
            },
            VectorRecord {
                kind: VectorKind::Chunk,
                id: chunk_id.clone(),
                vector: vec![1.0, 0.0],
            },
        ];
        workspace
            .add_document(
                document(&format!("doc-{suffix}"), window),
                vec![chunk],
                vec![entity],
                vec![relation],
                vectors,
            )
            .unwrap();
    }
    workspace.save().unwrap();

    let reopened = Workspace::open(&root).unwrap();
    let options = RetrievalOptions {
        mode: RetrievalMode::Local,
        top_k: 5,
        related_chunk_number: 2,
        pick: ChunkPick::Weighted,
        ..Default::default()
    };
    let query = RetrievalQuery {
        low_keywords: "должник".into(),
        low_vector: Some(vec![1.0, 0.0]),
        ..Default::default()
    };
    let old = reopened.retrieve(&options, &query, date("2021-01-01"), 0.0);
    assert_eq!(old.chunks.len(), 1);
    assert!(old.chunks[0]
        .chunk
        .content
        .contains("подлежит ответственности"));
    assert_eq!(old.entities.len(), 1);
    assert_eq!(old.relations.len(), 1);

    let new = reopened.retrieve(&options, &query, date("2026-01-01"), 0.0);
    assert_eq!(new.chunks.len(), 1);
    assert_eq!(
        new.chunks[0].chunk.content,
        "Должник не подлежит ответственности."
    );
    assert!(!new.chunks[0].chunk.content.contains("Должник подлежит"));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn vectors_survive_the_binary_round_trip() {
    let root = temp_workspace("vectors");
    let mut workspace = Workspace::create(&root).unwrap();
    let window = Window::default();
    let vector = vec![0.25, -0.5, 1.75];
    workspace
        .add_document(
            document("doc-v", window),
            vec![chunk("chunk-v", "текст", &["текст"], &[], window)],
            Vec::new(),
            Vec::new(),
            vec![VectorRecord {
                kind: VectorKind::Chunk,
                id: "chunk-v".into(),
                vector: vector.clone(),
            }],
        )
        .unwrap();
    workspace.save().unwrap();
    let reopened = Workspace::open(&root).unwrap();
    assert_eq!(reopened.vectors().len(), 1);
    assert_eq!(reopened.vectors()[0].vector, vector);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn window_metadata_matches_document_front_matter() {
    let meta = DocumentMeta {
        valid_from: Some(date("2020-01-01")),
        valid_to: Some(date("2024-01-01")),
        ..Default::default()
    };
    let window = Window::from_meta(&meta);
    assert!(window.is_valid_on(date("2021-01-01")));
    assert!(!window.is_valid_on(date("2024-01-01")));
}
