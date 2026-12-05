//! Migration from GraphRAG Parquet/CSV/JSON table exports.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rustrag::edition::Date;
use rustrag::store::Workspace;
use rustrag::{chunk_id, migrate_graphrag, Analyzer, Lemmatizer, MigrateOptions};

fn temp_root(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "rustrag-graphrag-{}-{name}-{nanos}",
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

const OLD_TEXT: &str = "Статья 395. Должник подлежит ответственности.";
const NEW_TEXT: &str = "Статья 395. Должник не подлежит ответственности.";

fn write_csv_fixture(output: &Path) {
    fs::create_dir_all(output).unwrap();
    fs::write(
        output.join("create_final_documents.csv"),
        format!("id,title,text\nd1,docs/old.txt,\"{OLD_TEXT}\"\nd2,docs/new.txt,\"{NEW_TEXT}\"\n"),
    )
    .unwrap();
    fs::write(
        output.join("create_final_text_units.csv"),
        format!(
            "id,text,n_tokens,document_ids\ntu1,\"{OLD_TEXT}\",6,\"['d1']\"\n\
             tu2,\"{NEW_TEXT}\",7,\"['d2']\"\n"
        ),
    )
    .unwrap();
    fs::write(
        output.join("create_final_entities.csv"),
        "title,type,description,text_unit_ids\n\
         Должник,PERSON,Должник по обязательству,\"['tu1', 'tu2']\"\n\
         Кредитор,PERSON,Кредитор по обязательству,\"['tu1']\"\n",
    )
    .unwrap();
    fs::write(
        output.join("create_final_relationships.csv"),
        "source,target,description,weight,text_unit_ids\n\
         Кредитор,Должник,требование кредитора,2.5,\"['tu1']\"\n",
    )
    .unwrap();
}

#[test]
fn migrates_graphrag_csv_tables() {
    let root = temp_root("csv");
    let source = root.join("graphrag");
    write_csv_fixture(&source.join("output"));
    let workspace = root.join("ws");

    let report =
        migrate_graphrag(&source, &workspace, &analyzer(), &MigrateOptions::default()).unwrap();
    assert_eq!(report.documents, 2);
    assert_eq!(report.chunks, 2);
    assert_eq!(report.entities, 2);
    assert_eq!(report.relations, 1);
    assert_eq!(report.vectors.total(), 0);
    assert!(report
        .warnings
        .iter()
        .any(|warning| warning.contains("LanceDB")));

    let workspace = Workspace::open(&workspace).unwrap();
    let info = workspace.info();
    assert_eq!(info.documents, 2);
    assert_eq!(info.chunks, 2);
    assert_eq!(info.entities, 2);
    assert_eq!(info.relations, 1);

    let chunk = workspace.chunk(&chunk_id(OLD_TEXT)).unwrap();
    assert_eq!(chunk.content, OLD_TEXT);
    assert!(!chunk.terms.is_empty());

    let entity = workspace
        .entities()
        .iter()
        .find(|entity| entity.name == "Должник")
        .unwrap();
    assert_eq!(entity.entity_type, "PERSON");
    assert_eq!(
        entity.source_ids,
        vec![chunk_id(OLD_TEXT), chunk_id(NEW_TEXT)]
    );

    let relation = &workspace.relations()[0];
    assert_eq!(relation.src, "Должник");
    assert_eq!(relation.tgt, "Кредитор");
    assert_eq!(relation.weight, 2.5);
    assert_eq!(relation.description, "требование кредитора");

    let hits = workspace.search_bm25(
        &analyzer().analyze("ответственности", None),
        5,
        date("2026-01-01"),
    );
    assert_eq!(hits.len(), 2);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn reads_graphrag_json_tables_and_dry_run() {
    let root = temp_root("json");
    let source = root.join("graphrag");
    fs::create_dir_all(&source).unwrap();
    fs::write(
        source.join("create_final_documents.json"),
        serde_json::json!([
            {"id": "d1", "title": "docs/old.txt", "text": OLD_TEXT},
            {"id": "d2", "title": "docs/new.txt", "text": NEW_TEXT}
        ])
        .to_string(),
    )
    .unwrap();
    fs::write(
        source.join("create_final_text_units.json"),
        serde_json::json!([
            {"id": "tu1", "text": OLD_TEXT, "document_ids": ["d1"]},
            {"id": "tu2", "text": NEW_TEXT, "document_ids": ["d2"]}
        ])
        .to_string(),
    )
    .unwrap();
    fs::write(
        source.join("create_final_entities.json"),
        serde_json::json!([
            {"title": "Должник", "type": "PERSON", "description": ["a", "b"], "text_unit_ids": ["tu1", "tu2"]}
        ])
        .to_string(),
    )
    .unwrap();
    fs::write(
        source.join("create_final_relationships.json"),
        serde_json::json!([
            {"source": "Кредитор", "target": "Должник", "description": "долг", "weight": 1.5, "text_unit_ids": ["tu1"]}
        ])
        .to_string(),
    )
    .unwrap();

    let workspace = root.join("ws");
    let options = MigrateOptions {
        dry_run: true,
        work: Some("gk_rf_395".into()),
        edition: Some(date("2024-01-01")),
        ..Default::default()
    };
    let report = migrate_graphrag(&source, &workspace, &analyzer(), &options).unwrap();
    assert!(report.dry_run);
    assert_eq!(report.documents, 2);
    assert_eq!(report.entities, 1);
    assert_eq!(report.relations, 1);
    assert!(!workspace.exists());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn json_entity_descriptions_are_joined() {
    let root = temp_root("description");
    let source = root.join("graphrag");
    fs::create_dir_all(&source).unwrap();
    fs::write(
        source.join("text_units.json"),
        serde_json::json!([{"id": "tu1", "text": OLD_TEXT, "document_ids": ["d1"]}]).to_string(),
    )
    .unwrap();
    fs::write(
        source.join("entities.json"),
        serde_json::json!([
            {"title": "Должник", "description": ["first", "second"], "text_unit_ids": ["tu1"]}
        ])
        .to_string(),
    )
    .unwrap();

    let workspace = root.join("ws");
    migrate_graphrag(&source, &workspace, &analyzer(), &MigrateOptions::default()).unwrap();
    let workspace = Workspace::open(&workspace).unwrap();
    assert_eq!(workspace.entities()[0].description, "first\nsecond");
    assert_eq!(workspace.entities()[0].entity_type, "UNKNOWN");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn edition_option_keeps_equal_dates_visible() {
    let root = temp_root("edition");
    let source = root.join("graphrag");
    write_csv_fixture(&source.join("output"));
    let workspace = root.join("ws");
    let options = MigrateOptions {
        work: Some("gk_rf_395".into()),
        edition: Some(date("2024-01-01")),
        ..Default::default()
    };

    migrate_graphrag(&source, &workspace, &analyzer(), &options).unwrap();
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

#[cfg(not(feature = "migrate-parquet"))]
mod without_parquet {
    use super::*;

    /// A table that exists as Parquet alone cannot be read: the error says how to
    /// enable it instead of failing on the file.
    #[test]
    fn a_parquet_only_export_names_the_feature() {
        let root = temp_root("parquet-off");
        let source = root.join("source");
        let output = source.join("output");
        fs::create_dir_all(&output).unwrap();
        fs::write(output.join("create_final_text_units.parquet"), b"PAR1").unwrap();
        let error = migrate_graphrag(
            &source,
            root.join("ws"),
            &analyzer(),
            &MigrateOptions::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("migrate-parquet"), "{error}");
        let _ = fs::remove_dir_all(&root);
    }

    /// A Parquet file beside a CSV of the same table is ignored.
    #[test]
    fn csv_is_used_when_parquet_cannot_be_read() {
        let root = temp_root("parquet-off-csv");
        let source = root.join("source");
        let output = source.join("output");
        write_csv_fixture(&output);
        fs::write(output.join("create_final_text_units.parquet"), b"PAR1").unwrap();
        let report = migrate_graphrag(
            &source,
            root.join("ws"),
            &analyzer(),
            &MigrateOptions::default(),
        )
        .unwrap();
        assert!(report.chunks > 0);
        let _ = fs::remove_dir_all(&root);
    }
}

#[cfg(feature = "migrate-parquet")]
mod parquet_tables {
    use super::*;

    use std::sync::Arc;

    use parquet::data_type::{ByteArray, ByteArrayType, DoubleType, Int64Type};
    use parquet::file::properties::WriterProperties;
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    #[test]
    fn truncated_parquet_file_names_the_path() {
        let root = temp_root("parquet-corrupt");
        let source = root.join("graphrag");
        let output = source.join("output");
        fs::create_dir_all(&output).unwrap();
        let path = output.join("create_final_text_units.parquet");
        fs::write(&path, b"PAR1").unwrap();
        let workspace = root.join("ws");

        let error = migrate_graphrag(&source, &workspace, &analyzer(), &MigrateOptions::default())
            .unwrap_err();
        let message = error.to_string();
        assert!(message.contains(&path.display().to_string()), "{message}");
        assert!(message.contains("Parquet"), "{message}");
        assert!(!message.contains("Arrow"), "{message}");
        assert!(!workspace.exists());

        let _ = fs::remove_dir_all(&root);
    }

    /// One column of a synthetic Parquet fixture.
    enum Col {
        /// Flat UTF-8 strings, one value per row.
        Text(Vec<&'static str>),
        /// Flat `INT64` values, one per row.
        Int64(Vec<i64>),
        /// Flat `DOUBLE` values, one per row.
        Double(Vec<f64>),
        /// `LIST<STRING>` values, one list per row.
        Texts(Vec<Vec<&'static str>>),
    }

    const DOCUMENTS_SCHEMA: &str = "
message schema {
  optional binary id (UTF8);
  optional binary title (UTF8);
  optional binary text (UTF8);
}";

    const TEXT_UNITS_SCHEMA: &str = "
message schema {
  optional binary id (UTF8);
  optional binary text (UTF8);
  optional int64 n_tokens;
  optional group document_ids (LIST) {
    repeated group list {
      optional binary element (UTF8);
    }
  }
}";

    const ENTITIES_SCHEMA: &str = "
message schema {
  optional binary title (UTF8);
  optional binary type (UTF8);
  optional binary description (UTF8);
  optional group text_unit_ids (LIST) {
    repeated group list {
      optional binary element (UTF8);
    }
  }
}";

    const RELATIONSHIPS_SCHEMA: &str = "
message schema {
  optional binary source (UTF8);
  optional binary target (UTF8);
  optional binary description (UTF8);
  optional double weight;
  optional group text_unit_ids (LIST) {
    repeated group list {
      optional binary element (UTF8);
    }
  }
}";

    /// Writes a flat Parquet table with the low-level writer (no Arrow).
    ///
    /// List columns use the standard three-level layout from the schema constants
    /// above: definition level 3 per present element, 1 for an empty list, and
    /// repetition level 1 for every element after the first.
    fn write_parquet_table(path: &Path, schema: &str, columns: &[Col]) {
        let schema = Arc::new(parse_message_type(schema).unwrap());
        let properties = Arc::new(WriterProperties::builder().build());
        let file = fs::File::create(path).unwrap();
        let mut writer = SerializedFileWriter::new(file, schema, properties).unwrap();
        let mut group = writer.next_row_group().unwrap();
        for column in columns {
            let mut col = group.next_column().unwrap().unwrap();
            match column {
                Col::Text(values) => {
                    let values: Vec<ByteArray> = values
                        .iter()
                        .map(|value| ByteArray::from(value.as_bytes()))
                        .collect();
                    let definitions = vec![1i16; values.len()];
                    col.typed::<ByteArrayType>()
                        .write_batch(&values, Some(&definitions), None)
                        .unwrap();
                }
                Col::Int64(values) => {
                    let definitions = vec![1i16; values.len()];
                    col.typed::<Int64Type>()
                        .write_batch(values, Some(&definitions), None)
                        .unwrap();
                }
                Col::Double(values) => {
                    let definitions = vec![1i16; values.len()];
                    col.typed::<DoubleType>()
                        .write_batch(values, Some(&definitions), None)
                        .unwrap();
                }
                Col::Texts(lists) => {
                    let mut values = Vec::new();
                    let mut definitions = Vec::new();
                    let mut repetitions = Vec::new();
                    for list in lists {
                        if list.is_empty() {
                            definitions.push(1);
                            repetitions.push(0);
                            continue;
                        }
                        for (index, item) in list.iter().enumerate() {
                            values.push(ByteArray::from(item.as_bytes()));
                            definitions.push(3);
                            repetitions.push(if index == 0 { 0 } else { 1 });
                        }
                    }
                    col.typed::<ByteArrayType>()
                        .write_batch(&values, Some(&definitions), Some(&repetitions))
                        .unwrap();
                }
            }
            col.close().unwrap();
        }
        group.close().unwrap();
        writer.close().unwrap();
    }

    fn write_parquet_fixture(output: &Path) {
        fs::create_dir_all(output).unwrap();
        write_parquet_table(
            &output.join("create_final_documents.parquet"),
            DOCUMENTS_SCHEMA,
            &[
                Col::Text(vec!["d1", "d2"]),
                Col::Text(vec!["docs/old.txt", "docs/new.txt"]),
                Col::Text(vec![OLD_TEXT, NEW_TEXT]),
            ],
        );
        write_parquet_table(
            &output.join("create_final_text_units.parquet"),
            TEXT_UNITS_SCHEMA,
            &[
                Col::Text(vec!["tu1", "tu2"]),
                Col::Text(vec![OLD_TEXT, NEW_TEXT]),
                Col::Int64(vec![6, 7]),
                Col::Texts(vec![vec!["d1"], vec!["d2"]]),
            ],
        );
        write_parquet_table(
            &output.join("create_final_entities.parquet"),
            ENTITIES_SCHEMA,
            &[
                Col::Text(vec!["Должник", "Кредитор"]),
                Col::Text(vec!["PERSON", "PERSON"]),
                Col::Text(vec![
                    "Должник по обязательству",
                    "Кредитор по обязательству",
                ]),
                Col::Texts(vec![vec!["tu1", "tu2"], vec![]]),
            ],
        );
        write_parquet_table(
            &output.join("create_final_relationships.parquet"),
            RELATIONSHIPS_SCHEMA,
            &[
                Col::Text(vec!["Кредитор"]),
                Col::Text(vec!["Должник"]),
                Col::Text(vec!["требование кредитора"]),
                Col::Double(vec![2.5]),
                Col::Texts(vec![vec!["tu1"]]),
            ],
        );
    }

    #[test]
    fn migrates_graphrag_parquet_tables() {
        let root = temp_root("parquet-read");
        let source = root.join("graphrag");
        write_parquet_fixture(&source.join("output"));
        let workspace = root.join("ws");

        let report =
            migrate_graphrag(&source, &workspace, &analyzer(), &MigrateOptions::default()).unwrap();
        assert_eq!(report.documents, 2);
        assert_eq!(report.chunks, 2);
        assert_eq!(report.entities, 2);
        assert_eq!(report.relations, 1);
        assert_eq!(report.vectors.total(), 0);
        assert!(!report
            .warnings
            .iter()
            .any(|warning| warning.contains("Arrow")));

        let workspace = Workspace::open(&workspace).unwrap();
        let info = workspace.info();
        assert_eq!(info.documents, 2);
        assert_eq!(info.chunks, 2);
        assert_eq!(info.entities, 2);
        assert_eq!(info.relations, 1);

        let chunk = workspace.chunk(&chunk_id(OLD_TEXT)).unwrap();
        assert_eq!(chunk.content, OLD_TEXT);
        assert_eq!(chunk.document_id, rustrag::document_id(OLD_TEXT));

        let entity = workspace
            .entities()
            .iter()
            .find(|entity| entity.name == "Должник")
            .unwrap();
        assert_eq!(entity.entity_type, "PERSON");
        assert_eq!(
            entity.source_ids,
            vec![chunk_id(OLD_TEXT), chunk_id(NEW_TEXT)]
        );

        // An empty LIST column must read as an empty source list, not a null row.
        let creditor = workspace
            .entities()
            .iter()
            .find(|entity| entity.name == "Кредитор")
            .unwrap();
        assert!(creditor.source_ids.is_empty());
        assert!(creditor.document_id.is_none());

        let relation = &workspace.relations()[0];
        assert_eq!(relation.src, "Должник");
        assert_eq!(relation.tgt, "Кредитор");
        assert_eq!(relation.weight, 2.5);
        assert_eq!(relation.description, "требование кредитора");
        assert_eq!(relation.source_ids, vec![chunk_id(OLD_TEXT)]);

        let hits = workspace.search_bm25(
            &analyzer().analyze("ответственности", None),
            5,
            date("2026-01-01"),
        );
        assert_eq!(hits.len(), 2);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn parquet_is_preferred_over_csv() {
        let root = temp_root("parquet-precedence");
        let source = root.join("graphrag");
        let output = source.join("output");
        write_parquet_fixture(&output);
        // Decoy CSVs: if they were read the import would see a single chunk.
        fs::write(
            output.join("create_final_documents.csv"),
            "id,title,text\nd9,docs/csv.txt,\"CSV ONLY\"\n",
        )
        .unwrap();
        fs::write(
            output.join("create_final_text_units.csv"),
            "id,text,n_tokens,document_ids\ntu9,\"CSV ONLY\",2,\"['d9']\"\n",
        )
        .unwrap();
        let workspace = root.join("ws");

        let report =
            migrate_graphrag(&source, &workspace, &analyzer(), &MigrateOptions::default()).unwrap();
        assert_eq!(report.documents, 2);
        assert_eq!(report.chunks, 2);
        assert_eq!(report.entities, 2);
        assert_eq!(report.relations, 1);

        let workspace = Workspace::open(&workspace).unwrap();
        assert!(workspace.chunk(&chunk_id(OLD_TEXT)).is_some());
        assert!(workspace.chunk(&chunk_id("CSV ONLY")).is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn empty_parquet_table_is_valid() {
        let root = temp_root("parquet-empty");
        let source = root.join("graphrag");
        let output = source.join("output");
        fs::create_dir_all(&output).unwrap();
        write_parquet_table(
            &output.join("create_final_documents.parquet"),
            DOCUMENTS_SCHEMA,
            &[
                Col::Text(Vec::new()),
                Col::Text(Vec::new()),
                Col::Text(Vec::new()),
            ],
        );
        write_parquet_table(
            &output.join("create_final_text_units.parquet"),
            TEXT_UNITS_SCHEMA,
            &[
                Col::Text(vec!["tu1"]),
                Col::Text(vec![OLD_TEXT]),
                Col::Int64(vec![6]),
                Col::Texts(vec![vec!["d1"]]),
            ],
        );
        let workspace = root.join("ws");

        let report =
            migrate_graphrag(&source, &workspace, &analyzer(), &MigrateOptions::default()).unwrap();
        assert_eq!(report.documents, 1);
        assert_eq!(report.chunks, 1);
        assert_eq!(report.entities, 0);
        assert_eq!(report.relations, 0);

        let workspace = Workspace::open(&workspace).unwrap();
        let chunk = workspace.chunk(&chunk_id(OLD_TEXT)).unwrap();
        assert_eq!(chunk.file_path, "graphrag/d1");

        let _ = fs::remove_dir_all(&root);
    }
}
