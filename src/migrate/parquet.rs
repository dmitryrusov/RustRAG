//! Minimal Parquet reader for GraphRAG output tables.
//!
//! GraphRAG writes its `create_final_*` tables as Parquet with Snappy
//! compression by default. This module reads them through the `parquet`
//! crate's low-level record API ([`SerializedFileReader::get_row_iter`]), so no
//! Arrow feature is required. Each record becomes a JSON object keyed by the
//! file's top-level field names; the GraphRAG importer then reuses its CSV/JSON
//! row mapping unchanged.
//!
//! Supported column types: UTF-8 and binary strings (valid UTF-8 only), signed
//! and unsigned integers, `FLOAT`/`DOUBLE` (non-finite values become `null`),
//! booleans, nulls, decimals (as strings), dates and timestamps (as ISO-8601
//! strings), nested groups (JSON objects), lists (JSON arrays) and maps with
//! string keys (JSON objects). Anything else is reported as an error naming the
//! file and column, never silently dropped.

use std::fmt;
use std::fs::File;
use std::path::Path;

use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::{Field, Row};
use serde_json::{Map, Value};

use crate::error::{Error, Result};

/// Reads one Parquet table into JSON objects, one per row.
///
/// A file with zero rows yields an empty vector. Structural problems (a
/// truncated file, a corrupt footer, a row that cannot be decoded) are
/// reported as errors prefixed with the file path; unsupported values name the
/// offending column as well.
pub(super) fn read_table(path: &Path) -> Result<Vec<Value>> {
    let file = File::open(path).map_err(|error| path_error(path, error))?;
    let reader = SerializedFileReader::new(file).map_err(|error| path_error(path, error))?;

    let schema = reader.metadata().file_metadata().schema_descr();
    let names: Vec<String> = schema
        .root_schema()
        .get_fields()
        .iter()
        .map(|field| field.name().to_string())
        .collect();

    let rows = reader
        .get_row_iter(None)
        .map_err(|error| path_error(path, error))?;
    let mut out = Vec::new();
    for row in rows {
        let row = row.map_err(|error| path_error(path, error))?;
        out.push(row_to_json(path, &names, row)?);
    }
    Ok(out)
}

/// Converts one record to a JSON object using the file schema's field names.
fn row_to_json(path: &Path, names: &[String], row: Row) -> Result<Value> {
    let mut object = Map::new();
    for (index, (name, field)) in row.into_columns().into_iter().enumerate() {
        let column = names.get(index).unwrap_or(&name);
        object.insert(column.clone(), field_to_json(path, column, &field)?);
    }
    Ok(Value::Object(object))
}

/// Converts a Parquet field to JSON, recursing into groups, lists and maps.
fn field_to_json(path: &Path, column: &str, field: &Field) -> Result<Value> {
    Ok(match field {
        Field::Null => Value::Null,
        Field::Bool(value) => Value::Bool(*value),
        Field::Byte(value) => Value::from(*value),
        Field::Short(value) => Value::from(*value),
        Field::Int(value) => Value::from(*value),
        Field::Long(value) => Value::from(*value),
        Field::UByte(value) => Value::from(*value),
        Field::UShort(value) => Value::from(*value),
        Field::UInt(value) => Value::from(*value),
        Field::ULong(value) => Value::from(*value),
        Field::Float16(value) => number(value.to_f64()),
        Field::Float(value) => number(f64::from(*value)),
        Field::Double(value) => number(*value),
        // `Field`'s own display already formats the decimal's scale.
        Field::Decimal(_) => Value::String(field.to_string()),
        Field::Str(value) => Value::String(value.clone()),
        Field::Bytes(value) => match value.as_utf8() {
            Ok(text) => Value::String(text.to_string()),
            Err(error) => {
                return Err(column_error(
                    path,
                    column,
                    format!("binary value is not valid UTF-8: {error}"),
                ))
            }
        },
        Field::Date(days) => Value::String(format_date(*days)),
        Field::TimestampMillis(millis) => Value::String(format_timestamp(*millis, 3)),
        Field::TimestampMicros(micros) => Value::String(format_timestamp(*micros, 6)),
        Field::Group(row) => {
            let mut object = Map::new();
            for (name, value) in row.get_column_iter() {
                object.insert(name.clone(), field_to_json(path, name, value)?);
            }
            Value::Object(object)
        }
        Field::ListInternal(list) => {
            let mut items = Vec::with_capacity(list.elements().len());
            for value in list.elements() {
                items.push(field_to_json(path, column, value)?);
            }
            Value::Array(items)
        }
        Field::MapInternal(map) => {
            let mut object = Map::new();
            for (key, value) in map.entries() {
                let Field::Str(key) = key else {
                    return Err(column_error(
                        path,
                        column,
                        format!("map key {key:?} is not a string"),
                    ));
                };
                object.insert(key.clone(), field_to_json(path, column, value)?);
            }
            Value::Object(object)
        }
    })
}

/// JSON has no representation for NaN or infinities.
fn number(value: f64) -> Value {
    serde_json::Number::from_f64(value).map_or(Value::Null, Value::Number)
}

fn path_error(path: &Path, error: impl fmt::Display) -> Error {
    Error::Message(format!("{}: {error}", path.display()))
}

fn column_error(path: &Path, column: &str, detail: impl fmt::Display) -> Error {
    Error::Message(format!("{}: column `{column}`: {detail}", path.display()))
}

/// Formats a Parquet `DATE` (days since 1970-01-01) as `YYYY-MM-DD`.
fn format_date(days: i32) -> String {
    let (year, month, day) = civil_from_days(i64::from(days));
    format!("{year:04}-{month:02}-{day:02}")
}

/// Formats a Parquet timestamp as `YYYY-MM-DDTHH:MM:SS[.fraction]Z`.
///
/// `fraction_digits` is 3 for milliseconds and 6 for microseconds.
fn format_timestamp(value: i64, fraction_digits: u32) -> String {
    let per_second = 10i64.pow(fraction_digits);
    let per_day = 86_400 * per_second;
    let days = value.div_euclid(per_day);
    let remainder = value.rem_euclid(per_day);
    let seconds = remainder / per_second;
    let fraction = remainder % per_second;
    let (year, month, day) = civil_from_days(days);
    let hour = seconds / 3_600;
    let minute = (seconds % 3_600) / 60;
    let second = seconds % 60;
    if fraction == 0 {
        format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
    } else {
        format!(
            "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{fraction:0width$}Z",
            width = fraction_digits as usize
        )
    }
}

/// Howard Hinnant's `civil_from_days`: days since the Unix epoch to a date.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let day_of_era = z - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * month_index + 2) / 5 + 1) as u32;
    let month = if month_index < 10 {
        month_index + 3
    } else {
        month_index - 9
    } as u32;
    (if month <= 2 { year + 1 } else { year }, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_days_to_dates() {
        assert_eq!(format_date(0), "1970-01-01");
        assert_eq!(format_date(19_723), "2024-01-01");
        assert_eq!(format_date(-1), "1969-12-31");
    }

    #[test]
    fn converts_timestamps() {
        assert_eq!(format_timestamp(0, 3), "1970-01-01T00:00:00Z");
        assert_eq!(format_timestamp(1_234, 3), "1970-01-01T00:00:01.234Z");
        assert_eq!(
            format_timestamp(1_705_276_800_000, 3),
            "2024-01-15T00:00:00Z"
        );
    }
}
