//! NanoVectorDB decoding for `rustrag migrate`.
//!
//! The current format stores all vectors in one `matrix` string: base64 of
//! little-endian `float32`, row-major. the reference implementation also left a per-record `vector`
//! field in some versions: base64 of zlib-compressed little-endian `float16`.
//! The matrix is authoritative; the per-record value is the fallback.

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::Path;

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use flate2::read::ZlibDecoder;
use serde_json::{Map, Value};

use super::{load_vdb, relation_key, string_field, MigrationReport};
use crate::error::Result;
use crate::store::records::{VectorKind, VectorRecord};

/// Loads the vectors of one NanoVectorDB file and keeps only known ids.
pub(super) fn collect_vectors(
    source: &Path,
    file_name: &str,
    kind: VectorKind,
    known_ids: &HashSet<String>,
    out: &mut Vec<VectorRecord>,
    report: &mut MigrationReport,
) -> Result<()> {
    let path = source.join(file_name);
    let Some(root) = load_vdb(&path)? else {
        return Ok(());
    };
    let rows: Vec<Value> = root
        .get("data")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let dim = root
        .get("embedding_dim")
        .and_then(Value::as_u64)
        .map(|value| value as usize)
        .filter(|value| *value > 0);
    let matrix = root
        .get("matrix")
        .and_then(Value::as_str)
        .and_then(|encoded| decode_matrix(encoded, dim, rows.len(), report));

    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut missing_id = 0usize;
    let mut unknown_id = 0usize;
    let mut no_vector = 0usize;
    let mut duplicates = 0usize;
    for (index, row) in rows.iter().enumerate() {
        let Some(object) = row.as_object() else {
            report.skip("malformed_vectors", 1);
            continue;
        };
        let Some(id) = vector_id(kind, object) else {
            missing_id += 1;
            continue;
        };
        if !known_ids.contains(&id) {
            unknown_id += 1;
            continue;
        }
        let vector = matrix
            .as_ref()
            .and_then(|rows| rows.get(index))
            .cloned()
            .or_else(|| {
                string_field(object, "vector")
                    .as_deref()
                    .and_then(decode_f16_zlib)
            });
        let Some(vector) =
            vector.filter(|vector| !vector.is_empty() && vector.iter().all(|v| v.is_finite()))
        else {
            no_vector += 1;
            continue;
        };
        if let Some(&position) = seen.get(&id) {
            out[position] = VectorRecord { kind, id, vector };
            duplicates += 1;
            continue;
        }
        seen.insert(id.clone(), out.len());
        out.push(VectorRecord { kind, id, vector });
    }
    report.skip(
        &format!("{}_vectors_without_id", kind_name(kind)),
        missing_id,
    );
    report.skip(
        &format!("{}_vectors_unknown_id", kind_name(kind)),
        unknown_id,
    );
    report.skip(
        &format!("{}_vectors_without_data", kind_name(kind)),
        no_vector,
    );
    report.skip(
        &format!("{}_vectors_duplicate", kind_name(kind)),
        duplicates,
    );
    Ok(())
}

fn kind_name(kind: VectorKind) -> &'static str {
    match kind {
        VectorKind::Chunk => "chunk",
        VectorKind::Entity => "entity",
        VectorKind::Relation => "relation",
    }
}

/// Storage id used by the workspace for a given vector record.
fn vector_id(kind: VectorKind, object: &Map<String, Value>) -> Option<String> {
    match kind {
        VectorKind::Chunk => string_field(object, "__id__"),
        VectorKind::Entity => {
            string_field(object, "entity_name").or_else(|| string_field(object, "__id__"))
        }
        VectorKind::Relation => {
            let src = string_field(object, "src_id")?;
            let tgt = string_field(object, "tgt_id")?;
            let (src, tgt) = (src.trim(), tgt.trim());
            if src.is_empty() || tgt.is_empty() {
                None
            } else {
                Some(relation_key(src, tgt))
            }
        }
    }
}

/// Decodes NanoVectorDB's matrix (base64 of little-endian `float32`).
fn decode_matrix(
    encoded: &str,
    dim: Option<usize>,
    row_count: usize,
    report: &mut MigrationReport,
) -> Option<Vec<Vec<f32>>> {
    let dim = dim?;
    let bytes = match STANDARD.decode(encoded) {
        Ok(bytes) => bytes,
        Err(error) => {
            report.warn(format!("vector matrix is not base64: {error}"));
            return None;
        }
    };
    if bytes.len() % 4 != 0 {
        report.warn("vector matrix length is not a multiple of 4 (float32)");
        return None;
    }
    let values: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .collect();
    if values.len() % dim != 0 {
        report.warn(format!(
            "vector matrix has {} values, not a multiple of embedding_dim {dim}",
            values.len()
        ));
        return None;
    }
    let rows: Vec<Vec<f32>> = values.chunks_exact(dim).map(<[f32]>::to_vec).collect();
    if rows.len() != row_count {
        report.warn(format!(
            "vector matrix has {} rows but data has {row_count}; using the common prefix",
            rows.len()
        ));
    }
    Some(rows)
}

/// Decodes the legacy per-record vector (base64 → zlib → little-endian f16).
fn decode_f16_zlib(encoded: &str) -> Option<Vec<f32>> {
    let compressed = STANDARD.decode(encoded).ok()?;
    let mut bytes = Vec::new();
    ZlibDecoder::new(compressed.as_slice())
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() % 2 != 0 {
        return None;
    }
    Some(
        bytes
            .chunks_exact(2)
            .map(|pair| f16_to_f32(u16::from_le_bytes([pair[0], pair[1]])))
            .collect(),
    )
}

/// Convert an IEEE 754 binary16 value to `f32` (no `half` crate available).
fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x03ff);
    match exponent {
        0 if mantissa == 0.0 => sign * 0.0,
        0 => sign * (mantissa / 1024.0) * 2f32.powi(-14),
        31 if mantissa == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        exponent => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_matches_known_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
    }
}
