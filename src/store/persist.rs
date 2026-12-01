//! JSONL and binary persistence for a workspace.
//!
//! Split out of `workspace.rs` to keep the lifecycle code and the file format
//! separate: the readers/writers do not know what a workspace is, only how a
//! record list and a vector matrix are encoded.

use std::fs;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::store::records::{VectorKind, VectorRecord};

pub(super) const VECTOR_MAGIC: &[u8; 6] = b"SDRV1\n";

pub(super) fn read_jsonl<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Vec<T>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text = fs::read_to_string(path)?;
    let mut out = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        out.push(serde_json::from_str(line).map_err(|error| {
            Error::Message(format!("{}:{}: {error}", path.display(), number + 1))
        })?);
    }
    Ok(out)
}

pub(super) fn write_jsonl<T: Serialize>(path: &Path, rows: &[T]) -> Result<()> {
    let mut body = String::new();
    for row in rows {
        body.push_str(&serde_json::to_string(row)?);
        body.push('\n');
    }
    write_atomic(path, body.as_bytes())
}

pub(super) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    // `rename` replaces the target on both Unix and Windows, so a reader sees
    // either the old file or the new one, never a missing or partial file.
    let temporary = path.with_extension("tmp");
    fs::write(&temporary, bytes)?;
    fs::rename(&temporary, path)?;
    Ok(())
}

pub(super) fn write_vectors(path: &Path, vectors: &[VectorRecord]) -> Result<()> {
    let file = fs::File::create(path)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(VECTOR_MAGIC)?;
    writer.write_all(&(vectors.len() as u32).to_le_bytes())?;
    for vector in vectors {
        let kind = match vector.kind {
            VectorKind::Entity => 0u8,
            VectorKind::Relation => 1,
            VectorKind::Chunk => 2,
        };
        writer.write_all(&[kind])?;
        writer.write_all(&(vector.id.len() as u32).to_le_bytes())?;
        writer.write_all(vector.id.as_bytes())?;
        writer.write_all(&(vector.vector.len() as u32).to_le_bytes())?;
        for value in &vector.vector {
            writer.write_all(&value.to_le_bytes())?;
        }
    }
    writer.flush()?;
    Ok(())
}

pub(super) fn read_vectors(path: &Path) -> Result<Vec<VectorRecord>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let file = fs::File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut magic = [0u8; 6];
    reader.read_exact(&mut magic)?;
    if &magic != VECTOR_MAGIC {
        return Err(Error::Message(format!(
            "{}: bad vector magic",
            path.display()
        )));
    }
    let count = read_u32(&mut reader, path)?;
    let mut out = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let mut kind = [0u8; 1];
        reader.read_exact(&mut kind)?;
        let kind = match kind[0] {
            0 => VectorKind::Entity,
            1 => VectorKind::Relation,
            2 => VectorKind::Chunk,
            other => {
                return Err(Error::Message(format!(
                    "{}: unknown vector kind {other}",
                    path.display()
                )))
            }
        };
        let id_len = read_u32(&mut reader, path)? as usize;
        let mut id = vec![0u8; id_len];
        reader.read_exact(&mut id)?;
        let id = String::from_utf8(id)
            .map_err(|_| Error::Message(format!("{}: vector id is not UTF-8", path.display())))?;
        let dimension = read_u32(&mut reader, path)? as usize;
        let mut vector = Vec::with_capacity(dimension);
        for _ in 0..dimension {
            let mut bytes = [0u8; 4];
            reader.read_exact(&mut bytes)?;
            vector.push(f32::from_le_bytes(bytes));
        }
        out.push(VectorRecord { kind, id, vector });
    }
    Ok(out)
}

fn read_u32(reader: &mut impl Read, path: &Path) -> Result<u32> {
    let mut bytes = [0u8; 4];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| Error::Message(format!("{}: {error}", path.display())))?;
    Ok(u32::from_le_bytes(bytes))
}
