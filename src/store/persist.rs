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

/// Read a JSONL file; a missing file is an empty list.
pub(super) fn read_jsonl<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Vec<T>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    read_jsonl_required(path)
}

/// Read a JSONL file that must exist.
pub(super) fn read_jsonl_required<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Vec<T>> {
    // Line by line: the file (hundreds of MB for a large corpus) is not held
    // in memory next to the records parsed from it.
    let file = fs::File::open(path).map_err(|error| missing(path, error))?;
    let mut out = Vec::new();
    for (number, line) in std::io::BufRead::lines(std::io::BufReader::new(file)).enumerate() {
        let line = line?;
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
    write_atomic_with(path, |writer| {
        for row in rows {
            serde_json::to_writer(&mut *writer, row)?;
            writer.write_all(b"\n")?;
        }
        Ok(())
    })
}

/// Name a missing record file in the error.
fn missing(path: &Path, error: std::io::Error) -> Error {
    if error.kind() == std::io::ErrorKind::NotFound {
        Error::Message(format!("{} is missing", path.display()))
    } else {
        Error::Io(error)
    }
}

pub(super) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    write_atomic_with(path, |writer| Ok(writer.write_all(bytes)?))
}

/// [`write_atomic`] for content produced piece by piece, without building it
/// in memory first.
pub(super) fn write_atomic_with(
    path: &Path,
    write: impl FnOnce(&mut std::io::BufWriter<fs::File>) -> Result<()>,
) -> Result<()> {
    // `rename` replaces the target on both Unix and Windows, so a reader sees
    // either the old file or the new one, never a missing or partial file.
    // The data reaches the disk before the rename and the rename before the
    // return: after a power loss the name never points at an empty file.
    let temporary = path.with_extension("tmp");
    {
        let mut writer = std::io::BufWriter::new(fs::File::create(&temporary)?);
        write(&mut writer)?;
        let file = writer
            .into_inner()
            .map_err(|error| Error::Io(error.into_error()))?;
        file.sync_all()?;
    }
    fs::rename(&temporary, path)?;
    if let Some(parent) = path.parent() {
        sync_dir(parent)?;
    }
    Ok(())
}

/// Make the entries of `directory` (created, renamed files) durable.
///
/// Windows cannot open a directory as a file and commits a rename with the
/// file system journal, so there it does nothing.
pub(super) fn sync_dir(directory: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        let directory = if directory.as_os_str().is_empty() {
            Path::new(".")
        } else {
            directory
        };
        fs::File::open(directory)?.sync_all()?;
    }
    #[cfg(not(unix))]
    let _ = directory;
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
    writer
        .into_inner()
        .map_err(|error| Error::Io(error.into_error()))?
        .sync_all()?;
    Ok(())
}

/// Read the vector file; a missing file is an empty list.
pub(super) fn read_vectors(path: &Path) -> Result<Vec<VectorRecord>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    read_vectors_required(path)
}

/// Read a vector file that must exist.
pub(super) fn read_vectors_required(path: &Path) -> Result<Vec<VectorRecord>> {
    let file = fs::File::open(path).map_err(|error| missing(path, error))?;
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
