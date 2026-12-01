//! Minimal, dependency-free ZIP reader for OOXML packages.
//!
//! A `.docx` is a ZIP archive whose `word/document.xml` holds the body. The
//! crate already carries `flate2`, so this module reads the central directory,
//! validates the entry limits and inflates one member. It deliberately supports
//! only stored and deflated entries, no encryption, no ZIP64 and a bounded
//! expansion; a document is never trusted to declare a reasonable size.

use std::io::Read;

const EOCD_SIGNATURE: u32 = 0x0605_4b50;
const CENTRAL_SIGNATURE: u32 = 0x0201_4b50;
const LOCAL_SIGNATURE: u32 = 0x0403_4b50;
const EOCD_SIZE: usize = 22;
const MAX_COMMENT: usize = 65_535;
const MAX_ENTRIES: usize = 10_000;
/// Largest single member accepted after decompression.
pub const MAX_ENTRY_BYTES: usize = 128 * 1024 * 1024;
/// Largest total expansion of one archive.
pub const MAX_TOTAL_BYTES: usize = 256 * 1024 * 1024;

/// Read and decompress one ZIP member.
///
/// `name` uses the archive separators (`word/document.xml`).
///
/// # Errors
///
/// A malformed archive, an encrypted member, an unsupported compression method,
/// a missing member, or an expansion above [`MAX_ENTRY_BYTES`].
pub fn read_entry(archive: &[u8], name: &str) -> Result<Vec<u8>, String> {
    let eocd = find_eocd(archive)?;
    let entries = u16::from_le_bytes([archive[eocd + 10], archive[eocd + 11]]) as usize;
    if entries > MAX_ENTRIES {
        return Err(format!(
            "ZIP has {entries} members, more than {MAX_ENTRIES}"
        ));
    }
    let central = read_u32(archive, eocd + 16)? as usize;
    let mut cursor = central;
    let mut total = 0usize;
    for _ in 0..entries {
        if cursor + 46 > archive.len() {
            return Err("truncated ZIP central directory".into());
        }
        if read_u32(archive, cursor)? != CENTRAL_SIGNATURE {
            return Err("bad ZIP central directory signature".into());
        }
        let flags = read_u16(archive, cursor + 8)?;
        let method = read_u16(archive, cursor + 10)?;
        let compressed = read_u32(archive, cursor + 20)? as usize;
        let uncompressed = read_u32(archive, cursor + 24)? as usize;
        let name_len = read_u16(archive, cursor + 28)? as usize;
        let extra_len = read_u16(archive, cursor + 30)? as usize;
        let comment_len = read_u16(archive, cursor + 32)? as usize;
        let local = read_u32(archive, cursor + 42)? as usize;
        if name_len > 1024 {
            return Err("ZIP member name is too long".into());
        }
        let name_start = cursor + 46;
        let name_end = name_start + name_len;
        if name_end > archive.len() {
            return Err("truncated ZIP member name".into());
        }
        let member = std::str::from_utf8(&archive[name_start..name_end])
            .map_err(|_| "ZIP member name is not UTF-8".to_string())?;
        cursor = name_end + extra_len + comment_len;
        if member != name {
            if uncompressed > MAX_ENTRY_BYTES || compressed > MAX_ENTRY_BYTES {
                return Err(format!("ZIP member {member} is too large"));
            }
            total = total.saturating_add(uncompressed);
            if total > MAX_TOTAL_BYTES {
                return Err("ZIP expansion exceeds the archive budget".into());
            }
            continue;
        }
        if flags & 1 != 0 {
            return Err("encrypted ZIP members are not supported".into());
        }
        if uncompressed > MAX_ENTRY_BYTES {
            return Err(format!("ZIP member {name} is too large"));
        }
        let data = local_data(archive, local, method, compressed)?;
        let output = match method {
            0 => {
                if data.len() != uncompressed && uncompressed != 0 {
                    return Err("stored ZIP member has an unexpected size".into());
                }
                data.to_vec()
            }
            8 => {
                let decoder = flate2::read::DeflateDecoder::new(data);
                let mut output = Vec::with_capacity(uncompressed.min(8 * 1024 * 1024));
                decoder
                    .take((MAX_ENTRY_BYTES + 1) as u64)
                    .read_to_end(&mut output)
                    .map_err(|error| format!("cannot inflate {name}: {error}"))?;
                if output.len() > MAX_ENTRY_BYTES {
                    return Err(format!("ZIP member {name} exceeds the size budget"));
                }
                if uncompressed != 0 && output.len() != uncompressed {
                    return Err("deflated ZIP member has an unexpected size".into());
                }
                output
            }
            other => return Err(format!("unsupported ZIP compression method {other}")),
        };
        return Ok(output);
    }
    Err(format!("ZIP member {name} was not found"))
}

/// List the member names of a ZIP archive in central-directory order.
///
/// OOXML part names are not always fixed (`word/header*.xml`), so the DOCX
/// reader uses this to find the header, footer and notes parts that the
/// relationships do not name. Only the names are read; member contents are not
/// inflated.
///
/// # Errors
///
/// A malformed archive, a truncated central directory or more entries than the
/// reader accepts.
pub(super) fn entry_names(archive: &[u8]) -> Result<Vec<String>, String> {
    let eocd = find_eocd(archive)?;
    let entries = u16::from_le_bytes([archive[eocd + 10], archive[eocd + 11]]) as usize;
    if entries > MAX_ENTRIES {
        return Err(format!(
            "ZIP has {entries} members, more than {MAX_ENTRIES}"
        ));
    }
    let central = read_u32(archive, eocd + 16)? as usize;
    let mut cursor = central;
    let mut names = Vec::with_capacity(entries);
    for _ in 0..entries {
        if cursor + 46 > archive.len() {
            return Err("truncated ZIP central directory".into());
        }
        if read_u32(archive, cursor)? != CENTRAL_SIGNATURE {
            return Err("bad ZIP central directory signature".into());
        }
        let flags = read_u16(archive, cursor + 8)?;
        if flags & 1 != 0 {
            return Err("encrypted ZIP members are not supported".into());
        }
        let name_len = read_u16(archive, cursor + 28)? as usize;
        let extra_len = read_u16(archive, cursor + 30)? as usize;
        let comment_len = read_u16(archive, cursor + 32)? as usize;
        if name_len > 1024 {
            return Err("ZIP member name is too long".into());
        }
        let name_start = cursor + 46;
        let name_end = name_start + name_len;
        if name_end > archive.len() {
            return Err("truncated ZIP member name".into());
        }
        let member = std::str::from_utf8(&archive[name_start..name_end])
            .map_err(|_| "ZIP member name is not UTF-8".to_string())?;
        names.push(member.to_string());
        cursor = name_end + extra_len + comment_len;
    }
    Ok(names)
}

fn find_eocd(archive: &[u8]) -> Result<usize, String> {
    if archive.len() < EOCD_SIZE {
        return Err("file is too small to be a ZIP archive".into());
    }
    let floor = archive.len().saturating_sub(EOCD_SIZE + MAX_COMMENT);
    for offset in (floor..=archive.len() - EOCD_SIZE).rev() {
        if read_u32(archive, offset)? == EOCD_SIGNATURE {
            return Ok(offset);
        }
    }
    Err("ZIP end-of-central-directory record was not found".into())
}

fn local_data(
    archive: &[u8],
    local: usize,
    method: u16,
    compressed: usize,
) -> Result<&[u8], String> {
    if local + 30 > archive.len() {
        return Err("truncated ZIP local header".into());
    }
    if read_u32(archive, local)? != LOCAL_SIGNATURE {
        return Err("bad ZIP local header signature".into());
    }
    let flags = read_u16(archive, local + 6)?;
    if flags & 1 != 0 {
        return Err("encrypted ZIP members are not supported".into());
    }
    let local_method = read_u16(archive, local + 8)?;
    if local_method != method {
        return Err("ZIP local and central compression methods disagree".into());
    }
    let name_len = read_u16(archive, local + 26)? as usize;
    let extra_len = read_u16(archive, local + 28)? as usize;
    let start = local
        .checked_add(30 + name_len + extra_len)
        .ok_or_else(|| "ZIP member offset overflow".to_string())?;
    let end = start
        .checked_add(compressed)
        .ok_or_else(|| "ZIP member size overflow".to_string())?;
    if end > archive.len() {
        return Err("truncated ZIP member data".into());
    }
    Ok(&archive[start..end])
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, String> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| "truncated ZIP header".to_string())?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| "truncated ZIP header".to_string())?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Build a stored-entry ZIP with the given members (test fixture only).
#[cfg(test)]
pub(super) fn stored_zip_multi_for_tests(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central_records = Vec::new();
    for (name, data) in entries {
        let crc = crc32(data);
        let local = out.len() as u32;
        out.extend_from_slice(&LOCAL_SIGNATURE.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);

        let mut record = Vec::new();
        record.extend_from_slice(&CENTRAL_SIGNATURE.to_le_bytes());
        record.extend_from_slice(&20u16.to_le_bytes());
        record.extend_from_slice(&20u16.to_le_bytes());
        record.extend_from_slice(&0u16.to_le_bytes());
        record.extend_from_slice(&0u16.to_le_bytes());
        record.extend_from_slice(&0u32.to_le_bytes());
        record.extend_from_slice(&crc.to_le_bytes());
        record.extend_from_slice(&(data.len() as u32).to_le_bytes());
        record.extend_from_slice(&(data.len() as u32).to_le_bytes());
        record.extend_from_slice(&(name.len() as u16).to_le_bytes());
        record.extend_from_slice(&0u16.to_le_bytes());
        record.extend_from_slice(&0u16.to_le_bytes());
        record.extend_from_slice(&0u16.to_le_bytes());
        record.extend_from_slice(&0u16.to_le_bytes());
        record.extend_from_slice(&0u32.to_le_bytes());
        record.extend_from_slice(&local.to_le_bytes());
        record.extend_from_slice(name.as_bytes());
        central_records.push(record);
    }
    let central = out.len();
    for record in &central_records {
        out.extend_from_slice(record);
    }
    let end = out.len();
    out.extend_from_slice(&EOCD_SIGNATURE.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&((end - central) as u32).to_le_bytes());
    out.extend_from_slice(&(central as u32).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

/// Build a stored-entry ZIP with one member (test fixture only).
#[cfg(test)]
pub(super) fn stored_zip_for_tests(name: &str, data: &[u8]) -> Vec<u8> {
    stored_zip_multi_for_tests(&[(name, data)])
}

#[cfg(test)]
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for byte in data {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_stored_member() {
        let archive = stored_zip_for_tests("word/document.xml", b"<w:document/>");
        assert_eq!(
            read_entry(&archive, "word/document.xml").unwrap(),
            b"<w:document/>"
        );
        assert!(read_entry(&archive, "word/styles.xml").is_err());
    }

    #[test]
    fn lists_member_names() {
        let archive = stored_zip_multi_for_tests(&[
            ("word/document.xml", b"x"),
            ("word/header-tilde.xml", b"y"),
        ]);
        assert_eq!(
            entry_names(&archive).unwrap(),
            vec![
                "word/document.xml".to_string(),
                "word/header-tilde.xml".to_string()
            ]
        );
    }

    #[test]
    fn rejects_a_truncated_archive() {
        let archive = stored_zip_for_tests("word/document.xml", b"hello");
        let truncated = &archive[..archive.len() - 4];
        assert!(read_entry(truncated, "word/document.xml").is_err());
    }
}
