//! Minimal `multipart/form-data` parser for the WebUI upload endpoint.
//!
//! `axum`'s multipart extractor needs the optional `multer` dependency, which is
//! not in the offline crate cache. The WebUI sends exactly one `file` part, so a
//! small byte scanner is enough: find the boundary, split parts on
//! `\r\n--boundary`, read headers up to a blank line, and return the bytes.
//!
//! The parser never assumes UTF-8: an uploaded PDF body is binary and must be
//! rejected by the handler, not mangled here.

/// One part of a multipart body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    /// `Content-Disposition` name, when present.
    pub name: Option<String>,
    /// `Content-Disposition` filename, when present.
    pub filename: Option<String>,
    /// `Content-Type`, when present.
    pub content_type: Option<String>,
    /// Raw body bytes.
    pub data: Vec<u8>,
}

/// Extract the boundary from a `Content-Type: multipart/form-data` header.
pub fn boundary(content_type: &str) -> Result<String, String> {
    if !content_type
        .to_ascii_lowercase()
        .starts_with("multipart/form-data")
    {
        return Err("expected multipart/form-data".into());
    }
    for part in content_type.split(';').skip(1) {
        let part = part.trim();
        if let Some(value) = part.strip_prefix("boundary=") {
            let value = value.trim().trim_matches('"');
            if !value.is_empty() {
                return Ok(value.to_string());
            }
        }
    }
    Err("multipart boundary is missing".into())
}

/// Parse a complete multipart body.
///
/// Returns an error when the boundary is missing, a part has no header block or
/// the terminating boundary never appears; a truncated body must not half-index.
pub fn parse(body: &[u8], boundary: &str) -> Result<Vec<Part>, String> {
    let delimiter = format!("--{boundary}").into_bytes();
    let separator = format!("\r\n--{boundary}").into_bytes();
    let mut parts = Vec::new();

    let Some(mut cursor) = find(body, &delimiter, 0) else {
        return Err("multipart boundary not found".into());
    };
    cursor += delimiter.len();
    loop {
        // `--` after the delimiter closes the body.
        if body.get(cursor..cursor + 2) == Some(b"--") {
            break;
        }
        if body.get(cursor..cursor + 2) == Some(b"\r\n") {
            cursor += 2;
        }
        let Some(header_end) = find(body, b"\r\n\r\n", cursor) else {
            return Err("multipart part has no header terminator".into());
        };
        let headers = std::str::from_utf8(&body[cursor..header_end])
            .map_err(|_| "multipart headers are not UTF-8".to_string())?;
        let data_start = header_end + 4;
        let Some(next) = find(body, &separator, data_start) else {
            return Err("multipart body is truncated".into());
        };
        let data = body[data_start..next].to_vec();
        parts.push(Part {
            name: parameter(headers, "name"),
            filename: parameter(headers, "filename"),
            content_type: header(headers, "content-type"),
            data,
        });
        cursor = next + separator.len();
    }
    Ok(parts)
}

fn find(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from > haystack.len() {
        return None;
    }
    haystack[from..]
        .windows(needle.len())
        .position(|window| window == needle)
        .map(|offset| from + offset)
}

fn header(headers: &str, want: &str) -> Option<String> {
    headers.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.trim()
            .eq_ignore_ascii_case(want)
            .then(|| value.trim().to_string())
    })
}

fn parameter(headers: &str, want: &str) -> Option<String> {
    let value = header(headers, "content-disposition")?;
    for part in value.split(';').skip(1) {
        let part = part.trim();
        let Some((name, rest)) = part.split_once('=') else {
            continue;
        };
        let extended = name.trim().ends_with('*');
        if !name.trim().trim_end_matches('*').eq_ignore_ascii_case(want) {
            continue;
        }
        let rest = rest.trim();
        if extended {
            // RFC 5987: filename*=UTF-8''%D0%B4...
            let encoded = rest
                .strip_prefix("UTF-8''")
                .or_else(|| rest.strip_prefix("utf-8''"))
                .unwrap_or(rest);
            return Some(percent_decode(encoded));
        }
        return Some(rest.trim_matches('"').to_string());
    }
    None
}

fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' && index + 2 < bytes.len() {
            if let (Some(high), Some(low)) = (hex(bytes[index + 1]), hex(bytes[index + 2])) {
                out.push(high * 16 + low);
                index += 3;
                continue;
            }
        }
        out.push(bytes[index]);
        index += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

fn hex(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body() -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(b"--X\r\n");
        body.extend_from_slice(
            b"Content-Disposition: form-data; name=\"file\"; filename=\"doc.txt\"\r\n",
        );
        body.extend_from_slice(b"Content-Type: text/plain\r\n\r\n");
        body.extend_from_slice("Привет, мир!\r\n".as_bytes());
        body.extend_from_slice(b"--X--\r\n");
        body
    }

    #[test]
    fn parses_one_file_part() {
        let parts = parse(&body(), "X").unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].name.as_deref(), Some("file"));
        assert_eq!(parts[0].filename.as_deref(), Some("doc.txt"));
        assert_eq!(parts[0].content_type.as_deref(), Some("text/plain"));
        assert_eq!(
            String::from_utf8(parts[0].data.clone()).unwrap(),
            "Привет, мир!"
        );
    }

    #[test]
    fn boundary_comes_from_content_type() {
        assert_eq!(
            boundary("multipart/form-data; boundary=\"abc\"").unwrap(),
            "abc"
        );
        assert!(boundary("application/json").is_err());
        assert!(boundary("multipart/form-data").is_err());
    }

    #[test]
    fn truncated_bodies_are_rejected() {
        let mut body = body();
        body.truncate(body.len() - 8);
        assert!(parse(&body, "X").is_err());
    }

    #[test]
    fn rfc5987_filenames_are_decoded() {
        let mut body = Vec::new();
        body.extend_from_slice(b"--X\r\n");
        body.extend_from_slice(
            b"Content-Disposition: form-data; name=\"file\"; filename*=UTF-8''%D0%B4.doc\r\n\r\n",
        );
        body.extend_from_slice(b"x\r\n--X--\r\n");
        let parts = parse(&body, "X").unwrap();
        assert_eq!(parts[0].filename.as_deref(), Some("д.doc"));
    }
}
