//! Optional HTTP sidecar for PDF and scanned documents.
//!
//! Two protocols are supported because they lead the open-source field on
//! layout, tables and multilingual OCR:
//!
//! - **Docling Serve** (`POST /v1/convert/file`, multipart `files`, form
//!   `to_formats=md`) returns Markdown in `document.md_content`. It is the
//!   default: one container, one request, no task polling.
//! - **MinerU** (`POST /file_parse`, multipart `files`, `return_md=true`)
//!   returns `md_content` or a ZIP whose Markdown member is extracted. MinerU
//!   is the accuracy leader on complex tables and scans, so it is available as
//!   an explicit choice.
//!
//! The sidecar is optional. Without `RUSTRAG_PARSER_URL` a PDF upload answers
//! `415` with the configuration hint; the product itself still has no Python
//! dependency. The API key comes only from `RUSTRAG_PARSER_API_KEY` and is hidden
//! by the manual `Debug`.

use std::fmt;
use std::time::Duration;

use super::zip;

/// Which sidecar protocol to speak.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ParserKind {
    /// Docling Serve `/v1/convert/file`.
    #[default]
    Docling,
    /// MinerU `/file_parse`.
    Mineru,
}

impl ParserKind {
    /// Parse `RUSTRAG_PARSER_KIND` / `--parser-kind`.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "docling" | "docling-serve" => Some(Self::Docling),
            "mineru" | "mineru-api" => Some(Self::Mineru),
            _ => None,
        }
    }

    /// Stable name used in reports and status metadata.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Docling => "docling",
            Self::Mineru => "mineru",
        }
    }
}

/// Sidecar endpoint and limits.
#[derive(Clone)]
pub struct ParserConfig {
    /// Base URL, for example `http://127.0.0.1:5001`. `None` disables PDFs.
    pub url: Option<String>,
    /// Protocol.
    pub kind: ParserKind,
    /// Per-request timeout.
    pub timeout: Duration,
    /// Optional bearer token (`RUSTRAG_PARSER_API_KEY`).
    pub api_key: Option<String>,
    /// Fetch images referenced by `http(s)` URL (`RUSTRAG_EXTERNAL_IMAGES`).
    ///
    /// Disabled by default: a URL inside an uploaded document is
    /// attacker-controlled. When enabled, every reference still passes the
    /// SSRF guard in [`crate::parse::external`].
    pub external_images: bool,
    /// Test-only loopback allowance for the external-image SSRF guard.
    #[cfg(test)]
    pub(crate) allow_loopback: bool,
}

impl Default for ParserConfig {
    fn default() -> Self {
        Self {
            url: None,
            kind: ParserKind::Docling,
            timeout: Duration::from_secs(300),
            api_key: None,
            external_images: false,
            #[cfg(test)]
            allow_loopback: false,
        }
    }
}

impl fmt::Debug for ParserConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ParserConfig")
            .field("url", &self.url)
            .field("kind", &self.kind)
            .field("timeout", &self.timeout)
            .field("api_key", &self.api_key.as_ref().map(|_| "***"))
            .field("external_images", &self.external_images)
            .finish()
    }
}

impl ParserConfig {
    /// Read `RUSTRAG_PARSER_URL`, `RUSTRAG_PARSER_KIND`, `RUSTRAG_PARSER_TIMEOUT`,
    /// `RUSTRAG_PARSER_API_KEY` and `RUSTRAG_EXTERNAL_IMAGES`.
    ///
    /// An empty URL means "disabled"; an unknown kind or a non-numeric timeout
    /// is ignored (the default is kept) so a typo cannot take the server down.
    /// `RUSTRAG_EXTERNAL_IMAGES` accepts `1`, `true`, `yes` or `on`
    /// (case-insensitive, trimmed); anything else keeps external images off.
    pub fn from_env() -> Self {
        let mut config = Self::default();
        if let Ok(url) = std::env::var("RUSTRAG_PARSER_URL") {
            let url = url.trim().trim_end_matches('/').to_string();
            if !url.is_empty() {
                config.url = Some(url);
            }
        }
        if let Ok(kind) = std::env::var("RUSTRAG_PARSER_KIND") {
            if let Some(kind) = ParserKind::parse(&kind) {
                config.kind = kind;
            }
        }
        if let Ok(seconds) = std::env::var("RUSTRAG_PARSER_TIMEOUT") {
            if let Ok(seconds) = seconds.parse::<u64>() {
                config.timeout = Duration::from_secs(seconds.clamp(1, 3600));
            }
        }
        if let Ok(key) = std::env::var("RUSTRAG_PARSER_API_KEY") {
            if !key.trim().is_empty() {
                config.api_key = Some(key);
            }
        }
        if let Ok(value) = std::env::var("RUSTRAG_EXTERNAL_IMAGES") {
            config.external_images = matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            );
        }
        config
    }

    /// True when a sidecar URL is configured.
    pub fn enabled(&self) -> bool {
        self.url.is_some()
    }

    /// Convert a document through the configured sidecar.
    ///
    /// # Errors
    ///
    /// No sidecar, an unreachable endpoint, a non-success status, a malformed
    /// response, or a ZIP without a Markdown member.
    pub async fn convert(&self, filename: &str, bytes: &[u8]) -> Result<String, String> {
        let Some(base) = self.url.as_deref() else {
            return Err("no parser sidecar is configured (RUSTRAG_PARSER_URL)".into());
        };
        let client = http_client()?;
        let boundary = format!(
            "rustrag-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0)
        );
        let (path, form) = match self.kind {
            ParserKind::Docling => (
                "/v1/convert/file",
                vec![("to_formats", "md"), ("do_ocr", "true")],
            ),
            ParserKind::Mineru => (
                "/file_parse",
                vec![
                    ("return_md", "true"),
                    ("return_middle_json", "false"),
                    ("return_model_output", "false"),
                    ("return_content_list", "false"),
                    ("return_images", "false"),
                    ("lang", "ru"),
                ],
            ),
        };
        let body = multipart(&boundary, filename, bytes, &form);
        let url = format!("{base}{path}");
        let mut request = client
            .post(&url)
            .timeout(self.timeout)
            .header(
                reqwest::header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(body);
        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key);
        }
        let response = request
            .send()
            .await
            .map_err(|error| format!("parser sidecar request failed: {error}"))?;
        let status = response.status();
        if !status.is_success() {
            let detail = response
                .text()
                .await
                .unwrap_or_default()
                .chars()
                .take(300)
                .collect::<String>();
            return Err(format!("parser sidecar answered {status}: {detail}"));
        }
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let body = response
            .bytes()
            .await
            .map_err(|error| format!("cannot read the parser response: {error}"))?;
        if content_type.contains("json") {
            return markdown_from_json(&body);
        }
        if content_type.contains("zip") || body.starts_with(b"PK\x03\x04") {
            return markdown_from_zip(&body);
        }
        let text = String::from_utf8(body.to_vec())
            .map_err(|_| "parser sidecar returned non-UTF-8 content".to_string())?;
        if text.trim().is_empty() {
            return Err("parser sidecar returned an empty document".into());
        }
        Ok(text)
    }
}

/// One client (and its connection pool) for every conversion; the timeout is
/// set per request.
fn http_client() -> Result<&'static reqwest::Client, String> {
    static CLIENT: std::sync::OnceLock<Result<reqwest::Client, String>> =
        std::sync::OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .build()
                .map_err(|error| format!("cannot build the parser HTTP client: {error}"))
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// A file name that cannot end the header line or its quotes.
fn header_safe(filename: &str) -> String {
    filename
        .chars()
        .map(|character| {
            if character.is_control() || matches!(character, '"' | '\\') {
                '_'
            } else {
                character
            }
        })
        .collect()
}

fn multipart(boundary: &str, filename: &str, bytes: &[u8], form: &[(&str, &str)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() + 1024);
    out.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    out.extend_from_slice(
        format!(
            "Content-Disposition: form-data; name=\"files\"; filename=\"{}\"\r\n",
            header_safe(filename)
        )
        .as_bytes(),
    );
    out.extend_from_slice(b"Content-Type: application/octet-stream\r\n\r\n");
    out.extend_from_slice(bytes);
    out.extend_from_slice(b"\r\n");
    for (name, value) in form {
        out.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        out.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
        );
        out.extend_from_slice(value.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    out
}

fn markdown_from_json(body: &[u8]) -> Result<String, String> {
    let value: serde_json::Value = serde_json::from_slice(body)
        .map_err(|error| format!("parser sidecar returned invalid JSON: {error}"))?;
    let candidates = [
        "/document/md_content",
        "/md_content",
        "/markdown",
        "/document/text_content",
        "/text_content",
        "/data/md_content",
    ];
    for pointer in candidates {
        if let Some(text) = value.pointer(pointer).and_then(|value| value.as_str()) {
            if !text.trim().is_empty() {
                return Ok(text.to_string());
            }
        }
    }
    if let Some(results) = value.get("results").and_then(|value| value.as_object()) {
        for result in results.values() {
            if let Some(text) = result.get("md_content").and_then(|value| value.as_str()) {
                if !text.trim().is_empty() {
                    return Ok(text.to_string());
                }
            }
        }
    }
    Err("parser sidecar JSON has no md_content".into())
}

fn markdown_from_zip(body: &[u8]) -> Result<String, String> {
    let mut names = Vec::new();
    for name in ["full.md", "output.md", "result.md", "document.md"] {
        names.push(name.to_string());
    }
    for name in names {
        if let Ok(bytes) = zip::read_entry(body, &name) {
            if let Ok(text) = String::from_utf8(bytes) {
                if !text.trim().is_empty() {
                    return Ok(text);
                }
            }
        }
    }
    Err("parser sidecar ZIP has no Markdown member".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_debug_hides_the_key() {
        let config = ParserConfig {
            url: Some("http://127.0.0.1:5001".into()),
            api_key: Some("secret".into()),
            ..ParserConfig::default()
        };
        let debug = format!("{config:?}");
        assert!(debug.contains("127.0.0.1:5001"));
        assert!(!debug.contains("secret"));
        assert!(debug.contains("***"));
    }

    #[test]
    fn json_shapes_are_read() {
        assert_eq!(
            markdown_from_json(r##"{"document":{"md_content":"# Заголовок"}}"##.as_bytes())
                .unwrap(),
            "# Заголовок"
        );
        assert_eq!(
            markdown_from_json(r#"{"md_content":"текст"}"#.as_bytes()).unwrap(),
            "текст"
        );
        assert!(markdown_from_json(r#"{"status":"success"}"#.as_bytes()).is_err());
    }

    #[test]
    fn a_file_name_cannot_inject_a_header_or_a_part() {
        let body = multipart(
            "b",
            "a.pdf\"\r\nContent-Type: text/html\r\n\r\n<x>\\",
            b"data",
            &[],
        );
        let text = String::from_utf8_lossy(&body);
        let header = text.lines().nth(1).unwrap();
        assert_eq!(
            header,
            "Content-Disposition: form-data; name=\"files\"; filename=\"a.pdf___Content-Type: text/html____<x>_\""
        );
        assert_eq!(text.matches("Content-Type").count(), 2, "{text}");
    }
}
