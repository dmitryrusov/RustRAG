//! Document parsing for uploads: text, Markdown tables, DOCX and PDF sidecars.
//!
//! Routing is by extension, never by trusting a content type:
//!
//! | Extension | Engine | Notes |
//! |---|---|---|
//! | `.txt`, `.text`, `.json`, `.csv` | native text | strict UTF-8 |
//! | `.md`, `.markdown` | native Markdown | HTML tables become pipe tables |
//! | `.docx` | native OOXML | headings, lists, tables, equations |
//! | `.pdf` | sidecar | Docling by default, MinerU optional |
//!
//! A PDF is rejected with [`ParseError::Unavailable`] when no sidecar is
//! configured; the product does not ship a Python runtime. The DOCX reader is
//! pure Rust (`flate2` + `quick-xml`), so Office documents work offline.

pub mod docx;
pub mod external;
pub mod markdown;
pub mod sidecar;
mod zip;

use std::fmt;

pub use sidecar::{ParserConfig, ParserKind};

/// One binary asset extracted during parsing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedAsset {
    /// Original bytes.
    pub bytes: Vec<u8>,
    /// MIME type (`image/png`, `image/jpeg`, …).
    pub mime: String,
    /// Media path or file name inside the source document.
    pub file_name: String,
    /// Alternative text or caption from the source.
    pub alt: String,
}

/// An image that was present in the source but deliberately not extracted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkippedAsset {
    /// Declared or detected MIME type (`image/svg+xml`, `image/*`, …).
    pub mime: String,
    /// Short reason, for example `SVG is not rasterized for safety`.
    pub reason: String,
}

/// A parsed upload ready for chunking.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parsed {
    /// Extracted text, with `![alt](rustrag-asset:<id>)` markers for images.
    pub text: String,
    /// Engine that produced it (`native-text`, `native-docx`, `docling`, …).
    pub engine: &'static str,
    /// Images extracted from the source, content-addressed later.
    pub assets: Vec<ParsedAsset>,
    /// Images that were rejected or could not be fetched.
    pub skipped: Vec<SkippedAsset>,
}

/// Largest single asset accepted.
pub const MAX_ASSET_BYTES: usize = 8 * 1024 * 1024;
/// Largest total asset payload accepted for one document.
pub const MAX_DOCUMENT_ASSET_BYTES: usize = 32 * 1024 * 1024;
/// Largest number of assets accepted for one document.
pub const MAX_ASSETS_PER_DOCUMENT: usize = 64;

/// MIME type accepted for an extracted image.
///
/// SVG is rejected on purpose: it can carry script and would be served from the
/// API origin. EMF/WMF are Windows metafiles that neither a browser nor a VLM
/// reads, so they stay a plain `[image]` placeholder.
pub fn image_mime(extension: &str) -> Option<&'static str> {
    match extension
        .trim_start_matches('.')
        .to_ascii_lowercase()
        .as_str()
    {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "gif" => Some("image/gif"),
        "webp" => Some("image/webp"),
        "bmp" => Some("image/bmp"),
        "tif" | "tiff" => Some("image/tiff"),
        _ => None,
    }
}

/// Short static reason for an image MIME that is not extracted.
pub(crate) fn unsupported_image_reason(mime: &str) -> &'static str {
    match mime.to_ascii_lowercase().as_str() {
        "image/svg+xml" => "SVG is not rasterized for safety",
        "image/x-emf" | "image/emf" => "EMF metafiles are not rasterized",
        "image/x-wmf" | "image/wmf" => "WMF metafiles are not rasterized",
        _ => "unsupported image type",
    }
}

/// Why an upload could not be parsed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseError {
    /// The extension is not supported at all.
    Unsupported(String),
    /// The document is malformed, empty or not UTF-8.
    Invalid(String),
    /// A sidecar is required but not configured, or it failed.
    Unavailable(String),
}

impl fmt::Display for ParseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(message) | Self::Invalid(message) | Self::Unavailable(message) => {
                formatter.write_str(message)
            }
        }
    }
}

impl std::error::Error for ParseError {}

/// Extensions the native reader accepts without a sidecar.
pub const NATIVE_EXTENSIONS: &[&str] = &["txt", "text", "md", "markdown", "json", "csv", "docx"];

/// Extensions handled by a sidecar.
pub const SIDECAR_EXTENSIONS: &[&str] = &["pdf"];

/// Extensions currently usable in this configuration.
pub fn supported_extensions(config: &ParserConfig) -> Vec<&'static str> {
    let mut out = NATIVE_EXTENSIONS.to_vec();
    if config.enabled() {
        out.extend_from_slice(SIDECAR_EXTENSIONS);
    }
    out
}

/// True when `extension` can be accepted by this configuration.
pub fn accepts(extension: &str, config: &ParserConfig) -> bool {
    let extension = extension.to_ascii_lowercase();
    NATIVE_EXTENSIONS.contains(&extension.as_str())
        || (config.enabled() && SIDECAR_EXTENSIONS.contains(&extension.as_str()))
}

/// True for extensions whose bytes are not UTF-8 text.
pub fn is_binary(extension: &str) -> bool {
    matches!(extension.to_ascii_lowercase().as_str(), "docx" | "pdf")
}

/// True when an upload should keep its raw bytes for the parser stage.
///
/// Binary formats and Markdown go through `parse_upload`; Markdown is text, but
/// only the parser extracts inline `data:` images and stores them as assets.
pub fn needs_parser(extension: &str) -> bool {
    let extension = extension.to_ascii_lowercase();
    is_binary(&extension) || matches!(extension.as_str(), "md" | "markdown")
}

/// Parse one upload.
///
/// # Errors
///
/// [`ParseError::Unsupported`] for an unknown extension,
/// [`ParseError::Invalid`] for malformed content, and
/// [`ParseError::Unavailable`] when a PDF needs an unconfigured sidecar.
pub async fn parse_upload(
    filename: &str,
    bytes: &[u8],
    config: &ParserConfig,
) -> Result<Parsed, ParseError> {
    let extension = filename
        .rsplit_once('.')
        .map(|(_, extension)| extension.to_ascii_lowercase())
        .unwrap_or_default();
    match extension.as_str() {
        "txt" | "text" | "json" | "csv" => {
            let text = text_body(bytes)?;
            Ok(Parsed {
                text,
                engine: "native-text",
                assets: Vec::new(),
                skipped: Vec::new(),
            })
        }
        "md" | "markdown" => {
            let (text, assets, skipped) = markdown_pipeline(text_body(bytes)?, true, config).await;
            Ok(Parsed {
                text,
                engine: "native-markdown",
                assets,
                skipped,
            })
        }
        "docx" => match crate::blocking::off_worker(|| docx::parse_docx(bytes)) {
            Ok(parsed) => {
                let docx::DocxText {
                    text: body,
                    blocks: _,
                    mut assets,
                    external,
                    mut skipped,
                } = parsed;
                let normalized = markdown::normalize_tables(&body);
                let (text, extra, mut extra_skipped) = markdown::extract_data_images(&normalized);
                assets.extend(extra);
                skipped.append(&mut extra_skipped);
                let text =
                    external::resolve_images(text, external, &mut assets, &mut skipped, config)
                        .await;
                Ok(Parsed {
                    text,
                    engine: "native-docx",
                    assets,
                    skipped,
                })
            }
            // A damaged or unusually structured package still has a chance
            // through the sidecar, which accepts DOCX as well. This keeps the
            // native path dependency-free without making it a single point of
            // failure when an operator already runs Docling/MinerU.
            Err(native_error) if config.enabled() => {
                let text = config
                    .convert(filename, bytes)
                    .await
                    .map_err(ParseError::Unavailable)?;
                if text.trim().is_empty() {
                    return Err(ParseError::Invalid(native_error));
                }
                let (text, assets, skipped) = markdown_pipeline(text, false, config).await;
                Ok(Parsed {
                    text,
                    engine: config.kind.as_str(),
                    assets,
                    skipped,
                })
            }
            Err(error) => Err(ParseError::Invalid(error)),
        },
        "pdf" => {
            if !config.enabled() {
                return Err(ParseError::Unavailable(
                    "PDF parsing needs a sidecar: set RUSTRAG_PARSER_URL to a Docling \
                     (/v1/convert/file) or MinerU (/file_parse) endpoint"
                        .into(),
                ));
            }
            let text = config
                .convert(filename, bytes)
                .await
                .map_err(ParseError::Unavailable)?;
            let text = text.trim().to_string();
            if text.is_empty() {
                return Err(ParseError::Invalid(
                    "the PDF sidecar returned an empty document".into(),
                ));
            }
            let (text, assets, skipped) = markdown_pipeline(text, false, config).await;
            Ok(Parsed {
                text,
                engine: config.kind.as_str(),
                assets,
                skipped,
            })
        }
        "" => Err(ParseError::Unsupported(
            "the uploaded file has no extension".into(),
        )),
        other => Err(ParseError::Unsupported(format!(
            "unsupported file type '.{other}'; supported: {}",
            supported_extensions(config).join(", ")
        ))),
    }
}

/// Run Markdown-ish text through HTML tables, `data:` and external images.
async fn markdown_pipeline(
    text: String,
    normalize: bool,
    config: &ParserConfig,
) -> (String, Vec<ParsedAsset>, Vec<SkippedAsset>) {
    let text = if normalize {
        markdown::normalize_tables(&text)
    } else {
        text
    };
    let (text, external) = markdown::extract_external_images(&text);
    let (mut text, mut assets, mut skipped) = markdown::extract_data_images(&text);
    text = external::resolve_images(text, external, &mut assets, &mut skipped, config).await;
    (text, assets, skipped)
}

fn text_body(bytes: &[u8]) -> Result<String, ParseError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| ParseError::Invalid("file is not valid UTF-8 text".into()))?;
    let text = text.trim_start_matches('\u{feff}');
    if text.trim().is_empty() {
        return Err(ParseError::Invalid("file is empty".into()));
    }
    Ok(text.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn text_and_markdown_are_routed() {
        let config = ParserConfig::default();
        let parsed = parse_upload("a.txt", "Привет".as_bytes(), &config)
            .await
            .unwrap();
        assert_eq!(parsed.engine, "native-text");
        assert_eq!(parsed.text, "Привет");

        let table = "<table><tr><td>a</td><td>b</td></tr></table>";
        let parsed = parse_upload("a.md", table.as_bytes(), &config)
            .await
            .unwrap();
        assert_eq!(parsed.engine, "native-markdown");
        assert!(parsed.text.contains("| a | b |"));
    }

    #[tokio::test]
    async fn pdf_without_a_sidecar_is_unavailable() {
        let error = parse_upload("a.pdf", b"%PDF", &ParserConfig::default())
            .await
            .unwrap_err();
        assert!(matches!(error, ParseError::Unavailable(_)));
        assert!(!accepts("pdf", &ParserConfig::default()));
    }
}
