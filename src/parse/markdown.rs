//! Markdown helpers: HTML tables become Markdown pipe tables.
//!
//! A Markdown file often carries raw HTML tables. The chunker and the retrieval
//! context are plain text, so an HTML table would reach the LLM as a wall of
//! tags. This module rewrites each top-level `<table>` into a pipe table with a
//! header row and a separator, preserving row/column order and cell text.
//! Existing pipe tables are left untouched.

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use once_cell::sync::Lazy;
use regex::Regex;

use crate::ids::md5_hex;
use crate::parse::external::{self, ExternalImage};
use crate::parse::{
    image_mime, unsupported_image_reason, ParsedAsset, SkippedAsset, MAX_ASSETS_PER_DOCUMENT,
    MAX_ASSET_BYTES, MAX_DOCUMENT_ASSET_BYTES,
};

static TABLE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?is)<table\b[^>]*>(.*?)</table>").unwrap());
static ROW: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?is)<tr\b[^>]*>(.*?)</tr>").unwrap());
static CELL: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?is)<t([dh])\b([^>]*)>(.*?)</t[dh]>").unwrap());
static SPAN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r#"(?i)\b(rowspan|colspan)\s*=\s*["']?(\d+)"#).unwrap());
static TAG: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?is)<[^>]+>").unwrap());
static MARKDOWN_IMAGE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?s)!\[([^\]]*)\]\(\s*data:(image/[a-zA-Z0-9.+-]+);base64,([^)]*?)\s*\)").unwrap()
});
static HTML_IMAGE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?is)<img\b([^>]*?)\bsrc\s*=\s*["']\s*data:(image/[a-zA-Z0-9.+-]+);base64,([^"']+?)\s*["']([^>]*)>"#,
    )
    .unwrap()
});
static ALT_ATTR: Lazy<Regex> =
    Lazy::new(|| Regex::new(r#"(?is)\balt\s*=\s*["']([^"']*)["']"#).unwrap());
static MARKDOWN_EXTERNAL: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?s)!\[([^\]]*)\]\(\s*(https?://[^)\s]+)\s*\)").unwrap());
static HTML_EXTERNAL: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r#"(?is)<img\b([^>]*?)\bsrc\s*=\s*["']\s*(https?://[^"']+?)\s*["']([^>]*)>"#)
        .unwrap()
});

/// Replace raw HTML tables in `text` with Markdown pipe tables.
pub fn normalize_tables(text: &str) -> String {
    if !text.to_ascii_lowercase().contains("<table") {
        return text.to_string();
    }
    TABLE
        .replace_all(text, |captures: &regex::Captures<'_>| {
            render_table(&captures[1]).unwrap_or_default()
        })
        .into_owned()
}

fn render_table(body: &str) -> Option<String> {
    let mut rows: Vec<Vec<Cell>> = Vec::new();
    for row in ROW.captures_iter(body) {
        let mut cells = Vec::new();
        for cell in CELL.captures_iter(&row[1]) {
            let mut rowspan = 1usize;
            let mut colspan = 1usize;
            for span in SPAN.captures_iter(&cell[2]) {
                let value = span[2].parse::<usize>().unwrap_or(1).clamp(1, 64);
                if span[1].eq_ignore_ascii_case("rowspan") {
                    rowspan = value;
                } else {
                    colspan = value;
                }
            }
            let text = TAG.replace_all(&cell[3], " ");
            let text = crate::html::unescape(&text);
            let text = text
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .replace('|', "\\|");
            cells.push(Cell {
                value: text,
                rowspan,
                colspan,
            });
        }
        if !cells.is_empty() {
            rows.push(cells);
        }
    }
    if rows.is_empty() {
        return None;
    }
    let row_count = rows.len();
    let mut grid: Vec<Vec<Option<String>>> = vec![Vec::new(); row_count];
    for (index, cells) in rows.iter().enumerate() {
        let mut column = 0usize;
        for cell in cells {
            // A rowspan from an earlier row already owns this column.
            while column < grid[index].len() && grid[index][column].is_some() {
                column += 1;
            }
            let rowspan = cell.rowspan.min(row_count - index).max(1);
            let colspan = cell.colspan.max(1);
            for down in 0..rowspan {
                let target_row = index + down;
                if grid[target_row].len() < column + colspan {
                    grid[target_row].resize(column + colspan, None);
                }
                for right in 0..colspan {
                    if grid[target_row][column + right].is_some() {
                        continue;
                    }
                    let value = if down == 0 && right == 0 {
                        cell.value.clone()
                    } else if down == 0 {
                        String::new()
                    } else {
                        // Markdown has no rowspan: repeat the value in every
                        // covered row so it does not disappear.
                        cell.value.clone()
                    };
                    grid[target_row][column + right] = Some(value);
                }
            }
            column += colspan;
        }
    }
    let width = grid.iter().map(Vec::len).max().unwrap_or(0);
    if width == 0 {
        return None;
    }
    let mut out = String::new();
    out.push('|');
    for index in 0..width {
        out.push(' ');
        out.push_str(
            grid[0]
                .get(index)
                .and_then(|cell| cell.as_deref())
                .unwrap_or(""),
        );
        out.push_str(" |");
    }
    out.push('\n');
    out.push('|');
    for _ in 0..width {
        out.push_str(" --- |");
    }
    out.push('\n');
    for row in grid.iter().skip(1) {
        out.push('|');
        for index in 0..width {
            out.push(' ');
            out.push_str(
                row.get(index)
                    .and_then(|cell| cell.as_deref())
                    .unwrap_or(""),
            );
            out.push_str(" |");
        }
        out.push('\n');
    }
    Some(out.trim_end().to_string())
}

struct Cell {
    value: String,
    rowspan: usize,
    colspan: usize,
}

/// Replace Markdown and HTML image references to `http`/`https` URLs with an
/// unresolved placeholder.
///
/// The placeholder is `![alt](rustrag-external:<md5-of-url>)`; it carries no URL
/// in the text, so the renderer never leaks an attacker-controlled string into
/// chunks. [`crate::parse::external::resolve_images`] later turns it into an
/// asset marker or a plain `[image]`. `data:` references are left for
/// [`extract_data_images`].
pub(crate) fn extract_external_images(text: &str) -> (String, Vec<ExternalImage>) {
    let mut images: Vec<ExternalImage> = Vec::new();
    let mut seen = std::collections::HashSet::new();

    let text = HTML_EXTERNAL
        .replace_all(text, |captures: &regex::Captures<'_>| {
            let alt = ALT_ATTR
                .captures(&captures[1])
                .or_else(|| ALT_ATTR.captures(&captures[3]))
                .map(|alt| alt[1].to_string())
                .unwrap_or_default();
            record_external(&captures[2], &alt, &mut images, &mut seen)
        })
        .into_owned();

    let text = MARKDOWN_EXTERNAL
        .replace_all(&text, |captures: &regex::Captures<'_>| {
            record_external(&captures[2], &captures[1], &mut images, &mut seen)
        })
        .into_owned();

    (text, images)
}

fn record_external(
    url: &str,
    alt: &str,
    images: &mut Vec<ExternalImage>,
    seen: &mut std::collections::HashSet<String>,
) -> String {
    let url = url.trim();
    let alt = alt.trim();
    if seen.insert(url.to_string()) {
        images.push(ExternalImage {
            url: url.to_string(),
            alt: alt.to_string(),
        });
    }
    external::placeholder(alt, url)
}

/// Extract inline `data:` images and replace each with a workspace marker.
///
/// Supports Markdown `![alt](data:image/png;base64,…)` and HTML
/// `<img src="data:…">`. A data URI is never left in the text: it would bloat
/// every chunk and embedding. Unsupported MIME types, invalid base64 and
/// assets above the per-image or per-document caps become a plain `[image]`.
/// The returned markers are `![alt](rustrag-asset:<id>)`, where `<id>` is the MD5
/// of the decoded bytes. SVG/EMF/WMF are also recorded in the third value.
pub fn extract_data_images(text: &str) -> (String, Vec<ParsedAsset>, Vec<SkippedAsset>) {
    let mut assets = Vec::new();
    let mut skipped = Vec::new();
    let mut total = 0usize;
    let mut seen = std::collections::HashSet::new();

    let text = HTML_IMAGE
        .replace_all(text, |captures: &regex::Captures<'_>| {
            let alt = ALT_ATTR
                .captures(&captures[1])
                .or_else(|| ALT_ATTR.captures(&captures[4]))
                .map(|alt| alt[1].to_string())
                .unwrap_or_default();
            image_marker(
                &captures[2],
                &captures[3],
                &alt,
                &mut assets,
                &mut skipped,
                &mut total,
                &mut seen,
            )
        })
        .into_owned();

    let text = MARKDOWN_IMAGE
        .replace_all(&text, |captures: &regex::Captures<'_>| {
            image_marker(
                &captures[2],
                &captures[3],
                &captures[1],
                &mut assets,
                &mut skipped,
                &mut total,
                &mut seen,
            )
        })
        .into_owned();

    (text, assets, skipped)
}

fn image_marker(
    mime: &str,
    payload: &str,
    alt: &str,
    assets: &mut Vec<ParsedAsset>,
    skipped: &mut Vec<SkippedAsset>,
    total: &mut usize,
    seen: &mut std::collections::HashSet<String>,
) -> String {
    if assets.len() >= MAX_ASSETS_PER_DOCUMENT {
        return "[image]".to_string();
    }
    let Some(extension) = image_extension(mime) else {
        let mime = mime.trim().to_ascii_lowercase();
        if matches!(
            mime.as_str(),
            "image/svg+xml" | "image/x-emf" | "image/emf" | "image/x-wmf" | "image/wmf"
        ) {
            skipped.push(SkippedAsset {
                reason: unsupported_image_reason(&mime).to_string(),
                mime,
            });
        }
        return "[image]".to_string();
    };
    let compact: String = payload
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect();
    let Ok(bytes) = BASE64.decode(compact.as_bytes()) else {
        return "[image]".to_string();
    };
    if bytes.is_empty()
        || bytes.len() > MAX_ASSET_BYTES
        || total.saturating_add(bytes.len()) > MAX_DOCUMENT_ASSET_BYTES
    {
        return "[image]".to_string();
    }
    let id = md5_hex(&bytes);
    if seen.insert(id.clone()) {
        *total += bytes.len();
        assets.push(ParsedAsset {
            bytes,
            mime: image_mime(extension)
                .unwrap_or("application/octet-stream")
                .to_string(),
            file_name: format!("inline.{extension}"),
            alt: alt.trim().to_string(),
        });
    }
    let alt = alt.trim();
    format!("![{alt}](rustrag-asset:{id})")
}

fn image_extension(mime: &str) -> Option<&'static str> {
    match mime.to_ascii_lowercase().as_str() {
        "image/png" => Some("png"),
        "image/jpeg" => Some("jpg"),
        "image/gif" => Some("gif"),
        "image/webp" => Some("webp"),
        "image/bmp" => Some("bmp"),
        "image/tiff" => Some("tiff"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn html_table_becomes_a_pipe_table() {
        let text = "До\n<table><tr><th>Товар</th><th>Цена</th></tr>\
<tr><td>Стол</td><td>100</td></tr></table>\nПосле";
        let out = normalize_tables(text);
        assert!(out.contains("| Товар | Цена |"));
        assert!(out.contains("| Стол | 100 |"));
        assert!(!out.contains("<table"));
        assert!(out.contains("До"));
        assert!(out.contains("После"));
    }

    #[test]
    fn existing_markdown_is_untouched() {
        let text = "| a | b |\n| --- | --- |\n| 1 | 2 |";
        assert_eq!(normalize_tables(text), text);
    }

    #[test]
    fn colspan_and_rowspan_are_flattened_without_losing_values() {
        let text = "<table>\
<tr><td rowspan=\"2\">Товар</td><td>Цена</td></tr>\
<tr><td>100</td></tr>\
<tr><td colspan=\"2\">Итого</td><td>5</td></tr>\
</table>";
        let out = normalize_tables(text);
        assert!(out.contains("| Товар | Цена |"), "{out}");
        assert!(out.contains("| Товар | 100 |"), "{out}");
        assert!(out.contains("| Итого |  | 5 |"), "{out}");
    }

    #[test]
    fn cells_with_pipes_and_entities_are_escaped() {
        let text = "<table><tr><td>a|b</td><td>&lt;x&gt;</td></tr></table>";
        let out = normalize_tables(text);
        assert!(out.contains("a\\|b"));
        assert!(out.contains("<x>"));
    }

    #[test]
    fn inline_data_images_become_asset_markers() {
        use base64::Engine as _;
        let first = b"tiny-png";
        let second = b"tiny-jpeg";
        let encoded_first = base64::engine::general_purpose::STANDARD.encode(first);
        let encoded_second = base64::engine::general_purpose::STANDARD.encode(second);
        let text = format!(
            "До ![Печать](data:image/png;base64,{encoded_first}) после\n\
             <img alt=\"Схема\" src=\"data:image/jpeg;base64,{encoded_second}\">"
        );
        let (out, assets, skipped) = extract_data_images(&text);
        assert!(skipped.is_empty());
        assert_eq!(assets.len(), 2);
        assert_eq!(assets[0].mime, "image/jpeg");
        assert_eq!(assets[1].mime, "image/png");
        let first_id = crate::ids::md5_hex(first);
        let second_id = crate::ids::md5_hex(second);
        assert!(
            out.contains(&format!("![Печать](rustrag-asset:{first_id})")),
            "{out}"
        );
        assert!(
            out.contains(&format!("![Схема](rustrag-asset:{second_id})")),
            "{out}"
        );
        assert!(!out.contains("base64"));
    }

    #[test]
    fn invalid_or_unsupported_data_images_are_removed() {
        let (out, assets, skipped) = extract_data_images(
            "![x](data:image/svg+xml;base64,PHN2Zy8+) ![y](data:image/png;base64,@@@)",
        );
        assert!(assets.is_empty());
        assert!(!out.contains("data:"), "{out}");
        assert_eq!(out.matches("[image]").count(), 2, "{out}");
        assert_eq!(skipped.len(), 1, "{skipped:?}");
        assert_eq!(skipped[0].mime, "image/svg+xml");
        assert!(skipped[0].reason.contains("SVG"));
    }

    #[test]
    fn external_references_become_placeholders() {
        let url = "https://example.com/a.png";
        let text = format!("![Печать]({url}) <img alt=\"Схема\" src=\"{url}?v=2\">");
        let (out, images) = extract_external_images(&text);
        assert_eq!(images.len(), 2);
        let first = external::placeholder_id(url);
        assert!(
            out.contains(&format!("![Печать](rustrag-external:{first})")),
            "{out}"
        );
        assert!(!out.contains("https://"), "{out}");
    }
}
