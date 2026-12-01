//! Native DOCX reader: body paragraphs, headings, lists, tables, equations,
//! headers/footers, footnotes/endnotes and embedded images.
//!
//! `word/document.xml` is read for the body and `word/_rels/document.xml.rels`
//! maps drawing relationship ids to `word/media/*`. Supported raster images
//! (PNG, JPEG, GIF, WebP, BMP, TIFF) are returned alongside the text as
//! [`ParsedAsset`]s and replaced with `![alt](rustrag-asset:<id>)` markers; any
//! other image (SVG, EMF, WMF, a broken target, a file over the cap) stays a
//! plain `[image]` placeholder. The asset pipeline turns markers into searchable
//! text and serves the bytes.
//!
//! Header/footer, footnote and endnote parts are located through the document
//! relationships (`.../header`, `.../footer`, `.../footnotes`, `.../endnotes`)
//! and, as a fail-open fallback, by the conventional names `word/header*.xml`,
//! `word/footer*.xml`, `word/footnotes.xml` and `word/endnotes.xml` inside the
//! archive. They are appended after the body:
//!
//! ```text
//! ## Колонтитулы
//! [header] …header paragraph…
//! [footer] …footer paragraph…
//!
//! ## Сноски
//! [footnote 1] …note text…
//! [endnote 1] …note text…
//! ```
//!
//! Only non-empty paragraph text is emitted. Page-number-only paragraphs
//! (`1`, `Страница 1`, `Page 1`) are dropped, identical header/footer parts are
//! emitted once, and a missing or malformed part is ignored like a broken image.
//! Footnotes and endnotes are sorted by numeric id when every id in the part
//! parses; otherwise they keep their document order. A note is included when it
//! has non-empty text, even if no `w:footnoteReference`/`w:endnoteReference`
//! points at it: legal documents often rely on orphaned notes. Duplicate body
//! references never duplicate the note text because the reader emits the note
//! definitions, not the references.
//!
//! This is deliberately not a full Word layout engine: tracked-change
//! deletions, content-control placeholder text and drawing geometry are out of
//! scope. Keeping the body text, its order, its table structure and its images
//! is what matters for retrieval. A document without these extra parts keeps the
//! exact body bytes it produced before this stage.

use std::collections::{HashMap, HashSet};

use quick_xml::events::Event;
use quick_xml::Reader;

use super::external::{self, ExternalImage};
use super::zip;
use crate::ids::md5_hex;
use crate::parse::{
    image_mime, unsupported_image_reason, ParsedAsset, SkippedAsset, MAX_ASSETS_PER_DOCUMENT,
    MAX_ASSET_BYTES, MAX_DOCUMENT_ASSET_BYTES,
};

/// One parsed DOCX body.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DocxText {
    /// Markdown-ish body in document order.
    pub text: String,
    /// Paragraphs and tables emitted.
    pub blocks: usize,
    /// Embedded images in document order.
    pub assets: Vec<ParsedAsset>,
    /// External image relationships, resolved after parsing.
    pub external: Vec<ExternalImage>,
    /// Images that were rejected (SVG/EMF/WMF, an unusable external target).
    pub skipped: Vec<SkippedAsset>,
}

struct Node {
    name: String,
    attrs: Vec<(String, String)>,
    text: String,
    children: Vec<Node>,
}

impl Node {
    fn new(name: String, attrs: Vec<(String, String)>) -> Self {
        Self {
            name,
            attrs,
            text: String::new(),
            children: Vec::new(),
        }
    }

    fn attr(&self, local: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(name, _)| name == local || local_name(name) == local)
            .map(|(_, value)| value.as_str())
    }

    fn child(&self, local: &str) -> Option<&Node> {
        self.children
            .iter()
            .find(|child| child.name == local || local_name(&child.name) == local)
    }
}

/// Parse a DOCX package.
///
/// # Errors
///
/// The archive is not a DOCX, `word/document.xml` is missing or malformed, or
/// the entry exceeds the ZIP expansion budget.
pub fn parse_docx(bytes: &[u8]) -> Result<DocxText, String> {
    let xml = zip::read_entry(bytes, "word/document.xml")
        .map_err(|error| format!("not a readable DOCX package: {error}"))?;
    let root = build_tree(&xml)?;
    let relationships = relationships(bytes);
    let body = find_node(&root, "body").ok_or_else(|| "DOCX has no w:body".to_string())?;
    let mut out = String::new();
    let mut blocks = 0;
    let mut context = RenderContext {
        archive: bytes,
        relationships: &relationships,
        assets: Vec::new(),
        external: Vec::new(),
        external_seen: HashSet::new(),
        skipped: Vec::new(),
        skipped_seen: HashSet::new(),
        total_bytes: 0,
        seen: HashSet::new(),
    };
    render_body(body, &mut out, &mut blocks, &mut context);
    let body_text = tidy(&out);
    let extras = render_extras(bytes, &relationships);
    let text = match (body_text.is_empty(), extras.is_empty()) {
        // No extra parts: keep the pre-existing body bytes untouched.
        (_, true) => body_text,
        (true, false) => format!("{extras}\n"),
        (false, false) => format!("{body_text}\n\n{extras}\n"),
    };
    if text.is_empty() {
        return Err("DOCX contains no readable text".into());
    }
    Ok(DocxText {
        text,
        blocks,
        assets: context.assets,
        external: context.external,
        skipped: context.skipped,
    })
}

/// One entry from `word/_rels/document.xml.rels`.
#[derive(Clone, Debug)]
struct Relationship {
    /// Lower-cased suffix of `Type` (`header`, `footer`, `image`, `footnotes`, …).
    kind: String,
    /// Raw `Target` as written in the relationships part.
    target: String,
    /// `TargetMode="External"`: the target is a URL, not an archive member.
    external: bool,
}

/// Relationship map plus insertion order.
#[derive(Default)]
struct Relationships {
    /// Last relationship wins for an id, matching the old image lookup.
    by_id: HashMap<String, Relationship>,
    /// Relationships in document order, used to order header/footer parts.
    ordered: Vec<Relationship>,
}

/// Relationship id → target from `word/_rels/document.xml.rels`.
fn relationships(archive: &[u8]) -> Relationships {
    let mut out = Relationships::default();
    let Ok(xml) = zip::read_entry(archive, "word/_rels/document.xml.rels") else {
        return out;
    };
    let Ok(root) = build_tree(&xml) else {
        return out;
    };
    collect_relationships(&root, &mut out);
    out
}

fn collect_relationships(node: &Node, out: &mut Relationships) {
    if local_name(&node.name) == "Relationship" {
        let id = node.attr("Id").or_else(|| node.attr("id"));
        let target = node.attr("Target").or_else(|| node.attr("target"));
        if let (Some(id), Some(target)) = (id, target) {
            let kind = node
                .attr("Type")
                .or_else(|| node.attr("type"))
                .map(relationship_kind)
                .unwrap_or_default();
            let external = node
                .attr("TargetMode")
                .or_else(|| node.attr("targetmode"))
                .is_some_and(|mode| mode.eq_ignore_ascii_case("External"));
            let relationship = Relationship {
                kind,
                target: target.to_string(),
                external,
            };
            out.by_id.insert(id.to_string(), relationship.clone());
            out.ordered.push(relationship);
        }
    }
    for child in &node.children {
        collect_relationships(child, out);
    }
}

fn relationship_kind(type_uri: &str) -> String {
    type_uri
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase()
}

/// State shared by the render walk while it collects images.
struct RenderContext<'a> {
    archive: &'a [u8],
    relationships: &'a Relationships,
    assets: Vec<ParsedAsset>,
    external: Vec<ExternalImage>,
    external_seen: HashSet<String>,
    skipped: Vec<SkippedAsset>,
    skipped_seen: HashSet<String>,
    total_bytes: usize,
    seen: HashSet<String>,
}

impl RenderContext<'_> {
    /// Read and register the image behind a drawing, returning its marker.
    fn image_marker(&mut self, node: &Node) -> Option<String> {
        if self.assets.len() >= MAX_ASSETS_PER_DOCUMENT {
            return None;
        }
        let reference = find_node(node, "blip")
            .and_then(|blip| blip.attr("embed"))
            .or_else(|| find_node(node, "imagedata").and_then(|data| data.attr("id")))?;
        let relationship = self.relationships.by_id.get(reference)?;
        if relationship.external {
            let target = relationship.target.trim();
            if target.starts_with("http://") || target.starts_with("https://") {
                let alt = drawing_alt(node);
                if self.external_seen.insert(target.to_string()) {
                    self.external.push(ExternalImage {
                        url: target.to_string(),
                        alt: alt.clone(),
                    });
                }
                return Some(external::placeholder(&alt, target));
            }
            if self.skipped_seen.insert(relationship.target.clone()) {
                self.skipped.push(SkippedAsset {
                    mime: "image/*".into(),
                    reason: "external target is not http(s)".into(),
                });
            }
            return None;
        }
        let path = part_path(&relationship.target)?;
        let extension = path.rsplit('.').next().unwrap_or_default();
        let Some(mime) = image_mime(extension) else {
            let lower = extension.to_ascii_lowercase();
            let mime = match lower.as_str() {
                "svg" => "image/svg+xml",
                "emf" => "image/x-emf",
                "wmf" => "image/x-wmf",
                _ => return None,
            };
            if self.skipped_seen.insert(relationship.target.clone()) {
                self.skipped.push(SkippedAsset {
                    mime: mime.to_string(),
                    reason: unsupported_image_reason(mime).to_string(),
                });
            }
            return None;
        };
        let bytes = zip::read_entry(self.archive, &path).ok()?;
        if bytes.is_empty()
            || bytes.len() > MAX_ASSET_BYTES
            || self.total_bytes.saturating_add(bytes.len()) > MAX_DOCUMENT_ASSET_BYTES
        {
            return None;
        }
        let id = md5_hex(&bytes);
        let alt = drawing_alt(node);
        if self.seen.insert(id.clone()) {
            self.total_bytes += bytes.len();
            self.assets.push(ParsedAsset {
                bytes,
                mime: mime.to_string(),
                file_name: path,
                alt: alt.clone(),
            });
        }
        Some(format!("![{alt}](rustrag-asset:{id})"))
    }
}

/// Normalise a relationship target to an archive path contained in `word/`.
fn part_path(target: &str) -> Option<String> {
    let target = target.replace('\\', "/");
    let mut parts: Vec<&str> = if target.starts_with('/') {
        target.trim_start_matches('/').split('/').collect()
    } else {
        let mut parts = vec!["word"];
        parts.extend(target.split('/'));
        parts
    };
    let mut out: Vec<&str> = Vec::new();
    for part in parts.drain(..) {
        match part {
            "" | "." => {}
            ".." => {
                out.pop()?;
            }
            other => out.push(other),
        }
    }
    if out.first().copied() != Some("word") || out.len() < 2 {
        return None;
    }
    Some(out.join("/"))
}

/// Normalise an archive member name that must already live under `word/`.
fn word_member_path(name: &str) -> Option<String> {
    let name = name.replace('\\', "/");
    let name = name.trim_start_matches('/');
    if !name.starts_with("word/") {
        return None;
    }
    let mut out: Vec<&str> = Vec::new();
    for part in name.split('/') {
        match part {
            "" | "." => {}
            ".." => return None,
            other => out.push(other),
        }
    }
    if out.first().copied() != Some("word") || out.len() < 2 {
        return None;
    }
    Some(out.join("/"))
}

/// Alternative text from `wp:docPr` / `pic:cNvPr`.
fn drawing_alt(node: &Node) -> String {
    for name in ["docPr", "cNvPr"] {
        if let Some(properties) = find_node(node, name) {
            if let Some(alt) = properties
                .attr("descr")
                .or_else(|| properties.attr("title"))
                .map(str::trim)
                .filter(|value| !value.is_empty())
            {
                return alt.to_string();
            }
        }
    }
    String::new()
}

fn build_tree(xml: &[u8]) -> Result<Node, String> {
    let mut reader = Reader::from_reader(xml);
    reader.trim_text(false);
    let mut buffer = Vec::new();
    let mut stack: Vec<Node> = vec![Node::new("#root".into(), Vec::new())];
    loop {
        match reader
            .read_event_into(&mut buffer)
            .map_err(|error| format!("DOCX XML error: {error}"))?
        {
            Event::Start(start) => {
                let node = Node::new(name_of(&start), attributes(&start)?);
                stack.push(node);
            }
            Event::Empty(empty) => {
                let node = Node::new(name_of(&empty), attributes(&empty)?);
                if let Some(parent) = stack.last_mut() {
                    parent.children.push(node);
                }
            }
            Event::Text(text) => {
                if let Some(current) = stack.last_mut() {
                    current.text.push_str(
                        &text
                            .unescape()
                            .map(|value| value.into_owned())
                            .unwrap_or_default(),
                    );
                }
            }
            Event::CData(data) => {
                if let Some(current) = stack.last_mut() {
                    current
                        .text
                        .push_str(&String::from_utf8_lossy(data.as_ref()));
                }
            }
            Event::End(_) => {
                if stack.len() > 1 {
                    let node = stack.pop().expect("stack has a root");
                    if let Some(parent) = stack.last_mut() {
                        parent.children.push(node);
                    }
                }
            }
            Event::Eof => break,
            _ => {}
        }
        buffer.clear();
    }
    if stack.len() != 1 {
        return Err("DOCX XML has unbalanced elements".into());
    }
    Ok(stack.pop().expect("root"))
}

fn name_of(element: &quick_xml::events::BytesStart<'_>) -> String {
    String::from_utf8_lossy(element.name().as_ref()).into_owned()
}

fn attributes(
    element: &quick_xml::events::BytesStart<'_>,
) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    for attribute in element.attributes().flatten() {
        let name = String::from_utf8_lossy(attribute.key.as_ref()).into_owned();
        let value = attribute
            .unescape_value()
            .map(|value| value.into_owned())
            .unwrap_or_else(|_| String::from_utf8_lossy(&attribute.value).into_owned());
        out.push((name, value));
    }
    Ok(out)
}

fn local_name(name: &str) -> &str {
    name.rsplit(':').next().unwrap_or(name)
}

fn find_node<'a>(node: &'a Node, local: &str) -> Option<&'a Node> {
    if local_name(&node.name) == local {
        return Some(node);
    }
    node.children
        .iter()
        .find_map(|child| find_node(child, local))
}

/// Sections appended after the body, separated by one blank line.
fn render_extras(archive: &[u8], relationships: &Relationships) -> String {
    let mut sections: Vec<String> = Vec::new();
    let header_footer = header_footer_lines(archive, relationships);
    if !header_footer.is_empty() {
        sections.push(format!("## Колонтитулы\n{}", header_footer.join("\n")));
    }
    let notes = note_lines(archive, relationships);
    if !notes.is_empty() {
        sections.push(format!("## Сноски\n{}", notes.join("\n")));
    }
    sections.join("\n\n")
}

/// Relationship targets of one kind, normalised to archive paths in order.
fn related_targets(relationships: &Relationships, kind: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for relationship in &relationships.ordered {
        if relationship.kind != kind {
            continue;
        }
        let Some(path) = part_path(&relationship.target) else {
            continue;
        };
        if !paths.contains(&path) {
            paths.push(path);
        }
    }
    paths
}

/// Read every header/footer/notes part, relationship targets first and then any
/// conventional `word/*.xml` member of the same family found in the archive.
fn part_roots(
    archive: &[u8],
    relationships: &Relationships,
    kind: &str,
    matches: fn(&str) -> bool,
) -> Vec<Node> {
    let mut paths = related_targets(relationships, kind);
    if let Ok(names) = zip::entry_names(archive) {
        let mut extra: Vec<String> = names
            .into_iter()
            .filter_map(|name| word_member_path(&name))
            .filter(|path| matches(path) && !paths.contains(path))
            .collect();
        extra.sort();
        extra.dedup();
        paths.extend(extra);
    }
    let mut roots = Vec::new();
    for path in paths {
        let Ok(xml) = zip::read_entry(archive, &path) else {
            continue;
        };
        let Ok(root) = build_tree(&xml) else {
            continue;
        };
        roots.push(root);
    }
    roots
}

fn part_file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

fn is_header_part(path: &str) -> bool {
    let name = part_file_name(path);
    name.starts_with("header") && name.ends_with(".xml")
}

fn is_footer_part(path: &str) -> bool {
    let name = part_file_name(path);
    name.starts_with("footer") && name.ends_with(".xml")
}

fn is_footnotes_part(path: &str) -> bool {
    part_file_name(path) == "footnotes.xml"
}

fn is_endnotes_part(path: &str) -> bool {
    part_file_name(path) == "endnotes.xml"
}

/// Header and footer paragraph lines, each prefixed with its marker.
fn header_footer_lines(archive: &[u8], relationships: &Relationships) -> Vec<String> {
    let mut out = Vec::new();
    append_part_lines(
        archive,
        relationships,
        "header",
        is_header_part,
        "[header]",
        &mut out,
    );
    append_part_lines(
        archive,
        relationships,
        "footer",
        is_footer_part,
        "[footer]",
        &mut out,
    );
    out
}

fn append_part_lines(
    archive: &[u8],
    relationships: &Relationships,
    kind: &str,
    matches: fn(&str) -> bool,
    marker: &str,
    out: &mut Vec<String>,
) {
    let mut seen: HashSet<String> = HashSet::new();
    for root in part_roots(archive, relationships, kind, matches) {
        let mut paragraphs = Vec::new();
        collect_part_paragraphs(&root, &mut paragraphs);
        let paragraphs: Vec<String> = paragraphs
            .into_iter()
            .filter(|line| !is_page_number(line))
            .collect();
        if paragraphs.is_empty() {
            continue;
        }
        let key = paragraphs.join("\n");
        if !seen.insert(key) {
            continue;
        }
        for line in paragraphs {
            out.push(format!("{marker} {line}"));
        }
    }
}

/// Collect non-empty paragraph texts from an arbitrary part in document order.
fn collect_part_paragraphs(node: &Node, out: &mut Vec<String>) {
    if local_name(&node.name) == "p" {
        let text = plain_paragraph_text(node);
        if !text.is_empty() {
            out.push(text);
        }
        return;
    }
    for child in &node.children {
        collect_part_paragraphs(child, out);
    }
}

fn plain_paragraph_text(paragraph: &Node) -> String {
    let mut text = String::new();
    collect_plain_inline(paragraph, &mut text);
    collapse_spaces(&text.replace(['\n', '\r'], " "))
}

/// Inline text for headers/footers/notes: no images, equations or deleted text.
fn collect_plain_inline(node: &Node, out: &mut String) {
    match local_name(&node.name) {
        "pPr" | "rPr" | "del" | "moveFrom" | "instrText" | "commentReference" | "annotationRef"
        | "delText" | "drawing" | "pict" | "object" | "oMath" | "oMathPara" => return,
        "t" => {
            out.push_str(&node.text);
            return;
        }
        "tab" | "ptab" | "br" | "cr" => {
            out.push(' ');
            return;
        }
        "noBreakHyphen" => {
            out.push('-');
            return;
        }
        "sdt" => {
            if let Some(content) = node.child("w:sdtContent") {
                for child in &content.children {
                    collect_plain_inline(child, out);
                }
            }
            return;
        }
        _ => {}
    }
    for child in &node.children {
        collect_plain_inline(child, out);
    }
}

/// True for text that carries only a page number (`1`, `Страница 1`, `Page 1`,
/// `1 / 3`, `Страница 2 из 5`).
fn is_page_number(text: &str) -> bool {
    let lower = text.trim().to_lowercase();
    if lower.is_empty() {
        return false;
    }
    let mut rest = lower.as_str();
    for prefix in [
        "страница",
        "страницы",
        "страниц",
        "стр.",
        "стр",
        "page",
        "p.",
        "с.",
        "с",
        "из",
        "of",
    ] {
        if let Some(tail) = rest.strip_prefix(prefix) {
            if tail.is_empty() || !tail.chars().next().is_some_and(char::is_alphabetic) {
                rest = tail.trim();
                break;
            }
        }
    }
    if rest.is_empty() {
        return false;
    }
    if let Some((left, _)) = rest.split_once(" из ").or_else(|| rest.split_once(" of ")) {
        rest = left.trim();
    }
    if !rest.chars().any(|character| character.is_ascii_digit()) {
        return false;
    }
    rest.chars()
        .all(|character| character.is_ascii_digit() || "-–—/.:()|[] ".contains(character))
}

/// One footnote or endnote definition.
struct Note {
    kind: &'static str,
    id_label: String,
    numeric_id: Option<i64>,
    text: String,
}

fn note_lines(archive: &[u8], relationships: &Relationships) -> Vec<String> {
    let mut footnotes = collect_notes(
        archive,
        relationships,
        "footnotes",
        "footnote",
        is_footnotes_part,
    );
    let mut endnotes = collect_notes(
        archive,
        relationships,
        "endnotes",
        "endnote",
        is_endnotes_part,
    );
    sort_notes(&mut footnotes);
    sort_notes(&mut endnotes);
    let mut out = Vec::new();
    for note in footnotes.into_iter().chain(endnotes) {
        let opening = if note.id_label.is_empty() {
            format!("[{}]", note.kind)
        } else {
            format!("[{} {}]", note.kind, note.id_label)
        };
        out.push(format!("{opening} {}", note.text));
    }
    out
}

fn collect_notes(
    archive: &[u8],
    relationships: &Relationships,
    relationship_kind: &str,
    element_name: &'static str,
    matches: fn(&str) -> bool,
) -> Vec<Note> {
    let mut notes = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for root in part_roots(archive, relationships, relationship_kind, matches) {
        let Some(container) = find_node(&root, relationship_kind) else {
            continue;
        };
        for child in &container.children {
            if local_name(&child.name) != element_name {
                continue;
            }
            let note_type = child.attr("type").unwrap_or_default().to_ascii_lowercase();
            if note_type.contains("separator") || note_type.contains("continuation") {
                continue;
            }
            let id_label = child.attr("id").unwrap_or_default().trim().to_string();
            let numeric_id = id_label.parse::<i64>().ok();
            // Word uses ids -1 and 0 for the separator/continuation glyphs.
            if numeric_id.is_some_and(|id| id < 1) {
                continue;
            }
            let mut paragraphs = Vec::new();
            collect_part_paragraphs(child, &mut paragraphs);
            let text = collapse_spaces(
                &paragraphs
                    .into_iter()
                    .filter(|line| !is_page_number(line))
                    .collect::<Vec<_>>()
                    .join(" "),
            );
            if text.is_empty() {
                continue;
            }
            let key = if id_label.is_empty() {
                text.clone()
            } else {
                id_label.clone()
            };
            if !seen.insert(key) {
                continue;
            }
            notes.push(Note {
                kind: element_name,
                id_label,
                numeric_id,
                text,
            });
        }
    }
    notes
}

/// Sort by numeric id only when every id in the part is parseable; otherwise
/// keep document order.
fn sort_notes(notes: &mut [Note]) {
    if notes.iter().all(|note| note.numeric_id.is_some()) {
        notes.sort_by_key(|note| note.numeric_id);
    }
}

fn render_body(body: &Node, out: &mut String, blocks: &mut usize, context: &mut RenderContext<'_>) {
    for node in &body.children {
        match local_name(&node.name) {
            "p" => {
                if let Some(block) = render_paragraph(node, context) {
                    out.push_str(&block);
                    out.push_str("\n\n");
                    *blocks += 1;
                }
            }
            "tbl" => {
                if let Some(table) = render_table(node, context) {
                    out.push_str(&table);
                    out.push_str("\n\n");
                    *blocks += 1;
                }
            }
            "sdt" => {
                if let Some(content) = node.child("w:sdtContent") {
                    render_body(content, out, blocks, context);
                }
            }
            _ => {}
        }
    }
}

fn render_paragraph(paragraph: &Node, context: &mut RenderContext<'_>) -> Option<String> {
    let mut text = String::new();
    let mut math_blocks = Vec::new();
    collect_paragraph(paragraph, &mut text, &mut math_blocks, context);
    let text = collapse_spaces(&text);
    if text.is_empty() && math_blocks.is_empty() {
        return None;
    }
    let level = heading_level(paragraph);
    let list = paragraph
        .child("w:pPr")
        .and_then(|properties| properties.child("w:numPr"))
        .is_some();
    let mut block = String::new();
    if let Some(level) = level {
        block.push_str(&"#".repeat(level));
        block.push(' ');
    } else if list {
        block.push_str("- ");
    }
    block.push_str(&text);
    for equation in math_blocks {
        if !block.is_empty() && !block.ends_with('\n') {
            block.push('\n');
        }
        block.push_str(&equation);
    }
    let block = block.trim().to_string();
    if block.is_empty() {
        None
    } else {
        Some(block)
    }
}

fn heading_level(paragraph: &Node) -> Option<usize> {
    let style = paragraph
        .child("w:pPr")
        .and_then(|properties| properties.child("w:pStyle"))
        .and_then(|style| style.attr("w:val").or_else(|| style.attr("val")))?;
    let lower = style.to_ascii_lowercase();
    if lower.contains("title") {
        return Some(1);
    }
    let digits: String = lower.chars().filter(char::is_ascii_digit).collect();
    if lower.starts_with("heading") || lower.starts_with("заголовок") {
        if let Ok(level) = digits.parse::<usize>() {
            return Some(level.clamp(1, 6));
        }
        return Some(1);
    }
    None
}

fn collect_paragraph(
    paragraph: &Node,
    out: &mut String,
    math: &mut Vec<String>,
    context: &mut RenderContext<'_>,
) {
    for child in &paragraph.children {
        collect_inline(child, out, math, context);
    }
}

fn collect_inline(
    node: &Node,
    out: &mut String,
    math: &mut Vec<String>,
    context: &mut RenderContext<'_>,
) {
    match local_name(&node.name) {
        "pPr" | "rPr" | "del" | "moveFrom" | "instrText" | "commentReference" | "annotationRef"
        | "delText" => return,
        "oMath" | "oMathPara" => {
            let mut text = String::new();
            collect_math(node, &mut text);
            if !text.trim().is_empty() {
                math.push(format!("<equation>{}</equation>", escape(&text)));
            }
            return;
        }
        "t" => out.push_str(&node.text),
        "tab" | "ptab" => out.push('\t'),
        "br" | "cr" => out.push('\n'),
        "noBreakHyphen" => out.push('-'),
        "drawing" | "pict" | "object" => {
            match context.image_marker(node) {
                Some(marker) => out.push_str(&marker),
                None => out.push_str("[image]"),
            }
            return;
        }
        "sdt" => {
            if let Some(content) = node.child("w:sdtContent") {
                for child in &content.children {
                    collect_inline(child, out, math, context);
                }
            }
            return;
        }
        _ => {}
    }
    for child in &node.children {
        collect_inline(child, out, math, context);
    }
}

fn collect_math(node: &Node, out: &mut String) {
    if local_name(&node.name) == "t" {
        out.push_str(&node.text);
        return;
    }
    for child in &node.children {
        collect_math(child, out);
    }
}

fn render_table(table: &Node, context: &mut RenderContext<'_>) -> Option<String> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    // Last real value per column, used to repeat vertically merged cells.
    let mut last_row: Vec<String> = Vec::new();
    for row in &table.children {
        if local_name(&row.name) != "tr" {
            continue;
        }
        let mut cells: Vec<String> = Vec::new();
        let mut column = 0usize;
        for cell in &row.children {
            if local_name(&cell.name) != "tc" {
                continue;
            }
            let mut text = String::new();
            collect_cell(cell, &mut text, context);
            let mut value = collapse_spaces(&text).replace('|', "\\|");
            value = value.replace('\n', "<br>").trim().to_string();
            let span = grid_span(cell);
            let merge = vertical_merge(cell);
            for offset in 0..span {
                let target = column + offset;
                let cell_value = match merge {
                    // A continuation repeats the cell above: Markdown cannot
                    // express `rowspan`, and leaving it empty would make the
                    // value disappear from later rows.
                    Merge::Continue => last_row.get(target).cloned().unwrap_or_default(),
                    Merge::None | Merge::Restart => {
                        if offset == 0 {
                            value.clone()
                        } else {
                            String::new()
                        }
                    }
                };
                cells.push(cell_value);
            }
            for offset in 0..span {
                let target = column + offset;
                if last_row.len() <= target {
                    last_row.resize(target + 1, String::new());
                }
                if merge != Merge::Continue {
                    last_row[target] = if offset == 0 {
                        value.clone()
                    } else {
                        String::new()
                    };
                }
            }
            column += span;
        }
        if cells.iter().any(|cell| !cell.is_empty()) {
            rows.push(cells);
        }
    }
    if rows.is_empty() {
        return None;
    }
    let width = rows.iter().map(Vec::len).max().unwrap_or(0);
    if width == 0 {
        return None;
    }
    for row in &mut rows {
        row.resize(width, String::new());
    }
    let mut out = String::new();
    let header = &rows[0];
    out.push('|');
    for cell in header {
        out.push(' ');
        out.push_str(cell);
        out.push_str(" |");
    }
    out.push('\n');
    out.push('|');
    for _ in 0..width {
        out.push_str(" --- |");
    }
    out.push('\n');
    for row in rows.iter().skip(1) {
        out.push('|');
        for cell in row {
            out.push(' ');
            out.push_str(cell);
            out.push_str(" |");
        }
        out.push('\n');
    }
    Some(out.trim_end().to_string())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Merge {
    None,
    Restart,
    Continue,
}

fn grid_span(cell: &Node) -> usize {
    cell.child("w:tcPr")
        .and_then(|properties| properties.child("w:gridSpan"))
        .and_then(|span| span.attr("w:val").or_else(|| span.attr("val")))
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, 32)
}

fn vertical_merge(cell: &Node) -> Merge {
    let Some(properties) = cell.child("w:tcPr") else {
        return Merge::None;
    };
    let Some(merge) = properties.child("w:vMerge") else {
        return Merge::None;
    };
    match merge.attr("w:val").or_else(|| merge.attr("val")) {
        Some("restart") => Merge::Restart,
        // `<w:vMerge/>` without a value is a continuation.
        Some(_) | None => Merge::Continue,
    }
}

fn collect_cell(cell: &Node, out: &mut String, context: &mut RenderContext<'_>) {
    for child in &cell.children {
        match local_name(&child.name) {
            "p" => {
                let mut text = String::new();
                let mut math = Vec::new();
                collect_paragraph(child, &mut text, &mut math, context);
                if !text.trim().is_empty() {
                    if !out.is_empty() && !out.ends_with('\n') {
                        out.push('\n');
                    }
                    out.push_str(&text);
                }
                for equation in math {
                    if !out.ends_with('\n') && !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(&equation);
                }
            }
            "tbl" => {
                if let Some(nested) = render_table(child, context) {
                    if !out.is_empty() && !out.ends_with('\n') {
                        out.push('\n');
                    }
                    out.push_str(&nested);
                }
            }
            "sdt" => {
                if let Some(content) = child.child("w:sdtContent") {
                    collect_cell(content, out, context);
                }
            }
            _ => {}
        }
    }
}

fn collapse_spaces(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut space = false;
    for character in text.chars() {
        if character == ' ' || character == '\t' {
            if !space {
                out.push(' ');
                space = true;
            }
        } else {
            out.push(character);
            space = false;
        }
    }
    out.trim().to_string()
}

fn tidy(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut blank = 0;
    for line in text.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            blank += 1;
            if blank > 1 {
                continue;
            }
        } else {
            blank = 0;
        }
        out.push_str(line);
        out.push('\n');
    }
    out.trim().to_string()
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(body: &str) -> Vec<u8> {
        let xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">
  <w:body>{body}</w:body>
</w:document>"#
        );
        super::super::zip::stored_zip_for_tests("word/document.xml", xml.as_bytes())
    }

    /// Minimal package with an optional relationships part and extra members.
    fn document_package(body: &str, rels: Option<&str>, parts: &[(&str, &str)]) -> Vec<u8> {
        let xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <w:body>{body}</w:body>
</w:document>"#
        );
        let mut entries: Vec<(&str, &[u8])> = vec![("word/document.xml", xml.as_bytes())];
        if let Some(rels) = rels {
            entries.push(("word/_rels/document.xml.rels", rels.as_bytes()));
        }
        for &(name, data) in parts {
            entries.push((name, data.as_bytes()));
        }
        super::super::zip::stored_zip_multi_for_tests(&entries)
    }

    fn relationships(entries: &[(&str, &str, &str)]) -> String {
        let mut out = String::from(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
"#,
        );
        for (id, kind, target) in entries {
            out.push_str(&format!(
                r#"  <Relationship Id="{id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/{kind}" Target="{target}"/>
"#
            ));
        }
        out.push_str("</Relationships>");
        out
    }

    #[test]
    fn headings_lists_tables_and_equations_are_kept() {
        let body = r#"
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Договор</w:t></w:r></w:p>
<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/></w:numPr></w:pPr><w:r><w:t>Первый пункт</w:t></w:r></w:p>
<w:p><w:r><w:t>Цена </w:t></w:r><w:r><w:t>0.95</w:t></w:r></w:p>
<w:tbl>
  <w:tr><w:tc><w:p><w:r><w:t>Товар</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Цена</w:t></w:r></w:p></w:tc></w:tr>
  <w:tr><w:tc><w:p><w:r><w:t>Стол</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>100</w:t></w:r></w:p></w:tc></w:tr>
</w:tbl>
<w:p><w:r><w:t>Формула: </w:t></w:r><m:oMath><m:r><m:t>x=1</m:t></m:r></m:oMath></w:p>
"#;
        let parsed = parse_docx(&document(body)).unwrap();
        assert!(parsed.text.contains("# Договор"));
        assert!(parsed.text.contains("- Первый пункт"));
        assert!(parsed.text.contains("| Товар | Цена |"));
        assert!(parsed.text.contains("| Стол | 100 |"));
        assert!(parsed.text.contains("<equation>x=1</equation>"));
        assert!(parsed.blocks >= 4);
    }

    #[test]
    fn merged_cells_keep_their_values_and_columns() {
        let body = r#"
<w:tbl>
  <w:tr>
    <w:tc><w:tcPr><w:gridSpan w:val="2"/></w:tcPr><w:p><w:r><w:t>Итого</w:t></w:r></w:p></w:tc>
    <w:tc><w:p><w:r><w:t>Сумма</w:t></w:r></w:p></w:tc>
  </w:tr>
  <w:tr>
    <w:tc><w:tcPr><w:vMerge w:val="restart"/></w:tcPr><w:p><w:r><w:t>Товар</w:t></w:r></w:p></w:tc>
    <w:tc><w:p><w:r><w:t>Стол</w:t></w:r></w:p></w:tc>
  </w:tr>
  <w:tr>
    <w:tc><w:tcPr><w:vMerge/></w:tcPr><w:p/></w:tc>
    <w:tc><w:p><w:r><w:t>Стул</w:t></w:r></w:p></w:tc>
  </w:tr>
</w:tbl>
"#;
        let parsed = parse_docx(&document(body)).unwrap();
        // Horizontal merge keeps the first cell and pads the spanned column.
        assert!(
            parsed.text.contains("| Итого |  | Сумма |"),
            "{}",
            parsed.text
        );
        // Vertical continuation repeats the value instead of losing it.
        assert!(parsed.text.contains("| Товар | Стол |"), "{}", parsed.text);
        assert!(parsed.text.contains("| Товар | Стул |"), "{}", parsed.text);
    }

    #[test]
    fn horizontal_and_vertical_merges_combine() {
        let body = r#"
<w:tbl>
  <w:tr>
    <w:tc><w:tcPr><w:gridSpan w:val="2"/><w:vMerge w:val="restart"/></w:tcPr><w:p><w:r><w:t>Блок</w:t></w:r></w:p></w:tc>
    <w:tc><w:p><w:r><w:t>Колонка</w:t></w:r></w:p></w:tc>
  </w:tr>
  <w:tr>
    <w:tc><w:tcPr><w:gridSpan w:val="2"/><w:vMerge/></w:tcPr><w:p/></w:tc>
    <w:tc><w:p><w:r><w:t>Значение</w:t></w:r></w:p></w:tc>
  </w:tr>
</w:tbl>
"#;
        let parsed = parse_docx(&document(body)).unwrap();
        assert!(
            parsed.text.contains("| Блок |  | Колонка |"),
            "{}",
            parsed.text
        );
        assert!(
            parsed.text.contains("| Блок |  | Значение |"),
            "{}",
            parsed.text
        );
    }

    #[test]
    fn tracked_deletions_are_dropped() {
        let body = r#"
<w:p><w:r><w:t>Оставить</w:t></w:r><w:del><w:r><w:delText>удалить</w:delText></w:r></w:del></w:p>
"#;
        let parsed = parse_docx(&document(body)).unwrap();
        assert!(parsed.text.contains("Оставить"));
        assert!(!parsed.text.contains("удалить"));
    }

    fn document_with_image(target: &str, media: &[u8]) -> Vec<u8> {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
            xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
            xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
            xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
  <w:body>
    <w:p><w:r><w:t>Печать:</w:t></w:r>
      <w:r><w:drawing><wp:inline>
        <wp:docPr id="1" name="Picture 1" descr="Печать организации"/>
        <a:graphic><a:graphicData><pic:pic><pic:nvPicPr>
          <pic:cNvPr id="1" name="image1.png"/>
        </pic:nvPicPr><pic:blipFill><a:blip r:embed="rId5"/></pic:blipFill></pic:pic>
        </a:graphicData></a:graphic>
      </wp:inline></w:drawing></w:r>
    </w:p>
  </w:body>
</w:document>"#;
        let rels = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId5" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{target}"/>
</Relationships>"#
        );
        super::super::zip::stored_zip_multi_for_tests(&[
            ("word/document.xml", xml.as_bytes()),
            ("word/_rels/document.xml.rels", rels.as_bytes()),
            ("word/media/image1.png", media),
        ])
    }

    #[test]
    fn embedded_raster_image_becomes_an_asset_marker() {
        let media = b"\x89PNG\r\n\x1a\nfake-image";
        let parsed = parse_docx(&document_with_image("media/image1.png", media)).unwrap();
        assert_eq!(parsed.assets.len(), 1);
        assert_eq!(parsed.assets[0].bytes, media);
        assert_eq!(parsed.assets[0].mime, "image/png");
        assert_eq!(parsed.assets[0].alt, "Печать организации");
        let id = crate::ids::md5_hex(media);
        assert!(
            parsed
                .text
                .contains(&format!("![Печать организации](rustrag-asset:{id})")),
            "{}",
            parsed.text
        );
    }

    #[test]
    fn unsafe_or_unsupported_media_stays_a_placeholder() {
        let media = b"not-an-image";
        let traversal = parse_docx(&document_with_image("../../evil.png", media)).unwrap();
        assert!(traversal.assets.is_empty());
        assert!(traversal.text.contains("[image]"));

        let svg = parse_docx(&document_with_image("media/image1.svg", b"<svg/>")).unwrap();
        assert!(svg.assets.is_empty());
        assert!(svg.text.contains("[image]"));
        assert_eq!(svg.skipped.len(), 1, "{:?}", svg.skipped);
        assert_eq!(svg.skipped[0].mime, "image/svg+xml");
        assert!(svg.skipped[0].reason.contains("SVG"));
    }

    fn document_with_external_image(target: &str) -> Vec<u8> {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
            xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
            xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
            xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
  <w:body>
    <w:p><w:r><w:drawing><wp:inline>
      <wp:docPr id="1" name="Picture 1" descr="Внешняя схема"/>
      <a:graphic><a:graphicData><pic:pic><pic:nvPicPr>
        <pic:cNvPr id="1" name="image1.png"/>
      </pic:nvPicPr><pic:blipFill><a:blip r:embed="rId9"/></pic:blipFill></pic:pic>
      </a:graphicData></a:graphic>
    </wp:inline></w:drawing></w:r></w:p>
  </w:body>
</w:document>"#;
        let rels = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId9" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{target}" TargetMode="External"/>
</Relationships>"#
        );
        super::super::zip::stored_zip_multi_for_tests(&[
            ("word/document.xml", xml.as_bytes()),
            ("word/_rels/document.xml.rels", rels.as_bytes()),
        ])
    }

    #[test]
    fn an_external_image_relationship_becomes_an_unresolved_placeholder() {
        let url = "https://example.com/diagram.png";
        let parsed = parse_docx(&document_with_external_image(url)).unwrap();
        assert!(parsed.assets.is_empty());
        assert_eq!(parsed.external.len(), 1);
        assert_eq!(parsed.external[0].url, url);
        assert_eq!(parsed.external[0].alt, "Внешняя схема");
        let id = external::placeholder_id(url);
        assert!(
            parsed
                .text
                .contains(&format!("![Внешняя схема](rustrag-external:{id})")),
            "{}",
            parsed.text
        );
        assert!(!parsed.text.contains("https://"), "{}", parsed.text);
    }

    #[test]
    fn header_footer_and_note_are_appended_after_the_body() {
        let body = r#"<w:p><w:r><w:t>Основной текст</w:t></w:r></w:p>"#;
        let rels = relationships(&[
            ("rId1", "header", "header2.xml"),
            // A second, identical part must be emitted once.
            ("rId2", "header", "header4.xml"),
            ("rId3", "footer", "footer3.xml"),
            ("rId4", "footnotes", "footnotes.xml"),
        ]);
        let parts = [
            (
                "word/header2.xml",
                r#"<w:hdr><w:p><w:r><w:t>Шапка договора</w:t></w:r></w:p></w:hdr>"#,
            ),
            (
                "word/header4.xml",
                r#"<w:hdr><w:p><w:r><w:t>Шапка договора</w:t></w:r></w:p></w:hdr>"#,
            ),
            (
                "word/footer3.xml",
                r#"<w:ftr><w:p><w:r><w:t>Подвал договора</w:t></w:r></w:p></w:ftr>"#,
            ),
            (
                "word/footnotes.xml",
                r#"<w:footnotes><w:footnote w:id="1"><w:p><w:r><w:t>Сноска первая</w:t></w:r></w:p></w:footnote></w:footnotes>"#,
            ),
        ];
        let parsed = parse_docx(&document_package(body, Some(&rels), &parts)).unwrap();
        let text = &parsed.text;
        assert!(
            text.starts_with("Основной текст\n\n## Колонтитулы\n"),
            "{text}"
        );
        assert_eq!(text.matches("Шапка договора").count(), 1, "{text}");
        assert_eq!(text.matches("Подвал договора").count(), 1, "{text}");
        assert_eq!(text.matches("Сноска первая").count(), 1, "{text}");
        assert!(text.contains("[header] Шапка договора"), "{text}");
        assert!(text.contains("[footer] Подвал договора"), "{text}");
        assert!(
            text.contains("## Сноски\n[footnote 1] Сноска первая"),
            "{text}"
        );
        assert!(text.ends_with('\n'), "{text}");
        let body_at = text.find("Основной текст").unwrap();
        let header_at = text.find("Шапка договора").unwrap();
        let footer_at = text.find("Подвал договора").unwrap();
        let note_at = text.find("Сноска первая").unwrap();
        assert!(body_at < header_at && header_at < footer_at && footer_at < note_at);
    }

    #[test]
    fn page_number_only_and_broken_headers_are_ignored() {
        let body = r#"<w:p><w:r><w:t>Только текст</w:t></w:r></w:p>"#;
        let rels = relationships(&[
            ("rId1", "header", "header_missing.xml"),
            ("rId2", "header", "header1.xml"),
            ("rId3", "header", "header2.xml"),
            ("rId4", "header", "../../escape.xml"),
        ]);
        let parts = [
            (
                "word/header1.xml",
                r#"<w:hdr>
                     <w:p><w:r><w:t>Страница 1</w:t></w:r></w:p>
                     <w:p><w:r><w:t>1</w:t></w:r></w:p>
                     <w:p><w:r><w:t>1 из 3</w:t></w:r></w:p>
                     <w:p><w:r><w:t>[2]</w:t></w:r></w:p>
                   </w:hdr>"#,
            ),
            // Unbalanced XML must not fail the document.
            ("word/header2.xml", "<w:hdr><w:p>"),
            // A drawing-only part must not add noise either.
            (
                "word/header3.xml",
                r#"<w:hdr><w:p><w:r><w:drawing/></w:r></w:p></w:hdr>"#,
            ),
        ];
        let parsed = parse_docx(&document_package(body, Some(&rels), &parts)).unwrap();
        assert_eq!(parsed.text, "Только текст");
    }

    #[test]
    fn notes_are_sorted_by_id_and_references_do_not_duplicate_text() {
        let body = r#"
<w:p><w:r><w:t>Основной</w:t></w:r>
  <w:r><w:footnoteReference w:id="1"/></w:r>
  <w:r><w:footnoteReference w:id="1"/></w:r>
</w:p>"#;
        let rels = relationships(&[("rId1", "footnotes", "footnotes.xml")]);
        let parts = [(
            "word/footnotes.xml",
            r#"<w:footnotes>
                 <w:footnote w:id="0"><w:p><w:r><w:separator/></w:r></w:p></w:footnote>
                 <w:footnote w:id="2"><w:p><w:r><w:t>Вторая сноска</w:t></w:r></w:p></w:footnote>
                 <w:footnote w:id="1"><w:p><w:r><w:t>Первая сноска</w:t></w:r></w:p></w:footnote>
               </w:footnotes>"#,
        )];
        let parsed = parse_docx(&document_package(body, Some(&rels), &parts)).unwrap();
        let text = &parsed.text;
        let first = text.find("[footnote 1] Первая сноска").unwrap();
        let second = text.find("[footnote 2] Вторая сноска").unwrap();
        assert!(first < second, "{text}");
        assert_eq!(text.matches("Первая сноска").count(), 1, "{text}");
        assert_eq!(text.matches("Вторая сноска").count(), 1, "{text}");
        assert!(!text.contains("[footnote 0]"), "{text}");
    }

    #[test]
    fn an_unreferenced_note_is_kept() {
        let body = r#"<w:p><w:r><w:t>Без ссылки в тексте</w:t></w:r></w:p>"#;
        let rels = relationships(&[("rId1", "footnotes", "footnotes.xml")]);
        let parts = [(
            "word/footnotes.xml",
            r#"<w:footnotes><w:footnote w:id="7"><w:p><w:r><w:t>Юридически важная сноска</w:t></w:r></w:p></w:footnote></w:footnotes>"#,
        )];
        let parsed = parse_docx(&document_package(body, Some(&rels), &parts)).unwrap();
        assert!(
            parsed
                .text
                .contains("[footnote 7] Юридически важная сноска"),
            "{}",
            parsed.text
        );
    }

    #[test]
    fn a_docx_without_headers_or_notes_keeps_the_old_body_bytes() {
        let body = r#"
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Договор поставки</w:t></w:r></w:p>
<w:p><w:r><w:t>Поставщик передаёт товар покупателю.</w:t></w:r></w:p>
"#;
        let parsed = parse_docx(&document(body)).unwrap();
        assert_eq!(
            parsed.text,
            "# Договор поставки\n\nПоставщик передаёт товар покупателю."
        );
        assert!(!parsed.text.ends_with('\n'));

        let table = r#"
<w:tbl>
  <w:tr><w:tc><w:p><w:r><w:t>A</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>B</w:t></w:r></w:p></w:tc></w:tr>
  <w:tr><w:tc><w:p><w:r><w:t>1</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>2</w:t></w:r></w:p></w:tc></w:tr>
</w:tbl>
"#;
        let parsed = parse_docx(&document(table)).unwrap();
        assert_eq!(parsed.text, "| A | B |\n| --- | --- |\n| 1 | 2 |");
    }
}
