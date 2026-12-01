//! Section breadcrumbs for chunks.
//!
//! A chunk carries the chain of Markdown headings that precede it, joined as
//! `h1 → h2` (the format the reference implementation places in `content_headings`). DOCX parsing
//! already turns Word heading styles into `#` lines and Markdown keeps its own,
//! so one scanner covers both. Each level is capped at 80 characters and the
//! joined breadcrumb at 400, matching the upstream per-level cap while keeping
//! one runaway title from bloating the query context.
//!
//! Only **parent** headings are returned: a heading line that begins at the
//! chunk's own start offset belongs to the chunk text, not to its ancestors.

/// Maximum characters kept from one heading level.
pub const MAX_HEADING_CHARS: usize = 80;
/// Maximum characters kept from the joined breadcrumb.
pub const MAX_BREADCRUMB_CHARS: usize = 400;

/// Heading chain that precedes `offset` (a character offset).
///
/// Returns `None` when no Markdown heading was seen before the offset.
pub fn heading_path(text: &str, offset: usize) -> Option<String> {
    let mut stack: Vec<(usize, String)> = Vec::new();
    let mut line = String::new();
    for (index, character) in text.chars().enumerate() {
        if index >= offset {
            break;
        }
        if character == '\n' {
            if let Some((level, heading)) = parse_heading(&line) {
                while stack.last().is_some_and(|(open, _)| *open >= level) {
                    stack.pop();
                }
                stack.push((level, heading));
            }
            line.clear();
        } else {
            line.push(character);
        }
    }
    if stack.is_empty() {
        return None;
    }
    let joined = stack
        .iter()
        .map(|(_, heading)| heading.as_str())
        .collect::<Vec<_>>()
        .join(" → ");
    Some(truncate_chars(&joined, MAX_BREADCRUMB_CHARS))
}

fn parse_heading(line: &str) -> Option<(usize, String)> {
    let trimmed = line.trim();
    let hashes = trimmed
        .chars()
        .take_while(|character| *character == '#')
        .count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = trimmed[hashes..].trim_start();
    if rest.is_empty() {
        return None;
    }
    let text = rest.split_whitespace().collect::<Vec<_>>().join(" ");
    Some((hashes, truncate_chars(&text, MAX_HEADING_CHARS)))
}

fn truncate_chars(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_string();
    }
    let keep = limit.saturating_sub(1);
    let mut out: String = text.chars().take(keep).collect();
    while out.ends_with(' ') {
        out.pop();
    }
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_headings_become_a_breadcrumb() {
        let text = "# Договор\n\n## Раздел 1\n\nТекст.\n\n## Раздел 2\n\nЕщё текст.";
        let divider = text.find("Текст.").unwrap();
        let offset = text[..divider].chars().count();
        assert_eq!(
            heading_path(text, offset).as_deref(),
            Some("Договор → Раздел 1")
        );
        let second = text.find("Ещё текст.").unwrap();
        let offset = text[..second].chars().count();
        assert_eq!(
            heading_path(text, offset).as_deref(),
            Some("Договор → Раздел 2")
        );
    }

    #[test]
    fn a_heading_at_the_chunk_start_is_not_a_parent() {
        let text = "# Договор\n\nТекст.";
        assert_eq!(heading_path(text, 0), None);
        let offset = text.find("Текст.").unwrap();
        let offset = text[..offset].chars().count();
        assert_eq!(heading_path(text, offset).as_deref(), Some("Договор"));
    }

    #[test]
    fn levels_are_capped() {
        let long = "я".repeat(200);
        let text = format!("# {long}\n\nТекст.");
        let offset = text.find("Текст.").unwrap();
        let offset = text[..offset].chars().count();
        let path = heading_path(&text, offset).unwrap();
        assert_eq!(path.chars().count(), MAX_HEADING_CHARS);
        assert!(path.ends_with('…'));
    }
}
