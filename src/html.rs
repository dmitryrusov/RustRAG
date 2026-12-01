//! HTML character references and the sanitizer that runs before normalization.
//!
//! Port of CPython's `html.unescape` plus `sanitize_text_for_encoding` from
//! the reference utility module. This closes the last gap in the entity-name
//! contract:
//! upstream normalizes `Acme &amp; Co` to `Acme & Co`, and without the decoder a
//! Rust rebuild would keep the entity as `Acme &amp; Co` — a split, which the
//! merge-only rule forbids.
//!
//! # Algorithm
//!
//! `html.unescape` is a regex substitution with three alternatives, tried in
//! order at every `&`:
//!
//! ```text
//! &(#[0-9]+;? | #[xX][0-9a-fA-F]+;? | [^\t\n\f <&#;]{1,32};?)
//! ```
//!
//! A numeric reference is remapped through [`INVALID_CHARREFS`] (CPython's
//! Windows-1252 table: `&#128;` is the euro sign), replaced by U+FFFD when it is
//! a surrogate or out of range, and dropped when it is in
//! [`INVALID_CODEPOINTS`]. A named reference is looked up exactly, then by its
//! longest valid prefix (so `&notit;` becomes `¬it;`), and finally left as `&`
//! plus the captured text.
//!
//! The sanitizer then removes control characters (`U+0000–08`, `U+000B–0C`,
//! `U+000E–1F`, `U+007F`) and the noncharacters `U+FFFE`/`U+FFFF`. Lone
//! surrogates cannot exist in a Rust `String`, so that part of the upstream
//! pattern has no counterpart here.

use crate::html_entities::{HTML5, INVALID_CHARREFS, INVALID_CODEPOINTS};
use crate::text::is_py_space;

/// Decode named and numeric HTML character references (`html.unescape`).
///
/// # Examples
///
/// ```
/// use rustrag::html::unescape;
///
/// assert_eq!(unescape("Acme &amp; Co"), "Acme & Co");
/// assert_eq!(unescape("&#1040;&#x411;"), "АБ");
/// assert_eq!(unescape("&notit;"), "¬it;");
/// assert_eq!(unescape("no references"), "no references");
/// assert_eq!(unescape("&bogus;"), "&bogus;");
/// ```
pub fn unescape(input: &str) -> String {
    if !input.contains('&') {
        return input.to_string();
    }
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] != '&' {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        match match_reference(&chars, i) {
            Some((consumed, decoded)) => {
                out.push_str(&decoded);
                i += consumed;
            }
            None => {
                out.push('&');
                i += 1;
            }
        }
    }
    out
}

/// Remove control characters and noncharacters (`sanitize_text_for_encoding`).
///
/// `strip` trims boundary whitespace both before and after decoding, exactly as
/// the upstream function does; a fragment that will sit inside a larger string
/// passes `false`.
pub fn sanitize_text(text: &str, replacement: &str, strip: bool) -> String {
    if text.is_empty() {
        return String::new();
    }
    let trimmed = if strip {
        text.trim_matches(is_py_space)
    } else {
        text
    };
    if trimmed.is_empty() {
        return String::new();
    }

    let decoded = unescape(trimmed);
    let mut filtered = String::with_capacity(decoded.len());
    for c in decoded.chars() {
        if is_control(c) || matches!(c, '\u{fffe}' | '\u{ffff}') {
            filtered.push_str(replacement);
        } else {
            filtered.push(c);
        }
    }
    if strip {
        filtered.trim_matches(is_py_space).to_string()
    } else {
        filtered
    }
}

/// Control characters removed by the upstream sanitizer.
fn is_control(c: char) -> bool {
    matches!(c, '\u{0000}'..='\u{0008}' | '\u{000b}' | '\u{000c}' | '\u{000e}'..='\u{001f}' | '\u{007f}')
}

/// Match one reference starting at `amp`; returns `(chars consumed, decoded)`.
fn match_reference(chars: &[char], amp: usize) -> Option<(usize, String)> {
    let next = chars.get(amp + 1).copied()?;
    if next == '#' {
        return match_numeric(chars, amp);
    }
    match_named(chars, amp)
}

fn match_numeric(chars: &[char], amp: usize) -> Option<(usize, String)> {
    let mut p = amp + 2; // past `&#`
    let hex = matches!(chars.get(p), Some('x') | Some('X'));
    if hex {
        p += 1;
        let start = p;
        while p < chars.len() && chars[p].is_ascii_hexdigit() {
            p += 1;
        }
        if p == start {
            return None;
        }
        let has_semicolon = chars.get(p) == Some(&';');
        if has_semicolon {
            p += 1;
        }
        let end = if has_semicolon { p - 1 } else { p };
        let digits: String = chars[start..end].iter().collect();
        let value = u64::from_str_radix(&digits, 16).ok()?;
        return Some((p - amp, decode_numeric(value)));
    }

    let start = p;
    while p < chars.len() && chars[p].is_ascii_digit() {
        p += 1;
    }
    if p == start {
        return None;
    }
    let has_semicolon = chars.get(p) == Some(&';');
    if has_semicolon {
        p += 1;
    }
    let end = if has_semicolon { p - 1 } else { p };
    let digits: String = chars[start..end].iter().collect();
    let value: u64 = digits.parse().ok()?;
    Some((p - amp, decode_numeric(value)))
}

fn decode_numeric(value: u64) -> String {
    let value = u32::try_from(value).unwrap_or(u32::MAX);
    if let Some((_, replacement)) = INVALID_CHARREFS.iter().find(|(k, _)| *k == value) {
        return (*replacement).to_string();
    }
    if (0xd800..=0xdfff).contains(&value) || value > 0x10ffff {
        return "\u{fffd}".to_string();
    }
    if INVALID_CODEPOINTS.binary_search(&value).is_ok() {
        return String::new();
    }
    match char::from_u32(value) {
        Some(c) => c.to_string(),
        None => "\u{fffd}".to_string(),
    }
}

fn match_named(chars: &[char], amp: usize) -> Option<(usize, String)> {
    let mut p = amp + 1;
    let limit = (amp + 33).min(chars.len());
    while p < limit && is_name_char(chars[p]) {
        p += 1;
    }
    if p == amp + 1 {
        return None;
    }
    let had_semicolon = chars.get(p) == Some(&';');
    if had_semicolon {
        p += 1;
    }
    let name: String = chars[amp + 1..p].iter().collect();
    let decoded = decode_named(&name);
    Some((p - amp, decoded))
}

/// `[^\t\n\f <&#;]`
fn is_name_char(c: char) -> bool {
    !matches!(c, '\t' | '\n' | '\u{0c}' | ' ' | '<' | '&' | '#' | ';')
}

fn decode_named(name: &str) -> String {
    if let Some(value) = lookup(name) {
        return value.to_string();
    }
    // Longest valid prefix, as the standard requires: `&notit;` -> `¬it;`.
    let chars: Vec<char> = name.chars().collect();
    for len in (2..chars.len()).rev() {
        let prefix: String = chars[..len].iter().collect();
        if let Some(value) = lookup(&prefix) {
            let rest: String = chars[len..].iter().collect();
            return format!("{value}{rest}");
        }
    }
    format!("&{name}")
}

fn lookup(name: &str) -> Option<&'static str> {
    HTML5
        .binary_search_by(|(key, _)| (*key).cmp(name))
        .ok()
        .map(|index| HTML5[index].1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_references_decode() {
        assert_eq!(unescape("&amp; &lt; &gt; &quot; &apos;"), "& < > \" '");
        assert_eq!(unescape("&laquo;Москва&raquo;"), "«Москва»");
        assert_eq!(unescape("&nbsp;"), "\u{a0}");
    }

    #[test]
    fn numeric_references_decode_and_remap() {
        assert_eq!(unescape("&#65;&#x42;"), "AB");
        assert_eq!(unescape("&#1040;"), "А");
        // CPython remaps the 0x80-0x9F range through Windows-1252.
        assert_eq!(unescape("&#128;"), "\u{20ac}");
        // Surrogates and out-of-range values become U+FFFD.
        assert_eq!(unescape("&#xD800;"), "\u{fffd}");
        assert_eq!(unescape("&#1114112;"), "\u{fffd}");
        // Dropped codepoints disappear.
        assert_eq!(unescape("a&#1;b"), "ab");
    }

    #[test]
    fn longest_prefix_rule() {
        assert_eq!(unescape("&notit;"), "\u{ac}it;");
        assert_eq!(unescape("&not"), "\u{ac}");
        assert_eq!(unescape("&bogus;"), "&bogus;");
    }

    #[test]
    fn malformed_references_are_left_alone() {
        assert_eq!(unescape("&"), "&");
        assert_eq!(unescape("&#;"), "&#;");
        assert_eq!(unescape("&#x;"), "&#x;");
        assert_eq!(unescape("a & b"), "a & b");
        assert_eq!(unescape("&;"), "&;");
    }

    #[test]
    fn sanitizer_removes_controls_and_trims() {
        assert_eq!(sanitize_text("  a\u{0}b\u{7f}c  ", "", true), "abc");
        assert_eq!(sanitize_text("a\u{fffe}b", "", true), "ab");
        assert_eq!(sanitize_text("a\u{1c}b", "", true), "ab");
        assert_eq!(sanitize_text("&amp;", "", true), "&");
        // A fragment keeps its boundary whitespace.
        assert_eq!(sanitize_text("  a  ", "", false), "  a  ");
    }
}
