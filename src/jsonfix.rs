//! Recovering a single JSON object from noisy model output.
//!
//! Port of `tolerant_load_json_dict`, `strip_markdown_code_fence`,
//! `_first_structural_opener`, `_first_balanced_object_slice` and the two
//! zero-risk LaTeX repairs from the reference utility module.
//!
//! # Contract
//!
//! Returns the first genuine JSON **object** or an empty map. An empty map is
//! the signal callers act on: the multimodal path retries once, the extraction
//! path falls back to delimiter parsing. A top-level array is never scavenged
//! for an element, because one element mistaken for the whole answer is worse
//! than no answer at all.
//!
//! # Recovered
//!
//! * a clean object, optionally inside a markdown fence;
//! * leading prose before the object (`Here is the result: {...}`), including
//!   labels, comments, URLs and apostrophes;
//! * trailing prose after the object, even when it contains braces;
//! * object-level slips: trailing commas, single quotes, unquoted keys, a
//!   truncated tail;
//! * a citation after a malformed object (`{"a":1,} [1]`).
//!
//! # Rejected
//!
//! * any top-level array, prose-prefixed or not;
//! * an object behind a broken array shell (`[}{"a":1}]`) or an unclosed quote;
//! * pseudo-object prose (`{note} [{"a":1}]`) — the brace pair is not a
//!   key/value object, and the array behind it must not be reached.
//!
//! # Difference from upstream
//!
//! Upstream repairs the balanced slice with `json_repair`, a large Python
//! library. This port implements the subset its docstring promises (the slips
//! listed above) with a small recursive-descent parser. Shapes outside that
//! subset — an object with no `:` in an entry, for instance — are rejected
//! rather than guessed at, which keeps the rejection contract intact.
//!
//! The whitespace-class LaTeX repair upstream performs inside `$…$` math spans
//! is **not** ported; only the two unambiguous repairs (`\f`/`\b` followed by a
//! letter) are.

use serde_json::{Map, Value};

use crate::text::is_py_space;

/// Recover one JSON object from model text (`tolerant_load_json_dict`).
///
/// ```
/// use rustrag::jsonfix::tolerant_load_json_dict;
///
/// let obj = tolerant_load_json_dict("Here is the result: {\"a\": 1, \"b\": [2]} trailing");
/// assert_eq!(obj["a"], 1);
/// assert_eq!(obj["b"][0], 2);
///
/// // A top-level array is rejected, never scavenged.
/// assert!(tolerant_load_json_dict("[{\"a\": 1}]").is_empty());
/// ```
pub fn tolerant_load_json_dict(text: &str) -> Map<String, Value> {
    if text.is_empty() {
        return Map::new();
    }
    let candidate = strip_markdown_code_fence(text);
    let candidate = candidate.trim_matches(is_py_space).to_string();

    let (opener, index) = first_structural_opener(&candidate);
    if opener != Some('{') || index < 0 {
        return Map::new();
    }
    let suffix: String = candidate.chars().skip(index as usize).collect();

    if let Some(Value::Object(map)) = strict_first_value(&suffix) {
        return map;
    }

    let slice = first_balanced_object_slice(&suffix);
    let balanced = slice.len() < suffix.len() || ends_with_close(&slice);
    match repair_parse(&slice, balanced) {
        Some(Value::Object(map)) => map,
        _ => Map::new(),
    }
}

/// True when `slice` ends with its own matching `}`.
fn ends_with_close(slice: &str) -> bool {
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for ch in slice.chars() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        if ch == '"' || ch == '\'' {
            quote = Some(ch);
        } else if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
        }
    }
    depth == 0 && slice.ends_with('}')
}

/// Strip a surrounding markdown code fence (`strip_markdown_code_fence`).
///
/// The closing fence must use the opening character and be at least as long;
/// anything else returns the input unchanged.
pub fn strip_markdown_code_fence(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() && is_py_space(chars[i]) {
        i += 1;
    }
    let fence_char = match chars.get(i) {
        Some(&c) if c == '`' || c == '~' => c,
        _ => return text.to_string(),
    };
    let mut fence_len = 0usize;
    while chars.get(i + fence_len) == Some(&fence_char) {
        fence_len += 1;
    }
    if fence_len < 3 {
        return text.to_string();
    }
    i += fence_len;

    // Optional `json` tag, case-insensitive and not followed by a name char.
    let rest_lower: String = chars[i..].iter().collect::<String>().to_lowercase();
    if rest_lower.starts_with("json") {
        let after = i + 4;
        let blocked = chars
            .get(after)
            .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_');
        if !blocked {
            i = after;
        }
    }
    while chars.get(i) == Some(&' ') || chars.get(i) == Some(&'\t') {
        i += 1;
    }
    if chars.get(i) == Some(&'\r') {
        i += 1;
    }
    if chars.get(i) == Some(&'\n') {
        i += 1;
    }

    let rest: String = chars[i..].iter().collect();
    let rest = rest.trim_end_matches(is_py_space).to_string();
    let closer_len = rest.chars().rev().take_while(|&c| c == fence_char).count();
    if closer_len < fence_len {
        return text.to_string();
    }
    let body: String = rest
        .chars()
        .take(rest.chars().count() - closer_len)
        .collect();
    let body = body.trim_end_matches([' ', '\t']).to_string();
    let body = body.strip_suffix('\n').unwrap_or(&body).to_string();
    let body = body.strip_suffix('\r').unwrap_or(&body).to_string();
    body
}

/// First `[` or `{` outside a double-quoted string (`_first_structural_opener`).
pub fn first_structural_opener(text: &str) -> (Option<char>, i32) {
    let mut quote_open = false;
    let mut escaped = false;
    for (index, ch) in text.chars().enumerate() {
        if quote_open {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                quote_open = false;
            }
            continue;
        }
        if ch == '"' {
            quote_open = true;
        } else if ch == '[' || ch == '{' {
            return (Some(ch), index as i32);
        }
    }
    (None, -1)
}

/// First brace-balanced slice (`_first_balanced_object_slice`).
///
/// `text` starts at `{`. A single quote opens a string only in a value/key
/// position, so `O'Reilly` inside a bare token does not swallow the closing
/// brace. Falls back to the whole string when no matching brace exists, so an
/// incomplete object stays repairable.
pub fn first_balanced_object_slice(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut previous_non_space = '\0';
    for (index, &ch) in chars.iter().enumerate() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        if ch == '"' || (ch == '\'' && matches!(previous_non_space, '{' | '[' | ',' | ':')) {
            quote = Some(ch);
        } else if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
            if depth == 0 {
                return chars[..=index].iter().collect();
            }
        }
        if !is_py_space(ch) {
            previous_non_space = ch;
        }
    }
    text.to_string()
}

/// Strict decode of the first JSON value, ignoring trailing text.
fn strict_first_value(text: &str) -> Option<Value> {
    let mut iter = serde_json::Deserializer::from_str(text).into_iter::<Value>();
    match iter.next() {
        Some(Ok(value)) => Some(value),
        _ => None,
    }
}

/// Repair-parse a slice, returning `None` when it is not an object.
fn repair_parse(text: &str, balanced: bool) -> Option<Value> {
    let mut parser = Parser {
        chars: text.chars().collect(),
        pos: 0,
        balanced,
    };
    parser.parse_value()
}

/// Recursive-descent parser for the documented slips.
struct Parser {
    chars: Vec<char>,
    pos: usize,
    /// True when the slice ends at its matching `}`. A stray grouping brace is
    /// only skipped for a balanced slice or after a key was already read, so a
    /// broken shell followed by a top-level array (`{{"a":1,}[1]`) is still
    /// rejected instead of being scavenged.
    balanced: bool,
}

impl Parser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek();
        if ch.is_some() {
            self.pos += 1;
        }
        ch
    }

    fn skip_ws(&mut self) {
        while self.peek().is_some_and(is_py_space) {
            self.pos += 1;
        }
    }

    fn parse_value(&mut self) -> Option<Value> {
        self.skip_ws();
        match self.peek()? {
            '{' => self.parse_object(),
            '[' => self.parse_array(),
            q @ ('"' | '\'') => self.parse_string(q).map(Value::String),
            _ => self.parse_bare(),
        }
    }

    fn parse_object(&mut self) -> Option<Value> {
        self.bump(); // '{'
        let mut map = Map::new();
        loop {
            self.skip_ws();
            // Tolerate stray commas and grouping braces where a key is due:
            // `{"a":1,{"b":2}`, `{{"a":1}}`, `{,a:1}`. json_repair flattens
            // these instead of rejecting the object, and a model that emitted
            // them still had the right keys. A `{` is only skipped for a
            // balanced slice or after a key was read, so `{{"a":1,}[1]` stays
            // rejected rather than being scavenged.
            while matches!(self.peek(), Some(',') | Some('{')) {
                let brace_ok = self.peek() == Some(',') || !map.is_empty() || self.balanced;
                if !brace_ok {
                    break;
                }
                self.bump();
                self.skip_ws();
            }
            match self.peek() {
                None => return Some(Value::Object(map)),
                Some('}') => {
                    self.bump();
                    return Some(Value::Object(map));
                }
                _ => {}
            }

            let key = match self.peek() {
                Some(q @ ('"' | '\'')) => match self.parse_string(q) {
                    Some(key) => key,
                    None if map.is_empty() => return None,
                    None => return Some(Value::Object(map)),
                },
                _ => match self.parse_bare_text() {
                    Some(key) => key,
                    None if map.is_empty() => return None,
                    None => return Some(Value::Object(map)),
                },
            };
            self.skip_ws();
            if self.peek() != Some(':') {
                // `{note}` and similar pseudo-object prose: not a key/value
                // object, so the caller must reject rather than invent one.
                // Once a key was read, the tail is truncation noise and the
                // pairs collected so far are kept.
                if map.is_empty() {
                    return None;
                }
                return Some(Value::Object(map));
            }
            self.bump();
            let value = self.parse_value().unwrap_or(Value::Null);
            map.insert(key, value);

            self.skip_ws();
            if self.peek() == Some(',') || self.peek() == Some(':') {
                // A stray colon after a value is the same kind of noise as a
                // missing comma: `{Value:1:json...}`.
                self.bump();
            }
        }
    }

    fn parse_array(&mut self) -> Option<Value> {
        self.bump(); // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            while matches!(self.peek(), Some(':') | Some(',')) {
                self.bump();
                self.skip_ws();
            }
            match self.peek() {
                None => return Some(Value::Array(items)),
                Some(']') => {
                    self.bump();
                    return Some(Value::Array(items));
                }
                _ => {}
            }
            match self.parse_value() {
                Some(value) => items.push(value),
                None => return Some(Value::Array(items)),
            }
            self.skip_ws();
            if self.peek() == Some(',') {
                self.bump();
            }
        }
    }

    fn parse_string(&mut self, quote: char) -> Option<String> {
        self.bump(); // opening quote
        let mut out = String::new();
        while let Some(ch) = self.bump() {
            if ch == quote {
                return Some(out);
            }
            if ch != '\\' {
                out.push(ch);
                continue;
            }
            match self.bump() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('b') => out.push('\u{08}'),
                Some('f') => out.push('\u{0c}'),
                Some('/') => out.push('/'),
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some('\'') => out.push('\''),
                Some('u') => out.push(self.parse_unicode_escape()),
                Some(other) => out.push(other),
                None => return self.unterminated(out),
            }
        }
        self.unterminated(out)
    }

    /// A string cut off by the end of input.
    ///
    /// Empty content is treated as "no value": json_repair drops a dangling
    /// quote (`{"a":["`) instead of inventing an empty element.
    fn unterminated(&self, out: String) -> Option<String> {
        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }

    fn parse_unicode_escape(&mut self) -> char {
        let mut code = 0u32;
        for _ in 0..4 {
            match self.peek() {
                Some(c) if c.is_ascii_hexdigit() => {
                    self.pos += 1;
                    code = code * 16 + c.to_digit(16).unwrap_or(0);
                }
                _ => return '\u{fffd}',
            }
        }
        char::from_u32(code).unwrap_or('\u{fffd}')
    }

    fn parse_bare_text(&mut self) -> Option<String> {
        self.skip_ws();
        let start = self.pos;
        while let Some(ch) = self.peek() {
            if matches!(ch, ':' | ',' | '}' | ']' | '{' | '[') || is_py_space(ch) {
                break;
            }
            self.pos += 1;
        }
        if self.pos == start {
            return None;
        }
        Some(self.chars[start..self.pos].iter().collect())
    }

    fn parse_bare(&mut self) -> Option<Value> {
        let token = self.parse_bare_text()?;
        match token.as_str() {
            "true" | "True" => return Some(Value::Bool(true)),
            "false" | "False" => return Some(Value::Bool(false)),
            "null" | "None" => return Some(Value::Null),
            _ => {}
        }
        match serde_json::from_str::<Value>(&token) {
            Ok(Value::Number(number)) => Some(Value::Number(number)),
            _ => Some(Value::String(token)),
        }
    }
}

/// Repair LaTeX escape damage inside every string of a parsed value.
///
/// Only the two unambiguous repairs are applied: a form feed or backspace
/// followed by an ASCII letter becomes `\f` / `\b`. Isolated control characters
/// are left for the sanitizer. Whitespace-class damage inside `$…$` spans is not
/// ported.
pub fn repair_latex_escapes_nested(value: &mut Value) {
    match value {
        Value::String(text) => *text = repair_latex_escapes(text),
        Value::Array(items) => items.iter_mut().for_each(repair_latex_escapes_nested),
        Value::Object(map) => map.values_mut().for_each(repair_latex_escapes_nested),
        _ => {}
    }
}

fn repair_latex_escapes(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        let next_is_letter = chars.get(i + 1).is_some_and(|c| c.is_ascii_alphabetic());
        if next_is_letter && (ch == '\u{0c}' || ch == '\u{08}') {
            out.push('\\');
            out.push(if ch == '\u{0c}' { 'f' } else { 'b' });
            i += 1;
            continue;
        }
        out.push(ch);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_and_fenced_objects() {
        assert_eq!(tolerant_load_json_dict("{\"a\": 1}")["a"], 1);
        let fenced = "```json\n{\"a\": 1}\n```";
        assert_eq!(tolerant_load_json_dict(fenced)["a"], 1);
        let tildes = "~~~json {\"a\": 2} ~~~";
        assert_eq!(tolerant_load_json_dict(tildes)["a"], 2);
    }

    #[test]
    fn prose_around_the_object() {
        assert_eq!(
            tolerant_load_json_dict("Here is the result: {\"a\": 1}")["a"],
            1
        );
        assert_eq!(
            tolerant_load_json_dict("Here's the note: {\"a\": 1}")["a"],
            1
        );
        let trailing = "{\"a\": 1} trailing {brace}";
        assert_eq!(tolerant_load_json_dict(trailing)["a"], 1);
        assert_eq!(
            tolerant_load_json_dict("Source: http://x//y#z {\"a\": 1}")["a"],
            1
        );
    }

    #[test]
    fn object_slips_are_repaired() {
        assert_eq!(tolerant_load_json_dict("{\"a\":1,}")["a"], 1);
        assert_eq!(tolerant_load_json_dict("{'a':1}")["a"], 1);
        assert_eq!(tolerant_load_json_dict("{a:1}")["a"], 1);
        assert_eq!(tolerant_load_json_dict("{\"a\":1")["a"], 1);
        assert_eq!(tolerant_load_json_dict("{\"a\":1,} [1]")["a"], 1);
        assert_eq!(tolerant_load_json_dict("{'a':'b',}")["a"], "b");
    }

    #[test]
    fn arrays_are_rejected() {
        assert!(tolerant_load_json_dict("[{\"a\": 1},{\"b\": 2}]").is_empty());
        assert!(tolerant_load_json_dict("Here is the result: [{\"a\":1}]").is_empty());
        assert!(tolerant_load_json_dict("['note', {\"a\":1}]").is_empty());
        assert!(tolerant_load_json_dict("[}{'a':1}]").is_empty());
        assert!(tolerant_load_json_dict("\"oops [}{\"a\":1}]").is_empty());
        assert!(tolerant_load_json_dict("{note} [{\"a\":1}]").is_empty());
        assert!(tolerant_load_json_dict("analysis: [draft] {\"a\":1}").is_empty());
    }

    #[test]
    fn empty_input_is_an_empty_map() {
        assert!(tolerant_load_json_dict("").is_empty());
        assert!(tolerant_load_json_dict("   ").is_empty());
        assert!(tolerant_load_json_dict("no json here").is_empty());
    }

    #[test]
    fn latex_escape_damage_is_repaired() {
        let damaged = "\u{0c}rac{1}{2} and \u{08}eta";
        assert_eq!(repair_latex_escapes(damaged), "\\frac{1}{2} and \\beta");
        // An isolated control character is left alone.
        assert_eq!(repair_latex_escapes("a\u{0c}1"), "a\u{0c}1");
    }
}
