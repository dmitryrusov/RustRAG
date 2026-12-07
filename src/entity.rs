//! Entity-name normalization, ported from `normalize_extracted_info`.
//!
//! This is the naming contract of the entity graph: whatever the extraction
//! model emits, a stored name is the output of these rules. Reproducing it
//! exactly matters more than tidying it, because a name that changes shape
//! between two runs becomes two entities with half the facts each.
//!
//! # Merge-only rule
//!
//! A change to what a single-line value normalizes to may only **merge** names
//! that used to differ, never split names that used to be equal. Rebuilding an
//! entity after a document deletion re-parses cached LLM output and matches it
//! by the stored name; a split drops the facts of the records that no longer
//! match. The upstream contract is `docs/design/PurgeRecoveryContract.md`.
//!
//! # Not ported
//!
//! Lone surrogates cannot exist in a Rust `String`, so that branch of the
//! upstream sanitizer has no counterpart. Everything else — HTML unescaping and
//! control-character removal — is in [`crate::html`] and runs first, exactly as
//! upstream does.
//!
//! # Rules, in order
//!
//! 1. `<p>`, `<br>` and their variants become a line break in free text and are
//!    deleted in a single-line value.
//! 2. Full-width (CJK) letters and digits become ASCII; the handful of
//!    full-width symbols the upstream code maps explicitly are mapped too.
//! 3. Free text: every line-break spelling becomes `\n`, spaces around a break
//!    go, at most one blank line remains, then trim.
//! 4. Spaces between CJK characters, and between CJK and Latin, are removed.
//! 5. A matching outer quote pair (ASCII, CJK or book-title) is removed when the
//!    inner text contains no such quote.
//! 6. Optional inner-quote removal: CJK quotes, ASCII quotes adjacent to CJK,
//!    non-breaking spaces.
//! 7. Single-line: collapse remaining whitespace runs into one space, trim.
//! 8. Numeric-only values are rejected (`< 3` digits, or `< 6` digits and dots
//!    with at least one dot).
//! 9. If inner quotes were removed, the CJK space rules run once more.

use crate::text::{is_py_space, Doc};

/// Options for [`normalize_extracted_info`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NormalizeOptions {
    /// Apply the optional quote and non-breaking-space rules.
    pub remove_inner_quotes: bool,
    /// Free text (keep line breaks) instead of a single-line value.
    pub multiline: bool,
    /// Run the final CJK space pass. Callers that cut a value to a length limit
    /// pass `false` and run [`remove_spaces_next_to_chinese`] afterwards.
    pub final_space_pass: bool,
}

impl NormalizeOptions {
    /// The entity-identifier preset: inner quotes removed, single line, final
    /// pass enabled.
    pub fn entity_name() -> Self {
        Self {
            remove_inner_quotes: true,
            multiline: false,
            final_space_pass: true,
        }
    }
}

impl Default for NormalizeOptions {
    fn default() -> Self {
        Self {
            remove_inner_quotes: false,
            multiline: false,
            final_space_pass: true,
        }
    }
}

/// Entity type of a phantom: an endpoint of a relation that has no entity of its
/// own. The extraction never creates this type (see `extract`), and a phantom
/// takes no part in the ranking of the retrieval.
pub const PHANTOM_ENTITY_TYPE: &str = "unknown";

/// True for the type of a phantom entity.
pub fn is_phantom_type(entity_type: &str) -> bool {
    entity_type == PHANTOM_ENTITY_TYPE
}

/// `normalize_entity_name`: the single-line entity identifier form.
///
/// Includes the upstream sanitizer: HTML references are decoded and control
/// characters removed before the naming rules run.
pub fn normalize_entity_name(input: &str, final_space_pass: bool) -> String {
    sanitize_and_normalize_extracted_text(
        input,
        &NormalizeOptions {
            final_space_pass,
            ..NormalizeOptions::entity_name()
        },
    )
}

/// `sanitize_and_normalize_extracted_text`: sanitize, then normalize.
///
/// The two upstream steps in one call. Vertical tab and form feed become line
/// breaks in free text before the sanitizer would delete them.
pub fn sanitize_and_normalize_extracted_text(input: &str, opts: &NormalizeOptions) -> String {
    let mut text = input.to_string();
    if opts.multiline && !text.is_empty() {
        text = text.replace(['\u{0b}', '\u{0c}'], "\n");
    }
    let safe = crate::html::sanitize_text(&text, "", true);
    if safe.is_empty() {
        return String::new();
    }
    normalize_extracted_info(&safe, opts)
}

/// `normalize_extracted_info`: names, types, keywords and descriptions.
pub fn normalize_extracted_info(name: &str, opts: &NormalizeOptions) -> String {
    // 1. Paragraph and line-break tags.
    let tag_replacement = if opts.multiline { "\n" } else { "" };
    let mut name = remove_tags(name, tag_replacement);

    // 2. Full-width characters. Only the classes upstream maps are mapped;
    //    a blanket FF01..FF5E shift would also convert `！` and `：`, which
    //    Python leaves alone.
    name = map_width(&name);

    // 3. Free text line breaks.
    if opts.multiline {
        name = normalize_multiline(&name);
    }

    // 4. CJK spacing.
    name = remove_spaces_next_to_chinese(&name, opts.multiline);

    // 5. Outer quote pairs.
    name = remove_outer_quotes(&name);

    // 6. Optional inner quotes and non-breaking spaces.
    let mut removed_inner_quotes = false;
    if opts.remove_inner_quotes {
        let before = name.clone();
        name = remove_cjk_quotes(&name);
        name = remove_quotes_next_to_cjk(&name);
        removed_inner_quotes = name != before;
        name = name.replace('\u{00a0}', " ");
        name = narrow_nbsp_after_non_digit(&name);
    }

    // 7. Single-line whitespace collapse.
    if !opts.multiline {
        name = collapse_single_line_space(&name);
    }

    name = name.trim_matches(is_py_space).to_string();

    // 8. Numeric-only filters.
    let chars = Doc::new(&name);
    if chars.len() < 3 && chars.all().iter().all(|c| c.is_ascii_digit()) && !name.is_empty() {
        return String::new();
    }
    if chars.len() < 6 && looks_like_version(chars.all()) {
        return String::new();
    }

    // 9. Final CJK space pass, only when inner quotes exposed a space.
    if opts.final_space_pass && removed_inner_quotes && !opts.multiline {
        name = remove_spaces_next_to_chinese(&name, false);
    }

    name
}

/// Remove spaces between CJK characters and between CJK and Latin text.
///
/// `multiline` narrows "space" to horizontal whitespace, so a line break between
/// two CJK characters is preserved.
pub fn remove_spaces_next_to_chinese(text: &str, multiline: bool) -> String {
    let mut current = text.to_string();
    for rule in 0..3 {
        current = remove_runs(&current, multiline, |prev, next| match rule {
            0 => is_cjk(prev) && is_cjk(next),
            1 => is_cjk(prev) && is_latin_symbol(next),
            _ => is_latin_symbol(prev) && is_cjk(next),
        });
    }
    current
}

/// One pass over whitespace runs, dropping the runs the predicate accepts.
fn remove_runs(text: &str, multiline: bool, drop: impl Fn(char, char) -> bool) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if is_space_for(c, multiline) {
            let start = i;
            while i < chars.len() && is_space_for(chars[i], multiline) {
                i += 1;
            }
            let prev = if start > 0 {
                Some(chars[start - 1])
            } else {
                None
            };
            let next = chars.get(i).copied();
            match (prev, next) {
                (Some(p), Some(n)) if drop(p, n) => {}
                _ => out.extend(&chars[start..i]),
            }
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Python `\s` for the single-line form, and `[^\S\n]` for the multiline form.
fn is_space_for(c: char, multiline: bool) -> bool {
    if multiline {
        is_py_space(c) && c != '\n'
    } else {
        is_py_space(c)
    }
}

/// CJK range used by the upstream regexes: `[\u4e00-\u9fa5]`.
fn is_cjk(c: char) -> bool {
    matches!(c, '\u{4e00}'..='\u{9fa5}')
}

/// The Latin/symbol class from the upstream lookaheads.
fn is_latin_symbol(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || matches!(
            c,
            '(' | ')' | '[' | ']' | '@' | '#' | '$' | '%' | '!' | '&' | '*' | '-' | '=' | '+' | '_'
        )
}

/// Steps 1 and 3 of the tag rules, without a regex engine.
fn remove_tags(text: &str, replacement: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < chars.len() {
        if let Some(len) = match_tag(&chars, i) {
            out.push_str(replacement);
            i += len;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Length of a `<p>`/`<br>` tag starting at `i`, or `None`.
fn match_tag(chars: &[char], i: usize) -> Option<usize> {
    let rest = &chars[i..];
    let lower = |at: usize| rest.get(at).map(|c| c.to_ascii_lowercase());
    if lower(0) != Some('<') {
        return None;
    }
    let mut p = 1usize;
    let closing = lower(p) == Some('/');
    if closing {
        p += 1;
    }
    let name_len = if lower(p) == Some('p') {
        1
    } else if lower(p) == Some('b') && lower(p + 1) == Some('r') {
        2
    } else {
        return None;
    };
    p += name_len;
    while p < rest.len() && is_py_space(rest[p]) {
        p += 1;
    }
    let after_ws = p;

    if closing {
        // `</p\s*>` / `</br\s*>`
        return (after_ws < rest.len() && rest[after_ws] == '>').then_some(after_ws + 1);
    }
    // `<p\s*/?>` / `<br\s*/?>`
    let mut q = after_ws;
    if q < rest.len() && rest[q] == '/' {
        q += 1;
    }
    if q < rest.len() && rest[q] == '>' {
        return Some(q + 1);
    }
    None
}

/// Step 2: full-width characters upstream maps to ASCII.
fn map_width(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '\u{ff21}'..='\u{ff3a}' => ((c as u32 - 0xfee0) as u8) as char,
            '\u{ff41}'..='\u{ff5a}' => ((c as u32 - 0xfee0) as u8) as char,
            '\u{ff10}'..='\u{ff19}' => ((c as u32 - 0xfee0) as u8) as char,
            '\u{ff0d}' | '\u{2014}' => '-',
            '\u{ff0b}' => '+',
            '\u{ff0f}' => '/',
            '\u{ff0a}' => '*',
            '\u{ff08}' => '(',
            '\u{ff09}' => ')',
            '\u{3000}' => ' ',
            _ => c,
        })
        .collect()
}

/// Step 3: one spelling for every line break, no spaces around one, at most one
/// blank line, trimmed.
fn normalize_multiline(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut unified = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c == '\r' {
            // `\r\n?` is one line break.
            unified.push('\n');
            i += 1;
            if chars.get(i) == Some(&'\n') {
                i += 1;
            }
            continue;
        }
        if matches!(c, '\u{0b}' | '\u{0c}' | '\u{85}' | '\u{2028}' | '\u{2029}') {
            unified.push('\n');
        } else {
            unified.push(c);
        }
        i += 1;
    }

    let chars: Vec<char> = unified.chars().collect();
    let mut out = String::with_capacity(unified.len());
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '\n' {
            while out.ends_with([' ', '\t']) {
                out.pop();
            }
            let mut j = i + 1;
            while j < chars.len() && matches!(chars[j], ' ' | '\t') {
                j += 1;
            }
            out.push('\n');
            i = j;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }

    // At most one blank line in a row.
    while out.contains("\n\n\n") {
        out = out.replace("\n\n\n", "\n\n");
    }
    out.trim_matches(is_py_space).to_string()
}

/// Step 5: remove matching outer quote pairs, one class at a time.
///
/// Upstream applies the five checks in sequence on the evolving value, so
/// `"“a”"` loses both pairs. Checking only the first match would keep the inner
/// pair.
fn remove_outer_quotes(text: &str) -> String {
    let mut current = text.to_string();
    for (open, close) in [
        ('"', '"'),
        ('\'', '\''),
        ('\u{201c}', '\u{201d}'),
        ('\u{2018}', '\u{2019}'),
        ('\u{300a}', '\u{300b}'),
    ] {
        current = strip_pair(&current, open, close);
    }
    current
}

fn strip_pair(text: &str, open: char, close: char) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() < 2 || chars[0] != open || chars[chars.len() - 1] != close {
        return text.to_string();
    }
    let inner: String = chars[1..chars.len() - 1].iter().collect();
    if inner.contains(open) || inner.contains(close) {
        return text.to_string();
    }
    inner
}

/// Step 6a: drop CJK quotation marks.
fn remove_cjk_quotes(text: &str) -> String {
    text.chars()
        .filter(|c| !matches!(c, '\u{201c}' | '\u{201d}' | '\u{2018}' | '\u{2019}'))
        .collect()
}

/// Step 6b: drop ASCII quotes adjacent to CJK.
fn remove_quotes_next_to_cjk(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c == '\'' || c == '"' {
            let mut j = i;
            while j < chars.len() && (chars[j] == '\'' || chars[j] == '"') {
                j += 1;
            }
            let next_is_cjk = chars.get(j).is_some_and(|&n| is_cjk(n));
            let prev_is_cjk = i > 0 && is_cjk(chars[i - 1]);
            if next_is_cjk {
                // `['\"]+(?=[CJK])` — quotes before CJK go.
                i = j;
                continue;
            }
            if prev_is_cjk {
                // `(?<=[CJK])['\"]+` — quotes after CJK go.
                i = j;
                continue;
            }
            out.extend(&chars[i..j]);
            i = j;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Step 6c: `(?<=[^\d])\u202F` becomes a space.
///
/// `\d` is matched with ASCII digits; for non-ASCII decimal digits the upstream
/// rule would keep the space and this one replaces it. The divergence is
/// documented rather than approximated with `char::is_numeric`, which would
/// also treat `½` as a digit and diverge in the other direction.
fn narrow_nbsp_after_non_digit(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    for (i, &c) in chars.iter().enumerate() {
        if c == '\u{202f}' && i > 0 && !chars[i - 1].is_ascii_digit() {
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out
}

/// Step 7: `[ \t\n\r\x85\u2028\u2029]+` becomes one space.
fn collapse_single_line_space(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_run = false;
    for c in text.chars() {
        let is_break = matches!(
            c,
            ' ' | '\t' | '\n' | '\r' | '\u{85}' | '\u{2028}' | '\u{2029}'
        );
        if is_break {
            if !in_run {
                out.push(' ');
                in_run = true;
            }
        } else {
            out.push(c);
            in_run = false;
        }
    }
    out
}

/// `should_filter_by_dots`: only digits and dots, at least one dot.
fn looks_like_version(chars: &[char]) -> bool {
    let mut has_dot = false;
    for &c in chars {
        if c == '.' {
            has_dot = true;
        } else if !c.is_ascii_digit() {
            return false;
        }
    }
    has_dot
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_collapse_in_single_line_and_break_in_free_text() {
        assert_eq!(normalize_entity_name("Acme<br>Corp", true), "AcmeCorp");
        assert_eq!(
            normalize_extracted_info(
                "Acme<br>Corp",
                &NormalizeOptions {
                    multiline: true,
                    ..Default::default()
                }
            ),
            "Acme\nCorp"
        );
        assert_eq!(normalize_entity_name("<p /> Москва </P>", true), "Москва");
    }

    #[test]
    fn full_width_letters_and_digits_become_ascii() {
        assert_eq!(normalize_entity_name("Ａpple１２３", true), "Apple123");
        // Symbols upstream does not list stay full-width.
        assert_eq!(normalize_entity_name("Ａ！", true), "A！");
        assert_eq!(
            normalize_entity_name("Москва—столица", true),
            "Москва-столица"
        );
    }

    #[test]
    fn cjk_spaces_are_removed() {
        assert_eq!(
            remove_spaces_next_to_chinese("苹果 公司", false),
            "苹果公司"
        );
        assert_eq!(
            remove_spaces_next_to_chinese("Apple 苹果", false),
            "Apple苹果"
        );
        assert_eq!(
            remove_spaces_next_to_chinese("苹果 Apple", false),
            "苹果Apple"
        );
        // Free text keeps a line break between CJK characters.
        assert_eq!(
            remove_spaces_next_to_chinese("苹果\n公司", true),
            "苹果\n公司"
        );
    }

    #[test]
    fn outer_quotes_are_removed_once() {
        assert_eq!(normalize_entity_name("\"Москва\"", true), "Москва");
        assert_eq!(normalize_entity_name("«Москва»", true), "«Москва»");
        assert_eq!(normalize_entity_name("“Москва”", true), "Москва");
        assert_eq!(
            normalize_entity_name("\"a \"b\" c\"", true),
            "\"a \"b\" c\""
        );
    }

    #[test]
    fn inner_quotes_next_to_cjk_are_removed() {
        assert_eq!(normalize_entity_name("Apple \"苹果\"", true), "Apple苹果");
        assert_eq!(normalize_entity_name("“苹果”", true), "苹果");
    }

    #[test]
    fn numeric_values_are_rejected() {
        assert_eq!(normalize_entity_name("42", true), "");
        assert_eq!(normalize_entity_name("4.2", true), "");
        assert_eq!(normalize_entity_name("4.2.1", true), "");
        assert_eq!(normalize_entity_name("4.2.10", true), "4.2.10");
        assert_eq!(normalize_entity_name("12.3", true), "");
    }

    #[test]
    fn single_line_collapses_whitespace() {
        assert_eq!(
            normalize_entity_name("  ООО\t\n «Ромашка»  ", true),
            "ООО «Ромашка»"
        );
        assert_eq!(
            normalize_entity_name("Иванов\u{00a0}И.\u{00a0}И.", true),
            "Иванов И. И."
        );
    }
}
