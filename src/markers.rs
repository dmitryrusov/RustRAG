//! Multi-marker splitting, a port of `split_string_by_multi_markers`.
//!
//! The Python implementation builds one alternation regex from the markers and
//! runs `re.split`, then strips each piece and drops empty ones. Three details
//! are load-bearing and are reproduced here without a regex engine:
//!
//! 1. **Leftmost match wins.** The scan stops at the first position where any
//!    marker matches.
//! 2. **Alternation is ordered.** At the same position the *first* marker in the
//!    list wins, even when a later marker is longer. `["XY", "X"]` on `aXbYc`
//!    therefore yields `["a", "bYc"]`, not `["a", "b", "c"]`.
//! 3. **An empty marker matches everywhere.** It does not produce empty pieces
//!    (`re.split` keeps them, the filter drops them); the effect is a per-
//!    character split.
//!
//! A marker list that is empty is not a degenerate case: Python returns the
//! input unchanged **without stripping**, which callers rely on for "no
//! splitting requested". That asymmetry is kept.

use crate::text::{is_py_space, Doc};

/// Split `content` by any of `markers`, trim pieces, drop empty ones.
///
/// # Examples
///
/// ```
/// use rustrag::markers::split_by_multi_markers;
///
/// let pieces = split_by_multi_markers("aXbYc", &["XY".into(), "X".into()]);
/// assert_eq!(pieces, vec!["a", "bYc"]);
///
/// // No markers: the input is returned as-is, without trimming.
/// assert_eq!(split_by_multi_markers("  keep  ", &[]), vec!["  keep  "]);
/// ```
pub fn split_by_multi_markers(content: &str, markers: &[String]) -> Vec<String> {
    if markers.is_empty() {
        return vec![content.to_string()];
    }

    let doc = Doc::new(content);
    let chars = doc.all();
    let n = chars.len();
    let parsed: Vec<Vec<char>> = markers.iter().map(|m| m.chars().collect()).collect();

    let mut pieces: Vec<String> = Vec::new();
    let mut last = 0usize;
    let mut i = 0usize;

    while i < n {
        let mut hit: Option<usize> = None;
        for marker in &parsed {
            if marker.is_empty() {
                hit = Some(0);
                break;
            }
            if i + marker.len() <= n && &chars[i..i + marker.len()] == marker.as_slice() {
                hit = Some(marker.len());
                break;
            }
        }
        match hit {
            Some(len) => {
                pieces.push(doc.string(last, i));
                last = i + len;
                // An empty match must still consume one character, exactly as
                // the regex engine advances after a zero-length match.
                i = last.max(i + 1);
            }
            None => i += 1,
        }
    }
    pieces.push(doc.string(last, n));

    pieces
        .into_iter()
        .map(|piece| piece.trim_matches(is_py_space).to_string())
        .filter(|piece| !piece.is_empty())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(content: &str, markers: &[&str]) -> Vec<String> {
        let markers: Vec<String> = markers.iter().map(|m| (*m).to_string()).collect();
        split_by_multi_markers(content, &markers)
    }

    #[test]
    fn leftmost_and_ordered_alternation() {
        assert_eq!(split("aXbYc", &["X", "Y"]), vec!["a", "b", "c"]);
        assert_eq!(split("aXbYc", &["XY", "X"]), vec!["a", "bYc"]);
    }

    #[test]
    fn empty_marker_splits_per_character() {
        assert_eq!(split("xyz", &[""]), vec!["x", "y", "z"]);
        assert_eq!(split("xyz", &["a", ""]), vec!["x", "y", "z"]);
    }

    #[test]
    fn multi_character_overlap_takes_first_marker() {
        // At index 1 `"\n"` matches before `"\n\n"`.
        assert_eq!(split("a\n\nb", &["\n", "\n\n"]), vec!["a", "b"]);
        assert_eq!(split("a\n\nb", &["\n\n", "\n"]), vec!["a", "b"]);
    }

    #[test]
    fn pieces_are_stripped_and_empties_dropped() {
        assert_eq!(split("  a , , b  ", &[","]), vec!["a", "b"]);
        assert_eq!(split("aaa", &["a"]), Vec::<String>::new());
    }

    #[test]
    fn no_markers_returns_input_untrimmed() {
        assert_eq!(split("  keep  ", &[]), vec!["  keep  "]);
        assert_eq!(split("", &[]), vec![""]);
    }

    #[test]
    fn non_ascii_and_cjk_markers_work() {
        assert_eq!(split("Москва。Питер", &["。"]), vec!["Москва", "Питер"]);
        assert_eq!(split("а—б", &["—"]), vec!["а", "б"]);
        assert_eq!(split("а", &["ёж"]), vec!["а"]);
    }

    #[test]
    fn empty_content_yields_nothing_when_markers_present() {
        assert!(split("", &[","]).is_empty());
    }
}
