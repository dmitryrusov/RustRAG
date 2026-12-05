//! Word boundaries for the chunkers.
//!
//! A chunk must never start or end inside a word. A *token* here is a run of
//! word characters (letters, digits, combining marks, `_`), possibly joined by
//! a connector between two word characters, so that `0,95`, `7.11-2004`,
//! `кто-то` and `don't` stay whole. Scripts written without spaces (Chinese,
//! Japanese, Thai) have no word boundaries to respect, so each of their
//! characters is its own token.

/// Characters that join two word characters into one token.
const CONNECTORS: [char; 8] = ['-', '\u{2011}', '.', ',', '/', '\'', '\u{2019}', ':'];

fn is_combining(c: char) -> bool {
    matches!(
        c as u32,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x064B..=0x065F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE20..=0xFE2F
    )
}

/// Scripts without spaces between words: every character may end a chunk.
fn is_unspaced_script(c: char) -> bool {
    matches!(
        c as u32,
        0x0E00..=0x0E7F | 0x2E80..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x3FFFF
    )
}

/// True for a letter, digit, combining mark or `_` of a spaced script.
pub fn is_word_char(c: char) -> bool {
    (c.is_alphanumeric() || c == '_' || is_combining(c)) && !is_unspaced_script(c)
}

fn is_connector(c: char) -> bool {
    CONNECTORS.contains(&c)
}

/// True when position `p` (between `chars[p - 1]` and `chars[p]`) may be a cut
/// inside `[lo, hi)`. The ends of the range always are.
pub fn is_boundary(chars: &[char], p: usize, lo: usize, hi: usize) -> bool {
    if p <= lo || p >= hi {
        return true;
    }
    let before = chars[p - 1];
    let after = chars[p];
    if is_word_char(before) && is_word_char(after) {
        return false;
    }
    // `0,95`: the cut would fall right before or right after a connector.
    if is_connector(before) && p >= lo + 2 && is_word_char(chars[p - 2]) && is_word_char(after) {
        return false;
    }
    if is_word_char(before) && is_connector(after) && p + 1 < hi && is_word_char(chars[p + 1]) {
        return false;
    }
    true
}

/// The nearest boundary at or before `p` that is greater than `floor`, or
/// `None` when the whole stretch `(floor, p]` lies inside one token.
pub fn boundary_at_or_before(
    chars: &[char],
    p: usize,
    floor: usize,
    lo: usize,
    hi: usize,
) -> Option<usize> {
    let mut at = p.min(hi);
    while at > floor {
        if is_boundary(chars, at, lo, hi) {
            return Some(at);
        }
        at -= 1;
    }
    None
}

/// The nearest boundary at or after `p`.
pub fn boundary_at_or_after(chars: &[char], p: usize, lo: usize, hi: usize) -> usize {
    let mut at = p.max(lo);
    while at < hi {
        if is_boundary(chars, at, lo, hi) {
            return at;
        }
        at += 1;
    }
    hi
}

/// The tokens of `[start, end)` as ranges: words (with their connectors) and
/// single other characters.
pub fn token_ranges(chars: &[char], start: usize, end: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = start;
    while i < end {
        if !is_word_char(chars[i]) {
            out.push((i, i + 1));
            i += 1;
            continue;
        }
        let mut j = i + 1;
        loop {
            if j < end && is_word_char(chars[j]) {
                j += 1;
            } else if j + 1 < end && is_connector(chars[j]) && is_word_char(chars[j + 1]) {
                j += 2;
            } else {
                break;
            }
        }
        out.push((i, j));
        i = j;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chars(text: &str) -> Vec<char> {
        text.chars().collect()
    }

    #[test]
    fn a_cut_is_never_inside_a_word() {
        let text = chars("предварительно обработанного");
        let hi = text.len();
        for p in 1..hi {
            let inside = text[p - 1].is_alphabetic() && text[p].is_alphabetic();
            assert_eq!(is_boundary(&text, p, 0, hi), !inside, "position {p}");
        }
    }

    #[test]
    fn numbers_and_compounds_stay_whole() {
        for sample in ["0,95", "7.11-2004", "кто-то", "don't", "50840-95"] {
            let text = chars(&format!("a {sample} b"));
            let hi = text.len();
            let tokens = token_ranges(&text, 0, hi);
            assert!(
                tokens
                    .iter()
                    .any(|&(s, e)| text[s..e].iter().collect::<String>() == sample),
                "{sample}: {tokens:?}"
            );
            for p in 3..(2 + sample.chars().count()) {
                assert!(!is_boundary(&text, p, 0, hi), "{sample}: cut at {p}");
            }
        }
    }

    #[test]
    fn punctuation_and_spaces_are_boundaries() {
        let text = chars("слово, другое. Третье");
        let hi = text.len();
        assert!(is_boundary(&text, 5, 0, hi), "before the comma");
        assert!(is_boundary(&text, 6, 0, hi), "after the comma");
        assert!(is_boundary(&text, 7, 0, hi), "after the space");
    }

    #[test]
    fn unspaced_scripts_split_per_character() {
        let text = chars("日本語のテキスト");
        assert_eq!(token_ranges(&text, 0, text.len()).len(), text.len());
    }

    #[test]
    fn boundary_search_moves_in_both_directions() {
        let text = chars("один два три");
        let hi = text.len();
        assert_eq!(boundary_at_or_before(&text, 6, 0, 0, hi), Some(5));
        assert_eq!(boundary_at_or_after(&text, 6, 0, hi), 8);
        assert_eq!(boundary_at_or_before(&chars("слово"), 3, 0, 0, 5), None);
    }
}
