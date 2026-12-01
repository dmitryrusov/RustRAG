//! Token-budget truncation for rendered context records.
//!
//! Port of the reference `truncate_list_by_token_size` and
//! `_rendered_prefix_item_count`: count the *rendered* list (separators
//! included), truncate the text to the budget, keep only complete items, then
//! re-verify the kept prefix because BPE token counts are not monotonic in
//! prefix length.

use crate::tokenizer::Tokenizer;

/// Keep the longest prefix of complete rendered items that fits `max_tokens`.
///
/// `key` must produce exactly the text that will be rendered downstream, and
/// `separator` must be the same one: a mismatch under-counts the budget.
pub fn truncate_list_by_token_size<T: Clone>(
    items: &[T],
    key: impl Fn(&T) -> String,
    separator: &str,
    max_tokens: usize,
    tokenizer: &dyn Tokenizer,
) -> Vec<T> {
    if max_tokens == 0 || items.is_empty() {
        return Vec::new();
    }
    let rendered: Vec<String> = items.iter().map(&key).collect();
    let full_text = rendered.join(separator);
    let chars: Vec<char> = full_text.chars().collect();
    let Ok(span) = tokenizer.truncate_by_token_limit(&chars, max_tokens) else {
        return Vec::new();
    };

    let mut keep = rendered_prefix_item_count(&rendered, separator, span.end);
    while keep > 0 {
        let candidate = rendered[..keep].join(separator);
        if tokenizer.count_str(&candidate) <= max_tokens {
            break;
        }
        keep -= 1;
    }
    items[..keep].to_vec()
}

/// Largest `k` such that `separator.join(rendered[..k])` fits in `safe_end`
/// characters.
fn rendered_prefix_item_count(rendered: &[String], separator: &str, safe_end: usize) -> usize {
    let mut cumulative = 0usize;
    let separator_len = separator.chars().count();
    for (index, text) in rendered.iter().enumerate() {
        cumulative += (if index > 0 { separator_len } else { 0 }) + text.chars().count();
        if cumulative > safe_end {
            return index;
        }
    }
    rendered.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::CharCount;

    #[test]
    fn keeps_only_complete_items() {
        let items = vec!["abc".to_string(), "de".to_string(), "f".to_string()];
        let kept = truncate_list_by_token_size(&items, |item| item.clone(), "\n", 5, &CharCount);
        assert_eq!(kept, vec!["abc"]);
    }

    #[test]
    fn zero_budget_and_empty_input_yield_nothing() {
        let items = vec!["a".to_string()];
        assert!(
            truncate_list_by_token_size(&items, |item| item.clone(), "\n", 0, &CharCount)
                .is_empty()
        );
        let empty: Vec<String> = Vec::new();
        assert!(
            truncate_list_by_token_size(&empty, |item| item.clone(), "\n", 10, &CharCount)
                .is_empty()
        );
    }

    #[test]
    fn separator_tokens_are_charged() {
        let items = vec!["aa".to_string(), "bb".to_string(), "cc".to_string()];
        // "aa\nbb\ncc" = 8 chars; budget 5 keeps "aa\nbb" (5 chars, 2 items).
        let kept = truncate_list_by_token_size(&items, |item| item.clone(), "\n", 5, &CharCount);
        assert_eq!(kept, vec!["aa", "bb"]);
    }
}
