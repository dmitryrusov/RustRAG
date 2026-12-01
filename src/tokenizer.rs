//! Token counting and the safe split/truncate contract.
//!
//! # Contract
//!
//! A tokenizer maps text to a token count. Everything else — windows with
//! overlap, truncation to a budget — is derived from that count by the default
//! methods on [`Tokenizer`], which are a faithful port of the reference
//! `Tokenizer` (`_bounded_prefix_span`, `split_by_token_limit`,
//! `truncate_by_token_limit`).
//!
//! Two properties are guaranteed by construction, for **any** implementation:
//!
//! * every returned [`Span`] is a character range of the input, never a decoded
//!   reconstruction, so a span can never split a scalar value;
//! * every returned span has been *independently re-counted* and fits the
//!   budget it was produced for.
//!
//! Token counts are not monotonic in prefix length (BPE is not), so no
//! candidate length is ever trusted without counting it. The search brackets
//! the answer between a verified fit and a verified overflow and then bisects.
//!
//! # Profiles
//!
//! No tokenizer is loaded implicitly: [`CharCount`] counts one token per code
//! point, [`RateBpe`] is a deterministic script-aware **estimator**, and a real
//! BPE vocabulary is not bundled (see the roadmap).
//!
//! The estimator is calibrated per script from character density
//! (`ascii = 4`, `cyrillic = 3` characters per token). That is an approximation,
//! **not** a guarantee: against a real provider vocabulary it can under-count a
//! Cyrillic chunk by 20–40 %, so `chunk_token_size` is a target rather than a
//! hard limit until a BPE tokenizer is plugged in. Do not size requests to a
//! provider's context window on this figure alone.

use crate::error::{Error, Result};
use crate::text::is_py_space;

/// A character range of the input plus its own token count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    /// Inclusive character offset.
    pub start: usize,
    /// Exclusive character offset.
    pub end: usize,
    /// Tokens in `text[start..end]`, measured by the same tokenizer.
    pub tokens: usize,
}

impl Span {
    /// Length in characters.
    #[inline]
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    /// True for a zero-length span.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }
}

/// Token counting with safe splitting.
///
/// Implementors only provide [`Tokenizer::count`]. The default methods are the
/// ported Python algorithm and must not be overridden without re-running the
/// parity suite.
pub trait Tokenizer: Send + Sync {
    /// Stable identifier used by `--profile` and by the golden files.
    fn profile(&self) -> &'static str;

    /// Number of tokens in `text`.
    fn count(&self, text: &[char]) -> usize;

    /// Convenience wrapper for callers holding a `&str`.
    fn count_str(&self, text: &str) -> usize {
        if text.is_empty() {
            return 0;
        }
        let chars: Vec<char> = text.chars().collect();
        self.count(&chars)
    }

    /// Longest verified-safe prefix starting at `start`, at most `max_tokens`.
    ///
    /// `chars_per_token` is only a seed hint for the search; the result is
    /// always verified by counting the exact candidate slice.
    fn bounded_prefix_span(
        &self,
        text: &[char],
        start: usize,
        max_tokens: usize,
        chars_per_token: f64,
    ) -> Result<Span> {
        let remaining_len = text.len().saturating_sub(start);
        let seed = remaining_len.min(1.max((max_tokens as f64 * chars_per_token) as usize));
        let mut good = 0usize;
        let mut good_count = 0usize;
        let mut bad = remaining_len + 1;

        if seed > 0 {
            let count = self.count(&text[start..start + seed]);
            if count <= max_tokens {
                good = seed;
                good_count = count;
                if seed == remaining_len {
                    return Ok(Span {
                        start,
                        end: start + good,
                        tokens: good_count,
                    });
                }
                let mut candidate = seed;
                loop {
                    candidate = remaining_len.min(candidate.saturating_mul(2));
                    let probe = self.count(&text[start..start + candidate]);
                    if probe > max_tokens {
                        bad = candidate;
                        break;
                    }
                    good = candidate;
                    good_count = probe;
                    if candidate == remaining_len {
                        return Ok(Span {
                            start,
                            end: start + good,
                            tokens: good_count,
                        });
                    }
                }
            } else {
                bad = seed;
                let mut candidate = seed;
                while candidate > 1 {
                    candidate /= 2;
                    let probe = self.count(&text[start..start + candidate]);
                    if probe <= max_tokens {
                        good = candidate;
                        good_count = probe;
                        break;
                    }
                    bad = candidate;
                }
            }
        }

        while bad > good + 1 {
            let mid = (good + bad) / 2;
            if mid == 0 {
                break;
            }
            let probe = self.count(&text[start..start + mid]);
            if probe <= max_tokens {
                good = mid;
                good_count = probe;
            } else {
                bad = mid;
            }
        }

        if good > 0 {
            return Ok(Span {
                start,
                end: start + good,
                tokens: good_count,
            });
        }

        // Not even the seed length fits: fall back to a single code point.
        let first_len = remaining_len.min(1);
        let first_tokens = self.count(&text[start..start + first_len]);
        if first_tokens > max_tokens {
            let preview: String = text[start..(start + 80).min(text.len())].iter().collect();
            return Err(Error::TokenBudget {
                max_tokens,
                code_point_tokens: first_tokens,
                preview,
            });
        }
        Ok(Span {
            start,
            end: start + first_len,
            tokens: first_tokens,
        })
    }

    /// Split into contiguous, optionally overlapping spans covering the input.
    ///
    /// `overlap_tokens` is a best-effort target, never a guarantee: the
    /// implementation retreats it whenever the overlap would stop forward
    /// progress. Spans always advance, so the loop terminates.
    fn split_by_token_limit(
        &self,
        text: &[char],
        max_tokens: usize,
        overlap_tokens: usize,
    ) -> Result<Vec<Span>> {
        if max_tokens == 0 {
            return Err(Error::NonPositiveBudget(0));
        }
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let total_tokens = self.count(text);
        if total_tokens <= max_tokens {
            return Ok(vec![Span {
                start: 0,
                end: text.len(),
                tokens: total_tokens,
            }]);
        }
        if total_tokens == 0 {
            // A degenerate tokenizer that reports no tokens for non-empty text
            // would divide by zero in the reference implementation.
            return Ok(vec![Span {
                start: 0,
                end: text.len(),
                tokens: 0,
            }]);
        }

        let chars_per_token = text.len() as f64 / total_tokens as f64;
        let mut spans: Vec<Span> = Vec::new();
        let mut covered_end = 0usize;

        while covered_end < text.len() {
            let mut target_overlap = if let Some(last) = spans.last() {
                overlap_tokens.min(last.tokens.saturating_sub(1))
            } else {
                0
            };
            let mut step = 1usize;
            let span;
            loop {
                let overlap_chars = if target_overlap > 0 {
                    py_round(target_overlap as f64 * chars_per_token) as usize
                } else {
                    0
                };
                let start = covered_end.saturating_sub(overlap_chars);
                let candidate =
                    match self.bounded_prefix_span(text, start, max_tokens, chars_per_token) {
                        Ok(span) => Some(span),
                        Err(Error::TokenBudget { .. }) if target_overlap > 0 => None,
                        Err(e) => return Err(e),
                    };
                if let Some(cand) = candidate {
                    if cand.end > covered_end || target_overlap == 0 {
                        span = cand;
                        break;
                    }
                }
                target_overlap = target_overlap.saturating_sub(step);
                step = step.saturating_mul(2);
            }
            covered_end = span.end;
            spans.push(span);
        }

        Ok(spans)
    }

    /// Verified-safe prefix fitting `max_tokens`, starting at 0.
    fn truncate_by_token_limit(&self, text: &[char], max_tokens: usize) -> Result<Span> {
        if max_tokens == 0 {
            return Err(Error::NonPositiveBudget(0));
        }
        if text.is_empty() {
            return Ok(Span {
                start: 0,
                end: 0,
                tokens: 0,
            });
        }
        let full_tokens = self.count(text);
        if full_tokens <= max_tokens {
            return Ok(Span {
                start: 0,
                end: text.len(),
                tokens: full_tokens,
            });
        }
        let chars_per_token = text.len() as f64 / full_tokens.max(1) as f64;
        self.bounded_prefix_span(text, 0, max_tokens, chars_per_token)
    }
}

/// Python's `round()`: half-to-even, returned as `f64`.
#[inline]
fn py_round(x: f64) -> f64 {
    x.round_ties_even()
}

/// One token per Unicode scalar value.
///
/// Used by unit tests and by callers that want character windows. Not a
/// production profile.
#[derive(Clone, Copy, Debug, Default)]
pub struct CharCount;

impl Tokenizer for CharCount {
    fn profile(&self) -> &'static str {
        "chars"
    }

    fn count(&self, text: &[char]) -> usize {
        text.len()
    }
}

/// Script-aware estimator: one token per `width` characters of a word run, one
/// token per CJK or other character, one token per whitespace run.
///
/// # Determinism
///
/// The classification is fixed and byte-exact with `harness/pyref.py`, which
/// implements the same rules; this is what makes golden-file parity possible
/// without a real BPE vocabulary.
#[derive(Clone, Copy, Debug)]
pub struct RateBpe {
    /// Characters per token inside an ASCII word run.
    pub ascii: usize,
    /// Characters per token inside a Cyrillic word run.
    pub cyrillic: usize,
}

impl RateBpe {
    /// Parity profile used by the golden files (`ascii=4`, `cyrillic=6`).
    pub const SPEC: RateBpe = RateBpe {
        ascii: 4,
        cyrillic: 6,
    };
    /// English-weighted production profile.
    pub const EN: RateBpe = RateBpe {
        ascii: 4,
        cyrillic: 3,
    };
    /// Weighted production profile (non-ASCII runs pack tighter here).
    pub const RU: RateBpe = RateBpe {
        ascii: 4,
        cyrillic: 3,
    };

    /// Resolve a profile name accepted on the command line.
    pub fn from_name(name: &str) -> Option<RateBpe> {
        match name {
            "spec" => Some(RateBpe::SPEC),
            "en" => Some(RateBpe::EN),
            "ru" => Some(RateBpe::RU),
            _ => None,
        }
    }
}

impl Tokenizer for RateBpe {
    fn profile(&self) -> &'static str {
        if self.ascii == RateBpe::SPEC.ascii && self.cyrillic == RateBpe::SPEC.cyrillic {
            "spec"
        } else {
            "rate"
        }
    }

    fn count(&self, text: &[char]) -> usize {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Class {
            Ascii,
            Cyr,
            Space,
            Unit,
        }

        #[inline]
        fn classify(c: char) -> Class {
            if c.is_ascii_alphanumeric() || c == '_' {
                Class::Ascii
            } else if is_cyrillic(c) {
                Class::Cyr
            } else if is_py_space(c) {
                Class::Space
            } else {
                Class::Unit
            }
        }

        let mut tokens = 0usize;
        let mut run_class: Option<Class> = None;
        let mut run_len = 0usize;
        let mut in_space_run = false;

        #[inline]
        fn flush(tokens: &mut usize, class: Option<Class>, len: usize, rates: &RateBpe) {
            if len == 0 {
                return;
            }
            match class {
                Some(Class::Ascii) => *tokens += len.div_ceil(rates.ascii.max(1)),
                Some(Class::Cyr) => *tokens += len.div_ceil(rates.cyrillic.max(1)),
                _ => {}
            }
        }

        for &c in text {
            let class = classify(c);
            match class {
                Class::Ascii | Class::Cyr => {
                    in_space_run = false;
                    if run_class == Some(class) {
                        run_len += 1;
                    } else {
                        flush(&mut tokens, run_class, run_len, self);
                        run_class = Some(class);
                        run_len = 1;
                    }
                }
                Class::Space => {
                    flush(&mut tokens, run_class, run_len, self);
                    run_class = None;
                    run_len = 0;
                    if !in_space_run {
                        tokens += 1;
                        in_space_run = true;
                    }
                }
                Class::Unit => {
                    flush(&mut tokens, run_class, run_len, self);
                    run_class = None;
                    run_len = 0;
                    in_space_run = false;
                    tokens += 1;
                }
            }
        }
        flush(&mut tokens, run_class, run_len, self);
        tokens
    }
}

/// Cyrillic blocks covered by the estimator.
#[inline]
pub fn is_cyrillic(c: char) -> bool {
    matches!(c, '\u{0400}'..='\u{052F}' | '\u{2DE0}'..='\u{2DFF}' | '\u{A640}'..='\u{A69F}')
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::Doc;

    #[test]
    fn char_count_is_linear() {
        let doc = Doc::new("Привет");
        assert_eq!(CharCount.count(doc.all()), 6);
    }

    #[test]
    fn rate_bpe_packs_word_runs() {
        let tok = RateBpe::SPEC;
        let doc = Doc::new("abcdefgh");
        assert_eq!(tok.count(doc.all()), 2);
        let doc = Doc::new("абвгдежзийкл"); // 12 cyrillic -> 2 at width 6
        assert_eq!(tok.count(doc.all()), 2);
    }

    #[test]
    fn rate_bpe_charges_space_runs_once() {
        let tok = RateBpe::SPEC;
        let doc = Doc::new("a   b");
        assert_eq!(tok.count(doc.all()), 3); // "a" + run + "b"
    }

    #[test]
    fn split_covers_input_without_gaps() {
        let tok = RateBpe::SPEC;
        let doc = Doc::new("один два три четыре пять шесть семь восемь");
        let spans = tok.split_by_token_limit(doc.all(), 4, 1).unwrap();
        assert_eq!(spans.first().unwrap().start, 0);
        assert_eq!(spans.last().unwrap().end, doc.len());
        for pair in spans.windows(2) {
            assert!(pair[1].start <= pair[0].end);
            assert!(pair[1].end > pair[0].end);
        }
        for s in &spans {
            assert!(s.tokens <= 4);
        }
    }

    #[test]
    fn truncate_reports_budget_error_for_one_huge_char() {
        struct Huge;
        impl Tokenizer for Huge {
            fn profile(&self) -> &'static str {
                "huge"
            }
            fn count(&self, text: &[char]) -> usize {
                text.len() * 100
            }
        }
        let err = Huge.truncate_by_token_limit(&['x', 'y'], 5).unwrap_err();
        assert!(matches!(err, Error::TokenBudget { .. }));
    }
}
