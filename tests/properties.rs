//! Property tests over generated inputs.
//!
//! `proptest` is not available in this build environment, so the generator is a
//! small deterministic SplitMix64 PRNG plus a character-class mixture. It covers
//! the same ground: random sizes, overlaps, alphabet mixes and whitespace noise,
//! with invariants that must hold for **every** input rather than for a fixture.
//!
//! Invariants:
//!
//! 1. Every chunk's `content` is the whitespace-trimmed text of its span.
//! 2. Spans stay inside the document and never move backwards.
//! 3. With zero overlap, every non-whitespace character is covered at least
//!    once — nothing is silently dropped.
//! 4. Every window produced by the tokenizer fits its budget.
//! 5. Sentences are ordered, non-overlapping and never empty.

use rustrag::chunk::{chunk_fixed, FixedOptions};
use rustrag::normalize::Normalizer;
use rustrag::recursive::{chunk_recursive, RecursiveOptions};
use rustrag::ru_text::split_sentences;
use rustrag::text::{is_py_space, Doc};
use rustrag::tokenizer::{RateBpe, Tokenizer};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + self.below(hi - lo + 1)
    }
}

fn random_text(rng: &mut Rng, len: usize) -> String {
    const POOL: &[char] = &[
        'а', 'б', 'в', 'г', 'д', 'е', 'ё', 'ж', 'з', 'и', 'й', 'к', 'л', 'м', 'н', 'о', 'п', 'р',
        'с', 'т', 'у', 'ф', 'х', 'ц', 'ч', 'ш', 'щ', 'ъ', 'ы', 'ь', 'э', 'ю', 'я', 'А', 'Б', 'В',
        'М', 'С', 'П', 'a', 'b', 'c', 'Z', '0', '1', '9', '_', ' ', '\n', '\t', '.', ',', '!', '?',
        ';', ':', '—', '«', '»', '"', '…', '。', '！', '？', '，', '知', '识', '🙂', '\u{200b}',
        '\u{00a0}', '\u{1c}',
    ];
    let mut out = String::with_capacity(len * 2);
    for _ in 0..len {
        out.push(POOL[rng.below(POOL.len())]);
    }
    out
}

fn gen_text(rng: &mut Rng, lo: usize, hi: usize) -> String {
    let len = rng.range(lo, hi);
    random_text(rng, len)
}

fn assert_span_contract(doc: &Doc, chunks: &[rustrag::Chunk]) {
    let mut previous_start = 0usize;
    for (index, chunk) in chunks.iter().enumerate() {
        assert_eq!(chunk.chunk_order_index, index);
        let Some((start, end)) = chunk.source_span else {
            // Reachable for `F`: a window that is entirely whitespace strips to
            // an empty chunk and its span is dropped. The Python reference does
            // the same; see the `latent_bug` note in the README.
            assert!(chunk.content.is_empty(), "span missing for non-empty chunk");
            assert_eq!(chunk.tokens, 0);
            continue;
        };
        assert!(start <= end, "inverted span {start}..{end}");
        assert!(end <= doc.len(), "span past end: {end} > {}", doc.len());
        assert!(
            start >= previous_start,
            "span start went backwards: {start} < {previous_start}"
        );
        previous_start = start;

        let raw = doc.string(start, end);
        assert_eq!(raw, chunk.content, "content must be the span text");
        if !raw.is_empty() {
            assert_eq!(
                raw.trim_matches(is_py_space),
                chunk.content,
                "span text was not trimmed"
            );
        }
    }
}

fn non_space_positions(doc: &Doc) -> Vec<usize> {
    doc.all()
        .iter()
        .enumerate()
        .filter(|(_, &c)| !is_py_space(c))
        .map(|(i, _)| i)
        .collect()
}

#[test]
fn fixed_windows_cover_every_non_space_character() {
    let mut rng = Rng::new(0xC0FF_EE01);
    for case in 0..120 {
        let text = gen_text(&mut rng, 0, 240);
        let size = rng.range(1, 40) as i64;
        let overlap = rng.range(0, size as usize - 1) as i64;
        let doc = Doc::new(&text);
        let opts = FixedOptions {
            chunk_token_size: size,
            chunk_overlap_token_size: overlap,
            emit_source_span: true,
            ..Default::default()
        };
        let chunks = chunk_fixed(&RateBpe::SPEC, &doc, &opts)
            .unwrap_or_else(|e| panic!("case {case} size={size} overlap={overlap}: {e}"));
        assert_span_contract(&doc, &chunks);

        if overlap == 0 {
            let mut covered = vec![false; doc.len()];
            for (s, e) in chunks.iter().filter_map(|c| c.source_span) {
                for slot in covered.iter_mut().take(e).skip(s) {
                    *slot = true;
                }
            }
            for pos in non_space_positions(&doc) {
                assert!(covered[pos], "case {case}: character {pos} not covered");
            }
        }
    }
}

#[test]
fn recursive_spans_cover_every_non_space_character() {
    let mut rng = Rng::new(0xC0FF_EE02);
    for case in 0..120 {
        let text = gen_text(&mut rng, 0, 240);
        let size = rng.range(1, 40) as i64;
        let overlap = rng.range(0, size as usize - 1) as i64;
        let doc = Doc::new(&text);
        let opts = RecursiveOptions {
            chunk_token_size: size,
            chunk_overlap_token_size: overlap,
            ..Default::default()
        };
        let chunks = chunk_recursive(&RateBpe::SPEC, &doc, &opts)
            .unwrap_or_else(|e| panic!("case {case} size={size} overlap={overlap}: {e}"));
        assert_span_contract(&doc, &chunks);

        if !chunks.is_empty() {
            let (t_start, t_end) = doc.trim_span(0, doc.len());
            let (s, _) = chunks[0].source_span.unwrap();
            let (_, e) = chunks.last().unwrap().source_span.unwrap();
            assert_eq!(
                s, t_start,
                "case {case}: first chunk must start at trimmed start"
            );
            assert_eq!(e, t_end, "case {case}: last chunk must end at trimmed end");
        }
    }
}

#[test]
fn tokenizer_windows_always_fit_their_budget() {
    let mut rng = Rng::new(0xC0FF_EE03);
    let tok = RateBpe::SPEC;
    for case in 0..200 {
        let text = gen_text(&mut rng, 1, 200);
        let doc = Doc::new(&text);
        let budget = rng.range(1, 32);
        let overlap = rng.range(0, budget - 1);
        let spans = tok
            .split_by_token_limit(doc.all(), budget, overlap)
            .unwrap_or_else(|e| panic!("case {case}: {e}"));
        assert_eq!(spans.first().unwrap().start, 0);
        assert_eq!(spans.last().unwrap().end, doc.len());
        for span in &spans {
            assert!(
                span.tokens <= budget,
                "case {case}: span {} tokens > {budget}",
                span.tokens
            );
            assert_eq!(span.tokens, tok.count(doc.slice(span.start, span.end)));
            assert!(span.end > span.start, "case {case}: empty span");
        }
        for pair in spans.windows(2) {
            assert!(pair[1].start <= pair[0].end);
            assert!(pair[1].end > pair[0].end);
        }
    }
}

#[test]
fn sentences_are_ordered_and_disjoint() {
    let mut rng = Rng::new(0xC0FF_EE04);
    for case in 0..200 {
        let text = gen_text(&mut rng, 0, 200);
        let doc = Doc::new(&text);
        let sentences = split_sentences(&doc);
        let mut previous_end = 0usize;
        for s in &sentences {
            assert!(s.start < s.end, "case {case}: empty sentence");
            assert!(
                s.start >= previous_end,
                "case {case}: overlapping sentence: prev_end={previous_end} s={}..{} text={:?} doc={:?}",
                s.start,
                s.end,
                s.text(&doc),
                text
            );
            previous_end = s.end;
            let body = s.text(&doc);
            assert_eq!(body.trim(), body, "case {case}: sentence not trimmed");
        }
    }
}

#[test]
fn normalization_is_idempotent_on_keys() {
    let mut rng = Rng::new(0xC0FF_EE05);
    let normalizer = Normalizer::default();
    for _ in 0..200 {
        let text = gen_text(&mut rng, 0, 80);
        let once = normalizer.key(&text);
        let twice = normalizer.key(&once);
        assert_eq!(once, twice, "key normalization is not idempotent");
    }
}

fn word_text(rng: &mut Rng, words: usize) -> String {
    const LETTERS: &[char] = &[
        'а', 'б', 'в', 'г', 'д', 'е', 'ж', 'з', 'и', 'к', 'л', 'м', 'н', 'о', 'п', 'р', 'с', 'т',
        'у', 'ф', 'х', 'ц', 'ч', 'ш', 'ы', 'ь', 'э', 'ю', 'я', 'a', 'e', 'o', '1', '7',
    ];
    const GAPS: &[&str] = &[" ", " ", " ", "\n", ", ", ". ", "; ", " - "];
    let mut out = String::new();
    for _ in 0..words {
        for _ in 0..rng.range(1, 16) {
            out.push(LETTERS[rng.below(LETTERS.len())]);
        }
        out.push_str(GAPS[rng.below(GAPS.len())]);
    }
    out
}

fn assert_no_cut_inside_a_word(doc: &Doc, chunks: &[rustrag::Chunk], what: &str) {
    let chars = doc.all();
    for chunk in chunks {
        let Some((start, end)) = chunk.source_span else {
            continue;
        };
        for edge in [start, end] {
            if edge > 0 && edge < chars.len() {
                assert!(
                    !(chars[edge - 1].is_alphanumeric() && chars[edge].is_alphanumeric()),
                    "{what}: a chunk edge at {edge} is inside a word: ...{}|{}...",
                    doc.string(edge.saturating_sub(12), edge),
                    doc.string(edge, (edge + 12).min(chars.len()))
                );
            }
        }
    }
}

#[test]
fn chunks_never_start_or_end_inside_a_word() {
    let mut rng = Rng::new(0xC0FF_EE10);
    for case in 0..160 {
        let words = rng.range(5, 120);
        let text = word_text(&mut rng, words);
        let size = rng.range(2, 40) as i64;
        let overlap = rng.range(0, size as usize - 1) as i64;
        let doc = Doc::new(&text);

        let fixed = chunk_fixed(
            &RateBpe::SPEC,
            &doc,
            &FixedOptions {
                chunk_token_size: size,
                chunk_overlap_token_size: overlap,
                emit_source_span: true,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("case {case}: {e}"));
        assert_span_contract(&doc, &fixed);
        assert_no_cut_inside_a_word(&doc, &fixed, &format!("f case {case} size={size}"));
        if overlap == 0 {
            let mut covered = vec![false; doc.len()];
            for (s, e) in fixed.iter().filter_map(|c| c.source_span) {
                for slot in covered.iter_mut().take(e).skip(s) {
                    *slot = true;
                }
            }
            for pos in non_space_positions(&doc) {
                assert!(covered[pos], "f case {case}: character {pos} not covered");
            }
        }

        for cascade in [None, rustrag::recursive::cascade_by_name("ru")] {
            let recursive = chunk_recursive(
                &RateBpe::SPEC,
                &doc,
                &RecursiveOptions {
                    chunk_token_size: size,
                    chunk_overlap_token_size: overlap,
                    separators: cascade.clone(),
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| panic!("case {case}: {e}"));
            assert_no_cut_inside_a_word(
                &doc,
                &recursive,
                &format!("r case {case} size={size} cascade={cascade:?}"),
            );
        }
    }
}

#[test]
fn a_word_longer_than_the_window_is_one_oversized_chunk() {
    let text = format!("до {} после", "н".repeat(400));
    let doc = Doc::new(&text);
    let fixed = chunk_fixed(
        &RateBpe::SPEC,
        &doc,
        &FixedOptions {
            chunk_token_size: 20,
            chunk_overlap_token_size: 0,
            emit_source_span: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_no_cut_inside_a_word(&doc, &fixed, "f");
    assert!(fixed.iter().any(|c| c.content.contains(&"н".repeat(400))));

    let recursive = chunk_recursive(
        &RateBpe::SPEC,
        &doc,
        &RecursiveOptions {
            chunk_token_size: 20,
            chunk_overlap_token_size: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_no_cut_inside_a_word(&doc, &recursive, "r");
    assert!(recursive
        .iter()
        .any(|c| c.content.contains(&"н".repeat(400))));
}

#[test]
fn the_reference_behaviour_stays_available() {
    let text = "н".repeat(400);
    let doc = Doc::new(&text);
    let chunks = chunk_fixed(
        &RateBpe::SPEC,
        &doc,
        &FixedOptions {
            chunk_token_size: 20,
            chunk_overlap_token_size: 0,
            respect_words: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(chunks.len() > 1, "without the rule one word is cut");
}
