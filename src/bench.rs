//! Deterministic micro-benchmarks.
//!
//! The goal is a number that can be compared with the Python reference and with
//! later Rust revisions, not a statistically rigorous benchmark harness. Input
//! is synthetic and fixed, and every run is repeated: the reported figure is the
//! best of `iters`, which is stable enough on a quiet machine and does not
//! require a benchmarking crate.

use std::time::{Duration, Instant};

use crate::chunk::{chunk_fixed, FixedOptions};
use crate::error::Result;
use crate::recursive::{chunk_recursive, RecursiveOptions};
use crate::text::Doc;
use crate::tokenizer::{RateBpe, Tokenizer};

/// One measured configuration.
#[derive(Clone, Debug)]
pub struct BenchResult {
    /// `f` or `r`.
    pub strategy: &'static str,
    /// Tokenizer profile.
    pub profile: &'static str,
    /// Input size in bytes.
    pub bytes: usize,
    /// Input size in characters.
    pub chars: usize,
    /// Input size in tokens.
    pub tokens: usize,
    /// Chunks produced.
    pub chunks: usize,
    /// Fastest run.
    pub elapsed: Duration,
}

impl BenchResult {
    /// Megabytes of input processed per second.
    pub fn mb_per_sec(&self) -> f64 {
        let secs = self.elapsed.as_secs_f64();
        if secs <= 0.0 {
            0.0
        } else {
            self.bytes as f64 / secs / (1024.0 * 1024.0)
        }
    }

    /// Millions of characters per second.
    pub fn mchars_per_sec(&self) -> f64 {
        let secs = self.elapsed.as_secs_f64();
        if secs <= 0.0 {
            0.0
        } else {
            self.chars as f64 / secs / 1_000_000.0
        }
    }

    /// One-line report.
    pub fn line(&self) -> String {
        format!(
            "strategy={} profile={} input={:.2} MiB tokens={} chunks={} best={:.3} ms {:.1} MiB/s {:.1} Mchar/s",
            self.strategy,
            self.profile,
            self.bytes as f64 / (1024.0 * 1024.0),
            self.tokens,
            self.chunks,
            self.elapsed.as_secs_f64() * 1000.0,
            self.mb_per_sec(),
            self.mchars_per_sec()
        )
    }
}

/// Build a deterministic multilingual corpus of about `target_bytes`.
pub fn synthetic_text(target_bytes: usize) -> String {
    const PARAGRAPH: &str = "Съешь же ещё этих мягких французских булок, да выпей чаю. \
Показатель вырос на 0,95 процента и достиг 12 345 рублей. \
The quick brown fox jumps over the lazy dog; version 2.4.1 shipped on 2025-03-14. \
知识图谱将实体和关系组织成网络。Знания и графы помогают поиску.\n\n";
    let mut out = String::with_capacity(target_bytes + PARAGRAPH.len());
    while out.len() < target_bytes {
        out.push_str(PARAGRAPH);
    }
    out
}

/// Run one configuration `iters` times and keep the fastest.
pub fn measure(
    strategy: &'static str,
    tok: &dyn Tokenizer,
    text: &str,
    size: i64,
    overlap: i64,
    iters: u32,
) -> Result<BenchResult> {
    let doc = Doc::new(text);
    let tokens = tok.count(doc.all());
    let mut best = Duration::MAX;
    let mut chunks = 0usize;
    for _ in 0..iters.max(1) {
        let t0 = Instant::now();
        chunks = match strategy {
            "f" => chunk_fixed(
                tok,
                &doc,
                &FixedOptions {
                    chunk_token_size: size,
                    chunk_overlap_token_size: overlap,
                    emit_source_span: true,
                    ..Default::default()
                },
            )?
            .len(),
            _ => chunk_recursive(
                tok,
                &doc,
                &RecursiveOptions {
                    chunk_token_size: size,
                    chunk_overlap_token_size: overlap,
                    ..Default::default()
                },
            )?
            .len(),
        };
        let dt = t0.elapsed();
        if dt < best {
            best = dt;
        }
    }
    Ok(BenchResult {
        strategy,
        profile: tok.profile(),
        bytes: text.len(),
        chars: doc.len(),
        tokens,
        chunks,
        elapsed: best,
    })
}

/// Run the standard matrix: both strategies against both profiles.
pub fn run_matrix(bytes: usize, iters: u32, size: i64, overlap: i64) -> Result<Vec<BenchResult>> {
    let text = synthetic_text(bytes);
    let mut out = Vec::new();
    for (name, tok) in [
        ("spec", &RateBpe::SPEC as &dyn Tokenizer),
        ("ru", &RateBpe::RU as &dyn Tokenizer),
    ] {
        let _ = name;
        for strategy in ["f", "r"] {
            out.push(measure(strategy, tok, &text, size, overlap, iters)?);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_text_reaches_target_and_is_stable() {
        let a = synthetic_text(10_000);
        let b = synthetic_text(10_000);
        assert!(a.len() >= 10_000);
        assert_eq!(a, b);
        assert!(a.contains("Съешь"));
        assert!(a.contains("知识图谱"));
    }

    #[test]
    fn matrix_runs() {
        let rows = run_matrix(4_000, 1, 200, 10).unwrap();
        assert_eq!(rows.len(), 4);
        assert!(rows.iter().all(|r| r.chunks > 0));
    }
}
