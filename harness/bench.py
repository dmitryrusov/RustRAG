#!/usr/bin/env python3
"""Benchmark the Python reference chunker on the same corpus as the Rust binary.

Usage::

    python harness/bench.py --corpus /tmp/corpus.txt --size 1200 --overlap 100

The script reports three numbers per strategy:

* ``chunk_*_s``   — end-to-end chunking time, including token counting;
* ``tokens_only_s`` — time spent purely in the spec tokenizer over the corpus;
* ``logic_s``     — the difference, i.e. an estimate of the splitting logic
  alone. The logic figure is the fair comparison with Rust: both languages then
  pay for counting, and the difference is the algorithm, not the tokenizer's
  constant factor.

Caveat that belongs next to any headline number: ``tiktoken`` is unavailable in
this environment, so the Python side counts with the pure-Python **spec**
tokenizer. A production Python deployment would use cl100k in C and spend far
less time counting, which narrows the gap. The Rust absolute figures and the
``logic_s`` comparison are the defensible claims.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from pyref import Legacy, spec_count

try:
    import tiktoken

    _TIKTOKEN_AVAILABLE = True
except ImportError:
    _TIKTOKEN_AVAILABLE = False


class _TiktokenEncoding:
    """`cl100k_base` behind the reference `Tokenizer` interface."""

    def __init__(self) -> None:
        self._enc = tiktoken.get_encoding("cl100k_base")

    def encode(self, text, **_):
        return self._enc.encode(text, disallowed_special=())

    def decode(self, tokens):
        return self._enc.decode(tokens)


def timeit(fn, iters: int) -> float:
    best = None
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        elapsed = time.perf_counter() - start
        best = elapsed if best is None else min(best, elapsed)
    return best or 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--size", type=int, default=1200)
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument(
        "--tokenizer",
        choices=["spec", "tiktoken"],
        default="spec",
        help="spec = pure-Python estimator, tiktoken = real cl100k_base",
    )
    args = parser.parse_args()

    text = Path(args.corpus).read_text(encoding="utf-8")
    legacy = Legacy()
    if args.tokenizer == "tiktoken":
        if not _TIKTOKEN_AVAILABLE:
            raise SystemExit("tiktoken is not installed")
        tok = legacy.utils.Tokenizer("cl100k_base", _TiktokenEncoding())
        count = len(tok.encode(text))
        tokens_only = timeit(lambda: tok.encode(text), args.iters)
    else:
        tok = legacy.tokenizer("spec")
        count = spec_count(text)
        tokens_only = timeit(lambda: spec_count(text), args.iters)

    fixed = timeit(
        lambda: legacy.token_size.chunking_by_token_size(
            tok,
            text,
            chunk_overlap_token_size=args.overlap,
            chunk_token_size=args.size,
        ),
        args.iters,
    )
    recursive = timeit(
        lambda: legacy.recursive.chunking_by_recursive_character(
            tok,
            text,
            args.size,
            chunk_overlap_token_size=args.overlap,
        ),
        args.iters,
    )

    report = {
        "corpus_bytes": len(text.encode("utf-8")),
        "corpus_chars": len(text),
        "tokens": count,
        "size": args.size,
        "overlap": args.overlap,
        "tokens_only_s": round(tokens_only, 6),
        "chunk_f_s": round(fixed, 6),
        "chunk_r_s": round(recursive, 6),
        "logic_f_s": round(max(0.0, fixed - tokens_only), 6),
        "logic_r_s": round(max(0.0, recursive - tokens_only), 6),
        "mb_per_s_f": round(len(text.encode("utf-8")) / max(fixed, 1e-9) / 1048576, 2),
        "mb_per_s_r": round(len(text.encode("utf-8")) / max(recursive, 1e-9) / 1048576, 2),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
