#!/usr/bin/env python3
"""Golden token counts from the real `tiktoken` (`cl100k_base`).

Runs where `tiktoken` is installed (container image with `.pydeps`):

    PYTHONPATH=/w/.pydeps:/w/harness python3 harness/gen_tiktoken.py \
        --out tests/golden --count 250

The corpus targets the pre-tokenizer, not the merge table: contractions, digit
runs longer than three, punctuation glued to words, CRLF, tabs, CJK without
spaces, emoji and zero-width characters all change where the splitter cuts.
"""

from __future__ import annotations

import json
from pathlib import Path

import tiktoken

from gen_golden import Rng

SEED = 0x7170_2026_1129

CURATED = [
    "",
    " ",
    "\n",
    "hello world",
    "Привет, мир!",
    "it's we're they'll I'd",
    "it's",
    "12345",
    "1234567890",
    "0.95%",
    "a1b2c3",
    "foo_bar-baz",
    "  leading",
    "trailing  ",
    "a  b",
    "a\tb",
    "a\r\nb",
    "a\n\nb",
    "苹果 公司",
    "知识图谱将实体组织成网络。",
    "🙂🚀",
    "e\u0301 combining",
    "zero\u200bwidth",
    "ООО «Ромашка»",
    "http://example.com/path?q=1",
    "-- ... ?!",
    "42 42 42",
    "x" * 300,
    "я" * 300,
    "\u00a0nbsp",
]

FRAGMENTS = [
    "hello", "world", "Привет", "мир", "документ", "Москва", "苹果", "知识",
    "it's", "'s", "'re", "we", "I", "123", "4567", "0.5", "%", ".", ",", "!",
    "?", "-", "_", " ", "  ", "\t", "\n", "\r\n", "\u00a0", "\u200b", "🙂",
    "«", "»", "—", "(", ")", "@", "#", "/", "\\", "x", "Я", "ё", "Ё",
]


def make_text(rng: Rng) -> str:
    return "".join(rng.pick(FRAGMENTS) for _ in range(rng.randint(1, 12)))


def generate(out_dir: Path, count: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("cl100k_base")
    rng = Rng(SEED)

    texts = list(CURATED) + [make_text(rng) for _ in range(count)]
    with (out_dir / "tiktoken.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for text in texts:
            row = {"text": text, "tokens": len(enc.encode(text))}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "seed": SEED,
        "rows": len(texts),
        "tiktoken": tiktoken.__version__,
    }
    (out_dir / "tiktoken_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(texts)} token-count vectors to {out_dir}")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="tests/golden")
    parser.add_argument("--count", type=int, default=250)
    args = parser.parse_args()

    generate(Path(args.out), args.count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
