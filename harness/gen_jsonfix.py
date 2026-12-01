#!/usr/bin/env python3
"""Golden vectors for the JSON-shape helpers.

Covers fence stripping, the structural-opener decision and the balanced-object
slice. The repair parser is not covered here because `json_repair` is not
installed; see `harness/jsonfix.py`.

    python harness/gen_jsonfix.py --out tests/golden --count 200
"""

from __future__ import annotations

import json
from pathlib import Path

from gen_golden import Rng
from jsonfix import JsonFixReference

SEED = 0x1F17_2026_1129

CURATED = [
    "",
    "   ",
    "no json here",
    "{\"a\": 1}",
    "```json\n{\"a\": 1}\n```",
    "```{\"a\": 1}```",
    "~~~json {\"a\": 1} ~~~",
    "````json\n{\"a\": \"```\"}\n````",
    "```json\n{\"a\": 1}\n``",
    "```json",
    "Here is the result: {\"a\": 1}",
    "Here's the note: {\"a\": 1}",
    "Result #1: {\"a\": 1}",
    "Source: http://x//y#z {\"a\": 1}",
    "{\"a\": 1} trailing {brace}",
    "{\"a\": 1,} [1]",
    "[{\"a\": 1}]",
    "Here is the result: [{\"a\":1}]",
    "['note', {\"a\":1}]",
    "[}{\"a\":1}]",
    "\"oops [}{\"a\":1}]",
    "{note} [{\"a\":1}]",
    "analysis: [draft] {\"a\":1}",
    "{a:1}",
    "{'a':1}",
    "{'a':'b',}",
    "{'a': '}'}",
    "{O'Reilly: 1}",
    "{'a': \"} \"}",
    "{\"a\": {\"b\": {\"c\": 1}}}",
    "{\"a\": 1",
    "{\"a\": \"unterminated",
    "{\"a\": 1} {\"b\": 2}",
    "prefix \"quoted { brace\" {\"a\":1}",
    "prefix \"unclosed {\"a\":1}",
    "{\"a\": [1, 2, 3], \"b\": null, \"c\": true}",
    "{\"中文\": \"值\"}",
    "```JSON\n{\"a\": 1}\n```",
    "```Json\n{\"a\": 1}\n```",
    "```javascript\n{\"a\": 1}\n```",
    "   ```json\n{\"a\": 1}\n```   ",
]

FRAGMENTS = [
    "```json\n", "```", "~~~", "````", "json", "JSON", " ", "\n", "\t",
    "{", "}", "[", "]", "\"", "'", ":", ",", "a", "b", "1", "null", "true",
    "Here is the result: ", "trailing ", "{brace}", "[1]", "O'Reilly",
    "{\"a\": 1}", "{\"a\": 1,}", "[{\"a\": 1}]", "\"q { \"",
]


def build_texts(rng: Rng, count: int) -> list[str]:
    texts = list(CURATED)
    for _ in range(count):
        texts.append("".join(rng.pick(FRAGMENTS) for _ in range(rng.randint(1, 8))))
    return texts


def generate(reference: JsonFixReference, out_dir: Path, count: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = Rng(SEED)

    rows = 0
    with (out_dir / "jsonfix.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for text in build_texts(rng, count):
            fh.write(json.dumps(reference.shape(text), ensure_ascii=False) + "\n")
            rows += 1

    manifest = {
        "seed": SEED,
        "rows": rows,
        "python": f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}",
    }
    (out_dir / "jsonfix_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {rows} json-shape vectors to {out_dir}")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="tests/golden")
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()

    generate(JsonFixReference(), Path(args.out), args.count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
