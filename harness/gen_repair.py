#!/usr/bin/env python3
"""Golden vectors for `tolerant_load_json_dict` with the real `json_repair`.

Runs only where `json_repair` is importable (see `harness/repair.py`).

    PYTHONPATH=/w/.pydeps:/w/harness python3 harness/gen_repair.py \
        --out tests/golden --count 200
"""

from __future__ import annotations

import json
from pathlib import Path

from gen_golden import Rng
from repair import RepairReference

SEED = 0x2EC0_2026_1129

CURATED = [
    "",
    "   ",
    "no json here",
    '{"a": 1}',
    "```json\n{\"a\": 1}\n```",
    "~~~json {\"a\": 1} ~~~",
    "Here is the result: {\"a\": 1}",
    "Here's the note: {\"a\": 1}",
    "Result #1: {\"a\": 1}",
    "Source: http://x//y#z {\"a\": 1}",
    "{\"a\": 1} trailing {brace}",
    "{\"a\":1,} [1]",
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
    "{\"a\":1,}",
    "{\"a\":1",
    "{\"a\":1,",
    "{\"a\":1,{\"b\":2}",
    "{\"a\": \"unterminated",
    "{\"entities\": [{\"name\": \"A\", \"type\": \"Person\"}],}",
    "{entities: [{name: 'A', type: 'Person'}]}",
    "{\"a\": [1, 2, 3],}",
    "{\"a\": {\"b\": 1,}}",
    "{\"a\": 1 \"b\": 2}",
    "{\"a\": None, \"b\": True}",
    "{\"a\": '} ' , \"b\": 1}",
    "{O'Reilly: 1}",
    "{\"中文\": \"值\",}",
    "{\"a\": 1} ```",
    "```json{\"a\": 1}```",
    "```json\n{\"a\": 1}\n``` trailing",
    "text {not json} {\"a\": 1}",
]

FRAGMENTS = [
    "```json\n", "```", "~~~", "````", "json", " ", "\n", "\t",
    "{", "}", "[", "]", "\"", "'", ":", ",", "a", "b", "1", "null", "true",
    "Here is the result: ", "trailing ", "{brace}", "[1]", "O'Reilly",
    "{\"a\": 1}", "{\"a\": 1,}", "[{\"a\": 1}]", "\"q { \"", "'v'", "None",
    "{\"entities\":[", "]}", "Value:", "```", "|",
]


def build_texts(rng: Rng, count: int) -> list[str]:
    texts = list(CURATED)
    for _ in range(count):
        texts.append("".join(rng.pick(FRAGMENTS) for _ in range(rng.randint(1, 7))))
    return texts


def generate(reference: RepairReference, out_dir: Path, count: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = Rng(SEED)

    rows = 0
    with (out_dir / "repair.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for text in build_texts(rng, count):
            result = reference.load(text)
            fh.write(
                json.dumps({"text": text, "out": result}, ensure_ascii=False) + "\n"
            )
            rows += 1

    manifest = {
        "seed": SEED,
        "rows": rows,
        "json_repair": getattr(__import__("json_repair"), "__version__", "unknown"),
        "python": f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}",
    }
    (out_dir / "repair_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {rows} repair vectors to {out_dir}")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="tests/golden")
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()

    generate(RepairReference(), Path(args.out), args.count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
