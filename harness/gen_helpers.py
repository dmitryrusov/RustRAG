#!/usr/bin/env python3
"""Golden vectors for the identity and multi-marker helpers.

Expected values come from the **real** reference functions, AST-extracted by
``pyref.Legacy`` (`compute_mdhash_id`, `compute_args_hash`,
`split_string_by_multi_markers`). Nothing here re-implements them.

Run after changing the corpus or the reference::

    python harness/gen_helpers.py --out tests/golden --count 200
"""

from __future__ import annotations

import json
from pathlib import Path

from gen_golden import Rng

SEED = 0x5D12_2026_1129

CHARS = list(
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
    "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩ"
    "abcdefgXYZ0123456789"
    " .,;:!?()[]{}<>-_/\\|@#$%^&*+=~`\"'«»„“”—–…\n\t"
    "。、！？；：（）"
    "🙂🚀🧠"
    "\u200b\u00a0\u001c\ufeff\u00ad"
)

PREFIXES = ["", "doc-", "chunk-", "ent-", "rel-", "custom:"]

MARKER_SETS = [
    [],
    [""],
    ["\n"],
    ["\n", "\n\n"],
    ["\n\n", "\n"],
    ["|"],
    ["a", ""],
    [",", ";"],
    ["。", "！？"],
    ["ab", "a"],
    ["  "],
    ["—", "-"],
    ["ё", "е"],
    ["\u200b"],
    ["<<", ">>", "<"],
]


def make_text(rng: Rng, max_len: int = 90) -> str:
    length = rng.randint(0, max_len)
    return "".join(rng.pick(CHARS) for _ in range(length))


def build_ids(rng: Rng, count: int) -> list[dict]:
    rows: list[dict] = []
    for _ in range(count):
        text = make_text(rng)
        prefix = rng.pick(PREFIXES)
        rows.append({"kind": "content", "prefix": prefix, "text": text})
    for _ in range(max(1, count // 4)):
        args = [make_text(rng, 24) for _ in range(rng.randint(2, 4))]
        rows.append({"kind": "args", "prefix": rng.pick(PREFIXES), "args": args})
    return rows


def build_splits(rng: Rng, count: int) -> list[dict]:
    rows: list[dict] = []
    for _ in range(count):
        rows.append(
            {
                "content": make_text(rng),
                "markers": list(rng.pick(MARKER_SETS)),
            }
        )
    return rows


def generate(legacy, out_dir: Path, count: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = Rng(SEED)

    ids = build_ids(rng, count)
    with (out_dir / "ids.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for row in ids:
            if row["kind"] == "content":
                row["id"] = legacy.compute_mdhash_id(row["text"], prefix=row["prefix"])
            else:
                row["id"] = row["prefix"] + legacy.compute_args_hash(*row["args"])
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    splits = build_splits(rng, count)
    with (out_dir / "splits.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for row in splits:
            row["pieces"] = legacy.split_string_by_multi_markers(
                row["content"], row["markers"]
            )
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "seed": SEED,
        "ids": len(ids),
        "splits": len(splits),
        "python": f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}",
    }
    (out_dir / "helpers_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(ids)} ids and {len(splits)} splits to {out_dir}")


def main() -> int:
    import argparse

    from pyref import Legacy

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="tests/golden")
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()

    generate(Legacy(), Path(args.out), args.count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
