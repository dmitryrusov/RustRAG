#!/usr/bin/env python3
"""Golden vectors for JSON extraction record processing.

Expected values come from the real `_process_json_extraction_result` in
`lightrag/operate.py` (see `harness/extraction.py`). Payloads are passed already
parsed, which is exactly how the Rust port's entry point is shaped.

    python harness/gen_extraction.py --out tests/golden --count 200
"""

from __future__ import annotations

import json
from pathlib import Path

from extraction import ExtractionReference
from gen_golden import Rng

SEED = 0xE7AC_2026_1129

NAMES = [
    "Москва", "москвы", "ООО «Ромашка»", "Acme<br>Corp", "苹果 公司", "Ａpple",
    "Иванов И. И.", "  лишние пробелы  ", '"В кавычках"', "Ёлка", "a-b_c@d",
    "", "   ", "42", "4.2.1", "&amp; Co", "x" * 300, "я" * 300, "数" * 200,
    "名字" * 80,
]
TYPES = [
    "Person", "Organization", "Location", "Персона", "person, organization",
    "constructor", "__proto__", "Per/son", "Org(Type)", "", "  ", "Event",
]
DESCRIPTIONS = [
    "Компания &amp; партнёр.",
    "Строка один\nстрока два",
    "  ",
    "",
    "Описание с <br> тегом и “кавычками”.",
    "苹果 公司 описание",
    "x" * 400,
]
KEYWORDS = ["регистрация, офис", ["регистрация", "офис"], [], [None, "a"], "", "a，b"]


def entity_payload(rng: Rng) -> dict:
    entity = {}
    if rng.randint(0, 9) != 0:
        entity["name"] = rng.pick(NAMES)
    if rng.randint(0, 9) != 0:
        entity["type"] = rng.pick(TYPES)
    if rng.randint(0, 9) != 0:
        entity["description"] = rng.pick(DESCRIPTIONS)
    if rng.randint(0, 6) == 0:
        entity["name"] = rng.pick([123, True, None, ["Единственное"], ["a", "b"]])
    if rng.randint(0, 6) == 0:
        entity["type"] = rng.pick([["Person", "Org"], None, 7])
    return entity


def relation_payload(rng: Rng) -> dict:
    rel = {}
    if rng.randint(0, 9) != 0:
        rel["source"] = rng.pick(NAMES)
    if rng.randint(0, 9) != 0:
        rel["target"] = rng.pick(NAMES)
    if rng.randint(0, 9) != 0:
        rel["description"] = rng.pick(DESCRIPTIONS)
    if rng.randint(0, 3) == 0:
        rel["keywords"] = rng.pick(KEYWORDS)
    if rng.randint(0, 6) == 0:
        rel["source"] = rng.pick([["Единственное"], None, 9])
    return rel


CURATED_PAYLOADS = [
    {},
    {"entities": [], "relationships": []},
    {"entities": "not a list", "relationships": {}},
    {"entities": [{"name": "Москва", "type": "Location", "description": "Город."}]},
    {
        "entities": [
            {"name": "A", "type": "Person", "description": "d"},
            {"name": "A", "type": "Person", "description": "d2"},
        ],
        "relationships": [
            {"source": "A", "target": "A", "description": "self"},
            {"source": "A", "target": "B", "description": "ok"},
        ],
    },
    {"entities": [{"name": "x" * 300, "type": "Person", "description": "long"}]},
    {"entities": [{"name": "数" * 200, "type": "Person", "description": "cjk"}]},
    {"entities": [{"name": "A", "type": ["Person", "Org"], "description": "d"}]},
    {"entities": [{"name": ["A"], "type": "Person", "description": "d"}]},
    {"entities": [{"name": 42, "type": "Person", "description": "d"}]},
    {"entities": [{"name": "A", "type": "constructor", "description": "d"}]},
    {"entities": [{"name": "A", "type": "person, org", "description": "d"}]},
    {"entities": [{"name": "A", "type": "Per/son", "description": "d"}]},
    {"entities": [{"name": "A", "type": "Person", "description": ""}]},
    {"entities": [None, 5, "x", {"name": "A", "type": "Person", "description": "d"}]},
    {
        "relationships": [
            {"source": "A", "target": "B", "keywords": ["a", None, "b"], "description": "d"}
        ]
    },
    {"relationships": [{"source": "A", "target": "B", "description": "d", "keywords": "a，b"}]},
    {"relationships": [{"source": ["A"], "target": "B", "description": "d"}]},
]


def build_payloads(rng: Rng, count: int) -> list[dict]:
    payloads = list(CURATED_PAYLOADS)
    for _ in range(count):
        payload = {}
        if rng.randint(0, 5) != 0:
            payload["entities"] = [entity_payload(rng) for _ in range(rng.randint(0, 4))]
        if rng.randint(0, 5) != 0:
            payload["relationships"] = [relation_payload(rng) for _ in range(rng.randint(0, 4))]
        payloads.append(payload)
    return payloads


def serialize(nodes: dict, edges: dict) -> tuple[dict, list]:
    nodes_out = {name: records for name, records in nodes.items()}
    edges_out = [
        {"src": src, "tgt": tgt, "records": records}
        for (src, tgt), records in sorted(edges.items())
    ]
    return nodes_out, edges_out


def generate(reference: ExtractionReference, out_dir: Path, count: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = Rng(SEED)
    payloads = build_payloads(rng, count)

    rows = 0
    with (out_dir / "extraction.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for index, payload in enumerate(payloads):
            chunk_key = f"chunk-{index:04d}"
            timestamp = 1_700_000_000 + index
            file_path = "doc.md" if index % 3 else "sub/doc.md"
            nodes, edges = reference.process(payload, chunk_key, timestamp, file_path)
            nodes_out, edges_out = serialize(nodes, edges)
            row = {
                "parsed": payload,
                "chunk_key": chunk_key,
                "timestamp": timestamp,
                "file_path": file_path,
                "nodes": nodes_out,
                "edges": edges_out,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows += 1

    manifest = {
        "seed": SEED,
        "rows": rows,
        "python": f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}",
    }
    (out_dir / "extraction_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {rows} extraction vectors to {out_dir}")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="tests/golden")
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()

    generate(ExtractionReference(), Path(args.out), args.count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
