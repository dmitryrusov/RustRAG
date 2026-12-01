#!/usr/bin/env python3
"""Generate golden vectors for context fitting.

Calls the real ``operate._fit_kg_context_to_total_budget`` with the spec
tokenizer, the real reference-list helpers and a fixed system prompt equal to
``"{context_data}"`` so the Python budget is exactly "context + query fits in
max_total - reserved".

    RUSTRAG_PY_ROOT=/main PYTHONPATH=/w/harness python3 harness/gen_context.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from retrieval import Reference

SEED = 20261130


def words(rng: random.Random, count: int) -> str:
    alphabet = "абвгдежзийклмнопрстуфхцчшщ"
    return " ".join(
        "".join(rng.choice(alphabet) for _ in range(rng.randint(2, 9)))
        for _ in range(count)
    )


def make_case(ref: Reference, rng: random.Random) -> dict:
    entity_count = rng.randint(0, 5)
    entities = [
        {
            "entity": f"entity-{index}",
            "type": rng.choice(["Person", "Organization", "Law", "Concept"]),
            "description": words(rng, rng.randint(0, 8)),
        }
        for index in range(entity_count)
    ]
    relation_count = rng.randint(0, 5)
    relations = [
        {
            "entity1": f"entity-{rng.randint(0, 5)}",
            "entity2": f"entity-{rng.randint(0, 5)}",
            "description": words(rng, rng.randint(0, 8)),
        }
        for _ in range(relation_count)
    ]
    chunk_count = rng.randint(0, 6)
    paths = ["docs/a.md", "docs/b.md", "unknown_source", ""]
    chunks = [
        {
            "chunk_id": f"c{index}",
            "content": words(rng, rng.randint(1, 25)),
            "file_path": rng.choice(paths),
        }
        for index in range(chunk_count)
    ]
    query = words(rng, rng.randint(0, 6))
    max_total = rng.choice([80, 150, 250, 400, 700, 1200, 2500])
    reserved = rng.choice([0, 0, 10, 50])
    expected = ref.context(
        entities, relations, chunks, query, max_total, reserved
    )
    return {
        "entities": entities,
        "relations": relations,
        "chunks": chunks,
        "query": query,
        "max_total": max_total,
        "reserved": reserved,
        "expected": expected,
    }


def main() -> None:
    rng = random.Random(SEED)
    ref = Reference()
    rows = [make_case(ref, rng) for _ in range(90)]
    out = Path("tests/golden/context_fit.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{out}: {len(rows)} rows")


if __name__ == "__main__":
    main()
