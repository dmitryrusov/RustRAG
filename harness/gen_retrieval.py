#!/usr/bin/env python3
"""Generate golden vectors for the retrieval selection core.

Run in the container (needs the real reference sources and the spec tokenizer)::

    RUSTRAG_PY_ROOT=/main PYTHONPATH=/w/harness python3 harness/gen_retrieval.py

The generated files pin:

* ``pick_by_weighted_polling`` (quota gradient, redistribution, Python round),
* ``pick_by_vector_similarity`` (stable ordering and the missing-vector abort),
* ``_find_most_related_edges_from_entities`` (dedup, rank, weight sort),
* ``_find_most_related_entities_from_relationships`` (first-mention order),
* the round-robin merge of ``_merge_all_chunks``,
* ``truncate_list_by_token_size`` with the spec tokenizer.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from retrieval import Reference

SEED = 20261129


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{path}: {len(rows)} rows")


def weighted_cases(ref: Reference, rng: random.Random, count: int) -> list[dict]:
    rows = []
    for _ in range(count):
        group_count = rng.randint(1, 6)
        maximum = rng.randint(0, 6)
        minimum = rng.randint(0, maximum)
        groups = []
        for group_index in range(group_count):
            length = rng.randint(0, 6)
            groups.append([f"g{group_index}_{item}" for item in range(length)])
        rows.append(
            {
                "groups": groups,
                "max": maximum,
                "min": minimum,
                "expected": ref.weighted(groups, maximum, minimum),
            }
        )
    return rows


def vector_cases(ref: Reference, rng: random.Random, count: int) -> list[dict]:
    rows = []
    for _ in range(count):
        group_count = rng.randint(1, 4)
        ids = []
        groups = []
        for group_index in range(group_count):
            length = rng.randint(1, 4)
            group = [f"v{group_index}_{item}" for item in range(length)]
            groups.append(group)
            ids.extend(group)
        ids = list(dict.fromkeys(ids))
        vectors = {
            chunk_id: [round(rng.uniform(-1.0, 1.0), 6) for _ in range(3)]
            for chunk_id in ids
        }
        if rng.random() < 0.1 and len(ids) > 1:
            # Exercise the "missing vector means abort" path.
            del vectors[ids[-1]]
        query = [round(rng.uniform(-1.0, 1.0), 6) for _ in range(3)]
        num = rng.randint(0, 6)
        rows.append(
            {
                "groups": groups,
                "num": num,
                "query": query,
                "vectors": vectors,
                "expected": ref.vector(groups, num, query, vectors),
            }
        )
    return rows


def graph_cases(ref: Reference, rng: random.Random, count: int) -> list[dict]:
    rows = []
    for _ in range(count):
        node_count = rng.randint(3, 8)
        nodes = {f"n{index}": {"description": f"node {index}"} for index in range(node_count)}
        names = list(nodes)
        pairs = []
        for left in range(node_count):
            for right in range(left + 1, node_count):
                if rng.random() < 0.35:
                    pairs.append((left, right))
        if not pairs:
            pairs.append((0, 1))
        edges = {}
        for left, right in pairs:
            key = (names[left], names[right])
            assert key == tuple(sorted(key))
            edges[key] = {
                "description": f"{key[0]}-{key[1]}",
                "weight": round(rng.uniform(0.5, 5.0), 3),
                "source_id": f"chunk_{left}_{right}",
            }
        seed_names = rng.sample(names, k=rng.randint(1, min(4, len(names))))
        rows.append(
            {
                "nodes": list(nodes),
                "edges": [
                    {"src": src, "tgt": tgt, "weight": data["weight"]}
                    for (src, tgt), data in edges.items()
                ],
                "names": seed_names,
                "expected": ref.edges(nodes, edges, seed_names),
            }
        )
    return rows


def entity_cases(ref: Reference, rng: random.Random, count: int) -> list[dict]:
    rows = []
    for _ in range(count):
        node_count = rng.randint(2, 7)
        names = [f"n{index}" for index in range(node_count)]
        nodes = {name: {"description": name} for name in names}
        edges = {}
        relations = []
        for _ in range(rng.randint(1, 6)):
            left, right = rng.sample(range(node_count), 2)
            src, tgt = names[left], names[right]
            key = tuple(sorted((src, tgt)))
            edges[key] = {"weight": 1.0, "source_id": "c"}
            relations.append({"src_id": src, "tgt_id": tgt})
        rows.append(
            {
                "nodes": names,
                "edges": [
                    {"src": src, "tgt": tgt, "weight": data["weight"]}
                    for (src, tgt), data in edges.items()
                ],
                "relations": relations,
                "expected": ref.entities(nodes, edges, relations),
            }
        )
    return rows


def merge_cases(ref: Reference, rng: random.Random, count: int) -> list[dict]:
    rows = []
    for _ in range(count):
        def chunks(prefix: str, maximum: int) -> list[dict]:
            ids = [f"{prefix}{rng.randint(0, 5)}" for _ in range(rng.randint(0, maximum))]
            return [
                {"chunk_id": chunk_id, "content": f"content-{chunk_id}", "file_path": "f"}
                for chunk_id in ids
            ]

        vector = chunks("v", 4)
        entity = chunks("e", 4)
        relation = chunks("r", 4)
        rows.append(
            {
                "vector": vector,
                "entity": entity,
                "relation": relation,
                "expected": ref.merge(vector, entity, relation),
            }
        )
    return rows


def truncate_cases(ref: Reference, rng: random.Random, count: int) -> list[dict]:
    rows = []
    for _ in range(count):
        item_count = rng.randint(1, 8)
        alphabet = "абвгдеж зийклмнопрстуфхцчшщ"
        items = [
            "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 18)))
            for _ in range(item_count)
        ]
        separator = rng.choice(["\n", "", " ", "|"])
        maximum = rng.randint(1, 80)
        rows.append(
            {
                "items": items,
                "separator": separator,
                "max": maximum,
                "expected": ref.truncate(items, separator, maximum),
            }
        )
    return rows


def main() -> None:
    rng = random.Random(SEED)
    ref = Reference()
    out = Path("tests/golden")
    datasets = {
        "retrieval_weighted.jsonl": weighted_cases(ref, rng, 120),
        "retrieval_vector.jsonl": vector_cases(ref, rng, 80),
        "retrieval_graph.jsonl": graph_cases(ref, rng, 80),
        "retrieval_entities.jsonl": entity_cases(ref, rng, 80),
        "retrieval_merge.jsonl": merge_cases(ref, rng, 80),
        "retrieval_truncate.jsonl": truncate_cases(ref, rng, 120),
    }
    for name, rows in datasets.items():
        write(out / name, rows)
    manifest = {name: len(rows) for name, rows in datasets.items()}
    (out / "retrieval_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
