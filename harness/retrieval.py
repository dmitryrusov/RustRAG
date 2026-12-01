#!/usr/bin/env python3
"""A/B reference for the retrieval selection core.

Loads the real reference helpers instead of restating them:

* ``utils.pick_by_weighted_polling``, ``utils.pick_by_vector_similarity`` and
  ``utils.truncate_list_by_token_size`` via AST extraction;
* ``operate._find_most_related_edges_from_entities``,
  ``operate._find_most_related_entities_from_relationships`` and the merge loop
  of ``operate._merge_all_chunks`` with a fake graph/storage.

``numpy`` is unavailable offline, so ``cosine_similarity`` is the same
straightforward formula used by the real helper; everything else is the real
code. The spec tokenizer comes from ``pyref.Legacy``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from types import SimpleNamespace

from pyref import Legacy, PY_ROOT, _exec_defs

logger = logging.getLogger("lightrag.retrieval")
logging.basicConfig(level=logging.ERROR)

KG_TEMPLATE = """
Knowledge Graph Data (Entity):

```json
{entities_str}
```

Knowledge Graph Data (Relationship):

```json
{relations_str}
```

Document Chunks (Each entry has a reference_id refer to the `Reference Document List`; the optional `content_headings` field gives the chunk's heading path within its source document, e.g. `Section 1 → Subsection 1.2`):

```json
{text_chunks_str}
```

Reference Document List (Each entry starts with a [reference_id] that corresponds to entries in the Document Chunks):

```
{reference_list_str}
```

"""


def cosine(v1, v2):
    if len(v1) != len(v2) or not v1:
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    denom = n1 * n2
    if denom == 0 or not math.isfinite(denom) or not math.isfinite(dot):
        return 0.0
    return float(dot / denom)


class FakeKV:
    def __init__(self, config=None):
        self.global_config = config or {}
        self.embedding_func = None


class FakeGraph:
    def __init__(self, nodes, edges):
        self.nodes = nodes
        self.edges = edges
        self.degree = {name: 0 for name in nodes}
        for src, tgt in edges:
            self.degree[src] = self.degree.get(src, 0) + 1
            self.degree[tgt] = self.degree.get(tgt, 0) + 1

    async def get_nodes_edges_batch(self, names):
        out = {}
        for name in names:
            incident = []
            for src, tgt in self.edges:
                if src == name:
                    incident.append((src, tgt))
                elif tgt == name:
                    incident.append((tgt, src))
            out[name] = incident
        return out

    async def get_edges_batch(self, pairs):
        out = {}
        for pair in pairs:
            key = (pair["src"], pair["tgt"])
            if key in self.edges:
                out[key] = dict(self.edges[key])
        return out

    async def edge_degrees_batch(self, pairs):
        return {
            (src, tgt): self.degree.get(src, 0) + self.degree.get(tgt, 0)
            for src, tgt in pairs
        }

    async def get_nodes_batch(self, names):
        return {name: dict(self.nodes[name]) for name in names if name in self.nodes}


class FakeChunksVdb:
    def __init__(self, vectors):
        self.vectors = vectors

    async def get_vectors_by_ids(self, ids):
        return {cid: self.vectors[cid] for cid in ids if cid in self.vectors}


class Reference:
    def __init__(self) -> None:
        self.legacy = Legacy()
        self.spec = self.legacy.tokenizer("spec")

        utils_ns = self.legacy.utils.__dict__
        _exec_defs(
            PY_ROOT / "lightrag" / "utils.py",
            {
                "pick_by_weighted_polling",
                "pick_by_vector_similarity",
                "truncate_list_by_token_size",
                "_rendered_prefix_item_count",
            },
            utils_ns,
        )
        utils_ns["cosine_similarity"] = cosine
        utils_ns["logger"] = logger

        self.operate = {
            "asyncio": asyncio,
            "logger": logger,
            "json": json,
            "PROMPTS": {
                "kg_query_context": KG_TEMPLATE,
                "rag_response": "{context_data}",
            },
            "resolve_user_prompt": lambda *_args, **_kwargs: SimpleNamespace(slot=""),
        }
        _exec_defs(
            PY_ROOT / "lightrag" / "operate.py",
            {
                "_find_most_related_edges_from_entities",
                "_find_most_related_entities_from_relationships",
                "_merge_all_chunks",
                "_attach_content_headings",
                "_fit_kg_context_to_total_budget",
            },
            self.operate,
        )
        _exec_defs(
            PY_ROOT / "lightrag" / "utils.py",
            {
                "generate_reference_list_from_chunks",
                "render_chunks_context_text",
            },
            self.operate,
        )

    def weighted(self, groups, maximum, minimum):
        payload = [{"sorted_chunks": list(group)} for group in groups]
        return self.legacy.utils.__dict__["pick_by_weighted_polling"](
            payload, maximum, minimum
        )

    def vector(self, groups, num, query, vectors):
        payload = [{"sorted_chunks": list(group)} for group in groups]
        result = asyncio.run(
            self.legacy.utils.__dict__["pick_by_vector_similarity"](
                query="query",
                text_chunks_storage=FakeKV(),
                chunks_vdb=FakeChunksVdb(vectors),
                num_of_chunks=num,
                entity_info=payload,
                embedding_func=None,
                query_embedding=query,
            )
        )
        return result

    def edges(self, nodes, edges, names):
        graph = FakeGraph(nodes, edges)
        rows = asyncio.run(
            self.operate["_find_most_related_edges_from_entities"](
                [{"entity_name": name} for name in names],
                type("QP", (), {"top_k": 40})(),
                graph,
            )
        )
        return [
            {
                "src": row["src_tgt"][0],
                "tgt": row["src_tgt"][1],
                "rank": row["rank"],
                "weight": row.get("weight", 1.0),
            }
            for row in rows
        ]

    def entities(self, nodes, edges, relations):
        graph = FakeGraph(nodes, edges)
        rows = asyncio.run(
            self.operate["_find_most_related_entities_from_relationships"](
                relations,
                type("QP", (), {"top_k": 40})(),
                graph,
            )
        )
        return [row["entity_name"] for row in rows]

    def merge(self, vector, entity, relation):
        self.operate["_find_related_text_unit_from_entities"] = _constant(entity)
        self.operate["_find_related_text_unit_from_relations"] = _constant(relation)
        self.operate["_attach_content_headings"] = _noop
        rows = asyncio.run(
            self.operate["_merge_all_chunks"](
                filtered_entities=[{"entity_name": "e"}],
                filtered_relations=[{"src_tgt": ("a", "b")}],
                vector_chunks=vector,
                query="query",
                knowledge_graph_inst=FakeGraph({}, {}),
                text_chunks_db=FakeKV(),
                query_param=type("QP", (), {})(),
                chunks_vdb=None,
                chunk_tracking={},
            )
        )
        return [row["chunk_id"] for row in rows]

    def truncate(self, items, separator, maximum):
        return self.legacy.utils.__dict__["truncate_list_by_token_size"](
            list(items),
            lambda item: item,
            separator,
            maximum,
            self.spec,
        )

    def context(self, entities, relations, chunks, query, max_total, reserved):
        query_param = SimpleNamespace(
            max_total_tokens=max_total - reserved,
            response_type="Multiple Paragraphs",
            user_prompt=None,
            disable_user_prompt_prefix=False,
        )
        result = self.operate["_fit_kg_context_to_total_budget"](
            entities,
            relations,
            chunks,
            query,
            query_param,
            {"tokenizer": self.spec},
            "{context_data}",
        )
        if result is None:
            return None
        selected_entities, selected_relations, selected_chunks, context, references = result
        return {
            "entities": selected_entities,
            "relations": selected_relations,
            "chunks": selected_chunks,
            "references": references,
            "context": context,
        }


def _constant(value):
    async def fake(*_args, **_kwargs):
        return [dict(row) for row in value]

    return fake


async def _noop(*_args, **_kwargs):
    return None


if __name__ == "__main__":
    ref = Reference()
    print(json.dumps({"weighted": ref.weighted([["a", "b"], ["c"]], 2, 1)}))
