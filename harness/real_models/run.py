#!/usr/bin/env python3
"""End-to-end smoke test against real local models.

Requires the compose stack (Gemma 4 E4B on llama.cpp and FRIDA embeddings) and
a release build of rustrag. The script starts `rustrag serve`, indexes a tiny legal
corpus, embeds the chunks with FRIDA, queries with a FRIDA query vector, then
asks Gemma through the WebUI-compatible endpoint with the optional fact-check.

Run from the repository root:

    docker compose -f harness/real_models/compose.yml up -d
    python harness/real_models/run.py
"""

import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "vendor" / "models"
WORK = ROOT / "vendor" / "real_models_ws"
LLM = os.environ.get("RUSTRAG_REAL_LLM", "http://127.0.0.1:18081/v1")
EMBED = os.environ.get("RUSTRAG_REAL_EMBED", "http://127.0.0.1:18082/v1")
EMBED_ROOT = EMBED.removesuffix("/v1")
API = os.environ.get("RUSTRAG_REAL_API", "http://127.0.0.1:18080")
MODEL = os.environ.get("RUSTRAG_REAL_LLM_MODEL", "gemma-4-e4b")

DOCS = [
    {
        "source": "docs/rent-2024.txt",
        "text": "Арендатор обязан своевременно вносить арендную плату за пользование имуществом.",
        "metadata": {"work": "аренда", "edition": "2024-01-01"},
    },
    {
        "source": "docs/rent-2024-06.txt",
        "text": "Арендодатель вправе расторгнуть договор при просрочке арендной платы более двух раз.",
        "metadata": {"work": "аренда", "edition": "2024-06-01"},
    },
    {
        "source": "docs/cats.txt",
        "text": "Кошки спят на подоконнике и не участвуют в договоре аренды.",
        "metadata": {"work": "прочее"},
    },
]


def http(method: str, url: str, body=None, timeout: float = 120.0):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    request = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        request.add_header("content-type", "application/json")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read()
    return json.loads(payload) if payload else None


def wait_for(url: str, timeout: float = 180.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            http("GET", url, timeout=5)
            return
        except Exception:
            time.sleep(2)
    raise SystemExit(f"timed out waiting for {url}")


def embed(texts, input_type="document"):
    body = {"input": texts, "input_type": input_type}
    return [item["embedding"] for item in http("POST", EMBED + "/embeddings", body, 300)["data"]]


def cosine(left, right):
    dot = sum(a * b for a, b in zip(left, right))
    return dot / (math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right)))


def main() -> int:
    binary = ROOT / "target" / "release" / ("rustrag.exe" if os.name == "nt" else "rustrag")
    if not binary.exists():
        raise SystemExit(f"missing {binary}; run cargo build --release")
    if not (MODELS / "gemma-4-E4B-it-Q4_K_M.gguf").exists():
        raise SystemExit(f"missing Gemma GGUF under {MODELS}")
    if not (MODELS / "frida" / "model.safetensors").exists():
        raise SystemExit(f"missing FRIDA snapshot under {MODELS / 'frida'}")

    wait_for(LLM + "/models")
    wait_for(EMBED_ROOT + "/health")

    # The embedding model itself: a related sentence must score higher.
    query = "Какая обязанность у арендатора по оплате?"
    related = "Арендатор обязан своевременно вносить арендную плату."
    unrelated = "Кошки спят на подоконнике."
    qv = embed([query], "query")[0]
    rv, uv = embed([related, unrelated])
    margin = cosine(qv, rv) - cosine(qv, uv)
    if margin <= 0.05:
        raise SystemExit(f"FRIDA ranking is weak: related-unrelated={margin:.3f}")

    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    log = open(WORK.parent / "real_models_serve.log", "wb")
    serve = subprocess.Popen(
        [
            str(binary),
            "serve",
            "--root",
            str(WORK),
            "--addr",
            "127.0.0.1:18080",
            "--compat-workspace",
            "legal",
            "--llm-base-url",
            LLM,
            "--llm-model",
            MODEL,
            "--llm-concurrency",
            "1",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        wait_for(API + "/health")
        http("POST", API + "/workspaces/legal", {})
        for doc in DOCS:
            body = dict(doc, size=120, overlap=20)
            http("POST", API + "/workspaces/legal/index", body)
        chunks = []
        with open(WORK / "legal" / "chunks.jsonl", encoding="utf-8") as handle:
            for line in handle:
                chunks.append(json.loads(line))
        if len(chunks) != 3:
            raise SystemExit(f"expected 3 chunks, got {len(chunks)}")

        vectors = embed([chunk["content"] for chunk in chunks])
        http(
            "POST",
            API + "/workspaces/legal/records",
            {
                "entities": [],
                "relations": [],
                "vectors": [
                    {"kind": "chunk", "id": chunk["id"], "vector": vector}
                    for chunk, vector in zip(chunks, vectors)
                ],
            },
        )

        target = next(chunk for chunk in chunks if "вносить арендную плату" in chunk["content"])
        closed = next(chunk for chunk in chunks if "расторгнуть договор" in chunk["content"])
        query_vector = embed(["кто обязан вносить арендную плату"], "query")[0]
        result = http(
            "POST",
            API + "/workspaces/legal/query",
            {
                "query": "кто обязан вносить арендную плату",
                "as_of": "2024-03-01",
                "mode": "naive",
                "top_k": 10,
                "chunk_top_k": 5,
                "include_context": True,
                "query_vector": query_vector,
                "low_vector": query_vector,
                "high_vector": query_vector,
            },
            300,
        )
        retrieved = [chunk["chunk_id"] for chunk in result["retrieval"]["chunks"]]
        if target["id"] not in retrieved:
            raise SystemExit(f"FRIDA retrieval missed the target: {retrieved}")
        if closed["id"] in retrieved:
            raise SystemExit(f"FRIDA retrieval returned a superseded edition: {retrieved}")

        answer = http(
            "POST",
            API + "/query",
            {
                "query": "что вправе сделать арендодатель при просрочке арендной платы?",
                "mode": "mix",
                "fact_check": True,
            },
            600,
        )
        if not answer.get("llm_generated"):
            raise SystemExit(f"Gemma did not generate: {answer}")
        if not answer.get("response", "").strip():
            raise SystemExit("Gemma returned an empty answer")
        if not answer.get("citations", {}).get("verified"):
            raise SystemExit(f"Gemma answer has no valid citations: {answer}")
        if answer.get("fact_check") is None:
            raise SystemExit("fact_check was requested but missing")

        print(
            json.dumps(
                {
                    "frida_dimensions": len(qv),
                    "frida_margin": round(margin, 4),
                    "retrieved": retrieved,
                    "llm_response": answer["response"][:400],
                    "citations": answer["citations"],
                    "fact_check": answer["fact_check"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    finally:
        serve.terminate()
        try:
            serve.wait(timeout=10)
        except subprocess.TimeoutExpired:
            serve.kill()
        log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
