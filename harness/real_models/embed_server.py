"""OpenAI-compatible embedding service for FRIDA-Embeddings-V2-2B.

The model is loaded once from MODEL_DIR (mounted from vendor/models/frida) and
serves POST /v1/embeddings. Pass "input_type": "query" for a search query;
documents are the default. Dense vectors are 2048-dimensional and normalized.
"""

import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

MODEL_DIR = os.environ.get("MODEL_DIR", "/models/frida")
BATCH = int(os.environ.get("BATCH", "8"))
DEVICE = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")

model: SentenceTransformer | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model
    model = SentenceTransformer(MODEL_DIR, device=DEVICE)
    yield


app = FastAPI(lifespan=lifespan)


class EmbeddingRequest(BaseModel):
    input: str | list[str]
    model: str | None = None
    input_type: str | None = None


@app.get("/health")
def health():
    return {"status": "ok" if model is not None else "loading"}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": "frida-v2-2b", "object": "model"}]}


@app.post("/v1/embeddings")
def embeddings(request: EmbeddingRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="model is still loading")
    texts = [request.input] if isinstance(request.input, str) else request.input
    if not texts:
        raise HTTPException(status_code=400, detail="input must not be empty")
    encode = model.encode_query if request.input_type == "query" else model.encode_document
    vectors = encode(texts, batch_size=BATCH, show_progress_bar=False)
    if hasattr(vectors, "tolist"):
        vectors = vectors.tolist()
    return {
        "object": "list",
        "model": request.model or "frida-v2-2b",
        "data": [
            {"object": "embedding", "index": index, "embedding": vector}
            for index, vector in enumerate(vectors)
        ],
        "usage": {"prompt_tokens": 0, "total_tokens": 0},
    }
