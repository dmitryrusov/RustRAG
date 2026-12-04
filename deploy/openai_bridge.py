"""OpenAI-compatible bridge for RustRAG.

RustRAG speaks LightRAG (`/query`, `/query/stream`) and Ollama (`/api/chat`),
but not the OpenAI Chat Completions API. This process exposes the small
OpenAI surface that desktop clients and SDKs expect and translates it to
RustRAG's `/query`:

    POST /v1/chat/completions   OpenAI chat -> RustRAG RAG answer
    POST /v1/completions        legacy text completion -> RAG answer
    GET  /v1/models             model list (RustRAG + workspaces)
    GET  /health                bridge and RustRAG health

Only the last `user` message is used as the retrieval query. RustRAG answers a
RAG question with system+user and deliberately ignores client history, so
multi-turn context is not forwarded. `tools`, `response_format` and images are
not supported (image parts are dropped, text parts are kept).

Configuration (environment):
    RUSTRAG_URL                  default http://rustrag:8080
    RUSTRAG_WORKSPACE            default workspace (gost)
    BRIDGE_MODEL                 model id advertised by /v1/models (rustrag)
    BRIDGE_API_KEY               required bearer token; the bridge refuses to start without it
    RUSTRAG_API_TOKEN            token of a RustRAG server with authentication (sent as X-API-Key)
    RUSTRAG_API_TOKEN_FILE       file whose first non-empty line is that token
    MAX_BODY_BYTES               request body limit (1 MiB)
    DEFAULT_MODE                 retrieval mode (unset: the /admin default of RustRAG)
    DEFAULT_TOP_K                candidates (unset: the /admin default of RustRAG)
    DEFAULT_CHUNK_TOP_K          chunk candidates (unset: the /admin default of RustRAG)
    DEFAULT_MAX_TOTAL_TOKENS     6000
    DEFAULT_MAX_ENTITY_TOKENS    1500
    DEFAULT_MAX_RELATION_TOKENS  2500
    UPSTREAM_TIMEOUT             600 seconds

The workspace can be selected per request by:
  * header `RUSTRAG-WORKSPACE: <name>` (`LIGHTRAG-WORKSPACE` is accepted as an
    alias, `X-RustRAG-Workspace` too),
  * model id `rustrag:<workspace>` or `ws:<workspace>`,
  * model id equal to a workspace name (`gost`, `gost_metall_000`, ...).
"""

from __future__ import annotations

import hmac
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RUSTRAG_URL = os.environ.get("RUSTRAG_URL", "http://rustrag:8080").rstrip("/")
DEFAULT_WORKSPACE = os.environ.get("RUSTRAG_WORKSPACE", "gost")
BRIDGE_MODEL = os.environ.get("BRIDGE_MODEL", "rustrag")
BRIDGE_API_KEY = os.environ.get("BRIDGE_API_KEY", "")
UPSTREAM_TIMEOUT = float(os.environ.get("UPSTREAM_TIMEOUT", "600"))


def _upstream_token() -> str:
    token = os.environ.get("RUSTRAG_API_TOKEN", "").strip()
    if token:
        return token
    path = os.environ.get("RUSTRAG_API_TOKEN_FILE", "").strip()
    if not path:
        return ""
    with open(path, encoding="utf-8") as handle:
        return next((line.strip() for line in handle if line.strip()), "")


UPSTREAM_TOKEN = _upstream_token()


def upstream_headers(headers: dict) -> dict:
    """Add the RustRAG token to the headers of an upstream request."""
    if UPSTREAM_TOKEN:
        headers["X-API-Key"] = UPSTREAM_TOKEN
    return headers
MAX_BODY_BYTES = int(os.environ.get("MAX_BODY_BYTES", str(1024 * 1024)))

DEFAULT_QUERY = {
    "max_total_tokens": int(os.environ.get("DEFAULT_MAX_TOTAL_TOKENS", "6000")),
    "max_entity_tokens": int(os.environ.get("DEFAULT_MAX_ENTITY_TOKENS", "1500")),
    "max_relation_tokens": int(os.environ.get("DEFAULT_MAX_RELATION_TOKENS", "2500")),
}
# Mode and candidate counts are sent only when set, otherwise RustRAG applies the
# defaults of its /admin page.
for _key, _name, _cast in (
    ("mode", "DEFAULT_MODE", str),
    ("top_k", "DEFAULT_TOP_K", int),
    ("chunk_top_k", "DEFAULT_CHUNK_TOP_K", int),
):
    _value = os.environ.get(_name, "").strip()
    if _value:
        DEFAULT_QUERY[_key] = _cast(_value)

ALLOWED_OVERRIDES = {
    "mode",
    "top_k",
    "chunk_top_k",
    "max_total_tokens",
    "max_entity_tokens",
    "max_relation_tokens",
    "only_need_context",
    "fact_check",
    "hl_keywords",
    "ll_keywords",
}

_workspace_cache: tuple[float, list[str]] = (0.0, [])
_WORKSPACE_TTL = 30.0


def http_json(url: str, payload: dict | None = None, timeout: float = 60) -> dict:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        url, data=data, headers=upstream_headers(headers), method="POST" if data else "GET"
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def known_workspaces() -> list[str]:
    global _workspace_cache
    now = time.time()
    cached_at, names = _workspace_cache
    if now - cached_at < _WORKSPACE_TTL and names:
        return names
    try:
        result = http_json(f"{RUSTRAG_URL}/workspaces", timeout=10)
        names = [item.get("name", "") for item in result if item.get("name")]
    except Exception:
        names = []
    _workspace_cache = (now, names)
    return names


def content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in (None, "text"):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def last_user_text(messages: list) -> str:
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        text = content_text(message.get("content"))
        if text.strip():
            return text.strip()
    return ""


def query_payload(text: str, body: dict) -> dict:
    payload = dict(DEFAULT_QUERY)
    payload["query"] = text
    for key in ALLOWED_OVERRIDES:
        if key in body:
            payload[key] = body[key]
    for container in ("rustrag", "extra_body"):
        extra = body.get(container)
        if isinstance(extra, dict):
            for key in ALLOWED_OVERRIDES:
                if key in extra:
                    payload[key] = extra[key]
    return payload


def resolve_workspace(handler, body: dict) -> str:
    header = (
        handler.headers.get("RUSTRAG-WORKSPACE")
        or handler.headers.get("LIGHTRAG-WORKSPACE")
        or handler.headers.get("X-RustRAG-Workspace")
    )
    if header:
        return header.strip()
    model = body.get("model") or ""
    if isinstance(model, str):
        if model.startswith("rustrag:"):
            return model.split(":", 1)[1].strip()
        if model.startswith("ws:"):
            return model.split(":", 1)[1].strip()
        if model in known_workspaces():
            return model
    return DEFAULT_WORKSPACE


def openai_error(message: str, status: int = 500, kind: str = "rustrag_error") -> dict:
    return {"error": {"message": message, "type": kind, "param": None, "code": status}}


class Handler(BaseHTTPRequestHandler):
    server_version = "RustRAGOpenAI/1.0"
    protocol_version = "HTTP/1.1"

    # ------------------------------------------------------------------ utils
    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _authorized(self) -> bool:
        value = self.headers.get("Authorization", "")
        if value.startswith("Bearer "):
            value = value[7:]
        if not value:
            value = self.headers.get("api-key", "")
        return hmac.compare_digest(value.encode("utf-8"), BRIDGE_API_KEY.encode("utf-8"))

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 <= length <= MAX_BODY_BYTES:
            # The body is not read, so the connection cannot be reused.
            self.close_connection = True
            raise ValueError(f"Content-Length must be between 0 and {MAX_BODY_BYTES} bytes")
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8") or "{}")

    def _json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # ----------------------------------------------------------------- routes
    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path == "/health":
            try:
                upstream = http_json(f"{RUSTRAG_URL}/health", timeout=10)
                self._json(200, {"status": "ok", "rustrag": upstream.get("status"), "workspace": DEFAULT_WORKSPACE})
            except Exception as error:  # noqa: BLE001
                self._json(503, {"status": "degraded", "error": str(error)})
            return
        if not self._authorized():
            self._json(401, openai_error("invalid API key", 401, "invalid_request_error"))
            return
        if path == "/v1/models":
            items = [
                {"id": BRIDGE_MODEL, "object": "model", "created": 0, "owned_by": "rustrag"},
                {"id": "gemma-4-e4b", "object": "model", "created": 0, "owned_by": "rustrag"},
            ]
            for name in known_workspaces():
                items.append(
                    {"id": f"rustrag:{name}", "object": "model", "created": 0, "owned_by": "rustrag"}
                )
            self._json(200, {"object": "list", "data": items})
            return
        if path.startswith("/v1/models/"):
            model = path[len("/v1/models/") :]
            self._json(200, {"id": model, "object": "model", "created": 0, "owned_by": "rustrag"})
            return
        self._json(404, openai_error("not found", 404, "not_found"))

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if not self._authorized():
            self._json(401, openai_error("invalid API key", 401, "invalid_request_error"))
            return
        try:
            body = self._body()
        except Exception as error:  # noqa: BLE001
            self._json(400, openai_error(f"invalid JSON body: {error}", 400, "invalid_request_error"))
            return
        try:
            if path == "/v1/chat/completions":
                self._chat(body)
            elif path == "/v1/completions":
                self._completion(body)
            else:
                self._json(404, openai_error("not found", 404, "not_found"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:2000]
            self._json(error.code if 400 <= error.code < 600 else 502,
                       openai_error(f"RustRAG HTTP {error.code}: {detail}", error.code, "upstream_error"))
        except Exception as error:  # noqa: BLE001
            self._json(502, openai_error(str(error), 502, "upstream_error"))

    # ------------------------------------------------------------- completion
    def _chat(self, body: dict) -> None:
        messages = body.get("messages") or []
        if not isinstance(messages, list):
            self._json(400, openai_error("messages must be an array", 400, "invalid_request_error"))
            return
        text = last_user_text(messages)
        if not text:
            self._json(400, openai_error("no user message with text content", 400, "invalid_request_error"))
            return
        workspace = resolve_workspace(self, body)
        payload = query_payload(text, body)
        model = body.get("model") or BRIDGE_MODEL
        if body.get("stream"):
            self._stream_chat(workspace, payload, model)
            return
        upstream = self._query(workspace, payload)
        answer = upstream.get("response") or ""
        self._json(
            200,
            {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": answer},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "rustrag": {
                    "workspace": workspace,
                    "llm_generated": upstream.get("llm_generated"),
                    "llm_error": upstream.get("llm_error"),
                    "citations": upstream.get("citations"),
                    "response_time": upstream.get("response_time"),
                },
            },
        )

    def _completion(self, body: dict) -> None:
        prompt = body.get("prompt") or ""
        if isinstance(prompt, list):
            prompt = "\n".join(str(item) for item in prompt)
        text = str(prompt).strip()
        if not text:
            self._json(400, openai_error("prompt must not be empty", 400, "invalid_request_error"))
            return
        workspace = resolve_workspace(self, body)
        payload = query_payload(text, body)
        model = body.get("model") or BRIDGE_MODEL
        if body.get("stream"):
            self._stream_completion(workspace, payload, model)
            return
        upstream = self._query(workspace, payload)
        self._json(
            200,
            {
                "id": f"cmpl-{uuid.uuid4().hex}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "text": upstream.get("response") or "",
                        "finish_reason": "stop",
                        "logprobs": None,
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "rustrag": {
                    "workspace": workspace,
                    "llm_generated": upstream.get("llm_generated"),
                    "llm_error": upstream.get("llm_error"),
                    "citations": upstream.get("citations"),
                },
            },
        )

    # --------------------------------------------------------------- upstream
    def _query(self, workspace: str, payload: dict) -> dict:
        request = urllib.request.Request(
            f"{RUSTRAG_URL}/query",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=upstream_headers(
                {
                    "Content-Type": "application/json",
                    "RUSTRAG-WORKSPACE": workspace,
                }
            ),
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=UPSTREAM_TIMEOUT) as response:
            return json.loads(response.read().decode("utf-8"))

    def _upstream_stream(self, workspace: str, payload: dict):
        request = urllib.request.Request(
            f"{RUSTRAG_URL}/query/stream",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=upstream_headers(
                {
                    "Content-Type": "application/json",
                    "Accept": "application/x-ndjson",
                    "RUSTRAG-WORKSPACE": workspace,
                }
            ),
            method="POST",
        )
        return urllib.request.urlopen(request, timeout=UPSTREAM_TIMEOUT)

    def _sse_start(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self._cors()
        self.end_headers()

    def _sse(self, payload: dict) -> None:
        self.wfile.write(("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8"))
        self.wfile.flush()

    def _stream_chat(self, workspace: str, payload: dict, model: str) -> None:
        self._sse_start()
        chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        def chunk(delta: dict, finish=None) -> dict:
            return {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }

        self._sse(chunk({"role": "assistant", "content": ""}))
        try:
            with self._upstream_stream(workspace, payload) as response:
                for raw in response:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line.decode("utf-8"))
                    except Exception:  # noqa: BLE001
                        continue
                    delta = event.get("response")
                    if isinstance(delta, str) and delta:
                        self._sse(chunk({"content": delta}))
        except Exception as error:  # noqa: BLE001
            self._sse(openai_error(str(error), 502, "upstream_error"))
        self._sse(chunk({}, "stop"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _stream_completion(self, workspace: str, payload: dict, model: str) -> None:
        self._sse_start()
        chunk_id = f"cmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        def chunk(text: str, finish=None) -> dict:
            return {
                "id": chunk_id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "text": text, "finish_reason": finish, "logprobs": None}],
            }

        try:
            with self._upstream_stream(workspace, payload) as response:
                for raw in response:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line.decode("utf-8"))
                    except Exception:  # noqa: BLE001
                        continue
                    delta = event.get("response")
                    if isinstance(delta, str) and delta:
                        self._sse(chunk(delta))
        except Exception as error:  # noqa: BLE001
            self._sse(openai_error(str(error), 502, "upstream_error"))
        self._sse(chunk("", "stop"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def main() -> None:
    if not BRIDGE_API_KEY:
        raise SystemExit("BRIDGE_API_KEY is required: the bridge does not serve without a key")
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(
        f"rustrag openai bridge: {RUSTRAG_URL} workspace={DEFAULT_WORKSPACE} "
        f"model={BRIDGE_MODEL} port={port}",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
