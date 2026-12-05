# Full RustRAG environment in Docker Compose

A single `compose.yml` brings up the application, both models, Qdrant,
PostgreSQL and the OpenAI-compatible gateway for external clients.

| Component | Container | Address |
|---|---|---|
| RustRAG (REST + WebUI) | `rustrag` | `http://127.0.0.1:18080` |
| Gemma 4 E4B (llama.cpp) | `rustrag-llm` | `http://127.0.0.1:18081/v1` |
| USER-bge-m3 (deepvk) | `rustrag-embed` | `http://127.0.0.1:18082/v1` |
| Qdrant | `rustrag-qdrant` | `http://127.0.0.1:6333` |
| PostgreSQL (graph) | `rustrag-postgres` | `127.0.0.1:55432` |
| OpenAI-compatible gateway | `rustrag-openai` | `http://127.0.0.1:18083/v1` |
| Reindex (profile `reindex`) | `rustrag-reindex` | `http://127.0.0.1:18084` |
| Graph UI (profile `graph`) | `rustrag-graph` | `http://127.0.0.1:18086` |

RustRAG reaches Qdrant at `http://qdrant:6333`, the graph at
`postgres://postgres:rustrag-pg@postgres:5432/rustrag`, and the models at
`http://llm:8080/v1` and `http://embed:8000/v1`.

## Start

```powershell
cd path\to\rustrag
docker compose -f deploy/compose.yml up -d --build
docker compose -f deploy/compose.yml ps
```

The first run builds `rustrag:0.66.0` from the release `.deb` and
`sdrag-frida-embed:latest`, and pulls the Qdrant, PostgreSQL and Python images.
The `.deb` checksum is pinned in `deploy/Dockerfile` and verified against the
release `SHA256SUMS`; override it with `RUSTRAG_DEB_SHA256` only for a local
build.

**The `rustrag` image is the release:** it is the `v0.66.0` tag, with none of the
changes after it, and `docker compose up --build` does not rebuild it from source.
For the source after the tag:

```powershell
docker compose -f deploy/compose.yml -f deploy/compose.source.yml up -d --build rustrag
```

`compose.source.yml` builds the service from `deploy/Dockerfile.reindex` into the
`rustrag:source` image (profile `release`, about 6 minutes; with
`$env:RUSTRAG_PROFILE = "fast"` no LTO, about 2 minutes). Right after a
release both builds are the same and report `rustrag 0.66.0`; once a change lands
after the tag, only what was built from `src` tells them apart.

A Qdrant collection written before the payload had a date window needs the
windows once (reads and writes payloads only; `gost`: 165,821 points in 208 s):

```powershell
docker run --rm --network rustrag_default -v rustrag_rustrag-workspaces:/data/workspaces `
  --entrypoint rustrag rustrag:source workspace sync-windows --workspace /data/workspaces/gost `
  --vector-url http://qdrant:6333 --vector-prefix rustrag `
  --graph-url postgres://postgres:rustrag-pg@postgres:5432/rustrag
```

## Clean data

Old workspaces were removed; the data of the old test `gost-qdrant` was not
migrated. There is one empty `gost` workspace, already marked with
`vector_store: qdrant` and `graph_store: postgres`:

```json
{
  "vector_store": "qdrant",
  "vector_collection": "rustrag_gost",
  "graph_store": "postgres",
  "graph_workspace": "gost"
}
```

It is ready for the full-corpus index. Qdrant and the graph are empty:

```powershell
curl.exe http://127.0.0.1:6333/collections
docker exec rustrag-postgres psql -U postgres -d rustrag -c "select count(*) from rustrag_graph_occurrence"
```

Volumes:

| Volume | Purpose |
|---|---|
| `rustrag_rustrag-workspaces` | file workspaces (external, survives `down -v`) |
| `rustrag_qdrant-data` | Qdrant |
| `rustrag_pg-data` | PostgreSQL (graph) |
| `rustrag-gemma`, `rustrag-user` | models (external) |

The default PostgreSQL password is `rustrag-pg`; override it with
`PG_PASSWORD` when starting compose.

## Indexing the full GOST corpus

The full corpus is 18,262 GOST standards and 1,758,721 pre-chunked chunks.
Indexing runs shard by shard, about 20,000 chunks each (87 workspaces
`gost_g000` … `gost_g086`), because RustRAG keeps chunks and the graph in
memory.

Important: **chunks are never rebuilt**. The driver reads JSONL files where
tables are already split row by row, including `rowspan`/`colspan`: every row
keeps its column paths and merged cells. The driver posts those chunks to
`/workspaces/{name}/chunks` with `"llm": true`; the LLM extracts entities and
relations from the exact table-row boundaries.

Pipeline:

```powershell
# 1. GOST standards from html/index.tsv + chunk counts
python gost_manifest.py

# 2. 87 balanced shards
python gost_plan.py

# 3. Split the JSONL into shards (byte for byte, no re-chunking)
python gost_split_chunks.py

# 4. Run indexing (requires rustrag-reindex on :18084)
python gost_full_graph.py
```

The driver is resumable: `gost_full_state.jsonl` stores processed `uid`s and
`gost_full_shards_done.json` stores finished shards. Errors go to
`gost_full_failures.jsonl`; the next run retries them.

State and log files:

| File | Purpose |
|---|---|
| `gost_manifest.jsonl` | GOST standards, their chunks and metadata |
| `gost_full_shards.json` | shard layout |
| `gost_shard_map.json` | `uid → shard` |
| `gost_full_chunks/*.jsonl` | exact chunks per shard |
| `gost_full_state.jsonl` | processed documents |
| `gost_full_shards_done.json` | completed shards |
| `gost_full_index.log` | indexing log |

Progress:

```powershell
python gost_status.py
```

The script reports documents, chunks, completed shards, errors, the number of
Qdrant points and graph entities/relations.

Checking a single shard:

```powershell
curl.exe http://127.0.0.1:18084/workspaces/gost_g000
curl.exe -X POST http://127.0.0.1:18084/query `
  -H "Content-Type: application/json" `
  -H "RUSTRAG-WORKSPACE: gost_g000" `
  --data-binary "@$PWD\query.json"
```

The sharded index is not merged into one workspace: a query targets a specific
shard through `RUSTRAG-WORKSPACE`. Fan-out across all shards is a separate
task.

During bulk indexing, the main `rustrag` and `rustrag-reindex` must not write
to the same workspace: keep only `rustrag-reindex` running.

### Batching and saving

A large GOST (up to 12,000 chunks) is sent in batches of `--batch-chunks`
(1,500 by default) with a `/save` after every batch. A failure therefore costs
one batch instead of a multi-hour document, and the PostgreSQL transaction
stays small. A document is written to `gost_full_state.jsonl` only after a
successful save, so a failed document is processed again.

Each batch creates its own document record with the same `source` (the GOST
HTML path), so the `documents` counter in a shard is larger than the number of
GOST standards, while citations still point to the same file.

### PostgreSQL settings for a large graph

The graph is stored in three tables (`rustrag_graph_entity`,
`rustrag_graph_occurrence`, `rustrag_graph_relation`) with indexes on
`(workspace, key)`, `(workspace, name)`, `(workspace, src|tgt)` and
`(workspace, ord)`:

- saves run in batches of 2,000 rows inside one transaction, without giant
  requests — the Neo4j timeouts on large documents no longer occur;
- 30 million occurrence rows and tens of millions of relations are a normal
  size for PostgreSQL; memory is bounded by the page cache, not the graph size;
- the backend is selected by the `--graph-url` scheme: `postgres://…` for
  PostgreSQL, `http://…` for Neo4j. The marker in `meta.json` is
  `graph_store`.

## Queries

WebUI: `http://127.0.0.1:18080/` (or `/webui/`).

`/query` API:

```powershell
$body = @{
  query  = "What applies to steel under GOST 5949-75?"
  mode   = "mix"
  # Budget for the 16k Gemma window; lower it for larger graphs.
  max_total_tokens    = 6000
  max_entity_tokens   = 1500
  max_relation_tokens = 2500
} | ConvertTo-Json -Compress
[IO.File]::WriteAllText("$PWD\query.json", $body, (New-Object Text.UTF8Encoding($false)))
curl.exe -s -X POST http://127.0.0.1:18080/query `
  -H "Content-Type: application/json" `
  -H "RUSTRAG-WORKSPACE: gost" --data-binary "@$PWD\query.json"
```

The scoped endpoint `/workspaces/{name}/query` returns only the retrieval
result (`bm25`, `retrieval`, `context`) without generating an answer.

## External application with the OpenAI API

RustRAG does not serve `/v1/chat/completions` itself; the `rustrag-openai`
gateway does.

| Field | Value |
|---|---|
| Base URL | `http://<host>:18083/v1` |
| API key | the value of `BRIDGE_API_KEY` (required: the gateway does not start without it; send `Authorization: Bearer <key>` or `api-key`) |
| Model | `rustrag` (workspace `gost`), `rustrag:<workspace>` or a workspace name |

```powershell
$body = @{
  model    = "rustrag:gost"
  messages = @(@{ role = "user"; content = "What applies to steel under GOST 5949-75?" })
} | ConvertTo-Json -Compress
[IO.File]::WriteAllText("$PWD\openai.json", $body, (New-Object Text.UTF8Encoding($false)))
curl.exe -s -X POST http://127.0.0.1:18083/v1/chat/completions `
  -H "Authorization: Bearer $env:BRIDGE_API_KEY" `
  -H "Content-Type: application/json" --data-binary "@$PWD\openai.json"
```

The gateway supports stream and non-stream responses, `/v1/models`,
`/v1/models/{id}` and the legacy `/v1/completions`. Limits: only the last
`user` message is used; history and `system` do not affect retrieval;
tools/vision/embeddings are not supported.

If an application speaks the Ollama protocol, the gateway is not needed:
`http://<host>:18080`, model `gemma-4-e4b`, endpoint `/api/chat`.

## Verification

```powershell
powershell -ExecutionPolicy Bypass -File deploy\smoke.ps1
```

The smoke test checks Qdrant, PostgreSQL, the LLM, USER-bge-m3, RustRAG and the
OpenAI gateway. It does not require indexed documents. `BRIDGE_API_KEY` must be
set in the environment (the gateway requires a key).

Before resuming indexing run `deploy\smoke-reindex.ps1` (needs the `reindex`
profile): it indexes three chunks into the test workspace `gost_smoke` through
the LLM and scans the `rustrag-llm` log for slot context overflow.

The ports of `rustrag` (18080), the gateway (18083), `rustrag-reindex` (18084)
and the graph service (18086) are published on `127.0.0.1` only; reach them from
another machine through a tunnel or a proxy.

Authentication of `rustrag` is off by default. To turn it on, set
`RUSTRAG_API_TOKEN` (16 characters or more) or `RUSTRAG_API_TOKEN_FILE` (a mounted
secret file) in `.env`; the compose file passes both to `rustrag` and to the
gateway, which then sends the token. Without a token `/settings` and
`/admin/users` answer 403. A browser page of another origin can call the API only
when it is listed in `RUSTRAG_CORS_ORIGINS`.

## Settings page and restart

`/admin`, tab `Сервер`, edits everything the server takes from the arguments and the
environment (see the main README). The compose services run with
`RUSTRAG_RESTART_SUPERVISED=1` and `restart: unless-stopped`, so **Restart** on that page
stops the server and Docker starts it again with the stored values. They live in
`/data/workspaces/.rustrag/server.json` of the `rustrag-workspaces` volume; to start without
them add `RUSTRAG_IGNORE_STORED_SETTINGS=1` to the service. Arguments that compose passes
(`command:`) are shown with the source "argument" and a stored value replaces them, so after
a change on the page the compose file no longer says what the server runs with.

## Token authorization of the production server

By default `rustrag` is open. `deploy/compose.auth.yml` turns the token on for it (and for the
OpenAI gateway and the graph page): the token is a file, `deploy/secrets/api-token`, mounted
read-only, so it is not in the environment of the container.

```powershell
powershell -File deploy\auth-init.ps1        # writes deploy\secrets\api-token (not in git)
docker compose -f deploy/compose.yml -f deploy/compose.source.yml -f deploy/compose.auth.yml up -d --no-deps --force-recreate rustrag
```

Every later `up` of these services must name the same three files, or the service starts open
again. Without a token `/health`, `/auth-status`, `/login`, the pages and their assets stay
public; everything else answers 401. In the browser <http://127.0.0.1:18080/> opens the sign-in
page: leave the name empty and put the token in the password field (or sign in with an account
made on `/admin`, which only a token session can open the first time). Scripts send
`Authorization: Bearer <token>` or `X-API-Key: <token>`; `tools/gost_merge.py --reload` and the
gateway read `RUSTRAG_API_TOKEN_FILE` the same way. To rotate: `auth-init.ps1 -Force` and
recreate the services; every open session ends. `rustrag-reindex` (127.0.0.1:18084) stays
open: the indexing driver has no token.

## LDAP / Active Directory sign-in (test directory)

The `ldap` profile starts an OpenLDAP server and a second RustRAG that signs in through it.
Nothing is written to git: `init.ps1` makes random passwords, a CA and a server certificate
in `deploy/ldap/.generated/`.

```powershell
powershell -File deploy\ldap\init.ps1
docker compose -f deploy/compose.yml --profile ldap up -d --build openldap rustrag-ldap
```

The sign-in page is <http://127.0.0.1:18088/>, the directory is `ldap://127.0.0.1:18389`
(`ldaps` on 18636, base `dc=rustrag,dc=test`). Accounts (passwords are the files of the
same names in `.generated/`): `alice` in `rustrag-admins` (admin), `bob` and `Dave.Smith` in
`rustrag-readers` (viewers), `carol` in no group (refused). The service account is
`cn=rustrag-bind,dc=rustrag,dc=test`. Groups are read both from `memberOf` and by a search.
Settings are the `RUSTRAG_LDAP_*` variables described in the main README. To use a directory
with the production `rustrag` service, set them in the environment of `docker compose`
(the service passes them through; an empty `RUSTRAG_LDAP_URL` keeps it off) together with
`RUSTRAG_API_TOKEN_FILE`.

## Maintenance

```powershell
docker compose -f deploy/compose.yml logs -f rustrag
docker compose -f deploy/compose.yml logs -f rustrag-postgres
docker compose -f deploy/compose.yml down          # workspaces are kept
docker compose -f deploy/compose.yml down -v       # removes qdrant/pg volumes
```

`down -v` does not remove `rustrag_rustrag-workspaces` — it is an external
volume. To wipe the workspaces as well:

```powershell
docker run --rm -v rustrag_rustrag-workspaces:/w alpine sh -c "rm -rf /w/*"
```

The old test volume `gost_qdrant_data` (≈88 GB) is no longer used. Remove it
explicitly:

```powershell
docker volume rm gost_qdrant_data
```

## Graph

The `graph` profile opens the WebUI on the PostgreSQL graph of the `gost`
workspace:

```powershell
docker compose -f deploy/compose.yml --profile graph up -d
```

`http://127.0.0.1:18086`.
