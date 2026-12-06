# RustRAG

**RustRAG** is a memory-safe Rust implementation of the [LightRAG](https://github.com/HKUDS/LightRAG)
ingestion and retrieval core. It turns documents into chunks, a knowledge graph and vector
records, then serves local, global, hybrid and mix queries from a single native binary.

RustRAG is built for teams that want the LightRAG data model and API shape without a Python
runtime, a large dependency tree or a multi-service deployment. The core is deterministic and
runs fully offline; LLM providers, embedding providers, rerankers, vision models and document
parsers are optional integrations that stay disabled until configured.

- **Single binary.** Chunking, indexing, retrieval, migration, the REST API and the WebUI ship
  as one executable per platform.
- **Safe by construction.** The crate uses `#![forbid(unsafe_code)]`; all text slicing goes
  through a character-indexed `Doc` type.
- **Compatible where it matters.** Chunk boundaries, token accounting, entity-name
  normalization, BM25 ids, retrieval selection and context rendering are verified against the
  Python implementation with golden files.
- **Storage you can start with.** A file-backed workspace works with no services. PostgreSQL,
  Qdrant and Neo4j are available when you need shared or larger storage.
- **Migration included.** Import an existing LightRAG deployment from its files, PostgreSQL,
  Qdrant, Neo4j or MongoDB stores, or import GraphRAG tables.

Current release: **0.66.0**.

---

## Table of contents

- [Why Rust](#why-rust)
- [Feature highlights](#feature-highlights)
- [Architecture](#architecture)
- [Installation](#installation)
- [Quick start](#quick-start)
- [CLI](#cli)
- [REST API and WebUI](#rest-api-and-webui)
- [Storage backends](#storage-backends)
- [Migration from LightRAG](#migration-from-lightrag)
- [Compatibility with LightRAG](#compatibility-with-lightrag)
- [Benchmarks](#benchmarks)
- [Detailed comparison with LightRAG](#detailed-comparison-with-lightrag)
- [Configuration](#configuration)
- [Testing and quality](#testing-and-quality)
- [Limitations and roadmap](#limitations-and-roadmap)
- [License and attribution](#license-and-attribution)

---

## Why Rust

LightRAG's ingestion path is CPU-bound: text normalization, token counting, recursive chunking,
JSON repair, BM25 statistics and graph assembly dominate indexing time. A Python implementation
spends a large part of that budget in the interpreter, in object allocation and in the boundary
between Python and native tokenizer libraries. Rust removes that overhead without changing the
observable data model.

The practical reasons for RustRAG are:

1. **Predictable throughput.** The chunking core processes 30-75 MiB/s per core with the
   deterministic tokenizer profile, and the full `cl100k_base` path is about 2.6x faster than
   the Python reference end to end. Performance does not depend on a warm interpreter or a
   specific Python build.
2. **Low and stable memory use.** A release build needs roughly 15 MB of RSS for the benchmark
   corpus. There is no garbage collector, no global interpreter lock and no per-request Python
   object graph.
3. **Memory safety without a runtime.** `#![forbid(unsafe_code)]` is enforced at crate level.
   Raw pointers, unchecked indexing and FFI cannot be introduced accidentally. The binary has
   no runtime dependency beyond the operating system.
4. **One artifact, simple operations.** `deb`, `rpm` and a portable Windows archive contain the
   same executable. There is no virtual environment, no `pip` resolution step and no Python
   version matrix in production.
5. **Deterministic behaviour.** Stable sorts, insertion-ordered graph adjacency, explicit
   ranking rules and golden-file tests make output reproducible across machines. That matters
   when retrieval results feed audits, regression suites or cached answers.
6. **A clean extension surface.** Optional providers are HTTP clients behind traits, not
   mandatory SDKs. An unconfigured binary is fully offline: the local rule extractor and
   feature-hashing embeddings always work, and every network surface is opt-in.

Rust is not a goal by itself. The goal is a small, auditable core with predictable cost, and
Rust is the shortest path to that property set for this workload.

---

## Feature highlights

### Ingestion

- Fixed-token (`F`) and recursive-character (`R`) chunking with source spans.
- Unicode normalization, display and lookup-key forms, entity-name normalization.
- A built-in `cl100k_base` BPE encoder with a `tiktoken`-compatible merge table.
- Sentence segmentation, Markdown heading chains and structural markers.
- Native DOCX parsing, Markdown table rewriting, inline image extraction.
- Optional Docling or MinerU sidecar for PDF parsing.
- Content-addressed image assets with optional vision-model descriptions.
- Deterministic rule-based entity/relation extraction and local feature-hashing embeddings.
- Optional LLM extraction through OpenAI-compatible, Ollama, Anthropic, Gemini, Azure or
  Bedrock endpoints, with bounded concurrency and per-chunk error reporting.

### Retrieval

- `local`, `global`, `hybrid`, `mix` and `naive` modes with keyword routing.
- Weighted-polling and vector-similarity chunk selection, round-robin merge.
- BM25 over lemmas and a domain keyword field, negation markers and optional bigrams.
- Date-window filtering for documents, chunks, entities, relations and assets.
- Context rendering with reference ids and a token-budget fitter.
- Optional reranker (Cohere, Jina, vLLM or a generic endpoint) with fail-open behaviour.
- Citation verification and an optional LLM fact-check judge.

### Serving

- Multi-workspace REST API and a scoped workspace API.
- LightRAG-compatible endpoints: `/documents/*`, `/query`, `/query/stream`, `/graphs`,
  `/graph/*`.
- Ollama-compatible `/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`, `/api/version`.
- Server-sent events and NDJSON streaming with client-disconnect cancellation.
- Embedded React WebUI served from memory, including document and graph management.
- Optional bearer-token authentication with an HS256 JWT login and HttpOnly cookie.

### Operations

- Atomic file-workspace commits using generation directories.
- PostgreSQL record storage with incremental, hash-based reconciliation.
- Qdrant vector storage and Neo4j graph storage with the same insertion order.
- One-way migration from LightRAG and GraphRAG stores.
- Deterministic micro-benchmarks, coverage and PGO scripts.
- Cross-platform CI for Linux and Windows.

---

## Architecture

RustRAG is a library plus one binary. The library exposes the pipeline as composable modules;
the binary wires them into CLI commands and an axum server. Storage is a workspace abstraction:
the same retrieval code runs over a file workspace, PostgreSQL, Qdrant vectors and a Neo4j
graph without branching on the backend.

```text
                    +-----------------------+
  files / upload -> | parse -> normalize     |
                    | -> chunk -> analyze    |
                    | -> extract -> embed    |
                    +-----------+-----------+
                                |
                     +----------v-----------+
                     |      workspace       |
                     | documents, chunks,   |
                     | entities, relations, |
                     | vectors, statuses    |
                     +----+-----------+-----+
                          |           |
             +------------v--+     +--v-------------+
             | record store  |     | vector / graph |
             | file or PG    |     | Qdrant / Neo4j |
             +---------------+     +----------------+
                          |
                     +----v------------------+
                     | retrieval + context   |
                     | local/global/hybrid   |
                     | mix/naive, date view  |
                     +----+------------------+
                          |
             +------------v-----------+
             | CLI, REST API, WebUI   |
             | optional LLM providers |
             +------------------------+
```

### Modules

| Module | Responsibility |
|---|---|
| `text` | Character-indexed `Doc` with Python-compatible offsets. |
| `normalize` | Unicode normalization, invisible characters, display and key forms. |
| `tokenizer` | Token counting, tokenizer profiles, safe split and truncate contracts. |
| `tiktoken` | `cl100k_base` BPE encoder compatible with the reference merge table. |
| `chunk` | Fixed-token windows with overlap and optional source spans. |
| `recursive` | Recursive character splitter and separator cascades. |
| `splitter` | Internal split, join and merge primitives shared by the recursive chunker. |
| `bm25` | BM25 over lemmas, keyword fields, negation and optional bigrams. |
| `legal` | Domain identifier extraction, aliases, validity windows and surname keys. |
| `edition` | Document front matter, edition windows and query-side thesaurus expansion. |
| `surname` | Surname heuristics and stable stem keys. |
| `entity` | Entity-name normalization and the extracted-info contract. |
| `extract` | LLM JSON output to entity and relation records, including repair paths. |
| `jsonfix` | Recovery of JSON objects from noisy model output. |
| `retrieval` | Keyword routing, graph traversal, candidate selection and merge. |
| `context` | Context rendering, reference list construction and budget fitting. |
| `store` | Workspace records, snapshots, file commits, PostgreSQL, Qdrant and Neo4j. |
| `parse` | Text, Markdown, DOCX, PDF sidecar, assets and external-image policy. |
| `pipeline` | Local extraction, feature-hashing embeddings and provider pipelines. |
| `llm` | Optional chat-completions client with streaming and provider adapters. |
| `embed` | Optional embedding providers and binding/dimension checks. |
| `rerank` | Optional reranker with fail-open ordering. |
| `vlm` | Optional vision-model descriptions for extracted assets. |
| `citations` | `[n]` range checks and lexical support hints. |
| `factcheck` | Optional LLM judge for cited sentence/chunk pairs. |
| `migrate` | LightRAG and GraphRAG importers for every supported source. |
| `api` | REST, compatibility layer, authentication, jobs and embedded WebUI. |
| `json` | Wire types shared by the CLI, the API and the parity harness. |
| `bench` | Deterministic micro-benchmark matrix. |

### Workspace model

A workspace contains documents, chunks, entities, relations, vectors, document statuses and an
optional answer cache. Every record carries an insertion order and a validity window. The
window is inherited from the owning document, and a query can open a dated view that filters
records before BM25 statistics, graph adjacency or vector snapshots are built.

The file backend commits a complete generation directory and then atomically replaces
`meta.json`. A crash before the replace leaves the previous generation in force. The
PostgreSQL, Qdrant and Neo4j backends reconcile by content hash: unchanged rows are not
rewritten, removed rows are deleted and changed rows are updated. PostgreSQL record writes are
transactional; Qdrant and Neo4j reconcile within their own request model and do not claim
cross-point atomicity.

---

## Installation

### From source

Requirements: Rust 1.85 or newer.

```bash
git clone <repository-url> RustRAG
cd RustRAG
cargo build --release --locked
./target/release/rustrag --version
```

The release profile uses fat LTO, one codegen unit and `panic = "abort"`.

Two importers are optional Cargo features, off by default: `migrate-mongodb`
(`rustrag migrate --format mongodb`) and `migrate-parquet` (GraphRAG tables stored as
Parquet). They pull heavy dependencies and, on some Windows machines, a build script an
antivirus engine blocks, so a plain `cargo build` and `cargo test` leave them out; without
them the command says how to rebuild, and GraphRAG CSV or JSON still import. The packages
below include both:

```bash
cargo build --release --locked --features migrate-mongodb,migrate-parquet
```

### Packages

The repository contains packaging scripts for the common deployment forms:

```bash
bash packaging/build-deb.sh       # dist/rustrag_<version>_<arch>.deb
bash packaging/build-rpm.sh       # dist/rustrag-<version>-1.<dist>.rpm
bash packaging/build-windows.sh   # dist/rustrag_<version>_windows_x64.zip
```

On a Windows host, `packaging/build-windows.ps1` produces and smoke-tests the portable archive.
Each archive contains the executable, the README, the license and the optional bundled data
assets. `packaging/sign.sh` (`sign.ps1` on Windows) writes `dist/SHA256SUMS` and signs it when a GPG
key is configured.

Release checks, in this order:

1. `packaging/build-windows.ps1` signs `rustrag.exe` with Authenticode (`packaging/sign-exe.ps1`,
   `signtool`) when a certificate is configured: `RUSTRAG_SIGN_PFX` and `RUSTRAG_SIGN_PFX_PASSWORD`,
   or `RUSTRAG_SIGN_PFX_BASE64` (a CI secret), or `RUSTRAG_SIGN_THUMBPRINT` for the Windows store;
   `RUSTRAG_SIGN_TIMESTAMP` overrides the timestamp server. Without a certificate the exe stays
   unsigned; `RUSTRAG_REQUIRE_SIGNING=1` makes that an error for a release (the same switch makes a
   missing GPG key an error in `sign.sh`/`sign.ps1`). The archive built by `build-windows.sh` on
   Linux is not Authenticode-signed.
2. `packaging/check-release.ps1` prints the SHA-256 and the Kaspersky OpenTIP and VirusTotal links of
   every package; with `VIRUSTOTAL_API_KEY` it reads the VirusTotal report of the hash and fails
   when an engine calls the file malicious. A hash VirusTotal has not seen is a warning: upload the
   file once and run the script again.
3. A false positive is reported to the vendor before publishing (Kaspersky: the false-positive form
   on the OpenTIP report of the file). An exe with version information, a manifest and a signature
   (see the `build.rs` resources) is judged far less often by heuristics.

### First run

```bash
rustrag --help
rustrag bench --bytes 4194304 --iters 5
```

No service, API key or model is required for the local pipeline.

---

## Quick start

### 1. Index documents

```bash
rustrag index --workspace ./data/ws/demo --pipeline --embed-dim 256 ./docs/*.txt
```

`--pipeline` adds local entity/relation extraction and embeddings for chunks, entities and
relations. The command is deterministic and works offline.

With an LLM provider for extraction:

```bash
export RUSTRAG_LLM_API_KEY="..."
rustrag index --workspace ./data/ws/demo \
  --llm \
  --llm-base-url http://127.0.0.1:11434/v1 \
  --llm-model qwen2.5 \
  --llm-concurrency 4 \
  ./docs/*.txt
```

### 2. Query

```bash
rustrag query --workspace ./data/ws/demo --mode mix "What are the renewal terms?"
rustrag query --workspace ./data/ws/demo --bm25-only "termination notice"
```

When a workspace has vectors, `query` enables the vector branch automatically. `--mode`
selects `local`, `global`, `hybrid`, `mix` or `naive`; `--bm25-only` forces the lexical path.

### 3. Serve the API and WebUI

```bash
rustrag serve --workspace ./data/ws/demo --addr 127.0.0.1:8080
```

Open `http://127.0.0.1:8080/webui/` for the document and graph interface. The compact
workspace entry point is `http://127.0.0.1:8080/`.

### 4. Use several workspaces

```bash
rustrag workspace create --root ./data/ws --name contracts
rustrag workspace list --root ./data/ws
rustrag serve --root ./data/ws --compat-workspace contracts --addr 127.0.0.1:8080
```

Clients can select a workspace per request with the `RUSTRAG-WORKSPACE` header. The name is
validated and sanitized; a path is never accepted from a request header.

---

## CLI

RustRAG is intentionally one executable with subcommands. This keeps packaging and deployment
simple and makes every capability scriptable.

```text
rustrag chunk      Chunk a document with the fixed (f) or recursive (r) strategy
rustrag jobs       Run JSONL jobs for batch and parity work
rustrag tokenize   Count tokens and show windows
rustrag segment    Split text into sentences
rustrag normalize  Produce display or lookup-key forms
rustrag lemma      Lemmatize words with a dictionary and an OOV guesser
rustrag dict       Build and inspect dictionary files
rustrag id         Compute a LightRAG-compatible content id (MD5)
rustrag search     Rank documents by BM25
rustrag refs       Extract domain references and keyword terms
rustrag retrieve   Run retrieval selection over a JSON fixture
rustrag index      Index documents into a workspace
rustrag query      Query a workspace
rustrag workspace  Create, inspect, copy, adopt or delete workspaces
rustrag migrate    Import a LightRAG or GraphRAG store
rustrag serve      Serve the REST API and WebUI
rustrag bench      Run the deterministic micro-benchmark matrix
```

### Chunking and text utilities

```bash
# Recursive chunking with the LightRAG-compatible cascade
rustrag chunk -s r -z 1200 -o 100 -p spec -c rustrag document.txt

# Fixed windows with paragraph pre-splitting
rustrag chunk -s f -z 800 -o 80 --split-by-character $'\n\n' document.txt

# Token counts and windows
rustrag tokenize -p tiktoken --vocab data/cl100k_base.tiktoken document.txt
rustrag tokenize -p spec --windows 1200 document.txt

# Sentence segmentation and normalization
rustrag segment document.txt
rustrag normalize --key 'Acme, «Corp»!'
rustrag normalize --entity 'Acme<br>Corp "Apple"'

# LightRAG-compatible ids
rustrag id --prefix chunk- 'chunk text'
rustrag id --prefix rel- 'Moscow' 'Russia'
```

### BM25 and retrieval fixtures

```bash
rustrag search --top 5 "termination notice" ./docs/*.txt
rustrag search --code gk_rf --min-len 32 --synonyms ./thesaurus.tsv "article 395" ./docs/*.txt
rustrag search --as-of 2024-01-01 "renewal" ./docs/*.txt
rustrag search --all-dates "renewal" ./docs/*.txt

rustrag retrieve fixture.json
rustrag retrieve --context "what are the terms" --max-total-tokens 800 fixture.json
```

`retrieve` accepts a JSON fixture with entities, relations, chunks and their vectors. It is the
same snapshot shape used by the Python parity harness, so retrieval selection can be tested
without a database.

### Workspaces and storage

```bash
# File backend
rustrag index --workspace ./data/ws/demo ./docs/*.txt
rustrag query --workspace ./data/ws/demo "question"
rustrag workspace info --workspace ./data/ws/demo

# PostgreSQL backend
rustrag index --store-url 'postgres://user:pass@host/db' --workspace legal ./docs/*.txt
rustrag query --store-url 'postgres://user:pass@host/db' --workspace legal "question"
rustrag serve --store-url 'postgres://user:pass@host/db' --workspace legal

# Move a file workspace into PostgreSQL
rustrag workspace copy --source ./data/ws/demo \
  --store-url 'postgres://user:pass@host/db' --name demo

# Move vectors into Qdrant and the graph into Neo4j
rustrag workspace adopt --workspace ./data/ws/demo \
  --vector-url http://127.0.0.1:6333 --graph-url http://127.0.0.1:7474

# Once for a Qdrant collection written before 0.66: put the validity windows
# into the point payloads (reads no vector), so --vector-ann filters dates in Qdrant
rustrag workspace sync-windows --workspace ./data/ws/demo \
  --vector-url http://127.0.0.1:6333 --graph-url http://127.0.0.1:7474

# Delete a workspace and every store it owns
rustrag workspace delete --workspace ./data/ws/demo \
  --vector-url http://127.0.0.1:6333 --graph-url http://127.0.0.1:7474 --yes
```

### Dictionary commands

```bash
rustrag dict info --dict ./data/morphology.lrdict
rustrag lemma --dict ./data/morphology.lrdict documents
rustrag dict build --tsv ./dictionary.tsv --out ./data/morphology.lrdict
rustrag dict build --conllu ./ud/ --freq ./frequencies.tsv --out ./data/morphology.lrdict
```

The dictionary format is front-coded and memory-mapped at load time. It is optional: without a
dictionary the lemmatizer falls back to an out-of-vocabulary guesser.

### Operations

```bash
rustrag serve --root ./data/ws --addr 127.0.0.1:8080
rustrag bench --bytes 4194304 --iters 5
rustrag bench --bytes 8388608 --iters 3 --corpus-out corpus.txt
```

Input `-` reads stdin. Most commands write JSON to stdout, which makes them easy to compose in
scripts and compare against golden files.

---

## REST API and WebUI

`rustrag serve` exposes three API surfaces over the same workspace:

1. **Scoped workspace API** for multi-workspace deployments.
2. **LightRAG-compatible API** for existing clients and the bundled WebUI.
3. **Ollama-compatible API** for chat clients that expect an Ollama endpoint.

### Core routes

| Route | Purpose |
|---|---|
| `GET /health` | Health, active bindings and configuration summary. |
| `GET /workspaces` | List workspaces from metadata only. |
| `POST /workspaces/{name}/index` | Index documents into one workspace. |
| `POST /workspaces/{name}/query` | Query one workspace. |
| `GET /workspaces/{name}/chunks/{id}` | Read a chunk. |
| `GET /workspaces/{name}/assets` | List content-addressed assets. |
| `GET /workspaces/{name}/assets/{id}` | Serve an asset. |

### LightRAG-compatible routes

| Route | Purpose |
|---|---|
| `POST /documents/text`, `/documents/texts` | Insert text asynchronously. |
| `POST /documents/upload` | Upload one text or supported binary document. |
| `GET /documents/paginated` | Paginated document list. |
| `GET /documents/status_counts` | Status counters. |
| `GET /documents/track_status/{id}` | Document status rows. |
| `POST /documents/scan` | Scan a server-side directory. |
| `POST /documents/reprocess_failed` | Retry failed documents whose file is still under the input directory. |
| `POST /query`, `POST /query/data` | Answer or retrieval data. |
| `POST /query/stream` | Streaming answer over NDJSON. |
| `GET /graphs`, `/graph/*` | Graph reads and manual graph edits. |
| `POST /api/chat`, `/api/generate` | Ollama-compatible generation. |
| `GET /api/tags`, `/api/ps`, `/api/version` | Ollama-compatible metadata. |

A question that asks for more context than the model can read is cut to fit instead of being refused.
The web UI asks for 30 000 tokens of context while a llama.cpp slot holds 16 384 tokens in all,
prompt and answer. The server learns the window of one request (`/props` of a llama.cpp server, or
`RUSTRAG_LLM_CONTEXT_TOKENS`), counts the prompt with the server's own tokenizer (`/tokenize`) and
narrows `max_total_tokens` until the prompt and the answer (`RUSTRAG_LLM_MAX_TOKENS` / `--llm-max-tokens`)
fit. Only the tail that does not fit is dropped; the order of the results is not changed. The response
then carries `context_fit` (the budget asked for, the budget used, the window); it is absent when
nothing was cut. A provider whose window is unknown (not llama.cpp, no `RUSTRAG_LLM_CONTEXT_TOKENS`)
gets the context as asked, and `/query/data` is never cut.

The compatibility layer is a translation layer, not a second implementation: upload, delete and
edit requests run the same pipeline. `llm_generated` is `true` only when a provider produced
the answer; a retrieved-context response is never labelled as generated.

### WebUI

The React WebUI is embedded as a compressed bundle and served from memory. It provides document
upload, status tracking, graph browsing, entity and relation editing, query modes and streaming
answers. A server-injected workspace switcher lists `GET /workspaces`, stores the selection in
`localStorage` and sends the `RUSTRAG-WORKSPACE` header on same-origin requests.

The graph page also works on a query-only server (`--vector-ann`) whose graph is in PostgreSQL
and is not loaded into memory. The overview starts at the best-connected entity, read from the
`rustrag_graph_degree` table that every save keeps current (a workspace saved by an older
release is filled once when the server opens it). Each hop reads only the edges of the nodes
reached last, in force today and bounded per node. The label list, popular labels, label
search and the entity check read the database too; the search uses a trigram index when the
`pg_trgm` extension can be installed and a scan of the workspace's names otherwise.

### Authentication

Authentication is opt-in. Set `RUSTRAG_API_TOKEN` or `RUSTRAG_API_TOKEN_FILE` to a shared
operator secret of at least 16 characters. Protected requests present one of:

- `Authorization: Bearer <token>`
- `X-API-Key: <token>`
- the `rustrag_token` cookie

`GET /login` is a sign-in page (name and password, or the token with an empty name); the application's own welcome and sign-in screens lead to it. `POST /login` accepts JSON or the OAuth2 form, compares in constant time and returns an HS256
JWT valid for eight hours plus an HttpOnly cookie. `/health`, `/auth-status`, `/login` and
static assets stay public; an anonymous `/health` does not show directories or provider
addresses, and provider URLs never show credentials or a query string.

Users created on the admin page (`/admin`) log in with a name and password. Every request
re-reads the user list: a disabled or deleted user gets 401, and a `viewer` may only read and
query (`GET`, `/query*`, `/api/chat`, `/api/generate`, `/documents/paginated`,
`/workspaces/{name}/query`); anything else is 403. The users and settings are kept in
`<data dir>/.rustrag/` (moved there from the data directory root on the first start).

Without a token every data endpoint stays open, but the server cannot be administered:
`PUT /settings` and `/admin/users` answer 403.

### Server settings page

The `Сервер` tab of `/admin` holds every setting the server takes from its command line or
environment: the LLM (address, model, protocol, key, timeout, token limit, requests in
parallel per document, the second extraction pass), the citation judge, embeddings, the
reranker, the vision model, the PDF parser, Qdrant (address, prefix, collection, ANN), the
graph store (PostgreSQL or Neo4j), indexing (chunking strategy, size, overlap, tokenizer,
separators, BM25 bigrams, the queue, the body limit, the lemma dictionary), the listen
address, CORS, authentication (token, token file, login limits) and LDAP with its group rules.
It is built from one table in `src/api/serversettings.rs`; a setting added there appears on
the page.

- Each field shows where its running value comes from (the page, an argument, an environment
  variable, the default), the flag and the variable behind it, a help text, and a reset that
  goes back to what compose or the environment sets. Secrets are write-only: the page only
  says that one is set; a password inside an address is shown as `***`.
- A value saved on the page is stored in `<data dir>/.rustrag/server.json` (readable by the
  owner only) and **wins over the argument and the variable at the next start**. Nothing
  changes in the running server: the page lists the saved values that differ from the running
  ones and says that a restart applies them. **Restart** stops the server, and its supervisor
  (Docker `restart: unless-stopped`, systemd `Restart=always`; the server must know it with
  `RUSTRAG_RESTART_SUPERVISED=1`) starts it again; without a supervisor the button is off and
  the page says to restart by hand.
- Values are checked before they are saved (type, range, address scheme, the pairs that go
  together such as an address and a model, ANN without Qdrant, an overlap not smaller than the
  chunk, a token under 16 characters, files that must exist, LDAP and its group rules as the
  server reads them): an error stops the save, a warning does not. **Check the connection** in
  a section tries the real thing with the values on the form without saving them: a
  one-token LLM answer (and the slots of a llama.cpp server against the parallel requests), an
  embedding with its dimension against the configured one, the reranker, Qdrant, PostgreSQL,
  the directory.
- If stored values ever keep the server from starting, start it with
  `RUSTRAG_IGNORE_STORED_SETTINGS=1` (or delete `server.json`): they are left unapplied and the
  page opens. The query defaults on the `Запросы` tab apply at once and need no restart.

### Workspace rules for accounts

By default an account has the access of its role: an admin does everything, a viewer reads and
queries every workspace. On the admin page (Users, **права**) or through
`PATCH /admin/users/{name}` with `{"access": [...]}` an account can be given rules per
workspace, each with four flags: **create**, **read**, **update**, **delete**.

```json
{"access": [
  {"workspace": "gost*",  "read": true},
  {"workspace": "notes",  "create": true, "read": true, "update": true, "delete": true},
  {"workspace": "secret"}
]}
```

- `workspace` is a name, a prefix ending in `*`, or `*`. The most specific rule applies (the
  exact name, then the longest prefix, then `*`); a rule without flags hides a workspace
  that `*` would open. Names are checked and a name may have only one rule.
- An account with rules may do only what they allow; one without rules keeps its role. The
  rules of an admin are not consulted. They are read from the user list on every request, so
  a change applies at once, to sessions already open. They belong to the account, so a
  directory account keeps them across sign-ins.
- What counts as which action: **read** is every `GET`, a query (`/query*`,
  `/workspaces/{name}/query`, `/api/chat`, `/api/generate`) and the document list;
  **create** is adding documents or chunks (`/documents/text|texts|upload|scan`,
  `/workspaces/{name}/index|chunks|records`), creating graph entities or relations and
  creating the workspace (`POST /workspaces/{name}`); **update** is editing or merging
  graph elements, reprocessing, cancelling the pipeline and saving or closing a workspace;
  **delete** is `DELETE /documents`, `/documents/delete_document` and deleting graph
  entities or relations.
- The compatibility endpoints work on the workspace named in `RUSTRAG-WORKSPACE`, else the
  default one; the scoped API (`/workspaces/{name}/...`) works on the name in the path.
  `GET /workspaces` lists only the workspaces the account may read.
- Settings and user management stay admin-only, and a request the rules do not describe is
  refused (403) for an account that has rules.

### Sign-in with LDAP or Active Directory

People can sign in with their directory account instead of a password kept by RustRAG.
Authentication must be on (a token is set); the directory is configured by environment
variables, so no secret lands in a settings file. Unset `RUSTRAG_LDAP_URL` turns it off.

| Variable | Purpose |
|---|---|
| `RUSTRAG_LDAP_URL` | `ldap://host:389` or `ldaps://host:636`. |
| `RUSTRAG_LDAP_STARTTLS` | `true` upgrades an `ldap://` connection with StartTLS. |
| `RUSTRAG_LDAP_TLS_INSECURE` | `true` skips certificate checks (tests only). |
| `RUSTRAG_LDAP_BIND_DN`, `RUSTRAG_LDAP_BIND_PASSWORD` / `_FILE` | Service account that searches for the user (anonymous search without it). |
| `RUSTRAG_LDAP_USER_DN_TEMPLATE` | Bind straight as this name with `{username}` replaced, for example `{username}@corp.example`; no service account then. |
| `RUSTRAG_LDAP_USER_BASE` | Where users are searched (required). |
| `RUSTRAG_LDAP_USER_FILTER` | Default `(&(objectClass=inetOrgPerson)(uid={username}))`. |
| `RUSTRAG_LDAP_USERNAME_ATTR` | Attribute that names the account in RustRAG, default `uid`. |
| `RUSTRAG_LDAP_MEMBER_ATTR` | Attribute of the user listing its groups, default `memberOf`; `none` turns it off. |
| `RUSTRAG_LDAP_GROUP_BASE`, `RUSTRAG_LDAP_GROUP_FILTER` | Search of groups by member, default filter `(&(objectClass=groupOfNames)(member={dn}))`. |
| `RUSTRAG_LDAP_ADMIN_GROUPS`, `RUSTRAG_LDAP_VIEWER_GROUPS` | Group DNs separated by `;`. |
| `RUSTRAG_LDAP_DEFAULT_ROLE` | `viewer` or `none` for a person in neither list. Default: `viewer` when no viewer group is listed, otherwise `none`. |
| `RUSTRAG_LDAP_GROUP_RULES_FILE`, `RUSTRAG_LDAP_GROUP_RULES` | Workspace rules by group: a JSON list, see below. |
| `RUSTRAG_LDAP_TIMEOUT_SECS` | Limit of one sign-in, default 10. |

A sign-in finds the person, then binds as that person with the password typed; the directory
decides. An empty password is refused before any request (most servers treat it as an
anonymous, successful bind), and every value put into a search filter is escaped. The role
comes from the groups at each sign-in; the account appears in the admin list marked `ldap`,
can be disabled or deleted there, and its password is never stored. A local account is never
handed to the directory, so the directory cannot take over a name an administrator made.
A wrong password or no allowed group answers 401; an unreachable directory answers 503. The
API token keeps working as the master credential.

Workspace rules can come from the groups as well. `RUSTRAG_LDAP_GROUP_RULES_FILE` (or the
JSON itself in `RUSTRAG_LDAP_GROUP_RULES`) lists, per group, the rules it gives; `*` as the
group means everybody who signs in:

```json
[
  {"group": "*", "access": [{"workspace": "*"}]},
  {"group": "cn=readers,ou=groups,dc=corp,dc=example",
   "access": [{"workspace": "gost*", "read": true}]},
  {"group": "cn=editors,ou=groups,dc=corp,dc=example",
   "access": [{"workspace": "notes", "create": true, "read": true, "update": true, "delete": true}]}
]
```

At every sign-in each group of the person that is listed adds its rules, and rules for one
workspace pattern are merged flag by flag (any group that gives a flag gives it). The result
replaces the rules stored for the account, so a change of membership reaches it at the next
sign-in and the rules of a directory account are not edited on the admin page. A rule
without flags (like the first one above) closes everything that no group opens. An account in
no listed group keeps the access of its role. The file is checked at start: a group twice, a
bad pattern or malformed JSON stop the server.

Certificates of `ldaps://` and StartTLS follow the container's trust store; point
`SSL_CERT_FILE` to another bundle for a private CA. Active Directory:

```
RUSTRAG_LDAP_URL=ldaps://dc1.corp.example:636
RUSTRAG_LDAP_BIND_DN=CN=svc-rustrag,OU=Service,DC=corp,DC=example
RUSTRAG_LDAP_BIND_PASSWORD_FILE=/run/secrets/ldap-bind
RUSTRAG_LDAP_USER_BASE=DC=corp,DC=example
RUSTRAG_LDAP_USER_FILTER=(&(objectCategory=person)(objectClass=user)(sAMAccountName={username}))
RUSTRAG_LDAP_USERNAME_ATTR=sAMAccountName
RUSTRAG_LDAP_ADMIN_GROUPS=CN=RustRAG Admins,OU=Groups,DC=corp,DC=example
RUSTRAG_LDAP_VIEWER_GROUPS=CN=RustRAG Users,OU=Groups,DC=corp,DC=example
```

Nested groups need `RUSTRAG_LDAP_GROUP_BASE` and the filter
`(&(objectClass=group)(member:1.2.840.113556.1.4.1941:={dn}))`. The feature is tested against
OpenLDAP (`deploy/ldap`: plain, StartTLS, `ldaps://`, `memberOf` and group search); it has not
been run against a real Active Directory.

A browser request that changes something (any method but `GET`, `HEAD`, `OPTIONS`) is refused
with 403 when its `Origin` is not the server itself (`Host`, or `X-Forwarded-Host` behind a
proxy). No CORS headers are sent by default; `RUSTRAG_CORS_ORIGINS` lists other origins
(comma-separated, `*` for any).

---

## Storage backends

### File workspace

A file workspace is a directory with an atomically committed generation:

```text
ws/
  meta.json              format, version, generation, counters, bindings
  gen-<nanos>-<pid>/
    documents.jsonl      documents, metadata and validity windows
    chunks.jsonl         chunks, BM25 terms and keyword fields
    entities.jsonl       entities with source ids and windows
    relations.jsonl      relations with weight and windows
    vectors.bin          kind, id and little-endian f32 vectors
    doc_status.jsonl     asynchronous document statuses
    llm_cache.jsonl      bounded answer cache
```

`save` writes a full generation and then replaces `meta.json`, which is the commit point. A
crash leaves the previous generation in force. Every file and directory is flushed to disk
before `meta.json` names it. A saved generation that misses a record file does not open as
an empty workspace: it is an error. A reader whose generation was replaced by another process
during the read reads the new one. The directory is single-writer; for shared access use
PostgreSQL.

With Qdrant, a `404` in the middle of a scroll, or on the first page of a collection that
exists, is an error: it used to read as an empty vector list, and the next save deleted every
point. A save that would leave the collection empty while the workspace still has chunks or
entities is refused.

### PostgreSQL

`--store-url postgres://...` switches `index`, `query`, `workspace` and `serve` to PostgreSQL.
The workspace name is validated and resolved inside the configured schema.

Tables:

```text
rustrag_workspace       format, version, pipeline, counters
rustrag_documents       document payloads and insertion order
rustrag_chunks          chunks, BM25 terms and windows
rustrag_entities        entities and insertion order
rustrag_relations       relations and insertion order
rustrag_vectors         kind, id and little-endian f32 (bytea)
rustrag_doc_status      document statuses
rustrag_llm_cache       bounded answer cache
rustrag_assets          content-addressed asset metadata
rustrag_asset_blobs     large asset bytes
```

`save` reconciles one workspace in a single transaction: it compares natural keys and
`content_hash`, deletes removed rows, inserts new rows and updates changed rows. Unchanged
payloads are not rewritten. Vector values are binary `bytea`, not JSON.

### Qdrant

`--vector-url http://host:6333` moves vectors to Qdrant. One collection is used per workspace;
the collection name and `vector_store` marker are persisted in workspace metadata. A marked
workspace opened without a vector configuration fails loudly instead of silently using an empty
vector branch.

`save` scrolls payloads without vectors, compares a content hash, upserts new or changed points
and deletes points whose logical id disappeared. A dated view sends a payload-id filter in
batches and sorts by the persisted `ord` field to preserve retrieval order. Exact ranking is
kept; there is no approximate top-k shortcut.

### Neo4j

`--graph-url http://host:7474` moves the graph to Neo4j. Canonical nodes carry topology;
per-chunk occurrence nodes preserve windows and source ids, and relations are edges between
canonical nodes with insertion order. Credentials come only from `RUSTRAG_NEO4J_USER` and
`RUSTRAG_NEO4J_PASSWORD`; a password embedded in a URL is rejected.

The graph is reconciled in one transactional HTTP request. A graph written before the current
key format is rewritten once on the next save. A marked workspace opened without a graph
configuration fails before any data is touched.

### Choosing a backend

| Need | Backend |
|---|---|
| Local development, tests, single process | File workspace |
| Shared storage for several processes | PostgreSQL |
| Large vector collections | PostgreSQL + Qdrant |
| Graph queries and graph tooling | PostgreSQL + Qdrant + Neo4j |
| Offline or air-gapped deployment | File workspace, local pipeline |

The record store is still loaded for writes and for management endpoints. Dated query views
read only the records in force, but the full workspace is loaded for `workspace info`, graph
management and WebUI document management.

---

## Migration from LightRAG

RustRAG imports LightRAG stores directly. Migration is one-way: there is no exporter back to
LightRAG. The importer preserves LightRAG ids (`doc-...`, `chunk-...`) instead of recomputing
them, so a migrated chunk and a later re-indexed chunk remain the same record. BM25 terms are
rebuilt with the local analyzer.

Source schemas keep their original names: the importer reads `LIGHTRAG_*` PostgreSQL
tables and `lightrag_vdb_*` Qdrant collections because those are the source store's
contract. They are not RustRAG identifiers and are not written to a RustRAG workspace.

### Supported sources

| Source | Flag | Notes |
|---|---|---|
| LightRAG working directory | `--source <dir>` | JSON KV, GraphML and NanoVectorDB files. |
| LightRAG PostgreSQL | `--format postgres` | Reads `LIGHTRAG_*` tables; source connection is read-only. |
| LightRAG Qdrant | `--format qdrant` | Reads `lightrag_vdb_chunks`, `lightrag_vdb_entities`, `lightrag_vdb_relationships`. |
| LightRAG Neo4j | `--format neo4j` | Adds the graph to an existing workspace with chunks. |
| LightRAG MongoDB | `--format mongodb` | Needs the `migrate-mongodb` feature (in the packages). Reads `vdb_*`, `full_docs`, `text_chunks`, `doc_status`, `llm_response_cache`. |
| GraphRAG tables | `--format graphrag` | Parquet (feature `migrate-parquet`, in the packages), CSV or JSON; document and chunk ids are recomputed. |
| GraphRAG Parquet | `--format parquet` | Alias of the GraphRAG importer for Parquet-only directories; needs `migrate-parquet`. |

### From a LightRAG working directory

```bash
rustrag migrate --source ./lightrag_data --workspace ./data/ws/imported
rustrag migrate --source ./lightrag_data --workspace ./data/ws/imported --dry-run
```

The importer reads the JSON KV stores, GraphML graph and NanoVectorDB vectors. `--dry-run`
validates the source and prints a migration report without writing.

### From PostgreSQL

```bash
rustrag migrate --format postgres \
  --source 'postgres://user:pass@host:5432/lightrag' \
  --source-workspace legal \
  --workspace ./data/ws/legal
```

Every table is filtered by LightRAG's `workspace` column. The source database is opened
read-only. Entities and relations are read from the `LIGHTRAG_VDB_*` tables, not from an AGE
graph. Only one embedding dimension is kept; other dimensions are dropped and counted in the
report. The password is redacted in every report.

### From Qdrant

```bash
rustrag migrate --format qdrant \
  --source http://127.0.0.1:6333 \
  --collection-suffix text_embedding_3_small_1536d \
  --source-workspace legal \
  --workspace ./data/ws/legal
```

Without `--collection-suffix`, exactly one complete `lightrag_vdb_*` triplet must exist;
otherwise the importer refuses instead of guessing. Qdrant has no document KV store, so
documents are reconstructed from chunk payloads. Entity types are `UNKNOWN` and relation
weights are rebuilt from distinct source chunks.

### From Neo4j

```bash
# Import chunks first from files, PostgreSQL or Qdrant.
rustrag migrate --format neo4j \
  --source http://127.0.0.1:7474 \
  --source-workspace legal \
  --workspace ./data/ws/legal
```

Neo4j stores only entities and relations. The importer refuses a workspace without chunks
because a graph without source chunks cannot be queried consistently. Edges are undirected and
collapsed into one sorted endpoint pair. Existing names and pairs are skipped; vectors are not
touched.

### From MongoDB

```bash
rustrag migrate --format mongodb \
  --source 'mongodb://user:pass@host:27017/lightrag' \
  --source-workspace legal \
  --workspace ./data/ws/legal
```

Documents come from `full_docs` and `text_chunks`, the graph from vector payloads. MongoDB has
no graph store in LightRAG's layout, so add the graph with `--format neo4j` if needed. Missing
collections are skipped and counted; a source without any `vdb_*` collection is an error.

### From GraphRAG

```bash
rustrag migrate --format graphrag \
  --source ./graphrag/output \
  --workspace ./data/ws/graphrag
```

GraphRAG ids are content hashes, so the importer recomputes document and chunk ids from text
and maps `document_ids` / `text_unit_ids`. Tables are read as Parquet first, then CSV, then
JSON. LanceDB embeddings and community reports are out of scope.

### Sidecars: statuses and answer cache

LightRAG's `kv_store_doc_status.json` / `LIGHTRAG_DOC_STATUS` and
`kv_store_llm_response_cache.json` / `LIGHTRAG_LLM_CACHE` are optional sidecars. Statuses are
installed after documents are added; an unknown status is skipped and counted. Cache rows keep
LightRAG's flattened key verbatim. They are preserved data, not cache hits for RustRAG's
`args_hash(model, system, question, context)` key, and the report says so once.

### Recommended migration sequence

1. Run `--dry-run` and inspect the report: documents, chunks, entities, relations, vectors,
   skipped rows and dimension changes.
2. Import into a fresh file workspace.
3. Verify `workspace info` and a few `query` calls.
4. Move the workspace to PostgreSQL with `workspace copy` if shared storage is required.
5. Adopt Qdrant and Neo4j with `workspace adopt` if those stores are required.
6. If you change the embedding model, re-index instead of mixing vector spaces. A provider
   workspace records its binding and dimension; indexing a different space is refused.

---

## Compatibility with LightRAG

RustRAG follows LightRAG's data model and observable text behaviour, but it is an independent
implementation, not a line-by-line port of the Python server.

### What is verified

- **Chunk boundaries.** Fixed and recursive chunking are compared against the real Python
  chunker modules. The A/B harness loads `lightrag/chunker/*.py`; it does not reimplement the
  reference algorithm in Python.
- **Tokenizer accounting.** The built-in `cl100k_base` encoder matches `tiktoken` on the
  generated token vectors. The spec profile is deterministic and implemented identically on
  both sides.
- **Entity names.** `normalize_entity_name` and `normalize_extracted_info` follow the same
  contract, including quote stripping, tag removal and Unicode normalization.
- **Ids.** `compute_mdhash_id` and `compute_args_hash` produce the same MD5-based ids.
- **Retrieval selection.** Weighted polling, vector similarity, graph traversal, relation
  ranking, chunk deduplication and round-robin merge are ported and checked against golden
  vectors generated from the real Python functions.
- **Context rendering.** Entity, relation and chunk rendering, reference-list construction and
  the token-budget fitter match the reference byte for byte, including JSON separators and
  field order.
- **JSON extraction and repair.** Model output is converted to entity/relation records with the
  same accepted shapes and a documented set of repair exceptions.

### What is compatible at the API level

- `POST /documents/text`, `/documents/texts`, `/documents/upload`, `/documents/scan`.
- `GET /documents/paginated`, `/documents/status_counts`, `/documents/track_status/{id}`.
- `POST /query`, `/query/data`, `/query/stream`.
- `GET /graphs`, `/graph/label/*`, `/graph/entity/*`, `/graph/relation/*`.
- `RUSTRAG-WORKSPACE` header for per-request workspace selection.
- Ollama-compatible `/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`, `/api/version`.

### What is not a drop-in replacement

- RustRAG supports a focused storage set: file, PostgreSQL, Qdrant and Neo4j. LightRAG
  supports a wider matrix of vector and graph backends.
- RustRAG has no reverse exporter to LightRAG.
- RustRAG's default local extractor is rule-based. It is deterministic and offline, but it is
  not equivalent in quality to an LLM extraction pass. Configure a provider when extraction
  quality matters.
- Community detection, GraphRAG-style community reports and LightRAG's evaluation suite are
  not implemented.
- The file backend assumes a single writer. PostgreSQL is the shared-storage option. A server
  that only reads (`rustrag --vector-ann`) notices a save by `rustrag-reindex` within two seconds
  and reloads the workspace; it refuses its own write requests with 409.
- Python plugins and custom LightRAG storage adapters cannot be loaded into the Rust binary.

### Interoperability strategy

The safest deployment pattern is to run RustRAG next to an existing LightRAG installation,
migrate a copy of the data, and compare retrieval results before switching traffic. Because ids
and chunk text are preserved, both systems can index the same source corpus and their outputs
can be diffed at the chunk and reference level.

---

## Benchmarks

Benchmarks are measured on a Windows x64 host with a release build (`opt-level = 3`, fat LTO,
one codegen unit). The corpus is 256 KiB of deterministic mixed text with numbers and
abbreviations. Chunk size is 1200 tokens with 100 tokens of overlap; the best of three runs is
reported.

### Full `cl100k_base` path

Both sides use the real `cl100k_base` merge table.

| Implementation | Fixed + recursive | RSS |
|---|---:|---:|
| Python 3.12 + `tiktoken` | 811 ms (chunking only) | - |
| RustRAG + built-in BPE | **308 ms** (chunking + JSON I/O) | 15 MB |

The realistic speed-up is about **2.6x**, not two orders of magnitude. Once both sides use a
native BPE implementation, the tokenizer dominates and the remaining advantage comes from
allocation strategy, pre-token caching and the absence of interpreter overhead.

### Deterministic tokenizer profile

This measurement isolates the text pipeline from BPE. It shows the upper bound of the
implementation gap, not the end-to-end provider-bound workload.

| Implementation | Fixed | Recursive |
|---|---:|---:|
| RustRAG, release + fat LTO | **31 MiB/s** | **66 MiB/s** |
| Python 3.14, spec tokenizer | 0.20 MiB/s | 0.82 MiB/s |

### Reproduce

```bash
cargo build --release --locked
./target/release/rustrag bench --bytes 4194304 --iters 5
./target/release/rustrag bench --bytes 8388608 --iters 3 --corpus-out corpus.txt
```

The benchmark is deterministic and does not need a model, a database or a network. For a
cross-language comparison, generate the same corpus with `--corpus-out` and run the Python
reference harness on it.

### What the numbers mean

- Indexing a larger corpus is usually dominated by the LLM extraction and embedding provider,
  not by chunking. RustRAG keeps the local CPU portion small so provider latency stays visible.
- With the local pipeline, no network calls are involved and the benchmark is representative
  of end-to-end indexing cost.
- Memory use is stable because vectors are binary and the file backend streams records into a
  generation instead of building a Python object graph.

---

## Detailed comparison with LightRAG

This section compares RustRAG with the upstream project at
[github.com/HKUDS/LightRAG](https://github.com/HKUDS/LightRAG). Both projects are MIT-licensed.
LightRAG is the reference implementation and the source of the data model; RustRAG is an
independent implementation focused on a native core and a small operational footprint.

### At a glance

| Dimension | LightRAG (Python) | RustRAG |
|---|---|---|
| Language and runtime | Python 3.10+ with a virtual environment | Rust 1.85+, native binary, no runtime |
| Distribution | `pip`, Docker, source checkout | Single binary, `deb`, `rpm`, Windows archive |
| Core scope | Full framework: ingestion, retrieval, API, WebUI, evaluation, many adapters | Ingestion, retrieval, API, WebUI, migration, focused storage set |
| Chunking | Reference implementation | Byte-compatible fixed and recursive chunkers |
| Tokenizer | `tiktoken` and provider tokenizers | Built-in `cl100k_base` BPE plus deterministic profiles |
| Retrieval modes | `local`, `global`, `hybrid`, `mix`, `naive` | Same five modes, same selection rules |
| Graph extraction | LLM-based by default | Local rules by default; LLM optional |
| Embeddings | Many provider integrations | Local feature hashing plus OpenAI-compatible, Ollama and Azure |
| Vector stores | Broad matrix (PostgreSQL, Qdrant, Milvus, Redis, MongoDB, and more) | File, PostgreSQL, Qdrant |
| Graph stores | Neo4j, PostgreSQL/AGE and others | Neo4j |
| Record stores | File, PostgreSQL, MongoDB and more | File, PostgreSQL |
| API | Full server and compatible routes | Scoped API plus LightRAG-compatible routes |
| WebUI | React WebUI | Embedded React WebUI with document and graph management |
| Migration | - | One-way import from LightRAG and GraphRAG |
| Authentication | Server configuration | Optional shared-token auth with JWT login |
| Performance | Interpreter-bound CPU path | 2.6x on the real BPE path, 30-75 MiB/s with the spec profile |
| Memory safety | Python runtime | `#![forbid(unsafe_code)]` |
| Extensibility | Python plugins and storage adapters | Rust traits and HTTP provider adapters |
| Maturity | Large community, many deployments | Newer, smaller surface, verified core |

### Where RustRAG is stronger

**CPU-bound ingestion.** Chunking, normalization, token accounting and BM25 construction are
materially faster and allocate far less memory. The gap is largest when the local tokenizer is
used and smallest when a network provider dominates the run.

**Operational simplicity.** One binary and one configuration file replace a Python environment,
a dependency lock file and a process manager. A file workspace needs no services at all.
Packages are small and have no interpreter dependency.

**Memory safety.** Unsafe code is rejected at compile time. There is no interpreter, no
third-party C extension in the core path and no dynamic import surface.

**Determinism.** Stable ordering and explicit tie-breaking make golden-file testing and
reproducible retrieval possible. The same inputs produce the same chunk ids, graph order and
context text across platforms.

**Dated views.** Validity windows are part of the record model, not an application-level
filter. A query for a date filters chunks, entities, relations, vectors and assets before BM25
statistics are computed.

**Batteries included, but off by default.** The local pipeline works offline; LLM, embedding,
reranker, vision and parser integrations are opt-in. An air-gapped deployment is a supported
configuration, not a degraded one.

### Where LightRAG is stronger

**Storage breadth.** LightRAG integrates with many vector and graph databases. If you already
run Milvus, Redis, MongoDB, Elasticsearch or a specific graph backend, LightRAG likely has an
adapter; RustRAG currently supports file, PostgreSQL, Qdrant and Neo4j.

**Extraction quality with LLMs.** LightRAG's default pipeline is designed around LLM entity and
relation extraction. RustRAG's default local extractor is rule-based and deliberately
conservative. For high-quality knowledge graphs, configure an LLM provider or import a graph
produced by LightRAG.

**Ecosystem and maturity.** LightRAG has a larger user base, more examples, more integrations
and a longer production history. RustRAG is a newer implementation with a smaller surface and
fewer third-party adapters.

**Python extensibility.** Custom chunkers, storage adapters and prompt pipelines written in
Python can be plugged into LightRAG. RustRAG requires a Rust change or an HTTP integration.

**Evaluation tooling.** LightRAG ships evaluation and benchmarking utilities for RAG quality.
RustRAG focuses on implementation parity and deterministic micro-benchmarks; it does not ship a
full RAG evaluation suite.

### Shared behaviour

Both projects use the same high-level model:

- documents are split into chunks with token-aware sizes and overlap;
- an LLM or extractor produces entities and relations with descriptions;
- entities and relations are embedded and linked to source chunks;
- retrieval selects candidates by keywords, graph adjacency and vector similarity;
- context is rendered with reference ids and fitted to a token budget;
- answers can cite `[n]` references, and citations can be verified.

This shared model is what makes migration practical. RustRAG preserves ids, chunk text and
reference structure, so a migrated workspace remains comparable with the source deployment.

### Choosing between them

Choose **LightRAG** when you need the broadest storage/provider matrix, a Python extension
surface, community reports, or an established ecosystem with many examples.

Choose **RustRAG** when you need a small native deployment, deterministic CPU performance,
strict memory safety, offline operation, a single binary, or dated retrieval over evolving
documents.

Choose **both** when you want to keep LightRAG as the reference and evaluation system while
running RustRAG as the production serving layer, or when you are migrating incrementally and
want to diff retrieval results before cutover.

---

## Configuration

Configuration is available through CLI flags and environment variables. API keys are read only
from environment variables; they are never accepted as command-line arguments and never
printed in reports or `Debug` output.

### Core

| Variable | Purpose |
|---|---|
| `RUSTRAG_DICT` | Dictionary file for indexing, querying and migration. |
| `RUSTRAG_API_TOKEN` | Shared bearer token. |
| `RUSTRAG_API_TOKEN_FILE` | File whose first non-empty line is the token (used when `RUSTRAG_API_TOKEN` is empty). |
| `RUSTRAG_CORS_ORIGINS` | Other browser origins allowed to call the API, comma-separated; `*` allows any. |
| `RUSTRAG_LDAP_*` | Sign-in with LDAP or Active Directory; see [Authentication](#authentication). |
| `RUSTRAG_WORKSPACE` | Default workspace name for the compatibility layer. |
| `RUSTRAG_EXTERNAL_IMAGES` | Allow fetching external images during parsing. |

### LLM provider

| Variable | Purpose |
|---|---|
| `RUSTRAG_LLM_BASE_URL` | OpenAI-compatible base URL or provider endpoint. |
| `RUSTRAG_LLM_MODEL` | Model name. |
| `RUSTRAG_LLM_API_KEY` | Provider key. |
| `RUSTRAG_LLM_KIND` | `openai`, `ollama`, `anthropic`, `gemini`, `azure` or `bedrock`. |
| `RUSTRAG_LLM_CONTEXT_TOKENS` | Tokens one request may hold, prompt and answer together; `0` or unset asks a llama.cpp server. |

### Embeddings

| Variable | Purpose |
|---|---|
| `RUSTRAG_EMBEDDING_URL` | Embedding endpoint. |
| `RUSTRAG_EMBEDDING_MODEL` | Embedding model. |
| `RUSTRAG_EMBEDDING_API_KEY` | Provider key. |
| `RUSTRAG_EMBEDDING_KIND` | Provider kind. |
| `RUSTRAG_EMBEDDING_DIM` | Expected dimension. |
| `RUSTRAG_EMBEDDING_BATCH` | Batch size. |
| `RUSTRAG_EMBEDDING_TIMEOUT` | Request timeout. |

### Reranker, vision and parser

| Variable | Purpose |
|---|---|
| `RUSTRAG_RERANK_URL`, `_MODEL`, `_KIND`, `_API_KEY` | Optional reranker. |
| `RUSTRAG_RERANK_MIN_SCORE`, `_TIMEOUT` | Reranker policy. |
| `RUSTRAG_VLM_URL`, `_MODEL`, `_KIND`, `_API_KEY` | Optional vision model. |
| `RUSTRAG_VLM_TIMEOUT`, `_MAX_TOKENS` | Vision model limits. |
| `RUSTRAG_PARSER_URL`, `_KIND`, `_TIMEOUT`, `_API_KEY` | Docling or MinerU sidecar. |

### External stores

| Variable | Purpose |
|---|---|
| `RUSTRAG_QDRANT_API_KEY` | Qdrant API key. |
| `RUSTRAG_NEO4J_USER`, `RUSTRAG_NEO4J_PASSWORD` | Neo4j credentials. |
| `RUSTRAG_JUDGE_BASE_URL`, `_MODEL`, `_KIND`, `_API_KEY` | Optional fact-check judge. |

### Provider notes

- Anthropic uses `/v1/messages` with `x-api-key` and `anthropic-version`.
- Gemini uses `models/{model}:generateContent` and `x-goog-api-key`.
- Azure uses the deployment URL and `api-key`, with the OpenAI body shape.
- Bedrock uses the Converse API and SigV4 signing; credentials come from the standard AWS
  environment variables.
- Ollama chat expects a base URL without `/v1` and speaks NDJSON.
- Secrets are kept in headers, never in URLs, logs or error messages.

---

## Testing and quality

The repository treats the Python implementation as an oracle. Golden files are generated from
the real Python modules and checked into `tests/golden/`; they are never hand-edited.

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --offline
cargo test --doc
```

The test suite covers:

- unit and property tests for text, tokenizer, chunking, normalization and ids;
- golden parity for chunking, extraction, JSON repair, entity names and helpers;
- tokenizer vectors for the `cl100k_base` encoder;
- retrieval selection and context fitting against the reference implementation;
- workspace persistence, atomic commits, deletion and date views;
- PostgreSQL, Qdrant and Neo4j stores, including live tests gated by environment variables;
- API and WebUI compatibility tests;
- provider clients against local mock servers;
- migration importers, including Parquet, CSV and JSON paths.

Integration tests for external stores are skipped unless the corresponding test URL is set. The
default suite is offline and needs no Docker, database or GPU. Coverage and PGO scripts use a
separate target directory so they never overwrite `target/debug` or `target/release`.

---

## Limitations and roadmap

Current limitations are explicit:

- The file workspace is single-writer. Use PostgreSQL for concurrent writers.
- The local extractor is rule-based; quality-sensitive graphs need an LLM provider or a
  migrated graph.
- Qdrant and Neo4j updates reconcile per store and do not provide a cross-store transaction.
- Dated views load the visible records into memory. They filter before scoring, but they are
  not a streaming query engine.
- The supported storage set is smaller than LightRAG's adapter matrix.
- There is no reverse migration to LightRAG.
- The WebUI is served from an embedded bundle; rebuilding it requires the frontend toolchain.

Planned work includes broader storage adapters, streaming graph and vector queries, additional
parser integrations, stronger evaluation tooling and more provider parity tests.

---

## License and attribution

RustRAG is released under the **MIT License**. See [LICENSE](LICENSE).

RustRAG is an independent implementation inspired by and verified against
[LightRAG](https://github.com/HKUDS/LightRAG) by HKUDS, which is also MIT-licensed. The original
copyright notice is preserved in the license file.

Bundled lexical and evaluation data retains its upstream licenses. See
[`data/README.md`](data/README.md) and the license headers in the data files. Code and data are
licensed separately; redistributing a package does not relicense the data.

## Contributing

Issues and pull requests are welcome. Please:

1. Keep the crate free of `unsafe` code.
2. Add or update a golden/property test for behavioural changes.
3. Run `cargo fmt`, `cargo clippy --all-targets -- -D warnings` and `cargo test --offline`.
4. Document new public items; the crate denies missing documentation.
5. Do not commit credentials, generated workspaces or vendor model files.

For a storage or provider change, include the relevant test command and the environment
variables used, but never include real keys.
