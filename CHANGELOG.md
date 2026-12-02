# Changelog

All notable changes to RustRAG are documented here.

## 0.63.0

PostgreSQL graph backend, pre-chunked bulk ingest and a faster extraction
pipeline.

### Storage and ingestion

- PostgreSQL graph store (`store/postgres_graph`) for entities, occurrences and
  relations, selected by the `--graph-url` scheme (`postgres://`); Neo4j stays
  available for `http://` URLs.
- Shared graph keys and save planning in `store/graph_keys.rs`, so both engines
  produce identical keys and a workspace can move between them.
- Batched graph writes with indexed lookups by `(workspace, key)`,
  `(workspace, name)` and `(workspace, src|tgt)`.
- Pre-chunked ingest endpoints `/workspaces/{name}/chunks`, `/save` and
  `/close`; chunk boundaries (including table rows with merged cells) are kept
  verbatim.
- Configurable request body limit (`RUSTRAG_BODY_LIMIT_MB`) for large bulk
  imports.
- `save` flag on the index request so importers can commit once per batch.

### Extraction

- The optional gleaning pass now runs through the same concurrency gate as the
  first extraction instead of one request at a time, which removes it from the
  critical path on large documents.
- Extraction prompts return compact JSON with Russian entity descriptions and
  table cells treated as entities.

### Deployment

- Compose replaces Neo4j with `pgvector/pgvector:pg18` and the `pg-data` volume.
- USER-bge-m3 (1024 dimensions) is the default embedding model.
- Updated deployment guide and smoke test for PostgreSQL.

## 0.62.0

The first public RustRAG release.

### Core

- Fixed-token and recursive-character chunkers with source spans and separator
  cascades.
- Unicode normalization, lookup keys, entity-name normalization and sentence
  segmentation.
- A `cl100k_base` BPE encoder compatible with the reference tokenizer.
- BM25 over lemmas, domain keywords, negation markers and optional bigrams.
- Retrieval modes `local`, `global`, `hybrid`, `mix` and `naive`, with weighted
  and vector selection plus round-robin merge.
- Context rendering, reference ids and a token-budget fitter.
- Optional dictionary morphology with an out-of-vocabulary guesser and context
  models for ambiguous readings.
- Document validity windows and dated views across chunks, entities, relations,
  vectors and assets.

### Storage and ingestion

- File workspace with generation-based atomic commits.
- PostgreSQL workspace with hash-based reconciliation.
- Qdrant vector storage and Neo4j graph storage.
- DOCX and Markdown parsers, image assets, optional Docling/MinerU PDF sidecar.
- Local rule-based graph extraction and feature-hashing embeddings.
- Optional LLM extraction through OpenAI-compatible, Ollama, Anthropic, Gemini,
  Azure and Bedrock endpoints.
- Optional embedding, reranking and vision providers.
- Asynchronous document jobs with persisted statuses, scan, recovery and source
  conflict repair.

### Serving

- Multi-workspace REST API and scoped workspace endpoints.
- Compatible document, query, graph and streaming endpoints for the bundled
  WebUI.
- Ollama-compatible chat and generation endpoints.
- Optional bearer authentication with an HS256 JWT login.
- Embedded React WebUI with document and graph management.

### Migration

- One-way import from file-backed stores, PostgreSQL, Qdrant, Neo4j, MongoDB and
  GraphRAG tables.
- Preserved document and chunk ids.
- Optional document-status and answer-cache sidecars.
- Dry-run reports with redacted credentials.

### Tooling

- Deterministic micro-benchmark matrix.
- Golden-file parity harness against the reference implementation.
- Coverage and PGO scripts.
- Debian, RPM and portable Windows packaging.
- Linux and Windows CI.
