# Changelog

All notable changes to RustRAG are documented here.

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
