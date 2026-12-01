# Local Docker deployment

The image is built **from the published release artifact**, not from source.
`deploy/Dockerfile` downloads `rustrag_0.62.0_amd64.deb` from GitHub Release
`v0.62.0`, verifies its SHA-256 and installs it into `debian:bookworm-slim`.

## What runs

| Component | Where | Address |
|---|---|---|
| RustRAG | container `rustrag` | `http://127.0.0.1:18080` |
| Gemma 4 E4B | `sdrag-real-models-llm-1` (llama.cpp) | `http://llm:8080/v1` on the models network |
| FRIDA-Embeddings-V2-2B | `sdrag-real-models-embed-1` | `http://embed:8000/v1` |
| Qdrant | existing host instance | `http://host.docker.internal:6333` |

RustRAG joins the `sdrag-real-models_default` network, so the `llm` and `embed`
names resolve directly. Qdrant is reached through `host.docker.internal`; the
query path uses its approximate candidate set (`RUSTRAG_QDRANT_ANN=1`).

## Start

```powershell
docker compose -f deploy/compose.yml up -d --build
docker compose -f deploy/compose.yml ps
```

Check the service:

```powershell
curl.exe http://127.0.0.1:18080/health
```

The `configuration` block must contain:

- `embedding_binding`: `openai`
- `embedding_model`: `frida-v2-2b`
- `llm_model`: `gemma-4-e4b`
- `vector_storage`: `SDRV` (records stay in the workspace, vectors live in Qdrant)

The entrypoint creates the default workspace `docs` on first start. It is
persisted in the `rustrag-workspaces` volume.

## Index and query

```powershell
# Text: write the body to a UTF-8 file so the console encoding does not matter
$body = @{
  text = "The tenant must pay rent no later than the fifth day of each month."
  file_source = "lease.txt"
} | ConvertTo-Json -Compress
[IO.File]::WriteAllText("$PWD\ingest.json", $body, (New-Object Text.UTF8Encoding($false)))
curl.exe -s -X POST http://127.0.0.1:18080/documents/text -H "Content-Type: application/json" --data-binary "@$PWD\ingest.json"

# File
curl.exe -s -X POST http://127.0.0.1:18080/documents/upload -F "file=@C:\docs\lease.txt"

# Processing status (track_id from the response above)
$track = "track-..."
curl.exe -s "http://127.0.0.1:18080/documents/track_status/$track"

# Question
$body = @{ query = "When must the tenant pay rent?"; mode = "mix" } | ConvertTo-Json -Compress
[IO.File]::WriteAllText("$PWD\query.json", $body, (New-Object Text.UTF8Encoding($false)))
curl.exe -s -X POST http://127.0.0.1:18080/query -H "Content-Type: application/json" --data-binary "@$PWD\query.json"
```

Documents are processed in the background. With an LLM configured, entities and
relations are extracted from each chunk, then chunks, entities and relations are
embedded through FRIDA. Vectors are stored in the Qdrant collection
`rustrag_docs`; the remaining records stay in the workspace volume.

## Endpoint overrides

```powershell
$env:RUSTRAG_QDRANT_URL = "http://qdrant:6333"
$env:RUSTRAG_EMBEDDING_URL = "http://host.docker.internal:18082/v1"
$env:RUSTRAG_LLM_BASE_URL = "http://host.docker.internal:18081/v1"
$env:RUSTRAG_MODELS_NETWORK = "sdrag-real-models_default"
docker compose -f deploy/compose.yml up -d
```

If the model containers are recreated under a different compose project, set
`RUSTRAG_MODELS_NETWORK` to the new network name or switch to
`host.docker.internal`.

## Maintenance

```powershell
docker compose -f deploy/compose.yml logs -f rustrag
docker compose -f deploy/compose.yml down          # keeps the volume
docker compose -f deploy/compose.yml down -v       # removes the workspaces
```

Inspect the Qdrant collections:

```powershell
curl.exe http://127.0.0.1:6333/collections
```

To build another release, pass its version and checksum to the build:

```powershell
docker compose -f deploy/compose.yml build `
  --build-arg RUSTRAG_VERSION=0.62.0 `
  --build-arg RUSTRAG_DEB_SHA256=<sha256-of-the-deb>
```
