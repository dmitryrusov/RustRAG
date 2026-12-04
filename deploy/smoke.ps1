# Smoke test for the RustRAG compose stack.
#
#   powershell -ExecutionPolicy Bypass -File deploy\smoke.ps1
#
# Checks Qdrant, PostgreSQL, both model services, RustRAG and the OpenAI bridge.
# It does not require documents in the index.

$ErrorActionPreference = "Stop"

$Rustrag = "http://127.0.0.1:18080"
$Llm = "http://127.0.0.1:18081"
$Embed = "http://127.0.0.1:18082"
$Qdrant = "http://127.0.0.1:6333"
$Bridge = "http://127.0.0.1:18083"
$Workspace = "gost"

function Get-Json([string]$Url) {
    (Invoke-RestMethod -Uri $Url -TimeoutSec 30)
}

Write-Host "== Qdrant" -ForegroundColor Cyan
$collections = Get-Json "$Qdrant/collections"
Write-Host ("collections: " + ($collections.result.collections.name -join ", "))

Write-Host "== PostgreSQL" -ForegroundColor Cyan
$pg = docker exec rustrag-postgres psql -U postgres -d rustrag -tAc "select 1" 2>&1
if ($LASTEXITCODE -ne 0 -or ($pg -join " ").Trim() -ne "1") { throw "PostgreSQL did not answer: $pg" }
Write-Host "psql: ok"

Write-Host "== LLM" -ForegroundColor Cyan
$models = Get-Json "$Llm/v1/models"
Write-Host ("models: " + (($models.data.id) -join ", "))

Write-Host "== Embeddings" -ForegroundColor Cyan
$embedHealth = Get-Json "$Embed/health"
Write-Host ("health: " + ($embedHealth | ConvertTo-Json -Compress))
$payload = @{ input = @("проверка эмбеддинга"); model = "user-bge-m3" } | ConvertTo-Json -Compress
$embedFile = Join-Path $env:TEMP "rustrag-embed.json"
[IO.File]::WriteAllText($embedFile, $payload, (New-Object Text.UTF8Encoding($false)))
$embedding = (curl.exe -s -X POST "$Embed/v1/embeddings" `
    -H "Content-Type: application/json" --data-binary "@$embedFile") | ConvertFrom-Json
$dim = $embedding.data[0].embedding.Count
if ($dim -ne 1024) { throw "USER-bge-m3 returned $dim dimensions, expected 1024" }
Write-Host "dimensions: $dim"

Write-Host "== RustRAG" -ForegroundColor Cyan
$health = Get-Json "$Rustrag/health"
if ($health.status -ne "healthy") { throw "RustRAG is not healthy: $($health.status)" }
Write-Host ("workspace: " + $health.configuration.workspace)
Write-Host ("embedding: " + $health.configuration.embedding_model)
Write-Host ("llm: " + $health.configuration.llm_model)
$workspaces = Get-Json "$Rustrag/workspaces"
if ($workspaces.name -notcontains $Workspace) { throw "workspace $Workspace is missing" }
$info = Get-Json "$Rustrag/workspaces/$Workspace"
Write-Host ("workspaces: " + (($workspaces.name) -join ", "))
Write-Host ("$Workspace documents: " + $info.documents + ", chunks: " + $info.chunks + ", vectors: " + $info.vectors)

Write-Host "== OpenAI bridge" -ForegroundColor Cyan
$bridgeHealth = Get-Json "$Bridge/health"
Write-Host ("health: " + ($bridgeHealth | ConvertTo-Json -Compress))
if (-not $env:BRIDGE_API_KEY) { throw "set BRIDGE_API_KEY: the OpenAI bridge requires a key" }
$bridgeModels = Invoke-RestMethod -Uri "$Bridge/v1/models" -TimeoutSec 30 `
    -Headers @{ Authorization = "Bearer $($env:BRIDGE_API_KEY)" }
if ($bridgeModels.data.id -notcontains "rustrag") { throw "OpenAI bridge does not advertise the rustrag model" }
Write-Host ("models: " + (($bridgeModels.data.id) -join ", "))

Write-Host "OK" -ForegroundColor Green
