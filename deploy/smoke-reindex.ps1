# Smoke test of the indexing path before a long run.
#
#   docker compose -f deploy/compose.yml --profile reindex up -d --no-deps llm embed qdrant postgres rustrag-reindex
#   powershell -ExecutionPolicy Bypass -File deploy\smoke-reindex.ps1
#
# Sends three chunks to the test workspace `gost_smoke` through rustrag-reindex
# with LLM extraction and the same save the real driver uses, then scans the
# rustrag-llm log for a slot context overflow. The `gost` workspace is not touched.

$ErrorActionPreference = "Stop"

$Reindex = "http://127.0.0.1:18084"
$Workspace = "gost_smoke"
$Since = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")

function Get-LlmLog([string[]]$Extra) {
    # llama.cpp logs to stderr; with "Stop" PowerShell 5.1 would throw on it.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & docker logs rustrag-llm @Extra 2>&1 | ForEach-Object { "$_" } }
    finally { $ErrorActionPreference = $previous }
}

function Invoke-Post([string]$Path, $Body) {
    $file = Join-Path $env:TEMP "rustrag-smoke-reindex.json"
    $json = if ($null -eq $Body) { "{}" } else { $Body | ConvertTo-Json -Depth 6 -Compress }
    [IO.File]::WriteAllText($file, $json, (New-Object Text.UTF8Encoding($false)))
    $raw = curl.exe -s -S -X POST "$Reindex$Path" -H "Content-Type: application/json" `
        --data-binary "@$file" --max-time 1800 -w "`n%{http_code}"
    $lines = $raw -split "`n"
    $code = [int]$lines[-1]
    $text = ($lines[0..($lines.Count - 2)] -join "`n")
    if ($code -ge 400) { throw "POST $Path -> HTTP ${code}: $text" }
    if ($text.Trim()) { return $text | ConvertFrom-Json }
}

Write-Host "== Server" -ForegroundColor Cyan
$health = Invoke-RestMethod -Uri "$Reindex/health" -TimeoutSec 30
if ($health.status -ne "healthy") { throw "rustrag-reindex is not healthy" }
if ($health.configuration.llm_binding -eq "none") { throw "rustrag-reindex has no LLM" }
Write-Host ("llm: " + $health.configuration.llm_model + ", embedding: " + $health.configuration.embedding_model)

Write-Host "== Slot context" -ForegroundColor Cyan
$ctx = Get-LlmLog @() | Select-String -Pattern "n_ctx_slot|n_ctx\s*=" | Select-Object -First 2
if ($ctx) { $ctx | ForEach-Object { Write-Host $_.Line } } else { Write-Host "no n_ctx line in the log" }

Write-Host "== Index three chunks into $Workspace" -ForegroundColor Cyan
try { Invoke-Post "/workspaces/$Workspace" $null | Out-Null } catch { if ("$_" -notmatch "exists") { throw } }
$sentence = "Заказчик подаёт заявление на выдачу разрешения на строительство в уполномоченный орган, " +
    "прилагая градостроительный план земельного участка и проектную документацию. "
$long = $sentence * 18
$body = @{
    source   = "smoke/reindex.txt"
    metadata = @{ work = "Smoke"; code = "SMOKE-1" }
    llm      = $true
    save     = $false
    chunks   = @(
        @{ id = "smoke-1"; text = "Разрешение на строительство выдаёт уполномоченный орган местного самоуправления." },
        @{ id = "smoke-2"; text = $long },
        @{ id = "smoke-3"; text = "Срок действия разрешения на строительство определяется проектом организации строительства." }
    )
}
$report = Invoke-Post "/workspaces/$Workspace/chunks" $body
Invoke-Post "/workspaces/$Workspace/save" $null | Out-Null
Write-Host ("chunks: " + $report.chunks + ", entities: " + $report.entities + ", relations: " + $report.relations + ", vectors: " + $report.vectors)
if ($report.chunks -ne 3) { throw "expected 3 chunks, got $($report.chunks)" }
if ($report.entities -lt 1) { throw "the LLM extracted no entities" }
if ($report.vectors -lt 3) { throw "expected 3 vectors, got $($report.vectors)" }

Write-Host "== LLM log since $Since" -ForegroundColor Cyan
$overflow = Get-LlmLog @("--since", $Since) |
    Select-String -Pattern "exceeds the available context|truncated = [1-9]"
if ($overflow) {
    $overflow | Select-Object -First 5 | ForEach-Object { Write-Host $_.Line }
    throw "rustrag-llm reports a context overflow: raise -c or lower --llm-max-tokens"
}
Write-Host "no context overflow in the log"
$gpu = nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>$null
if ($gpu) { Write-Host "GPU memory used/total: $gpu" }

Write-Host "OK" -ForegroundColor Green
