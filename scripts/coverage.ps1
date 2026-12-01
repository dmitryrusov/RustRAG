# Line coverage for the offline test suite using the rustup llvm-tools.
#
# cargo-llvm-cov is not required: the script rebuilds with
# `-C instrument-coverage`, runs the tests, merges the raw profiles with
# llvm-profdata and feeds the test executables to llvm-cov. Everything is kept
# under target/coverage so a normal build is untouched.
#
# Usage:
#   pwsh -File scripts/coverage.ps1
#   powershell -ExecutionPolicy Bypass -File scripts/coverage.ps1
#
# Live store tests run when RUSTRAG_TEST_*_URL is set, exactly like `cargo test`.
param(
    [string]$TestArgs = "",
    # Reuse target/coverage from a previous run: merge and report without
    # rebuilding or executing the suite.
    [switch]$ReportOnly
)
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$sysroot = (& rustc --print sysroot).Trim()
$llvm = Join-Path $sysroot "lib\rustlib\x86_64-pc-windows-msvc\bin"
$profdata = Join-Path $llvm "llvm-profdata.exe"
$cov = Join-Path $llvm "llvm-cov.exe"
foreach ($tool in @($profdata, $cov)) {
    if (-not (Test-Path $tool)) {
        throw "missing $tool; run: rustup component add llvm-tools"
    }
}

# Native tools write progress and warnings to stderr; under Windows PowerShell
# with ErrorActionPreference=Stop those become terminating errors, so switch to
# Continue and check $LASTEXITCODE explicitly.
$ErrorActionPreference = "Continue"

$out = Join-Path $root "target\coverage"
$build = Join-Path $out "build"
$raw = Join-Path $out "raw"
$extra = @()
if ($TestArgs.Trim()) { $extra = $TestArgs.Split(" ") }

if (-not $ReportOnly) {
    if (Test-Path $out) { Remove-Item -Recurse -Force $out }
    New-Item -ItemType Directory -Force $raw | Out-Null

    $env:RUSTFLAGS = "-C instrument-coverage"
    $env:LLVM_PROFILE_FILE = Join-Path $raw "%p-%m.profraw"
    $env:CARGO_TARGET_DIR = $build

    Write-Host "building the instrumented test binaries"
    & cargo test --offline --no-run --message-format=json @extra 2>$null |
        ForEach-Object {
            try { $message = $_ | ConvertFrom-Json } catch { return }
            if ($message.executable) { $message.executable }
        } | Sort-Object -Unique | Set-Content (Join-Path $out "objects.txt")

    Write-Host "running the test suite"
    & cargo test --offline @extra
    if ($LASTEXITCODE -ne 0) { throw "cargo test failed" }
} elseif (-not (Test-Path (Join-Path $out "objects.txt"))) {
    throw "ReportOnly needs target/coverage from a previous run"
}

$profiles = @(Get-ChildItem $raw -Filter *.profraw | ForEach-Object { $_.FullName })
if ($profiles.Count -eq 0) { throw "no .profraw files in $raw" }
$merged = Join-Path $out "rustrag.profdata"
# Windows caps a command line at 32767 characters and a full test run emits one
# profile per instrumented module (>1500 files), so merge in batches and then
# merge the partial profiles. Passing them all at once fails with
# "The filename or extension is too long".
$partials = @()
$batch = 100
for ($start = 0; $start -lt $profiles.Count; $start += $batch) {
    $end = [Math]::Min($start + $batch - 1, $profiles.Count - 1)
    $part = Join-Path $out "part-$start.profdata"
    & $profdata merge -sparse @($profiles[$start..$end]) -o $part
    if ($LASTEXITCODE -ne 0) { throw "llvm-profdata merge batch $start failed" }
    $partials += $part
}
if ($partials.Count -eq 1) {
    Move-Item -Force $partials[0] $merged
} else {
    & $profdata merge -sparse @partials -o $merged
    if ($LASTEXITCODE -ne 0) { throw "llvm-profdata final merge failed" }
}
Get-ChildItem $out -Filter "part-*.profdata" | Remove-Item -Force -ErrorAction SilentlyContinue

$objects = @(Get-Content (Join-Path $out "objects.txt") |
    Where-Object { $_ -and (Test-Path $_) } |
    ForEach-Object { "-object=$_" })
if ($objects.Count -eq 0) { throw "no test executables to report on" }

$report = Join-Path $out "report.txt"
# llvm-cov warns about mismatched profile data on stderr; keep it in a file so
# Windows PowerShell does not turn the warning into a non-zero exit code.
$covErrors = Join-Path $out "llvm-cov.err"
& $cov report "--instr-profile=$merged" `
    "--ignore-filename-regex=(\\\.cargo\\|/rustc/)" @objects 2> $covErrors |
    Set-Content $report
if ($LASTEXITCODE -ne 0) { throw "llvm-cov report failed" }

$total = Get-Content $report | Where-Object { $_ -match '^TOTAL' } | Select-Object -Last 1
Write-Host ""
Write-Host "report: $report"
Write-Host $total

# The TOTAL line is: Regions Missed Count Cover | Functions ... | Lines ...
if ($total -match '^\s*TOTAL\s+\S+\s+\S+\s+([\d.]+)%\s+\S+\s+\S+\s+([\d.]+)%\s+\S+\s+\S+\s+([\d.]+)%') {
    $line = [double]$Matches[3]
    Write-Host ("line coverage: {0:N2}%" -f $line)
    Set-Content (Join-Path $out "line-coverage.txt") ("{0:N2}" -f $line)
} else {
    Write-Warning "could not parse the TOTAL line"
}
