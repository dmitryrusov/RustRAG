# Profile-guided optimization with the rustup llvm-tools.
#
# Builds the library tests with `-Cprofile-generate`, runs them as the training
# workload, merges the profiles and rebuilds the release binary with
# `-Cprofile-use`. Artifacts stay under target/pgo; the normal target/debug and
# target/release directories are untouched.
#
# Usage:
#   pwsh -File scripts/pgo.ps1
#   pwsh -File scripts/pgo.ps1 -Workload "--lib --test ru_context"
param(
    [string]$Workload = "--lib"
)
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$sysroot = (& rustc --print sysroot).Trim()
$llvm = Join-Path $sysroot "lib\rustlib\x86_64-pc-windows-msvc\bin"
$profdata = Join-Path $llvm "llvm-profdata.exe"
if (-not (Test-Path $profdata)) {
    throw "missing $profdata; run: rustup component add llvm-tools"
}

# Native tools write progress to stderr; see coverage.ps1 for the same reason.
$ErrorActionPreference = "Continue"

$out = Join-Path $root "target\pgo"
$data = Join-Path $out "data"
if (Test-Path $out) { Remove-Item -Recurse -Force $out }
New-Item -ItemType Directory -Force $data | Out-Null
$dataSlash = $data.Replace("\", "/")

Write-Host "building the instrumented training workload"
$env:RUSTFLAGS = "-Cprofile-generate=$dataSlash"
$env:LLVM_PROFILE_FILE = Join-Path $data "%m.profraw"
$env:CARGO_TARGET_DIR = Join-Path $out "instrumented"
$argsList = @("test", "--offline") + ($Workload.Split(" ") | Where-Object { $_ })
& cargo @argsList
if ($LASTEXITCODE -ne 0) { throw "training workload failed" }

$profiles = @(Get-ChildItem $data -Filter *.profraw | ForEach-Object { $_.FullName })
if ($profiles.Count -eq 0) { throw "no .profraw files in $data" }
$merged = Join-Path $out "merged.profdata"
& $profdata merge -sparse @profiles -o $merged
if ($LASTEXITCODE -ne 0) { throw "llvm-profdata merge failed" }

Write-Host "building the optimized binary"
# Do not pass -pgo-warn-missing-function: a lib-only profile legitimately has
# no data for main.rs, and the flag prints thousands of lines.
$env:RUSTFLAGS = "-Cprofile-use=$($merged.Replace('\', '/'))"
$env:CARGO_TARGET_DIR = Join-Path $out "release"
& cargo build --offline --release
if ($LASTEXITCODE -ne 0) { throw "release build failed" }

$binary = Join-Path $out "release\release\rustrag.exe"
if (-not (Test-Path $binary)) { $binary = Join-Path $out "release\rustrag.exe" }
if (-not (Test-Path $binary)) { throw "cannot find the PGO binary" }
$version = (& $binary --version) -join " "
if ($LASTEXITCODE -ne 0) { throw "the PGO binary does not start" }

$size = (Get-Item $binary).Length / 1MB
Write-Host ("PGO binary: {0} ({1:N1} MB)" -f $binary, $size)
Write-Host "version: $version"
Write-Host "profile: $merged"
