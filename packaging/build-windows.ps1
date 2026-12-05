# Build the portable Windows x64 archive on a Windows host.
#
# Produces dist/rustrag_<version>_windows_x64.zip with rustrag.exe, the docs and
# the bundled dictionary data. The binary finds the dictionary next to itself,
# so the unpacked archive works without arguments or environment variables.
#
# Usage (PowerShell):
#   pwsh -File packaging/build-windows.ps1
#   powershell -ExecutionPolicy Bypass -File packaging/build-windows.ps1
#
# The cross-compiling variant for Linux/Git Bash remains build-windows.sh.
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$version = (Select-String -Path "Cargo.toml" -Pattern '^version = "(.+)"').Matches[0].Groups[1].Value
Write-Host "building rustrag $version for Windows x64"

# The release exe must carry its version information and manifest (build.rs):
# a missing rc.exe is an error here, not a warning.
$env:RUSTRAG_REQUIRE_RESOURCES = "1"
cargo build --offline --release --features migrate-mongodb,migrate-parquet
if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }

$stage = Join-Path $root "dist/windows"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force (Join-Path $stage "data") | Out-Null

Copy-Item "target/release/rustrag.exe" $stage
# Authenticode signature; without a certificate the exe stays unsigned (sign-exe.ps1).
& (Join-Path $PSScriptRoot "sign-exe.ps1") (Join-Path $stage "rustrag.exe")
Copy-Item "README.md", "LICENSE", "data/README.md" $stage
Copy-Item "data/ru.lrdict.gz" (Join-Path $stage "data")
Copy-Item "data/ru_context.tsv.gz" (Join-Path $stage "data")
Copy-Item "data/ru_context_perceptron.tsv.gz" (Join-Path $stage "data")

$zip = Join-Path $root "dist/rustrag_${version}_windows_x64.zip"
if (Test-Path $zip) { Remove-Item -Force $zip }
Compress-Archive -Path (Join-Path $stage "*") -DestinationPath $zip -CompressionLevel Optimal
Write-Host ("built {0} ({1:N1} MB)" -f $zip, ((Get-Item $zip).Length / 1MB))

# Smoke test: unpack elsewhere, check the binary and the bundled dictionary.
$verify = Join-Path $root "dist/windows-verify"
if (Test-Path $verify) { Remove-Item -Recurse -Force $verify }
Expand-Archive -Path $zip -DestinationPath $verify
Push-Location $verify
try {
    $reported = & .\rustrag.exe --version
    if ($LASTEXITCODE -ne 0) { throw "rustrag --version failed" }
    Write-Host "version: $reported"
    $info = (Get-Item .\rustrag.exe).VersionInfo
    if ($info.ProductVersion -ne $version -or $info.ProductName -ne "RustRAG") {
        throw "rustrag.exe has no version information (ProductVersion '$($info.ProductVersion)')"
    }

    $sample = Join-Path $verify "sample.txt"
    Set-Content -Path $sample -Encoding utf8 -Value "RustRAG portable archive smoke test. The quick brown fox jumps over the lazy dog."
    $chunks = (& .\rustrag.exe chunk -p spec -c lightrag $sample) -join "`n"
    if ($LASTEXITCODE -ne 0 -or $chunks -notmatch '"content"') {
        throw "chunk smoke test failed: $chunks"
    }

    & .\rustrag.exe dict info --dict .\data\ru.lrdict.gz | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "bundled dictionary check failed" }
    Write-Host "binary and bundled data: ok"
} finally {
    Pop-Location
}
Remove-Item -Recurse -Force $verify
Write-Host "windows archive verified"
