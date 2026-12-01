# Write dist/SHA256SUMS and, when a key is configured, its detached signature.
#
# Set GPG_KEY_ID (or RUSTRAG_GPG_KEY) to a key id/fingerprint in the local GPG
# keyring. With no key the checksums are still written; RUSTRAG_REQUIRE_SIGNING=1
# turns a missing key into an error for a release build.
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$dist = Join-Path $root "dist"
$files = @(Get-ChildItem -Path $dist -File | Where-Object {
    $_.Extension -in ".deb", ".rpm", ".zip"
} | Sort-Object Name)
if ($files.Count -eq 0) { throw "no packages in $dist" }

$lines = foreach ($file in $files) {
    $hash = (Get-FileHash -Algorithm SHA256 -Path $file.FullName).Hash.ToLowerInvariant()
    "$hash  $($file.Name)"
}
$sums = Join-Path $dist "SHA256SUMS"
[System.IO.File]::WriteAllLines($sums, $lines)
Write-Host "wrote $sums ($($files.Count) files)"

$key = if ($env:GPG_KEY_ID) { $env:GPG_KEY_ID } else { $env:RUSTRAG_GPG_KEY }
if (-not $key) {
    if ($env:RUSTRAG_REQUIRE_SIGNING -eq "1") {
        throw "RUSTRAG_REQUIRE_SIGNING=1 but GPG_KEY_ID is not set"
    }
    Write-Host "GPG_KEY_ID is not set; skipping the detached signature"
    exit 0
}

$signature = Join-Path $dist "SHA256SUMS.asc"
gpg --batch --yes --armor --local-user $key --detach-sign --output $signature $sums
if ($LASTEXITCODE -ne 0) { throw "gpg --detach-sign failed" }
gpg --verify $signature $sums
if ($LASTEXITCODE -ne 0) { throw "gpg --verify failed" }
Write-Host "signed $signature"
