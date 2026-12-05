# Authenticode-sign an executable with signtool and verify the signature.
#
# Usage: pwsh -File packaging/sign-exe.ps1 path\to\rustrag.exe
#
# The certificate is never read from a tracked file. Either of:
#   RUSTRAG_SIGN_PFX         path to a .pfx file (with RUSTRAG_SIGN_PFX_PASSWORD),
#                            or RUSTRAG_SIGN_PFX_BASE64, the file itself in base64 (a CI secret);
#   RUSTRAG_SIGN_THUMBPRINT  SHA-1 thumbprint of a certificate in the Windows store.
# RUSTRAG_SIGN_TIMESTAMP is the RFC 3161 server (default: DigiCert). With no certificate
# the executable is left unsigned; RUSTRAG_REQUIRE_SIGNING=1 turns that into an error,
# as for the GPG signature of the checksums (sign.ps1).
param([Parameter(Mandatory = $true)][string]$Path)
$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { throw "no such file: $Path" }

$pfx = $env:RUSTRAG_SIGN_PFX
$temporary = $null
if (-not $pfx -and $env:RUSTRAG_SIGN_PFX_BASE64) {
    $temporary = Join-Path ([System.IO.Path]::GetTempPath()) ("rustrag-sign-" + [guid]::NewGuid().ToString("N") + ".pfx")
    [System.IO.File]::WriteAllBytes($temporary, [Convert]::FromBase64String($env:RUSTRAG_SIGN_PFX_BASE64))
    $pfx = $temporary
}
$thumbprint = $env:RUSTRAG_SIGN_THUMBPRINT
if (-not $pfx -and -not $thumbprint) {
    if ($env:RUSTRAG_REQUIRE_SIGNING -eq "1") {
        throw "RUSTRAG_REQUIRE_SIGNING=1 but no certificate is configured (RUSTRAG_SIGN_PFX, RUSTRAG_SIGN_PFX_BASE64 or RUSTRAG_SIGN_THUMBPRINT)"
    }
    Write-Host "no signing certificate configured; $Path stays unsigned"
    exit 0
}

function Find-SignTool {
    $command = Get-Command signtool.exe -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    $root = Join-Path ${env:ProgramFiles(x86)} "Windows Kits\10\bin"
    $found = Get-ChildItem -Path $root -Filter signtool.exe -Recurse -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -match "\\x64\\" } |
        Sort-Object FullName -Descending | Select-Object -First 1
    if (-not $found) { throw "signtool.exe not found (install the Windows SDK)" }
    return $found.FullName
}

$timestamp = if ($env:RUSTRAG_SIGN_TIMESTAMP) { $env:RUSTRAG_SIGN_TIMESTAMP } else { "http://timestamp.digicert.com" }
$signtool = Find-SignTool
try {
    $arguments = @("sign", "/fd", "SHA256", "/tr", $timestamp, "/td", "SHA256", "/d", "RustRAG")
    if ($pfx) {
        $arguments += @("/f", $pfx)
        if ($env:RUSTRAG_SIGN_PFX_PASSWORD) { $arguments += @("/p", $env:RUSTRAG_SIGN_PFX_PASSWORD) }
    } else {
        $arguments += @("/sha1", $thumbprint)
    }
    & $signtool @arguments $Path
    if ($LASTEXITCODE -ne 0) { throw "signtool sign failed" }
} finally {
    if ($temporary -and (Test-Path -LiteralPath $temporary)) { Remove-Item -Force $temporary }
}

& $signtool verify /pa /q $Path
if ($LASTEXITCODE -ne 0) { throw "signtool verify failed: $Path" }
$signature = Get-AuthenticodeSignature -FilePath $Path
Write-Host "signed $Path by $($signature.SignerCertificate.Subject)"
