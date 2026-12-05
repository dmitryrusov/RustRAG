# Создаёт токен API для deploy/compose.auth.yml: deploy/secrets/api-token (в git не попадает).
# Токен показывается только как путь к файлу. Без -Force существующий не меняется:
# новый токен закрывает все открытые сеансы и ломает клиентов со старым.
#
#   powershell -File deploy\auth-init.ps1
param([switch]$Force)
$ErrorActionPreference = "Stop"
$dir = Join-Path $PSScriptRoot "secrets"
$file = Join-Path $dir "api-token"
if ((Test-Path $file) -and -not $Force) {
    Write-Host "token already exists: $file (use -Force to replace it)"
    return
}
New-Item -ItemType Directory -Force $dir | Out-Null
$alphabet = "abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"
$bytes = New-Object byte[] 48
[Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
$token = -join ($bytes | ForEach-Object { $alphabet[$_ % $alphabet.Length] })
[IO.File]::WriteAllText($file, $token + "`n", (New-Object Text.UTF8Encoding($false)))
Write-Host "token written to $file"