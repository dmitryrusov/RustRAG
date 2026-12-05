# Prepares the test directory for the `ldap` compose profile.
#
# Writes random passwords and the LDIF with them into deploy/ldap/.generated/
# (ignored by git). Nothing is overwritten unless -Force is given, because the
# directory keeps the passwords it was first started with.
#
#   powershell -File deploy\ldap\init.ps1
#   docker compose -f deploy/compose.yml --profile ldap up -d --build openldap rustrag-ldap
param([switch]$Force)
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$out = Join-Path $here ".generated"
if ((Test-Path (Join-Path $out "users.ldif")) -and -not $Force) {
    Write-Host "already prepared: $out (use -Force to replace the passwords)"
    return
}
New-Item -ItemType Directory -Force (Join-Path $out "bootstrap") | Out-Null

function New-Secret([int]$length = 20) {
    $alphabet = "abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    $bytes = New-Object byte[] $length
    [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    -join ($bytes | ForEach-Object { $alphabet[$_ % $alphabet.Length] })
}
function Write-Text([string]$path, [string]$text) {
    [IO.File]::WriteAllText($path, $text, (New-Object Text.UTF8Encoding($false)))
}

$names = "admin", "bind", "alice", "bob", "carol", "dave", "api-token"
$secrets = @{}
foreach ($name in $names) { $secrets[$name] = New-Secret 24 }
foreach ($name in $names) { Write-Text (Join-Path $out $name) ($secrets[$name] + "`n") }

$text = (Get-Content (Join-Path $here "users.ldif.tmpl") -Raw -Encoding utf8)
foreach ($pair in @(@("ALICE", "alice"), @("BOB", "bob"), @("CAROL", "carol"), @("DAVE", "dave"))) {
    $text = $text.Replace("@@$($pair[0])_PASSWORD@@", $secrets[$pair[1]])
}
Write-Text (Join-Path $out "bootstrap\10-users.ldif") $text
# TLS: a CA and a server certificate for openldap.rustrag.test. The one the
# image generates for itself is baked in and expires, which a verifying client
# rightly refuses. openssl comes from the same image.
$certs = Join-Path $out "certs"
New-Item -ItemType Directory -Force $certs | Out-Null
$script = @'
set -e
cd /certs
openssl req -x509 -newkey rsa:2048 -nodes -keyout ca.key -out ca.crt -days 825 -subj "/CN=RustRAG test CA"
openssl req -newkey rsa:2048 -nodes -keyout ldap.key -out ldap.csr -subj "/CN=openldap.rustrag.test"
printf "subjectAltName=DNS:openldap.rustrag.test,DNS:openldap,DNS:localhost\nextendedKeyUsage=serverAuth\n" > ext.cnf
openssl x509 -req -in ldap.csr -CA ca.crt -CAkey ca.key -CAcreateserial -out ldap.crt -days 825 -extfile ext.cnf
openssl dhparam -out dhparam.pem 2048 2>/dev/null
chmod 644 ldap.key ca.crt ldap.crt dhparam.pem
rm -f ldap.csr ext.cnf ca.srl
'@
$script = $script.Replace("`r`n", "`n")
Write-Text (Join-Path $certs "make.sh") $script
docker run --rm --entrypoint sh -v "${certs}:/certs" osixia/openldap:1.5.0 /certs/make.sh
if ($LASTEXITCODE -ne 0) { throw "certificate generation failed" }
Remove-Item (Join-Path $certs "make.sh")

Write-Text (Join-Path $out "openldap.env") ("LDAP_ADMIN_PASSWORD=" + $secrets["admin"] + "`n" + "LDAP_READONLY_USER_PASSWORD=" + $secrets["bind"] + "`n" + "LDAP_CONFIG_PASSWORD=" + (New-Secret 24) + "`n")
Copy-Item (Join-Path $here "bootstrap\01-memberof.ldif") (Join-Path $out "bootstrap\01-memberof.ldif") -Force
Write-Host "prepared $out"
Write-Host "passwords of alice (admin), bob and dave (viewers), carol (refused) are in the files of that directory"