# Pre-publication check of the packages in dist/ against reputation services.
#
# For every package this prints the SHA-256 and the lookup links of Kaspersky OpenTIP
# and VirusTotal. With VIRUSTOTAL_API_KEY set it also asks VirusTotal for the report of
# that hash (a lookup only: nothing is uploaded) and fails when an engine reports the
# file as malicious. A hash VirusTotal has not seen is a warning: upload the file by
# hand, wait for the verdicts and run the script again.
#
# False positives are reported to the vendor (Kaspersky: https://opentip.kaspersky.com,
# "Report a false positive" of the file report; others through VirusTotal "Comment").
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$dist = Join-Path $root "dist"
$files = @(Get-ChildItem -Path $dist -File -ErrorAction SilentlyContinue | Where-Object {
    $_.Extension -in ".deb", ".rpm", ".zip", ".exe"
} | Sort-Object Name)
if ($files.Count -eq 0) { throw "no packages in $dist" }

$key = $env:VIRUSTOTAL_API_KEY
$failed = $false
foreach ($file in $files) {
    $hash = (Get-FileHash -Algorithm SHA256 -Path $file.FullName).Hash.ToLowerInvariant()
    Write-Host "$($file.Name)"
    Write-Host "  sha256      $hash"
    Write-Host "  OpenTIP     https://opentip.kaspersky.com/$hash/"
    Write-Host "  VirusTotal  https://www.virustotal.com/gui/file/$hash"
    if (-not $key) { continue }
    try {
        $report = Invoke-RestMethod -Headers @{ "x-apikey" = $key } -Uri "https://www.virustotal.com/api/v3/files/$hash"
    } catch {
        if ($_.Exception.Response -and [int]$_.Exception.Response.StatusCode -eq 404) {
            Write-Warning "  VirusTotal has no report for this file: upload it and run again"
            continue
        }
        throw
    }
    $stats = $report.data.attributes.last_analysis_stats
    Write-Host "  VirusTotal: malicious $($stats.malicious), suspicious $($stats.suspicious), harmless $($stats.harmless), undetected $($stats.undetected)"
    if ($stats.malicious -gt 0) { $failed = $true }
}
if (-not $key) { Write-Host "VIRUSTOTAL_API_KEY is not set: open the links above by hand" }
if ($failed) { throw "an engine reports a package as malicious: investigate, report the false positive, do not publish" }
