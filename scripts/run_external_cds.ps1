# External validation on CD&S (Purdue field maize).
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_external_cds.ps1
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_external_cds.ps1 -SkipDownload
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_external_cds.ps1 -NoTTA
#
# The download is about 3.7 GB (1,571 raw field images). It resumes safely.
param(
    [switch]$SkipDownload,
    [switch]$NoTTA,
    [int]$Folds = 5
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    throw "Python not found at $py"
}

if (-not $SkipDownload) {
    Write-Host "=== 1/3 Downloading CD&S Dataset_Original from OSF ===" -ForegroundColor Cyan
    & $py "src\download_external.py"
    if ($LASTEXITCODE -ne 0) { throw "download_external.py failed" }
}

Write-Host "=== 2/3 Building leakage-audited external manifest ===" -ForegroundColor Cyan
& $py "src\build_external_manifest.py"
if ($LASTEXITCODE -ne 0) { throw "build_external_manifest.py failed" }

Write-Host "=== 3/3 Zero-shot evaluation of the frozen 5-fold cwls model ===" -ForegroundColor Cyan
$args = @("src\evaluate_external.py", "--folds", "$Folds")
if ($NoTTA) { $args += "--no-tta" }
& $py @args
if ($LASTEXITCODE -ne 0) { throw "evaluate_external.py failed" }

Write-Host ""
Write-Host "Done. Read:" -ForegroundColor Green
Write-Host "  docs\results\external_cds_summary.md"
Write-Host "  docs\results\external_cds_metrics.json"
Write-Host "  docs\figures\external_cds_*.png"
