param(
    [ValidateSet('all', 'train', 'eval')]
    [string]$Stage = 'all'
)
$ErrorActionPreference = 'Stop'
$py = 'C:\Users\DFIT\Downloads\corn\.venv\Scripts\python.exe'
Set-Location 'C:\Users\DFIT\Downloads\corn'

function Invoke-Eval {
    param([string]$Run, [int]$Fold, [string]$Tag, [switch]$Tta)
    $dir = "experiments/runs/${Run}_fold${Fold}"
    $npz = Join-Path $dir "probs_$Tag.npz"
    $done = Get-ChildItem $dir -Filter "*_${Tag}_metrics.json" -ErrorAction SilentlyContinue
    if ((Test-Path $npz) -and $done) {
        Write-Host "[skip] $Run fold $Fold ($Tag)" -ForegroundColor DarkGray
        return
    }
    Write-Host ">>> eval $Run fold $Fold ($Tag)" -ForegroundColor Cyan
    $arguments = @('src/evaluate_torch.py', '--model', "$dir/best.pt",
                   '--split', "data/splits/split_fold_${Fold}.csv",
                   '--save-probs', '--tag', $Tag)
    if ($Tta) { $arguments += '--tta' }
    & $py @arguments
    if ($LASTEXITCODE -ne 0) { throw "evaluate failed: $Run fold $Fold ($Tag)" }
}

if ($Stage -in @('all', 'train')) {
    Write-Host "`n=== Stage B: EfficientNet-B0 at 288 px (warm-start from 224 px cwls) ===" -ForegroundColor Green
    & $py 'src/run_all_folds.py' --skip-existing `
        --configs efficientnet_b0_288.yaml `
        --out-tag _288 `
        --init-template 'experiments/runs/efficientnet_b0_fold{fold}_cwls/best.pt'
    if ($LASTEXITCODE -ne 0) { throw 'Stage B training failed' }
}

if ($Stage -in @('all', 'eval')) {
    foreach ($fold in 0..4) {
        Invoke-Eval -Run 'efficientnet_b0_288' -Fold $fold -Tag 'base'
        Invoke-Eval -Run 'efficientnet_b0_288' -Fold $fold -Tag 'tta' -Tta
    }

    Write-Host "`n=== Stage B: pooled TTA metrics ===" -ForegroundColor Green
    & $py 'src/ensemble.py' --runs efficientnet_b0_288 --probs-tag tta --out-tag b288_tta

    Write-Host "`n=== Stage B vs Stage A vs baseline (paired tests) ===" -ForegroundColor Green
    & $py 'src/compare_models.py' --tag tta --out-tag stage_b `
        --runs 'efficientnet_b0_288' 'efficientnet_b0:_cwls' 'efficientnet_b0' 'mobilenetv3small' 'custom_cnn'

    Write-Host "`n=== refresh consolidated table ===" -ForegroundColor Green
    & $py 'src/collect_results.py'
}

Write-Host "`nDONE ($Stage)" -ForegroundColor Green
