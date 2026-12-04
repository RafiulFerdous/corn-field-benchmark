param(
    [ValidateSet('all', 'probs', 'train', 'eval')]
    [string]$Stage = 'all'
)
$ErrorActionPreference = 'Stop'
$py = 'C:\Users\DFIT\Downloads\corn\.venv\Scripts\python.exe'
Set-Location 'C:\Users\DFIT\Downloads\corn'

function Invoke-Eval {
    param([string]$Run, [int]$Fold, [string]$Tag, [string]$Suffix = '', [switch]$Tta)
    $dir = "experiments/runs/${Run}_fold${Fold}${Suffix}"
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

if ($Stage -in @('all', 'probs')) {
    foreach ($run in @('custom_cnn', 'efficientnet_b0', 'mobilenetv3small')) {
        foreach ($fold in 0..4) {
            Invoke-Eval -Run $run -Fold $fold -Tag 'base'
            Invoke-Eval -Run $run -Fold $fold -Tag 'tta' -Tta
        }
    }

    Write-Host "`n=== per-fold ensembles ===" -ForegroundColor Green
    & $py 'src/ensemble.py' --probs-tag base --out-tag ensemble_base
    & $py 'src/ensemble.py' --probs-tag tta --out-tag ensemble_tta
    & $py 'src/ensemble.py' --runs efficientnet_b0 mobilenetv3small --probs-tag tta --out-tag ensemble_tta_en_mnv3
}

if ($Stage -in @('all', 'train')) {
    Write-Host "`n=== EfficientNet-B0 + class weights + label smoothing, 5 folds ===" -ForegroundColor Green
    & $py 'src/run_all_folds.py' --skip-existing --only efficientnet_b0 `
        --run-suffix _cwls --out-tag _cwls `
        --set class_weights=true --set label_smoothing=0.1
    if ($LASTEXITCODE -ne 0) { throw 'class-weighted training failed' }
}

if ($Stage -in @('all', 'eval')) {
    foreach ($fold in 0..4) {
        Invoke-Eval -Run 'efficientnet_b0' -Suffix '_cwls' -Fold $fold -Tag 'base'
        Invoke-Eval -Run 'efficientnet_b0' -Suffix '_cwls' -Fold $fold -Tag 'tta' -Tta
    }

    Write-Host "`n=== class-weighted model: pooled TTA metrics ===" -ForegroundColor Green
    & $py 'src/ensemble.py' --runs 'efficientnet_b0:_cwls' --probs-tag tta --out-tag cwls_tta

    Write-Host "`n=== ensemble: weighted EfficientNet + baseline MobileNet/CNN ===" -ForegroundColor Green
    & $py 'src/ensemble.py' --runs 'efficientnet_b0:_cwls' 'mobilenetv3small' 'custom_cnn' `
        --probs-tag tta --out-tag ensemble_tta_cwls

    Write-Host "`n=== paired model comparison ===" -ForegroundColor Green
    & $py 'src/compare_models.py' --tag tta --out-tag stage_a `
        --runs 'efficientnet_b0:_cwls' 'efficientnet_b0' 'mobilenetv3small' 'custom_cnn'
}

Write-Host "`nDONE ($Stage)" -ForegroundColor Green
