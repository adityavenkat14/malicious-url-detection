# Sequential, resumable training of Model A and Model B over all splits/seeds.
# Order: domain -> random -> temporal; A and B alternate so paired comparisons accumulate early.
# Re-running skips finished runs (--skip-existing). Usage (from the project root):
#   powershell -ExecutionPolicy Bypass -File scripts\run_dl_experiments.ps1
$ErrorActionPreference = "Continue"
foreach ($split in @("domain", "random", "temporal")) {
    foreach ($seed in @(42, 13, 2024)) {
        foreach ($model in @("urlnet_baseline", "urlnet_pwcnn")) {
            Write-Output "=== $(Get-Date -Format s) START $model $split $seed"
            python train.py --models $model --split-types $split --seeds $seed --skip-existing --no-compare
            Write-Output "=== $(Get-Date -Format s) END $model $split $seed (exit $LASTEXITCODE)"
        }
    }
}
python evaluate.py compare
Write-Output "=== $(Get-Date -Format s) ALL DONE"
