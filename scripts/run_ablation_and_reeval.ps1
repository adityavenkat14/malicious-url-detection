# 1) Exploratory single-seed ablation of the character-in-word aggregator (domain split, seed 42).
#    'sum' (= Model A) and 'cnn' (= Model B) already exist from the main experiment.
# 2) Re-evaluate every run on an otherwise idle machine (clean CPU inference timings) and rebuild tables.
#   powershell -ExecutionPolicy Bypass -File scripts\run_ablation_and_reeval.ps1
$ErrorActionPreference = "Continue"
foreach ($agg in @("mean", "max", "sum_cnn", "bigru")) {
    Write-Output "=== $(Get-Date -Format s) START ablation $agg"
    python train.py --models urlnet_pwcnn --split-types domain --seeds 42 --set model.aggregator=$agg --tag "agg_$agg" --skip-existing --no-compare
    Write-Output "=== $(Get-Date -Format s) END ablation $agg (exit $LASTEXITCODE)"
}
Write-Output "=== $(Get-Date -Format s) START re-evaluation"
python evaluate.py runs
Write-Output "=== $(Get-Date -Format s) ALL DONE"
