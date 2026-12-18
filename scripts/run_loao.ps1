# Leave-one-attack-out: one model per held-out attack group, then evaluate each.
# Built on the debiased config so the shortcut fix is in place.
# Re-running skips groups whose report.json already exists.
$py = "$HOME\.venvs\kyc-liveness\Scripts\python.exe"
foreach ($g in "print", "replay", "paper_cut", "3d_mask") {
    $run = "runs/debiased_mnv3s_loao_$g"
    if (Test-Path "$run/report.json") { Write-Host "skip $g (done)"; continue }
    & $py scripts/train.py configs/debiased.yaml --hold-out $g --epochs 10
    if ($LASTEXITCODE -ne 0) { throw "training failed for $g" }
    & $py scripts/evaluate.py $run --n-boot 300
    if ($LASTEXITCODE -ne 0) { throw "evaluation failed for $g" }
}
