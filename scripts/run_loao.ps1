# Leave-one-attack-out: one model per held-out attack group, then evaluate each.
# Built on the debiased config so the shortcut fix is in place.
# Re-running skips groups whose report.json already exists. A failed training
# (e.g. a transient CUDA OOM when another app grabs GPU memory) is retried
# from scratch up to 3 times.
$py = "$HOME\.venvs\kyc-liveness\Scripts\python.exe"
foreach ($g in "print", "replay", "paper_cut", "3d_mask") {
    $run = "runs/debiased_mnv3s_loao_$g"
    if (Test-Path "$run/report.json") { Write-Host "skip $g (done)"; continue }
    $ok = $false
    foreach ($attempt in 1..3) {
        if (Test-Path $run) { Remove-Item -Recurse -Force $run }
        & $py scripts/train.py configs/debiased.yaml --hold-out $g --epochs 10
        if ($LASTEXITCODE -eq 0) { $ok = $true; break }
        Write-Host "training $g failed (attempt $attempt), retrying in 60 s"
        Start-Sleep 60
    }
    if (-not $ok) { throw "training failed 3 times for $g" }
    & $py scripts/evaluate.py $run --n-boot 300
    if ($LASTEXITCODE -ne 0) { throw "evaluation failed for $g" }
}
