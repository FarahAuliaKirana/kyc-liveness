# Overnight queue for the unseen-attack experiment (configs/debiased_compact.yaml):
#   1. leave-one-attack-out with the auxiliary loss (4 models, same protocol as before)
#   2. the full model, to check that clean in-distribution performance holds
#   3. its evaluation, degradation suite and decision policies
# One GPU job at a time; each step is skipped if its output exists, so the
# queue can be restarted after a crash or a reboot.
$ErrorActionPreference = "Stop"
$py = "$HOME\.venvs\kyc-liveness\Scripts\python.exe"
$cfg = "configs/debiased_compact.yaml"
$run = "runs/debiased_compact_mnv3s"

function Step([string]$label, [string]$done, [scriptblock]$body) {
    if (Test-Path $done) { Write-Host "$(Get-Date -Format HH:mm) skip: $label"; return }
    Write-Host "$(Get-Date -Format HH:mm) start: $label"
    & $body
    if ($LASTEXITCODE -ne 0) { throw "$label failed (exit $LASTEXITCODE)" }
}

& powershell -ExecutionPolicy Bypass -File scripts/run_loao.ps1 -Config $cfg
if ($LASTEXITCODE -ne 0) { throw "LOAO failed" }

Step "train full model" "$run/best.pt" { & $py scripts/train.py $cfg }
Step "evaluate" "$run/report.json" { & $py scripts/evaluate.py $run }
Step "robustness" "$run/robustness.json" { & $py scripts/eval_robustness.py $run --subjects 150 }
Step "decide" "$run/decision.json" { & $py scripts/decide.py $run }
Write-Host "$(Get-Date -Format HH:mm) generalization queue done"
