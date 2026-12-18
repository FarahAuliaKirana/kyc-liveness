# Everything that needs the machine to itself, strictly one job at a time.
# Two heavy jobs at once exhausted Windows commit memory (each DataLoader worker
# maps the CUDA DLLs, ~1.5 GB) and crashed a LOAO run, so this waits for LOAO and
# then runs the rest in sequence. Each step is skipped if its output exists, so
# the queue can be restarted after an interruption.
$ErrorActionPreference = "Stop"
$py = "$HOME\.venvs\kyc-liveness\Scripts\python.exe"
$deb = "runs/debiased_mnv3s"
$low = "runs/debiased_lowlight_mnv3s"

function Test-Busy {
    $train = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match "scripts[/\\](train|evaluate)\.py" }
    $loao = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" |
        Where-Object { $_.CommandLine -match "run_loao\.ps1" }
    return [bool]($train -or $loao)
}

function Step($name, $done, [scriptblock]$body) {
    if (Test-Path $done) { Write-Host "skip: $name"; return }
    Write-Host "$(Get-Date -Format HH:mm) start: $name"
    & $body
    if ($LASTEXITCODE -ne 0) { throw "$name failed" }
}

while (Test-Busy) {
    Write-Host "$(Get-Date -Format HH:mm) waiting for LOAO to finish..."
    Start-Sleep 300
}

# 1. Quantization (debiased model).
Step "quant sensitivity" "$deb/quant_sensitivity.json" { & $py -W ignore scripts/quant_sensitivity.py $deb }
Step "int8 mixed" "$deb/quant_mixed.json" { & $py -W ignore scripts/quantize.py $deb --variant mixed --with-fp32 --workers 2 }
Step "int8 full" "$deb/quant_full.json" { & $py -W ignore scripts/quantize.py $deb --variant full --workers 2 }
Step "latency" "$deb/latency.json" { & $py -W ignore scripts/benchmark_latency.py $deb }

# 2. Low-light augmentation retrain, then the same evaluation as the debiased model.
Step "train lowlight" "$low/best.pt" { & $py scripts/train.py configs/debiased_lowlight.yaml }
Step "evaluate lowlight" "$low/report.json" { & $py -W ignore scripts/evaluate.py $low }
Step "robustness lowlight" "$low/robustness.json" { & $py -W ignore scripts/eval_robustness.py $low --subjects 150 }
Step "decision lowlight" "$low/decision.json" { & $py -W ignore scripts/decide.py $low }
Write-Host "$(Get-Date -Format HH:mm) queue done"
