# Quantize and benchmark the debiased model, but only once no training is running:
# two heavy jobs at once exhausted Windows commit memory (each DataLoader worker
# maps the CUDA DLLs, ~1.5 GB) and crashed the LOAO training.
$py = "$HOME\.venvs\kyc-liveness\Scripts\python.exe"
$run = "runs/debiased_mnv3s"
function Test-Training {
    $p = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match "scripts[/\\](train|evaluate)\.py" }
    return [bool]$p
}
while ((Test-Training) -or (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" |
        Where-Object { $_.CommandLine -match "run_loao\.ps1" })) {
    Write-Host "$(Get-Date -Format HH:mm) waiting for LOAO to finish..."
    Start-Sleep 300
}
& $py -W ignore scripts/quant_sensitivity.py $run
if ($LASTEXITCODE -ne 0) { throw "sensitivity scan failed" }
& $py -W ignore scripts/quantize.py $run --variant mixed --with-fp32 --workers 2
if ($LASTEXITCODE -ne 0) { throw "mixed quantization failed" }
& $py -W ignore scripts/quantize.py $run --variant full --workers 2
if ($LASTEXITCODE -ne 0) { throw "full quantization failed" }
& $py -W ignore scripts/benchmark_latency.py $run
