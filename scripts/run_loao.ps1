# Leave-one-attack-out: one model per held-out attack group, then evaluate each.
#
#   powershell -File scripts/run_loao.ps1                                   # debiased
#   powershell -File scripts/run_loao.ps1 -Config configs/debiased_compact.yaml
#
# Re-running skips groups whose report.json already exists. A failed training
# (e.g. a transient CUDA OOM when another app grabs GPU memory) is retried from
# scratch up to 3 times. A watchdog kills a training that writes no new epoch for
# $StallMinutes: after a CUDA error the process once hung on exit for hours, which
# blocked the retry.
param(
    [string]$Config = "configs/debiased.yaml",
    [int]$Epochs = 10,
    [int]$StallMinutes = 25
)
$py = "$HOME\.venvs\kyc-liveness\Scripts\python.exe"
$name = (Select-String -Path $Config -Pattern '^run_name:\s*(\S+)').Matches[0].Groups[1].Value

function Invoke-Training([string]$group, [string]$run) {
    $argList = @("scripts/train.py", $Config, "--hold-out", $group, "--epochs", "$Epochs")
    $p = Start-Process -FilePath $py -ArgumentList $argList -NoNewWindow -PassThru
    $null = $p.Handle  # cache the handle, or ExitCode stays empty after exit
    $started = Get-Date
    while (-not $p.HasExited) {
        Start-Sleep 30
        $log = "$run/metrics.csv"
        $last = if (Test-Path $log) { (Get-Item $log).LastWriteTime } else { $started }
        if (((Get-Date) - $last).TotalMinutes -gt $StallMinutes) {
            Write-Host "no new epoch for $StallMinutes min: killing training $group"
            taskkill /T /F /PID $p.Id | Out-Null
            return 1
        }
    }
    $p.WaitForExit()
    return $p.ExitCode
}

foreach ($g in "print", "replay", "paper_cut", "3d_mask") {
    $run = "runs/${name}_loao_$g"
    if (Test-Path "$run/report.json") { Write-Host "skip $g (done)"; continue }
    $ok = $false
    foreach ($attempt in 1..3) {
        if (Test-Path $run) { Remove-Item -Recurse -Force $run }
        $code = Invoke-Training $g $run
        if ($code -eq 0) { $ok = $true; break }
        Write-Host "training $g failed (attempt $attempt, exit $code), retrying in 60 s"
        Start-Sleep 60
    }
    if (-not $ok) { throw "training failed 3 times for $g" }
    & $py scripts/evaluate.py $run --n-boot 300
    if ($LASTEXITCODE -ne 0) { throw "evaluation failed for $g" }
}
