param(
    [string]$OutputPath = ".cache/trained-short-dstar-200k-arbitrary-1k-sharded",
    [int]$IntervalSeconds = 15,
    [switch]$Once
)

$ErrorActionPreference = "Stop"
$needle = Split-Path -Leaf $OutputPath

function Get-TrainingStatus {
    $processes = @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -eq "python.exe" -and $_.CommandLine -like "*$needle*"
    })
    $process = $processes |
        ForEach-Object { Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue } |
        Sort-Object WorkingSet64 -Descending |
        Select-Object -First 1

    $files = @(Get-ChildItem $OutputPath -File -Recurse -ErrorAction SilentlyContinue)
    $bytes = ($files | Measure-Object Length -Sum).Sum
    $progressPath = Join-Path $OutputPath "progress.json"
    $progress = $null
    if (Test-Path $progressPath) {
        try { $progress = Get-Content $progressPath -Raw | ConvertFrom-Json } catch {}
    }
    $historyPath = Join-Path $OutputPath "history.json"
    $epoch = if ($progress) { $progress.state } else { "preparing" }
    if ($progress -and $null -ne $progress.epoch) {
        $epoch = "{0} epoch {1}/{2}" -f $progress.state, $progress.epoch, $progress.epochs
    }
    if (Test-Path $historyPath) {
        try {
            $history = @(Get-Content $historyPath -Raw | ConvertFrom-Json)
            if ($history.Count -gt 0) {
                $epoch = "epoch $($history[-1].epoch)"
            }
        } catch {
            $epoch = "reading history"
        }
    }

    if (-not $process) {
        $epoch = if (Test-Path (Join-Path $OutputPath "metadata.json")) {
            "complete"
        } else {
            "stopped/failed"
        }
    }

    [PSCustomObject]@{
        Time = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        State = $epoch
        ProcessId = if ($process) { $process.Id } else { $null }
        CpuSeconds = if ($process) { [math]::Round($process.CPU, 1) } else { $null }
        RamGB = if ($process) { [math]::Round($process.WorkingSet64 / 1GB, 2) } else { $null }
        Files = $files.Count
        SizeMB = [math]::Round($bytes / 1MB, 1)
        ValidationMSE = if ($progress) { $progress.validation_mse } else { $null }
        BestEpoch = if ($progress) { $progress.best_epoch } else { $null }
    }
}

do {
    Get-TrainingStatus | Format-Table -AutoSize
    $running = @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -eq "python.exe" -and $_.CommandLine -like "*$needle*"
    }).Count -gt 0
    if ($Once -or -not $running) { break }
    Start-Sleep -Seconds $IntervalSeconds
} while ($true)
