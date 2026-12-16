param(
    [string]$RunDir = 'D:\mproject\artifacts\large_models\run_20261210_03'
)

$Host.UI.RawUI.WindowTitle = 'SeamGuard - Live Model Training'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$activeStage = ''
$reader = $null
$lastStatus = ''
Write-Host 'Live training monitor. Closing this window does not stop training.' -ForegroundColor Cyan
Write-Host "Run: $RunDir"

try {
    while ($true) {
        try {
            $state = Get-Content -LiteralPath (Join-Path $RunDir 'status.json') -Raw | ConvertFrom-Json
        } catch {
            Start-Sleep -Seconds 1
            continue
        }
        $summary = ($state.PSObject.Properties | ForEach-Object { "$($_.Name): $($_.Value.status)" }) -join ' | '
        if ($summary -ne $lastStatus) {
            Write-Host "`n$summary" -ForegroundColor Cyan
            $lastStatus = $summary
        }
        $running = $state.PSObject.Properties | Where-Object { $_.Value.status -eq 'running' } | Select-Object -First 1
        if ($running -and $running.Name -ne $activeStage) {
            if ($reader) { $reader.Dispose(); $reader = $null }
            $logPath = Join-Path (Join-Path $RunDir $running.Name) 'train.log'
            if (Test-Path -LiteralPath $logPath) {
                $stream = [System.IO.File]::Open($logPath, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
                $reader = [System.IO.StreamReader]::new($stream, [System.Text.Encoding]::UTF8)
                $activeStage = $running.Name
                Write-Host "`n=== $activeStage ===" -ForegroundColor Green
                # Show recent progress, then follow only newly appended output.
                $initial = $reader.ReadToEnd()
                $recent = ($initial -split "`r?`n" | Select-Object -Last 15) -join "`n"
                Write-Host ($recent -replace '\x1B\[[0-?]*[ -/]*[@-~]', '')
            }
        }
        if ($reader) {
            $chunk = $reader.ReadToEnd()
            if ($chunk.Length -gt 0) {
                [Console]::Write(($chunk -replace '\x1B\[[0-?]*[ -/]*[@-~]', ''))
            }
        }
        if (-not $running) {
            $failed = $state.PSObject.Properties | Where-Object { $_.Value.status -eq 'failed' }
            $pending = $state.PSObject.Properties | Where-Object { $_.Value.status -eq 'queued' }
            if ($failed -or -not $pending) {
                Write-Host "`nQueue stopped. $summary" -ForegroundColor Yellow
                break
            }
        }
        Start-Sleep -Seconds 1
    }
} finally {
    if ($reader) { $reader.Dispose() }
}
