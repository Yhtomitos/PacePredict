$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath 'C:\GitHub\PacePredict'
$pythonPath = 'C:\GitHub\PacePredict\.venv\Scripts\python.exe'
$processorPath = 'C:\GitHub\PacePredict\scripts\endomondo_process_dataset.py'
$logPath = Join-Path $PSScriptRoot 'download-remaining.log'
$errorPath = Join-Path $PSScriptRoot 'download-remaining.errors.log'
$lockPath = Join-Path $PSScriptRoot 'download-remaining.lock'
$lockHandle = [System.IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None')
try {
    Add-Content -LiteralPath $logPath -Value "$(Get-Date -Format o) Starting remaining cloud extraction"
    while ($true) {
        $progressJson = & $pythonPath -c "import sqlite3,json; c=sqlite3.connect('file:training-data/model-training/processed/era5-cache/cloud-scalars.sqlite?mode=ro',uri=True); print(json.dumps({'completed':c.execute('SELECT COUNT(*) FROM jobs').fetchone()[0],'total':2*c.execute('SELECT COUNT(DISTINCT hour) FROM points').fetchone()[0]})); c.close()"
        if ($LASTEXITCODE -ne 0) { throw 'Unable to read saved cloud progress' }
        $progress = $progressJson | ConvertFrom-Json
        if ($progress.completed -ge $progress.total) {
            Add-Content -LiteralPath $logPath -Value "$(Get-Date -Format o) COMPLETE: all $($progress.total) cloud fields extracted; scalar cache saved"
            break
        }
        & $pythonPath -u $processorPath --cloud-step --cloud-until $progress.total >> $logPath 2>> $errorPath
        if ($LASTEXITCODE -ne 0) { throw 'Extraction stopped; saved progress is retained. Inspect logs before resuming.' }
    }
} catch {
    Add-Content -LiteralPath $logPath -Value "$(Get-Date -Format o) STOPPED: $($_.Exception.Message)"
    throw
} finally {
    $lockHandle.Dispose()
}
