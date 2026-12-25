# Start the FEA engine in this window, or stop a running one:
#   scripts\start-engine.ps1
#   scripts\start-engine.ps1 -Stop
# It works in any terminal, also one inside Claude. No admin rights, and nothing outside this window is changed. The
# engine keeps its token in a private file in the folder .fea of your user profile (or FEA_STATE_DIR); this script
# never reads or shows it.
param([switch]$Stop)

$fea = Join-Path (Split-Path -Parent $PSScriptRoot) '.venv\Scripts\fea.exe'
if (-not (Test-Path $fea)) {
    Write-Host "Not found: $fea" -ForegroundColor Red
    Write-Host 'hint: a fresh clone is set up once with scripts\setup.ps1; README.md has the steps'
    exit 1
}
if ($Stop) {
    & $fea stop --output text
    exit $LASTEXITCODE
}

Write-Host 'Starting the engine. It is ready when a line below says "engine listening on".'
Write-Host 'Leave this window open while you work. Ctrl+C stops the engine.'
Write-Host ''
& $fea serve
exit $LASTEXITCODE
