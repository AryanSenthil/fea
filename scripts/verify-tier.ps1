# Run one verification tier unattended; made to be started by a scheduler or by hand:
#   scripts\verify-tier.ps1 T0     per commit: the ten quick cases
#   scripts\verify-tier.ps1 T1     nightly: adds the NAFEMS, nonlinear and most impact cases
#   scripts\verify-tier.ps1 T2     weekly: every case
# More options come behind the tier, for example:
#   scripts\verify-tier.ps1 T1 --resume
#   scripts\verify-tier.ps1 T0 --backends inhouse --max-hours 0.5
#   scripts\verify-tier.ps1 T0 --help
# The report goes into a dated folder under <workspace>\verify. Exit codes: 0 all inside their bands, 1 a target
# missed, 2 wrong command line, 3 something could not be checked, 4 the run broke, 5 ended at its time limit.
# This script starts nothing by itself and registers no task.
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    Write-Host "Not found: $python" -ForegroundColor Red
    Write-Host 'hint: a fresh clone is set up once with scripts\setup.ps1; README.md has the steps'
    exit 4
}
& $python -m fea.verify.tier $args
exit $LASTEXITCODE
