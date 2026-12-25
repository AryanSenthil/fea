# Run the tests of this project:
#   scripts\test.ps1               the whole suite (about seven minutes on ten workers)
#   scripts\test.ps1 -Smoke        a short check of every package, without the graphics card
#   scripts\test.ps1 -Card         for a new machine: the graphics card starts, and one solve on it per engine
#   scripts\test.ps1 -T0           the per-commit verification tier, without the graphics card
#   scripts\test.ps1 -Complete     stops when the card, CalculiX or the reference solvers are missing, whose tests skip
#                                  otherwise, and lists every test that still skipped, with its reason
# Switches together run their sets together. The lists are in tests\suite_sets.py.
# Anything else goes to pytest and comes last, so it wins over the settings here:
#   scripts\test.ps1 -Smoke -n 4   scripts\test.ps1 tests\mesh
# The exit code is the one of pytest: 0 when every test passed.
param([switch]$Smoke, [switch]$Card, [switch]$T0, [switch]$Complete)

$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    Write-Host "Not found: $python" -ForegroundColor Red
    exit 1
}

$run = @('-n', '10', '--dist', 'loadfile', '-q', '-p', 'no:cacheprovider', '-o', 'addopts=', '--timeout=900')
if ($Complete) { $run += @('--complete', '-rs') }
$sets = @()
if ($Smoke) { $sets += 'smoke' }
if ($Card) { $sets += 'smoke_gpu' }
if ($T0) { $sets += 't0' }

$device = $env:FEA_GPU_DEVICE
$code = 1
Push-Location $root
try {
    if ($sets) {
        # Only the listed files are collected; -m then drops their tests that are not in the set.
        $listed = & $python 'tests\suite_sets.py' $sets
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        $run += @('-m', ($sets -join ' or ')) + $listed
        if (-not $Card) { $env:FEA_GPU_DEVICE = 'none' }
    }
    & $python -m pytest $run $args
    $code = $LASTEXITCODE
}
finally {
    $env:FEA_GPU_DEVICE = $device
    Pop-Location
}
exit $code
