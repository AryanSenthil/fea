# Make a fresh clone ready to use:
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -DryRun     say what it would do, change nothing
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1             do it
#
# In order: Python and the packages (.venv, from uv.lock), pixi and the reference solvers (oracle\, from pixi.lock),
# CalculiX (tools\), machine.toml with the compute card, .mcp.json for Claude Code, and the machine check.
# uv itself is not installed here: the script stops and names the command. No admin rights are needed.
#
# Versions, addresses and hashes come from tools.lock.json. A download whose SHA-256 is not the one recorded there is
# removed and the script stops. A step that is already done is skipped, so the script can be run again. An existing
# machine.toml or .mcp.json is never changed.
#
#   -DryRun             only check and print; nothing is installed, downloaded or written. Exit code 1: something is missing.
#   -GpuDevice <n|none> the compute card for a new machine.toml, counted as in nvidia-smi (default: worked out here)
param([switch]$DryRun, [string]$GpuDevice = '')

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$script:missing = @()
# The longest file of the Python environment ends about 145 characters below the project folder, and Windows allows 259.
$maxRootLength = 110

function Write-Step([string]$text) { Write-Host ''; Write-Host "== $text" }

function Stop-Setup([string]$text, [string]$hint = '') {
    Write-Host "STOPPED: $text" -ForegroundColor Red
    if ($hint) { Write-Host "hint: $hint" }
    exit 1
}

# Something the set-up cannot go on without: a dry run notes it and shows the remaining steps, a real run stops.
function Add-Missing([string]$text, [string]$hint) {
    if (-not $DryRun) { Stop-Setup $text $hint }
    Write-Host "MISSING: $text" -ForegroundColor Yellow
    Write-Host "hint: $hint"
    $script:missing += $text
}

function Find-Tool([string]$name) {
    $found = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($found) { return $found.Source }
    return $null
}

# Run a program; stop when it fails.
function Invoke-Tool([string]$exe, [string[]]$arguments) {
    if ($DryRun) { Write-Host "would run: $exe $($arguments -join ' ')"; return }
    Write-Host "running: $exe $($arguments -join ' ')"
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { Stop-Setup "'$exe $($arguments -join ' ')' ended with exit code $LASTEXITCODE" 'its own message is above; run this script again when it is solved' }
}

function Test-Hash([string]$file, [string]$sha256) {
    return (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -eq $sha256
}

# The archive of an entry of tools.lock.json in the folder $folder, with its hash checked. Returns its path.
function Get-Archive($entry, [string]$folder) {
    if (-not $entry.url -or $entry.sha256 -notmatch '^[0-9A-Fa-f]{64}$') { Stop-Setup 'tools.lock.json has no address or no SHA-256 for an archive' 'take tools.lock.json from the repository again' }
    $archive = Join-Path $folder (Split-Path -Leaf ([Uri]$entry.url).AbsolutePath)
    if (Test-Path -LiteralPath $archive) {
        if (-not (Test-Hash $archive $entry.sha256)) { Stop-Setup "$archive does not have the SHA-256 of tools.lock.json; it was not unpacked" 'delete that file and run this script again to download it' }
        Write-Host "hash matches tools.lock.json: $archive"
        return $archive
    }
    if ($DryRun) {
        Write-Host "would download: $($entry.url)"
        Write-Host "would check its SHA-256: $($entry.sha256)"
        return $archive
    }
    New-Item -ItemType Directory -Force -Path $folder | Out-Null
    $part = "$archive.part"
    Write-Host "downloading: $($entry.url)"
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    try { (New-Object Net.WebClient).DownloadFile($entry.url, $part) }
    catch {
        Remove-Item -LiteralPath $part -Force -ErrorAction SilentlyContinue
        Stop-Setup "the download failed: $($_.Exception.Message)" "check the connection, or put the file at $archive yourself and run this script again"
    }
    if (-not (Test-Hash $part $entry.sha256)) {
        $got = (Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash
        Remove-Item -LiteralPath $part -Force
        Stop-Setup "the download has SHA-256 $got, and tools.lock.json says $($entry.sha256); it was removed" 'do not use that file; find out why it changed before you go on'
    }
    Move-Item -LiteralPath $part -Destination $archive
    Write-Host 'hash matches tools.lock.json'
    return $archive
}

# Unpack $archive and put the folder that holds $exeName at $target, which must not exist yet.
function Expand-Tool([string]$archive, [string]$exeName, [string]$target) {
    if ($DryRun) { Write-Host "would unpack: $archive -> $target"; return }
    $unpacked = "$target.unpacking"
    if (Test-Path -LiteralPath $unpacked) { Stop-Setup "$unpacked is left from an earlier run" 'delete that folder and run this script again' }
    Expand-Archive -LiteralPath $archive -DestinationPath $unpacked
    $exe = @(Get-ChildItem -LiteralPath $unpacked -Recurse -File -Filter $exeName)
    if ($exe.Count -ne 1) { Stop-Setup "$archive holds $($exe.Count) files named $exeName, not one" "look into $unpacked, and delete it before the next run" }
    if ($exe[0].DirectoryName -eq (Get-Item -LiteralPath $unpacked).FullName) { Move-Item -LiteralPath $unpacked -Destination $target }
    else {
        Move-Item -LiteralPath $exe[0].DirectoryName -Destination $target
        Remove-Item -LiteralPath $unpacked -Recurse -Force
    }
    Write-Host "unpacked: $target"
}

# --- the folder and its lock files
Write-Step 'Project folder'
foreach ($name in 'pyproject.toml', 'uv.lock', 'tools.lock.json', '.python-version', 'oracle\pixi.toml', 'oracle\pixi.lock', 'docs\mcp.json.example', 'scripts\env.ps1') {
    if (-not (Test-Path -LiteralPath (Join-Path $root $name))) { Stop-Setup "$name is not in $root" 'this script belongs in the folder scripts of a complete clone' }
}
if ($root.Length -gt $maxRootLength) { Stop-Setup "the path of the project folder has $($root.Length) characters: $root" "move the project to a path of at most $maxRootLength characters; Windows and CalculiX refuse longer file paths" }
$lock = Get-Content -LiteralPath (Join-Path $root 'tools.lock.json') -Raw | ConvertFrom-Json
$python = (Get-Content -LiteralPath (Join-Path $root '.python-version') -Raw).Trim()
if ($python -ne $lock.python.version) { Stop-Setup ".python-version says $python and tools.lock.json says $($lock.python.version)" 'the two files must name one version' }
$machineToml = Join-Path $root 'machine.toml'
$machine = ''
if (Test-Path -LiteralPath $machineToml) { $machine = [IO.File]::ReadAllText($machineToml) }
Write-Host $root
if ($DryRun) { Write-Host 'Dry run: nothing is installed, downloaded or written.' }

# --- Python and the packages
Write-Step "Python $python and the packages of uv.lock (.venv)"
. (Join-Path $PSScriptRoot 'env.ps1')
$uv = Find-Tool 'uv'
if (-not $uv) {
    Add-Missing 'uv was not found' "install it with 'winget install --id astral-sh.uv -e --version $($lock.uv.version)', open a new window and run this script again"
    $uv = 'uv'
}
else {
    $have = "$(& $uv --version)"
    if ($have -notmatch "^uv $([regex]::Escape($lock.uv.version))\b") { Write-Host "note: this is '$have'; tools.lock.json names uv $($lock.uv.version). uv stops by itself if pyproject.toml does not allow it." -ForegroundColor Yellow }
}
Invoke-Tool $uv @('python', 'install', $python)
Invoke-Tool $uv @('sync', '--locked', '--project', $root)

# --- pixi and the reference solvers
Write-Step 'Reference solvers of oracle\pixi.lock (CalculiX with SPOOLES, MUMPS, CHOLMOD)'
if ($machine -match '(?m)^\s*oracle_env\s*=') { Write-Host 'left out: machine.toml names another place for them (oracle_env)' }
else {
    $pixi = Find-Tool 'pixi'
    if (-not $pixi) {
        $bin = Join-Path $env:USERPROFILE '.local\bin'
        $pixi = Join-Path $bin 'pixi.exe'
        $unpackTo = Join-Path $root 'tools\pixi'
        if (-not $DryRun -and (Test-Path -LiteralPath $unpackTo)) { Stop-Setup "$unpackTo is left from an earlier run" 'delete that folder and run this script again' }
        $archive = Get-Archive $lock.pixi (Join-Path $root 'tools')
        Expand-Tool $archive 'pixi.exe' $unpackTo
        if ($DryRun) { Write-Host "would move: pixi.exe -> $pixi" }
        else {
            New-Item -ItemType Directory -Force -Path $bin | Out-Null
            Move-Item -LiteralPath (Join-Path $unpackTo 'pixi.exe') -Destination $pixi
            Remove-Item -LiteralPath $unpackTo -Recurse -Force
        }
    }
    else {
        $have = "$(& $pixi --version)"
        if ($have -notmatch "^pixi $([regex]::Escape($lock.pixi.version))\b") { Write-Host "note: this is '$have'; tools.lock.json names pixi $($lock.pixi.version)." -ForegroundColor Yellow }
    }
    Invoke-Tool $pixi @('install', '--locked', '--manifest-path', (Join-Path $root 'oracle\pixi.toml'))
}

# --- CalculiX
Write-Step "CalculiX $($lock.ccx_multisolver.version)"
$ccxFolder = Join-Path $root ($lock.ccx_multisolver.unpacked_to -replace '/', '\')
if ($machine -match '(?m)^\s*ccx_multisolver\s*=') { Write-Host 'left out: machine.toml names another place for it (ccx_multisolver)' }
elseif (Test-Path -LiteralPath (Join-Path $ccxFolder 'ccx.exe')) { Write-Host "already there: $ccxFolder" }
elseif (Test-Path -LiteralPath $ccxFolder) { Stop-Setup "$ccxFolder is there and holds no ccx.exe" 'delete or rename that folder and run this script again' }
else { Expand-Tool (Get-Archive $lock.ccx_multisolver (Join-Path $root 'tools')) 'ccx.exe' $ccxFolder }

# --- machine.toml
Write-Step 'machine.toml (the compute card)'
if (Test-Path -LiteralPath $machineToml) {
    Write-Host "kept as it is: $machineToml"
    if ($GpuDevice) { Write-Host "note: -GpuDevice $GpuDevice was not written; change gpu_device in that file yourself" -ForegroundColor Yellow }
    elseif ($machine -notmatch '(?m)^\s*gpu_(device|lanes)\s*=') { Write-Host 'note: it names no card (gpu_device); the engine then chooses one itself' }
}
else {
    if ($GpuDevice -and $GpuDevice -notmatch '^(\d{1,2}|none)$') { Stop-Setup "-GpuDevice is '$GpuDevice', which is not a card number or none" 'nvidia-smi lists the cards; they count from 0' }
    $cards = @()
    if ($GpuDevice -ne 'none') {
        $smi = Find-Tool 'nvidia-smi'
        if (-not $smi) { Add-Missing 'nvidia-smi was not found, so there is no NVIDIA driver' "install the driver of the card, or use -GpuDevice none to compute on the CPU" }
        else {
            # As the engine does: a card with a monitor connected counts as well, also while that monitor is off or
            # the desktop is a remote one. A driver that does not know display_attached is asked for display_mode.
            foreach ($attached in 'display_attached', 'display_mode') {
                $cards = @(& $smi "--query-gpu=index,display_active,$attached,name" '--format=csv,noheader' | ForEach-Object {
                    $part = "$_".Split(',', 4)
                    if ($part.Count -eq 4 -and $part[0].Trim() -match '^\d+$') {
                        $display = $part[1].Trim() -eq 'Enabled' -or $part[2].Trim() -in 'Yes', 'Enabled'
                        [pscustomobject]@{ Index = [int]$part[0]; Display = $display; Name = $part[3].Trim() }
                    }
                })
                if ($LASTEXITCODE -eq 0) { break }
            }
            if ($LASTEXITCODE -ne 0 -or $cards.Count -eq 0) { Add-Missing 'nvidia-smi lists no card' 'check the card and its driver, or use -GpuDevice none to compute on the CPU' }
        }
    }
    $lines = @('# Settings of this machine; not tracked by git. docs/settings.md lists every key.')
    if ($GpuDevice -eq 'none') { $lines += 'gpu_device = "none"' }
    elseif ($cards.Count -gt 0) {
        foreach ($card in $cards) { Write-Host "card $($card.Index): $($card.Name)$(if ($card.Display) { ', drives a display' })" }
        $free = @($cards | Where-Object { -not $_.Display })
        if ($GpuDevice) {
            if ($cards.Index -notcontains [int]$GpuDevice) { Stop-Setup "this machine has no card $GpuDevice" 'the cards are listed above' }
            $chosen = [int]$GpuDevice
        }
        else {
            # the rule of the engine without a setting: a card without a display, and card 1 where that leaves it a choice
            $usable = @(if ($free.Count -gt 0) { $free.Index } else { $cards.Index })
            $chosen = if ($usable -contains 1) { 1 } else { $usable[0] }
        }
        $lines += "gpu_device = $chosen"
        if (-not $GpuDevice -and $free.Count -gt 1) { $lines += "gpu_lanes = [$($free.Index -join ', ')]  # one job at a time on each of these cards" }
        if (($cards | Where-Object { $_.Index -eq $chosen }).Display) { Write-Host "note: card $chosen also drives a display. Long solves can make the screen stall; see 'Choose the graphics card' in docs\getting-started.md." -ForegroundColor Yellow }
    }
    if ($lines.Count -gt 1) {
        if ($DryRun) { Write-Host "would write: $machineToml"; $lines | ForEach-Object { Write-Host "    $_" } }
        else {
            # CreateNew fails when the file exists, so nothing is ever overwritten; no byte-order mark is written
            $bytes = (New-Object Text.UTF8Encoding $false).GetBytes(($lines -join "`r`n") + "`r`n")
            $file = New-Object IO.FileStream $machineToml, ([IO.FileMode]::CreateNew)
            try { $file.Write($bytes, 0, $bytes.Length) } finally { $file.Dispose() }
            Write-Host "written: $machineToml"
        }
    }
}

# --- .mcp.json
Write-Step '.mcp.json (where Claude Code finds the engine)'
$mcp = Join-Path $root '.mcp.json'
if (Test-Path -LiteralPath $mcp) { Write-Host "kept as it is: $mcp" }
elseif ($DryRun) { Write-Host "would copy: docs\mcp.json.example -> $mcp" }
else { Copy-Item -LiteralPath (Join-Path $root 'docs\mcp.json.example') -Destination $mcp; Write-Host "written: $mcp" }

# --- the machine check
Write-Step 'Machine check (fea doctor)'
$fea = Join-Path $root '.venv\Scripts\fea.exe'
if ($DryRun) {
    Write-Host "would run: $fea --local --output json doctor"
    Write-Host ''
    if ($script:missing.Count) { Write-Host "Dry run finished: $($script:missing.Count) thing(s) missing, see above." -ForegroundColor Yellow; exit 1 }
    Write-Host 'Dry run finished: nothing is missing.'
    exit 0
}
if (-not (Test-Path -LiteralPath $fea)) { Stop-Setup "$fea was not made" 'the output of uv sync is above' }
# The status is read from the report and not from the exit code alone.
$text = & $fea --local --output json doctor | Out-String
$report = $null
try { $report = $text | ConvertFrom-Json } catch { $report = $null }
if (-not $report -or -not $report.status) { Stop-Setup 'the machine check gave no report' "run '$fea --local doctor' to see why" }
# With gpu_device = "none" and no gpu_lanes nothing here uses a card, so a missing driver or card is not a problem.
$machine = ''
if (Test-Path -LiteralPath $machineToml) { $machine = [IO.File]::ReadAllText($machineToml) }
$noCard = $machine -match '(?m)^\s*gpu_device\s*=\s*["'']none["'']' -and $machine -notmatch '(?m)^\s*gpu_lanes\s*=' -and -not $env:FEA_GPU_DEVICE -and -not $env:FEA_GPU_LANES
$excused = 0
foreach ($check in $report.checks) {
    if ($noCard -and $check.status -eq 'fail' -and $check.name -match '^gpu\.(nvml|cards|card\d+)$') {
        Write-Host "not needed, because machine.toml says gpu_device = none: $($check.message)"
        $excused += 1
        continue
    }
    if ($check.status -eq 'fail' -or $check.status -eq 'warn') {
        Write-Host "$($check.status): $($check.message)" -ForegroundColor $(if ($check.status -eq 'fail') { 'Red' } else { 'Yellow' })
        if ($check.hint) { Write-Host "    hint: $($check.hint)" }
    }
}
Write-Host $report.summary
$failed = @($report.checks | Where-Object { $_.status -eq 'fail' }).Count
if ($report.status -eq 'fail' -and ($failed -eq 0 -or $failed -gt $excused)) { Stop-Setup 'the machine check found a problem' 'each line that begins with fail says what to do' }
Write-Host ''
Write-Host 'Ready. Start the engine with scripts\start-engine.ps1 and go on with docs\getting-started.md.'
exit 0
