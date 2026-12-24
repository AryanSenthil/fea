# Dot-source this in PowerShell before using uv or pixi:  . .\scripts\env.ps1
# uv and pixi keep their data outside AppData so every shell sees the same files.
$env:Path = "$env:LOCALAPPDATA\Microsoft\WinGet\Links;C:\Users\hello\.local\bin;" + $env:Path
$env:UV_PYTHON_INSTALL_DIR = 'C:\Users\hello\.local\uv\python'
$env:UV_CACHE_DIR          = 'C:\Users\hello\.cache\uv'
$env:UV_TOOL_DIR           = 'C:\Users\hello\.local\uv\tools'
$env:UV_TOOL_BIN_DIR       = 'C:\Users\hello\.local\bin'
$env:PIXI_HOME             = 'C:\Users\hello\.local\pixi'
$env:PIXI_CACHE_DIR        = 'C:\Users\hello\.cache\pixi'
$env:RATTLER_CACHE_DIR     = 'C:\Users\hello\.cache\rattler'
