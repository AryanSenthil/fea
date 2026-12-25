# Dot-source this in PowerShell before using uv or pixi:  . .\scripts\env.ps1
# uv and pixi keep their data in your user profile, outside AppData, so every shell sees the same files.
$env:Path = "$env:LOCALAPPDATA\Microsoft\WinGet\Links;$env:USERPROFILE\.local\bin;" + $env:Path
$env:UV_PYTHON_INSTALL_DIR = "$env:USERPROFILE\.local\uv\python"
$env:UV_CACHE_DIR          = "$env:USERPROFILE\.cache\uv"
$env:UV_TOOL_DIR           = "$env:USERPROFILE\.local\uv\tools"
$env:UV_TOOL_BIN_DIR       = "$env:USERPROFILE\.local\bin"
$env:PIXI_HOME             = "$env:USERPROFILE\.local\pixi"
$env:PIXI_CACHE_DIR        = "$env:USERPROFILE\.cache\pixi"
$env:RATTLER_CACHE_DIR     = "$env:USERPROFILE\.cache\rattler"
