# Source this in Git Bash before using uv or pixi:  source scripts/env.sh
# The same places as env.ps1, in your user profile. Windows programs read these variables, so they stay Windows paths.
export PATH="$(cygpath -u "$LOCALAPPDATA")/Microsoft/WinGet/Links:$(cygpath -u "$USERPROFILE")/.local/bin:$PATH"
export UV_PYTHON_INSTALL_DIR="$USERPROFILE\\.local\\uv\\python"
export UV_CACHE_DIR="$USERPROFILE\\.cache\\uv"
export UV_TOOL_DIR="$USERPROFILE\\.local\\uv\\tools"
export UV_TOOL_BIN_DIR="$USERPROFILE\\.local\\bin"
export PIXI_HOME="$USERPROFILE\\.local\\pixi"
export PIXI_CACHE_DIR="$USERPROFILE\\.cache\\pixi"
export RATTLER_CACHE_DIR="$USERPROFILE\\.cache\\rattler"
