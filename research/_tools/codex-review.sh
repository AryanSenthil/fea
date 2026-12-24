#!/usr/bin/env bash
# Independent review by Codex. Its sandbox cannot run commands here, so the files are fed on stdin.
# Usage: codex-review.sh <name> "<focus for this bundle>" <file>...
# Output: scratch/codex/review-<name>.md (the review), review-<name>.log (the full session).
set -u
cd "$(dirname "$0")/../.." || exit 1
export PATH="/c/Program Files/nodejs:$APPDATA/npm:$PATH"
name="$1"; focus="$2"; shift 2
mkdir -p scratch/codex
out="scratch/codex/review-$name.md"
{
  cat research/briefs/codex-review-common.md
  printf '\nFocus for this bundle: %s\n' "$focus"
  for f in "$@"; do
    printf '\n=== FILE: %s ===\n' "$f"
    cat -n "$f"
  done
} | timeout "${CODEX_TIMEOUT:-3000}" codex.cmd exec --skip-git-repo-check -m gpt-6.3-astra \
      -c model_reasoning_effort="${CODEX_EFFORT:-xhigh}" -o "$out" \
      "The text on stdin holds review instructions followed by source files. Follow those instructions. Do not run commands." \
      > "scratch/codex/review-$name.log" 2>&1
echo "review-$name: exit $?, $(wc -c < "$out" 2>/dev/null || echo 0) bytes"
