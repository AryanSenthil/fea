#!/usr/bin/env bash
# Resume the five Codex research runs that stopped when the workspace ran out of credits.
# Each run keeps its saved session (all prior web searches and notes) and is told to finish
# its report. Final reports land in research/raw/codex-0N-<topic>.md; logs in *.resume.log.
# Usage (Git Bash):  bash research/_tools/resume-codex.sh
set -u
export PATH="/c/Program Files/nodejs:/c/Users/hello/AppData/Roaming/npm:$PATH"
R="C:/Users/hello/OneDrive/fea/research/raw"

# Stop early if there are still no credits.
probe=$(echo "" | codex exec --skip-git-repo-check -m gpt-6.3-astra -c 'model_reasoning_effort="low"' \
  -c 'approval_policy="never"' -s read-only "Reply with exactly CREDITS_OK" 2>&1)
if echo "$probe" | grep -q "out of credits"; then
  echo "Codex is still out of credits; nothing resumed."; exit 2
fi

read -r -d '' FINISH <<'EOF'
Your earlier turn on this task stopped because the workspace ran out of credits, after you had already done extensive web research. Do not start over. Finish now:
1. Review what you have already found in this session.
2. Do at most 15 more targeted web searches, only to close gaps that would otherwise leave a key question in your brief unanswered.
3. Write the complete report in the format the original instructions specify (executive summary with confidence levels, findings by key question, tables, risks, decisions for the owner, numbered sources), 2500-5000 words, plain ASCII Markdown. Mark anything you could not verify as unverified.
4. Return the complete report text as your final message (do not just say it is saved).
EOF

run() {
  local id="$1" name="$2"
  echo "" | codex exec resume "$id" "$FINISH" --skip-git-repo-check -m gpt-6.3-astra \
    -c 'model_reasoning_effort="xhigh"' -c 'web_search="live"' -c 'approval_policy="never"' \
    -o "$R/$name.md" > "$R/$name.resume.log" 2>&1
  echo "exit=$?" >> "$R/$name.resume.log"
  echo "$name finished: $(wc -w < "$R/$name.md" 2>/dev/null || echo 0) words"
}

run 01a28c6d-eb39-7ea2-a7a4-acf427387d8e codex-01-solver-cores &
run 01a28c6d-ec57-7082-8c17-161804606c8d codex-02-gpu-acceleration &
run 01a28c6d-ed66-70a0-acbf-c62a5dc95a33 codex-03-geometry-meshing &
run 01a28c6d-efba-7fa0-b5e1-55155d80a161 codex-05-ui-visualization &
run 01a28c6d-f0ff-7540-9187-50343b703cd1 codex-06-fast-design-studies &
wait
echo "All five resumes done."
