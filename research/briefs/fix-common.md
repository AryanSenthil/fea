# Fix brief: acting on an independent review (2026-12-22)

You work in `C:\Users\hello\Documents\FEA_draft`, a private finite element engine. About 20 other agents are editing other files at the same time.

Read first, in this order:

1. `research/briefs/integration-common.md` and, through it, `research/briefs/build-common.md`. Every rule there applies: project environment (`.venv/Scripts/python.exe -m pytest ...`, `.venv/Scripts/python.exe -m ruff check ...`), no installs, no downloads, no git changes, no admin rights, SI units, "the owner" and never a personal name, heavy imports kept out of module level, report failures as failures.
2. `scratch/coord/ledger.md`: decisions already taken. They are settled.
3. The review file your assignment names (under `scratch/codex/`), then the code.

## How to treat a review finding

The review was written by another model that could only read the source text. It could not run anything. Every finding is a claim, not a fact.

For each finding, in the review's order:

1. Reproduce it: a failing test, or a short script under your scratch folder, with a concrete input. Compare against an independent reference where the finding is about a formula (a textbook closed form you can derive, SymPy, a dense solve, CalculiX on the same mesh), not against the code under review.
2. If it reproduces, fix the root cause in the smallest change that is right, and keep the test (it must fail before the fix and pass after).
3. If it does not reproduce, write down the evidence and leave the code alone. Do not "fix" something you could not show to be wrong.
4. If it is real but in a file you do not own, do not edit that file: record file, line, the reproducing input and the suggested fix under "For others".

Also look once, with fresh eyes, at each file you own for defects of the same kind the review missed. Report them the same way.

## Limits

- Edit only the files your assignment lists, plus new test files (test file basenames must be unique across all of `tests/`). Re-read a file right before each edit: someone may have made a small edit since you last read it.
- Keep public names and signatures stable. If a fix needs a signature change, search `src/` and `tests/` for callers; fix those in your files and list the rest.
- The area's existing tests are the regression gate: record the count before you start and after you finish. Never weaken a test to make it pass. If a test asserted the wrong behaviour, change it to assert the right one and say so.
- Append to `PROGRESS.md` in your scratch folder as you go, so nothing is lost if a usage limit stops you. Keep every file importable at every stop.

## Hand-back

`REPORT.md` in your scratch folder, and the same as your final message (at most 70 lines):

1. A table with one row per finding: number, file and line, the review's severity, verdict (`fixed`, `real, not fixed` with the reason, `refuted`, `could not decide`), the evidence in one line, the test that covers it.
2. Extra defects you found yourself, same columns.
3. For others: findings in files you do not own.
4. Test command and counts before and after; ruff result.
5. Anything that changes numbers users would see (say by how much), and anything the owner should decide.
