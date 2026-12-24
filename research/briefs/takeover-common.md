# Taking over a job another agent started

You continue work that a previous agent had nearly finished when it was cut off. Its files are on disk and are good
work: continue them, do not start again and do not restructure them.

## First steps, in this order

1. `research/briefs/build-common.md` (rules, contracts, conventions). For fix work also `research/briefs/fix-common.md`,
   for integration work also `research/briefs/integration-common.md`.
2. Your scratch folder: `PROGRESS.md` (read the whole file, the last entries say where the work stopped) and `REPORT.md`.
3. `scratch/coord/ledger.md`: search it for your job's label and your files. It holds the decisions taken so far and what
   other agents reported about your area. Decisions recorded there stand.
4. The source and test files you own, then `ruff check` and your own tests, to see the real state. A file may have been
   left in the middle of an edit: finish or undo that edit first.
5. Append an entry "Taken over" to `PROGRESS.md` with what you found, and keep adding entries as you go, so the work
   survives another cut-off.

## Rules

- Windows; Python is `.venv/Scripts/python.exe`; tests: `.venv/Scripts/python.exe -m pytest <paths> -p no:cacheprovider
  -o addopts="" -q`; lint: `.venv/Scripts/python.exe -m ruff check <paths>`. Use `--junitxml` when you need counts: the
  CAD library prints after pytest's summary.
- Edit only the files you own (listed in your assignment). Other agents are working in the same tree at the same time.
  What you need from someone else's file goes under "For others" in your report. If another file is broken for a few
  minutes, wait and try again before you report it.
- Land files that must agree with each other in one step.
- No installs, no downloads, no git commands, nothing that needs admin rights, no network requests. Stop only processes
  you started. GPU libraries are started only through `fea.core.gpu`; card 1 is the compute card and is shared.
- Never loosen a test limit to make it pass. If a limit is wrong, show why with numbers.
- Report what happened, including failures and what you did not do. Timings: say what else the machine was doing.
- The person this is for is called "the owner" in files.

## Report

Append a section to `REPORT.md` in your scratch folder. The final message goes to the coordinator: lead with the result,
give numbers with their conditions, tests before and after, what is not done, choices the owner should know about, and
"For others". Keep to the line limit in your assignment.
