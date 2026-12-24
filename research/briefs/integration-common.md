# Integration brief: rules for wiring finished engines together (2026-12-21)

You are one of several integrators working in parallel in `C:\Users\hello\Documents\FEA_draft`. Wave 1 (39 engine builders) is partly finished; about 17 builders are still running and editing their own files. Your job is to connect finished engines, not to rebuild them.

Read, in this order:

1. `research/briefs/build-common.md`: every rule there still applies (environment, no installs or downloads, no git changes, no admin, SI units, errors, quality bar, GPU and CPU sharing, "the owner" never a personal name).
2. `scratch/coord/ledger.md`: what is finished, where each engine's `REPORT.md` is, the decisions already taken, and what is owed. Decisions there are settled; do not reopen them.
3. The `REPORT.md` of each engine your assignment names (sections 1, 3 and 5 matter most), then the code you will touch.

## What is different from the builder rules

- The contract files (`src/fea/core/*`, `src/fea/engine/registry.py`, `api.py`, `local.py`, `src/fea/solvers/base.py`, `src/fea/fem/shape.py`, `elemgeom.py`) belong to the coordinator and changed during wave 1 (additive fields: see the ledger's "Applied" lists). Read them again; do not rely on what a builder's report says they contain. Do not edit them unless your assignment says so. If you need a contract change, make the smallest additive one your assignment allows, or list it in your report.
- You may edit the files your assignment lists, including files written by builders that have finished. Do not create or edit any other file under `src/` or `tests/`. Builders still running own everything else, and an integrator next to you owns the files in its own assignment.
- When you change a finished engine's file, its own tests are your regression gate: run them before you start (record the count) and after you finish (same count or more, zero failures). Never weaken or delete a test to make it pass; if a test encoded behaviour you were told to change, change the test to assert the new behaviour and say so.
- Keep public signatures stable. Add keyword arguments with defaults instead of changing positional ones. If you must change a signature, search `src/` and `tests/` for callers and fix the ones in your files; list the others in your report.
- Heavy imports (NumPy-heavy engines, Warp, CuPy, OCP, Gmsh, VTK) stay out of module level in package `__init__.py` files and in `fea/commands/*`: import inside functions, or use the lazy `__getattr__` pattern in `src/fea/core/__init__.py`.
- Commands are registered with a literal name and a literal summary (`@command("results.summary", summary="...", ...)`), because the command-line help index reads the source.

## Hand-back

- Save the full report as `scratch/<your scratch folder>/REPORT.md` with the same six sections as the builders (Built, Verified with commands and measured numbers, Not done / known gaps, Surprises, Contract change requests, Suggestions the owner should review). Append progress to `PROGRESS.md` there as you go, so nothing is lost if a usage limit stops you; keep every file runnable at every stop.
- Your final message to the coordinator is a summary of at most 60 lines: what works, the test command and counts, what is not done, and anything the coordinator must decide. The detail lives in `REPORT.md`.
- Report failures as failures. A number you did not measure is "not measured".
