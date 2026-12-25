# Takeover plan: three work streams (2026-12-24)

Written on the day of the takeover, from a read of every source folder against `build-status.md` (2026-12-23) and a
full test run on the new machine. Sizes and effort figures are estimates. Read `build-status.md` first for what
exists; this file is about what is left and who takes it.

## 1. Where the previous developer stopped

- The engine was built in five days (2026-12-19 to 12-23) by about a dozen builders working in parallel, then pushed
  as one commit on 2026-12-24. There is no history to read: the code, `build-status.md` and
  `working-assumptions.md` are the record. The builders' own notes (`scratch/`) were not committed.
- All nine study types exist in code and run. Nothing is left half edited: the survey found no stubs, no TODO
  markers and no broken references in any folder. What is unfinished is scope the builders declared out, features
  that are refused by name, wiring that was written but never connected, and everything tied to the old machine.
- The work stopped just before four things: the first use through a live Claude Code session, the first real CAD
  file, the move to a second machine, and the desktop app.
- Baseline on the new machine (one RTX A6000 that also drives the display, driver 595.97): the whole suite ran in 6 minutes 18 seconds on ten workers. 9,308 tests passed, 6 failed, 5 were
  skipped and 1 is an expected failure. `fea doctor` reports 40 checks with no failure. The six failures:
  - `tests/core/test_units_one_number.py`, two density spellings (lb/in^3, lb/ft^3): off by one unit in the last
    digit against the stored values. Stream 3.
  - `tests/interfaces/test_cli_fields.py::test_an_open_argument_is_read_with_the_model_the_command_checks_it_with`:
    the test's list has `results.face` / `faces`, the registry does not. Stream 3.
  - `tests/interfaces/test_engine_stop.py::test_the_guide_names_commands_that_exist_and_no_old_place`: the test
    expects a `fea.exe stop` line that the guide does not have. Stream 3.
  - `tests/engine/test_gpus.py::test_compute_gpus_prefers_cards_without_a_display`: compares two readings of the
    card, and the memory in use moves between them on a card that drives the display. Stream 3.
  - `tests/ccx/test_review_model.py::test_a_material_name_cannot_add_a_card`: the material model now refuses the
    line break before the deck writer can. Stream 1.
  The status report said 7,010 tests with one failure, fixed afterwards with no rerun recorded, so some of these
  six may have been failing on the old machine too.

## 2. How much code there is

| Part | Files | Lines | Lines of code (no blanks or comments) |
|---|---|---|---|
| Engine (`src/fea`) | 266 | 117,252 | 97,411 |
| Tests (`tests`) | 386 | 96,280 | 76,021 |
| Total Python | 652 | 213,532 | 173,432 |
| Research and plan documents | 50 | 9,555 | |
| Verification targets and reports | 5 | 47,918 | |

Engine by folder, lines: studies 14,609; verify 13,097; commands 10,824; engine 7,989; solvers 7,987; ccx 7,856;
fem 7,433; explicit 7,121; geometry 6,381; mesh 6,243; interfaces 6,109; viz 6,017; nonlinear 5,799; results 4,062;
core 2,879; cooling 2,719.

## 3. How much is left

The survey listed 337 unfinished items (many appear twice, seen from two folders; about 230 are distinct). A second
reader checked every one against the code: 231 held as stated, 105 held with a correction, 1 was wrong. The second
readers found 84 more while checking, nearly all small; they are not in the counts below.

| Size | Meaning | Items (raw) |
|---|---|---|
| S | under an hour | 113 |
| M | a few hours | 122 |
| L | a day or more | 78 |
| XL | a week or more | 23 |

Estimate of new code to close the list, engine and tests together: 55,000 to 75,000 lines, which is a quarter to a
third of what exists. The desktop app is on top of that: 15,000 to 25,000 lines in a different stack (TypeScript and
Rust). A CFD route for cooling is a separate project and is not counted.

About a third of the items wait on a choice by the owner. `owner-decisions.md` says no parameter has to be decided
now, so each stream keeps the working value and moves on. Section 7 lists the few choices that do block work.

## 4. How the work is split

By folder, so that no two people edit the same files. Each stream owns its source folders and the matching test
folders. The three streams are sized by what is left to do, not by lines owned.

| | Stream 1 | Stream 2 | Stream 3 |
|---|---|---|---|
| Owner | **L** | **J** | **A** |
| Name | Implicit solvers and contact | Events, heat and cooling | Platform, study layer and app |
| Source folders | `fem` (not the thermal files), `solvers`, `nonlinear`, `ccx` | `explicit`, `cooling`, `fem/thermal.py`, `fem/thermoelastic.py`, `studies/inhouse_thermal.py` | `core`, `studies`, `verify` (harness), `geometry`, `mesh`, `engine`, `interfaces`, `commands`, `results`, `viz`, `docs`, `scripts` |
| Engine lines owned | about 27,000 | about 12,000 | about 78,000 |
| State of that code | finished for what it covers; the largest missing physics | finished, with the longest list of named refusals | the most finished code; many small items and the unbuilt app |
| Items left (XL / L / M / S) | 9 / 23 / 33 / 32 | 7 / 32 / 28 / 16 | 7 / 23 / 61 / 65, plus the app |
| Rough effort at those sizes | about 130 working days | about 130 working days | about 135 working days, plus the app |
| Full list | `takeover-stream-1.md` | `takeover-stream-2.md` | `takeover-stream-3.md` |
| Starting branch | `stream-1-solvers-contact` | `stream-2-events-heat-cooling` | `stream-3-platform-app` |

The effort row counts every item at one hour for S, half a day for M, two days for L and seven days for XL, done by
one person by hand. It is the size of the whole list, not a schedule: about a third of the items wait on the owner,
and the first build shows how much faster this goes with parallel AI builders.

Verification cases (`src/fea/verify/cases`, `verify/targets.yaml`) belong to whoever owns the physics of the case.
The harness that runs them belongs to Stream 3.

## 5. The three streams

### Stream 1 (L): implicit solvers and contact

The in-house solver has no contact and takes one load ramp only. Both send work to CalculiX, which is slow on
contact (the Hertz ball did not finish its finest mesh in 35 minutes) and refuses several inputs.

First week (small, no decision needed):
- Show the perturbed-pivot count on the result (it is counted, never shown). Fix the `nonlinear` package docstring.
  Remove `AutoSolve`, which nothing uses. Take the CPU kernel's thread count from the machine settings.
- CalculiX route, which is the only way to run static contact until item 3 below is done: pass a time limit from
  `run_study`; make the answer before a run agree with the refusals inside
  the run; correct the hint that points at a route the same route refuses; guard or remove the `mortar` option that
  is known to crash; read the contact results and the stress error block that CalculiX already writes.
- Connect restart from a stopped run above the driver. Say so when arc length cannot check for a bifurcation.
- GPU tests that compare the configured card with the card in use: make them hold on a one-card machine.

Main work, in this order:
1. Constraints that couple several nodes (`fem/constraints.py`), then bonded contact between separate meshes for the
   linear and nonlinear solvers. Stream 2 needs the same piece for heat across a joint.
2. Load histories in the nonlinear driver, then an in-house implicit quasi-static study, with a benchmark case
   (autofrettage residual stress). Today no verification case has the type `quasi_static`.
3. Static contact in the in-house nonlinear solver: frictionless first, then friction, judged on the Hertz case
   that now runs on CalculiX only.
4. Solver fall-backs: a route to the low-memory solvers (AMG, matrix-free operators are built and unused) when a
   factorisation does not fit; cuDSS options reachable from a study; modal with pre-stress.
5. Later: a GPU eigensolver; CalculiX's own test decks run through the pinned build (plan step 22, never done).

Waits on the owner: material laws beyond isotropic hardening; iterative solvers in nonlinear runs.

### Stream 2 (J): events, heat and cooling

The explicit engine and its contact work, and say plainly what they cannot do. The list of things refused by name
is the longest here.

First week:
- Remove the staged-build leftovers (`contact_fake.py`, the "no contact module" branches, the one test that is
  skipped for good, the five test modules that skip when the contact module fails to import).
- Add a verification case that runs the "points" contact method, so the numbers the status report quotes can be
  repeated. Settle the three different accuracy figures quoted for it.
- Stop the harness from running the `calculix` integration variant on impact cases (60 certain "not run" rows).
- Cooling: correct the stated accuracy; let the inside of a hole be cooled (the option exists and is never passed);
  pass one heated wall where only one wall is heated; add a cooling verification case and a GPU-sized test.
- Add a transient-heat benchmark case (the closed form `lumped_cooling` exists and no case calls it).

Main work, in this order (heat first: the owner ranks thermal and thermal stress above events):
1. Heat: transient thermal stress in-house (CalculiX only today, and only when it is named), a time step that
   adapts, heat matrices assembled on the GPU.
2. Refusals that stop ordinary studies at default settings: a pressure load in an event (follower pressure is not
   built), a moment with large deformation, thermal strain and temperature fields, stiffness damping, a frictionless
   support on an inclined face.
3. Contact method "points": solve its friction fault (it slides 3.4 times too fast near the friction angle) and the
   Taylor bar miss, so that it can become the default and the stress at a contact converges.
4. Cooling: transient cooling, heat across a contact that is not bonded, closed cavities, fins that are not flat and
   square to the axes, commands for the heat sink estimate and the fan operating point.
5. Later: edge-against-edge contact, bonded pairs between separate meshes in events.

Waits on the owner: shells, erosion and rate-dependent materials (declared out of scope by the last brief); a CFD
route for cooling (needs OpenFOAM, whose install was never approved).

### Stream 3 (A): platform, study layer and app

The most finished code and the most items, nearly all small. It also holds the two things the previous developer
never reached: real use, and the app.

First week:
- Make a fresh clone work: a set-up script and a README with the install steps (uv, Python 3.14.11, `uv sync
  --locked`, pixi, the CalculiX zip with its hash); pick the compute card when none is configured, in place of the
  default of card 1; read `machine.toml` when it starts with a byte-order mark (a file saved from PowerShell
  stops the engine with "Invalid statement" today); take the hard-wired project folder out of the guide and scripts.
- Declare Pillow and matplotlib, which `fea.viz` uses and `pyproject.toml` does not list. Retry fTetWild once after
  a crash, as the status report recommends. Give `fea serve` the origin options the app will need.
- Tests: tag a smoke set and the T0 tier (the markers exist and no test carries them); make a broken import of the
  project's own modules fail in place of skip (136 such guards are left from the parallel build); one command that
  runs the whole suite; pre-commit checks.

Main work, in this order:
1. A live Claude Code session against the engine, end to end, from a STEP file to a picture. Plan steps 20 and 21
   were never done, so the connection recipe and every MCP limit are guesses until this is.
2. Real CAD files through the import gate. Every test part so far was written by OpenCascade. Then connect the
   check of face names against face rules (written and tested, called by nothing).
3. The one-card machine: handle the Windows GPU timeout on a display card (only reported today), a time limit and a
   memory cap for a job, a command that removes finished jobs.
4. Results and pictures: reactions of edge supports, moments in the load balance, symbols for moments and general
   contact in the set-up picture, animation over time.
5. The confidence card: the determinism gate and the symmetry gate (defined, never measured), a command that runs a
   mesh series, the band from two solvers on one mesh, bands for events, transient temperatures and higher modes.
   Verification harness: check that reused results match the settings, a time limit for in-house solves, tiers that
   run by themselves.
6. The desktop app (owner need 5), once its look is decided, and the use-case layer on top of the engine: sweeps,
   comparison of runs, a log of decisions.

If the app gets the go-ahead, it becomes this stream's main job and item 5 moves to Stream 2.

## 6. Rules the three share

- One owner per file. The study contract (`src/fea/core/study.py`), the pre-run check (`studies/preflight.py`) and
  the dispatcher (`studies/run.py`) belong to Stream 3. Streams 1 and 2 ask for a change there in a small pull
  request that Stream 3 reviews. An engine-only option goes in `solver.extra`, as the builders did, and needs no
  contract change.
- One branch per piece of work, off `main`, merged by pull request. Run the whole suite before a merge and state the
  numbers before and after.
- A feature that is not built raises `NotSupportedError` by name. Nothing is ignored silently. Never loosen a test
  limit to make it pass.
- Every numerical routine gets a test against a closed form, an independent library or CalculiX.
- Order between streams: Stream 1's coupled constraints come before Stream 2's heat across a joint. Stream 3's
  set-up script comes before anyone else sets up a machine.

## 7. Choices that block work

1. The desktop app: build it now or later, and what it should look like. Nothing in Stream 3 item 6 can start
   without this.
2. Real STEP files from the CAD tools in use (SolidCraft, Fusion). Stream 3 item 2 needs a handful.
3. CFD for cooling: approve OpenFOAM or stay with correlations.
4. Shells, erosion and rate-dependent materials in events: in scope or not.

## 8. Setting up a machine

- Keep the project at a short path. Windows long paths are off on the new machine and CalculiX has its own limit:
  from a 184-character folder, 153 tests failed for that reason alone.
- `machine.toml` (not tracked) needs `gpu_device = 0` on a machine with one card.
- `tools/` (CalculiX) and the pixi environment under `oracle/` are not in git. `tools.lock.json` has the download
  address and hash; `pixi install --locked` in `oracle/` builds the environment.
- `fea doctor` checks the result. It exits 0 even when a check fails, so read its first line.
- The whole suite takes about seven minutes with `-n 10 --dist loadfile`.
