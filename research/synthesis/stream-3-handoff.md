# Stream 3 (A): handoff note, 2026-12-30

For the colleague who takes this stream over. It says where the work stands, how to run it, what is checked and what is not,
and what comes next. The plan behind it is `takeover-plan.md`; the full list of open work is `takeover-stream-3.md`. Both
are in this folder, and so is `owner-decisions.md`, which overrides every plan.

The plan splits the unfinished work into three streams, and the commit messages name them by a letter: L is stream 1
(implicit solvers and contact), J is stream 2 (events, heat and cooling), A is stream 3 (platform, study layer and app,
this branch). Streams 1 and 3 were built by the same builder and are handed over together. The note for stream 1 is
`research/synthesis/stream-1-handoff.md` on the branch `stream-1-solvers-contact`.

## Words used here

- **The owner**: the person the engine is built for, as `owner-decisions.md` uses the word. Where this note says that
  something waits on the owner, it is a choice of scope that a builder should not make alone: put it to whoever handed
  you this stream.
- **In-house**: the solvers of this project, as against CalculiX, the open-source solver that results are compared with.
- **Tie, bond**: a bonded contact between two parts that have meshes of their own.
- **Refusal**: the answer to a request for something that is not built: an error with a stable code and a hint.
- **Batch**: one piece of work that ends in one commit. **Look**: a review of a batch by a reader who cannot edit; the
  repair of what it finds is the next commit.
- **Card**: two things. The graphics card, where the text is about computing (a machine with one card, a lost card). And
  the **confidence card**, where the text is about checks, grades, bands or stress: the list of checks stored with every
  result, each graded pass, warn or fail. A result "fails the card" when one of its checks fails.
- **Gate**: one check of the confidence card: a measure of a finished run, graded against a pass limit and a fail limit.
- **Band**: the range the confidence card gives for a value such as the peak stress. The true value should lie inside.
- **Harness**: the program in `src/fea/verify` that runs the benchmark cases through the engines and compares them with
  their references. **Tier**: a set of those cases: T0 the ten quick ones, T1 for every night, T2 every case, weekly.
- **Lane**: the whole processor cores that one worker of the engine may use.

## Where things are

- Branch `stream-3-platform-app`. The last commit with code is `7c24a43`; the commit after it adds this note only.
- Nothing of this branch is in `main` (`70ca661`), and no pull request is open for it.
- Checked on 2026-12-30 with `git merge-tree`, without changing a branch: this branch merges without conflict into `main`
  and with `stream-1-solvers-contact`. It does NOT merge cleanly with 18 of the 22 `stream-2/*` branches; see
  "Conflicts with stream 2" below.
- The stream owns `src/fea/core`, `studies` (not `inhouse_thermal.py`), `verify` (the harness), `geometry`, `mesh`, `engine`,
  `interfaces`, `commands`, `results`, `viz`, `docs`, `scripts`, the top-level files, their tests and `tests/suite_sets.py`,
  and in `research/synthesis` the files `build-status.md`, `build-plan.md`, `working-assumptions.md`.
- Outside these, two commits changed text and no code. `7d94e37` replaced the paths of one machine by placeholders in
  `research/briefs` (9 files), `research/review` (3), `research/_tools/resume-codex.sh`, the three work lists
  `takeover-stream-1.md`, `takeover-stream-2.md`, `takeover-stream-3.md`, and two reports under
  `verify/reports/2026-12-23`. `a61ae6f` corrected eight slides in `deck/project/slides` against the code and edited two
  files in `research/review`. No source file and no test of another stream was edited.
- Stream 2 is built by someone else, on 22 branches `stream-2/<topic>`. It is still moving: the newest commit there is of
  2026-12-29. Check for conflicts again before a merge. This prints the files in conflict and changes nothing:
  `git merge-tree --write-tree --name-only origin/stream-3-platform-app origin/<other branch>`
- The branches `stream-2-events-heat-cooling` and `takeover/continue-build` hold only the plan (`72ecba7`, which is in
  `main`).
- On the build machine the two branches are checked out side by side: the first clone holds `stream-1-solvers-contact`,
  and a git worktree of the same repository holds this branch (`git worktree list` shows both). Each has a `machine.toml`
  of its own. In the worktree, the folder of CalculiX under `tools/` is a link into the first clone: delete nothing under
  it.

## The commits, oldest first

| Commit | What it adds |
|---|---|
| `7d94e37` | A machine with one graphics card, set-up of a fresh clone, rules for the tests, fixes to results |
| `34b8aec` | Limits and removal of jobs, pictures and animation of the set-up, measured gates of the confidence card, tiers of verification, a gate for CAD import |
| `c708ad3` | Entries of the work list, area by area; a second look at the repair of the batch before |
| `a61ae6f` | Answers for a stress of zero on the card, the fallback mesher, memory of pictures, a scripted Claude session, plan documents |
| `ddcb247` | Second look: a small real stress is judged again; a free heated part passes however its temperature is given |
| `3c23bb8` | Third look: a stress is called zero only where the study proves it; the error of the solve is estimated from the balance of forces |
| `2a205df` | Fourth look: a bond over a gap, a load in the extra settings and a rounded temperature are no longer called free of stress |
| `675de99` | Fifth look: true zeros no longer fail; a temperature for each part; a kept tie strains nothing; bands in torsion |
| `7c24a43` | Sixth look: a tied node beside a refined patch is no longer lost; a bond that tied nothing fails the card |

Each commit message says what was built, what was measured, what it costs right results, and what was left open.

## Set up and run

- Set-up of a fresh clone: `README.md` gives the steps and `scripts/setup.ps1` does them (both new in `7d94e37`); after
  that, `docs/getting-started.md` starts the engine and connects Claude. The script has not been run for real on a clean
  clone yet: run it with `-DryRun` first and read it, because it downloads and installs.
- CalculiX 2.24 is expected under `tools/` (see `tools.lock.json`). A `machine.toml` in the root, which git ignores, names the
  graphics card to compute on (`gpu_device`). `docs/settings.md` lists every setting.
- Whole suite, from the root, with the Python of the project (a bare `python` may be another one):
  `.venv\Scripts\python.exe -m pytest -n 10 --dist loadfile -q -p no:cacheprovider -o addopts="" --timeout=900 -rf`
  `scripts/test.ps1` and `tests/suite_sets.py` hold the named sets.
- At `7c24a43` the last whole run gave **10501 passed, 7 skipped, 2 failed**. The run of the builder of that commit, on
  the same tree, gave 10502 passed and 1 failed. The two failures:
  - `tests/ccx/test_review_model.py::test_a_material_name_cannot_add_a_card` belongs to stream 1 and passes on its branch.
  - `tests/commands/test_mesh_walls_and_limits.py::test_the_second_mesher_makes_smaller_elements_around_a_point_too` passed
    in the builder's run and three times alone. The second mesher has no seed and gives another mesh each time; in the
    failing run the edges around the point were 1.47 mm against a limit of 1.4 mm.
- A whole run on 2026-12-30, with this note in place, gave the same numbers with another second failure:
  `tests/engine/test_winjob.py::test_orphan_engine_killed_leaves_no_descendant` took 1.03 s against a limit of 1.0 s, and
  passed three times alone. The test of the second mesher passed in that run.
- Other tests can fail when the machine is busy and pass alone: tests of timing (for one,
  `tests/engine/test_affinity.py::test_four_full_lanes_do_not_share_cores`) and tests that read the state of the graphics
  card. Run a failing test again alone before you judge it.

## How the work was done

One batch at a time: builders with a list of files each, a review by a reader who cannot edit (working on an export of the
tree with checks of its own), a repair of every finding with a test that fails without the fix, and in the next batch a
second look at that repair by a reader who did not write it. Then the whole suite, one commit, and a push to this branch.
Never to `main`.

Rules of the house that the reviews hold the work to: a feature that is not built is refused by name (a stable code and a
hint); a test limit is never loosened and no assertion removed to make a test pass; every numerical claim is tested
against a closed form, a hand value or CalculiX; ASCII only in source and tests; no markers for later work in the code; no
path of a machine and no name of a person in a tracked file.

## The stress rule of the confidence card: six looks

The last six commits went mostly into one rule of the confidence card: when may it say that a stress is zero and what is
left is error, and how wide is the band of the peak stress. `a61ae6f` built the rule and had the first look inside its
batch. Each of the five commits after it is the repair after one more look, and every look found the rule wrong in a new
way:

| Look | Commit | What was wrong |
|---|---|---|
| 1 | `a61ae6f` | (the review inside the batch that built the rule) |
| 2 | `ddcb247` | a small real stress was taken for rounding |
| 3 | `3c23bb8` | the rule guessed from the size of the stress; it now asks the study for a proof (`free_of_stress`) |
| 4 | `2a205df` | bonds over a gap, loads in `solver.extra`, temperatures read back with six digits: real stress called zero |
| 5 | `675de99` | no false zero found; true zeros failed (parts at different temperatures, bonds of unlike meshes) |
| 6 | `7c24a43` | one false zero again (a tied node beside a refined patch); a bond that tied nothing went unsaid |

Where the rule lives: `src/fea/studies/stress_error.py` (the proof and the error of the solve), `bonds.py` (what a tie did;
the check `bond_held`), `evidence.py` (the error and band of the peak), `gates.py` (the grades and the words). Its tests:
`tests/studies/test_card_proof_and_solve.py`, `test_card_zero_stress.py`.

Open in the rule today:

- The repair `7c24a43` was checked by its author only. Start with a second look at it: the search `nearest_on` in
  `bonds.py`, `tie_states` (which nodes a tie tied) and the new check `bond_held`.
- A judgement of the builder for the owner: a bond that tied no node FAILS the card also where the stress is right by
  chance (one material, even heating), because the parts are not joined as the study asks. To make it a warning, change
  the status in `bond_checks` in `bonds.py`.
- Coarse curved sleeves without a gap can get the `bond_held` warning beside a right zero (6 of 390 random runs).
- Some wrong results still pass. In the last set measured for the whole rule (`675de99`): 11 of 676 (10 in torsion, 1
  plate with a hole), and 8 of 1,053 bands miss the truth by up to 1.27 times. On 1,447 cases of faces loaded by a
  moment, on shapes the reading was not tuned on (`7c24a43`): 32 wrong results pass and 47 bands miss. The band is an
  estimate; the card does not say so in words.
- Between Poisson ratios 0.49 and 0.499 many right results get a warning in place of a pass: on 13 other shapes, 10 of 20
  kept their pass at a ratio of 0.49 and 1 of 12 at 0.499 (the cautious reading of the peak; see the comments beside
  `VOLUME_STIFF` and `TRACTION_SAFETY` in `evidence.py`).
- The error of the solve is not estimated for CalculiX results, and the card does not say so there.
- For the owner to confirm: the test limits of the mesher that `a61ae6f` changed, and one assertion that `ddcb247` changed
  in `tests/mesh/test_tetwild_fallback.py::test_planar_faces_are_tagged_exactly`: a tilted sliver may now lie up to two
  envelopes off its plane, where the test shows that no CAD face is within one envelope of all its corners.

## Conflicts with stream 2

The branches of stream 2 edited files of this stream. Merging this branch with them conflicts in:

| Files | Branches of stream 2 |
|---|---|
| `src/fea/studies/extras.py`, `src/fea/studies/inhouse.py` | `adaptive-heat-time-step`, `cooling-fins-any-direction`, `gpu-heat-matrices`, `transient-cooling` |
| `tests/verify/test_cases_geometry.py`, `tests/verify/test_targets.py` | `contact-points-figures`, `contact-points-friction`, `cooling-commands`, `cooling-fins-any-direction`, `cooling-verification-case`, `quasi-static-case`, `transient-cooling` |
| `tests/studies/test_run_dispatch.py` | the eight `event-*` branches, `quasi-static-case` |
| `src/fea/verify/harness_report.py`, `tests/verify/test_verify_harness_logic.py` | `harness-variants-that-apply` |
| `docs/getting-started.md` | `quasi-static-case` |

Clean: `cooling-first-week`, `remove-staged-build-leftovers`, `transient-heat-case`, `transient-thermal-stress`. Whoever
merges second has to resolve these by hand. What this branch changed in one of these files:
`git log origin/main..origin/stream-3-platform-app -- <file>` (most of them are named in no commit message).

## What stream 1 needs from this stream

Stream 1 built features that no study can reach, or that a study reaches only through an option in `solver.extra`,
because the wiring is in folders of this stream. The exact changes are written on the branch `stream-1-solvers-contact`,
in `research/synthesis/stream-1-handoff.md` (part "What no study can reach yet") and the five design notes it names:

- ties between separate meshes in the linear studies: `src/fea/studies/run.py`, `inhouse_structural.py`, `inhouse.py`,
  `extras.py`, `preflight.py`, two places in `src/fea/fem/thermoelastic.py` (a file of stream 2), and the tests that pin
  today's refusal (`stream-1-tie-design.md`, "Patch in folders of another stream", ten items)
- load histories and the implicit quasi-static study: `run.py` still sends `quasi_static` to CalculiX
- the route to the low-memory solvers and the solver options: `src/fea/studies/extras.py`, `inhouse.py`,
  `inhouse_structural.py`, `inhouse_thermal.py`, `preflight.py`, `assumptions.py`, `run.py`, one line in
  `src/fea/core/study.py`
- modal with pre-stress: a field `prestress` in `ModalOptions`, a branch in `run_modal`, `run.py`, `assumptions.py`
- friction and contact: titles for the checks `contact_stick_stiffness`, `contact_near_sliding`, `contact_tension` in
  `gates.py`, entries in the field tables for `contact_shear` and `contact_slip`, the routing in `run.py`

One request of this stream to stream 1 is already done there: the equilibrium check of the in-house nonlinear solver has
its allowance for rounding since `e9066e7` on that branch, and a free heated part passes it.

After both branches are in `main`, run `tests/studies` and try bonded parts on the CalculiX path once more: stream 1 writes
bonds in `fea.ccx.solve` in another way than `main` does, and the proof in `bonds.py` and `stress_error.py` reads what it
writes (`provenance.contact_methods`).

## What comes next

In the order of `takeover-plan.md`, as the reader who checked the work list found each item ("I" in the work list at the
end is that reader):

- 1. Live Claude Code session, STEP file to picture: partly. A scripted MCP client walks the whole guide
  (tests/interfaces/test_mcp_session.py, a61ae6f), but no real Claude program has connected. Start at
  docs/getting-started.md steps 1 to 4: .mcp.json is missing in this copy, so copy docs/mcp.json.example first. Then judge
  the MCP limits in src/fea/interfaces/mcp.py and record what breaks.
- 2. Real CAD files through the import gate, then names against rules: partly. The name/rule check is connected (face_rules
  at import, 'rule' beside a name in a study). No real CAD file has been read. Waits on SolidCraft or Fusion STEP files from
  the owner; put them in a folder, set FEA_CAD_FILES and run tests/geometry/test_cad_files.py.
- 3. One-card machine (GPU timeout, time limit, memory cap, removing jobs): partly, nearly complete. Job limits, job.remove
  and one rerun after a lost card are built (src/fea/engine/limits.py, removal.py, gpu_loss.py). Left: a long-kernel probe
  on the display card, with a real timeout never tried; limits at submission through MCP; and exclusive jobs, which wait on
  the owner.
- 4. Results and pictures (edge reactions, moments in the balance, symbols, animation over time): done.
  src/fea/results/query.py, src/fea/viz/setup.py, render.animation in src/fea/commands/render.py. Isolines, isosurfaces and
  a sheet of several runs are extra wishes that wait on the owner.
- 5. Confidence card and verification harness: partly. Built: run-twice gate (eigen solves only), symmetry gate,
  study.mesh_series, band from two solvers (study.run --compare-solvers), bands for higher modes, reuse that checks
  settings, a time limit for in-house solves, a tier runner. Left: bands for events and transient temperatures (no
  derivation exists), a schedule for the nightly and weekly tiers (where they run is undecided), and a first full tier run
  on this machine. Start at src/fea/studies/evidence.py and stress_error.py for the card, scripts/verify-tier.ps1 for the
  tiers.
- 6. Desktop app and use-case layer: open, waits on the owner (look, scope, Rust/Tauri installs, which use case first;
  takeover-plan.md section 7 item 1). Only small pieces exist: origin options of fea serve, results.compare_cards,
  study.mesh_series.

Waiting on the owner. These are choices of scope, or of what may be installed. They are not parameters:
`owner-decisions.md` rules that no parameter waits for a decision. For a parameter take a working value, write it in
`working-assumptions.md` and go on.

- which use cases come first
- whether Node, Rust and Tauri may be installed on the build machine for the desktop app
- whether the engine may be entered as a connector in a Claude Code session (`docs/mcp.json.example`)
- real CAD files (STEP) for the import gate
- where the nightly and weekly tiers of verification run
- jobs that take the graphics card for themselves

## How this reaches `main`

- `takeover-plan.md` (section 6) asks for one branch for each piece of work, merged into `main` by a pull request that
  states the numbers of the whole suite before and after. This stream was not run that way: every batch is one commit on
  this one branch, with its numbers in the commit message, and nothing was merged.
- The builder pushes to this branch only, never to `main`, and merges nothing. So far one pull request is in `main`: the
  plan and the three work lists.
- This branch merges into `main` without conflict today. That ends when a branch of stream 2 that edits the same files
  goes in first; see "Conflicts with stream 2".
- The study contract (`src/fea/core/study.py`), the pre-run check (`src/fea/studies/preflight.py`) and the dispatcher
  (`src/fea/studies/run.py`) belong to this stream. The plan asks streams 1 and 2 to change them by a small pull request
  that this stream reviews. Stream 1 wrote its changes down as text for that reason; the branches of stream 2 edit files
  of this stream themselves, which is where the conflicts come from.

## If you take both streams

A suggested order. Nothing in it was decided by the owner.

1. The two second looks: `7c24a43` here and `35893c2` on the branch of stream 1. They do not depend on each other.
2. The branch of stream 1 into `main` first. It conflicts with nothing.
3. Then this branch and stream 2. They changed the same files, so whichever goes second has conflicts to settle by hand;
   "Conflicts with stream 2" lists the files and the branches.
4. The whole suite on the merged tree. The failure of `tests/ccx/test_review_model.py` here is repaired on the branch of
   stream 1, and the four failures there are repaired here, so these five should be gone. This was not run. The test of
   the second mesher that failed once here has no repair: it can fail on any tree.
5. Only then the changes of "What stream 1 needs from this stream". They touch `run.py`, `preflight.py`, `extras.py` and
   `inhouse.py`, which this stream and stream 2 both changed; made earlier, they add to the conflicts.

## The work list today

`takeover-stream-3.md` was written on 2026-12-24; `7d94e37` reworded some of its lines and moved none, so the line numbers
below are those of the file. Its entries of size XL and L and those found by the checkers, as they stand on this branch
(checked against the code on 2026-12-30 by a reader who did not build it):

### Done (31)

- **Spawn race: a child can be left suspended outside its job if the caller dies mid-spawn** (line 42, L). c708ad3:
  src/fea/engine/winjob.py:530-535 calls CreateProcessW with PROC_THREAD_ATTRIBUTE_JOB_LIST. Tests:
  tests/engine/test_spawn_in_job.py and test_win_review.py::test_review_2..., whose xfail mark is gone.
- **fTetWild fallback refuses point sizes** (line 48, L). c708ad3, adjusted in a61ae6f: src/fea/mesh/tetwild.py:242-261
  resolves point sizes into the sizing field. Test:
  tests/commands/test_mesh_walls_and_limits.py::test_the_second_mesher_makes_smaller_elements_around_a_point_too. Left: The
  feature is complete, but its test can fail now and then because the mesher has no seed (it did in the 7c24a43 run).
- **Symmetry gate is defined and never measured** (line 65, L). 34b8aec: src/fea/studies/symmetry.py finds the planes and
  calls symmetry_gate (:318), used by evidence.py:128. Its floor was repaired in c708ad3 and a61ae6f. Test:
  tests/studies/test_card_measured_gates.py:72-103. Left: Layers heated between held faces thinner than about 1/1000 of
  their side are not judged; the card says so.
- **No one-mesh band for higher modes** (line 68, L). 34b8aec: higher_modes_band (errorband.py), ModeErrorEvidence.higher
  (evidence.py:593-611). Test: test_the_band_of_the_higher_modes_holds_the_truth_on_one_mesh_and_on_a_series. Left: How
  often the band holds has not been counted (build-status.md). Large models get none, because the estimate stops at a work
  limit (HIGHER_MODES_WORK).
- **Engine death during spawn leaves a suspended child (review finding 2, strict xfail)** (line 71, L). Same as line 42
  (c708ad3); no xfail mark is left in tests/.
- **D6 name-versus-rule cross-check is not wired into any command or study** (line 77, L). 34b8aec and c708ad3: face_rules
  at import (src/fea/geometry/store.py:266 check_name_rules, code face_name_rule), a 'rule' beside a name in a study, and
  refusal codes in the pre-run check (preflight.py:679). Tests: tests/geometry/test_face_name_rules.py,
  tests/studies/test_name_refusals.py. Left: The check runs only when a rule is given. The owner's ruling on D6 is not
  recorded in the plan.
- **No command runs a mesh-convergence series, though accurate fidelity promises one** (line 104, L). 34b8aec:
  study.mesh_series (src/fea/commands/study_series.py:223), tests/commands/test_study_mesh_series.py. Left: A study that
  takes its temperatures from another result is refused (mesh_series_needs_one_mesh).
- **Preflight drops a check with only a log line when another engine's module fails to import** (line 546, found by the
  checkers). c708ad3: src/fea/studies/preflight.py:4069 records the module and :451 adds the failing check check_left_out.
  Test: tests/studies/test_name_refusals.py:56.
- **The symmetry limit is documented as a live working assumption, and as the wrong thing** (line 549, found by the
  checkers). working-assumptions.md:812-814 now says 'mirror symmetry of the answer', and the gate is wired in (34b8aec,
  src/fea/studies/symmetry.py).
- **State note: the clone is no longer bare, so findings premised on nothing being installed need a second look** (line 555,
  found by the checkers). A state note, not a task. This copy has .venv, tools/ccx-2.24-ms0.2, machine.toml and
  runs/workspace; the commits record whole-suite runs with 7 skips. Left: There is no .mcp.json in this copy (it is
  git-ignored).
- **No time limit for a job in the engine** (line 558, found by the checkers). 34b8aec: src/fea/engine/limits.py
  (job_time_limit_s), command job.limit (src/fea/commands/jobs.py:72), tests/engine/test_job_limits.py. Left: The default is
  still no limit. Limits cannot be given at submission through the MCP tools; job.limit works afterwards.
- **More machine-A wording and a dangling scratch reference in engine docstrings** (line 567, found by the checkers). A
  search of src/fea/engine finds no 'machine A', '3990X' or scratch citation any more. Wording only, so no test covers it.
  Left: affinity.py:614 keeps '112 GiB of 128' as one of three worked examples.
- **Mesh GPU paths default to card 1, machine A's compute card** (line 570, found by the checkers). 7d94e37: with no setting
  the engine chooses the card itself (src/fea/core/config.py:81-126, :230). Test: tests/core/test_card_choice.py. The mesh
  code takes its card through fea.core.gpu. Left: The probe for display time-outs on long kernels (line 74).
- **The elements-through-a-wall number is kept in at least four places, not two** (line 576, found by the checkers).
  c708ad3: src/fea/mesh/walls.py is the one table, read by recipes.py:39, thickness.py:70 and commands/_meshio.py:47. I did
  not confirm a test that holds the modules together. Left: The quick recipe still builds 1 element where 2 are suggested;
  that choice is the owner's.
- **The guide and its own test disagree: the guide has no 'fea.exe stop' line** (line 582, found by the checkers). 7d94e37:
  docs/getting-started.md:118 has the line. The test is in tests/interfaces/test_engine_stop.py; the later suite runs do not
  list it as failing.
- **Tests and the engine treat a broken import of the project's own modules as a skip or a log line** (line 588, found by
  the checkers). c708ad3: src/fea/interfaces/server.py:439 refuses to start (tests/interfaces/test_broken_build.py).
  7d94e37: tests/conftest.py turns a skip caused by a failed import of this project's own module into a failure. Left:
  importorskip on fea modules remains in the test folders of streams 1 and 2; the conftest rule covers it.
- **Per-user absolute paths in tracked files** (line 603, found by the checkers). 7d94e37: tools.lock.json holds no folder
  (tests/engine/test_doctor.py:369); research files use <project folder> or <user folder>, and the scripts read the
  folders from environment variables (scripts/env.ps1, scripts/env.sh, research/_tools/resume-codex.sh). The no-user-folder
  hook in .pre-commit-config.yaml checks it. Left: The hook runs only after somebody installs prek or pre-commit.
- **Colour map and band count cannot be chosen through MCP, HTTP or CLI; planned safety-factor threshold map absent** (line
  606, found by the checkers). 34b8aec: colormap and bands in src/fea/commands/render.py:139-155, and a safety_factor map in
  src/fea/viz/style.py:112-119. Test: tests/commands/test_render_colours.py.
- **Load balance checks net force only; moment loads are never balanced** (line 609, found by the checkers). 7d94e37:
  the class _MomentBalance and the moment_balance row (:925) in src/fea/results/query.py. Test:
  tests/results/test_moment_balance.py::test_a_study_with_a_moment_only_is_balanced_by_its_moment.
- **Pillow and matplotlib are used directly by fea.viz but not declared as dependencies** (line 612, found by the checkers).
  7d94e37: pyproject.toml:30-31.
- **Element fields can only be drawn smoothed to the nodes** (line 621, found by the checkers). c708ad3: element_colours
  'flat' (src/fea/commands/render.py:162), added to render.animation in a61ae6f (:775). Test:
  tests/commands/test_render_flat_colours.py.
- **The default compute card is card 1, which the new machine does not have** (line 624, found by the checkers). 7d94e37:
  src/fea/core/config.py:81-126 chooses a card without a display, else the only card. Test: tests/core/test_card_choice.py.
- **Card tuning constant was measured on machine A's processor** (line 627, found by the checkers). c708ad3: the comment at
  src/fea/studies/evidence.py:145 gives new timings (0.27 s against 0.44 s) and the values stay 16_384 and 4. That these
  were taken on this machine is my reading; the comment says only '64-core desktop'. Speed only, no test.
- **A yielded result still gets a displacement band from the linear-elastic error estimate** (line 633, found by the
  checkers). 34b8aec: YIELDED_NO_DISPLACEMENT (src/fea/studies/evidence.py:183). Test:
  tests/studies/test_card_measured_gates.py:320-322.
- **A mesh series also covers only the lowest mode** (line 636, found by the checkers). 34b8aec:
  test_the_band_of_the_higher_modes_holds_the_truth_on_one_mesh_and_on_a_series
  (tests/studies/test_card_measured_gates.py:261). I read the test's name and the band code, not the whole series code.
- **The settings doc describes the symmetry limits as a matrix check** (line 639, found by the checkers). Same as line 549:
  working-assumptions.md:812-814.
- **A committed test fails against the committed guide: it expects a 'fea.exe stop' line that is not there** (line 642,
  found by the checkers). Same as line 582 (7d94e37, docs/getting-started.md:118).
- **Target status 'unconfirmed' is promised as 'not a pass criterion' but the harness never reads it** (line 651, found by
  the checkers). judge() in src/fea/verify/harness_extract.py:119-134. Tests: tests/verify/test_verify_harness_logic.py:375,
  tests/verify/test_tier.py:77. The commit was not traced.
- **A forced device is not recorded in the report, and the fixed note says the harness changes nothing else** (line 654,
  found by the checkers). harness_model.py:299 and harness_report.py:333. Test:
  tests/verify/test_harness_reuse.py::test_a_forced_device_is_in_the_report (34b8aec added device to verify.run).
- **The 'Not run' section leaves out levels that failed below the judged level** (line 657, found by the checkers). 34b8aec:
  section 'Mesh levels not solved' in src/fea/verify/harness_report.py:155. Test: tests/verify/test_verify_harness_logic.py,
  test_levels_that_were_not_solved_are_listed_while_a_coarser_one_counts. Left: The
  committed 2026-12-23 reports do not have the section, since they were not written again.
- **The manufactured-solution library is not part of any harness run or tier** (line 663, found by the checkers). c708ad3:
  src/fea/verify/harness_manufactured.py, used by harness.py and tier.py. Test: tests/verify/test_harness_manufactured.py.
  The guide names --no-manufactured.

### Partly done (18)

- **Use-case layer: sweeps, comparison, activity log, shared UI state** (line 29, XL). New: results.compare_cards and
  results.export_card (c708ad3, src/fea/commands/study_cards.py, tests/commands/test_study_cards.py), and study.mesh_series
  (34b8aec, src/fea/commands/study_series.py). No command for sweeps, response fits, a decision log, UI state or undo in
  docs/commands.md. Left: Sweeps, a decision log, shared UI state, undo and an engine-wide event stream. The owner has to
  say which use case comes first (open in a61ae6f).
- **OCP 8.0.1 hides BRepCheck statuses and ShapeFix messages** (line 45, L). src/fea/geometry/gate.py:486 still says 'defect
  reported, kind not available' and :533 names the OCP limit. The other half changed in c708ad3 or an earlier batch (commit
  not traced): src/fea/geometry/heal.py now reports faces made anew with no measurable change (rewritten_faces, change
  'rewrite_face'). Left: Edge, vertex and solid defects are located but not named. This needs a newer OCP binding or a small
  native helper.
- **Error bands missing for several result kinds** (line 62, L). Higher modes and buckling factors have a band (34b8aec,
  higher_modes_band in src/fea/studies/errorband.py, tests/studies/test_card_measured_gates.py). Large deformation,
  transient heat and events are refused a band by name (LARGE_NO_BAND, src/fea/studies/evidence.py:240 and :1931). Left:
  Bands for transient temperature, large deformation and dynamic events. a61ae6f says no derivation exists.
- **GPU timeout (TDR) on a shared display card is only reported, never handled or probed** (line 74, L). 34b8aec:
  src/fea/engine/gpu_loss.py recognises a lost card; the job runs once more in a new process, then ends with gpu_lost
  (tests/engine/test_gpu_loss.py, stand-in errors only). No long-kernel probe and no splitting of kernels exist. Left: Run a
  long-kernel probe on this card, then raise TdrDelay (admin right) or split kernels. A card lost inside a solver is caught
  there and the work goes on on the CPU, so the engine does not see it.
- **Real CAD exports never tried; test G6 waits for a SolidCraft STEP** (line 80, L). 34b8aec added
  tests/geometry/cad_files.py and test_cad_files.py, which read real exports from the folder named by FEA_CAD_FILES. The two
  tests skip because no real file was available. Left: The owner supplies SolidCraft and Fusion exports; then fix what the
  reader, gate and name collection get wrong.
- **No animation over time or load steps; no isolines or isosurfaces** (line 97, L). 34b8aec: render.animation
  (src/fea/commands/render.py:852, tests/commands/test_render_animation.py); a61ae6f added flat element colours to it. No
  isoline or isosurface code in src/fea/viz. Left: Isolines and isosurfaces, which wait on the owner.
- **Geometry tests use no real CAD exports** (line 108, L). Same as line 80: the test reader exists
  (tests/geometry/cad_files.py, 34b8aec); there are no files. Left: Real files from the owner.
- **The measurements behind several gate defaults are cited from a file that is not in the clone** (line 552, found by the
  checkers). No scratch path is left in src/fea/studies; the comments in gates.py (:303, :344, :353) state the measured
  figures. working-assumptions.md:231, :239, :337 and :409 still cite scratch reports. Left: The band study behind the
  numbers is not in the repository and was not repeated.
- **Windows long paths are off and the project path is long; the engine only warns** (line 564, found by the checkers). The
  doctor still only warns (doctor.py:757-769). 7d94e37: README.md asks for a folder of at most 110 characters and
  scripts/setup.ps1:21 holds that limit. Left: Switching long paths on needs an administrator. A short project path avoids
  the problem.
- **Mesh node ceilings and time estimates are numbers measured on machine A** (line 573, found by the checkers).
  src/fea/commands/_meshio.py:66-74: the comments now say 'measured on the first workstation, not on this machine' and that
  20 million is worked out, not measured. The values are unchanged. The node-count script is
  tests/mesh/measure_node_counts.py (c708ad3). Left: Measure MAX_NODES, GMSH_SECONDS and TETWILD_SECONDS on this machine.
- **Compiled files and run leftovers sit in the working copy although git-ignored** (line 579, found by the checkers). The
  cited generator scripts now exist in the repository (tests/mesh/write_golden_meshes.py, measure_node_counts.py, c708ad3).
  __pycache__ and scratch/ folders are still in this copy; the CalculiX tests write there. Left: Tidiness only: both are
  git-ignored and may be deleted.
- **Machine A values left in interface and command code** (line 585, found by the checkers).
  src/fea/interfaces/server.py:8-14 no longer names one machine's reserved ports; commands/verify.py:47 and _meshio.py:67
  say the times come from another workstation. TIER_MINUTES (verify.py:50) and MAX_NODES keep the old values. Left: Time the
  tiers and measure the node ceiling on this machine, when it is quiet.
- **Oracle environment uses closed-source MKL where the plan names OpenBLAS or AOCL** (line 591, found by the checkers).
  build-plan.md:44 now records it ('as built ... resolves BLAS to MKL 2026.2.1, closed; no decision records it').
  oracle/pixi.toml and pixi.lock are unchanged. Left: A decision: keep MKL or move the environment to OpenBLAS.
- **Machine-A values in code defaults, plan, briefs and deck** (line 597, found by the checkers). The card default is fixed
  (7d94e37, config.py) and build-plan.md:11 states the real machine B (a61ae6f). Still machine A:
  research/briefs/build-common.md:15, review-common.md:27-28, takeover-common.md:28 ('card 1 is the compute card'), and the
  lane sizes in scheduler.py:99-104. Left: Correct or mark the briefs, and review the lane sizes for 256 GB.
- **Deck never revised; it contradicts the status file and the plan** (line 600, found by the checkers). a61ae6f corrected
  eight slides (among them mcp.html, risks.html, ui.html, next.html), held in part by
  tests/interfaces/test_plan_documents.py. The slides were edited and not rendered. build-plan.md section 0 still says the
  deck needs a revision pass; synthesis.md carries no mark that it is superseded. Left: Look at the rendered deck once and
  mark synthesis.md as background only.
- **Two separate display-unit tables; viz/units.py claims to be the only one** (line 615, found by the checkers). Both
  tables remain (src/fea/studies/describe.py:64, src/fea/viz/units.py:89). The unit thresholds were aligned, and per the
  units.py docstring tests/viz/test_units.py holds the two together. Left: One table for both. Areas and volumes, the unit
  of an exact zero, and the number of digits still differ. a61ae6f lists it as waiting on the owner.
- **confidence.attach is never called, so a run stores the card but not the card's headline summary** (line 630, found by
  the checkers). attach still has no caller in src. Its docstring (src/fea/studies/confidence.py:549-557) now says this is
  intended: a run stores the whole card and every command reads that. The commit text of c708ad3 ('the card's headline
  summary is stored with a run') does not match the code: run.py:757 sets only result.confidence. Left: Nothing is needed
  for the commands. Call attach, or fill summary['confidence'] in run.py, only if a short summary is wanted.
- **Tests lock in two of the known gaps** (line 660, found by the checkers). The Hertz gap is explained:
  tests/verify/test_analytic_dynamics.py:429 shows one constant that meets the published number to 0.3 %; the 5 % assertion
  stays at :425. tests/verify/test_cases.py:69 still expects needs_ccx on epp_thick_cylinder. Left: Clear needs_ccx on
  epp_thick_cylinder together with its test (the physics owner's case), and decide on a line-contact case.

### Open (9)

- **Quick-fidelity error band has no calibration data source** (line 39, L). calibrated_band, QuickCalibration and
  CalibrationPair (src/fea/studies/errorband.py:705-734) are used by tests only. The misleading card sentence is gone:
  src/fea/studies/gates.py now says quick bands come from the same evidence as any other mesh. Left: Record quick/accurate
  pairs, store them and pass them to the card builder. The owner-marked twin is line 101.
- **Contact misses: crossing edges and flush stacked parts** (line 52, L). No file under src/fea/explicit is changed on this
  branch. src/fea/explicit/contact_gaps.py still only reports both cases; build-status.md 'Known gaps' repeats it. Left:
  Edge-to-edge contact or a finished 'points' method. The code belongs to stream 2 (J).
- **Build-plan section 6 measurements with no recorded result** (line 55, L). No commit records measurements 3, 9, 11, 12,
  14 or 16, the SolidCraft half of 5, the morphing half of 10 or the walk-on-stars half of 18. Measurement 13 is only
  touched by a scripted MCP client (a61ae6f, tests/interfaces/test_mcp_session.py), not a real Claude session. Left: Run and
  record the measurements that still matter. 16 (long-kernel probe on the display card) and 13 (live Claude) are the
  relevant ones on this machine.
- **Stack items the plan marks "later"** (line 59, L). A search of src for lobpcg, amgcl, mmgpy and nsight finds nothing;
  playwright is pinned and unused. Left: All of them, if still wanted. The eigensolver and AMGCL belong to the solver
  stream.
- **Driver check is opt-in and not armed; 595.97 is never compared with the 597.06 baseline** (line 561, found by the
  checkers). machine.toml in this copy has no [doctor] table, and scripts/setup.ps1 does not write one. docs/settings.md:36
  now explains the table; doctor.py:890 and :935 still say 'the same build on both machines'. Left: Decide the driver build
  (an approval held by the owner), then set driver and gpu_count = 1 under [doctor] in machine.toml.
- **Committed verification reports are read-backs from machine A; nothing has been re-solved on the new machine** (line 594,
  found by the checkers). verify/reports holds only 2026-12-23; the branch changed only paths in its two JSON files. 34b8aec
  says no whole tier was run and no later commit reports one. The runner exists: scripts/verify-tier.ps1,
  src/fea/verify/tier.py. Left: Run tier T2 on this machine, compare with the old numbers, commit the new report.
- **No picture that compares several runs on one sheet** (line 618, found by the checkers). render.views is one sheet of up
  to four views of one result (src/fea/commands/render.py:568). A note only says whether two pictures share colours (:203,
  :347). Left: A sheet of several runs, if the owner wants it (named as waiting on the owner in a61ae6f).
- **CalculiX tests write their run folders into the project tree, and this clone's location leaves almost no path length**
  (line 645, found by the checkers). tests/ccx/test_solve_linear.py:49, test_model_helpers.py:20, test_frd_decks.py:22 and
  test_model.py:271 still write under <project>/scratch. The short-path rule in README.md avoids the failure. Left: Send the
  run folders to a temporary folder. The files belong to stream 1 (L).
- **Wall-clock limits and one lane count in tests were set from machine A** (line 648, found by the checkers). The limits
  are as they were, for example tests/engine/test_doctor.py:209 and tests/engine/test_affinity.py:158. No run records one
  of these tests failing on a quiet machine; 34b8aec records timing tests that failed under load and passed alone. Left:
  Nothing to change until such a test fails on a quiet machine.

### Waits on the owner (12)

- **Planned support and load kinds are not in the contract** (line 12, XL). src/fea/core/study.py:175 still has the four
  supports Fixed, Displacement, Frictionless, EdgeDisplacement and the same load classes (:179-245). c708ad3 lists this
  under 'For the owner'. Left: The owner ranks the kinds (pin, remote force, bearing, preload, rotation, hydrostatic,
  elastic support, point mass); each then needs contract, engines, CalculiX cards, pre-run check and tests.
- **GPU discovery and process control refuse any platform but Windows** (line 16, XL). The refusals still stand:
  src/fea/engine/gpus.py:69 and src/fea/engine/affinity.py:151. The list itself calls this a deliberate scope. Left: Nothing
  unless the owner wants a port.
- **fTetWild fallback limits: not repeatable, no body interfaces, straight sides** (line 20, XL). The header of
  src/fea/mesh/tetwild.py (:9, :27) still states straight-sided elements and no interface triangles, and there is no seed.
  Around it, these changed: point sizes (c708ad3, a61ae6f), one retry after a crash (7d94e37), face tagging (ddcb247,
  3c23bb8). Left: The three limits named in the title are unchanged. The owner decides whether fallback-only use is enough.
- **No desktop UI or shell exists** (line 23, XL). No package.json, Cargo.toml or UI code in the repository; build-status.md
  'Known gaps' says the UI is not part of this build. Only a preparation exists: fea serve takes --allow-origin and
  --allow-host (7d94e37, src/fea/interfaces/cli.py, tests/interfaces/test_serve_options.py). Left: Everything. It waits on
  the look, the scope and the approval to install Rust and Tauri.
- **Desktop UI and shell (owner need 5)** (line 26, XL). Same as line 23: no UI code; docs/getting-started.md:3 says there
  is no app window yet. Left: Everything, after the owner's decision.
- **Browser (Playwright) render path has no code** (line 33, XL). playwright is only pinned in pyproject.toml:66; no import
  in src. a61ae6f lists it as waiting on the owner. Left: Needs the app's viewer first.
- **Planned mmg remesher and Netgen alternate mesher have no code** (line 84, L). No mmgpy in src or pyproject.toml;
  'netgen' is only Gmsh's own optimiser switch (src/fea/mesh/recipes.py:100, :190). Left: The owner decides whether either
  is still wanted.
- **Owner approvals are flags the assistant can set itself** (line 88, L). src/fea/commands/geometry.py:362-379 still says
  the engine cannot check owner_approved; owner_approved_limits and the owner_accepts flags are plain arguments. Left: A
  confirmation outside the client (app prompt or a permission rule), after the owner chooses.
- **Moment load limits and thin load taxonomy** (line 91, L). study.py's load list is unchanged; build-status.md 'Known
  gaps' still says a moment keeps its direction and CalculiX refuses it with large deformation. Left: New load kinds (see
  line 12) and a moment that turns with the part.
- **D4: code_aster second checker absent** (line 94, L). oracle/pixi.toml is unchanged on this branch (CalculiX and MUMPS
  only); there is no adapter in src. The deck now says 'not set up' (risks.html). Left: The owner's decision, then an
  environment and an adapter.
- **Quick-fidelity calibration band is not wired and has no data** (line 101, L). No caller of calibrated_band outside
  tests; c708ad3 lists it for the owner. Only the untrue card sentence was corrected (gates.py). Left: Run the planned study
  (3 parts, 5 thicknesses), store the pairs, wire the band in.
- **Paid plan benchmarks with no case: NAFEMS T1-T4, R0049 (NL1, NL7B), R0081 CGS-1..10** (line 111, L). No such name in
  src/fea/verify or verify/targets.yaml. Left: The owner decides whether to buy the documents.

### The entries of size M and S

The reader settled only what the commits and the code show plainly. Done (60):

- **Input-refusal table cited by the status report is not in the clone** (line 117, M). c708ad3: src/fea/studies/inputs.py,
  tests/studies/test_input_table.py
- **symmetry_gate is defined and exported but nothing calls it** (line 120, M). 34b8aec: src/fea/studies/symmetry.py:318,
  tests/studies/test_card_measured_gates.py
- **Planned NVML check that a worker sits on its card is not wired** (line 126, M). c708ad3:
  src/fea/engine/worker.py:595-616 (_card_note), tests/engine/test_worker.py:271-305
- **Gmsh worker has no memory cap at all** (line 132, M). 34b8aec: src/fea/mesh/generate.py:333-344 (JobObject),
  memory_limit_gb of mesh.generate, tests/mesh/test_gmsh_memory_limit.py
- **Golden meshes and size-fit constants depend on scripts that are not in the clone** (line 142, M). c708ad3:
  tests/mesh/write_golden_meshes.py and tests/mesh/measure_node_counts.py
- **No command or route removes finished jobs** (line 148, M). 34b8aec, repaired in c708ad3: job.remove
  (src/fea/commands/jobs.py:105), src/fea/engine/removal.py, tests/commands/test_job_commands.py
- **setup.render refuses face rules that need the CAD shape** (line 151, M). 34b8aec: the needs_cad_shape refusal is gone
  from src/fea/commands/setup.py; tests/commands/test_pipeline_cases.py
  (test_a_rule_on_the_cad_shape_is_settled_without_loading_the_cad_kernel_here)
- **No README and no command, HTTP or settings reference** (line 154, M). 7d94e37: README.md, docs/commands.md,
  docs/settings.md, scripts/write_reference.py, tests/interfaces/test_docs_reference.py
- **Reactions of edge supports are not reported** (line 197, M). 7d94e37: src/fea/results/query.py;
  tests/results/test_moment_balance.py::test_a_beam_on_two_edges_shares_its_load_between_them
- **Singularity screen does not see edge supports or point loads** (line 201, M). 7d94e37 and later: edge_support_nodes in
  src/fea/results/singular.py, tests/results/test_singular_edge_supports.py. The study has no point loads, so there is no
  rule for them.
- **Load balance leaves out contact and springs** (line 205, M). c708ad3: the note now says contact between bodies cancels;
  tests/results/test_moment_balance.py::test_contact_between_bodies_cancels_and_the_note_says_so. The study has no spring
  input.
- **Moment loads and general contact have no symbol in the set-up picture** (line 209, M). 34b8aec: _moment_symbol in
  src/fea/viz/setup.py:625, tests/viz/test_setup_symbols.py
- **Some stored fields are in no table** (line 213, M). c708ad3: component columns for unknown fields in
  src/fea/results/tables.py, tests/results/test_tables.py:214-221. Fields that are too wide are still named under
  not_tabulated.
- **Render helper assumes drawing and solving use different cards** (line 216, M). c708ad3 and a61ae6f: src/fea/viz/card.py
  (render_out_of_memory), tests/viz/test_card_memory.py. Tested with a stand-in for the free memory only.
- **Card comparison and Markdown/JSON export are written but reachable from no command** (line 219, M). c708ad3:
  results.compare_cards and results.export_card in src/fea/commands/study_cards.py, tests/commands/test_study_cards.py
- **CalculiX and oracle-solver tests skip silently on a fresh clone** (line 227, M). c708ad3: scripts/test.ps1 -Complete
  (--complete, -rs) stops when the card or a solver is missing
- **Markers smoke, t0 and t1 are registered but no test carries them** (line 231, M). 7d94e37: tests/suite_sets.py lists
  smoke, smoke_gpu and T0; tests/test_suite_rules.py. t1 is still carried by no test and pyproject.toml says so.
- **Golden mesh generator is not in the clone; the check drops out on a Gmsh upgrade** (line 240, M). c708ad3:
  tests/mesh/write_golden_meshes.py; README.md says when to run it
- **reuse mixes stored case results without checking settings; the delivered report header contradicts its contents** (line
  246, M). 34b8aec: src/fea/verify/harness_reuse.py (fingerprint), tests/verify/test_harness_reuse.py. The committed
  2026-12-23 report itself is still the old one.
- **Three cases still use harness-private extensions; the public edge and temperature inputs have no benchmark; comments are
  stale** (line 249, M). 34b8aec and c708ad3: EdgeDisplacement in src/fea/verify/cases/nafems_fv52.py:82 and
  nafems_le10.py:80. LE11 stays on the extension because its field is not linear.
- **Gate limits and preflight limits are unreviewed suggestions** (line 259, M). c708ad3: docstrings at gates.py:191 and
  preflight.py:106 now say working values; tests/studies/test_working_values.py pins them. The checker found that no owner
  review is pending.
- **Large deformation: status says no one-mesh band, the code still makes a small-strain one** (line 307, M). 34b8aec:
  LARGE_NO_BAND in src/fea/studies/evidence.py:240 and :2659, tests/studies/test_card_measured_gates.py:326
- **Default compute GPU is card 1 (machine A layout)** (line 322, S). 7d94e37: src/fea/core/config.py:81-126,
  tests/core/test_card_choice.py
- **Stale skip guard in the preflight rigid-mode test** (line 326, S). plain imports in
  tests/studies/test_preflight_rigid.py
- **Default compute card is 1; doctor fails and in-process GPU work falls back on a one-GPU machine** (line 330, S).
  7d94e37: src/fea/core/config.py, tests/core/test_card_choice.py
- **Hardware tests exist only for machine A and skip elsewhere** (line 334, S). c708ad3: tests/engine/test_doctor.py:103
  (one card that drives the display)
- **system.doctor_deep needs a GPU lane and can disagree with fea doctor** (line 341, S). c708ad3: gpu_optional in
  src/fea/commands/system.py:141 and src/fea/engine/service.py:457. The full deep doctor was not run in a CPU lane.
- **gpus.py says workers get CUDA_VISIBLE_DEVICES; the code sets only FEA_GPU_DEVICE** (line 345, S). docstring of
  src/fea/engine/gpus.py:1-7 corrected
- **Doctor's processor-group message contradicts affinity.py** (line 348, S). src/fea/engine/doctor.py:648-649 now says a
  process may run on all groups
- **Doctor expectation texts hard-code machines A and B** (line 351, S). 7d94e37: no 'A: 64, B: 32' or 'A: 2, B: 1' left in
  src/fea/engine/doctor.py
- **Scheduler's NVML fallback numbers cards by NVML index, not PCI order** (line 354, S). c708ad3:
  src/fea/engine/scheduler.py:181-203 sorts by bus and counts a connected monitor
- **Plan's lease/heartbeat columns and launcher job around the engine are not in the code** (line 357, S). a61ae6f: dated
  note in research/review/review-05-engine-interfaces.md accepts the difference
- **Status doc says the 1 % volume rule is not done, but it is built** (line 360, S). a61ae6f: build-status.md:204-206
- **No automatic retry after an fTetWild crash** (line 363, S). 7d94e37: _generate_with_one_retry in
  src/fea/commands/_meshmake.py:96, tests/mesh/test_tetwild_retry.py
- **Leftover build-phase guards can hide a broken install** (line 366, S). 7d94e37 and c708ad3: guards removed in geometry
  and mesh, tests/mesh/test_broken_modules.py; no importorskip left in tests/geometry
- **Fixtures package is used by engine verification code despite its docstring** (line 370, S).
  src/fea/geometry/fixtures/__init__.py:5 now names the verification cases
- **'fea serve' cannot admit a browser or webview origin** (line 377, S). 7d94e37: tests/interfaces/test_serve_options.py
- **Code comments describe a desktop app that does not exist** (line 380, S). src/fea/interfaces/server.py:1 reworded; no
  'desktop app' left in that file
- **stdio MCP transport is not reachable from the CLI** (line 384, S). 7d94e37: mcp-stdio in src/fea/interfaces/cli.py:1517
- **The only user doc is hard-wired to the old project folder** (line 390, S). 7d94e37: docs/getting-started.md uses
  relative paths
- **Doc GPU statement is wrong for a one-card machine** (line 394, S). 7d94e37: docs/getting-started.md:96-112
- **Doc and status disagree on full verification time** (line 397, S). docs/getting-started.md:169-173 separates about an
  hour in-house from several hours with CalculiX
- **Plan's Claude Code step describes a different mechanism and tool names** (line 401, S). a61ae6f: build-plan.md:152
- **Slide deck still says 25 commands** (line 405, S). a61ae6f: deck/project/slides/mcp.html:4 says 68
- **Helper scripts hard-code the previous user's tool paths** (line 408, S). 7d94e37: scripts/env.ps1 and scripts/env.sh
  changed; no user folder found in scripts/
- **Schema-equality test swallows command modules that fail to import** (line 416, S). 7d94e37 and c708ad3: no importorskip
  or broad except left in tests/interfaces/test_http_schema.py
- **Planned pre-commit hooks have no configuration in the repo** (line 419, S). 7d94e37: .pre-commit-config.yaml. The hooks
  are not installed.
- **No fresh-clone setup document; getting-started assumes machine A** (line 423, S). 7d94e37: README.md, scripts/setup.ps1,
  tests/interfaces/test_docs_setup.py. 7d94e37 says the script was not run for real.
- **Status file is stale about git** (line 437, S). a61ae6f: build-status.md:4-5
- **Status file says the repair volume rule is not done, but it is** (line 440, S). a61ae6f: build-status.md:204-206
- **No licence notices file** (line 443, S). c708ad3: docs/third-party.md, scripts/write_notices.py
- **Docs say PyVista off-screen; code draws with raw VTK** (line 446, S). a61ae6f: build-plan.md:26 and :66, note in
  review-06
- **Whole viz test suite skips silently if VTK or Pillow fail to import** (line 452, S). c708ad3: no importorskip left in
  tests/viz or tests/results
- **.vtu export is one step per call, no series file** (line 456, S). c708ad3: results.export_series
  (src/fea/commands/results.py:1090), tests/commands/test_results_series.py
- **Code comment points at a report that is not in the repository** (line 460, S). derivation written out in
  src/fea/results/singular.py, worked out again by tests/results/test_singular_smooth_limit.py
- **A linear result above yield gets no row on the card** (line 463, S). c708ad3: stress_above_yield (gates.py:68),
  tests/studies/test_card_linear_yield.py
- **working-assumptions.md 'the app says' rows lag behind the code** (line 467, S). a61ae6f: the three rows are corrected
  (working-assumptions.md:43-48, :93-95)
- **Machine-A fact tests always skip; nothing asserts the new machine's facts** (line 482, S). c708ad3:
  tests/engine/test_doctor.py:103. The two machine-A tests still skip here.
- **Engine launch tests hard-wire <repo>/.venv/Scripts/python.exe** (line 486, S). c708ad3: sys.executable in
  tests/interfaces/test_server_launch.py:128 and test_engine_stop.py
- **waiting.py is unused scaffolding; the WaitingCase the docs name does not exist** (line 489, S). WaitingCase in
  src/fea/verify/cases/waiting.py:34, tests/verify/test_verify_harness_logic.py:281. No case uses it today.

The other 66 entries of these two sizes were not settled and count as open.

### Notes of the reader who checked the list

- State: branch stream-3-platform-app at 7c24a43, nine commits ahead of origin/main and none behind; local and
  remote-tracking branch agree and the tracked files are clean. I ran no tests; all test numbers here come from the commit
  messages.
- Last whole suite (7c24a43): 10501 passed, 7 skipped, 2 failed. (1)
  tests/ccx/test_review_model.py::test_a_material_name_cannot_add_a_card is stream 1's test and is said to be fixed on
  stream-1-solvers-contact, so it should pass once that branch is merged. (2)
  tests/commands/test_mesh_walls_and_limits.py::test_the_second_mesher_makes_smaller_elements_around_a_point_too: fTetWild
  has no seed and one mesh had 1.47 mm edges against a limit of 1.4 mm; it passed three times alone. Expect it to fail now
  and then.
- Timing and speed tests, such as tests/engine/test_affinity.py::test_four_full_lanes_do_not_share_cores, fail when another
  build loads the machine and pass alone (34b8aec). Judge the suite on a quiet machine. The seven skips include two CAD-file
  tests without files and two machine-A fact tests.
- The riskiest code is the rule that says when a stress is zero, and the stress band: src/fea/studies/stress_error.py,
  bonds.py, evidence.py, gates.py. It was reviewed and repaired six times (a61ae6f to 7c24a43), and the first five looks
  each led to a further repair. The last repair (7c24a43) was checked only by its author, so a second look is the first
  review job.
- Known limits of the card, from the commit messages: some wrong results still pass (675de99: 11 of 676) and 8 of 1,053
  bands missed, by up to 1.27 times; coarse tubes could miss by more in 3c23bb8 (2a205df then widened the readings for
  pressed tubes and reports no miss on 2,500 cases, so this may be out of date); between Poisson ratios 0.49 and 0.499 many
  right results get a warning; coarse curved sleeves can get a needless bond_held warning; the check of the solve is
  made for in-house linear results only, not for CalculiX.
- Merge risk with stream 1: that branch writes bonds in fea.ccx.solve in another way. After both are in main, the
  zero-stress proof and the bond_held check must be tried again on bonded parts (675de99, 7c24a43). The proof also calls
  fea.ccx.contact.plan_contacts.
- Requests to stream 1 (L): the in-house nonlinear solver calls its equilibrium check without an allowance for rounding, so
  a free heated part fails it (12 of 12 cases); the patch was tried outside the repository and is not committed. Also:
  assumptions.py says tied nodes follow the other side 'exactly' even when none was tied, and the count of untied nodes per
  tie is not kept.
  Note of the builder: the first of these is done on the branch of stream 1 since e9066e7 (its check has the
  allowance); see "What stream 1 needs from this stream".
- Requests to stream 2 (J): the cooling row on the Reynolds number does not name its setting. Stream 1 or 2 test folders
  still hold old importorskip guards and scratch citations (src/fea/explicit/contact.py, options.py, contact_fake.py;
  src/fea/nonlinear/gpu_element.py).
- One commit message says more than the code does: c708ad3 says the card's headline summary is stored with a run, but only
  the whole card is stored (src/fea/studies/run.py:757). The item 'IGES files' in 34b8aec is not a reader for them: that
  commit added the refusal by name (iges_not_supported, src/fea/geometry/importer.py:286-290), and the guide says so.
- build-status.md is only partly current. It was corrected on 2026-12-25 and matches the code on the 68 commands, job
  limits, card choice, MCP state and gaps. Out of date: its latest test count is that of c708ad3 (10,133 passed); the counts
  per area, code size and accuracy table are from 2026-12-23; the table 'How far to trust the error band' was measured
  before the stress band changed in batch 4 and its five further looks; it does not mention the zero-stress proof, the solve
  check or bond_held.
- docs/getting-started.md describes the branch as it is, as far as I compared it: start, stop, card choice, job limits, STEP
  only, new commands. Its scripted walk-through is a test. The steps inside the Claude desktop app are untested, and the
  tier times it points to were taken on another workstation.
- Other files known to be out of date: takeover-stream-3.md was never ticked off and its line numbers are those of the first
  commit; takeover-plan.md section 8 says machine.toml needs gpu_device = 0, which is now optional; research/briefs still
  describe machine A, including 'card 1 is the compute card'; verify/reports/2026-12-23 are old read-backs; the deck slides
  were edited but never rendered.
- scripts/setup.ps1 was not run for real when it was written (7d94e37), and no later commit says it was. Try it on a clean
  clone, first with -DryRun. The pre-commit hooks are configured but prek or pre-commit has to be installed separately.
- Test limits changed on this branch that the owner was asked to judge: face tagging and size ratio in
  tests/mesh/test_tetwild_fallback.py (a61ae6f, ddcb247), and the 1 % limit for a stress hidden by pressure (ddcb247). A
  bond that tied nothing fails the card even where the stress happens to be right (7c24a43).
- Further open points from the commits: a part moved as a whole by its supports with no load fails 'equilibrium', and
  'energy_balance' fails for parts moved as a whole (ddcb247; not mentioned as fixed later); a card lost inside a solver is
  handled there on the CPU and the engine is not told; GPU warm-up is still off and would need a lock around the card.
- After changing a command run scripts/write_reference.py, after changing a lock file run scripts/write_notices.py, and
  after a Gmsh or fTetWild upgrade run tests/mesh/write_golden_meshes.py; a test fails while docs/commands.md differs from
  the program.
- The list of done entries of size M and S holds only what I could settle from the code. Several of the 66 others are partly
  built: measured walls as an option (measure_walls), the tier runner without a schedule, set-up statements for silent
  cases, scripts/test.ps1 without CI, and a memory limit for fTetWild only when one is given.
