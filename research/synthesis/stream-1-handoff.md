# Stream 1 (L): handoff note, 2026-12-30

For the colleague who takes this stream over. It says where the work stands, how to run it, what is checked and what is not,
and what comes next. The plan behind it is `takeover-plan.md`; the full list of open work is `takeover-stream-1.md`. Both
are in this folder, and so is `owner-decisions.md`, which overrides every plan.

The plan splits the unfinished work into three streams, and the commit messages name them by a letter: L is stream 1
(implicit solvers and contact, this branch), J is stream 2 (events, heat and cooling), A is stream 3 (platform, study
layer and app). Streams 1 and 3 were built by the same builder and are handed over together. The note for stream 3 is
`research/synthesis/stream-3-handoff.md` on the branch `stream-3-platform-app`.

## Words used here

- **The owner**: the person the engine is built for, as `owner-decisions.md` uses the word. Where this note says that
  something waits on the owner, it is a choice of scope that a builder should not make alone: put it to whoever handed
  you this stream.
- **In-house**: the solvers of this project, as against CalculiX, the open-source solver that results are compared with.
- **Tie, bond**: a bonded contact between two parts that have meshes of their own.
- **Refusal**: the answer to a request for something that is not built: an error with a stable code and a hint.
- **Batch**: one piece of work that ends in one commit. **Look**: a review of a batch by a reader who cannot edit; the
  repair of what it finds is the next commit.
- **Card**: the graphics card, where the text is about computing. The **confidence card** is another thing: the list of
  checks stored with every result, each graded pass, warn or fail. **Gate**: one of those checks.
- **Harness**: the program in `src/fea/verify` that runs the benchmark cases and compares them with their references.

## Where things are

- Branch `stream-1-solvers-contact`. The last commit with code is `35893c2`; the commit after it adds this note only.
- Nothing of this branch is in `main` (`70ca661`), and no pull request is open for it.
- Checked on 2026-12-30 with `git merge-tree`, without changing a branch: this branch merges without conflict into `main`,
  with `stream-3-platform-app`, and with each of the 22 `stream-2/*` branches.
- The stream owns `src/fea/fem` (not `thermal.py`, `thermoelastic.py`), `src/fea/solvers`, `src/fea/nonlinear`, `src/fea/ccx`,
  the tests in `tests/fem`, `tests/fem_gpu`, `tests/fem_matfree`, `tests/nonlinear`, `tests/ccx`, `tests/solvers`,
  `tests/solvers_gpu`, and the notes `research/synthesis/stream-1-*.md`. Nothing outside these was edited on this branch.
- Stream 2 is built by someone else, on 22 branches `stream-2/<topic>`. It is still moving: the newest commit there is of
  2026-12-29. Check for conflicts again before a merge. This prints the files in conflict and changes nothing:
  `git merge-tree --write-tree --name-only origin/stream-1-solvers-contact origin/<other branch>`
- The branches `stream-2-events-heat-cooling` and `takeover/continue-build` hold only the plan (`72ecba7`, which is in
  `main`).
- On the build machine the two branches are checked out side by side: the first clone holds this branch, and a git
  worktree of the same repository holds `stream-3-platform-app` (`git worktree list` shows both). Each has a
  `machine.toml` of its own. In the worktree, the folder of CalculiX under `tools/` is a link into the first clone: delete
  nothing under it.

## The commits, oldest first

| Commit | What it adds | Design note |
|---|---|---|
| `08ebd0c` | Restart of nonlinear runs, guards and readers on the CalculiX path, fixes for a machine with one card | (none) |
| `fbb0d89` | Constraints over several nodes and the builder of ties | `stream-1-tie-design.md` |
| `20fa059` | Static, modal, buckling, thermal-stress and nonlinear runs across a tie | `stream-1-tie-design.md` |
| `468798f` | Parity with the `*TIE` of CalculiX; the curved joint and the lap joint measured | `stream-1-tie-design.md` |
| `ebd22b1` | Load histories in the in-house nonlinear solver; an implicit quasi-static study | `stream-1-load-history-design.md` |
| `8d10d97` | Frictionless contact in the in-house nonlinear solver; the `*TIE` card fixed | `stream-1-contact-design.md` |
| `e9066e7` | Coulomb friction in the in-house contact; a loose part starts in touch on the CalculiX path | `stream-1-friction-design.md` |
| `4b8a5fe` | A route to the low-memory solvers, solver options by name, modal with pre-stress | `stream-1-solver-fallback-design.md` |
| `35893c2` | Repair after a second look at `4b8a5fe`: 24 findings in contact and in the solvers | `stream-1-friction-design.md` and `stream-1-solver-fallback-design.md`, sections "As built: the third look" |

Each commit message says what was built, what was measured, which test limits changed and why, and what was left open.
Each design note ends with sections "As built" and "Left open"; where they differ from the text above them, they hold.

## Set up and run

- This branch has no guide for setting up a fresh clone. `docs/getting-started.md` here only starts the engine and connects
  Claude, and it still names the folder of the machine it was written on. The branch `stream-3-platform-app` adds a
  `README.md` with the steps and a script `scripts/setup.ps1` that does them (both new in its first commit, `7d94e37`).
  That script has not been run for real on a clean clone yet: run it with `-DryRun` first and read it, because it
  downloads and installs.
- What a working copy needs (`takeover-plan.md`, section 8):
  - a project folder with a short path: from a folder of 184 characters, 153 tests failed for that reason alone
  - Python 3.14 and the packages of `uv.lock`, in `.venv`
  - CalculiX 2.24 under `tools/`; the address and the hash are in `tools.lock.json`
  - the reference solvers MUMPS and CHOLMOD in a pixi environment (`pixi install --locked` in `oracle/`)
  - a `machine.toml` in the root, which git ignores: `gpu_device` names the graphics card to compute on, and `oracle_env`
    names the folder of the pixi environment where that is not under `oracle/` (as on the build machine, where long
    paths are off in Windows)
- Whole suite, from the root, with the Python of the project (a bare `python` may be another one):
  `.venv\Scripts\python.exe -m pytest -n 10 --dist loadfile -q -p no:cacheprovider -o addopts="" --timeout=900 -rf`
- At `35893c2` it gives **11194 passed, 5 skipped, 1 xfailed, 4 failed**. The four failures are in folders of stream 3 and
  pass on its branch. A whole run on 2026-12-30, with this note in place, gave the same numbers and the same four:
  - `tests/core/test_units_one_number.py::test_the_369_spellings_of_the_sweep_read_as_before`, two of its cases: the
    densities `0.284 lb/in^3` and `490 lb/ft^3`
  - `tests/interfaces/test_cli_fields.py::test_an_open_argument_is_read_with_the_model_the_command_checks_it_with`
  - `tests/interfaces/test_engine_stop.py::test_the_guide_names_commands_that_exist_and_no_old_place`
- Tests that can fail when the machine is busy, and pass alone. Run them again alone before you judge them:
  - `tests/engine/test_gpus.py::test_compute_gpus_prefers_cards_without_a_display` (repaired on the branch of stream 3)
  - `tests/commands/test_mesh_jobs.py` (the process of the second mesher can end under load)
  - `tests/commands/test_pipeline_cases.py::test_every_run_adds_a_result_and_nothing_is_overwritten` (seen once)
- Seen once, and not explained. In the whole run before that one, on the same tree, one of the ten test processes lost
  the graphics card 90 seconds in. Warp reported CUDA error 700 (an illegal memory access) in
  `tests/fem_matfree/test_matfree_stiffness.py::test_fixed_dofs_act_as_constrained_matrix`, and every later test on the
  card in that process failed with it: 94 failed and 8 errors in place of 4 failed. The Windows system log has an error
  of the graphics driver at that second (`nvlddmkm`, event 153). The ten files that had failed passed in one process
  straight after (285 passed), and the next whole run was the clean one above. The matrix-free code is not changed on
  this branch, and the fault may come from a test that process ran earlier. If it comes back, run the suite with `-v`:
  the output then names the process that ran each test.
- Warp writes its kernel cache to `.cache/` in the root. It is not in `.gitignore` on this branch (it is on the branch of
  stream 3): do not add it to a commit.

## How the work was done

The work went in batches, one commit each. An item of the plan took one to three of them: the ties three, contact two.
The first batch (`08ebd0c`) had no design note: it was built in several parts, each reviewed by a reader who could not
edit, and repaired. From the second batch on, the steps were:

1. A design note with measurements from prototypes, written before any product code, and read by a critic. One note
   serves all the batches of its plan item.
2. Builders, each with a list of files of its own, so that two never edit the same file.
3. A review by a reader who cannot edit, working on an export of the tree with checks of its own.
4. A repair of every finding, with a test that fails without the fix.
5. In the next batch, a second look at that repair by a reader who did not write it.
6. The whole suite, then one commit and a push to this branch. Never to `main`.

Step 5 matters. Every second look so far found real faults that the author of the repair had not seen: 5 after the
frictionless contact, 8 after friction (one contact hid the sliding share; the balance check could not fail for small
loads), 24 after the solver batch (a solver setting that ended the process; a wall behind the push that hid sliding; in
318 of 378 event runs a missing, halved or doubled reaction got a plain pass).

Rules of the house that the reviews hold the work to: a feature that is not built is refused by name (a stable code and a
hint); a test limit is never loosened and no assertion removed to make a test pass; every numerical claim is tested
against a closed form, a hand value, an independent library or CalculiX; ASCII only in source and tests; no markers for
later work in the code; no path of a machine and no name of a person in a tracked file.

## What is checked and what is not

Checked: every batch up to `4b8a5fe` had a review by a reader who could not edit, and a repair. From the tie builder on,
each repair also had a second look in the batch after it. The repair of the first batch (`08ebd0c`) had none on record.

Not checked:

- The repair `35893c2` was checked by its author only. Start with a second look at it. What it changed is listed in its
  commit message; the parts most worth a look:
  - `ContactSet.share_beside_open` in `src/fea/nonlinear/contact.py`: a pressing point now holds one way only. The share is
    found by a search over faces (at most 32 choices), not over single points. It agreed with a linear programme in the
    three cases tried and is not proven for every shape of contact.
  - `share_bounds` in the same file: for contact forces that differ by more than a factor of 1e6 inside one problem the
    share can read low (1.6 percent in one case).
  - `_equilibrium_check` in `src/fea/nonlinear/study.py`: an event is now measured by the loads of its own step.
  - `src/fea/solvers/gpu/two_level.py`: the memory it asks for (the coarse matrix and 22 work vectors are counted now).
- The route to the low-memory solvers was never run on a model that really does not fit in memory. Memory limits and
  stand-in solvers were used, and nothing above 157,000 unknowns was run with the finished code.
- Nothing was run with this branch and the branch of stream 3 merged. They merge without conflict, but see the next part.

## What no study can reach yet

This branch changes nothing in `src/fea/studies`, `core`, `commands`, `verify`, `engine` or `docs`: those folders belong to
other streams. Much of what is built is therefore a library, or is reached only through an option in `solver.extra`
(`nl_tie_method`, `nl_contact_method`). The wiring is written as text, ready to apply, in the design notes. The notes name
line numbers of 24 to 26 December; find the places by the name of the function.

| Feature | Where the exact change is written |
|---|---|
| Ties in the linear studies (static, modal, buckling, thermal stress). Nonlinear studies reach ties with `nl_tie_method` | `stream-1-tie-design.md`, package 8 and "Patch in folders of another stream" |
| Load histories and the implicit quasi-static study: `run.py` still sends `quasi_static` to CalculiX | `stream-1-load-history-design.md`, "8. Patch for the owners of other folders" and "Left open" |
| Contact in the in-house nonlinear solver as more than an option; an in-house variant of the Hertz case | `stream-1-contact-design.md`, "Patch for the owners of other folders, as it stands now" |
| The low-memory route and the solver options | `stream-1-solver-fallback-design.md`, "Patch for the owners of other folders": `src/fea/studies/extras.py`, `inhouse.py`, `inhouse_structural.py`, `inhouse_thermal.py`, `preflight.py`, `assumptions.py`, `run.py`, and one line in `src/fea/core/study.py` |
| Modal with pre-stress | the same section: a field `prestress` in `ModalOptions` (`src/fea/core/study.py`), a branch in `run_modal` (`src/fea/studies/inhouse_structural.py`), `run.py`, `assumptions.py` |
| Friction and contact checks | `stream-1-friction-design.md`, "Patch for the owners of other folders" (six items), and at its end the patch for `src/fea/studies/run.py` that lets an implicit event reach the in-house contact |

When the first patch lands: set `OPTIONS = 'solver.extra'` in `src/fea/solvers/options.py`, and bring in line the two tests
that pin the word (`tests/solvers/test_low_memory_route.py`, `tests/solvers_gpu/test_cudss_options.py`). Until then
`fea.studies.preflight` accepts the solver name `pcg_two_level` and the run refuses it.

Asked of this stream by stream 3 (commit `7c24a43` there):

- `src/fea/ccx/assumptions.py` says of a tie that the nodes "follow the other side exactly", also when CalculiX tied none.
- The number of nodes that each tie left untied is wanted in `contact_methods`. This branch counts them already:
  `_tied_nodes_check` in `src/fea/ccx/solve.py` reads the warnings of CalculiX and writes `left_out` for each tie into
  the details of the check `tied_nodes` (since `8d10d97`). Still missing: the count in `contact_methods`, and a check
  that is also written when every node was tied (today it is written only when something is wrong).

After both branches are in `main`, run `tests/studies` and try bonded parts on the CalculiX path once more. The proof on
the branch of stream 3 that a bonded part is free of stress (`src/fea/studies/bonds.py`, `stress_error.py`) reads
`provenance.contact_methods`, `fea.ccx.contact.plan_contacts`, `supported_nodes`, and `COORD_RTOL`, `COORD_ATOL_REL` of
`fea.ccx.frd`. All of these exist here under the same names, but this branch writes bonds in another way than `main` does.

## What comes next

In the order of `takeover-plan.md`, as the reader who checked the work list found each item ("I" in these lines, and in
the work list at the end, is that reader):

- 1. Constraints that couple several nodes, then bonded contact between separate meshes for the linear and nonlinear
  solvers: PARTLY. Built and tested in src/fea/fem/mpc.py, src/fea/fem/ties.py and src/fea/nonlinear/reduction.py; nonlinear
  studies reach it with nl_tie_method. Linear studies do not. Start at package 8 and 'Patch in folders of another stream' in
  research/synthesis/stream-1-tie-design.md (src/fea/studies/run.py, inhouse_structural.py, preflight.py,
  src/fea/fem/thermoelastic.py). Waits on the owner: the lap-joint repair and whether ties are on by default. For heat
  across a joint, Stream 2 can use ScalarReduction and joint_conductance.
- 2. Load histories, an in-house implicit quasi-static study and a benchmark: PARTLY. Solver and benchmark are built
  (src/fea/nonlinear/history.py, timeline.py, tests/nonlinear/test_autofrettage.py). The product does not route to them and
  the pre-run check fails an amplitude in nonlinear_static. Start at '8. Patch for the owners of other folders' and 'Left
  open' in stream-1-load-history-design.md: that patch routes load histories and the quasi-static study. (The run.py patch
  at the end of stream-1-friction-design.md is narrower: it only lets an implicit event that asks for nl_contact_method
  reach the in-house contact.) The owner decides what 'auto' does for quasi_static. A harness case is on
  origin/stream-2/quasi-static-case, not on this branch.
- 3. Static contact in the in-house nonlinear solver, frictionless then friction, judged on Hertz: PARTLY. The solver part
  is built and tested (src/fea/nonlinear/contact.py) and is reached with nl_contact_method='stiffness'. Left: an in-house
  variant of src/fea/verify/cases/hertz_sphere_flat.py, the fine Hertz mesh, and the run.py patch that stops 'auto' from
  quietly using CalculiX after a set-up error. Start at 'Patch for the owners of other folders, as it stands now' in
  stream-1-contact-design.md and stream-1-friction-design.md.
- 4. Solver fall-backs, cuDSS options from a study, modal with pre-stress: PARTLY. Library code is built and tested
  (src/fea/solvers/low_memory.py, options.py, prestress.py, gpu/two_level.py, src/fea/fem/coarse.py, prestress.py). No study
  reaches any of it, and the matrix-free operators are still unused. Start at 'Patch for the owners of other folders' in
  stream-1-solver-fallback-design.md. The owner decides whether pcg_two_level may run before the host direct solvers and
  whether pressure follows in buckling.
- 5a. Later, a GPU eigensolver: OPEN. Start at src/fea/solvers/eigen.py (SciPy eigsh on a factorisation).
- 5b. Later, CalculiX's own test decks through the pinned build (plan step 22): OPEN. No commit message or design note I
  read reports a run. Start at research/synthesis/build-plan.md step 22; the archive has to be downloaded first.

Waiting on the owner. These are choices of scope. They are not parameters: `owner-decisions.md` rules that no parameter
waits for a decision. For a parameter take a working value, write it down (in your design note; the values of the study
layer are in `working-assumptions.md`, a file of stream 3) and go on.

- material laws beyond isotropic hardening; iterative solvers in nonlinear runs
- may `pcg_two_level` run before the direct solvers on the host? It was about 9 times faster than CHOLMOD on a block, but
  the last digits of today's studies would change
- should the buckling study let a pressure follow the surface, as modal with pre-stress does?
- real CAD files for the benchmarks

## How this reaches `main`

- `takeover-plan.md` (section 6) asks for one branch for each piece of work, merged into `main` by a pull request that
  states the numbers of the whole suite before and after. This stream was not run that way: every batch is one commit on
  this one branch, with its numbers in the commit message, and nothing was merged.
- The builder pushes to this branch only, never to `main`, and merges nothing. So far one pull request is in `main`: the
  plan and the three work lists.
- The whole branch can go in as one pull request: it merges without conflict. The numbers of the whole suite are in each
  commit message, so the branch can also be cut after a commit. One caution: for `fbb0d89` the whole run was made before
  a last fix (one failure of that batch), and after the fix only the files of that failure were run again.
- The plan gives the study contract (`src/fea/core/study.py`), the pre-run check (`src/fea/studies/preflight.py`) and the
  dispatcher (`src/fea/studies/run.py`) to stream 3: a change there is a small pull request that stream 3 reviews. This
  is why the changes of "What no study can reach yet" are written as text and not made.

## If you take both streams

A suggested order. Nothing in it was decided by the owner.

1. The two second looks: `35893c2` here and `7c24a43` on the branch of stream 3. They do not depend on each other.
2. This branch into `main` first. It conflicts with nothing.
3. Then stream 3 and stream 2. They changed the same files, so whichever goes second has conflicts to settle by hand; the
   note of stream 3 lists the files and the branches.
4. The whole suite on the merged tree. The four failures of this branch are repaired on the branch of stream 3, and the
   failure of `tests/ccx/test_review_model.py` there is repaired here, so these five should be gone. This was not run. The
   test of the second mesher that failed once on the branch of stream 3 has no repair: it can fail on any tree.
5. Only then the changes of "What no study can reach yet". They touch `run.py`, `preflight.py`, `extras.py` and
   `inhouse.py`, which streams 2 and 3 both changed; made earlier, they add to the conflicts.

## The work list today

`takeover-stream-1.md` was written on 2026-12-24 and was not edited on this branch. Its entries of size XL and L and those
found by the checkers, as they stand on this branch (checked against the code on 2026-12-30 by a reader who did not build
it). The line numbers are those of the file; the branch of stream 3 reworded a few of its lines and moved none. An entry
that lies in a folder of stream 3 may be done on that branch already: two such cases are marked, the others were not
compared.

### Done (6)

- **In-house nonlinear solver has no contact** (line 12, XL). fbb0d89/20fa059 (ties), 8d10d97 (frictionless), e9066e7
  (friction): src/fea/nonlinear/contact.py, src/fea/fem/ties.py, src/fea/nonlinear/study.py. Tests include
  tests/nonlinear/test_contact_patch.py, test_contact_hertz.py, test_friction_*.py, test_tie_study.py. It is opt-in: without
  solver.extra nl_contact_method='stiffness' (or nl_tie_method) study.py still answers 'the in-house nonlinear solver has no
  contact'. Left: Contact that slides far, self contact, general contact, rigid walls and contact with arc length are
  refused by name (contact_slid_too_far, contact_self, contact_general, contact_rigid_wall, contact_arc_length). Whether it
  becomes the default is an open choice.
- **Bonded contact between separate meshes (tie) refused** (line 74, L). 20fa059: solver.extra nl_tie_method = 'mortar' or
  'collocation' in src/fea/nonlinear/extras.py and study.py; tests/nonlinear/test_tie_study.py runs it end to end, and
  test_the_study_runner_sends_the_study_to_this_solver_only_with_the_key covers the routing. Parity in
  tests/ccx/test_tie_parity_ccx.py (468798f). Without the key it is still refused. Left: Curved joints
  (tie_curved_interface) and partly overlapping joints (tie_partial_overlap) are refused; which lap-joint repair to build,
  and whether ties are on by default, wait on the owner.
- **The answer before a run and the refusal in the run can disagree** (line 347, found by the checkers). 08ebd0c:
  src/fea/ccx/refusal.py; the writers and solve.refusals share one list; ccx_direct now counts for quasi_static in
  extras.py. tests/ccx/test_refusals_agree.py checks that every writer refusal has a case and that the support table says
  no. Left: A displacement across an oblique frictionless face (ccx_oblique_displacement) is found only in the run. run.py
  calls refusals() without the mesh, so refusals of bonded contacts are left out, and it replaces each code by
  ccx_input_not_supported.
- **A refusal hint points to a route the same backend refuses** (line 350, found by the checkers). 08ebd0c:
  _stress_free_refusals in src/fea/ccx/steps_linear.py now names a static study with a temperature_result load;
  tests/ccx/test_refusals_agree.py test_the_stress_free_hint_names_only_routes_that_run.
- **CalculiX's own stress error estimate is written to every result file and dropped** (line 356, found by the checkers).
  08ebd0c: 'ERROR' maps to ccx_stress_error_percent in src/fea/ccx/frd.py; tests/ccx/test_ccx_only_results.py
  test_calculix_stress_error_is_a_field_and_stays_out_of_the_checks. Left: It is not used as a fallback for the error band
  of large runs, and its unit is not in the field tables of core and results (Stream 3).
- **AutoSolve, the older default linear solve, is left in with no caller in src** (line 383, found by the checkers).
  08ebd0c: a search of src/fea for AutoSolve finds nothing; the driver uses SessionSolve.

### Partly done (15)

- **In-house linear solver: inputs refused by name** (line 18, XL). The tie builder for static, modal, buckling and thermal
  stress with given temperatures exists and is tested at library level (fbb0d89, 20fa059: src/fea/fem/ties.py
  build_tied_constraints; tests/fem/test_ties_static.py, test_ties_eigen.py, test_ties_thermal_stress.py). No file in
  src/fea/studies calls it, so src/fea/studies/run.py _contact_problem still refuses separate meshes
  (contact_not_supported). Transient thermal stress is still refused in-house (transient_thermal_stress). Left: Apply the
  patch 'Patch in folders of another stream' in stream-1-tie-design.md (package 8). Sliding contact in linear types stays
  refused everywhere; transient thermal stress is Stream 2's work.
- **No static contact (frictionless or frictional) in the in-house nonlinear solver** (line 26, XL). Built under load
  control: 8d10d97 and e9066e7, src/fea/nonlinear/contact.py, driver.py; Hertz medium mesh in
  tests/nonlinear/test_contact_hertz.py, partial slip in test_friction_partial_slip.py. Called partly only because the entry
  also asks for contact in the arc-length loop, which is refused (contact_arc_length, test_contact_refusals.py). Left:
  Contact with arc length; Hertz on the fine mesh was not run with the finished code.
- **No in-house implicit dynamic or quasi-static solver** (line 33, XL). Implicit quasi_static is built: ebd22b1,
  src/fea/nonlinear/timeline.py and history.py, STUDY_TYPES in nonlinear/study.py; tests/nonlinear/test_autofrettage.py and
  test_history_study.py. src/fea/studies/run.py is unchanged: AUTO_BACKEND sends quasi_static to ('ccx',) and backend
  'inhouse' answers implicit_scheme_not_supported. Nothing exists for implicit dynamics. Left: Route quasi_static in run.py
  (patches in the load-history and friction notes). An implicit dynamic solver with inertia is not started and is an owner
  choice.
- **No contact in the in-house solvers; sliding contact in linear studies runs nowhere** (line 37, XL). The nonlinear solver
  has contact and ties, by option (8d10d97, e9066e7, 20fa059). In linear types run.py still refuses sliding contact ('the
  in-house path has no contact', 'no engine takes a sliding contact') and ties between separate meshes; CalculiX refuses
  with ccx_contact_in_linear_study. Left: Connect ties to the linear runners (tie note, package 8). Sliding contact in
  linear types stays a scope choice; the way out is a nonlinear_static study.
- **hertz_sphere_flat: not run in-house, and CalculiX timed out on the fine mesh** (line 41, XL). The solver runs the medium
  Hertz mesh in tests/nonlinear/test_contact_hertz.py (8d10d97). The case src/fea/verify/cases/hertz_sphere_flat.py is
  unchanged and does not set nl_contact_method, so by reading the harness still refuses it in-house. CalculiX no longer
  starts from a false first increment (e9066e7, src/fea/ccx/contact_start.py). Left: Add an in-house variant with the option
  to the case (items 3 and 4 of the patch list in stream-1-contact-design.md). The fine mesh was not run in-house with the
  code as built (a prototype solved it) and was not solved through CalculiX.
- **No verification case of type quasi_static** (line 51, L). ebd22b1: a thick-sphere autofrettage benchmark against the
  closed form in tests/nonlinear/test_autofrettage.py and against CalculiX in tests/ccx/test_history_parity_ccx.py.
  src/fea/verify is not changed on this branch and has no quasi_static case. The remote branch
  origin/stream-2/quasi-static-case (a2be409) adds src/fea/verify/cases/autofrettage_ring.py; only its file list was looked
  at. Left: A case with targets in the verification harness and a comparison with the explicit engine. Look at Stream 2's
  case first, so that it is not written twice.
- **Load history (amplitudes) refused: one proportional ramp from 0 to 1 only** (line 67, L). The solver follows histories:
  ebd22b1, src/fea/nonlinear/history.py, timeline.py, driver.py; tests/nonlinear/test_load_history.py, test_history_study.py
  (test_b15 goes through fea.studies.run.run_study). The pre-run check still fails such a study:
  src/fea/studies/preflight.py, nonlinear_static with an amplitude, 'every solver refuses it'. quasi_static still goes to
  CalculiX. Left: The preflight, routing and wording changes listed in stream-1-load-history-design.md, 'Left open'. Arc
  length with a history stays refused.
- **Constraints that couple several nodes are refused (no rigid coupling, no cyclic symmetry)** (line 70, L). fbb0d89 and
  20fa059: src/fea/fem/mpc.py (NodeRelation, DofRelation, compose, TiedConstraints) and src/fea/nonlinear/reduction.py;
  tests/fem/test_mpc.py, tests/nonlinear/test_tie_reduction.py. frame.py still refuses any other coupling map
  (multi_point_constraints), and relations with added unknowns are refused. Left: Rigid coupling for remote loads and cyclic
  symmetry are not built; both need fields in the study contract and an owner choice.
- **Verification harness covers three nonlinear cases; plan benchmarks for steps 4a to 5 are missing** (line 77, L). The
  harness is unchanged (no diff under src/fea/verify or verify/). A contact patch test and autofrettage exist as unit tests
  only: tests/nonlinear/test_contact_patch.py (8d10d97), test_autofrettage.py (ebd22b1). Left: Harness cases with cited
  targets for contact patch, NL1-type plasticity and Sandia finite strain; for autofrettage see Stream 2's branch
  origin/stream-2/quasi-static-case.
- **Static contact did not finish on the finest mesh** (line 86, L). Static contact exists in-house now (8d10d97,
  contact.py; medium mesh in 52 to 63 s on the card by the commit message). The CalculiX start is repaired (e9066e7,
  contact_start.py; tests/ccx/test_contact_start_ccx.py). The design notes say the fine Hertz mesh (356,475 unknowns) was
  solved by an in-house prototype in 72 s, but not with the code as built, and not through CalculiX. Left: Run the fine
  Hertz mesh in-house and, with a time limit, on CalculiX.
- **No in-house implicit quasi-static or dynamic solver; default path needs CalculiX** (line 89, L). Same state as line 33:
  the solver takes implicit quasi_static (ebd22b1, nonlinear/timeline.py), but src/fea/studies/run.py still has
  QUASI_STATIC: ('ccx',) and implicit_scheme_not_supported. Left: Apply the routing patch and get the owner's answer on what
  'auto' does for quasi_static. Implicit dynamics is not started.
- **In-house nonlinear solver: inputs refused by name** (line 93, L). No longer refused: contact and ties by option, named
  amplitudes, quasi_static (nonlinear/study.py STUDY_TYPES, extras.py). Still refused in nonlinear/study.py _problems:
  everything outside HANDLED (view factor, initial velocity, rigid walls, general contact, critical Reynolds), study.thermal
  and temperature_from. Left: The remaining refusals look deliberate; the owner says whether any is wanted.
- **Quasi-static event type is not served by the implicit in-house solver** (line 103, L). ebd22b1: run_nonlinear_study
  takes quasi_static with a time axis and time steps in the result (nonlinear/timeline.py,
  tests/nonlinear/test_history_study.py). src/fea/studies/run.py does not send it there. Left: Routing in run.py and
  preflight.py; the patch text is in the load-history and friction notes.
- **Three more refusals by name that the list does not have** (line 353, found by the checkers). Two are now in the shared
  list with codes (08ebd0c): ccx_direct_in_quasi_static in steps_nonlinear.py and explicit_thermal in steps_linear.py.
  amplitude_in_static stays outside it as an input error of the writer; preflight.py fails such a study before a run. The
  limits themselves remain. Left: Whether nonlinear_static with amplitudes should run on CalculiX is one of the owner
  decisions in the load-history note.
- **Out-of-memory hints name hybrid_memory=True, which no study can set** (line 362, found by the checkers). 4b8a5fe: the
  hint text is gone; src/fea/solvers/gpu/_cudss.py now names solver_options cudss_hybrid_memory with cudss_memory_limit_gib,
  and src/fea/solvers/options.py checks the key. No file in src/fea/studies passes solver_options, so a study still cannot
  set it. Left: The studies patch in stream-1-solver-fallback-design.md, 'Patch for the owners of other folders'.

### Open (14)

- **Moment load refused with large deformation** (line 47, L). src/fea/ccx/steps_nonlinear.py refused_inputs: 'the nodal
  forces of a moment load would not turn with the face' (ccx_input_not_supported). Left: Accept the gap or find a CalculiX
  deck that converges; the rigid-body route was tried before this branch and stalled. The in-house solver takes the moment.
- **CalculiX path: inputs refused by name** (line 54, L). The same inputs are still refused: HANDLED_INPUTS in
  src/fea/ccx/solve.py, refused_inputs in steps_nonlinear.py, ccx_thermal_load_in_buckling in steps_linear.py. What changed
  is that the answer before a run now lists the refusals (08ebd0c, refusal.py). Left: Each refusal is its own piece of work;
  several are limits of CalculiX and final.
- **Matrix-free GPU operators are built and tested but no study uses them** (line 57, L). A search of src/fea/fem, solvers,
  nonlinear, studies and cooling finds StiffnessOperator and ConductivityOperator only in fem/matfree.py and the export in
  fem/__init__.py. The new low-memory solver (4b8a5fe, src/fea/solvers/gpu/two_level.py) does not use them. Left: Decide
  whether the matrix-free operators should feed the two-level solver, or stay as tested parts.
- **No GPU eigensolver; the eigen module's own default solvers are CPU only** (line 61, L). src/fea/solvers/eigen.py:
  DEFAULT_SOLVERS = ('mumps', 'superlu'), SciPy eigsh; no LOBPCG in src/fea/solvers. Left: All of it; it is item 5 of the
  main order.
- **32-bit index ceilings on GPU and worker solver paths** (line 64, L). Limits remain in fem/gpu/pattern.py (MAX_NNZ),
  fem/matfree.py, solvers/gpu/factorization.py and solvers/oracle_worker.py (MAX_NATIVE_INT); the new two_level.py has the
  same limit. Left: 64-bit index builds throughout, if ever needed; memory probably binds first.
- **The conda CalculiX build is reachable only through an untracked machine.toml line** (line 344, found by the checkers).
  machine.toml still carries oracle_env and is git-ignored. docs, scripts, oracle and src/fea/core/config.py are unchanged
  on this branch. Left: Document the setting, or have a setup script write the line (Stream 3's folders). Note of
  the builder: done in part on the branch of stream 3, where docs/settings.md describes oracle_env.
- **quasi_static cards require two Newton gates that no quasi_static runner produces** (line 359, found by the checkers).
  src/fea/studies/gates.py still lists NL_CONVERGED and NL_ITERATION_LIMIT for quasi_static, and src/fea/studies is
  unchanged. The in-house nonlinear solver runs quasi_static now, but run.py does not route to it, so by reading, cards from
  CalculiX and the explicit engine still miss both. Not run. Left: Alias the runners' completion checks to these names, or
  make the list depend on the engine (Stream 3's file).
- **Optional 'compare' dependency group for MKL PARDISO is declared but nothing uses it** (line 365, found by the checkers).
  pyproject.toml is unchanged on this branch and src/fea has no pydiso or pardiso. Left: Write the lane or delete the group;
  tied to owner decision D2.
- **Owner-facing assumptions doc says j2_small gives no large-strain warning, but the code now warns** (line 368, found by
  the checkers). research/synthesis/working-assumptions.md line 628 still says 'j2_small at 47 % plastic strain gives no
  warning'; nonlinear/study.py calls small_strain_check. Left: Correct the row. Note of the builder: the branch of
  stream 3 has corrected its copy of this file (it no longer has that sentence), so do not edit it here.
- **Nonlinear GPU crossover sizes are code-only constants timed on machine A** (line 371, found by the checkers).
  GPU_MIN_DOF = 4_000 in linsolve.py and GPU_MIN_ELEMENTS = 1_000 in gpu_element.py; nonlinear/extras.py has no key for
  them. Left: Time them on this machine and add options.
- **Nothing in the nonlinear GPU path takes account of a display card (TDR)** (line 374, found by the checkers). A search of
  src/fea/nonlinear, fem and solvers for 'tdr' or 'display' finds nothing. Left: Measure kernel and factorisation times on
  the display card, then bound or reroute them. Goes with Stream 3's main item 3.
- **A run that stops before the full load is raised as an error; the owner decision is open and there is no switch** (line
  377, found by the checkers). run_nonlinear_study in src/fea/nonlinear/study.py still re-raises ConvergenceError with the
  partial result, and src/fea/studies/run.py is unchanged. New since then: a stopped run can be continued with
  nl_restart_from. Left: The owner's decision, then a small change.
- **Code comments point at measurement reports that are not in the clone** (line 380, found by the checkers). gpu_element.py
  line 40 still cites scratch/nonlinear_study (REPORT.md), which does not exist here; linsolve.py still says 'the numbers
  are in the study's report'. Left: Re-measure or remove the references.
- **The contract's default solver.precision ('mixed') and solver.tolerance do not act on nonlinear runs** (line 386, found
  by the checkers). src/fea/nonlinear/study.py still writes the note 'the study's precision 'mixed' applies to the linear
  engines and was not used'. Left: By design and said on the result; low priority.

### Waits on the owner (12)

- **Arc length, load stiffness and pressure mode refused (CalculiX limits)** (line 15, XL). src/fea/ccx/steps_nonlinear.py
  refused_inputs still lists all of them (code ccx_input_not_supported). Left: Another reference solver, or an accepted gap.
- **Only TET10 solids with isotropic linear elasticity** (line 22, XL). The branch adds no element type or orthotropic law:
  the new modules in src/fea/fem are mpc.py, ties.py, coarse.py and prestress.py. The nonlinear package docstring still
  lists 'elements other than TET10' as not possible. Left: A scope choice; the checker notes that it is the plan's chosen
  scope and not unfinished work.
- **Material laws: isotropic hardening only; no kinematic hardening, creep or temperature dependence** (line 29, XL).
  src/fea/nonlinear/__init__.py 'Cannot do' still lists kinematic hardening and creep; src/fea/core is not changed on this
  branch, so the material contract has no fields for them. Left: The owner picks the laws. It matters more now, because load
  histories can unload and reverse while the hardening is isotropic.
- **Rigid walls and general contact refused** (line 80, L). HANDLED_INPUTS in src/fea/ccx/solve.py lists neither, so
  run_refusals answers input_not_supported. Left: The owner says whether a CalculiX second opinion for these events is worth
  building.
- **Explicit dynamics on CalculiX is limited and slow** (line 83, L). src/fea/ccx/steps_nonlinear.py still refuses stiffness
  damping (explicit_beta_damping) and the explicit quasi-static scheme (ccx_scheme_not_supported). The known caveats now
  reach the result notes (08ebd0c, assumptions.py calls explicit_notes). Left: No code fix; accept the limit.
- **Planned STRUMPACK spike and MKL PARDISO comparison lane have no code** (line 96, L). A case-insensitive search of
  src/fea for strumpack, pardiso and pydiso finds nothing. Left: The owner says whether the lanes are still wanted.
- **Complex matrices and right-hand sides refused by MUMPS and CHOLMOD path** (line 99, L). src/fea/solvers/oracle.py still
  raises NotSupportedError for complex matrices and right-hand sides. Left: Only needed if harmonic or damped studies come
  into scope.
- **No moment or force that turns with the part** (line 107, L). src/fea/nonlinear/__init__.py: a moment 'keeps its size and
  direction in space while its faces turn'. src/fea/core, where a contract flag would go, is unchanged. Left: A contract
  flag, a follower moment or traction with its stiffness, and tests.
- **Four plasticity formulations are named only to be refused** (line 110, L). src/fea/nonlinear/models.py: the _UNSUPPORTED
  table and its 'is not implemented' refusal are still there. Left: Build one of them or remove the table.
- **Only direct linear solvers; iterative ones refused by name** (line 113, L). src/fea/nonlinear/linsolve.py refuses
  pcg_amg, and since 4b8a5fe also pcg_two_level: 'the Newton tangent can be indefinite'. LAST_RESORT_MAX_DOF is 100,000.
  Left: A design choice on an iterative method that is safe for indefinite matrices.
- **D1: open GPU solver, STRUMPACK spike never run** (line 116, L). No STRUMPACK code in src/fea. Left: The spike, after
  approval of the build tools it needs.
- **Thin parts get no one-mesh frequency or buckling band** (line 119, L). src/fea/studies/gates.py
  mode_min_through_thickness = 2.0 and errorband.py are unchanged on this branch (Stream 3's folder). Left: Validate the
  estimator below two elements, or have the mesher guarantee two through the wall.

### The entries of size M and S

The reader settled only what the commits and the code show plainly. Done (11):

- **Contact results are requested from CalculiX but never read into the result** (line 149, M). 08ebd0c: CONTACT_FIELDS in
  src/fea/ccx/frd.py, _pair_forces and contact_history in src/fea/ccx/solve.py; tests/ccx/test_ccx_only_results.py
- **Restart from a stopped run is not wired above the driver** (line 185, M). 08ebd0c: src/fea/nonlinear/restart.py and
  option nl_restart_from in extras.py (a folder path; refused for arc-length runs); tests/nonlinear/test_restart.py
- **Arc-length bifurcation detection goes silent when no pivot count is available** (line 188, M). 08ebd0c:
  src/fea/nonlinear/arclength.py reports bifurcations_not_checked and a note; tests/nonlinear/test_arc_length.py. The
  silence is cured; getting the pivot count another way is not built
- **Modal lower frequency bound only filters the output** (line 240, S). 08ebd0c: src/fea/ccx/solve.py now has a check on
  what modal.min_frequency did to the number of modes; tests/ccx/test_ccx_only_results.py
  test_a_lower_bound_says_how_many_modes_it_cost_and_the_advice_works. CalculiX still does not shift to the bound
- **Mortar contact is offered although it is known to crash** (line 244, S). 08ebd0c: refusal ccx_mortar_contact in
  src/fea/ccx/contact.py unless ccx_contact_allow_mortar is set
- **describe() and explicit_notes() are never called** (line 247, S). 08ebd0c: called in src/fea/ccx/solve.py and
  src/fea/ccx/assumptions.py; tests/ccx/test_ccx_assumptions.py
- **Linear solve names the configured card explicitly; default is card 1** (line 284, S). 08ebd0c:
  src/fea/nonlinear/linsolve.py goes through fea.core.gpu.resolve_device; tests/nonlinear/test_session_solve.py
- **GPU tests assume the configured card is the resolved card** (line 288, S). 08ebd0c: linsolve.py resolves the card the
  same way as tests/nonlinear/test_gpu_element.py does; the commit reports a check with FEA_GPU_DEVICE=1
- **Package docstring disagrees with the code on temperature fields and omits newer inputs** (line 292, S). 08ebd0c and
  later commits: src/fea/nonlinear/__init__.py rewritten
- **No time limit on a CalculiX run started through run_study** (line 305, S). 08ebd0c: solver.extra ccx_time_limit in
  src/fea/ccx/extras.py and solve.py; tests/ccx/test_time_limit.py. The default is still no limit
- **Perturbed GPU pivots are counted but never shown** (line 327, S). 08ebd0c: _perturbed_pivots note in
  src/fea/nonlinear/study.py; tests/nonlinear/test_restart.py test_perturbed_gpu_pivots_are_shown_as_a_note_and_only_then

The other 54 entries of these two sizes were not settled and count as open.

### Notes of the reader who checked the list

- I ran no tests. The last recorded whole suite is in the message of 35893c2: 11194 passed, 5 skipped, 1 expected failure, 4
  failed.
- The 4 failures by the commit messages: two density spellings in tests/core/test_units_one_number.py, one in
  tests/interfaces/test_cli_fields.py, one in tests/interfaces/test_engine_stop.py. They failed before this stream started,
  belong to Stream 3 and are said to be fixed on its branch; I did not check that branch.
- Two tests failed now and then in earlier batches: tests/engine/test_gpus.py (compares two readings of a busy card) and one
  case of tests/commands/test_mesh_jobs.py (the fTetWild process crashed). The commit messages say they pass alone, the
  mesher case in two of three runs.
- Biggest point for the next person: this branch changes nothing in src/fea/studies, core, commands, verify, engine or docs.
  Much of what is built is therefore library-only or opt-in through solver.extra. The patches for those folders are written
  as text in the five design notes and are not applied.
- The patches name line numbers from 24 to 26 December. The target files belong to Stream 3 and, for a few, to Stream 2
  (src/fea/fem/thermoelastic.py, src/fea/studies/inhouse_thermal.py, src/fea/explicit). Stream 2 branches also
  change src/fea/studies/run.py and preflight.py (seen for origin/stream-2/quasi-static-case), so find places by function
  name and expect conflicts.
- The repair in the last commit, 35893c2, was checked by its author only. Earlier repairs were looked at again in the
  following batch.
- Said to be unmeasured: a real shortage of memory, anything above 157,000 unknowns with the finished two-level solver, the
  fine Hertz mesh, plasticity at large strain on unloading, and steady heat with radiation through the low-memory route.
- Known limits of friction: near the sliding limit the answer depends on the number of increments (3.3 % at 0.95 of the
  limit with 5 increments), and loads applied together can fail where pressing first works. The sliding share beside
  pressing points is found by a search over faces and is not proven for every shape.
- Known limits of ties: parity with CalculiX within 1e-6 does not hold on every mesh from the real mesher, because CalculiX
  moves tied nodes near a facet edge onto the edge. The reported hand-over error is an estimate, not an upper limit.
- Until the studies patch lands, the pre-run check accepts the solver name pcg_two_level and the run then refuses it
  (4b8a5fe).
- Results of existing studies can change on this branch: bonded joints on the CalculiX path now carry ADJUST=NO and a
  position tolerance, joints wider than 2.5 % of an element edge are refused, and contact_near_sliding and the equilibrium
  check can warn or fail where they passed. Commits 8d10d97 and 35893c2 list the changes.
- Out of date: research/synthesis/build-status.md (still says static contact is not in our nonlinear solver),
  working-assumptions.md (line 628 and the option lists), takeover-plan.md and takeover-stream-1.md. None was changed on
  this branch; only the five stream-1 design notes were added.
- Wrong texts outside this stream's folders, listed in 08ebd0c and not fixed here: src/fea/engine/gpus.py lines 4-5,
  oracle/pixi.toml line 3, build-plan.md lines 17, 103 and 227, the solver.threads default text in src/fea/core/study.py,
  and the CalculiX option list in working-assumptions.md.
- Partly done M entries that are counted as open: line 176 (AMG in a fall-back route), line 198 (modal with pre-stress) and
  line 215 (cuDSS options) are built but no study reaches them. For line 191 the kernel's thread count now comes from the
  lane or machine setting, still at most 8, and no compiled CPU kernel exists.
- New checks have no titles in CHECK_TITLES of src/fea/studies/gates.py (for example tied_nodes, tie_reactions,
  bonded_gap_closed, contact_tension, contact_near_sliding), and new contact fields have no units in the core and results
  tables.
- The branch matches origin/stream-1-solvers-contact at 35893c2. origin/main has one commit that is not here, the merge
  commit 70ca661 of pull request 1.
- The working folder has an untracked .cache folder (13 MB, holds a 'warp' folder) that .gitignore does not cover; do not
  commit it. machine.toml, tools/ccx-2.24-ms0.2 and scratch/ are git-ignored, so a fresh clone lacks them.
