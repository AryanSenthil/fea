# Stream 2 (J: events, heat, cooling): handover, 30 December 2026

This is the state of the Stream 2 work at the moment it was handed over. Work was stopped in the middle of a round of corrections, and everything was pushed as it stood. Read section 3 before trusting any branch that has no pull request.

Nothing here is merged. `main` is still 70ca661 (the takeover plan, #1).

## 1. In one page

- **22 pull requests are open and waiting for a merge: #2 to #23.** Each was reviewed, has a whole-suite run with the numbers in its text, and says what it did not do.
- **7 more branches are pushed without a pull request.** Two of them are clean and tested and have only text and test gaps open. Five end in commits marked `UNFINISHED, NOT VERIFIED`: edits of an agent that was stopped mid-work, committed so that nothing is lost. Those commits were not run, not tested and not reviewed.
- **Two items of the plan's Stream 2 list are not started:** cooling of closed cavities, and edge-against-edge contact.
- **One defect was found on `main` and not fixed:** the heat-sink estimate lies below its own lower bound at low air flow (section 5).
- The files beside this note hold the review findings and the pull request drafts (section 7).

## 2. Pull requests that are ready (open, none merged)

| # | Branch (`stream-2/...`) | Base | What |
| --- | --- | --- | --- |
| 2 | `remove-staged-build-leftovers` | `main` | Staged-build contact leftovers removed |
| 3 | `transient-heat-case` | `main` | Benchmark case, lumped block cooling |
| 4 | `cooling-first-week` | `main` | Stated accuracy, cooled holes, one heated wall |
| 5 | `cooling-verification-case` | `main` | Two cooling cases, a cooling test on the GPU |
| 6 | `harness-variants-that-apply` | `main` | Harness leaves out a variant that cannot apply (all Stream 3's files) |
| 7 | `transient-thermal-stress` | `main` | Thermal stress in time, in-house |
| 8 | `adaptive-heat-time-step` | `main` | A heat time step that adapts (holds #7) |
| 9 | `contact-points-figures` | `main` | Contact at points: a case and tests for its quoted numbers (holds #5) |
| 10 | `gpu-heat-matrices` | `main` | Heat matrices on the GPU (holds #7, #8) |
| 11 | `event-follower-pressure` | `main` | Pressure follows the surface in an event |
| 12 | `event-turning-moment` | #11 | Moment with large deformation |
| 13 | `event-thermal-strain` | #12 | Thermal strain in events |
| 14 | `event-stored-temperatures` | #13 | Temperatures of a stored result |
| 15 | `event-stiffness-damping` | #14 | Stiffness-proportional damping |
| 16 | `event-frictionless-inclined` | #15 | Frictionless supports on inclined flat faces |
| 17 | `event-start-strained` | #16 | A run that starts strained |
| 18 | `cooling-commands` | #5 | Commands `cooling.heat_sink`, `cooling.fan_point` |
| 19 | `contact-points-friction` | #9 | Why contact at points slid too fast, held by tests |
| 20 | `transient-cooling` | #5 | Cooling studies in time (holds #4, #10) |
| 21 | `cooling-fins-any-direction` | #20 | Gaps between flat faces of any direction |
| 22 | `event-peak-stress` | #17 | Highest stress of every time step |
| 23 | `quasi-static-case` | #17 | Quasi-static benchmark, autofrettage of a ring (holds #5, #9) |

**Merge order.** A stack merges from the bottom up. After merging a pull request, delete its branch on GitHub: the next one in the stack then retargets to `main` by itself.

- Any time: #2, #3, #4, #6, #7.
- Heat: #7, then #8, then #10.
- Events: #11, #12, #13, #14, #15, #16, #17 in that order, then #22 and #23 in either order. From #15 upward the branches already hold #2 (the two clashed over `contact_fake.py`; the fix is in the stack).
- Cooling: #3, then #5, then #18 and #20, then #21. #20 already holds #4 and #10.
- Contact at points: #5, then #9, then #19.

A local merge of `main` with all of #2 to #22 had no conflict and gave 9926 passed with only known failures (section 6). #23 was not in that merge; it shares catalogue files only with #5 and #9, which it holds.

**Reviews asked of other streams.** Stream 3 is asked to review its own files in #6, #7 (25fe6df), #8 (a54d3a1), #10, #11, #13, #14, #15 (47ae439: `preflight.py`, `core/study.py`), #18 (all of it), #20 (9002aec), #22 (db516fe, e1be868), #23 (0eb1486, 0fd279a). Stream 1 is asked to look at 5306e6a in #10 (`fem/gpu/assembly.py`).

**Questions left for the owner in those pull requests.** #19: raise the default penalty of contact at "points"? #23: the bands of the new case are suggestions; the plastic-strain target is a guard, not a check.

## 3. Branches pushed without a pull request

For each: the base its pull request should take, what was verified, what is open, and where the detail is. "Suite" is the whole test suite; the numbers are passed / failed / skipped / expected to fail.

### 3.1 `stream-2/event-contact-contract` (tip 88cdc8a): clean, tested, text and test gaps open

- **Base:** `stream-2/event-peak-stress` (#22). Takeover list line 181.
- **What it is:** the contract between the event solver and a contact object as a module tests can read (`src/fea/explicit/contact_contract.py`), tests that hold the code to it, and tests for the quoted figures of the two contact schemes. One line of behaviour changes: `w_stat` joins `state` in `contact.py`, so a repeated chunk takes it back.
- **Verified:** suite on 88cdc8a 9519 / 5 / 3 / 1 against #22's 9447 / 5 / 3 / 1; 72 tests more, none fewer; the five failures are `main`'s. An independent re-check found the behaviour line sound: with repeated chunks the branch equals a reference run bit for bit where the base differs in 37 to 41 of 73 arrays; 14 runs without repeats are bit-identical to the base.
- **Open:** eight points, none of which changes a result. Three sentences of the contract say more than was measured, and several tests cannot fail when the solver is changed (for example nothing asserts that a repeated chunk halves its steps). The correction round for them had committed nothing when it was stopped.
- **Files:** `open-points/contact-contract.md`, `pr-drafts/contact-contract.md` (placeholders `RECHECK_BEHAVIOUR`, `RECHECK_HERE`, `TIP_HERE`).
- **To finish:** correct the eight points without touching behaviour, suite again, open the pull request. It could also be opened as it is with the eight points listed as known.

### 3.2 `stream-2/heat-sink-bypass-spreading` (tip fbb7892): tested at a3c6dd5, three commits after that unverified

- **Base:** `stream-2/cooling-commands` (#18). Takeover list line 172.
- **What it is:** three terms the plate-fin estimate left out: friction that no longer steps at Reynolds 2300, air that bypasses the fins in a duct, spreading resistance of a heat source smaller than the base; and their inputs in the two cooling commands (Stream 3's file, commits fa03214 and a3c6dd5).
- **Verified at a3c6dd5:** suite 9576 / 6 / 4 / 1 against #18's 9497 / 4 / 4 / 1; 81 more, none fewer. An independent re-check found every answer without the new inputs equal to the base to the last bit outside Reynolds 2300 to 4000, and confirmed the spreading series and the bypass split against its own solutions.
- **Not verified:** `d031196` (tests for a one-sided source), `ed6505c` (a caution when the fan point lies where the pressure drop falls) and `fbb7892` (unfinished tests of that caution through the commands, Stream 3's file).
- **Open:** (a) finish and check the fan caution; (b) the duct input makes the old lower-bound defect of section 5 common. The round was told to add a caution for answers under the bound and change no number; that caution is **not in the code**. (c) Two points for the pull request text only.
- **Files:** `open-points/heat-sink.md`, `pr-drafts/heat-sink.md` (its "after" numbers are a3c6dd5's and must be redone on the final tip).

### 3.3 `stream-2/event-internal-forces-plastic` (tip d8a6132): tested at a2dbb35, the fix after that unverified

- **Base:** `stream-2/event-peak-stress` (#22). Takeover list line 325.
- **What it is:** `internal_forces` takes the plastic model (one step of the law from a given state).
- **Verified at a2dbb35:** suite 9493 / 5 / 3 / 1 against 9447 / 5 / 3 / 1; 47 more, one replaced. Re-check: the time loop of a run is bit for bit the base's (3420 of 3420 arrays, identical compiled kernels), and no slower.
- **Open (P0, a real fault at a2dbb35):** the new check of a plastic state refuses states that `internal_forces` itself hands back after a rigid turn of unstrained material (12 of 180 whole-degree turns in double precision, more in single). `f351ab8` and the unfinished `d8a6132` are the fix as far as it got; neither was run through a suite or checked. Four small points beside it (P1 to P4).
- **Files:** `open-points/internal-forces-plastic.md`, `pr-drafts/internal-forces-plastic.md`.

### 3.4 `stream-2/thermal-contact` (tip 558c2b2): third correction round, cut mid-work

- **Base:** `stream-2/cooling-fins-any-direction` (#21). Plan item "heat across a contact that is not bonded".
- **What it is:** heat across faces that touch without shared nodes, in thermal and cooling studies; a contact may give a conductance; pre-run checks (several commits are Stream 3's files and are split out).
- **History:** first review 35 findings, 34 reported fixed. Suite at 32f5da1: 9709 passed, 9 failed (the known ones plus four "insufficient system resources" failures under load that pass alone), 77 tests more than #21. Re-check at 32f5da1: 23 of 35 cured, 12 partly, 15 new, four of them wrong results in `thermal_contact.py`.
- **State:** ten commits after 32f5da1 (`ca6eda0` to `7b9f2f9`) answer part of those points; they were not checked. The last two commits are unfinished; the agent was in the middle of the pre-run changes in `preflight.py`.
- **Open:** go through `open-points/thermal-contact.md` point by point against the commits; a re-check of what changed; a suite on the final tip. A cavity closed between parts meshed apart is not found (stated, not fixed).
- **For the pull request:** it must ask Stream 3 to review its commits, and tell Stream 1 that perfect thermal contact is a penalty (factor 250) ahead of their coupled constraints and that `find_interface` could be shared with their tie. Owner questions: the gap tolerance that does not shrink with refinement, the gap warning threshold, the factor 250, the standing warning for separately meshed parts, severities.
- **Files:** `open-points/thermal-contact.md`, `pr-drafts/thermal-contact.md` (written before the re-check; its counts and its sentence on convergence must be corrected).

### 3.5 `stream-2/event-general-contact-pairs` (tip 613545e): built, reviewed, corrections cut

- **Base:** `stream-2/event-peak-stress` (#22). Takeover list line 71.
- **What it is:** general contact beside named pairs, and its force between parts.
- **State:** 12 review findings, two of them wrong results (a third part standing on a face of a named pair sinks through it; with contact at nodes the border nodes of a named face get no force from a third part). The last commit holds about 700 lines of unfinished corrections. **No suite was ever run on this branch.**
- **Files:** `first-reviews/general-contact-pairs.md`.

### 3.6 `stream-2/heat-second-order-time` (tip f77ad9b): built, reviewed, corrections partly committed

- **Base:** `stream-2/gpu-heat-matrices` (#10). Takeover list lines 187, 88, 257.
- **What it is:** BDF2 beside backward Euler for heat in time (`solver.extra["heat_time_scheme"]`), also for thermal stress in time.
- **State:** 12 review findings (BDF2 falls to first order at a jump of a power; the step control misjudges the step that ends on a jump; texts). The commits from `b68000d` on are the corrections; the tree was clean when work stopped, but the round had not finished and nothing of it was checked. **No suite was run.**
- **Files:** `first-reviews/heat-second-order-time.md`.

### 3.7 `stream-2/contact-points-two-bodies` (tip 77142f4): built, reviewed, corrections cut

- **Base:** `stream-2/contact-points-friction` (#19). Takeover list line 58.
- **What it is:** two elastic balls against Hertz, with contact at points and at nodes.
- **State:** 7 review findings, all about statements that hold only for the one family of meshes the tests run. The last commit is an unfinished rewrite of the test file; **ruff reports 5 errors in it**. No suite was run.
- **Files:** `first-reviews/contact-points-two-bodies.md`.

## 4. Not started

- **Cooling of closed cavities** (takeover list lines 49 and 310). It uses the face-to-face term of thermal contact, so branch from the final thermal-contact tip.
- **Edge-against-edge contact** (line 12, large). It changes `contact.py`, so branch from the final general-contact tip.
- **Small items that need no owner choice**, by line of `research/synthesis/takeover-stream-2.md`: 153 (faces the flow strikes, or in the wake) and 313, 156, 304 part 1 (all in `src/fea/cooling/model.py`, `correlations.py`, `gaps.py`, off #21); 271 (`tests/verify/test_impact_cases.py`: no target may be anything but pass); 241 and 295 (Stream 3's `studies/assumptions.py`, a small pull request for them). After thermal contact: 55, 307, 147, 143, 237. After general contact: 331, 184, and the status-text corrections 79, 103, 82.
- **Waiting on the owner (skipped on purpose):** shells, erosion, rate-dependent materials, CFD, bonded pairs between separate meshes in events, "emulated" precision (328), curved frictionless supports in events (68), heat flowing during an event (62), which fluids (162).

## 5. Found on the way, not fixed

- **Heat-sink estimate below its own lower bound (on `main`).** `src/fea/cooling/heatsink.py` returns a resistance below `limits["air_capacity"]` = 1/(m c_p) at low air flow: up to 27.5 % under (10 fins of 10 mm on a 50 x 50 mm base at 2e-5 m³/s), 6 to 15 % under for 20 fins at Reynolds 5 to 110, mostly with no flag. With the duct input of 3.2 it happens in everyday cases (2.5 to 8.9 % under), and the answer then says the air leaves warmer than the base. Script: `scripts/heat_sink_bound.py`. Likely cause, not confirmed: the film coefficient of the fin walls is referred to the entering air and already reaches m c_p, and the bare base is added on top. The cure changes answers, so it wants its own branch and a table of old and new numbers.
- **`tests/engine/test_engine_seam.py::test_leftover_mesher_folders_are_removed_at_start` (Stream 3's).** On 29 December it failed on `main` as well whenever its file was run, and passed alone. It looks like a race (the folder counts as in use only once the helper process has started); not confirmed.
- **Nodal stress at nodes shared by two materials** is averaged over both bodies by the event engine (17 % off the static solver there). Stated in #13, not changed.
- **`verify.list` for one case** returns the list of all cases too; about five more cases will push the answer for the new case over the interface's 20,000 characters. Stated in #23 for Stream 3.

## 6. How the work was run

- **Whole suite:** `python -m pytest -n 8 --dist loadfile -rfE --junitxml=<file> -o junit_family=xunit2`, one run at a time, 11 to 22 minutes. `scripts/count_cmp.py <before.xml> <after.xml>` lists tests added, dropped and failing.
- **Baseline on `main` 70ca661:** 9310 / 5 / 4 / 1. The five: `tests/interfaces/test_cli_fields.py::test_an_open_argument_is_read_with_the_model_the_command_checks_it_with`, `tests/ccx/test_review_model.py::test_a_material_name_cannot_add_a_card`, two in `tests/interfaces/test_engine_stop.py`, and `tests/engine/test_gpus.py::test_compute_gpus_prefers_cards_without_a_display` (comes and goes).
- **Fail under load, pass alone:** `tests/mesh/test_gmsh_process.py::test_cancel_accepts_an_event_and_a_function_that_raises`, `tests/fem_gpu/test_gpu_benchmark.py::test_large_assembly[...]`, and "WinError 1450" failures in `tests/solvers/test_front_door.py`, `tests/ccx/test_contact_ccx.py`, `tests/viz/test_render_helper.py`.
- **Rules kept throughout** (takeover plan, section 6): one branch per piece of work; suite numbers before and after in the pull request; no test limit loosened; changes to another stream's files in a commit of their own that says so; a feature that is not built refuses by name.
- **Event engine:** element-kernel variants are chosen at compile time (`wp.static`), each in its own Warp module. A run-time branch in the kernel cost a fifth of the speed.
- **How each piece was made:** built by an agent, reviewed by independent agents, corrected, then re-checked by agents that had not seen the fix, and read by the session that ran them. The branches of section 3 stopped part-way through that sequence, which is why their state is spelled out.

## 7. Files beside this note

| File | What |
| --- | --- |
| `open-points/contact-contract.md` | The eight open points of 3.1, with the re-check's evidence |
| `open-points/heat-sink.md` | Open points of 3.2, and the numbers on the lower bound |
| `open-points/internal-forces-plastic.md` | P0 to P4 of 3.3 |
| `open-points/thermal-contact.md` | The 12 partly cured findings and 15 new ones of 3.4 |
| `first-reviews/general-contact-pairs.md` | Builder's report and 12 findings (3.5) |
| `first-reviews/heat-second-order-time.md` | Builder's report and 12 findings (3.6) |
| `first-reviews/contact-points-two-bodies.md` | Builder's report and 7 findings (3.7) |
| `pr-drafts/*.md` | Pull request texts for 3.1 to 3.4, with placeholders to fill |
| `scripts/count_cmp.py` | Compares two junit files |
| `scripts/heat_sink_bound.py` | Shows the estimate under its lower bound |

Paths written as `<scratch>`, `<work>` or `<tasks>` in those files were folders on the machine the work ran on. The scripts they name are not in the repository; the findings give the inputs and the numbers, which is enough to reproduce them.

Not pushed: a local branch that merged `main` with #2 to #22 for the combined test run (stale now), and three empty branches prepared for items of section 4.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
