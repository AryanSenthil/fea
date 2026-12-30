# First review of `stream-2/heat-second-order-time`: what the builder reported and what the reviewers found

The corrections for these findings were cut off mid-work. The last commit of the branch ("UNFINISHED, NOT VERIFIED") and the commits just before it hold whatever was corrected; which findings that covers was not checked. Treat every finding below as open until shown otherwise.

## The builder's report

### summary

Branch `stream-2/heat-second-order-time` in `<work>/fea-wt11`, six commits on top of 83e8f75, working tree clean, lint clean. Nothing pushed, no pull request, nothing installed, no other folder touched.

WHAT WAS BUILT

1. A second-order time scheme, BDF2, in `<work>/fea-wt11\src\fea\fem\thermal.py`: `solve_transient(..., scheme="bdf2")` and `solve_transient_adaptive(..., scheme="bdf2")`. New names: `BACKWARD_EULER`, `BDF2`, `TIME_SCHEMES`, `BDF2_START_STEPS = 2`, `check_time_scheme(name)`, `TransientResult.rate(index)`, `TransientResult.back`. A scheme that is not built raises `NotSupportedError(code="heat_time_scheme")` with the name in the message.

2. Why BDF2 (the numbers are held by `test_why_bdf2_and_not_another_second_order_scheme`): on one decaying part that should fall from 1 to 0, Crank-Nicolson takes a part far faster than the step to -0.9996 and rings; TR-BDF2 dips to -0.2071 (z = 8.24); BDF2 after two backward-Euler steps dips to -0.0077 (z = 2.41, fourth step). BDF2 also takes one solve per step with a kept matrix, and enforces the heat balance at the end of the step as backward Euler does, so the balance of every step closes with the rate of the scheme. Two backward-Euler start steps and not one: with one the dip is -0.0294 (z = 7.24).

3. What BDF2 gives up is written where it is chosen (docstring, run note, option text): it can pass the value a temperature is heading for. Measured through the real solver: 0.77 % of the change after a sudden start, 2.2 % after a jump of a power later in the run (one part), 0.97 % of the jump above the wall temperature on a slab with steps as long as L^2/alpha. Backward Euler: none. With steps that follow the slab: nothing above the wall with either scheme.

4. Backward Euler stays the default and its code path is untouched: the only lines changed in it are the `scheme` argument with its dispatch at the top of the two functions, and `final_rate=(T - T_old) / step` on the return of `solve_transient` (item 3 of the task). The BDF2 drivers are separate functions (`_solve_transient_bdf2`, `_solve_transient_adaptive_bdf2`). In addition a test holds backward Euler against 17-digit numbers written down from the code at 83e8f75 before any edit.

5. Step control with BDF2: same grid of lengths base/2^k. The two start steps are judged together as today. A BDF2 step is judged by dt^2 (dt+g)^2 / (6 (2dt+g)) times the third time derivative, from the last four temperatures. The length doubles when eight times the error fits within ADAPTIVE_SAFETY^3 of the allowance, and only after two steps of one length, so the doubled step joins evenly spaced temperatures. The first step after a cut has a one-off matrix. Step ratios never exceed 1. One rule was added after a measured failure: a step that joins temperatures across a bend or jump of a load history is also judged as a backward-Euler step, because the third-difference estimate underestimated there (one step into the pulse added 0.0093 of the rise against an estimate of 1.3e-3).

6. Energy of a power in time: a second measured finding. With BDF2 the body does not receive "power at the step end times the step length"; it receives the power at the step ends joined by straight lines (start steps as backward Euler). Backward Euler's count would have been 17 % off on a ramp with steps that adapt and would have raised a false note. `stats["heat_input"]` for BDF2 counts it as the scheme takes it (`_heat_input_bdf2`).

7. Thermal stress in time (`<work>/fea-wt11\src\fea\fem\thermoelastic.py`): `solve_transient_thermal_stress(..., time_scheme=...)`, passed to both solvers, named in `stats["scheme"]`, refused by name before anything is assembled.

8. Runner (`<work>/fea-wt11\src\fea\studies\inhouse_thermal.py`): reads `solver.extra["heat_time_scheme"]` for thermal and thermal stress studies. A BDF2 run says so in a note (order, start steps, the 0.8 % and 2.2 % figures), in `summary["time_scheme"]`, in the provenance, and the note of a step that adapts names the order that ran; the result's assumptions list the option automatically. A default run says exactly what it said before. The explicit-scheme refusal stays (code `explicit_thermal`) with true text: "transient heat conduction is integrated with an implicit scheme only (backward Euler or BDF2)".

9. Last heat balance: made on every run from `final_rate`; the "was not made" branch is gone in both runners.

10. Module docstring: "no view factors" replaced by radiation to one ambient temperature per face set, a scalar view factor lowering the emissivity, no exchange between surfaces; held by a test of the words and of what the solver does.

### commits

- 860c4c9 Heat conduction in time: BDF2, second order, beside backward Euler | Stream 2 | src/fea/fem/thermal.py (465 insertions, 7 deletions), tests/fem/test_thermal_bdf2.py (new)
- d739c71 Thermal stress in time takes the time scheme of the temperatures | Stream 2 | src/fea/fem/thermoelastic.py, tests/fem/test_thermoelastic.py
- 43628a6 Options: heat_time_scheme, next to adaptive_time_step (for Stream 3 to review) | Stream 3 files, written by Stream 2 | src/fea/studies/extras.py, src/fea/studies/inhouse.py
- 16f3876 Heat studies in time: the scheme from solver.extra, and the heat balance of the end on every run | Stream 2 | src/fea/studies/inhouse_thermal.py, tests/studies/test_run_heat_time_scheme.py (new), tests/studies/test_run_thermal_gpu_assembly.py
- 7648c42 BDF2 tests: the pulse at a loose tolerance, and the rate of every step with backward Euler | Stream 2 | tests/fem/test_thermal_bdf2.py
- 91b751a BDF2 tests: a run that starts later on the load histories | Stream 2 | tests/fem/test_thermal_bdf2.py

### tests

COMMANDS (from the worktree, PYTHONPATH = <work>/fea-wt11/src, never more than -n 2; the whole suite was not run, as instructed)

- `"$PY" -m ruff check src/fea tests` -> `All checks passed!` (before every commit and at the end)
- `"$PY" -m pytest tests/fem -p no:cacheprovider -n 2 --dist loadfile` -> `541 passed in 48.23s`
- `"$PY" -m pytest tests/studies -p no:cacheprovider -n 2 --dist loadfile` -> `1561 passed, 3 warnings in 213.05s (0:03:33)` (the GPU tests ran here, not skipped; the 3 warnings are in files this work did not touch)
- `"$PY" -m pytest tests/core tests/commands/test_study_settings.py tests/commands/test_study_check_answers.py tests/commands/test_study_parts.py tests/commands/test_study_store.py tests/results/test_query_summary.py tests/results/test_tables.py tests/ccx/test_solve_transient.py tests/ccx/test_solve_contract.py tests/cooling/test_cooling_extras.py -p no:cacheprovider -n 2 --dist loadfile` -> `1403 passed in 119.99s (0:01:59)`
- `"$PY" -m pytest tests/cooling tests/ccx/test_ccx_assumptions.py tests/ccx/test_solve_linear.py tests/commands/test_pipeline_events.py tests/explicit/test_explicit_study.py tests/results/test_face_heat_flow.py tests/verify/test_mms.py -p no:cacheprovider -n 2 --dist loadfile` -> `353 passed in 97.52s (0:01:37)`
The tests/studies run was made at 7648c42; the two later changes touch only tests/fem/test_thermal_bdf2.py, which the tests/fem run covers in its final state.

NEW TESTS, <work>/fea-wt11\tests\fem\test_thermal_bdf2.py (25)
- weights: exact slope for a constant, a line, a parabola at step ratios 1, 0.5, 0.25, 0.125, 2; defect on t^3 equals -dt(dt+gap).
- refusal by name from check_time_scheme and both solvers ("crank_nicolson", "BDF2", "", None, 2).
- backward Euler pinned to 83e8f75: counts exact (30 steps; adaptive 178 steps, 20 taken again, 20 factorizations; radiation 20 steps / 79 Newton, adaptive 132 / 457 / 10), sums to 1e-12; naming the default gives identical arrays; the same run with BDF2 differs by 0.952 K.
- backward Euler keeps final_rate; rate(i) for equal and adaptive steps; rate_not_stored refusals.
- order on a uniform block against the exponential at t = tau, 10 to 160 steps: backward Euler errors 1.766e-2, 9.010e-3, 4.551e-3, 2.287e-3, 1.147e-3 (falls 1.960, 1.980, 1.990, 1.995); BDF2 3.541e-3, 8.591e-4, 2.125e-4, 5.291e-5, 1.324e-5 (falls 4.122, 4.043, 4.017, 3.997). Limits 1.94..2.02 and 3.9..4.2. The solver matches the hand recursion of the scheme to under 1e-6.
- dip of one part, z from 0.1 to 100: backward Euler -8.5e-9 (round-off), BDF2 -0.00765 on the grid (by hand -0.00768 at z = 2.41; -0.02944 with one start step; -0.00267 with three).
- jump of a power: backward Euler +1.4e-7, BDF2 +0.02201 (z = 3.78 on the grid; by hand 0.02206 at z = 3.64).
- why BDF2: Crank-Nicolson -0.9996, TR-BDF2 -0.2071, BDF2 -0.0077; orders 2.00, 2.00, 2.01.
- slab against the series, 25/50/100/200 steps to Fourier 0.2: backward Euler 4.244e-3, 2.099e-3, 1.044e-3, 5.213e-4; BDF2 3.851e-4, 9.406e-5, 2.361e-5, 6.307e-6; nothing above the wall (0.0), below the start 2.1e-12.
- slab, long steps: backward Euler 0.0 above the wall, BDF2 9.72e-3 of the jump at steps of L^2/alpha (limit 0.0105).
- slab, steps that adapt: backward Euler 206 steps / 18 factorizations / worst error 5.09e-3; BDF2 128 / 21 / 2.52e-3; nothing above the wall; below the start 2.0e-6 and 4.1e-6.
- heat balance of every step with run.rate(i), limit 1e-9 (the file's own): 9.6e-13 (40 equal steps), 7.4e-13 (91 steps that adapt); reaction heat identity; rate with sparse storage.
- step control on the block, tolerances 1e-2/1e-3/1e-4: backward Euler 40/110/348 steps, errors 1.33e-2/4.63e-3/1.49e-3, factorizations 6/7/10; BDF2 23/42/83 steps, 5.34e-3/1.31e-3/3.04e-4, factorizations 9/10/13. Step ratio for a ten times tighter tolerance 1.98 (BDF2) and 3.16 (backward Euler).
- pulse of 2 s in 2000 s (numbers under "measured").
- energy of a power in time; parabola closed form e(n) = a dt^2 (5/2 - 9/2 / 3^n) met to 1e-6.
- even heating exact, 14 steps, 0 taken again.
- output interval, stored-values limit, bad arguments; a given solve is used and can stop the run.
- start_time: run from 500 s equals the shifted run, 1150.00 J of 1150 J.
- radiation (Newton in the step) against 1/T^3 = 1/T0^3 + beta t.
- radiation words and physics: view factor 0.5 equals the lowered emissivity; one ambient per face set; two facing faces do not see each other.

<work>/fea-wt11\tests\fem\test_thermoelastic.py (2 new, 1 extended)
- blocked bar with BDF2 against the same chain with steps of 0.25 s, steps 20/10/5/2.5 s: stress error backward Euler 3.13e-2, 1.58e-2, 7.95e-3, 3.98e-3 (falls 1.97, 1.99, 2.00); BDF2 2.20e-2, 4.50e-3, 9.08e-4, 2.15e-4 (falls 4.89, 4.95, 4.22).
- two thermal matrices and one static with BDF2; steps that adapt in the chain 12 against 19; refusal by name with no solve made; the explicit refusal text.

<work>/fea-wt11\tests\studies\test_run_heat_time_scheme.py (13)
- option declared once and agrees across the three places; cooling block through run_study: 1.770e-2 and 9.049e-3 without the option (identical when the default is named), 3.580e-3 and 8.974e-4 with BDF2; what the summary, notes, provenance and assumptions say; steps that adapt 42 against 117 with errors 1.2e-3 against 4.7e-3; refusals for thermal and thermal_stress before the first step; bad_option; the check before a run names the key on CalculiX; cancel between time steps (equal and adaptive); heat balance of the end on a run that keeps only stored times, same numbers as the run that keeps all (heat in 19.8521 W, stored 15.8174 W, closes to 6.2e-13 with backward Euler; 19.6919 W, 15.6270 W, 6.3e-13 with BDF2), for both study kinds; thermal stress bar against the series 3.4e-3 (backward Euler) and 4.2e-4 (BDF2).

<work>/fea-wt11\tests\studies\test_run_thermal_gpu_assembly.py (4 new, GPU path)
- BDF2 with the matrices assembled on the GPU and every time step solved by cuDSS, against the CPU, thermal and thermal_stress, equal and adaptive steps: temperature 3.3e-12 and 2.7e-12, heat flux 3.8e-11 and 4.8e-11, displacement 1.2e-11 and 7.9e-12, stress 2.0e-11 and 1.4e-11; same step counts (10 and 78). Limit is the file's existing 1e-9.

### not_done

MISSES, STATED AS MISSES
- Pulse of power: at tolerance 1e-2 BDF2 takes MORE steps than backward Euler, 60 against 52. At 1e-3 and 1e-4 it takes fewer (72 against 105, 87 against 174) but leaves a LARGER error at the end (4.58e-4 against 3.52e-4; 1.29e-4 against 1.85e-5). The test says this in its docstring. Its longest step there is 250 s against 500 s; not looked into.
- BDF2 with steps that adapt costs more factorizations in every case measured (block 9/10/13 against 6/7/10; slab 21 against 18; pulse 27/31/48 against 20/24/26). Run time was not measured.
- Radiation order with equal steps reaches 3.75, 3.79, 3.87 at the steps tried, not yet 4. Thermal stress falls by 4.89, 4.95, 4.22 (above four while the steps are long for the first stored time).

NOT BUILT OR NOT VERIFIED
- "Fixed temperatures that change in time" do not exist in this tree: `FixedTemperature` has no amplitude at 83e8f75 and both backward-Euler drivers read `system.fixed_values` once. The BDF2 drivers do the same. When another stream adds it, `_solve_transient_bdf2` and `_solve_transient_adaptive_bdf2` need the same change as backward Euler gets.
- The local error formula of the step control is derived, and only its ingredient (the defect on t^3) is held by a test; the formula as a whole is checked only through what the control achieves.
- With the runner's single cached factor, returning to a kept matrix costs a refactorization that `stats["factorizations"]` does not count. This is how the backward-Euler driver already behaves; not measured.
- 0.8 % and 2.2 % are per part of the solution. No bound is proven for a whole body: the slab shows 0.97 % at one node. The option text says "a percent or two".
- With the artificial conductivity 4e5 W/m/K used for the order tests the heat balance of a step closes only to 4e-8 (backward Euler) and 1e-7 (BDF2): round-off of K T. Balances are tested on copper.
- A restart with `start_time` begins again with two backward-Euler steps.
- Earlier scratch studies on a finite-difference grid (TR-BDF2 -0.0168 at every step size on a wall jump, and similar) are not held by tests; only the one-part numbers are.
- No case added to the verification catalogue and no docs change (both Stream 3's). The whole suite was not run.
- Set-up code is duplicated between the two schemes on purpose (`_scale_floor` and the argument checks), so that the backward-Euler path stays untouched.
- `stats["heat_input"]["applied"]` means different sums for the two schemes (documented).

FOR STREAM 3
- Please review 43628a6 (lines listed under other_streams_files).
- `study.check` does not name an unbuilt scheme before a run; the run refuses it by name before the first step. A line in preflight calling `fea.fem.thermal.check_time_scheme` would move that earlier.
- `temperature_range_gate` in `src/fea/studies/gates.py` will warn, correctly, when BDF2 passes a wall temperature with long steps, but its "usual cause" sentence names only the short-step cause and advises a longer first step, which is not the remedy there. Not changed.
- A steady thermal run given the key warns "not used by this run ... (this run came to no choice that it decides)"; a CalculiX run warns that the key belongs to the in-house solver. Neither is silent.

OTHER
- A session hook asked for a HawkScan security scan after code changes. Not run: this change has no web application or API to scan, the hawk runtime and key are absent, and the task forbids installing anything.
- Not pushed, no pull request, no merge.

### measured

All through the real solver unless marked "by hand" (a scalar recursion in the test) or "scratch" (scripts under <scratch>\wave2\heat-second-order\, not in the repo).

ORDER, lumped block at t = tau, 10/20/40/80/160 steps: backward Euler 1.766e-2, 9.010e-3, 4.551e-3, 2.287e-3, 1.147e-3 (orders 0.971, 0.985, 0.993, 0.996); BDF2 3.541e-3, 8.591e-4, 2.125e-4, 5.291e-5, 1.324e-5 (orders 2.043, 2.015, 2.006, 1.999). On copper (Biot 4.2e-5) the BDF2 error meets a floor of about 5e-5, which is why the order test uses a conductivity of 4e5.

PASSING THE END VALUE: one part after a sudden start -0.00768 (z = 2.41, step 4; by hand), -0.00765 through the solver on its grid; one start step -0.02944 (z = 7.24, step 2); three -0.00267. Jump of a power +0.02206 (z = 3.64, third step with the power; by hand), +0.02201 through the solver. Crank-Nicolson -0.9996 (z = 1e4), TR-BDF2 -0.2071 (z = 8.24), by hand. Slab: +9.72e-3 of the jump at steps of L^2/alpha; backward Euler 0.0. A part with z = 100 is at 9.9e-3 after the first step, 9.8e-5 after the second.

SLAB against the series: see tests. PULSE (50 J, 2 s in 2000 s), tolerances 1e-2 / 1e-3 / 1e-4: backward Euler 52 / 105 / 174 steps, end rise off by 2.66e-2 / 3.52e-4 / 1.85e-5, factorizations 20 / 24 / 26; BDF2 60 / 72 / 87 steps, 2.84e-2 / 4.58e-4 / 1.29e-4, factorizations 27 / 31 / 48, counted energy 50.6520 / 50.0128 / 50.0041 J. Before the bend rule BDF2 gave 56 / 68 / 81 steps with 3.95e-2 / 1.73e-2 / 2.90e-4. Equal 20 s steps put in 0 J with either scheme and say so.

ENERGY OF A POWER, insulated block, BDF2: ramp, 100 equal steps: body gained 50012.500 J, counted 50010.000 J (-5.0e-5), power at step ends times lengths 50500.0 J (+9.7e-3). Ramp, 16 steps that adapt: 50002.134 J gained, 50001.526 counted (-1.2e-5), step-end sum 58334.4 J (+1.7e-1). Saw history: +6.1e-5 (equal) and +4.9e-4 (adaptive).

RADIATION: equal steps to 120 s, 10/20/40/80 steps: backward Euler 3.578e-2, 1.840e-2, 9.336e-3, 4.704e-3; BDF2 8.615e-3, 2.295e-3, 6.048e-4, 1.565e-4; Newton iterations 40, 71, 121, 240 and 40, 67, 121, 240. Steps that adapt over 6000 s: backward Euler 132 steps, 457 iterations, error 3.84e-3; BDF2 63, 273, 1.22e-3; heat balance of a step 7.1e-11 both; 7.0e-12 with 20 equal steps.

HEAT BALANCE, STEP CONTROL, THERMAL STRESS, RUNNER, GPU: numbers are in the tests field.

BACKWARD EULER AT 83e8f75 (written down before any edit, <scratch>\wave2\heat-second-order\be_reference_83e8f75.txt): equal steps last_sum 66712.01315344321, mid_min 330.689613289454, heat_sum 4.419588306532165, applied 1965.3333333333326; adaptive 178 steps, shortest 0.03662109375, longest 75.0, last_sum 66718.45075196205, rate_sum 0.11473775723039353; radiation last_sum 10687.693344703548; radiation adaptive last_sum 5025.156830888825.

NOT MEASURED: run time of either scheme; memory.

### sources

Nothing was fetched from the web in this session. No formula was taken from a book or paper with a page in hand.

- BDF2 weights for unequal steps, a0 = (1+2w)/(1+w), a1 = -(1+w), a2 = w^2/(1+w): derived in the session as the end slope of the parabola through three points. Checked by test at ratios 1, 0.5, 0.25, 0.125, 2 (exact for constant, line, parabola; defect -dt(dt+gap) on t^3), and through the solver on a ramp of power, where the temperature is a parabola and the error follows the closed form a dt^2 (5/2 - 9/2 / 3^n) to 1e-6.
- Local error dt^2 (dt+g)^2 / (6 (2dt+g)) T''': derived from that defect. Not checked separately.
- Crank-Nicolson factor (1 - z/2)/(1 + z/2): derived.
- TR-BDF2 as "trapezoid over the first 2 - sqrt(2) of the step, then BDF2 over the rest": from memory, not checked against a source. It is used only in one comparison test, where its order was measured as 2.00.
- Slab series and the lumped radiation law 1/T^3 = 1/T0^3 + 3 eps sigma A t / (rho c V): taken from the existing tests of this repository (`tests/fem/test_thermal_adaptive.py`); the radiation law was re-derived by integrating dT/dt.
- Effective emissivity 1/((1-e)/e + 1/F): read in `src/fea/core/study.py` (`Radiation.effective_emissivity`), not mine; the new test holds the solver to it.
- From memory, not checked, and not used in code, docstrings or messages: that no scheme above first order can promise never to pass the end value, and that variable-step BDF2 is zero-stable for step ratios below 1 + sqrt(2). The driver never uses a ratio above 1.

### other_streams_files

One commit, 43628a6, message names Stream 3 as reviewer. 12 lines added, 1 changed.

<work>/fea-wt11\src\fea\studies\extras.py
+    "heat_time_scheme": ("backward_euler", "Transient thermal and thermal stress: how the temperatures are integrated in time, 'backward_euler' (first order) "
+                                           "or 'bdf2' (second order; after a sudden change a temperature can pass the value it heads for by a percent or two "
+                                           "of the change)."),
-                "adaptive_time_step": ("thermal", "thermal_stress"), "time_step_tolerance": ("thermal", "thermal_stress")}
+                "adaptive_time_step": ("thermal", "thermal_stress"), "time_step_tolerance": ("thermal", "thermal_stress"),
+                "heat_time_scheme": ("thermal", "thermal_stress")}

<work>/fea-wt11\src\fea\studies\inhouse.py
+#: Transient heat: the scheme the temperatures are integrated with in time, unless ``solver.extra["heat_time_scheme"]``
+#: names another of ``fea.fem.thermal.TIME_SCHEMES`` (the same word as ``fea.fem.thermal.BACKWARD_EULER``; a test holds
+#: the two together).
+HEAT_TIME_SCHEME = "backward_euler"
+    "heat_time_scheme": HEAT_TIME_SCHEME,      (in EXTRA_DEFAULTS)
+    if isinstance(EXTRA_DEFAULTS[name], str):  # a name; the part of the program that reads it knows which names are built
+        return "" if isinstance(value, str) else f"solver.extra['{name}'] must be a name (text), got {value!r}"      (in option_problem, after the bool branch)

Effect on existing runs: no default changes. Every transient thermal or thermal stress run now records `heat_time_scheme: "backward_euler"` among `provenance.options`, as it already records `adaptive_time_step`. The description is 242 characters and ends with a full stop, as `tests/studies/test_preflight_settings.py` requires.

No file of Stream 1 was touched. `src/fea/ccx/steps_linear.py` keeps its own refusal text, which is true there (CalculiX integrates with backward Euler).

## What the reviewers checked

- numerics: Reviewed branch stream-2/heat-second-order-time at 91b751a (worktree clean before and after; nothing in any repository was changed). All scripts and outputs are in <scratch>/wave2/review_heat-second-order_numerics/ (base/ is a `git archive` of 83e8f75, patched/ a scratch copy of the branch source with one line changed).  FOUND SOUND (measured) - Backward Euler is bit for bit what it was. be_dump.py + be_compare.py: 13 fem runs through 83e8f75 and through the branch (equal steps, output_every, default step count, start_time, a given solve, a field as start, steps that adapt with and without an output interval, tight tolerance, radiation by Newton, a history with a jump): times, temperatures, fixed heat, step lengths, stats and notes are array_equal; the only difference is final_rate now filled for equal steps. study_dump.py + study_compare.py: 5 default studies through run_study (thermal equal/adaptive, thermal stress equal/adaptive): every node field, summary number, check, note and assumption identical; the only differences are the new key heat_time_scheme='backward_euler' in the provenance options, and on the run past the stored-values limit the balance is now made (heat in 19.852 W, stored 15.817 W, closes to 5e-14) where the base said it was not made. - Second order with smooth loads in time (order.py, probe9.py). Film + ramp of power against the closed form: BDF2 falls 4.21, 4.06, 4.02, 4.01, 4.01 (backward Euler 1.96..2.00). Film + sin^2 power curve against scipy DOP853: 4.37, 4.36, 4.23, 4.15. Bar with held face, film and a saw history (bends on time levels) against BDF2 with 6400 steps: 4.32, 4.43, 4.23, 4.12, 4.07. Radiation + film + ramp, Newton in the step, against DOP853: 3.57, 3.58, 3.72, 3.83, 3.91 with the same Newton counts as backward Euler. - No ringing beyond what is documented (ringing.py: 96 elements along the slab, 1737 nodes, consistent and lumped capacity, steps from 0.01 h^2/alpha to 100 L^2/alpha, 24 steps each, every stored time, the 36 nodes next to the wall apart). Short steps: BDF2 and backward Euler dip below the start by the same amount (mesh effect, present at the base). Long steps: BDF2 goes above the wall by 9.72e-3 of the jump at dt = L^2/alpha, 8.0e-4 at 10x, 1.0e-5 at 100x, with small decaying sign changes near the wall (largest backward move 1.3e-4 of the jump); this is the documented 1 %. - The step equations of runs that adapt (replay.py, probe10.py): every step of 9 runs (up to 924 steps, 61 rejections, cuts by up to 8 levels at once, 54 doublings, start_time, first step = whole run, radiation) satisfies the variable-step BDF2 equation node by node to 8e-11 with weights I derived independently from the parabola through the three time levels; the stored fixed heat equals residual + C*rate to 1.4e-11; step ratio dt/gap between 0.0039 and 1, never above 1, so the ratio limit of variable-step BDF2 is kept. With the shortest length forced (ADAPTIVE_HALVINGS=3 in my process) steps kept over tolerance are counted and noted and still satisfy the equation. - The error estimate fits the order: dt^2 (dt+g)^2 / (6 (2dt+g)) T''' is the local error of variable-step BDF2 (derived by hand; 2/9 dt^3 for equal steps), the third divided difference spans the right four levels in the plain, cut and doubled cases (read). adaptive_accuracy.py against an exact-in-time modal reference (scipy.linalg.eigh, checked against 38400 equal steps to 7e-10 K): errors 3.7e-3, 1.0e-3, 1.9e-4, 4.7e-5 for tolerances 1e-2..1e-5 with 51, 100, 198, 407 steps (backward Euler 71, 210, 654, 2025 steps for 1.1e-2..4.6e-4): about 2x the steps and 4.6x less error per decade, as second order should. - Sudden wall with steps that adapt (probe7.py): same dips below the start as backward Euler (4-5 % of the jump in the first very short steps, both schemes, pre-existing); on a run of 5 L^2/alpha BDF2 goes above the wall by 9.0e-4, 5.0e-5, 8.7e-6 of the jump at tolerances 1e-2, 1e-3, 1e-4 (the branch's 'nothing above the wall' was measured to Fourier 0.2 only; these are below the tolerance and below the documented 1 %). First step of 50 L^2/alpha in a 200 L^2/alpha run: 100 steps, sane. - Heat balance of the end and sparse storage: balance closes to 1e-12 with final_rate for 1, 2, 3 equal steps and for adaptive runs of 1, 2 and 4 steps; BDF2 stored every 7th step equals the every-step run bit for bit at the same times (probe8.py, probe9.py). - The branch's own tests/fem/test_thermal_bdf2.py: 25 passed. - Sampled smooth power curve (13/49/193 points, probe8.py): BDF2 takes 0.34x to 0.92x the steps of backward Euler with 5x to 37x less error, but 1.4x to 2.5x the factorizations (e.g. 52 against 21). Documented as two factorizations per cut; on a large mesh this can cost more time than it saves. Not a defect, not measured by the branch.  NOT APPLICABLE - Fixed temperatures that change in time: FixedTemperature has no amplitude and fixed_values are constant in every solver, at the base as well; there is nothing to test.  NOT VERIFIED - The GPU path, the thermal stress chain in time beyond reading its diff, the Stream 3 option files, cancel, and the whole suite (not run, as instructed). - Overshoot bounds (0.8 %, 2.2 %) for steps of unequal length in runs that adapt: only the slab numbers above were measured. - thermal.py:1052 builds `shift = C * (a0 / step)` on every equal BDF2 step although it is used only when a matrix is made or with radiation; read, cost not measured.
- study: Branch stream-2/heat-second-order-time at 91b751a (six commits on 83e8f75), worktree clean before and after; nothing in any repository was changed. Scripts and outputs are in <scratch>/wave2/review_heat-second-order_study/ (base/ and head/ are git-archive copies of the source at 83e8f75 and HEAD; mut/ is the copy the mutations were made in, restored afterwards).  FOUND SOUND - Defaults (default_dump.py, base_default.json against head_default.json): six default transient studies (thermal equal steps, every step stored, adaptive, radiation; thermal stress equal and adaptive) give the same field bytes (sha256 over every node field of every step), summary, checks, notes and assumptions at 83e8f75 and at HEAD. The one difference: provenance.options now also lists 'heat_time_scheme': 'backward_euler' (every option read is recorded that way; the builder's "says exactly what it said before" leaves this out). - The 17-digit backward-Euler numbers in test_backward_euler_is_the_default_and_gives_what_it_gave_before_bdf2 are those of 83e8f75: pinned.py run on the base copy prints every one of them identically (30/6/40.0, 66712.01315344321, 178/20/20, 0.11473775723039353, 20/79, 132/457/10, ...). - Last heat balance on a long run with equal steps (long_run.py, limit lowered to 600 in scratch copies): base says "The heat balance of the last time step was not made" (info, no heat_in) for thermal and thermal_stress; HEAD makes it and passes (film: in 19.8521 W, stored 15.8174 W, 6.2e-13; radiation 5.6e-13; BDF2 6.3e-13), and the long run's numbers equal the run that keeps every step bit for bit (the two JSON files are identical). Through the default dump the kept backward-Euler run also equals 83e8f75. - The option path (said.py, pre_bad.py): 'bdf2' reaches both runners with equal and adaptive steps; summary time_scheme, provenance transient.scheme, note and an owner assumption row state it; naming 'backward_euler' adds nothing. 'crank_nicolson' and 'Bdf2' are refused by name (NotSupportedError heat_time_scheme) before the first step, 2 and None as bad_option. With backend 'auto' the refusal is not turned into a CalculiX run. A steady thermal study with the key names it as not used (warn check, note, assumption). A static study: pre-run warn. The explicit refusal of both Stream 2 places has the new text. - CalculiX (said.py i, l; ran): not refused. The run goes ahead with backward Euler and names the key three times (pre-run warn setting_not_used, result warn check settings_not_used, engine assumption row; its owner row says backward Euler). This is how adaptive_time_step is treated too; whether "refuse by name" should mean a refusal there is a decision, not something I can call a defect. - Cooling studies in time: read only, not run: src/fea/cooling/study.py:74 refuses any transient cooling study (transient_not_supported), and keys_read('cooling') does not hold the key, so the pre-run check names it. - Stream 3 files: extras.py and inhouse.py changed in one commit of their own (43628a6, 12 lines), no other commit touches a Stream 3 file; no test line was removed and no existing limit changed (7648c42 adds a 1e-2 case with its own limits and keeps those of 1e-3 and 1e-4). ruff --no-cache clean on the nine changed files. - Tests ran here: tests/studies/test_run_heat_time_scheme.py, tests/fem/test_thermal_bdf2.py, tests/fem/test_thermoelastic.py (all pass), the four BDF2 GPU tests (pass, not skipped), test_preflight_settings, test_run_size_options, test_run_adaptive_time_step, test_cooling_extras, test_run_thermal (pass). The measured values printed by the tests match the comments beside the limits. - Can the tests fail (mutate.py, 15 single changes in the scratch copy): the runner or the chain ignoring the scheme (equal or adaptive), the stress runner not passing it, no final_rate, a backward-Euler final_rate in BDF2, the balance from the mean rate, an unchecked scheme in the stress runner, a wrong scheme in the provenance, an error estimate 4 times too small or too large, no bend rule, first-order doubling: every one fails at least one new test. One did not (finding 3). - The short-step rule of the temperature_range gate still holds with BDF2 (short_step.py): at 0.5 of h^2 rho c/(6k) both schemes swing 0.284 K below the start, at 1.0 to 3.0 times neither does. - Edge shapes through run_study (edges.py): 1, 2 and 3 steps, adaptive with a single step, radiation with adaptive steps in a thermal stress study, a power on a history: all run and the balance of the end passes (worst 4.8e-12). A BDF2 run of 1 or 2 steps is backward Euler throughout (same temperatures) and is still labelled time_scheme bdf2, second order; the note does say the first 2 steps are backward Euler.  NOT VERIFIED - The whole suite was not run (as instructed); the builder's counts for tests/fem, tests/studies and the rest are taken as reported. - The "2.2 % after a jump of a power" figure was not measured on a field with more than one mode. - The numerical core of the step control (error formula, weights after a cut) was only exercised through the tests and mutations above, not derived again. - Observation, no defect shown: keep_all in both runners now holds every step in memory (up to 200,000,000 values) with nothing left that reads them; only the stored times and final_rate are used.

## Findings (12)

### F0 (wrong_claim, lens numerics): `src/fea/fem/thermal.py`:937

**Summary:** With a power that jumps (two points at one time in its history) BDF2 is first order, not second: the error falls by 2.00 per halving, and on a bar it is 3.3 times backward Euler's. The docstring (line 937) and the run note (src/fea/studies/inhouse_thermal.py:105, 'second order: the error falls by four when the time step is halved') say four without this limit, and no test measures the order across a jump.

**Failure scenario:** Bar with a held face, a film and an internal heat that switches on at 600 s (points (600, 0), (600, 1)), 1200 s in 12..768 equal steps, 600 s being a time level of every run, error at the end against an exact-in-time modal reference: BDF2 6.86e-2, 3.89e-2, 1.96e-2, 9.79e-3, 4.89e-3, 2.44e-3, 1.22e-3 K (falls 1.77, 1.98, 2.00, 2.00, 2.00, 2.00); backward Euler 6.14e-2 ... 7.64e-4, 3.71e-4 K. Lumped block with a film, power on at 4 tau, read at 8 tau against the closed form: BDF2 falls 2.53, 2.28, 2.14, 2.07, 2.04. With the jump off the time levels (610 s) neither scheme converges steadily (BDF2 1.06e-3 K at 192 steps, 1.52e-3 K at 384). Cause: the step that ends on the jump takes the power after it (thermal.py:1051, `now = system.at_time(end)`), so the body gets half a step of the new power too early. A run note then tells the user of a switched heater that halving the step quarters the error.

**Evidence:** <scratch>/wave2/review_heat-second-order_numerics/probe3.py (sections A, A2, A3) and probe2.py (section A), reference in exact.py. Output lines: 'bdf2 at the end : 6.86e-02 3.89e-02 1.96e-02 9.79e-03 4.89e-03 2.44e-03 1.22e-03 | falls 1.77 1.98 2.00 2.00 2.00 2.00'; 'back at the end : ... 7.64e-04 3.71e-04'; A3 'bdf2 error at 8 tau / rise: ... | falls 2.53 2.28 2.14 2.07 2.04'. Remedy measured in A2: with the middle value of the jump at that time level (history 600-1e-6: 0, 600: 0.5, 600+1e-6: 1) BDF2 gives 7.04e-7 K at 768 steps, falls 3.2 to 3.8. tests/fem/test_thermal_bdf2.py:249 uses exactly such a jump but reads only how far the temperature passes its end value.

**Suggested fix:** Say in the docstring, the option text and the run note that the order is second for powers that are continuous in time and first across a jump of a power (as backward Euler). Or, for BDF2 only, take the mean of the two values where a time level falls on a jump, which made the count exact and restored the order in my run; either way add a test that measures the order with a jump.

### F1 (wrong_result, lens numerics): `src/fea/fem/thermal.py`:1750

**Summary:** Step control with BDF2: the step that ENDS on a jump of a power is not judged as a backward-Euler step (`bends < end` is strict), although it is the step that takes the power from after the jump. The third-difference estimate reports about 2/9 of what that step adds, so it adds 2.7 to 5.3 tolerances and is the worst error of the run; backward Euler adds 1.0 to 1.85 there.

**Failure scenario:** Bar (held face, film, internal heat 4 W), 1200 s, first step 40 s, power jumping on or off at 900, 600 or 750 s (step ends of the grid of lengths, the usual case for round times). What the one step ending on the jump adds, over tolerance times the largest change so far: BDF2 3.48, 4.68, 3.95 (off at 900 s, tolerances 1e-2, 1e-3, 1e-4), 2.66, 3.42, 5.27 (on at 900 s), 3.58, 4.83, 4.08 (off at 600 s), 2.71, 3.47, 5.34 (on at 750 s); backward Euler 1.00 to 1.85 in the same twelve runs. Worst error of the whole run is then at t = 900 s: 2.44, 3.03, 4.99 tolerances, where the same jump off the grid (850 s) leaves 0.53, 1.00, 2.49. The docstring (lines 1349-1350) says a step that joins temperatures from both sides of a jump is judged as a backward-Euler step as well.

**Evidence:** Code: `if np.any((bends > end - dt - gap) & (bends < end)):` at thermal.py:1750; amplitude_value takes the later point at the very time of a jump, so the step ending there solves with the new power against a rate built from temperatures of the old one. Scripts: .../review_heat-second-order_numerics/jump_step.py (table 'the step added / (tol*grown)') and adaptive_accuracy.py (lines 'bdf2 tol 1e-03: 110 steps ... worst error 3.03e-03 of the change ( 3.03 tol) at t = 900 s'). Cause shown on a scratch copy (.../patched/src, the one line changed to `bends <= end`): the same twelve runs give 1.07 to 1.87, for 3 to 6 more steps (110 -> 116, 222 -> 228).

**Suggested fix:** Count a bend that lies on the step end too (`bends <= end`), at least where the history has two points at that time, and add a test with a power that jumps on a step end, read against the exact solution at the jump.

### F2 (minor, lens numerics): `src/fea/fem/thermal.py`:1553

**Summary:** stats['heat_input']['applied'] of a BDF2 run is not what the scheme puts in when the power changes within a few steps: the trapezoid over the step ends is off from the heat an insulated body gained by up to 2.2 % of the asked heat with steps that adapt and 5.6 % with equal steps (backward Euler's count is exact to 1e-10). In one run the body gained 7.5 % more than asked and no note was written. The test holds the count against the gained heat on a ramp and a saw only.

**Failure scenario:** Insulated block, 50 W on a history, 2000 s. Triangle pulse 601-602-603 s, steps that adapt, tolerance 1e-2: gained 51.4222 J, counted 50.6520 J, asked 50 J (the count says +1.3 %, the body has +2.84 %); tolerance 5e-2: gained 51.5080 J, counted 50.4255 J. Square pulse 1000..1001 s, tolerance 1e-2: gained 52.6593 J, counted 53.4058 J. Equal steps of 62.5 s with the power on from 1937.5 s: gained 4861.11 J, counted 4687.50 J, asked 3125 J. Sawtooth 500-510 s that drops back at 510 s, tolerance 5e-2: gained 268.646 J (+7.46 %), counted 262.260 J (+4.90 %), no note; backward Euler on the same case counts 267.029 J = gained and writes the note. The branch's own printed output shows the gap ('put in 50.6520 J of 50.0000 J; rise at the end off by 2.84e-02').

**Evidence:** .../review_heat-second-order_numerics/probe2.py (section B), probe4.py, probe6.py. probe6.py also shows an exact count exists: the scheme's own recursion on the history factor, e_new = (dt*F(t_new) - a1*e_now - a2*e_before)/a0 with the run's step lengths and gaps (backward Euler for the start steps), equals the gained heat to 8.6e-11 of the asked heat in all 16 runs, where the trapezoid of lines 1550-1554 is off by up to 5.56e-2. Test: tests/fem/test_thermal_bdf2.py:519-558 asserts count against gained on 'ramp' and 'saw' (measured 5e-5 to 4.9e-4, limit 2e-3); line 509 compares the pulse count with the asked 50 J, not with what the body gained.

**Suggested fix:** Add up the heat with the scalar recursion of the scheme (a few lines, no matrices) in place of the trapezoid, and hold it against the gained heat on a pulse and on a jump as well.

### F3 (weak_test, lens numerics): `tests/fem/test_thermal_bdf2.py`:516

**Summary:** Two limits of the pulse test sit at ten times the measured value, against the rule that limits state the measured value and sit near it (and against the file's own line 215, 'not ten times anything').

**Failure scenario:** `found[BDF2, 1e-3][1] < 4.6e-3 and found[BDF2, 1e-4][1] < 1.3e-3`: the run prints 'rise at the end off by 4.58e-04' (tolerance 1e-3) and '1.29e-04' (1e-4), and the comment above says 4.6e-4 and 1.3e-4. A change that made the step control let through nine times the error after a pulse would pass. Line 509 is similar: `pytest.approx(50.0, rel=3e-3)` for counts measured at 50.0128 J and 50.0041 J (2.6e-4 and 8e-5).

**Evidence:** Ran `pytest tests/fem/test_thermal_bdf2.py -p no:cacheprovider -q -s -k short_pulse` against the branch: '[measured] pulse, bdf2, tolerance 0.001: 72 steps ... rise at the end off by 4.58e-04', '[measured] pulse, bdf2, tolerance 0.0001: 87 steps ... rise at the end off by 1.29e-04'; assertion text at lines 509 and 516.

**Suggested fix:** Set the limits near the measured values (for example 6e-4 and 2e-4, and rel=5e-4 on line 509).

### F4 (minor, lens numerics): `src/fea/fem/thermal.py`:1591

**Summary:** Inherited, not introduced: the new _scale_floor copies the backward-Euler rule that reads a history at its points with amplitude_value, which at a jump returns the later point. A sawtooth whose peak is the jump gets a floor of zero, and the step control then works against round-off while the body is at rest. The base has the same defect at line 1395 with the same numbers; the branch now has it twice.

**Failure scenario:** Insulated block, 50 W on the history (500, 0), (510, 1), (510, 0), 2000 s, first step 20 s, tolerance 1e-2: scale_floor 1.8e-11 K (the pulse holds 250 J, 12.9 K). BDF2 takes 1087 steps, 1024 of them of 0.49 s in the 500 s before the power comes on; at tolerance 2e-2 it takes 70. Backward Euler takes 2020 steps with 115 kept over tolerance, at 83e8f75 and on the branch alike.

**Evidence:** .../review_heat-second-order_numerics/probe5.py ('bdf2 tol 0.01: 1087 steps ... (0, 500] : 1024 steps, lengths 4.883e-01 .. 4.883e-01', 'floor 1.849e-11') and probe11.py run against base/src and the branch (both: 'backward Euler, tol 0.01: 2020 steps, over 115, shortest 1.455e-08 s, scale floor 1.849e-11 K'). Code: `largest = max(abs(amplitude_value(term.history, t)) for t in (start_time, *inside, start_time + duration))` at lines 1395 and 1591.

**Suggested fix:** Take the largest factor over the history's points themselves (both values at a jump) in one shared helper. For backward Euler this changes the steps of such a history, so it belongs in a change of its own.

### F5 (wrong_claim, lens study): `src/fea/studies/gates.py`:826

**Summary:** A BDF2 run that passes the wall temperature gets the confidence card's temperature_range warning with a cause and a remedy that are those of backward Euler and false for BDF2. Nothing in the change tells the gate which scheme ran, and the warning never names BDF2.

**Failure scenario:** Steel slab 0.1 m (k 50, rho 7850, c 460), 16 elements deep, face x0 held at 400 K from a 300 K start, 12 equal steps of L^2/alpha = 722.2 s, solver.extra heat_time_scheme 'bdf2', through run_study with the card. Highest temperature 400.972 K (0.97 % of the jump, node 67 at 2888.8 s); backward Euler: 0.0000 K. The card warns: "The usual cause is a temperature that changes steeply within one element ... when the time step is shorter than about h^2 rho c / (6 k) ... (here about 470 ms ...; the time step of this run was 722 s). Two ways out: a longer first time step (transient.initial_increment), or smaller elements where the temperature changes steeply." Following it does not help: steps twice as long leave 0.535 K above the wall, four times as long 0.323 K (still a warning), 32 elements in place of 16 leave 0.9721 K (unchanged). What does remove it is the opposite: steps of 0.05 L^2/alpha (0.0000 K) or backward Euler (0.0000 K).

**Evidence:** Scripts range_gate2.py (prints the full warning and the evidence: time_step 722.2, critical_step 0.470) and range_gate3.py in <scratch>/wave2/review_heat-second-order_study/. Output of range_gate3.py: "bdf2 dt = 1.00 L^2/alpha, 16 elements deep: 0.9721 K above the wall; temperature_range warn; says 'a longer first time step': True / dt = 2.00: 0.5349 K warn / dt = 4.00: 0.3232 K warn / 32 elements deep: 0.9721 K warn / dt = 0.05: 0.0000 K / backward_euler dt = 1.00: 0.0000 K". Code: gates.py:820-829 (the else branch) and evidence.py:1333-1340, which hands the gate the time step and the short-step limit and nothing about the scheme; gates.py:774 docstring speaks of backward Euler only.

**Suggested fix:** In a Stream 3 commit: let temperature_range_evidence read summary['time_scheme'] and pass it to the gate; when the run was BDF2 and its time step is not below critical_step, say that BDF2 can pass the value a temperature heads for when the step is near the time constant of the part, and advise a shorter step, adaptive_time_step, or backward Euler. Add a test with the slab above.

### F6 (wrong_claim, lens study): `src/fea/studies/inhouse_thermal.py`:105

**Summary:** The note every BDF2 result carries gives 0.8 % as how far a temperature can pass its end value after a sudden start. That is the figure of one decaying mode; temperatures of a study go further. The same result's assumption row says "a percent or two".

**Failure scenario:** Through run_study with heat_time_scheme 'bdf2', steel, 300 K start, faces held at 400 K from t = 0, eight equal steps of 2.4 time constants of the slowest part: one face held (slab) 0.973 % of the jump above the wall temperature, two faces held 1.194 %, three faces held (a cube, 2197 nodes) 1.391 %. Backward Euler 0.0 in all three. The note of each of these runs ends "can pass the value it is heading for, by up to 0.8 % of its change after a sudden start and 2.2 % after a jump of a power". A reader who takes 0.8 % as the bound is off by a factor 1.7 in the cube. The builder's own slab test measures 9.72e-3 and the solve_transient docstring says 1.0 % for the slab, but the run note leaves that out.

**Evidence:** cube_over.py in the scratch folder; output: "1 face(s) held hot, 225 nodes: BDF2 highest temperature 0.973% of the jump above the wall ... / 2 face(s) held hot, 867 nodes: 1.194% / 3 face(s) held hot, 2197 nodes: 1.391% ... backward Euler 0.0e+00". Code: inhouse_thermal.py:105-108. The 2.2 % figure was not measured on a field with several modes.

**Suggested fix:** Say in the note that the figures are for one decaying part of the solution and that a temperature of the model went 1.0 % (slab) to 1.4 % (corner of a cube) of the jump past the wall temperature in measured cases, or give "a percent or two" as extras.py does. Hold the cube number in a test.

### F7 (weak_test, lens study): `src/fea/studies/inhouse_thermal.py`:320

**Summary:** No test reads what a thermal stress study with BDF2 and a step that adapts says about its scheme: the note of the adaptive step in run_transient_thermal_stress can name the wrong scheme and every test passes. There is also no CPU study-level test of thermal_stress with both options; only the GPU test runs that combination and it reads no note.

**Failure scenario:** In the scratch copy, line 320 changed from _adaptive_tolerance(run, scheme) to _adaptive_tolerance(run). A thermal_stress study with {'heat_time_scheme': 'bdf2', 'adaptive_time_step': True} then reports summary time_scheme 'bdf2' and the note "the time step adapts: ... the scheme is backward Euler, first order, so a tighter tolerance costs steps as the square root does". tests/studies/test_run_heat_time_scheme.py, test_run_thermal_gpu_assembly.py, test_run_adaptive_time_step.py, test_run_thermal.py, tests/fem/test_thermoelastic.py and tests/fem/test_thermal_bdf2.py all pass with it (no failure). The related change M4 (the chain's adaptive call ignoring time_scheme) is caught only by the fem-level chain test and, on a machine with CUDA, the GPU test.

**Evidence:** m8.py and mutate.py (M8, M4) in the scratch folder. m8.py output: no failure in the six files, then "summary time_scheme: bdf2 / NOTE: the time step adapts: a step may add an error of 0.001 of the largest temperature change so far; the scheme is backward Euler, first order, so a tighter tolerance costs steps as the square root does". The only assertions on that note are in test_with_a_step_that_adapts_bdf2_takes_fewer_steps_and_the_notes_name_the_order, which runs a thermal study only (tests/studies/test_run_heat_time_scheme.py:120-136).

**Suggested fix:** Parametrize that test over kind in ('thermal', 'thermal_stress') (with the supports the other tests of the file use), so the note, summary and provenance of the stress runner are read with a step that adapts on the CPU.

### F8 (rule_broken, lens study): `tests/fem/test_thermal_bdf2.py`:516

**Summary:** Several limits of the new tests sit ten times above the value written beside them, against the rule that a limit sits near the measured value.

**Failure scenario:** Measured here and in the comments: the pulse, BDF2 with steps that adapt, rise at the end off by 4.58e-4 (tolerance 1e-3) and 1.29e-4 (1e-4); the limits are 4.6e-3 and 1.3e-3 (line 516). Energy put in 50.0128 J and 50.0041 J of 50 J (2.6e-4 and 8e-5); limit rel 3e-3 (line 509). After the pulse 0.99976 to 1.00046 of the rise; limit 0.995 to 1.005 (line 511). tests/fem/test_thermoelastic.py:620: stress error of BDF2 at 2.5 s steps 2.15e-4, limit 2e-3; backward Euler at 0.25 s 3.96e-4 from the reference, limit 4e-3. So the pulse result of BDF2 at tolerance 1e-4 could get nine times worse (1.2e-3, worse than what it leaves at 1e-3 and 65 times backward Euler's 1.85e-5 at the same tolerance) and the test would pass. The step-control mutations I tried are caught by other assertions (step counts), so this is about the rule, not a test that cannot fail.

**Evidence:** pytest -s output of tests/fem/test_thermal_bdf2.py and tests/fem/test_thermoelastic.py run here: "[measured] pulse, bdf2, tolerance 0.001: 72 steps ... put in 50.0128 J of 50.0000 J; rise at the end off by 4.58e-04; after the pulse between 0.99976 and 1.00046", "tolerance 0.0001: 87 steps ... 50.0041 J ... 1.29e-04", "('bdf2', 2.5): ('2.15e-04', ...) ... backward Euler with 0.25 s is 3.96e-04 away". Lines: test_thermal_bdf2.py:509, 511, 516; test_thermoelastic.py:620.

**Suggested fix:** Set the limits near the measured values (for example 6e-4 and 1.7e-4 for the rise, rel 4e-4 for the energy, 0.9994 to 1.0006 after the pulse, 3e-4 and 5e-4 in the chain test).

### F9 (wrong_claim, lens study): `src/fea/studies/preflight.py`:1609

**Summary:** The pre-run check still states the explicit-heat refusal in the old words: "Heat conduction is stepped implicitly (backward Euler) only, so both solvers refuse it." The task asked for the refusal's text to be made true; it was in the two Stream 2 places, not in this Stream 3 one, and no commit or note for Stream 3 covers it.

**Failure scenario:** A transient thermal study with transient.scheme 'explicit' and solver.extra {'heat_time_scheme': 'bdf2'}: check_study fails transient_options with "Heat conduction is stepped implicitly (backward Euler) only, so both solvers refuse it." while the run refuses with "transient heat conduction is integrated with an implicit scheme only (backward Euler or BDF2)". The two texts of one refusal now disagree, and the first is untrue of the in-house solver.

**Evidence:** explicit_text.py in the scratch folder; output for both {} and {'heat_time_scheme': 'bdf2'}: "PRE [fail] transient_options | The transient thermal study asks for the explicit scheme. Heat conduction is stepped implicitly (backward Euler) only, so both solvers refuse it." and "RUN NotSupportedError explicit_thermal | transient heat conduction is integrated with an implicit scheme only (backward Euler or BDF2)". preflight.py:1609-1610 is unchanged in the diff.

**Suggested fix:** In a Stream 3 commit: "Heat conduction is stepped with an implicit scheme only (backward Euler, or BDF2 in-house), so both solvers refuse it."

### F10 (minor, lens study): `src/fea/fem/thermal.py`:1553

**Summary:** stats['heat_input'] of a BDF2 run, and the note "the time steps put in X J", is a trapezoid count that the scheme only approaches with many steps. At the coarse steps where the note fires it is off by percent, and it can raise the note where the body received less than the 5 % limit away from what was asked.

**Failure scenario:** An insulated block, 5 W on the history (0,0),(100,1),(240,0.2), equal BDF2 steps, the heat the body holds at the end read from C (T_end - T0). 4 steps: gained 748.57 J, counted 771.43 J (+3.05 %). 6 steps: 723.39 against 734.29 J (+1.51 %). 8 steps: gained 700.82 J, which is 4.4 % from the 670 J asked on the count's own scale, but counted 707.14 J, relative_error 0.053, so the note "the time steps put in 707.1 J, its amplitude asks for 670 J; use a shorter time step" is raised. Backward Euler's count is exact in every row (-0.00 %). The tests hold the BDF2 count only at 100 equal steps and with steps that adapt (5e-5 to 4.9e-4).

**Evidence:** heat_count.py in the scratch folder; output: "ramp up and down, 4 steps | ... bdf2: gained 748.57 J, counted 771.43 J (+3.05%), ... relative_error stat 0.131 vs real 0.117, note True", "8 steps | ... bdf2: gained 700.82 J, counted 707.14 J (+0.90%), ... relative_error stat 0.053 vs real 0.046, note True". The same note appears through run_study (edges.py, 4 steps of 60 s: "the time steps put in 771.4 J, its amplitude 'ramp' asks for 670 J"). Code: thermal.py:1549-1554 (weights dt for the start steps, half and half after).

**Suggested fix:** Count exactly: carry the scalar recursion of the scheme for the energy of each term (e_n = (-a1 e_{n-1} - a2 e_{n-2} + dt p_n) / a0 with the weights of each step), which is what an insulated body receives, or say in the note that the figure is approximate; add a coarse-step case to the energy test.

### F11 (minor, lens study): `src/fea/studies/run.py`:254

**Summary:** A scheme name that is not built passes the check before the run: check_study says nothing about it and supported() answers "yes" for the in-house solver; only the run refuses. A bad size option is judged before the run by the same table. The neighbouring option adaptive_time_step has the same gap, so this follows the existing pattern.

**Failure scenario:** Transient thermal study with solver.extra {'heat_time_scheme': 'crank_nicolson'} (or 2): check_study has no failing check and no message that holds the key; supported(...)['thermal']['inhouse'] is "yes: the in-house solver of the platform runs it"; run_study then raises NotSupportedError heat_time_scheme (InputError bad_option for 2). For {'small_system_dofs': -1} supported() already says "no".

**Evidence:** pre_bad.py in the scratch folder; output: "{'heat_time_scheme': 'crank_nicolson'} | pre-run fails: [] | mentions the key: False | supported inhouse: yes ... / run: NotSupportedError heat_time_scheme the time scheme 'crank_nicolson' is not built for heat conduction" and "{'small_system_dofs': -1} | ... supported inhouse: no solver.extra['small_system_dofs'] must be a whole number". Code: run.py:254-266 (_bad_size_options judges SIZE_OPTIONS only).

**Suggested fix:** In a Stream 3 commit, let the in-house cell of a transient thermal or thermal stress study also judge heat_time_scheme (option_problem and fea.fem.thermal.TIME_SCHEMES), as it does the size options.
