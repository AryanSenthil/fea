# Re-check of stream-2/event-internal-forces-plastic at a2dbb35: what is still open

Three of the four first-review findings are cured; the time loop is bit for bit the base's (3420 of 3420 arrays, identical PTX) and no slower. Open points, numbered P0 to P4:

## P0 (the one that matters): the new check of a state refuses states that internal_forces itself hands back

STILL WRONG: The check refuses states that internal_forces itself hands back, for material with no strain (or almost none) that was turned in the call. File src/fea/explicit/solver.py:951-953 (`allowed = ... + SHAPE_ROUNDING * rounding`; `return ~positive | (np.abs(volume) > allowed)`), SHAPE_ROUNDING at line 81.

Smallest case, default double precision: bar box_mesh((0.02, 0.005, 0.005), (2, 2, 2)), steel, j2, displacement = a rigid turn by 29 degrees about (1, 2, -0.5). Call 1 returns (largest force 3.2e-9 N, plastic strain 0). Call 2 from that state, with the same displacement or with the turned bar stretched by 1 %, raises InputError: 'no material holds at 1 of 192 integration points ... its determinant less one is 4.62e-33 (taken up to 2.07e-36)'. In float32 at 22 degrees: 8 of 192 points, 2.66e-15 (taken up to 2.66e-20).

How often: whole degrees 1 to 180 about that axis, the second call is refused at 12 angles in double (29, 40, 93, 97, 100, 107, 114, 130, 132, 145, 168, 178) and 16 in single. Random turns in single: 29 to 57 of 300 per mesh. Two bars sharing no node, one stretched past yield and the other unstrained, turned and moved in call 1: refused at 3 of 36 angles in single (40, 130, 160). With a stretch besides the turn: single is refused up to a strain of 1e-7 (20 kPa in steel; 7 to 15 of 180 angles), 1 of 180 at 1e-6, none from 3e-6; double up to 1e-15 (7 to 8 of 180), none from 1e-14. Without a turn: none of 60.

Cause: at those points the trial tensor is rounding dust with equal diagonal numbers (1.5e-8 in single). kernels.py:460-461 rounds trace/3 by half an ulp, so all three diagonal numbers of the stored shape carry the same error: shape (1.3554e-15 three times; shears 1.49e-8, 2.24e-8, -2.61e-8) has det - 1 = 2.66e-15. The allowance scales with the stored numbers of that point and has no floor, so it is 1.37e-20.

Texts this contradicts: solver.py:77-80 ('ten times what the states that the kernel hands back in single precision need ... 2.2e-7 at most'; the double figure there, 7.3e-16, is 7.8e-16 at HEAD) and tests/explicit/test_internal_forces_plastic.py:718 ('The check of a state takes what the kernel itself hands back, in either precision'). No test passes the state of an unstrained turned body to a further call.

WHAT THE SKEPTIC DID: The original defect is gone and the check sits at the entry (solver.py:921-953 `_shape_faults`, called from `_plastic_start` at 981). Reviewer's edges.py re-run on HEAD: '+0.2 I (volume 1.73)' and '-2 I' are both refused with InputError (before: taken, forces 1.26 % off, largest force 5787 N against 3596 N). Fix agent's refusal_numbers.py re-run: deviator alone 5.62e-6, trace off by 1e-5 gives 8.22e-8, both refused where 1.09e-8 is taken; trace off by 1e-7 gives 8.22e-10, taken, forces within 2.0e-11. Its shape_rounding.py re-run: rounding share 1.6e-7 at steel strains and 2.21e-7 at most in single, as the comment says; in double 7.83e-16 at HEAD (the comment's 7.3e-16 is the value at 3041ae5: 7.34e-16). Formula read against the algebra: Sylvester minors, det - 1 from the invariants and det = 1 + t^3 - t det(d) are right; the stretch-of-two figures (smallest eigenvalue 0.0293 at 2.05, -0.0949 at 2.1) reproduce.

Then I looked for states the kernel itself makes that the next call refuses. probe_states.py, 400 random walks (1018 calls): 5 walks stopped with 'no material holds'. Narrowed down with probe_turn_scan.py, probe_turn_round.py, probe_turn_strain.py, probe_dust.py and the smallest case repro_refused_own_state.py (command: source ifp_b1/env.sh; "$PY" ifp_b1/repro_refused_own_state.py "$WT"). Result under still_wrong. The same script on the reviewed commit 9bacae2 (scratch tree ifp_b1/reviewed) takes every one of these walks; on 3041ae5 (ifp_b1/old) it refuses them, so the check brought it.

TEST: The original defect is held by tests/explicit/test_internal_forces_plastic.py::test_a_state_that_no_material_holds_is_refused. Checked that it can fail with mutations of solver.py in scratch copies (ifp_b1/mutate.py): no volume check gives 'a state with a volume of 1.73 was taken'; no positive-definite check gives 'inside out at unit volume was taken'; SHAPE_ROUNDING times 100 gives 'a trace off by 1e-5 of the largest number was taken'; the check switched off fails too. ::test_the_states_of_the_kernel_are_taken_and_so_is_one_at_exactly_unit_volume fails with SHAPE_ROUNDING divided by 100 (float32) and with the series allowance taken out (both precisions). No test holds the false refusal described under still_wrong: none exists for it.

## P1 and P2: leftovers in the texts of the single-precision turn (from the skeptic of finding 0, judged cured)

Leftovers in the text the cure wrote, small and not the finding itself:
1. tests/explicit/test_internal_forces_plastic.py:364 says 'cubes lose a fifth of it'. Measured (probe_fifth.py): cubes lose 0.13 of the bar's figure for forces, 0.66 for stress, 0.70 for what the state holds, 0.92 for plastic strain. No measure gives a fifth, and it does not match the docstring it points to (0.04 % against 0.29 %, 0.07 % against 0.11 %).
2. The loss now grows with the aspect of the cell, about in proportion: 16:1 gives 1.29 % forces / 0.49 % stress, 64:1 gives 6.2 % / 3.3 %, 256:1 gives 20.7 % / 5.2 %, a flat 64:1 cell 3.8 % / 0.66 %. The docstring says 'by the shape of the element' and gives only cubes and 4:1, so it is not wrong, but a reader with slender elements meets the 6 % of the original finding again.
3. 'however far' holds to 1e4 m (2.90e-3); at 1e6 m it is 3.47e-3 and at 1e8 m 3.05e-2, where double precision itself gives 3.09e-2.

## P3 (wrong_claim): tests/explicit/test_internal_forces_plastic.py:364

SUMMARY: The comment above the turn limits says "cubes lose a fifth of it" (of what elements four times as long as wide lose in a single-precision turn). No measured quantity is a fifth: cubes lose about an eighth of the force error and about two thirds of the stress error.

FAILURE SCENARIO: Yielded steel turned by 137 degrees in one float32 call. Elements 4:1 (the test bar, 48 tets): forces 2.898e-3, stress 1.096e-3, elastic shape 8.744e-4, plastic strain added 5.718e-7. Cubes (48 tets and 384,000 tets, identical): forces 3.706e-4, stress 7.190e-4, elastic shape 6.121e-4, plastic strain added 5.253e-7. Ratios cube over 4:1 are 0.128, 0.656, 0.700 and 0.919; none is 0.2. The docstring of internal_forces that the comment points to gives 0.29 % / 0.11 % against 0.04 % / 0.07 %, which is also not a fifth.

EVIDENCE: Lines 363-365: "... so neither a move of the body nor the number of its elements enters, only their shape (these are four times as long as wide; cubes lose a fifth of it, see ``internal_forces``)." Run: <scratch>/recheck/ifp_kern/turn_figs.py on the branch source; output in <scratch>/recheck/ifp_kern/out/figs_head.txt (rows bar_2x2x2, cube_2 and cube_40, float32).

SUGGESTED FIX: State the measured figures ("cubes lose an eighth of it in the forces and two thirds in the stress"), or drop the fraction and leave the reference to the internal_forces docstring, which has the right numbers.

## P4 (minor): src/fea/explicit/kernels.py:603

SUMMARY: The four `wide` kernels are defined eagerly inside kernels('float32'), so every single-precision process pays for defining them, although only internal_forces with a j2 body ever launches one. They are not compiled unless used; the cost is the Python-side definition only.

FAILURE SCENARIO: First call of fea.explicit.kernels.kernels('float32') in a process, three alternating processes each: base a549eff 0.127, 0.120, 0.123 s; branch 0.171, 0.170, 0.160 s. That is about 0.044 s (36 %) more, once per process, for every float32 event run (float32 is run_explicit's default). kernels('float64'), where no wide kernel is built, is unchanged: 0.097, 0.087, 0.086 s against 0.097, 0.090, 0.090 s. For scale, the setup of the 50,400-element timing run was 0.65 s.

EVIDENCE: kernels.py:603-604: `wide_kernels = {(heat, peak): element_kernels[heat, False, peak] if S is wp.float64 else element_kernel(heat, False, peak, True) for heat in (False, True) for peak in (False, True)}`, evaluated in the body of the build_once function. Run: <scratch>/recheck/ifp_kern/define_time.py (prints the definition time and the module count: 18 fea_explicit modules on base, 22 on branch, 4 of them wide).

SUGGESTED FIX: Build a wide kernel on first use, for example a cached function wide_kernel(heat, peak) on the namespace that material_step calls, so that a run defines none.

## What the fresh reviewer checked and found sound (for orientation)

Scope: the element-kernel change (kernels.py, solver.py) at a2dbb35 against base a549eff, and what it does to event runs. Nothing in any repository or worktree was changed (worktree still clean at a2dbb35). Scripts and outputs: <scratch>/recheck/ifp_kern/ (outputs in its out/ folder).

FOUND SOUND

1. Bit for bit (runs.py, compare.py). 58 runs through run_explicit on base and on branch: 3420 of 3420 arrays equal with np.array_equal (every stored step's node and integration-point fields, all energy series, peak stress, contact histories, body energies, step counts and step sizes).
- Cases: bar on a rigid wall (linear, neo_hookean, svk); plastic bar on a wall (perfectly plastic and with a hardening curve, plastic strain up to 1.7); two bars in contact through a SurfacePair (j2 on linear, j2 on j2, neo-Hookean pair); a pulled bar with stiffness damping, peak off, thermal strain and their combinations for j2, neo_hookean and linear. Each in float32 and float64.
- This covers 7 of the 8 plain variants per precision; heat + damping + no peak was not run.
- A second branch run gave the same bits, so the runs are deterministic.
- Warp's CPU device (cpu_runs.py; j2 and neo_hookean, both precisions): 152 of 152 arrays equal.

2. Generated code. The CUDA source of all 14 plain modules used is statement for statement the base's once temporaries are renumbered. The only addition is 10 unused `const bool var_N = false;` declarations per kernel (one per pass of the unrolled node loop), which is what the existing heat/damp/peak static branches already leave. The compiled PTX of all 14 is identical after normalising the hashed symbol names (0 differing lines of 9396 to 16248). So the plain variant has no run-time branch on `wide`, no added float64 arithmetic, no new array and no new cast.

3. Speed (time_run.py; 50,400 elements, 2000 fixed steps, float32, a 200-step warm-up in each process, base and branch alternating). No difference clear of the spread, and with identical PTX none is possible from the kernel. The card was at 100 % utilisation from other work throughout. Loop seconds:

| Round | Model | Base | Branch |
|---|---|---|---|
| 1 | neo_hookean | 3.82 3.75 4.13 3.83 4.10 4.18 (mean 3.97) | 4.12 4.10 4.06 4.30 4.38 3.13 (mean 4.02) |
| 1 | j2 | 3.86 2.77 4.34 4.37 4.46 3.95 (mean 3.96) | 3.28 3.54 4.42 4.19 4.85 4.69 (mean 4.16) |
| 2 (order reversed) | neo_hookean | 2.20 2.19 1.53 1.53 2.90 2.90 (mean 2.21) | 0.82 1.47 2.25 2.27 1.53 1.69 (mean 1.67) |
| 2 (order reversed) | j2 | 1.85 1.90 2.78 2.81 1.96 1.02 (mean 2.05) | 2.80 2.82 1.38 1.98 3.18 2.80 (mean 2.49) |

4. The `wide` variant.
- Its only use is `_Run.material_step` -> `_launch_forces(material_step=True)` (solver.py:634-635, 751), reached only from internal_forces with a j2 body. A fresh kernel cache held no `_wide` module after the 58 runs, 580 elastic evaluations and the study/verify tests.
- The generated wide float32 kernel takes `array<vec3d>` for v and calls `relative(v, n, v0)`.
- All four wide kernels (heat x peak) give the same loss near and 112 m away (wide_variants.py: forces 2.898e-3 without heat, 4.730e-4 with, at both distances).
- Elastic internal_forces and pressure_forces (elastic_dump.py): 580 of 580 arrays equal to base. Three models, both precisions, three strain sizes, a displacement 112 m away, heat, velocity, stiffness damping, peak off, no bulk viscosity, two bodies.

5. Refusals.
- The only caller in src/fea is study.py:715 -> run_explicit with plan.dtype, which is 'float32' or 'float64' (study_plan.py:180, 599) and was already checked there. Nothing in src calls internal_forces, pressure_forces or moment_forces. No test passes another spelling except the new refusal tests.
- The non-finite refusal is on the j2 path only, which base refused altogether.
- tests/verify/test_impact_cases.py -k quick: 3 passed. tests/studies/test_assumptions_run.py, tests/studies/test_settings_used_or_said.py, tests/verify/test_history_readings.py and tests/results/test_dynamic_results.py: 136 passed. tests/explicit/test_internal_forces_plastic.py, test_explicit_kernels.py and test_explicit_plasticity.py: 64 passed.

6. The tests can fail (scratch copies).
- mutA (material_step launches the plain kernel): 3 fail, the far and long float32 turn tests and the two-bar test (forces 5.89 against a limit of 0.029).
- mutB (no `_check_dtype` in `_Run`, no finite check of the call's displacement): 4 fail, one in each of the four test files.
- mutE (viscous settings left on in the step): 16 fail.

7. Figures in docstrings and comments (turn_figs.py on HEAD, on the tree at 3041ae5 and on mutA).
- HEAD, float32: elements 4:1 give forces 2.898e-3, stress 1.096e-3, plastic strain added 5.72e-7, identical with 48 and 9600 elements, near and at 112 m. Cubes give 3.706e-4 and 7.190e-4 with 48 and with 384,000 elements. The 1600x1x1 bar gives 2.254e-4 and 4.369e-4.
- HEAD, float64: 1.0e-11 to 1.3e-11 on the 2 cm bar, 6.27e-9 on the 4 m bar.
- Before the fix (3041ae5): 3.726e-3 with 2 elements along, 43.2 % with 400 (stress 6.3 %, plastic strain 7.5e-5), 6.06 % and 4.14 % with 1600.
- Nothing taken off (mutA): 5.89 times at 112 m, 89.7 % on the long bar.
- These match kernels.py:317-319, solver.py:733-738, the internal_forces docstring and the test comments, except the one in the findings.
- A copy of the plastic test file that records every check (out/probe.tsv, 633 checks): each limit is 9.4 to 10.5 times the worst value over the tests that share it, or 2 times or 7.8 to 8.8 times where the comment says so.

8. The docstring claim that reading the velocity at the nodes in single precision "costs the small steps of a run nothing" (loop_precision.py, plus mutC with the wide kernel in the time loop). Float32 runs of a plastic bar against float64, largest stress difference over the yield stress:

| Case | Plain kernel (branch) | Wide kernel in the loop (mutC) |
|---|---|---|
| Pulled, at rest | 3.4e-6 | 4.0e-6 |
| Pulled, flying 300 m/s | 2.3e-5 | 3.7e-6 |
| Pulled, flying 300 m/s, spinning 2000 rad/s | 1.3e-4 | 1.7e-4 |
| Quiet, flying 300 m/s, spinning 200 rad/s, 12,187 steps | 2.2e-4 | 2.6e-4 |
| Quiet, flying 1000 m/s, spinning 200 rad/s, 12,187 steps | 3.6e-4 | 1.9e-4 |
| Quiet, at rest, spinning 200 rad/s, 12,187 steps | 2.5e-4 | 2.1e-4 |

Same size either way, so the claim holds to that level.

9. Rules. The branch changes only files under src/fea/explicit and tests/explicit. No limit of an existing test was widened in the kernel commit; the single-precision turn limits were tightened to the new values.

NOT CHECKED
- The whole tests/explicit folder and the whole suite were not run.
- The arithmetic of `_shape_faults` and `SHAPE_ROUNDING` was not reviewed beyond what mutB exercises.
- The plain variant heat + damping + no peak was not run.
- Timing on a quiet card was not possible.
- Compile time of the new modules was not measured.
