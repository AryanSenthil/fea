# Verification report, 2026-12-23

23 benchmark case(s) with 82 target(s), run through: inhouse:calculix, inhouse:standard, ccx. Mesh levels: coarse, medium, fine. A target outside its fail band is a miss; a solve that did not happen is 'not run' with its reason in the case's section.

## Summary

| Variant | Targets | Pass | of which warn | Miss | Not run |
| --- | --- | --- | --- | --- | --- |
| inhouse:calculix | 82 | 79 | 3 | 1 | 2 |
| inhouse:standard | 82 | 79 | 3 | 1 | 2 |
| ccx | 82 | 75 | 4 | 3 | 4 |

Counting rule: each target is counted once per variant, at the finest mesh level that variant solved; a target no level produced is 'not run'. Misses are ranked by |relative error| (for a zero reference: |error| over the largest reference of the case in the same unit).

Worst 5 misses:

| # | Case.target | Variant | Level | Value | Reference | Error | Fail band | x band |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | nafems_fv52.f4 | inhouse:standard | fine | 153.0794 | 167.89 Hz | -8.82 % | 13.4 | 1.1 |
| 2 | nafems_fv52.f4 | inhouse:calculix | fine | 153.0809 | 167.89 Hz | -8.82 % | 13.4 | 1.1 |
| 3 | nafems_fv52.f4 | ccx | fine | 153.0809 | 167.89 Hz | -8.82 % | 13.4 | 1.1 |
| 4 | patch_uniaxial.sxx_max | ccx | fine | 9.9999e+07 | 1e+08 Pa | -0.001 % | 0.01 | 1e+05 |
| 5 | patch_uniaxial.sxx_min | ccx | fine | 9.9999e+07 | 1e+08 Pa | -0.001 % | 0.01 | 1e+05 |

Every mesh level counted on its own (a coarse mesh that misses is not hidden by a finer one that passes; a level that was not solved counts as not run):

| Variant | Level | Targets | Pass | of which warn | Miss | Not run |
| --- | --- | --- | --- | --- | --- | --- |
| inhouse:calculix | coarse | 82 | 77 | 5 | 3 | 2 |
| inhouse:calculix | medium | 82 | 79 | 4 | 1 | 2 |
| inhouse:calculix | fine | 82 | 73 | 3 | 1 | 8 |
| inhouse:standard | coarse | 82 | 77 | 5 | 3 | 2 |
| inhouse:standard | medium | 82 | 79 | 4 | 1 | 2 |
| inhouse:standard | fine | 82 | 73 | 3 | 1 | 8 |
| ccx | coarse | 82 | 73 | 6 | 5 | 4 |
| ccx | medium | 82 | 75 | 5 | 3 | 4 |
| ccx | fine | 82 | 67 | 4 | 3 | 12 |

## Not run

Targets with no value at the level that counts, and why. 'Waiting' marks a case that no variant could run at any level.

| Case | Variants | Targets | Waiting | Reason |
| --- | --- | --- | --- | --- |
| end_moment_cantilever | ccx | 4 | - | refused: CalculiX cannot run this study as asked: with large deformation on, the nodal forces of a moment load would not turn with the face, so the moment would shrink as the face turns: use large_deformation = false while rotations are small |
| hertz_sphere_flat | inhouse:calculix, inhouse:standard | 2 | - | refused: a nonlinear_static study cannot run on backend 'inhouse': the in-house nonlinear solver does not cover this study: contact 0 is frictionless: the in-house nonlinear solver has no contact |

## Cases

Each variant column reads pass/miss/not run at the finest level that variant solved. 'Missed on coarser meshes' counts the targets some variant missed on a level below that one.

| Case | Type | Targets | inhouse:calculix | inhouse:standard | ccx | Worst miss | Missed on coarser meshes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| patch_uniaxial | static | 11 | 11/0/0 @ fine | 11/0/0 @ fine | 9/2/0 @ fine | patch_uniaxial.sxx_max [ccx, fine]: -0.001 %, 1e+05 x the band | coarse: 2, medium: 2 |
| cantilever_static | static | 3 | 3/0/0 @ fine | 3/0/0 @ fine | 3/0/0 @ fine | - | - |
| lame_cylinder | static | 6 | 6/0/0 @ fine | 6/0/0 @ fine | 6/0/0 @ fine | - | - |
| kirsch_plate | static | 3 | 3/0/0 @ medium | 3/0/0 @ medium | 3/0/0 @ medium | - | - |
| macneal_harder_cylinder | static | 6 | 6/0/0 @ fine | 6/0/0 @ fine | 6/0/0 @ fine | - | coarse: 3, medium: 1 |
| nafems_le1 | static | 1 | 1/0/0 @ medium | 1/0/0 @ medium | 1/0/0 @ medium | - | - |
| nafems_le1_plane_stress_3d | static | 1 | 1/0/0 @ medium | 1/0/0 @ medium | 1/0/0 @ medium | - | - |
| nafems_le10 | static | 1 | 1/0/0 @ medium | 1/0/0 @ medium | 1/0/0 @ medium | - | - |
| euler_column | buckling | 3 | 3/0/0 @ fine | 3/0/0 @ fine | 3/0/0 @ fine | - | - |
| plate_buckling_ss | buckling | 1 | 1/0/0 @ fine | 1/0/0 @ fine | 1/0/0 @ fine | - | - |
| free_free_block | modal | 2 | 2/0/0 @ fine | 2/0/0 @ fine | 2/0/0 @ fine | - | - |
| cantilever_modal | modal | 4 | 4/0/0 @ fine | 4/0/0 @ fine | 4/0/0 @ fine | - | - |
| nafems_fv32 | modal | 6 | 6/0/0 @ fine | 6/0/0 @ fine | 6/0/0 @ fine | - | - |
| nafems_fv52 | modal | 8 | 7/1/0 @ fine | 7/1/0 @ fine | 7/1/0 @ fine | nafems_fv52.f4 [inhouse:standard, fine]: -8.82 %, 1.1 x the band | - |
| slab_1d_convection | thermal | 4 | 4/0/0 @ fine | 4/0/0 @ fine | 4/0/0 @ fine | - | - |
| slab_1d_generation | thermal | 4 | 4/0/0 @ fine | 4/0/0 @ fine | 4/0/0 @ fine | - | - |
| pin_fin | thermal | 3 | 3/0/0 @ fine | 3/0/0 @ fine | 3/0/0 @ fine | - | - |
| free_expansion | static | 4 | 4/0/0 @ fine | 4/0/0 @ fine | 4/0/0 @ fine | - | - |
| restrained_bar | thermal_stress | 3 | 3/0/0 @ fine | 3/0/0 @ fine | 3/0/0 @ fine | - | - |
| nafems_le11 | thermal_stress | 1 | 1/0/0 @ fine | 1/0/0 @ fine | 1/0/0 @ fine | - | - |
| epp_thick_cylinder | nonlinear_static | 1 | 1/0/0 @ fine | 1/0/0 @ fine | 1/0/0 @ fine | - | - |
| end_moment_cantilever | nonlinear_static | 4 | 4/0/0 @ fine | 4/0/0 @ fine | 0/0/4 | - | - |
| hertz_sphere_flat | nonlinear_static | 2 | 0/0/2 | 0/0/2 | 2/0/0 @ medium | - | - |

## Run settings

- Date: 2026-12-23 (started 2026-12-23T21:36:26+00:00, finished 2026-12-23T21:36:26+00:00, 0.1668 s)
- Versions: gmsh 5.0.0, occ 8.0.1, fea 0.0.1, python 3.14.11, numpy 2.5.5, scipy 1.18.1, skfem 12.0.2, cupy 14.3.0, warp 1.20.1, nvmath 1.1.0, pyamg 5.4.1, pydantic 2.14.4, calculix 2.24 (MultiSolver edition v2.24-multisolver-0.2)
- In-house integration preset 'calculix': stiffness 4 points, geometric 4 points, mass 4 points, conductivity 4 points, capacity 4 points
- In-house integration preset 'standard': stiffness 4 points, geometric 4 points, mass 15 points, conductivity 4 points, capacity 15 points
- Threads per solve: 8; node budget per mesh: 300000; CalculiX time limit per solve: 1200 s
- Targets and tolerances read at run time from: verify/targets.yaml
- Machine: platform Windows-11-10.0.26300-SP0, python 3.14.11, cpu_count 128, threads_per_solve 8
- Wall times are indicative only: the machine was shared with other work during the run.
- The runners are called directly; they do not run the study preflight.
- The harness sets the integration preset and the thread count on each study and nothing else.
- In-house against CalculiX: CalculiX's nodal stress is its own extrapolation from the integration points, read from its .frd file (six digits), so stress cannot agree better than about 1e-5; cases that need a harness-written deck read every CalculiX field from the .frd file, so nothing there agrees better than about 1e-6.
- case patch_uniaxial: read back from an earlier run in this folder, not solved again
- case cantilever_static: read back from an earlier run in this folder, not solved again
- case lame_cylinder: read back from an earlier run in this folder, not solved again
- case kirsch_plate: read back from an earlier run in this folder, not solved again
- case macneal_harder_cylinder: read back from an earlier run in this folder, not solved again
- case nafems_le1: read back from an earlier run in this folder, not solved again
- case nafems_le1_plane_stress_3d: read back from an earlier run in this folder, not solved again
- case nafems_le10: read back from an earlier run in this folder, not solved again
- case euler_column: read back from an earlier run in this folder, not solved again
- case plate_buckling_ss: read back from an earlier run in this folder, not solved again
- case free_free_block: read back from an earlier run in this folder, not solved again
- case cantilever_modal: read back from an earlier run in this folder, not solved again
- case nafems_fv32: read back from an earlier run in this folder, not solved again
- case nafems_fv52: read back from an earlier run in this folder, not solved again
- case slab_1d_convection: read back from an earlier run in this folder, not solved again
- case slab_1d_generation: read back from an earlier run in this folder, not solved again
- case pin_fin: read back from an earlier run in this folder, not solved again
- case free_expansion: read back from an earlier run in this folder, not solved again
- case restrained_bar: read back from an earlier run in this folder, not solved again
- case nafems_le11: read back from an earlier run in this folder, not solved again
- case epp_thick_cylinder: read back from an earlier run in this folder, not solved again
- case end_moment_cantilever: read back from an earlier run in this folder, not solved again
- case hertz_sphere_flat: read back from an earlier run in this folder, not solved again

## Results by case

### patch_uniaxial: Uniaxial patch test (block in uniform tension)

static, tier T0. Source: Uniform uniaxial stress in a linear-elastic block (Hooke's law); patch-test idea of Irons, solid patch test in MacNeal and Harder (1985) (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.02 | 1066 | 513 | 0.005383 | 0.658 | meshed |
| medium | 0.01 | 1082 | 525 | 0.005341 | 0.679 | meshed |
| fine | 0.005 | 6037 | 3482 | 0.002843 | 0.704 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 0.104 | superlu | cpu | 8 |  |
| coarse | inhouse:standard | ran | 0.0995 | superlu | cpu | 8 |  |
| coarse | ccx | ran | 0.227 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| medium | inhouse:calculix | ran | 0.119 | superlu | cpu | 8 |  |
| medium | inhouse:standard | ran | 0.124 | superlu | cpu | 8 |  |
| medium | ccx | ran | 0.225 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| fine | inhouse:calculix | ran | 0.519 | cholmod | cpu | 8 | linear solver: relative residual 2.76e-13 is above tol 1.0e-13 but at the float64 rounding floor (about 5.5e-13 for this system); accepted on componentwise backward error 6.80e-16 |
| fine | inhouse:standard | ran | 0.521 | cholmod | cpu | 8 | linear solver: relative residual 2.76e-13 is above tol 1.0e-13 but at the float64 rounding floor (about 5.5e-13 for this system); accepted on componentwise backward error 6.80e-16 |
| fine | ccx | ran | 1.29 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sxx_max | 1e+08 Pa | fail 1e-08 % | coarse | 1066 | 1e+08 (+2.86e-12 %) pass | 1e+08 (+2.86e-12 %) pass | 9.9999e+07 (-0.001 %) MISS |
|  |  |  | medium | 1082 | 1e+08 (+3.5e-12 %) pass | 1e+08 (+3.5e-12 %) pass | 9.9999e+07 (-0.001 %) MISS |
|  |  |  | fine | 6037 | 1e+08 (+9.91e-12 %) pass | 1e+08 (+9.91e-12 %) pass | 9.9999e+07 (-0.001 %) MISS |
| sxx_min | 1e+08 Pa | fail 1e-08 % | coarse | 1066 | 1e+08 (-3.11e-12 %) pass | 1e+08 (-3.11e-12 %) pass | 9.9999e+07 (-0.001 %) MISS |
|  |  |  | medium | 1082 | 1e+08 (-2.8e-12 %) pass | 1e+08 (-2.8e-12 %) pass | 9.9999e+07 (-0.001 %) MISS |
|  |  |  | fine | 6037 | 1e+08 (-8.66e-12 %) pass | 1e+08 (-8.66e-12 %) pass | 9.9999e+07 (-0.001 %) MISS |
| syy_zero | 0 Pa | fail 0.01 Pa | coarse | 1066 | 2.408924e-06 (2.41e-06 abs) pass | 2.408924e-06 (2.41e-06 abs) pass | 1.87286e-06 (1.87e-06 abs) pass |
|  |  |  | medium | 1082 | 2.92088e-06 (2.92e-06 abs) pass | 2.92088e-06 (2.92e-06 abs) pass | 1.51648e-06 (1.52e-06 abs) pass |
|  |  |  | fine | 6037 | 6.876178e-06 (6.88e-06 abs) pass | 6.876178e-06 (6.88e-06 abs) pass | 4.12115e-06 (4.12e-06 abs) pass |
| szz_zero | 0 Pa | fail 0.01 Pa | coarse | 1066 | 2.718801e-06 (2.72e-06 abs) pass | 2.718801e-06 (2.72e-06 abs) pass | 1.9533e-06 (1.95e-06 abs) pass |
|  |  |  | medium | 1082 | 2.495555e-06 (2.5e-06 abs) pass | 2.495555e-06 (2.5e-06 abs) pass | 1.7942e-06 (1.79e-06 abs) pass |
|  |  |  | fine | 6037 | 4.443406e-06 (4.44e-06 abs) pass | 4.443406e-06 (4.44e-06 abs) pass | 4.51167e-06 (4.51e-06 abs) pass |
| sxy_zero | 0 Pa | fail 0.01 Pa | coarse | 1066 | 1.646997e-06 (1.65e-06 abs) pass | 1.646997e-06 (1.65e-06 abs) pass | 1.9382e-06 (1.94e-06 abs) pass |
|  |  |  | medium | 1082 | 1.288987e-06 (1.29e-06 abs) pass | 1.288987e-06 (1.29e-06 abs) pass | 2.39073e-06 (2.39e-06 abs) pass |
|  |  |  | fine | 6037 | 4.205888e-06 (4.21e-06 abs) pass | 4.205888e-06 (4.21e-06 abs) pass | 3.26277e-06 (3.26e-06 abs) pass |
| syz_zero | 0 Pa | fail 0.01 Pa | coarse | 1066 | 9.028897e-07 (9.03e-07 abs) pass | 9.028897e-07 (9.03e-07 abs) pass | 6.85228e-07 (6.85e-07 abs) pass |
|  |  |  | medium | 1082 | 9.264147e-07 (9.26e-07 abs) pass | 9.264147e-07 (9.26e-07 abs) pass | 5.37803e-07 (5.38e-07 abs) pass |
|  |  |  | fine | 6037 | 3.052759e-06 (3.05e-06 abs) pass | 3.052759e-06 (3.05e-06 abs) pass | 1.86451e-06 (1.86e-06 abs) pass |
| szx_zero | 0 Pa | fail 0.01 Pa | coarse | 1066 | 2.189697e-06 (2.19e-06 abs) pass | 2.189697e-06 (2.19e-06 abs) pass | 1.22485e-06 (1.22e-06 abs) pass |
|  |  |  | medium | 1082 | 1.579192e-06 (1.58e-06 abs) pass | 1.579192e-06 (1.58e-06 abs) pass | 1.56688e-06 (1.57e-06 abs) pass |
|  |  |  | fine | 6037 | 5.461902e-06 (5.46e-06 abs) pass | 5.461902e-06 (5.46e-06 abs) pass | 2.72004e-06 (2.72e-06 abs) pass |
| ux_corner | 4.761905e-05 m | fail 1e-08 % | coarse | 1066 | 4.761905e-05 (+6.26e-13 %) pass | 4.761905e-05 (+6.26e-13 %) pass | 4.761905e-05 (-1e-10 %) pass |
|  |  |  | medium | 1082 | 4.761905e-05 (+1.32e-12 %) pass | 4.761905e-05 (+1.32e-12 %) pass | 4.761905e-05 (-1e-10 %) pass |
|  |  |  | fine | 6037 | 4.761905e-05 (+1.14e-13 %) pass | 4.761905e-05 (+1.14e-13 %) pass | 4.761905e-05 (-1e-10 %) pass |
| uy_corner | -5.714286e-06 m | fail 1e-08 % | coarse | 1066 | -5.714286e-06 (+2.52e-13 %) pass | -5.714286e-06 (+2.52e-13 %) pass | -5.714286e-06 (-2.5e-10 %) pass |
|  |  |  | medium | 1082 | -5.714286e-06 (+4.45e-14 %) pass | -5.714286e-06 (+4.45e-14 %) pass | -5.714286e-06 (-2.5e-10 %) pass |
|  |  |  | fine | 6037 | -5.714286e-06 (-3.1e-12 %) pass | -5.714286e-06 (-3.1e-12 %) pass | -5.714286e-06 (-2.5e-10 %) pass |
| uz_corner | -2.857143e-06 m | fail 1e-08 % | coarse | 1066 | -2.857143e-06 (-3.47e-12 %) pass | -2.857143e-06 (-3.47e-12 %) pass | -2.857143e-06 (+1.5e-09 %) pass |
|  |  |  | medium | 1082 | -2.857143e-06 (-8.89e-13 %) pass | -2.857143e-06 (-8.89e-13 %) pass | -2.857143e-06 (+1.5e-09 %) pass |
|  |  |  | fine | 6037 | -2.857143e-06 (-3.5e-12 %) pass | -2.857143e-06 (-3.5e-12 %) pass | -2.857143e-06 (+1.5e-09 %) pass |
| reaction_x | -80000 N | fail 1e-08 % | coarse | 1066 | -80000 (-7.09e-13 %) pass | -80000 (-7.09e-13 %) pass | -80000 (-2.5e-10 %) pass |
|  |  |  | medium | 1082 | -80000 (-1.98e-12 %) pass | -80000 (-1.98e-12 %) pass | -80000 (-5.25e-10 %) pass |
|  |  |  | fine | 6037 | -80000 (+1.27e-12 %) pass | -80000 (+1.27e-12 %) pass | -80000 (+5e-11 %) pass |

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sxx_max | ccx | coarse > fine | -8.33e-16 | - | 2 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| sxx_min | ccx | coarse > fine | -8.33e-16 | - | 2 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |

No convergence order for:
- reaction_x [ccx], reaction_x [inhouse:calculix], reaction_x [inhouse:standard], sxx_max [inhouse:calculix], sxx_max [inhouse:standard], sxx_min [inhouse:calculix], sxx_min [inhouse:standard], ux_corner [ccx], ux_corner [inhouse:calculix], ux_corner [inhouse:standard], uy_corner [ccx], uy_corner [...: the value is at round-off on every level: there is no order to measure; two distinct meshes: the asymptotic range cannot be judged
- sxy_zero [ccx], sxy_zero [inhouse:calculix], sxy_zero [inhouse:standard], syy_zero [ccx], syy_zero [inhouse:calculix], syy_zero [inhouse:standard], syz_zero [ccx], syz_zero [inhouse:calculix], syz_zero [inhouse:standard], szx_zero [ccx], szx_zero [inhouse:calculix], szx_zero [inhouse:standard], s...: the value is zero within the target's tightest band on every level: no order to measure; two distinct meshes: the asymptotic range cannot be judged

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | displacement | stress | Worst target | Note |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 1066 | 1.05e-11 | 1e-05 | 1e-05 |  |
| coarse | inhouse:standard | 1066 | 1.05e-11 | 1e-05 | 1e-05 |  |
| medium | inhouse:calculix | 1082 | 1.04e-11 | 1e-05 | 1e-05 |  |
| medium | inhouse:standard | 1082 | 1.04e-11 | 1e-05 | 1e-05 |  |
| fine | inhouse:calculix | 6037 | 1.05e-11 | 1e-05 | 1e-05 |  |
| fine | inhouse:standard | 6037 | 1.05e-11 | 1e-05 | 1e-05 |  |

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a static study (stiffness 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces
- convergence: level(s) medium left out, their mesh is the same size as a coarser level's (size ratio below 1.1)

Caveats from the case's builder:
- The tolerance is round-off: run the linear solve in FP64 to a residual near 1e-13 (the mixed-precision path stops at 1e-10 and may not reach 1e-10 in stress).
- Curved TET10 is irrelevant here (all faces are flat), but a mesher that moves mid-side nodes off straight edges would break the patch test.

### cantilever_static: Cantilever bar with a tip load (beam theory)

static, tier T0. Source: Euler-Bernoulli beam theory (any strength-of-materials text, e.g. Timoshenko, Strength of Materials) (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.01 | 8006 | 4009 | 0.005309 | 0.749 | meshed |
| medium | 0.005 | 44123 | 25398 | 0.002869 | 1.25 | meshed |
| fine | 0.0025 | 259252 | 166837 | 0.001532 | 3.8 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 1.51 | cholmod | cpu | 8 | linear solver: relative residual 1.81e-08 is above tol 1.0e-10 but at the float64 rounding floor (about 4.1e-08 for this system); accepted on componentwise backward error 4.20e-16 |
| coarse | inhouse:standard | ran | 0.486 | cholmod | cpu | 8 | linear solver: relative residual 1.81e-08 is above tol 1.0e-10 but at the float64 rounding floor (about 4.1e-08 for this system); accepted on componentwise backward error 4.20e-16 |
| coarse | ccx | ran | 1.2 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| medium | inhouse:calculix | ran | 2.07 | cudss | cuda:1 | 8 | linear solver: stopped at the float64 round-off floor: //b-Ax/////b// = 4.8e-08 is above tol = 1e-11; backward error 1.0e-16 normwise, 4.8e-16 componentwise, which is what a float64 direct solve gives; linear solver: cudss: its own loop aims at 0.1 times tol; linear solver: relative residual 4.77... |
| medium | inhouse:standard | ran | 2.09 | cudss | cuda:1 | 8 | linear solver: stopped at the float64 round-off floor: //b-Ax/////b// = 4.7e-08 is above tol = 1e-11; backward error 8.3e-17 normwise, 4.5e-16 componentwise, which is what a float64 direct solve gives; linear solver: cudss: its own loop aims at 0.1 times tol; linear solver: relative residual 4.71... |
| medium | ccx | ran | 8.53 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| fine | inhouse:calculix | ran | 10.5 | cudss | cuda:1 | 8 | linear solver: stopped at the float64 round-off floor: //b-Ax/////b// = 1.5e-07 is above tol = 1e-11; backward error 1.1e-16 normwise, 1.4e-15 componentwise, which is what a float64 direct solve gives; linear solver: cudss: its own loop aims at 0.1 times tol; linear solver: relative residual 1.46... |
| fine | inhouse:standard | ran | 10.3 | cudss | cuda:1 | 8 | linear solver: stopped at the float64 round-off floor: //b-Ax/////b// = 1.5e-07 is above tol = 1e-11; backward error 1.5e-16 normwise, 1.7e-15 componentwise, which is what a float64 direct solve gives; linear solver: cudss: its own loop aims at 0.1 times tol; linear solver: relative residual 1.46... |
| fine | ccx | ran | 64.3 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is binary |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tip_uz | -0.007938984 m | warn 1 %, fail 2 % | coarse | 8006 | -0.007918681 (+0.256 %) pass | -0.007918681 (+0.256 %) pass | -0.007918681 (+0.256 %) pass |
|  |  |  | medium | 44123 | -0.007921759 (+0.217 %) pass | -0.007921759 (+0.217 %) pass | -0.007921759 (+0.217 %) pass |
|  |  |  | fine | 259252 | -0.007922874 (+0.203 %) pass | -0.007922874 (+0.203 %) pass | -0.007922874 (+0.203 %) pass |
| sxx_mid_top | 2.5e+07 Pa | warn 5 %, fail 10 % | coarse | 8006 | 2.497249e+07 (-0.11 %) pass | 2.497249e+07 (-0.11 %) pass | 2.49724e+07 (-0.11 %) pass |
|  |  |  | medium | 44123 | 2.500111e+07 (+0.00444 %) pass | 2.500111e+07 (+0.00444 %) pass | 2.500091e+07 (+0.00365 %) pass |
|  |  |  | fine | 259252 | 2.499963e+07 (-0.00148 %) pass | 2.499963e+07 (-0.00148 %) pass | 2.49994e+07 (-0.00241 %) pass |
| root_reaction_z | 100 N | fail 0.1 % | coarse | 8006 | 100 (+4.04e-07 %) pass | 100 (+4.04e-07 %) pass | 100 (-1.91e-07 %) pass |
|  |  |  | medium | 44123 | 100 (+3.52e-07 %) pass | 100 (+1.9e-07 %) pass | 100 (-1.15e-07 %) pass |
|  |  |  | fine | 259252 | 100 (-1.31e-07 %) pass | 100 (-1.47e-07 %) pass | 100 (-1.53e-07 %) pass |

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tip_uz | inhouse:calculix | coarse > medium > fine | 0.186 | 1.67 | 3 | monotone | no | -0.007923476 | +0.195 % | 0.00951 % | observed order 1.67 differs from the expected 3 |
| sxx_mid_top | inhouse:calculix | coarse > medium > fine | 3.46 | 4.81 | 2 | oscillatory | no | 2.49997e+07 | -0.00121 % | 0.000381 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| root_reaction_z | inhouse:calculix | coarse > medium > fine | 0.91 | - | - | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |
| tip_uz | inhouse:standard | coarse > medium > fine | 0.186 | 1.67 | 3 | monotone | no | -0.007923476 | +0.195 % | 0.00951 % | observed order 1.67 differs from the expected 3 |
| sxx_mid_top | inhouse:standard | coarse > medium > fine | 3.46 | 4.81 | 2 | oscillatory | no | 2.49997e+07 | -0.00121 % | 0.000381 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| root_reaction_z | inhouse:standard | coarse > medium > fine | 0.812 | - | - | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |
| tip_uz | ccx | coarse > medium > fine | 0.186 | 1.67 | 3 | monotone | no | -0.007923476 | +0.195 % | 0.00951 % | observed order 1.67 differs from the expected 3 |
| sxx_mid_top | ccx | coarse > medium > fine | 3.07 | 4.77 | 2 | oscillatory | no | 2.499947e+07 | -0.00212 % | 0.000401 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| root_reaction_z | ccx | coarse > medium > fine | 0.175 | 1.11 | - | oscillatory | no | 100 | -1.41e-07 % | 4.69e-08 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | displacement | stress | Worst target | Note |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 8006 | 4.14e-09 | 8.19e-06 | 3.55e-06 |  |
| coarse | inhouse:standard | 8006 | 4.14e-09 | 8.19e-06 | 3.55e-06 |  |
| medium | inhouse:calculix | 44123 | 3.55e-09 | 8.06e-06 | 7.86e-06 |  |
| medium | inhouse:standard | 44123 | 2.2e-09 | 8.06e-06 | 7.86e-06 |  |
| fine | inhouse:calculix | 259252 | 7.08e-10 | 7.34e-06 | 9.26e-06 |  |
| fine | inhouse:standard | 259252 | 2.28e-10 | 7.34e-06 | 9.26e-06 |  |

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a static study (stiffness 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces

Caveats from the case's builder:
- The fully fixed root face also stops Poisson contraction and warping there: a local stiffening of a few tenths of a percent (estimate), so the 3D tip deflection sits slightly below beam theory.
- Shear deformation adds only about 0.03 % at L/h = 50; it is in the target anyway.
- Stress at the root is singular at the clamped corners; the stress target is at mid-span on purpose.

### lame_cylinder: Lame thick cylinder under internal pressure (plane strain)

static, tier T0. Source: Timoshenko and Goodier, Theory of Elasticity, 3rd ed. (1970), s33 (thick cylinder) (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.025 | 934 | 427 | 0.01033 | 0.673 | meshed |
| medium | 0.0125 | 2953 | 1410 | 0.00694 | 0.781 | meshed |
| fine | 0.00625 | 17251 | 9987 | 0.003614 | 1.06 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 0.0536 | superlu | cpu | 8 |  |
| coarse | inhouse:standard | ran | 0.0458 | superlu | cpu | 8 |  |
| coarse | ccx | ran | 0.197 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| medium | inhouse:calculix | ran | 0.174 | cholmod | cpu | 8 |  |
| medium | inhouse:standard | ran | 0.17 | cholmod | cpu | 8 |  |
| medium | ccx | ran | 0.458 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| fine | inhouse:calculix | ran | 1.67 | cholmod | cpu | 8 |  |
| fine | inhouse:standard | ran | 1.65 | cholmod | cpu | 8 |  |
| fine | ccx | ran | 2.98 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ur_bore | 9.079365e-05 m | fail 1 % | coarse | 934 | 9.082823e-05 (+0.0381 %) pass | 9.08286e-05 (+0.0385 %) pass | 9.082823e-05 (+0.0381 %) pass |
|  |  |  | medium | 2953 | 9.080099e-05 (+0.00808 %) pass | 9.080102e-05 (+0.00812 %) pass | 9.080099e-05 (+0.00808 %) pass |
|  |  |  | fine | 17251 | 9.079404e-05 (+0.000425 %) pass | 9.079401e-05 (+0.000391 %) pass | 9.079404e-05 (+0.000425 %) pass |
| ur_outer | 5.777778e-05 m | fail 1 % | coarse | 934 | 5.777333e-05 (-0.0077 %) pass | 5.777333e-05 (-0.0077 %) pass | 5.777333e-05 (-0.0077 %) pass |
|  |  |  | medium | 2953 | 5.777675e-05 (-0.00177 %) pass | 5.777675e-05 (-0.00177 %) pass | 5.777675e-05 (-0.00177 %) pass |
|  |  |  | fine | 17251 | 5.777761e-05 (-0.000282 %) pass | 5.777761e-05 (-0.000282 %) pass | 5.777761e-05 (-0.000282 %) pass |
| hoop_bore | 1.666667e+08 Pa | warn 5 %, fail 10 % | coarse | 934 | 1.691705e+08 (+1.5 %) pass | 1.689607e+08 (+1.38 %) pass | 1.69169e+08 (+1.5 %) pass |
|  |  |  | medium | 2953 | 1.667812e+08 (+0.0687 %) pass | 1.668062e+08 (+0.0837 %) pass | 1.6678e+08 (+0.068 %) pass |
|  |  |  | fine | 17251 | 1.667267e+08 (+0.036 %) pass | 1.667292e+08 (+0.0375 %) pass | 1.66725e+08 (+0.035 %) pass |
| radial_bore | -1e+08 Pa | warn 5 %, fail 10 % | coarse | 934 | -9.802964e+07 (+1.97 %) pass | -9.80751e+07 (+1.92 %) pass | -9.80287e+07 (+1.97 %) pass |
|  |  |  | medium | 2953 | -9.998834e+07 (+0.0117 %) pass | -9.998385e+07 (+0.0162 %) pass | -9.99874e+07 (+0.0126 %) pass |
|  |  |  | fine | 17251 | -9.995265e+07 (+0.0474 %) pass | -9.995168e+07 (+0.0483 %) pass | -9.99517e+07 (+0.0483 %) pass |
| hoop_outer | 6.666667e+07 Pa | warn 5 %, fail 10 % | coarse | 934 | 6.67783e+07 (+0.167 %) pass | 6.67783e+07 (+0.167 %) pass | 6.67776e+07 (+0.166 %) pass |
|  |  |  | medium | 2953 | 6.66631e+07 (-0.00535 %) pass | 6.666311e+07 (-0.00534 %) pass | 6.66624e+07 (-0.0064 %) pass |
|  |  |  | fine | 17251 | 6.666644e+07 (-0.000333 %) pass | 6.666644e+07 (-0.000333 %) pass | 6.66658e+07 (-0.0013 %) pass |
| axial_mid | 2e+07 Pa | warn 5 %, fail 10 % | coarse | 934 | 1.990911e+07 (-0.454 %) pass | 1.990911e+07 (-0.454 %) pass | 1.99089e+07 (-0.455 %) pass |
|  |  |  | medium | 2953 | 1.99707e+07 (-0.146 %) pass | 1.99707e+07 (-0.146 %) pass | 1.99705e+07 (-0.147 %) pass |
|  |  |  | fine | 17251 | 2.000869e+07 (+0.0435 %) pass | 2.000869e+07 (+0.0435 %) pass | 2.00085e+07 (+0.0425 %) pass |

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ur_bore | inhouse:calculix | coarse > medium > fine | 4.3 | 3.83 | 3 | monotone | no | 9.079341e-05 | -0.00026 % | 0.000857 % | observed order 3.83 differs from the expected 3 |
| ur_outer | inhouse:calculix | coarse > medium > fine | 3.11 | 3.87 | 3 | monotone | no | 5.777769e-05 | -0.000152 % | 0.000163 % | observed order 3.87 differs from the expected 3 |
| hoop_bore | inhouse:calculix | coarse > medium > fine | 3.3 | 9.54 | 2 | monotone | no | 1.667266e+08 | +0.0359 % | 8.09e-05 % | observed order 9.54 differs from the expected 2 |
| radial_bore | inhouse:calculix | coarse > medium > fine | 2.99 | 10 | 2 | oscillatory | no | -9.99527e+07 | +0.0473 % | 6.48e-05 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| hoop_outer | inhouse:calculix | coarse > medium > fine | 5.76 | 8.82 | 2 | oscillatory | no | 6.666643e+07 | -0.000349 % | 1.99e-05 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| axial_mid | inhouse:calculix | coarse > medium > fine | 2.2 | 1.94 | 2 | monotone | yes | 2.002363e+07 | +0.118 % | 0.0933 % |  |
| ur_bore | inhouse:standard | coarse > medium > fine | 4.4 | 3.84 | 3 | monotone | no | 9.079338e-05 | -0.000298 % | 0.00086 % | observed order 3.84 differs from the expected 3 |
| ur_outer | inhouse:standard | coarse > medium > fine | 3.11 | 3.86 | 3 | monotone | no | 5.777769e-05 | -0.000152 % | 0.000163 % | observed order 3.86 differs from the expected 3 |
| hoop_bore | inhouse:standard | coarse > medium > fine | 3.21 | 8.45 | 2 | monotone | no | 1.667289e+08 | +0.0374 % | 0.000234 % | observed order 8.45 differs from the expected 2 |
| radial_bore | inhouse:standard | coarse > medium > fine | 3 | 10.2 | 2 | oscillatory | no | -9.995172e+07 | +0.0483 % | 5.13e-05 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| hoop_outer | inhouse:standard | coarse > medium > fine | 5.76 | 8.83 | 2 | oscillatory | no | 6.666643e+07 | -0.000349 % | 1.98e-05 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| axial_mid | inhouse:standard | coarse > medium > fine | 2.2 | 1.94 | 2 | monotone | yes | 2.002364e+07 | +0.118 % | 0.0934 % |  |
| ur_bore | ccx | coarse > medium > fine | 4.3 | 3.83 | 3 | monotone | no | 9.079341e-05 | -0.00026 % | 0.000857 % | observed order 3.83 differs from the expected 3 |
| ur_outer | ccx | coarse > medium > fine | 3.11 | 3.87 | 3 | monotone | no | 5.777769e-05 | -0.000152 % | 0.000163 % | observed order 3.87 differs from the expected 3 |
| hoop_bore | ccx | coarse > medium > fine | 3.33 | 9.52 | 2 | monotone | no | 1.667249e+08 | +0.0349 % | 8.26e-05 % | observed order 9.52 differs from the expected 2 |
| radial_bore | ccx | coarse > medium > fine | 2.98 | 10 | 2 | oscillatory | no | -9.995175e+07 | +0.0482 % | 6.49e-05 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| hoop_outer | ccx | coarse > medium > fine | 4.4 | 8.78 | 2 | oscillatory | no | 6.666579e+07 | -0.00132 % | 2.08e-05 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| axial_mid | ccx | coarse > medium > fine | 2.22 | 1.94 | 2 | monotone | yes | 2.002345e+07 | +0.117 % | 0.0934 % |  |

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | displacement | stress | Worst target | Note |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 934 | 5.51e-12 | 1.11e-05 | 1.05e-05 |  |
| coarse | inhouse:standard | 934 | 3.5e-05 | 0.00153 | 0.00123 |  |
| medium | inhouse:calculix | 2953 | 5.64e-12 | 1.19e-05 | 1.05e-05 |  |
| medium | inhouse:standard | 2953 | 2e-05 | 0.000415 | 0.000157 |  |
| fine | inhouse:calculix | 17251 | 5.55e-12 | 1.27e-05 | 1e-05 |  |
| fine | inhouse:standard | 17251 | 4.2e-06 | 0.000181 | 2.54e-05 |  |

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a static study (stiffness 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces

Caveats from the case's builder:
- Points sit on the y = 0 symmetry face, so radial = x and hoop = y there.
- Frictionless on both end faces is plane strain; free ends would change u_r and sigma_z but not sigma_r or sigma_t.
- SAP2000 VE 4-002 is cited as the free page that confirms the displacement formula: https://docs.csiamerica.com/manuals/sap2000/Verification/Analysis/Asolids/Problem%204-002.pdf

### kirsch_plate: Kirsch plate with a circular hole in tension (Kt = 3)

static, tier T1. Source: Timoshenko and Goodier, Theory of Elasticity, 3rd ed. (1970), s35 (Kirsch, 1898: circular hole in a plate in tension) (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.01 | 13594 | 6656 | 0.004933 | 0.86 | meshed |
| medium | 0.005 | 65731 | 36581 | 0.002796 | 1.5 | meshed |
| fine | 0.0025 | 396350 | 248887 | 0.001475 | 5.43 | over_budget: the mesh has 396350 nodes, above the harness budget of 300000 (max_nodes); it was not solved |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 0.776 | cholmod | cpu | 8 |  |
| coarse | inhouse:standard | ran | 0.763 | cholmod | cpu | 8 |  |
| coarse | ccx | ran | 2.08 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| medium | inhouse:calculix | ran | 3.21 | cudss | cuda:1 | 8 |  |
| medium | inhouse:standard | ran | 2.94 | cudss | cuda:1 | 8 |  |
| medium | ccx | ran | 12.7 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| fine | inhouse:calculix | skipped | - | - | - | - | the mesh has 396350 nodes, above the harness budget of 300000 (max_nodes); it was not solved |
| fine | inhouse:standard | skipped | - | - | - | - | the mesh has 396350 nodes, above the harness budget of 300000 (max_nodes); it was not solved |
| fine | ccx | skipped | - | - | - | - | the mesh has 396350 nodes, above the harness budget of 300000 (max_nodes); it was not solved |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kt_hole_top | 3e+08 Pa | warn 5 %, fail 10 % | coarse | 13594 | 3.050689e+08 (+1.69 %) pass | 3.050689e+08 (+1.69 %) pass | 3.05066e+08 (+1.69 %) pass |
|  |  |  | medium | 65731 | 3.015215e+08 (+0.507 %) pass | 3.015215e+08 (+0.507 %) pass | 3.01519e+08 (+0.506 %) pass |
|  |  |  | fine | 396350 | not run | not run | not run |
| hoop_hole_side | -1e+08 Pa | warn 5 %, fail 10 % | coarse | 13594 | -1.035894e+08 (-3.59 %) pass | -1.035894e+08 (-3.59 %) pass | -1.03589e+08 (-3.59 %) pass |
|  |  |  | medium | 65731 | -1.012211e+08 (-1.22 %) pass | -1.012211e+08 (-1.22 %) pass | -1.0122e+08 (-1.22 %) pass |
|  |  |  | fine | 396350 | not run | not run | not run |
| reaction_x | -200000 N | fail 0.1 % | coarse | 13594 | -200000 (+5.47e-12 %) pass | -200000 (+5.47e-12 %) pass | -200000 (+5.25e-12 %) pass |
|  |  |  | medium | 65731 | -200000 (+1.07e-11 %) pass | -200000 (+3.55e-12 %) pass | -200000 (+2.14e-11 %) pass |
|  |  |  | fine | 396350 | not run | not run | not run |

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kt_hole_top | inhouse:calculix | coarse > medium | 2.12 | - | 2 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| hoop_hole_side | inhouse:calculix | coarse > medium | 1.9 | - | 2 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| kt_hole_top | inhouse:standard | coarse > medium | 2.12 | - | 2 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| hoop_hole_side | inhouse:standard | coarse > medium | 1.9 | - | 2 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| kt_hole_top | ccx | coarse > medium | 2.12 | - | 2 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| hoop_hole_side | ccx | coarse > medium | 1.9 | - | 2 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |

No convergence order for:
- reaction_x [ccx], reaction_x [inhouse:calculix], reaction_x [inhouse:standard]: the value is at round-off on every level: there is no order to measure; two distinct meshes: the asymptotic range cannot be judged

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | displacement | stress | Worst target | Note |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 13594 | 2.88e-11 | 1.04e-05 | 9.59e-06 |  |
| coarse | inhouse:standard | 13594 | 2.88e-11 | 1.04e-05 | 9.59e-06 |  |
| medium | inhouse:calculix | 65731 | 2.88e-11 | 1.09e-05 | 1.12e-05 |  |
| medium | inhouse:standard | 65731 | 2.88e-11 | 1.09e-05 | 1.12e-05 |  |

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a static study (stiffness 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces

Caveats from the case's builder:
- Finite width: d/W = 0.05 raises the gross-section Kt to about 3.0078 by Heywood's approximation (estimate, +0.26 %); the target is the infinite-plate 3.
- Plane strain is chosen on purpose: a free-faced thin slice would add a 3D through-thickness effect at the hole (mid-plane Kt rises with t/r); holding both faces removes it exactly.
- Nodal stresses are averaged from integration points; with coarse hole meshes the peak is low.

### macneal_harder_cylinder: MacNeal-Harder thick-walled cylinder, nu = 0.4999 (locking check)

static, tier T1. Source: MacNeal and Harder, A proposed standard set of problems to test finite element accuracy, Finite Elements in Analysis and Design 1 (1985) 3-20, thick-walled cylinder, Fig. 10 and Table 5 (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.012 | 859 | 394 | 0.005236 | 0.524 | meshed |
| medium | 0.006 | 3170 | 1573 | 0.0033 | 0.648 | meshed |
| fine | 0.003 | 18194 | 10675 | 0.001743 | 0.829 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 0.049 | superlu | cpu | 8 |  |
| coarse | inhouse:standard | ran | 0.0474 | superlu | cpu | 8 |  |
| coarse | ccx | ran | 0.176 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| medium | inhouse:calculix | ran | 0.196 | cholmod | cpu | 8 |  |
| medium | inhouse:standard | ran | 0.198 | cholmod | cpu | 8 |  |
| medium | ccx | ran | 0.493 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| fine | inhouse:calculix | ran | 1.76 | cholmod | cpu | 8 | linear solver: relative residual 2.62e-10 is above tol 1.0e-10 but at the float64 rounding floor (about 7.8e-10 for this system); accepted on componentwise backward error 7.54e-16 |
| fine | inhouse:standard | ran | 1.78 | cholmod | cpu | 8 | linear solver: relative residual 2.64e-10 is above tol 1.0e-10 but at the float64 rounding floor (about 7.8e-10 for this system); accepted on componentwise backward error 6.53e-16 |
| fine | ccx | ran | 3.4 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ur_bore | 5.062275e-05 m | fail 1 % | coarse | 859 | 5.105871e-05 (+0.861 %) pass | 5.10589e-05 (+0.862 %) pass | 5.105871e-05 (+0.861 %) pass |
|  |  |  | medium | 3170 | 5.057099e-05 (-0.102 %) pass | 5.057221e-05 (-0.0998 %) pass | 5.057099e-05 (-0.102 %) pass |
|  |  |  | fine | 18194 | 5.062775e-05 (+0.00988 %) pass | 5.062769e-05 (+0.00977 %) pass | 5.062775e-05 (+0.00988 %) pass |
| ur_outer | 1.687725e-05 m | fail 1 % | coarse | 859 | 1.683318e-05 (-0.261 %) pass | 1.683318e-05 (-0.261 %) pass | 1.683318e-05 (-0.261 %) pass |
|  |  |  | medium | 3170 | 1.686786e-05 (-0.0557 %) pass | 1.686784e-05 (-0.0557 %) pass | 1.686786e-05 (-0.0557 %) pass |
|  |  |  | fine | 18194 | 1.687675e-05 (-0.00299 %) pass | 1.687675e-05 (-0.00299 %) pass | 1.687675e-05 (-0.00299 %) pass |
| hoop_bore | 1250000 Pa | warn 5 %, fail 10 % | coarse | 859 | 1459622 (+16.8 %) MISS | 1457093 (+16.6 %) MISS | 1459610 (+16.8 %) MISS |
|  |  |  | medium | 3170 | 1225016 (-2 %) pass | 1227537 (-1.8 %) pass | 1225000 (-2 %) pass |
|  |  |  | fine | 18194 | 1236865 (-1.05 %) pass | 1236898 (-1.05 %) pass | 1236850 (-1.05 %) pass |
| radial_bore | -1000000 Pa | warn 5 %, fail 10 % | coarse | 859 | -873264.6 (+12.7 %) MISS | -874434 (+12.6 %) MISS | -873257 (+12.7 %) MISS |
|  |  |  | medium | 3170 | -1013486 (-1.35 %) pass | -1012268 (-1.23 %) pass | -1013480 (-1.35 %) pass |
|  |  |  | fine | 18194 | -996960.8 (+0.304 %) pass | -996961.8 (+0.304 %) pass | -996952 (+0.305 %) pass |
| hoop_outer | 250000 Pa | warn 5 %, fail 10 % | coarse | 859 | 201803.5 (-19.3 %) MISS | 201782.6 (-19.3 %) MISS | 201801 (-19.3 %) MISS |
|  |  |  | medium | 3170 | 250994.6 (+0.398 %) pass | 250994.9 (+0.398 %) pass | 250992 (+0.397 %) pass |
|  |  |  | fine | 18194 | 249803.3 (-0.0787 %) pass | 249803.3 (-0.0787 %) pass | 249801 (-0.0796 %) pass |
| axial_mid | 124975 Pa | warn 5 %, fail 10 % | coarse | 859 | 135503.6 (+8.42 %) pass (warn) | 135496.3 (+8.42 %) pass (warn) | 135502.6 (+8.42 %) pass (warn) |
|  |  |  | medium | 3170 | 178157.4 (+42.6 %) MISS | 178145.9 (+42.5 %) MISS | 178156 (+42.6 %) MISS |
|  |  |  | fine | 18194 | 125343.9 (+0.295 %) pass | 125343.9 (+0.295 %) pass | 125343 (+0.294 %) pass |

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ur_bore | inhouse:calculix | coarse > medium > fine | 4.04 | 4.53 | 3 | oscillatory | no | 5.062476e-05 | +0.00397 % | 0.00826 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| ur_outer | inhouse:calculix | coarse > medium > fine | 4.1 | 3.21 | 3 | monotone | no | 1.687806e-05 | +0.00481 % | 0.00974 % | observed order 3.21 differs from the expected 3 |
| hoop_bore | inhouse:calculix | coarse > medium > fine | 2.43 | 6.4 | 2 | oscillatory | no | 1236668 | -1.07 % | 0.0205 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| radial_bore | inhouse:calculix | coarse > medium > fine | 3.33 | 4.5 | 2 | oscillatory | no | -997847.1 | +0.215 % | 0.124 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| hoop_outer | inhouse:calculix | coarse > medium > fine | 4.85 | 8.02 | 2 | oscillatory | no | 249810.4 | -0.0759 % | 0.00358 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| axial_mid | inhouse:calculix | coarse > medium > fine | 3.34 | - | 2 | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |
| ur_bore | inhouse:standard | coarse > medium > fine | 4.05 | 4.57 | 3 | oscillatory | no | 5.062485e-05 | +0.00415 % | 0.00782 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| ur_outer | inhouse:standard | coarse > medium > fine | 4.1 | 3.21 | 3 | monotone | no | 1.687807e-05 | +0.00484 % | 0.00978 % | observed order 3.21 differs from the expected 3 |
| hoop_bore | inhouse:standard | coarse > medium > fine | 2.41 | 6.87 | 2 | oscillatory | no | 1236783 | -1.06 % | 0.0119 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| radial_bore | inhouse:standard | coarse > medium > fine | 3.31 | 4.63 | 2 | oscillatory | no | -997718.8 | +0.228 % | 0.105 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| hoop_outer | inhouse:standard | coarse > medium > fine | 4.85 | 8.02 | 2 | oscillatory | no | 249810.4 | -0.0758 % | 0.00358 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| axial_mid | inhouse:standard | coarse > medium > fine | 3.34 | - | 2 | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |
| ur_bore | ccx | coarse > medium > fine | 4.04 | 4.53 | 3 | oscillatory | no | 5.062476e-05 | +0.00397 % | 0.00826 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| ur_outer | ccx | coarse > medium > fine | 4.1 | 3.21 | 3 | monotone | no | 1.687806e-05 | +0.00481 % | 0.00974 % | observed order 3.21 differs from the expected 3 |
| hoop_bore | ccx | coarse > medium > fine | 2.42 | 6.4 | 2 | oscillatory | no | 1236653 | -1.07 % | 0.0205 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| radial_bore | ccx | coarse > medium > fine | 3.32 | 4.5 | 2 | oscillatory | no | -997838.6 | +0.216 % | 0.125 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| hoop_outer | ccx | coarse > medium > fine | 4.84 | 8.02 | 2 | oscillatory | no | 249808.1 | -0.0768 % | 0.00358 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| axial_mid | ccx | coarse > medium > fine | 3.34 | - | 2 | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | displacement | stress | Worst target | Note |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 859 | 3.3e-11 | 9.26e-06 | 1.25e-05 |  |
| coarse | inhouse:standard | 859 | 7.35e-05 | 0.00287 | 0.00172 |  |
| medium | inhouse:calculix | 3170 | 2.88e-11 | 8.11e-06 | 1.28e-05 |  |
| medium | inhouse:standard | 3170 | 3.37e-05 | 0.00228 | 0.00207 |  |
| fine | inhouse:calculix | 18194 | 2.26e-11 | 1.05e-05 | 1.21e-05 |  |
| fine | inhouse:standard | 18194 | 5.66e-06 | 0.00061 | 3.92e-05 |  |

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a static study (stiffness 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces

Caveats from the case's builder:
- The paper used a 10-degree segment (as restated by SAP2000 VE 4-002); a quarter gives the same Lame field.
- Plain TET10 (C3D10) is quadratic and does not lock badly in displacement, but its pressure and sigma_zz oscillate at nu = 0.4999: compare the stress targets, not only u(a).
- Keep the linear solve in FP64: the bulk-to-shear modulus ratio is about 1.7e4, which degrades an FP32 factorization.
- Free restatement with the same numbers: https://docs.csiamerica.com/manuals/sap2000/Verification/Analysis/Asolids/Problem%204-002.pdf
- Point of the bore target: (0.03, 0.0, 0.005) m.

### nafems_le1: NAFEMS LE1 elliptic membrane (plane-strain slice)

static, tier T1. Source: NAFEMS, The Standard NAFEMS Benchmarks (TNSB), Rev. 3, 1990 (publication P18), LE1 elliptic membrane (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.1 | 14829 | 7358 | 0.04199 | 0.997 | meshed |
| medium | 0.05 | 76454 | 44077 | 0.02312 | 1.58 | meshed |
| fine | 0.025 | 503883 | 326678 | 0.01186 | 6.47 | over_budget: the mesh has 503883 nodes, above the harness budget of 300000 (max_nodes); it was not solved |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 0.863 | cholmod | cpu | 8 |  |
| coarse | inhouse:standard | ran | 0.828 | cholmod | cpu | 8 |  |
| coarse | ccx | ran | 2.24 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| medium | inhouse:calculix | ran | 3.74 | cudss | cuda:1 | 8 |  |
| medium | inhouse:standard | ran | 3.12 | cudss | cuda:1 | 8 |  |
| medium | ccx | ran | 14.7 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| fine | inhouse:calculix | skipped | - | - | - | - | the mesh has 503883 nodes, above the harness budget of 300000 (max_nodes); it was not solved |
| fine | inhouse:standard | skipped | - | - | - | - | the mesh has 503883 nodes, above the harness budget of 300000 (max_nodes); it was not solved |
| fine | ccx | skipped | - | - | - | - | the mesh has 503883 nodes, above the harness budget of 300000 (max_nodes); it was not solved |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sigma_yy_D | 9.27e+07 Pa | warn 5 %, fail 10 % | coarse | 14829 | 9.278676e+07 (+0.0936 %) pass | 9.278676e+07 (+0.0936 %) pass | 9.27859e+07 (+0.0927 %) pass |
|  |  |  | medium | 76454 | 9.269705e+07 (-0.00318 %) pass | 9.269705e+07 (-0.00318 %) pass | 9.26962e+07 (-0.0041 %) pass |
|  |  |  | fine | 503883 | not run | not run | not run |

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sigma_yy_D | inhouse:calculix | coarse > medium | 5.67 | - | 2 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| sigma_yy_D | inhouse:standard | coarse > medium | 5.67 | - | 2 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| sigma_yy_D | ccx | coarse > medium | 5.23 | - | 2 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | displacement | stress | Worst target | Note |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 14829 | 1.06e-11 | 9.79e-06 | 9.27e-06 |  |
| coarse | inhouse:standard | 14829 | 5.05e-07 | 5.44e-05 | 9.27e-06 |  |
| medium | inhouse:calculix | 76454 | 1.04e-11 | 1.02e-05 | 9.17e-06 |  |
| medium | inhouse:standard | 76454 | 2.68e-07 | 1.28e-05 | 9.17e-06 |  |

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a static study (stiffness 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces

Caveats from the case's builder:
- D = (2000, 0) mm is the end of the inner ellipse's major axis on the y = 0 face; there sigma_yy is the hoop (tangential) stress. Some vendors rotate axes (Fusion reports it as sigma_zz).
- Positive pressure in StudySpec pushes into the body: the outward 10 MPa tension is magnitude -10 MPa.
- Review-07 corrected an earlier claim: TET4 is 28-42 % low here, not '39-74 % off'; TET10 lands 2.8-3.5 % high on Altair's NAFEMS meshes (95.96 and 95.28 MPa).
- Nodal averaging at D mixes the inner-edge and symmetry-face elements; coarse meshes overshoot.
- Plane strain changes displacements and adds sigma_zz = nu (sigma_xx + sigma_yy); only in-plane stresses are compared, and those are exact.
- COMSOL Application Gallery, Elliptic Membrane (free)

### nafems_le1_plane_stress_3d: NAFEMS LE1 elliptic membrane as a 3D plate (plane stress by free faces)

static, tier T1. Source: NAFEMS, The Standard NAFEMS Benchmarks (TNSB), Rev. 3, 1990 (publication P18), LE1 elliptic membrane (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.1 | 14301 | 6966 | 0.03394 | 0.906 | meshed |
| medium | 0.05 | 52524 | 26355 | 0.02178 | 1.43 | meshed |
| fine | 0.025 | 304473 | 177803 | 0.01153 | 4.33 | over_budget: the mesh has 304473 nodes, above the harness budget of 300000 (max_nodes); it was not solved |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 0.929 | cholmod | cpu | 8 |  |
| coarse | inhouse:standard | ran | 0.932 | cholmod | cpu | 8 |  |
| coarse | ccx | ran | 2.1 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| medium | inhouse:calculix | ran | 2.48 | cudss | cuda:1 | 8 |  |
| medium | inhouse:standard | ran | 2.29 | cudss | cuda:1 | 8 |  |
| medium | ccx | ran | 8.8 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| fine | inhouse:calculix | skipped | - | - | - | - | the mesh has 304473 nodes, above the harness budget of 300000 (max_nodes); it was not solved |
| fine | inhouse:standard | skipped | - | - | - | - | the mesh has 304473 nodes, above the harness budget of 300000 (max_nodes); it was not solved |
| fine | ccx | skipped | - | - | - | - | the mesh has 304473 nodes, above the harness budget of 300000 (max_nodes); it was not solved |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sigma_yy_D_mean | 9.27e+07 Pa | warn 5 %, fail 10 % | coarse | 14301 | 9.273299e+07 (+0.0356 %) pass | 9.273299e+07 (+0.0356 %) pass | 9.27321e+07 (+0.0346 %) pass |
|  |  |  | medium | 52524 | 9.267445e+07 (-0.0276 %) pass | 9.267445e+07 (-0.0276 %) pass | 9.267356e+07 (-0.0285 %) pass |
|  |  |  | fine | 304473 | not run | not run | not run |

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sigma_yy_D_mean | inhouse:calculix | coarse > medium | 0.577 | - | 2 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| sigma_yy_D_mean | inhouse:standard | coarse > medium | 0.577 | - | 2 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| sigma_yy_D_mean | ccx | coarse > medium | 0.437 | - | 2 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | displacement | stress | Worst target | Note |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 14301 | 9.26e-12 | 9.74e-06 | 9.62e-06 |  |
| coarse | inhouse:standard | 14301 | 3.97e-07 | 3.79e-05 | 9.62e-06 |  |
| medium | inhouse:calculix | 52524 | 9.38e-12 | 1.02e-05 | 9.63e-06 |  |
| medium | inhouse:standard | 52524 | 1.11e-07 | 2.8e-05 | 9.63e-06 |  |

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a static study (stiffness 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces

Caveats from the case's builder:
- D = (2000, 0) mm is the end of the inner ellipse's major axis on the y = 0 face; there sigma_yy is the hoop (tangential) stress. Some vendors rotate axes (Fusion reports it as sigma_zz).
- Positive pressure in StudySpec pushes into the body: the outward 10 MPa tension is magnitude -10 MPa.
- Review-07 corrected an earlier claim: TET4 is 28-42 % low here, not '39-74 % off'; TET10 lands 2.8-3.5 % high on Altair's NAFEMS meshes (95.96 and 95.28 MPa).
- Nodal averaging at D mixes the inner-edge and symmetry-face elements; coarse meshes overshoot.
- Do not hold uz on a full face of a full-thickness model: that blocks the Poisson thinning and breaks plane stress. Mid-plane symmetry is the clean way to remove the z rigid-body motion.
- Autodesk Fusion verification: NAFEMS LE1 with solid elements (free)

### nafems_le10: NAFEMS LE10 thick plate under pressure

static, tier T1. Source: NAFEMS, The Standard NAFEMS Benchmarks (TNSB), Rev. 3, 1990 (publication P18), LE10 thick plate pressure (paid). Targets read from verify/targets.yaml.

- Needs: edge support between 'outer_lower' and 'outer_upper' (applied by the harness; see the runs below for how)

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.15 | 17018 | 10397 | 0.068 | 0.793 | meshed |
| medium | 0.075 | 105110 | 70452 | 0.03593 | 1.92 | meshed |
| fine | 0.0375 | 749582 | 533115 | 0.0183 | 9.74 | over_budget: the mesh has 749582 nodes, above the harness budget of 300000 (max_nodes); it was not solved |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 1.79 | cholmod | cpu | 8 |  |
| coarse | inhouse:standard | ran | 1.9 | cholmod | cpu | 8 |  |
| coarse | ccx | ran | 2.51 | MUMPS | cpu | 8 | harness-written deck: results read from the .frd file |
| medium | inhouse:calculix | ran | 6.11 | cudss | cuda:1 | 8 |  |
| medium | inhouse:standard | ran | 5.7 | cudss | cuda:1 | 8 |  |
| medium | ccx | ran | 26.7 | MUMPS | cpu | 8 | harness-written deck: results read from the .frd file |
| fine | inhouse:calculix | skipped | - | - | - | - | the mesh has 749582 nodes, above the harness budget of 300000 (max_nodes); it was not solved |
| fine | inhouse:standard | skipped | - | - | - | - | the mesh has 749582 nodes, above the harness budget of 300000 (max_nodes); it was not solved |
| fine | ccx | skipped | - | - | - | - | the mesh has 749582 nodes, above the harness budget of 300000 (max_nodes); it was not solved |

How the extensions were applied:
- edge support: uz = 0 on the 127 nodes of the edge between 'outer_lower' and 'outer_upper', given to the in-house runner as a displacement support on an extra face id (8) that stands for those nodes
- edge support: uz = 0 on the 127 nodes of the edge between 'outer_lower' and 'outer_upper', written as a node set with *BOUNDARY before the first step of a harness-written deck
- edge support: uz = 0 on the 65 nodes of the edge between 'outer_lower' and 'outer_upper', given to the in-house runner as a displacement support on an extra face id (8) that stands for those nodes
- edge support: uz = 0 on the 65 nodes of the edge between 'outer_lower' and 'outer_upper', written as a node set with *BOUNDARY before the first step of a harness-written deck

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sigma_yy_D | -5380000 Pa | warn 5 %, fail 10 % | coarse | 17018 | -5405317 (-0.471 %) pass | -5405290 (-0.47 %) pass | -5405270 (-0.47 %) pass |
|  |  |  | medium | 105110 | -5381066 (-0.0198 %) pass | -5381053 (-0.0196 %) pass | -5381020 (-0.019 %) pass |
|  |  |  | fine | 749582 | not run | not run | not run |

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sigma_yy_D | inhouse:calculix | coarse > medium | 4.97 | - | 2 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| sigma_yy_D | inhouse:standard | coarse > medium | 4.98 | - | 2 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| sigma_yy_D | ccx | coarse > medium | 5.03 | - | 2 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | displacement | stress | Worst target | Note |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 17018 | 2.53e-06 | 1.06e-05 | 8.62e-06 |  |
| coarse | inhouse:standard | 17018 | 2.56e-06 | 6.59e-05 | 3.74e-06 |  |
| medium | inhouse:calculix | 105110 | 2.51e-06 | 5.96e-06 | 8.55e-06 |  |
| medium | inhouse:standard | 105110 | 2.51e-06 | 1.72e-05 | 6.12e-06 |  |

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a static study (stiffness 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces

Caveats from the case's builder:
- The uz = 0 support acts on a line, which StudySpec cannot express: the outer face is split at z = 0 so the line exists, and the harness fixes uz on the nodes shared by outer_lower and outer_upper.
- The line support is singular (COMSOL notes it); stresses near the outer edge are mesh dependent, D is far enough away.
- Abaqus's own C3D10 results are -5.44 (coarse) and -5.77 MPa (fine): quadratic tets scatter by several percent at D on NAFEMS-like meshes.
- Sources disagree on where z = 0 is; here it is the mid-plane, so D = (2000, 0, +300) mm.
- Geometry check: the build plan quotes 3.269e+09 mm^3 for the quarter, which is the exact pi/4 (3250 * 2750 - 2000 * 1000) * 600 = 3.26922e9 mm^3 rounded to four digits; the exact closed form is the check (the rounded number agrees to 7e-5, not to 1e-6).
- Abaqus Benchmarks Guide, NAFEMS section (public mirror), LE10 thick plate pressure (free) https://ceae-server.colorado.edu/v2016/books/bmk/ch04s02anf10.html

### euler_column: Euler column, fixed at one end and free at the other

buckling, tier T0. Source: University of Washington ME 354, chapter 10 (buckling of columns), fixed-free column, effective length 2 L (free). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.01 | 8006 | 4009 | 0.005309 | 0.791 | meshed |
| medium | 0.005 | 44123 | 25398 | 0.002869 | 1.15 | meshed |
| fine | 0.0025 | 259252 | 166837 | 0.001532 | 3.44 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 2.41 | cholmod | cpu | 8 | eigen solves use a float64 factorization (precision 'emulated', which is cuDSS's emulated float64 on the GPU); the study's precision 'mixed' applies to static and thermal solves; linear solver: relative residual 2.94e-09 is above tol 1.0e-10 but at the float64 rounding floor (about 6.7e-09 for th... |
| coarse | inhouse:standard | ran | 1.04 | cholmod | cpu | 8 | eigen solves use a float64 factorization (precision 'emulated', which is cuDSS's emulated float64 on the GPU); the study's precision 'mixed' applies to static and thermal solves; linear solver: relative residual 2.94e-09 is above tol 1.0e-10 but at the float64 rounding floor (about 6.7e-09 for th... |
| coarse | ccx | ran | 3.13 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| medium | inhouse:calculix | ran | 8.98 | cudss | cuda:1 | 8 | eigen solves use a float64 factorization (precision 'emulated', which is cuDSS's emulated float64 on the GPU); the study's precision 'mixed' applies to static and thermal solves; linear solver: stopped at the float64 round-off floor: //b-Ax/////b// = 5.5e-10 is above tol = 1e-11; backward error 1... |
| medium | inhouse:standard | ran | 4.76 | cudss | cuda:1 | 8 | eigen solves use a float64 factorization (precision 'emulated', which is cuDSS's emulated float64 on the GPU); the study's precision 'mixed' applies to static and thermal solves; linear solver: stopped at the float64 round-off floor: //b-Ax/////b// = 5.5e-10 is above tol = 1e-11; backward error 1... |
| medium | ccx | ran | 20.1 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| fine | inhouse:calculix | ran | 26.9 | cudss | cuda:1 | 8 | eigen solves use a float64 factorization (precision 'emulated', which is cuDSS's emulated float64 on the GPU); the study's precision 'mixed' applies to static and thermal solves; linear solver: stopped at the float64 round-off floor: //b-Ax/////b// = 1.3e-11 is above tol = 1e-11; backward error 9... |
| fine | inhouse:standard | ran | 27.2 | cudss | cuda:1 | 8 | eigen solves use a float64 factorization (precision 'emulated', which is cuDSS's emulated float64 on the GPU); the study's precision 'mixed' applies to static and thermal solves; linear solver: stopped at the float64 round-off floor: //b-Ax/////b// = 1.3e-11 is above tol = 1e-11; backward error 9... |
| fine | ccx | ran | 109 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is binary |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| factor_1 | 10.36308 1 | fail 3 % | coarse | 8006 | 10.37745 (+0.139 %) pass | 10.37745 (+0.139 %) pass | 10.37745 (+0.139 %) pass |
|  |  |  | medium | 44123 | 10.37476 (+0.113 %) pass | 10.37476 (+0.113 %) pass | 10.37476 (+0.113 %) pass |
|  |  |  | fine | 259252 | 10.37379 (+0.103 %) pass | 10.37379 (+0.103 %) pass | 10.37379 (+0.103 %) pass |
| factor_2 | 23.31694 1 | fail 3 % | coarse | 8006 | 23.33053 (+0.0583 %) pass | 23.33053 (+0.0583 %) pass | 23.33053 (+0.0583 %) pass |
|  |  |  | medium | 44123 | 23.32639 (+0.0405 %) pass | 23.32639 (+0.0405 %) pass | 23.3264 (+0.0405 %) pass |
|  |  |  | fine | 259252 | 23.32443 (+0.0321 %) pass | 23.32443 (+0.0321 %) pass | 23.32443 (+0.0321 %) pass |
| factor_1_shear | 10.36048 1 | fail 3 % | coarse | 8006 | 10.37745 (+0.164 %) pass | 10.37745 (+0.164 %) pass | 10.37745 (+0.164 %) pass |
|  |  |  | medium | 44123 | 10.37476 (+0.138 %) pass | 10.37476 (+0.138 %) pass | 10.37476 (+0.138 %) pass |
|  |  |  | fine | 259252 | 10.37379 (+0.129 %) pass | 10.37379 (+0.129 %) pass | 10.37379 (+0.129 %) pass |

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| factor_1 | inhouse:calculix | coarse > medium > fine | 0.236 | 1.68 | 4 | monotone | no | 10.37327 | +0.0983 % | 0.00628 % | observed order 1.68 differs from the expected 4 |
| factor_2 | inhouse:calculix | coarse > medium > fine | 0.479 | 1.23 | 4 | monotone | no | 23.32274 | +0.0249 % | 0.00907 % | observed order 1.23 differs from the expected 4 |
| factor_1_shear | inhouse:calculix | coarse > medium > fine | 0.195 | 1.68 | 4 | monotone | no | 10.37327 | +0.123 % | 0.00628 % | observed order 1.68 differs from the expected 4 |
| factor_1 | inhouse:standard | coarse > medium > fine | 0.236 | 1.68 | 4 | monotone | no | 10.37327 | +0.0983 % | 0.00628 % | observed order 1.68 differs from the expected 4 |
| factor_2 | inhouse:standard | coarse > medium > fine | 0.479 | 1.23 | 4 | monotone | no | 23.32274 | +0.0249 % | 0.00907 % | observed order 1.23 differs from the expected 4 |
| factor_1_shear | inhouse:standard | coarse > medium > fine | 0.195 | 1.68 | 4 | monotone | no | 10.37327 | +0.123 % | 0.00628 % | observed order 1.68 differs from the expected 4 |
| factor_1 | ccx | coarse > medium > fine | 0.236 | 1.68 | 4 | monotone | no | 10.37327 | +0.0983 % | 0.00627 % | observed order 1.68 differs from the expected 4 |
| factor_2 | ccx | coarse > medium > fine | 0.479 | 1.23 | 4 | monotone | no | 23.32273 | +0.0248 % | 0.00908 % | observed order 1.23 differs from the expected 4 |
| factor_1_shear | ccx | coarse > medium > fine | 0.195 | 1.68 | 4 | monotone | no | 10.37327 | +0.124 % | 0.00627 % | observed order 1.68 differs from the expected 4 |

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | load_factor | Worst target | Note |
| --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 8006 | 4.54e-08 | 3.82e-08 |  |
| coarse | inhouse:standard | 8006 | 4.54e-08 | 3.82e-08 |  |
| medium | inhouse:calculix | 44123 | 8.19e-08 | 7.57e-08 |  |
| medium | inhouse:standard | 44123 | 8.2e-08 | 7.3e-08 |  |
| fine | inhouse:calculix | 259252 | 6.24e-08 | 1.62e-08 |  |
| fine | inhouse:standard | 259252 | 6.27e-08 | 1.49e-08 |  |

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a buckling study (stiffness 4 points, geometric 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces

Caveats from the case's builder:
- End conditions: the root face has all three displacements fixed; the tip carries a uniform traction and is otherwise free. The fixed face also stops the section warping and contracting there, which makes the solid slightly stiffer than the beam: another builder's solver measured +0.34 to +0.43 % ...
- A pinned-pinned solid column goes the other way, about 0.8 % below raw Euler (0.62 % shear for that builder's stockier bar plus about 0.21 % from the axial term of the stress stiffness); do not carry that offset over to this case.
- A follower load (one that turns with the tip) has a different critical load; the load here is dead.

### plate_buckling_ss: Simply supported square plate in uniaxial compression (k = 4)

buckling, tier T1. Source: PolyU AAE virtual laboratory, buckling of a simply supported plate, k = 4 for a square plate (free). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.02 | 2593 | 1222 | 0.006347 | 0.713 | meshed |
| medium | 0.01 | 9763 | 4732 | 0.004042 | 0.927 | meshed |
| fine | 0.005 | 36943 | 18250 | 0.002577 | 1.27 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 0.298 | cholmod | cpu | 8 | eigen solves use a float64 factorization (precision 'emulated', which is cuDSS's emulated float64 on the GPU); the study's precision 'mixed' applies to static and thermal solves; linear solver: relative residual 4.72e-10 is above tol 1.0e-10 but at the float64 rounding floor (about 8.0e-10 for th... |
| coarse | inhouse:standard | ran | 0.282 | cholmod | cpu | 8 | eigen solves use a float64 factorization (precision 'emulated', which is cuDSS's emulated float64 on the GPU); the study's precision 'mixed' applies to static and thermal solves; linear solver: relative residual 4.51e-10 is above tol 1.0e-10 but at the float64 rounding floor (about 8.0e-10 for th... |
| coarse | ccx | ran | 0.824 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| medium | inhouse:calculix | ran | 1.37 | cholmod | cpu | 8 | eigen solves use a float64 factorization (precision 'emulated', which is cuDSS's emulated float64 on the GPU); the study's precision 'mixed' applies to static and thermal solves; linear solver: relative residual 5.45e-09 is above tol 1.0e-10 but at the float64 rounding floor (about 1.1e-08 for th... |
| medium | inhouse:standard | ran | 1.35 | cholmod | cpu | 8 | eigen solves use a float64 factorization (precision 'emulated', which is cuDSS's emulated float64 on the GPU); the study's precision 'mixed' applies to static and thermal solves; linear solver: relative residual 5.52e-09 is above tol 1.0e-10 but at the float64 rounding floor (about 1.1e-08 for th... |
| medium | ccx | ran | 3.34 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| fine | inhouse:calculix | ran | 3.82 | cudss | cuda:1 | 8 | eigen solves use a float64 factorization (precision 'emulated', which is cuDSS's emulated float64 on the GPU); the study's precision 'mixed' applies to static and thermal solves; linear solver: stopped at the float64 round-off floor: //b-Ax/////b// = 6.9e-10 is above tol = 1e-11; backward error 7... |
| fine | inhouse:standard | ran | 3.79 | cudss | cuda:1 | 8 | eigen solves use a float64 factorization (precision 'emulated', which is cuDSS's emulated float64 on the GPU); the study's precision 'mixed' applies to static and thermal solves; linear solver: stopped at the float64 round-off floor: //b-Ax/////b// = 6.8e-10 is above tol = 1e-11; backward error 8... |
| fine | ccx | ran | 14.1 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| factor_1 | 75.92003 1 | fail 3 % | coarse | 2593 | 74.76196 (-1.53 %) pass | 74.76196 (-1.53 %) pass | 74.76196 (-1.53 %) pass |
|  |  |  | medium | 9763 | 74.89044 (-1.36 %) pass | 74.89044 (-1.36 %) pass | 74.89044 (-1.36 %) pass |
|  |  |  | fine | 36943 | 74.99109 (-1.22 %) pass | 74.99109 (-1.22 %) pass | 74.99109 (-1.22 %) pass |

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| factor_1 | inhouse:calculix | coarse > medium > fine | 0.245 | 0.535 | 4 | monotone | no | 75.36095 | -0.736 % | 0.617 % | observed order 0.535 differs from the expected 4 |
| factor_1 | inhouse:standard | coarse > medium > fine | 0.245 | 0.535 | 4 | monotone | no | 75.36096 | -0.736 % | 0.617 % | observed order 0.535 differs from the expected 4 |
| factor_1 | ccx | coarse > medium > fine | 0.245 | 0.535 | 4 | monotone | no | 75.36098 | -0.736 % | 0.617 % | observed order 0.535 differs from the expected 4 |

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | load_factor | Worst target | Note |
| --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 2593 | 8.89e-09 | 8.89e-09 |  |
| coarse | inhouse:standard | 2593 | 8.68e-09 | 8.68e-09 |  |
| medium | inhouse:calculix | 9763 | 4.96e-09 | 4.96e-09 |  |
| medium | inhouse:standard | 9763 | 5.05e-09 | 5.05e-09 |  |
| fine | inhouse:calculix | 36943 | 2.03e-08 | 2.03e-08 |  |
| fine | inhouse:standard | 36943 | 2.03e-08 | 2.03e-08 |  |

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a buckling study (stiffness 4 points, geometric 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces

Caveats from the case's builder:
- Expect the solid about 0.9 % below the target (estimate). Holding only u_z leaves the twisting rotation of the edges free (a soft simple support), which thin-plate theory does not see; the drop grows with t/a, about 1.8 % at t = 10 mm, so the plate is 5 mm thick. Transverse shear takes about anot...
- Do not add u_y = 0 on the loaded edge to harden the support: it blocks the Poisson expansion and changes the pre-buckling stress.
- Symmetry planes allow only modes with odd half-wave numbers in x and y. The lowest mode is one of them; higher factors from this model are not the plate's full spectrum.
- The target stress (about 76 MPa) is well below yield for common steels, so linear buckling applies.

### free_free_block: Free-free block: six rigid-body modes and total mass

modal, tier T0. Source: rigid-body kinematics (6 degrees of freedom of a free rigid body in 3D) (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.02 | 1845 | 977 | 0.006263 | 0.727 | meshed |
| medium | 0.01 | 2438 | 1329 | 0.005652 | 0.767 | meshed |
| fine | 0.005 | 13843 | 8608 | 0.003032 | 0.763 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 0.743 | superlu | cpu | 8 | eigen solves use a float64 factorization (precision 'emulated', which is cuDSS's emulated float64 on the GPU); the study's precision 'mixed' applies to static and thermal solves; linear solver: relative residual 3.90e-09 is above tol 1.0e-10 but at the float64 rounding floor (about 9.2e-09 for th... |
| coarse | inhouse:standard | ran | 0.738 | superlu | cpu | 8 | eigen solves use a float64 factorization (precision 'emulated', which is cuDSS's emulated float64 on the GPU); the study's precision 'mixed' applies to static and thermal solves; linear solver: relative residual 4.42e-09 is above tol 1.0e-10 but at the float64 rounding floor (about 1.0e-08 for th... |
| coarse | ccx | ran | 0.605 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| medium | inhouse:calculix | ran | 0.671 | cholmod | cpu | 8 | eigen solves use a float64 factorization (precision 'emulated', which is cuDSS's emulated float64 on the GPU); the study's precision 'mixed' applies to static and thermal solves; linear solver: relative residual 2.73e-09 is above tol 1.0e-10 but at the float64 rounding floor (about 6.6e-09 for th... |
| medium | inhouse:standard | ran | 0.634 | cholmod | cpu | 8 | eigen solves use a float64 factorization (precision 'emulated', which is cuDSS's emulated float64 on the GPU); the study's precision 'mixed' applies to static and thermal solves; linear solver: relative residual 3.01e-09 is above tol 1.0e-10 but at the float64 rounding floor (about 7.4e-09 for th... |
| medium | ccx | ran | 0.842 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| fine | inhouse:calculix | ran | 4.48 | cholmod | cpu | 8 | eigen solves use a float64 factorization (precision 'emulated', which is cuDSS's emulated float64 on the GPU); the study's precision 'mixed' applies to static and thermal solves; linear solver: relative residual 2.46e-09 is above tol 1.0e-10 but at the float64 rounding floor (about 5.0e-09 for th... |
| fine | inhouse:standard | ran | 4.82 | cholmod | cpu | 8 | eigen solves use a float64 factorization (precision 'emulated', which is cuDSS's emulated float64 on the GPU); the study's precision 'mixed' applies to static and thermal solves; linear solver: relative residual 2.75e-09 is above tol 1.0e-10 but at the float64 rounding floor (about 5.7e-09 for th... |
| fine | ccx | ran | 5.86 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rigid_modes | 6 1 | fail 0.5 1 | coarse | 1845 | 6 (+0 %) pass | 6 (+0 %) pass | 6 (+0 %) pass |
|  |  |  | medium | 2438 | 6 (+0 %) pass | 6 (+0 %) pass | 6 (+0 %) pass |
|  |  |  | fine | 13843 | 6 (+0 %) pass | 6 (+0 %) pass | 6 (+0 %) pass |
| total_mass | 1.884 kg | fail 0.0001 % | coarse | 1845 | 1.884 (-1.89e-13 %) pass | 1.884 (-1.77e-13 %) pass | 1.884 (+0 %) pass |
|  |  |  | medium | 2438 | 1.884 (-7.07e-14 %) pass | 1.884 (-7.07e-14 %) pass | 1.884 (-1.18e-14 %) pass |
|  |  |  | fine | 13843 | 1.884 (+3.65e-13 %) pass | 1.884 (+3.77e-13 %) pass | 1.884 (+0 %) pass |

How some values were read:
- total_mass: density times mesh volume, computed by the harness: this result carries no total mass [ccx coarse, ccx medium, ccx fine]
- total_mass: the solver's own number (summary['total_mass']) [inhouse:calculix coarse, inhouse:standard coarse, inhouse:calculix medium, inhouse:standard medium, inhouse:calculix fine, inhouse:standard fine]

No convergence order for:
- total_mass [ccx], total_mass [inhouse:calculix], total_mass [inhouse:standard]: the value is at round-off on every level: there is no order to measure

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | frequency | Worst target | Note |
| --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 1845 | 6.22e-07 | 1.89e-15 |  |
| coarse | inhouse:standard | 1845 | 0.000274 | 1.77e-15 |  |
| medium | inhouse:calculix | 2438 | 4.8e-07 | 5.89e-16 |  |
| medium | inhouse:standard | 2438 | 0.000201 | 5.89e-16 |  |
| fine | inhouse:calculix | 13843 | 2.66e-06 | 3.65e-15 |  |
| fine | inhouse:standard | 13843 | 1.82e-05 | 3.77e-15 |  |

Caveats from the case's builder:
- The stiffness matrix is singular: a shift-invert solver needs a shift away from zero.
- Rigid modes come out as small positive or negative numbers, not exact zeros. The first elastic mode is in the tens of kHz, so any cut between 1 Hz and 1 kHz separates them.
- A supported-model check that refuses unconstrained studies must let modal runs through.

### cantilever_modal: Cantilever bar: first four bending frequencies

modal, tier T0. Source: Euler-Bernoulli: Blevins, R. D., Formulas for Natural Frequency and Mode Shape (1979), Table 8-1 (lambda_i = beta_i L and mode shapes); Timoshenko: Timoshenko, S. P. (1921) Phil. Mag. 41:744-746, and Han, S. M., Benaroya, H., Wei, T. (1999) 'Dynamics of transversely vibrating beams using four engineering theories', J. Sound Vib. 225:935-988 (frequency equations for each end condition) (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.01 | 8006 | 4009 | 0.005309 | 0.781 | meshed |
| medium | 0.005 | 44123 | 25398 | 0.002869 | 1.18 | meshed |
| fine | 0.0025 | 259252 | 166837 | 0.001532 | 3.52 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 2.16 | cholmod | cpu | 8 | modal participation: the unit motion moves the whole body, supported nodes included (what a base excitation does); CalculiX leaves the supported nodes out, so its participation factors and effective masses differ slightly from these on the same mesh; eigen solves use a float64 factorization (prec... |
| coarse | inhouse:standard | ran | 0.974 | cholmod | cpu | 8 | modal participation: the unit motion moves the whole body, supported nodes included (what a base excitation does); CalculiX leaves the supported nodes out, so its participation factors and effective masses differ slightly from these on the same mesh; eigen solves use a float64 factorization (prec... |
| coarse | ccx | ran | 1.66 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| medium | inhouse:calculix | ran | 8.4 | cudss | cuda:1 | 8 | modal participation: the unit motion moves the whole body, supported nodes included (what a base excitation does); CalculiX leaves the supported nodes out, so its participation factors and effective masses differ slightly from these on the same mesh; eigen solves use a float64 factorization (prec... |
| medium | inhouse:standard | ran | 4.7 | cudss | cuda:1 | 8 | modal participation: the unit motion moves the whole body, supported nodes included (what a base excitation does); CalculiX leaves the supported nodes out, so its participation factors and effective masses differ slightly from these on the same mesh; eigen solves use a float64 factorization (prec... |
| medium | ccx | ran | 9.9 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| fine | inhouse:calculix | ran | 22.4 | cudss | cuda:1 | 8 | modal participation: the unit motion moves the whole body, supported nodes included (what a base excitation does); CalculiX leaves the supported nodes out, so its participation factors and effective masses differ slightly from these on the same mesh; eigen solves use a float64 factorization (prec... |
| fine | inhouse:standard | ran | 23.7 | cudss | cuda:1 | 8 | modal participation: the unit motion moves the whole body, supported nodes included (what a base excitation does); CalculiX leaves the supported nodes out, so its participation factors and effective masses differ slightly from these on the same mesh; eigen solves use a float64 factorization (prec... |
| fine | ccx | ran | 88.2 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is binary |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| f1 | 16.71033 Hz | fail 2 % | coarse | 8006 | 16.7335 (+0.139 %) pass | 16.7335 (+0.139 %) pass | 16.7335 (+0.139 %) pass |
|  |  |  | medium | 44123 | 16.72915 (+0.113 %) pass | 16.72915 (+0.113 %) pass | 16.72915 (+0.113 %) pass |
|  |  |  | fine | 259252 | 16.72758 (+0.103 %) pass | 16.72758 (+0.103 %) pass | 16.72758 (+0.103 %) pass |
| f2 | 25.0655 Hz | fail 2 % | coarse | 8006 | 25.08082 (+0.0611 %) pass | 25.08082 (+0.0611 %) pass | 25.08082 (+0.0611 %) pass |
|  |  |  | medium | 44123 | 25.07638 (+0.0434 %) pass | 25.07638 (+0.0434 %) pass | 25.07638 (+0.0434 %) pass |
|  |  |  | fine | 259252 | 25.07425 (+0.0349 %) pass | 25.07425 (+0.0349 %) pass | 25.07425 (+0.0349 %) pass |
| f3 | 104.7219 Hz | fail 2 % | coarse | 8006 | 104.6751 (-0.0446 %) pass | 104.6751 (-0.0446 %) pass | 104.6751 (-0.0446 %) pass |
|  |  |  | medium | 44123 | 104.645 (-0.0734 %) pass | 104.645 (-0.0734 %) pass | 104.645 (-0.0734 %) pass |
|  |  |  | fine | 259252 | 104.6347 (-0.0832 %) pass | 104.6347 (-0.0832 %) pass | 104.6347 (-0.0832 %) pass |
| f4 | 157.0828 Hz | fail 2 % | coarse | 8006 | 156.5247 (-0.355 %) pass | 156.5247 (-0.355 %) pass | 156.5247 (-0.355 %) pass |
|  |  |  | medium | 44123 | 156.4958 (-0.374 %) pass | 156.4958 (-0.374 %) pass | 156.4958 (-0.374 %) pass |
|  |  |  | fine | 259252 | 156.482 (-0.382 %) pass | 156.482 (-0.382 %) pass | 156.482 (-0.382 %) pass |

How some values were read:
- f1: mode 1 of the run [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]
- f2: mode 2 of the run [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]
- f3: mode 3 of the run [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]
- f4: mode 4 of the run [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| f1 | inhouse:calculix | coarse > medium > fine | 0.237 | 1.67 | 4 | monotone | no | 16.72673 | +0.0981 % | 0.00634 % | observed order 1.67 differs from the expected 4 |
| f2 | inhouse:calculix | coarse > medium > fine | 0.451 | 1.22 | 4 | monotone | no | 25.07239 | +0.0275 % | 0.00928 % | observed order 1.22 differs from the expected 4 |
| f3 | inhouse:calculix | coarse > medium > fine | -0.5 | 1.77 | 4 | monotone | no | 104.6297 | -0.088 % | 0.00604 % | observed order 1.77 differs from the expected 4 |
| f4 | inhouse:calculix | coarse > medium > fine | -0.0593 | 1.24 | 4 | monotone | no | 156.4703 | -0.39 % | 0.00935 % | observed order 1.24 differs from the expected 4 |
| f1 | inhouse:standard | coarse > medium > fine | 0.237 | 1.67 | 4 | monotone | no | 16.72673 | +0.0981 % | 0.00634 % | observed order 1.67 differs from the expected 4 |
| f2 | inhouse:standard | coarse > medium > fine | 0.451 | 1.22 | 4 | monotone | no | 25.07239 | +0.0275 % | 0.00928 % | observed order 1.22 differs from the expected 4 |
| f3 | inhouse:standard | coarse > medium > fine | -0.5 | 1.77 | 4 | monotone | no | 104.6297 | -0.088 % | 0.00604 % | observed order 1.77 differs from the expected 4 |
| f4 | inhouse:standard | coarse > medium > fine | -0.0593 | 1.24 | 4 | monotone | no | 156.4703 | -0.39 % | 0.00935 % | observed order 1.24 differs from the expected 4 |
| f1 | ccx | coarse > medium > fine | 0.237 | 1.67 | 4 | monotone | no | 16.72673 | +0.0981 % | 0.00634 % | observed order 1.67 differs from the expected 4 |
| f2 | ccx | coarse > medium > fine | 0.451 | 1.22 | 4 | monotone | no | 25.07239 | +0.0275 % | 0.00928 % | observed order 1.22 differs from the expected 4 |
| f3 | ccx | coarse > medium > fine | -0.5 | 1.77 | 4 | monotone | no | 104.6297 | -0.088 % | 0.00604 % | observed order 1.77 differs from the expected 4 |
| f4 | ccx | coarse > medium > fine | -0.0593 | 1.24 | 4 | monotone | no | 156.4703 | -0.39 % | 0.00935 % | observed order 1.24 differs from the expected 4 |

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | frequency | Worst target | Note |
| --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 8006 | 8.5e-10 | 8.5e-10 |  |
| coarse | inhouse:standard | 8006 | 3.62e-08 | 3.39e-09 |  |
| medium | inhouse:calculix | 44123 | 2.74e-09 | 2.74e-09 |  |
| medium | inhouse:standard | 44123 | 3.51e-09 | 1.3e-09 |  |
| fine | inhouse:calculix | 259252 | 2.75e-09 | 2.75e-09 |  |
| fine | inhouse:standard | 259252 | 3.14e-09 | 3.14e-09 |  |

Caveats from the case's builder:
- The solid is slightly stiffer than the beam at the clamp (no warping, no contraction): the coordinator measured +0.33 to +0.36 % on the first mode with the in-house solver.
- Shear and rotary inertia lower the second modes by about 0.2 % (z) and 0.5 % (y); the targets are plain Euler-Bernoulli and the 2 % band covers both effects.
- The width and height differ on purpose, so no frequency is repeated and the mode order is fixed.

### nafems_fv32: NAFEMS FV32: cantilevered tapered membrane, in-plane modes

modal, tier T1. Source: NAFEMS R0015, Selected Benchmarks for Natural Frequency Analysis (1987), test FV32 (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.5 | 1977 | 906 | 0.0939 | 0.857 | meshed |
| medium | 0.25 | 7221 | 3450 | 0.06013 | 0.751 | meshed |
| fine | 0.125 | 28035 | 13698 | 0.03797 | 0.985 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 0.216 | superlu | cpu | 8 | modal participation: the unit motion moves the whole body, supported nodes included (what a base excitation does); CalculiX leaves the supported nodes out, so its participation factors and effective masses differ slightly from these on the same mesh; eigen solves use a float64 factorization (prec... |
| coarse | inhouse:standard | ran | 0.237 | superlu | cpu | 8 | modal participation: the unit motion moves the whole body, supported nodes included (what a base excitation does); CalculiX leaves the supported nodes out, so its participation factors and effective masses differ slightly from these on the same mesh; eigen solves use a float64 factorization (prec... |
| coarse | ccx | ran | 0.418 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| medium | inhouse:calculix | ran | 0.921 | cholmod | cpu | 8 | modal participation: the unit motion moves the whole body, supported nodes included (what a base excitation does); CalculiX leaves the supported nodes out, so its participation factors and effective masses differ slightly from these on the same mesh; eigen solves use a float64 factorization (prec... |
| medium | inhouse:standard | ran | 0.867 | cholmod | cpu | 8 | modal participation: the unit motion moves the whole body, supported nodes included (what a base excitation does); CalculiX leaves the supported nodes out, so its participation factors and effective masses differ slightly from these on the same mesh; eigen solves use a float64 factorization (prec... |
| medium | ccx | ran | 1.6 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| fine | inhouse:calculix | ran | 2.88 | cudss | cuda:1 | 8 | modal participation: the unit motion moves the whole body, supported nodes included (what a base excitation does); CalculiX leaves the supported nodes out, so its participation factors and effective masses differ slightly from these on the same mesh; eigen solves use a float64 factorization (prec... |
| fine | inhouse:standard | ran | 3.14 | cudss | cuda:1 | 8 | modal participation: the unit motion moves the whole body, supported nodes included (what a base excitation does); CalculiX leaves the supported nodes out, so its participation factors and effective masses differ slightly from these on the same mesh; eigen solves use a float64 factorization (prec... |
| fine | ccx | ran | 6.17 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| f1 | 44.623 Hz | fail 2 % | coarse | 1977 | 44.62199 (-0.00227 %) pass | 44.62198 (-0.00228 %) pass | 44.62199 (-0.00227 %) pass |
|  |  |  | medium | 7221 | 44.61877 (-0.00948 %) pass | 44.61877 (-0.00948 %) pass | 44.61877 (-0.00948 %) pass |
|  |  |  | fine | 28035 | 44.61758 (-0.0122 %) pass | 44.61758 (-0.0122 %) pass | 44.61758 (-0.0122 %) pass |
| f2 | 130.03 Hz | fail 2 % | coarse | 1977 | 130.0313 (+0.000999 %) pass | 130.0311 (+0.000873 %) pass | 130.0313 (+0.000999 %) pass |
|  |  |  | medium | 7221 | 130.0154 (-0.0113 %) pass | 130.0153 (-0.0113 %) pass | 130.0154 (-0.0113 %) pass |
|  |  |  | fine | 28035 | 130.0112 (-0.0144 %) pass | 130.0112 (-0.0144 %) pass | 130.0112 (-0.0144 %) pass |
| f3 | 162.7 Hz | fail 2 % | coarse | 1977 | 162.6965 (-0.00214 %) pass | 162.6965 (-0.00215 %) pass | 162.6965 (-0.00214 %) pass |
|  |  |  | medium | 7221 | 162.6913 (-0.00537 %) pass | 162.6913 (-0.00537 %) pass | 162.6913 (-0.00537 %) pass |
|  |  |  | fine | 28035 | 162.6895 (-0.00648 %) pass | 162.6895 (-0.00648 %) pass | 162.6895 (-0.00648 %) pass |
| f4 | 246.05 Hz | fail 2 % | coarse | 1977 | 246.0462 (-0.00156 %) pass | 246.0444 (-0.00226 %) pass | 246.0462 (-0.00156 %) pass |
|  |  |  | medium | 7221 | 245.9958 (-0.022 %) pass | 245.9957 (-0.0221 %) pass | 245.9958 (-0.022 %) pass |
|  |  |  | fine | 28035 | 245.9881 (-0.0252 %) pass | 245.9881 (-0.0252 %) pass | 245.9881 (-0.0252 %) pass |
| f5 | 379.9 Hz | fail 2 % | coarse | 1977 | 379.8702 (-0.00786 %) pass | 379.8612 (-0.0102 %) pass | 379.8702 (-0.00786 %) pass |
|  |  |  | medium | 7221 | 379.7332 (-0.0439 %) pass | 379.7326 (-0.0441 %) pass | 379.7332 (-0.0439 %) pass |
|  |  |  | fine | 28035 | 379.7191 (-0.0476 %) pass | 379.719 (-0.0476 %) pass | 379.7191 (-0.0476 %) pass |
| f6 | 391.44 Hz | fail 2 % | coarse | 1977 | 391.4292 (-0.00276 %) pass | 391.4284 (-0.00296 %) pass | 391.4292 (-0.00276 %) pass |
|  |  |  | medium | 7221 | 391.4107 (-0.00748 %) pass | 391.4107 (-0.00749 %) pass | 391.4107 (-0.00748 %) pass |
|  |  |  | fine | 28035 | 391.4055 (-0.00882 %) pass | 391.4055 (-0.00882 %) pass | 391.4055 (-0.00882 %) pass |

How some values were read:
- f1: mode 1 of the run [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]
- f2: mode 2 of the run [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]
- f3: mode 3 of the run [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]
- f4: mode 4 of the run [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]
- f5: mode 5 of the run [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]
- f6: mode 6 of the run [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| f1 | inhouse:calculix | coarse > medium > fine | -1.84 | 2.27 | 4 | monotone | no | 44.61693 | -0.0136 % | 0.00182 % | observed order 2.27 differs from the expected 4 |
| f2 | inhouse:calculix | coarse > medium > fine | -2.94 | 3.05 | 4 | monotone | no | 130.0099 | -0.0155 % | 0.0013 % | observed order 3.05 differs from the expected 4 |
| f3 | inhouse:calculix | coarse > medium > fine | -1.22 | 2.43 | 4 | monotone | no | 162.6886 | -0.00702 % | 0.000678 % | observed order 2.43 differs from the expected 4 |
| f4 | inhouse:calculix | coarse > medium > fine | -3.05 | 4.22 | 4 | monotone | no | 245.9868 | -0.0257 % | 0.000659 % | observed order 4.22 differs from the expected 4 |
| f5 | inhouse:calculix | coarse > medium > fine | -1.98 | 5.11 | 4 | monotone | no | 379.7176 | -0.048 % | 0.000492 % | observed order 5.11 differs from the expected 4 |
| f6 | inhouse:calculix | coarse > medium > fine | -1.28 | 2.85 | 4 | monotone | no | 391.4035 | -0.00932 % | 0.000619 % | observed order 2.85 differs from the expected 4 |
| f1 | inhouse:standard | coarse > medium > fine | -1.84 | 2.26 | 4 | monotone | no | 44.61693 | -0.0136 % | 0.00182 % | observed order 2.26 differs from the expected 4 |
| f2 | inhouse:standard | coarse > medium > fine | -3.09 | 3.04 | 4 | monotone | no | 130.0099 | -0.0155 % | 0.00131 % | observed order 3.04 differs from the expected 4 |
| f3 | inhouse:standard | coarse > medium > fine | -1.21 | 2.42 | 4 | monotone | no | 162.6886 | -0.00702 % | 0.00068 % | observed order 2.42 differs from the expected 4 |
| f4 | inhouse:standard | coarse > medium > fine | -2.65 | 4.18 | 4 | monotone | yes | 245.9868 | -0.0257 % | 0.000663 % |  |
| f5 | inhouse:standard | coarse > medium > fine | -1.69 | 5.06 | 4 | monotone | no | 379.7176 | -0.048 % | 0.000483 % | observed order 5.06 differs from the expected 4 |
| f6 | inhouse:standard | coarse > medium > fine | -1.2 | 2.79 | 4 | monotone | no | 391.4035 | -0.00933 % | 0.000638 % | observed order 2.79 differs from the expected 4 |
| f1 | ccx | coarse > medium > fine | -1.84 | 2.27 | 4 | monotone | no | 44.61693 | -0.0136 % | 0.00182 % | observed order 2.27 differs from the expected 4 |
| f2 | ccx | coarse > medium > fine | -2.94 | 3.05 | 4 | monotone | no | 130.0099 | -0.0155 % | 0.0013 % | observed order 3.05 differs from the expected 4 |
| f3 | ccx | coarse > medium > fine | -1.22 | 2.43 | 4 | monotone | no | 162.6886 | -0.00702 % | 0.000678 % | observed order 2.43 differs from the expected 4 |
| f4 | ccx | coarse > medium > fine | -3.05 | 4.22 | 4 | monotone | no | 245.9868 | -0.0257 % | 0.000659 % | observed order 4.22 differs from the expected 4 |
| f5 | ccx | coarse > medium > fine | -1.98 | 5.11 | 4 | monotone | no | 379.7176 | -0.048 % | 0.000492 % | observed order 5.11 differs from the expected 4 |
| f6 | ccx | coarse > medium > fine | -1.28 | 2.85 | 4 | monotone | no | 391.4035 | -0.00932 % | 0.000619 % | observed order 2.85 differs from the expected 4 |

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | frequency | Worst target | Note |
| --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 1977 | 2.3e-11 | 2.3e-11 |  |
| coarse | inhouse:standard | 1977 | 5.37e-05 | 2.35e-05 |  |
| medium | inhouse:calculix | 7221 | 1.64e-11 | 1.64e-11 |  |
| medium | inhouse:standard | 7221 | 3.98e-06 | 1.63e-06 |  |
| fine | inhouse:calculix | 28035 | 2.62e-11 | 2.62e-11 |  |
| fine | inhouse:standard | 28035 | 2.45e-07 | 1.02e-07 |  |

Caveats from the case's builder:
- Do not hold u_z on both faces: that is plane strain and raises the frequencies by up to about 4.8 %.
- Without the mid-plane support the plate's out-of-plane bending modes come first and the numbering is lost.
- The root holds u_x and u_y only. Fixing u_z there as well changes little but is not the definition.
- No published three-dimensional solid result was found, so the solid's own offset is not known.

### nafems_fv52: NAFEMS FV52: simply supported thick square plate (solid)

modal, tier T1. Source: NAFEMS R0015, Selected Benchmarks for Natural Frequency Analysis (1987), test FV52 (paid). Targets read from verify/targets.yaml.

- Needs: edge support between 'bottom' and 'side_x0' (applied by the harness; see the runs below for how)
- Needs: edge support between 'bottom' and 'side_x1' (applied by the harness; see the runs below for how)
- Needs: edge support between 'bottom' and 'side_y0' (applied by the harness; see the runs below for how)
- Needs: edge support between 'bottom' and 'side_y1' (applied by the harness; see the runs below for how)

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 1 | 1875 | 894 | 0.4818 | 0.653 | meshed |
| medium | 0.5 | 8207 | 4432 | 0.2826 | 0.78 | meshed |
| fine | 0.35 | 21074 | 12119 | 0.2021 | 1.09 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 0.604 | superlu | cpu | 8 | modal participation: the unit motion moves the whole body, supported nodes included (what a base excitation does); CalculiX leaves the supported nodes out, so its participation factors and effective masses differ slightly from these on the same mesh; eigen solves use a float64 factorization (prec... |
| coarse | inhouse:standard | ran | 0.626 | superlu | cpu | 8 | modal participation: the unit motion moves the whole body, supported nodes included (what a base excitation does); CalculiX leaves the supported nodes out, so its participation factors and effective masses differ slightly from these on the same mesh; eigen solves use a float64 factorization (prec... |
| coarse | ccx | ran | 0.746 | MUMPS | cpu | 8 | harness-written deck: results read from the .frd file |
| medium | inhouse:calculix | ran | 2.7 | cholmod | cpu | 8 | modal participation: the unit motion moves the whole body, supported nodes included (what a base excitation does); CalculiX leaves the supported nodes out, so its participation factors and effective masses differ slightly from these on the same mesh; eigen solves use a float64 factorization (prec... |
| medium | inhouse:standard | ran | 2.41 | cholmod | cpu | 8 | modal participation: the unit motion moves the whole body, supported nodes included (what a base excitation does); CalculiX leaves the supported nodes out, so its participation factors and effective masses differ slightly from these on the same mesh; eigen solves use a float64 factorization (prec... |
| medium | ccx | ran | 2.94 | MUMPS | cpu | 8 | harness-written deck: results read from the .frd file |
| fine | inhouse:calculix | ran | 6.65 | cudss | cuda:1 | 8 | modal participation: the unit motion moves the whole body, supported nodes included (what a base excitation does); CalculiX leaves the supported nodes out, so its participation factors and effective masses differ slightly from these on the same mesh; eigen solves use a float64 factorization (prec... |
| fine | inhouse:standard | ran | 6.76 | cudss | cuda:1 | 8 | modal participation: the unit motion moves the whole body, supported nodes included (what a base excitation does); CalculiX leaves the supported nodes out, so its participation factors and effective masses differ slightly from these on the same mesh; eigen solves use a float64 factorization (prec... |
| fine | ccx | ran | 9.01 | MUMPS | cpu | 8 | harness-written deck: results read from the .frd file |

How the extensions were applied:
- edge support: uz = 0 on the 21 nodes of the edge between 'bottom' and 'side_x0', given to the in-house runner as a displacement support on an extra face id (7) that stands for those nodes
- edge support: uz = 0 on the 21 nodes of the edge between 'bottom' and 'side_x0', written as a node set with *BOUNDARY before the first step of a harness-written deck
- edge support: uz = 0 on the 21 nodes of the edge between 'bottom' and 'side_x1', given to the in-house runner as a displacement support on an extra face id (8) that stands for those nodes
- edge support: uz = 0 on the 21 nodes of the edge between 'bottom' and 'side_x1', written as a node set with *BOUNDARY before the first step of a harness-written deck
- edge support: uz = 0 on the 21 nodes of the edge between 'bottom' and 'side_y0', given to the in-house runner as a displacement support on an extra face id (9) that stands for those nodes
- edge support: uz = 0 on the 21 nodes of the edge between 'bottom' and 'side_y0', written as a node set with *BOUNDARY before the first step of a harness-written deck
- edge support: uz = 0 on the 21 nodes of the edge between 'bottom' and 'side_y1', given to the in-house runner as a displacement support on an extra face id (10) that stands for those nodes
- edge support: uz = 0 on the 21 nodes of the edge between 'bottom' and 'side_y1', written as a node set with *BOUNDARY before the first step of a harness-written deck
- edge support: uz = 0 on the 41 nodes of the edge between 'bottom' and 'side_x0', given to the in-house runner as a displacement support on an extra face id (7) that stands for those nodes
- edge support: uz = 0 on the 41 nodes of the edge between 'bottom' and 'side_x0', written as a node set with *BOUNDARY before the first step of a harness-written deck
- edge support: uz = 0 on the 41 nodes of the edge between 'bottom' and 'side_x1', given to the in-house runner as a displacement support on an extra face id (8) that stands for those nodes
- edge support: uz = 0 on the 41 nodes of the edge between 'bottom' and 'side_x1', written as a node set with *BOUNDARY before the first step of a harness-written deck
- edge support: uz = 0 on the 41 nodes of the edge between 'bottom' and 'side_y0', given to the in-house runner as a displacement support on an extra face id (9) that stands for those nodes
- edge support: uz = 0 on the 41 nodes of the edge between 'bottom' and 'side_y0', written as a node set with *BOUNDARY before the first step of a harness-written deck
- edge support: uz = 0 on the 41 nodes of the edge between 'bottom' and 'side_y1', given to the in-house runner as a displacement support on an extra face id (10) that stands for those nodes
- edge support: uz = 0 on the 41 nodes of the edge between 'bottom' and 'side_y1', written as a node set with *BOUNDARY before the first step of a harness-written deck
- edge support: uz = 0 on the 59 nodes of the edge between 'bottom' and 'side_x0', given to the in-house runner as a displacement support on an extra face id (7) that stands for those nodes
- edge support: uz = 0 on the 59 nodes of the edge between 'bottom' and 'side_x0', written as a node set with *BOUNDARY before the first step of a harness-written deck
- edge support: uz = 0 on the 59 nodes of the edge between 'bottom' and 'side_x1', given to the in-house runner as a displacement support on an extra face id (8) that stands for those nodes
- edge support: uz = 0 on the 59 nodes of the edge between 'bottom' and 'side_x1', written as a node set with *BOUNDARY before the first step of a harness-written deck
- edge support: uz = 0 on the 59 nodes of the edge between 'bottom' and 'side_y0', given to the in-house runner as a displacement support on an extra face id (9) that stands for those nodes
- edge support: uz = 0 on the 59 nodes of the edge between 'bottom' and 'side_y0', written as a node set with *BOUNDARY before the first step of a harness-written deck
- edge support: uz = 0 on the 59 nodes of the edge between 'bottom' and 'side_y1', given to the in-house runner as a displacement support on an extra face id (10) that stands for those nodes
- edge support: uz = 0 on the 59 nodes of the edge between 'bottom' and 'side_y1', written as a node set with *BOUNDARY before the first step of a harness-written deck

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rigid_modes | 3 1 | fail 0.5 1 | coarse | 1875 | 3 (+0 %) pass | 3 (+0 %) pass | 3 (+0 %) pass |
|  |  |  | medium | 8207 | 3 (+0 %) pass | 3 (+0 %) pass | 3 (+0 %) pass |
|  |  |  | fine | 21074 | 3 (+0 %) pass | 3 (+0 %) pass | 3 (+0 %) pass |
| f1 | 45.897 Hz | warn 2 %, fail 8 % | coarse | 1875 | 43.97869 (-4.18 %) pass (warn) | 43.97769 (-4.18 %) pass (warn) | 43.97869 (-4.18 %) pass (warn) |
|  |  |  | medium | 8207 | 43.32334 (-5.61 %) pass (warn) | 43.32323 (-5.61 %) pass (warn) | 43.32334 (-5.61 %) pass (warn) |
|  |  |  | fine | 21074 | 43.06723 (-6.17 %) pass (warn) | 43.0672 (-6.17 %) pass (warn) | 43.06723 (-6.17 %) pass (warn) |
| f2 | 109.44 Hz | warn 2 %, fail 8 % | coarse | 1875 | 106.4934 (-2.69 %) pass (warn) | 106.4799 (-2.7 %) pass (warn) | 106.4934 (-2.69 %) pass (warn) |
|  |  |  | medium | 8207 | 104.0762 (-4.9 %) pass (warn) | 104.0747 (-4.9 %) pass (warn) | 104.0762 (-4.9 %) pass (warn) |
|  |  |  | fine | 21074 | 103.0955 (-5.8 %) pass (warn) | 103.0951 (-5.8 %) pass (warn) | 103.0955 (-5.8 %) pass (warn) |
| f3 | 109.44 Hz | warn 2 %, fail 8 % | coarse | 1875 | 106.5926 (-2.6 %) pass (warn) | 106.5787 (-2.61 %) pass (warn) | 106.5926 (-2.6 %) pass (warn) |
|  |  |  | medium | 8207 | 104.09 (-4.89 %) pass (warn) | 104.0885 (-4.89 %) pass (warn) | 104.09 (-4.89 %) pass (warn) |
|  |  |  | fine | 21074 | 103.1265 (-5.77 %) pass (warn) | 103.126 (-5.77 %) pass (warn) | 103.1265 (-5.77 %) pass (warn) |
| f4 | 167.89 Hz | warn 2 %, fail 8 % | coarse | 1875 | 160.8059 (-4.22 %) pass (warn) | 160.761 (-4.25 %) pass (warn) | 160.8059 (-4.22 %) pass (warn) |
|  |  |  | medium | 8207 | 155.3046 (-7.5 %) pass (warn) | 155.2996 (-7.5 %) pass (warn) | 155.3046 (-7.5 %) pass (warn) |
|  |  |  | fine | 21074 | 153.0809 (-8.82 %) MISS | 153.0794 (-8.82 %) MISS | 153.0809 (-8.82 %) MISS |
| f5 | 193.59 Hz | fail 2 % | coarse | 1875 | 193.6061 (+0.00832 %) pass | 193.6046 (+0.00757 %) pass | 193.6061 (+0.00832 %) pass |
|  |  |  | medium | 8207 | 193.5925 (+0.00128 %) pass | 193.5922 (+0.00116 %) pass | 193.5925 (+0.00128 %) pass |
|  |  |  | fine | 21074 | 193.5902 (+0.000123 %) pass | 193.5902 (+9.89e-05 %) pass | 193.5902 (+0.000123 %) pass |
| f6 | 206.19 Hz | fail 2 % | coarse | 1875 | 206.0965 (-0.0453 %) pass | 206.094 (-0.0466 %) pass | 206.0965 (-0.0453 %) pass |
|  |  |  | medium | 8207 | 206.071 (-0.0577 %) pass | 206.0707 (-0.0579 %) pass | 206.071 (-0.0577 %) pass |
|  |  |  | fine | 21074 | 206.0635 (-0.0613 %) pass | 206.0635 (-0.0614 %) pass | 206.0635 (-0.0613 %) pass |
| f7 | 206.19 Hz | fail 2 % | coarse | 1875 | 206.0957 (-0.0458 %) pass | 206.0932 (-0.047 %) pass | 206.0957 (-0.0458 %) pass |
|  |  |  | medium | 8207 | 206.071 (-0.0577 %) pass | 206.0707 (-0.0579 %) pass | 206.071 (-0.0577 %) pass |
|  |  |  | fine | 21074 | 206.0633 (-0.0615 %) pass | 206.0632 (-0.0615 %) pass | 206.0633 (-0.0615 %) pass |

How some values were read:
- f1: mode 4 of the run [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]
- f2: mode 5 of the run [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]
- f3: mode 6 of the run [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]
- f4: mode 7 of the run [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]
- f5: nearest unclaimed mode: mode 10 of the run [inhouse:calculix fine, inhouse:standard fine, ccx fine]
- f5: nearest unclaimed mode: mode 8 of the run [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium]
- f6: nearest unclaimed mode: mode 12 of the run [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]
- f7: nearest unclaimed mode: mode 11 of the run [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| f1 | inhouse:calculix | coarse > medium > fine | -0.457 | 1.07 | 4 | monotone | no | 42.47652 | -7.45 % | 1.71 % | observed order 1.07 differs from the expected 4 |
| f2 | inhouse:calculix | coarse > medium > fine | -0.905 | 0.991 | 4 | monotone | no | 100.607 | -8.07 % | 3.02 % | observed order 0.991 differs from the expected 4 |
| f3 | inhouse:calculix | coarse > medium > fine | -0.941 | 1.11 | 4 | monotone | no | 100.9828 | -7.73 % | 2.6 % | observed order 1.11 differs from the expected 4 |
| f4 | inhouse:calculix | coarse > medium > fine | -0.87 | 0.999 | 4 | monotone | no | 147.4914 | -12.1 % | 4.56 % | observed order 0.999 differs from the expected 4 |
| f5 | inhouse:calculix | coarse > medium > fine | 4.72 | 2.96 | 4 | monotone | no | 193.5889 | -0.000557 % | 0.000851 % | observed order 2.96 differs from the expected 4 |
| f6 | inhouse:calculix | coarse > medium > fine | -0.357 | 1.7 | 4 | monotone | no | 206.0538 | -0.0661 % | 0.00593 % | observed order 1.7 differs from the expected 4 |
| f7 | inhouse:calculix | coarse > medium > fine | -0.348 | 1.58 | 4 | monotone | no | 206.0523 | -0.0668 % | 0.00665 % | observed order 1.58 differs from the expected 4 |
| f1 | inhouse:standard | coarse > medium > fine | -0.456 | 1.07 | 4 | monotone | no | 42.47515 | -7.46 % | 1.72 % | observed order 1.07 differs from the expected 4 |
| f2 | inhouse:standard | coarse > medium > fine | -0.899 | 0.982 | 4 | monotone | no | 100.583 | -8.09 % | 3.05 % | observed order 0.982 differs from the expected 4 |
| f3 | inhouse:standard | coarse > medium > fine | -0.935 | 1.1 | 4 | monotone | no | 100.9655 | -7.74 % | 2.62 % | observed order 1.1 differs from the expected 4 |
| f4 | inhouse:standard | coarse > medium > fine | -0.862 | 0.986 | 4 | monotone | no | 147.4149 | -12.2 % | 4.63 % | observed order 0.986 differs from the expected 4 |
| f5 | inhouse:standard | coarse > medium > fine | 4.86 | 2.93 | 4 | monotone | no | 193.589 | -0.000534 % | 0.000791 % | observed order 2.93 differs from the expected 4 |
| f6 | inhouse:standard | coarse > medium > fine | -0.326 | 1.58 | 4 | monotone | no | 206.0531 | -0.0664 % | 0.00629 % | observed order 1.58 differs from the expected 4 |
| f7 | inhouse:standard | coarse > medium > fine | -0.318 | 1.45 | 4 | monotone | no | 206.0513 | -0.0673 % | 0.00724 % | observed order 1.45 differs from the expected 4 |
| f1 | ccx | coarse > medium > fine | -0.457 | 1.07 | 4 | monotone | no | 42.47652 | -7.45 % | 1.71 % | observed order 1.07 differs from the expected 4 |
| f2 | ccx | coarse > medium > fine | -0.905 | 0.991 | 4 | monotone | no | 100.607 | -8.07 % | 3.02 % | observed order 0.991 differs from the expected 4 |
| f3 | ccx | coarse > medium > fine | -0.941 | 1.11 | 4 | monotone | no | 100.9828 | -7.73 % | 2.6 % | observed order 1.11 differs from the expected 4 |
| f4 | ccx | coarse > medium > fine | -0.87 | 0.999 | 4 | monotone | no | 147.4914 | -12.1 % | 4.56 % | observed order 0.999 differs from the expected 4 |
| f5 | ccx | coarse > medium > fine | 4.72 | 2.96 | 4 | monotone | no | 193.5889 | -0.000557 % | 0.000851 % | observed order 2.96 differs from the expected 4 |
| f6 | ccx | coarse > medium > fine | -0.357 | 1.7 | 4 | monotone | no | 206.0538 | -0.0661 % | 0.00593 % | observed order 1.7 differs from the expected 4 |
| f7 | ccx | coarse > medium > fine | -0.348 | 1.58 | 4 | monotone | no | 206.0523 | -0.0668 % | 0.00665 % | observed order 1.58 differs from the expected 4 |

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | frequency | Worst target | Note |
| --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 1875 | 5.95e-10 | 5.95e-10 |  |
| coarse | inhouse:standard | 1875 | 0.00062 | 0.000279 |  |
| medium | inhouse:calculix | 8207 | 4.72e-10 | 4.72e-10 |  |
| medium | inhouse:standard | 8207 | 7.65e-05 | 3.25e-05 |  |
| fine | inhouse:calculix | 21074 | 3.41e-10 | 3.41e-10 |  |
| fine | inhouse:standard | 21074 | 2.25e-05 | 9.5e-06 |  |

Caveats from the case's builder:
- The supports are edges, which StudySpec cannot select: they are in ``extensions``. Holding the whole side faces or the whole bottom face is a different problem.
- A line support on a solid is singular. The bending frequencies keep dropping as the mesh is refined (published solids end 3 to 5 % below the target), so this case does not converge to its reference and must not be used for a convergence-order check.
- The published list leaves out a pair of bending modes (1,3)/(3,1) near 204.8 Hz by Mindlin theory, a little lower in a solid. It falls among the in-plane modes, so those are matched by nearest frequency and not by number.
- The model floats in plane: the solver needs a shift, as for a free body.
- Second free source for the same numbers: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/vmp09t52.html

### slab_1d_convection: Plane wall with a fixed temperature and a convective face

thermal, tier T0. Source: One-dimensional steady conduction and extended-surface (fin) theory, e.g. Incropera et al., Fundamentals of Heat and Mass Transfer, chapters 3.1-3.6, plane wall with convection (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.05 | 2044 | 1082 | 0.006136 | 0.674 | meshed |
| medium | 0.025 | 2044 | 1082 | 0.006136 | 0.633 | meshed; identical to coarse |
| fine | 0.0125 | 2044 | 1082 | 0.006136 | 0.646 | meshed; identical to coarse |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 0.0672 | superlu | cpu | 8 | thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage |
| coarse | inhouse:standard | ran | 0.0424 | superlu | cpu | 8 | thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage |
| coarse | ccx | ran | 0.241 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| medium | inhouse:calculix | ran | - | superlu | cpu | 8 | thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage; identical mesh to level 'coarse': results copied, not solved again |
| medium | inhouse:standard | ran | - | superlu | cpu | 8 | thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage; identical mesh to level 'coarse': results copied, not solved again |
| medium | ccx | ran | - | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII; identical mesh to level 'coarse': results copied, not solved again |
| fine | inhouse:calculix | ran | - | superlu | cpu | 8 | thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage; identical mesh to level 'coarse': results copied, not solved again |
| fine | inhouse:standard | ran | - | superlu | cpu | 8 | thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage; identical mesh to level 'coarse': results copied, not solved again |
| fine | ccx | ran | - | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII; identical mesh to level 'coarse': results copied, not solved again |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| t_cooled | 359.8167 K | warn 8e-07 K, fail 0.008 K | coarse | 2044 | 359.8167 (-5.21e-13 %) pass | 359.8167 (-2.53e-13 %) pass | 359.8167 (+9.26e-10 %) pass |
|  |  |  | medium | 2044 | 359.8167 (-5.21e-13 %) pass | 359.8167 (-2.53e-13 %) pass | 359.8167 (+9.26e-10 %) pass |
|  |  |  | fine | 2044 | 359.8167 (-5.21e-13 %) pass | 359.8167 (-2.53e-13 %) pass | 359.8167 (+9.26e-10 %) pass |
| t_mid | 366.4833 K | warn 8e-07 K, fail 0.008 K | coarse | 2044 | 366.4833 (-4.34e-13 %) pass | 366.4833 (-3.41e-13 %) pass | 366.4833 (+5.38e-10 %) pass |
|  |  |  | medium | 2044 | 366.4833 (-4.34e-13 %) pass | 366.4833 (-3.41e-13 %) pass | 366.4833 (+5.38e-10 %) pass |
|  |  |  | fine | 2044 | 366.4833 (-4.34e-13 %) pass | 366.4833 (-3.41e-13 %) pass | 366.4833 (+5.38e-10 %) pass |
| heat_in_hot | 16.66667 W | fail 2 % | coarse | 2044 | 16.66667 (+2.72e-11 %) pass | 16.66667 (+2.12e-11 %) pass | 16.66667 (-8.2e-07 %) pass |
|  |  |  | medium | 2044 | 16.66667 (+2.72e-11 %) pass | 16.66667 (+2.12e-11 %) pass | 16.66667 (-8.2e-07 %) pass |
|  |  |  | fine | 2044 | 16.66667 (+2.72e-11 %) pass | 16.66667 (+2.12e-11 %) pass | 16.66667 (-8.2e-07 %) pass |
| heat_in_cooled | -16.66667 W | fail 2 % | coarse | 2044 | -16.66667 (+4.8e-12 %) pass | -16.66667 (+5.56e-12 %) pass | -16.6665 (+0.001 %) pass |
|  |  |  | medium | 2044 | -16.66667 (+4.8e-12 %) pass | -16.66667 (+5.56e-12 %) pass | -16.6665 (+0.001 %) pass |
|  |  |  | fine | 2044 | -16.66667 (+4.8e-12 %) pass | -16.66667 (+5.56e-12 %) pass | -16.6665 (+0.001 %) pass |

How some values were read:
- heat_in_cooled: minus the surface integral of the recovered nodal heat flux over the face [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]
- heat_in_hot: sum of the nodal heat the fixed temperature supplies on the face [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | temperature | Worst target | Note |
| --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 2044 | 3.75e-10 | 1e-05 |  |
| coarse | inhouse:standard | 2044 | 3.75e-10 | 1e-05 |  |

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a thermal study (conductivity 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces

Caveats from the case's builder:
- The temperature must be exact on every mesh, so a miss here is a formulation or unit error and not a mesh error. The bands scale with the 80 K span, not with the absolute temperature.
- Heat flow is counted positive into the body.

### slab_1d_generation: Plane wall with uniform heat generation

thermal, tier T0. Source: One-dimensional steady conduction and extended-surface (fin) theory, e.g. Incropera et al., Fundamentals of Heat and Mass Transfer, chapters 3.1-3.6, plane wall with uniform generation (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.05 | 2044 | 1082 | 0.006136 | 0.709 | meshed |
| medium | 0.025 | 2044 | 1082 | 0.006136 | 0.672 | meshed; identical to coarse |
| fine | 0.0125 | 2044 | 1082 | 0.006136 | 0.652 | meshed; identical to coarse |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 0.0555 | superlu | cpu | 8 | thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage |
| coarse | inhouse:standard | ran | 0.0321 | superlu | cpu | 8 | thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage |
| coarse | ccx | ran | 0.26 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| medium | inhouse:calculix | ran | - | superlu | cpu | 8 | thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage; identical mesh to level 'coarse': results copied, not solved again |
| medium | inhouse:standard | ran | - | superlu | cpu | 8 | thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage; identical mesh to level 'coarse': results copied, not solved again |
| medium | ccx | ran | - | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII; identical mesh to level 'coarse': results copied, not solved again |
| fine | inhouse:calculix | ran | - | superlu | cpu | 8 | thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage; identical mesh to level 'coarse': results copied, not solved again |
| fine | inhouse:standard | ran | - | superlu | cpu | 8 | thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage; identical mesh to level 'coarse': results copied, not solved again |
| fine | ccx | ran | - | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII; identical mesh to level 'coarse': results copied, not solved again |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| t_centre | 318.15 K | warn 2.5e-07 K, fail 0.0025 K | coarse | 2044 | 318.15 (+0 %) pass | 318.15 (+0 %) pass | 318.15 (-3.1e-10 %) pass |
|  |  |  | medium | 2044 | 318.15 (+0 %) pass | 318.15 (+0 %) pass | 318.15 (-3.1e-10 %) pass |
|  |  |  | fine | 2044 | 318.15 (+0 %) pass | 318.15 (+0 %) pass | 318.15 (-3.1e-10 %) pass |
| t_quarter | 311.9 K | warn 2.5e-07 K, fail 0.0025 K | coarse | 2044 | 311.9 (+0 %) pass | 311.9 (+0 %) pass | 311.9 (+6.67e-10 %) pass |
|  |  |  | medium | 2044 | 311.9 (+0 %) pass | 311.9 (+0 %) pass | 311.9 (+6.67e-10 %) pass |
|  |  |  | fine | 2044 | 311.9 (+0 %) pass | 311.9 (+0 %) pass | 311.9 (+6.67e-10 %) pass |
| heat_in_x0 | -125 W | fail 2 % | coarse | 2044 | -125 (-2.03e-12 %) pass | -125 (-2.03e-12 %) pass | -125 (+2.92e-06 %) pass |
|  |  |  | medium | 2044 | -125 (-2.03e-12 %) pass | -125 (-2.03e-12 %) pass | -125 (+2.92e-06 %) pass |
|  |  |  | fine | 2044 | -125 (-2.03e-12 %) pass | -125 (-2.03e-12 %) pass | -125 (+2.92e-06 %) pass |
| heat_in_x1 | -125 W | fail 2 % | coarse | 2044 | -125 (-1.02e-12 %) pass | -125 (-1.02e-12 %) pass | -125 (-2.91e-06 %) pass |
|  |  |  | medium | 2044 | -125 (-1.02e-12 %) pass | -125 (-1.02e-12 %) pass | -125 (-2.91e-06 %) pass |
|  |  |  | fine | 2044 | -125 (-1.02e-12 %) pass | -125 (-1.02e-12 %) pass | -125 (-2.91e-06 %) pass |

How some values were read:
- heat_in_x0: sum of the nodal heat the fixed temperature supplies on the face [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]
- heat_in_x1: sum of the nodal heat the fixed temperature supplies on the face [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | temperature | Worst target | Note |
| --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 2044 | 2e-10 | 2.92e-08 |  |
| coarse | inhouse:standard | 2044 | 2e-10 | 2.92e-08 |  |

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a thermal study (conductivity 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces

Caveats from the case's builder:
- InternalHeat is a total power in W, not a power density.
- Taking the heat flow from element fluxes at the face gives an approximation; the nodal heat reactions give the exact 125 W. The band allows for the first.

### pin_fin: Pin fin with convection from its side

thermal, tier T1. Source: One-dimensional steady conduction and extended-surface (fin) theory, e.g. Incropera et al., Fundamentals of Heat and Mass Transfer, chapters 3.1-3.6, fins of uniform cross-section, adiabatic tip (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.005 | 8606 | 4881 | 0.001172 | 0.79 | meshed |
| medium | 0.0025 | 8606 | 4881 | 0.001172 | 0.758 | meshed; identical to coarse |
| fine | 0.00125 | 29263 | 18196 | 0.0007557 | 1 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 0.169 | cholmod | cpu | 8 | thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage |
| coarse | inhouse:standard | ran | 0.141 | cholmod | cpu | 8 | thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage |
| coarse | ccx | ran | 0.733 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| medium | inhouse:calculix | ran | - | cholmod | cpu | 8 | thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage; identical mesh to level 'coarse': results copied, not solved again |
| medium | inhouse:standard | ran | - | cholmod | cpu | 8 | thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage; identical mesh to level 'coarse': results copied, not solved again |
| medium | ccx | ran | - | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII; identical mesh to level 'coarse': results copied, not solved again |
| fine | inhouse:calculix | ran | 0.612 | cholmod | cpu | 8 | thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage |
| fine | inhouse:standard | ran | 0.593 | cholmod | cpu | 8 | thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage |
| fine | ccx | ran | 3.04 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| t_tip | 356.6123 K | fail 0.8 K | coarse | 8606 | 356.624 (+0.00329 %) pass | 356.6241 (+0.00332 %) pass | 356.624 (+0.00329 %) pass |
|  |  |  | medium | 8606 | 356.624 (+0.00329 %) pass | 356.6241 (+0.00332 %) pass | 356.624 (+0.00329 %) pass |
|  |  |  | fine | 29263 | 356.6243 (+0.00337 %) pass | 356.6243 (+0.00337 %) pass | 356.6243 (+0.00337 %) pass |
| t_mid | 360.6201 K | fail 0.8 K | coarse | 8606 | 360.6321 (+0.00331 %) pass | 360.6322 (+0.00333 %) pass | 360.6321 (+0.00331 %) pass |
|  |  |  | medium | 8606 | 360.6321 (+0.00331 %) pass | 360.6322 (+0.00333 %) pass | 360.6321 (+0.00331 %) pass |
|  |  |  | fine | 29263 | 360.6323 (+0.00337 %) pass | 360.6323 (+0.00337 %) pass | 360.6323 (+0.00337 %) pass |
| heat_in_base | 5.410182 W | fail 2 % | coarse | 8606 | 5.409402 (-0.0144 %) pass | 5.40937 (-0.015 %) pass | 5.409402 (-0.0144 %) pass |
|  |  |  | medium | 8606 | 5.409402 (-0.0144 %) pass | 5.40937 (-0.015 %) pass | 5.409402 (-0.0144 %) pass |
|  |  |  | fine | 29263 | 5.409451 (-0.0135 %) pass | 5.409446 (-0.0136 %) pass | 5.409451 (-0.0135 %) pass |

How some values were read:
- heat_in_base: sum of the nodal heat the fixed temperature supplies on the face [inhouse:calculix coarse, inhouse:standard coarse, ccx coarse, inhouse:calculix medium, inhouse:standard medium, ccx medium, inhouse:calculix fine, inhouse:standard fine, ccx fine]

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| t_tip | inhouse:calculix | coarse > fine | -0.0489 | - | 3 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| t_mid | inhouse:calculix | coarse > fine | -0.0372 | - | 3 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| heat_in_base | inhouse:calculix | coarse > fine | 0.146 | - | - | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| t_tip | inhouse:standard | coarse > fine | -0.0333 | - | 3 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| t_mid | inhouse:standard | coarse > fine | -0.0254 | - | 3 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| heat_in_base | inhouse:standard | coarse > fine | 0.224 | - | - | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| t_tip | ccx | coarse > fine | -0.0489 | - | 3 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| t_mid | ccx | coarse > fine | -0.0372 | - | 3 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |
| heat_in_base | ccx | coarse > fine | 0.146 | - | - | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | temperature | Worst target | Note |
| --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 8606 | 3.04e-10 | 1.27e-09 |  |
| coarse | inhouse:standard | 8606 | 6.19e-06 | 6.05e-06 |  |
| fine | inhouse:calculix | 29263 | 3.05e-10 | 1.27e-08 |  |
| fine | inhouse:standard | 29263 | 1.01e-06 | 9.25e-07 |  |

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a thermal study (conductivity 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces

Caveats from the case's builder:
- Fin theory assumes a uniform temperature over the section. The Biot number h r / k is 6.3e-04, so the 3D difference is far below the band.
- The tip is insulated (no condition). Convection on the tip too is a different closed form.
- A faceted cylinder has slightly less side area than the true one: use curved elements.

### free_expansion: Free thermal expansion of a block

static, tier T0. Source: Linear thermoelasticity, uniform temperature change (e.g. Timoshenko and Goodier, ch. 13) (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.02 | 1095 | 534 | 0.005721 | 0.662 | meshed |
| medium | 0.01 | 1284 | 637 | 0.005395 | 0.625 | meshed |
| fine | 0.005 | 7138 | 4143 | 0.00289 | 0.679 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 0.121 | superlu | cpu | 8 |  |
| coarse | inhouse:standard | ran | 0.114 | superlu | cpu | 8 |  |
| coarse | ccx | ran | 0.232 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| medium | inhouse:calculix | ran | 0.105 | superlu | cpu | 8 |  |
| medium | inhouse:standard | ran | 0.12 | superlu | cpu | 8 |  |
| medium | ccx | ran | 0.25 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| fine | inhouse:calculix | ran | 0.651 | cholmod | cpu | 8 |  |
| fine | inhouse:standard | ran | 0.646 | cholmod | cpu | 8 |  |
| fine | ccx | ran | 1.3 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| von_mises_max | 0 Pa | warn 2.52 Pa, fail 2.52e+04 Pa | coarse | 1095 | 8.66465e-06 (8.66e-06 abs) pass | 8.66465e-06 (8.66e-06 abs) pass | 1.189888e-05 (1.19e-05 abs) pass |
|  |  |  | medium | 1284 | 8.950844e-06 (8.95e-06 abs) pass | 8.950844e-06 (8.95e-06 abs) pass | 1.007253e-05 (1.01e-05 abs) pass |
|  |  |  | fine | 7138 | 2.341484e-05 (2.34e-05 abs) pass | 2.341484e-05 (2.34e-05 abs) pass | 2.113256e-05 (2.11e-05 abs) pass |
| ux_corner | 0.00012 m | warn 1.2e-12 m, fail 1.2e-08 m | coarse | 1095 | 0.00012 (-1.47e-13 %) pass | 0.00012 (-1.47e-13 %) pass | 0.00012 (-1.13e-14 %) pass |
|  |  |  | medium | 1284 | 0.00012 (-7.79e-13 %) pass | 0.00012 (-7.79e-13 %) pass | 0.00012 (-1.13e-14 %) pass |
|  |  |  | fine | 7138 | 0.00012 (-4.63e-13 %) pass | 0.00012 (-4.63e-13 %) pass | 0.00012 (-1.13e-14 %) pass |
| uy_corner | 6e-05 m | warn 6e-13 m, fail 6e-09 m | coarse | 1095 | 6e-05 (-1.02e-13 %) pass | 6e-05 (-1.02e-13 %) pass | 6e-05 (-1.13e-14 %) pass |
|  |  |  | medium | 1284 | 6e-05 (-2.94e-13 %) pass | 6e-05 (-2.94e-13 %) pass | 6e-05 (-1.13e-14 %) pass |
|  |  |  | fine | 7138 | 6e-05 (+2.02e-12 %) pass | 6e-05 (+2.02e-12 %) pass | 6e-05 (-1.13e-14 %) pass |
| uz_corner | 2.4e-05 m | warn 2.4e-13 m, fail 2.4e-09 m | coarse | 1095 | 2.4e-05 (+5.65e-13 %) pass | 2.4e-05 (+5.65e-13 %) pass | 2.4e-05 (+0 %) pass |
|  |  |  | medium | 1284 | 2.4e-05 (+1.45e-12 %) pass | 2.4e-05 (+1.45e-12 %) pass | 2.4e-05 (+0 %) pass |
|  |  |  | fine | 7138 | 2.4e-05 (+7.62e-13 %) pass | 2.4e-05 (+7.62e-13 %) pass | 2.4e-05 (+0 %) pass |

No convergence order for:
- von_mises_max [ccx], von_mises_max [inhouse:calculix], von_mises_max [inhouse:standard]: the value is zero within the target's tightest band on every level: no order to measure; two distinct meshes: the asymptotic range cannot be judged
- ux_corner [ccx], ux_corner [inhouse:calculix], ux_corner [inhouse:standard], uy_corner [ccx], uy_corner [inhouse:calculix], uy_corner [inhouse:standard], uz_corner [ccx], uz_corner [inhouse:calculix], uz_corner [inhouse:standard]: the value is at round-off on every level: there is no order to measure; two distinct meshes: the asymptotic range cannot be judged

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | displacement | stress | Worst target | Note |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 1095 | 4.04e-11 | - | 5.65e-15 | stress: both results are zero within the case's band (1.09e-05 against 2.52e+04), so no ratio is formed |
| coarse | inhouse:standard | 1095 | 4.04e-11 | - | 5.65e-15 | stress: both results are zero within the case's band (1.09e-05 against 2.52e+04), so no ratio is formed |
| medium | inhouse:calculix | 1284 | 4.1e-11 | - | 1.45e-14 | stress: both results are zero within the case's band (9.84e-06 against 2.52e+04), so no ratio is formed |
| medium | inhouse:standard | 1284 | 4.1e-11 | - | 1.45e-14 | stress: both results are zero within the case's band (9.84e-06 against 2.52e+04), so no ratio is formed |
| fine | inhouse:calculix | 7138 | 4.15e-11 | - | 2.03e-14 | stress: both results are zero within the case's band (2.15e-05 against 2.52e+04), so no ratio is formed |
| fine | inhouse:standard | 7138 | 4.15e-11 | - | 2.03e-14 | stress: both results are zero within the case's band (2.15e-05 against 2.52e+04), so no ratio is formed |

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a static study (stiffness 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces
- convergence: level(s) medium left out, their mesh is the same size as a coarser level's (size ratio below 1.1)

Caveats from the case's builder:
- The stress is the small difference of two large numbers (total minus thermal strain), so round-off shows as a few Pa. The stress bands scale with E alpha dT = 252 MPa.
- Stress that does appear means the thermal strain is missing from stress recovery or a roller holds more than its normal direction.

### restrained_bar: Heated bar between rigid walls

thermal_stress, tier T0. Source: Linear thermoelasticity, uniform temperature change (e.g. Timoshenko and Goodier, ch. 13) (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.02 | 455 | 200 | 0.007368 | 0.659 | meshed |
| medium | 0.01 | 998 | 433 | 0.005696 | 0.768 | meshed |
| fine | 0.005 | 6902 | 3816 | 0.002757 | 0.663 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 0.0375 | superlu | cpu | 8 | thermal stress: the engine runs assembly, supports and recovery as one stage, so they are timed together |
| coarse | inhouse:standard | ran | 0.0329 | superlu | cpu | 8 | thermal stress: the engine runs assembly, supports and recovery as one stage, so they are timed together |
| coarse | ccx | ran | 0.218 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| medium | inhouse:calculix | ran | 0.0642 | superlu | cpu | 8 | thermal stress: the engine runs assembly, supports and recovery as one stage, so they are timed together |
| medium | inhouse:standard | ran | 0.0662 | superlu | cpu | 8 | thermal stress: the engine runs assembly, supports and recovery as one stage, so they are timed together |
| medium | ccx | ran | 0.275 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |
| fine | inhouse:calculix | ran | 0.608 | cholmod | cpu | 8 | thermal stress: the engine runs assembly, supports and recovery as one stage, so they are timed together |
| fine | inhouse:standard | ran | 0.617 | cholmod | cpu | 8 | thermal stress: the engine runs assembly, supports and recovery as one stage, so they are timed together |
| fine | ccx | ran | 1.74 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sxx_centre | -2.52e+08 Pa | warn 2.52 Pa, fail 2.52e+04 Pa | coarse | 455 | -2.52e+08 (-1.12e-11 %) pass | -2.52e+08 (-1.12e-11 %) pass | -2.51997e+08 (+0.00119 %) pass (warn) |
|  |  |  | medium | 998 | -2.52e+08 (-4.55e-12 %) pass | -2.52e+08 (-4.55e-12 %) pass | -2.51997e+08 (+0.00119 %) pass (warn) |
|  |  |  | fine | 6902 | -2.52e+08 (-5.61e-12 %) pass | -2.52e+08 (-5.61e-12 %) pass | -2.51997e+08 (+0.00119 %) pass (warn) |
| uy_free_side | 3.12e-05 m | warn 3.12e-13 m, fail 3.12e-09 m | coarse | 455 | 3.12e-05 (+1.5e-11 %) pass | 3.12e-05 (+1.5e-11 %) pass | 3.12e-05 (-2.17e-14 %) pass |
|  |  |  | medium | 998 | 3.12e-05 (+6.97e-12 %) pass | 3.12e-05 (+6.97e-12 %) pass | 3.12e-05 (-4.34e-14 %) pass |
|  |  |  | fine | 6902 | 3.12e-05 (+8.14e-12 %) pass | 3.12e-05 (+8.14e-12 %) pass | 3.12e-05 (-2.17e-14 %) pass |
| wall_reaction_x | -100800 N | warn 0.00101 N, fail 10.1 N | coarse | 455 | -100800 (-1.12e-11 %) pass | -100800 (-1.12e-11 %) pass | -100800 (+5.77e-14 %) pass |
|  |  |  | medium | 998 | -100800 (-4.4e-12 %) pass | -100800 (-4.4e-12 %) pass | -100800 (-1.98e-10 %) pass |
|  |  |  | fine | 6902 | -100800 (-5.44e-12 %) pass | -100800 (-5.44e-12 %) pass | -100800 (-1.29e-10 %) pass |

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sxx_centre | ccx | coarse > medium > fine | -1.09e-11 | - | 2 | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |

No convergence order for:
- sxx_centre [inhouse:calculix], sxx_centre [inhouse:standard], uy_free_side [ccx], uy_free_side [inhouse:calculix], uy_free_side [inhouse:standard], wall_reaction_x [ccx], wall_reaction_x [inhouse:calculix], wall_reaction_x [inhouse:standard]: the value is at round-off on every level: there is no order to measure

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | displacement | stress | temperature | Worst target | Note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 455 | 1.54e-13 | 1.19e-05 | 4.28e-14 | 1.19e-05 |  |
| coarse | inhouse:standard | 455 | 1.54e-13 | 1.19e-05 | 4.28e-14 | 1.19e-05 |  |
| medium | inhouse:calculix | 998 | 1.58e-11 | 1.19e-05 | 2.07e-14 | 1.19e-05 |  |
| medium | inhouse:standard | 998 | 1.58e-11 | 1.19e-05 | 2.07e-14 | 1.19e-05 |  |
| fine | inhouse:calculix | 6902 | 1.61e-11 | 1.19e-05 | 2.62e-14 | 1.19e-05 |  |
| fine | inhouse:standard | 6902 | 1.61e-11 | 1.19e-05 | 2.62e-14 | 1.19e-05 |  |

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a thermal_stress study (stiffness 4 points, conductivity 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces

Caveats from the case's builder:
- The run goes through the thermal solve first; it checks the hand-over of temperatures and the reference temperature. Using the 393.15 K field as the temperature change would give a stress 3.9 times too large.
- Walls are frictionless. Fully fixed ends would add local stress at the corners and are a different problem.

### nafems_le11: NAFEMS LE11: solid cylinder, taper and sphere with a temperature field

thermal_stress, tier T1. Source: NAFEMS, The Standard NAFEMS Benchmarks (TNSB), Rev. 3, 1990 (publication P18), test LE11 (paid). Targets read from verify/targets.yaml.

- Needs: temperature field T = sqrt(x**2 + y**2) + z (degC) (applied by the harness; see the runs below for how)

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.2 | 2365 | 1222 | 0.09594 | 0.715 | meshed |
| medium | 0.1 | 12265 | 7304 | 0.05286 | 0.915 | meshed |
| fine | 0.05 | 71103 | 46822 | 0.02846 | 1.79 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 0.186 | cholmod | cpu | 8 | thermal stress: the engine runs assembly, supports and recovery as one stage, so they are timed together |
| coarse | inhouse:standard | ran | 0.189 | cholmod | cpu | 8 | thermal stress: the engine runs assembly, supports and recovery as one stage, so they are timed together |
| coarse | ccx | ran | 0.345 | MUMPS | cpu | 8 | harness-written deck: results read from the .frd file |
| medium | inhouse:calculix | ran | 1.18 | cholmod | cpu | 8 | thermal stress: the engine runs assembly, supports and recovery as one stage, so they are timed together |
| medium | inhouse:standard | ran | 1.2 | cholmod | cpu | 8 | thermal stress: the engine runs assembly, supports and recovery as one stage, so they are timed together |
| medium | ccx | ran | 1.74 | MUMPS | cpu | 8 | harness-written deck: results read from the .frd file |
| fine | inhouse:calculix | ran | 3.72 | cudss | cuda:1 | 8 | thermal stress: the engine runs assembly, supports and recovery as one stage, so they are timed together |
| fine | inhouse:standard | ran | 3.61 | cudss | cuda:1 | 8 | thermal stress: the engine runs assembly, supports and recovery as one stage, so they are timed together |
| fine | ccx | ran | 14.9 | MUMPS | cpu | 8 | harness-written deck: results read from the .frd file |

How the extensions were applied:
- temperature field: T = sqrt(x**2 + y**2) + z (degC) at the 12265 nodes (274.15 to 275.94 K), written as *TEMPERATURE in a static step of a harness-written deck; stress-free at 273.15 K
- temperature field: T = sqrt(x**2 + y**2) + z (degC) at the 2365 nodes (274.15 to 275.94 K), written as *TEMPERATURE in a static step of a harness-written deck; stress-free at 273.15 K
- temperature field: T = sqrt(x**2 + y**2) + z (degC) at the 71103 nodes (274.15 to 275.94 K), written as *TEMPERATURE in a static step of a harness-written deck; stress-free at 273.15 K
- temperature field: T = sqrt(x**2 + y**2) + z (degC) evaluated at the 12265 nodes (274.15 to 275.94 K) and passed as run_study(temperature=)
- temperature field: T = sqrt(x**2 + y**2) + z (degC) evaluated at the 2365 nodes (274.15 to 275.94 K) and passed as run_study(temperature=)
- temperature field: T = sqrt(x**2 + y**2) + z (degC) evaluated at the 71103 nodes (274.15 to 275.94 K) and passed as run_study(temperature=)

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| szz_A | -1.05e+08 Pa | warn 5 %, fail 10 % | coarse | 2365 | -1.035391e+08 (+1.39 %) pass | -1.035391e+08 (+1.39 %) pass | -1.03538e+08 (+1.39 %) pass |
|  |  |  | medium | 12265 | -1.045813e+08 (+0.399 %) pass | -1.045813e+08 (+0.399 %) pass | -1.0458e+08 (+0.4 %) pass |
|  |  |  | fine | 71103 | -1.050832e+08 (-0.0793 %) pass | -1.050832e+08 (-0.0793 %) pass | -1.05082e+08 (-0.0781 %) pass |

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| szz_A | inhouse:calculix | coarse > medium > fine | 2.36 | 1.27 | 2 | monotone | no | -1.055038e+08 | -0.48 % | 0.5 % | observed order 1.27 differs from the expected 2 |
| szz_A | inhouse:standard | coarse > medium > fine | 2.36 | 1.27 | 2 | monotone | no | -1.055038e+08 | -0.48 % | 0.5 % | observed order 1.27 differs from the expected 2 |
| szz_A | ccx | coarse > medium > fine | 2.37 | 1.27 | 2 | monotone | no | -1.055027e+08 | -0.479 % | 0.5 % | observed order 1.27 differs from the expected 2 |

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | displacement | stress | temperature | Worst target | Note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 2365 | 6.74e-07 | 1.05e-05 | 0.000284 | 1.1e-05 |  |
| coarse | inhouse:standard | 2365 | 6.74e-07 | 1.05e-05 | 0.000284 | 1.1e-05 |  |
| medium | inhouse:calculix | 12265 | 6.87e-07 | 1.02e-05 | 0.000288 | 1.22e-05 |  |
| medium | inhouse:standard | 12265 | 6.87e-07 | 1.02e-05 | 0.000288 | 1.22e-05 |  |
| fine | inhouse:calculix | 71103 | 6.89e-07 | 1.02e-05 | 0.000288 | 1.19e-05 |  |
| fine | inhouse:standard | 71103 | 6.89e-07 | 1.02e-05 | 0.000288 | 1.19e-05 |  |

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a thermal_stress study (stiffness 4 points, conductivity 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces

Caveats from the case's builder:
- The temperature is given in degC with coordinates in metres, and the stress-free state is 0 degC. StudySpec cannot carry a temperature field, so it is in ``extensions``.
- Published ten-node tetrahedral results on this case are 6 to 12 % off (-91.97 and -98.68 MPa on the Altair page), so a coarse mesh can fail the 10 % band without a solver error.
- The FeenoX example uses heights about 7 mm larger than this profile; the target is the same, the geometry facts are not.
- Second free source: https://help.altair.com/hwsolvers/os/topics/solvers/os/nafems_test_problem_le11_r.htm

### epp_thick_cylinder: Elastic-perfectly-plastic thick cylinder: limit pressure

nonlinear_static, tier T1. Source: arXiv 2405.04970 (thick cylinder under internal pressure, perfect plasticity), section 4.2 (free). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.02 | 1252 | 577 | 0.007419 | 0.717 | meshed |
| medium | 0.0133 | 2583 | 1224 | 0.005774 | 0.783 | meshed |
| fine | 0.00667 | 8788 | 4246 | 0.003814 | 0.773 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | partial | 6.45 | superlu | cpu | 8 | nonlinear solve did not converge: no convergence at load factor 0.909149: the increment fell below the minimum 1e-05 (the linear solve failed: the tangent stiffness is singular (smallest pivot 4.60e-04 against 6.80e+09)); the Newton tangent is factorised in float64 (the study's precision 'mixed' ... |
| coarse | inhouse:standard | partial | 6.19 | superlu | cpu | 8 | nonlinear solve did not converge: no convergence at load factor 0.909149: the increment fell below the minimum 1e-05 (the linear solve failed: the tangent stiffness is singular (smallest pivot 5.73e-07 against 6.80e+09)); the Newton tangent is factorised in float64 (the study's precision 'mixed' ... |
| coarse | ccx | partial | 6.16 | MUMPS | cpu | 8 | *ERROR: increment size smaller than minimum best solution and residuals are in the frd file; nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; th... |
| medium | inhouse:calculix | partial | 18.1 | cudss | cuda:1 | 8 | nonlinear solve did not converge: no convergence at load factor 0.909131: the increment fell below the minimum 1e-05 (no convergence in 20 iterations (relative residual 7.542e-05)); the Newton tangent is factorised in float64 (the study's precision 'mixed' applies to the linear engines) |
| medium | inhouse:standard | partial | 17.9 | cudss | cuda:1 | 8 | nonlinear solve did not converge: no convergence at load factor 0.909131: the increment fell below the minimum 1e-05 (no convergence in 20 iterations (relative residual 7.469e-05)); the Newton tangent is factorised in float64 (the study's precision 'mixed' applies to the linear engines) |
| medium | ccx | partial | 11.5 | MUMPS | cpu | 8 | *ERROR: increment size smaller than minimum best solution and residuals are in the frd file; nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; th... |
| fine | inhouse:calculix | partial | 28.7 | cudss | cuda:1 | 8 | nonlinear solve did not converge: no convergence at load factor 0.909103: the increment fell below the minimum 1e-05 (no convergence in 20 iterations (relative residual 7.243e-05)); the Newton tangent is factorised in float64 (the study's precision 'mixed' applies to the linear engines) |
| fine | inhouse:standard | partial | 18.9 | cudss | cuda:1 | 8 | nonlinear solve did not converge: no convergence at load factor 0.909103: the increment fell below the minimum 1e-05 (no convergence in 20 iterations (relative residual 5.081e-03)); the Newton tangent is factorised in float64 (the study's precision 'mixed' applies to the linear engines) |
| fine | ccx | partial | 52.2 | MUMPS | cpu | 8 | *ERROR: increment size smaller than minimum best solution and residuals are in the frd file; nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; th... |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| limit_pressure | 1.920906e+08 Pa | warn 3 %, fail 5 % | coarse | 1252 | 1.92099e+08 (+0.00439 %) pass | 1.92099e+08 (+0.00439 %) pass | 1.92101e+08 (+0.0054 %) pass |
|  |  |  | medium | 2583 | 1.920932e+08 (+0.00137 %) pass | 1.920932e+08 (+0.00137 %) pass | 1.920944e+08 (+0.00199 %) pass |
|  |  |  | fine | 8788 | 1.920874e+08 (-0.00165 %) pass | 1.920874e+08 (-0.00165 %) pass | 1.9209e+08 (-0.00032 %) pass |

How some values were read:
- limit_pressure: last converged load factor 0.909076 times the applied load [inhouse:calculix fine, inhouse:standard fine]
- limit_pressure: last converged load factor 0.909088 times the applied load [ccx fine]
- limit_pressure: last converged load factor 0.909103 times the applied load [inhouse:calculix medium, inhouse:standard medium]
- limit_pressure: last converged load factor 0.909109 times the applied load [ccx medium]
- limit_pressure: last converged load factor 0.909131 times the applied load [inhouse:calculix coarse, inhouse:standard coarse]
- limit_pressure: last converged load factor 0.90914 times the applied load [ccx coarse]

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| limit_pressure | inhouse:calculix | coarse > medium > fine | 1.28 | 1.55 | - | monotone | - | 1.92081e+08 | -0.00501 % | 0.00421 % |  |
| limit_pressure | inhouse:standard | coarse > medium > fine | 1.28 | 1.55 | - | monotone | - | 1.92081e+08 | -0.00501 % | 0.00421 % |  |
| limit_pressure | ccx | coarse > medium > fine | 4.26 | 2.79 | - | monotone | - | 1.920879e+08 | -0.00138 % | 0.00133 % |  |

In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest value (temperature: over its range), largest relative difference of the spectra, and of the target values:

| Level | Variant | Nodes | displacement | stress | Worst target | Note |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | 1252 | 2.35e-07 | 1.21e-05 | 1.01e-05 | a run stopped early: fields are compared at load factor 0.903125, the highest one both converged at |
| coarse | inhouse:standard | 1252 | 4.4e-05 | 0.00106 | 1.01e-05 | a run stopped early: fields are compared at load factor 0.903125, the highest one both converged at |
| medium | inhouse:calculix | 2583 | 1.79e-06 | 1.9e-05 | 6.17e-06 | a run stopped early: fields are compared at load factor 0.903125, the highest one both converged at |
| medium | inhouse:standard | 2583 | 2.18e-05 | 0.000823 | 6.17e-06 | a run stopped early: fields are compared at load factor 0.903125, the highest one both converged at |
| fine | inhouse:calculix | 8788 | 8.35e-07 | 2.94e-05 | 1.33e-05 | a run stopped early: fields are compared at load factor 0.903125, the highest one both converged at |
| fine | inhouse:standard | 8788 | 1.33e-05 | 0.000333 | 1.33e-05 | a run stopped early: fields are compared at load factor 0.903125, the highest one both converged at |

The runner's own checks that failed:
- [ccx, coarse] ccx_run: CalculiX stopped before the end of the study: *ERROR: increment size smaller than minimum best solution and residuals are in the frd file. The result holds the 27 converged result(s); the last converged increment is at load factor 0.90914 of 1
- [ccx, fine] ccx_run: CalculiX stopped before the end of the study: *ERROR: increment size smaller than minimum best solution and residuals are in the frd file. The result holds the 25 converged result(s); the last converged increment is at load factor 0.909088 of 1
- [ccx, medium] ccx_run: CalculiX stopped before the end of the study: *ERROR: increment size smaller than minimum best solution and residuals are in the frd file. The result holds the 27 converged result(s); the last converged increment is at load factor 0.909109 of 1
- [inhouse:calculix, coarse] nonlinear_converged: The nonlinear solve stopped at 91 percent of the load: the result is not the requested load case.
- [inhouse:calculix, coarse] run_completed: The run stopped at load factor 0.909131 of 1: nonlinear solve did not converge: no convergence at load factor 0.909149: the increment fell below the minimum 1e-05 (the linear solve failed: the tangent stiffness is singular (smallest pivot 4.60e-04 against...
- [inhouse:calculix, fine] nonlinear_converged: The nonlinear solve stopped at 91 percent of the load: the result is not the requested load case.
- [inhouse:calculix, fine] run_completed: The run stopped at load factor 0.909076 of 1: nonlinear solve did not converge: no convergence at load factor 0.909103: the increment fell below the minimum 1e-05 (no convergence in 20 iterations (relative residual 7.243e-05)). The result holds what was rea...
- [inhouse:calculix, medium] nonlinear_converged: The nonlinear solve stopped at 91 percent of the load: the result is not the requested load case.
- [inhouse:calculix, medium] run_completed: The run stopped at load factor 0.909103 of 1: nonlinear solve did not converge: no convergence at load factor 0.909131: the increment fell below the minimum 1e-05 (no convergence in 20 iterations (relative residual 7.542e-05)). The result holds what was r...
- [inhouse:standard, coarse] nonlinear_converged: The nonlinear solve stopped at 91 percent of the load: the result is not the requested load case.
- [inhouse:standard, coarse] run_completed: The run stopped at load factor 0.909131 of 1: nonlinear solve did not converge: no convergence at load factor 0.909149: the increment fell below the minimum 1e-05 (the linear solve failed: the tangent stiffness is singular (smallest pivot 5.73e-07 against...
- [inhouse:standard, fine] nonlinear_converged: The nonlinear solve stopped at 91 percent of the load: the result is not the requested load case.
- [inhouse:standard, fine] run_completed: The run stopped at load factor 0.909076 of 1: nonlinear solve did not converge: no convergence at load factor 0.909103: the increment fell below the minimum 1e-05 (no convergence in 20 iterations (relative residual 5.081e-03)). The result holds what was rea...
- [inhouse:standard, medium] nonlinear_converged: The nonlinear solve stopped at 91 percent of the load: the result is not the requested load case.
- [inhouse:standard, medium] run_completed: The run stopped at load factor 0.909103 of 1: nonlinear solve did not converge: no convergence at load factor 0.909131: the increment fell below the minimum 1e-05 (no convergence in 20 iterations (relative residual 7.469e-05)). The result holds what was r...

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a nonlinear_static study (stiffness 4 points, geometric 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces

Caveats from the case's builder:
- The run is meant to stop converging. A harness must read the last converged load factor and not treat the stop as a solver failure.
- First yield at the bore is at 103.75 MPa (derived from the elastic plane-strain state), so the limit is well beyond the elastic range.
- Large deformation is off on purpose: with it on, the growing bore changes the limit.
- Fully integrated linear elements lock in plastic flow; ten-node tetrahedra are used here.
- Other free sources with the same formula: https://bleyerj.github.io/comet-fenicsx/tours/nonlinear_problems/plasticity/plasticity.html; https://ansyshelp.ansys.com/public/views/secured/corp/v252/en/wb_vm/wbvt_VM-WB-MECH-068.html

### end_moment_cantilever: Cantilever bent into a circle by an end moment

nonlinear_static, tier T1. Source: code_aster validation manual V6.02.103, test SSNL103 (cantilever under an end moment) (free). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.01 | 4344 | 1929 | 0.003729 | 0.77 | meshed |
| medium | 0.005 | 8590 | 3701 | 0.003001 | 0.814 | meshed |
| fine | 0.0033 | 35415 | 18832 | 0.001745 | 1.23 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | ran | 50.3 | cudss | cuda:1 | 8 | the Newton tangent is factorised in float64 (the study's precision 'mixed' applies to the linear engines) |
| coarse | inhouse:standard | ran | 53.1 | cudss | cuda:1 | 8 | the Newton tangent is factorised in float64 (the study's precision 'mixed' applies to the linear engines) |
| coarse | ccx | refused | - | - | - | - | CalculiX cannot run this study as asked: with large deformation on, the nodal forces of a moment load would not turn with the face, so the moment would shrink as the face turns: use large_deformation = false while rotations are small |
| medium | inhouse:calculix | ran | 40.5 | cudss | cuda:1 | 8 | the Newton tangent is factorised in float64 (the study's precision 'mixed' applies to the linear engines) |
| medium | inhouse:standard | ran | 31.6 | cudss | cuda:1 | 8 | the Newton tangent is factorised in float64 (the study's precision 'mixed' applies to the linear engines) |
| medium | ccx | refused | - | - | - | - | CalculiX cannot run this study as asked: with large deformation on, the nodal forces of a moment load would not turn with the face, so the moment would shrink as the face turns: use large_deformation = false while rotations are small |
| fine | inhouse:calculix | ran | 83.4 | cudss | cuda:1 | 8 | the Newton tangent is factorised in float64 (the study's precision 'mixed' applies to the linear engines) |
| fine | inhouse:standard | ran | 79.9 | cudss | cuda:1 | 8 | the Newton tangent is factorised in float64 (the study's precision 'mixed' applies to the linear engines) |
| fine | ccx | refused | - | - | - | - | CalculiX cannot run this study as asked: with large deformation on, the nodal forces of a moment load would not turn with the face, so the moment would shrink as the face turns: use large_deformation = false while rotations are small |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ux_half | -1 m | fail 0.01 m | coarse | 4344 | -1.000464 (-0.0464 %) pass | -1.000464 (-0.0464 %) pass | not run |
|  |  |  | medium | 8590 | -1.000488 (-0.0488 %) pass | -1.000488 (-0.0488 %) pass | not run |
|  |  |  | fine | 35415 | -1.000493 (-0.0493 %) pass | -1.000493 (-0.0493 %) pass | not run |
| uz_half | 0.6366198 m | fail 0.01 m | coarse | 4344 | 0.6362454 (-0.0588 %) pass | 0.6362454 (-0.0588 %) pass | not run |
|  |  |  | medium | 8590 | 0.6362293 (-0.0613 %) pass | 0.6362293 (-0.0613 %) pass | not run |
|  |  |  | fine | 35415 | 0.636227 (-0.0617 %) pass | 0.636227 (-0.0617 %) pass | not run |
| ux_full | -1 m | fail 0.01 m | coarse | 4344 | -0.9981234 (+0.188 %) pass | -0.9981234 (+0.188 %) pass | not run |
|  |  |  | medium | 8590 | -0.998045 (+0.196 %) pass | -0.998045 (+0.196 %) pass | not run |
|  |  |  | fine | 35415 | -0.9980237 (+0.198 %) pass | -0.9980237 (+0.198 %) pass | not run |
| uz_full | 0 m | fail 0.01 m | coarse | 4344 | 3.463575e-06 (3.46e-06 abs) pass | 3.463575e-06 (3.46e-06 abs) pass | not run |
|  |  |  | medium | 8590 | 1.549001e-05 (1.55e-05 abs) pass | 1.549001e-05 (1.55e-05 abs) pass | not run |
|  |  |  | fine | 35415 | 1.248131e-05 (1.25e-05 abs) pass | 1.248131e-05 (1.25e-05 abs) pass | not run |

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ux_half | inhouse:calculix | coarse > medium > fine | -0.0678 | 8.85 | 3 | monotone | no | -1.000493 | -0.0493 % | 4.37e-06 % | observed order 8.85 differs from the expected 3 |
| uz_half | inhouse:calculix | coarse > medium > fine | -0.0531 | 9.57 | 3 | monotone | no | 0.636227 | -0.0617 % | 2.52e-06 % | observed order 9.57 differs from the expected 3 |
| ux_full | inhouse:calculix | coarse > medium > fine | -0.0589 | 7.04 | 3 | monotone | no | -0.9980233 | +0.198 % | 5.99e-05 % | observed order 7.04 differs from the expected 3 |
| ux_half | inhouse:standard | coarse > medium > fine | -0.0678 | 8.85 | 3 | monotone | no | -1.000493 | -0.0493 % | 4.37e-06 % | observed order 8.85 differs from the expected 3 |
| uz_half | inhouse:standard | coarse > medium > fine | -0.0531 | 9.57 | 3 | monotone | no | 0.636227 | -0.0617 % | 2.52e-06 % | observed order 9.57 differs from the expected 3 |
| ux_full | inhouse:standard | coarse > medium > fine | -0.0589 | 7.04 | 3 | monotone | no | -0.9980233 | +0.198 % | 5.99e-05 % | observed order 7.04 differs from the expected 3 |

No convergence order for:
- uz_full [inhouse:calculix], uz_full [inhouse:standard]: the value is zero within the target's tightest band on every level: no order to measure

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a nonlinear_static study (stiffness 4 points, geometric 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces

Caveats from the case's builder:
- The negative y sign of the 1099.6 N m turns the tip towards +z. The load is a traction that adds up to the moment at every rotation (a distributing coupling). Finite-element benchmarks often put the moment on a rigid coupling instead, which also keeps the tip face plane and its size. With Poisson...
- The run must report results at load factor 0.5 as well as at the end.
- The surface strain reaches 3.1 %. That is small enough for the beam solution within the 1 % band, but the stress is far beyond any real yield: this is a kinematics test, not a real part.
- A perfect solution of the solid strip misses these targets by 0.00049 L at the half circle and 0.00198 L at the full circle (largest component; the band is 0.01 L), and a finer mesh does not bring it closer. The beam formula takes the strain as small; at finite strain the solid strip turns (2 pi ...
- The tip passes through the root at the end; self-contact must stay off.
- The bands are 1 % of the length for every component, because two of the exact values are zero.
- CalculiX does not run this case: it refuses a moment load together with large rotation, because its nodal forces do not turn with the face. With the moment on a rigid body instead it stopped at 0.16 to 0.20 of the load.

### hertz_sphere_flat: Hertz contact of a steel ball on a steel flat

nonlinear_static, tier T1. Source: Wikipedia, Contact mechanics, contact between a sphere and a half-space (free). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.008 | 12076 | 7133 | 0.002248 | 0.897 | meshed |
| medium | 0.006 | 44345 | 28955 | 0.001409 | 1.37 | meshed |
| fine | 0.004 | 118825 | 81346 | 0.0009989 | 2.13 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | refused | - | - | - | - | a nonlinear_static study cannot run on backend 'inhouse': the in-house nonlinear solver does not cover this study: contact 0 is frictionless: the in-house nonlinear solver has no contact |
| coarse | inhouse:standard | refused | - | - | - | - | a nonlinear_static study cannot run on backend 'inhouse': the in-house nonlinear solver does not cover this study: contact 0 is frictionless: the in-house nonlinear solver has no contact |
| coarse | ccx | ran | 167 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII; reactions of this study type are CalculiX's nodal force minus the appli... |
| medium | inhouse:calculix | refused | - | - | - | - | a nonlinear_static study cannot run on backend 'inhouse': the in-house nonlinear solver does not cover this study: contact 0 is frictionless: the in-house nonlinear solver has no contact |
| medium | inhouse:standard | refused | - | - | - | - | a nonlinear_static study cannot run on backend 'inhouse': the in-house nonlinear solver does not cover this study: contact 0 is frictionless: the in-house nonlinear solver has no contact |
| medium | ccx | ran | 811 | MUMPS | cpu | 8 | nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points (0.99999 times the integration-point value on a uniform field); deck numbers carry at most 20 characters; the .frd file is ASCII; reactions of this study type are CalculiX's nodal force minus the appli... |
| fine | inhouse:calculix | refused | - | - | - | - | a nonlinear_static study cannot run on backend 'inhouse': the in-house nonlinear solver does not cover this study: contact 0 is frictionless: the in-house nonlinear solver has no contact |
| fine | inhouse:standard | refused | - | - | - | - | a nonlinear_static study cannot run on backend 'inhouse': the in-house nonlinear solver does not cover this study: contact 0 is frictionless: the in-house nonlinear solver has no contact |
| fine | ccx | failed | 2.1e+03 | - | - | - | SolverError: CalculiX did not finish within the time limit (2100.4 s) |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard | ccx |
| --- | --- | --- | --- | --- | --- | --- | --- |
| szz_contact | -2.176135e+09 Pa | warn 5 %, fail 10 % | coarse | 12076 | not run | not run | -2.19076e+09 (-0.672 %) pass |
|  |  |  | medium | 44345 | not run | not run | -2.17223e+09 (+0.179 %) pass |
|  |  |  | fine | 118825 | not run | not run | not run |
| block_reaction_z | 2500 N | fail 0.1 % | coarse | 12076 | not run | not run | 2500 (+1.89e-10 %) pass |
|  |  |  | medium | 44345 | not run | not run | 2500 (+2.75e-11 %) pass |
|  |  |  | fine | 118825 | not run | not run | not run |

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| szz_contact | ccx | coarse > medium | 2.83 | - | 2 | - | - | - | - | - | two distinct meshes: the asymptotic range cannot be judged |

No convergence order for:
- block_reaction_z [ccx]: the value is at round-off on every level: there is no order to measure; two distinct meshes: the asymptotic range cannot be judged

Notes from the harness:
- integration presets calculix and standard use the same matrix rules for a nonlinear_static study (stiffness 4 points, geometric 4 points): equal numbers are expected unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces

Caveats from the case's builder:
- The contact radius is only 1.48 mm against a 50 mm ball.
- The two bodies touch at one point at the start, so nothing holds the ball vertically until contact forms. A force-driven run may need a weak spring, contact stabilisation or a first displacement-driven step.
- The bodies must not be merged: the mesh recipe turns conformal interfaces off.
- The origin lies in both bodies. Either side may be read; the two values should agree.
- The block is 17 contact radii deep and wide and its far sides are free, so it stands in for a half-space; its finite size matters much more for the approach of the bodies than for the peak pressure, which is why the approach is not a target.
- The ball's cut top carries a uniform traction. It is far enough away not to matter at the contact.
- The peak pressure is far above yield for ordinary steel; the case is elastic on purpose.
- The two-dimensional line-contact variant was left out: its published check (Ansys VM191) could not be reproduced from the formula within 4.4 %.
