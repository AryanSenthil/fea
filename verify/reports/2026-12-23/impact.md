# Verification report, 2026-12-23

9 benchmark case(s) with 60 target(s), run through: inhouse:calculix, inhouse:standard. Mesh levels: coarse, medium, fine. A target outside its fail band is a miss; a solve that did not happen is 'not run' with its reason in the case's section.

## Summary

| Variant | Targets | Pass | of which warn | Miss | Not run |
| --- | --- | --- | --- | --- | --- |
| inhouse:calculix | 60 | 0 | 0 | 0 | 60 |
| inhouse:standard | 60 | 59 | 5 | 1 | 0 |

Counting rule: each target is counted once per variant, at the finest mesh level that variant solved; a target no level produced is 'not run'. Misses are ranked by |relative error| (for a zero reference: |error| over the largest reference of the case in the same unit).

Worst 1 misses:

| # | Case.target | Variant | Level | Value | Reference | Error | Fail band | x band |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | impact_hertz_sphere.contact_szz_at_peak | inhouse:standard | fine | -9.793952e+09 | -1.179767e+10 Pa | +17 % | 1.18e+09 | 1.7 |

Every mesh level counted on its own (a coarse mesh that misses is not hidden by a finer one that passes; a level that was not solved counts as not run):

| Variant | Level | Targets | Pass | of which warn | Miss | Not run |
| --- | --- | --- | --- | --- | --- | --- |
| inhouse:calculix | coarse | 60 | 0 | 0 | 0 | 60 |
| inhouse:calculix | medium | 60 | 0 | 0 | 0 | 60 |
| inhouse:calculix | fine | 60 | 0 | 0 | 0 | 60 |
| inhouse:standard | coarse | 60 | 59 | 14 | 1 | 0 |
| inhouse:standard | medium | 60 | 60 | 10 | 0 | 0 |
| inhouse:standard | fine | 60 | 59 | 5 | 1 | 0 |

## Not run

Targets with no value at the level that counts, and why. 'Waiting' marks a case that no variant could run at any level.

| Case | Variants | Targets | Waiting | Reason |
| --- | --- | --- | --- | --- |
| impact_bar_wall | inhouse:calculix | 8 | - | refused: a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| impact_two_bars_equal | inhouse:calculix | 11 | - | refused: a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| impact_two_bars_unequal | inhouse:calculix | 11 | - | refused: a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| impact_hertz_sphere | inhouse:calculix | 7 | - | refused: a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| impact_ball_drop | inhouse:calculix | 9 | - | refused: a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| impact_sliding_block | inhouse:calculix | 6 | - | refused: a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| impact_block_slope_holds | inhouse:calculix | 3 | - | refused: a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| impact_block_slope_slides | inhouse:calculix | 4 | - | refused: a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| impact_taylor_bar | inhouse:calculix | 1 | - | refused: a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |

## Cases

Each variant column reads pass/miss/not run at the finest level that variant solved. 'Missed on coarser meshes' counts the targets some variant missed on a level below that one.

| Case | Type | Targets | inhouse:calculix | inhouse:standard | Worst miss | Missed on coarser meshes |
| --- | --- | --- | --- | --- | --- | --- |
| impact_bar_wall | dynamic | 8 | 0/0/8 | 8/0/0 @ fine | - | coarse: 1 |
| impact_two_bars_equal | dynamic | 11 | 0/0/11 | 11/0/0 @ fine | - | - |
| impact_two_bars_unequal | dynamic | 11 | 0/0/11 | 11/0/0 @ fine | - | - |
| impact_hertz_sphere | dynamic | 7 | 0/0/7 | 6/1/0 @ fine | impact_hertz_sphere.contact_szz_at_peak [inhouse:standard, fine]: +17 %, 1.7 x the band | - |
| impact_ball_drop | dynamic | 9 | 0/0/9 | 9/0/0 @ fine | - | - |
| impact_sliding_block | dynamic | 6 | 0/0/6 | 6/0/0 @ fine | - | - |
| impact_block_slope_holds | dynamic | 3 | 0/0/3 | 3/0/0 @ fine | - | - |
| impact_block_slope_slides | dynamic | 4 | 0/0/4 | 4/0/0 @ fine | - | - |
| impact_taylor_bar | dynamic | 1 | 0/0/1 | 1/0/0 @ fine | - | - |

## Run settings

- Date: 2026-12-23 (started 2026-12-23T21:36:20+00:00, finished 2026-12-23T21:36:20+00:00, 0.06407 s)
- Versions: gmsh 5.0.0, occ 8.0.1, fea 0.0.1, python 3.14.11, numpy 2.5.5, warp 1.20.1
- In-house integration preset 'calculix': stiffness 4 points, geometric 4 points, mass 4 points, conductivity 4 points, capacity 4 points
- In-house integration preset 'standard': stiffness 4 points, geometric 4 points, mass 15 points, conductivity 4 points, capacity 15 points
- Threads per solve: 8; node budget per mesh: 300000; CalculiX time limit per solve: 1200 s
- Targets and tolerances read at run time from: verify/targets.yaml
- Machine: platform Windows-11-10.0.26300-SP0, python 3.14.11, cpu_count 128, threads_per_solve 8
- Wall times are indicative only: the machine was shared with other work during the run.
- The runners are called directly; they do not run the study preflight.
- The harness sets the integration preset and the thread count on each study and nothing else.
- case impact_bar_wall: read back from an earlier run in this folder, not solved again
- case impact_two_bars_equal: read back from an earlier run in this folder, not solved again
- case impact_two_bars_unequal: read back from an earlier run in this folder, not solved again
- case impact_hertz_sphere: read back from an earlier run in this folder, not solved again
- case impact_ball_drop: read back from an earlier run in this folder, not solved again
- case impact_sliding_block: read back from an earlier run in this folder, not solved again
- case impact_block_slope_holds: read back from an earlier run in this folder, not solved again
- case impact_block_slope_slides: read back from an earlier run in this folder, not solved again
- case impact_taylor_bar: read back from an earlier run in this folder, not solved again

## Results by case

### impact_bar_wall: Elastic bar striking a rigid wall

dynamic, tier T1. Source: Timoshenko & Goodier, Theory of Elasticity, 3rd ed. (McGraw-Hill, 1970), ch. 14, longitudinal impact of bars (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.005 | 998 | 433 | 0.002848 | 0.659 | meshed |
| medium | 0.0025 | 6902 | 3816 | 0.001379 | 0.712 | meshed |
| fine | 0.00125 | 37083 | 23059 | 0.0007569 | 0.981 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| coarse | inhouse:standard | ran | 2.56 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |
| medium | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| medium | inhouse:standard | ran | 3.59 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |
| fine | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| fine | inhouse:standard | ran | 11.3 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard |
| --- | --- | --- | --- | --- | --- | --- |
| stress_xx_middle_loaded | -8.120345e+07 Pa | warn 5 %, fail 10 % | coarse | 998 | not run | -8.112364e+07 (+0.0983 %) pass |
|  |  |  | medium | 6902 | not run | -7.9973e+07 (+1.52 %) pass |
|  |  |  | fine | 37083 | not run | -7.954931e+07 (+2.04 %) pass |
| stress_xx_middle_released | 0 Pa | warn 4.06e+06 Pa, fail 8.12e+06 Pa | coarse | 998 | not run | 849961.9 (8.5e+05 abs) pass |
|  |  |  | medium | 6902 | not run | -1567258 (-1.57e+06 abs) pass |
|  |  |  | fine | 37083 | not run | -883059.5 (-8.83e+05 abs) pass |
| free_end_ux_at_transit | -3.866831e-05 m | warn 7.73e-07 m, fail 1.93e-06 m | coarse | 998 | not run | -3.76683e-05 (+2.59 %) pass (warn) |
|  |  |  | medium | 6902 | not run | -3.793831e-05 (+1.89 %) pass |
|  |  |  | fine | 37083 | not run | -3.809249e-05 (+1.49 %) pass |
| free_end_ux_after_rebound | 3.866831e-05 m | warn 7.73e-07 m, fail 1.93e-06 m | coarse | 998 | not run | 3.655434e-05 (-5.47 %) MISS |
|  |  |  | medium | 6902 | not run | 3.751747e-05 (-2.98 %) pass (warn) |
|  |  |  | fine | 37083 | not run | 3.787157e-05 (-2.06 %) pass (warn) |
| wall_force | 8120.345 N | warn 5 %, fail 10 % | coarse | 998 | not run | 8114.961 (-0.0663 %) pass |
|  |  |  | medium | 6902 | not run | 8120.887 (+0.00667 %) pass |
|  |  |  | fine | 37083 | not run | 8120.366 (+0.00026 %) pass |
| contact_time | 3.866831e-05 s | warn 2 %, fail 5 % | coarse | 998 | not run | 4.042772e-05 (+4.55 %) pass (warn) |
|  |  |  | medium | 6902 | not run | 3.932567e-05 (+1.7 %) pass |
|  |  |  | fine | 37083 | not run | 3.903566e-05 (+0.95 %) pass |
| rebound_speed | 2 m/s | warn 0.04 m/s, fail 0.1 m/s | coarse | 998 | not run | 1.93942 (-3.03 %) pass (warn) |
|  |  |  | medium | 6902 | not run | 1.95193 (-2.4 %) pass (warn) |
|  |  |  | fine | 37083 | not run | 1.962977 (-1.85 %) pass |
| wall_impulse | 0.314 N s | warn 2 %, fail 5 % | coarse | 998 | not run | 0.3092971 (-1.5 %) pass |
|  |  |  | medium | 6902 | not run | 0.3102257 (-1.2 %) pass |
|  |  |  | fine | 37083 | not run | 0.3110941 (-0.925 %) pass |

How some values were read:
- contact_time: 121 records, 4.83e-07 s apart [inhouse:standard coarse]
- contact_time: 181 records, 3.29e-07 s apart [inhouse:standard medium]
- contact_time: 521 records, 1.16e-07 s apart [inhouse:standard fine]
- wall_force: from the impulse the solver summed [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]
- wall_impulse: from the impulse the solver summed [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stress_xx_middle_loaded | inhouse:standard | coarse > medium > fine | -2.34 | 1.21 | 2 | monotone | no | -7.914969e+07 | +2.53 % | 0.628 % | observed order 1.21 differs from the expected 2 |
| free_end_ux_at_transit | inhouse:standard | coarse > medium > fine | 0.417 | 0.555 | 3 | monotone | no | -3.848289e-05 | +0.48 % | 1.28 % | observed order 0.555 differs from the expected 3 |
| free_end_ux_after_rebound | inhouse:standard | coarse > medium > fine | 0.74 | 1.21 | 3 | monotone | no | 3.820468e-05 | -1.2 % | 1.1 % | observed order 1.21 differs from the expected 3 |
| wall_force | inhouse:standard | coarse > medium > fine | 4.15 | 3.41 | - | oscillatory | no | 8120.426 | +0.000995 % | 0.00119 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| contact_time | inhouse:standard | coarse > medium > fine | 1.19 | 1.7 | - | monotone | - | 3.887163e-05 | +0.526 % | 0.525 % |  |
| rebound_speed | inhouse:standard | coarse > medium > fine | 0.37 | - | - | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |
| wall_impulse | inhouse:standard | coarse > medium > fine | 0.361 | - | - | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |

No convergence order for:
- stress_xx_middle_released [inhouse:standard]: the value is zero within the target's tightest band on every level: no order to measure

Caveats from the case's builder:
- The stress step is not a smooth field: bulk viscosity smears it and the mesh rings behind it. Read plateaus, not the front. A front passes the middle of the bar at 0.5, 1.5 and 2.5 L/c; at 2.5 L/c theory has no stress there, but what the contact did a little early or late as the bar left the wall...
- A penalty contact lets the end sink into the wall by a small depth and so delays the rebound a little; the displacement after the rebound shows it.
- With Poisson's ratio above 0 the lateral inertia disperses the front (Pochhammer-Chree) and the bar theory is only approximate.
- If the bar starts a gap g away from the wall, every time below shifts by g / v.
- wave speed 5172.2 m/s, transit time L/c = 19.334 us, contact stress 81.20 MPa, wall force 8120.3 N
- results are needed at every L/(20 c); the targets read the outputs 20 and 60

### impact_two_bars_equal: Two equal elastic bars meeting end on

dynamic, tier T1. Source: Timoshenko & Goodier, Theory of Elasticity, 3rd ed. (McGraw-Hill, 1970), ch. 14, longitudinal impact of bars (Saint-Venant's solution) (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.005 | 1996 | 866 | 0.002848 | 0.66 | meshed |
| medium | 0.0025 | 13685 | 7543 | 0.001384 | 0.939 | meshed |
| fine | 0.00125 | 73634 | 45731 | 0.0007591 | 1.39 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| coarse | inhouse:standard | ran | 4.1 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |
| medium | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| medium | inhouse:standard | ran | 7.73 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |
| fine | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| fine | inhouse:standard | ran | 16 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard |
| --- | --- | --- | --- | --- | --- | --- |
| striker_stress_xx_first_plateau | -8.120345e+07 Pa | warn 5 %, fail 10 % | coarse | 1996 | not run | -8.151911e+07 (-0.389 %) pass |
|  |  |  | medium | 13685 | not run | -8.017339e+07 (+1.27 %) pass |
|  |  |  | fine | 73634 | not run | -7.900859e+07 (+2.7 %) pass |
| target_stress_xx_first_plateau | -8.120345e+07 Pa | warn 5 %, fail 10 % | coarse | 1996 | not run | -8.0908e+07 (+0.364 %) pass |
|  |  |  | medium | 13685 | not run | -8.006121e+07 (+1.41 %) pass |
|  |  |  | fine | 73634 | not run | -7.93724e+07 (+2.25 %) pass |
| striker_free_end_ux_final | 7.733662e-05 m | warn 1.55e-06 m, fail 3.87e-06 m | coarse | 1996 | not run | 8.080836e-05 (+4.49 %) pass (warn) |
|  |  |  | medium | 13685 | not run | 7.949518e-05 (+2.79 %) pass (warn) |
|  |  |  | fine | 73634 | not run | 7.883725e-05 (+1.94 %) pass |
| target_free_end_ux_final | 0.0002320099 m | warn 1.55e-06 m, fail 3.87e-06 m | coarse | 1996 | not run | 0.0002286041 (-1.47 %) pass (warn) |
|  |  |  | medium | 13685 | not run | 0.0002298375 (-0.936 %) pass (warn) |
|  |  |  | fine | 73634 | not run | 0.0002305162 (-0.644 %) pass |
| striker_final_speed | 0 m/s | warn 0.08 m/s, fail 0.2 m/s | coarse | 1996 | not run | 0.07079821 (0.0708 abs) pass |
|  |  |  | medium | 13685 | not run | 0.05052326 (0.0505 abs) pass |
|  |  |  | fine | 73634 | not run | 0.03695977 (0.037 abs) pass |
| target_final_speed | 4 m/s | warn 0.08 m/s, fail 0.2 m/s | coarse | 1996 | not run | 3.929916 (-1.75 %) pass |
|  |  |  | medium | 13685 | not run | 3.94921 (-1.27 %) pass |
|  |  |  | fine | 73634 | not run | 3.96306 (-0.923 %) pass |
| restitution | 1 1 | warn 0.02 1, fail 0.05 1 | coarse | 1996 | not run | 0.9647794 (-3.52 %) pass (warn) |
|  |  |  | medium | 13685 | not run | 0.9746716 (-2.53 %) pass (warn) |
|  |  |  | fine | 73634 | not run | 0.9815251 (-1.85 %) pass |
| contact_time | 3.866831e-05 s | warn 2 %, fail 5 % | coarse | 1996 | not run | 4.036971e-05 (+4.4 %) pass (warn) |
|  |  |  | medium | 13685 | not run | 3.9287e-05 (+1.6 %) pass |
|  |  |  | fine | 73634 | not run | 3.897766e-05 (+0.8 %) pass |
| first_contact_force | -8120.345 N | warn 5 %, fail 10 % | coarse | 1996 | not run | -8108.52 (+0.146 %) pass |
|  |  |  | medium | 13685 | not run | -8120.293 (+0.000641 %) pass |
|  |  |  | fine | 73634 | not run | -8120.409 (-0.000793 %) pass |
| striker_final_energy | 0 J | warn 0.0126 J, fail 0.0314 J | coarse | 1996 | not run | 0.00383269 (0.00383 abs) pass |
|  |  |  | medium | 13685 | not run | 0.00234942 (0.00235 abs) pass |
|  |  |  | fine | 73634 | not run | 0.001489411 (0.00149 abs) pass |
| target_final_energy | 0.628 J | warn 0.0126 J, fail 0.0314 J | coarse | 1996 | not run | 0.6094016 (-2.96 %) pass (warn) |
|  |  |  | medium | 13685 | not run | 0.6143654 (-2.17 %) pass (warn) |
|  |  |  | fine | 73634 | not run | 0.617882 (-1.61 %) pass |

How some values were read:
- contact_time: 161 records, 4.83e-07 s apart [inhouse:standard coarse]
- contact_time: 281 records, 3.09e-07 s apart [inhouse:standard medium]
- contact_time: 521 records, 1.55e-07 s apart [inhouse:standard fine]
- first_contact_force: from the impulse the solver summed [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]
- striker_final_energy: at 7.73366e-05 s [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]
- target_final_energy: at 7.73366e-05 s [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| striker_stress_xx_first_plateau | inhouse:standard | coarse > medium > fine | -1.47 | - | 2 | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |
| target_stress_xx_first_plateau | inhouse:standard | coarse > medium > fine | -1.4 | 0.0352 | 2 | monotone | no | -4.714797e+07 | +41.9 % | 50.7 % | observed order 0.0352 differs from the expected 2 |
| striker_free_end_ux_final | inhouse:standard | coarse > medium > fine | 0.635 | 0.762 | 3 | monotone | no | 7.770469e-05 | +0.476 % | 1.8 % | observed order 0.762 differs from the expected 3 |
| target_free_end_ux_final | inhouse:standard | coarse > medium > fine | 0.623 | 0.623 | 3 | monotone | no | 0.0002320126 | +0.0012 % | 0.811 % | observed order 0.623 differs from the expected 3 |
| target_final_speed | inhouse:standard | coarse > medium > fine | 0.483 | 0.224 | - | monotone | - | 4.059334 | +1.48 % | 3.04 % |  |
| restitution | inhouse:standard | coarse > medium > fine | 0.487 | 0.277 | - | monotone | - | 1.019348 | +1.93 % | 4.82 % |  |
| contact_time | inhouse:standard | coarse > medium > fine | 1.29 | 1.59 | - | monotone | - | 3.878472e-05 | +0.301 % | 0.619 % |  |
| first_contact_force | inhouse:standard | coarse > medium > fine | 4.06 | 6.38 | - | monotone | - | -8120.412 | -0.000824 % | 3.96e-05 % |  |
| target_final_energy | inhouse:standard | coarse > medium > fine | 0.459 | 0.244 | - | monotone | - | 0.6401963 | +1.94 % | 4.51 % |  |

No convergence order for:
- striker_final_energy [inhouse:standard], striker_final_speed [inhouse:standard]: the value is zero within the target's tightest band on every level: no order to measure

Caveats from the case's builder:
- The bars are two bodies that only touch: merged nodes would make one bar of them.
- Stress steps are not smooth fields: read plateaus, not fronts.
- The mean speed of a bar is its momentum over its mass, not the velocity of one point: a bar that keeps vibrating has no single velocity.
- With equal impedances the ends stay together without force after the shorter bar is unloaded, until the longer bar's wave returns: a gap that stays shut is not a force.
- the limit in which bars behave like perfectly elastic particles: restitution 1
- transit times 19.334 and 19.334 us, impedance ratio 1.0000, contact time 38.668 us, final speeds 0 and 4 m/s, restitution 1
- results are needed at every transit time of the striker / 20; the run lasts 80 outputs
- of the energies at the end 0 J (striker) and 0 J (target) are vibration, the rest is the motion of the centre of mass

### impact_two_bars_unequal: Short steel bar striking a longer aluminium bar end on

dynamic, tier T1. Source: Timoshenko & Goodier, Theory of Elasticity, 3rd ed. (McGraw-Hill, 1970), ch. 14, longitudinal impact of bars (Saint-Venant's solution) (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.005 | 1971 | 847 | 0.002869 | 0.743 | meshed |
| medium | 0.0025 | 13744 | 7567 | 0.001383 | 0.809 | meshed |
| fine | 0.00125 | 74136 | 46054 | 0.0007573 | 1.45 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| coarse | inhouse:standard | ran | 7.14 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |
| medium | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| medium | inhouse:standard | ran | 14.2 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |
| fine | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| fine | inhouse:standard | ran | 27.8 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard |
| --- | --- | --- | --- | --- | --- | --- |
| striker_stress_xx_first_plateau | -4.108092e+07 Pa | warn 5 %, fail 10 % | coarse | 1971 | not run | -4.15477e+07 (-1.14 %) pass |
|  |  |  | medium | 13744 | not run | -4.235966e+07 (-3.11 %) pass |
|  |  |  | fine | 74136 | not run | -4.289192e+07 (-4.41 %) pass |
| target_stress_xx_first_plateau | -4.108092e+07 Pa | warn 5 %, fail 10 % | coarse | 1971 | not run | -4.224817e+07 (-2.84 %) pass |
|  |  |  | medium | 13744 | not run | -4.176217e+07 (-1.66 %) pass |
|  |  |  | fine | 74136 | not run | -4.179535e+07 (-1.74 %) pass |
| striker_free_end_ux_final | 0.0001286734 m | warn 2.36e-06 m, fail 5.89e-06 m | coarse | 1971 | not run | 0.0001315808 (+2.26 %) pass (warn) |
|  |  |  | medium | 13744 | not run | 0.0001304446 (+1.38 %) pass |
|  |  |  | fine | 74136 | not run | 0.0001298127 (+0.885 %) pass |
| target_free_end_ux_final | 0.0003472559 m | warn 2.36e-06 m, fail 5.89e-06 m | coarse | 1971 | not run | 0.000344829 (-0.699 %) pass (warn) |
|  |  |  | medium | 13744 | not run | 0.0003456023 (-0.476 %) pass |
|  |  |  | fine | 74136 | not run | 0.0003461645 (-0.314 %) pass |
| striker_final_speed | 0.470935 m/s | warn 0.08 m/s, fail 0.2 m/s | coarse | 1971 | not run | 0.5174269 (+9.87 %) pass |
|  |  |  | medium | 13744 | not run | 0.5004082 (+6.26 %) pass |
|  |  |  | fine | 74136 | not run | 0.4898923 (+4.03 %) pass |
| target_final_speed | 3.420143 m/s | warn 0.08 m/s, fail 0.2 m/s | coarse | 1971 | not run | 3.376564 (-1.27 %) pass |
|  |  |  | medium | 13744 | not run | 3.391516 (-0.837 %) pass |
|  |  |  | fine | 74136 | not run | 3.401761 (-0.537 %) pass |
| restitution | 0.7373021 1 | warn 0.02 1, fail 0.05 1 | coarse | 1971 | not run | 0.7147843 (-3.05 %) pass (warn) |
|  |  |  | medium | 13744 | not run | 0.722777 (-1.97 %) pass |
|  |  |  | fine | 74136 | not run | 0.7279673 (-1.27 %) pass |
| contact_time | 5.891883e-05 s | warn 2 %, fail 5 % | coarse | 1971 | not run | 5.848582e-05 (-0.735 %) pass |
|  |  |  | medium | 13744 | not run | 5.837948e-05 (-0.915 %) pass |
|  |  |  | fine | 74136 | not run | 5.848582e-05 (-0.735 %) pass |
| first_contact_force | -4108.092 N | warn 5 %, fail 10 % | coarse | 1971 | not run | -4101.937 (+0.15 %) pass |
|  |  |  | medium | 13744 | not run | -4105.585 (+0.061 %) pass |
|  |  |  | fine | 74136 | not run | -4107.759 (+0.00812 %) pass |
| striker_final_energy | 0.004405224 J | warn 0.00628 J, fail 0.0157 J | coarse | 1971 | not run | 0.005392697 (+22.4 %) pass |
|  |  |  | medium | 13744 | not run | 0.004982246 (+13.1 %) pass |
|  |  |  | fine | 74136 | not run | 0.004728176 (+7.33 %) pass |
| target_final_energy | 0.3095948 J | warn 0.00628 J, fail 0.0157 J | coarse | 1971 | not run | 0.2978644 (-3.79 %) pass (warn) |
|  |  |  | medium | 13744 | not run | 0.3008966 (-2.81 %) pass (warn) |
|  |  |  | fine | 74136 | not run | 0.3032411 (-2.05 %) pass (warn) |

How some values were read:
- contact_time: 245 records, 4.83e-07 s apart [inhouse:standard coarse]
- contact_time: 489 records, 2.42e-07 s apart [inhouse:standard medium]
- contact_time: 695 records, 2.15e-07 s apart [inhouse:standard fine]
- first_contact_force: from the impulse the solver summed [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]
- striker_final_energy: at 0.000117938 s [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]
- target_final_energy: at 0.000117938 s [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| striker_stress_xx_first_plateau | inhouse:standard | coarse > medium > fine | -1.03 | 0.343 | 2 | monotone | no | -4.52089e+07 | -10 % | 6.75 % | observed order 0.343 differs from the expected 2 |
| target_stress_xx_first_plateau | inhouse:standard | coarse > medium > fine | 0.381 | 3.73 | 2 | oscillatory | no | -4.179217e+07 | -1.73 % | 0.0118 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| striker_free_end_ux_final | inhouse:standard | coarse > medium > fine | 0.703 | 0.588 | 3 | monotone | no | 0.0001283248 | -0.271 % | 1.43 % | observed order 0.588 differs from the expected 3 |
| target_free_end_ux_final | inhouse:standard | coarse > medium > fine | 0.597 | 0.189 | 3 | monotone | no | 0.0003508271 | +1.03 % | 1.68 % | observed order 0.189 differs from the expected 3 |
| striker_final_speed | inhouse:standard | coarse > medium > fine | 0.672 | 0.432 | - | monotone | - | 0.4544446 | -3.5 % | 9.04 % |  |
| target_final_speed | inhouse:standard | coarse > medium > fine | 0.646 | 0.277 | - | monotone | - | 3.458127 | +1.11 % | 2.07 % |  |
| restitution | inhouse:standard | coarse > medium > fine | 0.659 | 0.358 | - | monotone | - | 0.749579 | +1.67 % | 3.71 % |  |
| contact_time | inhouse:standard | coarse > medium > fine | -0.0105 | - | - | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |
| first_contact_force | inhouse:standard | coarse > medium > fine | 2.16 | 0.485 | - | monotone | - | -4114.166 | -0.148 % | 0.195 % |  |
| striker_final_energy | inhouse:standard | coarse > medium > fine | 0.835 | 0.429 | - | monotone | - | 0.003865737 | -12.2 % | 22.8 % |  |
| target_final_energy | inhouse:standard | coarse > medium > fine | 0.459 | 0.0968 | - | monotone | - | 0.3423222 | +10.6 % | 16.1 % |  |

Caveats from the case's builder:
- The bars are two bodies that only touch: merged nodes would make one bar of them.
- Stress steps are not smooth fields: read plateaus, not fronts.
- The mean speed of a bar is its momentum over its mass, not the velocity of one point: a bar that keeps vibrating has no single velocity.
- With equal impedances the ends stay together without force after the shorter bar is unloaded, until the longer bar's wave returns: a gap that stays shut is not a force.
- unequal lengths and materials: the general case of Saint-Venant's solution, followed wave by wave in fea.verify.analytic.bar_bar_impact
- transit times 9.667 and 29.459 us, impedance ratio 2.9533, contact time 58.919 us, final speeds 0.470935 and 3.42014 m/s, restitution 0.737302
- results are needed at every transit time of the striker / 20; the run lasts 244 outputs
- of the energies at the end 5.28e-05 J (striker) and 0.07272 J (target) are vibration, the rest is the motion of the centre of mass

### impact_hertz_sphere: Hertz impact of an elastic ball on a rigid plane

dynamic, tier T2. Source: Johnson, K. L., Contact Mechanics (Cambridge University Press, 1985), sec. 11.4, impact of elastic spheres (section number from memory) (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.002 | 2832 | 1504 | 0.0008863 | 0.82 | meshed |
| medium | 0.0015 | 5548 | 3055 | 0.0006998 | 0.899 | meshed |
| fine | 0.001 | 14555 | 8635 | 0.000495 | 0.898 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| coarse | inhouse:standard | ran | 20.8 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |
| medium | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| medium | inhouse:standard | ran | 16.1 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |
| fine | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| fine | inhouse:standard | ran | 30.4 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard |
| --- | --- | --- | --- | --- | --- | --- |
| contact_szz_at_peak | -1.179767e+10 Pa | warn 5 %, fail 10 % | coarse | 2832 | not run | -1.146503e+10 (+2.82 %) pass |
|  |  |  | medium | 5548 | not run | -1.097017e+10 (+7.01 %) pass (warn) |
|  |  |  | fine | 14555 | not run | -9.793952e+09 (+17 %) MISS |
| top_uz_after_rebound | 0.0001898049 m | warn 3.8e-06 m, fail 9.49e-06 m | coarse | 2832 | not run | 0.000192929 (+1.65 %) pass |
|  |  |  | medium | 5548 | not run | 0.0001939331 (+2.17 %) pass (warn) |
|  |  |  | fine | 14555 | not run | 0.0001942051 (+2.32 %) pass (warn) |
| peak_floor_force | 3983.563 N | warn 5 %, fail 10 % | coarse | 2832 | not run | 4098.944 (+2.9 %) pass |
|  |  |  | medium | 5548 | not run | 4113.183 (+3.25 %) pass |
|  |  |  | fine | 14555 | not run | 4116.992 (+3.35 %) pass |
| contact_time | 3.796099e-05 s | warn 2 %, fail 5 % | coarse | 2832 | not run | 3.742954e-05 (-1.4 %) pass |
|  |  |  | medium | 5548 | not run | 3.720177e-05 (-2 %) pass |
|  |  |  | fine | 14555 | not run | 3.720177e-05 (-2 %) pass |
| peak_approach | -6.448767e-05 m | warn 5 %, fail 10 % | coarse | 2832 | not run | -6.371065e-05 (+1.2 %) pass |
|  |  |  | medium | 5548 | not run | -6.329669e-05 (+1.85 %) pass |
|  |  |  | fine | 14555 | not run | -6.318869e-05 (+2.01 %) pass |
| rebound_speed | 5 m/s | warn 0.1 m/s, fail 0.25 m/s | coarse | 2832 | not run | 4.999038 (-0.0192 %) pass |
|  |  |  | medium | 5548 | not run | 4.999211 (-0.0158 %) pass |
|  |  |  | fine | 14555 | not run | 4.999245 (-0.0151 %) pass |
| floor_impulse | 0.08220501 N s | warn 2 %, fail 5 % | coarse | 2832 | not run | 0.08219526 (-0.0119 %) pass |
|  |  |  | medium | 5548 | not run | 0.08219785 (-0.00871 %) pass |
|  |  |  | fine | 14555 | not run | 0.08219872 (-0.00765 %) pass |

How some values were read:
- contact_time: 1001 records, 7.59e-08 s apart [inhouse:standard coarse]
- contact_time: 1041 records, 7.59e-08 s apart [inhouse:standard medium, inhouse:standard fine]
- floor_impulse: from the impulse the solver summed [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]
- peak_approach: at 1.89805e-05 s; 81 records, 9.49e-07 s apart [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]
- peak_floor_force: at 1.82213e-05 s; 1041 records, 7.59e-08 s apart [inhouse:standard medium, inhouse:standard fine]
- peak_floor_force: at 1.82972e-05 s; 1001 records, 7.59e-08 s apart [inhouse:standard coarse]

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| contact_szz_at_peak | inhouse:standard | coarse > medium > fine | -3.04 | - | 2 | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |
| top_uz_after_rebound | inhouse:standard | coarse > medium > fine | -0.558 | 6.12 | 3 | monotone | no | 0.0001942421 | +2.34 % | 0.0238 % | observed order 6.12 differs from the expected 3 |
| peak_floor_force | inhouse:standard | coarse > medium > fine | -0.237 | 6.17 | - | monotone | - | 4117.501 | +3.36 % | 0.0155 % |  |
| contact_time | inhouse:standard | coarse > medium > fine | -0.567 | - | - | converged | - | 3.720177e-05 | -2 % | 0 % | the two finest values are equal: no discretization error is measurable |
| peak_approach | inhouse:standard | coarse > medium > fine | -0.835 | 6.27 | - | monotone | - | -6.317479e-05 | +2.04 % | 0.0275 % |  |
| rebound_speed | inhouse:standard | coarse > medium > fine | 0.395 | 7.35 | - | monotone | - | 4.999248 | -0.015 % | 7.28e-05 % |  |
| floor_impulse | inhouse:standard | coarse > medium > fine | 0.725 | 5.28 | - | monotone | - | 0.08219889 | -0.00744 % | 0.000254 % |  |

Caveats from the case's builder:
- The contact radius reaches only 0.80 mm on a 10 mm ball, and the approach 64.5 um: a penalty contact must not sink in by a comparable depth.
- The contact lasts 9.8 wave transits of the ball's diameter. The theory is quasi-static: a little energy stays in the ball as vibration, so the rebound is slightly slower than v.
- Forces of the plane are for the quarter model: a quarter of the ball's.
- The approach of the theory is the motion of the centre of mass, not of the top or the centre point.
- The stress at one point of the patch does not converge with this project's default explicit contact, which pushes on every node by itself: neighbouring nodes carry unequal shares. Measured at half the contact time on the coarse, medium and fine mesh: 3, 7 and 17 % below Hertz at the first point o...
- The material is elastic by definition; real steel would yield at 0.095 m/s even with a yield strength of 1500 MPa.
- peak approach 64.49 um, peak force 15934.3 N on the whole ball, contact time 37.961 us, peak pressure 11.798 GPa
- results are needed at every contact time / 40; the targets read the outputs 20 and 80

### impact_ball_drop: Elastic ball dropped on a rigid plane

dynamic, tier T2. Source: Johnson, K. L., Contact Mechanics (Cambridge University Press, 1985), sec. 11.4, impact of elastic spheres (section number from memory); free fall and Newton's law of restitution from any dynamics text (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.003 | 1341 | 667 | 0.001162 | 0.708 | meshed |
| medium | 0.002 | 2637 | 1402 | 0.0009073 | 0.843 | meshed |
| fine | 0.0015 | 5123 | 2846 | 0.0007166 | 0.756 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| coarse | inhouse:standard | ran | 179 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |
| medium | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| medium | inhouse:standard | ran | 162 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |
| fine | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| fine | inhouse:standard | ran | 141 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard |
| --- | --- | --- | --- | --- | --- | --- |
| centre_uz_half_fall | -0.00125 m | warn 1e-05 m, fail 5e-05 m | coarse | 1341 | not run | -0.00125 (-1.69e-06 %) pass |
|  |  |  | medium | 2637 | not run | -0.00125 (-1.59e-06 %) pass |
|  |  |  | fine | 5123 | not run | -0.00125 (-1.66e-06 %) pass |
| centre_uz_at_touch | -0.005 m | warn 1e-05 m, fail 5e-05 m | coarse | 1341 | not run | -0.005 (-1.69e-06 %) pass |
|  |  |  | medium | 2637 | not run | -0.005 (-1.59e-06 %) pass |
|  |  |  | fine | 5123 | not run | -0.005 (-1.64e-06 %) pass |
| centre_uz_at_apex | -2.126905e-07 m | warn 0.0001 m, fail 0.00025 m | coarse | 1341 | not run | -3.433012e-06 (-1.51e+03 %) pass |
|  |  |  | medium | 2637 | not run | -2.37428e-06 (-1.02e+03 %) pass |
|  |  |  | fine | 5123 | not run | -2.461402e-06 (-1.06e+03 %) pass |
| first_touch_time | 0.031933 s | warn 6.39e-05 s, fail 0.000319 s | coarse | 1341 | not run | 0.031933 (+0 %) pass |
|  |  |  | medium | 2637 | not run | 0.031933 (+0 %) pass |
|  |  |  | fine | 5123 | not run | 0.031933 (+0 %) pass |
| impact_speed | 0.3131557 m/s | warn 0.000626 m/s, fail 0.00313 m/s | coarse | 1341 | not run | 0.3131557 (+1.77e-06 %) pass |
|  |  |  | medium | 2637 | not run | 0.3131557 (+1.63e-06 %) pass |
|  |  |  | fine | 5123 | not run | 0.3131557 (+1.65e-06 %) pass |
| restitution | 1 1 | warn 0.02 1, fail 0.05 1 | coarse | 1341 | not run | 0.9994639 (-0.0536 %) pass |
|  |  |  | medium | 2637 | not run | 0.9993405 (-0.0659 %) pass |
|  |  |  | fine | 5123 | not run | 0.9991627 (-0.0837 %) pass |
| bottom_uz_highest_after_bounce | 0 m | warn 0.0001 m, fail 0.00025 m | coarse | 1341 | not run | -3.124469e-06 (-3.12e-06 abs) pass |
|  |  |  | medium | 2637 | not run | -2.171058e-06 (-2.17e-06 abs) pass |
|  |  |  | fine | 5123 | not run | -2.293659e-06 (-2.29e-06 abs) pass |
| contact_time | 0.0007896351 s | warn 5 %, fail 10 % | coarse | 1341 | not run | 0.000797381 (+0.981 %) pass |
|  |  |  | medium | 2637 | not run | 0.0007776401 (-1.52 %) pass |
|  |  |  | fine | 5123 | not run | 0.0007776401 (-1.52 %) pass |
| peak_floor_force | 1.52793 N | warn 5 %, fail 10 % | coarse | 1341 | not run | 1.605325 (+5.07 %) pass (warn) |
|  |  |  | medium | 2637 | not run | 1.602195 (+4.86 %) pass |
|  |  |  | fine | 5123 | not run | 1.606222 (+5.12 %) pass (warn) |

How some values were read:
- bottom_uz_highest_after_bounce: at 0.0648639 s; 75 records, 0.000499 s apart [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]
- contact_time: 3626 records, 1.97e-05 s apart [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]
- first_touch_time: 3626 records, 1.97e-05 s apart [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]
- peak_floor_force: at 0.0323158 s; 3626 records, 1.97e-05 s apart [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| centre_uz_half_fall | inhouse:standard | coarse > medium > fine | 0.0419 | 1.62 | 3 | oscillatory | no | -0.00125 | -1.63e-06 % | 1.8e-07 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| centre_uz_at_touch | inhouse:standard | coarse > medium > fine | 0.0609 | 2.6 | 3 | oscillatory | no | -0.005 | -1.63e-06 % | 8e-08 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| centre_uz_at_apex | inhouse:standard | coarse > medium > fine | 0.75 | 10.1 | 3 | oscillatory | no | -2.454085e-06 | -1.05e+03 % | 0.447 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| impact_speed | inhouse:standard | coarse > medium > fine | 0.152 | 8.63 | - | oscillatory | no | 0.3131557 | +1.65e-06 % | 3.15e-09 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| restitution | inhouse:standard | coarse > medium > fine | -0.921 | - | - | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |
| contact_time | inhouse:standard | coarse > medium > fine | -0.911 | - | - | converged | - | 0.0007776401 | -1.52 % | 0 % | the two finest values are equal: no discretization error is measurable |
| peak_floor_force | inhouse:standard | coarse > medium > fine | -0.0223 | - | - | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |

No convergence order for:
- first_touch_time [inhouse:standard]: the value is at round-off on every level: there is no order to measure
- bottom_uz_highest_after_bounce [inhouse:standard]: the value is zero within the target's tightest band on every level: no order to measure

Caveats from the case's builder:
- Gravity must act on the lumped nodal masses so that the free ball falls without straining.
- One step adds g dt, about a millionth of a m/s, to a velocity of 0.3 m/s: a velocity kept in single precision alone rounds that to a percent or two, always the same way, and the ball lands with the wrong energy. This project's explicit engine keeps the velocity in double precision whatever solver...
- The flight lasts 63.9 ms against a contact of 0.79 ms: the run is long in time steps, and the energy balance over it is part of the check.
- The weight is 0.7 % of the peak contact force and is left out of the Hertz numbers.
- The contact lasts 8.8 wave transits of the ball's diameter: a little energy stays in the ball as vibration, so it returns slightly below its first height.
- A restitution given as a number (below 1) is a property of a material model with dissipation; an elastic ball on a rigid plane has none to give.
- fall time 31.9330 ms, impact speed 0.31316 m/s, contact time 0.7896 ms, peak approach 84.0 um, peak force 6.112 N on the whole ball
- results are needed at every fall time / 64; the targets read the outputs 32, 64 and 130; the restitution compares the speeds at 31.2258 and 33.4299 ms, both in free flight

### impact_sliding_block: Block sliding to rest on a level plane with friction

dynamic, tier T1. Source: Meriam, J. L., Kraige, L. G., Engineering Mechanics: Statics and Dynamics (Wiley), friction of a block on a plane; particle kinetics (any edition) (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.005 | 1307 | 639 | 0.002322 | 0.701 | meshed |
| medium | 0.0035 | 2287 | 1200 | 0.001882 | 0.77 | meshed |
| fine | 0.0025 | 4786 | 2721 | 0.001433 | 0.565 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| coarse | inhouse:standard | ran | 19.9 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |
| medium | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| medium | inhouse:standard | ran | 11.3 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |
| fine | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| fine | inhouse:standard | ran | 14.3 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard |
| --- | --- | --- | --- | --- | --- | --- |
| centre_ux_half_way | 0.006883084 m | warn 0.000184 m, fail 0.000459 m | coarse | 1307 | not run | 0.006883498 (+0.00601 %) pass |
|  |  |  | medium | 2287 | not run | 0.006883312 (+0.0033 %) pass |
|  |  |  | fine | 4786 | not run | 0.006884468 (+0.0201 %) pass |
| centre_ux_at_rest | 0.009177446 m | warn 0.000184 m, fail 0.000459 m | coarse | 1307 | not run | 0.009211467 (+0.371 %) pass |
|  |  |  | medium | 2287 | not run | 0.009226555 (+0.535 %) pass |
|  |  |  | fine | 4786 | not run | 0.009214186 (+0.4 %) pass |
| stopping_time | 0.05812382 s | warn 2 %, fail 5 % | coarse | 1307 | not run | 0.05873572 (+1.05 %) pass |
|  |  |  | medium | 2287 | not run | 0.05903077 (+1.56 %) pass |
|  |  |  | fine | 4786 | not run | 0.05868814 (+0.971 %) pass |
| friction_force | -0.0392266 N | warn 0.00196 N, fail 0.00392 N | coarse | 1307 | not run | -0.03875946 (+1.19 %) pass |
|  |  |  | medium | 2287 | not run | -0.03880944 (+1.06 %) pass |
|  |  |  | fine | 4786 | not run | -0.03895924 (+0.682 %) pass |
| normal_force | 0.0784532 N | warn 0.00392 N, fail 0.00785 N | coarse | 1307 | not run | 0.07785345 (-0.764 %) pass |
|  |  |  | medium | 2287 | not run | 0.07820852 (-0.312 %) pass |
|  |  |  | fine | 4786 | not run | 0.07832895 (-0.158 %) pass |
| friction_work | 0.00036 J | warn 7.2e-06 J, fail 1.8e-05 J | coarse | 1307 | not run | 0.0003515143 (-2.36 %) pass (warn) |
|  |  |  | medium | 2287 | not run | 0.0003493987 (-2.94 %) pass (warn) |
|  |  |  | fine | 4786 | not run | 0.0003488228 (-3.1 %) pass (warn) |

How some values were read:
- friction_force: from the impulse the solver summed [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]
- friction_work: at 0.0764787 s [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]
- normal_force: from the impulse the solver summed [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]
- stopping_time: 51 records, 0.00153 s apart [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| centre_ux_half_way | inhouse:standard | coarse > medium > fine | -2.7 | - | 3 | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |
| centre_ux_at_rest | inhouse:standard | coarse > medium > fine | -0.0996 | 0.834 | 3 | oscillatory | no | 0.00921967 | +0.46 % | 0.657 % | oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and is less reliable than for monotone convergence |
| stopping_time | inhouse:standard | coarse > medium > fine | 0.244 | - | - | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |
| friction_force | inhouse:standard | coarse > medium > fine | 1.18 | - | - | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |
| normal_force | inhouse:standard | coarse > medium > fine | 3.22 | 5.73 | - | monotone | - | 0.07836086 | -0.118 % | 0.0509 % |  |
| friction_work | inhouse:standard | coarse > medium > fine | -0.552 | 6.7 | - | monotone | - | 0.0003487125 | -3.14 % | 0.0395 % |  |

Caveats from the case's builder:
- Gravity put on at once makes the block bounce on a penalty contact: the normal force swings about the weight, and with it the friction force. The mean motion is still the closed form.
- A penalty friction law has an elastic stick range before it slides; it must be small against the motion read.
- The block does not tip: friction coefficient x height = 5 mm against a length of 40 mm.
- Once the block stands it must stay: a friction law that keeps pushing a resting block shows as a drift after the stop.
- stopping time 61.1830 ms, stopping distance 9.1774 mm, mass 8.0 g, friction force 39.227 mN
- results are needed at every stopping time / 40; the targets read output 20 and the last

### impact_block_slope_holds: Block held by friction on a slope below the friction angle

dynamic, tier T1. Source: Meriam, J. L., Kraige, L. G., Engineering Mechanics: Statics and Dynamics (Wiley), friction of a block on a plane; particle kinetics (any edition) (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.005 | 1307 | 639 | 0.002322 | 0.555 | meshed |
| medium | 0.0035 | 2287 | 1200 | 0.001882 | 0.588 | meshed |
| fine | 0.0025 | 4786 | 2721 | 0.001433 | 0.708 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| coarse | inhouse:standard | ran | 12.1 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |
| medium | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| medium | inhouse:standard | ran | 12.4 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |
| fine | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| fine | inhouse:standard | ran | 14.5 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard |
| --- | --- | --- | --- | --- | --- | --- |
| centre_ux_held | 0 m | warn 3.27e-06 m, fail 1.63e-05 m | coarse | 1307 | not run | 1.305226e-08 (1.31e-08 abs) pass |
|  |  |  | medium | 2287 | not run | 1.320513e-08 (1.32e-08 abs) pass |
|  |  |  | fine | 4786 | not run | 1.304585e-08 (1.3e-08 abs) pass |
| holding_friction_force | -0.008622526 N | warn 0.000431 N, fail 0.000862 N | coarse | 1307 | not run | -0.00862266 (-0.00155 %) pass |
|  |  |  | medium | 2287 | not run | -0.008622695 (-0.00197 %) pass |
|  |  |  | fine | 4786 | not run | -0.008622759 (-0.00271 %) pass |
| normal_force | 0.07797792 N | warn 0.0039 N, fail 0.0078 N | coarse | 1307 | not run | 0.07797822 (+0.000385 %) pass |
|  |  |  | medium | 2287 | not run | 0.07797836 (+0.000554 %) pass |
|  |  |  | fine | 4786 | not run | 0.07797844 (+0.000663 %) pass |

How some values were read:
- holding_friction_force: from the impulse the solver summed [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]
- normal_force: from the impulse the solver summed [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| holding_friction_force | inhouse:standard | coarse > medium > fine | -1.15 | - | - | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |
| normal_force | inhouse:standard | coarse > medium > fine | -1.1 | 2.89 | - | monotone | - | 0.07797851 | +0.000755 % | 0.000114 % |  |

No convergence order for:
- centre_ux_held [inhouse:standard]: the value is zero within the target's tightest band on every level: no order to measure

Caveats from the case's builder:
- Gravity put on at once makes the block bounce on a penalty contact: the normal force swings about the weight, and with it the friction force. The mean motion is still the closed form.
- A penalty friction law has an elastic stick range before it slides; it must be small against the motion read.
- The block does not tip: friction coefficient x height = 2 mm against a length of 40 mm.
- Put on at once, the weight makes the normal force swing, the friction limit swings with it, and the block creeps each time the limit dips below the pull of gravity (0.084 mm in 60 ms at a coefficient of 0.5, measured with this project's explicit engine). The ramp of gravity removes that.
- A regularised friction law (one that needs a little sliding speed to build its force) lets the block drift for ever: that is what this case is for.
- slope 6.310 degrees, friction angle 11.310 degrees; without friction the block would slide 1.635 mm in 60 ms

### impact_block_slope_slides: Block sliding down a slope above the friction angle

dynamic, tier T1. Source: Meriam, J. L., Kraige, L. G., Engineering Mechanics: Statics and Dynamics (Wiley), friction of a block on a plane; particle kinetics (any edition) (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.005 | 1307 | 639 | 0.002322 | 0.644 | meshed |
| medium | 0.0035 | 2287 | 1200 | 0.001882 | 0.674 | meshed |
| fine | 0.0025 | 4786 | 2721 | 0.001433 | 0.7 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| coarse | inhouse:standard | ran | 12.2 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |
| medium | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| medium | inhouse:standard | ran | 12.2 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |
| fine | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| fine | inhouse:standard | ran | 13.2 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard |
| --- | --- | --- | --- | --- | --- | --- |
| centre_ux_half_time | 0.0002760169 m | warn 5 %, fail 10 % | coarse | 1307 | not run | 0.0002761205 (+0.0375 %) pass |
|  |  |  | medium | 2287 | not run | 0.0002761318 (+0.0416 %) pass |
|  |  |  | fine | 4786 | not run | 0.0002760917 (+0.0271 %) pass |
| centre_ux_final | 0.001321976 m | warn 5 %, fail 10 % | coarse | 1307 | not run | 0.001323035 (+0.0801 %) pass |
|  |  |  | medium | 2287 | not run | 0.001323107 (+0.0856 %) pass |
|  |  |  | fine | 4786 | not run | 0.001323256 (+0.0968 %) pass |
| final_speed | 0.04793978 m/s | warn 5 %, fail 10 % | coarse | 1307 | not run | 0.04803199 (+0.192 %) pass |
|  |  |  | medium | 2287 | not run | 0.04800142 (+0.129 %) pass |
|  |  |  | fine | 4786 | not run | 0.04811645 (+0.369 %) pass |
| friction_force | -0.0150592 N | warn 0.000753 N, fail 0.00151 N | coarse | 1307 | not run | -0.01504949 (+0.0644 %) pass |
|  |  |  | medium | 2287 | not run | -0.01504991 (+0.0617 %) pass |
|  |  |  | fine | 4786 | not run | -0.0150313 (+0.185 %) pass |

How some values were read:
- friction_force: from the impulse the solver summed [inhouse:standard coarse, inhouse:standard medium, inhouse:standard fine]

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| centre_ux_half_time | inhouse:standard | coarse > medium > fine | 0.719 | - | 3 | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |
| centre_ux_final | inhouse:standard | coarse > medium > fine | -0.396 | - | 3 | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |
| final_speed | inhouse:standard | coarse > medium > fine | -1.47 | - | - | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |
| friction_force | inhouse:standard | coarse > medium > fine | -2.28 | - | - | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |

Caveats from the case's builder:
- Gravity put on at once makes the block bounce on a penalty contact: the normal force swings about the weight, and with it the friction force. The mean motion is still the closed form.
- A penalty friction law has an elastic stick range before it slides; it must be small against the motion read.
- The block does not tip: friction coefficient x height = 2 mm against a length of 40 mm.
- The acceleration is the small difference of gravity along the slope and friction: an error of 1 % in the friction force changes it by 2.2 %. That is why the bands are those of a stress.
- The formula is for a rigid block. With a coefficient of 0.5 this elastic block chatters as it starts to slide: the normal force falls to zero again and again, the mean friction is 2.4 % below mu N and the block slides 14 % too far (measured with this project's explicit engine). At 0.2 it follows ...
- slope 16.310 degrees, acceleration 0.87163 m/s^2, slide 1.3220 mm in 60 ms
- results are needed at every run time / 40; the targets read output 20 and the last

### impact_taylor_bar: Taylor bar: copper rod on a rigid wall

dynamic, tier T2. Source: Taylor, G. I. (1948) 'The use of flat-ended projectiles for determining dynamic yield stress I: theoretical considerations', Proc. R. Soc. Lond. A 194:289-299 (paid). Targets read from verify/targets.yaml.

| Level | Size asked [m] | Nodes | Elements | h [m] | Mesh [s] | Status |
| --- | --- | --- | --- | --- | --- | --- |
| coarse | 0.0012 | 2064 | 983 | 0.0006424 | 0.728 | meshed |
| medium | 0.0009 | 3695 | 1872 | 0.0005183 | 0.666 | meshed |
| fine | 0.0007 | 7828 | 4294 | 0.000393 | 0.797 | meshed |

| Level | Variant | Status | Solve [s] | Solver | Device | Threads | Reason / notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| coarse | inhouse:standard | ran | 35.7 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |
| medium | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| medium | inhouse:standard | ran | 56.2 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |
| fine | inhouse:calculix | refused | - | - | - | - | a dynamic study cannot run on backend 'inhouse': the in-house explicit dynamics solver does not cover this study: the integration preset 'calculix' is not available: the explicit engine has one rule, 4 points per element with a lumped mass |
| fine | inhouse:standard | ran | 46.9 | - | cuda:1 | 8 | Contact acts only between the surface pairs and rigid walls that were named; everything else passes through.; No rate effects, damage, failure or element erosion.; Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly. |

| Target | Reference | Tolerance | Level | Nodes | inhouse:calculix | inhouse:standard |
| --- | --- | --- | --- | --- | --- | --- |
| length_change | -0.01161258 m | warn 0.000416 m, fail 0.000831 m | coarse | 2064 | not run | -0.01144598 (+1.43 %) pass |
|  |  |  | medium | 3695 | not run | -0.01144373 (+1.45 %) pass |
|  |  |  | fine | 7828 | not run | -0.01145731 (+1.34 %) pass |

Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error against the reference, which only means something where the reference is exact for this model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order within 0.2 of the expected one):

| Target | Variant | Levels | Order vs reference | Order, three grids | Expected | Type | Asymptotic | Extrapolated | Extrapolated vs reference | Fine-grid band | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| length_change | inhouse:standard | coarse > medium > fine | 0.151 | - | - | divergent | no | - | - | - | no positive observed order exists for these values and refinement ratios: no extrapolated value, no band |

Caveats from the case's builder:
- Taylor's theory has no radial inertia and no elastic strain: its foot radius (5.35 mm) is far below what a solid model gives and is not a target.
- The usual benchmark of this rod has linear hardening of 100 MPa and published final lengths near 21.5 mm; this case has no hardening because Taylor's theory has none. With that hardening this project's engine gives 21.540 mm, 3.5 % above Taylor's estimate.
- The empirical formula of Wilkins and Guinan gives 19.93 mm here.
- The rod rebounds elastically at a few m/s once it has stopped: the length must be read as a distance between its ends, not as the displacement of one end.
- rho U^2 / Y = 1.1504; Taylor: final length 20.787 mm, undeformed length 7.914 mm, duration 83.05 us
- measured with this project's explicit engine, same material: 20.954 mm (3 x 30 elements) and 20.938 mm (4 x 40)
