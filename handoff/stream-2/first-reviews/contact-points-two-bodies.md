# First review of `stream-2/contact-points-two-bodies`: what the builder reported and what the reviewers found

The corrections for these findings were cut off mid-work. The last commit of the branch ("UNFINISHED, NOT VERIFIED") and the commits just before it hold whatever was corrected; which findings that covers was not checked. Treat every finding below as open until shown otherwise.

## The builder's report

### summary

Built the two-body check of the two contact methods and made the status text true. Worktree <work>/fea-wt13, branch stream-2/contact-points-two-bodies, three commits on top of dc7f379, working tree clean, nothing pushed. No kernel and no default was changed.

DESIGN (<work>/fea-wt13\tests\explicit\test_contact_two_bodies.py, new; helper in <work>/fea-wt13\tests\explicit\impact_cases.py)
- Bodies: two balls of different size and material, not a ball on a block. Reason: for a flat, hertz_impact takes body 2 as a half-space of unlimited mass, which no block a test can mesh is; for two balls the closed form has every number, and a ball follows the contact as one mass once the contact outlasts a few wave transits. Nothing is equal on the two sides, so a method cannot pass by symmetry: radius 10 / 15 mm, E 10 / 40 MPa, nu 0.3 / 0.2, density 1000 / 2500 kg/m^3, meshes that do not match. The softer ball gives 79 % of the approach.
- Speed 0.1 m/s with zero total momentum: contact radius 0.068 and 0.045 of the two radii, 11.3 and 9.6 wave transits, inside the limits hertz_impact flags (0.1 and 5), so the function gives no note.
- Model: a quarter of each ball (new helper quarter_ball_mesh: two octants of ball_mesh, the planes x = 0 and y = 0 as faces, flat to the last bit), frictionless supports on both planes, one SurfacePair sphere to sphere, default penalty, single precision, 1.25 contact times, 1000 force records per contact time, stress read at half the contact time at the pole node of each ball.
- Three meshes, "points" and "nodes" side by side: coarse (8 and 12 cells across the radii, 26,880 elements, 1.31 / 1.55 element edges across the contact radius), medium (12 and 18; 90,720; 2.07 / 2.38), fine (16 and 24; 215,040; 2.75 / 3.21; marked slow). Every measured value is written in the test (MEASURED, LATERAL, FASTER, ACROSS) with a limit of 1e-3 around it.
- The reference is checked inside the test file, not trusted: static forms typed from the fetched pages, the two surfaces by numerical integration of the point load on a half-space, and two point masses integrated in the lab frame (nothing of the reduced mass or the contact time put in).

WHAT EACH METHOD DOES BETWEEN TWO BODIES (stress zz at the first point of contact over Hertz's peak pressure; upper = softer ball, lower = stiffer)
- Contact at points: coarse 0.9686 / 0.9396, medium 0.9735 / 0.9848, fine 0.9829 / 1.0010. So within 3 % in both balls with two edges across the contact radius, within 2 % with three, 6 % off with one and a half. Once on a finer mesh that no test runs (20 and 30 cells, 420,000 elements): 0.9879 / 1.0054.
- Contact at nodes (the default): coarse 1.1550 / 0.8364, medium 1.1014 / 1.0018, fine 1.1042 / 1.0576, finer 1.1041 / 1.0828. It does not come to Hertz with the mesh: the softer ball stays 10 % too high and the stiffer one climbs after it. This is a fault of the default method; it is held in the test with its numbers and nothing was changed.
- The two balls have one pressure at that point. Their readings are 31.9, 10.0, 4.7 % apart with nodes (2.1 % finer) and 2.9, 1.1, 1.8 % with points (1.8 % finer).

MISSES, HELD WITH THEIR NUMBERS
1. Contact at points, stress sideways (xx = yy) at the first point: Hertz 0.80 and 0.70 of the peak pressure; measured 0.7623 / 0.7395 (medium), 0.7613 / 0.7306 (fine), 0.7613 / 0.7313 (finer): 5 % below in the softer ball, 4 to 6 % above in the stiffer one, and 8 % below / 6 % above at three times the speed. It goes with the size of the contact, not with the mesh. Cause not found.
2. Contact at points, the two balls stay 1.8 % apart in stress zz on the fine and the finer mesh. Cause not found.
3. Force, contact time and approach are the same with both methods to 0.43 % on the two finer meshes but 1 to 3 % off Hertz (force +2.4 to +3.1 %, time -1.7 to -2.1 %, approach -1.2 to -1.7 %), and further off at three times the speed (force +4.7 % points, +5.1 % nodes). I take this as the limit of the theory (contact not small against the balls) because methods and meshes agree and it grows with the contact; no third solver confirmed it.

EQUAL AND OPPOSITE, ENERGY
Both methods give each ball the same force and impulse with opposite sign: to 8e-8 of the peak force and 3e-8 of the impulse in single precision, to 2e-16 and 3e-16 in double precision. Energy balance error at most 6.3e-8; energy created or lost in the contact 2.3e-6 to 6.2e-6 (points) and 1.8e-5 to 7.5e-5 (nodes) of the starting kinetic energy, under the 1e-4 limit the wall test uses; restitution 0.99987 to 0.99994.

STATUS TEXT
<work>/fea-wt13\research\synthesis\build-status.md, only the lines on contact method "points": the "3.4 times" figure is no longer called withdrawn (the friction test holds it for a block with too little damping: 3.34 times with points, 1.09 with nodes, both within 0.5 % with enough damping; measured again today), and the two-body check is described with its numbers and its two misses. "Not ready to be the default" is left as it is: that is the owner's decision.

### commits

- 061c355 (Stream 2) Contact between two elastic bodies: two balls against Hertz, at points and at nodes -- files: tests/explicit/test_contact_two_bodies.py (new), tests/explicit/impact_cases.py (ball_mesh split into _octants; QUARTER_BALL_FACES and quarter_ball_mesh added; ball_mesh checked to give the same bits as before)
- c2bdb02 (shared status file, message asks Stream 3 to review) Status text: contact at points between two bodies, and the 3.4 times figure (for Stream 3 to review) -- file: research/synthesis/build-status.md (14 lines added, 3 removed, all in the bullet on contact method "points")
- 5e9f9a1 (Stream 2) Two-ball contact tests: limits at ten times what was measured -- file: tests/explicit/test_contact_two_bodies.py (limits tightened only: 3e-3 to 1e-3 around the held numbers, 1e-6/1e-7 to 2e-8/1e-8 in the reference test, double-against-single held to 1e-5; none made wider)

### tests

All run from <work>/fea-wt13 with PYTHONPATH=<work>/fea-wt13/src and PY=<work>/oriental-fea/.venv/Scripts/python.exe, never more than two workers.

COMMANDS AND LAST LINES
1. "$PY" -m ruff check src/fea tests (before each of the three commits) -> "All checks passed!"
2. "$PY" -m pytest tests/explicit -p no:cacheprovider -n 2 --dist loadfile --durations=15 (the whole folder whose tests changed; state just before commit 061c355, without the two quarter-ball cases added after it) -> "363 passed, 1 skipped in 522.65s (0:08:42)". The skip is tests\explicit\test_impact_hook.py:155 "the contact module is present" (confirmed by running that file with -rs: "7 passed, 1 skipped in 7.04s").
3. "$PY" -m pytest tests/explicit/test_contact_two_bodies.py tests/explicit/test_contact_accuracy.py tests/explicit/test_contact_points.py tests/explicit/test_impact_friction.py -p no:cacheprovider -n 2 --dist loadfile -rA (state of commit 061c355) -> "79 passed in 366.63s (0:06:06)"
4. Final state (commit 5e9f9a1): "$PY" -m pytest tests/explicit/test_contact_two_bodies.py tests/explicit/test_contact_accuracy.py tests/explicit/test_contact_points.py -p no:cacheprovider -n 2 --dist loadfile -rA --durations=8 -> "48 passed in 289.17s (0:04:49)"
5. The new file alone on one worker: "21 passed in 304.50s (0:05:04)" (before the two quarter-ball cases were added); its tests not marked slow took 111.57 s in the first run. Slowest single tests: fine mesh 53 to 99 s, three times the speed 35 to 78 s, medium 20 to 46 s, coarse 11 to 22 s (shared GPU, so they vary).
Other files that import impact_cases (test_impact_bodies.py, test_impact_hook.py, test_impact_study.py, test_impact_wall.py, test_contact_accuracy.py) are inside run 2. The whole suite was not run, as told. tests/verify was not run: nothing there changed.

NEW TESTS (23 cases; 9 marked slow: everything on the fine mesh, the three-times-speed test, the double precision test)
- test_the_reference_is_hertz_for_two_bodies (CPU): hertz_impact gives no note, a/R < 0.07, transits 11.34 and 9.56; a^3 = 3FR/(4E*), d = a^2/R, p0 = 3F/(2 pi a^2) and hertz_sphere agree to 1e-12 (measured 6e-16 at most); the two surfaces under Hertz's pressure by dblquad fit d - r^2/(2R1) - r^2/(2R2) at r = 0, 0.5a, 0.9a (measured 2e-16, limit 1e-8 = ten times the tolerance asked of the integral); compliance share 0.7913; two masses integrated with solve_ivp: contact time 2.1e-10 off, approach 8.5e-10, force 1.3e-9, final speeds 1.9e-9, impulse 9.6e-10 (limit 2e-8).
- test_a_quarter_ball_is_the_cut_of_the_whole_ball_between_two_flat_planes [2 cases] (CPU): same nodes as the cut of ball_mesh, a quarter of the elements and of the mass (1e-12), plane nodes exactly 0, sphere nodes on the sphere (1e-12), off-axis centre refused with ValueError.
- test_two_balls_against_hertz_in_force_time_approach_and_stress_at_the_first_point [3 meshes x 2 methods]: force, contact time, approach over Hertz and stress zz in both balls equal the MEASURED table within 1e-3 (contact time within 2.5 records of 1000); edges across the contact radius as in ACROSS; nothing released or missed, no contact left at the end; overlap of the surfaces under 5 % of the approach (measured 4.4 % at most).
- test_contact_at_points_comes_to_the_stress_of_hertz_in_both_bodies_and_contact_at_nodes_does_not [3 meshes]: nodes more than 8 % too high in the softer ball (measured 15.5, 10.1, 10.4 %), nodes more than 2.5 times as far off as points and the two balls more than 2 times as far apart; points on the coarse mesh between 5 and 7 % off (measured 6.0); on medium and fine points under 3 % off and under 2 % apart (measured 2.6 / 1.7 and 1.1 / 1.8); the sideways stress equals LATERAL within 1e-3 and is held as a miss: 0.94 to 0.96 of Hertz in the softer ball, 1.03 to 1.07 in the stiffer.
- test_force_time_and_approach_do_not_depend_on_the_method_and_are_a_little_off_hertz [medium, fine]: methods within 6e-3 of each other (measured 4.3e-3 at most); force 1.02 to 1.035, time 0.975 to 0.985, approach 0.98 to 0.99 of Hertz.
- test_at_three_times_the_speed_both_methods_are_further_off_hertz_alike (medium mesh, 0.3 m/s, a/R 0.1055, the function gives one note): FASTER values within 1e-3; excess in force and shortfall in approach more than 1.4 times those at 0.1 m/s (measured 1.7 / 1.6 and 1.8 / 1.9); sideways stress 0.7355 / 0.7449, further from Hertz than at 0.1 m/s on both sides.
- test_what_one_ball_gets_the_other_loses_and_the_energy_is_accounted_for [3 meshes x 2 methods]: momentum gained by each ball over the pair impulse is +1 and -1 within 3e-7 (measured 2.6e-8 at most); pair impulse over 2 m v of the reduced mass 1 within 2e-4 (measured 3.1e-5 to 7.3e-5 short); mass times acceleration of each ball against the pair force at every output under 5e-7 of the peak (measured 8.1e-8 at most); balance error under 5e-7 (measured 6.3e-8 at most); contact energy error under 1e-4 (measured up to 7.5e-5, the limit of test_impact_wall.py); no friction energy; penalty energy under 5 % (measured 4.1 % at most); restitution 1 within 5e-4 (measured 0.99987 to 0.99994).
- test_in_double_precision_the_two_balls_push_each_other_to_round_off [2 methods, coarse]: force on the two balls opposite to 1.9e-16 of the peak and momentum of the two together 3.3e-16 of the impulse (limit 2e-14, written why: sums over 40,000 nodes); each ball against the summed pair impulse 4e-10 (limit 5e-9); force, time, approach and both stresses move by 9.8e-7 at most against single precision (limit 1e-5).

### measured

HOW: runs of run_explicit on the GPU through the new test file (printed "[measured]" lines, last full run at commit 5e9f9a1), quarter models, forces times four; ratios are to fea.verify.analytic.hertz_impact. Stress at the pole node of each ball at half the contact time over minus Hertz's peak pressure.

Hertz for the pair at 0.1 m/s (computed by hertz_impact in this session): contact radius 0.67996 mm (0.0680 and 0.0453 of the radii), approach 77.058 um, contact time 2.26802 ms, peak pressure 627,357 Pa, peak force 0.607491 N, wave transits 11.34 and 9.56, compliance share of the softer ball 0.79130. At 0.3 m/s: a/R 0.10552 and 0.07035, one note from the function.

Force / contact time / approach / szz upper / szz lower (single precision; the same in four runs):
- coarse (8,12; 26,880 elements; 1.31 / 1.55 edges across the contact radius): points 1.0283 / 0.971 / 0.9750 / 0.9686 / 0.9396; nodes 0.9749 / 0.992 / 0.9859 / 1.1550 / 0.8364
- medium (12,18; 90,720; 2.07 / 2.38): points 1.0274 / 0.979 / 0.9833 / 0.9735 / 0.9848; nodes 1.0308 / 0.982 / 0.9875 / 1.1014 / 1.0018
- fine (16,24; 215,040; 2.75 / 3.21): points 1.0243 / 0.980 / 0.9839 / 0.9829 / 1.0010; nodes 1.0271 / 0.983 / 0.9880 / 1.1042 / 1.0576
- finer, measured once with a scratch script, not held by a test (20,30; 420,000 elements; 3.45 / 4.04 edges): points 1.0258 / 0.980 / 0.9840 / 0.9879 / 1.0054; nodes 1.0209 / 0.984 / 0.9868 / 1.1041 / 1.0828
Furthest from Hertz in szz: points 6.0, 2.6, 1.7 % (1.2 % finer); nodes 16.4, 10.1, 10.4 % (10.4 % finer). Two balls apart: points 2.9, 1.1, 1.8 % (1.8 % finer); nodes 31.9, 10.0, 4.7 % (2.1 % finer).
Sideways stress (xx = yy) with points, upper / lower (Hertz 0.80 / 0.70): medium 0.7623 / 0.7395, fine 0.7613 / 0.7306, finer 0.7613 / 0.7313; with nodes on the finer mesh 0.7210 / 0.7205.
Three times the speed, medium mesh: points 1.0474 / 0.967 / 0.9699, sideways 0.7355 / 0.7449; nodes 1.0506 / 0.972 / 0.9762.

Equal and opposite, energy (coarse, medium, fine; points then nodes):
- momentum gained over the pair impulse, distance from +1 and -1: 8.8e-9/1.7e-8, 8.8e-9/2.8e-9, 1.4e-8/2.6e-8; nodes 7.5e-9/5.1e-9, 5.3e-9/1.4e-9, 1.1e-8/2.0e-8
- mass times acceleration against the pair force, of the peak: points 6.0e-8, 5.4e-8, 5.4e-8; nodes 5.4e-8, 4.7e-8, 8.1e-8
- balance error: 3.0e-8, 3.4e-8, 6.2e-8; nodes 2.8e-8, 3.3e-8, 6.3e-8
- contact energy error over the starting kinetic energy: points 6.2e-6, 3.5e-6, 2.3e-6; nodes 7.5e-5, 3.1e-5, 1.8e-5
- energy in the penalty springs at most: points 3.7, 2.2, 1.6 %; nodes 4.1, 2.4, 1.7 %
- overlap over the approach: points 0.035, 0.024, 0.016; nodes 0.044, 0.031, 0.023
- pair impulse short of 2 m v: points 6.2e-5, 3.6e-5, 3.2e-5; nodes 7.3e-5, 5.4e-5, 3.1e-5; restitution points 0.99989, 0.99993, 0.99994; nodes 0.99987, 0.99990, 0.99994
- double precision, coarse: mass times acceleration against the pair force 1.8e-16 (points) and 1.9e-16 (nodes); momentum of the two together +3.3e-16 and -1.1e-16 of the impulse; each against the summed pair impulse 4.0e-10 and 1.1e-10; double against single precision moves force, time, approach and the two stresses by 9.8e-7 at most.

Friction numbers behind the status text, measured again today by tests/explicit/test_impact_friction.py (-rA): damping 2.0e4 1/s at 1.05 times the friction angle: nodes 1.0922, points 3.3360 of the rigid block's speed; damping 5.0e4 1/s: nodes 1.0006, points 0.9951 at 1.05 times; 1.0001 / 0.9992 at 1.2; 1.0000 / 0.9993 at 1.5; no damping: 0.95 times: nodes -0.0001, points 0.0336 of the free speed; 1.05 times: nodes 1.5266, points 1.6686. The damping shares 2.6 % and 6.6 % of critical follow from alpha / (2 omega) at 60 kHz; the 60 kHz and "needs 3.8 % (nodes) and 5.8 % (points)" were read from that test's comments and not measured in this session.

Earlier in this session, scratch only (<scratch>/wave2/points-two-bodies/): the same softer ball alone on a rigid plane at 0.5 m/s (a/R 0.155) with points reads force 1.062, time 0.9525, approach 0.957 of Hertz, szz 0.998 and sideways 0.749 against Hertz's 0.80, so the sideways miss is there with a single body too; ball_mesh gives the same bits after the refactor (21 arrays, 3 parameter sets); building the 24-division quarter ball takes 3.8 s.

### sources

1. https://en.wikipedia.org/wiki/Contact_mechanics (fetched and read in this session): 1/E* = (1-nu1^2)/E1 + (1-nu2^2)/E2; 1/R = 1/R1 + 1/R2; a = sqrt(R d); F = (4/3) E* sqrt(R) d^(3/2); p0 = 3F/(2 pi a^2); a^3 = 3FR/(4E*); the point-load kernel 1/(pi E*) 1/r.
2. https://amesweb.info/HertzianContact/HertzianContactCalculationSteps.aspx (fetched and read; it names Budynas and Nisbett, Shigley's Mechanical Engineering Design, 8th ed., and Beer and Johnston): contact radius of two spheres, pmax = 3F/(2 pi a^2), and the axis stresses sigma_x = sigma_y = -pmax[(1 - |z/a| atan(1/|z/a|))(1+nu) - 1/(2(1+z^2/a^2))], sigma_z = -pmax/(1+z^2/a^2), which at z = 0 give -(1+2nu) pmax/2 sideways (0.80 and 0.70 here) and -pmax along the axis.
How hertz_impact's two-body forms were checked against things independent of my typing of them: (a) its E*, R, a, p0 and approach equal the forms typed from the two pages to 6e-16, and hertz_sphere agrees; (b) the surfaces of the two balls under Hertz's pressure, by numerical integration of the point load on a half-space (scipy dblquad), fit the gap of the two spheres at three radii to 2e-16, which is what defines E* and R; (c) two point masses on the Hertz spring integrated in the lab frame (scipy solve_ivp) give contact time, peak approach, peak force, final speeds and impulse to 2e-9, which checks the reduced mass, the constant 2.9433 and the peak forms without using them. (a) to (c) are now a test in the repository (test_the_reference_is_hertz_for_two_bodies).
Not from a fetched text: the contact-time constant and the peak-approach form of the impact (hertz_impact cites Johnson sec. 11.4 and Goldsmith; I did not read those, the check is (c)). My rough estimate of why the sideways stress is off (curved interface) was from memory, not checked, and is not used anywhere.

### other_streams_files

One file outside Stream 2's folders: <work>/fea-wt13\research\synthesis\build-status.md (shared status text; commit c2bdb02, of its own, message asks Stream 3 to review). Only the bullet on contact method "points" is touched; the lines before it (242-243) and the two lines on the Taylor bar are byte for byte as before.

Removed (old lines 244-245):
  times it slides 1.7 times as fast as a rigid block (1.5 times with the default; the result warns). An earlier figure,
  "3.4 times at 1.05 times that angle" for a damped block, could not be repeated and is withdrawn. The Taylor bar
Put in their place (new lines 244-248):
  times it slides 1.7 times as fast as a rigid block (1.5 times with the default; the result warns). The earlier figure,
  "3.4 times at 1.05 times that angle" for a damped block, is that of a block with too little damping, and a test holds
  it: with 2.6 % of critical damping at the 60 kHz of the block's vibration, where "points" needs 5.8 % and the default
  3.8 %, it slides 3.34 times as fast as a rigid block (1.09 times with the default); with 6.6 % both methods are within
  0.5 % of the rigid block. The Taylor bar

Removed (old line 248):
  Its stress is checked against theory for a ball on a wall only, not between two bodies.
Put in its place (new lines 251-259):
  Its stress is checked against Hertz's theory for a ball on a wall and, since 2026-12-25, between two balls of different
  size and material (`tests/explicit/test_contact_two_bodies.py`; contact radius 0.07 and 0.05 of the two radii). At the
  first point of contact "points" is within 3 % of the theory in both balls with two element edges across the contact
  radius and within 2 % with three (6 % off with one and a half); the default is 10 to 16 % too high in the softer ball
  on every mesh. Two misses of "points" there do not go away with the mesh, cause not found: the stress sideways is 5 %
  below the theory in the softer ball and 4 to 6 % above in the stiffer one, and the two balls read 1.8 % apart where
  they have one pressure. Force, contact time and approach are the same with both methods to half a per cent once two
  edges span the contact radius, and 1 to 3 % off the theory, more for a larger contact. What one ball gets the other
  loses, and the energy balance closes to 1e-7.

No file under src/fea/verify, tests/verify, verify/targets.yaml, src/fea/studies, src/fea/core or docs was changed, and no source file under src at all.

### not_done

NOT VERIFIED
- Why force, contact time and approach are 1 to 3 % off Hertz. I take it as the theory's limit (both methods and all meshes agree, and it grows with the contact size; the same ball on a rigid wall shows it too), but no independent solution of this pair was run (no CalculiX run: its contact impacts are slow and it was not part of the task).
- Why contact at points reads the sideways stress 5 % off Hertz in each ball, and why its two balls stay 1.8 % apart in stress zz. Neither shrinks with the mesh. It may be the theory's limit, the way the stress is recovered at a surface node, or the method; I could not tell, and say so in the test and in the status text. This is the open fault of "points" from this check; held with its numbers, nothing tuned.
- The fault of the default method "nodes" (10 % or more too high in the softer ball on every mesh, not converging) is held in the test and reported, not repaired: kernels and defaults were not to be touched.
- The meshes have 1.3 to 3.2 element edges across the contact radius (4.0 in the one finer run). Whether "points" reaches 1 % in both balls on a still finer mesh was not measured; the finer run (1.2 % and 0.5 %) is in no test because it takes about 100 s per method.
- "Needs 3.8 % and 5.8 % of critical damping at 60 kHz" in the status text is read from the comments of tests/explicit/test_impact_friction.py, not measured by me.
- The folder run of tests/explicit (363 passed, 1 skipped) was made before the two quarter-ball cases and the tighter limits were added to the new file; after those only the new file with test_contact_accuracy.py and test_contact_points.py was run again (48 passed). The whole suite and tests/verify were not run.

NOT DONE, BY INSTRUCTION OR BY CHOICE
- No registered verification case and no entry in verify/targets.yaml (Stream 3's).
- Not pushed, no pull request, not merged.
- Other texts that still carry the old statements were left alone, since only the named lines of build-status.md were mine to change: research/synthesis/takeover-plan.md:141 and research/synthesis/takeover-stream-2.md:20, 60 and 83 ("slides 3.4 times too fast" without the damping condition; "for a ball on a wall only"), src/fea/verify/cases/impact_hertz_sphere.py near line 141, and the result text in src/fea/explicit/study_contact.py that quotes the wall numbers for "points".
- The medium-mesh tests take 20 to 46 s each on the shared GPU, around the 30 s line of the slow marker; they are not marked slow so that two meshes always run. The file takes about 5 minutes with the slow tests and about 2 minutes without.
- The security scan the session hook asks for after code changes was not run: the change is test code of a numerical library with no web app or API to scan, the tool and key are not set up here, and nothing was to be installed.

QUESTIONS
- Owner: the two-body check adds to the case for "points" on contact stress (3 % and 2 % against 10 % and more that does not converge) and adds two small misses of its own (sideways stress, 1.8 % between the bodies). Whether that changes the default, its stiffness or its damping is yours to decide; nothing was changed.
- Stream 3: please review commit c2bdb02 (status text). Do you want a registered two-body verification case built on these numbers, and should the takeover texts and impact_hertz_sphere.py be brought in line?
- Stream 2 or owner: is it worth one run of a third solver on this pair to settle whether the 5 % sideways miss belongs to Hertz's theory at this contact size or to the method?

## What the reviewers checked

- all: All runs are mine, from <work>/fea-wt13 at 5e9f9a1 with its src on PYTHONPATH; the worktree was clean before and after (git status empty), nothing in any repository was changed. My scripts and outputs are in <scratch>/wave2/review_points-two-bodies_all/ : cpu_checks.py, run_case.py, run_pair.py, shares.py, faces_in_contact.py, pairs_log.txt, other_pairings.txt, penalty_and_speed.txt, medium_nodes_whole.txt, finer_points.txt (other files in that folder are not mine and I did not use them).  FOUND SOUND - The reference. I typed the two-body Hertz forms again (1/E* = sum of (1-nu^2)/E, 1/R = 1/R1 + 1/R2, reduced mass, d = (15 m v^2 / (16 E* sqrt R))^(2/5), F = (4/3) E* sqrt(R) d^1.5, a = sqrt(R d), p0 = 3F/(2 pi a^2), tc = 2.9433 d/v): E* 8.6957 MPa, R 6 mm, m 3.7449 g, d 77.058 um, F 0.60749 N, a 0.67996 mm, p0 0.62736 MPa, tc 2.2680 ms. hertz_impact gives all nine to 2e-16. Share of the softer ball 0.7913. Stress at the centre: zz = -p0 and sideways -(1+2nu)/2 p0 in each body are the right forms for frictionless half-spaces. test_the_reference_is_hertz_for_two_bodies is a real check (surface integral and two masses integrated apart), it passed. - Slow enough: 11.34 and 9.56 bar-wave transits (7.0 and 6.2 with the shear speed). Measured: on the medium mesh the stress at the first point follows the cube root of the run's own force with one constant factor from 0.32 to 0.68 of the contact time, loading and unloading (points 0.9634-0.9648 and 0.9755-0.9761; nodes 1.0888-1.0911 and 0.9871-0.9918), so the single reading at half time is not noise. - The stress is read at the pole node of each ball (both at the origin, not welded), nodal value recovered from that body's elements only, component zz; same place and kind as the theory. - Mesh mass against the spheres: -7.5e-6 at most. ball_mesh gives the same bits as at dc7f379 (three parameter sets, all seven arrays). - Numbers typed into the test, repeated with my own script (not the test's meet): coarse, medium and fine with both methods give MEASURED to the last digit; the finer mesh no test runs gives 0.9879 / 1.0054 and sideways 0.7613 / 0.7313 with points, as the docstring says. pytest: reference, quarter-ball, all coarse cases, the medium cases and the three-times-speed test passed; FASTER repeated (1.0474/0.967/0.9699 and 1.0506/0.972/0.9762). - Contact at points: a quarter stands for the whole balls (coarse: 0.9686/0.9396 quarter, 0.9688/0.9394 whole; force 1.0283 and 1.0282). - How the approach is shared, which the test holds only as arithmetic on the inputs: measured from centre of mass to pole node at half time, the softer ball gives 0.786 (points, medium and fine) and 0.790 (nodes, medium) of the two; Hertz 0.7913. - Equal terms: same meshes, same penalty number (default 0.05) for both methods. With four times the penalty on the medium mesh the ranking stays (points 0.9780/0.9870, nodes 1.0773/0.9767). - Equal and opposite, energy: the test reads each ball's momentum and mass times acceleration from the nodal fields against the contact's own pair force and impulse, so it can fail; coarse runs gave 7.5e-9 to 1.7e-8, balance 3e-8, contact energy 6.2e-6 (points) and 7.5e-5 (nodes), limit 1e-4 as test_impact_wall.py:124. - Limits sit near the measured values and the measured values are beside them; ruff passes on the two files. - Status text on the 3.4 times figure: true to the test. I ran it: points 3.3360, nodes 1.0922; with CALM 0.9951 and 1.0006; 2e4 and 5e4 1/s are 2.65 % and 6.6 % of critical at 60 kHz. (The test holds 3.336 within 15 %; that limit is older than this change.) - Only three files changed (build-status.md, impact_cases.py, the new test); no kernel, no default; the status diff is confined to the bullet on "points" and is in a commit of its own. - The builder's reading that force, time and approach are off Hertz because the balls are not half-spaces is supported, not proven: each ball's own compression is 0.94-0.96 (a/R 0.068) and 0.97-0.98 (a/R 0.045) of Hertz's static value for the force of the moment, and the coarse mesh at 0.3 m/s (1.73 and 2.11 edges across the contact radius, against 2.07 and 2.38 for medium at 0.1 m/s) gives force 1.0435 with points against 1.0274. - Mesh at the contact: 8 to 16 six-node faces inside the contact circle on the coarse mesh, 32 to 40 on medium, 56 to 64 on fine (whole circle); the element at the edge of the contact is about as long as the contact radius on coarse and medium. The test says the edges across; it is thin, and the findings below show what that costs.  NOT CHECKED The whole suite and tests/verify; the double precision test; the equal-and-opposite tests on medium and fine; the fine-mesh tests through pytest (run through my script only); the web pages the reference test cites; a third solver for the 1 to 3 %; the cause of the sideways miss (I only narrowed it, see finding 5) and of the 1.8 %; why nodes differs between quarter and whole (the mass-tied penalty on the cut is my guess, not shown).

## Findings (7)

### F0 (wrong_claim, lens all): `research/synthesis/build-status.md`:254

**Summary:** "The default is 10 to 16 % too high in the softer ball on every mesh" is true only for the mesh pairings the test runs. With contact at nodes the excess goes to the ball whose mesh is the coarser one at the first point, not to the softer ball, and it reaches 26 to 32 %. All three test meshes keep 2 cells to 3, which makes the softer ball the coarser one at the contact on every level (first corner node at 0.60/0.52, 0.35/0.33, 0.25/0.24 of the contact radius).

**Failure scenario:** Same balls, speed, default penalty and mesh helper as the test, only the cells changed. 16 and 18 cells (softer ball finer: first corner node at 0.247 a against 0.325 a): nodes reads stress zz 1.0633 in the softer ball and 1.3245 in the stiffer one, over the test's own reference (6 % and 32 % too high). 14 and 18 cells: 1.0632 and 1.2643. Two like soft balls with 12 and 13 cells: 1.1756 and 0.9996 over Hertz's pressure for the force of the moment; two like stiff balls with 17 and 18 cells: 1.1476 and 1.0382. The test's pairing 12 and 18 gives its 1.1014 and 1.0018. So the owner reads a fault of 10 to 16 % tied to softness where it is up to 32 % and tied to the mesh.

**Evidence:** run_case.py c1618 nodes quarter 50 and c1418 nodes quarter 10 (output in other_pairings.txt): 'stress zz 1.0633 1.3245', 'stress zz 1.0632 1.2643'; the 16/18 reading is steady in time ('zz lower / own p' 1.3104 to 1.3146 from 0.32 to 0.68 tc). run_pair.py swapped nodes, twice, same digits (pairs_log.txt): 'zz 1.0553 1.3146'. run_pair.py soft nodes / stiff nodes: 'zz 1.1756 0.9996', 'zz 1.1476 1.0382'. Test: tests/explicit/test_contact_two_bodies.py:56 MESHES all 2:3; :268 'assert at_nodes[0] > 1.08' ties the excess to the upper ball; docstring :16-20.

**Suggested fix:** Add one pairing with the finer mesh on the softer ball (16 and 18 cells runs in about 25 s) and hold its numbers. Say in the status text and docstring that the default reads 6 to 32 % too high, most in the ball with the coarser mesh at the contact, not 'in the softer ball'.

### F1 (wrong_claim, lens all): `research/synthesis/build-status.md`:253

**Summary:** "Points is within 3 % of the theory in both balls with two element edges across the contact radius and within 2 % with three", and the two balls "1.8 % apart", hold for the three pairings tested and only against the impact theory's peak pressure. Another pairing with more than two edges on both sides breaks each limit, and the reference flatters the method by 0.8 to 0.9 points because the run's force is 2.3 to 2.7 % above the theory's.

**Failure scenario:** (a) Other pairings, points, test's own reference: 16 and 18 cells (2.75 and 2.38 edges across) reads 0.9670 and 0.9678, 3.3 and 3.2 % off, over the test's limit of 3 %; 14 and 18 cells (2.39 and 2.38 edges) reads 0.9743 and 1.0003, the two balls 2.6 % apart, over the test's limit of 2 % (and the '1.8 %' is 0.1 % for 16/18). (b) The stress is divided by Hertz's peak pressure for the theory's peak force, while the force at that output is 1.0272 (medium), 1.0232 (fine), 1.0246 (finer) of it. The reading follows the cube root of the run's own force with a constant factor through the middle of the contact, so against the pressure Hertz gives for the force the run carries points is 3.5 and 2.4 % low on medium (not 2.6 and 1.5), 2.5 and 0.7 % on fine (not 1.7 and +0.1), 2.0 and 0.3 % on the finer mesh, 4.0 and 6.9 % on coarse. Four times the penalty leaves it at 3.2 and 2.3 % on medium, so it is not the penalty.

**Evidence:** run_pair.py swapped points (pairs_log.txt): 'force 1.0226 ... zz 0.9598 0.9606' over the own-force pressure, times cbrt(1.0226) = 1.0075 for the test's reference. run_case.py c1418 points quarter 10 (other_pairings.txt): 'stress zz 0.9743 1.0003'. run_case.py medium points quarter 50: 'zz upper / own p' 0.9634 to 0.9648 and 'zz lower / own p' 0.9755 to 0.9761 over 19 outputs; fine points quarter 20: 0.9754 and 0.9933 at half time; finer_points.txt: force 1.0246, zz 0.9879 1.0054; penalty_and_speed.txt: penalty 0.2, force 1.0317, zz 0.9780 0.9870. Test: tests/explicit/test_contact_two_bodies.py:126 divides by ref['peak_pressure']; :273 'off["points"] < 0.03 and apart["points"] < 0.02'; docstring :261.

**Suggested fix:** Hold the stress both over Hertz's impact pressure and over Hertz's static pressure for the force of that output (factor cbrt of force over peak force), add a pairing off the 2:3 ratio, and state the worst measured: about 3.5 % low with two edges across, 2.5 % with three, the two balls up to 2.6 % apart.

### F2 (wrong_claim, lens all): `research/synthesis/build-status.md`:257

**Summary:** "Force, contact time and approach are the same with both methods to half a per cent once two edges span the contact radius" does not hold for another pairing with 2.4 edges on both sides: the force of contact at nodes moves by 2.6 % with the pairing of the meshes, that of contact at points by 0.5 %.

**Failure scenario:** 14 and 18 cells (2.39 and 2.38 edges across the contact radius), default penalty, 0.1 m/s: nodes gives force 1.0049, contact time 0.989, approach 0.9913 of Hertz; points 1.0243, 0.982, 0.9860. The methods are 1.9 % apart in force and 0.7 % in time; the test's limit is 0.6 %, and its band 1.02 to 1.035 for the force would also fail for nodes. With 16 and 18 cells nodes gives approach 0.9935, outside the test's band 0.98 to 0.99. So 'the methods agree, the meshes agree', the argument the docstring uses to put the 1 to 3 % on the theory, rests on the 2:3 pairings.

**Evidence:** other_pairings.txt: 'c1418 nodes ... force 1.0049 (at t/tc 0.4960), contact time 0.9890, approach of the centres 0.9913'; 'c1418 points ... force 1.0243 ..., contact time 0.9820, approach of the centres 0.9860'; 'c1618 nodes ... force 1.0230 ..., contact time 0.9880, approach of the centres 0.9935'. Test: tests/explicit/test_contact_two_bodies.py:284 '< 6e-3', :286 the bands; docstring :24-28.

**Suggested fix:** Hold force, time and approach on a pairing off the 2:3 ratio too, and say in the text that the force with the default method depends on how the two meshes meet (1.005 to 1.031 of Hertz measured on meshes with two edges or more across), while points stays within 1.023 to 1.027.

### F3 (weak_test, lens all): `tests/explicit/test_contact_two_bodies.py`:56

**Summary:** The three levels are one family of meshes: 8/12, 12/18, 16/24 cells, always 2 to 3, with the softer ball always slightly the coarser one at the contact. Material and mesh are confounded, so the test cannot tell which of them a number goes with, and every statement on 'what holds between two bodies' is a statement on this family. The comment 'the elements at the contact are about as large on both sides' hides that with contact at nodes a difference of 4 to 14 % in element size decides which ball reads high.

**Failure scenario:** A change to the default method that moved its excess from one side to the other, or doubled it for unequal meshes, would pass every test here: the test asserts 'at_nodes[0] > 1.08' for the upper ball only, on pairings where the upper ball is the coarser one. The three findings above are what one or two further pairings show (nodes 32 % high in the stiffer ball; points 3.3 % off and 2.6 % apart; methods 1.9 % apart in force).

**Evidence:** faces_in_contact.py and the list printed after run_pair.py swapped2: first corner node at 0.597/0.522 a (coarse), 0.348/0.325 a (medium), 0.247/0.238 a (fine) for upper/lower; 14 cells 0.289 a, 16 cells 0.247 a on the upper ball against 18 cells 0.325 a on the lower. Runs as in the three findings above.

**Suggested fix:** Add at least one pairing where the softer ball has the finer mesh at the contact (16/18 or 14/18, about 100,000 to 120,000 elements, 20 to 26 s a run here) with both methods, and hold its numbers beside the others.

### F4 (wrong_claim, lens all): `research/synthesis/build-status.md`:255

**Summary:** The sideways stress is given as one of "two misses of points", in the paragraph on why points is not ready to be the default, but it is held and stated for points only. The default method misses it by about twice as much in the softer ball, and its miss grows with the mesh. The comparison is not side by side here, as the task asked.

**Failure scenario:** Sideways stress at the first point over the test's reference, Hertz 0.80 and 0.70. Nodes: 0.7315 / 0.7135 on medium (8.6 % below, 1.9 % above), 0.7209 / 0.7199 on fine (9.9 % below, 2.8 % above), 0.7179 / 0.6507 with 16 and 18 cells (10 % and 7 % below). Points: the test's 0.7623 / 0.7395 and 0.7613 / 0.7306 (5 % below, 4 to 6 % above). Also, 'goes with the size of the contact and not with the mesh' leaves out the penalty: with four times the penalty points reads 0.7721 / 0.7548 on medium. And the cause can be narrowed: between two like balls at the same contact radius points reads 0.7755 / 0.7791 (two soft balls, Hertz 0.80: 3 % below) and 0.6965 / 0.6954 (two stiff balls, Hertz 0.70: 0.6 % below), so the part with opposite signs in the two balls (the stiffer one above Hertz) appears only when the pair is unlike.

**Evidence:** run_case.py medium nodes quarter 50: 'xx 0.7314 0.7135'; fine nodes quarter 10: 'xx 0.7209 0.7199'; other_pairings.txt c1618 nodes: 'xx 0.7179 0.6507'; penalty_and_speed.txt: points, penalty 0.2, 'xx 0.7721 0.7548'; run_pair.py soft points / stiff points: 'sideways 0.7755 0.7791', 'sideways 0.6965 0.6954' (pairs_log.txt). Test: tests/explicit/test_contact_two_bodies.py:78 LATERAL and :274-277 hold points only; docstring :29-32.

**Suggested fix:** Hold the sideways stress of contact at nodes beside that of points on the same meshes, and say in the status text that both methods miss it (nodes 9 to 10 % below in the softer ball) and that between like balls points is 0.6 to 3 % below.

### F5 (minor, lens all): `tests/explicit/impact_cases.py`:195

**Summary:** "A frictionless support on them makes the quarter stand for a whole ball" holds for contact at points (to 2e-4) but not for contact at nodes: the stress numbers held for nodes to 1e-3 are those of the quarter model and differ from whole balls by 0.2 to 2.4 % of the peak pressure. The test checks the quarter against the whole for geometry and mass only.

**Failure scenario:** Coarse mesh, nodes: quarter 1.1550 / 0.8364 (the test's numbers), whole balls 1.1637 / 0.8124, so '16.4 % below' in the stiffer ball is 18.8 % in whole balls. Medium, nodes: quarter 1.1014 / 1.0018, whole 1.1035 / 0.9950, so the docstring's '0.2 % above' is 0.5 % below. Force, time and approach agree (0.9749/0.992/0.9859 against 0.9751/0.991/0.9849). The statements on the methods do not change.

**Evidence:** run_case.py coarse nodes whole 10: 'stress zz 1.1637 0.8124'; coarse nodes quarter 10: '1.1550 0.8364'; coarse points whole 10: '0.9688 0.9394' against quarter '0.9686 0.9396'; medium_nodes_whole.txt: 'stress zz 1.1035 0.9950' (362,880 elements, 126 s).

**Suggested fix:** Say in the test that the numbers for nodes are those of the quarter model, and add one whole-ball run on the coarse mesh for each method against the quarter (107,520 elements, 42 to 46 s here).

### F6 (minor, lens all): `tests/explicit/test_contact_two_bodies.py`:24

**Summary:** The "1 to 3 % off the theory" in force, time and approach is a number at the default penalty: the softness of the penalty hides part of the distance, and it is larger on the coarser meshes (overlap 3.5, 2.4, 1.6, 1.2 % of the approach with points on the four meshes), so 'the meshes agree' is partly two errors that cancel.

**Failure scenario:** Medium mesh, penalty 0.2 in place of 0.05: points gives force 1.0322, time 0.973, approach 0.9762 (1.0274, 0.979, 0.9833 at the default); nodes 1.0297, 0.976, 0.9797 (1.0308, 0.982, 0.9875). The approach is 2.0 to 2.4 % and the time 2.4 to 2.7 % off Hertz, outside the test's bands 0.98 to 0.99 and 0.975 to 0.985. The status text's 'half a per cent' between the methods still holds there (0.24 % force, 0.36 % approach).

**Evidence:** penalty_and_speed.txt, first two blocks (run_case.py medium points|nodes quarter 10 0.1 0.2). Docstring lines 24-28 of the test; build-status.md:258.

**Suggested fix:** Say that the figures are at the default penalty and give the pair at four times the penalty beside them, or hold one such run.
