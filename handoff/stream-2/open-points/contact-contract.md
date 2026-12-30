# Re-check of stream-2/event-contact-contract at 88cdc8a: what is still open

Six of the eight first-review findings are cured. The one line of behaviour (w_stat in `state`) was found sound: with repeats the branch equals an oracle run bit for bit where the base differs in 37 to 41 of 73 arrays; without repeats 14 runs are the same bits as the base; the extra copy is not measurable in time. No finding changes a result: the open points are sentences that say more than holds and tests that cannot fail. Points P0 to P7:

## P0 (first-review finding 2, partly cured)

STILL WRONG: The sentence the fix added to the module docstring, tests/explicit/test_contact_figures.py lines 10-12, 'Every run below sets the penalty by name (PENALTY)', and line 30, 'the figures below are those of this value, whatever the default', are not true of five of the nine cases in that file. Lines 61, 67, 93 and 111 make SurfacePair(...) without a penalty and test_contact_limits.true_and_reported (line 18) builds with default options; the result is then divided by PENALTY (lines 85, 93, 112). With the default set to 0.1 in a scratch copy these fail: test_the_contact_frequency_of_a_pair_at_the_first_touch[face], [edge], [corner], test_a_node_on_a_node_has_twice_the_penalty_and_like_meshes_stay_near_it, test_one_layer_of_flat_wide_elements_under_fine_ones_has_more_than_the_step_allows_for_before_the_touch. So the complaint of the finding (the file says its figures hold whatever the default and the runs do not set the penalty) is cured for the Taylor bar and the slope and still stands for the first-touch runs, now under a sentence that says the opposite. Cure: penalty=PENALTY in those four SurfacePair calls, or say which runs set it.

WHAT THE SKEPTIC DID: The named defect is gone. tests/explicit/test_contact_figures.py line 132 sets explicit_contact_penalty = PENALTY in the Taylor run, line 155 penalty=PENALTY on the slope's wall, limits are rel=0.05 about the values (lines 137-138, 173-174). my/fig_now.py (the fix agent's script, read and copied; GPU) at 0.05: deepest foot node 35.18 / 74.17 um, recorded 61.58 / 105.24 um, let go distance 1.4585 / 1.8682, speed 1.5266 / 1.6686: all as the comments say. With PENALTY of the module set in-process to 0.045, 0.055, 0.03, 0.1, 0.2 all three scheme tests FAIL (0.045: 44.77 / 72.48 um; 0.055: 30.01 / 71.88 um), so a ten percent move of the penalty is now noticed where a factor of four passed before. Figures of the comments at other penalties measured again and right: 57.75 / 101.72 um at 0.03, 18.05 / 32.20 at 0.1 (comment says 18.0), 9.30 / 20.53 at 0.2; let go 1.3527 / 1.5337, 1.2205 / 1.2548, 1.3485 / 1.2496; after the whole 80 microseconds 32.6 and 142.7 um (rev/probe2.py b). Then the claim 'whatever the default', tried: my/default_penalty.py changes the default of explicit_contact_penalty in the scratch copy's extras.py from 0.05 to 0.1 and runs the whole file (output: 9 passed with the default as it is; with 0.1 exit 1, 5 failed, 4 passed). The Taylor, let-go, start-speed and wall-step tests pass unchanged, so those are pinned.

TEST THAT HOLDS IT: tests/explicit/test_contact_figures.py::test_the_foot_of_a_taylor_bar_goes_less_deep_behind_the_wall_with_contact_at_nodes and ::test_let_go_just_above_the_friction_angle_a_block_slides_too_far_and_further_with_contact_at_points (both gpu-marked). Checked that they can fail: FAIL at each of five other penalties set in-process (my/fig_now.py), PASS with the package default changed (pinned by name). Nothing holds the sentence 'every run sets the penalty by name'.

## P1 (first-review finding 5, partly cured)

STILL WRONG: src/fea/explicit/contact_contract.py lines 94-101 replace one sentence that is false at rounding by two. 'It does not raise it, but for rounding in one case: when the options of the contact module set its frequency floor to zero and nothing is in contact' and 'at 1e-8 of that stable step the fall is below rounding and the bound is left as it is'. Measured with the floor the contact module sets itself, nothing in contact, no stiffness damping, 4000 calls each: bounds from 0.9e-8 to 1.1e-8 of the stable step: raised 174 (by 2.22e-16), lowered 146, the same 3680; from 0.5e-8 to 2e-8: raised 420; from 2e-8 to 4e-8: raised 406 with nodes and 61 with points; from 4e-8 to 1e-7: raised 8 with nodes, 0 with points; above 1e-7 never. The same in the two stand-ins, which the sentence names as always lowering: FakeContact and WallContact raised the bound in 46 of 2000 calls with bounds from 1e-9 to 1e-2 (log), all below 1.8e-8 of the stable step. So there is a second case, a bound shorter than about 1e-7 of the stable step with any floor, and at 1e-8 the bound is left as it is in about nine calls of ten, not in all (the builder's 'change 0.0' is the one value exactly 1e-8, which I also get). With stiffness damping of 0.3 or 30 stable steps I found no raise down to 1e-9. No effect on a run: the solver stops at 1e-3 of the first bound (DEFAULT_DT_COLLAPSE_FRACTION). It is the same kind of miss as the finding, moved four decades further down; the test draws bounds from 0.05 to 1 only and cannot see it.

WHAT THE SKEPTIC DID: The original case is now told right and held. rev/probe2.py a against the worktree: raised 288, same 226, lowered 86 of 600, largest raise 4.44e-16, as before (no code change). my/f5_bound.py, 4000 calls per case, floor 0 by the options, nothing in contact, bounds 0.05 to 1 of the stable step: largest raise 2.22e-16 without stiffness damping, 6.66e-16 with 0.3 and 8.88e-16 with 30 stable steps, the same in both schemes: the contract's 'at most 2.2e-16 ... and 8.9e-16 with'. With the floor the module sets itself every one of 4000 calls lowered the bound, least 7.77e-5 (nodes) and 1.29e-4 (points): the contract's 7.8e-5. Test limit 8e-15 against 8.9e-16 measured. The test can fail: in the scratch copy a fold kernel that returns the bound 1e-13 higher, or 2e-14 higher in the damping branch, fails test_step_of_the_contact_module_raises_the_bound_by_no_more_than_rounding in both schemes, and a fold that takes the minimum fails its 'it does happen' line (my/mut3.py, my/mut2.py; a first try of mine with f64(1.0 + 1.0e-13) was no change at all, since a Warp literal is float32, and is not counted). Then the new wording itself, tried outside the range the test draws: my/f5_bound.py parts 3, 4, 7 and my/f5_near.py.

TEST THAT HOLDS IT: tests/explicit/test_contact_contract.py::test_step_of_the_contact_module_raises_the_bound_by_no_more_than_rounding[nodes|points] holds the case of the finding (floor 0, nothing in contact); checked that it fails for a raise of 1e-13 and of 2e-14 and for a fold that never raises. No test holds the two sentences about short bounds.

## P2 (first-review finding 6, partly cured)

STILL WRONG: tests/explicit/test_contact_contract.py::test_the_last_record_is_in_the_meta_of_every_stored_step_as_the_contract_says (lines 627-640) cannot tell the last record from the first for nine of the ten values the paragraph names. Its contact object Marked gives the same value at every record (MARKS, lines 433-450) and line 640 compares the stored step with that constant. In the scratch copy, with solver.py lines 1214-1216 changed to take all five values of meta['contact'] from the first record ([0] for [-1]), the whole file passes (62 passed, my/mut2.py f6_all_five_from_the_first_record; also mut.py f6_solver_meta_first_record). With contact_penalty, contact_friction, contact_wall_work and contact_energy_error of meta taken from the first record and only contact_work from the last, it passes too (f6_contact_energies_but_work_from_the_first_record). No other test reads these values against a history (grep: test_impact_hook.py line 65 compares 'active' with a constant, test_explicit_yield_wall.py line 110 takes a maximum). So 'the last record', the words of the contract and of the test's name, is held for contact_work alone; the code is right today by reading. Cure: let the marks change from record to record (as Pushing does for its forces) and compare with the history at the step's time.

WHAT THE SKEPTIC DID: The text is cured: the contract has the paragraph 'The stored steps' (lines 127-130) and STORED_STEP_KEYS (line 280), and they say what solver.py 1209-1217 does (meta has the energies of history[key][-1]; meta['contact'] has max_penetration, active, released, wall_force, pair_force of the last record, the forces as lists). rev/probes.py item 2 against the worktree prints exactly those keys. The new test holds the names: in the scratch copy (mut.py) the solver dropping 'released' from the stored step, leaving the contact energies out of meta, storing the forces as arrays, adding 'missed', and the contract losing 'active' each fail it; all the energies taken from the first record fail it too (through contact_work). What it does not hold is in the next field.

TEST THAT HOLDS IT: tests/explicit/test_contact_contract.py::test_the_last_record_is_in_the_meta_of_every_stored_step_as_the_contract_says: holds the key names, their order, the list form and the place of the energies (5 single changes caught in the scratch copy); checked that it does NOT fail for a stored step that carries the first record instead of the last (3 single changes pass).

## P3 (wrong_claim): <work>/fea-wt10\src\fea\explicit\contact_contract.py:97

SUMMARY: Three statements in the time-step paragraph (lines 94 to 101) hold only under narrower conditions than written: the 8.9e-16 ceiling on the raise, the 7.8e-5 least fall, and that rounding raises the bound in one case only.

FAILURE SCENARIO: (a) "at most ... 8.9e-16 with [stiffness damping]": 20000 calls of step (frequency floor 0, nothing in contact, bounds 0.05 to 1 of the stable step, damping 30 stable steps, step_factor 0.9) give a largest raise of 1.110e-15, in both schemes. The test's own limit of 8e-15 still holds.
(b) "by 7.8e-5 of the bound at least": true only at the test's step_factor 0.9 (7.767e-5, "nodes"). At the solver's default bulk viscosity (b1 0.06, step_factor 0.9418) the least fall is 7.093e-5; without bulk viscosity 6.291e-5. The text does not name the condition.
(c) "It does not raise it, but for rounding in one case" and "at 1e-8 of that stable step ... the bound is left as it is": with the module's own floor and bounds 1e-9 to 1e-7 of the stable step, step raised the bound in 153 of 4000 calls with "nodes" (same in 1920, lowered in 1927) and in 86 of 4000 with "points"; largest raise 2.2e-16. A second case of raising by rounding exists. It is out of practical reach (far below any step a run would take), so the effect is on the text only.

EVIDENCE: Script <scratch>\recheck\contract_r7\rows.py, run as `rows.py bound`. Output lines:
"[nodes] floor 0, damping 30.0, step_factor 0.9: 20000 calls, largest raise 1.110e-15"
"[nodes] own floor, step_factor 0.9 (the test's): least fall of 4000 calls 7.767e-05"
"[nodes] own floor, step_factor 0.9418 (b1 0.06, the solver's default): least fall of 4000 calls 7.093e-05"
"[nodes] own floor, step_factor 1 (no bulk viscosity): least fall of 4000 calls 6.291e-05"
"[nodes] own floor, bounds 1e-9 to 1e-7 of the stable step: raised 153, same 1920, lowered 1927 of 4000; largest raise 2.220e-16"
"[points] own floor, bounds 1e-9 to 1e-7 of the stable step: raised 86, same 1497, lowered 2417 of 4000"
The same figures (8.9e-16, 7.8e-5) are repeated in the comments at tests\explicit\test_contact_contract.py lines 377 to 386.

SUGGESTED FIX: Give the figures with their conditions (number of calls, damping, step_factor 0.9) or as orders of magnitude ("about 1e-15", "some 1e-5 of the bound"). Say that at very short bounds the call can also come back one unit in the last place higher, in place of "left as it is" and "in one case".

## P4 (weak_test): <work>/fea-wt10\src\fea\explicit\contact_contract.py:68

SUMMARY: The contract's sentence that a repeat "halves the number of steps and takes the lower bound" is held by no test I ran: two changes to the solver's rollback pass all of them while changing a run.

FAILURE SCENARIO: Change 1: solver.py line 1329, `max(1, n // 2)` to `max(1, n - 1)`. Change 2: solver.py line 1327, `bound = min(bound, chunk_bound)` removed. Both pass test_contact_contract.py (62 CPU tests), test_impact_hook.py (7), test_explicit_options.py (21), and test_impact_study.py, test_impact_bodies.py, test_contact_engine.py and test_impact_friction.py together (52).
Both change a run of run_explicit (rocking box on a wall, "points", cpu float64). Unchanged: 871 steps, 7 rollbacks, largest dt 1.667e-07, balance error 1.73e-03. Change 1: 872 steps, 6 rollbacks. Change 2: 867 steps, 8 rollbacks, largest dt 1.818e-07 (steps above what the rule allows), balance error 2.39e-03.
The code keeps the sentence today (measured: a repeat starts at the same time with at most half the steps and the lower bound). The tests that repeat chunks assert only `rollbacks >= 1` (test_impact_hook.py line 93, test_explicit_options.py line 212) and that the state is copied back. The rollback code predates this branch; the branch added the sentence.

EVIDENCE: Scripts in <scratch>\recheck\contract_r7\: mut.py, mut_wide.py, mut_run.py. Outputs out\mut_all.txt, out\mut_wide_solver.txt, out\mut_wide_roll.txt:
"solver_repeat_with_one_step_less_not_half: contract test PASSES (not caught)", hook "PASSES", four files "PASS (not caught) | ....52", test_explicit_options "PASS (not caught) | ....21".
"solver_repeat_keeps_the_bound_it_had": the same four results.
mut_run.py output:
"== none ... steps 871, rollbacks 7, chunks 99 ... balance 1.73e-03; dt 1.333e-07..1.667e-07"
"== solver_repeat_with_one_step_less_not_half ... steps 872, rollbacks 6, chunks 76"
"== solver_repeat_keeps_the_bound_it_had ... steps 867, rollbacks 8, chunks 105 ... balance 2.39e-03; dt 1.333e-07..1.818e-07"

SUGGESTED FIX: In the run of test_impact_hook.py that repeats chunks (or in the contract test's noting contact object, which already sees every begin_chunk), assert that the begin_chunk after a repeat comes with at most half the steps of the chunk before it and a step no larger, and that no step of the run is above dt_safety times the bound it started from.

## P5 (weak_test): <work>/fea-wt10\tests\explicit\test_contact_contract.py:454

SUMMARY: The stand-ins of the contract test carry values that cannot tell the stated rule from a near one: four changes to the solver pass every file I ran, and a fifth passes the contract test.

FAILURE SCENARIO: (a) "A record with missed above zero stops the run": `Missing.missed = 2` (line 454) and `Unexplained.missed = 2` (line 467). Changing solver.py line 1169 to `if touching["missed"][-1] > 1:` passes the contract test (62), test_impact_hook.py (7) and four more files (52). A run with exactly one missed contact would go on unseen.
(b) "the largest released of a run is named in the notes": line 575 has the comment "the largest released is named", but Marked gives the same `released` in every record. Changing solver.py line 1168 to `passed_through = touching["released"][-1]` (the last, not the largest) passes the same 121 tests.
(c) "begin_chunk(u, v, dt, n)" for a chunk of n steps of size dt: line 543 asserts only `dt > 0.0 and n >= 1`. Giving `float(0.5 * dt)` at solver.py line 730 passes the contract test and test_impact_hook.py; only test_impact_study.py::test_a_contact_that_may_have_been_missed_stops_the_run_with_the_reason fails.
(d) held: the scene of lines 513 to 515 has only the bits 6 and 1. A solver that gives 0 for a node held in all three components (mask 7 to 0 in the call of _build_contact) passes the contract test and test_impact_hook.py, test_impact_study.py, test_impact_bodies.py and test_impact_wall.py (53). The sentence on sliding planes (0 and 7) is kept by the code (measured) and asserted nowhere in these files.

EVIDENCE: <scratch>\recheck\contract_r7\mut.py and mut_wide.py; outputs out\mut_all.txt, out\mut_wide_solver.txt, out\mut_wide_held.txt:
"solver_stops_only_above_one_missed: contract test PASSES (not caught)", hook "PASSES", wide "PASS (not caught) | ....52".
"solver_names_the_last_released_not_the_largest": the same three.
"solver_begin_chunk_gets_half_the_step: contract test PASSES (not caught)", hook "PASSES", wide "FAIL (caught) | test_a_contact_that_may_have_been_missed_stops_the_run_with_the_reason".
"solver_gives_held_before_sliding: contract test PASSES (not caught)", wide "PASS (not caught) | ....53".

SUGGESTED FIX: (a) missed = 1 in Missing and Unexplained. (b) Let Marked give a `released` that rises and falls from record to record, and assert the note names the largest. (c) Assert that the dt of each begin_chunk times n sums to the duration, or equals the step of result.energy["time"] between records. (d) Add a node fixed in x, y and z and a sliding plane to the scene of test_the_builder_is_called_with_the_keywords_of_the_contract.

## P6 (weak_test): <work>/fea-wt10\src\fea\explicit\contact_contract.py:234

SUMMARY: "counts 'since the last record' are set back by record()" (and the rows searches, missed, frequency_ratio that rest on it) is held by no test I ran: record() without the set-back passes all of them.

FAILURE SCENARIO: Removing `self.stat.assign(fresh)` at contact.py line 936 means overrun, dropped, too_fast, searches and the frequency peak are no longer set back: `searches` becomes a sum since the start and `frequency_ratio` a running maximum. It passes test_contact_contract.py (62 CPU tests); test_contact_walls.py, test_contact_pairs.py, test_contact_points.py and test_contact_search.py (65); and test_contact_limits.py, test_contact_figures.py, test_impact_study.py and test_contact_engine.py (58).
The code keeps the sentence today: frequency_ratio 0.157 ("nodes") and 0.183 ("points") after a chunk, then 0 in an immediate second record.

EVIDENCE: <scratch>\recheck\contract_r7\mut.py and mut_wide.py; outputs out\mut_all.txt ("code_record_keeps_its_counts: contract test PASSES (not caught)"), out\mut_wide_code.txt ("PASS (not caught) | ....65"), out\mut_wide_roll.txt ("PASS (not caught) | ....58"). The kept behaviour: rows.py in the same folder, run as `rows.py rows`.

SUGGESTED FIX: In the contract test, take two records in a row after a chunk with contact: every key whose meaning says "since the last record" (searches, frequency_ratio, and missed with its three reasons) is 0 in the second, and the sums "since the start" are unchanged.

## P7 (minor): <work>/fea-wt10\src\fea\explicit\contact_contract.py:13

SUMMARY: Lines 13 to 14 say a record key "whose unit ... is not what this text says" fails the contract test; the test holds the powers of metre, kilogram and second, not the scale, so a depth in millimetres passes it.

FAILURE SCENARIO: Changing contact.py line 945 to `"max_penetration": 1000.0 * deepest` (millimetres where the contract says m) passes all 62 CPU tests of test_contact_contract.py. The contact module's own tests catch it (test_contact_points.py, test_contact_pairs.py), so the suite as a whole is not blind to it. The paragraph "The record" describes the method correctly ("must change by the powers of the three that its unit has"); only the sentence at the top says more than the test does.
The same holds for the meaning of two rows: `pair_force` with the other sign and `missed` without too_fast both pass the contract test and fail test_contact_pairs.py.

EVIDENCE: <scratch>\recheck\contract_r7\out\mut_all.txt: "code_max_penetration_in_millimetres: contract test PASSES (not caught)", "code_pair_force_on_side_b: contract test PASSES (not caught)", "code_missed_without_too_fast: contract test PASSES (not caught)". out\mut_wide_code.txt: all three "FAIL (caught)" in test_contact_points.py / test_contact_pairs.py.

SUGGESTED FIX: Write "whose dimension is not what this text says" at line 13, or name the contact module's tests as the ones that hold the scale and the sign.

## What the fresh reviewer checked (for orientation)

Nothing was changed in any repository or worktree (worktree <work>/fea-wt10 is clean at 88cdc8a). All scripts and outputs are in <scratch>\recheck\contract_r7\ (mutations only in the scratch copy contract_r7\copy, restored and checksummed after each).

PART 1: w_stat in `state` (commit b2a190e). Found sound.

Method (runcase.py, cmp.py, pairrun.sh, basecmp.sh): run_explicit itself, a box rocking and sliding on a rigid wall with friction 0.3 (it bounces, slides, then sticks: friction takes 0.165 of 0.174 J). Each run with repeats is compared bit for bit with an "oracle" run that makes the same decisions but never executes the chunks that were taken back. 73 arrays per comparison: displacement, velocity, acceleration, stress, plastic strain and reaction force of 7 stored steps, 18 energy histories, 11 contact histories.

With repeats, run against oracle:
- Wall, scheme "points", cpu float64 (871 steps, 7 rollbacks): branch 0 arrays differ; base 37 differ (wall_force by 5.05e-5 N of 6284 N, contact_friction 6.3e-8 J of 0.135 J, displacement 6e-14 m of 7.7e-5 m).
- Same on the card, float64: branch 0; base 37.
- 12 records, cpu float64 (6 rollbacks, 123 steps taken back): branch 0; base 37.
- 12 records, card float32: branch 0; base 37 (wall_force 1.8e-3 N of 8109 N).
- cpu float32: branch 0; base 37 (3.4e-3 N of 14127 N).
- 8x8x4 box, card float32 (1925 steps, 14 rollbacks, 336 steps taken back): branch 0; base 41.
- Wall with "nodes", pair with either scheme, pair plus moving wall with either scheme (2 to 6 rollbacks each): 0 differ on branch and on base.
So the branch removes a difference the base has. It appears only with "points", a wall and repeats, and is small in this scene (about 1e-7 relative in float64).

Branch against base with repeats: the five scenes other than wall-at-points are the same bits. Wall-at-points differs as expected (37 of 73 arrays in cpu float64; 41 in the larger float32 run, wall_force by 0.085 N of 4872 N).

Without repeats, branch against base (rollbacks 0 confirmed in each): 14 runs, 0 arrays differ in all. They are wall, pair, and pair plus moving wall, each with "nodes" and "points", plus one run without contact; once on cpu float64 and once on the card in float32 with chunks up to about 56 steps. Contact was active in every contact run. Not run: float64 on the card without repeats.

Time of the extra copy (timing.sh, 16x16x8 box on a wall, "points", card float32, loop seconds, base and branch alternating):
- 60 chunks, 3060 steps: base 0.944, 1.563, 1.639; branch 1.526, 1.499, 1.504 (an earlier single round: base 1.496, branch 1.511).
- 1500 chunks of 3 steps, 4500 steps: base 6.295, 5.177, 5.191; branch 5.203, 5.275, 5.175.
Not measurable within the scatter of the shared machine.

The figures in the comment above test_a_chunk_that_is_taken_back_with_the_state_leaves_no_trace were measured again (wstat_fig.py) and hold: with w_stat left out, penalty energy 3.39e-3 and wall work 8.38e-3 too high at the end of the repeated chunk with the motion still the same bits; 5.41 N of 2140 N and 8.5e-9 m ten steps on; 8.45 N of 2216 N and 1.35e-7 m forty steps on. Only the case falling/points/10 misses w_stat (25 traces); falling/nodes/10 and falling/points/4 have 0, as the comment says. Not checked: "40 of those points closed again".

PART 2: the contract as fact. Sentences checked by reading solver.py, contact.py and the kernels, and by small runs (claims.py, rows.py). All of these hold:
1. Importing the contract loads neither numpy, warp nor the solver.
2. What step leaves in scal[2] at t = 0 is ExplicitResult.stable_dt_estimate (step_factor 0.9418 at b1 0.06).
3. step sees u(n+1) and the half-step velocity (u equals u_before + dt v exactly); scal[0] is t(n+1), scal[1] the step.
4. scal[3] on entry is the smallest bound a step of the chunk started from; step writes no other slot.
5. held bits with sliding planes: 0 for a node sliding in one plane, 7 for a node with three.
6. mass is given with the mass that mass scaling added (19.72 kg added in the run).
7. A chunk is repeated exactly when n > 1 and dt > (s + 0.5(1 - s)) scal[3]; the repeat starts at the same time with at most half the steps and the lower bound; none with dt_fixed or max_chunk_steps 1.
8. On the card the body of step ran 2 times and its kernel 15 times for 14 steps.
9. max_penetration includes the depth carried without force (3.0e-5 m with wall force 0 at t = 0).
10. pair_force is on side a, wall_force on the model; wall_work and friction positive.
11. energy_error equals its formula to all printed digits.
12. missed = overrun + dropped + too_fast.
13. frequency_ratio is since the last record (0.157 / 0.183, then 0 in an immediate second record).
14. The impulses equal the trapezoid sum of the per-step forces.
15. By reading: limit_dt is called nowhere in src; nodal_work is taken off the total and the held-dof work is not in the balance; the order of calls 1 to 7 and the order inside a step; the report handling; the stored-step meta; the impulse rule; s_pen, w_pen and s_hit need not be in state.
Three figures of the time-step paragraph do not hold as written (finding 1).

Mutations (mut.py, mut_wide.py, mut_run.py; results in out\mut_all.txt, out\mut_wide_solver.txt, out\mut_wide_code.txt, out\mut_wide_roll.txt, out\mut_wide_held.txt). Baseline on the copy: 62 CPU tests pass. 19 changes of my own:
- The contract test fails on 6: u and v swapped in the call of step; begin_chunk at the start with n = 1; sign of wall_force; mass doubled; an attribute added to REPORT_ATTRIBUTES; the unit "count" given a dimension.
- It passes on 6 that another single file catches: half the step given to begin_chunk (test_impact_study.py); contact step before the element kernel and contact work added instead of taken off (test_impact_hook.py); max_penetration times 1000, sign of pair_force, missed without too_fast (test_contact_pairs.py, test_contact_points.py).
- 6 pass every file I ran (findings 2 to 4).
- 1 changes nothing observable (saving before one-step chunks too).
Mutations were run on CPU only (-m "not gpu").

In the worktree, test_contact_contract.py plus test_impact_hook.py: 70 passed.

test_contact_figures.py: run three times in the worktree, 9 passed each time. Every figure measured (figs.py three times, figs2.py once), identical to all printed digits in the three runs:
- Taylor foot 35.1833 / 74.1747 um, recorded 61.5797 / 105.2350 um (limits 35.2 / 74.2 and 61.6 / 105.2, 5 %).
- Let go: 1.45845 / 1.86820 and 1.52664 / 1.66858 (limits 5 %).
- Start speed +0.20600 % / -0.07664 % (limits 25 %); distance 3.3e-5 / 2.0e-5 (limit 3e-4).
- First touch: face 1.450 to 2.033, edge 0.489 to 0.994, corner 0.721 to 0.998.
- Node on node 2.0000000041; like meshes 1.8945 to 2.0000 and 1.9324 to 2.3173; flat wide elements 3.8517 with device bound 9.4186; wall step 1.45e-6 below the closed form.
No limit depends on time or load, the reasons for 5 % and 25 % are written in the file, and I saw no flake. Not measured: another card or Warp version.

Limits of test_contact_contract.py beside what I measured (limits.py): step against the rule -5.1e-6 ("nodes") and -2.7e-7 ("points") under the 2e-5 limit; active at the cut 90 / 396 / 186 (limit 80; "nodes" is close to it); tilting least offset 2.10e-5 / 2.16e-5 m (limit 2e-5, close, but the runs are deterministic on CPU); shrunk offsets 21 of 49 (limit above 19.6).

Not checked: the whole suite; the sweep figures in the comments of contact.py (3000 and 5300 random scenes); rollback scenes with a pair had only 2 rollbacks each. The builder's "not done" items are not reported again; the run_explicit-level repeat comparison the builder left out is the one in Part 1, and it supports the change.
