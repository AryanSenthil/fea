# First review of `stream-2/event-general-contact-pairs`: what the builder reported and what the reviewers found

The corrections for these findings were cut off mid-work. The last commit of the branch ("UNFINISHED, NOT VERIFIED") and the commits just before it hold whatever was corrected; which findings that covers was not checked. Treat every finding below as open until shown otherwise.

## The builder's report

### summary

Both halves are built and committed on branch stream-2/event-general-contact-pairs in <work>/fea-wt8 (4 commits on a549eff, nothing pushed, tree clean, machine.toml left alone).

HALF 1 - general contact together with named sliding pairs now runs, in both schemes ("nodes" and "points").
- The old refusal ("pushed apart twice") is gone. The general surface is every outer face of the chosen bodies minus the CAD faces of the named sliding pairs (general_faces in <work>/fea-wt8\src\fea\explicit\study_contact.py), so no face is in two contacts. Each named pair stays its own SurfacePair with its own friction; general contact is one more SurfacePair (one surface against itself) over the rest.
- It is set up on the host only: no existing kernel was changed, so a run without the combination takes the code path it took.
- Scheme "nodes" needs one rule more, new field SurfacePair.left_out (only for one surface against itself, otherwise InputError by name): the nodes on the border of a face that was taken out are tested in their own pair alone. Reason, measured: where a face is taken out the general surface is open, and a rim node is found behind the side faces of the part it rests on (steel block on a soft block of the same outline: 24 rim nodes, 27.8 N of the 624 N weight went through the side faces and the named pair read 4.4 % too much; with left_out the pair reads the weight and general contact nothing). "points" does not read left_out: its points lie inside the triangles.
- What cannot be combined is still refused by name with a hint: when every outer face is in a pair, general contact has no face left: code general_contact_no_faces, hint "leave general contact out, or take out of study.contacts the pairs that general contact is to cover". It is raised when the run is planned on the mesh (like the other mesh refusals of contact), since the study alone cannot show it.
- The result says what holds: the faces of the pairs are not part of general contact, and a part outside the pair that meets such a face passes through it. The separate_parts check no longer counts a part whose every face is in a pair as held by general contact. The flush-edge check passes when the flush faces are named ("held by their pairs") and its advice now says general contact can stay on beside the pairs.

HALF 2 - general contact reports the force between parts instead of a blank.
- A part is a group of elements that shares no node with the rest (one body, or bodies joined by shared nodes), named by its body ids.
- New kernels in a module of their own, fea_contact_parts_<precision> (<work>/fea-wt8\src\fea\explicit\contact_part_kernels.py), launched only when a surface against itself lies on 2 to 50 parts. part_forces adds every active contact to the row of its two parts in whole numbers (int64 fixed point like the nodal forces: order of the adds does not matter, reruns give the same bits), signed so that a row holds the force on its lower-numbered part from the higher. part_impulses adds the step to the impulse by the trapezoid rule the named pairs use. The rows are in the state that a repeated stretch of steps takes back.
- Why in every step and not at record time: the impulse needs the force of each pair of parts at every step, and the part a node is held against can change during a run, so impulses kept per node cannot be sorted afterwards.
- A contact with both sides in one part (a body touching itself) belongs to no pair of parts: the size of its force goes to a row of that part, the result names the body ("Body 1 touched itself in general contact ... that is in no force between two parts") and the rest is given.
- Engine record: ExplicitResult.contact["parts"] (rows with pair, bodies_a, bodies_b; force, impulse, active; within, within_force, within_impulse, within_active). The old single row of pair_force/pair_impulse is unchanged.
- Study summary: summary["contact"]["pairs"] has the named pairs, then one row per pair of parts that touched ("general contact: body 1 and body 2", the same fields as a named pair plus bodies_a, bodies_b). contact_history pair_force/pair_impulse and the stored steps' meta are in line with those rows. summary["contact"]["general"] says how it was summed (how_summed), which faces the pairs hold, the parts, and what touched itself.
- Where no split can be made (the surface lies on one part, or on more than MAX_SPLIT_PARTS = 50, which would be 1225 rows) the row is "general contact" with why_no_force naming the reason.

WHY FLUSH STACKED PARTS NEED A NAMED PAIR (read and tried, held by a test): in general contact with scheme "nodes" a node on the rim of a touching face is compared with every face of the other part, and it lies in one of that part's side faces. That facet is the nearest, at no distance (measured at most 6.5e-19 m), and a node at no distance has no direction to be pushed in, so it gets no force. A named pair compares it with the opposite face alone. Two boxes of the same outline 2e-5 m into each other: named pair 74 active nodes (25 + 49, the 40 rim nodes included), general contact alone 34 (inner nodes only) and 65.5 % of the force. Through the engine the stack still carries the full weight under general contact alone, but on fewer nodes: deepest penetration 8.37e-8 m against 4.34e-8 m (1.93 times). With "points" all 312 points carry in both.

OTHER STREAMS: preflight and the dispatcher needed no change (they ask the explicit engine; tried: Stream 3's check_study refused the combination on the base through the engine's answer and passes it on the branch). Two lines of contract text were changed in a commit of their own for Stream 3 to review.

Scratch scripts and raw numbers are outside the repository in <scratch>\gcp (eq.py, eqcmp.py, cost.py, cost_ab.py, costsum.py, cost.jsonl, x1.py to x15.py).

### commits

- 8f0f8ec Event contact: general contact beside named pairs, and its force between parts -- Stream 2 (ours) -- src/fea/explicit/contact.py, contact_gaps.py, contact_part_kernels.py (new), contact_surface.py, extras.py, options.py, solver.py, study.py, study_contact.py, study_plan.py; tests/explicit/test_contact_parts.py (new), tests/explicit/test_impact_study.py
- a8f7678 Study contract: say what general contact leaves to named contacts (for Stream 3 to review) -- files of Stream 3, text only -- src/fea/core/study.py, src/fea/commands/study.py
- 92b2f68 Event contact: a part with every face in a pair is not counted as held by general contact -- Stream 2 (ours) -- src/fea/explicit/study_contact.py, tests/explicit/test_contact_parts.py
- 79abc0b Event contact: two test limits at ten times what was measured, and the record names its new keys -- Stream 2 (ours) -- src/fea/explicit/contact.py (docstring), tests/explicit/test_contact_parts.py, tests/explicit/test_impact_study.py

### tests

COMMANDS (from <work>/fea-wt8, PYTHONPATH = its src, never more than -n 2):
- python -m ruff check src/fea tests -> "All checks passed!" (on the final commit 79abc0b)
- python -m pytest tests/explicit -p no:cacheprovider -n 2 --dist loadfile -> "460 passed in 296.24s (0:04:56)" on the final commit 79abc0b (the same folder on 92b2f68: "460 passed in 477.33s")
- python -m pytest tests/core tests/commands -p no:cacheprovider -n 2 --dist loadfile -> "1753 passed in 415.86s (0:06:55)" (run with the contract text change of a8f7678 in place; the two later commits touch only src/fea/explicit and tests/explicit)
- python -m pytest tests/verify/test_history_readings.py tests/studies/test_preflight_last_round.py -n 2 --dist loadfile -> "97 passed in 33.60s" (the two files of Stream 3 that read contact rows or general contact; the rest of tests/studies, tests/verify, tests/results was not run: no file there was changed)
- The whole suite was not run, as told.

NEW TESTS, <work>/fea-wt8\tests\explicit\test_contact_parts.py (15 tests, GPU):
1. test_one_surface_gives_the_force_between_each_two_parts_as_the_pair_of_their_faces_does: three boxes, one general surface; the rows (1,2), (1,3), (2,3) equal the forces of the named pairs of the same faces. Measured 3.8e-14 apart, limit 4e-13. Active counts 41, 29, 0.
2. test_numbered_the_other_way_round_the_force_between_two_parts_turns_round [nodes, points]: what A feels from B is minus what B feels from A. Measured equal to the last bit; limit rtol 1e-13 (rounding).
3. test_the_impulse_between_two_parts_is_the_momentum_one_gains_and_the_other_loses [nodes, points]: slanted blow with friction 0.3; impulse row = momentum gained by one body = minus that of the other. Measured 2.4e-16 of the impulse at most, limit 5e-15 (rounding differs by device, written in the test).
4. test_why_stacked_parts_of_the_same_outline_need_a_named_pair: the real reason (see summary): 74 against 34 active nodes, rim nodes at no distance from a side facet (measured 6.5e-19 m, kernel threshold 1e-17 m), force = that of the inner nodes of the named pair (measured 4.5e-13 apart, limit 5e-12), 65.5 % of the pair's (window 0.6 to 0.7); the pair beside general contact carries exactly what it carries alone; left_out on a two-sided pair is refused; "points": 312 points in both.
5. test_a_surface_that_has_no_two_parts_or_too_many_says_why_it_gives_no_force_between_parts: one part, and more parts than the cap, give the reason by name; named pairs alone set up and launch nothing of this.
6. test_the_sums_between_parts_are_taken_back_with_a_repeated_stretch_and_change_nothing_in_the_run: rubber blow with at least one repeated stretch; impulse = momentum change (measured 9.6e-16 and 1.4e-15, limit 1.5e-14); the same run without the sums is equal bit for bit in displacement, velocity, stress, pair_force, pair_impulse, active, max_penetration and every energy.
7. test_general_contact_beside_a_named_pair_of_flush_faces_carries_the_weight_above [nodes, points]: the asked case: two flush blocks with their faces named, a third small block that general contact catches, under gravity until at rest. Named pair = weight above, 702 N: measured 5.3e-8 off (nodes), 5.2e-11 (points), limit 5e-7; sideways 5.9e-6 and 5.7e-7 of it, limit 6e-5. General contact row "body 2 and body 3" = 78 N: measured 4.3e-7 and 1.4e-10 off, limit 5e-6; sideways 7.6e-7 and 9.3e-7, limit 1e-5. All checks pass, statements and summary as designed, summary is plain JSON.
8. test_general_contact_alone_carries_the_stack_on_fewer_nodes_and_warns_of_the_flush_edges: weights measured 1.3e-7 and 9.7e-7 off (limits 1.3e-6, 1e-5); flush-edge warning with the new advice; penetration 1.93 times deeper (window 1.5 to 2.5).
9. test_a_node_on_the_border_of_a_named_face_must_be_left_to_its_pair: soft base; with left_out the pair reads the weight (measured 2.6e-4 off after 5e-4 s, limit 2.6e-3) and general contact nothing; without it 24 rim nodes, 27.8 N of 624 N, pair 4.4 % too much.
10. test_a_part_that_touches_itself_is_named_and_the_force_from_the_other_part_is_still_given [nodes, points]: a clamp knocked shut by a block; the clamp touching itself is listed apart (measured 17 nodes / 78 points; summed sizes 6570 N against a blow of 8019 N with nodes) and the impulse from the block is still the clamp's change of momentum (measured 4.5e-16, limit 4.5e-15).
11. test_general_contact_with_every_face_in_a_pair_and_a_surface_on_one_part_say_so: refusal general_contact_no_faces with its hint; a part with every face in a pair is named by separate_parts; above the cap the row has no numbers and says why.

CHANGED TESTS, <work>/fea-wt8\tests\explicit\test_impact_study.py: test_contacts_the_mesh_or_the_study_rule_out now holds that the combination is supported, the exact pairs set up (general surface on faces 1,2,3,4,5,7,8,9,10,12 with friction 0.1 and left_out (6, 11)) and the new refusal. The old "general contact says why it has none" test became test_the_force_between_two_parts_comes_from_a_named_pair_or_from_general_contact: general impulse = minus the momentum gained, single precision, measured 1.2e-8 off, limit 1.2e-7; within 5 % of the named pair's blow (measured 2.5 %: on flush cubes general contact does not carry on rim nodes). No limit was loosened; two were tightened.

### measured

MACHINE: one RTX A6000 shared with other agents; its load swung between 0 and 100 % during every measurement, so timings are best-of with the spread given.

ANSWER AGAINST THE BASE (a549eff exported to scratch, same script on both trees, numpy array_equal): 20 runs (engine: float32/float64 x nodes/points x named-only/general-only; study route: single/double x nodes/points x named / general / named with a wall), 1168 arrays (fields of the stored steps, energies, contact histories, check values): 1168 of 1168 equal number for number. Texts and rows: 260 of 268 equal. The 8 that differ are in the 4 general-contact studies, where the path is new: the row of summary pairs (was name "general contact" with null force and why_no_force, now "general contact: body 1 and body 2" with numbers), and the statements (one added on how the force is summed; with nodes the flush-edge sentence reworded). Also new there and not in the comparison because the base had None: contact_history pair_force/pair_impulse and the stored steps' meta pair_force. Named-only: everything equal, texts included.

COST, 58,956 elements, 85,750 nodes, float32, two stacked blocks pressed together (2,217 active nodes / 12,984 active points):
(a) Base against branch, separate processes alternating, best of three, 7,080 to 7,140 steps each, microseconds per step [all three]:
- nodes, named only: base 328.2 [328.2, 333.5, 1448.5], branch 330.1 [403.0, 817.4, 330.1]: +0.6 %
- points, named only: base 361.2 [361.2, 364.7, 1430.2], branch 361.0 [361.0, 926.8, 456.0]: -0.1 %
- nodes, general only: base 337.6 [337.6, 339.9, 1424.7], branch 345.2 [383.5, 907.1, 345.2]: +2.3 %
- points, general only: base 405.4 [405.4, 655.4, 1308.3], branch 431.7 [431.7, 1469.5, 602.1]: +6.5 %
- nodes, named + general (engine level): base 336.1 [336.1, 339.8, 1503.5], branch 345.4 [345.4, 872.7, 373.2]: +2.8 %
- points, named + general: base 363.1 [363.1, 887.9, 1279.7], branch 373.6 [373.6, 934.4, 680.6]: +2.9 %
- no contact at all (no changed code runs in a step): base 257.8, branch 279.5: +8.4 %, which is the noise of this comparison.
Spread within three: up to 3.5 times, from other jobs. Same number of steps and the same displacement checksum on both trees in every case. A first set of three rounds ran under full load and is not used (differences from -45 % to +149 %).
(b) The sums between parts switched on and off in one process on the branch, alternating, 8 repeats of about 1,780 steps, card mostly quiet, best against best (range of the 8):
- nodes, general only: 365.7 (to 380.6) against 355.7 (to 368.2): +10.0 us/step, +2.8 %; median of pairs +10.2. An earlier quiet run gave +11.6, +11.2, +11.7.
- points, general only: 450.0 (to 461.3) against 418.4 (to 429.5): +31.5 us/step, +7.5 %; median of pairs +33.1.
- nodes, named + general: 361.7 against 354.7: +7.0 us/step, +2.0 %.
- points, named + general: 388.3 against 382.2: +6.2 us/step, +1.6 %.
Same answer with and without the sums in every case.
READING: a run with named pairs only launches nothing new (held by a test) and its measured difference is inside the noise. A run with general contact pays for the force between parts: about 10 us/step with nodes and up to 31.5 us/step with points when 12,984 points are active. That is the price of half 2, not of the combination, and there is no switch for it.
TRIED AND TAKEN OUT (not committed): summing each row in 32 or 4 shares to cut the waiting of the adds. 32 shares: nodes +21.1, points +14.6 us/step (few quiet samples); 4 shares (card partly loaded): nodes +19.3, points +27.3. Worse for the default scheme, so the committed kernel is the plain one.

OTHER NUMBERS (scratch runs in this session): contact law, two flush boxes 2e-5 m deep: named pair -321,982.739 N, general alone -210,906.112 N (65.5 %). Reader of Stream 3 (verify harness, pair_force by index or by row name) on the new rows: -701.99996 N and -77.99997 N for a 702 N / 78 N stack; a bare "general contact" gives an error listing the names. At a fixed overlap general contact at points gives 0.538 to 0.63 of the named pair's force (stiffness scale of the pair, there before this work); at rest both give the weight.

### other_streams_files

Commit a8f7678, files of Stream 3, text only, no behaviour:

1. <work>/fea-wt8\src\fea\core\study.py, docstring of class GeneralContact (line 389):
- old: """Every outside surface of the selected bodies can touch every other one, with one friction coefficient."""
- new: """Every outside surface of the selected bodies can touch every other one, with one friction coefficient. A face that a
    contact of the study names is left to that contact: it keeps the contact's friction and touches nothing else."""

2. <work>/fea-wt8\src\fea\commands\study.py, description of Pieces.general_contact (line 544):
- old: "Explicit events: every outer face can touch every other one: {'friction': 0.2}, with 'bodies': rule for some bodies. A study has one; given again it takes the place of the first."
- new: "Explicit events: every outer face can touch every other one: {'friction': 0.2}, with 'bodies': rule for some bodies. A face named in 'contacts' is left to its contact. A study has one; given again it takes the place of the first."

Nothing else outside src/fea/explicit and tests/explicit was changed. Preflight (src/fea/studies/preflight.py) and the dispatcher (src/fea/studies/run.py) were read and tried and needed no change.

### not_done

NOT BUILT
- A third part that meets a face of a named pair from outside that pair passes through it: the face is in its pair only. The result says so and says to put that part's face in a pair as well. Letting general contact cover such a face against everything but its partner was not built.
- With "nodes", the border nodes of a named face are not tested in general contact at all, so they also do not feel side faces of other parts.
- Above 50 parts on one general surface no force between parts is recorded (said by name in the row); the cost with many rows was not measured.
- Forces are per part, not per body: bodies joined by shared nodes are one part and their inner share is not split.
- No switch to turn the sums between parts off. Question for the owner: is 2.8 % (nodes) to 7.5 % (points, 12,984 active points) per step on a general-contact run acceptable, or is a switch or a cheaper scheme wanted? A cheaper scheme (impulse kept per node, sorted only when its partner part changes) was thought through but not built.
- At engine level (run_explicit without a study) the stored steps' meta pair_force keeps the old cancelling row; only the study puts the rows of the parts there.

NOT VERIFIED / NOT MEASURED
- Cost: every timing was taken on a shared card; the base-against-branch differences of a few percent are at the level of the noise (+8.4 % on a run where no changed code runs). The on/off numbers are the more trustworthy ones.
- The stack tests run in double precision only; single precision was measured only for the drop test. A quasi-static study with the combination was not tried (dynamic only). More than one general surface in one engine setup is coded but not tested. The CPU device was tried for the contact law only (scratch), not for the study route.
- tests/studies, tests/verify, tests/results beyond the two files named were not run (no file there changed); the whole suite was not run, as told.
- No HawkScan run: a session hook asks for a web security scan after code changes, but this step has no web surface, the scanner is not set up, and the step forbids installing anything.

QUESTIONS FOR STREAM 3
- Review commit a8f7678 (two lines of contract text).
- src/fea/studies/describe.py line 824 still says "General contact: every outside surface of ... can touch every other"; left alone because the sentence would need to know study.contacts.
- The HistoryValue "of" text in src/fea/core/results.py does not mention the rows of general contact. They are now named "general contact: body 1 and body 2"; a reading that named the row "general contact" now gets an error listing the names instead of a blank, and of=None now sums named and general rows. No stored case that does this was found by grep.
- The refusal general_contact_no_faces appears when the run is planned on the mesh, not in preflight (check_study showed no finding for it), like the other mesh refusals of contact. Should preflight show the explicit engine's mesh refusals?

LEFT AS FOUND (there before this work, seen on the way): at a fixed overlap general contact at points is softer than a named pair (0.538 to 0.63 of its force); a block resting on a soft bulged block creeps sideways slowly under mass damping alone; the contact docstrings point to scratch/explicit_contact/INTERFACE.md, which is not in the repository. No contact default was changed.

## What the reviewers checked

- mechanics: All scripts and outputs are in <scratch>/review_ev/general-contact-pairs_mechanics/ (base tree extracted there with `git archive a549eff`; nothing in any repository or worktree was changed, `git status` clean at the end).  FOUND SOUND - Sums per pair of parts, sign, both directions, friction part, impulse (e1_law.py, by the contact law alone): three bodies, each two touching, friction 0.3, slanted blows. Per body, momentum gained minus the sum of its rows, over the largest impulse: 3.3e-16 (nodes, float64), 1.9e-16 (points, float64), 5.0e-8 (nodes, float32), 1.4e-7 (points, float32). - Through the engine (e2_engine.py): three rubber blocks, 9 output steps: 9.7e-16 / 8.2e-16 (float64 nodes / points), 2.1e-8 / 2.6e-8 (float32). - Parts that separate and meet again, and rollback (e3_bounce.py): a block bouncing between a held base and lid, 10 and 9 episodes of contact (nodes), 7 and 8 (points); with 10 rollbacks (nodes) and 6 (points) the error stays at most 2.0e-15. - Many parts, two surfaces against themselves, CPU device (e11_many.py): 10 parts / 45 rows 9.8e-16 (nodes), 1.2e-15 (points), 3.2e-7 (float32); two self surfaces 1.9e-16; CPU 4.5e-16. - A body touching itself (e13_self.py): within_force equals the sum of |force| read back from the device (691802.99641 against 691802.99641 N, 4e-13 apart), part_force 3e-12 apart, counts equal (21/26 nodes, 78/108 points), both schemes and precisions. - General contact beside a named pair in a blow (e7_mixed_dynamic.py): momentum of each body against the summary rows 6.0e-12 (the named pair's own impulse sum) and 6.7e-17 (general row) in double, at most 2.4e-8 in mixed; energy_balance and contact_energy pass. - A block held by a pair and by general contact at once (e14_two_at_once.py): pair -624.0004 N (closed form 624), general -187.2004 N (closed form 187.2), both schemes. - Each contact keeps its friction (e8_friction_kept.py): general row tangential/normal 0.09996 (mu 0.1) and 0.04996 (mu 0.05); named pair sliding 0.10005 (mu 0.1), sticking 0.27777 (statics 0.27778). - A face is in one contact only (e10_one_contact.py): facets of every pair on disjoint CAD faces, 0 entries of general contact on named faces, three layouts, both schemes. - General contact carries nothing between the two bodies of a named pair (e9_bulge.py): 0 N at every record in both schemes, soft base or soft block. The builder's rim-node numbers re-measured (e15_claims.py): 27.75 N, +4.45 %, 24 nodes without left_out; 2.64e-4 off with it. - The result's advice works (e12_advice.py): the plate's face in a pair with each block gives -624.0, -702.0 and general -78.0 N. - Used alone, both are what the base gave: 24 engine runs (named two-pass, named one-pass, general; nodes/points; float64/float32; with and without rollbacks) are bit-identical to the base in displacement, velocity, stress, every energy and every contact history (e4_dump.py, 33 arrays each). Study level (e5_study_dump.py, e5_cmp.py): named-only differs only by a new empty summary.contact.setup.self_surfaces and the speed figure. General-only: fields equal; changed as designed are the pair rows, contact.general, pair_force/pair_impulse history and step meta (numbers instead of None), two assumption sentences, and a new check contact_force_steady that general-only studies did not have (pass here; it can now warn). - Tests: tests/explicit/test_contact_parts.py 15 passed; test_impact_study.py and test_contact_points.py 57 passed. Commits keep file ownership (only a8f7678 touches files outside src/fea/explicit and tests/explicit). - Cost on 58,956 elements, shared machine: no contact 258.4 -> 258.1 us/step, named only 327.3 -> 324.4 (nodes) and 359.5 -> 358.2 (points), best of 6 rounds in separate processes; spread 0.5 to 2.5 % in quiet rounds, up to 450 % when another job held the card.  SEEN BUT NOT FROM THIS CHANGE - A named pair of same-outline flush blocks with mu 0.2 holds tangential/normal 0.27221 without sliding (e8_friction_kept.py); the named-only path, which is bit-identical to the base, gives the same number (e8b_friction_named_only.py).  NOT CHECKED - The whole suite, CalculiX, real CAD meshes, curved named faces, more than 50 parts beyond the builder's own test. - The builder's statement that Stream 3's check_study refused the combination on the base: with general contact given through solver.extra, check_study gave no fail on the base or the branch (e16_preflight.py); not looked into further. - Timing on a quiet machine.
- study: Read all four commits (git diff a549eff..HEAD) and ran scripts against the worktree source; nothing in any repository or worktree was changed (git status clean afterwards, bytecode writing off, ruff with --no-cache). Scripts and a copy of the base source are in <scratch>/review_ev/general-contact-pairs_study/.  FOUND SOUND - Ownership and defaults: 8f0f8ec, 92b2f68 and 79abc0b touch only src/fea/explicit and tests/explicit; a8f7678 touches only src/fea/core/study.py and src/fea/commands/study.py (text). No owner default changed (extras.py: description text only; new SurfacePair.left_out defaults to empty; MAX_SPLIT_PARTS is new). - Tests: tests/explicit/test_contact_parts.py 15 passed; tests/explicit/test_impact_study.py with tests/verify/test_history_readings.py 77 passed (-n 2); ruff clean on the changed files. - Before against after (eq.py, eqcmp.py; base = git archive of a549eff): a model with named pairs only and one with general contact only, schemes nodes and points, precision double and mixed (8 runs). Every node field of the last step, the energy history, every check and the time-step counts are equal bit for bit. Named pairs only: the single difference is the new empty key summary.contact.setup.self_surfaces. General contact only: the differences are the intended ones (pairs rows, contact.general, pair_force/pair_impulse history, step meta, one more assumption). - Stopped runs (s2.py: cancelled after 1, 2, 4 and 12 polls, both schemes): the partial result builds, its summary is plain JSON, rows and step meta agree. - Every stored step has a contact record at its time (s7.py: default, 7 and 13 record intervals), so no stored step gets pair_force None. - One body alone in general contact (s3.py): one row without numbers and the reason by name. - Bodies numbered against mesh order (s10.py): row "general contact: body 2 and body 1", +78.0 N on body 2 from body 1, as the result's sentence says. - Three flush blocks with only the lower joint named (s10.py): the upper joint is still warned of (bodies 2 and 3, 40 nodes). - Dispatcher with the mesh gives the engine's refusal and hint; CalculiX refuses general contact by name (s11.py). - Builder's numbers reproduced: stack test 5.3e-8 / 5.2e-11 (named pair) and 4.3e-7 / 1.4e-10 (general row) (t7.py); soft block 2.6e-4 off with left_out, 27.75 N on 24 nodes and 4.4 % too much without (t9.py). - Read the part kernels and the row table (sign, self-contact row, state taken back): no fault found by reading. - No documentation outside the code still states the old refusal (docs/ has no text on contact).  NOT CHECKED - Cost per step on 50,000 elements before and after: not measured by me; the builder's figures are unverified here. By reading, a run with named pairs only launches nothing new; a run with general contact only launches two more kernels per step. - The whole suite, tests/core and tests/commands were not rerun. - More than 50 parts on a real mesh (the builder's test uses a monkeypatched cap), quasi-static studies, the CPU device, and single precision on the stack tests. - No mutation runs were made. No test in the repository pins numbers taken from the base; the equality with the base rests on the builder's scratch scripts and on my run above.

## Findings (12)

### F0 (wrong_result, lens mechanics): `src/fea/explicit/study_contact.py`:194

**Summary:** With general contact beside a named pair, a third part that stands on a face of the pair sinks through it and every check passes. The base refused this study; the pair alone warns of it.

**Failure scenario:** Fixed plate (body 1), a 20 mm steel block on it with their faces named as a frictionless pair (faces 6 and 11), a second 20 mm block (body 3, weight 624 N) standing 1e-7 m above the same top face, general contact on, gravity 1e4 m/s^2, mass damping 3e5. Body 3 sinks 3.99e-5 m in 1.2e-3 s and 2.0e-4 m in 6e-3 s (free fall at g/alpha), in both schemes. All 11 checks (nodes) and 10 (points) pass; the general row is zeros. contact_made passes and says 'Never touched: General contact: the nearest nodes are still 0.00192 m apart' while the block is inside the plate. The same study without general contact gets separate_parts: warn (body 1 and body 3; body 2 and body 3); adding general contact removes that warning. The base refused the study (bad_option, 'name contact pairs or general contact, not both'). The only trace is the generic assumption sentence that every general-plus-pairs run carries.

**Evidence:** general_faces (line 194-204) takes every named face out of the general surface for all parts; parts_in_contact (line 278-296) still counts bodies 1 and 3 as held by general contact because each has some face in it; _distance (line 417-422) measures over the whole skin, pair faces included. Runs: e6b_through_named_face.py (wide=True, nodes and points: 'body 3: mean sink -3.9889e-05 m', all statuses pass), e6d_made.py (T=6e-3: sank 1.999e-04 m, statuses ['pass'], the contact_made text), e6e_separate.py (warn without general contact, no separate_parts check with it), e6c_base.py (base: supported False, bad_option).

**Suggested fix:** On the mesh at plan time, find parts outside a pair whose surface nodes lie within reach of a face of that pair, and refuse or warn by name with the bodies and faces. Make separate_parts and _distance count only the faces general contact holds. Or keep a pair's face as a target in general contact for parts outside its pair. Add a test with a body on a pair's face.

### F1 (wrong_claim, lens mechanics): `src/fea/explicit/study_contact.py`:318

**Summary:** Scheme "nodes": the same case near an edge of the plate is refused as an overlap at the start that does not exist, and the hint leads to a run in which the part sinks.

**Failure scenario:** Plate 60 x 30 x 20 mm (10 mm elements), named pair between its top face and a block, a second block 1e-7 m above the top face with its side 4.7 mm and 2.8 mm from the plate's side faces. run_explicit_study raises initial_penetration: 'the parts overlap at the start: 6 node(s) lie inside another surface or behind a wall, the deepest by 0.0047 m (42 % of the smallest element) at (0.0372, 0.0047, 0.02) m, into CAD face 3 in general contact', hint 'move the parts apart by 0.0047 m or more; or set ... initial_penetration to offset'. Nothing overlaps: with the top face taken out the surface is open, and the block's bottom nodes are found behind the plate's side faces (cut-off depth 5 mm). With the hint's 'offset' the run goes: the block sinks 2.0e-4 m in 6e-3 s, a row 'general contact: body 1 and body 3' appears with first_contact 0.0 and a peak of 0.088 N against a weight of 624 N, and contact_penetration warns of 0.0047 m. Scheme "points" does not refuse; it runs as in the first finding.

**Evidence:** contact_setup line 317-318 builds the general SurfacePair without the named faces; left_out (contact.py line 371 and 402) only removes the pair's own rim nodes, not other parts' nodes in the plane of the face. Runs: e6b_through_named_face.py (wide=False nodes: code, message, hint and the six nodes listed, depths 0.0047 and 0.0028 m against CAD faces 3 and 2), e6f_offset.py (sank 0.000199889 m, ghost row, notes).

**Suggested fix:** Do not test nodes of other parts against the facets beside a face that was taken out as if that face were not there: keep the removed faces as facets that block but never carry, or catch this start by name ('body 3 rests on face 6, which contacts[0] holds') before the overlap test.

### F2 (minor, lens mechanics): `src/fea/explicit/contact.py`:950

**Summary:** A run with general contact alone now pays for the sums between parts in every step, and there is no switch.

**Failure scenario:** 58,956 elements, two blocks, general contact only, shared machine. Alternating in one process with and without the sums, best of 9: nodes 349.2 against 341.0 us/step (+8.2 us, +2.4 %, median of pairs +8.9 us); points 430.6 against 404.5 us/step (+26.1 us, +6.5 %, median +30.9 us). Base against branch in separate processes, best of 6: nodes 332.8 -> 346.2 (+4.0 %), points 410.6 -> 431.4 (+5.1 %). Runs without contact and with named pairs only do not pay (258.4 -> 258.1; 327.3 -> 324.4; 359.5 -> 358.2). Whether general-only counts as 'a run without the new combination' is for the owner of the rule; the number is not small for points.

**Evidence:** step() launches part_forces over every entry of the surface and part_impulses in each step (line 950-956) whenever a surface against itself lies on 2 to 50 parts. Runs: cost_ab.py 6.0e-4 9 nodes,points general (output above; card 72 to 100 % busy with other jobs, same answer true), cost.py in six alternating rounds (cost.jsonl, cost2.jsonl, costsum.py).

**Suggested fix:** State the figure in the report, and consider an option to leave the sums out, or add them inside the pair kernels so that no second pass over all entries is needed.

### F3 (minor, lens mechanics): `src/fea/studies/describe.py`:824

**Summary:** The study description still says of general contact that every outside surface can touch every other, also when contacts are named beside it (Stream 3's file, not in the Stream 3 commit).

**Failure scenario:** item_text(GeneralContact(friction=0.2)) on the branch returns 'General contact: every outside surface of all bodies can touch every other, friction coefficient 0.2', the same as on the base. Commit a8f7678 changed the field descriptions in core/study.py and commands/study.py only, so the sentence a user reads before the run does not say that faces of named contacts are left out.

**Evidence:** describe.py line 822-824; run e6c_base.py prints the same 'describe:' line for base and branch.

**Suggested fix:** In a Stream 3 commit, add to the sentence that faces named in contacts are left to their contact when the study has sliding contacts.

### F4 (wrong_result, lens study): `src/fea/explicit/contact.py`:402

**Summary:** With contact at nodes, every node on the border of a named face is taken out of general contact, so an edge of a named face gets no force from any third part. The result does not say so: it says general contact acts on every face that no pair names.

**Failure scenario:** Block A (20 mm, 10 mm elements, held below), a small block B resting on the middle of A's top face, and a plate C thrown at 10 m/s with its flat underside at 45 degrees onto the top edge of A (between the top face and side face x1). With the faces of A and B named beside general contact, C goes 3.58e-3 m into A's edge (36 % of an element) before anything pushes: first contact body 1 / body 3 at 3.55e-4 s, peak 82,263 N. With general contact alone the edge is found 7.6e-5 m deep at most, first contact at 5e-6 s, peak 65,564 N. By the contact law alone: force on A from C is 0 N with 0 contacts at depths 2e-5, 1e-3 and 3e-3 m as the study sets it up, against 93,105 N per axis on 5 nodes at 2e-5 m with the border nodes kept. The flush-edge advice of the same result tells the owner to name the faces and that general contact goes on acting on every other face.

**Evidence:** contact.py:371 and :402 (nodes = np.setdiff1d(nodes, border) for all nodes on left_out faces); study_contact.py:318 passes every named outer face as left_out; statements at study_contact.py:998, :1007-1009 and the advice at :664-665 name faces only. Scripts <scratch>/review_ev/general-contact-pairs_study/s6.py (contact law) and s6b.py (study layer). In the s6b run the only sign is the warning contact_edges_crossed, which gives the cause as two edges crossing between nodes, not the named face.

**Suggested fix:** Keep the border nodes in general contact and skip only their tests against the part on the other side of their own pair (the case the builder measured on the soft block). At the least, say in the result and in the flush-edge advice that nodes on the border of a named face are tested in their pair alone, and add a test with a third part on such an edge.

### F5 (wrong_claim, lens study): `src/fea/explicit/study_contact.py`:417

**Summary:** When general contact beside a named pair never touched, the check contact_made gives the distance between the faces of the named pair as the distance general contact still has to close.

**Failure scenario:** Two flush blocks with their touching faces named, general contact on, nothing else to catch. The check reads: "Never touched: General contact: the nearest nodes are still 1.96e-08 m apart", and details.never_touched['general contact'] = 1.957e-08. Those are the nodes of the named faces, which carry 624 N through their pair. The nodes general contact tests are 8.33e-3 m apart. The same sentence appears with 6.11e-09 m when general contact is limited to body 3, and with 0 m in a cancelled run.

**Evidence:** _distance, general branch, lines 417-425: it takes the whole skin of every part (np.unique(mesh.tris)), not general_faces(); message built at 471-472. Scripts s1.py (the check text), f1.py (8.333e-3 m between the tested nodes, 0 m over the whole skin), s4.py and s2.py in <scratch>/review_ev/general-contact-pairs_study/. On the base the combination was refused, so this sentence is new. No test reads this text for general contact beside a pair.

**Suggested fix:** Measure the distance over the faces general contact holds (general_faces()[0], without the nodes on left-out faces for scheme nodes), and add a test of the text.

### F6 (minor, lens study): `src/fea/explicit/study_contact.py`:781

**Summary:** When a part touched itself and no two parts met, summary.contact.pairs has a row named "general contact" that says it never touched, against the check and the general block of the same result.

**Failure scenario:** A clamp held below and thrown shut by gravity (3e5 m/s2), with a second block 0.1 m away, general contact on. pairs = [{name: 'general contact', peak_force: 0.0, impulse: [0, 0, 0], first_contact: None, last_contact: None}], while contact_made says "First contact: general contact at 4.56e-06 s", contact.general.first_contact is 4.56e-06 and body 1 carried 22,478 N (sizes added) on 21 nodes against itself.

**Evidence:** pair_rows lines 781-783 add a zero row under the bare name GENERAL_NAME with met all false; _general_met (729-731) counts contacts within a part. Script <scratch>/review_ev/general-contact-pairs_study/s8.py. No test covers a part touching itself while no two parts meet.

**Suggested fix:** Name the row for what it is (no two parts touched) or give it the surface's first and last contact with a note that the contacts were within one part.

### F7 (wrong_claim, lens study): `src/fea/studies/describe.py`:824

**Summary:** The study description (Stream 3) still says every outside surface can touch every other, also when the study names contacts; the builder changed the contract docstring and the command text but not this sentence.

**Failure scenario:** A study with general_contact (friction 0.1) and a frictional contact of faces 6 and 11 is described as "General contact: every outside surface of all bodies can touch every other, friction coefficient 0.1." next to "Frictional contact (friction coefficient 0.3): face 6 against face 11." The engine takes faces 6 and 11 out of general contact, and a third part passes through them.

**Evidence:** describe.py:824 (item_text for GeneralContact), used by describe_study at :986. Script <scratch>/review_ev/general-contact-pairs_study/s5.py prints both sentences. Commit a8f7678 changed only src/fea/core/study.py and src/fea/commands/study.py.

**Suggested fix:** In a Stream 3 commit of its own, add to the description of general contact, when the study has sliding contacts, that the faces of those contacts are left to them.

### F8 (minor, lens study): `src/fea/studies/preflight.py`:3855

**Summary:** The pre-run check no longer sees the refusal that remains: it passes a study whose every outer face is in a pair, and the run then refuses it.

**Failure scenario:** Two blocks, one contact naming faces 1-6 against 7-12, general contact on. Base: check_study(study, mesh, materials) fails with backend_support before the run. Branch: check_study has no fail, and run_explicit_study raises InputError general_contact_no_faces.

**Evidence:** _backend_cells asks runner.supported(study, None, table), without the mesh it holds; the new refusal is raised only when the plan has the mesh (study_contact.py:257-261). Script <scratch>/review_ev/general-contact-pairs_study/f7.py run on base and head; s11.py shows the dispatcher with the mesh does refuse.

**Suggested fix:** Stream 3 commit: ask the runner with run.facts.mesh when the pre-run check has it, or add a check of its own for general contact with no face left.

### F9 (minor, lens study): `src/fea/explicit/study_contact.py`:257

**Summary:** The refusal general_contact_no_faces also fires when general contact names a body the mesh does not have, and then gives a false reason and a hint that does not help.

**Failure scenario:** solver.extra explicit_general_contact = {bodies: [9]} on a mesh of bodies 1 and 2, with one named pair of faces 6 and 11: "every outer face of bodies [9] is in a contact pair of study.contacts ... has no face left to act on", hint "leave general contact out, or take out of study.contacts the pairs that general contact is to cover". No pair names a face of body 9; the body does not exist.

**Evidence:** Lines 257-261 test only that general_faces()[0] is empty. Script <scratch>/review_ev/general-contact-pairs_study/s9.py. Without a named pair the same input gives the older, unhelpful "contact pair 0, side a names no faces".

**Suggested fix:** When the chosen bodies have no outer face at all, refuse with a reason that names the bodies the mesh does not have.

### F10 (minor, lens study): `src/fea/explicit/study_contact.py`:803

**Summary:** summary.contact.general.faces_in_pairs lists every face of every pair, not the faces general contact leaves to pairs as its description says.

**Failure scenario:** Three blocks, pair of faces 6 and 11 (bodies 1 and 2), general contact limited to body 3. The engine sets up general contact on faces 13-18 with left_out = (); the summary says faces_in_pairs = [6, 11].

**Evidence:** Line 803 uses named_faces(study); the docstring at 790 says "the outer faces it leaves to the contact pairs"; contact_setup (318) uses general_faces()[1]. Scripts f5.py and s4.py in <scratch>/review_ev/general-contact-pairs_study/.

**Suggested fix:** Report the faces the engine left out, or reword the entry as the faces of the study's contact pairs.

### F11 (weak_test, lens study): `tests/explicit/test_contact_parts.py`:277

**Summary:** The stack test holds both schemes to one limit, so for contact at points the limits sit four orders of magnitude above the measured values.

**Failure scenario:** Scheme points: named pair measured 5.2e-11 of the weight off against a limit of 5e-7 (9,600 times); general contact row measured 1.4e-10 against 5e-6 (36,700 times). A fault of 1e-7 of the weight in the sums at points would pass.

**Evidence:** Lines 277 and 279 (rel=5.0e-7 and rel=5.0e-6 for both parametrisations). Script <scratch>/review_ev/general-contact-pairs_study/t7.py: nodes 5.32e-08 and 4.35e-07, points 5.22e-11 and 1.36e-10.

**Suggested fix:** Give each scheme its own limit, near its own measured value.
