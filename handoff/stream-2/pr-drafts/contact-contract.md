Stream 2 work list, the item "the contact contract and the figures of the missing report". The event solver knows contact only through one object, and what it asks of that object was written down in a builders' file (`INTERFACE.md`) that was never committed; comments in six files cited figures from a `REPORT.md` that is not in the repository either. This branch writes the contract down from the code, holds the code to it with a test, and gives every such figure a test, a measurement of this session, or the plain word that it is the builders' and was not measured again.

Base: `stream-2/event-peak-stress` (#22). Every changed file is in `src/fea/explicit` or `tests/explicit`; no file of another stream is touched.

## What is new

- **`src/fea/explicit/contact_contract.py`**, a module that imports nothing of the engine (like `fea.explicit.extras`, the table the tests already read). It says:
  - the builder call and what each keyword carries;
  - every call of a run in its order (`ContactObject`, `WithStiffnessDamping`, `WithStepLimit` as `Protocol` classes);
  - what `step` may do when the step is recorded as a CUDA graph;
  - the rollback of a repeated chunk, and what must therefore be in `state`;
  - how contact lowers the stable step, `scal[2] = 1 / sqrt(1/scal[2]^2 + Omega^2 / (4 step_factor^2))`;
  - the work rule the energy balance needs;
  - the 19 keys of the record, each with its unit, what the solver takes when it is left out, and where the solver puts it;
  - the state arrays of the contact module, and the record keys that go into every stored step.
- **`tests/explicit/test_contact_contract.py`** (63 tests) reads the names from the contract and holds four things against it: the contact module in both schemes, the two stand-ins of the tests (`FakeContact`, `WallContact`), and `run_explicit` itself through a contact object that notes what it is asked for. A call, a state array or a record key that is added, renamed or dropped in one place and not in the other fails there.
- **`tests/explicit/test_contact_figures.py`** (9 tests) holds the figures that comments had cited from the report, each with its measured value beside the limit.

## One line of behaviour changed, and it is the thing to look at in review

The rollback test found a miss in the contact module. With contact at "points" on a rigid wall, the wall kernel passes over a point that is open and was open in the step before. It reads that from the array `w_stat`, which was not in `state`, so a repeated chunk did not take it back: a point that opened in the first step of a repeated chunk kept the stored energy and force it was restored with.

Measured on the contact object driven as the solver drives it (20 steps, the second 10 taken twice, 52 wall points opening in the first step of the repeat): the stored energy of the record 0.34 % too high, the work of the wall 0.84 % too high, the wall impulse off by 0.12 % of its largest part. Displacement, velocity and nodal forces were the same bits. With contact at "nodes" nothing differs (it writes `w_stat` and never reads it in a step).

The cure is one line of `src/fea/explicit/contact.py`: `w_stat` joins `state`. After it every bit is the same with and without the repeat. A run with no repeated chunk is not touched by it. RECHECK_BEHAVIOUR

## The figures that cited the missing report

| Where | What it said | What was done |
| --- | --- | --- |
| `contact.py`, why "nodes" is the default | the foot of a Taylor bar, and a block just above the friction angle | measured again and held: deepest foot node 35.2 against 74.2 micrometres; distance over the closed form 1.46 against 1.87. The cost was timed and is not settled; the comment says so |
| `contact.py`, the penalty of 0.05 | lowers the stable step by 2.4 % | held against the closed form `1 - 1/sqrt(1.05)`, the host rule and the device |
| `contact.py`, `PAIR_FREQUENCY_FACTOR` | contact frequency over the penalty: 1.9 to 2.0 face on face, 0.6 to 1 at edges, up to 5 | measured again: face 1.45 to 2.03, edge 0.49 to 0.99, corner 0.72 to 1.00, flat wide elements under fine ones 3.85. "Up to 5" is kept as the builders' word: 3.85 was the largest reached here |
| `contact.py`, "all but a few of thousands of random cases" stay below the bound | | 5300 random scenes of this session: none above the bound, largest 0.93 of it (scratch scripts; the existing test holds 60 scenes) |
| `contact_kernels.py`, the raise of the row sum by depth | "(measured, see the report)" | measured with a scratch copy of the kernel without the raise: 32 of 800 scenes above the bound without it, none with it. No test repeats the half without the raise; the comment says so |
| `contact_surface.py`, stress between meshes that do not match | right to 1 % | names the existing test (limit 1.5 %) with the values measured now: 0.70 %, 0.24 %, 0.11 % |
| `contact.py`, stiffness per area; `test_explicit_plasticity.py`, literature values of the Taylor bar | | said plainly to be the builders', not measured or looked up again |

With a start speed on the slope "points" is the closer scheme (speed 0.08 % low against 0.21 % high for "nodes"); a test holds both.

## Review

An independent reviewer went through the first version and found eight things; all eight were reproduced and corrected. The larger ones: the consequence of the `w_stat` miss was understated and is now cured, not pinned; the contract had left out that the solver takes the two impulse keys together or not at all; the Taylor-bar limits were too wide to hold the figures they were said to hold (now five percent about the values, with the penalty set by name); and parts of the contract (units, the "without" column, what is read of a report) could be changed with every test still passing.

RECHECK_HERE

## Whole suite

| | Passed | Failed | Skipped | Expected to fail |
| --- | --- | --- | --- | --- |
| Before: #22's tip (a549eff) | 9447 | 5 | 3 | 1 |
| After: this branch (TIP_HERE) | 9519 | 5 | 3 | 1 |

72 tests more (63 in `test_contact_contract.py`, 9 in `test_contact_figures.py`), none fewer. The five failures after are the five that `main` has. Before, four of those and a timing test of the mesher that fails when other work shares the machine. Run with 8 workers in 13 min 7 s.

## Not done, not verified

- The solver still drops a wall impulse that comes without a pair impulse. It is written down and tested, not changed.
- The fold of the step bound can return it one or two units in the last place higher when nothing is in contact and the frequency floor is zero. Written down, held to 8e-15.
- The two card tests of the scheme figures have limits of five percent about values measured on this one card (the same bits in three repeats here). Another card or Warp version was not tried.
- `study_contact.py` still says in a warning that with "points" "a damped block at 1.05 times that angle slid 3.4 times too fast, and an undamped one can slip from 0.8 times the angle on". Neither figure was reproduced: in the scene of this branch the undamped block went 1.67 times too fast at 1.05 times the angle, and held at 0.8 and 0.9 times. The builders' scene is not in the repository, so this is another scene, not a refutation. The file belongs to the general-contact branch and was left alone. **Question for the owner:** keep, re-measure or reword those two figures.
- `research/synthesis/working-assumptions.md` (lines 948 and 1054) and `research/briefs/explicit-contact.md` still cite the builders' report; other streams' files cite other missing reports (`nonlinear/gpu_element.py`, `results/singular.py`, `studies/errorband.py`, `studies/gates.py`, `studies/inhouse.py`, `verify/cases/impact_taylor_bar.py` and three test files). Not part of this item and not touched.
- The sweeps, the kernel without the raise, the damped and start-speed slope runs beyond the one test, and the timings are scratch measurements; no test repeats them.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
