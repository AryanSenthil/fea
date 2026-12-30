Stream 2 work list, cooling: three things the plate-fin heat-sink estimate left out. The friction between the fins stepped down at Reynolds 2300; air that passes around the fins in a duct larger than they are was "not modelled"; and the heat was taken to enter over the whole base.

Base: `stream-2/cooling-commands` (#18). **Stream 3, please review the two commits in your files** (`fa03214`, `a3c6dd5`: `src/fea/commands/cooling.py`, `tests/commands/test_cooling_commands.py`, `tests/interfaces/test_cooling_interfaces.py`); what changed in them is listed below. The rest is in `src/fea/cooling` and `tests/cooling`.

## What is new

**1. Friction without a step.** The friction factor switched at Re 2300 from the laminar formula to the turbulent one, and the pressure drop fell by 39 % there (a 15-fin sink; 54 % and 69 % for shorter fins). Now the laminar formula holds to Re 2300, the turbulent one from Re 4000, and between them `f Re^2` is a straight line in Re, so the pressure drop at fixed air is a straight line in the flow. The range is the one the Nusselt blend of `correlations.duct` already uses. **This blend is our own interpolation, not a published one.**

**2. A duct larger than the fins** (`duct_width`, `duct_height`; in the library also `base_in_duct`). The split of the air follows Simons and Schmidt (Electronics Cooling, May 1997): the air between the fins and the air around them start at one pressure and speed and leave at one pressure; around the fins nothing is lost. `flow_rate` and `approach_velocity` then mean the air in the duct; `channel_velocity` stays the speed between the fins. The estimate uses the flow that really passes between the fins. New in the answer: `duct_flow_rate`, `bypass_fraction`.

**3. A heat source smaller than the base** (`source_width`, `source_length`, `source_offset`). The spreading resistance of the base plate is added: the Fourier series of a plate heated evenly over a rectangle on one face and cooled by an even film on the other. For a source in the middle it is term for term the printed series of Yovanovich, Muzychka and Culham (1999); the form for a source off the middle is our own derivation. The answer is the **mean** temperature over the source, not its peak. New in the answer: `spreading_resistance`.

## Without the new inputs

Every number is that of #18's tip, held by tests (7 cases in the library to 1e-12, 6 through the command), **except between Reynolds 2300 and 4000**, where the friction blend changes the pressure drop by design: +55.6 %, +25.4 %, +10.0 %, +0.8 % at four flows across the range for the 15-fin sink. A fan working point in that range moves with it (the fan of the command's test: 0.012778 m3/s at 14.44 Pa before, 0.012288 m3/s at 15.42 Pa now). One sentence of the assumptions changed: "bypass around them is not modelled" became "no duct larger than the fins is given". RECHECK_UNCHANGED

## Checks

| What | Against | Measured |
| --- | --- | --- |
| Spreading, three sources on a 60 x 40 x 8 mm block (middle, towards a corner, a strip) | `fea.fem.thermal` on two meshes | finite elements below the series by 2.1 %, 1.2 %, 1.5 % (coarse) and 0.52 %, 0.30 %, 0.37 % (fine); extrapolated from the two: 9e-5, 4e-5, 6e-5 (limit 6e-4) |
| Spreading, a source off the middle of a base that is not square | the same | 4.1e-5 extrapolated (limit 4e-4); with the sides or the offset swapped it is 4.8 % and 10 % off |
| Spreading, source in the middle | the series typed again from the print | equal |
| Spreading, a strip on a thin plate | the fin equation solved by hand | above it by 7e-4, 3e-3, 1e-2 at 0.5, 1, 2 mm, falling as the thickness squared |
| Spreading, source covers the base | zero | 0.0 |
| Bypass, the worked example of Simons and Schmidt (1997, Table 1) | the print | every printed number to half its last digit |
| Bypass, the table of Simons (2004), heat sink standing in the duct | the print | flow between the fins 8.9 % low, 0.9 % low, 2.3 % high for 10, 20, 30 fins; resistance 5.2 %, 3.3 %, 10.8 % low |
| Bypass, the two streams end at one pressure | the balance, recomputed from the answer | 1.2e-14 at most |
| Bypass, a duct the size of the fins | the answer without a duct | equal in every field |
| Friction at Re 2300 and 4000 | each formula | relative step for a step of 1e-9 in Re: 2e-9 |

Both bypass prints were worked out by their authors with this same method, so they check the arithmetic, not the physics; no measured bypass data was found as numbers.

## Refused by name

- A duct around the fins in still air (`duct_in_still_air_not_supported`).
- A heat source under 1/200 of the side of the base (`tiny_heat_source_not_supported`: the series is not summed that far).
- A duct smaller than the heat sink, a source larger than the base or reaching beyond it, an offset without a source, an offset that is not two finite numbers, a small source on a base of no thickness: wrong input, with a hint.

## Cautions in the answer

- A room around the fins narrower than the gap between them: the friction of that air is left out and matters there.
- Fins shorter than about 6 hydraulic diameters between Re 2300 and 4000: the two formulas meet the wrong way round, the loss to friction falls as the flow rises, and the pressure drop is not reliable. A fan that meets such fins more than once is told so, and is not blamed for a stall.

## What changed in Stream 3's files

`src/fea/commands/cooling.py`:
- `cooling.heat_sink` takes `duct_width`, `duct_height`, `source_width`, `source_length`, `source_offset` and returns `spreading_resistance`, `duct_flow_rate`, `bypass_fraction`; its sentences and assumption rows say them.
- `cooling.fan_point` takes `duct_width`, `duct_height` and returns `bypass_fraction`. **The item did not name this command;** it was given the duct so that both commands find the same crossing. Drop it if unwanted.
- The descriptions of `flow_rate`, `approach_velocity` and `channel_velocity` were reworded (the air in the duct; the speed between the fins is no longer said to be the higher one, because in a duct it can be the lower). The description of the command says that the base is taken to lie in the floor of the duct.
- The input schema of `cooling.heat_sink` is 7968 characters against the bound of 8000 in its test. **`base_in_duct` is therefore not offered by the commands:** it needs about 200 characters, and that needs other texts of this file shortened, which is yours to decide. No limit was changed.

Tests: three expectations were renumbered because of the friction blend (the fan point above; the estimate's own pressure drop against the fan's went from 1.74 % under to 1.95 % over; thin warm air now gives the lower flow, 0.012013 against 0.012288 m3/s, because it is laminar at Re 2252 where the old point sat past the old step). Please confirm the wording of the last one.

## Review

An independent reviewer found six things in the first version; all six were reproduced and corrected. The larger ones: every test with a heat source used a square base, so nothing held which side goes with which input (the library was right; a test with a base that is not square holds it now); the published table of Simons could be met only with an area picked by hand, because the room beside a base that stands in the duct was not counted (`base_in_duct`); and the same size written in two units ("4 in", "10.16 cm") differed by one float and flipped between "no duct" and a duct with a room of 7e-15 mm.

RECHECK_HERE

## Whole suite

| | Passed | Failed | Skipped | Expected to fail |
| --- | --- | --- | --- | --- |
| Before: #18's tip (a660855) | 9497 | 4 | 4 | 1 |
| After: this branch (TIP_HERE) | 9576 | 6 | 4 | 1 |

81 tests more (43 for the heat sink, 26 for the commands, 12 for the interfaces), none fewer. The six failures after are the five that `main` has and a timing test of the mesher (`tests/mesh/test_gmsh_process.py`) that fails when other work shares the machine; its file passes alone on this branch (15 passed). Before, four of `main`'s five (the fifth depends on the display). Run with 8 workers in 11 min 44 s.

## Not done, not verified

- **The estimate can lie under 1/(m c_p), the bound its own docstring calls a lower bound.** Found while checking this branch and not caused by it: `main` gives the same numbers. At low flow the resistance is 6 to 15 % under the bound for 20 fins at Re 5 to 110, and 27.5 % under in the worst case tried, mostly with no caution. It gets a branch of its own.
- The friction of the air around the fins, air leaving through the open fin tips, and where the heat sink stands across the duct are left out of the bypass model. Its authors state no range and no error, so the code states none.
- The thickness of the base of the heat sink in Simons (2004) is not printed; 7 mm is a reading (with 5 mm the flows are 12 to 16 % off the print).
- The spreading term takes the fins as an even film on the plate. That was checked for the plate, not against a model of a finned base. The peak temperature under the source is not computed.
- For short fins the pressure drop still falls across the blend. It is flagged, not removed: removing it means changing one of the two formulas at its end.
- The formulas that were already in `correlations.py` (laminar apparent friction, Petukhov, the entrance and exit losses) were taken as they stood.

**Question for the owner:** `duct_height` is measured from the foot of the fins, with the base in the floor of the duct, so that a duct equal to the face of the fins gives today's numbers. Simons and Schmidt measure it from under the base (the library offers that as `base_in_duct`). Which should the commands mean?

🤖 Generated with [Claude Code](https://claude.com/claude-code)
