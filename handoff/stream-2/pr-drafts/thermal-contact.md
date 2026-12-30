Stream 2 work list, cooling: **heat across a contact that is not bonded**. Parts that are meshed apart have their own nodes where they touch, and until now no heat passed from one to the other. This branch lets a contact pass heat in `thermal` and `electronics_cooling` studies, steady and in time, on the CPU and on the GPU.

Base: `stream-2/cooling-fins-any-direction` (pull request 21). Merge that one first, delete its branch, and this one retargets to `main`.

## What a study can now say

- `contacts[].conductance` (new, an added input): the thermal contact conductance of a joint in W/(m^2 K), 1 over its contact resistance. It has a meaning in `thermal`, `thermal_stress` and `electronics_cooling` studies only; any other study type refuses it when the study is read.
- A **bonded** contact with no conductance is perfect thermal contact. A **frictionless** or **frictional** contact must give its conductance: there is no perfect contact for a joint that can part, and the heat solvers refuse it by name (`contact_conductance_missing`) instead of guessing.
- In a cooling study, the area where two parts lie against each other is no longer cooled by the air, and it no longer radiates. Where a small part sits on a large face, the rest of that face stays with the air.
- Every result lists, for each contact: the area found to touch on both sides, the share of each face set that touches, the heat that crosses (W), the mean temperature jump, the conductance used, the largest distance between the two sides where they still count as touching, and the area left out. In time, each stored step lists the heat that crosses.

## How it is done

New file `src/fea/fem/thermal_contact.py` (a thermal file; it sits in Stream 1's folder beside `thermal.py`). A conductance `h_c` between two face sets adds the term `integral of h_c (T_a - T_b)(v_a - v_b) dA` to the conduction equations. The two meshes do not match, so the triangles of each side are cut along the triangles of the other, and a rule of degree 4 is used on each piece. On flat faces with straight sides that is exact, which is why a uniform heat flux crosses two meshes that do not match without any error. Curved faces and round rims are followed with four chords to a side and Newton's method on the curved maps; what is left falls with the mesh. Both sides are cut and the two results averaged, so the answer does not depend on which side is called A.

What counts as touching: the two faces look at each other (within 60 degrees of opposed) and lie closer than 0.1 of an element size, measured along the normal. Faces that are back to back do not touch, however thin the part. Where a third part lies between two faces, the nearer one is the partner and a contact through it is refused.

Perfect contact of a bonded pair is a large conductance, not a constraint: 250 times the conductance of one element of the less conducting side (`k / depth`). What that costs is stated and held by tests (below).

## Checks, each against a closed form

| What | Measured | Limit in the test |
|---|---|---|
| Area where two meshes touch, flat faces (whole face, small face in a large one, shifted block) | 2.0e-15 to 2.4e-15 relative | 2e-13 |
| The matrix is the integral of the squared jump (closed form `W^6/5 - W^5/3 + W^4/3`) | 2.0e-15 | 2e-13 |
| Rows of the matrix sum to zero (it adds no heat) | 5.5e-16 of the largest entry | 2e-13 |
| Sides swapped, flat and curved | 0 | 1e-13 |
| Uniform flux across two meshes that do not match (patch test): jumps, resistances, heat | 2e-15 to 1.2e-12 | 1e-11 |
| Three slabs meshed apart against three resistances in series | within the same limit | 1e-11 |
| Part on a partial overlap against `P / (h A)` (58.6 K and 29.3 K) | 4.0e-5 and 8.1e-5 | 2e-4 |
| Two bodies in time against the closed form of two lumps (backward Euler) | 5.8e-4 (Biot number 3.8e-4) | 2e-3 |
| Order in the time step | 1.00 and 0.99 | 0.9 to 1.1 |
| Heat kept by two insulated bodies over a run in time | 4.1e-12 | 4e-11 |
| Flat interface with a round rim, uniform flux: coarse and fine | 5.7e-3 K and 4.3e-4 K, order 3.7 | 9e-3 K, 7e-4 K, order above 3 |
| Thermal study, two slabs in series: face temperature, jump | 3.6e-14, 7.4e-13 | 2e-11 |
| Cooling study, two slabs in series with the film the run reports | 1.7e-12 | 3e-10 |
| Cooling study in time: heat that crosses in a step against the heat the far part stored | 1.3e-11 | 1.5e-10 |
| GPU against CPU, thermal study with a contact | 1.6e-11 K | 2e-10 K |

**What perfect contact by a large conductance costs** (`test_what_perfect_contact_by_a_large_conductance_costs`):

- The temperature jump it leaves is 1/250 of the temperature difference across one element at the interface (0.016 K in the slab test; 1.6e-3 K in the cooling stack).
- The condition number of the conduction matrix is 42.3 times that of one mesh that shares its nodes (limit 60).
- For a temperature field that is no polynomial, the error stays within 1.000 to 1.100 times that of one mesh that shares its nodes (limit 1.25), for six pairs of conductivities up to 400 to 1 either way, on two mesh sizes.
- The factor is a compromise, held from both sides: 500 gives 1.35 for equal conductivities on the coarser meshes (the two sides are then tied too stiffly for two meshes that do not match), and 100 gives 1.76 for 200 to 0.5 on the finer ones (the jump it leaves is then seen).

## What is refused or said by name

- A contact that can part and gives no conductance: `contact_conductance_missing`. Two tests changed their expected name from `contact_not_supported` to this one (`tests/cooling/test_cooling_study.py`, `tests/cooling/test_cooling_transient.py`); no test was removed.
- A contact whose faces do not touch; a contact between two faces of one body; a contact through a third part; a conductance between faces that already share their nodes.
- CalculiX with a contact conductance, and a `thermal_stress` study with one on either solver: refused by name before the solver starts, and the pre-run check names the field to change.
- Parts that touch with no contact between them exchange no heat. The result says so, and the pre-run check says it before the run.
- A contact of which less than half of both sides lies against the other side, and a gap that counts as touching: warnings, with the figures.

## Not done, and said in the result

- **A cavity that parts meshed apart close between them is not found.** Its faces are cooled as outer faces. The result says so (`test_a_cavity_that_parts_meshed_apart_close_is_not_found_and_the_result_says_so`). Closed cavities are the next item of the cooling list and build on this branch.
- `thermal_stress` with a contact conductance: refused by name (the stress side has no contact between separate meshes in-house yet; that is Stream 1's tie).
- CalculiX `*GAP CONDUCTANCE`: not written; the in-house solver is named as the one that takes it.

## For the owner to decide (working values are in place)

1. `GAP_TOLERANCE = 0.1` of an element size. It is a share of the mesh, so a real gap of fixed width can count as touching on a coarse mesh and as open on a fine one. Every result states the largest gap found. A length in metres would not shrink with refinement; which is wanted?
2. The warning when a gap counts as touching: at what width should it start?
3. `PERFECT_CONTACT_FACTOR = 250` (figures above).
4. Every cooling study whose separately meshed parts touch now carries a statement about what joins them. Keep it on every such study, or only where a contact is missing?
5. Severities of the new pre-run findings (below).

## For Stream 3 to review (their files, in their own commits)

RECHECK_STREAM3

## For Stream 1

- Perfect thermal contact here is a penalty (figures above) and comes ahead of your coupled constraints, which the plan puts first. When your tie between separate meshes lands, a bonded thermal contact can use it and the factor goes away.
- `find_interface` in `src/fea/fem/thermal_contact.py` (which triangles of two face sets lie against each other, with the cut pieces) could serve your tie as well.
- The new file sits in `src/fea/fem/`. It is a thermal file, as `thermal.py` and `thermoelastic.py` are.

## Review

Three rounds. The first draft was read by independent reviewers and their findings confirmed by a second reader: 35 findings, 34 corrected, 1 stated in the result (the cavity above). RECHECK_HERE

## Whole suite

SUITE_HERE

🤖 Generated with [Claude Code](https://claude.com/claude-code)
