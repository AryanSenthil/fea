# Explicit contact (stage 3 of the explicit dynamics engine)

The owner has said to build contact now, so that drop and impact cases can run. Three agents work on it at once.
Read `research/briefs/build-common.md` first (rules: no installs, no git, no admin; GPU only through `fea.core.gpu`;
heavy imports inside functions; unique test file names; ruff clean), then `scratch/explicit/REPORT.md` and the code in
`src/fea/explicit/`.

## Who owns what

| Agent | Owns | Does |
|---|---|---|
| Contact module | new files `src/fea/explicit/contact.py`, `contact_kernels.py`, `contact_surface.py`; tests `tests/explicit/test_contact_*.py`; folder `scratch/explicit_contact/` | surfaces, search, penalty forces, friction, step limit, energy record, on the GPU |
| Explicit engine builder | every other file in `src/fea/explicit/`; tests `tests/explicit/test_explicit_*.py`, `test_impact_*.py`; folder `scratch/explicit/` | the hook in the solver loop, the study adapter, full-engine impact and drop checks, speed |
| Reference agent | `src/fea/verify/analytic.py` (impact references) and new verification cases under `src/fea/verify/cases/` | closed forms the impact checks are judged against |

Nobody edits a file another agent owns. What you need from another agent's file goes in your report under "For others".

## The interface between the module and the solver

The contact module writes `scratch/explicit_contact/INTERFACE.md` as its first deliverable (within its first hour of
work, before the kernels are finished) and keeps it true. The solver's builder reads it and builds the hook against
it. The starting point, to be corrected by the module's builder after reading `solver.py` and `kernels.py`:

```python
contact = build_contact(mesh, materials, *, pairs, walls, device, dtype, options)   # host side, once
contact.add_forces(x, v, f, dt, t)      # device arrays in the solver's own layout; adds to f; no device-to-host copy
contact.stable_dt()                      # device scalar or array the solver's step control can take a minimum with
contact.record()                         # host dict at record times: energies (J), largest penetration (m), active count
contact.report                           # host: start penetrations found, surfaces, penalty factors, notes
```

Rules for the interface:
- `add_forces` must be callable inside the solver's step loop exactly as the solver launches its own kernels
  (the same device, dtype and array types; no host synchronisation per step). Read how the solver runs its steps in
  chunks and fit that.
- The energy the contact puts in or takes out (penalty spring energy, friction work, wall work) is reported so that
  the engine's energy balance still closes with contact on.
- Everything stays in SI. Node numbering and `tri_face` / `tet_body` are those of `fea.core.mesh.Mesh`.

## What the contact must do

Needs:
1. Rigid planes (floor, wall), fixed or moving with a given velocity, with and without friction.
2. Contact between different bodies of one mesh, and a body with itself, by a penalty method that conserves linear
   and angular momentum between the two sides.
3. Coulomb friction (one coefficient per pair; say how stick is regularised and what that costs in accuracy).
4. A stable-step limit from the penalty stiffness, so the step control stays valid; the penalty must not be the thing
   that makes a run unstable. Say how the penalty stiffness is chosen and what a user can change.
5. Penetrations present at the start are found and reported with their place and depth; the default is to refuse to
   run with them and say so (the owner decides whether to allow an offset instead).
6. TET10 surfaces: the faces are curved six-node triangles and midside nodes carry different lumped mass. Say how the
   surface is represented and measure what that costs (for example a sphere on a plane against Hertz).
7. Works on the configured GPU and on the CPU device, in the solver's float32 and float64.

Measure and report, do not assume: the cost of contact per step against the run without it at 100k and 1M elements;
how energy and momentum behave over a long bounce; where the method misses contact (edge against edge, a node that
passes through between steps at high speed) and what the engine says when it does.

Out of scope for now: shells, erosion and failure, thermal contact, tied (bonded) contact in the explicit engine. If
bonded pairs in a study reach the explicit engine, the adapter refuses them with a clear reason unless the two bodies
share nodes.

## Checks the whole engine must pass with contact on (the solver's builder runs these)

- An elastic bar hitting a rigid wall: contact time 2 L / c, rebound speed equal to the impact speed, wall force
  rho c v A during contact.
- Two equal elastic bars hitting end on: speeds exchanged; unequal lengths against the St Venant solution.
- A sphere dropped on a rigid plane: Hertz contact time and peak force for a slow impact; bounce height and energy
  balance over several bounces.
- A block sliding on a plane with friction: stopping distance v^2 / (2 mu g); a block on a slope at and around the
  friction angle.
- The Taylor bar against a rigid wall through contact, compared with the same run with the end held.
- Momentum of a free two-body system before and after impact.

## Reports

Each agent writes `PROGRESS.md` as it goes and `REPORT.md` at the end in its scratch folder, with: what works, what
was measured (numbers with their conditions), what is not done, defaults the owner should know about, and "For
others". Final message to the coordinator: at most 50 lines.
