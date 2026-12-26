# Stream 1: frictionless contact in the in-house nonlinear solver

Two proposals were judged: "mortar" (one multiplier per following-side node, contact kept exactly) and "stiffness"
(a finite contact stiffness at the integration points of the exactly cut overlaps). Numbers marked [run] were measured again
for this decision, with the prototypes copied to a scratch folder or with new small scripts. Numbers marked [claimed] come
from the proposals and were not repeated. "h" is the edge length of the contact mesh, defined under "The contact kernel".


## Decision and why

**Build the stiffness kernel. Take one thing from the mortar proposal: its modified node functions, used to report the
pressure at nodes, not to enforce contact.**

| Criterion | Stiffness | Mortar |
|---|---|---|
| (a) Patch test, stress error / pressure | 7e-13 to 3.3e-12, flat and tilted, either side following [run] | 7e-13 to 5.2e-12, flat and tilted, either side following [run] |
| (a) Partly covered following side | total force right to 1e-14, no special case [run] | peak pressure 8.9 P against 1.7 P the other way round, condition number 1101 against 11 [run] |
| (b) Hertz peak stress (ball / block) | coarse +0.34 / +0.08 %, medium -0.13 / -0.19 %, fine -0.16 / -0.12 % [run] | fine +0.08 / +0.14 % [claimed] |
| (c) Runs inside the real driver | yes, with default Newton controls [run] | never run there; its own loop only |
| (c) Whole Hertz load in one increment | small deformation: converges, 16 iterations coarse, 19 medium [run] | large deformation, coarse: an element inverts, the run stops [run] |
| (d) Tangent against differences | 4e-11 to 9e-11, asymmetry 3e-16 [run] | 7e-11 and 9e-11, asymmetry 1.5e-16 [run] |
| (e) Node tied and in contact | 3e-13 to 1.5e-12 [run] | not run |
| (f) Conforming curved faces, reported nodal pressure, medium mesh, largest error | 0.55 % / 1.6 % after averaging [run] | 0.70 % / 4.4 % [run] |
| (g) CalculiX at the same stiffness | same law, so directly comparable: 0.085 % / 0.14 % of the peak pressure [run] | differs by CalculiX's own penetration, 0.4 to 0.5 % [claimed] |

Reasons, by criterion:

- **(a)** Both pass to round-off. The TET10 trap (corner nodes carry no load under uniform pressure) does not arise, because
  the stiffness kernel puts no pressure on nodes: it evaluates the gap at points of the exact overlaps of the two facets. The
  cutting is essential: without it the error is 5.7e-2 (degree 2) to 4e-4 (degree 8) [run]. One stiffness for the whole pair
  is essential as well: varied by 50 % between facets the error is 3.8e-2 [run].
- **(b)** Both are well inside any sensible gate.
- **(c), (e)** This decides it. The stiffness form is one more internal force and one more tangent term. Reactions, line
  search, force scale, cutbacks, restart and the reduction for ties work on it unchanged. The mortar form needs a changed
  right-hand side and an update of multipliers inside the Newton loop, and none of that has been run in the driver.
- **(g)** CalculiX has a finite contact stiffness too. With equal stiffness the two codes solve the same problem.
- **(h)** Friction later needs a tangential law at the same points. That is a local addition.

What the stiffness form costs, and the answer to each cost:

- It lets the sides overlap by p/K. At the default the largest overlap is 0.28 % (fine) to 0.41 % (medium) of the Hertz
  approach [run]. It is reported, never hidden.
- Point pressures on conforming curved faces are rough: up to 8.5 % and 12.8 % off on the medium ring mesh [run]. Averaged
  with the mortar proposal's modified functions the largest nodal error falls to 0.55 % and 1.6 % [run]. So the nodal average
  is what the result reports.

Not taken: the multipliers, the method of multipliers (the per-facet form diverged [claimed]), the renewal of the pairing
during a run (never run in the driver), and the "one pressure per facet" variant. That variant needs fewer iterations and is
smoother on rings, but on Hertz it is 2.4 / 3.7 % of the peak pressure away from CalculiX [run].


## Meaning: what a study with a frictionless contact means

These sentences hold for both engines.

1. The two sides may touch, press on each other and separate. They cannot pull, and no shear passes between them.
2. **Following side.** Points are placed on the following side and measured against the other side. Both engines ask the same
   function, `fea.fem.ties.choose_dependent(a, b, constrained, tie=False)`: the finer mesh, else the smaller area, else side a.
   The builders call it; they do not copy it.
3. **Gap.** `g` is the distance from a point of the following side to the other side along the other side's normal; positive
   is open, negative is overlap. Gaps and overlaps are taken as meshed. Nothing is moved at the start. A starting overlap
   therefore presses from the first increment on, in full, and is not ramped.
4. **Pressure.** `p = K * max(0, -g)`, with one K (Pa/m) for the whole contact. K is a numerical stiffness, not a property of
   the parts.
5. **What the result holds**, with the names CalculiX results already use:
   - `contact_pressure` (Pa, at following-side nodes): the weighted average defined under "The contact kernel".
   - `contact_opening` (m, same nodes, negative where the sides overlap): the same average of g.
   - Summary, per contact: `force` (N, vector on side a), `max_pressure`, `max_overlap`, `closed_area`, `max_slip`,
     `status` ("open", "closed" or "partly closed"), `stiffness`, `following` ("a" or "b"), `n_points`.
   - Nodes with no value follow the convention of `src/fea/ccx/frd.py` for `contact_pressure`.
6. **Reactions and equilibrium.** The contact force is an internal force: equal and opposite on the two sides. It is part of
   `f_int`, so a support reaction is still the residual at the held dofs, and applied loads and reactions still balance
   over the whole model. The contact force is not a reaction and is never added to the equilibrium check. A second check compares,
   for each contact, the force on the two sides. In the prototype the force sum was 1.6e-16 and the moment sum 6.9e-17,
   relative [run].

Where the engines still differ, to be said in the result notes: the default stiffness. In-house `K = 10 E / h`; CalculiX
`50 E / 1 mm`. Compare the two only with the same K given to both.


## The contact kernel

New module `src/fea/nonlinear/contact.py`. Geometry comes from `fea.fem.ties` (`_side`, `_interface`, `_pieces`,
`choose_dependent`). `_check_flat` is not used: contact may be curved.

**Points, made once, on the undeformed mesh**

1. Straighten the facets of both sides (mid-side nodes to the middle of their edges) for the cutting only.
2. Cut every following facet with every facing facet within the reach. Put a degree 4 rule on every piece.
3. At each point s: the following facet functions `Ns`, the place on the true curved facet, the weight `w` scaled by the true
   area ratio, and the closest point on the true curved facet of the other side (Newton projection), which gives `Nm` and its
   slopes `dNm`.
4. `h` = the 10 % quantile of `sqrt(4 A / sqrt(3))` over the paired following facets. `K = factor * E_soft / h`, factor 10,
   `E_soft` the smaller Young's modulus of the two bodies.

**Small deformation** (the model is `linear_elastic` or `j2_small`): the normal `n0` is fixed.

    g = n0 . (Ns xs - Nm xm)       at the start: g0
    G = row of dg/du               constant
    p = max(0, -K g)
    f = - sum_points w p G^T       added to f_int
    Kc = sum_closed w K G^T G

**Large deformation** (every finite model): the place on the other facet stays, the normal turns with it. With
`d = Ns xs - Nm xm`, `a1 = dNm_1 xm`, `a2 = dNm_2 xm`, `c = a1 x a2`:

    g = d . c / |c|
    f = - sum w p (dg/du)^T
    Kc = sum_closed w [ K (dg/du)^T (dg/du) - p d2g/du2 ]

The second derivative is written out in the prototype `proto.py`, method `kin`. It must be kept in full: the tangent is
symmetric only because nothing is dropped. The gap does not change under a rigid motion of both bodies (1.1e-15 [run]).

**Active set.** A point is closed when `-K g > 0`. There is no separate set iteration: the set is part of the Newton residual
and changes with it. No history is stored, so there is nothing to restore after a cutback.

**The first touch.** Before any point is closed, a body held only by contact has a singular tangent. In that state, and only
in it, the points whose gap lies within `3e-3 h` of the smallest gap are treated as closed **in the linear solve only** (their
stiffness, and the force that closes their gap, enter the direction). The residual never contains them, so a converged answer
is not changed by it; no artificial spring is left in the model. Measured: a band of 1e-9 m fails with a singular tangent;
bands of 1e-6 to 1e-4 m all give the same force and the same peak pressure to 7 digits [run].

**Reported nodal values.** With `Nm6 = TRI6_MODIFY @ Ns` (all integrals positive, unlike those of the plain functions):

    p_i = sum w Nm6_i p / sum w Nm6_i

over the covered points. A uniform pressure is reproduced exactly, corners included.

**Sliding: small sliding is what is built.** The partner point is fixed at the start. Error of the stress on the other side, by slide
over edge, against a model meshed in the slid position [run]:

| Slide / edge | 0.01 | 0.03 | 0.1 | 0.3 | 1.0 |
|---|---|---|---|---|---|
| Large deformation | 2.2e-4 | 1.6e-3 | 9.5e-3 | 8.5e-2 | 0.66 |
| Small deformation | 1.2e-2 | 3.6e-2 | 0.12 | 0.33 | 0.88 |

The run measures the slip (the part of `d` across the normal) at closed points after every accepted increment, over the shorter
of the edges of the two facets that meet there. Limits: **0.1 edge with a finite model (about 1 % on stress), 0.03 edge with a
small-deformation model (about 4 %)**. Above a quarter of the limit the result carries a note with the measured slip. Above the
limit the run stops with `contact_slid_too_far` and keeps the increments before it. The Hertz case slides 2e-4 to 8e-4 of an
edge [run].

**Reach.** Facets farther apart than `nl_contact_reach` are not paired. The default is one edge length of the following side,
`_Side.edge` (2 to 4 mm on the Hertz meshes, where 1 mm was enough [run]). If a point whose starting gap was above 0.9 of the reach
closes, its unpaired neighbours would pass through unseen, so the run stops with `contact_reach_too_small`.


## The driver

`solve_nonlinear(..., contact=None)` takes a `ContactSet`. With `None`, no line of the present path changes.

The interface that package A leaves and package B builds on:

    plan_contacts(mesh, study, materials, *, finite, options) -> list[ContactPlan]   # pure; raises nothing, carries problems
    ContactSet(mesh, plans)
        .evaluate(u, *, tangent, closing) -> ContactEvaluation     # u in global axes
        .report(u) -> list[dict]                                   # the summary rows of "Meaning"
        .fields(u) -> dict[str, ndarray]                           # contact_pressure, contact_opening
        .check(u) -> None                                          # slip and reach; raises by name
        .marks() -> list[dict]                                     # for the restart mark
        .free_motions(supports, reduction) -> FreeMotions          # rank test
    ContactEvaluation: force (n_dof), matrix (CSR n_dof or None), closing_force (n_dof or None), closed (bool per point)

Where it enters `_Solver`:

- `evaluate`: after `frame.to_local`, add the contact force, turned to the nodal axes, to `f_int`. Keep the contact matrix on the
  evaluation; it is released and spared together with the tangent blocks.
- `free_tangent` / `host_tangent`: add the free part; with a tie, `Tc^T Kc Tc`.
- `fixed_coupling`, `shift_coupling`: add the contact part. Without this, a prescribed displacement of a body in contact gives
  a wrong predictor.
- `solve`: subtract `closing_force` from the right-hand side when it is present.
- `accept`: call `contact.check(u)`.
- `IncrementReport`: `n_closed` and `n_changed` (points that changed state in the last iteration), so `gates.nonlinear_gates`
  shows them. Use new fields with default values.

**Increments and cutbacks.** The rules stay as they are: divergence factor 1e3, 20 iterations, cut to a quarter, line search
from iteration 2. Default controls carried all of these [run]:

| Case | Iterations per increment | Cuts |
|---|---|---|
| Hertz coarse / medium, increments 0.05 then up to 0.2, linear | 3 to 6 / 5 to 9 | 0 |
| The same, large deformation | 3 to 7 / 3 to 9 | 0 |
| Medium and fine, whole load at once, linear | 19 and 19 | 0 |
| Medium, whole load at once, large deformation | 5 to 16 | 1 (inverted element) |
| Press, hold, unload to 2 %, press again, elastic | 1 to 13 | 0 |
| The same, small plasticity | 1 to 18 | 0 |
| The same, large plasticity | 1 to 20 | 2 |
| Flat blocks, close, hold, open, close, plastic, driven by displacement | 1 to 9 | 0 |

The stiffness proposal asked for a divergence factor of 1e7. It is not needed at factor 10 and is not adopted.

**Histories.** Nothing is added. Opening and closing are functions of the displacement. The turns of the history already refresh
the predictor.

**Restart.** The stored displacement is enough: no contact state is saved. `ContactSet.marks()` (following side, K, reach,
slip limit, number of points, a hash of the point table) joins the "contacts" mark beside `tie_marks`, so a restart with another
contact set-up is refused as `restart.STUDY_MISMATCH`. The slip is measured from the undeformed mesh, so it goes on correctly.

**Arc length** is refused (`contact_arc_length`). The path has kinks where points open and close, and neither proposal ran it.

**Held only by contact.** `build_constraints(require_restraint=True)` cannot be trusted here: it counts the two sides of a contact
as one rigid piece, and its own text calls that optimistic for sliding contact. The rank test instead takes the six rigid motions of every
piece (pieces joined by shared nodes or ties, not by sliding contact) and the rows of the supports, then the same rows with the
candidate contact rows added. Measured on two blocks [run]: sides held, one zero singular value without contact and none with it;
base only held, three zeros remain with contact.

- Zeros left with contact: `contact_free_motion`, before the run, naming the body and the motions.
- Zeros only without contact: the run is allowed, with a note that the body is held by contact alone.
- The run fails, no point is closed at the last iterate, and the second case applies: `contact_lost`, with the load factor. In the
  prototype this case ends in a plain convergence failure (a pulled block; press and then pull, which fails where the load
  passes zero) [run]. Naming it is part of package A.
- Unloaded exactly to zero, the body rests where it is and the run completes [run].

A flat frictionless contact also needs supports against sliding along it. The test above finds that.


## Beside ties and constraints

- **Tie elsewhere in the model:** exact, 3e-12 [run]. The tie builder must be handed the study without its sliding contacts:
  `_refuse_sliding` would refuse it otherwise. This is done in `_tie_study`.
- **A node both tied and in contact:** allowed. The contact force on a dependent node passes through `Tc^T` like any other
  force. 3e-13 to 1.5e-12, either side following [run]. No pair is dropped and no node is taken out.
- **Contact ending at a symmetry plane or on an oblique support:** nothing special. Contact is enforced at points, so it never
  asks more of a held dof than the support allows. The mortar form would need extra care here (too many constraints on one node).
- **Same faces in two contacts, or in a tie and a contact:** refused (`contact_same_face`), because the gap would count twice.
- **Front door of the linear solver:** the matrix stays symmetric. In small deformation it stays positive definite wherever it was. In
  large deformation the term with `p d2g` can make it indefinite, as the geometric stiffness already can; the same path is used.


## On the card

- The contact itself stays on the CPU. It costs 0.02 s per evaluation on 38,000 points, 0.37 s of a 22 s medium Hertz run [run].
- The element tangent and the linear solve stay on the card. Package A adds the contact matrix on the host (gather, add,
  solve as today); that is what the timings below include.
- Package B adds it on the card: at the start, one CSR pattern is made that is the union of `k_ff` and the pattern of all candidate
  pairs. Every iteration writes the element values and the contact values into it. The pattern never changes, so the solver keeps
  its symbolic analysis while the active set moves. The candidate pattern adds 14 % (coarse) and 10 % (medium) to the entries
  of the tangent at most [run].
- With a tie the reduced matrix is made on the host, as it is today.
- Measured with host assembly: Hertz medium (133,035 dofs) about 1.2 s per iteration, fine 3.8 s [run].


## The study adapter

A study asks for in-house contact with `solver.extra`:

| Key | Default | Meaning |
|---|---|---|
| `nl_contact_method` | none | `"stiffness"` turns in-house contact on. Any other value is an error |
| `nl_contact_following` | `"auto"` | `"a"`, `"b"` or `"auto"` (the shared rule) |
| `nl_contact_stiffness` | none | K in Pa/m; replaces the factor |
| `nl_contact_stiffness_factor` | 10 | K = factor * E_soft / h |
| `nl_contact_reach` | one edge | largest starting gap that is paired, m |
| `nl_contact_slip_limit` | 0.1 / 0.03 | largest slide over edge; may be lowered, and raised only up to 0.3 with a note |

- **Without `nl_contact_method` nothing moves.** The adapter keeps its present sentence ("contact 0 is frictionless: the in-house
  nonlinear solver has no contact"), which existing tests pin, and `auto` goes on to CalculiX. The other keys without it are
  an error, as with the tie keys.
- With it, `auto` picks the in-house solver, because that is the first entry of its row; an explicit `backend: ccx` still wins.
- Accepted: `nonlinear_static`, and `quasi_static` with the implicit scheme; all materials and models of the driver; any number of frictionless
  contacts; ties beside them; all loads and supports the driver takes; restart; load histories.
- **One answer.** `supported(...)`, the plan and the run all use `plan_contacts`. `supported` with a mesh also runs the free-motion
  test, so preflight says no to exactly what the run would refuse. Without a mesh it judges the options and the kinds only.
- `_Run.hold` calls `build_constraints(..., require_restraint=False)` when a sliding contact is active and uses the rank test above.
- `contact_notes` must stop counting sliding contacts as bonded contacts on shared nodes.
- Result notes: following side, K, largest overlap also as a share of the largest displacement, largest slip over edge, the default
  stiffness difference to CalculiX, and "held by contact alone" where it applies.


## Refusals by name

All raise `NotSupportedError` unless noted. Every one comes from `plan_contacts` or `ContactSet`, so the capability answer and
the run agree.

| Code | When | Hint |
|---|---|---|
| `contact_friction` | kind `frictional` | run it on CalculiX (`backend: ccx`), or use `frictionless` if friction does not matter |
| `contact_general` | `general_contact` given | name the pairs as contacts |
| `contact_self` | both sides on one body, not one face | run it on CalculiX if it takes the pair; else split the body |
| `contact_same_face` (InputError) | a face on both sides, or in two contacts | give each face to one contact |
| `contact_rigid_wall` | rigid wall given | model the wall as a stiff body with a contact |
| `contact_linear_study` | contact in a static, modal, buckling or thermal study | use `nonlinear_static` |
| `contact_arc_length` | contact with arc length | load control, or drive by displacement |
| `contact_shared_nodes` (InputError) | the sides share nodes | mesh with `conformal_interfaces: false` |
| `contact_no_facing_area` (InputError) | nothing within the reach | check the faces, or raise `nl_contact_reach` |
| `contact_free_motion` (InputError) | a rigid motion is free even with contact closed | add the supports named in the message |
| `contact_lost` (ConvergenceError) | a body held by contact alone loses it | reduce the opening load, or add a support |
| `contact_slid_too_far` (SolverError) | slip above the limit | run it on CalculiX; or remesh the slid position |
| `contact_reach_too_small` (SolverError) | points at the edge of the reach closed | raise `nl_contact_reach` |
| `contact_option` (InputError) | an unknown value or an idle key | the accepted values |

A friction value on a `frictionless` contact is ignored with a note, as on CalculiX. `general_contact` and `rigid_walls` are caught by
`added_inputs` today, only for the event types that allow them; keep that and give the codes above when it is the only problem.


## The benchmark: Hertz, ball on flat

**Closed form** (`fea.verify.analytic.hertz_sphere`): `a = (3 F R / (4 E*))^(1/3)` = 1.4814 mm,
`p0 = 3 F / (2 pi a^2)` = 2176.1 MPa. Assumptions: small strain, linear elastic, no friction, half-spaces, a << R. Hence the model
runs with small deformation. With large deformation the stress at the centre is 0.5 to 1.1 % lower [run]; that is the finite
strain, not a contact error, and it is not gated against Hertz.

**Model:** the existing case `hertz_sphere_flat`: a quarter of the lower half of a 50 mm ball and of a 25 mm block, 10 kN on the
full ball. Frictionless supports only on flat faces (`ball_sym_x/y`, `block_sym_x/y`, `block_bottom`), which exist; the ball surface
has no support, so the refusal of curved faces is not met. The ball is held vertically by contact alone.

Results at the default stiffness, small deformation, whole load in one or several increments (the same answer) [run]:

| Mesh (point size) | dofs | Stress at centre, ball / block | Radius from moment | Radius from closed area | Overlap / approach | Time, one increment |
|---|---|---|---|---|---|---|
| coarse (a/4) | 36,228 | +0.34 / +0.08 % | +0.39 % [claimed] | -0.91 % | not listed | 4 s |
| medium (a/8) | 133,035 | -0.13 / -0.19 % | +0.24 % | -0.66 % | 0.41 % | 22 s |
| fine (a/12) | 356,475 | -0.16 / -0.12 % | +0.18 % | -0.28 % | 0.28 % | 72 s |

Read these honestly: the stress error does not go on falling after the medium mesh. It meets a floor of 0.1 to 0.2 % set by the contact
stiffness and the finite block; at factor 50 the fine mesh gives +0.03 / +0.07 % [claimed]. The radius falls steadily.

**Gates**

| Quantity | Mesh | Gate | Reason |
|---|---|---|---|
| `szz` at the contact, both bodies | the case's own | 5 % warn, 10 % fail (as today) | shared with CalculiX; not changed |
| `szz`, both bodies | medium, test | 1 % | five times the measured error, below any change of method |
| Radius from the second moment of the pressure, `sqrt(5/2 * sum(F r^2)/sum F)` | medium, test | 1 % | smooth in the mesh; a closed area moves in steps of whole pieces |
| Contact force against F/4 | all | 1e-6 | equilibrium of a converged run; 7e-16 to 1.4e-7 measured, by how far the last iteration went below the tolerance |
| Bottom reaction | all | 0.1 % (as today) | equilibrium |
| Approach | none | reported only | 1.3 to 1.4 % below Hertz [run]: the block is not a half-space |

**CalculiX on the same mesh:** give both engines the same K, `1.05e16 Pa/m`, and the same following side. CalculiX 2.24 was run
afresh for this decision, 147 s. Within 0.8 a: stress differs by at most 0.085 % (ball) and 0.14 % (block) of p0; displacements by
at most 0.17 % of the largest; the ball top by 5e-6 [run]. Gate: 0.5 % of p0 for the stress and 0.5 % for the displacement. The gate cannot be tighter:
the two codes place their points differently, and CalculiX converges to its own, looser force tolerance. Do **not** use a very
large CalculiX stiffness as a reference: factor 500 gave a wrong answer with its force check passing [claimed].


## Work packages

Package A first. Package B is built by another agent on the interface of "The driver" above. If A must change a name or
signature there, it changes this file's interface block by saying so in its report, and B follows the code.

### Package A: kernel and driver

Files:
- new `src/fea/nonlinear/contact.py` (points, both kinematics, reports, slip, reach, rank test, `plan_contacts`)
- `src/fea/nonlinear/driver.py` (keyword `contact`, the hooks, `n_closed`, `n_changed`, `contact_lost`)
- `src/fea/nonlinear/__init__.py` (the sentence that says contact cannot be done)
- `src/fea/fem/ties.py` only if a private helper needs a public name; no change in behaviour
- new `tests/nonlinear/contact_cases.py` (helpers, no tests)

Tests and their gates (none shares code with the kernel in its reference):
1. `tests/nonlinear/test_contact_patch.py`: uniform pressure across non-matching blocks, flat and tilted, each side following, both kinematics.
   Reference: `sigma = -P n n`, by hand. Gate 1e-9 of P in every element; the prototype gives 5e-12.
2. The same file: the nodal pressure equals P at every following node, corner nodes included. Gate 1e-9. This is the TET10 trap.
3. The same file: a small block on a large one, each side following: force equals P A by hand, gate 1e-9.
4. `tests/nonlinear/test_contact_tangent.py`: tangent against central differences of the residual away from a set change, both
   kinematics (1e-7); symmetry (1e-13); no force and no torque in total (1e-13); no gap change under a rigid motion (1e-12).
5. `tests/nonlinear/test_contact_driver.py`: a gap closed by displacement with nu = 0. Reference by hand: springs in series,
   `p = (push - gap) / (2 L / E + 1 / K)`, gate 1e-9. A gap closed by force on a body held only by contact: `sigma = -P`, 1e-9.
6. The same file: close, hold, open, close with plasticity, displacement driven. Reference by hand for nu = 0 and one axis; gate 1e-6.
   The set must change in the iterations where it opens and be empty while it is open.
7. The same file: rings pressed from the bore. Reference: Lame (`tie_curved_cases.lame`). Bore displacement 0.5 %, nodal contact pressure 3 %,
   medium mesh.
8. The same file: iterations. Once the set no longer changes, the residual falls at least as the power 1.5 (a quadratic law seen
   through round-off).
9. `tests/nonlinear/test_contact_refusals.py`: free motion, lost contact (pulled from the start; pressed and then pulled), slip,
   reach. Reference: the count of zero motions by hand (three for a block on a flat contact with no side support).
10. The existing files `test_driver.py`, `test_load_history.py`, `test_tie_reduction.py` pass unchanged: without a contact the results are
   bit for bit the same.

Gate of the package: all of the above, plus ruff, plus Hertz coarse run by hand with both default increments.

### Package B: study, restart, card, benchmark

Files:
- `src/fea/nonlinear/study.py` (option, `_contact_problems`, `_tie_study`, `hold`, `contact_notes`, `marks`, `result`, checks)
- `src/fea/nonlinear/extras.py` (the `nl_contact_` keys)
- `src/fea/nonlinear/restart.py` (contact marks in the "contacts" group)
- `src/fea/nonlinear/gpu_element.py`, `src/fea/nonlinear/assembly.py` (the union pattern on the card)
- `src/fea/nonlinear/driver.py` (only `free_tangent`, to use it)

Tests and gates:
1. `tests/nonlinear/test_contact_study.py`: without the option a sliding contact is refused in today's words; with it the study
   runs; `supported()` and the run give the same code for every row of "Refusals by name". Reference: the table.
2. The same file: a tie beside a contact and a node tied and in contact, uniform stress by hand, 1e-9.
3. The same file: the result fields and summary against a hand computation on two blocks; the check of the forces on the two sides.
4. `tests/nonlinear/test_contact_restart.py`: a stopped history goes on and ends where the unbroken run ends (1e-8 of the largest
   displacement); a changed stiffness or side is refused. Reference: the unbroken run and hand values at the end.
5. `tests/nonlinear/test_contact_hertz.py`: medium mesh against the closed form, 1 % on stress and radius. The mesh comes from the
   case's own recipe, the one all numbers above were measured on, so the test needs the mesher and is skipped without it.
6. `tests/nonlinear/test_contact_ccx.py`: Hertz coarse against CalculiX at equal K; gates above. Skipped without the executable, like the others.
7. `tests/nonlinear/test_contact_card.py`: the tangent put together on the card equals the host one (1e-14 of its largest entry), and
   the coarse Hertz answers agree (1e-8). Skipped without a card.
8. The existing `test_study_adapter.py`, `test_tie_study.py` and `test_restart.py` pass unchanged.

Gate of the package: all of the above, ruff, and the benchmark case run once through the study path with the option set.


## Risks and what is not settled

- **Not run by anyone:** the union pattern on the card, restart with contact, more than one contact in a model, contact beside follower
  pressure or thermal strain, mixed materials (the choice of `E_soft`), contact on oblique supports, and the automatic
  `contact_lost` message, the reach check with its 0.9, and the slip limits as a stop in a run. The rank test was tried only as a small script on two blocks.
- **Slip over which edge.** The table was measured with equal edges on both sides. For unequal ones the shorter edge is a cautious
  guess, not a measured rule. Package A should measure one case with a 3 to 1 ratio.
- **Straight-sided facets on conforming curved faces** give gaps far larger than p/K: on the ring the bore displacement is 27 % wrong [run].
  The meshes of this project have curved mid-side nodes, so this should not occur, but nothing prevents it. Package A
  should report the roughness (rms of point pressure against the nodal average, over the mean) and note it above 0.25. That number is a proposal: the
  good medium rings lie near 0.03 and the bad one near 6 [run]; Hertz was not measured.
- **Coarse conforming curved faces:** 11 % on nodal pressure on the coarsest ring with the outer side following [run]. The displacement is good
  (0.4 %). Users should be told to look at the mesh there; the shared side rule picks the finer side, which was the
  worse one here.
- **Stiffness factor.** 10 is chosen for robust iterations and small overlap. Factor 50 takes more iterations (29 to 33 [claimed]) and made
  the medium ring rougher: 63 % on point pressure [run]. A thin or very soft body may want another value; the overlap in
  the result shows it.
- **Small deformation with sliding:** the 0.03 limit still allows about 4 % on stress. That is a property of small-deformation theory and
  not of the pairing alone. If a tighter default is wanted, 0.01 gives about 1 %.
- **Friction next:** the points, the pairing and the matrix path carry over. New are a stored tangential slip per point (hence
  contact state in restart and cutbacks) and an unsymmetric tangent, which the present solver path does not take. Large sliding needs
  the renewal of the pairing, for which the mortar proposal has numbers: within 1.2 % [claimed].


## Patch for the owners of other folders

None of this is edited by the two packages.

1. `src/fea/studies/run.py`
   - `_inhouse_cell`, nonlinear static: no change is needed for routing. It asks `fea.nonlinear.study.supported`, and `inhouse` comes first in
     `AUTO_BACKEND`, so a study with `nl_contact_method` is taken and one without still goes to CalculiX. Better: pass on the adapter's
     own code and hint in place of the general `nonlinear_study_not_supported`.
   - Quasi-static with the implicit scheme: `_explicit_cell` answers `implicit_scheme_not_supported` before the nonlinear adapter is
     asked. Until that is changed, an event with contact runs in-house only through `run_nonlinear_study`.
   - `_linear_contact_hint`: say that a `nonlinear_static` study with a frictionless contact runs on CalculiX, or in-house
     with `solver.extra["nl_contact_method"] = "stiffness"`.
2. `src/fea/studies/assumptions.py`, entry `penalty_contact`: the sentence is right for both engines (both use a finite stiffness). Add the in-house option,
   and mention friction only when the study has a frictional contact.
3. `src/fea/studies/preflight.py`, the contact messages (about lines 2566 to 2770): they say contact runs on CalculiX. Ask
   `supported` when the option is set.
4. `src/fea/verify/cases/hertz_sphere_flat.py`: keep the case and its targets. Add a second in-house run of it with
   `nl_contact_method = "stiffness"` and without `needs_ccx`. Do not switch the present one: it is the CalculiX reference.
5. The contract's docs, `src/fea/core/study.py`, `Contact`: state the sentences of "Meaning", numbers 1 to 4, and which kinds each engine takes.
6. `src/fea/studies/gates.py`: show `n_closed`, `n_changed`, the largest overlap and the largest slip when a contact is present.


## Amendments

Written by the critic. Where an entry differs from the text above, the entry holds. "[crit]" marks a number measured for these
entries with the prototype `proto.py` (copied) inside the real driver, or with small scripts beside it. No code of the repository was changed.
The choice of the stiffness kernel stands. Repeated and confirmed [crit]: the linear patch test flat and tilted, either side following
(5e-13 to 3.3e-12; the tilted one runs through the rotated nodal axes of oblique supports), a node tied and in contact (6e-13 to 1.5e-12),
the Hertz closed form derived anew (a = 1.48125 mm, p0 = 2176.13 MPa, a/R = 0.030, block 16.9 a), the Hertz stresses with the ball following.

### 2026-12-25, 1: the help for the first touch is switched by a rank test, not by "no point is closed"

**Changes.** In "The first touch": replace the condition. `ContactSet` holds, for every piece, the six rigid motions, the matrix `S` of the
supports on them and the gap rows `R` of the points on them. In an evaluation with tangent the help is on only when supports and the points
closed now leave a motion free (smallest eigenvalue of `S + R_closed^T R_closed` below 1e-8 of the largest). Then every contact without a
closed point gets its band of `3e-3 h` above its own smallest gap; if a motion is still free, the contacts with closed points get one too. When the
supports alone hold every piece the test is skipped and the help is never on. `closing=` of `ContactSet.evaluate` allows the help, it does not force it.

**Why.** (a) With a gap that opens again between two bodies that are held, no point is closed, and the help as written pulls the gap shut in every
iteration: Newton never converges. (b) With several contacts one closed contact switches the help off for all others.

**Evidence** [crit].

| Case | As designed | Rank rule |
|---|---|---|
| Close, hold, open, close; top driven by displacement | fails at 0.683 (20 iterations, cut to the minimum) | 1 to 2 iterations, help never on |
| Three blocks stacked, one of the two gaps 1e-5 m | singular tangent, stops | 1e-12 of P, help on once |
| Hertz coarse and medium (block following) | same iterations | same iterations and stress, help on once |

The proposal's history runs hid (a): they drove the blocks by displacement with the help switched off (`close_tol=None`).

### 2026-12-25, 2: the divergence test does not apply in an attempt that used the help

**Changes.** In "Increments and cutbacks": the factor stays 1e3, but from the evaluation in which the help was on until the end of that attempt the test
`rel > divergence_factor * max(1, residuals[0])` is left out (a residual that is not finite still ends the attempt, and so does `max_iterations`).

**Why.** Closing a gap is a move that does not get smaller with the load. The overlap it leaves on the other side of a tilted body is
measured against a load that shrinks with every cut, so cutting makes the ratio no better.

**Evidence** [crit]. A block held only by the contact, lying at an angle: 0.001 rad runs; 0.003, 0.01 and 0.03 rad fail at every size of
increment (relative residual 1.7e3, 1.2e4, 8.8e4 after the first solve). Without the test all three converge in 3 to 4 iterations with no cut. The statement
"the divergence factor of 1e7 is not needed" is right for Hertz only.

### 2026-12-25, 3: the shared rule makes the block follow on Hertz; all numbers above have the ball following

**Changes.** The Hertz tests use `nl_contact_following = "auto"` and the default reach, and the numbers of this table. The comparison by force uses the
force vector, not the sum of `w p`.

**Evidence** [crit]. `choose_dependent` answers ("b", "finer mesh") on all three meshes: the mean facet of the block is smaller, because the ball
is coarse far from the contact. With the block following, default K and default reach (2.05 / 1.29 mm), small deformation:

| Mesh | Stress at centre, ball / block | Radius from moment | Nodal pressure at centre | Iterations, whole load at once |
|---|---|---|---|---|
| coarse | +0.54 / +0.10 % | +0.33 % | -1.6 % | 18, no cut |
| medium | -0.04 / -0.16 % | +0.24 % | -0.6 % | 20, one cut |

The gates (1 % on stress and radius, medium) hold for either side. Two corrections:
- "Contact force against F/4, 1e-6": with the block following, the normals are those of the ball, and `sum w p` is 1.8e-4 above F/4. The **vertical component**
  of the force vector is right to 4e-15. The gate is for that component. The force also has in-plane parts of 28 N, carried by the symmetry planes.
- The nodal pressure is up to 1.4 % (medium) and 2.7 % (coarse) off inside 0.7 a: the average smooths a curved field. It is not gated against Hertz.

`h`, and with it K, depends a little on the reach (coarse, ball following: 0.342 to 0.361 mm for a reach of 0.25 to 4.3 mm), so K belongs in the summary as
designed. Roughness on Hertz: 0.08 coarse, 0.04 medium; the proposed note above 0.25 stays silent there.

### 2026-12-25, 4: large deformation: patch gates and the meaning of the reported pressure

**Changes.** The weights are areas of the undeformed surface, so the `p` of the law is a force per **undeformed** area. The result reports the true pressure:
`p_i = sum w Nm6_i p / sum w j Nm6_i` with `j` the present area over the first area of the following facet at the point (1 in small deformation). `max_pressure`
is taken from it. Patch tests with a finite model use a follower pressure; or, with a dead load, the reference is `-P A0/A`, not `-P`.

**Evidence** [crit], model `svk`, P = 100 MPa: dead load, stress 3.0e-4 of P from `-P`; follower load, stress 9e-13, but `p` of the law 3.0e-4 above P (3.0e-3
at 1 GPa). Tests 1 and 2 of package A cannot hold 1e-9 as written. The proposal's patch run for large deformation used the finite contact with the
**linear** element model, which hides this.

### 2026-12-25, 5: slip limits

**Changes.** Default limit 0.03 of the shorter edge for **both** kinematics (not 0.1 for finite models). Above 0.01 the result carries a check with status "warn"
that names the measured slip. The option may still raise the limit to 0.3.

**Evidence** [crit]. Largest stress error on the lower block over P, small block sliding on a large one:

| Edges lower / upper | Following | Large, 0.03 | Large, 0.1 | Small, 0.03 | Small, 0.1 |
|---|---|---|---|---|---|
| 3.33 / 3.33 mm | small block | 1.0e-3 | 1.1e-2 | 3.5e-2 | 0.12 |
| 3.33 / 3.33 mm | large block | 1.7e-2 | 6.1e-2 | 3.5e-2 | 0.12 |
| 3.33 / 1.11 mm | small block | 1.6e-4 | 1.7e-3 | 1.1e-2 | 3.7e-2 |
| 1.11 / 3.33 mm | large block | 1.0e-2 | 3.5e-2 | 2.1e-2 | 7.0e-2 |

"0.1 edge, about 1 %" holds only when the body that slides follows. In the last row the shared rule picks the large block because it is finer. Slip over the
**shorter** edge is a safe measure: no 3 to 1 case is worse than equal edges. The open question on unequal meshes is answered.

### 2026-12-25, 6: the free-motion test before the run

**Changes.** (a) The rows of the supports alone come from `build_constraints` on the study **without its sliding contacts**; its `free_motions` name body and
motion already. (b) For the rows with contact the limit is 1e-3 (rms of the unit normal motion, rotations scaled by the size of the piece), not round-off. (c) The
test says what is certainly free. A contact that can hold a motion only through points that never close passes it. `contact_lost` covers that case.

**Evidence** [crit]. Concentric rings, curved facets: the turn about the axis, which nothing resists, has the singular value 2.6e-6 to 8.2e-5
relative; the smallest true one is 4.4e-2. A limit at round-off would call a shaft in a bore held. With straight-sided facets the same turn has 2e-2 to 4e-2 and cannot be told apart. On
Hertz `build_constraints` gives 0 free motions with the contact in the study and "body 1: translation along z" without it, so `_restraint_check` would
state that the supports hold every motion. With contact, `hold` must hand over the map built without the sliding contacts.

### 2026-12-25, 7: ties beside a contact: do not take contacts out of the study for the tie builder

**Changes.** Not "handed the study without its sliding contacts". `src/fea/fem/ties.py` (package A) gets a keyword `sliding_elsewhere: bool = False` on `unsupported` and
`build_tied_constraints`. When true, `_refuse_sliding` is skipped (`plan_ties` leaves other kinds out already), and `build_constraints`, `compose` and
`_refuse_uneven_gaps` get the study without the sliding contacts. The default keeps today's answers. `_tie_study` stays as it is.

**Evidence** [crit]. With the frictionless contact 0 taken out, the bonded contact 1 is reported as contact 0. That number goes into the messages, the summary and the
restart mark (`tie_marks`, key "contact").

### 2026-12-25, 8: where the contact enters the driver, corrected against the code

- `free_tangent` and `host_tangent` stay unchanged. They take `blocks`, not an evaluation; `_asymmetry` (driver.py line 517) calls `host_tangent` with blocks that no
  evaluation belongs to, and `test_tie_reduction.py` line 225 calls `free_tangent(ev.blocks)`. The contact is added in `solve`, right after `a = self.free_tangent(ev.blocks)`.
- The contact matrix, the closing force and the set need a field on `Evaluation`, which is in `src/fea/nonlinear/kernels.py` (new field `contact`, default `None`): that file joins
  package A. `leave_gpu` must carry the field over: `DeviceEvaluation.to_host` builds a new `Evaluation` and drops what it does not name, and the next predictor would
  then have no contact stiffness.
- `check(u)` is called in `run` **before** `accept`, not in it: `accept` first makes `u` the state, and the state kept would be the one that is refused.
- `contact_slid_too_far`, `contact_reach_too_small` and `contact_lost` are `ConvergenceError` (a `SolverError`) made as in `_give_up`, with `partial`. `run_nonlinear_study`
  keeps the converged increments for `ConvergenceError` only; a plain `SolverError` would lose them.
- `solve_nonlinear` refuses contact with arc length itself. `solve` with `shift` finds the diagonal in the pattern of `k_ff`, which is wrong for the joined pattern; only arc length uses it.
- `n_closed` and `n_changed` in `IncrementReport` do not reach the gates: `IncrementRecord` drops unknown fields (checked). They stay in `summary["increment_history"]`. Showing them is the
  work of the owner of `gates.py`.

### 2026-12-25, 9: one fixed pattern from the start, on the host and on the card, in package A

**Changes.** `ContactSet` makes one CSR pattern, the union of the tangent on the unknowns and of all candidate pairs (through `Tc` with a tie), and the places of both parts
in it. `solve` fills it on the host, or on the card from the CuPy matrix that `DeviceBlocks.matrix(self.k_ff)` returns today. **`gpu_element.py` and `assembly.py` need no change** and leave package B;
`driver.py` leaves package B with them.

**Why.** SciPy's sum of two sparse matrices drops zeros, so adding a contact matrix gives another pattern whenever the set changes, and `SessionSolve` then starts its analysis again.

**Evidence** [crit], Hertz with the block following, first increment 0.05, answers equal to 2e-16:

| Mesh | Sum of matrices | Fixed pattern, host | Fixed pattern, card |
|---|---|---|---|
| coarse, 52 solves | 24.6 s, analysis kept 20 times | 12.3 s, 51 times | 7.4 s, 51 times |
| medium, 86 solves | 139 s, 21 times | 69 s, 85 times | 62 s, 85 times |

Union over tangent: 11.4 % and 7.4 % more entries. Other work ran on the machine, so the times are rough; the counts are not.

### 2026-12-25, 10: study adapter, options, restart

- `tests/nonlinear/test_nonlinear_extras.py` pins the exact set of `nl_` keys. Package B adds the new keys there (one set, as the ties did) and changes nothing else in it. Another test in it demands that
  giving every default changes nothing: a contact key **at its default** without `nl_contact_method` is not an error; any other value is.
- One option has one default in the table: `nl_contact_slip_limit` and `nl_contact_reach` get `None` with a text that has "Not given:". Texts are 21 to 259 characters and end with a full stop.
- `plan_study` must take the `nl_contact_` keys out before the loop that reads `NewtonControls` fields, as it does for `nl_tie_`.
- An event builds its supports in `Timeline.hold`. `timeline.py` needs no change: hand it a `build_tied` function also when only a contact is active; it then builds with `require_restraint=False`.
- The refusals keep their codes through a field on `Plan` beside `tie_error`, used by `_refusal` when it is the only problem.
- The hash of the point table in `marks()` is taken from rounded values, like `TIE_WEIGHT_STEP`; the last digits differ between machines.
- Restart with the contact closed works on the displacement alone [crit]: Hertz coarse stopped at 0.35 and continued ends 1.6e-16 from the unbroken run.
- Thermal strain beside a contact works [crit]: two blocks heated between fixed ends with a gap, 1.2e-12 of the hand value.

### 2026-12-25, 11: the comparison with CalculiX

The product's CalculiX path ran on the coarse mesh with no options set: 152 s, 10 increments, last one right. Its side is "b" and its K is 1.05e16 Pa/m, so the in-house run needs only
`nl_contact_stiffness = 1.05e16`; side and mesh agree by the shared rule.

| In-house against that run | Stress, r < 0.8 a, ball / block, of p0 | Displacement |
|---|---|---|
| same K, block following | 0.16 / 0.13 % | 0.17 % |
| default K, block following | 0.25 / 0.46 % | 0.23 % |

The gates (0.5 % and 0.5 %) hold at equal K. **Compare the last step only.** CalculiX's first two increments are false solutions, read from its own files: at load factors 0.05 and 0.10 the ball has moved
0.94 and 0.72 mm (0.014 mm at 0.15), and the largest contact pressure is 107 and 66 GPa (Hertz at 0.05: 0.80 GPa). At 0.05 the pair force has 35 kN in the plane beside the right 125 N across it. From 0.15 on the pressures
are right (1.17 GPa). The run marks all ten as converged and its checks pass. `summary["contact"]["max_pressure"]` (49 p0) must not be used, and a history with plasticity must not be compared with CalculiX on this case.

### 2026-12-25, 12: tangent test

The gate 1e-7 holds with 3 and with 40 points closed, flat and tilted, both kinematics: 1e-13 to 5e-9 [crit]. The step must keep the set: a step that changes it gives errors of 0.05 to 6, because the
tangent jumps while the force does not. The test asserts that both sides of the difference have the same set.

### 2026-12-25, 13: the two packages, corrected

No file is in both lists and none is outside the folders of this stream. Files that others have open in the working tree now (`src/fea/ccx`, `tests/ccx`) are in neither.

**Package A files:** `src/fea/nonlinear/contact.py` (new), `driver.py`, `kernels.py` (one field), `__init__.py`; `src/fea/fem/ties.py` (one keyword); `tests/nonlinear/contact_cases.py` (new).
A new tests: `test_contact_patch.py`, `test_contact_tangent.py`, `test_contact_driver.py`, `test_contact_refusals.py`, `test_contact_card.py` (moved here: the joined tangent on the card against the host on small blocks,
`element_device="gpu"`, 1e-14; same answers, 1e-8; the analysis is made once in a run whose set changes). Add to `test_contact_driver.py`: a gap that opens again between held bodies, three stacked blocks
with one gap, a block lying at 0.01 rad. Tests of `tests/nonlinear` cannot import `tests/fem/tie_curved_cases.py` by name (see `tie_nl_cases.py`): the rings and Lame's solution go into `contact_cases.py`.
A existing tests, unchanged: `test_driver.py`, `test_load_history.py`, `test_tie_reduction.py`, `test_gpu_element.py`, `test_arc_length.py`, `tests/fem/test_ties_build.py`.

**Package B files:** `src/fea/nonlinear/study.py`, `extras.py`, `restart.py`; `tests/nonlinear/test_nonlinear_extras.py` (the pinned set only).
B new tests: `test_contact_study.py` (with a sliding contact listed **before** a bonded one), `test_contact_restart.py`, `test_contact_hertz.py` (also coarse on the card against the CPU, 1e-8), `test_contact_ccx.py`.
B existing tests, unchanged: `test_study_adapter.py`, `test_tie_study.py`, `test_restart.py`, `test_history_study.py`, `test_history_restart.py`.

B can be built on what A leaves: it needs `plan_contacts`, `ContactSet`, the keyword `contact` of `solve_nonlinear` and the keyword of the tie builder.

### 2026-12-25, still open

- Not run: the messages `contact_lost`, `contact_reach_too_small` and `contact_slid_too_far` as stops, mixed materials, a tied model on the fixed pattern, plasticity with the rank rule, follower pressure on a face that
  is itself in contact, a contact face with a prescribed displacement on nodes at its edge.
- The rank rule was tried with one piece per body. Bodies joined by ties need the pieces that `compose` finds.
- Why CalculiX's first two increments are wrong on Hertz was not looked into. It belongs to the owner of `src/fea/ccx`: these steps are stored as converged results and nothing warns.

## As built: packages A and B, the review and the repair

Built on 2026-12-25 by ten agents: two proposals (exact surface contact with multipliers; this stiffness kernel), the judge who
wrote the design above, the critic who wrote the amendments, builder A (kernel and driver), builder B (study, restart, card,
benchmark), one reviewer that could not edit and that used meshes and scripts of its own, and one repair. Beside them ran the
`*TIE` card of the CalculiX path and a second look at the repair of the load-history batch; their sections are in
`stream-1-tie-design.md` and `stream-1-load-history-design.md`. Where this section and the text above disagree, this section
says what the code does.

Whole suite after this batch: 10612 passed, 5 failed, 5 skipped, 1 xfailed in 589 s (10336 passed before this batch). Four failures are the old ones in the platform stream's folders (two in tests/core/test_units_one_number.py, tests/interfaces/test_cli_fields.py, tests/interfaces/test_engine_stop.py), fixed on that stream's branch. The fifth is one case of tests/commands/test_mesh_jobs.py in which the fTetWild process crashed (access violation); it passed alone in two of three runs, and this batch touched no code of the mesher.

### What exists now

- `src/fea/nonlinear/contact.py` (new): `ContactOptions`, `plan_contacts`, `ContactPlan`, `ContactSet` (`evaluate`, `gap`,
  `pressure`, `fields`, `report`, `check`, `marks`, `free_motions`, `link`, `lost`), `ContactEvaluation`, `FreeMotions`,
  `ContactLink`, `arc_length_refusal`; constants `SLIP_LIMIT` 0.03, `SLIP_WARN` 0.01, `SLIP_LIMIT_MAX` 0.3,
  `STIFFNESS_FACTOR` 10, `REACH_SHARE` 0.9.
- `src/fea/nonlinear/driver.py`: `solve_nonlinear(..., contact=None)`. The contact force joins the internal force and its
  stiffness joins the tangent in one sparsity pattern made once per run, on the host or on the card. `IncrementReport` has
  `n_closed` and `n_changed`. `src/fea/nonlinear/kernels.py`: one new field, `Evaluation.contact`.
- `src/fea/nonlinear/study.py`: a study asks for it with `solver.extra["nl_contact_method"] = "stiffness"`. Further keys:
  `nl_contact_following`, `nl_contact_stiffness`, `nl_contact_stiffness_factor`, `nl_contact_reach`, `nl_contact_slip_limit`.
  New `refusal(study, *, mesh=None, materials=None, controls=None)`, which gives the error that `supported` only names.
  Without the method key a study with a contact that can open or slide is answered as before and goes to CalculiX.
- Results: node fields `contact_pressure` and `contact_opening` (NaN where there is no value), `summary["contact"]`,
  `summary["contact_units"]`, `summary["contact_history"]` for events, and the checks `contact_force_balance` (fails above
  1e-9), `contact_slip` (warns above 0.01 of an edge) and `contact_roughness` (warns above 0.25).
- Restart: how each contact was set up is part of the mark `contacts`; another stiffness, side, reach or slip limit is refused
  as `restart_study_mismatch`.
- `src/fea/fem/ties.py`: `unsupported` and `build_tied_constraints` take `sliding_elsewhere=False`; with `True` the contacts
  that are not bonded are left out in place of refused, and the bonded ones keep their numbers.
- Refused by code, with a hint: `contact_friction`, `contact_general`, `contact_self`, `contact_same_face`,
  `contact_rigid_wall`, `contact_linear_study`, `contact_arc_length`, `contact_shared_nodes`, `contact_no_facing_area`,
  `contact_free_motion`, `contact_option`, `contact_kinematics`. Stops of a run, with the converged increments kept:
  `contact_lost`, `contact_slid_too_far`, `contact_reach_too_small`.
- A run without a contact is bit for bit what it was: four driver runs and four studies (elastic, plastic, with a tie, with a
  history) were recorded with commit ebd22b1 before any edit and are compared by hash (`contact_records.json`,
  `contact_study_records.json`); the reviewer repeated it on four studies of its own.

### Measured

Hertz, ball on flat (R = 50 mm, 10 kN, a = 1.48125 mm, p0 = 2176.1 MPa), only the method key set, after the repair:

| Mesh | Stress at the first point of contact, ball / block, off -p0 | Radius from the second moment | Run on the card |
|---|---|---|---|
| coarse | +0.54 % / +0.10 % | +0.33 % | 10 increments, 9 s |
| medium (the gated test, 1 %) | -0.045 % / -0.161 % | +0.236 % | 14 increments, 86 iterations, no cutback, 52 to 63 s |

- The vertical contact force is F/4 to 1.6e-15 and the bottom reaction to 2.2e-16. With the block following the force also
  has about 28 N in the plane, of 2500 N across it. The reviewer derived it by hand: pi p0 a^3 / (16 R) = 27.8 N is the
  horizontal part of the Hertz pressure on the fixed normals of small deformation, an effect of order a/R and not an error.
- Against the product's CalculiX path at one stiffness (1.05e16 Pa/m), coarse mesh, last step only: stress 0.159 % (ball) and
  0.131 % (block) of p0 inside 0.8 a, displacement 0.169 % of the largest; gates 0.5 %. The reviewer got 0.164 %, 0.102 % and
  0.170 % on a mesh of its own.
- Card against processor on coarse Hertz: displacement 3.1e-16, stress 1.8e-14, contact pressure 1.8e-14 at most; gate 1e-8.
- Times, reviewer's mesh of 46,691 unknowns: in-house on the card 17.5 s and 20.2 s; in-house on the processor 289 s, of which
  276 s are 70 MUMPS solves; CalculiX 209 s. On the reviewer's finer mesh (71,622 unknowns) in-house on the card took 24 s and
  CalculiX with nothing set did not solve it ("too many cutbacks" after 826 s).
- Uniform pressure across meshes that do not match, flat and tilted, either side following: stress 1.0e-12 of P (small
  deformation) and 6.3e-11 (large); gate 1e-9. The reviewer: 8.2e-13 to 1.5e-12 on its own meshes through the study.
- Stiffness against central differences with the closed set held: 1.8e-14 to 1.6e-9 over 16 cases; gate 1e-7. Asymmetry
  1.3e-16. The reviewer, through the reduction with a tie, at a converged partly closed state: at most 3.5e-9.
- Convergence once the set stays: powers 3.00 and 2.32 (rings), 2.71 (block pushed over its edge); gate 1.5.
- Close, hold, open, close again over the yield stress, against hand values: 9.1e-13 of the yield stress as a
  `nonlinear_static` study and 9.3e-13 as a `quasi_static` event; gate 1e-6.
- Restart stopped with the contact closed and with it open: the end equals the unbroken run (difference 0.0).
- Rings against Lame: bore 0.169 % and nodal pressure 0.55 % (side a following), 0.119 % and 1.57 % (side b); gates 0.5 % and 3 %.

### What differs from the design and its amendments

- The rank rule of the first touch (amendment 1) works on the rigid motions that supports and ties leave free (smallest
  eigenvalue below 1e-8 of the largest), not on `S + R^T R`: the same question without mixing two scales.
- `ContactSet.free_motions` takes the constraints alone. A model that is loose even with every point closed is refused by the
  driver itself, so code that calls `solve_nonlinear` directly is covered too.
- New code `contact_kinematics`: a set planned for small deformation used with a model of large deformation, or the reverse.
- `contact_lost` names only the motions lost at the last iterate. The first version named every motion the supports leave
  free and blamed, in a stack of three blocks, a body that was still held.
- With a tie the tangent is reduced on the host, so the contact joins it there. The 1e-14 gate for the joined tangent on the
  card is tested without a tie; with a tie the answers are compared (1e-8).
- The gate on the fall of the residual counts only steps that end above the round-off measured in the test. The gate 1.5 is
  unchanged.
- Amendment 4, the reported pressure: kept as the weighted mean, with three additions made in the repair. The nodal value is
  zero where the mean is negative or where the node itself is open by more than the largest overlap of its contact. The
  nodal field is first order for a pressure that varies: on an exact linear field it is off by 5.25 % (following a) and
  3.94 % (following b) of p0 at the rim, halving with the mesh, while the stress is exact to 1.6e-12. So
  `max_point_pressure`, taken from the point values, is reported beside `max_pressure` in the rows, the summary and the end
  note. A field that is exact for a linear pressure was built and measured: exact on the linear field, but 1.6 times worse
  on curved faces that fit each other (rings 0.87 % / 2.43 % against 0.55 % / 1.57 %), so it was not kept. The law evaluated
  at the node itself was off by 25 to 30 % of p0 at the edge of the Hertz contact and was not kept either.
- Points whose area is round-off of their facet are dropped when the points are made. Where edges of the two sides nearly
  coincide such points had weights of about 1e-29 m^2 of either sign; four of 18 dome runs of the repair ended in "SVD did
  not converge" and two in a singular matrix before this. The number of points changes on some meshes (1278 to 1170 on one
  flat joint), and with it the restart mark of the contact.
- The comparison with CalculiX is in `tests/nonlinear/test_contact_against_ccx.py`, not `test_contact_ccx.py`: a tracked file
  of that name exists in `tests/ccx`, and with both folders in one run the second one was not collected (12 tests).
- A stopped contact run is not offered arc length (the driver refuses that pair). Its hint names a smaller first increment,
  driving the part by a prescribed displacement, and going on from the stored state.

### The review, and what was done with it

The reviewer found no wrong stress, displacement or force. Its four findings to fix and two smaller ones:

1. The nodal `contact_pressure` could be negative at the rim of a partly closed zone (4 nodes at -0.50 to -0.63 MPa on
   Hertz). Fixed as said above; the repair found the same averages left up to 17 MPa of 98 MPa on nodes that are clearly
   open, and none in 18 runs afterwards.
2. The nodal pressure is first order and `max_pressure` was taken from it. Partly: documented, tested with the measured
   error as its gate, and `max_point_pressure` added.
3. Arc length was offered to a contact run that stopped. Fixed.
4. Backend `auto` quietly runs CalculiX when the in-house contact set-up has an input error (`contact_option`,
   `contact_free_motion`, `contact_same_face`). In one of the reviewer's cases CalculiX then returned a finished result with
   -89.8 MPa under a uniform 50 MPa pressure. Not fixed here: the code is in `src/fea/studies/run.py`, which belongs to
   another stream. The text of `nl_contact_method` now says that `auto` falls back and that backend `inhouse` says why. The
   patch is the first item of the list below, and line 427 of this note ("no change is needed for routing") is wrong.
5. The `*TIE` builder rewrote four existing tests beyond its list of eight, because they pinned code that the plan ordered
   removed. The reviewer read all twelve edited tests: no gate is wider and each successor protects what is left of the
   purpose. Accepted by name: `test_only_a_default_tie_and_only_that_error_are_run_again`,
   `test_the_advice_is_for_a_tie_and_for_that_error_only`, `test_the_product_warns_when_the_second_run_pulled_a_gap_shut`,
   `test_the_product_does_not_speak_of_a_gap_where_there_is_none`. The old bound on the plain moment (1e-5) is asserted again.
6. The large-deformation study test checked the contact force to 2e-3 only. Now 1e-9 against the pressure times the first
   area (dead load) and times the present area (follower load).

### Left open

- Friction, contact that slides far, contact of a body with itself, rigid walls and general contact are refused by name.
  Friction is the next part of this work item.
- Hertz on the fine mesh was not run with the code as built. The approach of the two bodies is not a target: the block is
  25 mm deep and not a half space (1.25 to 1.5 % below Hertz).
- Sides of different materials with large deformation: when the soft block widens over the stiff one, the stress in the
  lower block spreads by 1.0 %, 2.0 %, 4.0 % and 6.7 % of P at a slide of 0.5 %, 1.0 %, 2.0 % and 3.0 % of an edge (reviewer).
  Small deformation stays exact. The patch tests use nu = 0 for unequal materials and do not see it; the slip warning at 1 %
  is what tells the user.
- No test of their own: the change in `ties._refuse_thermal` for a study with sliding contacts, and the fall-back to the
  host when the card has no room for the joined tangent.
- A body pulled off from the start runs through all cuts down to the smallest increment before `contact_lost` (about 2 s on
  the small test blocks).
- A run stopped by `contact_slid_too_far` cannot be continued with a raised slip limit, because the limit is part of the
  restart mark.
- `test_contact_hertz.py` reaches into the private `fea.nonlinear.study._problems` for the contact points of the run.
- Why the first two increments of CalculiX on Hertz are false solutions was not looked into (see amendment 11).
- The exact surface contact with multipliers of the other proposal (peak pressure within 1.1 %, 0.25 % and 0.09 % on three
  meshes in its prototype, and no stiffness in the answer) was not built. It needs the pairing renewed as the parts slide.

### Patch for the owners of other folders, as it stands now

The six items of "Patch for the owners of other folders" above hold, with this correction and two additions.

1. `src/fea/studies/run.py`, correction to item 1: routing does need a change. In `_inhouse_cell`, inside `if not ok:` of
   the nonlinear static branch, ask `fea.nonlinear.study.refusal(study, **known)` when `nl_contact_method` is in
   `study.solver.extra`; when the answer is an `InputError` whose code starts with `contact_`, return
   `Support("no", error.message, error.code, error.hint, setup_error=True)`. In `_pick_backend`, after the
   `cell.status == "yes"` block, return the in-house cell when it reports such a set-up error in place of passing it over.
   Tried on a copy in memory by the repair: the three codes come back as their own refusals and
   `tests/studies/test_run_dispatch.py` passes (90). It covers `nonlinear_static`; the quasi-static cell was not looked at.
   A test for the three codes should go with it.
2. `src/fea/studies/gates.py`, table `CHECK_TITLES`: add `"tied_nodes": "Nodes of a bonded joint that are tied"`,
   `"tie_reactions": "Reactions through a tie"` and `"bonded_gap_closed": "Gap of a bonded joint pulled shut"`, and titles
   for `contact_force_balance`, `contact_slip` and `contact_roughness`.
3. `src/fea/verify/cases/hertz_sphere_flat.py`: run once through the harness with the option set by a throwaway script, on
   the coarse and medium presets: `szz_contact` 0.54 % and 0.045 % off the reference, `block_reaction_z` 1.8e-16; all
   verdicts pass. The second in-house run of item 4 can be added as it is.

## As built: the second look at the repair, and the first increments of the CalculiX path

Added on 2026-12-25 with the friction batch. An agent that could not edit took commit 8d10d97 as an export and tried to
break the repair of this batch with runs of its own (96 dome and cylinder runs, 45 ring runs, 336 runs with shifted nodes).
The repair of the friction batch fixed what it found. A second agent looked for the cause of the false first increments of
amendment 11 and cured it.

### The nodal pressure

- **The whole field could be wiped out (must fix).** The rule that sets the pressure to zero at a node that is itself open
  removed every value where curved faces touch inside their facets under a light load. Rings with a bore pressure of 1 MPa
  carried 154 to 157 N with `contact_pressure` 0 at every node and `max_pressure` 0. A facet that presses now keeps the mean
  at its nodes when none of them would show a pressure (`ContactSet._shown_pressure`, shared by `fields` and `report`).
- **The nodal pressures do not add up to the contact force (should fix).** Partly closed contacts read 0.1 to 10 % short,
  and up to 43 %. The docstrings now say that the field is for display. Every contact row has `pressure_force_share`, and a
  note is written when it is off by more than 5 % at the largest force. Forces are to be taken from the contact rows.
- **What held.** In 96 runs no node that presses was set to zero and no open node kept a pressure. Dropped points and
  slivers changed areas by at most 4.8e-12. `max_point_pressure` equals the reviewer's own evaluation in every run.

### The CalculiX contact path

- **Cause of the false first increments.** The ball is loose: the supports leave its vertical motion free and only one
  point touches, so the first iteration has no contact element and moves the ball by 2e6 m. CalculiX then measures its
  correction limit against that movement, and with linear elements the residual says nothing either. The size of the
  increment is not the cause: a first increment of 0.005 gives a worse false state.
- **Cure in the deck.** New `src/fea/ccx/contact_start.py`. In `nonlinear_static` and `quasi_static` studies with
  face-to-face contact, a part that neither supports nor closed contact points hold against its load starts moved by the
  smallest rigid translation along its load that closes the first point (4.0e-8 m on the coarse ball), written as
  `*INITIAL CONDITIONS, TYPE=DISPLACEMENT`. No card is written where every part is held, in dynamics, for node-to-face
  contact, with `ccx_contact_adjust`, or when the load pulls away. On the coarse ball: 76 iterations in place of 121, and
  the largest pressure of the summary 0.9965 p0 in place of 49.2 p0. Two meshes of 61,737 and 71,181 unknowns that failed
  after 819 and 1056 s solve in 206 and 253 s.
- **A false increment is named.** New check `contact_tension`. It fails when a face-to-face contact that can open pulls by
  more than 0.5 % of its push, and names the steps. Such a step gets `meta['converged'] = False`, the steps after it until
  the end of the event get `meta['contact']['after_false']`, and the largest values of the summary leave both out.
- **Correction of amendment 11.** After a false start the pressures are not right from load factor 0.15 on: CalculiX works
  the false overlap off until the end of its step. In a sound run, too, its peak stress between the ends of a step reads up
  to about 4 % below the in-house one while a contact grows; at the end of the step the two are equal. That this comes from
  CalculiX's handling of overlap is inferred from the runs; its source was not read. Comparing the last step only is still
  right, for this reason.
- **Checked by the reviewer of the friction batch** on a case of its own (loose curved block, 20,520 unknowns): at 8d10d97
  the first stored step was 115.8 um down against 4.98 um by Hertz and nothing said so; with the start card the steps are
  0.957 to 0.968 of the Hertz approach; with the card taken out, `contact_tension` fails and names the two false steps.
- **Left open.** A part that must turn about a hinge before it touches gets no start position, and neither does a loose
  part that no load pushes: `contact_tension` is the only guard there, and no test runs such a case. The fine preset of
  the Hertz case (356,475 unknowns) was not solved through CalculiX.
