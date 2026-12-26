# Stream 1: Coulomb friction in the in-house nonlinear contact

Two proposals were judged. Both put friction at the points of the existing stiffness contact, as an elastic stick with a
sliding limit. "Full" solves with the unsymmetric tangent. "Split" factors only the symmetric part and restores the rest with
GMRES. Numbers marked [run] were measured again for this decision, with the prototypes copied to a scratch folder or with new
small scripts. Numbers marked [claimed] come from the proposals and were not repeated. "h" is the edge length of the contact
mesh, "P" a pressure, "mu" the coefficient, "K" the normal contact stiffness, "Kt" the stick stiffness.


## Decision and why

**Build the kernel and the unsymmetric solve of "full". Take from "split" the rule that a trial never writes the state, and
its tests with every degree of freedom prescribed. The test for sliding belongs to neither proposal; it was made here.**

| Criterion | Full (taken) | Split |
|---|---|---|
| (a) Stick, stress error / P | 0.5e-12 to 2.6e-12 [claimed]; 1.4e-12 to 2.0e-12 with two joints of different mu [run] | 5e-13 to 9e-13 [claimed] |
| (b) Slip | shear / (mu p) - 1 = 2e-16 [claimed] | same with small deformation; with large deformation the size is off by the strain of the facet |
| (b) Tilted plane | holds at 0.99, stops at 1.005 of the limit [run] | holds at 0.995, stops at 1.005 [claimed] |
| (c) Hand histories | six paths right to 1.8e-10 of mu P, for increments of 0.05 and 0.5 [run] | five paths to 5.4e-13 [claimed] |
| (c) Partial slip on a ball | stuck radius within 0.5 % (from the moment), extra shift within 2.6 % [run] | radius within 0.9 % [claimed] |
| (d) Iterations of one shear increment, mu 0.1 / 0.3 / 0.6 / 1.0 | 7/8/9/12, 7/9/11/9, 6/7/9/10 on three cases [run] | the same counts [run] |
| (d) One refactor and solve, 164,556 unknowns, card | 0.93 s, 3940 MB [run] | 0.51 s, 1977 MB, plus 3 to 8 back-substitutions [run / claimed] |
| (e) New solver code | none | a GMRES loop in the driver |
| (f) CalculiX, same K and Kt | displacement 0.09 to 0.49 %, stress 0.16 to 0.64 % of P [run] | 0.12 to 0.15 %, 0.08 to 0.68 % [claimed] |

Reasons, by criterion:

- **(a), (b)** Both pass uniform pressure and shear to round-off, for the reason the frictionless kernel does: the traction is
  evaluated at points of exactly cut overlaps, with one stiffness for the whole pair. "Full" measures slip along unit vectors
  that turn with the other side, so the traction has the size mu p exactly. "Split" uses the metric of the undeformed facet.
- **(c)** Same law, so same accuracy. The state of "full" is the elastic slip. It is better to store than the anchor point of
  "split": the total slip is computed again from the stored displacement, so rounding to float32 stays relative to the
  small elastic slip.
- **(d)** Measured choices for the tangent, over 12 cases [run]:

  | Tangent | Result |
  |---|---|
  | full, unsymmetric | all converge, quadratic at the end (2e-2, 2e-4, 3e-7, 1e-13) |
  | split with GMRES | same counts as full |
  | coupling to the pressure left out | linear convergence, 7 to 19 iterations, one case cut its increment |
  | averaged with its transpose | fails in 11 of 12 |
  | pressure held, then updated | 4 to 15 outer passes, one failure |

  An unsymmetric refactor and solve costs 1.8 times the time and 2.0 times the memory on the card, 1.4 times the time with
  MUMPS (24.3 against 17.4 s, 4 threads) [run]. Both proposals had measured less (about 1.5). That is accepted because it is
  one existing switch. **If card memory ever limits model size, GMRES on the symmetric factor is the documented next step**:
  it would halve the factor. It is not built now.
- **(e)** Ties, turned supports, histories, plasticity and the card assembly act on the added blocks without assuming
  symmetry (read in `ContactLink`; ties, turned supports and two contacts were also run).
- **(h)** Two packages, no change in `src/fea/solvers`.

Two claims in the proposals did not hold:

- "The stop of the tied elastic-plastic case at 0.97 is the block and not the friction." With mu 0.3 it stops at load 0.578
  with 0.9997 of the sliding limit used; with mu 50 it reaches 0.970 with 0.007 used [run]. Friction runs out first.
- "A stop is a slide when the friction used is above 0.95 of sum w mu p." That number reads 0.935 at a load of 0.8 of the
  limit and 1.00000 at 0.999, where the body still holds [run]. It cannot tell holding from sliding. See "Sliding".


## Meaning

What one study with a frictional contact means, for this solver and for CalculiX:

- **Pressure.** `p = K max(0, -g)`, as for a frictionless contact. Nothing about it changes.
- **Stick.** The sides hold each other along the face through a spring: shear traction = Kt times the elastic slip.
- **Limit.** The size of the shear traction is at most `mu p`, with the pressure of the same moment and the same point.
- **Direction.** While a point slides, the traction on each side is opposite to the movement of that side along the other.
- **Opening.** An open point carries no shear and forgets its elastic slip. When it closes again it starts from zero, and only
  the part of the increment's movement after the touch counts.
- **Order matters.** The answer depends on the order of loads. Between two increments every point is taken to move in a
  straight line.
- **Coefficient 0** on a frictional contact is a frictionless contact, bit for bit, with a note. CalculiX refuses it
  (`no_friction`); preflight already warns. A coefficient on a frictionless contact is unused, with the note of today.

**Default Kt = K.** No user tuning. It follows from K = 10 E/h of the softer side:

- The elastic slip is `tau / Kt`, at most `mu` times the overlap that the pressure already causes.
- For steel, `G / (Kt h)` = 1/26: the joint is as soft in shear as 1/26 of an edge of material.
- Cost against Kt/K, ball with a shear load, stuck radius over contact radius [claimed]:

  | Kt / K | Computed | Hand value for that load |
  |---|---|---|
  | 0.01 | 0.840 | 0.769 |
  | 0.1 | 0.660 | 0.641 |
  | 1 | 0.6201 | 0.6201 |
  | 10 | 0.615, 17 iterations, rougher | 0.618 |

- Pressing alone leaves a false shear of 3 to 4 % rms of the largest `mu p` on curved faces at Kt = K [claimed]; 2.4 % in the
  run repeated here [run].

**CalculiX uses K/100 by default** (`ccx_contact_stick_slope_ratio` 0.01). That is much softer: 26 % too little tangential
force on the ball against Kt = 10 K [claimed]. The same study therefore gives different micro-slip in the two codes unless the
slopes are set equal. The result note of a frictional run says so.

**What the result holds.** On the following side, at nodes, from the last converged increment of a step:

| Name | Meaning |
|---|---|
| `contact_pressure`, `contact_opening` | as today |
| `contact_shear` (3, Pa) | shear traction that acts on the following side, global axes, per present area |
| `contact_slip` (3, m) | movement of the following side along the other since the start, global axes, elastic part included |

Rows of `meta["contacts"]` get, for a frictional contact only: `friction`, `stick_stiffness`, `friction_force`,
`friction_force_b` (N, on side a and b), `max_shear`, `sticking_area`, `sliding_area`, `friction_used`
(`sum w |tau| / sum w mu p`), `max_elastic_slip`. `force` and `force_b` stay the whole force, now pressure and friction.
`meta` gets one value for the run, `sliding_share` (see "Sliding"), absent where friction alone holds nothing.


## The friction law at a point

Small deformation: `e1`, `e2` are fixed unit vectors in the face, `e1` along the first slope of the other facet, `e2 = n x e1`.
`s_i = e_i . d - (e_i . d at the start)`, with `d` the vector from the place on the other side to the point.

Large deformation: `a1`, `a2` are the present slopes of the other facet, `m_ab = a_a . a_b`, `b_a = a_a . d`:

    s1 = b1 / sqrt(m11)
    s2 = (m11 b2 - m12 b1) / sqrt(m11 (m11 m22 - m12^2))

minus their values at the start. These are the same components along the same two unit vectors, which turn with the facet. A
rigid turn of both bodies changes the traction by 5.6e-10 [run].

**State** per point at the start of an increment: elastic slip `e_n` (2), slip `s_n` (2), gap `g_n`. The last two follow from the
displacement; only `e_n` is new information.

**Update** at a trial displacement:

    phi  = 1                    if the point was closed at the start (g_n <= 0)
    phi  = -g / (g_n - g)       if it closes in this increment: the share of the movement after the touch
    e    = e_n + phi (s - s_n)
    open:                       tau = 0
    stick, Kt |e| <= mu p:      tau = Kt e
    slip:                       tau = mu p m,   m = e / |e|

The slip test has a relative tolerance of 1e-9, so that a point that ended on the limit starts the next increment as sticking;
that is what makes a reversal right. After an accepted increment `e_n = tau / Kt`.

**Force** on the unknowns: `f = sum w (-p g' + tau_i s_i')`, where `'` is the derivative by the displacement.

**Tangent**:

    D  = Kt I                              stick
    D  = (mu p / |e|) (I - m m^T)          slip
    A  = phi D
    B  = phi' D (s - s_n)                  phi' = -g_n / (g_n - g)^2 for a point that closes now, else 0
    B  = B - mu K m                        in slip only: this is the unsymmetric part
    Kc = sum w [ K g' g'^T - p g'' + s_i' A_ij s_j'^T + s_i' B_i g'^T + tau_i s_i'' ]

`g''` and `s''` vanish with small deformation. Checked against differences on 24 cases (both deformations, flat and turned,
either side following, stick, slip, closing): 1.5e-8 to 5.8e-8 where no point changed its state; asymmetry 0.03 to 0.30 [run].

**Balance.** The forces add up to zero (3e-16). With large deformation the torque does too (2e-17) [run]. With small
deformation the forces act at the undeformed places. If the joint starts with a gap `g0`, a moment `T g0` is left over, with T
the friction force: measured 0.049512 N m against `T g0` = 0.049513, and 0.186753 against 0.186754 [run]. See "Risks".


## The driver

**The state lives in the driver; the contact set never writes it.** A frozen `FrictionState` holds `elastic` (n_points, 2),
`slip` (n_points, 2), `gap` (n_points) and `sliding` (bool per point, for the report).

- `contact.first_state(u, elastic=None)` makes it at the start or on a restart.
- `contact.evaluate(u, tangent=, closing=, state=)` is a pure function of its arguments.
- `contact.advance(u, state)` returns the next state. The driver calls it in `accept` and nowhere else.
- A failed attempt therefore leaves the state alone. In the prototype all 28 attempts of a run with forced cuts, failed ones
  included, left it bit for bit [run].
- For a set without friction the state is `None` and every line of today runs unchanged.

**What is kept.** The state at the start of the increment, nothing per iteration. `NonlinearState` gets `contact_elastic`.
`IncrementReport` gets `n_sliding`, from the converged iterate before `advance`: after it every point counts as sticking.

**The solve.** `linear_solve.symmetric = False` if any contact has a coefficient above zero, the switch follower loads use.
`negative_pivots` is then `None`: SuperLU can return a count that means nothing here.

**Turns of a history.** The existing `refresh` at a turn matters more with friction: the first increment of a reversal took 17
iterations without it and 3 with it [claimed]. Keep it.

**The first touch.** Rank rules:

- A closed frictional point counts as sticking in `_free_with` and in `lost`, whatever its state. Otherwise a body that slides
  would be reported as having lost contact.
- The two tangential rows join the normal row in `_loose`. `_loose_scale` must come from all three.
- An open point that helps the first touch gets K along the normal and Kt along the face, and no friction force.
- `FreeMotions.problem` (`contact_free_motion`) is judged with all three rows. The note names the motions that the normal rows
  leave free as "held by friction alone". Its texts change only when a contact has friction.

**Sliding.** A body that friction no longer holds stops with the code **`contact_slides`** (a `ConvergenceError` with
`partial`, like `contact_lost`). The test:

1. Take the rigid motions `v` that supports, ties and the normal rows of ALL points leave free. If there are none, there is
   no test and no `sliding_share`.
2. For such a motion the applied loads do the work `b . v`, with `b . v` = work of the friction plus that of the
   out-of-balance force. Friction can take up at most `sum w mu p |T v|`, with `T v` the movement along the face.
3. `rho = max over v of b.v / sum w mu p |T v|`, by reweighted least squares (40 steps on a matrix with a handful of rows).

`rho` is the share of the sliding limit in use, and `1 / rho` the reserve. `rho >= 1` proves that no equilibrium exists with
those pressures. Measured [run]:

| Case | Load / limit | rho |
|---|---|---|
| Uniform blocks, held | 0.5, 0.99 | 0.50000, 0.99000 |
| Small on large block, held | 0.8, 0.999 | 0.80000, 0.99900 |
| Tilted plane, held | 0.99 | 0.99000 |
| Uniform blocks, stopped | 1.0001, 1.01, 1.2 | 1.15, 1.01000, 1.20000 |
| Small on large block, stopped | 1.001, 1.01, 1.2 | 1.00100, 1.00997, 1.19668 |
| Tilted plane, stopped | 1.005, 1.2 | 1.00500, 1.20000 |
| Tied, elastic-plastic, stopped by sliding | - | 0.99974 |
| Stopped by the block, mu 50 | - | 0.007 |
| Stopped by an iteration limit | - | 0.80 |

Rules that follow:

- Take `rho` at the iterate with the smallest residual of the last attempt. At the last iterate it was 0.04, 0.79 or infinite.
  Skip iterates that are not finite.
- Name the stop `contact_slides` at `rho >= 0.995`. Below that the stop keeps the message of today, with `rho` in its details.
- Order at the smallest increment: `contact_lost`, then `contact_slides`, then the general message.
- The hint: "add a support along the direction named, raise the pressing load, or drive the body by a prescribed movement
  instead of a force". The message names body, motion and share.

A stopped body goes through all its cutbacks first, 4 to 15 s on small blocks [run]. No rescue step or step limiter is needed.

**Increments.** Loads applied together give the same answer in 1, 4 and 16 increments. Pressing first and pushing second does
not quite. Top shift against 64 increments, small on large block [run]:

| Load / limit | 2 increments | 8 | 32 |
|---|---|---|---|
| 0.5 | +0.07 % | - | 0.00 % |
| 0.8 | +0.22 % | +0.09 % | +0.01 % |
| 0.9 | +0.49 % | +0.24 % | +0.05 % |
| 0.95 | +3.4 % | +2.0 % | +0.6 % |
| 0.97 | +7.3 % | +4.9 % | +2.0 % |

Up to 0.9 of the limit it does not matter. Above 0.95 the run says so (see "Checks").

**Restart.** The elastic slip is stored on the last step of a stopped run, like the plastic strain, as an element field
`contact_elastic_slip_ip` of shape (n_tets, m): the 2 n_points values in order, padded with zeros,
`m = ceil(2 n_points / n_tets)`. The writer takes such a field (read in `vtkhdf.py`; not run). Marks get `friction` and
`stick_stiffness` for contacts with a coefficient above zero only, so states stored before this work still fit. A frictional
restart whose field is missing is refused. Difference of a continued run at the end: 0.0 with float64, 7e-9 with float32,
3.9e-3 if the state is left out [run].


## Beside ties, plasticity and large deformation; on the card

- **Ties.** The blocks go through `Tc^T K Tc`, which turns left and right separately. Run with small deformation and with
  `j2_log` [run].
- **Turned supports.** The same model turned in space gives the same displacement to 2e-9 at 0.5 of the limit and 1.5e-4 at
  0.9, with the same iteration counts [run]. The second number is the solver tolerance near the limit, amplified; a test at
  0.9 needs tight controls.
- **Several contacts.** Each has its own coefficient. Three blocks with 0.2 and 0.5 in either order hold at 0.19 and stop at
  0.21 [run].
- **Plasticity.** Two states, one per element point and one per contact point, both kept by the driver and both written only
  on accept.
- **Large deformation.** All formulas above. Uniform shear with a dead load is right to the strain (4.5e-5 of P at strain
  5e-5) [run].
- **Card.** The 12-node blocks have the same pattern, so the join on the card is unchanged. The law itself stays on the host,
  as today. In the ball run contact took 17 to 18 s of 91 to 145 s, the solve most of the rest [run].
- **Round-off.** The smallest residual that can be reached is about 5e-4 Pa over the applied pressure, from `K` times the
  last digit of a coordinate. At 1 kPa it is 2e-7 relative and tight controls (1e-11) cannot converge, with or without
  friction or shear; default controls can [run]. Tests with tight controls need at least 10 MPa.

**Good for:** joints that stay together. Press fits, bolted and clamped joints, partial slip, load and unload of such a joint,
the load at which a joint starts to slide. **Not good for:** anything that travels. The slide limit is 3 % of an edge (warning
at 1 %), and `contact_slid_too_far` stops the run beyond it. Brakes, forming and sliding bearings are for CalculiX or the
explicit solver.


## The study adapter

- **Accepts** contacts of kind `frictional` when the study gives `nl_contact_method = "stiffness"`. Without the key the answer is
  word for word that of today and the study goes to CalculiX. No existing study moves.
- **Capability and run agree** because both ask `plan_contacts` with the same arguments, as for frictionless contacts.
- **Options**, two new keys. They follow the pattern of `nl_contact_stiffness` and its factor:

  | Key | Default | Meaning |
  |---|---|---|
  | `nl_contact_stick_stiffness` | none | Kt in Pa/m for every frictional contact. Not given: the ratio times K |
  | `nl_contact_stick_ratio` | 1.0 | Kt over K |

  Values must be finite and above zero (`contact_option`). A value other than the default in a study where no contact has
  friction is refused with the same code, as the adapter does for every contact key that would be left unread. A value at its
  default says nothing and is accepted. `plan_contacts` makes this check, so it holds from package A on.
- **Notes.** How friction was solved (Kt, its share of K, CalculiX's default); what friction alone holds; coefficient 0.
  The note on an unsymmetric tangent speaks of follower pressure today and would be wrong: it needs a branch for friction.

**Checks**, all in the adapter:

| Check | Value | Status |
|---|---|---|
| `contact_stick_stiffness` | `G / (Kt h)`, softer side | warn above 0.1. Tells the user that the stick stiffness shaped the micro-slip. Default 0.038 |
| `contact_near_sliding` | `sliding_share`, or `friction_used` where friction alone holds nothing | warn above 0.95: the joint is about to slide, and the movement then depends on the size of the increments |
| `contact_slip` | as today | tells the user that the slide limit is near |
| `contact_force_balance` | as today, 1e-9, whole force | as today |

A joint driven to full slip by a prescribed movement has `friction_used` = 1 by intent. The message must say "slides over its
whole area" and not suggest that a body is about to come loose.


## Refusals by name

| Code | When | Hint |
|---|---|---|
| `contact_slides` (new) | the loads need more friction than there is | support along the direction named, more pressing load, or a prescribed movement |
| `contact_friction` (stays) | a coefficient that is negative or not finite, from code that bypasses the study contract | give a coefficient of 0 or more |
| `contact_option` | a stick stiffness or ratio that is not finite and above zero, or one that no contact would use | leave it out, or give the contact a coefficient |
| `contact_arc_length` | arc length with any contact | text names friction as well: the path depends on the history |
| `contact_free_motion` | loose even if every point sticks | as today; no longer says "not along them" for a frictional contact |
| `contact_lost`, `contact_slid_too_far`, `contact_reach_too_small` | as today | as today |
| restart: state missing | the stored run has no elastic slip | run again from the start |

Rigid walls, general contact and self-contact are refused by today's codes. Contact in the linear solvers is refused where it is
today. A coefficient that depends on pressure, speed or temperature, separate sticking and sliding coefficients, and rolling or
directional friction **cannot be written in a study**: the contract has one number and forbids unknown fields, so its own error
is the refusal. The text of the solver says that they do not exist here.


## The benchmarks

Meshes are mapped boxes; none needs the mesher.

**1. Patch in stick.** Non-matching blocks (4x4 against 5x5), nu = 0, uniform pressure P and shear 0.5 mu P with the matching
shear on the side faces. Exact: uniform stress, and top shift `tau 2H / G + tau / Kt`. Gate 1e-9 of P and 1e-9 of the shift, at
Kt/K 1 and 0.01, either side following. Reason: measured 1e-12, limited by round-off; 1e-9 leaves room for another machine.

**2. Patch in slip.** The top pushed sideways beyond the limit. Exact: `|tau| = mu p` at every point, opposite to the slip. Gate
1e-9.

**3. Tilted plane.** A block on a wedge under its own weight, or the turned force. Holds at `tan(angle) / mu` = 0.99, stops with
`contact_slides` at 1.01. `sliding_share` against `tan(angle) / mu`: gate 1e-3 (measured below 1e-5).

**4. Histories of one point**, by hand from the law. P is the full pressure, values are shear / (mu P):

| Path | Hand value at the end of each part | Error [run] |
|---|---|---|
| press, push | 0, 0.8 | 1.7e-10 |
| press lightly, push, press | 0, 0.01, 0.01 | 4.3e-11 |
| together | 0.8 | 1.8e-10 |
| press, push, half the pressure, press again | 0, 0.8, 0.5, 0.5 | 1.7e-10 |
| press, push past the limit, back, forth | 0, 1, -1, 0.6 | 1.2e-10 |
| press, push, back a little | 0, 0.8, 0.4 | 1.7e-10 |
| shear while open, then press (movement prescribed) | 0, 0 | 5.4e-13 [claimed] |
| press, slide, lift, press | last value 0 | 5.4e-13 [claimed] |

Gate 1e-8 of mu P, for increments of 0.05 and 0.5.

**5. Partial slip on a ball (Cattaneo and Mindlin).** Two equal elastic bodies pressed by P (a force here), contact radius `a`,
largest pressure `p0`, then pushed sideways by Q below mu P.

*Derivation.* If every point slid, the shear would be `mu p0 sqrt(1 - r^2/a^2)`. A Hertz-shaped shear on a circle moves that
circle by an amount `A - B r^2`. Take away a second one of the same shape on a smaller circle `c`, with peak `mu p0 c / a`: its
`B` is the same, so inside `c` the `r^2` parts cancel and the circle moves as one piece. That is stick. Outside `c` the limit is
reached. The force is `Q = mu P (1 - (c/a)^3)`, so

    c = a (1 - Q/(mu P))^(1/3)
    q(r) = mu p0 [ sqrt(1 - r^2/a^2) - (c/a) sqrt(1 - r^2/c^2) ]       second term only for r < c
    shift = 3 mu P (2 - nu) / (8 G a) [ 1 - (1 - Q/(mu P))^(2/3) ]

*Reversal from Q\* down to Q* (Mindlin and Deresiewicz): the change is the same solution with the limit doubled and the sign
turned. New slip starts at the rim and has reached `c' = a (1 - (Q* - Q) / (2 mu P))^(1/3)`. Traction: minus full slip, plus
twice the correction for `c'`, minus the first correction for `c`. At `Q = -Q*` the state is the mirror image.

*Assumptions.* Equal bodies, so shear does not change the pressure. Small strain, a/R = 0.02. Each body a half space, which
the model is not quite. For nu > 0 a little slip across the push is neglected.

*How it is read.* Stuck radius while loading from a moment that uses all points:
`c = sqrt(5/2 sum w (mu p - q) r^2 / sum w (mu p - q))`. After reversal, from the sticking area. The shift is compared as the
extra over full stick: the shift minus Q times the compliance of the same model with mu = 50. That removes the size of the
blocks.

| Quantity, 119,520 unknowns, 13 increments, 91 to 145 s on a shared card | Measured [run] | Gate | Reason |
|---|---|---|---|
| Stuck radius from the moment, Q/(mu P) 0.22 to 0.76 | up to 0.42 % | 1 % | twice the mesh error |
| Extra shift, Q > 0.5 mu P | +2.3 to +2.6 % | 5 % | finite blocks and stick stiffness; below 0.5 mu P it is a small difference of large numbers (-12 % at 0.22) and is not judged |
| Extra shift at the end of the reversal | +3.8 % | 6 % | the same |
| Stuck radius after reversal, from the area | within 0.016 a | 0.03 a | the area moves in steps of one point |
| Shear against `q(r)`, rms over mu p0 | 2.4 to 4.7 % loading, up to 6.1 % reversal | 6 %, 9 % | points of facets that do not match scatter; single points are off by up to 0.43 and are not judged |
| `Q(-U)` against `-Q(+U)` | 0.16 % | 1 % | symmetry of the law |

One test that takes minutes runs loading and reversal. A small mesh with a looser gate stays in the quick set.

**6. CalculiX.** Small block on a large one, side `b` following, K = 2e15 Pa/m, `nl_contact_stick_stiffness` =
`ccx_contact_stick_slope`, Q 0.5 and 0.9 of mu P, small deformation. Last step only: CalculiX's first increments can be false
solutions.

| Kt / K | Q / (mu P) | Displacement | Stress 0.8 mm from the rim, of P |
|---|---|---|---|
| 0.01 | 0.5 | 0.09 % | 0.27 % |
| 0.01 | 0.9 | 0.49 % | 0.64 % |
| 1 | 0.5 | 0.10 % | 0.16 % |
| 1 | 0.9 | 0.13 % | 0.43 % |

All [run], 2 to 3 s each. Gate 1 % for both, at Kt/K 1 and 0.01. Reason: CalculiX's contact points sit elsewhere, and near the
limit small differences grow. Do not compare nodal shear averages (they differ by 2 to 5 % [claimed]), stress at the rim, or the
ball. In the in-house run both contact forces must be Q and P to 1e-6. The contact force that CalculiX prints is not a
reference: it reads 1497.1 N for 1500 N applied, 0.2 % off [run], for a reason not looked into.

**7. Rate.** The last residuals of a sliding increment fall with a power above 1.5. Pins the full tangent.

**8. Bit for bit.** Frictionless runs and coefficient 0, by hashes recorded before the first edit.


## Work package A: law, tangent, driver

**Files:** `src/fea/nonlinear/contact.py`, `src/fea/nonlinear/driver.py`, `src/fea/nonlinear/extras.py`.
**Tests to extend:** `tests/nonlinear/contact_cases.py` (helpers only), `tests/nonlinear/test_nonlinear_extras.py` (the exact set
of keys, two more). No other existing test changes.

0. **Before any edit** record hashes of frictionless runs: small and large deformation, tied, a history, plastic, the report rows
   and the marks. The existing record files hold no run with contact.
1. `ContactOptions.stick_stiffness`, `stick_ratio`, with their rows in `extras.py`: a test demands that fields and rows agree, so
   they belong in one package. `ContactPlan.friction`, `stick_stiffness`. A stick option that no contact uses is refused here.
2. `plan_contacts(..., friction=False)`. **With `False` a frictional contact is refused exactly as today.** The adapter does not
   pass it, so between A and B no study can run with friction whose state would not be stored. Tests of A pass `True`.
3. `FrictionState`, `first_state`, `advance`, `evaluate(..., state=)`. The normal part keeps today's lines for all points.
   Tangential terms are added in a second pass, only for points whose coefficient is above zero.
   The prototype rewrote both parts as one and lost the last bits (7.9e-16) [run]: do not copy that.
4. Rank rules, `FreeMotions`, `sliding_share(u, state, out_of_balance)`.
5. `fields(u, state=None)`, `report(u, state=None)`, `marks()`.
6. Driver: state, `contact_elastic`, `n_sliding`, the switch to the general factor, best iterate, `contact_slides`.

**What B may rely on:** the names in 1 to 6, `NonlinearState.contact_elastic` (n_points, 2) or `None`,
`ResultStep.meta["sliding_share"]`, and the error code with `details["sliding_share"]` and `partial`.

| Test file | Content | Reference | Gate |
|---|---|---|---|
| `tests/nonlinear/test_friction_bitwise.py` with `friction_records.json` | frictionless and coefficient 0 | hashes recorded before the first edit | equal |
| `tests/nonlinear/test_friction_patch.py` | benchmarks 1, 2; two contacts with 0.2 and 0.5; turned supports | closed form | 1e-9; turned 1e-6 at 0.5 of the limit |
| `tests/nonlinear/test_friction_tangent.py` | 24 cases of stick, slip, closing; balance; rigid turn | differences of the force, statics | 1e-6; 1e-13; 1e-8 |
| `tests/nonlinear/test_friction_history.py` | benchmark 4; forced cutback leaves the state bit for bit; resume in memory | hand values | 1e-8 of mu P |
| `tests/nonlinear/test_friction_sliding.py` | benchmark 3; 0.999 holds and 1.01 stops; other stops are not named so; `contact_lost` keeps its name | limit load by hand | share within 1e-3 |
| `tests/nonlinear/test_friction_driver.py` | rate; tie; plastic with large deformation; 0.95 of the limit in one increment | hand resultants; power 1.5 | 1e-9 on resultants |
| `tests/nonlinear/test_friction_card.py` | joined tangent and answer on the card | same run on the host | 1e-14; 1e-8 |

The card test compares two paths of one code. It is there beside the closed forms, not in their place.


## Work package B: study, restart, comparison

**Starts when A's tests pass.**
**Files:** `src/fea/nonlinear/study.py`, `src/fea/nonlinear/restart.py`, `src/fea/nonlinear/__init__.py`,
`src/fea/nonlinear/contact.py` (only to remove the argument of A.2 and the old text).
**Tests to change:** `tests/nonlinear/test_contact_refusals.py` (`test_friction_is_refused_by_name`: now a coefficient that is not
finite), `tests/nonlinear/test_contact_study.py` (the `contact_friction` entry of `REFUSED`, and
`test_more_than_one_problem`, which needs another second problem). Nothing else in them.

1. The adapter passes frictional contacts, and `contact_friction` falls away for them. Without the key nothing changes.
2. Notes, summary rows, the two checks, units of the two fields, the branch of the note on the unsymmetric tangent.
3. Restart field, marks, refusal of a missing field.
4. Module texts that say "contact without friction" and "Cannot do: friction".

| Test file | Content | Reference | Gate |
|---|---|---|---|
| `tests/nonlinear/test_friction_study.py` | patch through a study; both forces and equilibrium; checks warn at Kt = 0.1 K and at 0.97 of the limit and pass at the default and 0.5; notes; without the key the old answer word for word; stored and loaded result | closed form, statics | 1e-6 of P; forces 1e-6 |
| `tests/nonlinear/test_friction_restart.py` | stop after "push", go on with "back a little"; float64 and float32; another coefficient, another Kt, missing field refused | hand values; run in one go | 1e-8, float32 1e-6 |
| `tests/nonlinear/test_friction_partial_slip.py` | benchmark 5, quick and full | closed form | table above |
| `tests/nonlinear/test_friction_against_ccx.py` | benchmark 6 | CalculiX | 1 % |

At Kt = 0.1 K the stiffness check reads 0.38, well above its limit of 0.1.

**Both packages** run before reporting: all of `tests/nonlinear/test_contact_*`, `test_nonlinear_extras.py`, `test_tie_study.py`,
`test_history_study.py`, `test_study_adapter.py`; `tests/ccx/test_contact_*`; `tests/studies/test_preflight*.py`, `test_run_dispatch.py`,
`test_assumptions.py`; `tests/fem/test_ties_build.py`; `tests/verify/test_history_readings.py`;
`tests/commands/test_study_run_says.py`. None of the new names exists in another test folder. The uncommitted work of others in
`src/fea/ccx` and `tests/ccx` belongs to neither package.


## Risks and what is not settled

1. **Leftover moment with small deformation.** `T g0` for a joint that starts with a gap is exact and measured (above). The
   equilibrium check warns above 1e-3 of force times size, so `mu g0 / size` above 1e-3 can trip it. B gives the known moment
   in the note and leaves the gate alone; the cure for the user is large deformation, where it is zero. Whether this happens
   on ordinary parts was not tried.
2. **Touching without pressure, pushed sideways.** Only points closed by round-off carry the body; a singular tangent was seen
   [claimed]. A must end this with a name (`contact_slides` or `contact_lost`), not with an error of the linear solver.
3. **The threshold 0.995** rests on 9 stopped cases with small blocks. If the smallest residual is large, the pressures and so
   `rho` are rough: 1.15 at a load of 1.0001. A should record the residual in the details and look for a counter-example.
4. **`rho` uses the pressures of the run.** When the pushing load tilts a body, more load moves the pressure and the share does
   not grow in proportion. The reserve `1 / rho` is a guide, not a safety factor. The text must say so.
5. **False shear on curved faces** from pressing alone. Finer meshes and smaller increments reduce it; it is not zero.
6. **The stick stiffness follows the mesh** (K = 10 E/h), so micro-slip converges with the mesh and not at a fixed one.
7. **Card memory.** The factor doubles. A model near the limit with frictionless contact will not fit with friction and goes to
   the host by the existing path. That path was not run with friction.
8. **Not run by anyone:** the study adapter, a stored and loaded result, thermal strain, follower loads, bodies of different
   materials, conforming curved faces with friction (a press fit). B should put a press fit with torque or pull-out among
   its study tests if time allows: limit force `mu p` times area, closed form.


## Patch for the owners of other folders

- `src/fea/studies/preflight.py`, lines 2564 to 2570: "A contact runs on CalculiX" is true only without `nl_contact_method`.
- `src/fea/studies/assumptions.py`, `penalty_contact`: add that sticking faces shift by a small elastic amount before they slide.
- `src/fea/studies/gates.py`, `CHECK_TITLES`: titles for `contact_stick_stiffness` and `contact_near_sliding`.
- `src/fea/studies/run.py`: a frictional study with the key is now accepted in-house. The routing item of the frictionless
  design, if still open, covers it.
- `src/fea/core/study.py`, `Contact`: say that 0 on a frictional contact means frictionless and that CalculiX refuses it.
- Owner of `src/fea/ccx`: the default stick slope of K/100 stopped CalculiX ("too many cutbacks") at 0.85 of the limit on two
  plain blocks and gave 26 % too little tangential force on a ball [claimed]. Consider a larger ratio, or a note in the result.
  Do not change it as part of this work: existing studies would move.

## Amendments

Written by the critic before anything is built. Nothing above was changed. Where an entry and the text above disagree, the
entry counts. [run] means run for this section with the design's own prototype, in a scratch folder, on small blocks and the
host. [read] means read in the code, not run. Relative numbers are fractions of the largest value unless said otherwise.

**2026-12-25, 1. `contact.py` belongs to package A only.** *Change:* B passes `friction=True` from the adapter and does not
edit `contact.py`. The argument stays, default `False`. A writes the module texts and a refusal that stays true for a caller
that does not ask for friction; code `contact_friction`, "contact 0 is" and "ccx" in the hint stay.
`test_contact_refusals.py` then needs no change. The refusal of a negative or non-finite coefficient is tested in
`test_friction_sliding.py` (A). *Why:* the file was in both lists. *Evidence:* `test_friction_is_refused_by_name` calls
`plan_contacts` without the argument [read].

**2026-12-25, 2. The CalculiX comparison did not compare the same loads.** *Change:* benchmark 6 presses with a force of fixed
direction (`ForceLoad` with both components), and both codes run with large deformation. Gate 0.5 % at Kt/K 1 and 1 % at 0.01.
The printed contact force becomes a check: Q and P to 1e-4. The sentence "is not a reference ... for a reason not looked into"
is withdrawn. *Why:* the deck of the design's case has `*STEP, NLGEOM` with the pressure as `*DSLOAD`. There a pressure follows
the face, while the in-house run used small deformation and a fixed load. The missing force was 0.194 % of Q at Q/(mu P) 0.5,
0.9 and 0.97: proportional to Q, as a tilting face gives. A residual limit of 1e-6 in place of the default changed nothing.
*Evidence* [run], end of the step, 4 increments, 1.4 to 2.7 s each:

| Case | Contact force printed, N | Displacement, Q 0.5 / 0.9 | Stress, Q 0.5 / 0.9 |
|---|---|---|---|
| as designed, Kt = K | 1497.1 / 2694.8 | 0.103 / 0.128 % | 0.159 / 0.430 % |
| fixed force, in-house small deformation, Kt = K | 1500.000 / 2699.999 | 0.154 / 0.179 % | 0.142 / 0.236 % |
| fixed force, both large deformation, Kt = K | 1500.000 / 2699.999 | 0.051 / 0.026 % | 0.125 / 0.102 % |
| the same, Kt = K/100 | 1500.000 / 2700.000 | 0.077 / 0.310 % | 0.348 / 0.664 % |

**2026-12-25, 3. Which CalculiX increments count.** "Last step only" is confirmed. With the design's case the earlier
increments differ by up to 1.3 % in displacement and 1.9 % in stress at Kt = K (up to 1.3 % and 2.7 % with CalculiX's default
slopes and ten increments), and the last by 0.10 % and 0.16 % (0.19 % and 0.49 %) [run]. They are marked converged, so the
status does not tell them apart. The adapter works the starting overlap off over the step, which fits this [read]; the cause
was not isolated. Do not add a case at 0.97 of the limit: 0.92 % and 0.79 % there [run].

**2026-12-25, 4. The table of increments is too kind near the limit.** *Change:* replace the table under "Increments" by this
one, and let the text of `contact_near_sliding` say "several per cent, more with fewer increments". *Why:* 64 increments, the
reference used, are not converged there. *Evidence* [run], against 512 increments:

| Load / limit | 2 | 8 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| 0.9 | +0.55 % | +0.29 % | +0.10 % | +0.05 % | +0.02 % | +0.01 % |
| 0.95 | +4.3 % | +2.9 % | +1.5 % | +0.9 % | +0.4 % | +0.1 % |
| 0.97 | +9.6 % | +7.1 % | +4.2 % | +2.2 % | +0.9 % | +0.3 % |

The steps still halve at 512, so about 0.3 % more is missing at 0.97. **A cutback therefore changes the answer near the
limit:** at 0.97 a run with forced cuts ended 7.5 % from the run without [run]. No test may compare such runs there. The state
itself is restored bit for bit, as claimed [run]. The result note states the number of increments when the check warns.

**2026-12-25, 5. A stored state must be put back on the limit.** *Change:* `first_state(u, elastic)` shortens an elastic slip
that is longer than `mu p / Kt` to that length. `test_friction_restart.py` also stops while the whole face slides, and exactly
at a turn, and goes on past the turn, with float32. *Why:* a rounded value lies up to 6e-8 above the limit, more than the
tolerance of 1e-9, so sliding points start the reversal as slipping. The planned test stops while everything sticks and cannot
see it. *Evidence* [run]: block pushed until all 766 closed points slide, stopped at the turn, continued backwards, float32.
Without the change 12 iterations in place of 6, another increment, and the shear at the end off by 0.22 mu P. With it the same
increments and 3.2e-8 mu P. At three other stops 3e-10 to 7e-8 either way. With the state left out, 1e-3 to 5e-2 mu P. Large
deformation behaves the same without the change; the change itself was run with small deformation only.

**2026-12-25, 6. Shape of the stored elastic slip.** *Change:* `(n_tets, m, 2)` with `m = ceil(n_points / n_tets)`, in place of
`(n_tets, m)`. *Why:* `results/tables.py` writes every element field with two dimensions as columns. *Evidence* [run], its own
function: shape (7, 5) gives five columns `contact_elastic_slip_ip_0` to `_4` in `element_results`, shape (7, 5, 2) gives none and
is listed as not tabulated. Saving and loading a result was not run.

**2026-12-25, 7. A start without `resume`.** *Change:* `initial_state` can be given without `resume`; it must carry
`contact_elastic` as well. If it is `None` with a frictional contact, the driver starts from zero elastic slip only when the
stored displacement is zero, and refuses otherwise. *Why:* the design defines the missing field for the study's restart only [read].

**2026-12-25, 8. Naming a stop needs a second test.** *Change:* at a stop, and only there, A also asks whether any pressures at
the contact points could balance the loads on the motions that supports and ties leave free. Unknowns: a pressure `>= 0` at
every point and friction inside its cone (a polygon around it), solved as non-negative least squares. Let `r_mu` be the relative
rest with the coefficients of the study and `r_inf` the rest with 1e3. Then:

- `r_mu > 1e-6` and `r_inf <= 1e-6`: `contact_slides`, whatever `sliding_share` says.
- both above 1e-6: not a matter of friction. Keep today's code; the message says that the loads tip the body over or lift it.
- both at or below 1e-6: `sliding_share >= 0.995` decides, as designed.

*Why:* `sliding_share` uses the pressures of a rough iterate. For a body that touches without pressure and is pushed sideways
it reads 0.70, so the design would report a singular tangent, which its own risk 2 forbids. *Evidence* [run]:

| Case | sliding_share | r_mu | r_inf | Right name |
|---|---|---|---|---|
| touching, no pressure, pushed at the top | 0.698 | 0.92 | 0.51 | tips |
| the same with 1e-3 of the push as pressure | 0.698 | 0.92 | 0.51 | tips |
| uniform blocks 1.01; small on large 1.01; plane 1.005 | 1.010; 1.010; 1.005 | 2e-3; 2e-3; 1e-3 | 0; 0; 0 | slides |
| uniform blocks 1.0001; small on large 1.001 | 1.15; 1.001 | 0; 0 | 0; 0 | slides, by the share |
| coefficient 5, push 1.1 of the load that tips | 0.17 | 4e-2 | 4e-2 | tips |
| held cases: 0.99, 0.999, plane 0.99 | equal to the load | 0 | 0 | no stop |

Run with 64 directions and up to 786 points: 0.05 to 0.10 s. Not run with large deformation or a plastic body. The balance is
linear in the loads, so with proportional loads it holds at any load factor; with a history take the loads at the stop.

**2026-12-25, 9. A stop that is neither.** *Change:* `test_friction_sliding.py` gets this case, with the demand that it is NOT
called `contact_slides`. Coefficient 5, push 0.9 of the load that tips the block, both loads together in four increments: no
convergence at the smallest increment, share 0.18, though an equilibrium exists. Pressing first and pushing second converges in
4 increments; loads together converge at 0.3, 0.5, 0.7 and 0.8 [run]. The hint of a stop with a frictional contact therefore says
"press first and push after that". Whether the same block without friction does this was not tried.

**2026-12-25, 10. The tangent test must know which points changed state.** *Change:* the test asserts for each case that no
point changes state within the step, and that the wanted state occurs. Points near an edge between states are moved away by the
choice of loads. *Why:* 22 of 24 cases confirm 1.5e-8 to 5.8e-8 at one step size or the other. In two (large, turned, slip and
closing) a point changed state at both step sizes, and the error read 1.2e-3 to 2.7e-3 [run]: they verified nothing. A gate of
1e-6 on them would fail or pass by luck.

**2026-12-25, 11. The patch gate of 1e-9 holds for small deformation only.** *Change:* benchmark 1: 1e-9 with small
deformation; with large deformation at Kt = K, twice the strain P/E; not at K/100. *Evidence* [run], 4x4 against 5x5, flat and turned
in space, either side following: small, pressure within 3.2e-11, shear within 3.6e-10 at both ratios. Large, P/E = 5e-4:
2.3e-4 and 4.6e-4 at Kt = K, up to 3.1e-3 at K/100, where the joint shifts more. Full slip: shear / (mu p) - 1 at most
4.4e-16 at 769 to 770 points, both deformations, either side, flat [run].

**2026-12-25, 12. Two more closed forms for the sliding share.** *Change:* `test_friction_sliding.py` adds torsion of a square
contact of side `a` under uniform pressure, by hand `T = mu p a^3 (sqrt 2 + ln(1 + sqrt 2)) / 6 = 0.382598 mu p a^3`, and an
eccentric push. *Why:* every case above is a straight push, where the share is one division. *Evidence* [run], routine alone at 720
points: 0.500004 at half the torque and 1.000009 at the full one; eccentric push equal to a search over the centre of rotation to
11 digits. Gate 1e-4.

**2026-12-25, 13. Press fit: closed form, and cheap enough.** *Change:* B adds a pull-out test on `contact_cases.rings` (quarter),
mu 0.15. Reference: `F = mu p A`, with `p` from Lame for two rings of equal length and material, and the share against F/(mu p A).
Gate 2 %. *Evidence* [run]: mean pressure 0.992 of Lame (0.997 expected from the contact stiffness), share 0.50397 and 0.90712
at 0.5 and 0.9 (nu 0), 4 s; at 1.2 the run stops at 0.992 of the limit at nu 0 and 0.989 at nu 0.3, share 0.99999, in 30 to 34 s.
Point pressures scatter by 117 % rms around the mean on this coarse mesh, so only sums are judged, and the summary must not
show `max_shear` of a curved joint without that warning.

**2026-12-25, 14. Ties, symmetry planes, an open stop.** No change to the design; add the first two to `test_friction_driver.py` and
the third to `test_friction_sliding.py`. *Evidence* [run]:

- 81 nodes both tied and in the frictional contact, either side following, tied body in the contact or not: contact force equals
  the load to 1e-10, 7 to 10 iterations, quadratic.
- A symmetry plane through the contact: half and full model agree to 4.5e-13 when nothing slides, and to 1.9e-5 (Q 0.5) and
  1.2e-6 (0.9) when points slide. The full model is itself off its own mirror image by up to 2.2e-4, because 36 % of the points of
  the cut polygons have no mirrored partner. Gate 1e-4 between half and full; no test may demand exact symmetry.
- Block pushed at up to 3 times mu P against a stop with a gap of 0, 1 and 10 micrometres: all 18 runs converge without a cut. Counting
  sliding points as not holding for the first touch changes nothing that matters; keep the rule of the design.

**2026-12-25, 15. An open contact hides the share.** The share uses the motions that the normal rows of ALL points leave free, so a
body that slides away from an open stop has no `sliding_share` [read]. *Change:* where the share is absent for that reason, the
second test of entry 8 names the stop, and the near-sliding check says that it used `friction_used`.

**2026-12-25, 16. The plastic tied case.** The prototype put the tied faces into its friction set as a second contact. Repeated with
the tie left out: same stop at load 0.577833, share 0.99974 [run]. The finding stands. The "used" numbers of that case were
polluted (0.788 against 0.784 at Q 0.6), so 0.007 is not to be used as a gate.

**2026-12-25, 17. Options.** *Change:* `nl_contact_stick_stiffness` together with a ratio other than the default is refused with
`contact_option`, "both set the stick stiffness". `None` is refused for the ratio. Option texts have 21 to 259 characters, end with
a full stop, name `nl_contact_method`, and contain "Not given:" where the default is none. *Why:* the pair for the normal
stiffness does this and tests demand the texts [read].

**2026-12-25, 18. Texts that would be wrong.** A: the warning of `driver.py` for a solver without a general mode (`SparseLU` has no
`symmetric`) speaks of a "full follower load stiffness"; it needs the friction case. `_judge_kind` refuses friction before study
type, arc length and same face; with `friction=True` those refusals must still come. B: the note at `study.py` 1460 to 1466, the
docstring "No state of a contact is stored" in `restart.py`, "Cannot do: friction" in `__init__.py`. "Units of the two fields"
means `CONTACT_UNITS` and the step data: `derive.FIELDS` belongs to others and does not hold today's contact fields either [read].
`contact_slip` is then a check and a field; the note says which one it means.

**2026-12-25, 19. One sentence of the derivation.** For nu > 0 a Hertz-shaped shear moves its circle by a constant minus a multiple of
`(4 - 3 nu) x^2 + (4 - nu) y^2`, not of `r^2`. Both circles have the same multiple, so the parts still cancel. The formulas
for `c`, `q`, the shift, the moment (factor 5/2) and the reversal were derived again by hand and are right.

**2026-12-25, 20. Patch for the owner of `src/fea/ccx`.** The advice that names the in-house option is left out for frictional
contacts (`if all(contact.kind != "frictional")`, uncommitted). After B it can include them.

**2026-12-25, final lists.** All in `src/fea/nonlinear` or `tests/nonlinear`; no file is in two lists and none is outside the
folders of this stream. B needs from A only what "What B may rely on" names, and `friction=True`.

- **A, code:** `contact.py`, `driver.py`, `extras.py`.
- **A, tests:** `test_friction_bitwise.py`, `friction_records.json`, `test_friction_patch.py`, `test_friction_tangent.py`,
  `test_friction_history.py`, `test_friction_sliding.py`, `test_friction_driver.py`, `test_friction_card.py`, `contact_cases.py`
  (helpers only), `test_nonlinear_extras.py` (two more keys).
- **B, code:** `study.py`, `restart.py`, `__init__.py`.
- **B, tests:** `test_friction_study.py`, `test_friction_restart.py`, `test_friction_partial_slip.py`, `test_friction_against_ccx.py`,
  `test_contact_study.py` (the `contact_friction` entry of `REFUSED` and `test_more_than_one_problem`; the refusal they pin is what this
  work removes, so the entry becomes a test that the study is accepted).

**2026-12-25, still open.** The ball was not run again for this section; its gates rest on the design's runs. Not run: the card with
an unsymmetric contact tangent, the way to the host when card memory is short, saving and loading a frictional result, thermal
strain, follower loads in-house, different materials, the second test of entry 8 with large deformation, and why entry 9 does
not converge.

## As built: packages A and B, the review and the repair

Built on 2026-12-25 by ten agents: two proposals (the return map with the full tangent; the symmetric part with GMRES), the
judge who wrote the design above, the critic who wrote the amendments, builder A (law, tangent, driver), builder B (study,
restart, benchmarks), one reviewer that could not edit and that used meshes and scripts of its own, and one repair. Beside
them ran the false first increments of the CalculiX contact path and a second look at the repair of the frictionless batch;
their sections are in `stream-1-contact-design.md` and `stream-1-load-history-design.md`. Where this section and the text
above disagree, this section says what the code does.

The whole suite then gave 10897 passed, 5 failed, 5 skipped and 1 expected failure (before the batch: 10612 passed). Four of
the failures are the old ones in another stream's folders, fixed on its branch. The fifth,
`tests/engine/test_gpus.py::test_compute_gpus_prefers_cards_without_a_display`, compares two readings of the card taken a
moment apart; it failed while another build used the card and passes alone.

### What exists now

- `src/fea/nonlinear/contact.py`: the friction law at the existing contact points (elastic stick with the stiffness Kt, a
  Coulomb limit with the pressure of the same iterate, the full unsymmetric tangent), for small and large deformation.
  `FrictionState` (elastic slip, slip, gap and a sliding flag per point) is given to the kernel and never written by it;
  `ContactSet.first_state` and `advance` make it. The friction terms are added in a second pass and only at points with a
  coefficient above 0, so a frictionless contact takes the lines it took. New: `largest_share`, `balance_rest`,
  `ContactSet.sliding_share`, `share_beside_open`, `judge_stop` (`StopJudgement`), the fields `contact_shear` (Pa) and
  `contact_slip` (m), and the report rows `friction`, `stick_stiffness`, `friction_force`, `max_shear`, `sticking_area`,
  `sliding_area`, `friction_used`, `max_elastic_slip` and `pressure_force_share`.
- `src/fea/nonlinear/driver.py`: the driver holds the state and changes it only when an increment is accepted
  (`NonlinearState.contact_elastic`). With friction the linear solver gets a general matrix. A stop is judged and named
  `contact_slides`, with the body and the direction in plain words. Steps carry `meta['sliding_share']`, and
  `sliding_share_beside_open` with `open_contacts` where an open contact could hold the motion. `IncrementReport.n_sliding`;
  summary key `tangents_through_host` when the card had no room for a tangent.
- `src/fea/nonlinear/extras.py`: `nl_contact_stick_stiffness` (default none) and `nl_contact_stick_ratio` (default 1.0, so
  Kt = K).
- `src/fea/nonlinear/study.py`: a study with a frictional contact is solved here when it gives
  `nl_contact_method = 'stiffness'`. Without the key it gets the answer it got before, word for word, and `auto` runs it on
  CalculiX. Notes name the coefficient, the stick stiffness, the order of the loads and the unsymmetric tangent. Checks, only
  with friction: `contact_stick_stiffness` (G / (Kt h), warns above 0.1) and `contact_near_sliding` (warns above 0.95).
- `src/fea/nonlinear/restart.py`: the last step of a stopped run with friction stores the element field
  `contact_elastic_slip_ip`, and a continued run reads it. A record without it is refused (`contact_state_missing`), a
  damaged field with `restart_state_damaged`, another coefficient, stick stiffness or following side with the study-mismatch
  code.
- Tests: eleven files `tests/nonlinear/test_friction_*.py`, `friction_study_cases.py`, and the records
  `friction_records.json` and `friction_study_records.json` of frictionless runs, made before the first edit.

### Measured

By the reviewer, with models and code of its own, unless a builder is named.

- Sticking blocks: stress off uniform by at most 1.6e-12 of P, top shift within 1.3e-12 of the hand value, share
  0.6000000000000004 for a push of 0.6 of the limit. Large deformation: stress 3.5e-4 of P at a strain of 5.5e-4.
- Sliding blocks: friction force over mu N 0.99999999, all 1128 points on the cone to 1e-14. A push of 0.98 of the limit
  holds and 1.02 stops with `contact_slides`. On a tilted plane 0.97 holds and 1.03 stops, direction down the slope.
- Partial slip on a block at 0.85 of the limit: 612 points sliding and 55 sticking, nothing over the cone (2e-15), friction
  force equal to the push to 1e-9 N. The same with plasticity under the contact (345 plastic points).
- Eight load paths at kernel level, either side following, small and large deformation: within 9.4e-12 of mu N of the hand
  values.
- Tangent against central differences: 1.4e-12 to 4.4e-8. Residual powers 1.8 to 2.9 in increments in which no point changes
  its state.
- Restart: float64 within 3.3e-10 of mu P of the unbroken run; float32 within 1.1e-8 away from a turn.
- Cattaneo-Mindlin on two curved bodies, meshes of the reviewer: stuck radius within 1.8 % at 68,778 unknowns, and within
  0.7 % (0.2 % from a push of 0.43 of the limit on) at 194,490 unknowns; extra shift 1.02 to 1.04 of the hand value on the
  finer mesh. Builder B's slow test (119,520 unknowns, 117 s): stuck radius 0.36 %, extra shift 1.7 %, shift at the end of
  the reversal 3.2 %.
- Against CalculiX at equal settings (pushed block, last step, the reviewer's mesh): displacement within 0.034 % and stress
  within 0.21 % of P at Kt/K 1; within 0.37 % and 0.90 % at Kt/K 0.01.
- The card against the host (10,164 unknowns, 2028 points): displacement 1.2e-15 apart, the same iteration counts, 8.3 s
  against 26.3 s.
- Frictionless behaviour: five kinds of run compared with commit 8d10d97 field by field are identical bit for bit. A
  frictional contact with coefficient 0 gives the fields of the frictionless one.
- Press fit pulled out (builder B): share 0.504 at 0.5 and 0.907 at 0.9 of mu p A with the Lame pressure; pulled apart at
  0.992.

### What differs from the design and its amendments

- Order of the stops. A slide that the balance test proves goes before `contact_lost`: at 1.01 of the limit with large
  deformation the last diverged iterate had come apart, and the stop was called lost. If only the share says so,
  `contact_lost` still goes first.
- The balance test uses the exact round cone (non-negative least squares, one column at a time), not a polygon of 64
  directions. It is checked against a linear programme with a polygon of 48 sides.
- `friction_used` near 1 does not mean that a body is about to slide: it read 0.82 for a push of 0.5 mu P on a block that
  spreads under its pressure. `sliding_share` is the measure, and the check says which number it used.
- A second share, `sliding_share_beside_open`. The plan's share counts every contact as closed, so a joint about to slide
  towards an open stop read 0.1 where it stood at 0.975. The check judges the larger of the two and names the open contacts.
  "Open" is judged for a whole contact, not point by point.
- The gate of 1e-8 for histories with an open joint holds with small deformation only. With large deformation the pressure
  acts off centre by the slide, and the test uses the bending bound.
- Restart from float32 at a turn after full sliding: the shear at the points is 1.2e-5 of mu P, above the plan's 1e-6. One
  float32 rounding of the largest movement times Kt gives up to 3.8e-5. The assertion is left out for that one case and the
  number is printed; the displacement holds the gate there, and every other case holds 1e-6.
- Loads that grow together above the limit stop at load factor 0 and leave no state to go on from.
- With large deformation and yielding the joint tilts, so the share is 0.521 where the loads as drawn give 0.5; the measured
  tilt explains it.
- The bit-for-bit records of frictionless runs are compared without the new row key `pressure_force_share`.

### The review, and what was done with it

One reviewer that could not edit: nine findings (four must fix, two should fix, three nits). All were repaired.

- `largest_share` answered infinity for loads below about 1e-4 of what friction can hold, so a body that is only pressed
  had no share and the check spoke of the wrong number (must fix). The motion now has length one in every step.
- `test_an_open_stop_hides_the_share` passed only through that defect (must fix). Replaced by tests on models in which no
  motion is left to friction alone, and in which one is.
- Two gates were wider than the plan's (must fix): the float32 restart at a turn (above), and the force balance of the
  plastic tied case, which now runs with tight controls and asserts 1e-9 (measured 3.8e-13).
- The sliding check ignored a direction that only an open stop would catch (should fix): the second share above.
- The stress against CalculiX was judged on a smaller region than the plan's (should fix). The mesh of the test is finer
  now and the plan's region holds its gates: 0.19 % and 0.12 % against 0.5 %, 0.14 % and 0.55 % against 1 %.
- Nits: the histories with an open joint run with increments of 0.05, 0.25 and 0.5; the words of a refusal and a pull ratio
  are asserted exactly.

The repair also took the five findings of the second look at the frictionless batch, and fixed two defects it met on the
way: the equilibrium check of a part on which nothing acts, and the fall-back to the host when the card has no room for a
tangent, which is now counted and said in a note.

### Left open

- The repair was checked by its author only. A second look belongs in the next batch.
- Close to the sliding limit the answer depends on the number of increments when the part is pressed first and pushed after:
  with 5 increments the shift is 0.2 % off at 0.85 of the limit and 3.3 % off at 0.95. The check warns above 0.95.
- The order of the loads matters. A body pressed and pushed together can fail to converge where pressing first finds the
  equilibrium; the hint of such a stop says so.
- With small deformation a joint that starts with a gap leaves a moment of friction force times gap. A note says it and a
  test pins it.
- The threshold of 0.995 for `contact_slides` rests on small blocks.
- A starting overlap is named as a load of time zero in events only. In a run without a time axis nothing warns.
- No report names a run of friction with follower loads or with bodies of different materials. The fall-back to the host
  was run with a stand-in for a card without room, not with a real shortage.
- CalculiX's default stick slope is K/100, so the two codes agree on micro-slip only when the slopes are set equal. A note
  of the run says so.
- `src/fea/ccx/solve.py` named the in-house contact as a way out only when no contact is frictional. Done; since the third
  look it is named only where the in-house solver would take the study.

### Patch for the owners of other folders, as it stands now

1. `src/fea/studies/preflight.py`: "A contact runs on CalculiX" should add: or in-house with
   `solver.extra['nl_contact_method'] = 'stiffness'`.
2. `src/fea/studies/assumptions.py`, `penalty_contact`: a sticking joint gives a little through a stick stiffness, and the
   answer depends on the order of the loads.
3. `src/fea/studies/gates.py`, table `CHECK_TITLES`: titles for `contact_stick_stiffness` ("Stick stiffness of the
   contact"), `contact_near_sliding` ("Friction in use") and `contact_tension` ("Contact that only presses").
4. `src/fea/core/study.py`, `Contact.friction`: 0 on a frictional contact means no friction in-house; CalculiX refuses it.
5. The field tables of core and results: `contact_shear` (Pa, vector) and `contact_slip` (m, vector). Until then the units
   are in `summary['contact_units']`.
6. `src/fea/studies/run.py`: a frictional study that gives `nl_contact_method` is accepted in-house now.

## As built: the second look at the repair of this batch

One agent that could not edit took `e9066e7` as an export and tried to break the repair. Eight findings, one must fix; all repaired
in the batch of the solver fall-backs.

- **Must fix:** one contact that names both the pressed base and a stop that is still open hid the sliding share (value 0.0000 at
  97 percent of the friction limit). Open is now judged by points, not by contacts (`ContactSet.share_beside_open` returns a
  `BesideOpen`; step meta `open_contacts_in_the_way`).
- `largest_share` stopped after 40 steps and read low where joints carry very different forces (0.897 where the truth was 0.957).
  It is now `share_bounds`: Newton steps with a proven upper bound beside the share, agreeing to 1e-7; checked against a linear
  programme (SciPy HiGHS) and by hand for force ratios down to 1e-9. `sliding_share` of stored frictional results can therefore differ.
- The message of `contact_slides` beside an open stop gives the share and the motion with the open points left out.
- The equilibrium check could not fail for real loads below 1e-4 of the force of the run. The limit is now 1e4 times the residual
  the run reached, between 1e-9 and 1e-4, and where the loads are too small to be checked the check says so.
- A tiny starting overlap no longer raises `load_at_time_zero` unless it makes the part yield by itself.
- The bit-for-bit record of the coarse ball depended on the number of BLAS threads and failed in an export on the recording
  machine. The ball is compared to 1e-9, as the file already does on other machines; the six small records stay bit for bit.
- Words: only contacts whose gap closes along the motion are said to catch the body; the note on `pressure_force_share` names the
  shape functions it uses.

## As built: the third look (repair after `4b8a5fe`)

Two reviewers read `4b8a5fe`. What changed on the side of contact and friction; where this differs from the text above, this holds.

- **A pressing point holds one way only.** A wall behind the body that still pressed by a trace was counted as a hold in both
  directions and hid the share (1e-16 at 97 percent of the limit). A pressing point may now open and may not close, face by face
  (`ContactSet._leaving`). A block that swells against a wall and is pushed away from it reads 0.900, 0.970 and 0.990 where the loads
  give 0.90, 0.97 and 0.99. Pushes beside the middle agree with a linear programme (HiGHS) that puts the condition on every point:
  0.785341, 0.783767 and 0.934719 against 0.785426, 0.783859 and 0.934828, where the programme overstates by up to 3.4e-4 by its 120
  directions. Step meta: `contacts_left_behind`.
- **The upper bound is judged.** Where the share and its bound differ by more than 1e-6, the step has both (`sliding_share_bound`,
  `sliding_share_beside_open_bound`) and `contact_near_sliding` judges the larger. A trace of load on a motion that nothing resists
  leaves the bound at infinity: nothing is proven there. A stop is not named by a bound that lies far above its share.
- **A slide along an open wall is a slide.** A body that turns by a hair closes the wall beside its way by a hair, and the stop was called
  `not_converged`. A contact is in the way only when its gap closes by more than 0.02 of the largest movement (`IN_THE_WAY`). A stop
  that an open contact will catch names the motion, the share and that contact.
- **Equilibrium of an event** is measured by the loads and reactions of the step it judges. The largest reaction of the event hid a doubled
  reaction to a small load beside forces that balance themselves. The event is the measure only where the loads of the step are too
  small to be seen, and the check says so. A difference that is no larger than three times what the iteration left over is a warning
  ("converged too loosely") and neither a pass nor a fail.
- **A starting overlap** is always judged by the state it makes. The shortcut "stiffness times overlap below a tenth of the yield stress"
  missed bending: a plate of 40 x 4 x 1 mm yields at 0.05, and keeps a plastic strain of 1.5e-3 or 2.0e-3 by the size of the first
  increment.
- Round-off is said as "nothing of what friction can hold" and not as a number of 1e-16.

### Patch for the owners of `src/fea/studies/run.py`: an implicit event with the in-house contact

Written by the repair of the third look, as text, and not applied (the file belongs to another stream).

Patch for the owners of src/fea/studies/run.py, not applied to the repository. It lets a quasi_static event with nl_contact_method
reach the in-house nonlinear solver. (a) Before _explicit_cell add: def _implicit_event_in_house(study: StudySpec | None) -> bool:
return (study is not None and StudyType(study.type) is StudyType.QUASI_STATIC and _scheme(study) != "explicit" and
"nl_contact_method" in study.solver.extra). (b) In _inhouse_cell change 'if study_type is StudyType.NONLINEAR_STATIC:' to 'if
study_type is StudyType.NONLINEAR_STATIC or _implicit_event_in_house(study):'. (c) In _pick_backend, after 'row =
AUTO_BACKEND_EXPLICIT.get(study_type, row)', add 'elif _implicit_event_in_house(study): row = ("inhouse", "ccx")'. (d) In run_study
change 'elif study_type is StudyType.NONLINEAR_STATIC:' to 'elif study_type is StudyType.NONLINEAR_STATIC or
_implicit_event_in_house(study):'. Tried on a copy outside the repository: 'auto' and 'inhouse' with the key pick in-house, without
the key and with 'ccx' nothing changes, and one real run_study of the event finished in-house with equilibrium 'pass'. That run also
gave a settings_not_used warning that I did not look into, and the tests of tests/studies were not run with the patch.
