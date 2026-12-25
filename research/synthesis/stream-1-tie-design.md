# Stream 1 (L): ties between separate meshes and constraints that couple several nodes

Design and build plan for main work item 1 of stream L. Written on 2026-12-24 from four code maps, three
competing designs (elimination, Lagrange multipliers / mortar, penalty / Nitsche), three judges and one synthesis.

**One gap in the process.** The text handed to the judges and to the synthesis was cut by length, so the penalty
design and the end of the multipliers design were not judged. The section "Late check of the unjudged text" at the
end of this file records what a separate check of that text found.

## Decision

Hybrid, as all three judges recommended: the elimination design's architecture (a general constraint relation composed on top of the unchanged support map, giving one reduced symmetric positive definite system) with the multipliers design's dual-mortar weights as the default tie weights. CalculiX-style node-to-face collocation is kept as a second, named method for parity with *TIE only. A saddle-point (multiplier) solve exists only as a test oracle. Nodes are never moved and no gap correction is applied. Scope caveat at the time of writing: only two designs reached the synthesis (the multipliers text was cut off inside its test list; the third design and part of the nonlinear code map never arrived). The late check at the end of this file has since judged the third design: the decision stands, with amendments.

## Why

1. Elimination keeps T^T K T, T^T M T and T^T K_g T symmetric positive definite, so cuDSS, CHOLMOD, MUMPS, SuperLU, the modal and buckling eigen solvers and the default SPD linear solver are untouched; multipliers would make every system indefinite. 2. Collocation (the *TIE twin) fails the patch test on non-matching TET10 meshes; I reproduced szz/p = 0.8321 to 1.0939 at 2:3, the same band the repo records for CalculiX (-17 %/+9 %). Dual mortar weights on the same meshes gave szz/p = 1.000000 with other stresses at 4.9e-15 p, row sums 1 to 4.4e-16, six zero-energy modes and tie forces summing to 3.4e-16. 3. Disputed points checked in code: the silent path in src/fea/nonlinear/frame.py (axis-aligned branch accepts a foreign map) is real; inhouse.option_problem accepts only booleans and whole numbers, so tie keys get their own parser; gpu_element.py casts indptr to int32 with no check; run.py strips contacts before the in-house run; the driver state update (now lines 657-658) lacks the moved-master term in both designs; steps_linear refuses every contact and a test pins it, so parity decks are hand-written in tests. 4. New evidence that overturns a judge preference: the parent-tetrahedron/affine gap correction restores rigid motion but breaks the patch test (0.943 to 1.187 at a gap of 2.5 % of the edge), so it is dropped; plain weights stay exact for a uniform gap; a wedge gap costs 0.4 % stress but leaves rigid modes at 2.6e-5 of the seventh eigenvalue, hence two named refusals. 5. A 5 % corner cut makes the mortar D negative, so partial overlap is refused rather than approximated. 6. ccx/solve.py already treats moved nodes as MESH_MISMATCH, which supports never moving nodes. Nothing in the repository was changed and the test suite was not run; all numbers come from in-memory prototypes on two_blocks meshes.

## Judges

| Lens | Elimination | Multipliers | Recommended |
|---|---|---|---|
| numerics | 5 | 8 | Hybrid: the multipliers design's dual mortar weights (condensed, never a saddle point in a solver) carried by the elimination design's constraint algebra and reporting. Note: only two designs reached me; the task text was cut off inside the multipliers test list, so the third design and most of the code maps were not received and are not scored. |
| fit | 8 | 6 | Hybrid: the 'elimination' design as the architecture and delivery order, with the dual-mortar weight builder from 'multipliers' added as a second producer of the same weight rows |
| verification-and-reuse | 6 | 8 | Named hybrid "mortar weights on the general relation": the multipliers design's dual mortar weight builder as the default for bonded contact, placed inside the elimination design's constraint layer (NodeRelation to DofRelation to the two-stage map), with node-to-face collocation kept as a second selectable builder for tight comparison with CalculiX *TIE. If only one design may be taken unchanged, take multipliers, with partial overlap refused by name until it is repaired. |

## Design

Root for every path: .

RELATIONS (new src/fea/fem/mpc.py). NodeRelation(n_nodes, dependent, weights, area, shift): dependent node ids; weights CSR (n_dep x n_nodes), one scalar per node, rows sum to 1; area = mortar D per dependent node (sums to the tied area); shift (n_dep, 3) = dependent position minus weighted position of its masters. It knows nothing about the field: displacement expands it with a 3x3 identity, temperature uses it as it is. DofRelation(n_dof, dependent, weights, offset, n_extra=0) is the general form u[dependent] = weights @ u + offset, with DofRelation.from_nodes(rel, ndim). resolve() substitutes chains, merges identical duplicates and raises mpc_cycle or mpc_conflict; n_extra > 0 raises mpc_extra_unknowns.

COMPOSED MAP. compose(supports, relation) -> TiedConstraints. F = supports.T is the support map exactly as build_constraints makes it today. Its columns split into F_k (touch no dependent dof) and F_d (lie wholly on dependent dofs); a column that straddles raises mpc_on_oblique_node (impossible for node relations). With B the square matrix holding the relation rows: T = (I + F_d F_d^T B) F_k and u0 = u0s + F_d F_d^T (B u0s + offset - u0s). A support on a dependent node therefore wins in the directions it holds, oblique or not, on either side, with no special case. TiedConstraints(Constraints) adds supports, relation, F_d, B, reports; free_dofs is None, so reduce_matrix takes the existing T^T A T branch. Overridden: reactions (r = K u - f; lam = F_d^T r; tau = F_d lam - B^T F_d lam; R = (I - F F^T)(r - tau); today's projector is wrong for a map that is not orthonormal), rigid_body_modes (per-body rigid modes that satisfy the map, so a uniform gap still counts six), summary (adds ties). New: tie_forces, tie_resultants, near_nullspace(modes), the last also added to plain Constraints as today's T.T @ modes. ScalarReduction(relation, fixed, values) has the members of thermal._Reduced (free, fixed, reduced matrix, rhs, expand, residual), and joint_conductance(relation, h) = J^T diag(h * area) J with J = [I, -weights]: this is what the heat stream takes.

TIE BUILDER (new src/fea/fem/ties.py). EXTRA_OPTIONS and tie_options(study, prefix='tie_') read and check three keys of study.solver.extra: tie_method ('mortar' default, 'collocation'), tie_dependent ('auto', 'a', 'b'), tie_position_tolerance (a length; default 2.5 % of the dependent side's mean edge). The nonlinear path reads the same keys with prefix nl_tie_, registered in src/fea/nonlinear/extras.py. plan_ties(mesh, study, options) judges each bonded contact in this order: the sides share every node of the smaller side -> nothing to build (the 'already one mesh' case, also for one face named twice); tie_same_face; tie_same_body; tie_partly_shared_nodes; dependent side by choose_dependent (moved here from src/fea/ccx/contact.py, which imports it back, so both engines choose alike); cKDTree search; projection along the dependent facet normal; tie_faces_apart; tie_curved_interface; tie_node_tied_twice. Two weight builders return a NodeRelation. mortar_weights: dual functions on the modified TRI6 basis (alpha = 1/5), element matrix A_e = D_e M_e^-1, master triangles clipped against each dependent triangle (Sutherland-Hodgman), fan triangles, tri_rule_degree(4), D = row sums of M, nodal weights G D^-1 M. collocation_weights: TRI6 shape functions at the projected point, the twin of CalculiX *TIE, reported with a warning. Mortar needs every dependent element covered to COVER_MIN (0.999 to start); otherwise the sides are swapped when the other side is covered and the side was not forced, else tie_partial_overlap; D <= 0 or a weight above WEIGHT_MAX raises tie_bad_weights. TieReport per tie: method, dependent side and why, tied/total nodes, least cover, max_shift, shift_spread, transfer_defect (how far a uniform pressure is from being handed over exactly; round-off for mortar), weights per row, largest weight, swapped. A shift_spread above 1e-6 of the dependent edge raises tie_shift_free_body when the tied assembly has free rigid motion, and tie_shift_large_rotation in a large-deformation run; otherwise it is a note. build_tied_constraints(mesh, study, *, time=None, require_restraint=None) has the signature of build_constraints, returns its result untouched (type Constraints) when no contact needs a tie, else compose(...) with the restraint check made on the composed map. unsupported(study, mesh, *, given_temperature=False) is the one rule that the builder, the nonlinear adapter and, after the patch, run.py, preflight.py and thermoelastic.py ask; plans are cached per mesh and contact list.

LINEAR STUDIES. No solver change: constraints.reduce, reduce_matrix, expand and reactions are the calls made today. Until the patch lands, tests run the same chain with L-owned calls (assemble_stiffness, assemble_loads, strain_stress_ip, fea.solvers).

NONLINEAR (new src/fea/nonlinear/reduction.py). The driver keeps fixed set, free set and local axes from constraints.supports. Reduction is the identity; TieReduction holds Tc = [I; C] on the free set (C carries the local axes of oblique nodes) and c0, with restrict(v) = Tc^T v, expand(dq) = Tc dq, held_shift(u, lam) = C u_k + lam c0 - u_d, tangent(k_ff) (SciPy triple product written into a pattern fixed once from an all-ones product, positions by int64 keys, so refactorize always sees one pattern), diagonal positions, and tie_pattern_too_large. In driver.py the predictor becomes rhs = -r[free] - K_fc duc - K_ff e, the solve runs on restrict(rhs), the state update is u[free] += Tc dq + e, and norms, force_scale, the low-rank term and the diagonal shift use restricted vectors. With a tie the tangent is assembled on the host, and the result says so. arclength.py uses the same object; a moved master under arc length raises tie_arc_length_moved_master. frame.py raises multi_point_constraints on both branches for a map the reduction did not build.

## Refused by name in the first version

- multi_point_constraints: the nonlinear driver is handed a coupling map that the tie machinery did not build. Raised on both branches of supports_from_constraints (the axis-aligned branch accepted such a map silently until now).
- mpc_cycle: relations that define a dof through itself (a depends on b, b on a).
- mpc_conflict: one dependent dof given by two relations with different weights (identical duplicates are merged).
- mpc_extra_unknowns: a relation with added unknowns (reference node, rigid pilot, n_extra > 0).
- mpc_on_oblique_node: a dof-level relation on one component of a node whose oblique support column straddles dependent and kept dofs. Node relations (ties) never hit it.
- tie_same_face: a face on both sides of a bonded contact that is not fully shared.
- tie_same_body: both sides on one body with nodes not shared. The study layer keeps reporting it under today's code contact_not_supported, which existing tests pin.
- tie_partly_shared_nodes: the two sides share some but not all nodes of the smaller side.
- tie_faces_apart: no dependent node within tie_position_tolerance of the other side.
- tie_partial_overlap: mortar, and neither side is covered by the other, or the side forced by tie_dependent is not covered. As built the limit is COVER_FLOOR = 0.9, not COVER_MIN (see "As built: packages 1 and 2"). Hint: tie_method 'collocation', or imprint the face.
- tie_curved_interface: as built, a side with a mid node out of the plane of its facet, a CAD face whose facets do not lie in one plane, or facets not parallel to the facets they overlap. An edge curved inside the plane is not refused. Stays until the curved measurement in package 7 passes its gates.
- tie_node_tied_twice: a node that is dependent in two ties (three bodies meeting at an edge).
- tie_bad_weights: a mortar row with D <= 0 or a weight above WEIGHT_MAX after the cover check (safety net, never a silent bad row).
- tie_shift_free_body: gap or offset that varies over the interface by more than 1e-6 of the dependent edge while the tied assembly has free rigid motion (free-free modal).
- tie_shift_large_rotation: the same varying shift in a nonlinear run with large_deformation.
- tie_arc_length_moved_master: arc-length control with a tie whose masters carry a prescribed nonzero displacement (c0 not zero).
- tie_pattern_too_large: the reduced tangent pattern has 2^31 or more entries (the same check is added to the int32 cast in gpu_element.py).
- thermal_tie_not_supported: thermal studies, and thermal_stress whose temperatures are solved, across a tie. The heat stream lifts it with ScalarReduction. thermal_stress with given temperatures runs.
- tie_option_invalid (InputError): unknown value for tie_method, tie_dependent or tie_position_tolerance, or their nl_tie_ twins.
- contact_not_supported (unchanged): frictionless and frictional contact in the in-house linear and nonlinear solvers.
- ccx_contact_in_linear_study (unchanged): the product CalculiX linear decks still take no contact; *TIE in linear CalculiX steps exists only in hand-written test decks.
- Explicit engine: its existing refusal of a tie between separate meshes is unchanged.
- Not a refusal but said in the result: with a tie the nonlinear tangent is assembled on the host instead of on the card; collocation prints its transfer defect and a warning that interface stress can be wrong by tens of percent.

## Work packages

### Package 1: General multi-node constraint machinery

**Goal.** Relations between any dofs, the composed reduction map on top of the unchanged support map, tie-aware reactions and the scalar reduction for the heat stream, all with closed-form tests. No existing study changes: build_constraints is not touched and nothing calls the new code yet.

**Files:** `src/fea/fem/mpc.py`, `src/fea/fem/constraints.py`, `src/fea/nonlinear/frame.py`, `tests/fem/test_mpc.py`, `tests/nonlinear/test_general_supports.py`

**Can run at the same time as package(s):** 2

**Steps**

1. List every reader of Constraints.T, free_dofs and fixed_dofs (today: fem/constraints.py, nonlinear/frame.py, studies/inhouse_structural.py, explicit/study.py, explicit/study_plan.py) and note which assume an orthonormal T. None is changed here.
2. Write NodeRelation, DofRelation (from_nodes, resolve), compose, TiedConstraints (keyword-only added fields) and ScalarReduction with joint_conductance in mpc.py, as in the design. u0 uses the general form u0s + F_d F_d^T (B u0s + offset - u0s).
3. TiedConstraints: reactions, tie_forces, tie_resultants, near_nullspace, rigid_body_modes from per-body rigid modes, summary with ties.
4. constraints.py: add Constraints.near_nullspace(modes) returning T.T @ modes. Nothing else changes.
5. frame.py: on the axis-aligned branch check that T is a plain selection of free dofs, else raise NotSupportedError code multi_point_constraints with the hint of the oblique branch. A TiedConstraints given to the driver raises the same code until package 6.

**Tests**

1. Saddle-point oracle: random SPD K (n = 60), 8 relation rows, axis-aligned supports: reduced solve equals the u block of the row-scaled saddle-point solve within 1e-10 relative; eigvalsh of the saddle matrix has exactly one negative eigenvalue per constraint row.
2. Reduced matrix: |A - A^T| max <= 1e-14 |A| max and Cholesky succeeds.
3. resolve: chain a->b->c equals direct substitution within 1e-15; identical duplicates merged; differing duplicates raise mpc_conflict; a<->b raises mpc_cycle; n_extra = 1 raises mpc_extra_unknowns.
4. Support wins: a fully fixed dependent node has exactly the support value (0 absolute); with a frictionless support on a rotated mesh the normal component is zero within 1e-12 |u| max and the tangential components equal the tie value within 1e-12; the whole solution is unchanged by rotating the problem within 1e-10.
5. Reactions: zero at every dof without a support within 1e-10 of the largest nodal load; sum of reactions plus sum of loads zero within 1e-10 |f|; tie forces sum to zero within 1e-12 |f|.
6. ScalarReduction closed form: chain of 5 conductances, node 2 tied to the mean of nodes 1 and 3, end temperatures fixed: temperatures equal the hand solution within 1e-13.
7. frame: an axis-aligned Constraints whose T got one off-node entry raises multi_point_constraints (the branch that was silent); the existing test at tests/nonlinear/test_general_supports.py line 160 is unchanged.
8. tests/fem/test_constraints_build.py and tests/fem/test_constraints_review.py pass with no edit.

**Done when.** pytest tests/fem/test_mpc.py tests/nonlinear/test_general_supports.py tests/fem/test_constraints_build.py tests/fem/test_constraints_review.py passes, and the whole suite passes with no existing test edited.

### Package 2: Tie builder: search, projection, side choice, weights, refusals

**Goal.** From a mesh and a study to a NodeRelation per bonded contact, by mortar (default) or collocation, with the report and every refusal by name. build_tied_constraints and unsupported exist and are tested; nothing in the product calls them yet.

**Files:** `src/fea/fem/ties.py`, `src/fea/ccx/contact.py`, `tests/fem/test_ties_weights.py`, `tests/fem/test_ties_build.py`, `tests/fem/tie_cases.py`, `tests/ccx/test_contact_cards.py`

**Can run at the same time as package(s):** 1

**Steps**

1. Move the side description (_Side, _side, supported_nodes), choose_dependent, MESH_TIE_TOL and AREA_TIE_TOL to fem/ties.py; ccx/contact.py imports them back under the same names. No card changes.
2. EXTRA_OPTIONS table and tie_options(study, prefix) with its own checks (InputError tie_option_invalid).
3. Dual basis for a flat TRI6: tri6_modified, the constant 6x6 matrix A_e, tri6_dual.
4. plan_ties with the order of checks of the design (fully shared first, so one face named twice stays 'already one mesh'), cKDTree search, projection, flatness test, cover per dependent element, side swap.
5. collocation_weights and mortar_weights, TieReport, transfer_defect.
6. tie_relation, build_tied_constraints (needs package 1 merged), unsupported with a per-mesh plan cache.
7. Cover sweep as a test (edge strip and corner cut); fix COVER_MIN at 0.999 or higher from it. It may only ever be raised.

**Tests**

1. Dual basis: integral of modified corner function = 2A/15 and mid function = A/5 within 1e-14 A; biorthogonality within 1e-13 A; dual functions sum to 1 within 1e-13 at 20 random points; cond(M_e) = 11.35 +/- 0.01.
2. Mortar weights on two_blocks 2x2x1 under 3x3x1 and 3x3x1 under 5x5x1, both dependent sides: row sums 1 within 1e-13; linear fields reproduced within 1e-13 of the side length; min D > 0; areas sum to the tied area within 1e-13; transfer_defect <= 1e-13.
3. Matching meshes with separate nodes (2x2x1 under 2x2x1): every dependent node has weight 1 on its twin and 0 elsewhere within 1e-13.
4. Collocation weights: each row equals tri6_shape at the projected point within 1e-14; on 2:3 the transfer_defect is above 1e-2 and the warning is in the report.
5. Side choice: fea.ccx.contact.choose_dependent is fea.fem.ties.choose_dependent; tests/ccx/test_contact_cards.py and tests/ccx/test_ccx_only_results.py pass unchanged.
6. Each refusal asserts code and a non-empty hint: tie_same_face, tie_same_body, tie_partly_shared_nodes, tie_faces_apart (gap twice the tolerance), tie_partial_overlap (upper block shifted half a side; the same case with collocation builds and reports tied/total), tie_curved_interface (one mid node moved 1e-3 edge off its chord), tie_node_tied_twice, tie_bad_weights (COVER_MIN patched to 0.9 on a 5 % corner cut), tie_option_invalid.
7. Fully shared sides, and face x1 named on both sides of a one-body box: type(build_tied_constraints(...)) is Constraints and equals build_constraints output exactly.
8. Cover sweep reproduces D_covered/D_full: corner cut at 99.93 % cover gives 0.969 +/- 0.002, at 94.97 % it is negative; assert COVER_MIN >= 0.999.
9. unsupported(study, mesh) returns the same code that build_tied_constraints raises, for every case above; swapped is True when only the other side is covered.

**Done when.** pytest tests/fem/test_ties_weights.py tests/fem/test_ties_build.py tests/ccx/test_contact_cards.py tests/ccx/test_ccx_only_results.py passes, and the whole suite passes with no existing test edited.

### Package 3: Linear static across a tie, through L-owned calls

**Goal.** Prove the tied static solve on non-matching meshes against closed forms, an oracle and a manufactured solution, before any study-layer change.

**Files:** `tests/fem/test_ties_static.py`, `tests/fem/tie_cases.py`, `src/fea/fem/mpc.py`, `src/fea/fem/ties.py`

**Can run at the same time as package(s):** 4, 5, 6

**Steps**

1. tie_cases.solve_static(mesh, study, materials): build_tied_constraints, assemble_stiffness, assemble_loads, constraints.reduce, a fea.solvers direct solve, expand, reactions, strain_stress_ip. This is the chain of inhouse_structural._solve_static with L-owned calls only.
2. Patch, gap, reaction, joint-force, oracle and matching-mesh tests below; fix what they find in mpc.py and ties.py.
3. Add the note threshold SHIFT_NOTE = 0.025 (max_shift over dependent edge) and its wording to the report.
4. Manufactured-solution run with fea.verify.mms (elastic_field, body_force_vector, traction_vector, energy_error, l2_error) on three levels.

**Tests**

1. Non-matching patch test, two_blocks 2:3 and 3:5, each with tie_dependent 'a' and 'b': stress zz equals the applied pressure at every integration point of both bodies within 1e-10 p, every other component <= 1e-10 p, displacement equals the closed form within 1e-10 |u| max.
2. The same with a uniform gap of 1 % and 2.5 % of the dependent edge: 1e-10 p.
3. Wedge gap 0 to 2.5 %: stress within 0.5 % of p (measured 0.39 %), shift_spread above its tolerance and the note present.
4. Reactions zero away from supports within 1e-10 of the total load; resultant on the held face equals p A within 1e-10; tie_resultants normal force equals p A within 1e-10, in-plane parts <= 1e-10; tie forces sum to zero within 1e-12.
5. Zero gap: the six rigid modes lie in the range of T (least-squares residual <= 1e-12).
6. Saddle-point oracle on the 2:3 mesh under bending and shear: displacement equal within 1e-9 relative.
7. Matching meshes with separate nodes, tied, against the merged mesh (merge_meshes helper): displacement equal within 1e-10 relative.
8. Manufactured solution (trigonometric displacement) across the tie, ratios 2:3, 4:6, 8:12: energy-norm order >= 1.8 and L2 order >= 2.5 between the two finest levels.
9. Collocation on 2:3: szz/p minimum 0.8321 and maximum 1.0939 within 5e-4 (pins the known defect of the *TIE twin).
10. Default SPD solver and SuperLU give the same displacement within 1e-10 relative.

**Done when.** pytest tests/fem/test_ties_static.py passes and the whole suite passes with no existing test edited.

### Package 4: Modal and buckling across a tie

**Goal.** Reduced mass and geometric stiffness through the composed map, the rigid-mode count that the modal gate compares with, and the refusal for a varying shift on a free body.

**Files:** `tests/fem/test_ties_eigen.py`, `src/fea/fem/mpc.py`, `src/fea/fem/ties.py`

**Can run at the same time as package(s):** 3, 5, 6

**Steps**

1. Finish TiedConstraints.rigid_body_modes: singular values of (I - T T^+) applied to the per-body rigid modes, T^+ through a sparse solve with T^T T.
2. build_tied_constraints raises tie_shift_free_body when shift_spread > 1e-6 of the dependent edge and the composed map leaves free rigid motion.
3. Tests call fea.solvers.eigen modal and buckling with reduce_matrix(K), reduce_matrix(M), reduce_matrix(K_g) and the static factorisation, as inhouse_structural does.

**Tests**

1. Free-free two blocks tied 2:3, zero gap and uniform gap 2.5 %: the eigen solve flags exactly six rigid modes, constraints.rigid_body_modes == 6, the same count as the merged conforming block.
2. Wedge gap on the free-free pair raises tie_shift_free_body; the same pair with a support that removes all rigid motion builds with a note.
3. Reduced mass: Cholesky succeeds; total mass seen by a rigid translation equals density times volume within 1e-12.
4. Matching meshes tied against the merged mesh: first 6 elastic eigenvalues equal within 1e-8 relative (eigen tolerance 1e-12).
5. Cantilever of two tied halves, (4,2,2) against (6,3,3) divisions, L/h = 20: first bending frequency within 1 % of the Euler-Bernoulli closed form.
6. Buckling, fixed-free column of two tied halves, L/h = 20: matching-tied equals merged within 1e-8 on the first factor; 2:3 within 1 % of pi^2 E I / (4 L^2); the static factorisation is reused (one factorisation recorded).
7. Reduced K_g symmetric within 1e-14 of its largest entry.

**Done when.** pytest tests/fem/test_ties_eigen.py passes and the whole suite passes with no existing test edited.

### Package 5: Thermal stress with given temperatures, and the scalar piece for the heat stream

**Goal.** Thermal stress across a tie when the temperatures are given, tested through L-owned loads and recovery; the scalar reduction and joint conductance proven on a conduction problem so the heat stream can take them as they are.

**Files:** `tests/fem/test_ties_thermal_stress.py`, `src/fea/fem/mpc.py`, `src/fea/fem/ties.py`

**Can run at the same time as package(s):** 3, 4, 6, 7

**Steps**

1. Tests use assemble_loads(..., delta_t_nodal=, thermal_degree=) and strain_stress_ip(..., delta_t_nodal=) with build_tied_constraints; thermoelastic.py is not touched here.
2. unsupported(..., given_temperature=False) returns thermal_tie_not_supported for thermal studies and for thermal_stress with solved temperatures.
3. Finish ScalarReduction and joint_conductance; the scalar test builds a Laplace matrix in the test from tet10_grad (or imports the conduction assembly read-only).

**Tests**

1. Free expansion, tied 2:3 blocks, uniform temperature rise, sliding supports: stress <= 1e-10 E alpha dT at every integration point; displacement equals alpha dT x within 1e-10.
2. Restrained in z between two held faces, sides free, one material: stress zz = -E alpha dT within 1e-10.
3. Two materials with different E, equal alpha, nu = 0, restrained in z: stress zz equals -alpha dT (h1 + h2) / (h1/E1 + h2/E2) within 1e-10 in both bodies.
4. thermal and thermal_stress with solved temperatures: unsupported returns code thermal_tie_not_supported with a hint.
5. Scalar patch test: steady conduction through two tied 2:3 blocks with fixed temperatures on the outer faces: temperature linear within 1e-10 of the difference and flux k dT / h within 1e-10.
6. joint_conductance: the two blocks joined by conductance h_c only: flux equals dT / (h1/k + 1/h_c + h2/k) within 1e-10.

**Done when.** pytest tests/fem/test_ties_thermal_stress.py passes and the whole suite passes with no existing test edited.

### Package 6: Nonlinear static across a tie (taken only when asked for by key)

**Goal.** The driver, arc length and the study adapter work on the reduced unknowns of a tie, end to end through run_nonlinear_study, with no change for runs without a tie and no change of dispatch for existing studies.

**Files:** `src/fea/nonlinear/reduction.py`, `src/fea/nonlinear/driver.py`, `src/fea/nonlinear/arclength.py`, `src/fea/nonlinear/frame.py`, `src/fea/nonlinear/study.py`, `src/fea/nonlinear/extras.py`, `src/fea/nonlinear/restart.py`, `src/fea/nonlinear/gpu_element.py`, `tests/nonlinear/test_tie_reduction.py`, `tests/nonlinear/test_tie_study.py`

**Can run at the same time as package(s):** 3, 4, 5

**Steps**

1. reduction.py: Reduction (identity; restrict and expand return their argument) and TieReduction as in the design, with unit tests first.
2. driver.py _Solver: build self.reduction from the constraints (frame and fixed set from constraints.supports). Route solve, solve_again, force_scale, line_search, attempt (both residual norms and the state update at today's lines 657-658), _result_step and _summary through it. Predictor rhs = -r[free] - K_fc duc - K_ff e; state u[free] += Tc dq + e.
3. free_tangent: with a tie take the host k_ff and reduction.tangent; add the note that the tangent was assembled on the host.
4. arclength.py: tangent_load, correct (state function and norms), buckling_mode and check_bifurcation through the reduction; c0.any() raises tie_arc_length_moved_master.
5. study.py: _contact_problems asks fea.fem.ties.unsupported and accepts a tie only when nl_tie_method is set (without it today's sentence stays, so backend auto still sends such studies to CalculiX); run_nonlinear_study calls build_tied_constraints; large_deformation with a varying shift raises tie_shift_large_rotation; the summary gains ties.
6. extras.py: nl_tie_method, nl_tie_dependent, nl_tie_position_tolerance. restart.py: tie plan (dependent ids and a hash of the weights) into the input marks.
7. gpu_element.py: raise instead of overflowing when indptr does not fit int32.

**Tests**

1. Reduced tangent equals SciPy Tc.T @ K @ Tc within 1e-12 |K| max at two different states; indices and indptr identical between the states, explicit zeros kept; the second factorisation goes through refactorize.
2. Runs without a tie: Reduction().restrict(v) is v and expand(v) is v; tests/nonlinear passes with no existing test edited.
3. Linear limit: nl_model linear_elastic on tied 2:3 blocks equals the linear tied solve of package 3 within 1e-8 in displacement and reactions, one iteration per increment.
4. Patch: neo-Hookean and J2 uniaxial across the tie: stress uniform within 1e-8 p at every integration point; equivalent plastic strain uniform within 1e-8.
5. Objectivity, large_deformation, zero gap and uniform gap 2.5 %: bottom face driven to a rigid rotation of 30 degrees in 5 increments: Cauchy stress <= 1e-8 E everywhere at the end; with zero gap the upper block follows the rigid motion within 1e-9 of the side.
6. Wedge gap with large_deformation raises tie_shift_large_rotation.
7. Moved master: the master face prescribed to move by d: dependent nodes show lam d within 1e-12 d at every increment, and a linear material converges in one iteration.
8. Inertia: negative pivots reported equal the negative eigenvalues of the dense reduced tangent (eigvalsh) on a stable case (0) and on a column past its buckling load.
9. Arc length with c0 = 0 on a linear material equals the load-controlled answer within 1e-8; with c0 != 0 it raises tie_arc_length_moved_master.
10. Adapter: supported is (True, '') with nl_tie_method 'mortar' and today's sentence without it (tests/nonlinear/test_study_adapter.py lines 191-195 unchanged); run_nonlinear_study end to end: equilibrium check passes, reaction resultant equals the load within 1e-8, summary has ties.
11. Restart with the same tie reproduces the final displacement within 1e-12 relative; a changed nl_tie_method is refused by the existing input-mark rule.
12. Card against CPU elements (marked gpu): displacement within 1e-9 relative.

**Done when.** pytest tests/nonlinear passes including test_tie_reduction.py and test_tie_study.py, and the whole suite passes with no existing test edited.

### Package 7: CalculiX parity and the curved-interface measurement

**Goal.** Show that collocation is the *TIE twin (which proves search, projection, side choice, reduction and reactions against an independent code), put a loose cross-check on mortar, and measure a curved joint to decide whether tie_curved_interface can be narrowed.

**Files:** `tests/ccx/test_tie_parity_ccx.py`, `tests/fem/test_ties_curved.py`, `src/fea/fem/ties.py`

**Can run at the same time as package(s):** 5, 8

**Steps**

1. Write decks by hand in the test with the helpers of tests/ccx/test_steps_nonlinear_helpers.py (full_deck, model_cards, boundary_cards): *SURFACE and *TIE with our chosen dependent side as the slave. The product deck writers and steps_linear._contact_refusals are not changed.
2. Static, frequency, buckle and nonlinear decks at zero gap. If CalculiX 2.24 refuses or ignores *TIE in a frequency or buckle step, the test skips with that reason and the item stays open.
3. Curved measurement: thick cylinder under internal pressure made of two concentric tied rings with non-matching meshes, three mesh levels, with the curved refusal bypassed by a test-only switch.
4. If every curved gate below passes, replace tie_curved_interface by the measured faceting limit in this package; if not, keep the refusal and record the numbers.

**Tests**

1. Collocation against *TIE, 2:3 blocks under bending and shear (marked ccx): nodal displacement within 1e-6 of |u| max, reaction resultants within 1e-6, integration-point stress within 1e-6 of its maximum.
2. fea.ccx.contact.plan_contacts with ccx_contact_bonded_method 'tie' picks the same dependent side as plan_ties for the same study.
3. Mortar against *TIE on the tied cantilever: tip displacement within 2 %, labelled a cross-formulation check, not parity.
4. Collocation against *FREQUENCY with *TIE: first 5 frequencies within 1e-6 relative; against *BUCKLE: first factor within 1e-6.
5. nl_tie_method 'collocation' against *STATIC with *TIE: small-strain J2 displacement within 1e-6 and equivalent plastic strain within 1e-5; with NLGEOM displacement within 2 %.
6. Curved gates: bore displacement within 1e-3 and bore stresses within 5 % of the Lame closed form, energy-error order >= 1.5 over the three levels, radial stress jump across the tie <= 5 % of the pressure.

**Done when.** pytest -m ccx tests/ccx/test_tie_parity_ccx.py and pytest tests/fem/test_ties_curved.py pass on a machine with CalculiX 2.24, and the whole suite passes.

### Package 8: Other-stream patch, default switch, end-to-end studies and a verification case

**Goal.** The in-house linear studies and the nonlinear study take a bonded contact between separate meshes from the study layer, the check and the table say the same as the solver, and one verification case holds it.

**Files:** `src/fea/nonlinear/study.py`, `tests/nonlinear/test_study_adapter.py`, `tests/nonlinear/test_tie_study.py`

**Files of another stream:** `src/fea/studies/run.py`, `src/fea/studies/inhouse_structural.py`, `src/fea/studies/inhouse.py`, `src/fea/studies/extras.py`, `src/fea/studies/preflight.py`, `src/fea/fem/thermoelastic.py`, `tests/studies/test_preflight_tried.py`, `tests/commands/test_study_check_answers.py`, `tests/studies/test_tie_studies.py`, `src/fea/verify/cases/tied_patch_uniaxial.py`, `src/fea/verify/cases/registry.py`

**Can run at the same time as package(s):** 7

**Steps**

1. Hand the patch of other_stream_patch to the owning stream as one review; land it together with the test edits it names.
2. L side, same commit: study.py takes a tie by default (the opt-in of package 6 goes); the same-body sentence keeps the words 'do not share their nodes', so tests/nonlinear/test_study_adapter.py lines 191-195 pass unchanged.
3. Add tests/studies/test_tie_studies.py (run_study, supported, check_study on the two_boxes fixture of tests/studies/test_preflight_tried.py).
4. Add the verification case tied_patch_uniaxial (two boxes, mesh.conformal_interfaces false, bonded contact) to the registry at tier T0, with the targets and TOL_PATCH of patch_uniaxial.

**Tests**

1. run_study, backend auto, static, modal, buckling and thermal_stress with a given temperature on two separate boxes with a bonded contact: runs in-house; a provenance note names the tie; result.study keeps the contact; summary ties[0] method is 'mortar'; the equilibrium check passes.
2. Static on two_boxes() equals the run on two_boxes(shared=True) within 1e-9 relative in displacement (matching meshes).
3. supported(): inhouse is 'yes' for static, modal and buckling with a bonded contact between separate bodies; thermal is 'no' with code thermal_tie_not_supported; the one-body x0/x1 case keeps code contact_not_supported and its hint, so tests/studies/test_run_dispatch.py passes with no edit.
4. check_study has no failing backend_support for those studies; tests/studies/test_preflight_tried.py rows for static and modal with separate meshes flip to taken, the thermal_stress row with solved temperatures stays refused.
5. solver.extra tie_method 'collocation' is accepted and reported; an unknown value raises tie_option_invalid; setting_not_used does not flag tie keys in static, modal, buckling and thermal_stress and does flag them elsewhere.
6. nonlinear_static with a bonded contact between separate meshes on backend auto runs in-house (provenance); backend 'ccx' still writes *TIE (tests/ccx/test_ccx_direct_and_tie.py unchanged).
7. tests/fem/test_thermoelastic.py passes with no edit (its same-body contact keeps code contact_not_supported).
8. Verification case tied_patch_uniaxial meets every TOL_PATCH target.

**Done when.** pytest tests/studies tests/commands tests/fem/test_thermoelastic.py tests/nonlinear passes, the verify runner passes tied_patch_uniaxial, and the whole suite passes.

## Patch in folders of another stream

Smallest edits, one review. Line numbers are as read on 2026-12-24 and other agents are editing, so find each by function name. Everything in packages 1 to 7 is testable without this patch (fem-level chain for the linear studies, run_nonlinear_study for the nonlinear one).

1. src/fea/studies/run.py, _contact_problem (about lines 379-407): replace the 'common < smaller' branch by a call to fea.fem.ties.unsupported(study, mesh, given_temperature=...). None -> no problem. For tie_same_face and tie_same_body keep cell code contact_not_supported and hint _linear_contact_hint(study_type, False) (tests/studies/test_run_dispatch.py lines 398-403 and 415-447 then pass with no edit); pass every other tie code, reason and hint through.
2. src/fea/studies/run.py, _run_inhouse (about lines 543-546): drop only the contacts whose sides share all nodes of the smaller side and keep the 'already one mesh' note for those; leave tied contacts in the study given to Run.
3. src/fea/studies/inhouse_structural.py: build_constraints -> fea.fem.ties.build_tied_constraints in _solve_static (about line 90) and run_modal (about line 287), same arguments; _near_nullspace (lines 68-72): constraints.near_nullspace(modes) instead of constraints.T.T @ modes.
4. src/fea/studies/inhouse.py, note_support_facts (line 797): also write each text of constraints.summary().get('tie_notes', []) into the run notes; copy summary 'ties' into the result summary where the reaction summary is built.
5. src/fea/studies/extras.py, option_tables(): add a table 'tie' from fea.fem.ties.EXTRA_OPTIONS and name the study types that read it (static, modal, buckling, thermal_stress) in keys_read. Do not add the keys to LINEAR_OPTIONS or inhouse.EXTRA_DEFAULTS: option_problem there accepts only booleans and whole numbers, and a test holds the two tables equal. The nl_tie_ keys arrive through the nonlinear table with no edit.
6. src/fea/studies/preflight.py: _contact_in_a_linear_study (lines 2751-2787), the 'shared is False' branch (2770-2774): fail only when fea.fem.ties.unsupported refuses, with its reason and hint; without a mesh, a bonded contact on a non-conformal recipe is no longer a failure in static, modal and buckling. _contact_refused (lines 2790-2796): a bonded contact on the linear and nonlinear engines is refused only when that rule refuses. Optional wording: the rigid_body_free hint for nonlinear_static says 'A contact runs on CalculiX'.
7. src/fea/fem/thermoelastic.py (heat stream's file): _check (lines 91-96) refuses contacts only when fea.fem.ties.unsupported(study, mesh, given_temperature=temperature is not None) refuses, keeping code contact_not_supported for the same-body and sliding cases (tests/fem/test_thermoelastic.py line 482 then passes with no edit); line 188: build_tied_constraints.
8. Tests that pin today's refusal and change with the patch: tests/studies/test_preflight_tried.py rows ('static', False, 'bonded', 'auto', False) and ('modal', False, 'bonded', 'auto', False) become taken (the thermal_stress row stays, its temperatures are solved); line 184 (non-conformal recipe without a mesh) flips; line 195 reads a backend_support hint that no longer exists for kind 'bonded'. tests/commands/test_study_check_answers.py lines 173-189 (two_plate_assembly lap joint): rewrite to what the tie rule answers for that geometry (runs, or tie_partial_overlap), after looking at it.
9. New other-stream files: tests/studies/test_tie_studies.py; src/fea/verify/cases/tied_patch_uniaxial.py and one line in src/fea/verify/cases/registry.py (ownership of src/fea/verify was not stated).
10. No change: src/fea/core/study.py (bonded contacts and solver.extra are enough), src/fea/core/results.py (tie forces live in the summary in v1), src/fea/commands/_studyio.py (its unknown count at lines 780-782 becomes a slight overcount with a tie; swapping in build_tied_constraints is optional).

## Risks

- Inputs were incomplete when this plan was written: the third design never arrived and the multipliers design was cut off. The late check at the end of this file read the missing text; what it found is in its amendments.
- All my numbers come from one family of meshes (two_blocks, flat interface, 2:3) in in-memory prototypes; the test suite was not run. The 3:5 ratio, the coarser side as dependent and real mesher output are covered by planned tests, not by measurement yet.
- Mortar weights are 37 % negative with a largest weight of 1.0. The reduced matrix stays positive definite, but it is denser at the interface (15 to 23 entries per row with the finer side dependent, 40 to 57 with the coarser) and algebraic multigrid or iterative solvers may converge worse than on a plain mesh.
- The modal gate compares rigid modes found by energy (tolerance 1e-13) with the count from TiedConstraints; my dense check sat at 6e-14 to 7e-14 of the seventh eigenvalue, close to that limit. If the tied case trips the gate where the merged mesh does not, that is a finding to solve in package 4, not a tolerance to widen.
- Parity at 1e-6 with *TIE rests on CalculiX using plain 6-node face shape functions at the projected point and not moving nodes at zero gap. The evidence is the matching 0.832/1.094 band, not a reading of CalculiX source.
- The cover limit (0.999) comes from single-element integrals. Measured in the late check: every flat joint with an arc in its outline left rim slivers and was refused. As built, such joints are tied down to a cover of 0.9 with dual functions made on the covered part; a straight rim much coarser than the other side can still fall below 0.9 and is then refused with a hint.
- Curved joints (shaft in hub, pin in hole) are refused in v1 unless the package 7 measurement passes with the flat-facet builder; this may be the most common real joint after flat laps.
- With a tie the nonlinear tangent is reduced on the host with a SciPy triple product at every tangent; on multi-million dof models this may dominate the run time. The on-card scatter-add is left out of v1.
- Package 8 changes dispatch: a nonlinear_static study with a bonded contact between separate meshes on backend auto runs in-house instead of on CalculiX, so answers change from the *TIE numbers to mortar numbers.
- With a gap the tie forces balance in force but leave a moment of about shift times tie force; an equilibrium check on moments could warn on gapped joints.
- The arc-length buckling-mode iteration runs on expanded vectors, so it iterates in the metric Tc^T Tc; the sign test is unaffected but the mode shape differs slightly from the plain reduced eigenvector.
- Other agents are editing src/fea/nonlinear, ccx, solvers and fem now; line numbers in this plan drift (the driver's state update already moved from 647-648 to 657-658). Moving choose_dependent out of ccx/contact.py may collide with their edits.
- The two shift refusals use one tolerance (1e-6 of the edge) derived from two wedge measurements and a quadratic fit; real CAD pairs with slightly non-parallel faces will be refused for free-free modal and large-deformation runs.

## Not settled

- Settled by the late check: the third design and the rest of the multipliers design have been read and judged; the decision stands with the amendments listed at the end of this file.
- Owner: partial overlap (the lap joint). Refused today. The late check proposes dual functions on the covered part with a drop limit, or Nitsche over the clipped overlap, to be decided by a 3D solve against the conformal mesh in package 7.
- Owner: where a joint conductance h_c is stored. Contact in the study has no field for it, so the heat joint needs either a study change (stream A) or a key in solver.extra.
- Owner: node adjustment. This plan never moves nodes. If a CalculiX-style adjust is wanted (a tie_adjust option), results must carry the moved mesh; decide whether that is in scope.
- Owner: may backend auto switch nonlinear_static with a bonded contact between separate meshes from CalculiX to in-house at package 8, or should it stay opt-in by nl_tie_method?
- Owner of the study layer: keep cell code contact_not_supported for the same-body and same-face cases (no test edits) or expose the tie codes there too.
- Owner: default position tolerance. The plan uses 2.5 % of the dependent side's mean edge; confirm that this matches what the CalculiX path accepts, so both engines tie the same pairs.
- Owner: who owns src/fea/verify/cases and tests/fem/test_thermoelastic.py; and the name and shape of a tie-force result field (v1 puts tie forces in the summary only).
- Measurement: final COVER_MIN from a sweep of assembled solves (edge strip and corner cut), requiring D > 0, row sums 1 and bounded weights; start at 0.999, only ever raise.
- Measurement: curved joint (two concentric tied rings) with the gates of package 7; decides whether tie_curved_interface is narrowed in v1.
- Measurement: does CalculiX 2.24 honour *TIE in *FREQUENCY and *BUCKLE steps, and does *TIE tie temperature (needed for the heat stream's parity test)?
- Measurement: manufactured-solution orders across the tie. The gates (energy >= 1.8, L2 >= 2.5) come from one judge's measurement (1.96 and 3.05), not from theory; the theory bound for the dual quadratic basis is order 3/2 in energy. Decided by the stream owner on 2026-12-25, before the first run: the gates of package 3 test 8 are the theory bounds, energy order >= 1.5 and L2 order >= 2.5, and the measured orders are reported next to them.
- Measurement: wedge-gap stress error and rigid-mode pollution on more mesh pairs, to confirm SHIFT_NOTE = 0.025 and the 1e-6 spread tolerance.
- Measurement: cost and fill of the host reduced tangent at multi-million dofs, to decide whether the on-card scatter-add is needed after v1.
- Measured in the late check: the lap joint of two_plate_assembly is not covered on either side (40 of 100 mm overlap), so the builder answers tie_partial_overlap for contact_1 / contact_2; the faces the existing test bonds (p1_bottom, p2_top) do not touch and get tie_faces_apart.
- Measurement: a penalty-stiffness study before any tight comparison with CalculiX tied_contact on non-uniform stress; no such claim is made in v1.
- Later decision: arc length with moved masters, relations with added unknowns (rigid coupling), and a node tied in two ties are refused in v1; order them after first use.

## Late check of the unjudged text

Added on 2026-12-25. One agent read the penalty design, the end of the multipliers design and the code maps that
the judges and the synthesis never saw, checked each fact in the code and ran its own small experiments. Its
scripts were scratch files and are not in the repository; the numbers below are its measurements.

**Verdict:** plan stands with amendments.

The decision of the plan (general relation composed on the unchanged support map, dual mortar weights as default, collocation kept as the *TIE twin, saddle point only as an oracle, nodes never moved) survives the late check. The penalty design, read in full and tested, would not have displaced it, and nothing in the unseen multipliers text or in the three unseen code maps overturns the architecture. What the cut text does expose is a set of concrete defects in the plan's details. Two of them are already in the code built for packages 1 and 2, so they should be fixed now, before packages 3 to 6 build on them.

How I checked. I read the plan (research/synthesis/stream-1-tie-design.md), the three designs, the three judges and the four maps in the stored JSON, then checked each fact in the code. I ran small experiments in memory, first on my own prototypes and then against the repository's own code as it stood at 22:38 (src/fea/fem/ties.py and mpc.py), including real Gmsh meshes. Nothing in the repository was changed: scripts are outside the repository, Python ran with -B, Gmsh wrote to temp folders. The test suite was not run.

The four findings that matter most: 1. Flat joints with an arc in their outline are refused by the default method. On the default mesh recipe (curved true) the repository's builder refuses a round pad on a round pad and a round boss on a plate with tie_curved_interface, for both methods, because the flatness test counts mid-side nodes that are off their chord inside the plane. Straight-sided, the pad pair is refused with tie_partial_overlap (least cover 0.908 and 0.938). The plan lists this as a risk that "could" happen; it happens every time. 2. joint_conductance, as the plan specifies it and as mpc.py now has it, is wrong: flux -1.2 % to -4.4 % against the closed form on 2:3 blocks, temperatures off by 4 to 10 % of the difference. The plan's package 5 test 6 (1e-10) cannot pass. The unseen multipliers text has the right form and the penalty design has another right form; both are exact in my prototype. 3. The nonlinear driver's reaction rule (residual at the held dofs) loses the tie forces of dependents whose masters are held: 2.47 % force imbalance in a clamped-face case, above the card's fail limit of 1e-2. The plan routes _result_step "through the reduction" without giving the formula, and TieReduction as specified does not hold the matrix it needs. 4. The lap joint of the catalogue is already decided by the geometry: neither face is covered, so the default refuses it, and the fallback the hint names (collocation) hands a uniform pressure over with a 15.7 % defect while tying 1145 of 2843 nodes. A repair inside the chosen architecture exists (dual functions made biorthogonal on the covered part of each facet): exact linear and quadratic reproduction in my surface-level experiment, where the plain dual functions give 12 to 24 nodes with D <= 0.

On real mesher output with straight outlines the plan holds: two_boxes and box_on_box from Gmsh with the default recipe build by mortar with cover 1.0000, transfer defect 2e-15 and largest weight 1.08 to 1.22. That gap in the plan's evidence is now closed.

Not verified, and labelled so in the amendments: the covered-part dual on facets with curved in-plane edges (by construction only; the straight-facet and rim cases were run at the weight level, not in a 3D solve); Nitsche on a partial overlap (consistent by construction, not run); the two literature names for the covered-part dual are from memory.

### The penalty design, judged late

What it proposes: no elimination. A surface term on clipped segment quadrature is added to K: symmetric Nitsche (gamma = 2) in linear studies, pure penalty (beta = 100, alpha = beta E / h per trace tetrahedron) in the nonlinear driver, wired like the follower pressure. Three L modules (pairing, penalty rows, couplings), 26 days claimed (elimination 27 plus 8 to 10 for mortar; multipliers 34).

Numerical correctness (my estimate of a judge's score: about 6). - Confirmed: zero gap, uniform alpha, 2:3 blocks: stress zz / p = 1.000000 for beta = 1, 100, 1e4, other components <= 2e-12 p; the joint adds the compliance t/alpha (top displacement +0.50 % at beta = 100 with h = 3V/A; the design quotes +0.33 %). - Confirmed: Nitsche at gamma = 2 is positive definite (lambda_min 2.27e7, condition 6.6e2, largest eigenvalue 1.37 times the untied one); gamma 0.5 and 1 are indefinite. - Better than the plan in one respect: Nitsche is exact when the joint carries a linear traction (bending, nu = 0, three levels: 3e-14 to 4e-12). Dual mortar gives 4.8e-3, 2.3e-3, 1.15e-3 (first order) and collocation 7 to 11 % without converging. - Refuted: the design's own patch test for pure penalty (1e-9) holds only with uniform alpha. With alpha varying per trace element by a factor 0.5 to 2, as its per-tetrahedron rule gives on any unstructured mesh, stress zz / p is 0.9896 to 1.0059 at beta = 100. - Refuted: its gap rule (both traces evaluated at the same point, the polynomial continued across the gap) breaks the patch test. Gap 1 % of the edge: penalty 0.987 to 1.041, Nitsche 0.952 to 1.142. Gap 2.5 %: 0.965 to 1.105 and 0.851 to 1.416. The plan's plain mortar weights stay exact for a uniform gap. - Conditioning under the mixed-precision default: beta = 100 raises the largest eigenvalue 8.8 times, condition 4.3e3 (mortar reduction: 4.9e2 at 2:3, 1.1e3 at 3:5); beta = 1e4 gives 4.2e5, beta = 1e6 gives 4.1e7. The default is safe for a float32 factor; stiffening the penalty to hide the compliance is not. - Nonlinear driver: tangent consistent by construction, and reactions stay "residual at the held dofs" with no change, which the elimination plan gets wrong unless amended. But linear and nonlinear runs of the same model differ by the joint compliance, and a 1e-6 comparison with CalculiX *TIE is impossible (0.3 to 0.5 % at best).

Fit with the code base (about 6). - For: unknowns, supports, solvers, eigen solvers and the driver's state update are untouched; the plan's package 6 edits eight nonlinear files. - Against: TangentPattern is built from tetrahedra only (src/fea/nonlinear/assembly.py, lines 44 to 57), so it and GpuPattern need a new argument for extra node pairs; DeviceBlocks.add exists (gpu_element.py line 189). The linear path needs the coupling matrix added inside assemble(run, 'stiffness') in src/fea/studies/inhouse.py, another stream's file. Two formulations to maintain.

Proof and reuse (about 6). - Heat across a joint: its consistent segment form B^T diag(w h) B is the exact weak form of a joint conductance: 4e-16 and 2e-15 in my prototype where the plan's formula is off by 1.2 to 4.4 %. - Explicit engine: by the design's own account only the pairing is reusable. - Rigid couplings: refused by name (rigid_coupling_not_supported), so it does not deliver the couplings elimination cannot express either. - No independent 1e-6 proof of search and projection, which collocation against *TIE gives the plan.

Would the judges have chosen it? Not as the base. I expect all three to have kept the hybrid and to have asked for pieces of this design: 1. A field-agnostic pairing (quadrature points, both sides' facets and reference coordinates, weights, covered share per facet) as a public product of ties.py, for the heat stream and for a later tie in the explicit engine. 2. The consistent segment form for the joint conductance. 3. Nitsche over the clipped overlap as a measured candidate for partial overlap, next to the covered-part dual basis, instead of sending users to collocation. 4. If a penalty is ever used (explicit engine), one alpha per contact, not per element. Its penalty rows with Uzawa refinement are a possible later route for relations with added unknowns; that stays a later decision.

Effort the three designs claimed for themselves: elimination 27 days plus 8 to 10 for mortar weights,
multipliers 34, penalty 26.

### Amendments to the plan

These change the package texts above. Where a package text and an amendment disagree, the amendment holds.

**Package 1**

- Fix joint_conductance now. NodeRelation gains an optional sparse field with the matrix G that turns modified values of the dependent side into nodal values (mortar_weights already builds it in _nodal_from_modified). joint_conductance uses the jump in modified values, J = G^-1 [I, -weights], with diag(h * area); G^-1 is explicit (corner unchanged, mid = (mid - 0.2 (c1 + c2)) / 0.6). Without the field (collocation, hand-made relation) raise by name instead of returning a matrix. Add the test to tests/fem/test_mpc.py or the package 2 tests now: two blocks 2:3 and 3:5 joined by h_c only, both dependent sides, flux and temperatures within 1e-10 of the closed form.
  - Why: The formula in the plan (J = [I, -weights]) puts lumped modified-basis areas on nodal jumps, so the nodal forces of a uniform flux are not the consistent ones. The right form was in the multipliers text after the cut. Package 5 test 6 cannot pass as written, and the house rule forbids loosening it; changing NodeRelation after packages 3 to 6 use it costs more.
  - Evidence: Repository code (mpc.joint_conductance on ties.mortar_weights), script exp_real_joint.py: flux against dT / (h1/k + 1/h_c + h2/k): -1.16 % (2:3, finer side dependent), -4.44 % (2:3, coarser dependent), -0.46 % and -2.47 % (3:5), -0.23 % and -1.27 % (6:10); largest temperature error 1.0 to 9.6 % of dT. Prototype exp_mortar.py: J = [G^-1, -D^-1 M] gives 4e-16 and 2e-15; the consistent segment form of the penalty design gives the same.

**Package 2**

- Make the default method take flat joints whose outline has an arc. (a) In _check_flat / _curved, refuse with tie_curved_interface only for the part of a mid-side node's offset that is normal to the facet; an offset inside the plane is not a curved joint. (b) For facets that are then only partly covered (rim slivers), do not refuse at COVER_MIN: use dual functions made biorthogonal on the integrated part of the facet (A_e = D_cov M_cov^-1 from the integrals actually taken), or continue the nearest outline facet's shape functions over the sliver. For facets with a curved in-plane edge the constant TRI6_DUAL matrix does not hold; evaluate shape functions at physical points through the facet's own quadratic map and build A_e from those integrals. (c) Add Gmsh fixtures to the package tests: round pad on round pad (equal radius) and round boss on a plate, each with mesh.curved true and false and two size ratios. Gates: builds by mortar; rows sum to 1; a linear field reproduced at every dependent node within 1e-10 of the size; D > 0; largest weight below WEIGHT_MAX. (d) If (a) to (c) are not done in v1, say in the refusal list and in Risks that every flat joint with an arc in its outline is refused on the default mesh recipe, and correct the hint.
  - Why: The plan treats rim slivers as a risk that a mesher 'could' produce. On the repository's own builder and real Gmsh meshes it is certain, and on the default recipe the refusal is tie_curved_interface, for both methods, on a joint that is flat.
  - Evidence: Repository code at 22:38 (src/fea/fem/ties.py: _curved measures the offset in any direction; MeshRecipe.curved defaults to True in src/fea/core/study.py line 435). Script exp_real_round.py: pad on pad, curved true: REFUSED tie_curved_interface (62 and 97 facets with a mid node off its chord), mortar and collocation; curved false: mortar REFUSED tie_partial_overlap, least cover 0.9078 and 0.9376, neither side covered; collocation ties 543/607 and 1294/1398 nodes. Boss on plate: curved true REFUSED (21 and 32 facets); curved false builds, cover 1.0000. Surface-level prototype exp_rim_weights.py (two inscribed polygons, 24 to 72 segments): clip only gives least cover 0.966 to 0.998 and a linear field wrong by 0.5 to 4.3 % of the radius, so lowering COVER_MIN is not a way out; with the rim continuation D equals the full D, linear and quadratic fields are reproduced to 5e-15, largest weight 1.22, overhang 1.1 to 3.6 % of the edge. The curved-edge case (b, last sentence) is by construction only, not run.
- Partial overlap: replace 'refused rather than approximated, hint: collocation' by a measured repair inside the chosen architecture. On partly covered dependent facets use dual functions biorthogonal on the covered part; leave out facets covered below a drop limit and report them; tie the nodes of the kept facets; keep tie_bad_weights (D <= 0, weight above WEIGHT_MAX) and add a limit on cond(M_cov) as safety nets. Add to the cover sweep of step 7: a face shifted by 37 % of its side and the 40-of-100 lap joint, asserting linear and quadratic reproduction at every tied node within 1e-12 and D > 0. Then a 3D solve of the lap joint against the conformal mesh of the same part before the default changes. Until that passes keep tie_partial_overlap, but remove 'Measurement: whether the lap joint of two_plate_assembly is fully covered' from Not settled: it is not.
  - Why: The contact map's consequence that partial coverage must not be an error reached nobody. The lap joint is the catalogue's own two-body part, and the fallback the hint names is the method the plan itself says is wrong by tens of percent at the joint.
  - Evidence: Geometry: src/fea/geometry/fixtures/parts_benchmark.py lines 142 to 167 (contact_1 is the whole top of plate 1, contact_2 the whole bottom of plate 2, overlap 40 of 100 mm). Repository builder on a Gmsh mesh of that lap (exp_real_boxes.py): mortar REFUSED tie_partial_overlap, least cover 0.0000 both ways; collocation builds with 1145 of 2843 nodes tied and transfer defect 15.7 %. Prototype exp_lap_weights.py, three mesh pairs: plain dual functions give 12, 19, 24 nodes with D <= 0 and a linear field wrong by 1.7 to 38 %; covered-part dual functions give no D <= 0, linear error 2.8e-14 to 7.4e-14, quadratic 7e-15 to 2e-14, also at the 13 to 29 tied nodes that hang over the edge, largest weight 1.67 to 2.73, cond(M_cov) up to 3.4e3. Limits of this evidence: weight level only, no 3D solve, sliver covers near the drop limit not swept. Known in the dual mortar literature as the consistent dual basis for partly integrated facets (Cichosz and Bischoff 2011; Popp and others 2013: names from memory, check before quoting).
- Test 2 (mortar weights): also assert that a quadratic field is reproduced within 1e-12 at zero gap, not only linear fields.
  - Why: A missing or wrong basis change (the matrix that turns modified into nodal values) passes every linear check and fails only the quadratic one. The unseen multipliers test list had this test.
  - Evidence: Prototype exp_mortar.py: with the basis change, linear 7e-16 and quadratic 1.3e-15; without it, linear still 1.1e-15 but quadratic 1.9e-2 (2:3) and 6.7e-3 (3:5).
- Expose the pairing as a public, field-agnostic product of ties.py (today the private _Interface): per quadrature point the facet and reference coordinates on both sides and the weight in m^2, plus the covered share of every facet of both sides. Shorten the tie_method text in EXTRA_OPTIONS below 260 characters.
  - Why: Three users need the pairing and none can reach it: the consistent joint conductance, the heat stream's surface classification, and a later tie in the explicit engine (stream 2, item 5 of the takeover plan). The text length is a test rule that bites when the table is registered in package 8.
  - Evidence: src/fea/cooling/exposure.py lines 45 to 67: _covered knows only triangles that are a face of two tetrahedra through shared nodes, so both sides of a tied joint count as outside surface and would get convection and radiation. Penalty design: TiePairing is the one piece it says the explicit engine can reuse. Text length: tie_method is 301 characters; tests/studies/test_preflight_settings.py line 80 asserts under 260 for every table of option_tables().

**Package 3**

- Add tests. (a) Displacement-driven patch test in the linear path: the independent face (whose nodes are masters) prescribed to move, stress uniform within 1e-10. (b) A clamped face that cuts the joint, under shear and bending: displacement against the saddle-point oracle within 1e-9, reactions summing to minus the load within 1e-10. (c) Bending with a linear traction across the joint (nu = 0) as a measured gate, not an exact one: mortar error at most 0.5 % of p at 2:3 and halving per level; collocation pinned at its 7 to 11 %. (d) Marked gpu: the mixed-precision solve of the tied patch converges without escalating to a float64 factor. (e) Fix the manufactured-solution gate before the first run and say where it comes from: the theory bound for the dual quadratic basis is order 3/2 in energy; 1.8 and 2.5 come from one judge's measurement (1.96 and 3.05), not from theory as Not settled says.
  - Why: (a) the general u0 formula is exercised only in the nonlinear package; (b) a support on dependent dofs drops tie rows without correcting the neighbours (multipliers weakness 8); (c) and (e): dual mortar does not hand a linear traction over exactly, so interface stress converges at first order and a gate set at 1.8 'from theory' may fail for a theoretical reason with no permitted way to loosen it.
  - Evidence: Prototype exp_mortar.py: transfer of a traction linear in x is off by 1.52e-2 (2:3) and 1.49e-2 (3:5) of the largest nodal force; uniform 2.9e-15. exp_bending.py, levels 2:3, 4:6, 8:12: largest stress error over p: mortar 4.77e-3, 2.32e-3, 1.15e-3; collocation 7.1e-2, 9.6e-2, 1.12e-1. Condition of the reduced matrix 4.9e2 (2:3) and 1.1e3 (3:5). Multipliers design tests 7 and 9 and weaknesses 5 and 8.

**Package 5**

- Add to the tests: (a) the joint with two different conductivities, asserting the temperature jump q / h_c at every dependent node within 1e-10; (b) both dependent sides. Add to the hand-over for the heat stream: the tied facets of both sides (from the public pairing), so that they stop counting as outside surface; a note that about 40 % of the mortar weights are negative, so a tied temperature can overshoot its neighbours; joint conductance refused by name for collocation. Add to Not settled: where h_c comes from, and add the cooling engine's own refusal to the refusal list.
  - Why: These items sit in the unseen end of the multipliers design (test 24, weakness 3) and in the map that reached nobody. Without them the heat stream takes a piece that is exact only for a perfect tie.
  - Evidence: src/fea/core/study.py: Contact has faces_a, faces_b, kind, friction and forbids extra fields (lines 124, 341 to 348), so h_c has no home; the plan says study.py needs no change. src/fea/cooling/study.py lines 212 to 216 hold a separate refusal of bonded pairs without shared nodes that the plan's list omits. Prototype: perfect thermal tie by elimination is exact (1.4e-15); 37 % and 43 % of the weights are negative.

**Package 6**

- State the reaction rule and test it. With dependents d, kept free dofs k and held dofs c: reaction[c] = r[c] + C_c^T r[d], where C_c holds the weights of dependent dofs on held dofs. TieReduction must keep C_c (the plan keeps only c0, its product with the prescribed values). New test: both blocks clamped on a face that cuts the joint, top face pulled and sheared: sum of reactions equals minus the load within 1e-8, and the reactions equal TiedConstraints.reactions of the linear solve.
  - Why: The driver takes the reaction as the residual at the held dofs. With elimination the tie forces on dependents whose masters are held belong to the supports too. Tests 3 and 10 of the package pass without this on cases where no held node is a master, so the error would ship.
  - Evidence: src/fea/nonlinear/driver.py lines 797 to 798. Script exp_reaction.py (2:3 blocks, faces x = 0 clamped, load (200, 0, 400) N): residual at the held dofs sums to (-189.6, 0.19, -396.3), imbalance 2.47 % of the load; with the transferred part the imbalance is 6.7e-15. Five held master nodes carry dependents. The card's equilibrium limits are 1e-3 pass and 1e-2 fail (src/fea/studies/gates.py lines 189 to 190), so the run would be marked failed.
- Build the reduced tangent as K_kk + K_kd C + C^T K_dk + C^T K_dd C: the gather of K_kk the driver already does, plus three small products on the rows of the dependent dofs, written into the same fixed pattern. Drop the whole-matrix triple product. Test 1 stays as it is.
  - Why: Same matrix, cost that scales with the joint and not with the model. It removes the plan's risk that the host product dominates large runs and leaves the bulk gather where it is today, which is what the penalty design offered and the judges never saw.
  - Evidence: Script exp_tangent_cost.py with the repository's weights: 213,846 dofs, 5,547 dependent dofs: whole triple product 0.73 s; gather 0.10 s plus correction 0.085 s; largest difference 7.6e-16 of the largest entry. At 43,146 dofs: 0.14 s against 0.02 + 0.025 s. SciPy on the CPU both times; not measured on the card.
- Add three tests from the unseen multipliers list. (a) Arc length across a tie: Euler column of two tied halves, bifurcation load within 1 % of the closed form, negative pivots going 0 to 1, one symbolic analysis. (b) Card against CPU: equal negative-pivot counts, not only equal displacement. (c) Say in step 2 that the correction ratio uses expanded vectors on both sides (norm of Tc dq over norm of the change of u) and that the residual norm and force_scale are both restricted; assert one iteration per increment for a linear material with a moved master.
  - Why: buckling_mode and check_bifurcation are rewired in step 4 but no test runs them across a tie. The driver's ratio mixes an increment of the unknowns with a full-length state, which the plan's 'norms use restricted vectors' leaves open.
  - Evidence: src/fea/nonlinear/arclength.py lines 336 and 378; driver.py lines 672 to 681. Multipliers design tests 21 and 23 and weakness 11, read from the stored JSON after the cut.

**Package 7**

- Use real mesher output in this package's tests: two_boxes and box_on_box of tests/mesh/test_gmsh_parts.py with conformal_interfaces false against the conformal mesh of the same part (displacement and joint resultant within the mesh error), and the round fixtures of the package 2 amendment. Add a rigid-mode energy measure to the curved gates: six modes with energy below 1e-10 of the seventh eigenvalue, or the measured value recorded. Add one measurement: Nitsche over the clipped overlap (gamma = 2) on the lap joint against the covered-part dual and against the conformal mesh, to settle which repair of partial overlap is taken.
  - Why: The plan's numbers all come from one family of structured meshes, and its curved gates check stress and displacement but not whether the pair still moves rigidly, which is what a faceted curved tie loses first.
  - Evidence: Script exp_real_boxes.py, default recipe: two_boxes (44/118 facets) and box_on_box (162/68) build by mortar with cover 1.0000, transfer defect 2.2e-15 and 1.7e-15, largest weight 1.08 and 1.22; collocation on the same meshes has transfer defect 11.4 and 11.5 %. Penalty prototype: evaluating each side on its own surface over a 2.5 % gap leaves rigid-rotation energy 3.3e-5. Nitsche on a partial overlap is consistent by construction; not run.

**Package 8**

- Extend the other-stream patch. (1) Item 5: a 'tie' table in option_tables() also needs an entry in ENGINES (or the keys must go into an existing engine's table), else a tie key in a study that does not read it raises KeyError. (2) Item 8: the lap-joint test bonds p1_bottom to p2_top, faces that do not touch; the tie rule's answer there is tie_faces_apart, not 'runs, or tie_partial_overlap'. Write that, and add a second case on contact_1 / contact_2 with today's answer tie_partial_overlap. (3) Add the texts that become false: the CalculiX linear-cell hint and _linear_contact_hint in run.py, the module text of src/fea/nonlinear/__init__.py, the assumptions 'touching_bonded', 'bonded_contact' and 'perfect_thermal_contact', and the entries on tied joints in research/synthesis/working-assumptions.md, which need a new entry for how the in-house solver ties meshes that do not match.
  - Why: Each of these is a failing test or a false statement to the user on the day the patch lands, and none is on the plan's list of ten.
  - Evidence: src/fea/studies/assumptions.py lines 808 to 809 index ENGINES with the table name from engine_that_reads; ENGINES has five names (src/fea/studies/extras.py lines 21 to 27). tests/commands/test_study_check_answers.py lines 173 to 189 use p1_bottom and p2_top (z = 0 and z = t1 + t2). src/fea/studies/run.py lines 195 to 203 and 359 to 376; src/fea/nonlinear/__init__.py lines 31 to 32; assumptions.py lines 156 to 162; research/synthesis/working-assumptions.md lines 121 to 123 and 689 to 694 ('83 to 109 MPa ... use tied_contact').

### Facts the plan missed

- Default meshes are curved (MeshRecipe.curved = True, src/fea/core/study.py line 435), so every planar face with an arc in its outline has rim facets whose mid-side nodes are off their chords inside the plane. The built flatness test (_curved in src/fea/fem/ties.py) counts them as a curved joint. Measured on Gmsh meshes: round pad on round pad and round boss on a plate are refused with tie_curved_interface by both methods.
- Straight-sided meshes of two bodies with the same round outline are two different inscribed polygons, so neither side covers the other: least cover 0.908 and 0.938 on Gmsh meshes, 0.946 to 0.998 in a sweep of polygon pairs. All are below COVER_MIN = 0.999, so mortar refuses; the plan calls this a risk that 'could' occur.
- The lap joint of two_plate_assembly is decided by its geometry: contact_1 and contact_2 are whole faces and overlap over 40 of 100 mm (src/fea/geometry/fixtures/parts_benchmark.py lines 142 to 167). The built planner refuses it with tie_partial_overlap (cover 0.0000 both ways); collocation ties 1145 of 2843 nodes with a transfer defect of 15.7 %. The plan lists this as an open measurement.
- The existing lap-joint test (tests/commands/test_study_check_answers.py lines 173 to 189) bonds p1_bottom to p2_top, which do not touch. After the patch the answer is tie_faces_apart, not one of the two outcomes patch item 8 names.
- The plan's joint_conductance formula, now in src/fea/fem/mpc.py (lines 838 to 859), is not exact: flux -1.16 % to -4.44 % at 2:3 and still -0.23 % to -1.27 % at 6:10. The unseen multipliers text gives J = [G^-1 on the dependent nodes, -Pm on the independent nodes], which is exact. NodeRelation carries neither G nor Pm.
- The nonlinear driver computes reactions as the residual at the held dofs (src/fea/nonlinear/driver.py lines 797 to 798). With elimination this omits the tie forces of dependents whose masters are held: 2.47 % imbalance in a clamped case, above the equilibrium fail limit of 1e-2. The plan gives no formula and TieReduction keeps only c0.
- The heat stream's surface classification knows only shared-node interfaces (src/fea/cooling/exposure.py lines 45 to 67). Both sides of a tied joint would count as outside surface and receive convection and radiation. The plan's hand-over (ScalarReduction and joint_conductance) does not include the tied facets.
- Contact has four fields and forbids others (src/fea/core/study.py lines 124 and 341 to 348), so a joint conductance h_c has no place in the study today. The plan states that study.py needs no change, which holds for ties but not for the heat joint it promises the heat stream.
- The cooling engine has its own refusal of a bonded pair without shared nodes (src/fea/cooling/study.py lines 212 to 216); it is not in the plan's refusal list. The explicit engine's refusal (src/fea/explicit/study_contact.py lines 255 to 269) is listed, but the plan offers that engine nothing to reuse; the pairing is the one reusable piece.
- Dual mortar does not hand a linear traction over exactly (defect 1.5e-2 at 2:3 and 3:5), so stress at a joint in bending converges at first order (4.8e-3, 2.3e-3, 1.15e-3 of p over three levels). The unseen multipliers weaknesses say order 3/2 in theory; the plan says its gates 1.8 and 2.5 are 'from theory', but they come from one judge's measurement (1.96 and 3.05).
- A linear-only reproduction test cannot detect a missing basis change in the mortar weights: without it linear fields still pass at 1e-15 while quadratic fields are off by 1.9e-2 and 6.7e-3. The unseen multipliers test 2 required quadratic reproduction; the plan's package 2 test 2 asks for linear fields only.
- The unseen multipliers tests that have no counterpart in the plan: prescribed nonzero displacement on the independent face in the linear path (7); moment balance of the tie forces and nodal traction equal to p (6); arc-length bifurcation of a column of two tied halves with pivots going 0 to 1 (21); equal pivot counts on card and CPU (23); heat joint with two conductivities and jump q / h_c (24). Its weakness 8 (a support on a dependent dof drops tie rows, local error on a fixed edge on the joint) has no test either.
- Registering the tie keys as a sixth table of option_tables() breaks assumptions._foreign_keys, which indexes ENGINES with the table name (src/fea/studies/assumptions.py lines 808 to 809). The tie_method text is 301 characters against a tested limit of 260 (tests/studies/test_preflight_settings.py line 80).
- Texts that become false with package 8 and are not on the patch list: the hint of the CalculiX linear cell and _linear_contact_hint (src/fea/studies/run.py lines 195 to 203 and 359 to 376), the module text of src/fea/nonlinear/__init__.py (lines 31 to 32), three assumption entries (assumptions.py lines 156 to 162) and the tied-joint entries of research/synthesis/working-assumptions.md (lines 121 to 123, 689 to 694).
- The reduced tangent need not be a whole-matrix product: Tc^T K Tc = K_kk + K_kd C + C^T K_dk + C^T K_dd C. Measured 0.73 s against 0.19 s at 214,000 dofs with identical results (7.6e-16). The nonlinear and solver maps' point that the per-tangent host product is the cost to avoid reached no judge.
- Checked and found already right in the built code, so no amendment: the rigid-motion count uses pieces joined through element faces with the study's contact pairs no longer taken as rigid joints (_free_rigid_motions in mpc.py), not body ids; TiedConstraints.near_nullspace returns F_k^T modes; tie_options raises on an unknown key with the prefix; real Gmsh meshes with straight outlines (two_boxes, box_on_box) build by mortar with cover 1.0000 and transfer defect 2e-15.

## As built: packages 1 and 2

Built on 2026-12-24 and 2026-12-25, each package by one agent, checked by a second agent that could not edit, then
repaired. The late check above reached the reviewers before the repairs. Where this section and the package
texts above disagree, this section says what the code does.

### What differs from the plan

- Cover. COVER_MIN (0.999) no longer decides a refusal; it only says that a side counts as fully covered when the
  dependent side is chosen. A dependent facet that is partly covered gets dual functions made on its covered part,
  and a mortar tie is built down to COVER_FLOOR = 0.9. Below that the answer is tie_partial_overlap as before, so
  the lap joint (cover 0) is still refused. The report says when only the common part is tied.
- Flatness. tie_curved_interface is raised for a mid-side node out of the plane of its facet (OUT_OF_PLANE_TOL)
  and for a CAD face whose facets do not lie in one plane (FACE_NORMAL_TOL = 1e-5 rad), not for an edge that is
  curved inside the plane. Flat joints with an arc in their outline are tied by both methods with their true
  geometry (each such facet cut into 8 by 8 small triangles, CURVED_DIVISIONS).
- joint_conductance(relation, h, *, lumped=False) uses J = G^-1 [I, -weights], with G the change from modified to
  nodal values of the dependent side, kept in the new optional field NodeRelation.nodal_from_area_basis. A relation
  without it (collocation that leaves nodes untied, or one made by hand) is refused with joint_basis_missing unless
  lumped=True is passed.
- The count of free rigid motions judges relation rows with their own tolerance, RELATION_MOTION_TOL = 2e-6, so it
  agrees with the eigen solver's count on a gap that hardly varies.
- fea.fem.constraints.reactions(K, u, f, constraints) hands a tied map to its own rule, so the function and the
  method agree. fea.fem exports the main names of mpc.py and ties.py.

**Package 1, builder**

- Chains are followed inside compose, after the supports took their directions, not by resolve() beforehand. The plan's T = (I + F_d F_d^T B) F_k holds only when B F_d = 0. With N = F_d^T B F_d and Z = (I - N)^-1 the map is T = (I + B_eff) F_k, u0 = u0s + F_d F_d^T (B_eff u0s + c_eff - u0s), B_eff = F_d Z F_d^T B (I - F_d F_d^T). Reason: resolving first steps over a support that holds a middle link of a chain. Evidence: test_a_chain_is_followed_as_resolve_does_unless_a_support_holds_a_link (resolve-first misses the relation by more than 1e-3) and the 'chain' layout of the saddle oracle test (agreement about 6e-16).
- compose has two keyword-only arguments the plan does not name: mesh= and reports=. The rigid-body count of a tied map needs node positions, so without a mesh rigid_body_modes and free_motions raise InputError code rigid_modes_not_counted (never a silent 0); count_free_motions(mesh) counts later.
- rigid_body_modes is not computed from singular values of (I - T T^+) with a T^T T solve (plan, package 4 step 1 wording). It is the null space of the held directions, the relation rows and the shared-node rows on six unknowns per face-joined piece: same null space, no solve, and it also handles pieces joined only at a point or an edge. Checked against the zero eigenvalues of T^T K T on tied blocks and on 60 random tied assemblies. Contact pairs of the study are no longer taken as rigid joints here; the relation rows stand in for them.
- TiedConstraints stores more than the plan lists: F_k, offset, ties (the relations as given) and reports. B is B_eff (the rows as they act, B @ F_d = 0), and relation is the merged relation, not the chain-resolved one.
- TiedConstraints.near_nullspace returns F_k^T modes, not T^T modes: F_k^T T = I, so a rigid motion that fits the map comes back as exactly the unknowns that make it. Constraints.near_nullspace is T^T modes as the plan says.
- The plan gives no error type for mpc_cycle and mpc_conflict; both are NotSupportedError with a hint, like mpc_extra_unknowns and mpc_on_oblique_node. n_extra > 0 is refused at resolve() and compose(), not at construction, so the type can already describe such a relation.
- One refusal the plan does not name: dofs that do not follow each other in a circle can still do so through the oblique free directions of two nodes (each direction mixes the node's dofs). compose raises mpc_cycle for that case (test_a_circle_through_the_oblique_directions_of_two_nodes_is_refused).
- tie_resultants takes (K, u, f) like reactions and returns the force each tie puts on its dependent side (K u = f + reactions + tie forces). For ties in a chain it uses the multipliers of the rows as given, (I - N^T)^-1 lam, so each tie gets its own force (checked against the saddle multipliers).
- ScalarReduction's constructor has no matrix (plan signature), so its methods take the matrix: reduce_matrix(A), rhs(A, b, values=None), expand(x, values=None), residual(A_ff, x, rhs). start(values=None) was added for held values that change in time.
- summary: n_constrained keeps the meaning it has for today's readers (what the supports hold), and the count of unknowns taken by relations is the new key n_tied_dofs (so n_free + n_constrained + n_tied_dofs = n_dof). It is not called n_tied because TieReport in ties.py already uses n_tied for nodes, and that key appears inside summary()['ties'][k].
- Plan step 1 names explicit/study.py and explicit/study_plan.py as readers of Constraints.T / free_dofs / fixed_dofs. They are not: they import only plane_normal and support_edge_nodes, and plan.fixed_dofs there is their own field. Readers the plan does not name: studies/inhouse.py, nonlinear/study.py, ccx/solve.py, fem/thermoelastic.py, commands/_studyio.py.
- frame.py, beyond the plan's one sentence: the selection check runs before the existing count-mismatch InputError; a T that is a selection but of dofs the supports hold raises InputError (a wrong map, not a coupling); a T with the wrong number of rows raises InputError. A selection with its columns in another order is still accepted.

**Package 1, repair**

- Design and package 5: J = [I, -weights] is not consistent with area = mortar D, because D holds integrals of the modified functions, not of the shape functions. The right form is J = G^-1 [I, -weights]. The plan's form gives flux errors up to 6.0 %, so package 5 test 6 (1e-10) cannot pass with it; the corrected form gives at most 7.3e-13.
- Collocation relations are not exact for a joint in either form: flux errors up to 1.3 % with the change of basis and up to 4.3 % without. Package 5 test 6 can hold for mortar only.
- Package 4 step 1 (singular values of the per-body rigid modes): one tolerance of 1e-8 for all rows contradicts the modal gate for spreads the plan accepts. Relation rows need their own, wider tolerance.

**Package 2, weights builder**

- Test 8 number is wrong: the plan says a corner cut at 99.93 % cover gives D_covered/D_full = 0.969 +/- 0.002. For a similar corner triangle of linear size e (cover = 1 - e^2) the ratio is 1 - 36 e^2 + 80 e^3 - 45 e^4, confirmed to 1e-11 by ties.py and to 1e-12 by an independent Gauss-Legendre integration. At 99.93 % that is 0.9763; 0.969 is the value at e = 0.03, which is 99.91 % cover (0.9697). It cannot hold for any cut shape at 99.93 %: a corner dual function is nowhere above 4.8 = 36 times its mean, so the ratio is at least 1 - 36 (1 - cover) = 0.9748. The tests pin 0.969 +/- 0.002 at e = 0.03, 0.9763 at 99.93 % and 0.9665 at 99.9 %. 'Negative at 94.97 %' holds (-0.0222); zero is at 95.13 %. COVER_MIN = 0.999 is kept.
- tie_faces_apart is judged on facet pairs, not on dependent nodes: it is raised when no two facets that face each other overlap within the tolerance over the whole of their overlap. Reason: mortar works on facets, and one search then serves both methods; nodes can be within tolerance while nothing overlaps (two coplanar side faces that touch along an edge).
- Default position tolerance: 2.5 % of _Side.edge (edge of an equilateral triangle with the mean facet area, the 'edge' the CalculiX cards already use), not the arithmetic mean of the edge lengths. A relative slack of 1e-9 plus 64 round-off lengths is added so a gap of exactly the tolerance is inside it. TiePlan and TieReport carry edge and tolerance.
- The plan gives no number for 'facets not parallel' or 'mid node off its chord'. Chosen: FACET_ANGLE_TOL = 0.05 (sine of the angle) and MID_NODE_TOL = 1e-6 of the edge. A wedge gap inside the default position tolerance over one element has a sine of about 0.03, so a smaller angle limit would make the position tolerance meaningless. Only facets that take part in the joint are judged.
- Round-off cleaning, not in the plan: an overlap share or a weight below ROUND_OFF_FACTOR (64) round-off units (machine precision times largest coordinate over smallest facet size) is dropped and rows are renormalised. This makes matching meshes give exactly one weight of 1 per row and keeps coincident edges from counting as overlaps. Cost: weights are exact to that threshold, not to machine precision (about 1e-12 when coordinates are 100 times the facet size). Measured noise on 800 turned and moved joints: overlaps up to 1 unit, weights up to 8 units.
- Collocation drops each node at right angles onto the facet of the other side (as CalculiX *TIE does); mortar moves the other side along the normal of the dependent facet. Collocation never swaps sides; with no node on the other side it raises tie_partial_overlap.
- WEIGHT_MAX = 3.0 is my value (the plan names the constant only). Largest weight measured on fully covered joints: 1.06 on two_blocks, 1.36 on 800 random triangulation pairs; a corner cut leaving 96 % cover gives 3.5.
- Additions to the plan's surface: tie_options treats an unknown key with the prefix as tie_option_invalid (a typo is not ignored); InputError bad_tie_plan when weights are asked for a shared_nodes plan or a plan of the other method; supported_nodes has a keyword 'hint'; TiePlan has 'prefix' so hints name the right keys for nl_tie_; mortar_weights checks the cover again and gives 'dual_area' and 'node' in the details of tie_bad_weights.
- two_blocks, merge_meshes, shift_faces and faces were copied into tests/fem/tie_cases.py, not moved: tests in tests/fem cannot import the helper in tests/ccx by name, and no existing test may be edited. tests/ccx/test_steps_nonlinear_helpers.py is unchanged.
- Added a second helper file, tests/fem/tie_oracle.py, for the independent calculation of the weights.

**Package 2, assembly builder**

- The plan says plans are cached per mesh and contact list. That key would go stale: the supports decide the dependent side, and options, limits and in-place mesh edits matter too. All are in the key.
- tie_shift_free_body cannot be decided from the composed map alone: an uneven gap removes rotations from its count. Example in test_an_uneven_gap_is_a_note_when_the_model_is_held: a wedge joint held along one edge counts 0 free motions composed, while the assembly can turn about y. The rule therefore uses the free motions of build_constraints (contact sides taken as one rigid piece) and, if there are none, those of the composed map.
- tie_shift_free_body (package 4 step 2), tie_shift_large_rotation (package 6 step 5) and thermal_tie_not_supported (package 5 step 2) are already in the shared judgement; those packages only need to use and test them. Large rotation follows the rule of _moments_turn in nonlinear/study.py: large_deformation on and nl_model not a small-strain model.
- mpc_cycle can be reached with ties: two contacts at a corner between two bodies, with a different body following in each. It is refused with a tie-specific hint (name all touching faces in one contact), and a test shows that the hint works.
- A thermal_stress study that solves its own temperatures is the one case where the two functions differ on purpose: unsupported refuses it, build_tied_constraints builds the mechanical map, because its signature cannot say where the temperatures come from.
- A sliding contact raises contact_not_supported in both functions, also when its sides share nodes (run.py calls that case contact_on_shared_nodes and judges it first). The plan's 'returned untouched when no contact needs a tie' is therefore not applied to sliding contacts.

**Package 2, repair**

- Plan test 6 (tie_bad_weights on a 5 % corner cut with COVER_MIN patched to 0.9) cannot hold any more: with dual functions made on the covered part that facet has positive integrals and exact weights, so it is tied. The safety net is now tested with COVER_FLOOR patched to 0.3: a 44 % cover gives a negative integral and 46 % gives a weight above WEIGHT_MAX.
- Plan test 8 (D_covered/D_full of the constant dual basis) is kept as a test of tri6_dual itself, with the same closed form and tolerances, and no longer runs through the builder. Its 0.969 belongs to 99.91 % cover; at 99.93 % the value is 0.976, as the reviewer confirmed.
- 'Partial overlap is refused rather than approximated' now applies below a cover of 0.9 only. Between 0.9 and 1 the common part is tied exactly and the report says so.
- tie_curved_interface no longer covers 'mid nodes off their chords' in general, only mid nodes out of the facet's plane. It additionally covers a CAD face whose facets do not lie in one plane.

### Not yet checked by a second agent

The package 2 repair is large (true geometry on curved rims, dual functions on the covered part, the flatness
rule per CAD face). It passed its own tests and the whole suite, but no second agent has reviewed it yet. That
review runs with the next packages. Known limits the repair states itself: the 8 by 8 cutting leaves a weight
error of about 5e-6 for a boss with 12 rim edges and 6e-4 to 9e-4 for two curved rims divided differently; no
test in the repository uses a real mesher mesh yet (package 7 adds them); a curved surface that the CAD model
splits into many small flat faces passes the per-face flatness rule and is then guarded only by the angle test
between facet pairs.

### Left open in packages 1 and 2

- plan_ties called directly raises no_faces and unknown_face without a hint (unsupported and
  build_tied_constraints add one).
- No tests yet for ScalarReduction with relation offsets and for tie_resultants of a tie given as a DofRelation.
- ScalarReduction has other call shapes than thermal._Reduced: reduce_matrix(A), rhs(A, b, values=None),
  expand(x, values=None), residual(A_ff, x, rhs), and it holds a csr_array. The heat stream needs to know.
- tie_shift_free_body looks at the free motions of the whole model, so a model with a held tied pair and a
  separate free body is refused although the uneven gap does no harm there.
- The pairing (quadrature points and covered share of both sides) is still private to ties.py; the late check
  asks for it as a public product. The tie_method text is longer than the 260 characters a study-layer test
  allows; it must be shortened before package 8 registers the table.
