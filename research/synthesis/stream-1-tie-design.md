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
- tie_curved_interface: as built, a side with a mid node out of the plane of its facet, a CAD face whose facets do not lie in one plane, or facets not parallel to the facets they overlap. An edge curved inside the plane is not refused. Measured in package 7: stays. The rotations of a free curved pair cost 8.3e-7 to 1.05e-5 of the seventh eigenvalue at 32/48 elements around (gate 1e-10).
- tie_node_tied_twice: a node that is dependent in two ties (three bodies meeting at an edge).
- tie_bad_weights: a mortar row with D <= 0 or a weight above WEIGHT_MAX after the cover check (safety net, never a silent bad row).
- tie_shift_free_body: gap or offset that varies over the interface by more than 1e-6 of the dependent edge while the tied assembly has free rigid motion (free-free modal).
- tie_shift_large_rotation: the same varying shift in a nonlinear run with large_deformation.
- tie_arc_length_moved_master: arc-length control with a tie whose masters carry a prescribed nonzero displacement (c0 not zero).
- tie_arc_length_state_off_tie (added while building package 6): an arc-length run started from a state whose following nodes are not where the tie puts them.
- tie_pattern_too_large: the reduced tangent pattern has 2^31 or more entries (the same check is added to the int32 cast in gpu_element.py, where its code is tangent_pattern_too_large).
- joint_needs_mortar (added while building package 5): joint_conductance on a relation made with collocation weights, unless lumped=True is passed. Hint: tie_method 'mortar'.
- contact_not_supported from the cooling engine (found while building package 5, unchanged): a bonded pair without shared nodes is refused by its own check (_check_contacts in src/fea/cooling/study.py). Hint: mesh with conformal_interfaces on.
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
- Owner: partial overlap (the lap joint). Refused today. The late check proposes dual functions on the covered part with a drop limit, or Nitsche over the clipped overlap, to be decided by a 3D solve against the conformal mesh in package 7. Run in package 7: both work; the covered-part dual needs a drop limit of 0.5 and the finer side following and was at most 1.23 times the error of a conformal mesh, Nitsche was better on every mesh measured. Still refused; the choice between the two is open.
- Owner: where a joint conductance h_c is stored. Contact in the study has no field for it, so the heat joint needs either a study change (stream A) or a key in solver.extra.
- Owner: node adjustment. This plan never moves nodes. If a CalculiX-style adjust is wanted (a tie_adjust option), results must carry the moved mesh; decide whether that is in scope.
- Owner: may backend auto switch nonlinear_static with a bonded contact between separate meshes from CalculiX to in-house at package 8, or should it stay opt-in by nl_tie_method?
- Owner of the study layer: keep cell code contact_not_supported for the same-body and same-face cases (no test edits) or expose the tie codes there too.
- Owner: default position tolerance. The plan uses 2.5 % of the dependent side's mean edge; confirm that this matches what the CalculiX path accepts, so both engines tie the same pairs. Measured in package 7: CalculiX also has an in-face tolerance that POSITION TOLERANCE does not change, so on irregular meshes it ties or snaps a few nodes beside facet edges that this engine does not.
- Owner: who owns src/fea/verify/cases and tests/fem/test_thermoelastic.py; and the name and shape of a tie-force result field (v1 puts tie forces in the summary only).
- Measurement: final COVER_MIN from a sweep of assembled solves (edge strip and corner cut), requiring D > 0, row sums 1 and bounded weights; start at 0.999, only ever raise.
- Measurement: curved joint (two concentric tied rings) with the gates of package 7; decides whether tie_curved_interface is narrowed in v1. Measured in package 7: not narrowed; stress and displacement hold from about 32/48 elements around with curved elements, the rigid-mode gate does not.
- Measurement: does CalculiX 2.24 honour *TIE in *FREQUENCY and *BUCKLE steps, and does *TIE tie temperature (needed for the heat stream's parity test)? Measured in package 7: it takes *TIE in both steps; temperature was not checked.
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

## As built: packages 3 to 6 and the finishing of the tie builder

Added on 2026-12-25. Eleven agents built this in two chains that touched separate files: a second review of the tie
builder and its finishing, then packages 3, 4 and 5 side by side with one review and one repair; and package 6 in two
steps (driver, then arc length, study, options and restart) with one review and one repair. Every reviewer was an
agent that could not edit and that ran checks of its own. No agent edited a file outside src/fea/fem, src/fea/nonlinear
and their tests. The texts below are the agents' own reports, whole, with the paths of the build machine made relative.

Whole suite after this batch: 10058 passed, 4 failed, 5 skipped, 1 xfailed in 375 s (9758 passed before this batch). The four failures are old ones in the platform stream's folders: two unit spellings in tests/core/test_units_one_number.py, one test in tests/interfaces/test_cli_fields.py and one in tests/interfaces/test_engine_stop.py.

Two edits were made by the owner after the agents, because no agent was allowed to: tests/nonlinear/test_nonlinear_extras.py
now expects the three nl_tie_ options in the table (the test pins the exact set of options, and package 6 added three),
and src/fea/fem/__init__.py exports tie_pairing and TiePairing.

### Gates of the plan that the build does not meet

These are targets the plan set before anything was measured. Where the code missed one, no test was loosened: the
builder left the plan's assertion out, pinned the measured value in the test, and reported it. They are open points
for the reviewer of this stream, not passed gates.

- Package 3, bending with a linear traction (amendment c): halving of the error from 2:3 to 4:6 facets is not met with
  mortar weights (measured ratio 0.523); with the coarser side forced to follow, the error is 5.73, 5.31 and 2.69 percent
  of the pressure where the plan asked for 0.5 percent.
- Package 3, test 3: 0.5 percent on every stress component with both blocks held sideways is missed in one component
  (0.63 percent in stress xx with side a following, 0.41 percent with side b).
- Package 4, tests 5 and 6: 1 percent on the first frequency and the first buckling load is missed with the coarse half
  clamped (+1.18 and +1.22 percent); the builder traced it to the coarse mesh itself, not to the tie.

### The tie builder after its second review

The second review (the first reviewer of package 2 had run out of room) found that the hand-over error reported for a mortar tie was zero by construction on curved rims, that the cutting of curved facets was second order, and that the tests of two curved rims checked nothing independent. Its findings follow, then what the finishing agent did.

Tests of the builder's own run: 411 passed, 0 failed.

**What was built**

- (done) A1 (must_fix) TieReport.transfer_defect was zero by construction for mortar on curved rims: The finding is right: the report integrated with the very pieces the weights were made of, so 16 assertions '<= 1e-12' on curved joints could not fail. tie_report now cuts a mortar joint that has a curved edge a second time with half the divisions (CURVED_DIVISIONS // 2) and reports the difference as it is. A one-third (Richardson) scaling was tried and rejected: it reported 0.36 of the true error on an inner curved edge. Measured against the independent reference: reported/true = 2.4 to 17 on round pads, bosses and holes, 1.07 to 10.5 with a mid-side node inside the joint a tenth of its edge off, never below 1. The vacuous assertions are replaced by comparisons with the reference (true <= reported <= 30 * true, and true within a gate). Straight joints keep '<= 1e-12/1e-13'. The mutant 'report with the same pieces' and the mutant 'report divided by three' are both killed. Files: src/fea/fem/ties.py, tests/fem/tie_cases.py, tests/fem/tie_oracle.py, tests/fem/test_ties_weights.py, tests/fem/test_ties_build.py.
- (done) A2 (should_fix) cutting of curved facets was second order; weights off by 6e-3..1e-4, area short 1.4e-3: Confirmed and fixed. A curved facet is still cut in CURVED_DIVISIONS = 8 parts per edge, but every small triangle with a side on a curved edge is now halved RIM_HALVINGS = 3 times at that side, so 64 straight parts follow a curved edge (new _tile_pattern/_tiles). Facets curved only a little get half or a quarter of the divisions (SLIGHT_CURVE = 0.02) at the same error. The points are found on the other facet by Newton started from the flat-tile estimate (the old start silently converged to the second pre-image of the quadratic map on strongly curved facets: true hand-over error 1.6e-2 at an area ratio of 0.24). Weights against the reference at rims (8,12)/(16,24)/(24,40): 5.2e-5 / 8.2e-6 / 3.3e-6 (without the halvings 2.5e-3 / 6.45e-4 / 5.55e-4); sum of the areas within 1.8e-5 / 3.3e-6 / 8.8e-7. Files: src/fea/fem/ties.py, tests/fem/test_ties_weights.py.
- (done) A3 (should_fix) tests: no independent check for two curved rims, loose gates, limits tested only through the cache key: tie_oracle.py got an independent reference for facets with curved edges on both sides (signed convex outline pieces cut by Qhull, its own Newton, Richardson over 64/128 chords; shares no code with ties.py). Gates: pads (8,12)/(16,24)/(24,40) 1.5e-4 / 2.5e-5 / 1e-5 for weights, areas and cover (2.5 to 3 times measured), a third of that for the sum of the areas, half for the true hand-over error; boss 12 1e-5, boss 16 5e-6, hole 12 2e-6. The 0.98 cover and 0.997 area gates are gone (compared with the reference value). Brute-force boss test: 80 steps, gate 2e-4 -> 1e-5, straight-chord weights >= 0.1 off, and the brute force itself within 2e-6 of the reference. The conducting-joint test no longer skips curved facets (gates 3e-6 and 3e-5, measured 8.1e-7 and 1.0e-5). One case just inside and one just outside pins OUT_OF_PLANE_TOL, FACE_NORMAL_TOL, WEIGHT_MAX, CONDITION_MAX, INSIDE_TOL and FOLD_MIN. 21 mutants were run with a scratch import hook and all are killed, including the six of the review (one point per piece of a curved facet, OUT_OF_PLANE_TOL 1e-4, FACE_NORMAL_TOL 1e-3, INSIDE_TOL 1e-3, WEIGHT_MAX 10, CURVED_DIVISIONS 4), each by behaviour and not by a constant check. Files: tests/fem/tie_oracle.py, tests/fem/tie_cases.py, tests/fem/test_ties_weights.py, tests/fem/test_ties_build.py.
- (done) A4 (should_fix) plan.least_cover on curved rims was an artefact of flat tiles: Confirmed: with the halvings switched off the plan gives exactly the old numbers (0.993600 and 0.998859). With the graded tiles the cover is the true one within 4.6e-5 (8,12), 1.3e-5 (16,24) and 4.8e-6 (24,40) of the reference. Consequence a caller sees: on round pads with 16 and 24 curved edges the finer side is covered to 0.99979 and follows ('finer mesh'); before it was put at 0.99886, below COVER_MIN, and the sides were swapped with a note. COVER_FLOOR's comment now says 0.997 for curved edges from 8 edges on. Files: src/fea/fem/ties.py, tests/fem/test_ties_weights.py.
- (done) A5 (should_fix) cost on a rim-heavy joint: Confirmed and fixed: the joint is integrated once (blocks summed with bincount, own dual matrices put in afterwards), Newton works on the polynomial form with an active set and a near start, and slightly curved facets get fewer tiles. The review's joint (2238 dependent facets, 746 curved): plan 0.76 s, weights 1.98 s, report 1.18 s (was 4.1 / 44.7 / 21.0 s); its second joint 0.51 / 1.18 / 0.59 s (was 2.4 / 16.3 / 2.4 s). A time test stands beside test_two_thousand_dependent_facets: two rings of 360 and 250 curved edges (1220 facets, all curved) in at most 15 s of processor time, measured 5.2 s (old code 23 to 24 s); one slow run is repeated once. Files: src/fea/fem/ties.py, tests/fem/tie_cases.py, tests/fem/test_ties_weights.py.
- (done) A6 (nit) the amendment's limit on the condition of the covered mass matrix was absent: Added CONDITION_MAX = 1e3 on the condition number of the mass matrix of the modified functions over the tied part of every facet that gets dual functions of its own; above it mortar_weights refuses with tie_bad_weights and details['condition']. Measured: 11.35 for a whole straight facet, 12.8 at most on curved rims, 42 at COVER_FLOOR with a corner missing, 130 where the largest weight reaches WEIGHT_MAX. So it is a net behind the other two limits and only shows with both taken away: cover 0.60 builds (condition 949.6), 0.59 is refused (1057.8). It is part of the cache key. Files: src/fea/fem/ties.py, tests/fem/test_ties_build.py.
- (partly) A7 (nit) _on_curved has no inside test; refuse edges that are curved too much: More than a nit, as the experiment showed wrong weights without any message. Done: (1) Newton starts from the flat-tile estimate and so finds the true pre-image; (2) FOLD_MIN = 0.2: a curved facet on the joint whose area per unit of reference area falls below 0.2 of its largest value is refused with tie_curved_interface, new detail folded_facets, and the hint to mesh finer or with straight edges. The limit is on the area ratio and not on the mid-node offset the review proposed, because the offset does not say how near the fold is (an inner mid-side node 0.19 of the edge off gives 0.24 and is integrated well; a hole rim pushed by 0.20 gives 0.117). Not done: an inside test in _on_curved. With flat tiles a point beside an edge between two facets of the other side can be counted for the neighbour (outside by up to 4e-3 of a facet at an 8-edge rim); refusing those would refuse every curved joint, and the effect is inside the measured errors. It is written into the docstring of tie_pairing. Files: src/fea/fem/ties.py, tests/fem/test_ties_build.py.
- (not done) A8 (nit) _key hashes the whole mesh on every call: Nothing changed. The observation is right (the review measured 145 ms on a million nodes), but it is no one-line fix: a cheap fingerprint cannot see arrays changed in place, and an existing test (test_ties_build.py, 'the mesh, changed in place') requires that the kept ties are made again then.
- (done) A9 (nit) staggered polygon joint with 63 or more flat faces per turn is built with a note: Documented, behaviour unchanged (a refusal would change existing studies). Checked with an experiment (two prisms, one inside the other, turned by half a face): 62 faces per turn are refused (sine 0.0506 > FACET_ANGLE_TOL), 63, 64, 96 and 128 are tied by both methods with the note that the gap varies; the sides are up to 1.45 % of an element edge apart at 63 faces (the shift varies by 4.1 % of the edge) and 0.5 % at 128. The comment of FACET_ANGLE_TOL says so, and that nothing in the report measures what the corners cost. The review's 0.4 % / 1.1 % need a solve and were not re-measured. Files: src/fea/fem/ties.py.
- (done) B1 public pairing product: New frozen dataclass TiePairing and function tie_pairing(mesh, plan, degree=4) in ties.py (both in __all__): per integration point the row of mesh.tris and the reference coordinates on both sides and the weight in m^2, plus the covered share of every facet of both sides. It works for a mortar or a collocation plan; a shared-nodes plan raises InputError bad_tie_plan, a degree that is not a whole number from 1 to 8 raises InputError bad_tie_degree. Tests: weights add up to the common area to 1e-13, the two points of a pair coincide to 1e-13 of the side and differ by exactly the gap along the normal (also turned in space), a product of two quadratic fields is integrated to 1e-13 against a Gauss-Legendre rule, nodal forces of a pressure against the oracle, partial cover against Qhull, curved rims against the reference. On curved joints the shares of the other side come from a second cut with the sides swapped (from the points they were wrong by 2.7e-3). Files: src/fea/fem/ties.py, tests/fem/test_ties_weights.py.
- (done) B2 tie_method text of EXTRA_OPTIONS under 260 characters: The text is 253 characters now (tie_dependent 136, tie_position_tolerance 161). The table test asserts every text is under 260 characters, ASCII, one paragraph, and names its choices. Files: src/fea/fem/ties.py, tests/fem/test_ties_build.py.
- (not needed) B3 test 2 of package 2 must assert a quadratic field within 1e-12 at zero gap: Already there: test_mortar_weights_on_two_blocks asserts a quadratic field at 1e-13 of its largest value on both mesh ratios and both dependent sides (and test_edges_that_coincide_are_not_counted_as_overlaps does the same). Nothing changed. Files: tests/fem/test_ties_weights.py.
- (done) C1 plan_ties called directly raised no_faces and unknown_face without a hint: no_faces now carries 'give it the id of at least one face of the mesh'. unknown_face (a MeshError from the mesh) is raised again with the same code, message and details and the hint '<bonded contact i> must name faces of this mesh, which has the faces [...]' (first 20, then 'and N more'). The same hint comes from build_tied_constraints and unsupported. Files: src/fea/fem/ties.py, tests/fem/test_ties_build.py.
- (done) C2 no test for ScalarReduction with relation offsets: Two tests, no source change needed (mpc.py is untouched). Closed form for a chain with T2 = (T1 + T3)/2 + c: q (1/k0 + 4/(k1+k2) + 1/k3 + 1/k4) = hot - cold + 2 (k2 - k1) c / (k1 + k2), met to 1e-13; the offset changes start and right-hand side but not the matrix; held values that change in time; a chain of two offsets, a held node that is followed, a held tied node and a list of a NodeRelation and a DofRelation, each against a multiplier solve to 1e-12. The mutant that drops the shift from start() is killed. Files: tests/fem/test_mpc.py.
- (done) C3 no test for tie_resultants of a tie given as a DofRelation: One test with two seeds, no source change needed: a tie between nodes beside a tie given as five rows between single dofs with offsets, one of them following a dependent dof of the other tie, a support on one dependent dof of each. The resultants are the multipliers of each tie's own rows in the saddle-point solve, summed by direction, to 1e-10; the summary entry counts dofs; the first tie written out with DofRelation.from_nodes gives the same map and force; the DofRelation tie alone as well. Mutants (wrong direction, wrong summary key) are killed. Files: tests/fem/test_mpc.py.

**Measured**

- Five named test files: 411 passed in 102 s (review baseline 378). tests/fem + tests/ccx once: 1477 passed, 1 warning (pre-existing, tests/ccx/test_heat_and_energy_guards.py) in 109 s (baseline 1444). ruff on the seven files: clean. tests/nonlinear/test_tie_study.py + test_tie_reduction.py (the other builder's callers, only read): 66 passed.
- Weights against the independent reference, round pads with both rims curved, dependent a / b: (8,12) 2.2e-5 / 5.2e-5; (16,24) 4.5e-6 / 8.2e-6; (24,40) 3.3e-6 / 2.7e-6. Dual areas (share of the largest): 4.9e-6 / 5.9e-5; 1.0e-6 / 1.1e-5; 5.9e-7 / 2.2e-6. Sum of areas: 1.7e-6 / 1.8e-5; 2.7e-7 / 3.3e-6; 3.4e-7 / 8.8e-7. Cover: 7.6e-6 / 4.6e-5; 1.5e-6 / 1.3e-5; 1.0e-6 / 4.8e-6.
- Same joints, true hand-over error / reported transfer_defect (ratio): (8,12) a 2.85e-5 / 4.83e-4 (17), b 9.9e-6 / 2.4e-5 (2.41); (16,24) a 2.6e-6 / 3.6e-5 (13.6), b 8.6e-7 / 2.5e-6 (2.9); (24,40) a 1.13e-6 / 9.2e-6 (8.2), b 4.4e-7 / 2.0e-6 (4.6). Boss 12: weights 4.59e-6, true 8.1e-7, reported 3.3e-6 (4.1). Boss 16: 1.59e-6, 2.25e-7, 1.5e-6 (6.7). Hole 12: 4.9e-7, 7.8e-8, 1.05e-6 (13.5).
- Without the fix (same code, switches off): RIM_HALVINGS = 0 gives weights off by 2.50e-3 / 6.45e-4 / 5.55e-4 at (8,12)/(16,24)/(24,40) and the old covers 0.993600 and 0.998859; CURVED_DIVISIONS = 4 gives 3.9e-4 / 3.5e-5 / 2.2e-5.
- Least cover of the plan, old -> new: pads (8,12) side b 0.993600 -> 0.996964, side a 0.999891 -> 0.999930; pads (16,24) side b 0.998859 -> 0.999790 (dependent side changes from a, swapped, to b, 'finer mesh'); pads (24,40) side b 0.999478 -> 0.999958.
- One mid-side node on the rim of the joint moved in the plane by 1e-3 and 0.02 of its edge (8 cases): weights <= 5.9e-6, true hand-over error 4e-11 to 1.8e-6, reported/true 2.98 to 17.4; where the dependent side reaches past the curved rim the cover is 0.99779 and 0.95559 (reference 0.99778 and 0.95556).
- A mid-side node inside the joint a tenth of its edge off (area ratio 0.6): weights <= 1.8e-5, true error <= 2.7e-5, reported/true 1.07 to 10.5. At 0.19 of the edge (ratio 0.24): built, reported <= 1.1e-3. At 0.22 (ratio 0.12): refused, folded_facets 1.
- Rims pushed outwards/inwards with FOLD_MIN off, against the reference with a rule of order 14: boss +0.065..+0.40 of the edge (ratio 0.74..0.32) weights 4.5e-6..5.9e-5, true 8e-7..3e-5, reported 3.2e-6..4.7e-4; hole +0.15 (0.307) 3.6e-6 / 3.3e-7 / 3.9e-6; hole +0.20 (0.117) weights 9.7e-6 while the reference itself still moves by 1.0e-5; hole +0.25 and more: folded (bound below zero), the reference cannot be made, the old report showed 3e-5.
- Limits pinned: OUT_OF_PLANE_TOL: 0.9e-6 of the edge built, 1.1e-6 refused (curved_facets 2 for an inner edge, 1 for a rim edge). FACE_NORMAL_TOL: a fold of 1.8e-5 rad built, 2.2e-5 refused with curved_faces [6, 11]. WEIGHT_MAX (COVER_FLOOR off): cover 0.80 -> weight 2.927051 built, 0.79 -> 3.122870 refused; the oracle gives the same to 1e-9. CONDITION_MAX (both others off): 0.60 -> 949.64 built (weight 9.36), 0.59 -> 1057.83 refused; the oracle's matrix gives the same to 1e-6. INSIDE_TOL: 0.5e-9 outside -> 6 of 6 tied, 2e-9 -> 5 of 6. FOLD_MIN: ratio 0.24 built, 0.12 refused.
- Cost: review's rim-heavy joint (38252 nodes, 2238 dependent facets, 746 curved, 134098 pieces): plan 0.76 s, weights 1.98 s, report 1.18 s (review: 4.1 / 44.7 / 21.0 s). Second joint (2141 facets, 183 curved): 0.51 / 1.18 / 0.59 s (2.4 / 16.3 / 2.4 s). Rings 360/250 (1220 curved facets, 136736 pieces): 5.2 s processor time, old code 23 to 24 s; cover 0.9999976, tied area 1.32e-6 below the ring area, reported defect 4.5e-7.
- Straight joints, old (HEAD) against new: fully covered joints (two blocks, gap, 3:5, turned, small on big, boss and hole with straight rims, random triangulations, 2048 facets) have bit-identical weights, areas, shifts and cover; partly covered straight joints (pads 16/24 and 12/20 with straight rims, corner cuts) differ by round-off only (weights <= 1.1e-14, areas <= 3e-15); collocation identical everywhere.
- Tiles of a facet with one curved edge: 120 (64 chords) above an offset of 0.02 of the edge, 44 (32) down to 0.005, 18 (16) below. Slices of a round face that fall under the rule: weights off by 2.6e-6 (half cutting) and 1.1e-6 (quarter).
- Brute-force boss check: 80 steps per edge, the builder is 3.9e-6 from the brute force and the brute force 7.3e-7 from the reference (with 40 steps the brute force itself is 1.1e-5 off); straight-chord weights differ by 0.118.
- Condition numbers of the facet mass matrix: 11.35 whole straight facet, <= 12.8 on curved pads, bosses and holes, 42 at a corner cut of 0.9, 120.5 at 0.8, 130 at 0.79.
- tie_pairing on curved joints: sum of the weights within 1.7e-6 (8/12, a) and 3.3e-6 (16/24, b) of the reference area; the two points of a pair within 1e-15; nodal forces of a pressure within 2.7e-5 and 1.4e-5 of the largest; covered shares within 4.6e-5; a point of the other side up to 3.6e-3 outside its reference triangle at the 8-edge rim, 6.0e-4 at the 12-edge boss.
- The oracle itself: with its rule of order 6 the reference was wrong by up to 1e-4 where an inner mid-side node is a tenth of its edge off (it then said the report was 0.05 to 0.14 of the true error); from order 10 to 14 it moves by <= 2e-8 there and <= 5.5e-8 on all round joints, where order 6 had already been within 5.5e-8. Default raised from 6 to 10. Cost per reference: 0.4 s two blocks, 2 to 3 s boss/hole, 3 / 5.4 / 9 s pads.
- Staggered prisms (nit 9): 62 flats per turn refused (sine 0.0506); 63: built, max shift 1.45 % of the edge, shift varies by 4.1 %; 64: 1.41 % / 4.0 %; 96: 0.77 % / 2.2 %; 128: 0.50 % / 1.4 %; mortar transfer_defect is round-off there, so the report does not measure it.
- Mutants run against the final tests (import hook in a scratch folder, nothing in the repository): 21 of 21 killed: one point and degree 2 on curved pieces, OUT_OF_PLANE_TOL 1e-4, FACE_NORMAL_TOL 1e-3, INSIDE_TOL 1e-3, WEIGHT_MAX 10, CONDITION_MAX 1e4, CURVED_DIVISIONS 4, RIM_HALVINGS 2, SLIGHT_CURVE 0.08, no quarter cutting, FOLD_MIN 0.1 and 0.3, COVER_MIN 0.99, report with the same pieces, report divided by three, Newton from the corner, pairing cover from the points, ScalarReduction without the shift, resultant in the wrong direction, summary key.

**Where the plan was corrected**

- The as-built statement that a joint with curved rims is integrated to about 1e-5 did not hold: weights were off by 2.5e-3 at rims of 8 and 12 edges and 6.4e-4 at 16 and 24. After the repair it is 5.2e-5 at 8/12 and <= 8.2e-6 from 16 edges on. The module text gives these numbers.
- For mortar on a joint with a curved edge, transfer_defect cannot be round-off and should not be: it is now a measured estimate (7e-10 to 5e-4 on the joints measured), 1.07 to 17 times the true error. The Richardson third of the difference, which looks natural for a second-order error, was rejected on a measurement: it reported 0.36 of the true error where the error falls faster than the square.
- The amendment's limit on the condition of the covered mass matrix is in (CONDITION_MAX = 1e3), but the measurement shows it can never be the first limit: the condition is 130 where the largest weight reaches WEIGHT_MAX and 42 at COVER_FLOOR. It is a net behind the other two.
- The review's proposal to refuse a mid-node offset above about 0.15 of the edge was built as a limit on the area ratio of the facet (FOLD_MIN = 0.2) instead: the offset does not say how near the fold is. Offset 0.19 on an inner edge gives 0.24 and is integrated well, offset 0.20 on a hole rim gives 0.117, 0.25 is folded.
- The old one-sided assertion 'tied area <= smaller outline * (1 + 1e-12)' was true only because the old tiles were inscribed polygons. The tied area can now be 8e-7 above the smaller outline (pads 24/40, side b) while being 100 times closer to the true common area. It is replaced by a two-sided comparison with the reference (a third of the gate: 5e-5 / 8e-6 / 3.3e-6), and the reference itself is asserted to stay within the smaller outline.
- An oracle is only as good as its rule: tie_oracle's Gauss rule of order 6 was wrong by up to 1e-4 on an inner edge curved by a tenth, which first looked like the builder under-reporting by a factor 7 to 20 and like a disagreement of 4.5e-4 at an area ratio of 0.12. With order 10 (the new default; 14 changes <= 2e-8) the builder was right in every case. The reference is still not sure of itself below a ratio of about 0.3, so nothing below is gated against it.
- Gates were set at 2.5 to 3 times the error measured after the repair for the binding quantity, as the review proposed ('a few times the post-fix error'); no gate was loosened to pass and no test was left out because a gate could not hold.

**Not done by this builder**

- src/fea/fem/__init__.py is not my file: the lazy export table (the lines with "TieOptions": "ties" ... "tie_report": "ties", lines 29 to 31) should get "TiePairing": "ties", "tie_pairing": "ties", so that 'from fea.fem import tie_pairing' works. Until then the names are reached as fea.fem.ties.tie_pairing and fea.fem.ties.TiePairing.
- A8: _key still hashes the whole mesh on every call. Not a one-line change: an existing test requires that a mesh changed in place gets its ties made again, which a cheap fingerprint cannot see.
- A7, the part not done: no inside test in _on_curved. A point beside an edge between two facets of the other side can be counted for the neighbour (up to 4e-3 of a facet outside at an 8-edge rim). Its effect is inside the measured errors and it is documented in tie_pairing; a proper cure is to cut curved facets by their true outlines, which is a new piece of work.
- A9: the staggered prism joint is documented, not refused. The review's 0.4 % / 1.1 % stress error was not re-measured (it needs a solve); the comment gives only what I measured.
- Texts outside my files that still describe the old state (the plan/design text on ties, wherever it says the hand-over error of a mortar tie is round-off, or that curved rims are integrated to 1e-5): they should say what the module text of ties.py says now. I did not touch them.
- tie_pairing on a joint that is not in a plane z = const, or with a gap that varies, is tested only through the turned two-block cases; the curved reference of the oracle works in a plane z = const only.

### Findings of the second review of the tie builder

A second agent that could not edit read the uncommitted work and ran its own checks (25 of them). It reported 1 finding(s) that had to be fixed, 4 weaknesses and 4 small points; its run of the tests: 378 passed, 0 failed. Edits outside the allowed files: none.

**Findings (small points left out)**

- [must fix] src/fea/fem/ties.py: TieReport.transfer_defect is zero by construction for a mortar tie, so on curved rims it states round-off where the real hand-over error is 1e-5 to 1e-3. Lines 1139-1144 integrate the unit pressure with the builder's own pieces and points (_pieces), the same ones the weights were made with. With dual functions that add up to 1 at those points, W^T load = M^T 1 = direct holds as an identity whatever part of the joint the pieces miss. The field text (lines 1102-1104) says 'Round-off for mortar', which is true only where the pieces are exact (flat facets with straight edges). The assertions on it in tests/fem/test_ties_weights.py line 549 (test_round_faces_with_curved_rims) and line 575 (test_a_round_outline_on_a_plain_plate, curved cases) therefore cannot fail for any error of the cutting.
- [should fix] src/fea/fem/ties.py: The 8 by 8 cutting of facets with a curved edge (_tiles, lines 457-471, used by _pieces 916-946) is second order in CURVED_DIVISIONS, and where BOTH sides have a curved rim the weights are off by more than the design states ('6e-4 to 9e-4', research/synthesis/stream-1-tie-design.md line 545). The error shows one to one as a stress error at the rim in a uniform-pressure patch test, it is 10 to 20 times the error of the conforming mesh when the coarse side follows, and it does not fall when both meshes are refined. relation.area no longer 'adds up to the tied area' (docstring line 1006). Rows still add up to 1 (7e-16) and a linear field is still exact (2e-15), so nothing in the build notices.
- [should fix] tests/fem/test_ties_weights.py: No test checks the weights of two curved rims against anything independent, and the gates at curved edges are far looser than what the code does. test_round_faces_with_curved_rims: rows, linear field and transfer_defect hold by construction; the remaining gates are least_cover >= 0.98 (the code gives 0.99360 to 0.99999) and area >= 0.997 of the smaller outline (the code gives 0.999077 to 0.999996), a slack of 3 to 750 times. test_mortar_weights_with_curved_edges_against_brute_force (line 596, one curved rim only) has the gate 2e-4 where the code is at 7e-7. test_a_joint_that_conducts_can_be_made_of_every_mortar_tie (tests/fem/test_ties_build.py line 487) leaves its accuracy branch out when a dependent facet is curved. Several limits are tested only as part of the cache key (test_a_change_of_a_limit_gives_a_new_plan), not by value.
- [should fix] src/fea/fem/ties.py: On curved rims plan.least_cover is an artefact of the flat tiles, not the cover of the facet, and lines 804-819 take decisions from it. Two faces with the same circular outline come out as 'not fully covered' (below COVER_MIN = 0.999) on one side, which starts the trial of the other side, swaps the dependent side to the coarse mesh when that side happens to come out above 0.999, and writes a note that is not true of the geometry.
- [should fix] src/fea/fem/ties.py: A joint whose facets mostly touch a curved rim costs about a minute for 2000 dependent facets, against under a second for the same mesh with straight edges. Every facet with a curved edge becomes 64 tiles, each pair of such facets is clipped tile by tile, _pieces (with the Newton search of _on_curved, lines 474-497) is run three times over the same pieces (own dual functions line 971, mortar integrals line 1021, report line 1139), the Newton loop keeps iterating all points until the last has converged, and line 1032 adds a sparse matrix per chunk.

### Package 3 as built: linear static across a tie

Tests of the builder's own run: 1007 passed, 0 failed.

**What was built**

- (done) Step 1: linear static solve chain and oracle helper: New helper file. solve_static runs build_tied_constraints, assemble_stiffness, assemble_loads, constraints.reduce, fea.solvers.solve_linear (SuperLU unless asked otherwise), expand, reactions, strain_stress_ip. saddle_point keeps the full stiffness with one multiplier per held and per tied dof. Its weights come from tie_oracle and its rows are written in the helper, so it shares no code with compose() or ties.py (only the assembled stiffness and the load are common). Also a tapered mesh for the wedge gap, the study builder and the error measures. Files: tests/fem/tie_static_cases.py.
- (done) Step 3: note threshold SHIFT_NOTE = 0.025: Three exact replacements in ties.py. (1) Constant SHIFT_NOTE = 0.025 with its comment, after SHIFT_SPREAD_TOL. (2) tie_report adds a note when max_shift > SHIFT_NOTE * edge * (1 + TOLERANCE_SLACK): how far the tied nodes lie from the places they follow, that the gap is bridged and no node is moved, and that a force along the joint leaves a moment of force times gap that no support carries. (3) SHIFT_NOTE added to _limits(), which an existing test requires of every limit. All three are proved by test_a_gap_above_the_note_threshold_is_said_with_what_it_costs, which also solves the case and finds that moment to 1e-10; (3) also by the existing test_every_limit_of_the_module_is_part_of_what_is_kept. Files: src/fea/fem/ties.py.
- (partly) Step 2, tests 1 to 7, 9 and 10: All tests are written and pass at the plan's tolerances. They found no defect in mpc.py or ties.py; mpc.py was not edited. Partly, because in the wedge test the 0.5 % gate is asserted on stress zz in all cases, but on all components only with the lower block held (see plan_corrections). Files: tests/fem/test_ties_static.py.
- (done) Step 4, test 8 and amendment (e): manufactured solution: Gates energy order >= 1.5 and L2 order >= 2.5 between the two finest levels, with their source (theory bounds of the dual quadratic basis, decided by the stream owner before the first run) written next to them. Both dependent sides pass. Files: tests/fem/test_ties_static.py.
- (done) Amendment (a): patch tests driven by displacements: The followed face is moved by a support while base and top stay; and both blocks are stretched along the joint with nonzero prescribed values on nodes that others follow. Stress and displacement are exact to 1e-10 for both dependent sides. A trial mutant that leaves out the tie part of u0 is caught by exactly these four cases. Files: tests/fem/test_ties_static.py.
- (done) Amendment (b): clamped face that cuts the joint: Part of the saddle-point test: faces x = 0 of both blocks clamped, under shear and under bending. Displacement, nodal reactions and tie forces within 1e-9 of the oracle, reactions sum to minus the load within 1e-10. The test also shows that the plain residual at the held dofs is off by at least 1 % of the load there, so the case really exercises held nodes that others follow. Files: tests/fem/test_ties_static.py.
- (partly) Amendment (c): bending with a linear traction, nu = 0: Mortar with the side the builder chooses (the finer one): at most 0.5 % of p at 2:3 holds, and halving holds from 4:6 to 8:12. Collocation is pinned within 5e-4 at 7.02, 9.60 and 11.22 % and rises. Halving from 2:3 to 4:6, and the whole gate with the coarser side forced to follow, do not hold and are not asserted. Files: tests/fem/test_ties_static.py.
- (done) Amendment (d): mixed precision on the card: Marked gpu. The tied patch at 2:3, 3:5 and 8:12, both sides, solved by cuDSS mixed with no fallback: the factor stays float32, escalated_from is absent, no notes, at most 6 iterations, stress and displacement within 1e-10. Files: tests/fem/test_ties_static.py.

**Measured**

- Patch test 2:3 and 3:5, both sides, gap 0, 1 %, 2.5 %: largest stress error 1.9e-14 p, displacement 1.0e-14, reaction sum 6.3e-15, tie resultant in-plane parts 3.4e-15, sum of tie forces 6.7e-16 of the load (gates 1e-10 and 1e-12)
- Wedge gap 0 to 2.5 % of the edge, 2:3, upper block with an inclined bottom face, lower block held only: stress zz off by 5.7e-5 p (side a follows) and 3.6e-4 p (side b); largest error of any component 1.3e-4 and 3.6e-4
- Same wedge, both blocks held sideways: stress zz 4.17e-3 p (a) and 2.89e-3 p (b); largest error of any component 6.26e-3 (a) and 4.11e-3 (b)
- Same, gap to 1.25 %, both held: stress zz 2.09e-3 (a) and 1.43e-3 (b)
- Upper block turned as a whole (tie_cases.wedge), pressure on its tilted top, 2.5 %: stress zz 0.5 to 1.5 % of p, any component 2.1 to 5.2 %; the load itself is then not along z
- Moment left by a 200 N force along the joint: 0.02 N m at a gap of 0.1 mm and 0.2 N m at 1 mm, equal to force times gap
- Saddle-point oracle 2:3, load combining shear and moment: displacement 1.5e-14, reactions 9.7e-15, tie forces 8.3e-15 relative at most (gate 1e-9)
- Clamped face across the joint, same combined load: reaction sum plus load 4.2e-15; residual at the held dofs alone off by 2.0 % (side a) and 2.9 % (side b); 5 and 7 dependent nodes on the clamped face
- Matching meshes against one mesh, 3x3x1 and 3x3x2, combined load: 5.9e-15 relative at most (gate 1e-10)
- Manufactured solution, wavelength 2 in a unit cube, 2:3 / 4:6 / 8:12, side a (coarser) follows: energy 0.1391, 0.04297, 0.01278, orders 1.69 and 1.749; L2 0.0526, 0.00779, 0.00111, orders 2.76 and 2.817
- Same, side b (finer) follows: energy 0.1435, 0.04194, 0.01129, orders 1.77 and 1.893; L2 0.0556, 0.00751, 0.000878, orders 2.89 and 3.097
- Same with collocation (not a test): orders between the finest levels energy 0.90 (a) and 1.26 (b), L2 1.39 (a) and 1.82 (b)
- Collocation patch 2:3, side b follows, all sides sliding: szz/p 0.83207 to 1.09392 (pins 0.8321 and 1.0939 within 5e-4); side a follows: 0.770 to 1.258
- Bending nu = 0, mortar, side b (finer, chosen by the builder), 2:3 / 4:6 / 8:12: 4.419e-3, 2.313e-3, 1.154e-3 of p, ratios 0.523 and 0.499
- Bending nu = 0, mortar, side a (coarser, forced): 5.73e-2, 5.31e-2, 2.69e-2 of p, ratios 0.928 and 0.506
- Bending nu = 0, collocation, side b: 7.016e-2, 9.603e-2, 1.122e-1; side a: 0.222, 0.224, 0.265
- Mixed precision cuDSS on the tied patch: 2 iterations at 2:3, 3 at 3:5 and 8:12, float32 factor kept, stress error at most 7.8e-12 p
- Default solver against SuperLU, 2:3 and 4:6: cuDSS mixed 4.6e-14, CHOLMOD 4.2e-14, MUMPS 4.8e-14 relative at most (gate 1e-10)
- Three trial mutants outside the repository, non-gpu tests: basis change left out 31 of 45 fail, plain projector for the reactions 22 of 45 fail, tie part of u0 left out 4 of 45 fail

**Where the plan was corrected**

- Amendment (c), halving per level: it does not hold from 2:3 to 4:6 on two_blocks (ratio 0.523; 0.512 and 0.519 with other sideways supports). It holds from 4:6 to 8:12 (0.499). The evidence run in the plan had 4.77e-3 at 2:3 where I measure 4.42e-3; the two finer levels agree (2.31e-3 against 2.32e-3, 1.154e-3 against 1.15e-3), so only the coarsest mesh differs and I could not reproduce that setup. The first-order trend stands. The test asserts halving between the two finest levels and that the error falls before that.
- Amendment (c), 0.5 % of p at 2:3: holds only when the finer side follows, which is the builder's choice here. With the coarser side forced (tie_dependent a) the error is 5.7 % at 2:3, 5.3 % at 4:6 and 2.7 % at 8:12. I see no sign of a builder defect: on the 2:3 mesh the tied answer agrees with the independent saddle-point solve to 1e-9 for that side too, and the uniform patch is exact. No gate was written for it.
- Test 3, wedge gap: the plan does not say how the wedge is made. tie_cases.wedge turns the whole upper block, so the pressure on its top is no longer along z and a uniform stress is not the exact answer (0.5 to 1.5 % in zz). The test uses a block whose bottom face alone is inclined. There zz is within 0.42 % (plan: 0.39 %). With both blocks held sideways and side a following, stress xx is off by 0.63 % of p, so 'within 0.5 %' is asserted for zz in all four cases and for all components only with the lower block held.
- Step 3: SHIFT_NOTE equals the default position tolerance (2.5 % of the same edge), so for a uniform gap the note only appears when a study sets a larger tie_position_tolerance. The comparison carries the relative slack TOLERANCE_SLACK, so a gap of exactly the default tolerance is not noted. On a wedge that reaches the tolerance, max_shift can exceed 2.5 % by about 2e-8 of itself and both notes appear.
- Test 9: the pins 0.8321 and 1.0939 belong to side b (the finer) following with both blocks sliding on x = 0 and y = 0. With only the lower block held the range is 0.8324 to 1.0927, and a fixed base gives 0.820 to 1.138. The test states that setup.
- Step 1: the chain and its helpers are in tests/fem/tie_static_cases.py, not in tie_cases.py, as my task asked. Its materials argument is optional and taken from the study.

**Not done by this builder**

- Amendment (c), halving from 2:3 to 4:6 for mortar: not asserted, measured ratio 0.523.
- Amendment (c) with the coarser side forced to follow: not asserted, measured 5.73, 5.31 and 2.69 % of p. It is recorded only in this report, not in a test.
- Test 3, 0.5 % on every stress component with both blocks held sideways: not asserted, measured 0.63 % in stress xx with side a following (0.41 % with side b).
- The plan file still has the older texts (test 3 without the wedge's shape, amendment (c) without the dependent side); it is not my file.

### Package 4 as built: modal and buckling across a tie

Tests of the builder's own run: 1007 passed, 0 failed.

**What was built**

- (done) Test 1: rigid-body modes of a free tied pair, eigen solver against constraints: Free pairs at 2:3 and 3:5, both dependent sides, gap 0 and 2.5 % of the dependent edge, straight and turned in space: the eigen solver flags six rigid modes, constraints.rigid_body_modes is 6, the product's gate (eigen_gates, called as run_modal calls it) passes, and one welded mesh gives the same count. Rigid modes must stay 100 times below the solver's 1e-13 energy tolerance. Also covered: collocation with an overhang, partial faces, a gap that varies by 9e-7 of the edge, a pair 100 m from the origin, curved rims, a slender pair, supports that leave 3, 1 or 0 motions, and a factorization on the card. No defect found, no source change needed. Files: tests/fem/test_ties_eigen.py, tests/fem/tie_eigen_cases.py.
- (done) Test 2: an uneven gap: The free wedge pair raises tie_shift_free_body with a hint and six free motions. The same pair with a fixed base builds with the note and has no rigid mode. A further test composes the free wedge without the refusal and shows what the refusal prevents: only four rigid modes remain, in both counts. Files: tests/fem/test_ties_eigen.py.
- (done) Test 3: reduced mass: Cholesky succeeds, and the 3 x 3 mass seen by rigid translations equals density times volume within 1e-12, at 2:3 and 3:5, both sides, with and without a gap. Files: tests/fem/test_ties_eigen.py.
- (done) Test 4: matching meshes against one mesh: First 6 elastic eigenvalues within 1e-8 at eigen tolerance 1e-12, free and held, two meshes. Added for meshes that do not match: a dense solve on a null space of the tie rows, which shares no code with the composed map (it does take the weights from the tie builder), gate 1e-10. Files: tests/fem/test_ties_eigen.py.
- (partly) Test 5: cantilever of two tied halves: First bending frequency within 1 % of Euler-Bernoulli (formula written out in the test) for the plan's divisions with the finer half clamped, and for elements half as long with either half clamped, both dependent sides. The plan's divisions with the COARSE half clamped miss the gate at +1.18 %; no 1 % assertion is made there. That case is tested instead to lie between one mesh of the coarse and one of the fine divisions. Files: tests/fem/test_ties_eigen.py.
- (partly) Test 6: Euler column of two tied halves: Matching halves tied equal one mesh within 1e-8 on all three factors. Meshes that do not match are within 1 % of pi^2 E I / (4 L^2) in the same arrangements as test 5; the plan's divisions with the coarse half clamped miss it at +1.22 %. Reuse is asserted on StudySolver.records: one record, no refactorization, and its n_solves equals the one static solve plus the eigen solver's factor_solves. Files: tests/fem/test_ties_eigen.py.
- (done) Test 7: symmetry of the reduced geometric stiffness: Asserted at 1e-14 on the product T^T K_g T before symmetrising (reduce_matrix with symmetric=False). The default output is made exactly symmetric, so a test on that alone could not fail. The energy q.Kg_ff.q = u.K_g.u is checked too. It is part of test_buckling_load_of_a_tied_column. Files: tests/fem/test_ties_eigen.py.
- (done) The product's own runners on a tied map (not in the plan): run_modal and run_buckling, unedited, are run with fea.fem.constraints.build_constraints monkeypatched to build_tied_constraints (the change package 8 makes). All their checks give the expected status, and frequencies and load factors equal those of the test helper within 1e-12. Files: tests/fem/test_ties_eigen.py.
- (not needed) Steps 1 and 2 in mpc.py and ties.py: Already in the code and confirmed through the eigen solvers. I made no edit to src/fea/fem/mpc.py or src/fea/fem/ties.py.

**Measured**

- Test 1, rigid modes of free tied pairs at 2:3, 3:5 and 4:6 (gap 0 and 2.5 %, both sides, mortar and collocation, turned or not): found 6, counted 6 in all 48 cases; energy share at most 2.1e-17 against the limit 1e-13; next mode 1.4e-3 to 7.3e-3
- Test 1, one welded mesh (2,2,1)+(2,2,1): found 6, counted 6, energy share 1.9e-17
- Test 1, rigid eigenvalues over the seventh: 6e-16 to 7e-15 (the plan's prototype had 6e-14 to 7e-14)
- Test 1, harder joints, all 6 and 6: gap varying by 9e-7 of the edge 5.5e-17; 100 m from the origin 5e-18; curved pads, bosses and holes with 8 to 16 rim edges at most 4.1e-17
- Test 1, slender free pair of 200:1 (thickness 1 mm, length 0.2 m): found 6, counted 6, rigid 1.3e-17, first elastic mode 5.8e-11, so a factor of 580 above the limit; one mesh of that shape 9.4e-11
- Test 1, that 200:1 tied pair gets status 'warn' from the eigen_residual gate, with 6 of 6 rigid modes; the one-mesh case (coarser, 12075 unknowns against 23715) passes with a worst residual of 9.6e-7 at a round-off floor of 1.7e-6. Not in the tests
- Test 1, supports that leave 3, 1 and 0 motions, turned or not: both counts agree
- Uniform gap 2.5 % against no gap: first elastic frequency equal to all printed digits (73513.5641 Hz with side a following, 73666.5023 Hz with side b)
- Test 2, wedge with a gap of 0 to 1e-4 m (1.4 % of the edge), composed without the refusal: 4 rigid modes found and counted; the two lost rotations at 9.3e-7 and 2.6e-6 of the seventh eigenvalue
- Test 3, mass seen by a translation against density times volume: at most 2.6e-15 relative; smallest eigenvalue of the reduced mass 4.6e-6 to 1.3e-5 kg, largest 6.0e-4 to 1.4e-3 kg
- Test 4, matching blocks tied against one mesh, first 6 elastic eigenvalues: 4e-16 and 1.6e-15 free, 1.3e-14 and 1.9e-14 held
- 2:3 against the dense null-space solve, 8 elastic eigenvalues: at most 1.1e-13
- Test 5, first frequency against Euler-Bernoulli (side a / side b following): (3,3,6) clamped with (2,2,4) free +0.706 % / +0.706 %; (2,2,8) with (3,3,12) +0.480 % / +0.482 %; (3,3,12) with (2,2,8) +0.269 % / +0.268 %
- Test 5, plan divisions with the coarse half clamped, (2,2,4) with (3,3,6): +1.176 % / +1.177 %; one mesh of the coarse divisions +1.214 %, of the fine ones +0.671 %
- Test 6, first load against pi^2 E I / (4 L^2), same order: +0.820 % / +0.818 %; +0.479 % / +0.484 %; +0.276 % / +0.272 %
- Test 6, coarse half clamped: +1.214 % / +1.218 %; one mesh of the coarse divisions +1.341 %, of the fine ones +0.700 %
- Test 6, matching halves tied against one mesh: at most 1.8e-10 on three load factors, at most 2.0e-10 on six modal eigenvalues
- Test 6, factorizations recorded: 1, with 22 to 25 solves (1 static, 21 to 24 by the eigen solver)
- Test 7, asymmetry of T^T K_g T before symmetrising: at most 1.1e-16 of its largest entry; 0 for matching halves
- Card (cuDSS), 30303 unknowns, 8:12 blocks: native float64 worst rigid residual 2.7e-13; default emulated float64 5.0e-9 to 6.0e-9, and above 1e-8 in one run (converged False); counts 6 and 6 every time
- Card, emulated float64, 27783 unknowns: tied 10:10 rigid residual 1.3e-8 to 4.4e-8, one mesh 3.6e-10 to 1.3e-8; elastic residuals at most 6.7e-11; CHOLMOD and native float64 about 2e-13
- Mutation check, CPU tests only (62): RELATION_MOTION_TOL 1e-20 fails 31; RELATION_MOTION_TOL 1.0 fails 51; SHIFT_SPREAD_TOL 1.0 fails 1; mass reduced without the followers' share fails 17; one entry of every reduced matrix off by 1e-6 fails 23
- Run time of the new test file: about 21 s in one process

**Where the plan was corrected**

- Tests 5 and 6, the 1 % gate: the plan does not say which half is clamped. With the finer half clamped its divisions pass (+0.71 % and +0.82 %). With the coarse half clamped they miss it (+1.18 % and +1.22 %). The cause is the coarse mesh and not the tie: one conforming mesh of the coarse divisions gives +1.21 % and +1.34 %, and the tied value lies between the coarse and the fine conforming mesh in both analyses. The gate was not widened; that arrangement has no 1 % assertion.
- Tests 5 and 6: columns with elements half as long were added, with either half clamped, so both arrangements are held to 1 % at a mesh that can meet it.
- Test 7: reduce_matrix symmetrises by default, so symmetry of its output is true by construction. The 1e-14 gate is applied to the product before that step.
- Risk list, 'the tied case sat close to the energy tolerance': the prototype number (6e-14 to 7e-14) was a share of the seventh eigenvalue. The eigen solver compares the strain energy with |phi|.|K|.|phi|, and there the tied pairs sit at about 1e-17, some 2000 times or more below 1e-13. The risk did not show on any joint measured.
- Test 1 on the card: the eigen solver's converged flag is asserted with native float64 only. With the default emulated float64 factor the residual of the rigid modes scatters around the 1e-8 limit, on one mesh without a tie as well. My first version asserted the flag with the emulated factor and failed on it. Counts, energies and elastic residuals are asserted with both.
- Test 2, reason 4 of 'Why' in the plan (a wedge leaves rigid modes at 2.6e-5 of the seventh eigenvalue): on the wedge used here, 1.4 % of the edge, it is 9.3e-7 and 2.6e-6. Same effect, smaller gap.

**Not done by this builder**

- Tests 5 and 6 within 1 % for the plan's divisions with the coarse half (4,2,2) clamped: the gate does not hold there (+1.18 % frequency, +1.22 % load) because of the coarse mesh itself. The numbers are in the test file and that assertion is left out.
- src/fea/solvers/eigen.py (not my file): with cuDSS's emulated float64 factor on a free body, the rigid-mode residuals land at 4e-10 to 4e-8, so EigenResult.converged can come out False and the product then adds the warning 'eigen_converged' to a correct answer. It happens on one mesh without a tie. Likely change, not tried: _polish_rigid runs only when the factor calls itself inexact (if not solve.exact), and StudyFactor always says exact; run it also when a rigid residual is above residual_limit.
- The plan's 'Done when' asks for the whole suite; I was told not to run it, so only tests/fem was run.

### Package 5 as built: thermal stress with given temperatures, and the scalar piece

Tests of the builder's own run: 954 passed, 0 failed.

**What was built**

- (done) Tests 1 to 3: thermal stress across a tie with given temperatures: New tests with build_tied_constraints, assemble_loads(delta_t_nodal=, thermal_degree=) and strain_stress_ip(delta_t_nodal=), at 2:3 and 3:5, both dependent sides, blocks of different height. Added beyond the plan: free expansion over an open uniform gap and with collocation; a temperature linear in x, y and z on a free pair (exact displacement of degree 2, rules of 4 and 15 points); a given temperature that jumps at the joint between two materials with different expansion; the tie force and the reactions of the held pair. Files: tests/fem/test_ties_thermal_stress.py, tests/fem/tie_thermal_cases.py.
- (done) Test 4: thermal_tie_not_supported: Thermal studies (also with given_temperature=True) and thermal_stress with solved temperatures are refused with code, hint and details. thermal_stress with temperatures given by the caller or by temperature_from is accepted. build_tied_constraints raises the same code for a thermal study. Files: tests/fem/test_ties_thermal_stress.py.
- (done) Test 5: conduction across a tie with ScalarReduction: The conductivity matrix is built in the helper from tet10_grad and compared once with fea.fem.thermal. Temperature, flux at every integration point and total heat are checked for one and two conductivities and both dependent sides. Also added: held temperatures on the outline of the joint; one time step with film, flux and heat capacity against a dense multiplier solve, including the heat of a held face that cuts the joint; collocation shown to be inexact; the overshoot; the covered facets from tie_pairing. Files: tests/fem/test_ties_thermal_stress.py, tests/fem/tie_thermal_cases.py.
- (done) Test 6 and amendments (a) and (b): joint_conductance: Two blocks joined by h_c only, with one and with two conductivities, both dependent sides, h_c = 2e3 and 2e4. Temperature, flux and the jump q / h_c at every dependent node are within 1e-10 (the jump relative to itself). Also a three-block model with one tie and one conducting joint, and the refusal joint_basis_missing for partial collocation and for a mortar relation whose change of basis was dropped. Files: tests/fem/test_ties_thermal_stress.py.
- (partly) Amendment: joint conductance refused by name for collocation: Only collocation that leaves nodes untied is refused. Collocation that ties a whole side carries the change of basis, so joint_conductance accepts it and the result is not exact. The new test records that; no source was changed (see plan_corrections and not_done). Files: tests/fem/test_ties_thermal_stress.py.
- (not needed) Edits to src/fea/fem/ties.py and src/fea/fem/mpc.py: No edit was made to either file. Steps 2 and 3 of the package were already in the code and passed.

**Measured**

- Unless a line says otherwise, values are the largest over 2:3 and 3:5 and both dependent sides; block heights 10 and 15 mm, side 20 mm.
- Test 1, mortar, no gap: stress 2.9e-14 of E alpha dT, displacement error 1.2e-14 of alpha dT side
- Test 1, mortar, uniform gap 0.05 mm: stress 2.3e-14, displacement 1.1e-14; collocation without gap: stress 2.5e-14, displacement 9.2e-15
- Linear temperature, free pair: stress 2.5e-13 of E alpha dT_max with the 4-point rule, 2.2e-12 with the 15-point rule
- Test 2, mortar: stress error 2.8e-14 of E alpha dT; the same case with collocation: 22.7 % (scratch run, not a test)
- Test 3, mortar (E 200 and 70 GPa, nu 0): stress error 2.8e-14 of the closed form; with a temperature jump and two expansions 2.8e-14; the same case with collocation: 20.1 % (scratch run)
- Test 5, mortar: temperature 1.9e-14 of the difference, flux at the integration points 2.2e-13, total heat 9.6e-15 (one and two conductivities)
- Test 5 with collocation: temperature 2.2 % of the difference, local flux 33 %, total heat 0.55 %
- Test 6 and (a), (b), mortar, h_c 2e3 and 2e4: temperature 4.0e-14 of the difference, total heat 4.1e-14, local flux 7.1e-13, jump at every dependent node 1.1e-13 of q / h_c
- Test 6 with a fully tied collocation relation (accepted by joint_conductance): total heat 0.59 % off, local flux 44 %, jump 14.5 %
- Test 6 with mortar and lumped=True: total heat 3.9 % off, temperature 8.3 % of the difference, jump 66 %
- Held outline of the joint, heat along the joint: error 3.9e-14 or less of the range on three meshes
- Held outline, heat through the joint, 2:3 / 4:6 / 8:12: largest error 2.4 % / 1.2 % / 0.60 % of the range when the coarse side follows, 0.046 % / 0.016 % / 0.008 % when the fine side follows; root mean square 3.2e-3 / 9.5e-4 / 2.6e-4 and 7.1e-5 / 2.1e-5 / 5.7e-6
- One time step against the dense multiplier solve, 2:3: temperature 6.8e-15 of the range, heat of the held nodes 3.5e-15. The rest A T - b at the held nodes alone misses 0.75 % (side a follows) or 0.40 % (side b) of the total
- Share of negative mortar weights: 40 % and 37 % at 2:3 (side a, side b follows), 46 % and 43 % at 3:5; the negative weights of one row add up to at most 1.26 (coarse side follows) or 0.48 (fine side follows)
- Overshoot, steady, 3:5, fine side follows, lower block with one side face held at 1 and the bottom at 0: a tied temperature 8.9e-4 above the hottest held one; none when the coarse side follows
- Overshoot, one short time step (rho c 3.6e6, k 45, 0.05 s) on the same model and meshes: a tied temperature reaches 1.007 at 3:5 with the fine side following. Undershoots reach -0.34 of the range at 2:3, but nodes that are not tied reach -0.30 there too, so most of that is the coarse mesh in a steep front and not the tie
- classify_surface of the cooling engine marks 0 covered facets on two tied blocks; tie_pairing gives all 26 (18 and 8), each covered to 1 within 2e-15
- floating_bodies(mesh, bottom nodes) on two tied blocks returns [2]: the heat solver would call the upper block unanchored
- Mutants, new tests that fail: basis change left out of the mortar weights 49 of 75, left out of joint_conductance 19, followers of held nodes dropped from ScalarReduction.start 9, dual functions replaced by shape functions 67, given_temperature ignored 1
- tests/fem/test_ties_thermal_stress.py: 75 passed in 4.2 s. tests/fem: 954 passed in 108 s, including test files that other agents were adding to the folder at the time

**Where the plan was corrected**

- The amendment asks that joint conductance be refused by name for collocation. As built, that holds only for collocation that leaves nodes untied. A fully tied collocation relation carries nodal_from_area_basis (the existing test test_the_change_of_basis_goes_with_every_relation_that_has_whole_areas requires it), so joint_conductance accepts it. Measured result: total heat 0.59 % off, jump at a node up to 14.5 % off. I pinned today's behaviour in a test instead of changing it, because NodeRelation does not say which method made it.
- 'Exact for a perfect tie' has a limit the plan does not state for heat: where a held temperature lies on the outline of the joint and heat flows through the joint, the result is not exact. I first wrote that test with the 1e-10 gate for a linear field in x, y and z, and it failed with up to 1.2 % of the range. The cause is the rule that a support wins: the tie row of a held dependent node is dropped, so the support takes the heat that node would have handed on. It is the scalar form of the weakness already noted for displacements. The gate was not widened: the test keeps 1e-10 for heat along the joint, where the claim holds, and a separate test requires the error for heat through the joint to at least halve with the element size.
- In test 1 the displacement alpha dT x does not hold for the upper block over an open gap: the gap has no material that expands, so its z displacement is alpha dT (z - gap). The test uses that.
- Test 2 says 'sides free': the blocks slide on x = 0 and y = 0, and the other two sides are free. This leaves the stress state unchanged and removes the rigid motions.
- 'Done when the whole suite passes' was not checked, by instruction. The folder tests/fem was run.

**Not done by this builder**

- Refusal of a fully tied collocation relation in joint_conductance. Proposed change: NodeRelation in mpc.py gets a field exact_transfer: bool = True, collocation_weights in ties.py sets it to False, and joint_conductance raises NotSupportedError (for example joint_needs_mortar, hint: set tie_method to mortar) when it is False and lumped is not True. Then test_the_joint_of_a_collocation_tie_is_not_exact has to expect the refusal. Until then the heat stream must check plan.method == 'mortar' itself.
- ScalarReduction has no public way to get the heat that held nodes put in. Proposed addition in mpc.py: def held_heat(self, A, b, t): return self._S_fixed.T @ (A @ t - b). The tests do the same from public data for ties that are not chained (held_heat in tie_thermal_cases.py). No test proves a defect in today's members, so I did not add it.
- Texts of the plan file (not my file): 'Not settled' should gain 'where h_c comes from', and the refusal list should gain the cooling engine's own refusal: _check_contacts in src/fea/cooling/study.py, code contact_not_supported, for a bonded pair without shared nodes.
- solve_thermal_stress in thermoelastic.py still refuses every contact (contact_not_supported), so a thermal_stress study with a tie does not run through the product yet. That belongs to package 8.

### Review and repair of packages 3 to 5

A second agent that could not edit read the uncommitted work and ran its own checks (19 of them). It reported 1 finding(s) that had to be fixed, 2 weaknesses and 7 small points; its run of the tests: 603 passed, 0 failed. Edits outside the allowed files: none.

**Findings (small points left out)**

- [must fix] src/fea/fem/mpc.py: The amendment to package 5 'joint conductance refused by name for collocation' is not done. joint_conductance refuses only a relation that has no nodal_from_area_basis (code joint_basis_missing). A collocation relation that ties a whole side carries that basis (ties.collocation_weights sets it, and tests/fem/test_ties_build.py requires it), so it is accepted without a word. The new test tests/fem/test_ties_thermal_stress.py::test_the_joint_of_a_collocation_tie_is_not_exact (line 344) pins the acceptance (error > 1e-3) in place of the refusal. The builder reports the item as 'partly' and under not_done, although mpc.py and ties.py were files of the package and the change proposed lies only in them.
- [should fix] tests/fem/test_ties_static.py: Amendment (c) asks for at most 0.5 % of p at 2:3 'and halving per level'. The test asserts halving only from 4:6 to 8:12; for the first step it has a gate of the builder's own, errors[1] < errors[0]. The fixture (line 305) asserts that the finer side follows, so the coarser side is measured in no test. Both are named in the builder's not_done and the numbers are real: with my own code I get 4.419e-3, 2.313e-3, 1.154e-3 (ratios 0.523 and 0.499) for the finer side and 5.73e-2, 5.31e-2, 2.69e-2 for the coarser side. The 0.5 % at 2:3 also depends on which block is held: same joint, same automatic side, fine block clamped and moment on the coarse block gives 5.03e-3, 2.31e-3, 1.15e-3. The rule was to leave a gate that cannot hold out and not to invent a wider one; here a wider one stands in the test and the measurement of the coarser side is kept only in a report.
- [should fix] tests/fem/test_ties_static.py: What 'a support wins' costs on a held face that cuts a loaded joint is measured nowhere for displacements. The saddle-point test of amendment (b) drops the same tie rows in its oracle, so it proves the algebra and cannot see the loss. Every patch test holds the cutting faces by their normal only, where the result is exact. Package 5 found, measured and pinned the same effect for temperature (test_heat_through_a_tie_with_a_held_outline_converges); package 3 has no such test and the tie report says nothing.

**What the repair did** (its run of the tests: 607 passed, 0 failed)

- (done) joint_conductance refuses a collocation relation by name (p5, must_fix): The finding is right. NodeRelation has a new optional last field exact_transfer: bool = True. ties.collocation_weights sets it to False. joint_conductance raises NotSupportedError joint_needs_mortar with a hint, unless lumped=True is passed. The basis stays on the relation, and a collocation relation that ties only part of a side still gives joint_basis_missing, as test_ties_build.py requires. The old test that pinned the acceptance now expects the refusal, for both sides. It also measures what the refusal prevents, by taking the mark off with dataclasses.replace: flux error above 5 % for collocation, at most 1e-10 for mortar.
- (done) Bending gate: wider home-made inequality, coarser side not tested (p3): The finding is right and I reproduced its numbers. The inequality errors[1] < errors[0] is gone. The plan's 0.5 % at 2:3 and the halving between the two finest levels stay as gates for the finer side. All three levels are now pinned within 2 % of the measured values, for the finer side and, in a new test, for the coarser side. I did not add the suggested report note for a forced coarser side: existing tests require empty notes for mortar ties, and the reason field already says 'set by tie_dependent'.
- (done) Cost of a support that cuts a loaded joint: not measured, not reported (p3): The finding is right and my own run gives the same numbers. A new test covers both sides on 2:3, 4:6 and 8:12. It is exact (1e-10) with no note when the cutting faces hold ux only. When they hold every component, the errors at the held edge, in the middle third and in the displacement are pinned within 2 %, and the fall away from the edge is asserted. build_tied_constraints now adds a note to the tie report with the number of nodes that a support holds across the joint. A support that holds nodes only along the joint is not named. The count is only in the note text, not in a new report field, because test_ties_build.py pins the exact set of report keys.
- (done) Wedge test looks at stress zz only when both blocks are held (p3 nit): Every stress component is now asserted within 0.5 % of p in three of the four cases. The fourth (side a follows, both blocks held) is pinned at its measured 6.259e-3 within 2 %. The 0.5 % on stress zz still holds in all four.
- (done) Gap note reads '0.025, more than 0.025' (p3 nit): The note prints the share as a percentage with six digits against '2.5 %', so a gap just above the limit now shows its excess. The threshold is unchanged. The note test follows the new wording and also checks the printed share.
- (done) No modal test depends on the tie weights (p4 nit): test_modes_of_meshes_that_do_not_match_against_a_dense_solve now takes its rows from tie_oracle.mortar_weights instead of the product's relation, with the same 1e-10 gate. It also asserts that collocation weights move these eigenvalues by more than 1e-4. With collocation put in place of mortar in memory, both cases fail (3.5e-3 against 1e-10).
- (done) Eigen helper coupled to fea.studies, private _run, blank line (p4 nit): _run is now make_run. The helper's module text and the runner test's docstring name the dependence on fea.studies and on the import inside the runner functions. The missing blank line is added, and one of the same kind in the thermal test file. The monkeypatch stays until package 8.
- (not done) 1 % beam gate with the coarse half clamped (p4 nit): Nothing in the code: the correction belongs in the plan, which is not my file. The text is under plan_corrections and not_done. The existing test test_a_coarse_clamped_half_costs_what_it_costs_in_one_mesh already shows that the mesh is the cause and not the tie.
- (not needed) eigen_converged can be 'warn' for a free body in mixed precision (p4 nit): The reviewer asks for no change in package 4. The message for package 8 and the owner of the eigen solver is under notes_for_owner.
- (not done) Refusal list of the plan lacks the cooling engine's refusal (p5 nit): The plan is not my file. I checked that the refusal exists: _check_contacts in src/fea/cooling/study.py, line 211, code contact_not_supported at line 216. The line to add is under not_done.

**Measured by the repair**

- Bending, largest stress error over p at 2:3, 4:6, 8:12. Mortar, finer side follows: 4.419e-3, 2.313e-3, 1.154e-3 (ratios 0.523, 0.499). Coarser side follows: 5.728e-2, 5.313e-2, 2.687e-2 (ratios 0.928, 0.506).
- Uniform strain in x, cutting faces hold ux only: stress error at most 7.5e-14 and displacement error at most 1.1e-14, both sides, three levels.
- Same with every component held, coarser side follows, 2:3, 4:6, 8:12: held edge 1.070e-1, 1.103e-1, 1.102e-1; middle third 5.248e-2, 5.395e-3, 1.900e-4; displacement 3.202e-2, 1.611e-2, 8.056e-3. Nodes out of the tie: 10 of 25, 18 of 81, 34 of 289.
- Same, finer side follows: held edge 1.259e-3, 1.308e-3, 1.308e-3; middle third 1.259e-3, 6.151e-4, 7.878e-6; displacement 4.501e-4, 2.192e-4, 1.095e-4. Nodes out of the tie: 14 of 49, 26 of 169, 50 of 625.
- Wedge, largest error of any component over p: side a 1.29e-4 (lower block held) and 6.259e-3 (both held, in stress xx); side b 3.61e-4 and 4.110e-3. Stress zz with both held: 4.17e-3 and 2.89e-3.
- Collocation in place of mortar in memory: the dense-solve modal test fails for both sides; for one of them the eight compared eigenvalues are off by 1.9e-4 to 3.5e-3.
- tests/fem run once: 1011 passed, 0 failed. Outside the named list I also ran tests/nonlinear/test_tie_study.py and test_tie_reduction.py, because the new note reaches the nonlinear summary: 66 passed. ruff is clean on the eight files.

**Where the plan was corrected**

- Package 3, amendment (c), bending: 'halving per level' does not hold from 2:3 to 4:6 (ratio 0.523) and does from 4:6 to 8:12 (0.499). With the coarser side following, the 0.5 % of p does not hold at all (5.73 % at 2:3). The stream owner should settle the gate. Until then the 0.5 % and the last halving are asserted for the finer side, and all measured values are pinned within 2 %.
- Package 3, amendment (b), 'why': the weakness has a size. On faces that cut a uniformly loaded joint and hold every component, the stress at the held edge is off by 11 % (coarser side follows) or 0.13 % (finer side follows), and refining the mesh does not reduce it. The displacement converges to first order and the middle of the joint faster. Holding the cutting faces by their normal only is exact.
- Package 3 test 3 (wedge): 'stress within 0.5 % of p' holds for stress zz in every case, and for every component except side a with both blocks held sideways (0.63 % in stress xx). The plan should say which one is meant.
- Package 4 tests 5 and 6: the 1 % gate holds with the finer half (3x3x6) clamped: +0.71 % frequency, +0.82 % load. With the coarse half (2x2x4) clamped the errors are +1.18 % and about +1.21 %. That is the error of the coarse mesh: one mesh of those divisions without a tie gives +1.21 % and +1.34 %. These numbers are from the builder and the reviewer; I did not measure them again.
- Package 5, amendment: the refusal of a conducting joint for collocation is built as joint_needs_mortar. joint_basis_missing remains for relations that carry no change of basis.

**Not done by the repair**

- research/synthesis/stream-1-tie-design.md, list 'Refused by name in the first version': add '- contact_not_supported from the cooling engine: a bonded pair without shared nodes is refused by its own check (_check_contacts in src/fea/cooling/study.py), hint: mesh with conformal_interfaces on.' Also add '- joint_needs_mortar: a conducting joint made from a tie by collocation, unless lumped=True.'
- The same file: write in the five entries of plan_corrections (bending gate, cost of a held edge, wedge components, which half is clamped, collocation refusal).
- The amendment (c) gates 'halving per level' from 2:3 to 4:6 and '0.5 % of p' for the coarser side are not asserted, because they do not hold. The measured values are pinned instead.
- No note in the tie report when tie_dependent forces the coarser side to follow. Existing tests require empty notes there; if the owner wants it, the test in test_ties_static.py and any in the package 2 test files that force side a need an edit.

### Package 6 as built, first step: the reduction and the Newton driver

Tests of the builder's own run: 365 passed, 0 failed.

**What was built**

- (done) Reduction object: unknowns of the Newton solve with and without a tie (Package 6 step 1, reduced tangent amendment): New module. `Reduction` is the no-tie case: restrict/expand return their argument (same object), held_shift is None, support_force is v[fixed], summary is {}. `TieReduction` holds C (weights), c0 (shift) and C_c (held_weights) in the driver's nodal axes, built by `TieReduction.from_supports` from the composed map that frame.py accepted (works with oblique supports). It builds the reduced tangent K_kk + K_kd C + C^T K_dk + C^T K_dd C in one pattern fixed once in `bind` (from the same products with every value 1, so nothing cancels; stored zeros kept; int32 index arrays shared by every tangent, so the solver analyses once). K_kk is gathered straight into the final pattern and the three products are scatter-added at precomputed places (fallback by key lookup when SciPy drops exact zeros). A pattern with more than 2^31 - 1 entries raises NotSupportedError code `tie_pattern_too_large`. The module docstring carries the derivation of the reduced Newton step. Files: src/fea/nonlinear/reduction.py.
- (done) Driver works on the reduction (Package 6 steps 2 and 3, reaction rule, amendment point c): `_Solver` makes `self.reduction` (identity without a tie) and binds it to the tangent pattern. solve/solve_again take a force on the free dofs and return the expanded move Tc dq; the linear system is (Tc^T K Tc) dq = Tc^T rhs, with the low-rank load stiffness and the diagonal shift on the unknowns. Residual norm (`unbalanced`) and force scale are both restricted; the correction ratio uses expanded vectors on both sides. Dependent dofs of moved masters follow the load factor at once (`held_shift` plus `shift_coupling` on the right-hand side), so a linear material converges in one iteration per increment. Reactions are r_c + C_c^T r_d. Summary: `n_free` is the number of unknowns and a key `tie` appears only with a tie (says the tangent was reduced on the host, with entries, builds and seconds). Arc length with a tie raises NotSupportedError `tie_arc_length_not_built` until arclength.py sets `ArcLength.tie_ready = True`. If bind fails the kernel made before it is closed. Files: src/fea/nonlinear/driver.py.
- (done) frame.py takes the map of the tie builder and keeps refusing every other coupling: `supports_from_constraints` accepts a `TiedConstraints` only when every tie is a NodeRelation, each has a `fea.fem.ties.TieReport` (imported lazily, so a run without a tie does not load the tie builder) and T still equals F_k + B F_k within 1e-12 of its largest entry; it then reads the supports as before and returns them with `tied=constraints`. Anything else still raises `multi_point_constraints` (hint now names build_tied_constraints). `Supports` gained two optional fields: `unknowns` (driver dof behind each column of the supports' map) and `tied`. Files: src/fea/nonlinear/frame.py.
- (done) gpu_element.py: row pointers that do not fit int32 are refused by name (Package 6 step 7): New module function `int32_pointers(indptr)` and constant `MAX_DEVICE_ENTRIES`; `DeviceBlocks._sub` casts through it. More than 2^31 - 1 entries raises NotSupportedError code `tangent_pattern_too_large` with a hint and details instead of wrapping around. Tested with a 2-element pointer array, nothing large is allocated. Files: src/fea/nonlinear/gpu_element.py.
- (done) Tests of the plan (1, 2, 3, 4, 5, 7, 8, 12 and the reaction test) and their helper: 31 tests in the new test file, 2 of them marked gpu. The helper holds the two-block meshes (2:3, gap, matching meshes, welded twin), the tied study, and a linear tied solve that uses only fea.fem (assembly, loads, TiedConstraints.reduce/expand/reactions) as the oracle. Other oracles: SciPy T^T K T with the composed map of fea.fem.mpc, dense eigvalsh, closed forms (uniform stress, linear hardening, rigid motion, prescribed motion) and the same body meshed as one piece. Every gate is the plan's (1e-12 |K| max, 1e-8, 1e-9, 1e-12 d); none was loosened and no existing test was edited. Files: tests/nonlinear/test_tie_reduction.py, tests/nonlinear/tie_nl_cases.py.
- (done) Runs without a tie are unchanged: No code change; a check. 14 no-tie cases (line search, plasticity, oblique supports, prescribed motion, moment, follower pressure, thermal, arc length, restart, one GPU case) were run with the committed source (git archive under the scratch folder) and with the working tree, final code: 126 arrays compared, the 119 arrays of the 13 CPU cases are bit-identical. The 7 arrays of the GPU case differ by at most 3.1e-14, and the committed code run twice differs in the same 7 arrays by 4.5e-14, so that case is not bit-reproducible in itself.

**Measured**

- Final runs: tests/nonlinear/test_tie_reduction.py + tests/nonlinear/test_general_supports.py: 42 passed in 18.6 s. Whole folder tests/nonlinear once: 365 passed, 0 failed, 0 skipped in 60.8 s (GPU and MUMPS tests ran). Ruff on the six files: all checks passed.
- Iterations per increment, linear material across the tie: [1, 1, 1, 1] in all four linear-limit cases (base fixed or sliding planes cutting the joint, axis-aligned or turned with 82 oblique nodes), [1, 1] in the reaction case, [1, 1, 1, 1] with a moved master face.
- Linear limit against the linear tied solve: displacement 2.6e-15 to 1.2e-14 relative, reactions 1.7e-15 to 6.6e-15 relative (gate 1e-8); 436 or 444 unknowns of 569 or 591 free dofs.
- Reaction imbalance, both blocks clamped on the faces that cut the joint, top pulled and sheared: sum of reactions + load = 1.3e-15 of the load (linear), 5.2e-17 (neo-Hookean at 1e4 times the load, iterations [4, 4]); against TiedConstraints.reactions of the linear solve 3.1e-15; the residual at the held dofs alone (without C_c^T r_d) is off by 2.33 % of the load in this case.
- Reduced tangent against SciPy T^T K T: 4.8e-16 and 6.5e-16 of |K| max at the two states (axis-aligned), 4.8e-16 and 4.8e-16 (oblique); 40,680 and 41,716 entries; indices and indptr are the same arrays for every tangent; a tangent of zeros keeps every place. Largest case (219,870 dofs): 8.05e-16; asymmetry of the reduced tangent 2.2e-16 against 2.0e-16 of the free-free tangent.
- Time of the tangent build on the largest case (219,870 dofs, 7,203 dependent dofs, 209,400 unknowns, 19,633,896 entries, free-free 17,579,205): 0.152 to 0.155 s per reduced tangent with elements on the CPU (the plain free-free gather takes 0.035 to 0.040 s; SciPy's triple product on the whole matrix 1.3 to 1.5 s in the same runs); 0.18 to 0.23 s with elements on the GPU (first call 1.4 to 3.2 s). bind, once per run: 1.5 to 1.7 s. At 30,162 dofs: 0.030 s per tangent, bind 0.23 s. The machine was shared with other agents; earlier in the session the same build took up to 0.83 s under load.
- Refactorisation: MUMPS on the CPU and cuDSS on the card both report refactorizations == solves - 1 over a tied run (asserted in tests).
- Patch across the 2:3 tie: neo-Hookean p = 20 GPa iterations [3, 3, 3, 3], stress spread 4.2e-15 p; j2_small p = 1.3 sy [1, 1, 1, 2], spread 2.0e-14 p, peeq 0.0075 = (p - sy)/H with spread 2.0e-16; j2_log [2, 2, 2, 4], spread 1.8e-14 p, peeq spread 7.6e-17 (gates 1e-8).
- Objectivity, 30 degrees about (1, 2, 3) in 5 increments: neo-Hookean iterations [4]*5, end stress 7.8e-14 E, upper block off the rigid motion 1.6e-13 of the side; svk [5]*5, 5.1e-15 E, 4e-16. With a gap of 2.5 % of the dependent edge (1.79e-4 m) the same numbers hold against the rigid motion less (R - I) gap; the upper block is 2.65e-3 of the side away from the plain rigid motion.
- Moved master face: 49 dependent nodes off lam d by 5.1e-16 d (linear, iterations [1, 1, 1, 1]) and 5.4e-16 d (neo-Hookean, [3, 3, 3, 3]) at every increment (gate 1e-12 d).
- Inertia, tied column (1,122 unknowns, svk) under a dead load up to 3.2 times the Euler load of its free half: iterations [3, 3, 3, 3], negative pivots reported [0, 2, 2, 2], eigvalsh of the dense reduced tangent at 0, 0.8, 1.6, 2.4, 3.2 P_cr: [0, 0, 2, 2, 2]; the column stays straight. Stable block case: 0 and 0.
- Tie between matching meshes against the same body as one mesh: svk iterations [8, 10, 9, 8] in both runs, line-search steps [0, 1, 1, 0], displacement apart 2.8e-15; j2_log 17 attempts in both with the same one cut back, identical iterations and line-search steps, apart 1.4e-14.
- Elements on the card against elements on the CPU across a tie: both gpu tests pass at 1e-9 with equal iterations and equal negative-pivot counts (yielding blocks 2,106 elements, 9,540 unknowns, 23 reduced tangents in 0.41 s; column past buckling 1,152 elements, pivots [0, 2, 2, 2] on both). The exact difference was measured before the last rework of the tangent build, on a 4,992-element mesh: 2.0e-15 in displacement, 5.8e-15 in peeq; not measured again after it.
- Runs without a tie: 119 arrays of 13 CPU cases bit-identical to the committed code; see the item above for the GPU case.

**Where the plan was corrected**

- Step 7 says the same check under the tie's code goes on the int32 cast in gpu_element.py. That cast (DeviceBlocks._sub) is reached by every run with elements on the card, tie or not, so it raises the neutral code `tangent_pattern_too_large`; the reduction's own pattern check raises `tie_pattern_too_large` as planned.
- How frame.py knows the tie machinery built the map: there is no flag on TiedConstraints, and the existing test in tests/nonlinear/test_general_supports.py pins that a hand-composed map is refused with `multi_point_constraints`. The mark used is: all ties are NodeRelation, one fea.fem.ties.TieReport per tie, and T equals F_k + B F_k within 1e-12. This is a mark, not a proof: someone who passes the builder's reports to compose() by hand is accepted (the test helper with_node_values does this on purpose to change prescribed values).
- The plan's test 2 calls `Reduction()` with no arguments, but the driver's reduction needs the free and fixed sets (support_force). `Reduction(free=(), fixed=())` takes both as optional.
- No numerical symmetrisation of the reduced tangent and no `symmetric` argument: the free-free tangent is itself asymmetric at 2.0e-16 relative and the reduced one at 2.2e-16 (measured), and symmetrising cost 60 ms of a 0.46 s build at 219,870 dofs.
- Test 5 with a uniform gap: the gap vector of a tie does not turn with the bodies, so after the rotation R of the base the upper block is at the rigid motion less (R - I) gap, 2.65e-3 of the side away from the plain rigid motion and still free of stress (7.8e-14 E). The test checks the stress gate for both cases, the 1e-9 rigid-motion gate for zero gap as the plan words it, and the shifted rigid motion for the gap. Only the end state is rigid (prescribed values grow linearly), so the stress gate is on the end state, as the plan says.
- Test 8: the count a report carries is that of the last tangent factorised in the increment, between two converged states. The test compares it with eigvalsh where the two bracketing states agree (3 of 4 increments) and compares exactly-known tangents through solve_info() at a stable and a buckled state. The increment that crosses the buckling load (0.8 to 1.6 P_cr) reports 2 and is not gated.
- Arc length across a tie is not silently run on the wrong unknowns: until arclength.py is adapted the driver raises `tie_arc_length_not_built`. This code is not in the plan; it goes away when ArcLength.tie_ready is set.
- `summary['n_free']` now means the unknowns of the linear solve. Without a tie the value is what it was.
- The bit-identity check of no-tie runs cannot include GPU runs: the committed code run twice differs by 4.5e-14 in the GPU case.

**Not done by this builder**

- Plan tests 6, 9, 10, 11 and amendment (a) are the next builder's (arc length, study adapter, option table, restart); none was written here.
- Arc length across a tie: refused with `tie_arc_length_not_built`. Change needed in src/fea/nonlinear/arclength.py (not my file): line 286 `rel = float(np.linalg.norm(r)) / scale` becomes `s.unbalanced(r) / scale`; for moved masters the load direction near line 209-218 must also subtract `s.shift_coupling(ev, e0)` with e0 = [0; reduction.shift] on the free set and the tangent displacement must add e0; then set the class attribute `ArcLength.tie_ready = True`. solve/solve_again already return expanded moves, so the mode vectors and `s.k_ff.matrix(...)` curvatures at lines 342-410 stay valid.
- Restart of a tied run was not tested (restart belongs to the next builder); nothing in the restart path was changed.
- Anything that needs run_nonlinear_study: gating by the study key (nl_tie_method), passing the `tie` summary into the study result, and refusals of the option table. The driver takes any map the tie builder made, with no key.
- The exact card-versus-CPU difference was not measured again after the last rework of the tangent build; the gpu tests gate it at 1e-9 and pass.

### Package 6 as built, second step: arc length, study, options, restart

Tests of the builder's own run: 391 passed, 1 failed.

**What was built**

- (done) Step 4: arc length across a tie (tangent_load, correct, buckling_mode, check_bifurcation on the unknowns of the tie): ArcLength now works across a tie. All its vectors stay free-size moves that the tie allows, because every solve goes through the driver's restrict/expand; the size of the load direction in predict is taken on the unknowns (reduction.restrict), the residual in correct is the driver's unbalanced() (Tc^T r), and the pivot counts are those of the reduced tangent. ArcLength.tie_ready is True, so the driver's handshake lets a continuation start across a tie. Two refusals at the start: NotSupportedError tie_arc_length_moved_master (with a hint) when tied nodes follow a face with a prescribed displacement, and InputError tie_arc_length_state_off_tie when the initial state does not satisfy the tie (largest held shift above 1e-9 of the largest displacement). Files: src/fea/nonlinear/arclength.py.
- (done) Third amendment (a): Euler column of two tied halves under arc length: New column maker tied_column in tie_nl_cases.py (section 0.01 by 0.02 m, two halves of 0.1 m with meshes that do not match, Poisson ratio 0, fixed base, dead axial load of 1.5 Euler loads). Tests: the bifurcation estimate is within 1 % of pi^2 E I / (4 L^2), negative pivots go 0 to 1, the count of every state of the path equals the number of negative eigenvalues of the dense reduced tangent (oracle of the first builder, no shared code), the column stays straight, every state satisfies the tie; with MUMPS forced the whole run has one symbolic analysis. An extra test takes the buckled branch (arc_branch switch) and finds Euler's load a second time on it. Files: tests/nonlinear/tie_nl_cases.py, tests/nonlinear/test_tie_reduction.py.
- (done) Third amendment (b): equal negative-pivot counts on the card and on the CPU: GPU test (marker gpu, the card fixture): the tied column on a finer mesh under arc length three times: CPU chain, cuDSS with the elements on the CPU, cuDSS with the elements on the card. The histories of negative pivots are equal, the bifurcation estimates agree within 1e-9, the final displacements agree within 1e-9 relative, cuDSS did every solve with one analysis. Passed on the first run each time; no rerun was needed. Files: tests/nonlinear/test_tie_reduction.py.
- (done) Step 5: study adapter takes a tie only with nl_tie_method (plan tests 6 and 10): plan_study collects the nl_tie_ keys (Plan.ties, Plan.tie_error). Without nl_tie_method nothing changes: the refusal sentence is word for word the old one and tests/nonlinear/test_study_adapter.py passes unedited. With the key, _contact_problems asks fea.fem.ties.unsupported alone (no second rule); its answer is one problem with its hint, and run_nonlinear_study raises the tie's own error (type, code, hint) when it is the only problem. _Run.hold() builds the map once (build_tied_constraints, or build_constraints as before), before a stored state is read. The run adds notes per tie, summary['ties'] (the tie builder's report per tie) and summary['tie'] (unknowns and tangent of the driver). A finite model named in nl_model with large_deformation off is handed to the tie builder as a study with large_deformation on (_tie_study), so its one rule about an uneven gap covers that run too. supported() gives (False, reason with hint) for a tie problem, so backend auto goes to CalculiX as for every other problem. Files: src/fea/nonlinear/study.py, tests/nonlinear/test_tie_study.py, tests/nonlinear/tie_nl_cases.py.
- (partly) Step 6: option keys nl_tie_method, nl_tie_dependent, nl_tie_position_tolerance: The three keys are in fea.nonlinear.extras.EXTRA_OPTIONS like their neighbours (default, one text ending with a full stop, under 260 characters), with the constants TIE_OPTION and TIE_PREFIX. tests/studies/test_preflight_settings.py and test_preflight_magnitudes.py pass unedited. Partly, because one existing test that I may not edit pins the exact set of keys of that table and now fails: tests/nonlinear/test_nonlinear_extras.py::test_the_table_holds_every_option_and_the_defaults_of_the_driver (see not_done for the one-line change). Files: src/fea/nonlinear/extras.py.
- (done) Restart: the tie plan is part of the input marks (plan test 11): restart.tie_marks(constraints) gives per tie the contact, the method, the dependent side, the number of nodes that follow, a hash of their ids and a hash of the weights (rounded to TIE_WEIGHT_STEP = 2^-20); None without a tie. input_marks(..., ties=None) puts the plan into the mark of the contacts; the marks of a run without a tie are unchanged. The adapter passes tie_marks(self.hold()) only when the study asks for ties. A restart with another nl_tie_method or another dependent side is refused by the existing rule (restart_study_mismatch, differs == ['contacts']); a restart with the same tie ends where the run in one go ends. Files: src/fea/nonlinear/restart.py, src/fea/nonlinear/study.py, tests/nonlinear/test_tie_study.py.

**Measured**

- Final run of the folder tests/nonlinear (-n 6 --dist loadfile): 391 passed, 1 failed, 1 skipped in 49 s. The failure is tests/nonlinear/test_nonlinear_extras.py::test_the_table_holds_every_option_and_the_defaults_of_the_driver (pinned key set). The skip is the first builder's test_arc_length_across_a_tie_is_refused_by_name_until_it_works_on_the_unknowns, which skips itself once ArcLength.tie_ready is True.
- The named list (test_tie_reduction, test_tie_study, test_general_supports, test_study_adapter, test_restart, test_preflight_settings, test_preflight_magnitudes): 333 passed, 0 failed, 1 skipped in 30 s. test_tie_study.py alone: 18 passed. test_tie_reduction.py alone after my last edit: 37 passed, 1 skipped.
- ruff check on arclength.py, study.py, extras.py, restart.py, test_tie_study.py, tie_nl_cases.py, test_tie_reduction.py: all checks passed.
- Plan test 9 (two_blocks, linear material, c0 = 0): arc length against the linear tied solve 1.2e-14 (force) and 2.2e-15 (prescribed displacement of face 12), against load control 2.4e-16 and 2.5e-16 relative; gate 1e-8.
- Amendment (a), column 0.01 x 0.02 x 0.2 m, meshes (1,2,6) and (2,3,8), 2220 unknowns: negative pivots along the path [0, 0, 0, 0, 1, 1, 1] at load factors 0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.0 of 1.5 Euler loads; bifurcation estimate 1.00152 Euler loads (+0.152 %), bracket 0.8998 to 1.1997; dense reduced-tangent oracle critical at 0.99810 Euler loads; finer meshes in scratch runs gave +0.140 % and +0.145 %. Gate 1 %.
- Amendment (a), one analysis: with MUMPS forced (SessionSolve(device='cpu', small_system_dof=0, threads=2)) 13 factorisations, 12 of them reusing the analysis of the first, 13 further right-hand sides, 11 Newton iterations.
- Branch switch across the tie (arc_branch 'switch', 12 increments): buckled branch at 0.99812 Euler loads (-0.188 %), top moved 1.770e-3 m sideways (slope 0.0139), 7.2e-8 m across; negative pivots back to 0; state off the tie below 1e-12.
- Amendment (b), column with meshes (2,3,12) and (3,4,16), 1584 elements, 8568 unknowns: negative pivots [0, 0, 0, 0, 1, 1, 1] on the CPU chain, on cuDSS with CPU elements and on cuDSS with the elements on the card; bifurcation at 1.001387 Euler loads in all three.
- Plan test 10 (run_nonlinear_study, two_blocks, force (30, 10, 100) N): reaction resultant against the load 1.4e-15 (mortar) and 2.7e-15 (collocation) relative, gate 1e-8; displacement against the linear tied solve 1.1e-14 and 6.2e-15; equilibrium and rigid_body_restraint checks pass; summary['ties'] has one entry (49 of 49 nodes of side b, 'finer mesh', transfer defect 1.9e-15 for mortar, 0.35 for collocation); summary['tie']: 444 unknowns, 147 dependent dofs.
- Plan test 6 (wedge gap of half the position tolerance, 8.95e-5 m): small deformation runs and notes the gap; large_deformation true and nl_model 'svk' with large_deformation false are both refused by supported() and raise NotSupportedError tie_shift_large_rotation from run_nonlinear_study.
- Plan test 11 (two_blocks past yield, max plastic strain 0.032, stopped at load factor 0.8, stored as float64), Newton taken to round-off in both runs: continued against one go 5.3e-16 (mortar), 6.3e-16 (mortar, large deformation), 5.2e-16 (collocation) for the displacement; plastic strain 1.1e-15 to 2.0e-15; reactions 1.1e-15 to 4.8e-15. Gate 1e-12.
- The same comparison with the default Newton tolerances: 6.35e-12 (30 % sideways load; last residuals 1.4e-11 in one go and 1.2e-14 continued) and 5.5e-14 (5 % sideways load). A single welded mesh without any tie gives 2.7e-12 and 1.35e-11 at default tolerances, so this is where Newton stops, not the tie.
- Backend auto through fea.studies.run.run_study: with nl_tie_method the in-house cell is 'yes' and the result's backend is inhouse-cpu with one tie; without the key the cell is 'no' with the old sentence.

**Where the plan was corrected**

- Step 6 and 'no existing test edited' cannot both hold. tests/nonlinear/test_nonlinear_extras.py line 18 pins the exact key set of EXTRA_OPTIONS, so registering the three keys there (which the plan and preflight need) fails that test. I kept the keys and left the test alone. Evidence: the assertion shows exactly the three nl_tie_ keys as extra items; commit 08ebd0c edited the same line when nl_restart_from was added.
- Restart gate 1e-12: it holds (5e-16 to 6e-16 measured) when both runs iterate Newton to round-off, and the test does that with nonlinear.correction_tolerance 1e-10 and nl_linear_bypass 1e-30. With the default tolerances the continued run and the run in one go stop Newton at different residuals (1.2e-14 against 1.4e-11) and differ by 6.35e-12 on the same case; a single welded mesh without a tie differs by 2.7e-12 to 1.35e-11 too, and tests/nonlinear/test_restart.py uses 1e-10 for that reason. The gate was not widened; the test design removes the Newton stopping distance from the comparison.
- fea.fem.ties._large_rotations reads nonlinear.large_deformation only, but resolve_model uses a model named in nl_model as named, so nl_model 'svk' with large_deformation false follows large rotations and the tie builder would let an uneven gap pass. The adapter hands the tie builder a copy of the study with large_deformation on in that case (study._tie_study) and replaces the hint, which would otherwise tell the user to switch off a field that is already off. No second rule was written; the judgement is still ties.unsupported.
- nl_tie_method has no default in the nonlinear table (None, 'Not given: such a contact is refused here'), while ties.EXTRA_OPTIONS has 'mortar' as the default of tie_method: in this solver the key itself is the request for a tie.
- The tie's own error (type, code, hint) is raised by run_nonlinear_study only when the tie problem is the only problem; with other problems the general nonlinear_study_not_supported lists all reasons, the tie's with its hint.
- Beyond the plan: a tie key with a value other than its default and no nl_tie_method is a problem ('... applies only with nl_tie_method'), since it would be left unread; a tie key at its default changes nothing. An unknown nl_tie_ key is named once, by the adapter's rule for unknown options, and is left out of the study the tie builder reads.
- Beyond the plan: a new refusal tie_arc_length_state_off_tie (InputError) for an initial state that does not satisfy the tie under arc length, because the arc-length vectors assume it.
- The plan says 'a hash of the weights'. The weights are rounded to 2^-20 before hashing and entries that round to zero are left out, so last digits that differ between machines do not make another tie. A power of two was chosen because weights of regular meshes are often fractions like 7/128, which lie exactly between two steps of 1e-6. The contact index, method and dependent side are in the mark as well.
- The Euler column for amendment (a) is not the first builder's _column: a rectangular section (0.01 by 0.02 m) makes the first buckling load single, so pivots go 0 to 1 (the square column gives 0 to 2), and Poisson ratio 0 with a fixed base makes the straight state an exact answer of the discrete problem, so the path has a true bifurcation point.
- In my own new branch-switch test I first bounded the motion across the weak axis by 1e-6 of the sideways motion; measured 4.1e-5 (the mesh has no mirror plane), so that bound is 1e-3. It is not a gate of the plan.

**Not done by this builder**

- tests/nonlinear/test_nonlinear_extras.py line 18 (not my file, existing test): change the literal set to {"nl_model", "nl_pressure", "nl_load_stiffness", "nl_restart_from", "nl_tie_method", "nl_tie_dependent", "nl_tie_position_tolerance"}. Until then that one test fails; the other tests of the file pass.
- src/fea/fem/ties.py (not my file): _large_rotations should also return True when solver.extra['nl_model'] names a finite model (svk, neo_hookean, hencky, j2_log) whatever large_deformation says, and the hint of tie_shift_large_rotation should then name nl_model. The adapter covers the case today (study._tie_study), so this is a tidy-up, not a defect in a run.
- src/fea/nonlinear/driver.py (not edited, no test of mine proves a defect): the refusal tie_arc_length_not_built (driver.TIE_ARC_LENGTH) can no longer be reached now that ArcLength.tie_ready is True, and the first builder's test of it in tests/nonlinear/test_tie_reduction.py skips itself. Both can be removed by their owner.

### Review and repair of package 6

A second agent that could not edit read the uncommitted work and ran its own checks (18 of them). It reported 1 finding(s) that had to be fixed, 5 weaknesses and 3 small points; its run of the tests: 391 passed, 1 failed. Edits outside the allowed files: none.

**Findings (small points left out)**

- [must fix] tests/nonlinear/test_nonlinear_extras.py: The existing test test_the_table_holds_every_option_and_the_defaults_of_the_driver fails. It pins the exact key set of EXTRA_OPTIONS, and plan step 6 added nl_tie_method, nl_tie_dependent and nl_tie_position_tolerance to that table (src/fea/nonlinear/extras.py lines 51 to 56). The package's 'Done when' (pytest tests/nonlinear passes, no existing test edited) is therefore not met. The builders left the test untouched, which is right under the rules, but the package cannot be closed as it stands.
- [should fix] src/fea/nonlinear/study.py: supported() answers (True, '') for a tied study under arc-length control whose master face has a prescribed displacement, and the run then refuses it. The refusal tie_arc_length_moved_master is raised only inside ArcLength.__init__ (src/fea/nonlinear/arclength.py line 176), after the capability answer was yes. Plan step 4 put the raise there and that is done; the capability answer was not brought in line with it.
- [should fix] src/fea/nonlinear/driver.py: Dead refusal and a test that can never run. driver.TIE_ARC_LENGTH = 'tie_arc_length_not_built' (line 126) and the handshake on ArcLength.tie_ready (lines 806 to 811) are unreachable now that arclength.py sets tie_ready = True (line 169). The test test_arc_length_across_a_tie_is_refused_by_name_until_it_works_on_the_unknowns (tests/nonlinear/test_tie_reduction.py lines 319 to 328) calls pytest.skip on every run for that reason. It is scaffolding from the time between the two builders.
- [should fix] tests/nonlinear/test_tie_reduction.py: Plan step 7 (raise instead of overflowing when indptr does not fit int32) is tested on the helper only. test_a_tangent_too_large_for_32_bit_indices_is_refused_by_name calls gpu_element.int32_pointers directly; nothing tests that DeviceBlocks._sub uses it (src/fea/nonlinear/gpu_element.py line 179).
- [should fix] tests/nonlinear/test_tie_reduction.py: What amendment (c) says about the convergence measures across a tie is pinned by no test, because no tie test puts a load on nodes that follow. The measures are: force_scale restricted (driver.py lines 615 and 616), the first residual restricted (line 688), the correction ratio on expanded vectors (line 749), and the size of the load in arc length (arclength.py line 261). The code is right: I checked it another way, by tied matching meshes against the single mesh with forces on side faces whose edge nodes follow (displacement 3e-16, same iteration counts). The tests would not see it go wrong.
- [should fix] src/fea/nonlinear/driver.py: No test runs a follower pressure, a thermal strain or gravity across a tie. The driver has a branch for this (the asymmetry measure of an 'auto' load stiffness now goes through host_tangent, line 404) and it is never executed with a tie by the package's tests. The code is right as measured: tied matching meshes against the single mesh give displacement 6.0e-16 and reactions 6.2e-16 for follower pressure on the top and on side faces with load stiffness auto, full, symmetric and none (16, 16, 38, 33 iterations in both runs); 1.3e-16 for a 300 K temperature rise; 8.0e-16 for gravity with j2_log; 4.6e-16 for arc length with follower pressure.

**What the repair did** (its run of the tests: 402 passed, 1 failed)

- (not done) Existing options-table test fails on the three nl_tie_ keys (must_fix): The finding is right, and nothing was changed. The keys belong in EXTRA_OPTIONS (plan step 6). The pinned set is in tests/nonlinear/test_nonlinear_extras.py, an existing test that is not among my files and that my package does not allow me to edit. The exact edit is under not_done.
- (done) supported() said yes to arc length with a moved master face: _contact_problems now also judges a tie that can be built when arc length is on and the mesh is given. The new _moved_master makes the same TieReduction as the run and reads moved_masters. The refusal text lives once, in arclength.moved_master_refusal(), used by ArcLength and by the study adapter. The run keeps the code tie_arc_length_moved_master when it is the only problem; with other problems the general refusal names all of them. Studies whose supports are all Fixed or Frictionless skip the extra composition of the map. If the supports themselves are wrong, the check stays silent and the run raises their own error.
- (done) Dead refusal tie_arc_length_not_built and a test that always skips: Removed driver.TIE_ARC_LENGTH, ArcLength.tie_ready, its check in _Solver.run, the skipping test and the assertion on tie_ready.
- (done) 32-bit pointer check on the card tested on the helper only: Added a gpu-marked test that lowers MAX_DEVICE_ENTRIES to 1000 and runs with the elements on the card. The run stops with tangent_pattern_too_large and the card's memory is given back. No product change.
- (done) Convergence measures across a tie not pinned: The product code was right and is unchanged. New tests check the out-of-balance norm, the force scale (load, follower and reaction parts), the correction ratio and the arc-length stiffness parameter against SciPy with the composed map. The first residual, force scale and iteration counts are checked against the single mesh. All five of the reviewer's mutations now make a test fail.
- (done) Follower pressure and thermal strain across a tie never run: Added matching-mesh cases against the welded mesh, under load control and arc length: pressure on faces 2, 8 and 12 (auto takes 'full'), pressure on every outside face but the base (auto takes 'symmetric' only when the asymmetry is measured on the unknowns), and a 300 K temperature rise with top and base fixed. Measuring the asymmetry on the free-free tangent instead now fails two tests. Gravity was not added; the suggested fix did not ask for it.
- (done) restart.py text promises a refusal for another position tolerance (nit): The module text now says that a position tolerance is refused only when it ties other nodes.
- (not needed) Restart gate 1e-12 holds only with tightened Newton controls (nit): No code change. The gate and the test stay as they are, and the condition is recorded under plan_corrections. The optional second test at 1e-10 was not added, because it would be a wider gate than the plan's.
- (done) Kernel clean-up after a refused binding not asserted (nit): The test of tie_pattern_too_large now counts calls of ElementKernel.close and asserts exactly one. Removing the close() makes it fail.

**Measured by the repair**

- Tied matching meshes against the welded mesh, over 8 cases (4 load cases, load control and arc length): displacement at most 5.0e-15 and reactions at most 9.2e-16 relative (gate 1e-9), with equal iteration counts in every case.
- Mutation runs on a copy under TEMP, against test_tie_reduction.py and test_tie_study.py: unmutated 66 passed. Each of 9 mutations was caught by 1 to 4 failing tests: unrestricted applied force, reaction taken at held dofs only, unrestricted first residual, correction ratio from restrict(du), unrestricted load in ArcLength.predict, asymmetry on the free-free tangent, no kernel close, no 32-bit check in DeviceBlocks._sub, no moved-master answer in supported().
- Runs without a tie, on the CPU with one kernel thread, against the committed source (git archive HEAD): all step values, nodal fields and element fields bit-identical in 6 cases (neo_hookean and j2_log bars under load control and arc length, svk with follower pressure and thermal strain, a study on oblique sliding planes).
- Named test list: 344 passed, 0 failed, 0 skipped. tests/nonlinear: 402 passed, 1 failed, 0 skipped. ruff on src/fea/nonlinear and the three test files: all checks passed.

**Where the plan was corrected**

- Package 6, test 2 and 'Done when' (no existing test edited) contradict step 6 (three nl_tie_ keys in extras.py): tests/nonlinear/test_nonlinear_extras.py line 18 pins the exact key set. One edit of that test has to be allowed. Moving the keys out of the table is no way out, because the unknown-key check, option_names() and the descriptions all read it.
- Package 6, test 11 (restart within 1e-12) should read 'with Newton converged to round-off'. The reviewer measured, under default controls, 6.3e-12 in displacement and 1.7e-11 in plastic strain, and for a like block without a tie on the committed code 9.1e-13 and 2.8e-12. So it is where Newton stops, not an effect of the tie. I did not repeat those measurements. The test passes at 1e-12 with correction_tolerance 1e-10 and nl_linear_bypass 1e-30.
- Package 6, step 4: the refusal tie_arc_length_moved_master must also be the answer of supported(), not only of the arc-length code. This is now built.

**Not done by the repair**

- must_fix, needs a file that is not mine: in tests/nonlinear/test_nonlinear_extras.py line 18, replace {"nl_model", "nl_pressure", "nl_load_stiffness", "nl_restart_from"} by {"nl_model", "nl_pressure", "nl_load_stiffness", "nl_restart_from", "nl_tie_method", "nl_tie_dependent", "nl_tie_position_tolerance"} (wrap the line to the style of the file). Until then tests/nonlinear has this one failure and package 6 does not meet its 'Done when'.

### Names a caller can meet that are new in this batch

- Options of a nonlinear study (solver extras): nl_tie_method, nl_tie_dependent, nl_tie_position_tolerance. A nonlinear
  study takes a tie only when nl_tie_method is given; without it a bonded pair is refused as before.
- joint_needs_mortar: joint_conductance on a relation made with collocation weights, unless lumped=True is passed.
- tie_arc_length_moved_master: arc-length control with a prescribed displacement on a face that other nodes follow.
- tie_arc_length_state_off_tie: an arc-length run started from a state whose following nodes are not where the tie puts them.
- tie_pattern_too_large and tangent_pattern_too_large: a tangent with more than 2^31 - 1 entries, on the host and on the card.
- fea.fem.tie_pairing and TiePairing: the pairing of the two sides of a joint as a public product.
- The summary of a nonlinear run across a tie has a key tie (tangent_entries, tangent_builds, tangent_seconds).

### Left open after this batch

- Curved facets are still cut without an inside test (a point beside an edge can be counted for the neighbour, up to
  4e-3 of a facet at an 8-edge rim); the cure is to cut curved facets by their true outline. Package 7 measures it.
- The tie builder hashes the whole mesh on every call to find its stored ties.
- ties.py does not treat nl_model naming a finite-strain model as large rotations when large_deformation is off; the
  nonlinear study adapter covers the case today.
- ScalarReduction has no public member for the heat that held nodes put in; the heat stream will want one.
- solve_thermal_stress still refuses every contact, so a thermal stress study with a tie does not run through the
  product until the patch of package 8 (a file of the heat stream).
- With the emulated float64 factor of cuDSS on a free body, rigid-mode residuals of the eigen solver can come out at
  4e-10 to 4e-8 and mark a correct answer as not converged. Seen on one mesh without a tie; not changed.
- Seen once and not looked into: on the nearly flat buckled branch of the tied column the path classifier also marked
  a limit minimum and a plateau. Not checked without a tie.
- No note in the tie report when tie_dependent forces the coarser side to follow; existing tests require empty notes.
- Package 7 (CalculiX parity, the curved measurement, real mesher meshes, the lap joint) and package 8 (the patch in
  the other streams' folders, the default switch, end-to-end studies) are not started.

### Not yet checked by a second agent

Each review above read the work of the builders. What came after a review was checked only by the tests of the agent
that wrote it and by the whole suite:

- the finishing of the tie builder (the finer cutting of curved facets at their curved edges, the hand-over error taken
  from a second, coarser cut, the cover on curved rims, the public pairing);
- the repair of packages 3 to 5 (the refusal joint_needs_mortar, the new bending and held-edge tests);
- the repair of package 6 (the capability answer for arc length with a moved master face, the tests of the convergence
  measures, of a follower pressure and of a thermal strain across a tie);
- the two edits of the owner named at the top of this section.

Package 7 is the independent check of the tie builder: CalculiX on the same joints, and the curved measurement. This list was checked in the next batch; see 'The second look at the repairs of packages 3 to 6' in the section on package 7, which corrects three statements of this section (the hand-over error as an upper limit, the accuracy on curved rims, the order of the cutting error).

## As built: package 7, and the second look at packages 3 to 6

Added on 2026-12-25. Five agents: two builders on separate files (CalculiX parity; the curved joint, the lap joint and
real mesher meshes), in parallel with a second look at what the last batch left unchecked (done by an agent that could
not edit, on an export of commit 20fa059); then one review of package 7 by an agent that could not edit, and one repair
that took the findings of both. No agent edited a file outside src/fea/fem, tests/fem and tests/ccx. The texts below
are the agents' own reports, whole, with the paths of the build machine made relative.

Whole suite after this batch: 10157 passed, 4 failed, 5 skipped, 1 xfailed in 399 s. The four failures are in tests of the platform stream (two in tests/core/test_units_one_number.py, tests/interfaces/test_cli_fields.py, tests/interfaces/test_engine_stop.py); they failed before this stream started and are fixed on that stream's branch. Before this batch: 10058 passed and the same four.

Four edits were made by the owner after the agents, in tests of this stream that skipped where they should fail:
tests/solvers/test_front_door.py, tests/solvers/test_worker_pool.py and tests/nonlinear/test_session_solve.py no longer
skip when fea.core.gpu has no gpu_allowed (it has one), and tests/nonlinear/test_study_adapter.py no longer skips when
the CalculiX path refuses the study (it runs it). The four files: 93 passed, none skipped.

### What package 7 settles

- Collocation is the twin of *TIE: on structured meshes the weights recovered from CalculiX runs, static results,
  frequencies, buckling factors, small-strain plasticity and an elastic column at large rotation agree within 4e-7
  or better (gates 1e-6). The exception is a band beside the edges of a master facet (an in-face tolerance of CalculiX that
  POSITION TOLERANCE does not change), where CalculiX ties or snaps a node and this engine does not.
- CalculiX 2.24 takes *TIE in *FREQUENCY and *BUCKLE steps, and with ADJUST=NO it moves no node.
- tie_curved_interface stays. Stress and displacement of two tied rings meet their gates with curved elements on the
  two finer levels; the rotations of a free pair do not (8.3e-7 to 1.05e-5 of the seventh eigenvalue at 32/48 elements
  around, gate 1e-10).
- tie_partial_overlap stays. Both repairs of the lap joint were run in a 3D solve against a conformal mesh; which one
  to build is a decision for the owner (below).

### Gates of the plan that package 7 does not meet

No test was loosened. Where a gate is missed there is either no test (and the miss is written here) or the measured
value is pinned in the test.

- Parity with *TIE within 1e-6 on real mesher output (amendment): missed in three of the four cases measured, on Gmsh
  meshes at fidelity quick (displacement up to 8.7e-5, stress up to 5.5e-3). No test was written. The builder infers
  the in-face band as the cause from the irregular meshes; the weights were not recovered on the Gmsh meshes.
- Six rigid modes below 1e-10 of the seventh eigenvalue on a curved joint: cannot hold with this builder, because the
  two curved sides are two different surfaces. The measured values are pinned.
- The curved stress and displacement gates are missed on the coarsest level (pinned within 2 %); they are asserted on
  the two finer ones.

### Decisions for the owner

- Curved joints in models that are held (static, nonlinear with small rotations): with curved elements and from about
  32/48 elements around every stress and displacement gate holds; only free rotation does not. Lifting the refusal for
  held models would also need the search to follow curved facets (today a bulging facet is searched as a flat triangle).
- The lap joint: dual functions on the covered part (drop limit 0.5, the finer side following; at most 1.23 times the
  error of a conformal mesh of the nominal size) fit the present design; Nitsche was better on every mesh measured and
  adds a second formulation to maintain.
- nl_tie_method = None written out is refused as an unknown method. If None should mean 'not given', the change is one
  line in src/fea/nonlinear/study.py and one case in tests/nonlinear/test_tie_study.py.

### Defects found in the existing CalculiX path (not changed in this batch)

- src/fea/ccx/_reactions.py (reaction_force) and its caller in src/fea/ccx/solve.py: where a support holds nodes of a
  *TIE, the reported reactions miss the forces of the tie (186.55 N reported for a load of 200 N in the clamped
  example), and no check on the confidence card flagged the imbalance. The builder's proposal is in its report below.
- The product's own *TIE card has no ADJUST=NO, so CalculiX moves nodes over a small gap and solve.py then refuses the
  result as a mesh mismatch. With ADJUST=NO over a gap of 1e-5 m the nodes stayed and the answer agreed with the
  in-house tie within 1e-9. Not tried through the product.

### Package 7 as built: parity with the *TIE of CalculiX

Tests of the builder's own run: 50 passed, 0 failed.

**What was built**

- (done) Step 1: hand-written decks and the helper: New helper with meshes (tied column, overhanging pair, irregular pair), study builder, in-house linear chain, *TIE card, *CLOAD, step and output cards, a CalculiX runner and readers. The runner works in the test's tmp folder with CCX_JSON=1, so nodal values have 11 digits. The slave side and position tolerance come from plan_ties, and every tie carries ADJUST=NO. The product deck writers are not used for any run. Files: tests/ccx/tie_parity_cases.py.
- (done) CalculiX's own equations of *TIE are the collocation relation: The full weight matrix is recovered from CalculiX runs (unit motions of the master nodes) and compared with collocation_weights at 2:3, 3:5 and on an irregular mesh, both dependent sides. Two differences are held in tests of their own. (1) Without ADJUST=NO CalculiX moves slave nodes over a gap; the .frd coordinates show nothing moved in our decks. (2) CalculiX has an in-face tolerance of 0.4 % of the facet edge, which POSITION TOLERANCE does not change: it ties nodes that far outside the face and snaps nodes that close to an inner edge onto it. The parity meshes keep clear of that band. The clearance is asserted for the weight tests and the irregular meshes; for the column it was measured in a scratch run only (0.155 and 0.207 of an edge). Files: tests/ccx/test_tie_parity_ccx.py.
- (done) Test 1: static parity under shear and bending: 2:3 blocks, two loads, three supports (fixed base, a clamp that cuts the joint, sliding planes that cut the joint), both dependent sides: displacement, integration-point stress, nodal reactions and resultants, and the same count of dofs left out of the tie because a support holds them. Also on irregular meshes with a fixed base (displacement and stress). Files: tests/ccx/test_tie_parity_ccx.py.
- (done) Test 2: same dependent side as plan_contacts: Eight joints, static and nonlinear_static, with the expected side written out, because both engines call the same choose_dependent. The side, its reason and the slave/master line of the product's own card are compared. A separate test records that mortar may swap the side where the chosen one is not covered. Files: tests/ccx/test_tie_parity_ccx.py.
- (done) Test 3: mortar against *TIE on the tied cantilever: Tip displacement for both arrangements of the halves, labelled a cross-formulation check and not parity. Files: tests/ccx/test_tie_parity_ccx.py.
- (done) Test 4: frequency and buckling: CalculiX 2.24 honours *TIE in both steps, so the tests assert the run and do not skip. A frequency run without the *TIE card shows six near-zero modes, so it is the tie that is compared. Files: tests/ccx/test_tie_parity_ccx.py.
- (done) Test 5: nonlinear static: Small-strain J2 with equal fixed increments in both programs; J2 with NLGEOM, with one untied mesh as a control. Added beyond the plan: an elastic St. Venant-Kirchhoff column at large rotation, which holds the 1e-6 gate. Files: tests/ccx/test_tie_parity_ccx.py.
- (partly) Amendment: real mesher output: No test. Static parity against *TIE was measured in a scratch run on Gmsh meshes of two_boxes and box_on_box, with fidelity 'quick' and not the default recipe. The 1e-6 gate fails in three of four cases, so no test was written. The comparison with the conformal mesh, the lap joint and Nitsche do not involve CalculiX and were not touched here.

**Measured**

- Weights recovered from CalculiX against collocation_weights, side a / b: 2:3 4.4e-16 / 4.4e-9; 3:5 7.8e-9 / 1.0e-15; irregular 8.4e-9 / 8.2e-9 (gate 1e-6)
- In-face tolerance of CalculiX: 4.0141e-5 m at a 0.01 m edge, the same with POSITION TOLERANCE 1e-6, 1.343e-4 and 1e-3
- Overhang of 1e-5 m and 3.9e-5 m: we tie 72 of 81 nodes, CalculiX 81; a weight differs by 3.996e-3 and 1.554e-2 = 4 s (1 - s), s = shift / edge (asserted to 1e-6 relative). Overhang of 6e-5 m: 72 and 72, weights 8.9e-16 apart
- ADJUST=NO: largest coordinate difference in the .frd 3.3e-8 m (its print precision) at gap 0 and 1e-5 m, displacement 9.5e-10 apart (gate 1e-6). Without ADJUST=NO: gap 0 not moved, 8.0e-10; gap 1e-5 m moved by 1.0e-5 m, displacement 1.1e-3 apart
- Static, shear, base / clamp / sliding: displacement at most 9.5e-10 / 1.1e-9 / 9.3e-10; stress at most 1.6e-7 / 1.9e-7 / 2.5e-7; nodal reaction at most 7.2e-10 / 2.0e-9 / 1.3e-9; resultant at most 9.7e-11 (gates 1e-6)
- Static, bending, base / clamp / sliding: displacement at most 1.8e-9 / 1.1e-9 / 1.6e-9; stress at most 3.4e-7 / 3.1e-7 / 3.7e-7; nodal reaction at most 1.2e-9 / 2.3e-9 / 2.5e-9; resultant at most 1.5e-10 (gates 1e-6; the .dat stresses have 7 digits)
- Dofs left to the supports, equal in both programs, side a / b: base 0 / 0, clamp 15 / 21, sliding planes 10 / 14
- Irregular mesh, side a / b: displacement 7.8e-10 / 7.3e-10, stress 1.2e-7 / 1.2e-7 (gate 1e-6)
- Mortar over *TIE, tip displacement: -1.37e-4 with the coarse half clamped, -8.40e-5 with the fine half clamped (gate 2 %)
- Frequency, first five, side a / b: 3.0e-11 / 7.3e-10 (gate 1e-6), with the 4-point mass rule on our side
- Frequency with the product's default 15-point mass rule (scratch run): column first mode 1.1e-6, eighth 2.2e-4; short blocks 9.4e-5 to 3.5e-3
- Buckling, first factor, side a / b: 1.4e-8 / 4.5e-10 (gate 1e-6)
- Buckling of the short blocks (scratch run): the third factor is 6.7e-3 (side a) and 3.9e-4 (side b) away at *BUCKLE accuracy 1e-6, and 5e-11 at 1e-10; the first two agree within 1e-9 at 1e-6
- Small-strain J2, side a / b: displacement 1.0e-11 / 2.6e-9 (gate 1e-6), equivalent plastic strain 1.9e-7 / 2.0e-7 (gate 1e-5), largest plastic strain 0.0264 / 0.0247
- The same J2 case (side b) with CalculiX increments a quarter as long (scratch run): displacement 4.4e-3 apart, so equal increments are part of the same problem
- J2 with NLGEOM: tied 6.21e-3, one mesh without a tie 6.25e-3 (gate 2 %)
- Elastic column with NLGEOM (svk), linear answer 9.5 % away, side a / b: displacement 3.2e-11 / 1.2e-9, stress 1.2e-7 / 1.4e-7 (gate 1e-6)
- Gmsh, fidelity quick (scratch run), side a / b following: two_boxes (19436 nodes) displacement 7.9e-5 / 8.7e-5, stress 3.4e-3 / 5.5e-3; box_on_box (13243 nodes) displacement 5.0e-5 / 3.7e-10, stress 7.0e-4 / 2.7e-7 (gate 1e-6: only box_on_box with side b holds)
- Eight random irregular meshes, both sides (scratch run): 9 of 16 cases have every weight within 1e-7; in the other 7, 1 to 3 rows differ by up to 1.7e-2, with displacement 5.5e-5 to 4.4e-4 and stress 2.2e-4 to 1.8e-3 apart
- CalculiX RF on a clamp that cuts the tie, less the load, load (200, 50, 400) N (scratch run): sums to (-187.0, -50.0, -393.4) N with side a, (-186.5, -49.7, -393.9) N with side b
- The product's CalculiX path (run_ccx_study, *TIE, both blocks clamped at x = 0, load (200, 0, 400) N, scratch run): reaction_total (-186.55, 0.18, -393.92) N; with a fixed base it is exact
- Final run: 50 passed, 21.2 s in one process; ruff clean on both files

**Where the plan was corrected**

- 'Collocation is the *TIE twin' holds except within CalculiX's in-face tolerance (0.4 % of the facet edge, not set by POSITION TOLERANCE). A slave node closer than that to an edge of a master facet can be put on the edge, and one that far outside the face is tied while ours is not. On structured meshes no node falls in that band and parity is 1e-9. On irregular and Gmsh meshes a few nodes do, and the 1e-6 gate cannot hold there (measured 5e-5 to 4e-4 in displacement). The band could not be switched off by the POSITION TOLERANCE values tried.
- Test 4, frequency: the gate holds only if our mass matrix uses 4 integration points like CalculiX. The product's default is 15 points; the first frequency of the column is then 1.1e-6 away and the eighth 2.2e-4. The test calls assemble_mass(rule_points=4).
- Test 1, reaction resultants: CalculiX's RF is K u, so on a held node that others follow it lacks the share of the tie. With a fixed base the printed RF is enough. Where a support cuts the joint, the test adds the forces at the tied dofs, handed over with weights recovered from CalculiX itself; then the nodal reactions agree within 2.5e-9.
- Test 4, skip clause: not needed. CalculiX 2.24 takes *TIE in *FREQUENCY and *BUCKLE steps. This also settles that part of the measurement listed under 'Not settled'; whether *TIE ties temperature was not checked.
- Test 2: both engines call the same choose_dependent, so equality alone proves little; the expected side is written out for each case. The statement holds for collocation. Mortar, the default, may swap to the other side when the chosen one is not covered (small block on a big finer one: CalculiX a, mortar b).
- Test 5: parity needs the same fixed increments in both programs, since the plastic strain depends on them. The NLGEOM difference of 0.62 % is not from the tie: one mesh without a joint gives the same 0.62 %.
- The risk 'parity rests on CalculiX using 6-node shape functions at the projected point and not moving nodes at zero gap' is now measured: both hold, with the in-face tolerance as the exception.

**Not done by this builder**

- Parity within 1e-6 against *TIE on real Gmsh meshes: left out because it does not hold in three of the four cases measured (displacement up to 8.7e-5, stress up to 5.5e-3). The likely cause is the in-face tolerance: the smallest clearances there are 7e-5 to 7e-4 of an edge in the failing cases. The weights were not recovered on those meshes, so this cause is inferred from the irregular-mesh runs. Only fidelity 'quick' was measured; the default recipe was too slow for this probe.
- Comparison of two_boxes and box_on_box with the conformal mesh, the round fixtures, the lap joint, Nitsche and the curved gates (test 6): not CalculiX parity, not done in this lane.
- Defect in a file that is not mine, src/fea/ccx/_reactions.py (reaction_force) and its caller src/fea/ccx/solve.py: for a *TIE whose master or slave nodes are held by a support, the reported reactions miss the tie forces (186.55 N reported for a 200 N load). Proposed change: before the projection onto the held directions, take diff = internal - applied; for every tied slave dof that no support holds, add weights.T @ diff[slave] to the master nodes and set diff[slave] to zero there. The weights can come from fea.fem.ties.collocation_weights for the same dependent side; they differ from CalculiX's own only for nodes in the in-face band. Until then, a warning when a support cuts a *TIE would be the smallest honest step.

**Notes for the owner**

- The reaction defect above is in the existing CalculiX path, not in the in-house tie. In the clamped example I found no check with 'equil' in its name in that result, so nothing by that name flagged the 6.7 % force imbalance.
- The product's CalculiX cards write *TIE without ADJUST=NO, so CalculiX moves nodes over a small gap; solve.py then refuses the result as a mesh mismatch. Over a gap of 1e-5 m, ADJUST=NO kept the nodes in place and agreed with our tie within 1e-9. Adding it to the card may make that refusal and the second run as tied contact unnecessary; this was not tried through the product.
- Higher buckling factors from CalculiX can be off by 7e-3 at the default accuracy of 1e-6 on short bodies; 1e-10 brought them to 5e-11.
- Scratch scripts and runs are in a folder outside the repository and can be deleted. Nothing was committed. tests/fem/tie_curved_cases.py appeared in the working tree during my work and is not mine.

### Package 7 as built: the curved joint, the lap joint and meshes from the mesher

Tests of the builder's own run: 329 passed, 0 failed.

**What was built**

- (done) Step 3: curved measurement (two concentric tied rings against Lame, three nested levels, refusal bypassed for tests only): New helper and tests. Model: quarter of a thick cylinder, radii 20/30/50 mm, slice 10 mm long, 100 MPa in the bore, sliding on both symmetry planes and on both end faces (uz = 0, no shear on the ends). That is plane strain, the state of any slice of an endless cylinder, so the closed form holds for the slice at any length without end effects. Every division is multiplied by 1, 2, 4. First level: 2x4x2 cells inside and 3x6x3 outside (22.5 and 15 degrees per element, then 11.25/7.5 and 5.6/3.75; 862, 5602, 40162 nodes), and a second pair 3x3x2 / 2x5x3 (630, 3978, 28050 nodes). Added beyond the plan: a shear-only closed form across the joint, matching rings against one mesh, and straight edges on the same meshes. Files: tests/fem/tie_curved_cases.py, tests/fem/test_ties_curved.py.
- (done) Amendment: rigid-mode energy of a free curved pair (this decides step 4): Measured on closed rings and on a shaft in a hub from the mesher. The three translations meet the 1e-10 gate; the three rotations do not. The tests pin the measured values and say that the decision must be taken again if the rotations ever come out free. Files: tests/fem/test_ties_curved.py, tests/fem/tie_curved_cases.py.
- (done) Step 4: decision on tie_curved_interface: The refusal stays exactly as it is, because the rigid-motion gate of 1e-10 does not hold. The only change in ties.py is docstring text: why curved faces are refused although they could be built, and the measured effect of the missing inside test. No code path, limit, name or message changed, and no existing test was edited. Files: src/fea/fem/ties.py.
- (done) The switch past the refusal is for tests only: The product has no switch. The test helper past_the_refusal() swaps ties._check_flat while it is open, and tie_anyway() composes the map itself, so nothing is kept in the tie cache. Tests show that every combination of method, dependent side and tolerance is still refused on a mesh that was just tied for the measurement; that invented option keys raise tie_option_invalid; that a handful of plausible environment variables change nothing; that ties.py imports nothing that reads the environment; that _plan_one calls the check under no condition; that no product file names the bypass; and that the check is back after an exception. Files: tests/fem/tie_curved_cases.py, tests/fem/test_ties_curved.py.
- (not needed) Left open: curved facets are cut without an inside test: Measured, not built into ties.py. The test helper gives each outside point to the facet it lies on, makes the weights again and compares both sets with the independent reference. The gain is small or nil: the error is set by how the curved outline is followed. The numbers are in the tie_pairing docstring and pinned by a test. Files: tests/fem/test_ties_curved.py, tests/fem/tie_curved_cases.py, src/fea/fem/ties.py.
- (done) Amendment: real mesher output: two_boxes and box_on_box with conformal_interfaces false against the conformal mesh of the same part, two sizes, with and without a finer second body, two load directions. Round pad on round pad and round boss on a plate, curved and straight, two size ratios. The mesher makes two separate meshes that meet at a face in one call. With equal outlines and no local size the two sides can come out as twins, so a second size is set on the faces of body 2. Files: tests/fem/test_ties_curved.py, tests/fem/tie_curved_cases.py.
- (done) Amendment: lap joint, Nitsche against dual functions on the covered part against the conformal mesh: Symmetric Nitsche over the clipped overlap is written in the test helper only and proved on the uniform-stress patch. The covered-part repair is done without a product change: facets covered to at least one half get a face of their own, and the cover floor is patched in the test. Result: Nitsche is the more accurate and needs no drop limit, but it is a second formulation. The covered-part dual stays in the present design and lies within 1.23 times the error of the conformal mesh, provided the finer side follows and facets covered below 0.5 are left out. The product still refuses the joint with tie_partial_overlap. Files: tests/fem/test_ties_curved.py, tests/fem/tie_curved_cases.py.

**Measured**

- GATE bore displacement <= 1e-3, curved elements, levels 1/2/4: 2:3 side a 1.74e-3, 2.99e-4, 4.49e-5; side b 1.61e-3, 2.92e-4, 4.38e-5; 3:5 side a 1.01e-3, 1.54e-4, 2.09e-5; side b 7.3e-4, 1.22e-4, 1.82e-5. HOLDS on the two finer levels; the coarsest misses it in three of four cases
- GATE bore stresses <= 5 %, curved, levels 1/2/4, 2:3 (sides a and b nearly alike): radial 6.3 %, 1.69 %, 0.45 %; hoop 2.1 %, 0.58 %, 0.15 %; 3:5: radial 4.0 %, 0.92 %, 0.23 %; hoop 1.5 %, 0.43 %, 0.11 %. HOLDS on the two finer levels
- GATE energy order >= 1.5, curved: 2:3 a 9.90e-3, 2.92e-3, 8.77e-4 (orders 1.76, 1.73); 2:3 b 9.59e-3, 2.50e-3, 6.43e-4 (1.94, 1.96); 3:5 a 1.23e-2, 3.79e-3, 1.21e-3 (1.70, 1.65); 3:5 b 1.32e-2, 3.13e-3, 7.67e-4 (2.07, 2.03). HOLDS
- GATE radial stress jump <= 5 % of the pressure, largest over all pairing points, curved, levels 1/2/4: 2:3 a 2.56, 0.99, 0.42 %; 2:3 b 2.33, 0.64, 0.17 %; 3:5 a 4.77, 1.74, 0.65 %; 3:5 b 5.59, 1.56, 0.41 %. HOLDS on the two finer levels
- GATE rigid motions < 1e-10 of the seventh eigenvalue, closed curved rings with 16/24 and 32/48 elements around: translations at most 2.6e-12 (holds); largest rotation side a 1.85e-5 and 8.25e-7, side b 1.99e-4 and 1.05e-5. DOES NOT HOLD
- Rigid motions, straight edges, same meshes: largest rotation 1.55e-2 and 4.1e-3 (side a), 3.4e-2 and 9.2e-3 (side b)
- Rigid motions, meshes of the real mesher, curved: shaft in hub at 3 mm (354 against 352 facets) 1.4e-7 to 1.7e-7; two tubes at 5 mm and 3 mm with nearly equal meshes 3.4e-10 to 8.9e-10; twin meshes about 1e-13
- Straight edges, 2:3, levels 1/2/4: bore displacement 3.0e-2, 6.8e-3, 1.69e-3 (misses 1e-3); radial stress 15, 5.4, 1.9 %; hoop stress 12.3, 7.6, 4.0 %; jump 22, 7.9, 3.1 %; orders 1.82 to 1.86. 3:5 on the finest level: hoop 5.75 %, jump 4.5 % (a) and 5.3 % (b)
- One mesh without a tie, finer division everywhere: energy error 8.79e-3, 2.35e-3, 6.08e-4 on the three levels (tied, side b: 9.59e-3, 2.50e-3, 6.43e-4)
- Matching tied rings against one mesh: 5.8e-15 relative (gate 1e-10)
- Shear across the curved joint, curved elements: energy 1.09e-2, 3.44e-3, 1.12e-3 (a; orders 1.66, 1.62) and 9.5e-3, 2.45e-3, 6.2e-4 (b; 1.96, 1.98); jump of the turning shear on the finest level 1.36 % (a) and 0.13 % (b), of the axial shear 1.24 % and 0.24 %. Straight edges: orders 1.51, jump of the turning shear 9.3 to 9.6 %
- Default position tolerance (2.5 % of the edge), refusal bypassed: 16/24 elements around give tie_faces_apart, 32/48 give tie_partial_overlap, 48/72 build with side a only, 64/96 build with both sides. The mesher default is 16 around
- Inside test, round pads: rims 8/12 side a: points up to 3.6e-3 outside on 8.0e-5 of the area; giving them to the right facet changes weights by 9.7e-6; error against the reference 2.18e-5 before, 1.59e-5 after. 16/24 a: 6.0e-4 outside, 1.6e-5 of the area, change 4.5e-7, error 4.49e-6 before and after. 8/12 b and 16/24 b: no change, errors 5.20e-5 and 8.23e-6. 24/40 a: change 2.2e-7, error 3.31e-6
- two_boxes from the mesher, work of the load against a 1.4 mm conformal mesh: tied minus conformal is 0.007 to 0.05 of the mesh error (gate 1); cover 1.000000, hand-over error at most 9e-15, joint force right to 6e-13
- box_on_box from the mesher: tied minus conformal is 0.07 to 0.55 of the mesh error (gate 1); for example 4 mm pulled sideways: conformal -3.32 %, tied -4.30 % (same size) and -3.67 % (finer cube)
- Round fixtures from the mesher, curved: pads cover 0.99956 and 0.99994, reported hand-over error 4.3e-6 and 1.6e-6; boss cover 1.0, 2.2e-6 and 1.8e-5; largest weight 1.16 to 1.31. Straight: pads cover 0.9966 (sides swapped) and 0.9690, boss 1.0, hand-over round-off, largest weight 1.06 to 1.34. Row sums within 9e-16 (gate 1e-13); linear field gate 1e-10 of the size holds
- Lap joint pulled, error of the work against a 1.5 mm conformal mesh at 5 / 4 / 3 / 2.5 mm: conformal -8.9e-3, -6.1e-3, -5.4e-3, -2.7e-3; Nitsche gamma 2 -8.3e-3, -5.8e-3, -3.8e-3, -1.8e-3; covered-part dual (finer side follows, facets covered >= 0.5) -1.03e-2, -7.5e-3, -4.9e-3, -2.8e-3; collocation -1.07e-2, -7.9e-3, -5.2e-3, -3.0e-3
- Lap joint bent out of plane, same order: conformal -8.2e-3, -5.5e-3, -4.6e-3, -2.4e-3; Nitsche -7.6e-3, -4.9e-3, -3.1e-3, -1.7e-3; covered-part dual -9.2e-3, -5.4e-3, -4.1e-3, -2.5e-3. The upper body of the separate meshes is meshed at 0.7 of the size, so Nitsche being better than the conformal mesh is partly the finer mesh
- Lap joint, coarser side following: with facets covered >= 0.5 all four meshes refused with tie_bad_weights (WEIGHT_MAX 3); with >= 0.9 the work is off by +3.7e-3 to +1.1e-2 pulled
- Lap joint, finer side following, limit 0.3: tie_bad_weights at 5 and 4 mm; limit 0.5: built on all four sizes, largest weight 1.40 to 1.75
- Nitsche patch test on two_blocks at 2:3, gamma 2: 7e-12 of the pressure (gate 1e-10), stiffness positive definite

**Where the plan was corrected**

- Rigid-mode gate of the curved joint (six modes below 1e-10 of the seventh eigenvalue): it cannot hold with this builder. A dependent node is not at the weighted place of the nodes it follows, because the two curved sides are two different surfaces, so a rotation strains the joint. Measured 8.3e-7 to 1.05e-5 at 32/48 elements around, falling by 19 to 22 per halving; 1e-10 would take some hundreds of elements around. The gap correction that would restore rotations was dropped by the plan because it breaks the patch test. The measured values are pinned, no wider gate was invented.
- The amendment words that gate as 'below 1e-10, or the measured value recorded'. I read it strictly: the number is missed, so the refusal stays. All the stress and displacement gates of test 6 hold with curved elements on the two finer levels, so the owner may read it the other way for models that are held; a free pair would still be refused by tie_shift_free_body.
- Lifting the refusal would need more than changing _check_flat. A facet that bulges is searched as one flat triangle of its corners, and with the default tolerance of 2.5 % of the edge coarse rings are refused anyway (tie_faces_apart or tie_partial_overlap up to about 32/48 elements around), as is a 3 mm shaft in a hub from the mesher. FACET_ANGLE_TOL = 0.05 also sits inside _check_flat and would refuse facets that turn against each other by more than about 3 degrees.
- Straight-edged elements miss the curved gates on the same meshes (bore displacement 1.69e-3 on the finest level), so one limit of faceting for both kinds of mesh would not have been right.
- 'Left open' says the cure for the missing inside test is to cut curved facets by their true outline. The measurement supports that: an inside test alone changes the weights by at most 9.7e-6 and leaves the error nearly where it was.
- Lap joint: the plan's covered-part repair needs a drop limit of 0.5, not a small one, and the finer side must follow. Below that a dual integral vanishes on some meshes even with dual functions made on the covered part, and with the coarser side following the largest weight passes WEIGHT_MAX.

**Not done by this builder**

- tie_curved_interface was not replaced by a limit of faceting, and there are no tests on both sides of such a limit: the rigid-motion gate does not hold (step 4 of the plan asks for the refusal to stay in that case).
- No passing test of the 1e-10 gate for the rotations of a curved pair: left out because it cannot hold; the measured values are pinned instead.
- No inside test and no cutting by true outlines in ties.py: the first was measured to gain almost nothing, the second is a new piece of work.
- The lap joint is still refused by the product. The measurement only says which repair is workable: covered-part dual with drop limit 0.5 and the finer side following, or Nitsche.
- research/synthesis/stream-1-tie-design.md is not my file. Change to make: under 'Refused by name', replace 'Stays until the curved measurement in package 7 passes its gates' by 'Measured in package 7: stays, the rotations of a free pair cost 8e-7 to 1e-5 of the seventh eigenvalue (gate 1e-10)', and close the entries 'curved joint' and 'partial overlap' under 'Not settled' with the numbers above.

**Notes for the owner**

- Decision for you: whether a curved joint may be tied in studies whose model is held (static, nonlinear with small rotations). With curved elements and from about 32/48 elements around, stress and displacement meet every gate; only free rotation does not. It would also need the search to follow the curved facets, because of the default tolerance.
- Decision for you: the repair of the lap joint. Covered-part dual fits the present design and was at most 1.23 times the error of a conformal mesh of the nominal size; Nitsche was better on every mesh but adds a second formulation to maintain.
- The curved gates are asserted on the finest level (and the order between all levels). The coarsest level misses the bore displacement and, at 2:3, the radial stress; at 3:5 with side b it misses the jump. An untied mesh of that size has nearly the same energy error.
- The lap-joint and rigid-motion scans at more sizes, and the 5 mm tubes, were run from throwaway scripts in the temp folder tie_curved_lab; the tests pin a part of them.
- Existing tie tests: none edited. The new test file takes about 2.5 minutes alone; the two lap-joint tests are marked slow.

### The second look at the repairs of packages 3 to 6

The last batch ended with a list of work that no second agent had read (the finishing of the tie builder, the two repairs, the owner's two edits). An agent that could not edit checked that list on an export of the commit. It ran 16 checks of its own and reported 1 finding(s) that had to be fixed, 1 weaknesses and 4 small points; its run of the tests: 617 passed, 0 failed. Edits outside the allowed files: none.

**Findings**

- [must fix] src/fea/fem/ties.py: TieReport.transfer_defect is documented as an upper bound for mortar joints with a curved edge (line 47-48: 'says for each joint what this costs at most'; line 1386: 'this says what that costs at most'; line 1420: 'It was below the true error on no joint measured'). It is not one. The second cut with CURVED_DIVISIONS // 2 (line 1436) gives less than the true error wherever the outline of the other side crosses a curved facet of the side that follows, because there halving the divisions does not double the error (measured factor 1.75, and 1.02 on slightly bent facets). The tests assert 'true <= reported' only on joints where the outlines lie on each other or one side is covered wholly (tests/fem/tie_cases.py:252, tests/fem/test_ties_build.py:489). The number is only reported (summary 'ties', no decision hangs on it), and the absolute sizes are small (2e-5 to 2e-4), but as a bound it is wrong by up to a factor 2.4.
- [should fix] src/fea/fem/ties.py: The accuracy stated for joints with curved edges (lines 45-47: weights off by 5e-5 at rims of 8 and 12 edges and by 1e-5 or less from 16 edges on; line 147: the error falls with the fourth power of CURVED_DIVISIONS) holds only where the two outlines lie on each other or one side is covered wholly; I reproduced those numbers there (1.8e-5 to 3.1e-5 at 8/12, 4.9e-6 to 8.5e-6 at 16/24, 2.3e-6 to 2.7e-6 at 24/40, 5.4e-7 to 1.7e-6 for a round face covered wholly). Where the outline of the other side crosses a curved facet of the following side (cover 0.91 to 0.995, which the builder accepts with a note), the flat inner tiles made by _tiles (called at line 684) are what gets cut, and the weights are 5 to 27 times farther off than stated. The error there falls only about linearly with CURVED_DIVISIONS and not at all with RIM_HALVINGS. No test of the commit has such a joint, so the gates PAD_GATES (1.5e-4, 2.5e-5, 1e-5) say nothing about it.
- [nit] tests/fem/test_ties_static.py: test_a_linear_traction_is_passed_worse_when_the_coarser_side_follows only pins three numbers to 2 %. It does not assert what its name says (that the error is larger than with the finer side following), and it is the one test of the bending and held-edge group that survives a one-percent change of the mortar weights of the kind that keeps rows and linear fields exact.
- [nit] src/fea/fem/ties.py: The text of tie_pairing says the covered shares 'are right to 5e-5'. For cover_dependent that holds only with the default choice of the following side: it is made from the weights of flat tiles (line 1352), not from the plan's own cover.
- [nit] src/fea/fem/mpc.py: joint_conductance checks the missing change of basis before exact_transfer. A collocation relation that leaves nodes untied (no nodal_from_area_basis, exact_transfer False) is therefore refused as joint_basis_missing with the hint 'give the relation its nodal_from_area_basis, or pass lumped=True', which does not name mortar; a caller who follows the first half of the hint meets the second refusal. The text of collocation_weights (ties.py:1266-1268) says both kinds are refused because exact_transfer is False, which is not what happens for this kind. The behaviour matches the design text (line 486 and 871 of the plan), so this is wording only; the refusal itself is right, and lumped=True is accepted in both cases.
- [nit] src/fea/nonlinear/study.py: The option table gives nl_tie_method the default None with the text 'Not given: such a contact is refused here', and the other two tie keys at their default 'say nothing'. But plan.ties is 'TIE_OPTION in tie_given', so a study that writes the default out is read as asking for a tie and is refused with another code and a message about an unknown method. supported() and the run agree, and nothing is tied by mistake, so only the code and the words differ.

**Checks it ran itself**

- Set-up: git archive of HEAD 20fa059 unpacked to a folder outside the repository, PYTHONPATH on its src, FEA_GPU_DEVICE=0; a second copy head_mut for mutants. My scripts are in a folder outside the repository (mymesh.py, myref.py, common.py, check1.py to check11.py); they use no code of the commit's tests except where a line below says so. No file of the repository was written.
- Own reference for dual mortar weights on flat joints with parabolic edges (own shape functions, Newton, half-plane clipping, triangle plus or minus a lens per curved edge, Richardson over the number of chords). Against the builder where the builder is exact (straight edges): polygons of 16 and 24 edges, both sides: weights within 4.4e-15, dual areas 4.4e-15, cover 8.9e-16 (least cover 0.997118 and 0.931120 from both), rows add up to 1 within 6.7e-16, a linear field carried within 6.7e-16. The reference itself on curved rims 8/12 moves by 2.3e-6 and then 1.2e-7 between chord levels, and by 1e-11 between Gauss order 7 and 9.
- Curved round faces of equal radius with different numbers of rim edges, both sides following (claims hold): weights off 1.8e-5 / 3.1e-5 at 8/12, 4.9e-6 / 8.5e-6 at 16/24, 2.7e-6 / 2.3e-6 at 24/40, 2.3e-5 at 8/16, 4.6e-6 at 12/12 turned, 8.8e-6 / 1.9e-5 at 10/14; cover off at most 5.0e-5 (8/12) and 1.4e-5 (16/24); reported over true hand-over error 2.1 to 21.7, never below 1 (8/12: 18.2 and 2.12; 16/24: 15.8 and 2.97; 24/40: 8.5 and 6.2); rows within 6.7e-16; linear field within 1.7e-14; largest weight 0.86 to 1.20.
- A round face covered wholly (curved disc with 10 rim edges of radius 0.6, 0.85, 0.9, 0.97, 0.99 on a larger one with 14): least cover 1.000000 from the plan and from tie_pairing (every share within 2.9e-15 of 1), weights off 5.4e-7 to 1.7e-6, reported over true 12 to 14, weights of the pairing add up to my facet area (1.13061042 and 2.54387345) within 2e-15.
- Round faces moved against each other (80 joints: rims 8/12, 12/16, 16/24, 10/10, shift 0.1 to 1.2 % of the radius in two directions, both sides): none refused; weights off up to 7.65e-4; reported below true on 6 of 80 (0.829, 0.872, 0.882, 0.960, 0.966, 0.998). Confirmed for rims 12/16 moved by (0.004, 0.0012) with the reference at 64, 128, 256 chords and order 9: true 7.2811e-5, reported 6.7383e-5, ratio 0.925; the same joint with straight edges: 3e-15. With the builder's limits changed in memory: weights off 3.67e-4 / 1.89e-4 / 8.2e-5 at 4 / 8 / 16 divisions, 2.0e-4 with 5 rim halvings, 2.8e-5 with 32 divisions.
- Inner mid-side nodes off the middle by 3 to 14 % of their edge (40 trials, 53 joints measured, the rest refused as tie_curved_interface or tie_partial_overlap): reported over true 0.416 to 27.4; below 1 on three joints, all polygons 8/12 with straight rims, inner nodes 3 % off, cover 0.982 to 0.988 (0.416, 0.508, 0.619). The lowest confirmed with 64, 128, 256 chords and order 9: true 5.3631e-5, reported 2.2308e-5; builder at 4 / 8 / 16 / 32 divisions: weights off 3.28e-4 / 3.21e-4 / 5.1e-5 / 9.1e-6. On curved rims with inner nodes 6 to 14 % off the ratio was 2.4 to 27.
- Public pairing (fea.fem.tie_pairing) on round pads against my reference: the two points of a pair at the same place within 1e-15 m; weights add up to my covered area within 1.9e-6 (8/12, a follows), 1.7e-5 (8/12, b follows), 1.0e-6 (12/16), 2e-15 with straight edges; integrals of the shape functions of both sides over the joint within 7.4e-5 of mine; points outside the reference triangle of the other side by up to 2.4e-3 (8/12), 3.3e-4 (12/16), 1.5e-3 (disc of 10 edges on one of 14); cover_dependent off 5.4e-6 (a) and 8.6e-5 (b) at 8/12.
- joint_conductance with a conductivity matrix I assembled myself (two blocks 2:3 and 3:5, k 45/45 with h 2e3 and k 45/15 with h 2e4, both sides following, 8 cases): mortar relation accepted, total heat within 2.4e-14 of dT/(h1/k1 + 1/hc + h2/k2), heat in plus heat out at most 2.8e-14, jump q/hc at every following node within 1.7e-14. Collocation relation of a whole side: NotSupportedError joint_needs_mortar in 8 of 8; with the mark taken off by hand the heat is off by up to 0.91 %. A mortar relation marked exact_transfer=False: joint_needs_mortar. lumped=True equals my own J^T diag(h area) J with J = [I, -W] exactly (difference 0.0); heat off 0.48 to 3.37 % for mortar and 0.48 to 2.80 % for collocation (text: up to 6 %), balance at most 2.8e-14; a one-to-one relation with lumped=True is h times area springs exactly. Collocation with 25 of 81 nodes tied: joint_basis_missing, lumped=True accepted.
- Package 3 mutants in the scratch copy (tests/fem/test_ties_static.py -k 'linear_traction or held_edge', 5 tests, all pass unchanged). A: every mortar weight plus or minus 1 % by node number, rows renormalised: 4 of 5 fail (first order 8.18e-3 against 5e-3; coarser side 6.01e-2 against 5.728e-2; held edge a and b 5.5e-3 and 1.8e-2 against 1e-10; the pinned held-edge numbers move by 2 % to 2200 times). B: 1 % of the collocation weights mixed in (rows and linear fields exact): first-order test fails (1.449e-3 <= 0.5 * 2.097e-3 is false), both held-edge tests fail (2.0e-3 and 7.8e-4 against 1e-10; pins of side b move 43 to 62 %), the coarser-side test passes (0.49 %, 1.97 %, 1.97 % against 2 %). C: collocation weights plus or minus 1 %: the collocation test fails (2.5e-3 against PIN 5e-4). The tests assert what their names say except that 'passed worse' is only implied by pins.
- Package 6, arc length with a moved master face (own blocks 2x2x1 under 3x3x1, 14 studies): supported(), the run and my own rule (a following node, in a direction no support holds, has masters with a prescribed displacement there) agree in 14 of 14. Refused by both with tie_arc_length_moved_master: lower top moved in z; lower side moved in x, and in y only; both sides moved alike on meshes that do not match; upper side moved with the lower following. Accepted and run to full load (moved_masters False): a Displacement of 0 on the master's side, the following side's own faces moved, the top moved, matching meshes with both sides moved alike, fixed plus frictionless (the shortcut), a joint with a gap of 4e-5 m. Every one of the 14 runs under load control.
- Package 6, tied halves against the same body meshed as one piece (own meshes; matching halves give one weight of 1 per node, places apart 0.0). Follower pressure 3e6 Pa on the side over both halves, soft material (largest displacement 2.08e-3 m on 0.02 m): displacement apart 4.2e-16 with either side following, reactions equal to 9 digits, iterations [4,4,4,4] in both, residual histories equal (1.18e-01, 1.50e-02, 1.58e-05, 8.10e-11); the follower rule changes the answer by 4.98e-2 in both. Follower pressure and a shear force on the top: 8.7e-16. Thermal strain: free growth exact to 4.9e-15 (matching) and 5.3e-15 (meshes that do not match), von Mises 1e-9 Pa against E alpha dT 9.6e4; two expansions, small and large strain, either side following: 1.5e-16 to 2.9e-15, iterations [3,3] in both. Halves that do not match against the one piece at the 170 common nodes: 5.6e-3 (pressure) and 1.9e-2 (two expansions), the size of a mesh change.
- Package 6, convergence measures with a load on following nodes (force on the side face of the half that follows, default tolerances, matching halves against one piece with that face split off): displacement apart 2.4e-16, iterations [4,4,3,3] in both, force scales 51.01005364854072 against 51.01005364854073 (and 101.2305, 150.7009, 199.4581 alike), first residuals equal to 12 digits, last residual 4.00e-11 in both; the correction ratios differ by 0.02 to 0.6 % (0.021887 against 0.021892), as documented, because the tied model has the nodes of the joint twice.
- Package 6, restart of a tied run (own blocks, hardening plasticity, 8 increments, stopped after 5 at load factor 0.625, stored with store.save_result, continued with nl_restart_from): the continued run has 3 steps and ends 2.3e-16 (displacement) and 7.7e-16 (plastic strain, largest 4.5e-2) from the run in one go with mortar, 4.4e-16 and 1.1e-15 with collocation; summary 'ties' equal; continued with the other method or the other following side: refused restart_study_mismatch, differs ['contacts'].
- Package 6 mutants of the driver in the scratch copy against tests/nonlinear/test_tie_reduction.py and test_tie_study.py (66 pass unchanged): residual norm not restricted to the unknowns: 48 fail; reaction of the force scale without the tie forces: 1 fails (the measures test); reactions of a step without the tie forces: 4 fail; the coupling of a moved master left out: 1 fails (the linear material case only); arc-length stiffness parameter with the load as it stands: 1 fails; _moved_master always None: 1 fails; arc-length residual not restricted: 12 fail. All seven are caught.
- Owner's edits: the lazy table of fea.fem has 89 names over 14 modules, no name twice; every name resolves to the object of its module, in this process and in a fresh interpreter (from fea.fem import * as well); tie_pairing and TiePairing come from fea.fem.ties; import fea.fem alone does not load fea.fem.ties. Option table: the three nl_tie_ keys are in EXTRA_OPTIONS and set(EXTRA_OPTIONS) == set(option_names()); the owner's test passes within the 617; nl_tie_dependent without nl_tie_method and an unknown nl_tie_ key are named as problems; 10 option combinations give the same answer from supported() and from the run (the explicit None is the nit above).
- The nine named test files in the exported copy, run twice (110.7 s and 106.4 s, GPU 0 available): 617 passed, 0 failed, 0 skipped both times.

### Review and repair of package 7

A second agent that could not edit read the uncommitted work of both builders. It ran 20 checks of its own and reported 0 finding(s) that had to be fixed, 2 weaknesses and 3 small points; its run of the tests: 1502 passed, 0 failed. Edits outside the allowed files: none.

**Findings**

- [should fix] tests/fem/tie_curved_cases.py: past_the_refusal() swaps ties._check_flat but does nothing about the product's store of built ties (ties._kept). Its key (_key/_limits) does not know that the check was off. The builder's own tie_anyway() is safe only because it avoids the entry points that store (it calls plan_ties, tie_relation, tie_report and compose by hand); the context manager itself is offered as a helper and nothing stops the next caller.
- [should fix] tests/fem/test_ties_curved.py: test_points_counted_for_the_neighbour_do_not_limit_the_weights has upper bounds only and throws away the count of points that changed their facet (facet, at, _ = cc.with_an_inside_test(...)). The helper swallows ArithmeticError and LinAlgError for every candidate facet (tie_curved_cases.py line 297). The test is the only thing that holds the two numbers now quoted in the docstring of tie_pairing in src/fea/fem/ties.py (1e-5 at rims of 8 and 12 edges, 5e-7 at 16 and 24) and the conclusion that an inside test is not worth building.
- [nit] tests/fem/test_ties_curved.py: The four curved gates of plan test 6 (bore displacement, radial and hoop stress, jump) are asserted on the finest level only. The report, the docstring added to ties.py and the note for the owner ('from about 32/48 elements around every gate holds') rest on the middle level, which no test holds, and the misses of the coarsest level (bore 1.74e-3, radial stress 6.3 %, jump 5.59 % at 3:5 side b) are in the report only, unlike the straight-edge case which is pinned.
- [nit] tests/ccx/test_tie_parity_ccx.py: IN_FACE_SHARE = 0.0040141181 is described as the share 'of the facet's edge' by which CalculiX ties a node beside a facet. It was read from one mesh (right triangles with legs of 0.01 m). On my own mesh (master cells 6 mm by 5 mm) CalculiX's log prints an in-face tolerance of 2.2313e-5 m: 0.446 % of the shortest edge, 0.372 % of the 6 mm edge, 0.356 % of the mean edge (the builder's mesh: 0.353 % of the mean edge). So it is not a fixed share of an edge. The guard edge_clearance(...) > 2 * IN_FACE_SHARE compares with the mean edge and holds with margin on both mesh families (in my 16 irregular runs every row that differed lay within 0.305 % of the mean edge), but the comment states a rule that CalculiX does not follow.
- [nit] tests/fem/test_ties_curved.py: test_a_shaft_in_a_hub_from_the_mesher took 29.85 s when the file ran alone on this machine and carries no 'slow' marker (the marker's text: longer than about 30 s). Line 95 of the same file is a docstring line of 170 characters; the surrounding tie files stay at about 150 or less.

**Checks it ran itself**

- Scope: git status shows one changed tracked file (src/fea/fem/ties.py, 8 lines added, 1 removed) and four new files (tests/ccx/test_tie_parity_ccx.py, tests/ccx/tie_parity_cases.py, tests/fem/test_ties_curved.py, tests/fem/tie_curved_cases.py). No existing test was edited. A scan of every file in the repository written after the last commit (04:41) finds only these five, plus scratch/ output of existing tests from my own run. The untracked .cache/warp folder dates from 24 December and is a kernel cache, not an edit. ruff is clean on the five files; all are ASCII; no TODO markers.
- Step 4 (refusal kept): the syntax tree of src/fea/fem/ties.py with docstrings blanked is identical to HEAD (64 docstrings in both). The only change is text in the module docstring and in the docstring of tie_pairing. No code path, limit, message or name changed, so the refusal tie_curved_interface is unchanged against the last commit.
- Completeness against the plan: steps 1 to 4, tests 1 to 6 and the three amendments of package 7 are each either done or left out with numbers and a reason (the 1e-10 rotation gate; parity on Gmsh meshes, which the amendment did not ask for). Nothing is silently missing. The gates in the new tests are the plan's (1e-6, 1e-5, 2 %, 1e-3, 5 %, order 1.5, 5 %, 1e-10); none is widened. The frequency gate is met by giving our side CalculiX's 4-point mass rule, which is reported as a plan correction and which I confirmed (below).
- Parity, my own deck (own writer, own .dat/.json/.frd readers, own brute-force collocation weights, own stress evaluation; blocks 30 x 20 mm, lower 4x3x2 aluminium, upper 5x4x1 steel, point forces of my own on the top face and one side face). Fixed base, side a / b following: displacement 2.4e-10 / 4.6e-11 of the largest; integration-point stress 8.8e-8 / 8.9e-8 (.dat has 7 digits); my own stress code against the product's 1.1e-14; reactions at the held nodes 8.5e-11 / 9.7e-12 of the largest; sum of reactions equals minus the load to 10 digits. My brute-force weights equal the product's to 1.3e-15, and CalculiX's displacements obey my weights to 1.7e-10 / 9.0e-12. So CalculiX solved the same equations; the parity tests are not vacuous.
- Parity, same nodes held and none moved: CalculiX's equation count equals our number of unknowns in all four runs (1458, 1350 with a fixed base; 1482, 1380 with a clamp that cuts the joint). With the clamp CalculiX leaves 21 / 27 slave dofs out of the tie, exactly the slave dofs the clamp holds and exactly our 3 n - n_tied_dofs. Largest coordinate difference in the .frd 3.3e-8 m (its print precision); no gentiedmpc warning with a fixed base.
- Parity with a clamp that cuts the joint (faces x = 0 of both blocks): displacement 1.3e-10 / 2.4e-11, stress 5.1e-8. CalculiX's printed RF equals K u (6e-10 with our K and its u) and is not handed on across the tie: free slave dofs carry up to 0.75 of the largest reaction. RF minus load at the held nodes sums to (-427.31, 61.21, 133.09) N against a load of (422.73, -61.18, -130.68) N, and is 3.4 % / 3.9 % from our nodal reactions. After handing the forces at the tied slave dofs on with my own weights the nodal reactions agree to 1.4e-9 / 7.8e-12. This confirms the builder's correction about RF and the way the test computes reactions.
- Negative control on my deck: our side a against CalculiX side b 1.5e-2, side b against side a 1.5e-2, mortar against *TIE 1.4e-2 and 5.2e-3. The 1e-6 gate tells the right equations from wrong ones by four orders.
- Frequency and buckling, my own column (12 x 12 x 80 mm, 2x2x5 under 3x3x4, two materials, SciPy eigsh, frequencies read from the .dat with 7 digits): with a 4-point mass matrix the eight frequencies agree within 3.9e-7 (side a) and 1.4e-7 (side b), which is print precision; with the product's 15-point mass they differ by 1.8e-7 to 2.9e-4. One mesh without any tie shows the same: 4 points within 2.7e-7, 15 points 5.1e-7 to 3.0e-4. So the difference is the mass rule and not the tie, as the builder says. Three buckling factors agree within 5.3e-8 (a) and 9.0e-8 (b). CalculiX 2.24 honours *TIE in both steps.
- In-face band of CalculiX, my own overhang (upper block shifted along x): shift 1e-5 and 2e-5 m: we tie 56 of 63 nodes, CalculiX 63, displacement 6.4e-2 apart; shift 4e-5 and 1e-4 m: both tie 56, displacement 1.0e-9 apart, and the log prints 'in-face tolerance: 2.2313e-05'. POSITION TOLERANCE of 1e-7 and 1e-3 changes nothing at shift 1e-5 (63 tied, 6.4e-2). Confirms the builder's finding.
- Irregular meshes of my own (corner nodes moved by up to 22 % of a cell, 8 seeds, both sides, 1296 slave rows): my brute-force weights equal the product's to 2.9e-15 on all 16. CalculiX agrees to 5e-10 to 1e-9 in 11 cases; in 5 cases 1 or 2 rows differ (6 rows in all) and the displacement is 4.6e-5 to 2.3e-4 apart. Every row that differs lies within 0.305 % of the mean edge from an edge of a master facet; every row farther away than that agrees (13 rows inside 0.4 % agree as well). This supports, with independent weights, the cause the builder only inferred for the Gmsh runs.
- Curved, the builder's geometry with my own code (own ring mesh from a bent box, own pressure load on curved facets, own Lame form, own energy norm with a 125-point rule, own stress at points, own bypass): 2:3 side a, levels 1 / 2: bore 1.74e-3 / 2.99e-4, radial 6.28 % / 1.69 %, hoop 2.12 % / 0.58 %, energy 9.905e-3 / 2.917e-3; side b energy 9.592e-3 / 2.504e-3; 3:5 side a levels 1 / 2 / 4: energy 1.232e-2 / 3.795e-3 / 1.211e-3, bore 1.01e-3 / 1.54e-4 / 2.09e-5. All match the builder's numbers to the digits given. Jump of the radial stress at 4000 random places of the joint (found by angle and height, not by tie_pairing): 2.59 % / 0.95 % (2:3 a), 4.94 % / 1.78 % / 0.67 % (3:5 a), against the builder's 2.56 / 0.99 and 4.77 / 1.74 / 0.65 %.
- Curved, levels the builder did not use: level 3 at 2:3 gives energy 1.439e-3 (a) and 1.133e-3 (b), bore 1.0e-4, radial 0.79 %, jump 0.58 % / 0.28 %; level 3 at 3:5 a gives 1.937e-3. Orders between neighbouring levels: 2:3 a 1.76, 1.74; 2:3 b 1.94, 1.96; 3:5 a 1.70, 1.66, 1.63. The orders of neighbouring pairs agree within 0.04, so three levels are fine enough for an order to mean something. With the coarser side following it drifts down by about 0.03 per step towards the theory bound 1.5, which is the gate, so more levels would sit closer to the gate, not below it by theory.
- Curved, a geometry and ratios of my own (radii 15 / 24 / 40 mm, length 12 mm, 60 MPa, E 110 GPa, nu 0.31; ratio 3:4 around and 2:3 along, levels 1 to 4; and 5:7 around with 3:2 along, levels 1 to 3). 3:4 side a, levels 1 to 4: bore 1.36e-2, 2.47e-3, 8.6e-4, 3.96e-4; radial 24.7, 7.8, 3.8, 2.3 %; hoop 8.8, 2.9, 1.4, 0.8 %; jump 8.6, 3.2, 1.6, 1.0 %; energy 4.64e-2, 1.40e-2, 6.58e-3, 3.81e-3 (orders 1.73, 1.86, 1.90); side b nearly alike (orders 1.75, 1.87, 1.92). 5:7 side a, levels 1 to 3: bore 4.3e-3, 6.2e-4, 1.9e-4; radial 8.2, 2.3, 1.1 %; jump 10.2, 3.8, 2.0 %; orders 1.74, 1.88. All four gates hold from 10 / 7.5 degrees per element on; the coarsest levels miss, as the builder reports for his.
- One mesh without a tie on my geometry (4 around, 3 along, welded at the joint), levels 1 to 4: energy 4.72e-2, 1.41e-2, 6.57e-3, 3.77e-3, orders 1.75, 1.88, 1.93. The tied pair is within 1 % of it (3.81e-3 against 3.77e-3). On my meshes (one element through each wall) the order is that of the elements and says little about the tie; on the builder's meshes the tie's own term shows when the coarser side follows. The builder's test 'the tie adds little to the error of one mesh' is the stronger statement and I agree with it.
- Straight edges on my geometry, 3:4 side a: bore 1.39e-2 (level 2) and 3.2e-3 (level 4), hoop 9.4 % and 4.6 %, jump 11.8 % and 4.1 %: the bore gate is missed on the finest level, as the builder found. Default position tolerance past the check: level 1 tie_faces_apart, level 2 tie_partial_overlap, levels 4 and 6 build: the same picture as the builder's.
- Rigid motions of a free tied pair (my quarter rings, SciPy eigsh, lowest six eigenvalues over the seventh): translations 1e-17 to 1.5e-13; rotations with curved elements 4.6e-7 to 8.2e-7 (side a) and 3.8e-6 to 6.9e-6 (side b) at 15 / 11.25 degrees per element, 1.4e-8 to 2.5e-8 and 1.2e-7 to 2.2e-7 at 7.5 / 5.6 degrees; straight edges 1.2e-5 to 1.8e-4. The 1e-10 gate is missed by two to five orders, so keeping the refusal follows step 4 of the plan.
- The test-only switch: _check_flat is named only in src/fea/fem/ties.py (its definition and two calls in _plan_one, the first unconditional) and in the two new test files; no file under src names past_the_refusal or tie_curved_cases; src/fea/fem reads no environment variable; ties.py has no public name that sounds like a switch; EXTRA_OPTIONS has exactly tie_method, tie_dependent, tie_position_tolerance. Probe on curved rings with 13 environment variables set: 150 studies (static, modal, buckling, thermal_stress, nonlinear_static with nl_tie_ keys; both methods; auto, a, b; five tolerances) are all refused (tie_curved_interface, or tie_faces_apart at a tolerance of 1e-6; unsupported() answers thermal_tie_not_supported for thermal_stress); 22 studies with invented keys raise tie_option_invalid; straight-edged rings are refused too. After my own bypass was used on the same mesh object through plan_ties, the refusal was intact. The one leak I found is in the test helper (first finding): a storing entry point called while the check is off.
- The inside test of the builder's helper does move points today: 99, 36 and 0 points change their facet in the three cases, with weight changes 9.71e-6, 4.54e-7 and 0, matching the report; the test does not assert that (second finding).
- Tests: tests/fem and tests/nonlinear whole with -n 6: 1452 passed in 165 s, none skipped. tests/ccx/test_tie_parity_ccx.py: 50 passed in 19 s; with -m ccx 33 passed, 17 deselected. tests/fem/test_ties_curved.py alone: 38 passed in 155 s (slowest: shaft in hub 29.9 s, lap joint 20.9 s and 15.3 s). The printed measurements of the parity file match the builder's report line by line.
- Scratch scripts and CalculiX runs of this review are in a folder outside the repository (own_common.py, parity_own.py, freq_own.py, band_own.py, irregular_own.py, curved_own.py, switch_own.py, inside_probe.py, ast_same.py, runs\). Nothing in the repository was edited.

**What the repair did, for both reviewers** (its run of the tests: 1542 passed, 0 failed)

- (done) P7 should_fix: past_the_refusal leaks a tied curved joint through the module's store: Finding is right. The helper now empties ties._kept (under ties._kept_lock) when it opens and when it closes. The test asks the product before, builds with build_tied_constraints inside the block, and asserts that ties.unsupported still answers tie_curved_interface afterwards. The old helper, put back as a mutant, fails the test.
- (done) P7 should_fix: the inside-test measurement could pass while measuring nothing: Finding is right. The test keeps the count and asserts that points moved (none for 16/24 side b), that the change of the weights is at least 5e-6 (8/12 a) and 2e-7 (16/24 a), and that the points lie within 1e-4 of their facet after the reassignment. Existing upper bounds are unchanged.
- (done) P7 nit: curved gates asserted on the finest level only: The four gates are asserted on the middle level as well, and the coarsest level is pinned within 2 % (new table COARSEST).
- (done) P7 nit: IN_FACE_SHARE described as a rule CalculiX does not follow: The comment now says what the number is, that it is no fixed share of an edge on other meshes (figures of the reviewer), and that a mesh with stretched facets needs its own look. The test of the band reads 'in-face tolerance:' from the log where CalculiX prints it (when a node is left out) and compares it with the constant to 1e-6.
- (done) P7 nit: shaft-in-hub test not marked slow, one long docstring line: Marked slow; the docstring line is broken.
- (done) must_fix: transfer_defect called a bound and below the true error on some joints: Reproduced (0.925 on the reviewer's 12/16 joint, 6 of 80 shifted pads and 3 of 53 bent-edge joints below 1). The root cause is fixed (next item); afterwards the reported number is above the true one on all 236 joints scanned. That is a measurement and no proof, so the module text, the TieReport field and tie_report now call it an estimate and no bound, with the measured ranges. 'true <= reported <= 30 true' is now also tested on joints whose outlines cross facets.
- (done) should_fix: partly covered curved facets cut too coarsely, first order: Finding is right. A flat tile lies on its curved facet only at its corners, so an outline crossing it was put in the wrong place. New: _outline gives the outline of the other side (its rim, and edges where facets that are not parallel meet); _finer_at_outline cuts the crossed tiles of the dependent side in four, up to RIM_HALVINGS times, until they place the outline as well as the straight parts follow a curved edge. The covered shares now use the true area of the part a tile stands for (_tile_areas), because flat areas no longer cancel when only some tiles are cut. The error now falls about 15 times from 4 to 16 divisions (second order). Joints with straight edges are bit-identical to before. The accuracy statements in the module text and at CURVED_DIVISIONS and RIM_HALVINGS give the new numbers.
- (done) nit: 'passed worse' is not asserted in the bending test: The test asserts that every error with the coarser side following is at least 10 times that with the finer side, and pins the list to 1 % in place of 2 %.
- (done) nit: tie_pairing's cover_dependent is worse than the text says: Where an edge of the joint is curved, cover_dependent is now the plan's own cover; the text says right to 1e-4. The test asserts that it equals the plan's cover and compares it with the reference.
- (done) nit: hint of joint_basis_missing does not name mortar: The order of the two refusals and their codes stay as the plan has them. The hint names mortar weights first, and the sentence in collocation_weights says which kind is refused for which reason.
- (not done) nit: nl_tie_method = None written out is refused with another code: Nothing changed. The observation is right, but it is no one-line correction: tests/nonlinear/test_tie_study.py line 240 deliberately requires 'unknown tie method None' with tie_option_invalid for exactly this input, so the behaviour is a pinned choice. Nothing is tied by mistake.

**Measured by the repair**

- Reviewer's joint, pads 12/16 moved by (0.004, 0.0012), against his own reference at 64 to 512 chords and order 7 and 9: weights off 1.885e-4 -> 6.71e-5, true hand-over error 7.28e-5 -> 2.42e-5, reported/true 0.925 -> 2.78. Same joint with straight edges: 3e-15.
- Reviewer's scan of 80 shifted pads: reported below true 6 -> 0, lowest ratio 0.829 -> 1.34, largest weight error 7.65e-4 -> 1.51e-4.
- Reviewer's scan of bent inner edges, 53 joints: below true 3 -> 0, lowest ratio 0.416 -> 2.39. His worst joint: weights 3.21e-4 -> 3.55e-6, true error 5.36e-5 -> 1.04e-6.
- Fresh random scan of 103 joints (shift 0.05 to 3 % of the radius, bent inner edges mixed in): reported/true 1.17 to 19.4. Largest error of weights / cover: 8/12 1.76e-4 / 8.6e-5; 12/16 8.1e-5 / 3.9e-5; 16/24 4.3e-5 / 2.3e-5; 14/20 5.3e-5 / 5.0e-5; 24/40 3.6e-5 / 1.8e-5.
- Weight error at 4 / 8 / 16 / 32 divisions: 12/16 2.32e-4, 6.71e-5, 1.62e-5, 3.60e-6; 16/24 moved by 0.4 % 1.41e-4, 3.71e-5, 1.04e-5, 2.74e-6; 8/12 moved by 1.2 % 5.39e-4, 9.40e-5, 1.89e-5, 3.47e-6.
- Joints of the new gated tests, weights with / without the finer cutting: 16/24 by 0.004 a 3.8e-5 / 1.07e-4, b 1.5e-5 / 3.0e-5; by 0.012 a 2.7e-5 / 2.6e-4, b 1.5e-5 / 5.6e-5; 12/16 by 0.004 a 8.4e-5 / 2.6e-4, b 3.1e-5 / 8.1e-5; inner edges bent a 1.6e-5 / 5.1e-4. Reported/true on them: 2.2 to 8.7 (0.75 and 0.37 at the lowest without).
- Cover on pads 8/12 moved by 1.2 %, side a / b: 1.9e-5 / 7.7e-5 (with flat tile areas 2.2e-4 / 2.9e-4).
- Straight-edged joints: 75 builds (13 meshes, both methods, auto/a/b) bit-identical to the module before this repair in weights, areas, shifts, cover, pairing and reported defect.
- Cost with / without the finer cutting: rings 360/250 5.6 / 5.3 s, pads 120/160 moved by 0.1 % 2.8 / 2.5 s, pads 200/280 3.2 / 2.9 s of processor time. On coarse joints with strong crossing there are 1.7 to 2.8 times as many pieces.
- Inside test after the repair: 73, 34 and 0 points change their facet (reviewer 99, 36, 0 before it), largest distance outside 3.59e-3 -> 4.73e-5 and 6.01e-4 -> 1.27e-5, change of the weights 9.71e-6, 4.54e-7, 0.
- Mutants: no cutting along the outline, 10 of 10 selected tests fail; flat tile areas, 7 of 7 fail; helper that does not empty the store, its test fails.
- ruff clean on the six folders.

**Corrections to the as-built notes of packages 3 to 6**

- The as-built text says the reported hand-over error of a mortar tie was 'never below 1' times the true error and treats it as an upper limit. It was below (0.37 to 0.998) on joints whose outlines cross curved facets. After the repair it is above on all 236 joints measured, but it stays an estimate and no bound.
- The as-built accuracy (5.2e-5 at rims 8/12, 8.2e-6 from 16 edges on) holds only where the outlines lie on each other or one side is covered wholly. On faces moved against each other by up to 3 % of the radius it is now 1.8e-4 at 8/12 and 5e-5 at 16/24 (before the repair up to 7.7e-4 was measured).
- The fourth-power fall of the error with CURVED_DIVISIONS holds only where facets of the other side meet inside a curved facet. At a crossing outline it is the square, and was about first order before.
- CalculiX's in-face tolerance is no fixed share of a facet's edge; the number in the parity test belongs to one mesh.

**Not done by the repair**

- nl_tie_method = None written out: if the owner wants None to mean 'not given', change src/fea/nonlinear/study.py to 'plan.ties = tie_given.get(TIE_OPTION) is not None' and take the case ({TIE_OPTION: None}, 'unknown tie method None') out of tests/nonlinear/test_tie_study.py line 240.
- research/synthesis/stream-1-tie-design.md is not my file: its as-built section should take over the four corrections listed under plan_corrections.

**Notes for the owner**

- After the full run of 1542 tests one figure in the module docstring of ties.py was corrected (8e-5 to 9e-5). ruff and tests/fem/test_ties_weights.py (118 passed) were run again after that, the whole selection was not.
- No tolerance was widened. Two tests that existed in the last commit were tightened: the bending test (test_ties_static.py) and the pairing test on curved rims (test_ties_weights.py).
- Weights of flat joints with curved edges change slightly where the outlines cross facets, and their reported cover changes slightly on every curved facet. The refusal of curved faces is unchanged.
- The new cutting along the outline has been checked only by me, against the reviewer's reference and the one in tests/fem/tie_oracle.py; no second agent has read it.
- The untracked .cache/ folder in the repository is not from this repair. Scratch scripts are in a folder outside the repository

### Left open after package 7

- The two defects of the CalculiX path named above.
- Parity on real mesher meshes: recover the weights there to confirm or refute the in-face band as the cause.
- Whether *TIE ties temperature (wanted for the heat stream's parity test) was not checked.
- The carried-over points of the last batch that this one did not touch: the mesh hash on every call of the tie
  builder; nl_model naming a finite-strain model with large_deformation off; a public member of ScalarReduction for the
  heat of held nodes; the rigid-mode residual of the eigen solver with the emulated float64 factor; the path classifier
  on the flat buckled branch; no note when tie_dependent forces the coarser side to follow.
- Package 8 (the patch in the other streams' folders, the default switch, end-to-end studies and a verification case)
  is not started. It needs files of the two other streams and the decisions listed under 'Not settled'.

### Not yet checked by a second agent

- The repair of this batch, above all the new cutting of curved facets along the outline of the other side in
  src/fea/fem/ties.py (_cutting, _tile_areas, _outline, _finer_at_outline, _outline_error). Its author checked it
  against the reviewer's reference and the one in tests/fem/tie_oracle.py; after its full run of the tests one figure in
  the module text was corrected and only ruff and tests/fem/test_ties_weights.py were run again by it. The whole suite
  named at the top ran after that.
- The owner's four edits named at the top of this section.

Both were checked in the next batch; see 'The second look at the repair of package 7' in the last section, which corrects one statement of this section: after the repair the hand-over error is not above the true error on every joint; it was as low as 0.47 of it.

## As built: reactions through a `*TIE` of CalculiX, and the second look at the repair of package 7

Built on 2026-12-25 together with the load histories (research/synthesis/stream-1-load-history-design.md): one builder
for the two defects of the CalculiX path named in the section on package 7, one agent that could not edit for the
second look, the reviewer of that batch, and its repair. The whole suite then gave 10336 passed, 4 failed, 5 skipped and 1 expected failure (before the batch: 10157 passed and the same 4 failures, which are in another stream's folders and are fixed on its branch).

### Defect 1, fixed: reactions where a support holds nodes of a `*TIE`

- When a support holds a node on either side of a `*TIE`, the deck now also prints RF on both sides of the joint (node
  set `NTIED`), and `fea.ccx._reactions.tie_reaction` hands the tie forces of the dependent nodes to the nodes they
  follow. If no support holds a node of a joint, deck and reactions are as before (the reviewer compared the deck text
  by hash and the fields bit for bit on four such runs).
- The weights are CalculiX's own, recovered from the run: for every dependent node the candidates are the point
  straight below it and the nearby points on edges and corners of the facet (CalculiX's in-face band), and the one
  whose displacement matches the node's printed displacement is taken. Plain collocation weights are not enough there:
  they leave 8.6e-5 to 1.1e-3 of the load unexplained on irregular meshes.
- Measured, 2:3 and 3:5 blocks, both sides, three supports (12 cases): force left over at most 5.0e-10 of the load,
  moment at most 1.8e-10 (gates 1e-8); nodal reactions against the in-house tie at most 2.7e-9 (gate 1e-6). Before the
  fix the clamp case lost 2.7e-2 of the load.
- Also measured: oblique sliding planes, a node that follows a node that follows, large deformation, plasticity, a
  quasi-static history with 20 results, eight irregular meshes, and reactions read from the .frd file only
  (3.8e-7, test limit 1e-4).
- The reviewer's own case (clamp across the joint, load 300/-120/500 N): force and moment left over 2.27e-2 and
  7.4e-3 before, 6.8e-13 and 6.4e-13 after; with a clamp on the lower block only 0.571 before and 1.0e-9 after.
  Displacements are bit for bit the same before and after.
- A new check `tie_reactions` appears only when reactions pass through a tie: the force left at joint nodes that no
  support holds, plus the tie forces that no recovered equation explains.
- The limit of `force_balance` for a `nonlinear_static` or `quasi_static` study with nothing nonlinear in it went
  from 5e-3 to 1e-6, because CalculiX solves it without iterations. Truly nonlinear studies keep 5e-3, so
  `force_balance` alone would still pass an imbalance of 1e-3 there.
- In dynamic studies the inertia of the following nodes is not separated out; a note says so.

Corrections to the section on package 7:

- That section says no check flagged the imbalance of the clamped example. `force_balance` did fail it (2.7e-2 against
  5e-3). What went unflagged was the sliding-plane case (9.0e-4 and 1.5e-3).
- Nodal agreement of 1e-6 with the in-house tie cannot hold at joint nodes held along an oblique plane (7.9e-3
  measured): both sides are held in the same plane, so how they share that force is not determined. Displacements,
  the sum and all nodes away from the joint agree within 1e-6 and are asserted; the joint nodes have a loose bound.
- The moment gate of 1e-8 holds on structured meshes. Where CalculiX ties a node to a point beside it, its own answer
  carries a couple of up to 8.0e-6; that one test uses 1e-5 and says why.
- The in-face band was only inferred as the cause of the missed parity on mesher meshes. The recovered equations now
  explain every node of the four Gmsh cases measured, with 1 or 2 nodes on an edge in three of them.

### Defect 2, not fixed: a bonded joint with a small gap

The card `*TIE` is still written without ADJUST=NO. Measured through the product:

- Gap 1e-8 m: stays a tie. Gap 1e-6 m and 1e-5 m: CalculiX moves the nodes, the tie is refused as a mesh mismatch and
  the study is run again as tied contact. That second run pulls the gap shut, so its answer is dominated by closing
  the gap: with a clamp across the joint the largest stress is 14 and 138 times that of the in-house tie (the
  reviewer's own blocks: 9.2 and 89 times), and `force_balance` passes.
- With ADJUST=NO patched into the deck: displacement at most 1.1e-9, nodal reaction 3.5e-9, stress 2.6e-7 from the
  in-house tie, in one run in place of two.
- Without any gap, ordinary mesher meshes often trigger the same second run (3 of 4 Gmsh joints, 6 of 16 irregular
  joints), because CalculiX moves one or two nodes onto an edge.

What was done: when the default tie is run again as a stiff contact and the gap between the sides is above round-off
(1e-9 of the size of the part), the result carries the new check `bonded_gap_closed` with status warn, with the gap
and the largest displacement. It stays silent when the second run was caused only by nodes moved along the face.
Two tests run a deck patched with ADJUST=NO and say so in their names; they show what the product would give.

Why the card was not changed: six existing tests pin the old card text or the second run
(`test_bonded_is_a_tie_by_default_and_tied_contact_on_request`, `test_several_contacts_are_numbered_in_study_order`,
`test_bonded_blocks_transmit_tension`, `test_a_default_tie_that_moved_nodes_is_run_again_as_a_stiff_contact_and_the_result_says_so`,
`test_a_tie_that_was_asked_for_by_name_is_not_replaced`, `test_a_tie_that_moved_nodes_names_tied_contact_which_works_there`),
and the agents were told to change no existing test. The change is one line in `contact_cards` of
`src/fea/ccx/contact.py` plus those six tests and the fixture `nothing_moves`. It is the first item of the next batch
of this stream.

Seen and not changed: at a gap of 1e-4 m CalculiX's default position tolerance (none is written on the card) ties
few or no nodes while the in-house default still ties them. With a fixed base the displacement is then 1e15 times
the in-house one and `force_balance` is only a note. Writing the in-house tolerance on the card, or checking that the
joint carries force, would close that.

### The second look at the repair of package 7

An agent that could not edit compared commit 468798f with the one before it, with a reference of its own for curved
joints (the reference triangle halved along the true edges of the other side, checked against a polar integral).

- Straight edges: 688 cases, 0 differ between the commits in weights, areas, shifts, cover, pairing, hand-over error
  and notes (638 built, 50 refused alike).
- Curved joints, 260 built out of 320 made. Largest weight error after and before the repair: moved round faces
  1.4e-4 and 9.4e-4; round on square 1.7e-5 and 2.4e-4; bent squares 4.7e-5 and 1.2e-3; one side bent under a
  straight outline 4.8e-5 and 1.8e-3; concentric 1.0e-4 and 6.1e-4; tangent 1.0e-4 and 8.1e-4. On no joint was the
  new error more than 1.5 times the old one. The stated accuracy by rim size holds, and so does the second order
  (median 1.96 to 2.59, lowest single joint 1.13).
- Row sums within 8.9e-16 of 1 and a linear field within 7.2e-13 on all 260 joints.
- The two tests tightened by the repair fail when the weights are changed by one percent.
- The owner's four edits of that section: 93 passed, 0 failed, 0 skipped. The removed skips hid nothing.

Findings (one should-fix, three nits) and what the repair did:

1. The reported hand-over error (`transfer_defect`) is not always above the true error. In the scan that was not
   aimed at low cases the lowest ratio was 1.03, but a search around three low cases found 17 of 180 joints below 1,
   down to 0.47 (absolute sizes 3e-6 to 6e-6). The repository's own oracle gives the same ratios. The texts in
   `ties.py` now say the number is no bound and ranges from 0.47 to 31 times the true error. A safer number (also
   comparing with a quarter of the divisions) was tried and not taken: it reached 166 times the true error.
   The assertion `true <= reported` in `tests/fem/tie_cases.py` holds for the joints chosen there, not in general.
2. (nit, done) The covered shares are right to 2e-4, not 1e-4. The weights do not use them.
3. (nit, done) NumPy warnings before a folded facet is refused are gone; the refusal is unchanged.
4. (nit, not done) `_outline_error` works out frames and misses for every tile before it knows which tiles an outline
   comes near: on 7200 facets that are all curved the peak memory went from 1094 MB to 1901 MB and the plan from
   11.9 s to about 17.8 s. The change: `every, back = np.unique(tile, return_inverse=True)`, work on `g1[every]` and
   `g2[every]`, index the result with `[back]`.

### Left open after this batch

- ADJUST=NO on the card with its six tests (above), and the position tolerance at larger gaps.
- The moment gate of the patched-deck test: compute the couple as the sum of each tie force crossed with the offset
  of its node from its point, and assert the moment against it at 1e-8.
- The memory of `_outline_error` (above).
- For the owner of `src/fea/studies/gates.py`: add `"tie_reactions": "Reactions through a tie"` to `CHECK_TITLES`;
  without it the card shows "Tie reactions".
- `force_balance` judges forces only; the moment is checked in the new tests, not by the product.

### Not yet checked by a second agent

The repair of this batch on the CalculiX path: the check `bonded_gap_closed` and `fea.ccx.solve.BONDED_GAP_FLOOR`.
After its full run of tests/fem, tests/nonlinear and tests/ccx (2354 passed) its author changed two words in the
message of that check and ran three test files again (71 passed). The whole suite named at the top ran after that.

## As built: `ADJUST=NO` on the `*TIE` card, and one position tolerance for both engines

Built on 2026-12-25 beside the frictionless contact (research/synthesis/stream-1-contact-design.md) by one builder, checked by
the reviewer of that batch on blocks of its own, and touched once more by its repair. This closes the defect left open in the
section above: a default tie across a small gap moved nodes, failed with `frd_mesh_mismatch` and was run again as a stiff
contact that pulled the gap shut.

Whole suite after this batch: 10612 passed, 5 failed, 5 skipped, 1 xfailed in 589 s (10336 passed before this batch). Four failures are the old ones in the platform stream's folders (two in tests/core/test_units_one_number.py, tests/interfaces/test_cli_fields.py, tests/interfaces/test_engine_stop.py), fixed on that stream's branch. The fifth is one case of tests/commands/test_mesh_jobs.py in which the fTetWild process crashed (access violation); it passed alone in two of three runs, and this batch touched no code of the mesher.

### What the CalculiX path does now

- Every `*TIE` card carries `ADJUST=NO`. A bonded joint across a gap is tied across the gap in one run, as the in-house tie
  does. Removed from `src/fea/ccx/solve.py`: the automatic second run, `_tie_advice`, `_bonded_as_contact`,
  `_say_bonded_as_contact`, the constants `MESH_MISMATCH`, `BONDED_METHOD_KEY` and `BONDED_AS_CONTACT`, and
  `provenance.bonded_run_again`. Tied contact is still there by name (`ccx_contact_bonded_method = "tied_contact"`), and
  the check `bonded_gap_closed` belongs to that case only; it now finds gaps up to two facet widths.
- `POSITION TOLERANCE` is written on every card (`fea.ccx.contact.tie_tolerance`): `ccx_contact_tie_position_tolerance`,
  else `nl_tie_position_tolerance`, else 2.5 % of the edge length of the dependent side, taken from the functions of
  `fea.fem.ties` with the in-house round-off slack. Without the slack CalculiX left a gap of exactly the tolerance open
  (0 of 49 nodes tied).
- A joint with no node in reach is refused before the run with `contact_gap`; the in-house engine refuses the same joint with
  `tie_faces_apart`. New check `tied_nodes`: it fails when CalculiX leaves out a node that lies within the tolerance (read
  from its log), and warns when part of the joint has a wider gap and neither engine ties it.
- The same tolerance is not enough for both engines to tie the same nodes: CalculiX has a separate tolerance in the plane of
  the face and ties nodes just outside the outline of the other side. On a joint of the mesher one such node changed the
  displacement by 23 %. Where such a node exists the card names the nodes to tie (`*SURFACE, TYPE=NODE`) in place of the
  faces.
- CalculiX's own default tolerance, measured on a raw deck with a gap of 1e-4 m: 3.7e-5 m where 2.5 % of the edge is
  1.79e-4 m. No node was tied, the displacement was 8e8 m, and the run ended without an error. The 2.5 % is therefore this
  project's rule and not CalculiX's default; the comment in `src/fea/fem/ties.py` that said otherwise is corrected.

### Measured

- Product against the in-house tie, blocks 2:3 and 3:5, both sides, two sets of supports, gaps 0 to 1e-4 m (40 joints):
  displacement 1.4e-11 to 2.3e-9, nodal reaction 6.6e-12 to 3.6e-9, stress 1.2e-7 to 2.6e-7; gate 1e-6. The reviewer, on its
  own blocks under a load with shear (8 joints): 1.5e-9, 1.7e-10 and 3.1e-7 at most.
- Joints of the mesher (box on box and boss on plate, both sides; pad on pad, side b), gaps 0 and 1e-5 m: displacement
  4.1e-10 to 2.4e-9, stress 8.5e-8 to 4.6e-7; gate 1e-6, same node numbers tied.
- Moment across a gap of 1e-4 m: 1.3e-3 plain, and 1.1e-10 against the couple of the tie worked out from CalculiX's own
  weights; gate 1e-8 (it was 1e-5 on the plain moment).
- Tied contact by name on the same joints gives a largest stress 13.9 times that of the tie at a gap of 1e-6 m, 138 times at
  1e-5 m and 5.6e4 times at 1e-3 m, while its force balance passes. `bonded_gap_closed` warns with the right gap each time.

### What changes for existing studies

- A bonded joint with a small gap is tied across the gap in one run. Before, the gap was pulled shut by a stiff contact,
  with stresses that came from no load.
- A bonded joint without a gap can change where nodes lie just beside the outline of the other side: CalculiX no longer
  ties them. On two parts of the mesher that moved the displacement by 10 to 23 %, to the in-house answer.
- A bonded joint wider than 2.5 % of the element edge is refused unless a larger tolerance is set. Before, CalculiX applied
  its own default there and could finish with two loose bodies.

### Left open

- Even with the same nodes tied the engines do not agree to 1e-6 on every mesh: CalculiX puts a tied node that lies near an
  edge of a facet onto that edge. Measured up to 6.6e-4 in displacement and 5.9e-3 in stress on six of sixteen irregular
  joints; no card option for it was found. Those joints are judged by the balance and by CalculiX's own weights, and pad on
  pad (side a) and the two boxes are left out of the parity test in place of getting a wider gate.
- The refusal uses the existing code `contact_gap` (an `InputError`), not a new `NotSupportedError`.
- Titles for the checks `tied_nodes`, `tie_reactions` and `bonded_gap_closed` belong in `CHECK_TITLES` of
  `src/fea/studies/gates.py`, another stream's file.
- The time of planning was measured (0.9 s for 106,010 nodes) before the last change, which adds a search when some
  dependent nodes are not tied; that addition was not timed.
