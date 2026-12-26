"""Heat and thermal stress across a tie between meshes that do not match, against closed forms.

First the thermal stress of tied blocks whose temperatures are given. Then the two pieces that a heat solver needs to
cross a joint, on steady conduction: ``ScalarReduction`` for a tie (no jump of the temperature) and ``joint_conductance``
for a joint that conducts (a jump of flux / conductance).
"""

import dataclasses

import numpy as np
import pytest
import tie_cases as tc
import tie_thermal_cases as heat

from fea.core.errors import NotSupportedError
from fea.core.materials import Material
from fea.core.study import Displacement, Frictionless
from fea.fem import ties
from fea.fem.constraints import Constraints
from fea.fem.mpc import ScalarReduction, TiedConstraints, joint_conductance
from fea.fem.thermal import assemble_capacity, assemble_conductivity, convection_terms, flux_vector

EXACT = 1e-10  # the gate of every closed form here
E, ALPHA, RISE = 200e9, 12e-6, 80.0
STEEL = heat.solid(E, ALPHA)
COARSE_FINE = pytest.mark.parametrize("cells", [((2, 2, 1), (3, 3, 1)), ((3, 3, 1), (5, 5, 1))], ids=["2:3", "3:5"])
DEPENDENT = pytest.mark.parametrize("dependent", ["a", "b"])


def rollers(*faces):
    return Frictionless(faces=tc.faces(*faces))


def side_rollers(n_bodies=2):
    """Sliding supports on x = 0 and y = 0 of every block: the other two sides stay free."""
    return rollers(*[6 * k + face for k in range(n_bodies) for face in (heat.X_LOW, heat.Y_LOW)])


def thermal_study(supports, **extra):
    return tc.tie_study(supports=supports, study_type="thermal_stress", extra=extra)


# ------------------------------------------------------------------------- thermal stress, temperatures given
@COARSE_FINE
@DEPENDENT
@pytest.mark.parametrize("method, gap", [("mortar", 0.0), ("mortar", 5e-5), ("collocation", 0.0)])
def test_tied_blocks_expand_freely_without_stress(cells, dependent, method, gap):
    heights = (0.01, 0.015)
    mesh = heat.stack(cells, heights, gap)
    study = thermal_study([side_rollers(), rollers(heat.Z_LOW)], tie_dependent=dependent, tie_method=method)
    s = heat.thermal_stress(mesh, study, {1: STEEL, 2: STEEL}, np.full(mesh.n_nodes, RISE))
    assert isinstance(s.constraints, TiedConstraints) and s.constraints.n_tied_dofs > 0
    assert np.abs(s.stress).max() <= EXACT * E * ALPHA * RISE
    want = ALPHA * RISE * mesh.nodes
    want[heat.body_nodes(mesh, 2), 2] -= ALPHA * RISE * gap  # an open gap has no material that could expand
    assert np.abs(s.displacement - want).max() <= EXACT * ALPHA * RISE * heat.SIDE
    assert np.abs(s.tie_forces).max() <= EXACT * E * ALPHA * RISE * heat.SIDE**2


@pytest.mark.parametrize("points", [4, 15])
@COARSE_FINE
@DEPENDENT
def test_a_linear_temperature_bends_free_tied_blocks_without_stress(cells, dependent, points):
    """A temperature linear in x, y and z strains a free body without stress, into a shape of degree 2:
    ``u = alpha (T x - g |x|^2 / 2)`` with the gradient ``g``. Only the six rigid-body motions are held, at three nodes
    of the lower block. The tie has to pass a shape that is not linear, and each element its own temperatures."""
    side = heat.SIDE
    base = heat.stack(cells, (0.01, 0.015))
    gradient = RISE / side * np.array([0.6, -0.3, 0.8])

    def shape(x):
        x = np.asarray(x)
        return ALPHA * ((RISE + x @ gradient)[..., None] * x - 0.5 * (x * x).sum(axis=-1)[..., None] * gradient)

    corners = {101: (0.0, 0.0, 0.0), 102: (side, 0.0, 0.0), 103: (0.0, side, 0.0)}
    mesh = heat.with_points(base, corners)
    at = {face: shape(x) for face, x in corners.items()}
    supports = [Displacement(faces=tc.faces(101), ux=0.0, uy=0.0, uz=0.0),
                Displacement(faces=tc.faces(102), uy=at[102][1], uz=at[102][2]),
                Displacement(faces=tc.faces(103), uz=at[103][2])]
    delta_t = RISE + mesh.nodes @ gradient
    s = heat.thermal_stress(mesh, thermal_study(supports, tie_dependent=dependent), {1: STEEL, 2: STEEL}, delta_t, points)
    want = shape(mesh.nodes)
    assert np.abs(s.stress).max() <= EXACT * E * ALPHA * np.abs(delta_t).max()
    assert np.abs(s.displacement - want).max() <= EXACT * np.abs(want).max()


@COARSE_FINE
@DEPENDENT
def test_tied_blocks_held_between_two_faces(cells, dependent):
    mesh = heat.stack(cells, (0.01, 0.015))
    study = thermal_study([side_rollers(), rollers(heat.Z_LOW, 6 + heat.Z_HIGH)], tie_dependent=dependent)
    s = heat.thermal_stress(mesh, study, {1: STEEL, 2: STEEL}, np.full(mesh.n_nodes, RISE))
    size = E * ALPHA * RISE
    want = np.array([0.0, 0.0, -size, 0.0, 0.0, 0.0])
    assert np.abs(s.stress - want).max() <= EXACT * size
    # the joint carries the same force: it pushes the lower block down and the upper block up
    push = size * heat.SIDE**2
    assert np.abs(s.tie_forces - [[0.0, 0.0, -push if dependent == "a" else push]]).max() <= EXACT * push
    bottom, top = mesh.face_nodes(heat.Z_LOW), mesh.face_nodes(6 + heat.Z_HIGH)
    assert abs(s.reactions[bottom, 2].sum() - push) <= EXACT * push and abs(s.reactions[top, 2].sum() + push) <= EXACT * push


@COARSE_FINE
@DEPENDENT
@pytest.mark.parametrize("alphas, rises", [((ALPHA, ALPHA), (RISE, RISE)), ((ALPHA, 2.0 * ALPHA), (RISE, 0.5 * RISE))],
                         ids=["one temperature", "a jump at the joint"])
def test_two_materials_held_between_two_faces(cells, dependent, alphas, rises):
    """Two springs in a row that want to grow by ``alpha dT`` of their height. In the second case the temperature jumps at
    the joint, as where it conducts badly, and the free expansion is the same on both sides: a tie joins the
    displacements and leaves the given temperatures of each side as they are."""
    heights, moduli = (0.01, 0.015), (200e9, 70e9)
    mesh = heat.stack(cells, heights)
    materials = {body: heat.solid(modulus, alpha, poisson=0.0) for body, modulus, alpha in zip((1, 2), moduli, alphas, strict=True)}
    delta_t = np.empty(mesh.n_nodes)
    for body, rise in zip((1, 2), rises, strict=True):
        delta_t[heat.body_nodes(mesh, body)] = rise
    study = thermal_study([side_rollers(), rollers(heat.Z_LOW, 6 + heat.Z_HIGH)], tie_dependent=dependent)
    s = heat.thermal_stress(mesh, study, materials, delta_t)
    szz = -ALPHA * RISE * sum(heights) / (heights[0] / moduli[0] + heights[1] / moduli[1])
    assert np.abs(s.stress - np.array([0.0, 0.0, szz, 0.0, 0.0, 0.0])).max() <= EXACT * abs(szz)
    joint = np.r_[mesh.face_nodes(heat.Z_HIGH), mesh.face_nodes(6 + heat.Z_LOW)]
    rise = heights[0] * (ALPHA * RISE + szz / moduli[0])
    assert np.abs(s.displacement[joint, 2] - rise).max() <= EXACT * ALPHA * RISE * sum(heights)


def test_temperatures_that_are_solved_for_do_not_cross_a_tie():
    mesh = heat.stack([(2, 2, 1), (3, 3, 1)], (0.01, 0.01))
    supports = [side_rollers(), rollers(heat.Z_LOW)]
    stress, thermal = thermal_study(supports), tc.tie_study(study_type="thermal")
    for study, given in ((thermal, False), (thermal, True), (stress, False)):
        problem = ties.unsupported(study, mesh, given_temperature=given)
        assert problem.code == "thermal_tie_not_supported" and problem.kind is NotSupportedError
        assert "one mesh" in problem.hint and problem.details == {"contact": 0}
    with pytest.raises(NotSupportedError) as caught:
        ties.build_tied_constraints(mesh, thermal)
    assert caught.value.code == "thermal_tie_not_supported" and caught.value.hint
    # temperatures that are given, by the caller or by another result, need no heat to cross the joint
    assert ties.unsupported(stress, mesh, given_temperature=True) is None
    assert ties.unsupported(stress.model_copy(update={"temperature_from": "r1"}), mesh) is None
    # without a contact there is nothing to refuse, and the supports come back as they are
    plain = stress.model_copy(update={"contacts": []})
    assert ties.unsupported(plain, mesh) is None
    assert type(ties.build_tied_constraints(mesh, plain, require_restraint=False)) is Constraints


def test_a_tie_beside_a_sliding_contact_and_a_temperature():
    """Three blocks, one joint tied and one that slides, in either order. Without a caller for the sliding contact that one is refused; with one the
    tie is judged as if it stood alone, under its own number, and a sliding contact alone is nothing that a tie builder refuses."""
    mesh = heat.stack([(2, 2, 1), (3, 3, 1), (2, 2, 1)], (0.01, 0.01, 0.01))
    joints = [((heat.Z_HIGH,), (6 + heat.Z_LOW,)), ((6 + heat.Z_HIGH,), (12 + heat.Z_LOW,))]
    supports = [side_rollers(3), rollers(heat.Z_LOW, 12 + heat.Z_HIGH)]
    for tied in (0, 1):
        contacts = [tc.bonded(*joint).model_copy(update={} if k == tied else {"kind": "frictionless"}) for k, joint in enumerate(joints)]
        for kind in ("thermal", "thermal_stress"):
            study = tc.tie_study(contacts, bodies=(1, 2, 3), supports=supports, study_type=kind)
            problem = ties.unsupported(study, mesh)
            assert problem.code == "contact_not_supported" and problem.details == {"contact": 1 - tied}
            problem = ties.unsupported(study, mesh, sliding_elsewhere=True)
            assert problem.code == "thermal_tie_not_supported" and problem.kind is NotSupportedError and problem.details == {"contact": tied}
            smooth = study.model_copy(update={"contacts": [contacts[1 - tied]]})
            assert ties.unsupported(smooth, mesh, sliding_elsewhere=True) is None and ties.unsupported(smooth, mesh).code == "contact_not_supported"
        assert ties.unsupported(study, mesh, given_temperature=True, sliding_elsewhere=True) is None
        # what may run runs: heated blocks of which the tied pair grows as one piece from the wall it stands on, and the third one from the other wall
        constraints = ties.build_tied_constraints(mesh, study, require_restraint=False, sliding_elsewhere=True)
        assert isinstance(constraints, TiedConstraints) and len(constraints.ties) == 1
        pair = study.model_copy(update={"contacts": [contacts[tied]]})
        s = heat.thermal_stress(mesh, pair, {body: STEEL for body in (1, 2, 3)}, np.full(mesh.n_nodes, RISE))
        want = ALPHA * RISE * mesh.nodes
        above = np.concatenate([heat.body_nodes(mesh, body) for body in ((3,) if tied == 0 else (2, 3))])
        want[above, 2] -= ALPHA * RISE * 0.03
        assert np.abs(s.stress).max() <= EXACT * E * ALPHA * RISE and np.abs(s.displacement - want).max() <= EXACT * ALPHA * RISE * 0.03


# ------------------------------------------------------------------------------------- conduction across a tie
HOT, COLD = 400.0, 300.0
HEIGHTS = (0.01, 0.015)
ONE_K, TWO_K = {1: 45.0, 2: 45.0}, {1: 45.0, 2: 160.0}
AREA = heat.SIDE**2


def in_a_row(mesh, k, h=np.inf):
    """Flux up through the two blocks between ``HOT`` below and ``COLD`` above with the conductance ``h`` between them, the
    temperature at every node, and the held nodes with their values."""
    q = (HOT - COLD) / (HEIGHTS[0] / k[1] + 1.0 / h + HEIGHTS[1] / k[2])
    z = mesh.nodes[:, 2]
    want = HOT - q * z / k[1]
    upper = heat.body_nodes(mesh, 2)
    want[upper] = COLD + q * (sum(HEIGHTS) - z[upper]) / k[2]
    fixed = np.r_[mesh.face_nodes(heat.Z_LOW), mesh.face_nodes(6 + heat.Z_HIGH)]
    return q, want, fixed, want[fixed]


def assert_uniform_flux(mesh, k, A, T, q):
    assert np.abs(heat.flux(mesh, k, T) - [0.0, 0.0, q]).max() <= EXACT * q
    rest = A @ T  # W that the held faces put in
    assert abs(rest[mesh.face_nodes(heat.Z_LOW)].sum() / (q * AREA) - 1.0) <= EXACT
    assert abs(rest[mesh.face_nodes(6 + heat.Z_HIGH)].sum() / (q * AREA) + 1.0) <= EXACT


def test_the_conductivity_matrix_of_these_tests_is_the_one_of_the_heat_solver():
    mesh = heat.stack([(2, 2, 1), (3, 3, 1)], HEIGHTS)
    materials = {body: Material(name="block", youngs_modulus=E, poisson_ratio=0.3, density=7800.0, conductivity=k)
                 for body, k in TWO_K.items()}
    A = heat.conductivity_matrix(mesh, TWO_K)
    assert abs(A - assemble_conductivity(mesh, materials)).max() <= 1e-13 * abs(A).max()


@COARSE_FINE
@DEPENDENT
@pytest.mark.parametrize("k", [ONE_K, TWO_K], ids=["one material", "two materials"])
def test_heat_crosses_a_tie_as_one_piece(cells, dependent, k):
    mesh = heat.stack(cells, HEIGHTS)
    _, relation, _ = tc.build_tie(mesh, tie_dependent=dependent)
    q, want, fixed, values = in_a_row(mesh, k)
    A = heat.conductivity_matrix(mesh, k)
    reduction = ScalarReduction(relation, fixed, values)
    assert np.array_equal(reduction.dependent, np.sort(relation.dependent))
    T = heat.solve_reduced(reduction, A, np.zeros(mesh.n_nodes))
    assert np.abs(T - want).max() <= EXACT * (HOT - COLD)
    assert_uniform_flux(mesh, k, A, T, q)


@COARSE_FINE
def test_collocation_does_not_pass_a_uniform_flux(cells):
    """What the exact results above are worth: the same case tied node by node, as CalculiX ``*TIE`` does."""
    mesh = heat.stack(cells, HEIGHTS)
    _, relation, _ = tc.build_tie(mesh, tie_method="collocation")
    q, _, fixed, values = in_a_row(mesh, ONE_K)
    T = heat.solve_reduced(ScalarReduction(relation, fixed, values), heat.conductivity_matrix(mesh, ONE_K), np.zeros(mesh.n_nodes))
    assert np.abs(heat.flux(mesh, ONE_K, T) - [0.0, 0.0, q]).max() > 1e-2 * q


def outline_held(cells, dependent, gradient):
    """Every outside face held at a temperature with the given gradient, so that on the outline of the joint nodes of both
    sides are held, those that follow and those that are followed: the errors of the temperatures over their range."""
    mesh = heat.stack(cells, HEIGHTS)
    _, relation, _ = tc.build_tie(mesh, tie_dependent=dependent)
    want = 300.0 + mesh.nodes @ np.asarray(gradient)
    joint = (heat.Z_HIGH, 6 + heat.Z_LOW)
    fixed = mesh.face_nodes([int(face) for face in mesh.face_ids() if face not in joint])
    reduction = ScalarReduction(relation, fixed, want[fixed])
    assert np.isin(relation.masters, fixed).any() and 0 < reduction.dependent.size < relation.n_dependent
    T = heat.solve_reduced(reduction, heat.conductivity_matrix(mesh, ONE_K), np.zeros(mesh.n_nodes))
    return (T - want) / np.ptp(want)


@COARSE_FINE
@DEPENDENT
def test_held_temperatures_on_the_outline_of_a_tie(cells, dependent):
    """Heat that flows along the joint: a held value wins over the tie and the linear field stays exact."""
    assert np.abs(outline_held(cells, dependent, (2000.0, -1500.0, 0.0))).max() <= EXACT


@DEPENDENT
def test_heat_through_a_tie_with_a_held_outline_converges(dependent):
    """Heat that flows through the joint is not exact there: the row of a held node is gone, so the support takes the heat
    the node would have handed on. The error sits beside the outline and falls with the mesh. Measured root mean square,
    side a and b: 3.2e-3 and 7.1e-5, on half the element size 9.5e-4 and 2.1e-5."""
    coarse, fine = (np.sqrt(np.mean(outline_held([(2 * m, 2 * m, m), (3 * m, 3 * m, m)], dependent, (0.0, 0.0, 3000.0)) ** 2))
                    for m in (1, 2))
    assert EXACT < fine < 0.5 * coarse < 2.5e-3


@pytest.mark.parametrize("dependent, top", [("a", None), ("b", 8.9e-4)])
def test_a_tied_temperature_can_lie_outside_the_temperatures_it_follows(dependent, top):
    """About 40 percent of mortar weights are negative, so a tied temperature is no mean of its neighbours. One side face
    of the lower block is held at 1 and its bottom at 0: next to the hot face the tie goes above 1."""
    mesh = heat.stack([(3, 3, 1), (5, 5, 1)], HEIGHTS)
    _, relation, _ = tc.build_tie(mesh, tie_dependent=dependent)
    assert 0.35 < np.mean(relation.weights.data < 0.0) < 0.5
    hot = mesh.face_nodes(heat.X_LOW)
    cold = np.setdiff1d(mesh.face_nodes(heat.Z_LOW), hot)
    reduction = ScalarReduction(relation, np.r_[hot, cold], np.r_[np.ones(hot.size), np.zeros(cold.size)])
    T = heat.solve_reduced(reduction, heat.conductivity_matrix(mesh, ONE_K), np.zeros(mesh.n_nodes))
    over = T[reduction.dependent].max() - 1.0
    print(f"side {dependent} follows: largest tied temperature above the hottest held one by {over:.3e} of the range")
    assert T.min() >= -EXACT and (over < 0.0 if top is None else 0.9 * top < over < 1.1 * top)


def test_the_facets_of_a_tie_are_no_outside_surface():
    """What a film or radiation has to leave out: the covered share of the facets of both sides, from the pairing."""
    mesh = tc.small_on_big()  # the big face is covered over a quarter
    pairing = ties.tie_pairing(mesh, ties.plan_ties(mesh, tc.tie_study())[0])
    covered = np.zeros(mesh.n_tris)
    covered[pairing.tris_dependent], covered[pairing.tris_independent] = pairing.cover_dependent, pairing.cover_independent
    area = mesh.tri_areas_normals()[0]
    big, small = mesh.face_tris([tc.LOWER_TOP]), mesh.face_tris([tc.UPPER_BOTTOM])
    assert abs((area * covered)[big].sum() - 0.01**2) <= 1e-12 * 0.01**2 and np.abs(covered[small] - 1.0).max() <= 1e-12
    assert np.flatnonzero(covered).size == small.size + np.count_nonzero(covered[big])


@DEPENDENT
def test_one_time_step_with_a_film_and_the_heat_of_a_held_face_that_cuts_the_joint(dependent):
    """The order of calls a heat solver makes, with its own matrices: conductivity, film, heat capacity over a time step, a
    flux, and held nodes on both sides of the joint. Against a dense solve with a multiplier for every held and every
    tied node; the multipliers of the held nodes are the heat they put in."""
    mesh = heat.stack([(2, 2, 1), (3, 3, 1)], HEIGHTS)
    n = mesh.n_nodes
    _, relation, _ = tc.build_tie(mesh, tie_dependent=dependent)
    materials = {body: Material(name="block", youngs_modulus=E, poisson_ratio=0.3, density=7800.0, conductivity=k, specific_heat=460.0)
                 for body, k in TWO_K.items()}
    film, film_load = convection_terms(mesh, [6 + heat.Z_HIGH], 5000.0, COLD)
    stored = assemble_capacity(mesh, materials) / 0.05
    A = assemble_conductivity(mesh, materials) + film + stored
    b = film_load + flux_vector(mesh, [heat.X_HIGH], 2e5) + stored @ np.full(n, 320.0)
    fixed = mesh.face_nodes([heat.X_LOW, 6 + heat.X_LOW])
    values = HOT + 1000.0 * mesh.nodes[fixed, 1]
    reduction = ScalarReduction(relation, fixed, values)
    T = heat.solve_reduced(reduction, A, b)
    want, put_in = heat.multiplier_solve(relation, fixed, values, A, b)
    assert np.abs(T - want).max() <= EXACT * np.ptp(want)
    given = heat.held_heat(relation, reduction, A, b, T)
    assert np.abs(given - put_in).max() <= EXACT * np.abs(put_in).max()
    # it balances what is stored, what the film takes and what the flux brings; the rest at the held nodes alone does not
    total = (A @ T - b).sum()
    assert abs(given.sum() - total) <= EXACT * abs(total)
    assert abs((A @ T - b)[fixed].sum() - total) > 1e-4 * abs(total)


# ------------------------------------------------------------------------------- a joint that conducts
@COARSE_FINE
@DEPENDENT
@pytest.mark.parametrize("k", [ONE_K, TWO_K], ids=["one material", "two materials"])
@pytest.mark.parametrize("h", [2e3, 2e4])
def test_a_conducting_joint_has_the_jump_of_flux_over_conductance(cells, dependent, k, h):
    """Three resistances in a row: block, joint, block. No node is tied; the temperature jumps by q / h at the joint."""
    mesh = heat.stack(cells, HEIGHTS)
    _, relation, _ = tc.build_tie(mesh, tie_dependent=dependent)
    q, want, fixed, values = in_a_row(mesh, k, h)
    conduction = heat.conductivity_matrix(mesh, k)
    A = conduction + joint_conductance(relation, h)
    T = heat.solve_reduced(ScalarReduction(heat.no_relation(mesh), fixed, values), A, np.zeros(mesh.n_nodes))
    assert np.abs(T - want).max() <= EXACT * (HOT - COLD)
    assert_uniform_flux(mesh, k, A, T, q)
    jump = T[relation.dependent] - relation.weights @ T
    assert np.abs(jump - (q / h if dependent == "a" else -q / h)).max() <= EXACT * q / h


@DEPENDENT
def test_a_tie_and_a_conducting_joint_in_one_model(dependent):
    """Three blocks: the lower joint is tied and the upper one conducts. The tie goes into the reduction, the joint into the
    matrix."""
    heights, k, h = (0.01, 0.015, 0.005), {1: 45.0, 2: 160.0, 3: 16.0}, 2e4
    mesh = heat.stack([(2, 2, 1), (3, 3, 1), (4, 4, 1)], heights)
    contacts = [tc.bonded((heat.Z_HIGH,), (6 + heat.Z_LOW,)), tc.bonded((6 + heat.Z_HIGH,), (12 + heat.Z_LOW,))]
    (_, tie, _), (_, joint, _) = (tc.build_tie(mesh, contacts, index=i, tie_dependent=dependent) for i in (0, 1))
    q = (HOT - COLD) / (sum(height / k[body + 1] for body, height in enumerate(heights)) + 1.0 / h)
    want, below, start = np.empty(mesh.n_nodes), HOT, 0.0
    for body, height in enumerate(heights):
        nodes = heat.body_nodes(mesh, body + 1)
        want[nodes] = below - q * (mesh.nodes[nodes, 2] - start) / k[body + 1]
        below, start = below - q * height / k[body + 1] - (q / h if body == 1 else 0.0), start + height
    assert abs(below - COLD) <= 1e-12 * COLD
    fixed = np.r_[mesh.face_nodes(heat.Z_LOW), mesh.face_nodes(12 + heat.Z_HIGH)]
    A = heat.conductivity_matrix(mesh, k) + joint_conductance(joint, h)
    T = heat.solve_reduced(ScalarReduction(tie, fixed, want[fixed]), A, np.zeros(mesh.n_nodes))
    assert np.abs(T - want).max() <= EXACT * (HOT - COLD)
    assert np.abs(heat.flux(mesh, k, T) - [0.0, 0.0, q]).max() <= EXACT * q


def test_a_relation_that_does_not_name_the_functions_of_its_areas_cannot_conduct():
    # collocation that ties only a part of a side, and a mortar relation whose change of basis was dropped
    _, part, _ = tc.build_tie(tc.small_on_big(), tie_method="collocation")
    _, whole, _ = tc.build_tie(tc.two_blocks())
    for relation in (part, dataclasses.replace(whole, nodal_from_area_basis=None)):
        assert relation.nodal_from_area_basis is None
        with pytest.raises(NotSupportedError) as caught:
            joint_conductance(relation, 2e4)
        assert caught.value.code == "joint_basis_missing" and "nodal_from_area_basis" in caught.value.hint


@DEPENDENT
def test_the_joint_of_a_collocation_tie_is_refused(dependent):
    """Collocation that ties a whole side names its functions, but its weights do not hand a uniform flux over: it is
    refused by name, and only a caller who asks for the lumped joint gets one. What the refusal prevents is measured with
    the mark on the relation taken off."""
    mesh, h = heat.stack([(2, 2, 1), (3, 3, 1)], HEIGHTS), 2e4
    q, _, fixed, values = in_a_row(mesh, ONE_K, h)
    error = {}
    for method in ("mortar", "collocation"):
        _, relation, _ = tc.build_tie(mesh, tie_method=method, tie_dependent=dependent)
        assert relation.nodal_from_area_basis is not None and relation.exact_transfer == (method == "mortar")
        if method == "collocation":
            with pytest.raises(NotSupportedError) as caught:
                joint_conductance(relation, h)
            assert caught.value.code == "joint_needs_mortar" and "mortar" in caught.value.hint and "lumped" in caught.value.hint
            assert joint_conductance(relation, h, lumped=True).nnz
            relation = dataclasses.replace(relation, exact_transfer=True)
        A = heat.conductivity_matrix(mesh, ONE_K) + joint_conductance(relation, h)
        T = heat.solve_reduced(ScalarReduction(heat.no_relation(mesh), fixed, values), A, np.zeros(mesh.n_nodes))
        error[method] = np.abs(heat.flux(mesh, ONE_K, T) - [0.0, 0.0, q]).max() / q
    assert error["mortar"] <= EXACT and error["collocation"] > 0.05
