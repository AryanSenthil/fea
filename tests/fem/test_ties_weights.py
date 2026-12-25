"""The weights of a tie: the dual basis, the mortar integrals, collocation and the cover limit.

What is compared with what: closed forms where there are any (integrals of the modified functions, the
reproduction of fields of degree 2, the areas, a uniform pressure), SciPy's own integration (QUADPACK) for the
dual basis, and ``tie_oracle`` for the weights themselves. The oracle shares no code with ``fea.fem.ties``: its
facets are cut by Qhull and integrated by a Gauss-Legendre rule. Joints with curved rims are compared with its
``curved_mortar_reference``, within gates of two to four times what was measured.
"""

from __future__ import annotations

import functools
import logging
import math
import time

import numpy as np
import pytest
import tie_cases as tc
import tie_oracle as oracle
from scipy.integrate import dblquad

from fea.core.errors import InputError, NotSupportedError
from fea.fem import ties
from fea.fem.mpc import NodeRelation
from fea.fem.shape import tri6_shape

SIDE = 0.02  # m: side length of the joint of ``tc.two_blocks``
RATIOS = [((2, 2, 1), (3, 3, 1)), ((3, 3, 1), (5, 5, 1))]
TURN = tc.rotation((1.0, 1.0, 0.4), 1.0)  # the joint of a block turned like this is parallel to no coordinate plane
OFFSET = (0.3, -0.2, 0.5)


def over_reference_triangle(function) -> float:
    """Integral of ``function(r, s)`` over the reference triangle, by QUADPACK."""
    return dblquad(lambda s, r: function(r, s), 0.0, 1.0, 0.0, lambda r: 1.0 - r)[0]


def quadratic(x: np.ndarray) -> np.ndarray:
    """Some field of degree 2 in space."""
    return (x[:, 0] ** 2 - 0.3 * x[:, 0] * x[:, 1] + 0.7 * x[:, 1] ** 2 + 0.2 * x[:, 2] * x[:, 0] - 0.4 * x[:, 2] ** 2
            + x[:, 0] - 2.0 * x[:, 1] + 0.5 * x[:, 2] + 0.1)


def row_sum_error(relation: NodeRelation) -> float:
    return float(np.abs(np.asarray(relation.weights.sum(axis=1)).ravel() - 1.0).max())


def sides(mesh, plan) -> tuple[np.ndarray, np.ndarray]:
    """The facets of the dependent side and of the other side."""
    return tc.side_tris(mesh, plan.faces_dependent), tc.side_tris(mesh, plan.faces_independent)


def hand_over_error(mesh, plan, relation) -> float:
    """A unit pressure on the dependent side, handed over by the weights, against the same pressure put on the other
    side directly, as a share of the largest nodal force there (for a joint that is fully covered)."""
    dep, ind = sides(mesh, plan)
    handed = relation.weights.T @ oracle.pressure_loads(mesh.nodes, dep)[relation.dependent]
    direct = oracle.pressure_loads(mesh.nodes, ind)
    return float(np.abs(handed - direct).max() / direct.max())


def oracle_error(mesh, plan, relation) -> float:
    dep, ind = sides(mesh, plan)
    dependent, weights, dual_area, _ = oracle.mortar_weights(mesh.nodes, dep, ind)
    assert np.array_equal(dependent, relation.dependent)
    assert np.abs(relation.area - dual_area).max() <= 1e-12 * dual_area.max()
    return float(np.abs(relation.weights.toarray() - weights).max())


# ------------------------------------------------------------------------------------------ dual basis
def test_modified_functions_have_the_integrals_two_fifteenths_and_one_fifth_of_the_area():
    area = 0.5  # of the reference triangle
    for k in range(6):
        integral = over_reference_triangle(lambda r, s, k=k: ties.tri6_modified(np.array([[r, s]]))[0, k])
        assert abs(integral - (2.0 * area / 15.0 if k < 3 else area / 5.0)) <= 1e-14 * area
    # the plain corner functions have no integral at all, which is why the basis is changed first
    assert abs(over_reference_triangle(lambda r, s: tri6_shape(np.array([[r, s]]))[0, 0])) <= 1e-14


def test_modified_functions_are_the_shape_functions_recombined_and_add_up_to_one():
    points = np.random.default_rng(1).dirichlet(np.ones(3), size=20)[:, :2]
    modified = ties.tri6_modified(points)
    assert modified.shape == (20, 6)
    assert np.abs(modified - tri6_shape(points) @ ties.TRI6_MODIFY.T).max() <= 1e-15
    assert np.abs(modified - oracle.modified(points)).max() <= 1e-14
    assert np.abs(modified.sum(axis=1) - 1.0).max() <= 1e-14
    alpha = ties.DUAL_ALPHA
    expected = np.eye(6)
    expected[3:, 3:] *= 1.0 - 2.0 * alpha
    for corner, mids in ((0, (3, 5)), (1, (3, 4)), (2, (4, 5))):  # the two mid-side nodes next to each corner
        expected[corner, list(mids)] = alpha
    assert np.array_equal(ties.TRI6_MODIFY, expected)


def test_dual_functions_are_biorthogonal_to_the_modified_functions():
    area = 0.5
    for i in range(6):
        for j in range(6):
            integral = over_reference_triangle(
                lambda r, s, i=i, j=j: ties.tri6_dual(np.array([[r, s]]))[0, i] * ties.tri6_modified(np.array([[r, s]]))[0, j])
            own = (2.0 * area / 15.0 if i < 3 else area / 5.0) if i == j else 0.0
            assert abs(integral - own) <= 1e-13 * area, (i, j)


def test_dual_functions_add_up_to_one_at_twenty_random_points():
    points = np.random.default_rng(2).dirichlet(np.ones(3), size=20)[:, :2]
    dual = ties.tri6_dual(points)
    assert dual.shape == (20, 6)
    assert np.abs(dual.sum(axis=1) - 1.0).max() <= 1e-13
    assert np.abs(dual - ties.tri6_modified(points) @ ties.TRI6_DUAL.T).max() <= 1e-14
    assert np.abs(dual - oracle.dual(points)).max() <= 1e-12


def test_the_dual_matrix_is_the_integrals_times_the_inverse_mass_matrix():
    # the mass matrix of the modified functions over a triangle of area 1, by QUADPACK
    mass = np.zeros((6, 6))
    for i in range(6):
        for j in range(i, 6):
            mass[i, j] = mass[j, i] = 2.0 * over_reference_triangle(
                lambda r, s, i=i, j=j: float(np.prod(ties.tri6_modified(np.array([[r, s]]))[0, [i, j]])))
    assert abs(np.linalg.cond(mass) - 11.35) <= 0.01
    integrals = np.array([2.0 / 15.0] * 3 + [0.2] * 3)
    assert np.abs(ties.TRI6_DUAL - np.diag(integrals) @ np.linalg.inv(mass)).max() <= 1e-11
    assert np.abs(ties.TRI6_DUAL - oracle.dual_matrix()).max() <= 1e-11
    assert abs(np.linalg.cond(oracle.modified_mass()) - 11.35) <= 0.01
    assert not ties.TRI6_DUAL.flags.writeable and not ties.TRI6_MODIFY.flags.writeable


def test_a_corner_dual_function_is_largest_at_its_own_corner():
    """Its value there, 4.8, is 36 times its integral over a triangle of area 1: this bounds what a cut can take away
    from the integral (see the cover tests below)."""
    line = np.linspace(0.0, 1.0, 201)
    r, s = np.meshgrid(line, line, indexing="ij")
    inside = r + s <= 1.0 + 1e-12
    dual = ties.tri6_dual(np.column_stack([r[inside], s[inside]]))
    assert abs(ties.tri6_dual(np.array([[0.0, 0.0]]))[0, 0] - 4.8) <= 1e-12
    assert dual[:, :3].max() <= 4.8 + 1e-12
    assert dual[:, 3:].max() <= 3.45 + 1e-12


# ---------------------------------------------------------------------------------------------- mortar
@pytest.mark.parametrize("lower, upper", RATIOS)
@pytest.mark.parametrize("dependent", ["a", "b"])
def test_mortar_weights_on_two_blocks(lower, upper, dependent):
    mesh = tc.two_blocks(side=SIDE, lower=lower, upper=upper)
    plan, relation, report = tc.build_tie(mesh, tie_dependent=dependent)
    assert isinstance(relation, NodeRelation) and relation.n_nodes == mesh.n_nodes
    face = tc.LOWER_TOP if dependent == "a" else tc.UPPER_BOTTOM
    assert np.array_equal(relation.dependent, np.unique(tc.side_tris(mesh, [face])))  # every node of the side follows
    assert (plan.method, plan.dependent, plan.swapped) == ("mortar", dependent, False)
    x, weights = mesh.nodes, relation.weights
    assert row_sum_error(relation) <= 1e-13
    assert np.abs(weights @ x - x[relation.dependent]).max() <= 1e-13 * SIDE  # linear fields, and no gap
    assert np.abs(relation.shift).max() <= 1e-13 * SIDE
    # more than a linear field: every field of degree 2 is reproduced on a flat joint without a gap
    field = quadratic(x / SIDE)
    assert np.abs(weights @ field - field[relation.dependent]).max() <= 1e-13 * np.abs(field).max()
    assert relation.area.min() > 0.0
    assert abs(relation.area.sum() - SIDE**2) <= 1e-13 * SIDE**2
    assert report.transfer_defect <= 1e-13
    assert hand_over_error(mesh, plan, relation) <= 1e-13  # the same, without the integration of the report
    assert oracle_error(mesh, plan, relation) <= 1e-12
    assert report.largest_weight <= 1.1 < ties.WEIGHT_MAX
    assert (report.n_tied, report.n_total) == (relation.dependent.size, relation.dependent.size)
    assert report.least_cover >= 1.0 - 1e-12 and report.max_shift <= 1e-13 * SIDE
    assert report.warnings == () and report.notes == ()


def test_mortar_weights_of_the_two_to_three_joint_as_the_design_measured_them():
    """Finer side dependent: the largest weight is 1 and about 37 % of the weights are negative."""
    _, relation, report = tc.build_tie(tc.two_blocks(), tie_dependent="b")
    assert abs(report.largest_weight - 1.0) <= 1e-12
    assert abs((relation.weights.data < 0.0).mean() - 0.37) <= 0.02
    assert report.weights_per_row[0] == 1  # a corner of the block sits on a corner of the other block


@pytest.mark.parametrize("method", ["mortar", "collocation"])
@pytest.mark.parametrize("dependent", ["a", "b"])
def test_matching_meshes_give_every_node_its_twin(method, dependent):
    mesh = tc.two_blocks(lower=(2, 2, 1), upper=(2, 2, 1))
    plan, relation, report = tc.build_tie(mesh, tie_method=method, tie_dependent=dependent)
    dep, ind = sides(mesh, plan)
    others = np.unique(ind)
    distance = np.linalg.norm(mesh.nodes[relation.dependent][:, None, :] - mesh.nodes[others][None, :, :], axis=2)
    twin = others[distance.argmin(axis=1)]
    assert distance.min(axis=1).max() <= 1e-15 and np.unique(twin).size == relation.dependent.size == 25
    expected = np.zeros((relation.dependent.size, mesh.n_nodes))
    expected[np.arange(relation.dependent.size), twin] = 1.0
    assert np.abs(relation.weights.toarray() - expected).max() <= 1e-13
    assert report.weights_per_row == (1, 1)  # the zeros are not stored
    assert report.transfer_defect <= 1e-13


def test_edges_that_coincide_are_not_counted_as_overlaps():
    """Two under four: every edge of the coarse side lies on edges of the fine side."""
    mesh = tc.two_blocks(lower=(2, 2, 1), upper=(4, 4, 1))
    for dependent in ("a", "b"):
        plan, relation, report = tc.build_tie(mesh, tie_dependent=dependent)
        assert oracle_error(mesh, plan, relation) <= 1e-12
        assert row_sum_error(relation) <= 1e-13 and report.transfer_defect <= 1e-13
        assert abs(relation.area.sum() - SIDE**2) <= 1e-13 * SIDE**2
        field = quadratic(mesh.nodes / SIDE)
        assert np.abs(relation.weights @ field - field[relation.dependent]).max() <= 1e-13 * np.abs(field).max()


@pytest.mark.parametrize("lower, upper", [*RATIOS, ((2, 2, 1), (2, 2, 1))])
def test_a_turned_joint_has_the_weights_of_the_joint_before_it_was_turned(lower, upper):
    flat = tc.two_blocks(lower=lower, upper=upper)
    turned = tc.moved(flat, TURN, OFFSET)
    normal = TURN @ np.array([0.0, 0.0, 1.0])
    assert np.abs(normal).min() > 0.2  # the joint is parallel to no coordinate plane
    for dependent in ("a", "b"):
        _, before, _ = tc.build_tie(flat, tie_dependent=dependent)
        plan, relation, report = tc.build_tie(turned, tie_dependent=dependent)
        assert np.abs((relation.weights - before.weights).toarray()).max() <= 1e-12
        assert row_sum_error(relation) <= 1e-13 and report.transfer_defect <= 1e-12
        scale = np.abs(turned.nodes).max()
        assert np.abs(relation.weights @ turned.nodes - turned.nodes[relation.dependent]).max() <= 1e-13 * scale
        assert abs(relation.area.sum() - SIDE**2) <= 1e-12 * SIDE**2
    assert oracle_error(turned, plan, relation) <= 1e-12


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_mortar_weights_on_random_triangulations_against_the_oracle(seed):
    rng = np.random.default_rng(seed)
    mesh = tc.cone_pair(*tc.jittered_square(rng, 3), *tc.jittered_square(rng, 4))
    if seed % 2:
        mesh = tc.moved(mesh, tc.rotation(rng.normal(size=3), 2.0), (0.4, 0.1, -0.3))
    for dependent in ("a", "b"):
        plan, relation, report = tc.build_tie(mesh, [tc.bonded((tc.CONE_A,), (tc.CONE_B,))], tie_dependent=dependent)
        assert oracle_error(mesh, plan, relation) <= 1e-11
        assert row_sum_error(relation) <= 1e-13
        field = quadratic(mesh.nodes)
        assert np.abs(relation.weights @ field - field[relation.dependent]).max() <= 1e-11 * np.abs(field).max()
        assert relation.area.min() > 0.0 and abs(relation.area.sum() - 1.0) <= 1e-12
        assert hand_over_error(mesh, plan, relation) <= 1e-10 and report.transfer_defect <= 1e-10
        assert report.largest_weight < ties.WEIGHT_MAX


@pytest.mark.parametrize("delta", [1e-3, 1e-6, 1e-9, 1e-12])
def test_slivers_are_integrated_like_any_other_overlap(delta):
    """Two overlaps are slivers with the share ``delta`` of a facet. Left out, the areas, a uniform pressure and a
    field of degree 2 would be wrong by about ``delta``; kept and integrated badly, the weights would be."""
    mesh = tc.sliver_pair(delta)
    for dependent in ("a", "b"):
        plan, relation, report = tc.build_tie(mesh, [tc.bonded((tc.CONE_A,), (tc.CONE_B,))], tie_dependent=dependent)
        assert plan.least_cover >= 1.0 - 1e-13
        assert row_sum_error(relation) <= 1e-13
        assert abs(relation.area.sum() - 1.0) <= 1e-13
        field = quadratic(mesh.nodes)
        assert np.abs(relation.weights @ field - field[relation.dependent]).max() <= 1e-13 * np.abs(field).max()
        assert hand_over_error(mesh, plan, relation) <= 1e-13 and report.transfer_defect <= 1e-13
        if delta >= 1e-6:  # Qhull, which the oracle cuts with, gives up on thinner slivers
            assert oracle_error(mesh, plan, relation) <= 1e-12


def test_a_uniform_gap_changes_no_weight_and_is_reported_as_the_shift():
    base = tc.two_blocks()
    for dependent, sign in (("a", -1.0), ("b", 1.0)):
        plan, before, _ = tc.build_tie(base, tie_dependent=dependent)
        gap = 0.4 * plan.tolerance
        plan, relation, report = tc.build_tie(tc.two_blocks(gap=gap), tie_dependent=dependent)
        assert np.abs((relation.weights - before.weights).toarray()).max() <= 1e-12
        assert np.abs(relation.shift - np.array([0.0, 0.0, sign * gap])).max() <= 1e-12 * SIDE  # the node minus what it follows
        assert abs(report.max_shift - gap) <= 1e-12 * SIDE and report.shift_spread <= 1e-12 * SIDE
        assert report.notes == () and report.transfer_defect <= 1e-13
    # two bodies that overlap by the same small amount are tied the same way
    plan, relation, report = tc.build_tie(tc.two_blocks(gap=-gap), tie_dependent="b")
    assert np.abs((relation.weights - before.weights).toarray()).max() <= 1e-12
    assert abs(report.max_shift - gap) <= 1e-12 * SIDE


def test_a_gap_that_opens_like_a_wedge_is_named_in_the_report():
    base = tc.two_blocks()
    plan, _, _ = tc.build_tie(base, tie_dependent="b")
    far = 0.8 * plan.tolerance  # the gap at the far end of the joint, inside the tolerance
    upper = np.unique(base.tets[base.tet_body == 2])
    turn = tc.rotation((0.0, 1.0, 0.0), -math.atan(far / SIDE))
    hinge = np.array([0.0, 0.0, 0.01])  # the upper block turns about the edge x = 0 of the joint
    mesh = tc.moved(base, turn, hinge - turn @ hinge, nodes=upper)
    plan, relation, report = tc.build_tie(mesh, tie_dependent="b")
    assert row_sum_error(relation) <= 1e-13
    assert abs(report.max_shift - far) <= 0.02 * far and abs(report.shift_spread - far) <= 0.02 * far
    assert len(report.notes) == 1 and "varies" in report.notes[0]
    assert report.shift_spread > ties.SHIFT_SPREAD_TOL * plan.edge


def test_two_thousand_dependent_facets():
    """The size the search and the integration are meant for (well under a second; the time is not asserted)."""
    mesh = tc.two_blocks(side=1.0, height=0.2, lower=(20, 20, 1), upper=(32, 32, 1))
    plan, relation, report = tc.build_tie(mesh)
    assert plan.dependent == "b" and tc.side_tris(mesh, plan.faces_dependent).shape[0] == 2048
    assert row_sum_error(relation) <= 1e-13 and abs(relation.area.sum() - 1.0) <= 1e-12
    assert report.transfer_defect <= 1e-12 and hand_over_error(mesh, plan, relation) <= 1e-12
    field = quadratic(mesh.nodes)
    assert np.abs(relation.weights @ field - field[relation.dependent]).max() <= 1e-12 * np.abs(field).max()


# ----------------------------------------------------------------------------------------- collocation
def points_on_the_other_side(mesh, dependent: np.ndarray, facets: np.ndarray) -> np.ndarray:
    """Dense collocation rows, found again from nothing: every node is dropped at right angles onto the plane of each
    facet of the other side (least squares) until it falls inside one; the row is ``tri6_shape`` there."""
    rows = np.zeros((dependent.size, mesh.n_nodes))
    for k, node in enumerate(dependent):
        for facet in facets:
            x = mesh.nodes[facet[:3]]
            (r, s), *_ = np.linalg.lstsq(np.column_stack([x[1] - x[0], x[2] - x[0]]), mesh.nodes[node] - x[0], rcond=None)
            if min(r, s, 1.0 - r - s) >= -1e-9:
                rows[k, facet] = tri6_shape(np.array([[r, s]]))[0]
                break
        else:
            raise AssertionError(f"node {node} lies on no facet of the other side")
    return rows


@pytest.mark.parametrize("lower, upper", RATIOS)
@pytest.mark.parametrize("dependent", ["a", "b"])
@pytest.mark.parametrize("gap", [0.0, 1e-4 * SIDE])
def test_collocation_rows_are_the_shape_functions_at_the_projected_point(lower, upper, dependent, gap):
    mesh = tc.two_blocks(lower=lower, upper=upper, gap=gap)
    plan, relation, report = tc.build_tie(mesh, tie_method="collocation", tie_dependent=dependent)
    dep, ind = sides(mesh, plan)
    assert plan.method == "collocation" and np.array_equal(relation.dependent, np.unique(dep))
    expected = points_on_the_other_side(mesh, relation.dependent, ind)
    assert np.abs(relation.weights.toarray() - expected).max() <= 1e-14
    assert row_sum_error(relation) <= 1e-13
    assert report.weights_per_row[1] <= 6
    sign = -1.0 if dependent == "a" else 1.0
    assert np.abs(relation.shift - np.array([0.0, 0.0, sign * gap])).max() <= 1e-13 * SIDE
    # the area of a tied node is its own share of the dependent side
    assert relation.area.min() > 0.0 and abs(relation.area.sum() - SIDE**2) <= 1e-13 * SIDE**2


def test_collocation_rows_on_a_turned_joint():
    mesh = tc.moved(tc.two_blocks(), TURN, OFFSET)
    plan, relation, _ = tc.build_tie(mesh, tie_method="collocation")
    expected = points_on_the_other_side(mesh, relation.dependent, sides(mesh, plan)[1])
    assert np.abs(relation.weights.toarray() - expected).max() <= 1e-13


@pytest.mark.parametrize("dependent", ["a", "b"])
def test_collocation_does_not_hand_a_uniform_pressure_over_and_says_so(dependent, caplog):
    mesh = tc.two_blocks()  # two under three
    with caplog.at_level(logging.WARNING, logger="fea.fem.ties"):
        plan, relation, report = tc.build_tie(mesh, tie_method="collocation", tie_dependent=dependent)
    assert report.transfer_defect > 1e-2
    assert abs(report.transfer_defect - hand_over_error(mesh, plan, relation)) <= 1e-12
    assert len(report.warnings) == 1 and "collocation" in report.warnings[0] and "mortar" in report.warnings[0]
    assert report.warnings[0] in caplog.text
    assert report.to_dict()["warnings"] == list(report.warnings)
    # mortar on the same joint is exact and warns of nothing
    _, _, exact = tc.build_tie(mesh, tie_dependent=dependent)
    assert exact.transfer_defect <= 1e-13 and exact.warnings == ()


# ----------------------------------------------------------------------------------------------- cover
FACET = np.array([[0.0, 0.0], [1.0, 0.0], [0.3, 0.9]])  # one dependent facet
AREA = 0.45  # its area
CONES = [tc.bonded((tc.CONE_A,), (tc.CONE_B,))]


def facet_under(pieces: list[list[list[float]]]):
    """One dependent facet (``FACET``, side a) under triangles that cover only a part of it: the mesh, the six nodes of
    the facet, and a function that integrates others, given in its reference coordinates, over the covered part."""
    points = np.unique(np.round(np.array([p for piece in pieces for p in piece]), 14), axis=0)
    triangles = [[int(np.flatnonzero((np.abs(points - p) < 1e-13).all(axis=1))[0]) for p in piece] for piece in pieces]
    mesh = tc.cone_pair(FACET, [[0, 1, 2]], points, triangles)
    facet = tc.side_tris(mesh, [tc.CONE_A])[0]
    corners = mesh.nodes[facet[:3], :2]
    e1, e2 = corners[1] - corners[0], corners[2] - corners[0]
    twice_area = abs(float(e1[0] * e2[1] - e1[1] * e2[0]))

    def over_covered(function) -> np.ndarray:
        return twice_area * sum(oracle.integrate(function, oracle.reference_coordinates(corners, np.asarray(piece))) for piece in pieces)

    return mesh, facet, over_covered


def corner_cut(cover: float):
    """The facet with a similar triangle cut off at its corner (0, 0), so that ``cover`` of it is left."""
    size = math.sqrt(1.0 - cover)
    p1, p2 = (size * FACET[1]).tolist(), (size * FACET[2]).tolist()
    return facet_under([[p1, FACET[1].tolist(), FACET[2].tolist()], [p1, FACET[2].tolist(), p2]]), size


def edge_strip(cover: float):
    """The facet without a strip along the edge opposite to its corner (0.3, 0.9), so that ``cover`` of it is left."""
    keep = math.sqrt(cover)
    return facet_under([[(FACET[2] + keep * (FACET[0] - FACET[2])).tolist(), (FACET[2] + keep * (FACET[1] - FACET[2])).tolist(),
                         FACET[2].tolist()]])


def dual_left(size: float) -> float:
    """Integral of a corner's function ``tri6_dual`` over the facet without a similar corner triangle of that linear size,
    as a share of the whole integral."""
    return 1.0 - 36.0 * size**2 + 80.0 * size**3 - 45.0 * size**4


def modified_left(size: float) -> float:
    """The same for the modified function of that corner."""
    t = 1.0 - size
    return 15.0 * t**2 * (-0.1 + 7.0 / 15.0 * t - 0.3 * t**2)


def build_on_side_a(mesh):
    return tc.build_tie(mesh, CONES, tie_dependent="a")


def full_integrals() -> np.ndarray:
    return np.array([2.0 * AREA / 15.0] * 3 + [AREA / 5.0] * 3)


def assert_exact_over_the_covered_part(mesh, facet, over_covered, relation, report) -> None:
    """The areas are the integrals of the modified functions over the covered part, a field of degree 2 is reproduced, and
    a pressure on the covered part is handed over exactly (side b lies fully on the facet)."""
    assert np.array_equal(np.sort(facet), relation.dependent)
    assert np.abs(relation.area[np.searchsorted(relation.dependent, facet)] - over_covered(oracle.modified)).max() <= 1e-12 * AREA
    assert row_sum_error(relation) <= 1e-13
    field = quadratic(mesh.nodes)
    assert np.abs(relation.weights @ field - field[relation.dependent]).max() <= 1e-12 * np.abs(field).max()
    load = np.zeros(mesh.n_nodes)
    load[facet] = over_covered(oracle.shape)
    direct = oracle.pressure_loads(mesh.nodes, tc.side_tris(mesh, [tc.CONE_B]))
    assert np.abs(relation.weights.T @ load[relation.dependent] - direct).max() <= 1e-12 * direct.max()
    assert report.transfer_defect <= 1e-12 and not report.shift_varies


def test_the_cover_limits_are_at_least_the_measured_ones():
    assert ties.COVER_MIN >= 0.999 and ties.COVER_FLOOR >= 0.9
    # a corner dual function is nowhere above 36 times its mean (see the test of the dual basis), so whatever the
    # shape of the part that is not covered, a facet at COVER_MIN would keep this share of each integral of tri6_dual
    assert 1.0 - 36.0 * (1.0 - ties.COVER_MIN) >= 0.96
    # below it the facet has dual functions of its own, whose integrals are those of the modified functions. These are at
    # most 1 at any point and at least 2/15 of the area in all, so a quarter of each is left at COVER_FLOOR
    points = np.random.default_rng(4).dirichlet(np.ones(3), size=4000)[:, :2]
    assert ties.tri6_modified(np.vstack([points, np.eye(3)[:, 1:]])).max() <= 1.0 + 1e-14
    assert (2.0 / 15.0 - (1.0 - ties.COVER_FLOOR)) / (2.0 / 15.0) >= 0.25 - 1e-12


@pytest.mark.parametrize("cover", [0.99999, 0.9999, 0.9993, 0.9991, 0.999, 0.995, 0.99, 0.95, 0.91])
def test_cover_sweep_with_a_corner_cut(cover):
    (mesh, facet, over_covered), size = corner_cut(cover)
    # what the constant dual functions would lose
    ratio = over_covered(ties.tri6_dual) / full_integrals()
    assert np.abs(over_covered(ties.tri6_dual) - over_covered(oracle.dual)).max() <= 1e-12 * AREA
    corner = int(np.flatnonzero(np.abs(mesh.nodes[facet[:3], :2]).max(axis=1) < 1e-12)[0])
    assert abs(ratio[corner] - dual_left(size)) <= 1e-11
    assert ratio.min() == ratio[corner]  # the corner that is cut loses most
    assert ratio.min() >= 1.0 - 36.0 * (1.0 - cover) - 1e-12  # the bound for any shape of the cut
    # what is built
    plan, relation, report = build_on_side_a(mesh)
    assert abs(plan.least_cover - cover) <= 1e-12
    assert_exact_over_the_covered_part(mesh, facet, over_covered, relation, report)
    left = relation.area[np.searchsorted(relation.dependent, facet[corner])] / (2.0 * AREA / 15.0)
    assert abs(left - modified_left(size)) <= 1e-11 and left >= 1.0 - 7.5 * (1.0 - cover) - 1e-12
    assert report.largest_weight <= 1.5
    if cover != ties.COVER_MIN:  # at the limit itself round-off decides
        assert any("same outline" in note for note in report.notes) == (cover < ties.COVER_MIN)


def test_cover_sweep_numbers_of_the_design():
    """The design gives 0.969 for the corner cut at 99.93 % cover. 0.969 belongs to a cut of linear size 0.03, which
    is 99.91 % cover; at 99.93 % the value is 0.976. Both are pinned here, with the closed form."""
    def ratio(cover: float) -> float:
        (_, _, over_covered), _ = corner_cut(cover)
        return float((over_covered(ties.tri6_dual) / full_integrals())[:3].min())

    assert abs(ratio(1.0 - 0.03**2) - 0.969) <= 0.002
    assert abs(ratio(1.0 - 0.03**2) - dual_left(0.03)) <= 1e-11
    assert abs(ratio(0.9993) - 0.9763) <= 0.0002
    assert abs(ratio(0.999) - 0.9665) <= 0.0002
    assert abs(ratio(0.9497) + 0.0222) <= 0.0002


@pytest.mark.parametrize("cover", [0.9513, 0.9497, 0.94])
def test_where_the_constant_dual_integral_turns_negative_the_facet_has_its_own(cover):
    """Below about 95 % cover the integral of ``tri6_dual`` of the cut corner is negative and would give no weights."""
    (mesh, facet, over_covered), size = corner_cut(cover)
    constant = over_covered(ties.tri6_dual)[:3].min()
    assert constant < 0.0 and abs(constant / (2.0 * AREA / 15.0) - dual_left(size)) <= 1e-11
    _, relation, report = build_on_side_a(mesh)
    assert relation.area.min() > 0.5 * 2.0 * AREA / 15.0
    assert_exact_over_the_covered_part(mesh, facet, over_covered, relation, report)


def test_the_dual_integral_of_a_cut_corner_changes_sign_near_95_percent_cover():
    sizes = np.linspace(0.2, 0.24, 4001)
    zero = sizes[np.flatnonzero(dual_left(sizes) < 0.0)[0]]
    assert abs((1.0 - zero**2) - 0.9513) <= 0.0002


@pytest.mark.parametrize("cover", [0.9999, 0.9993, 0.999, 0.99, 0.95])
def test_cover_sweep_with_an_edge_strip(cover):
    mesh, facet, over_covered = edge_strip(cover)
    ratio = over_covered(ties.tri6_dual) / full_integrals()
    assert ratio.min() >= 1.0 - 36.0 * (1.0 - cover) - 1e-12
    if cover >= 0.999:  # a strip takes far less from a dual integral than a corner cut of the same area
        assert ratio.min() >= 0.99
    if cover == 0.95:
        assert 0.6 <= ratio.min() <= 0.8
    plan, relation, report = build_on_side_a(mesh)
    assert abs(plan.least_cover - cover) <= 1e-12
    assert_exact_over_the_covered_part(mesh, facet, over_covered, relation, report)


def test_at_the_real_cover_limit_a_cut_facet_is_refused_before_any_weight_is_made():
    (mesh, _, _), _ = corner_cut(ties.COVER_FLOOR - 1e-4)
    with pytest.raises(NotSupportedError) as refusal:
        build_on_side_a(mesh)
    assert refusal.value.code == "tie_partial_overlap" and refusal.value.hint
    (mesh, _, _), _ = corner_cut(ties.COVER_FLOOR + 1e-4)  # above the limit it is built, and the weights stay small
    _, relation, report = build_on_side_a(mesh)
    assert report.largest_weight <= 1.5 and relation.area.min() > 0.0
    (mesh, _, _), _ = corner_cut(0.99995)
    assert build_on_side_a(mesh)[2].largest_weight <= 1.01


# ------------------------------------------------------------------------------------------- round outlines
def linear_error(mesh, relation) -> float:
    """How far the weights are from reproducing the positions of the dependent nodes (joints of size 1 without a gap)."""
    return float(np.abs(relation.weights @ mesh.nodes - mesh.nodes[relation.dependent]).max())


@pytest.mark.parametrize("rims", [(16, 24), (24, 40)])
@pytest.mark.parametrize("dependent", ["a", "b"])
def test_round_faces_with_straight_rims_that_do_not_cover_each_other(rims, dependent):
    """The two polygons stick out beyond each other at the rim. What lies on each other is tied exactly."""
    mesh = tc.round_pads(*rims, curved=False)
    plan, relation, report = tc.build_tie(mesh, CONES, tie_dependent=dependent)
    dep, ind = sides(mesh, plan)
    assert ties.COVER_FLOOR <= plan.least_cover < ties.COVER_MIN and any("same outline" in note for note in report.notes)
    assert (report.n_tied, relation.dependent.size) == (report.n_total, np.unique(dep).size)
    assert row_sum_error(relation) <= 1e-13 and linear_error(mesh, relation) <= 1e-12
    field = quadratic(mesh.nodes)
    assert np.abs(relation.weights @ field - field[relation.dependent]).max() <= 1e-12 * np.abs(field).max()
    load, direct = oracle.overlap_loads(mesh.nodes, dep, ind)
    assert np.abs(relation.weights.T @ load[relation.dependent] - direct).max() <= 1e-12 * direct.max()
    assert report.transfer_defect <= 1e-12 and report.largest_weight <= 1.5 and not report.shift_varies
    _, weights, dual_area, covered = oracle.mortar_weights(mesh.nodes, dep, ind, own=True)
    assert np.abs(relation.weights.toarray() - weights).max() <= 1e-11
    assert np.abs(relation.area - dual_area).max() <= 1e-12 * dual_area.max() and abs(relation.area.sum() - covered.sum()) <= 1e-12


@functools.cache
def pads_reference(rims: tuple[int, int], dependent: str):
    """Two round faces with curved rims: the mesh and the reference for one dependent side (kept: it takes seconds)."""
    mesh = tc.round_pads(*rims, curved=True)
    faces = ((tc.CONE_A,), (tc.CONE_B,)) if dependent == "a" else ((tc.CONE_B,), (tc.CONE_A,))
    return mesh, oracle.curved_mortar_reference(mesh.nodes, *(tc.side_tris(mesh, side) for side in faces))


#: rims -> what the weights, the areas and the cover may be off by. Measured: 5.2e-5, 8.2e-6 and 3.3e-6 for the weights,
#: 5.9e-5, 1.1e-5 and 2.2e-6 for the areas, 4.6e-5, 1.3e-5 and 4.8e-6 for the cover. With four divisions in place of
#: eight they are 3.9e-4, 3.5e-5 and 2.2e-5, and without the halvings at the rim 2.5e-3, 6.5e-4 and 5.6e-4.
PAD_GATES = {(8, 12): 1.5e-4, (16, 24): 2.5e-5, (24, 40): 1e-5}


@pytest.mark.parametrize("rims", PAD_GATES)
@pytest.mark.parametrize("dependent", ["a", "b"])
def test_round_faces_with_curved_rims(rims, dependent):
    """Both rims are curved and divided differently, so curved edges cross curved edges all around."""
    mesh, reference = pads_reference(rims, dependent)
    plan, relation, report = tc.build_tie(mesh, CONES, tie_dependent=dependent)
    assert report.n_tied == report.n_total and report.largest_weight <= 1.5 and not report.shift_varies
    assert row_sum_error(relation) <= 1e-13 and linear_error(mesh, relation) <= 1e-12
    tc.assert_as_the_reference(relation, report, reference, PAD_GATES[rims])
    # the cover of the plan is the true one: that of the outlines as they are, curved
    cover = reference.covered / oracle.facet_areas(mesh.nodes, sides(mesh, plan)[0])
    assert abs(plan.least_cover - cover.min()) <= PAD_GATES[rims] and cover.min() >= 0.9969
    assert any("same outline" in note for note in report.notes) == (cover.min() < ties.COVER_MIN - PAD_GATES[rims])
    # the tied part is what the two outlines have in common: at most the smaller of the two. The reference keeps to
    # that; the tie is within its gate of the reference (above) and so at most that much over: measured 8e-7 at most
    smaller = min(tc.circle_area(rim, 1.0, curved=True) for rim in rims)
    assert 0.9999 * smaller <= reference.covered.sum() <= smaller * (1.0 + 1e-8)
    assert relation.area.sum() <= smaller * (1.0 + PAD_GATES[rims] / 3.0)


#: Joints where the outline of one side crosses curved facets of the other. name -> (mesh, side that follows -> what weights,
#: areas and cover may be off by). Measured, the largest of the three: 3.8e-5 and 2.5e-5, 2.7e-5 and 2.4e-5, 8.4e-5 and
#: 4.3e-5, 1.6e-5. Without the finer cutting along the outline 1.1e-4 and 6.0e-5, 2.6e-4 and 7.7e-5, 2.6e-4 and 1.1e-4, 5.1e-4.
CROSSED = {
    "16/24 moved by 0.004": (lambda: tc.shifted_pads(16, 24, 0.004, 1.1), {"a": 1e-4, "b": 5e-5}),
    "16/24 moved by 0.012": (lambda: tc.shifted_pads(16, 24, 0.012, 1.1), {"a": 7e-5, "b": 6e-5}),
    "12/16 moved by 0.004": (lambda: tc.shifted_pads(12, 16, 0.004, 0.3), {"a": 2e-4, "b": 1e-4}),
    "inner edges bent": (lambda: tc.bent_under_a_rim(0.03), {"a": 4e-5}),
}
CROSSED_CASES = [pytest.param(name, side, id=f"{name}, {side}") for name, (_, gates) in CROSSED.items() for side in gates]


@functools.cache
def crossed_reference(name: str, dependent: str):
    mesh = CROSSED[name][0]()
    faces = (tc.CONE_A, tc.CONE_B) if dependent == "a" else (tc.CONE_B, tc.CONE_A)
    return mesh, oracle.curved_mortar_reference(mesh.nodes, *(tc.side_tris(mesh, [face]) for face in faces))


@pytest.mark.parametrize("name, dependent", CROSSED_CASES)
def test_an_outline_that_crosses_curved_facets(name, dependent):
    """Two round faces that do not lie quite on each other. A small flat triangle of a curved facet misses the facet between
    its corners, so it puts an outline that crosses it in the wrong place unless it is small enough there. The error the
    report gives was 0.75 (16/24 moved by 0.004, a) and 0.37 (inner edges bent) of the true one before; now 2.2 to 8.7 times."""
    mesh, reference = crossed_reference(name, dependent)
    gate = CROSSED[name][1][dependent]
    plan, relation, report = tc.build_tie(mesh, CONES, tie_dependent=dependent)
    assert ties.COVER_FLOOR <= plan.least_cover < 0.99 and any("same outline" in note for note in report.notes)
    assert row_sum_error(relation) <= 1e-13 and linear_error(mesh, relation) <= 1e-12
    tc.assert_as_the_reference(relation, report, reference, gate)
    areas = oracle.facet_areas(mesh.nodes, sides(mesh, plan)[0])
    assert np.abs(plan.geometry.area_dep / areas - 1.0).max() <= 1e-12  # the pieces of a facet fill it, however it is cut
    for cover in (plan.geometry.cover, ties.tie_pairing(mesh, plan).cover_dependent):
        assert np.abs(cover - reference.covered / areas).max() <= gate


def test_the_reported_error_of_the_hand_over_is_an_estimate_and_no_bound():
    """Two rims of 20 edges moved by 0.0008: the report gives 8.6e-6 where the true error is 1.00e-5, a ratio of 0.86, as the text of
    ``TieReport`` says can happen. The weights themselves are off by 1.8e-5."""
    mesh = tc.shifted_pads(20, 20, 0.0008, 5.93)
    _, relation, report = tc.build_tie(mesh, CONES, tie_dependent="a")
    reference = oracle.curved_mortar_reference(mesh.nodes, tc.side_tris(mesh, [tc.CONE_A]), tc.side_tris(mesh, [tc.CONE_B]))
    true = tc.true_hand_over_error(relation, reference)
    print(f"\n[measured] reported {report.transfer_defect:.2e}, true {true:.2e}")
    assert np.abs(relation.weights.toarray() - reference.weights).max() <= 5e-5
    assert true <= 2.5e-5 and 0.4 * true <= report.transfer_defect < true


@pytest.mark.parametrize("name, dependent", [("12/16 moved by 0.004", "a"), ("12/16 moved by 0.004", "b"), ("inner edges bent", "a")])
def test_the_error_at_a_crossed_facet_falls_with_the_square_of_the_divisions(name, dependent, monkeypatch):
    """From 4 to 16 divisions the error of the weights falls 15.7, 15.9 and 23 times. To first order it would be 4 times."""
    mesh, reference = crossed_reference(name, dependent)
    errors = []
    for divisions in (4, 16):
        monkeypatch.setattr(ties, "CURVED_DIVISIONS", divisions)
        relation = tc.build_tie(mesh, CONES, tie_dependent=dependent)[1]
        errors.append(np.abs(relation.weights.toarray() - reference.weights).max())
    assert errors[1] <= errors[0] / 12.0


def test_the_outline_of_a_side():
    """The rim of a face, and an edge where two faces that are not parallel meet, once for each of them."""
    mesh = tc.two_blocks()  # the lower block has 2 x 2 x 1 cells
    top, corner = (tc.side_tris(mesh, faces) for faces in ([tc.LOWER_TOP], [tc.LOWER_TOP, 2]))
    line = ties._outline(mesh, top, 8, 3)
    assert line.shape == (8, 2, 3) and np.linalg.norm(line[:, 1] - line[:, 0], axis=1).sum() == pytest.approx(4.0 * SIDE)
    assert len(ties._outline(mesh, corner, 8, 3)) == 8 + 6
    pad = tc.round_pads(12, 16, curved=True)
    line = ties._outline(pad, tc.side_tris(pad, [tc.CONE_A]), 8, 3)
    assert len(line) == 12 * 64 and np.abs(np.linalg.norm(line, axis=2) - 1.0).max() <= 1e-3


def test_the_side_that_follows_on_curved_rims_is_chosen_by_the_true_cover():
    """Rims of 8 and 12 curved edges: the finer side is covered to 0.9970 only, the coarser one to 0.9999, so the coarser
    one follows. With 16 and 24 edges the finer side is covered to 0.9998 and follows; tiles that did not follow the
    rims gave 0.9989 there, below ``COVER_MIN``, and the sides were swapped for no reason."""
    plan, _, report = tc.build_tie(tc.round_pads(8, 12, curved=True), CONES)
    assert (plan.dependent, plan.swapped) == ("a", True) and "follows instead" in report.notes[0]
    covers = {side: float((ref.covered / oracle.facet_areas(mesh.nodes, tc.side_tris(mesh, [face]))).min())
              for side, face in (("a", tc.CONE_A), ("b", tc.CONE_B)) for mesh, ref in [pads_reference((8, 12), side)]}
    assert covers["b"] < ties.COVER_MIN - 1e-3 < ties.COVER_MIN + 5e-4 < covers["a"]
    assert abs(plan.least_cover - covers["a"]) <= PAD_GATES[8, 12] and f"{covers['b']:.4f}" in plan.reason
    plan, _, report = tc.build_tie(tc.round_pads(16, 24, curved=True), CONES)
    assert (plan.dependent, plan.reason, plan.swapped, report.notes) == ("b", "finer mesh", False, ())
    mesh, reference = pads_reference((16, 24), "b")
    cover = float((reference.covered / oracle.facet_areas(mesh.nodes, tc.side_tris(mesh, [tc.CONE_B]))).min())
    assert cover >= ties.COVER_MIN + 5e-4 and abs(plan.least_cover - cover) <= PAD_GATES[16, 24]


#: name -> (mesh, area of the joint, what the weights may be off by where the rim is curved). Measured: 4.6e-6, 1.6e-6
#: and 5.3e-7; with four divisions in place of eight 1.4e-5 for the first and 1.1e-5 for the last.
ROUND_JOINTS = {
    "boss 12": (lambda curved: tc.round_boss(12, curved=curved), lambda curved: tc.circle_area(12, 1.0, curved=curved), 1e-5),
    "boss 16": (lambda curved: tc.round_boss(16, curved=curved), lambda curved: tc.circle_area(16, 1.0, curved=curved), 5e-6),
    "hole 12": (lambda curved: tc.plate_with_hole(12, curved=curved), lambda curved: 16.0 - tc.circle_area(12, 0.6, curved=curved), 2e-6),
}


@functools.cache
def round_reference(name: str):
    """The reference for a joint of ``ROUND_JOINTS`` with a curved rim, in the plane it is made in."""
    mesh = ROUND_JOINTS[name][0](True)
    faces = ((tc.CONE_A,), (tc.CONE_B,)) if name.startswith("hole") else ((tc.CONE_B,), (tc.CONE_A,))
    return oracle.curved_mortar_reference(mesh.nodes, *(tc.side_tris(mesh, side) for side in faces))


@pytest.mark.parametrize("name", ROUND_JOINTS)
@pytest.mark.parametrize("curved", [True, False])
@pytest.mark.parametrize("turned", [False, True])
def test_a_round_outline_on_a_plain_plate(name, curved, turned):
    """A boss on a plate and a plate with a hole: flat joints whose outline has an arc, by both methods."""
    make, area, gate = ROUND_JOINTS[name]
    mesh = make(curved)
    if turned:
        mesh = tc.moved(mesh, TURN, OFFSET)
    plan, relation, report = tc.build_tie(mesh, CONES)
    assert plan.dependent == ("a" if name.startswith("hole") else "b") and plan.least_cover >= 1.0 - 1e-12
    assert row_sum_error(relation) <= 1e-13 and linear_error(mesh, relation) <= 1e-12
    assert abs(relation.area.sum() - area(curved)) <= 1e-12 * area(curved)
    assert report.largest_weight <= 1.5 and report.notes == ()
    if curved:  # turning the joint changes neither the weights nor the nodal forces of a pressure
        tc.assert_as_the_reference(relation, report, round_reference(name), gate)
    else:
        assert report.transfer_defect <= 1e-12
    if not curved and not turned:
        assert oracle_error(mesh, plan, relation) <= 1e-11
    plan, relation, report = tc.build_tie(mesh, CONES, tie_method="collocation", tie_dependent=plan.dependent)
    assert report.n_tied == report.n_total and linear_error(mesh, relation) <= 1e-13 * np.abs(mesh.nodes).max() * 10
    assert abs(relation.area.sum() - area(curved)) <= 1e-12 * area(curved)


def test_collocation_onto_a_facet_with_curved_edges():
    """The plain plate follows the plate with the hole: a node beside the rim takes the shape functions at the point of the
    curved facet where it sits, so positions come out exactly; a node in the hole is left out."""
    mesh = tc.plate_with_hole(12, curved=True)
    plan, relation, report = tc.build_tie(mesh, CONES, tie_method="collocation", tie_dependent="b")
    assert plan.geometry.curved_ind.sum() == 12
    on_curved = plan.geometry.curved_ind[plan.points.facet]
    assert on_curved.any()
    assert linear_error(mesh, relation) <= 1e-13 and row_sum_error(relation) <= 1e-13
    radius = np.linalg.norm(mesh.nodes[np.setdiff1d(np.unique(sides(mesh, plan)[0]), relation.dependent), :2], axis=1)
    assert radius.size == report.n_total - report.n_tied > 0 and radius.max() < 0.6


def test_mortar_weights_with_curved_edges_against_brute_force():
    """The mortar integrals over a boss with a curved rim, done again by a dense sum over every facet: the points are
    mapped with the quadratic map and looked up on the plate one by one. The sum has the error of its step where a point
    crosses from one facet of the plate to the next: measured against the reference of ``tie_oracle``, 1.1e-5 with 40
    steps along an edge and 7e-7 with the 80 taken here. The weights are 3.9e-6 from the sum (1.4e-5 with four
    divisions in place of eight). Weights made with straight chords are wrong by 0.12."""
    mesh = tc.round_boss(12, curved=True)
    plan, relation, _ = tc.build_tie(mesh, CONES)
    dep, ind = sides(mesh, plan)
    x, n = mesh.nodes[:, :2], 80
    small, weight = oracle.gauss_triangle(3)
    corners = np.array([[(i, j), (i + 1, j), (i, j + 1)] for i in range(n) for j in range(n - i)]
                       + [[(i + 1, j + 1), (i, j + 1), (i + 1, j)] for i in range(n - 1) for j in range(n - 1 - i)]) / n
    rs = (corners[:, None, 0] + small[None, :, :1] * (corners[:, None, 1] - corners[:, None, 0])
          + small[None, :, 1:] * (corners[:, None, 2] - corners[:, None, 0])).reshape(-1, 2)
    weight = np.tile(weight, len(corners)) / n**2
    step = 1e-4  # the shape functions are quadratic, so central differences are exact
    slopes = [(oracle.shape(rs + step * e) - oracle.shape(rs - step * e)) / (2.0 * step) for e in np.eye(2)]
    mortar, row = np.zeros((relation.dependent.size, mesh.n_nodes)), np.searchsorted(relation.dependent, dep)
    for d, facet in enumerate(dep):
        where, (along_r, along_s) = oracle.shape(rs) @ x[facet], (slope @ x[facet] for slope in slopes)
        measure = weight * np.abs(along_r[:, 0] * along_s[:, 1] - along_r[:, 1] * along_s[:, 0])
        at = oracle.modified(rs)
        dual = at @ (np.diag(measure @ at) @ np.linalg.inv(np.einsum("q,qi,qk->ik", measure, at, at))).T
        left = np.ones(len(rs), dtype=bool)
        for other in ind:
            local = oracle.reference_coordinates(x[other[:3]], where)
            here = left & (np.minimum(local.min(axis=1), 1.0 - local.sum(axis=1)) >= -1e-12)
            if here.any():
                left &= ~here
                block = np.einsum("q,qi,qk->ik", measure[here], dual[here], oracle.shape(local[here]))
                np.add.at(mortar, (row[d][:, None], other[None, :]), block)
        assert not left.any()
    basis = relation.nodal_from_area_basis.toarray()
    expected = basis @ (mortar / mortar.sum(axis=1)[:, None])
    error = np.abs(relation.weights.toarray() - expected).max()
    straight = tc.build_tie(tc.round_boss(12, curved=False), CONES)[1]
    assert error <= 1e-5 and np.abs(straight.weights.toarray() - expected).max() >= 0.1
    assert np.abs(expected - round_reference("boss 12").weights).max() <= 2e-6  # the two independent calculations agree


# ------------------------------------------------------------------- how finely a curved facet is cut, and the cost
#: rims of two slices of a round face of 0.6 rad -> the cutting their facets get. The mid-side nodes of the rims are
#: 0.019 and 0.013 of an edge off the middle (half the divisions), and 0.0047 and 0.0031 (a quarter of them).
SLICES = {(4, 6): "half", (16, 24): "quarter"}


@pytest.mark.parametrize("rims", SLICES)
@pytest.mark.parametrize("dependent", ["a", "b"])
def test_edges_that_are_curved_only_a_little_are_cut_in_fewer_parts_and_as_well(rims, dependent):
    """Measured: the weights are off by 2.6e-6 at most on the first pair of slices and by 1.1e-6 on the second."""
    mesh = tc.round_sectors(*rims, 0.6)
    plan, relation, report = tc.build_tie(mesh, CONES, tie_dependent=dependent)
    for face in (tc.CONE_A, tc.CONE_B):
        tris = tc.side_tris(mesh, [face])
        corners, mid = mesh.nodes[tris[:, [0, 1, 2]]], mesh.nodes[tris[:, 3:]]
        off = np.linalg.norm(mid - 0.5 * (corners + corners[:, [1, 2, 0]]), axis=2) / np.linalg.norm(corners[:, [1, 2, 0]] - corners, axis=2)
        low, high = {"half": (0.005, 0.02), "quarter": (0.0, 0.005)}[SLICES[rims]]  # SLIGHT_CURVE and a quarter of it
        assert low < off.max() < 0.95 * high
    reference = oracle.curved_mortar_reference(mesh.nodes, *sides(mesh, plan))
    tc.assert_as_the_reference(relation, report, reference, 1e-5)
    assert row_sum_error(relation) <= 1e-13 and linear_error(mesh, relation) <= 1e-12


@pytest.mark.parametrize("share, tiles, chords", [(0.0201, 120, 64), (0.0199, 44, 32), (0.00503, 44, 32), (0.00497, 18, 16)])
def test_how_many_tiles_a_facet_with_one_curved_edge_is_cut_in(share, tiles, chords):
    """A facet cut in n parts along each edge has n squared cells; each of the n cells on the curved edge is halved
    ``RIM_HALVINGS`` times there (3). n is ``CURVED_DIVISIONS`` (8), half of it where the mid-side node is no more than
    ``SLIGHT_CURVE`` (0.02) of the edge off the middle, and a quarter of it at a quarter of that."""
    mesh = tc.two_blocks()
    tris = tc.side_tris(mesh, [tc.UPPER_BOTTOM])[:1]
    edge = mesh.nodes[tris[0, 1]] - mesh.nodes[tris[0, 0]]
    curved = tc.moved_node(mesh, int(tris[0, 3]), share * np.array([-edge[1], edge[0], 0.0]))  # the first edge, in the plane
    nodes = curved.nodes
    cut = ties._tiles(curved, tris, ties.CURVED_DIVISIONS, ties.RIM_HALVINGS)
    assert cut.curved.all() and len(cut.ref) == len(cut.corners) == tiles and not cut.facet.any()
    assert ((cut.ref[:, :, 1] == 0.0).sum(axis=1) == 2).sum() == chords  # tiles with a side on the curved edge
    e1, e2 = cut.ref[:, 1] - cut.ref[:, 0], cut.ref[:, 2] - cut.ref[:, 0]
    assert abs(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() - 1.0) <= 1e-14  # they fill the reference triangle
    assert np.abs(cut.corners - np.einsum("tck,ki->tci", oracle.shape(cut.ref), nodes[tris[0]])).max() <= 1e-16  # and lie on the facet
    # a straight facet stays one tile
    whole = ties._tiles(mesh, tris, ties.CURVED_DIVISIONS, ties.RIM_HALVINGS)
    assert not whole.curved.any() and len(whole.ref) == 1
    assert (ties.CURVED_DIVISIONS, ties.RIM_HALVINGS, ties.SLIGHT_CURVE) == (8, 3, 0.02)


def test_a_joint_of_rims_only_is_built_in_seconds():
    """Two rings of 360 and 250 curved edges, one row of facets wide: every one of the 1220 facets has a curved edge on a
    rim. The time is that of the processor, which other programs do not lengthen: measured 5.2 s, and 23 s before the
    facets were cut by their curvature, integrated once and searched from a near start. One slow run is run again."""
    mesh = tc.round_rings(360, 250)
    for _ in range(2):
        start = time.process_time()
        plan, relation, report = tc.build_tie(mesh, CONES)
        spent = time.process_time() - start
        if spent <= 15.0:
            break
    assert spent <= 15.0
    geo = plan.geometry
    assert geo.curved_dep.all() and geo.curved_ind.all() and geo.curved_dep.size + geo.curved_ind.size == 1220
    assert row_sum_error(relation) <= 1e-13 and linear_error(mesh, relation) <= 1e-12
    # the two rings have the same area, and what they have in common is 1.3e-6 less: their rims are not the same curves
    area = tc.circle_area(360, 1.0, curved=True) - tc.circle_area(360, 0.9, curved=True)
    assert abs(tc.circle_area(250, 1.0, curved=True) - tc.circle_area(250, 0.9, curved=True) - area) <= 1e-8 * area
    assert -4e-6 * area <= relation.area.sum() - area <= 0.0
    assert plan.least_cover >= 1.0 - 1e-5 and 0.0 < report.transfer_defect <= 2e-6 and report.largest_weight <= 1.5


# --------------------------------------------------------------------------------------------- pairing
def pairing_points(mesh, pairing) -> tuple[np.ndarray, np.ndarray]:
    """The integration points of a pairing in space, once on the dependent side and once on the other."""
    return tuple(np.einsum("nk,nki->ni", oracle.shape(at), mesh.nodes[mesh.tris[facet]])
                 for at, facet in ((pairing.at_dependent, pairing.facet_dependent), (pairing.at_independent, pairing.facet_independent)))


def pairing_loads(mesh, pairing) -> tuple[np.ndarray, np.ndarray]:
    """Nodal forces of a unit pressure on the paired part, spread over the nodes of either side."""
    return tuple(np.bincount(mesh.tris[facet].ravel(), weights=(pairing.weight[:, None] * oracle.shape(at)).ravel(), minlength=mesh.n_nodes)
                 for at, facet in ((pairing.at_dependent, pairing.facet_dependent), (pairing.at_independent, pairing.facet_independent)))


def covered_areas(mesh, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Area of each flat facet of ``first`` that lies on facets of ``second``, both in a plane z = const: cut by Qhull."""
    out = np.zeros(len(first))
    for k, facet in enumerate(first):
        for other in second:
            corners = oracle.overlap(mesh.nodes[facet[:3], :2], mesh.nodes[other[:3], :2])
            if corners is not None:
                out[k] += 0.5 * abs(corners[:, 0] @ np.roll(corners[:, 1], -1) - corners[:, 1] @ np.roll(corners[:, 0], -1))
    return out


@pytest.mark.parametrize("gap", [0.0, 1e-4 * SIDE])
@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("method", ["mortar", "collocation"])
def test_the_pairing_of_two_blocks(gap, turned, method):
    flat = tc.two_blocks(gap=gap)
    mesh = tc.moved(flat, TURN, OFFSET) if turned else flat
    plan = ties.plan_ties(mesh, tc.tie_study(extra={"tie_method": method}))[0]
    pairing = ties.tie_pairing(mesh, plan)
    assert isinstance(pairing, ties.TiePairing) and (pairing.index, pairing.dependent) == (0, "b")
    n = pairing.weight.size
    assert pairing.at_dependent.shape == pairing.at_independent.shape == (n, 2)
    assert pairing.facet_dependent.shape == pairing.facet_independent.shape == (n,)
    assert np.array_equal(pairing.tris_dependent, mesh.face_tris([tc.UPPER_BOTTOM]))
    assert np.array_equal(pairing.tris_independent, mesh.face_tris([tc.LOWER_TOP]))
    assert np.isin(pairing.facet_dependent, pairing.tris_dependent).all() and np.isin(pairing.facet_independent, pairing.tris_independent).all()
    for at in (pairing.at_dependent, pairing.at_independent):  # every point lies on its facet
        assert min(at.min(), (1.0 - at.sum(axis=1)).min()) >= -1e-13
    # the weights are areas and add up to the area the two sides have in common
    assert pairing.weight.min() > 0.0 and abs(pairing.weight.sum() - SIDE**2) <= 1e-13 * SIDE**2
    # the two points of a pair are one place, seen from either side: apart by the gap, along the normal of the joint
    on_dep, on_ind = pairing_points(mesh, pairing)
    normal = TURN @ [0.0, 0.0, 1.0] if turned else np.array([0.0, 0.0, 1.0])
    assert np.abs(on_dep - on_ind - gap * normal).max() <= 1e-13 * SIDE
    assert np.abs(pairing.cover_dependent - 1.0).max() <= 1e-12 and np.abs(pairing.cover_independent - 1.0).max() <= 1e-12
    assert pairing.cover_dependent.shape == pairing.tris_dependent.shape and pairing.cover_independent.shape == pairing.tris_independent.shape
    # nothing in it is about displacements: the product of any field of one side and any field of the other is integrated,
    # here two fields of degree 2 in the plane of the joint, against a Gauss-Legendre rule on the square
    def first(x):
        return 1.0 + 2.0 * x[..., 0] - x[..., 1] + 3.0 * x[..., 0] * x[..., 1] + x[..., 0] ** 2

    def second(x):
        return 0.5 - x[..., 0] + 2.0 * x[..., 1] ** 2 - x[..., 0] * x[..., 1]

    u, v = first(flat.nodes / SIDE), second(flat.nodes / SIDE)
    value = pairing.weight @ (np.einsum("nk,nk->n", oracle.shape(pairing.at_dependent), u[mesh.tris[pairing.facet_dependent]])
                              * np.einsum("nk,nk->n", oracle.shape(pairing.at_independent), v[mesh.tris[pairing.facet_independent]]))
    at, weight = np.polynomial.legendre.leggauss(4)
    grid = np.stack(np.meshgrid(0.5 * (at + 1.0), 0.5 * (at + 1.0), indexing="ij"), axis=-1)
    exact = SIDE**2 * np.einsum("i,j,ij->", 0.5 * weight, 0.5 * weight, first(grid) * second(grid))
    assert abs(value - exact) <= 1e-13 * abs(exact)
    # the nodal forces of a pressure come out of it as well
    for load, face in zip(pairing_loads(mesh, pairing), (tc.UPPER_BOTTOM, tc.LOWER_TOP), strict=True):
        direct = oracle.pressure_loads(mesh.nodes, tc.side_tris(mesh, [face]))
        assert np.abs(load - direct).max() <= 1e-13 * direct.max()


def test_the_pairing_of_a_joint_that_is_covered_in_part():
    """The upper block is shifted by 0.4 of a side: 0.6 of either side lies on the other, and facets of both sides are
    cut by the rim of the other. A mortar tie is refused for it; the pairing is made from a plan for collocation."""
    mesh = tc.two_blocks(shift=(0.4 * SIDE, 0.0))
    plan = ties.plan_ties(mesh, tc.tie_study(extra={"tie_method": "collocation"}))[0]
    pairing = ties.tie_pairing(mesh, plan)
    dep, ind = sides(mesh, plan)
    assert abs(pairing.weight.sum() - 0.6 * SIDE**2) <= 1e-13 * SIDE**2
    on_dep, on_ind = pairing_points(mesh, pairing)
    assert np.abs(on_dep - on_ind).max() <= 1e-13 * SIDE
    assert on_dep[:, 0].min() >= 0.4 * SIDE and on_dep[:, 0].max() <= SIDE
    for cover, own, other in ((pairing.cover_dependent, dep, ind), (pairing.cover_independent, ind, dep)):
        expected = covered_areas(mesh, own, other) / oracle.facet_areas(mesh.nodes, own)
        assert np.abs(cover - expected).max() <= 1e-12
        assert (expected >= 1.0 - 1e-12).any() and ((expected > 0.01) & (expected < 0.99)).any()
    assert (pairing.cover_dependent == 0.0).any() or (pairing.cover_independent == 0.0).any()  # facets beyond the rim
    load, direct = oracle.overlap_loads(mesh.nodes, dep, ind)
    for mine, expected in zip(pairing_loads(mesh, pairing), (load, direct), strict=True):
        assert np.abs(mine - expected).max() <= 1e-13 * expected.max()


def test_the_pairing_takes_the_degree_of_its_rule_and_refuses_what_it_cannot_make():
    mesh = tc.two_blocks()
    plan = ties.plan_ties(mesh, tc.tie_study())[0]
    field = (mesh.nodes[:, 0] / SIDE) ** 2
    exact = SIDE**2 / 5.0  # of the fourth power of x over the square

    def fourth_power(pairing) -> float:
        return float(pairing.weight @ (np.einsum("nk,nk->n", oracle.shape(pairing.at_dependent), field[mesh.tris[pairing.facet_dependent]])
                                       * np.einsum("nk,nk->n", oracle.shape(pairing.at_independent), field[mesh.tris[pairing.facet_independent]])))

    sizes = {degree: ties.tie_pairing(mesh, plan, degree).weight.size for degree in (1, 2, 4, 8)}
    assert sizes[1] <= sizes[2] < sizes[4] < sizes[8] and ties.tie_pairing(mesh, plan).weight.size == sizes[4]
    for degree in (1, 2, 4, 8):
        pairing = ties.tie_pairing(mesh, plan, degree)
        assert abs(pairing.weight.sum() - SIDE**2) <= 1e-13 * SIDE**2
        assert (abs(fourth_power(pairing) - exact) <= 1e-13 * exact) == (degree >= 4)
    for degree in (0, 9, 2.0, True, "4"):
        with pytest.raises(InputError) as caught:
            ties.tie_pairing(mesh, plan, degree)
        assert caught.value.code == "bad_tie_degree" and caught.value.hint
    welded = tc.welded(tc.two_blocks(lower=(2, 2, 1), upper=(2, 2, 1)))
    with pytest.raises(InputError) as caught:
        ties.tie_pairing(welded, ties.plan_ties(welded, tc.tie_study())[0])
    assert caught.value.code == "bad_tie_plan" and caught.value.hint


@pytest.mark.parametrize("rims, dependent", [((8, 12), "a"), ((16, 24), "b")])
def test_the_pairing_of_round_faces_with_curved_rims(rims, dependent):
    """Measured against the reference: the common area to 1.8e-6 and 3.3e-6, the nodal forces of a pressure to 2.7e-5 and
    1.4e-5 of the largest, the covered shares to 7e-6 and 1.4e-5. A point may be counted for the facet beside the one it
    lies on (see ``tie_pairing``): by 3.6e-3 of a facet at the rim of 8 edges."""
    mesh, reference = pads_reference(rims, dependent)
    gate = PAD_GATES[rims]
    plan = ties.plan_ties(mesh, tc.tie_study(CONES, extra={"tie_dependent": dependent}))[0]
    pairing = ties.tie_pairing(mesh, plan)
    dep, ind = sides(mesh, plan)
    assert pairing.weight.min() > 0.0
    assert abs(pairing.weight.sum() - reference.covered.sum()) <= gate / 3.0 * reference.covered.sum()
    on_dep, on_ind = pairing_points(mesh, pairing)
    assert np.abs(on_dep - on_ind).max() <= 1e-13
    assert min(pairing.at_dependent.min(), (1.0 - pairing.at_dependent.sum(axis=1)).min()) >= -1e-13
    assert min(pairing.at_independent.min(), (1.0 - pairing.at_independent.sum(axis=1)).min()) >= -6e-3
    for mine, expected in zip(pairing_loads(mesh, pairing), (reference.load_dep, reference.load_ind), strict=True):
        assert np.abs(mine - expected).max() <= gate * expected.max()
    assert np.abs(pairing.cover_dependent - reference.covered / oracle.facet_areas(mesh.nodes, dep)).max() <= gate
    assert np.array_equal(pairing.cover_dependent, plan.geometry.cover)  # the plan says the same
    other = pads_reference(rims, "b" if dependent == "a" else "a")[1]
    assert np.abs(pairing.cover_independent - other.covered / oracle.facet_areas(mesh.nodes, ind)).max() <= gate
