"""A uniform pressure across a contact between meshes that do not match: stress, nodal pressure and total force, by hand.

Under a pressure on the top of guided blocks the exact answer is ``sigma = - P n n`` everywhere. Corner nodes of a six-node triangle
carry no load under a uniform pressure, which is the trap of these elements: the nodal pressure is looked at there too.
"""

from __future__ import annotations

import dataclasses

import contact_cases as cc
import numpy as np
import pytest
import tie_nl_cases as tc
from nonlinear_helpers import faces, pressure_vector, rotation_matrix

from fea.core.study import Displacement, Frictionless
from fea.nonlinear.follower import FollowerPressure

#: Of the pressure (tests 1, 2 and 3 of package A). Measured: stress 1e-12 (small) and 7e-11 (large), nodal pressure 1e-11.
UNIFORM_TOL = 1.0e-9
TURN = rotation_matrix((1.0, 2.0, 0.5), 0.6)


@pytest.mark.parametrize("following", ["a", "b"])
@pytest.mark.parametrize("turn", [None, TURN], ids=["flat", "tilted"])
@pytest.mark.parametrize("model", ["linear_elastic", "svk"])
def test_a_uniform_pressure_passes_a_contact(model, turn, following):
    """With large deformation the load follows the face, whose area changes; the pressure reported is per present area."""
    mesh = tc.two_blocks()
    mesh, normal = (mesh, np.array([0.0, 0.0, 1.0])) if turn is None else (tc.moved(mesh, turn), turn[:, 2])
    load = {"f_ext": pressure_vector(mesh, 12, cc.P)} if model == "linear_elastic" else {"follower": [FollowerPressure(mesh, [([12], cc.P)])]}
    result = cc.run(mesh, cc.guided(), model=model, contact_options={"following": following}, **load)
    for step in result.steps:
        pressure = step.value * cc.P
        assert cc.off_uniform(step, pressure, normal) < UNIFORM_TOL
        side = mesh.face_nodes(tc.LOWER_TOP if following == "a" else tc.UPPER_BOTTOM)
        nodal = step.node_fields["contact_pressure"]
        assert np.abs(nodal[side] / pressure - 1.0).max() < UNIFORM_TOL
        assert np.isnan(np.delete(nodal, side)).all()
        row, = step.meta["contacts"]
        opening = step.node_fields["contact_opening"][side]
        assert np.allclose(opening, opening[0], rtol=1e-9, atol=0.0) and opening[0] == pytest.approx(-row["max_overlap"], rel=1e-9)
        assert row["following"] == following and row["status"] == "closed" and row["max_pressure"] == pytest.approx(pressure, rel=UNIFORM_TOL)
        assert row["pressure_force_share"] == pytest.approx(1.0, rel=UNIFORM_TOL) and row["roughness"] < UNIFORM_TOL and row["slip_over_edge"] < 1e-9


@pytest.mark.parametrize("following", ["a", "b"])
def test_with_a_dead_load_the_stress_of_a_large_deformation_is_the_force_over_the_present_area(following):
    """The area is that of the top as it is, by the corners of the deformed face."""
    mesh = tc.two_blocks()
    result = cc.run(mesh, cc.guided(), model="svk", f_ext=pressure_vector(mesh, 12, 10 * cc.P), contact_options={"following": following})
    at = mesh.nodes + result.u
    size = np.ptp(at[mesh.face_nodes(12)], axis=0)
    pressure = 10 * cc.P * tc.SIDE**2 / (size[0] * size[1])
    assert abs(pressure / (10 * cc.P) - 1.0) > 1e-3  # the difference is there to be seen
    assert cc.off_uniform(result.steps[-1], pressure) < UNIFORM_TOL
    assert result.steps[-1].meta["contacts"][0]["max_pressure"] == pytest.approx(pressure, rel=UNIFORM_TOL)


@pytest.mark.parametrize("following", ["a", "b"])
@pytest.mark.parametrize("model", ["linear_elastic", "svk"])
def test_a_small_block_presses_on_a_large_one_with_its_load(model, following):
    """The force by hand is the pressure times the area of the small block, whichever side carries the points."""
    mesh = cc.small_on_large()
    spec = cc.study([Frictionless(faces=faces(1, 3, 5)), Displacement(faces=faces(12), ux=0.0, uy=0.0)])
    result = cc.run(mesh, spec, model=model, f_ext=pressure_vector(mesh, 12, cc.P), contact_options={"following": following})
    row, = result.steps[-1].meta["contacts"]
    want = cc.P * 0.01**2
    assert row["force"][2] == pytest.approx(-want, rel=UNIFORM_TOL)  # on side a, the large block below
    assert np.abs(np.add(row["force"], row["force_b"])).max() < 1e-12 * want
    bottom = result.steps[-1].node_fields["reaction_force"][mesh.face_nodes(5), 2].sum()
    assert bottom == pytest.approx(want, rel=UNIFORM_TOL)


@pytest.mark.parametrize("model", ["linear_elastic", "svk"])
def test_bodies_of_different_stiffness_pass_the_same_pressure(model):
    """Without lateral strain both halves are in one uniform state; the contact stiffness comes from the softer one."""
    materials = {1: cc.plain(200e9), 2: cc.plain(20e9)}
    mesh, spec = tc.two_blocks(), cc.guided(materials=materials)
    contacts = cc.contact_set(mesh, spec, finite=model == "svk")
    plan, = contacts.plans
    assert plan.soft_modulus == 20e9 and plan.stiffness == pytest.approx(10 * 20e9 / plan.edge, rel=1e-14)
    result = cc.run(mesh, spec, model=model, contacts=contacts, follower=[FollowerPressure(mesh, [([12], cc.P)])])
    assert cc.off_uniform(result.steps[-1], cc.P) < UNIFORM_TOL


@pytest.mark.parametrize("following", ["a", "b"])
def test_a_pressure_that_varies_linearly_is_exact_at_the_points_and_first_order_at_the_nodes(following):
    """The upper block is lowered so that the law gives p0 (1 + 0.6 x / side). The nodal pressure is a mean over the facets around a node
    (see ``ContactSet.fields``): its error at the rim halves with the size of the facets, and ``max_point_pressure`` is that of the law."""
    apart = []
    for cells in (1, 2, 4):
        mesh = tc.two_blocks(lower=(3 * cells, 2 * cells, 1), upper=(4 * cells, 3 * cells, 1))
        contacts = cc.contact_set(mesh, cc.guided(), following=following, stiffness=4.0e14)
        u = np.zeros((mesh.n_nodes, 3))
        want = cc.P * (1.0 + 0.6 * mesh.nodes[:, 0] / tc.SIDE)
        upper = tc.body_nodes(mesh, 2)
        u[upper, 2] = -want[upper] / 4.0e14
        side = mesh.face_nodes(tc.LOWER_TOP if following == "a" else tc.UPPER_BOTTOM)
        apart.append(np.abs(contacts.fields(u)["contact_pressure"][side] - want[side]).max() / cc.P)
        row, = contacts.report(u)
        place = np.einsum("na,na->n", contacts.shape, mesh.nodes[contacts.nodes][:, :, 0])
        assert np.abs(contacts.pressure(contacts.gap(u)) / (cc.P * (1.0 + 0.6 * place / tc.SIDE)) - 1.0).max() < UNIFORM_TOL
        assert row["max_point_pressure"] == pytest.approx(cc.P * (1.0 + 0.6 * place.max() / tc.SIDE), rel=UNIFORM_TOL)
        assert row["max_pressure"] < row["max_point_pressure"] < 1.6 * cc.P
    print(f"\nfollowing {following}: nodal pressure off by {[f'{100 * v:.2f} %' for v in apart]} of p0")
    assert apart[0] < 0.06 and apart[1] == pytest.approx(apart[0] / 2, rel=0.05) and apart[2] == pytest.approx(apart[1] / 2, rel=0.05)


def _dome(rise: float, lower, upper):
    """Two blocks, the lower side of the upper one bent up by ``rise`` at its corners (mid-side nodes on the paraboloid too)."""
    mesh = tc.two_blocks(lower=lower, upper=upper)
    nodes, top = mesh.nodes.copy(), tc.body_nodes(mesh, 2)
    out = 2.0 * ((nodes[top, :2] / tc.SIDE - 0.5) ** 2).sum(axis=1)
    nodes[top, 2] += rise * out * (2 * tc.HEIGHT - nodes[top, 2]) / tc.HEIGHT
    return dataclasses.replace(mesh, nodes=nodes, meta={})


def _node_gaps(mesh, u, side: int, other: int) -> np.ndarray:
    """How far (m) the nodes of a horizontal face are above another one, by the quadratic functions of the facet under each."""
    at, nodes, tris = mesh.nodes + u.reshape(-1, 3), mesh.face_nodes(side), mesh.tris[mesh.face_tris([other])]
    corner = mesh.nodes[tris[:, :3], :2]
    edges = np.stack([corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]], axis=2)
    ref = np.einsum("mij,nmj->nmi", np.linalg.inv(edges), mesh.nodes[nodes, None, :2] - corner[None, :, 0])
    under = np.minimum(ref.min(axis=2), 1.0 - ref.sum(axis=2)).argmax(axis=1)
    r, s = ref[np.arange(nodes.size), under].T
    t = 1.0 - r - s
    shape = np.column_stack([t * (2 * t - 1), r * (2 * r - 1), s * (2 * s - 1), 4 * r * t, 4 * r * s, 4 * s * t])
    return at[nodes, 2] - np.einsum("na,na->n", shape, at[tris[under], 2])


def field_force(contacts, u, nodal) -> float:
    """The sum over the points of the nodal pressure, by the functions of the mean, times the present area (N)."""
    from fea.fem.ties import TRI6_MODIFY

    at_points = np.einsum("na,na->n", contacts.shape @ TRI6_MODIFY.T, nodal[contacts.nodes])
    return float((contacts.weight * contacts._area_ratio(u) * at_points).sum())


@pytest.mark.parametrize(("inner", "outer", "following"), [((2, 5, 2), (3, 8, 3), "auto"), ((3, 16, 3), (3, 11, 2), "b"), ((3, 6, 3), (4, 8, 4), "a")])
@pytest.mark.parametrize("model", ["linear_elastic", "svk"])
@pytest.mark.parametrize("pressure", [1e6, 1e7, 1e8])
def test_lightly_loaded_rings_show_a_pressure(pressure, model, inner, outer, following):
    """Curved faces under a light load touch inside their facets, and every node can be farther open than the largest overlap: the field
    was zero everywhere under a force of 157 N. A contact that presses shows a pressure, most of its force is in the field, and
    ``pressure_force_share`` says how much. Measured: 0.72 to 1.004."""
    mesh = cc.rings(inner, outer)
    spec = cc.study([Frictionless(faces=faces(*cc.PLANES))], [cc.touching((cc.INNER_SIDE,), (cc.OUTER_SIDE,))])
    contacts = cc.contact_set(mesh, spec, finite=model == "svk", following=following)
    result = cc.run(mesh, spec, model=model, contacts=contacts, f_ext=pressure_vector(mesh, cc.BORE_FACE, pressure), steps=cc.steps_of(1.0))
    u, (row,) = result.u.reshape(-1), result.steps[-1].meta["contacts"]
    nodal = np.nan_to_num(result.steps[-1].node_fields["contact_pressure"])
    force = float((contacts.weight * contacts.pressure(contacts.gap(u))).sum())
    held = field_force(contacts, u, nodal) / force
    print(f"\n{pressure:.0e} Pa, {model}: closed {row['n_closed']} of {row['n_points']}, force {force:.4g} N, shown {held:.4f}, largest {row['max_pressure']:.3g} Pa")
    assert row["n_closed"] > 0 and 0.0 < row["max_pressure"] <= row["max_point_pressure"] and nodal.min() == 0.0
    assert row["pressure_force_share"] == pytest.approx(held, rel=1e-12) and 0.7 < held < 1.01


@pytest.mark.parametrize("following", ["a", "b"])
@pytest.mark.parametrize(("rise", "lower", "upper"), [(2e-6, (4, 4, 2), (6, 6, 2)), (2e-6, (6, 6, 2), (4, 4, 2)), (3e-5, (3, 3, 2), (5, 5, 2))])
def test_a_dome_presses_where_it_touches_and_nowhere_pulls(rise, lower, upper, following):
    """Partly closed. No nodal pressure is negative, and none is left at a node that is open by more than the largest overlap. Some of these
    joints have slivers of round-off between edges that nearly coincide: the run ended in a singular matrix or in a failed SVD on them."""
    mesh, spec = _dome(rise, lower, upper), cc.guided()
    contacts = cc.contact_set(mesh, spec, following=following)
    assert contacts.weight.min() > 1e-15 * contacts.weight.max()
    result = cc.run(mesh, spec, contacts=contacts, f_ext=pressure_vector(mesh, 12, 1e7), steps=cc.steps_of(1.0))
    row, = result.steps[-1].meta["contacts"]
    assert row["status"] == "partly closed" and row["force"][2] == pytest.approx(-1e7 * tc.SIDE**2, rel=1e-7)
    side, other, sign = (tc.LOWER_TOP, tc.UPPER_BOTTOM, -1.0) if following == "a" else (tc.UPPER_BOTTOM, tc.LOWER_TOP, 1.0)
    nodal, gap = result.steps[-1].node_fields["contact_pressure"][mesh.face_nodes(side)], sign * _node_gaps(mesh, result.u, side, other)
    far = gap > 1.001 * row["max_overlap"]
    assert far.sum() > 5 and nodal[far].max() == 0.0 and np.nanmin(nodal) == 0.0
    assert np.nanmax(nodal) == row["max_pressure"] <= row["max_point_pressure"]
    # what was taken away at the open nodes is missing in the field, and the row says so
    assert row["pressure_force_share"] == pytest.approx(field_force(contacts, result.u.reshape(-1), np.nan_to_num(result.steps[-1].node_fields["contact_pressure"]))
                                                        / abs(row["force"][2]), rel=1e-6) and 0.85 < row["pressure_force_share"] < 1.0
