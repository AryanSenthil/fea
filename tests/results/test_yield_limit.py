"""Nodal stress in yielded material: nothing above what the material can carry, and everything below it untouched."""

import numpy as np
import pytest

from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.results import von_mises
from fea.core.testing import box_mesh
from fea.results.yield_limit import (
    AT_YIELD,
    CHECK_SMALL_STRAIN,
    NODES,
    POINTS,
    SMALL_STRAIN_LIMIT,
    current_yield_stress,
    limit_text,
    limit_to_yield,
    perfectly_plastic_text,
    small_strain_check,
    summary_entries,
)

SY = 250e6
EPP = Material(name="epp", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0, yield_strength=SY)
HARD = Material(name="hard", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0, plastic_curve=[(SY, 0.0), (350e6, 0.1)])
ELASTIC = Material(name="elastic", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0)


def _mesh(two_bodies: bool = False) -> Mesh:
    box = box_mesh((2.0, 1.0, 1.0), (4, 2, 2))
    if not two_bodies:
        return box
    right = box.nodes[box.tets[:, :4]].mean(axis=1)[:, 0] > 1.0
    mesh = Mesh(nodes=box.nodes, tets=box.tets, tet_body=np.where(right, 2, 1).astype(box.tet_body.dtype), tris=box.tris,
                tri_face=box.tri_face, tri_tet=box.tri_tet, tri_local=box.tri_local)
    mesh.validate()
    return mesh


def _fields(mesh: Mesh, top: float, seed: int = 3):
    """A nodal stress whose von Mises stress runs from 0 to ``top`` along x, with a mean stress, and integration points at yield."""
    rng = np.random.default_rng(seed)
    stress = rng.normal(size=(mesh.n_nodes, 6))
    stress *= (top * mesh.nodes[:, 0] / 2.0 / np.maximum(von_mises(stress), 1e-30))[:, None]
    stress[:, :3] += 40e6  # a mean stress, which a limit on von Mises must leave alone
    at_points = np.zeros((mesh.n_tets, 4, 6))
    at_points[..., 0] = SY * np.linspace(0.2, 1.0, mesh.n_tets)[:, None]
    plastic = np.zeros((mesh.n_tets, 4))
    plastic[-1] = 1e-3
    return stress, at_points, plastic


def test_values_above_what_the_points_hold_are_cut_back_and_the_rest_is_untouched():
    mesh = _mesh()
    stress, at_points, plastic = _fields(mesh, 330e6)
    assert von_mises(stress).max() > 1.3 * SY  # the fault: a nodal value the material cannot have
    out, limit = limit_to_yield(mesh, stress, {1: EPP}, plastic, at_points)
    size, before = von_mises(out), von_mises(stress)
    assert size.max() <= von_mises(at_points).max() == SY
    assert size.max() == pytest.approx(SY, rel=1e-12)
    over = before > SY
    assert over.any() and np.array_equal(limit.limited, over)
    assert np.array_equal(out[~over], stress[~over])  # bit for bit
    # the mean stress and the direction of the deviator stay
    assert out[over, :3].mean(axis=1) == pytest.approx(stress[over, :3].mean(axis=1), rel=1e-12)
    mean = stress[:, :3].mean(axis=1, keepdims=True)
    dev_in = np.hstack([stress[:, :3] - mean, stress[:, 3:]])
    dev_out = np.hstack([out[:, :3] - mean, out[:, 3:]])
    assert dev_out[over] == pytest.approx(dev_in[over] * (size[over] / before[over])[:, None], rel=1e-9)
    assert limit.yielded and limit.peak_source == POINTS and limit.from_points == {1: True}
    assert limit.peak_before == before.max() and limit.peak == size.max()
    record = limit.record()
    assert record["nodes_limited"] == int(over.sum()) and record["limit"] == {"1": SY} and record["limit_from"] == {"1": POINTS}
    assert "cut back to 250 MPa in body 1 (the largest stress at its integration points)" in limit_text(record)
    assert stress is not out and von_mises(stress).max() > 1.3 * SY  # the input is not written to


def test_an_elastic_result_is_handed_back_as_it_is():
    mesh = _mesh()
    stress, at_points, _ = _fields(mesh, 0.8 * SY)
    out, limit = limit_to_yield(mesh, stress, {1: EPP}, np.zeros((mesh.n_tets, 4)), 0.8 * at_points)
    assert out is stress and not limit.yielded and limit.peak_source is None and not limit.limited.any()
    # changed in the fourth round: a result with a peak stress says where it was read, also when nothing yielded
    assert summary_entries([limit.record()]) == {"peak_stress_source": "nodes"} and limit_text(limit.record()) is None
    assert summary_entries([limit.record()], stress=False) == {}
    # no plastic law at all (plasticity off, or a material without yield data): nothing is limited, however high
    high, _, _ = _fields(mesh, 5.0 * SY)
    for laws in ({}, {1: ELASTIC}):
        out, limit = limit_to_yield(mesh, high, laws, np.zeros(mesh.n_nodes), None)
        assert out is high and not limit.yielded and limit.limits == {}


def test_before_any_point_yields_and_without_point_values_the_limit_is_the_yield_stress():
    mesh = _mesh()
    stress, at_points, plastic = _fields(mesh, 280e6)
    # the fit passes the yield stress at the surface while the points are still below it
    out, limit = limit_to_yield(mesh, stress, {1: EPP}, np.zeros_like(plastic), 0.9 * at_points)
    assert von_mises(out).max() == pytest.approx(SY, rel=1e-12) and von_mises(out).max() <= SY
    assert limit.from_points == {1: False} and limit.yielded and limit.peak_source == NODES
    assert "(its yield stress)" in limit_text(limit.record())
    # points just short of the yield stress count as being at yield (a finite-strain model stores the Cauchy stress)
    near = at_points * (AT_YIELD + 0.005)
    out, limit = limit_to_yield(mesh, stress, {1: EPP}, plastic, near)
    assert limit.from_points == {1: True} and von_mises(out).max() <= von_mises(near).max() < SY
    # a run that kept no point values, with the plastic strain at the nodes
    nodal = np.zeros(mesh.n_nodes)
    nodal[0] = 1e-3
    out, limit = limit_to_yield(mesh, stress, {1: EPP}, nodal, None)
    assert von_mises(out).max() <= SY and limit.from_points == {1: False} and limit.peak_source == NODES


def test_a_hardening_material_is_limited_at_the_stress_its_curve_has_reached():
    assert current_yield_stress(HARD, 0.0) == SY and current_yield_stress(HARD, 0.05) == pytest.approx(300e6)
    assert current_yield_stress(HARD, 0.5) == 350e6 and current_yield_stress(EPP, 0.3) == SY and current_yield_stress(ELASTIC) is None
    assert perfectly_plastic_text(EPP) == "no hardening curve, so perfectly plastic at 250 MPa"
    assert perfectly_plastic_text(HARD) is None and perfectly_plastic_text(ELASTIC) is None
    mesh = _mesh()
    stress, at_points, plastic = _fields(mesh, 400e6)
    plastic[-1] = 0.05
    out, limit = limit_to_yield(mesh, stress, {1: HARD}, plastic, 0.5 * at_points)  # unloaded again: the points are far below
    assert limit.limits == {1: pytest.approx(300e6)} and von_mises(out).max() == pytest.approx(300e6, rel=1e-12)
    out, limit = limit_to_yield(mesh, stress, {1: HARD}, plastic, at_points * 300e6 / SY)
    assert limit.from_points == {1: True} and von_mises(out).max() <= 300e6 * (1 + 1e-12)


def test_only_the_bodies_that_can_yield_are_limited_and_not_their_border_to_one_that_cannot():
    mesh = _mesh(two_bodies=True)
    stress, at_points, plastic = _fields(mesh, 330e6)
    stress = stress[::-1].copy()  # the high values in body 1, at x = 0
    assert von_mises(stress)[mesh.nodes[:, 0] < 0.4].max() > SY
    out, limit = limit_to_yield(mesh, stress, {1: EPP}, np.zeros_like(plastic), at_points)
    in_one = np.zeros(mesh.n_nodes, dtype=bool)
    in_one[mesh.tets[mesh.tet_body == 1]] = True
    in_two = np.zeros(mesh.n_nodes, dtype=bool)
    in_two[mesh.tets[mesh.tet_body == 2]] = True
    assert set(limit.limits) == {1} and not limit.limited[in_two].any()
    assert np.array_equal(out[in_two], stress[in_two])  # the elastic body and the nodes it shares
    assert von_mises(out)[in_one & ~in_two].max() <= SY and limit.limited[in_one & ~in_two].any()


def test_the_summary_names_where_the_peak_comes_from():
    mesh = _mesh()
    stress, at_points, plastic = _fields(mesh, 330e6)
    _, yielded = limit_to_yield(mesh, stress, {1: EPP}, plastic, at_points)
    _, elastic = limit_to_yield(mesh, 0.1 * stress, {1: EPP}, np.zeros_like(plastic), 0.1 * at_points)
    entries = summary_entries([elastic.record(), None, yielded.record()])
    assert entries["peak_stress_source"] == "integration_points" and entries["yield_limit"] == yielded.record()
    # yielded, and the highest nodal value is one that stands as fitted
    low, _, _ = _fields(mesh, 0.5 * SY)
    _, standing = limit_to_yield(mesh, low, {1: EPP}, plastic, at_points)
    assert standing.yielded and not standing.limited.any()
    assert summary_entries([standing.record()])["peak_stress_source"] == "nodes"
    assert summary_entries([]) == summary_entries([None]) == {"peak_stress_source": "nodes"}  # no plastic law: the nodes as fitted
    assert summary_entries([], stress=False) == {}  # a result without a stress has no source of its peak


def test_just_past_first_yield_the_note_does_not_say_that_material_has_yielded():
    """The fit passes the yield stress at the surface before a point inside yields: 'has yielded' beside a plastic strain of 0."""
    mesh = _mesh()
    stress, at_points, plastic = _fields(mesh, 280e6)
    _, limit = limit_to_yield(mesh, stress, {1: EPP}, np.zeros_like(plastic), 0.9 * at_points)
    record = limit.record()
    assert record["yielded"] and record["plastic_strain"] == 0.0 and record["nodes_limited"] > 0
    said = limit_text(record)
    assert said.startswith("The fit that carries stresses to the nodes overshoots the yield stress: ")
    assert "were above it and were cut back to 250 MPa in body 1 (its yield stress). No integration point has yielded yet" in said
    assert "has yielded," not in said
    # with plastic strain it is the sentence it was, and a record of an earlier round (no 'plastic_strain') is read as before
    _, limit = limit_to_yield(mesh, stress, {1: EPP}, plastic, at_points)
    assert limit.record()["plastic_strain"] == 1e-3 and limit_text(limit.record()).startswith("Material has yielded, ")
    old = {k: v for k, v in record.items() if k != "plastic_strain"}
    assert limit_text(old).startswith("Material has yielded, ")


def test_at_the_edge_of_the_yielded_zone_a_node_is_held_to_what_the_elements_around_it_can_carry():
    """Before: one limit for the body, its most strained place, so a node at the front stood up to 50 MPa above the hardening
    curve at the plastic strain reached there (9 MPa at 17 of 18,626 nodes of a bracket)."""
    mesh = _mesh()
    strained = mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, 0] > 1.5  # the right quarter has hardened to 300 MPa
    plastic = np.where(strained, 0.05, 0.0)[:, None] * np.ones((1, 4))
    at_points = np.zeros((mesh.n_tets, 4, 6))
    at_points[..., 0] = np.where(strained, 300e6, 240e6)[:, None]
    stress = np.zeros((mesh.n_nodes, 6))
    stress[:, 0] = 290e6  # everywhere above the first yield stress and below what the body holds at most
    out, limit = limit_to_yield(mesh, stress, {1: HARD}, plastic, at_points)
    assert limit.limits == {1: 300e6} and limit.from_points == {1: True}
    near = np.zeros(mesh.n_nodes, dtype=bool)
    near[mesh.tets[strained]] = True
    size = von_mises(out)
    assert np.array_equal(out[near], stress[near])  # a node of a hardened element can carry 290 MPa
    assert (~near).any() and size[~near].max() == pytest.approx(SY, rel=1e-12) and size[~near].max() <= SY  # the rest: first yield
    assert np.array_equal(limit.limited, ~near) and limit.peak == 290e6 and limit.peak_source == NODES
    assert "or to what the elements at the node can carry where that is less" in limit_text(limit.record())
    # an element whose points hold more than its curve says (a finite-strain model stores the Cauchy stress) is taken at its points
    at_points[..., 0] = np.where(strained, 300e6, 260e6)[:, None]
    out, _ = limit_to_yield(mesh, stress, {1: HARD}, plastic, at_points)
    assert von_mises(out)[~near].max() == pytest.approx(260e6, rel=1e-12)
    # plastic strain at the nodes, and no point values (CalculiX without them): the largest of the nodes of the elements around
    nodal = np.where(near, 0.05, 0.0)
    out, limit = limit_to_yield(mesh, stress, {1: HARD}, nodal, None)
    touching = np.zeros(mesh.n_nodes, dtype=bool)
    touching[mesh.tets[near[mesh.tets].any(axis=1)]] = True
    assert np.array_equal(limit.limited, ~touching) and von_mises(out)[~touching].max() <= SY


def test_the_yield_stress_of_many_strains_is_that_of_each():
    from fea.results.yield_limit import _yield_stress_at

    dips = Material(name="dips", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0,
                    plastic_curve=[(SY, 0.0), (320e6, 0.02), (300e6, 0.05), (350e6, 0.2)])
    strains = np.array([0.0, 1e-4, 0.02, 0.03, 0.05, 0.1, 0.2, 0.7])
    for law in (EPP, HARD, dips):
        assert _yield_stress_at(law, strains).tolist() == [current_yield_stress(law, float(a)) for a in strains]


def test_plasticity_without_large_deformation_warns_past_a_few_percent():
    assert SMALL_STRAIN_LIMIT == 0.05
    far = small_strain_check(0.47)
    assert far.name == CHECK_SMALL_STRAIN and far.status == "warn" and far.value == 0.47 and far.limit == SMALL_STRAIN_LIMIT
    assert "reached 47 %" in far.message and "holds to about 5 %" in far.message
    assert "Switch nonlinear.large_deformation on" in far.message
    near = small_strain_check(0.02)
    assert near.status == "pass" and "2 %" in near.message and "Switch" not in near.message
    assert small_strain_check(SMALL_STRAIN_LIMIT).status == "pass"
