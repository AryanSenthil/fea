"""Moments of the loads against those of the reactions, and the reactions of edge supports. Expected values by hand.

The bar is L x W x H = 1 x 0.2 x 0.1 m with a corner at the origin, so moments are taken about its centre (0.5, 0.1, 0.05).
"""

import dataclasses
import json

import numpy as np
import pytest

from fea.core.geometry import BodiesById, EdgesBetween, FacesById, FacesByName
from fea.core.materials import get_material
from fea.core.mesh import Mesh
from fea.core.results import Provenance, ResultSet, ResultStep
from fea.core.study import (
    Contact,
    Displacement,
    EdgeDisplacement,
    Fixed,
    ForceLoad,
    Gravity,
    MaterialAssignment,
    MomentLoad,
    NonlinearOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.results import query
from fea.studies.run import run_study

L, W, H = 1.0, 0.2, 0.1
CENTRE = [0.5, 0.1, 0.05]
STEEL = {1: get_material("steel")}


def faces(*names):
    return FacesById(ids=[BOX_FACES[n] for n in names])


def edge(a, b, **held):
    return EdgeDisplacement(edges=EdgesBetween(faces_a=faces(a), faces_b=faces(b)), **held)


def bar(n=(8, 2, 2)):
    return box_mesh((L, W, H), n)


def spec(loads, supports=None, kind="static", bodies=(1,), solver=None, **more):
    return StudySpec(name="bar", type=kind, materials=[MaterialAssignment(bodies=BodiesById(ids=list(bodies)), material="steel")], loads=loads,
                     supports=[Fixed(faces=faces("x0"))] if supports is None else supports, solver=solver or SolverOptions(device="cpu"), **more)


def solved(mesh, study, materials=STEEL):
    result = run_study(mesh, study, materials, confidence=False)
    return result, query.result_summary(result, mesh, materials)


def says_moments(summary):
    return any("moments of the reactions do not balance" in n for n in summary["notes"])


# --------------------------------------------------------------------------------------------- two bodies that touch
def test_contact_between_bodies_cancels_and_the_note_says_so():
    """1000 N down on the upper of two stacked blocks: the floor holds 1000 N. The contact between them acts on both, so nothing is missing."""
    low, top = box_mesh((0.1, 0.1, 0.05), (2, 2, 1)), box_mesh((0.1, 0.1, 0.05), (2, 2, 1), origin=(0.0, 0.0, 0.05))
    mesh = Mesh(nodes=np.vstack([low.nodes, top.nodes]), tets=np.vstack([low.tets, top.tets + low.n_nodes]), tet_body=np.r_[low.tet_body, top.tet_body + 1],
                tris=np.vstack([low.tris, top.tris + low.n_nodes]), tri_face=np.r_[low.tri_face, top.tri_face + 6],
                tri_tet=np.r_[low.tri_tet, top.tri_tet + low.n_tets], tri_local=np.r_[low.tri_local, top.tri_local])
    up = FacesById(ids=[BOX_FACES["z1"] + 6])
    sides = [Displacement(faces=FacesById(ids=[BOX_FACES[f], BOX_FACES[f] + 6]), **{"u" + f[0]: 0.0}) for f in ("x0", "y0")]
    study = spec([ForceLoad(faces=up, vector=(0.0, 0.0, -1000.0))], supports=[Fixed(faces=faces("z0")), *sides], bodies=(1, 2),
                 kind="nonlinear_static",
                 contacts=[Contact(kind="frictionless", faces_a=faces("z1"), faces_b=FacesById(ids=[BOX_FACES["z0"] + 6]))])
    _, s = solved(mesh, study, {1: get_material("steel"), 2: get_material("steel")})
    row = s["load_balance"]
    assert row["applied"] == pytest.approx([0.0, 0.0, -1000.0]) and row["reaction"][2] == pytest.approx(1000.0, rel=1e-6)
    assert row["imbalance"] < 1e-6
    assert "cancels in the sum" in row["note"] and "spring" not in row["note"] and "contact between bodies acts on both" in s["moment_balance"]["note"]


# ------------------------------------------------------------------------------------------- the applied moment, by hand
def test_a_study_with_a_moment_only_is_balanced_by_its_moment():
    mesh = bar()
    _, s = solved(mesh, spec([MomentLoad(faces=faces("x1"), vector=(0.0, 30.0, 0.0))]))
    assert s["load_balance"]["imbalance"] is None  # no net force: nothing to compare, which was all that was said before
    row = s["moment_balance"]
    np.testing.assert_allclose(row["applied"], [0.0, 30.0, 0.0], atol=1e-12)  # a couple is the same about every point
    np.testing.assert_allclose(row["reaction"], [0.0, -30.0, 0.0], atol=1e-6)
    assert row["imbalance"] < 1e-7 and row["unit"] == "N*m" and row["about_unit"] == "m"
    assert row["about"] == pytest.approx(CENTRE) and row["positions"] == "undeformed" and "undeformed" in row["note"]
    assert s["steps"][0]["moment_balance"] == row and not says_moments(s)
    json.dumps(s, allow_nan=False)


def test_a_force_at_the_end_has_the_moment_of_its_lever_arm():
    # F = -1000 N in z at x = 1, arm (0.5, 0, 0): M_y = a_z F_x - a_x F_z = -(0.5)(-1000) = +500 N m
    # the clamp gives +1000 N at x = 0 (M_y = -(-0.5)(1000) = +500) and its own couple -1000 N x 1 m: -500 N m in all
    _, s = solved(bar(), spec([ForceLoad(faces=faces("x1"), vector=(0.0, 0.0, -1000.0))]))
    row = s["moment_balance"]
    np.testing.assert_allclose(row["applied"], [0.0, 500.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(row["reaction"], [0.0, -500.0, 0.0], atol=1e-4)
    assert row["scale"] == pytest.approx(1000.0 * np.sqrt(L**2 + W**2 + H**2))  # net force times the diagonal, above the 500 N m
    assert row["imbalance"] < 1e-7


def test_a_pressure_on_half_of_the_top():
    # 2 MPa on x < 0.5 of the top: F_z = -2e6 x 0.5 x 0.2 = -2e5 N at x = 0.25; M_y = -(0.25 - 0.5)(-2e5) = -5e4 N m
    mesh = bar()
    middle = mesh.nodes[mesh.tris[:, :3]].mean(axis=1)
    face = np.where((mesh.tri_face == BOX_FACES["z1"]) & (middle[:, 0] < 0.5), 7, mesh.tri_face).astype(np.int32)
    mesh = dataclasses.replace(mesh, tri_face=face)
    _, s = solved(mesh, spec([PressureLoad(faces=FacesById(ids=[7]), magnitude=2e6)]))
    np.testing.assert_allclose(s["moment_balance"]["applied"], [0.0, -5e4, 0.0], atol=1e-6)
    assert s["moment_balance"]["imbalance"] < 1e-7 and s["load_balance"]["imbalance"] < 1e-7


def test_the_weight_of_two_bodies_and_a_moment_on_top():
    # half of the bar is steel (x < 0.5), half aluminium; V = 0.01 m^3 each, centres at x = 0.25 and 0.75, g = 10 in -z
    # M_y = -sum (x_i - 0.5) F_i = 0.25 (F_steel (= -rho_s V g) - F_al) = -0.25 V g (rho_s - rho_al); a couple of 7 N m about x adds
    mesh = bar()
    body = np.where(mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, 0] < 0.5, 1, 2).astype(np.int32)
    mesh = dataclasses.replace(mesh, tet_body=body)
    two = {1: get_material("steel"), 2: get_material("aluminum_6061_t6")}
    study = spec([Gravity(acceleration=(0.0, 0.0, -10.0)), MomentLoad(faces=faces("x1"), vector=(7.0, 0.0, 0.0))], bodies=(1, 2))
    _, s = solved(mesh, study, two)
    want = -0.25 * 0.01 * 10.0 * (two[1].density - two[2].density)
    np.testing.assert_allclose(s["moment_balance"]["applied"], [7.0, want, 0.0], atol=1e-9)
    assert s["moment_balance"]["imbalance"] < 1e-7


# ------------------------------------------------------------------------------------------- what the balance finds
def test_a_couple_in_the_reactions_is_found_where_the_forces_balance():
    mesh = bar()
    result, clean = solved(mesh, spec([ForceLoad(faces=faces("x1"), vector=(0.0, 0.0, -1000.0))]))
    r = result.steps[-1].node_fields["reaction_force"].copy()
    low, high = (int(np.argmin(np.linalg.norm(mesh.nodes - p, axis=1))) for p in ((0, 0, 0), (0, 0, H)))
    r[low, 0], r[high, 0] = r[low, 0] - 200.0, r[high, 0] + 200.0  # +-200 N in x, 0.1 m apart: M_y = +20 N m
    result.steps[-1].node_fields["reaction_force"] = r
    s = query.result_summary(result, mesh, STEEL)
    assert s["load_balance"]["imbalance"] < 1e-7 and says_moments(s) and not says_moments(clean)
    np.testing.assert_allclose(s["moment_balance"]["residual"], [0.0, 20.0, 0.0], atol=1e-4)
    assert s["moment_balance"]["imbalance"] == pytest.approx(20.0 / (1000.0 * np.sqrt(1.05)), rel=1e-4)


def test_a_load_that_cannot_be_evaluated_skips_the_row_and_says_so():
    mesh = bar()
    result, _ = solved(mesh, spec([ForceLoad(faces=faces("x1"), vector=(0.0, 0.0, -1000.0))]))
    result.study["loads"][0]["faces"] = FacesByName(names=["tip"]).model_dump(mode="json")
    s = query.result_summary(result, mesh, STEEL)
    assert "moment_balance" not in s and s["load_balance"]["imbalance"] < 1e-7
    assert "moment balance skipped: load 0 (force) has unresolved faces" in s["notes"]


# ------------------------------------------------------------------------------------------- large deformation
def turned(mesh, study, summary=None):
    """A stored increment of the bar turned by 90 degrees about the z axis through the origin: (x, y) goes to (-y, x)."""
    x, y, _ = mesh.nodes.T
    u = np.column_stack([-y - x, x - y, np.zeros(mesh.n_nodes)])
    step = ResultStep(index=0, kind="increment", value=0.5, label="half",
                      node_fields={"displacement": u, "reaction_force": np.zeros((mesh.n_nodes, 3))})
    return query.result_summary(ResultSet(study=study.model_dump(mode="json"), steps=[step], summary=summary or {},
                                          provenance=Provenance(backend="synthetic")), mesh, STEEL)


def test_with_large_deformation_the_arms_and_the_pressed_face_are_the_deformed_ones():
    # the end face lies at (-0.1, 1.0, 0.05) after the turn: arm (-0.6, 0.9, 0) from (0.5, 0.1, 0.05)
    mesh = bar()
    pull = turned(mesh, spec([ForceLoad(faces=faces("x1"), vector=(1000.0, 0.0, 0.0))], kind="nonlinear_static"))["moment_balance"]
    np.testing.assert_allclose(pull["applied"], [0.0, 0.0, 0.5 * -900.0], atol=1e-9)  # M_z = a_x F_y - a_y F_x, load factor 0.5
    assert pull["positions"] == "deformed" and "deformed node positions" in pull["note"]
    # 1 MPa on the end, 0.02 m^2: a follower pushes along -y after the turn (M_z = -0.6 x -2e4), a dead one along -x (M_z = -0.9 x -2e4)
    press = [PressureLoad(faces=faces("x1"), magnitude=1e6)]
    follower = turned(mesh, spec(press, kind="nonlinear_static"))["moment_balance"]
    np.testing.assert_allclose(follower["applied"], [0.0, 0.0, 0.5 * 12000.0], atol=1e-7)
    dead = turned(mesh, spec(press, kind="nonlinear_static", nonlinear=NonlinearOptions(pressure="dead")))["moment_balance"]
    np.testing.assert_allclose(dead["applied"], [0.0, 0.0, 0.5 * 18000.0], atol=1e-7)
    # on the first shape the push goes through the centre; the study can ask for it, and a run can have fallen back to it
    small = spec(press, kind="nonlinear_static", nonlinear=NonlinearOptions(large_deformation=False))
    for row in (turned(mesh, small), turned(mesh, spec(press, kind="nonlinear_static"), {"large_deformation": False})):
        np.testing.assert_allclose(row["moment_balance"]["applied"], 0.0, atol=1e-7)
        assert row["moment_balance"]["positions"] == "undeformed"


def test_a_bar_that_bends_far_is_in_balance_on_its_deformed_shape():
    mesh = box_mesh((L, 0.05, 0.02), (10, 1, 1))
    loads = [ForceLoad(faces=faces("x1"), vector=(0.0, 0.0, -1500.0)), MomentLoad(faces=faces("x1"), vector=(20.0, 0.0, 0.0)),
             PressureLoad(faces=faces("z1"), magnitude=1e4)]
    result, s = solved(mesh, spec(loads, kind="nonlinear_static", nonlinear=NonlinearOptions(plasticity=False)))
    assert s["displacement_max"]["value"] > 0.05  # far enough for the two shapes to differ
    row = s["moment_balance"]
    assert row["positions"] == "deformed" and row["imbalance"] < 1e-5 and not says_moments(s)
    result.summary["large_deformation"] = False  # the same numbers read on the undeformed shape do not balance
    assert query.result_summary(result, mesh, STEEL)["moment_balance"]["imbalance"] > 1e-3


def bent(pressure="auto", **more):
    """A thin elastic strip under 0.3 MPa on its top, held at one end: it bends by about a quarter of its length."""
    mesh = box_mesh((L, 0.05, 0.02), (10, 1, 1))
    study = spec([PressureLoad(faces=faces("z1"), magnitude=3e5)], kind="nonlinear_static",
                 nonlinear=NonlinearOptions(plasticity=False, pressure=pressure), **more)
    result, s = solved(mesh, study)
    assert result.summary["backend"].startswith("inhouse") and 0.2 < s["displacement_max"]["value"] < 0.3
    return mesh, result, s


def says_forces(summary):
    return any("reactions do not balance the applied loads" in n for n in summary["notes"])


def test_a_pressure_that_follows_a_strip_balances_in_force_and_moment():
    mesh, result, s = bent()
    assert result.summary["pressure"] == "follower"
    force = s["load_balance"]
    assert force["imbalance"] < 1e-6 and s["moment_balance"]["imbalance"] < 1e-6 and not says_forces(s) and not says_moments(s)
    # on the first shape the load is 3e5 Pa x 1 m x 0.05 m = 15 kN straight down; the bent top is also pushed along x
    assert abs(force["applied"][0]) > 1e3 and "deformed faces" in force["note"]
    del result.steps[-1].node_fields["displacement"]  # without the shape neither balance is known, and both say so
    s = query.result_summary(result, mesh, STEEL)
    assert "load_balance" not in s and "moment_balance" not in s
    assert [n.split(" skipped")[0] for n in s["notes"] if "the step holds no displacement" in n] == ["moment balance", "load balance"]


@pytest.mark.parametrize("asked", [
    {"pressure": "dead"},
    {"solver": SolverOptions(device="cpu", extra={"nl_pressure": "dead"})},  # the older name; only the run's summary tells
])
def test_a_dead_pressure_is_read_as_one_however_it_was_asked_for(asked):
    _, result, s = bent(**asked)
    assert result.summary["pressure"] == "dead"
    np.testing.assert_allclose(s["load_balance"]["applied"], [0.0, 0.0, -15e3], atol=1e-6)
    assert s["load_balance"]["imbalance"] < 1e-6 and s["moment_balance"]["imbalance"] < 1e-6
    assert not says_forces(s) and not says_moments(s)


# ------------------------------------------------------------------------------------------- reactions of edge supports
def test_a_beam_on_two_edges_shares_its_load_between_them():
    # 0.1 MPa on the top, 1 x 0.2 m: 20 kN down, by symmetry 10 kN up at each bottom edge
    mesh = bar()
    study = spec([PressureLoad(faces=faces("z1"), magnitude=1e5)],
                 [edge("x0", "z0", ux=0.0, uy=0.0, uz=0.0), edge("x1", "z0", uz=0.0)])
    _, s = solved(mesh, study)
    left, right = s["reactions"]["supports"]
    held = np.isclose(mesh.nodes[:, 0], 0.0) & np.isclose(mesh.nodes[:, 2], 0.0)
    assert left["support"] == 0 and left["kind"] == "edge_displacement" and left["faces"] == []
    assert left["edges"] == {"faces_a": [BOX_FACES["x0"]], "faces_b": [BOX_FACES["z0"]], "near": None, "n_nodes": int(held.sum())}
    assert left["force"]["value"][2] == pytest.approx(1e4, rel=1e-6) and left["force"]["unit"] == "N"
    assert right["force"]["value"][2] == pytest.approx(1e4, rel=1e-6)
    # about the origin, r x F with F = (0, 0, 1e4) at x = 1, z = 0: M_y = -1 x 1e4, M_z = 0. How the ends share M_x (a twist
    # between them) statics does not say, only the sum: 0.1 m x 2e4 N
    np.testing.assert_allclose(right["moment"]["value"][1:], [-1e4, 0.0], atol=1e-2)
    assert left["moment"]["value"][0] + right["moment"]["value"][0] == pytest.approx(2e3, rel=1e-6)
    assert right["moment"]["unit"] == "N*m" and right["moment"]["about"] == [0.0, 0.0, 0.0]
    np.testing.assert_allclose(np.add(left["force"]["value"], right["force"]["value"]), s["reactions"]["total"]["value"], atol=1e-6)
    assert s["load_balance"]["imbalance"] < 1e-7 and s["moment_balance"]["imbalance"] < 1e-7
    assert "shared_with_supports" not in left and not any("support" in n for n in s["notes"])


def test_an_edge_that_touches_a_held_face_names_the_support_it_shares_nodes_with():
    study = spec([PressureLoad(faces=faces("z1"), magnitude=1e5)], [Fixed(faces=faces("x0")), edge("y0", "z0", uz=0.0), edge("x1", "z0", uz=0.0)])
    _, s = solved(bar(), study)
    assert [row.get("shared_with_supports") for row in s["reactions"]["supports"]] == [None, [0, 2], [1]]


def test_an_edge_that_cannot_be_found_is_said_once_and_the_total_still_holds_it():
    mesh = bar()
    study = spec([PressureLoad(faces=faces("z1"), magnitude=1e5)],
                 [edge("x0", "z0", ux=0.0, uy=0.0, uz=0.0), edge("x1", "z0", uz=0.0)])
    result, _ = solved(mesh, study)
    result.study["supports"][1]["edges"]["faces_b"] = faces("x0").model_dump(mode="json")  # opposite faces share no edge
    result.steps.append(dataclasses.replace(result.steps[0], index=1))
    s = query.result_summary(result, mesh, STEEL)
    said = [n for n in s["notes"] if n.startswith("support 1 holds an edge, and its own reaction is not reported")]
    assert len(said) == 1 and "do not share an edge" in said[0] and said[0].endswith("the total reaction includes it")
    assert len(s["reactions"]["supports"]) == 1 and s["reactions"]["total"]["value"][2] == pytest.approx(2e4, rel=1e-6)
    result.study["supports"][1]["edges"]["faces_b"] = FacesByName(names=["base"]).model_dump(mode="json")
    assert any("the faces of its edge are not resolved" in n for n in query.result_summary(result, mesh, STEEL)["notes"])
