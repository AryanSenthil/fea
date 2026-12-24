"""What the pre-run check says is true of the run: cases the first tries of the application showed to be false.

A note that is not true is worse than none: the owner tunes the study by what the check says.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from fea.core.errors import FeaError
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.mesh import Mesh
from fea.core.study import (
    Contact,
    Convection,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    Gravity,
    InitialVelocity,
    MaterialAssignment,
    SolverOptions,
    StudySpec,
    TemperatureChange,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.studies.preflight import check_study, sudden_items, untimed_items
from fea.studies.run import run_study

BAR = (0.2, 0.02, 0.02)  # box_mesh face ids: x0 1, x1 2, y0 3, y1 4, z0 5, z1 6
MESH = box_mesh(BAR, (10, 2, 2))
BODY = BodiesById(ids=[1])
STEEL = [MaterialAssignment(material="steel", bodies=BODY)]


def F(*ids):
    return FacesById(ids=list(ids))


def named(checks, name):
    return [c for c in checks if c.name == name and c.status != "pass"]


# --------------------------------------------------------------------- the thermal stress estimate
def heated_bar(supports) -> StudySpec:
    return StudySpec(name="warm", type="static", materials=STEEL, supports=supports, loads=[TemperatureChange(delta="50 K", bodies=BODY)])


def test_the_thermal_estimate_is_the_stress_of_one_held_direction_and_says_where_there_is_more():
    """It was called an upper bound. Hooke's law with the free strain α·ΔT: each held direction adds to the others."""
    steel = get_material("steel")
    E, nu, free = steel.youngs_modulus, steel.poisson_ratio, steel.thermal_expansion * 50.0
    C = np.array([[1, -nu, -nu], [-nu, 1, -nu], [-nu, -nu, 1]]) / E  # strain = C stress + free strain

    def stress(held: int) -> float:  # the held directions have no strain, the others no stress
        return float(abs(np.linalg.solve(C[:held, :held], -free * np.ones(held))[0]))

    c, = named(check_study(heated_bar([Fixed(faces=F(1)), Fixed(faces=F(2))]), mesh=MESH), "thermal_stress_estimate")
    assert c.status == "info" and c.value == pytest.approx(stress(1), rel=1e-12) and "upper bound" not in c.message
    assert "Held in one direction only" in c.message and "free to expand has none" in c.message
    two, three = (float(x) for x in re.findall(r"≈ ([0-9.]+) times", c.message))
    assert two == pytest.approx(stress(2) / stress(1), rel=0.05) and three == pytest.approx(stress(3) / stress(1), rel=0.05)
    assert two > 1.3 and three > 2.3  # steel: 1/(1 - 0.3) and 1/(1 - 0.6)


def test_the_thermal_estimate_against_the_solver():
    """Between sliding walls the bar has exactly the estimate; fixed at both ends, where the ends cannot widen, it has more."""
    walls = heated_bar([Frictionless(faces=F(1)), Frictionless(faces=F(2)), Frictionless(faces=F(3)), Frictionless(faces=F(5))])
    fixed = heated_bar([Fixed(faces=F(1)), Fixed(faces=F(2))])
    mats = {1: get_material("steel")}
    estimate = named(check_study(fixed, mesh=MESH), "thermal_stress_estimate")[0].value
    assert run_study(MESH, walls, mats, confidence=False).summary["max_von_mises_ip"] == pytest.approx(estimate, rel=1e-6)
    assert run_study(MESH, fixed, mats, confidence=False).summary["max_von_mises_ip"] > 1.2 * estimate


# ------------------------------------------------------------------------------------ a sudden load
def event(supports, loads, velocity=None) -> StudySpec:
    start = [InitialVelocity(velocity=velocity)] if velocity is not None else []
    return StudySpec(name="event", type="dynamic", materials=STEEL, supports=supports, loads=loads, initial_velocity=start,
                     transient=TransientOptions(duration=1e-4, scheme="explicit"))


PUSH = ForceLoad(faces=F(2), vector=(0, 0, -100))


@pytest.mark.parametrize(("study", "sudden"), [
    (event([], [Gravity()]), []),  # a free fall: nothing holds the part
    (event([Fixed(faces=F(1))], [Gravity()], velocity=(0, 0, -3.0)), []),  # it arrives with a velocity
    (event([Fixed(faces=F(1))], [Gravity()]), ["loads[0]"]),  # at rest on its support: its weight comes on at once
    (event([Fixed(faces=F(1))], [Gravity()], velocity=(0, 0, 0)), ["loads[0]"]),  # a start velocity of zero is rest
    (event([], [Gravity(), PUSH]), ["loads[1]"]),  # a force without a history is sudden on a free part too
    (event([Fixed(faces=F(1))], [PUSH, Gravity()], velocity=(0, 0, -3.0)), ["loads[0]"]),
])
def test_gravity_on_a_part_that_falls_is_no_sudden_load(study, sudden):
    """In a drop gravity has acted all along; the warning spoke of an overshoot to twice a static value that does not exist."""
    assert sudden_items(study) == sudden
    found = named(check_study(study, mesh=MESH), "sudden_load")
    assert [c.subject for c in found] == sudden[:1]
    if sudden:
        assert all((path in found[0].message) is (path in sudden) for path in untimed_items(study))


# ------------------------------------------------------------------ two bodies and what joins them
def two_boxes(shared: bool = False, gap: float = 0.0) -> Mesh:
    """Two 10 mm cubes side by side, body 2 with faces 7 to 12: face 2 of body 1 meets face 7 of body 2.
    ``shared``: the nodes of the two faces are the same nodes, as a conformal mesh has them."""
    a = box_mesh((0.01, 0.01, 0.01), (2, 2, 2))
    b = box_mesh((0.01, 0.01, 0.01), (2, 2, 2), origin=(0.01 + gap, 0.0, 0.0), body=2)
    n = a.n_nodes
    nodes, tets, tris = np.vstack([a.nodes, b.nodes]), np.vstack([a.tets, b.tets + n]), np.vstack([a.tris, b.tris + n])
    if shared:
        first = {tuple(np.round(p, 9)): i for i, p in enumerate(a.nodes)}
        same = np.array([*range(n), *(first.get(tuple(np.round(p, 9)), n + j) for j, p in enumerate(b.nodes))])
        used = np.unique(same)
        new = np.zeros(len(nodes), dtype=np.int64)
        new[used] = np.arange(len(used))
        nodes, tets, tris = nodes[used], new[same[tets]], new[same[tris]]
    return Mesh(nodes=nodes, tets=tets, tet_body=np.concatenate([a.tet_body, b.tet_body]), tris=tris,
                tri_face=np.concatenate([a.tri_face, b.tri_face + 6]), tri_tet=np.concatenate([a.tri_tet, b.tri_tet + a.n_tets]),
                tri_local=np.concatenate([a.tri_local, b.tri_local]), meta={"mesher": "box_mesh", "curved": False})


PAIR = {1: get_material("steel"), 2: get_material("steel")}
BOTH = BodiesById(ids=[1, 2])


def pair(type_="static", kind=None, backend="auto") -> StudySpec:
    """Body 1 held at its far end, body 2 pushed against it; a contact of ``kind`` between the faces that meet."""
    hot = [FixedTemperature(faces=F(1), temperature="100 degC"), Convection(faces=F(8), coefficient=50.0, ambient_temperature="20 degC")]
    parts = {"modal": dict(supports=[Fixed(faces=F(1))]), "thermal": dict(thermal=hot),
             "thermal_stress": dict(supports=[Fixed(faces=F(1))], thermal=hot)}
    contacts = [Contact(kind=kind, faces_a=F(2), faces_b=F(7), friction=0.3 if kind == "frictional" else 0.0)] if kind else []
    return StudySpec(name="pair", type=type_, materials=[MaterialAssignment(material="steel", bodies=BOTH)], contacts=contacts,
                     solver=SolverOptions(backend=backend),
                     **parts.get(type_, dict(supports=[Fixed(faces=F(1))], loads=[ForceLoad(faces=F(8), vector=(-1000.0, 0, 0))])))


def fails(study, mesh):
    return {c.name: c for c in check_study(study, mesh=mesh, materials=PAIR) if c.status == "fail"}


def runs(study, mesh) -> bool:
    try:
        run_study(mesh, study, PAIR, confidence=False)
    except FeaError:
        return False
    return True


@pytest.mark.parametrize(("type_", "shared", "kind", "backend", "taken"), [
    ("static", False, "bonded", "auto", False),  # in-house has no tie between separate meshes
    ("static", False, "bonded", "ccx", False),  # the case of the report: it passed the check and CalculiX refused it
    ("static", False, "frictional", "auto", False),
    ("static", True, "bonded", "auto", True),  # shared nodes: the bond needs nothing
    ("static", True, "bonded", "ccx", False),
    ("static", True, "frictional", "auto", False),
    ("modal", False, "bonded", "auto", False),
    ("modal", True, "frictionless", "ccx", False),
    ("buckling", True, "bonded", "ccx", False),
    ("buckling", True, "bonded", "auto", True),
    ("thermal", False, "frictional", "ccx", False),
    ("thermal", True, "bonded", "auto", True),
    ("thermal_stress", False, "bonded", "auto", False),
    ("thermal_stress", True, "bonded", "auto", True),
])
def test_a_contact_no_engine_takes_in_a_linear_study_is_refused_by_the_check(type_, shared, kind, backend, taken):
    """In a linear study bodies are joined by shared nodes alone. The check said nothing and the solver refused the run."""
    study, mesh = pair(type_, kind, backend), two_boxes(shared)
    found = fails(study, mesh).get("backend_support")
    assert (found is None) is taken and runs(study, mesh) is taken
    if not taken:
        assert found.final and found.subject == "contacts[0]" and found.faces == [2, 7] and f"{type_} study" in found.message
        assert "backend 'ccx'" not in found.hint and "make the contact bonded" not in found.hint  # neither helps


def test_without_a_mesh_the_recipe_says_whether_the_faces_will_share_nodes():
    apart = pair(kind="bonded").model_copy(update={"mesh": pair().mesh.model_copy(update={"conformal_interfaces": False})})
    assert "backend_support" in {c.name for c in check_study(apart) if c.status == "fail"}
    assert "backend_support" not in {c.name for c in check_study(pair(kind="bonded")) if c.status == "fail"}
    assert "backend_support" in {c.name for c in check_study(pair(kind="bonded", backend="ccx")) if c.status == "fail"}
    assert "backend_support" in {c.name for c in check_study(pair(kind="frictionless")) if c.status == "fail"}


@pytest.mark.ccx
@pytest.mark.parametrize("kind", ["bonded", "frictional"])
def test_the_ways_out_of_a_contact_in_a_static_study_run(kind):
    """What the hint names was tried: the same contact in a nonlinear_static study, or one piece through shared nodes."""
    separate, joined = two_boxes(), two_boxes(shared=True)
    hint = fails(pair(kind=kind), separate)["backend_support"].hint
    assert "nonlinear_static study with this contact" in hint and "mesh.conformal_interfaces true" in hint
    nonlinear = pair("nonlinear_static", kind)
    assert not fails(nonlinear, separate) and runs(nonlinear, separate)
    assert not fails(pair(), joined) and runs(pair(), joined)
    on_ccx = fails(pair(kind="bonded", backend="ccx"), joined)["backend_support"].hint
    assert "Remove the contact" in on_ccx and "solver.backend to 'auto'" in on_ccx
    for way in (pair(backend="ccx"), pair(kind="bonded")):
        assert not fails(way, joined) and runs(way, joined)


def test_the_messages_about_a_sliding_contact_in_a_static_study_agree():
    """One said 'make the contact bonded', the solver 'use backend ccx': neither runs. Now both name the same two ways."""
    found = fails(pair(kind="frictional"), two_boxes())
    assert set(found) == {"rigid_body_free", "backend_support"}
    warned = [c for c in check_study(pair(kind="frictional"), mesh=two_boxes(), materials=PAIR) if c.name == "contact_kind_fit" and c.status != "pass"]
    assert warned == []  # 'the linear solve either treats it as bonded or rejects it': it always rejects it
    for c in found.values():
        assert "nonlinear_static study with" in c.hint and "mesh.conformal_interfaces true" in c.hint
        assert "make the contact bonded" not in c.hint and "backend 'ccx'" not in c.hint
    assert "no engine here takes it in a static study" in found["backend_support"].message
    # the study command leaves its own 'the solver cannot run this study' out when a failing check carries the runner's sentence
    from fea.studies.run import supported

    refusal = supported(pair(kind="frictional"), None, PAIR)["static"]["inhouse"]
    assert refusal.status == "no" and refusal.reason in found["backend_support"].message


@pytest.mark.parametrize(("type_", "status", "says", "not_says"), [
    ("static", "fail", ["Body 2 touches body 1", "mesh.conformal_interfaces true", "nonlinear_static study with a contact between them",
                        "A contact does not join them in a static study"], ["join them with a bonded contact"]),
    ("buckling", "fail", ["Body 2 touches body 1", "mesh.conformal_interfaces true", "A contact does not join them in a buckling study"], ["nonlinear_static"]),
    ("nonlinear_static", "fail", ["Body 2 touches body 1", "join them with a bonded contact", "mesh.conformal_interfaces true",
                                  "frictionless or frictional contact", "A contact runs on CalculiX"], ["does not join"]),
    ("modal", "info", ["Body 2 touches body 1", "mesh.conformal_interfaces true"], ["nonlinear_static", "bonded contact"]),
])
def test_a_free_body_that_touches_another_is_told_how_to_join_them(type_, status, says, not_says):
    """The hint spoke of supports only. The usual cause is a part that rests on its neighbour and was never joined to it."""
    c, = (c for c in check_study(pair(type_), mesh=two_boxes(), materials=PAIR) if c.name == "rigid_body_free" and c.status != "pass")
    assert c.status == status and c.hint.startswith("Add supports that stop these motions")
    assert all(text in c.hint for text in says) and not any(text in c.hint for text in not_says), c.hint


def test_a_free_body_that_touches_nothing_is_told_of_supports_only():
    apart, = (c for c in check_study(pair(), mesh=two_boxes(gap=0.005), materials=PAIR) if c.name == "rigid_body_free" and c.status == "fail")
    alone, = (c for c in check_study(heated_bar([]), mesh=MESH) if c.name == "rigid_body_free" and c.status == "fail")
    assert "touches" not in apart.hint + alone.hint and apart.hint == alone.hint


@pytest.mark.ccx
@pytest.mark.parametrize("kind", ["bonded", "frictional"])
def test_the_ways_to_join_a_free_body_run(kind):
    study, mesh = pair("nonlinear_static", kind), two_boxes()
    assert not fails(study, mesh) and runs(study, mesh)
    assert not runs(pair("nonlinear_static"), mesh) and not runs(pair(), mesh)  # without them the solver refuses, as the check says
