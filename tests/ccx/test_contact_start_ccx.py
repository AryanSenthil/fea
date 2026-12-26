"""The start of a contact through CalculiX: a part that only a contact can hold starts in touch, and a state that is no solution is named.

The ball on the flat block is the verification case ``hertz_sphere_flat`` on its coarse mesh. Before ``fea.ccx.contact_start`` its first two
results had the ball 0.94 and 0.72 mm down (0.006 and 0.009 mm are right) under 107 and 66 GPa, stored as converged, with every check passed.
"""

from __future__ import annotations

import importlib.util
import math
from types import SimpleNamespace

import numpy as np
import pytest
import test_steps_nonlinear_helpers as h

from fea.ccx import contact_start, steps_nonlinear
from fea.ccx import solve as solve_module
from fea.ccx.contact import ContactOptions
from fea.ccx.contact_start import start_cards, start_motions, started_with
from fea.ccx.solve import CONTACT_TENSION_LIMIT, run_ccx_study
from fea.core.materials import Material
from fea.core.results import ResultStep
from fea.core.study import (
    Amplitude,
    Contact,
    Displacement,
    Frictionless,
    NonlinearOptions,
    PressureLoad,
    TransientOptions,
    resolve_study,
)
from fea.core.testing import box_mesh
from fea.core.workspace import Workspace
from fea.nonlinear.study import refusal
from fea.studies import run as studies

E = 200e9
STEEL = Material(name="steel", youngs_modulus=E, poisson_ratio=0.0, density=7800.0)
SIDE, HEIGHT, PRESSURE = 0.02, 0.01, 1.0e8  # m, m, Pa
BOTTOM, LOWER_TOP, UPPER_BOTTOM, TOP = 5, 6, 11, 12
GUIDED = Frictionless(faces=h.faces(1, 7, 3, 9, BOTTOM))  # the upper block is free across the joint
TOUCH = contact_start.TOUCH * math.hypot(SIDE, SIDE, 2.0 * HEIGHT)


def full(load) -> float:
    return 1.0


def blocks(gap: float = 0.0, *, kind: str = "nonlinear_static", push: float = PRESSURE, **fields):
    mesh = h.two_blocks(gap=gap)
    materials = {1: STEEL, 2: STEEL}
    given = {"supports": [GUIDED], "loads": [PressureLoad(faces=h.faces(TOP), magnitude=push)],
             "contacts": [Contact(kind="frictionless", faces_a=h.faces(LOWER_TOP), faces_b=h.faces(UPPER_BOTTOM))],
             "nonlinear": NonlinearOptions(large_deformation=False), **fields}
    return mesh, h.make_study(kind, materials, **given), materials


# ------------------------------------------------------------------------------- which parts are moved, and how far
def test_a_loose_block_is_moved_across_its_gap_and_no_farther():
    gap = 3.0e-5
    mesh, study, materials = blocks(gap)
    motion, = start_motions(study, mesh, materials, full)
    assert np.array_equal(motion.nodes, np.unique(mesh.tets[mesh.tet_body == 2]))
    assert motion.vector == pytest.approx([0.0, 0.0, -(gap + TOUCH)], abs=1e-3 * TOUCH)
    lines = start_cards([motion]).splitlines()
    assert "*INITIAL CONDITIONS, TYPE=DISPLACEMENT" in lines
    assert started_with(lines) == [pytest.approx(tuple(motion.vector), abs=1e-10 * gap)]


def test_a_stack_closes_joint_by_joint():
    """Three blocks, two gaps, one load on the top one: the middle block crosses its own gap, the top one both."""
    gaps = (2.0e-5, 1.0e-5)
    third = h.shift_faces(box_mesh((SIDE, SIDE, HEIGHT), (2, 2, 1), origin=(0.0, 0.0, 2.0 * HEIGHT + sum(gaps)), body=3), 12)
    mesh = h.merge_meshes([h.two_blocks(gap=gaps[0]), third])
    materials = {1: STEEL, 2: STEEL, 3: STEEL}
    study = h.make_study(
        "nonlinear_static", materials, nonlinear=NonlinearOptions(large_deformation=False),
        supports=[Frictionless(faces=h.faces(1, 7, 13, 3, 9, 15, BOTTOM))], loads=[PressureLoad(faces=h.faces(18), magnitude=PRESSURE)],
        contacts=[Contact(kind="frictionless", faces_a=h.faces(6), faces_b=h.faces(11)),
                  Contact(kind="frictionless", faces_a=h.faces(12), faces_b=h.faces(17))])
    moved = {int(mesh.tet_body[(mesh.tets == m.nodes[0]).any(axis=1)][0]): float(m.vector[2]) for m in start_motions(study, mesh, materials, full)}
    assert sorted(moved) == [2, 3]
    assert moved[2] == pytest.approx(-gaps[0], abs=5.0 * TOUCH) and moved[3] == pytest.approx(-sum(gaps), abs=5.0 * TOUCH)


@pytest.mark.parametrize("change", [
    pytest.param({}, id="faces that touch"),
    pytest.param({"gap": 1e-6, "push": -PRESSURE}, id="a load that pulls away"),
    pytest.param({"gap": 1e-6, "loads": [], "supports": [GUIDED, Displacement(faces=h.faces(TOP), uz=-3e-6)]}, id="a part that is driven"),
    pytest.param({"gap": 1e-6, "options": ContactOptions(type="node_to_surface")}, id="node to face"),
    pytest.param({"gap": 1e-6, "options": ContactOptions(adjust=5e-6)}, id="CalculiX closes the gap"),
    pytest.param({"gap": 1e-6, "kind": "dynamic", "transient": TransientOptions(duration=1e-4)}, id="dynamics"),
])
def test_other_decks_stay_as_they_were(change):
    change = dict(change)
    options = change.pop("options", None)
    mesh, study, materials = blocks(change.pop("gap", 0.0), **change)
    assert start_motions(study, mesh, materials, full, options) == []
    deck = steps_nonlinear.build_steps(study, mesh, materials, contact=options)
    assert "TYPE=DISPLACEMENT" not in deck.model_cards


def test_an_event_goes_by_the_loads_of_its_first_increment():
    """The pressure starts with a pull and pushes later: the loose block is not pushed onto the other one at the start."""
    for first, count in ((-1.0, 0), (1.0, 1)):
        history = Amplitude(name="turns", points=[(0.0, 0.0), (1.0, first), (2.0, -first)])
        mesh, study, materials = blocks(
            1e-6, kind="quasi_static", loads=[PressureLoad(faces=h.faces(TOP), magnitude=PRESSURE, amplitude="turns")],
            amplitudes=[history], transient=TransientOptions(duration=2.0, output_interval=0.5))
        assert steps_nonlinear.build_steps(study, mesh, materials).model_cards.count("TYPE=DISPLACEMENT") == count


@pytest.mark.ccx
@pytest.mark.parametrize("large", [False, True], ids=["small", "large deformation"])
def test_a_force_pushes_a_loose_block_across_its_gap(tmp_path, large):
    """Nothing holds the upper block until its gap is closed: every result has the uniform stress of its load, and the top has come
    down by the gap, the compression of both blocks and the overlap ``p / K`` of the contact stiffness."""
    gap = 1.0e-6
    mesh, study, materials = blocks(gap, nonlinear=NonlinearOptions(large_deformation=large))
    result = run_ccx_study(mesh, study, materials, workdir=tmp_path)
    assert result.summary["completed"] and "contact_tension" not in {c.name for c in result.checks}
    assert any("put into touch" in note for note in result.provenance.notes)
    stiffness = result.provenance.contact_methods[0]["normal_stiffness"]
    top = mesh.face_nodes([TOP])
    for step in result.steps:
        p = step.value * PRESSURE
        assert step.node_fields["stress"][:, 2] == pytest.approx(-p, rel=2e-3)  # 1e-3: the strain, which large deformation sees
        down = gap + p * (2.0 * HEIGHT / E + 1.0 / stiffness)
        assert -step.node_fields["displacement"][top, 2] == pytest.approx(down, rel=2e-3)


# ------------------------------------------------------------------------------- the ball on the flat
FORCE, RADIUS, YOUNG, POISSON = 1.0e4, 0.05, 210e9, 0.3  # N on the whole ball, m, Pa
#: Two equal bodies: 1 / E* = 2 (1 - nu^2) / E.
E_STAR = YOUNG / (2.0 * (1.0 - POISSON**2))
#: Error of the peak stress over (element size / contact radius)^2, for quadratic displacements. The in-house solver on this mesh, which
#: shares no code with CalculiX, is off by 0.17 of it at a twentieth of the load (1.5 elements in the radius) and by 0.13 at the full load.
MESH_SHARE = 0.2
#: What CalculiX's own treatment of the step adds before its end: points that close during a step keep an overlap that is worked off
#: until the step ends. Measured with increments of 0.05: the peak is 3.9 % below the in-house one at half the load, nothing at the end.
STEP_SHARE = 0.05


def radius_and_peak(force: float) -> tuple[float, float]:
    a = (3.0 * force * RADIUS / (4.0 * E_STAR)) ** (1.0 / 3.0)
    return a, 3.0 * force / (2.0 * math.pi * a**2)


@pytest.fixture(scope="module")
def ball(tmp_path_factory) -> SimpleNamespace:
    pytest.importorskip("OCP")
    if importlib.util.find_spec("gmsh") is None:  # looked up, never imported: Gmsh must not load beside OCP
        pytest.skip("gmsh is not installed")
    from fea.geometry.select import resolver_for
    from fea.geometry.store import import_step
    from fea.mesh.generate import generate_mesh
    from fea.verify.cases import hertz_sphere_flat

    folder = tmp_path_factory.mktemp("ball")
    case, material = hertz_sphere_flat.case(), hertz_sphere_flat.MATERIAL
    assert (material.youngs_modulus, material.poisson_ratio) == (YOUNG, POISSON)
    workspace = Workspace(folder / "workspace").ensure()
    model = import_step(case.build_geometry(folder / "step"), workspace, name=case.id)
    study = resolve_study(case.study_for("coarse"), *resolver_for(model))
    mesh = generate_mesh(model, study.mesh, workspace=workspace, timeout=600.0)
    return SimpleNamespace(mesh=mesh, study=study, materials={int(b): material for b in mesh.body_ids()}, element=study.mesh.point_sizes[0].size)


@pytest.mark.ccx
@pytest.mark.slow
def test_every_result_of_the_ball_on_the_flat_is_hertz_at_its_own_load(ball, tmp_path):
    result = run_ccx_study(ball.mesh, ball.study, ball.materials, workdir=tmp_path, timeout=850.0, keep_files=False)
    assert result.summary["completed"] and "contact_tension" not in {c.name for c in result.checks}
    origin = np.flatnonzero(np.linalg.norm(ball.mesh.nodes, axis=1) < 1e-9)
    assert origin.size == 2 and len(result.steps) >= 5  # the first point of contact lies in both bodies
    assert result.steps[0].value <= 0.05 * (1.0 + 1e-6) and result.steps[-1].value == pytest.approx(1.0)
    for step in result.steps:
        a, peak = radius_and_peak(step.value * FORCE)
        gate = MESH_SHARE * (ball.element / a) ** 2 + STEP_SHARE * (1.0 - step.value)
        stress = -step.node_fields["stress"][origin, 2] / peak - 1.0
        pressure = float(np.nanmax(step.node_fields["contact_pressure"])) / peak - 1.0
        pair, = step.meta["contact"]["pairs"]
        radius = math.sqrt(4.0 * pair["area"] / math.pi) / a - 1.0  # a quarter of the contact is modelled
        print(f"\nload {step.value:.4f}: stress {100 * stress[0]:+.2f} / {100 * stress[1]:+.2f} %, pressure {100 * pressure:+.2f} %, "
              f"gate {100 * gate:.2f} %; radius {100 * radius:+.2f} %, gate {25 * ball.element / a:.2f} %", end="")
        assert np.abs(stress).max() <= gate and abs(pressure) <= gate
        assert abs(radius) <= 0.25 * ball.element / a  # the edge falls between contact points, which stand about that far apart
        assert abs(pair["force"][2]) == pytest.approx(step.value * FORCE / 4.0, rel=1e-4)
        assert math.hypot(*pair["force"][:2]) <= 2.0 * a / RADIUS * step.value * FORCE / 4.0  # the slope of the ball at the rim
        assert step.meta["contact"]["tension"] == [0.0] and step.meta["converged"]
    assert result.summary["contact"]["max_pressure"] == pytest.approx(radius_and_peak(FORCE)[1], rel=0.0125)


@pytest.mark.ccx
@pytest.mark.slow
def test_a_false_start_cannot_come_back_unnoticed(ball, tmp_path, monkeypatch):
    """Without the start position CalculiX takes states for converged in which the contact pulls. They are named, not called converged, and
    kept out of the largest values."""
    monkeypatch.setattr(steps_nonlinear, "start_motions", lambda *args, **more: [])
    result = run_ccx_study(ball.mesh, ball.study, ball.materials, workdir=tmp_path, timeout=850.0, keep_files=False)
    check, = (c for c in result.checks if c.name == "contact_tension")
    false = [s for s in result.steps if not s.meta["converged"]]
    assert false and check.status == "fail" and check.value > 1.0 and check.limit == CONTACT_TENSION_LIMIT
    assert [row["value"] for row in check.details["false_results"]] == [s.value for s in false]
    assert 1 in [row["increment"] for row in check.details["loose_increments"]]
    for step in result.steps:  # named exactly where the ball is not where it belongs
        down = float(np.linalg.norm(step.node_fields["displacement"], axis=1).max())
        assert (down > 1.0e-4) == (step in false)
    assert result.summary["max_displacement"] < 5.0e-5
    assert result.summary["contact"]["max_pressure"] == pytest.approx(radius_and_peak(FORCE)[1], rel=0.0125)
    assert result.summary["contact"]["pairs"][0]["peak_force"] == pytest.approx(FORCE / 4.0, rel=1e-3)
    assert result.steps[-1].meta["converged"] and "after_false" not in result.steps[-1].meta["contact"]
    assert all(s.meta["contact"]["after_false"] for s in result.steps[len(false):-1])  # CalculiX still works the false overlap off there


# ------------------------------------------------------------------------------- the criterion, on results made by hand
def made(mesh, pull: float) -> ResultStep:
    """A result with pressure 1 on the dependent side but for the nodes of one half, which pull ``pull`` times as hard."""
    pressure = np.full(mesh.n_nodes, np.nan)
    on = mesh.face_nodes([UPPER_BOTTOM])
    pressure[on] = np.where(mesh.nodes[on, 0] > 0.5 * SIDE, 1.0, -pull)
    return ResultStep(index=0, label="made", kind="increment", value=0.5, node_fields={"contact_pressure": pressure}, elem_fields={}, meta={})


@pytest.mark.parametrize(("kind", "pull", "false"), [("frictionless", 0.0, False), ("frictionless", 1e-3, False), ("frictionless", 0.1, True),
                                                       ("frictional", 0.1, True), ("bonded", 0.1, False)])
def test_only_a_contact_that_can_open_must_not_pull(kind, pull, false):
    contact = Contact(kind=kind, faces_a=h.faces(LOWER_TOP), faces_b=h.faces(UPPER_BOTTOM), friction=0.3 if kind == "frictional" else 0.0)
    mesh, study, materials = blocks(contacts=[contact])
    plans = solve_module.plan_contacts(study, mesh, materials, ContactOptions(bonded_method="tied_contact"))
    step = made(mesh, pull)
    tension, = solve_module._contact_tension(study, mesh, plans, step.node_fields["contact_pressure"])
    if kind == "bonded":
        assert tension is None
    else:
        # by hand: 3 cells along x, whose nodes stand on seven lines. A cell of two triangles gives a quarter of its area to each of its two sides
        # and half to its middle line, so the lines have 1, 2, 2, 2, 2, 2 and 1 twelfths of the face. The middle one pulls: 7 against 5
        assert tension == pytest.approx(7.0 / 5.0 * pull, rel=1e-12)
    step.meta["contact"] = {"tension": [tension]}
    assert solve_module._false_contact(step) is false


def test_node_to_face_contact_may_pull_a_little():
    """Its springs reach across a small gap by design, so the pull says nothing about its results."""
    mesh, study, materials = blocks()
    study = study.model_copy(update={"solver": study.solver.model_copy(update={"extra": {"ccx_contact_type": "node_to_surface"}})})
    plans = solve_module.plan_contacts(study, mesh, materials)
    assert solve_module._contact_tension(study, mesh, plans, made(mesh, 0.1).node_fields["contact_pressure"]) == [None]


def test_the_log_shows_an_iteration_in_which_nothing_held_a_part(tmp_path):
    log = tmp_path / "job.log"
    log.write_text(" increment 1 attempt 1 \n largest increment of disp= 1.974952e+06\n largest increment of disp= 1.0e-05\n"
                   " increment 2 attempt 1 \n largest increment of disp= 3.0e+02\n increment 2 attempt 2 \n largest increment of disp= 2.0e-05\n")
    found = solve_module._loose_increments(SimpleNamespace(log_path=str(log)), h.two_blocks())
    assert found == [{"increment": 1, "largest_change": 1.974952e6}]  # the second attempt of increment 2 is the one that counts

def test_a_contact_that_never_settles_gets_advice_of_its_own():
    """"too many cutbacks" alone says nothing to the owner; the in-house way out is named with friction too, which the in-house contact takes."""
    errors = ["*ERROR: too many cutbacks"]
    mesh, study, materials = blocks()
    said = solve_module._contact_advice(study, errors, mesh, materials)
    assert "prescribed displacement" in said and "nl_contact_method" in said
    rough = study.model_copy(update={"contacts": [study.contacts[0].model_copy(update={"kind": "frictional", "friction": 0.2})]})
    assert solve_module._contact_advice(rough, errors, mesh, materials) == said


IN_HOUSE = "solver.extra['nl_contact_method'] = 'stiffness'"


def _asked_in_house(study):
    solver = study.solver.model_copy(update={"backend": "auto", "extra": {**study.solver.extra, "nl_contact_method": "stiffness"}})
    return study.model_copy(update={"solver": solver})


@pytest.mark.parametrize(("case", "code"), [("nothing holds it", "contact_free_motion"), ("the same face", "contact_same_face"), ("one body", "contact_self"),
                                            ("a tie between separate meshes", "nonlinear_study_not_supported"), ("too far apart", "contact_no_facing_area")])
def test_the_in_house_contact_is_not_advised_where_it_refuses_the_study(case, code):
    """The advice sent the reader to a solver that answers with a refusal of its own. The refusal is asked for here by itself, so that each case is one."""
    mesh, study, materials = blocks(0.02 if case == "too far apart" else 0.0)
    touch, = study.contacts
    changed = {"nothing holds it": {"supports": [Frictionless(faces=h.faces(BOTTOM))]},
               "the same face": {"contacts": [touch.model_copy(update={"faces_b": touch.faces_a})]},
               "one body": {"contacts": [touch.model_copy(update={"faces_b": h.faces(1)})]},
               "a tie between separate meshes": {"contacts": [touch, touch.model_copy(update={"kind": "bonded"})]}, "too far apart": {}}[case]
    study = study.model_copy(update=changed)
    refused = refusal(_asked_in_house(study), mesh=mesh, materials=materials)
    assert refused is not None and refused.code == code
    said = solve_module._contact_advice(study, ["*ERROR: too many cutbacks"], mesh, materials)
    assert "prescribed displacement" in said and "nl_contact_method" not in said and "in-house" not in said


def test_the_in_house_contact_is_advised_with_all_that_it_takes_to_get_there():
    """A study that names CalculiX itself stays there with the option alone; an event in time goes to CalculiX whatever the option says."""
    errors = ["*ERROR: too many cutbacks"]
    mesh, study, materials = blocks()
    table = studies.supported(_asked_in_house(study), mesh, materials)["nonlinear_static"]
    assert table["inhouse"].status == "yes" and studies.AUTO_BACKEND[study.type][0] == "inhouse"  # what backend 'auto' then takes
    assert f"{IN_HOUSE})" in solve_module._contact_advice(study, errors, mesh, materials)
    named = study.model_copy(update={"solver": study.solver.model_copy(update={"backend": "ccx"})})
    assert f"{IN_HOUSE} and solver.backend = 'inhouse')" in solve_module._contact_advice(named, errors, mesh, materials)
    mesh, event, materials = blocks(kind="quasi_static", transient=TransientOptions(duration=1.0))
    said = solve_module._contact_advice(event, errors, mesh, materials)
    assert "prescribed displacement" in said and "nl_contact_method" not in said


def test_advice_that_cannot_be_worked_out_is_left_out(monkeypatch):
    """The run is over and its own error counts: a question about advice that fails does not take its place."""
    def fails(*args, **more):
        raise MemoryError

    monkeypatch.setattr("fea.nonlinear.study.refusal", fails)
    mesh, study, materials = blocks()
    said = solve_module._contact_advice(study, ["*ERROR: too many cutbacks"], mesh, materials)
    assert "prescribed displacement" in said and "nl_contact_method" not in said


@pytest.mark.parametrize("kind", ["frictional", "frictionless"])
def test_a_contact_that_pulls_gets_the_in_house_way_out(kind):
    contact = Contact(kind=kind, faces_a=h.faces(LOWER_TOP), faces_b=h.faces(UPPER_BOTTOM), friction=0.3 if kind == "frictional" else 0.0)
    mesh, study, materials = blocks(contacts=[contact])
    plans = solve_module.plan_contacts(study, mesh, materials)
    step = made(mesh, 0.1)
    step.meta.update({"contact": {"tension": solve_module._contact_tension(study, mesh, plans, step.node_fields["contact_pressure"])}, "increment": 1})
    check = solve_module._contact_check(study, [step], SimpleNamespace(log_path=None), mesh, plans, materials)
    assert check.status == "fail" and IN_HOUSE in check.message
    loose = study.model_copy(update={"supports": [Frictionless(faces=h.faces(BOTTOM))]})  # refused in-house: nothing holds it
    check = solve_module._contact_check(loose, [step], SimpleNamespace(log_path=None), mesh, plans, materials)
    assert check.status == "fail" and "add a support that holds it" in check.message and "in-house" not in check.message


def test_other_failures_get_no_advice_on_contacts():
    errors = ["*ERROR: too many cutbacks"]
    mesh, study, materials = blocks()
    assert solve_module._contact_advice(study, ["*ERROR reading *STEP"], mesh, materials) == ""
    assert solve_module._contact_advice(study.model_copy(update={"contacts": []}), errors, mesh, materials) == ""
