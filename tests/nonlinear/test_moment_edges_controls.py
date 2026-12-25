"""Study inputs the contract gained: a moment load, supports on edges, a linear temperature field and the typed controls."""

from __future__ import annotations

import numpy as np
import pytest
from nonlinear_helpers import assigned, faces, rotated_mesh

from fea.core.errors import InputError, MeshError
from fea.core.geometry import BodiesById, EdgesBetween
from fea.core.materials import Material
from fea.core.study import (
    EdgeDisplacement,
    Fixed,
    ForceLoad,
    Frictionless,
    LinearTemperature,
    MomentLoad,
    NonlinearOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
    TemperatureFromResult,
)
from fea.core.testing import box_mesh
from fea.fem.loads import moment_vector
from fea.nonlinear.moment import FaceMoment
from fea.nonlinear.study import HANDLED, plan_study, run_nonlinear_study, supported
from fea.verify.cases import end_moment_cantilever

E = 210e9
STRIP = Material(name="strip", youngs_modulus=E, poisson_ratio=0.0, density=7850.0)
WARM = Material(name="warm", youngs_modulus=E, poisson_ratio=0.3, density=7850.0, thermal_expansion=1.2e-5)
LENGTH, SIDE = 1.0, 0.01
INERTIA = SIDE**4 / 12.0
#: The moment that bends the strip into a full circle.
CIRCLE = 2.0 * np.pi * E * INERTIA / LENGTH
#: Tip position against the closed form, as a share of the length (the verification case allows 0.01). Measured with 100
#: elements along the length: 0.0005 at the half circle; with 40: 0.003.
TIP_TOL = 0.005
ROUND_OFF = 1.0e-11


def turning(axis, angle: float) -> np.ndarray:
    k = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    x = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * x + (1.0 - np.cos(angle)) * x @ x


def strip(divisions=(40, 1, 1)):
    return box_mesh((LENGTH, SIDE, SIDE), divisions, origin=(0.0, -SIDE / 2, -SIDE / 2))


def study(loads, supports, material=STRIP, *, extra=None, **options) -> StudySpec:
    options = {"plasticity": False, "initial_increment": 0.1, "max_increment": 0.1, **options}
    return StudySpec(name="inputs", type="nonlinear_static", materials=[assigned(material)], supports=supports, loads=loads,
                     nonlinear=NonlinearOptions(**options), solver=SolverOptions(extra=extra or {}))


def tip_of(mesh) -> int:
    return int(np.argmin(np.abs(mesh.nodes - [LENGTH, 0.0, 0.0]).sum(axis=1)))


# ------------------------------------------------------------------------------ the moment
def test_the_moment_keeps_its_size_and_direction_at_any_rotation_and_starts_as_the_linear_load():
    mesh = box_mesh((1.0, 0.6, 0.4), (2, 2, 2), origin=(3.0, -1.0, 2.0))
    vector = np.array([20.0, -35.0, 50.0])
    load = FaceMoment(mesh, [2, 4], vector)
    want = moment_vector(mesh, [2, 4], vector)
    start = load.evaluate(np.zeros(mesh.n_dof))
    assert np.abs(start - want).max() < ROUND_OFF * np.abs(want).max()
    for f in (turning([1.0, 2.0, -0.5], 2.0), turning([0.0, 1.0, 1.0], 0.7) @ np.diag([1.2, 0.9, 1.1])):
        x = mesh.nodes @ f.T + np.array([5.0, -2.0, 1.0]) + 0.02 * np.sin(7.0 * mesh.nodes[:, [1, 2, 0]])  # turned, stretched, warped
        force = load.evaluate((x - mesh.nodes).reshape(-1)).reshape(-1, 3)
        size = np.abs(force).sum()
        assert np.abs(force.sum(axis=0)).max() < ROUND_OFF * size
        for about in (np.zeros(3), x.mean(axis=0)):
            assert np.abs(np.cross(x - about, force).sum(axis=0) - vector).max() < ROUND_OFF * size * 10.0
    # a rotation alone turns the traction with the faces only as far as the moment, which stays, allows
    r = turning([1.0, 2.0, -0.5], 2.0)
    turned = load.evaluate((mesh.nodes @ r.T - mesh.nodes).reshape(-1)).reshape(-1, 3)
    along = FaceMoment(mesh, [2, 4], r.T @ vector).evaluate(np.zeros(mesh.n_dof)).reshape(-1, 3)
    assert np.abs(turned - along @ r.T).max() < ROUND_OFF * np.abs(turned).max()


def test_the_load_stiffness_of_the_moment_is_exact_for_turning_faces():
    mesh = box_mesh((1.0, 0.6, 0.4), (2, 2, 2))
    load = FaceMoment(mesh, [2], (20.0, -35.0, 50.0))
    r = turning([1.0, 2.0, -0.5], 1.1)
    u = (mesh.nodes @ r.T - mesh.nodes + 0.01 * np.sin(5.0 * mesh.nodes[:, [2, 0, 1]])).reshape(-1)
    x = mesh.nodes + u.reshape(-1, 3)
    left, right = load.low_rank(u, scale=0.8)

    def slope(v: np.ndarray) -> np.ndarray:
        h = 1.0e-6 / np.abs(v).max()
        return -0.8 * (load.evaluate(u + h * v) - load.evaluate(u - h * v))[load.dofs] / (2.0 * h)

    def product(v: np.ndarray) -> np.ndarray:
        return left @ (right.T @ v[load.dofs])

    for k in range(3):
        axis = np.eye(3)[k]
        turn, shift = np.cross(axis, x).reshape(-1), np.tile(axis, mesh.n_nodes)
        exact = slope(turn)
        assert np.abs(product(turn) - exact).max() < 1e-7 * np.abs(exact).max()
        assert np.abs(product(shift)).max() < 1e-9 * np.abs(exact).max()
    with pytest.raises(MeshError):  # nothing to hold a moment about its own line
        FaceMoment(sliver(), [2], (1.0, 0.0, 0.0))


def sliver():
    """A face so thin that it is a line."""
    return box_mesh((1.0, 1.0, 1e-9), (1, 1, 1))


def test_an_end_moment_bends_a_strip_to_a_half_circle():
    """``end_moment_cantilever`` at half of its load: the tip turns by 180 degrees."""
    mesh = strip()
    result = run_nonlinear_study(mesh, study([MomentLoad(faces=faces(2), vector=(0.0, -0.5 * CIRCLE, 0.0))], [Fixed(faces=faces(1))]),
                                 {1: STRIP})
    u = result.steps[-1].node_fields["displacement"][tip_of(mesh)]
    ux, uz = end_moment_cantilever.tip_position(0.5, LENGTH)
    assert abs(u[0] - ux) < TIP_TOL * LENGTH and abs(u[2] - uz) < TIP_TOL * LENGTH and abs(u[1]) < 1e-3 * LENGTH
    sm = result.summary
    assert np.abs(np.array(sm["applied_moment"]) - [0.0, -0.5 * CIRCLE, 0.0]).max() < 1e-8 * CIRCLE  # on the deformed shape
    assert np.abs(sm["applied_force"]).max() < 1e-6 * CIRCLE / LENGTH
    assert {c.name: c.status for c in result.checks}["equilibrium"] == "pass"
    assert sm["load_stiffness"] is None and sm["completed"] is True
    assert any("keeps its size and its direction in space" in a.text for a in result.assumptions)
    # nobody can say how many negative pivots the whole tangent has: part of it is outside the matrix
    assert all(r["negative_pivots"] is None for r in sm["increment_history"][1:])


def test_small_deformation_gives_the_beam_deflection_and_the_moment_is_a_dead_load():
    mesh = strip()
    moment = 1e-3 * CIRCLE
    result = run_nonlinear_study(mesh, study([MomentLoad(faces=faces(2), vector=(0.0, -moment, 0.0))], [Fixed(faces=faces(1))],
                                             large_deformation=False), {1: STRIP})
    u = result.steps[-1].node_fields["displacement"][tip_of(mesh)]
    assert u[2] == pytest.approx(moment * LENGTH**2 / (2.0 * E * INERTIA), rel=2e-3)
    assert not any("keeps its size and its direction in space" in a.text for a in result.assumptions)


def test_the_moment_works_with_oblique_supports_and_with_arc_length():
    """The strip turned in space, held by sliding planes: rotated nodal axes; then the same load by arc length."""
    moment = np.array([0.0, -0.2 * CIRCLE, 0.0])
    supports = [Fixed(faces=faces(1)), Frictionless(faces=faces(3))]
    r = turning([1.0, -2.0, 0.7], 0.9)
    ends = []
    for q, options in ((np.eye(3), {}), (r, {}), (np.eye(3), {"arc_length": True})):
        mesh = strip((20, 1, 1)) if q is not r else rotated_mesh(strip((20, 1, 1)), r)
        load = MomentLoad(faces=faces(2), vector=tuple(float(v) for v in q @ moment))
        result = run_nonlinear_study(mesh, study([load], supports, **options), {1: STRIP})
        assert result.steps[-1].value == pytest.approx(1.0, abs=1e-12)
        ends.append(result.steps[-1].node_fields["displacement"] @ q)
        assert np.abs(ends[-1] - ends[0]).max() < 1e-6 * np.abs(ends[0]).max()
    assert result.summary["arc_length"] is True and np.abs(ends[0]).max() > 0.4 * LENGTH
    # the stiffness of the moment is outside the matrix, so its factor cannot count the pivots of the tangent: the run
    # says that it looked for no bifurcation, from the first increment that carried the load to the last one
    sm = result.summary
    unchecked = sm["bifurcations_not_checked"]
    assert unchecked == list(range(1, sm["increments"] + 1)) and len(unchecked) >= 2
    assert sm["load_factor_history"][0]["negative_pivots"] == 0  # no load yet: nothing outside the matrix
    assert all(p["negative_pivots"] is None for p in sm["load_factor_history"][1:])
    (said,) = [note for note in result.provenance.notes if "were not looked for" in note]
    assert f"at {len(unchecked)} increments (from increment 1 to {unchecked[-1]})" in said
    assert "moment load" in said and "nl_arc_branch" in said and "Limit points are found all the same" in said


# ------------------------------------------------------------------------------ edges and temperature
def test_a_part_held_on_two_edges_turns_without_stress():
    """One bottom edge is a hinge and the opposite one is lifted: a rigid rotation by 30 degrees, exactly."""
    mesh = box_mesh((1.0, 0.4, 0.2), (3, 2, 1))
    bottom = 5  # z = 0; faces 1 and 2 are x = 0 and x = 1
    hinge = EdgeDisplacement(edges=EdgesBetween(faces_a=faces(1), faces_b=faces(bottom)), ux=0.0, uy=0.0, uz=0.0)
    lifted = EdgeDisplacement(edges=EdgesBetween(faces_a=faces(2), faces_b=faces(bottom)), uz=0.5)
    spec = study([ForceLoad(faces=faces(2), vector=(0.0, 0.0, 0.0))], [hinge, lifted], WARM)
    ok, why = supported(spec, mesh=mesh, materials={1: WARM})
    assert ok, why
    result = run_nonlinear_study(mesh, spec, {1: WARM})
    turn = turning([0.0, 1.0, 0.0], -np.pi / 6.0)
    u = result.steps[-1].node_fields["displacement"]
    assert np.abs(u - (mesh.nodes @ turn.T - mesh.nodes)).max() < 1e-8
    assert np.abs(result.steps[-1].node_fields["stress"]).max() < 1e-7 * E


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_a_linear_temperature_field_leaves_a_free_part_without_stress(device):
    """Small deformation: strain alpha g z in every direction is compatible, with a displacement that TET10 holds exactly."""
    mesh = box_mesh((1.0, 0.6, 0.4), (2, 2, 2))
    gradient, alpha = 100.0, WARM.thermal_expansion
    load = LinearTemperature(bodies=BodiesById(ids=[1]), point=(0.0, 0.0, 0.0), temperature=293.15, gradient=(0.0, 0.0, gradient))
    spec = study([load], [Fixed(faces=faces(1))], WARM, large_deformation=False, extra={"nl_element_device": device})
    spec = spec.model_copy(update={"reference_temperature": 293.15})
    x, y, z = mesh.nodes.T
    k = alpha * gradient
    want = np.stack([k * x * z, k * y * z, 0.5 * k * (z**2 - x**2 - y**2)], axis=1)
    # the face x = 0 is not free to move as the field wants: hold three lines of it by hand instead
    from fea.fem.shape import tet10_shape, tet_rule
    from fea.nonlinear import NewtonControls, solve_nonlinear

    origin, along, across = (int(np.argmin(np.abs(mesh.nodes - p).sum(axis=1))) for p in ([0, 0, 0], [1, 0, 0], [0, 0.6, 0]))
    held = np.array([3 * origin, 3 * origin + 1, 3 * origin + 2, 3 * along + 1, 3 * along + 2, 3 * across + 2])
    points = k * (z[mesh.tets] @ tet10_shape(tet_rule(4)[0]).T)
    result = solve_nonlinear(mesh, {1: WARM}, f_ext=np.zeros(mesh.n_dof), fixed_dofs=np.sort(held),
                             fixed_values=want.reshape(-1)[np.sort(held)], model="linear_elastic", thermal_strain=points,
                             options=NonlinearOptions(initial_increment=1.0), controls=NewtonControls(element_device=device))
    assert np.abs(result.u - want).max() < 1e-10 * np.abs(want).max()
    assert np.abs(result.steps[-1].elem_fields["stress_ip"]).max() < 1e-9 * E * k
    # the study path gives the same thermal strain: here with one face held, against the driver called by hand
    by_study = run_nonlinear_study(mesh, spec, {1: WARM})
    clamped = np.sort((3 * mesh.face_nodes(1)[:, None] + np.arange(3)).reshape(-1))
    by_hand = solve_nonlinear(mesh, {1: WARM}, f_ext=np.zeros(mesh.n_dof), fixed_dofs=clamped, model="linear_elastic",
                              thermal_strain=points, options=NonlinearOptions(initial_increment=1.0))
    assert np.abs(by_study.steps[-1].node_fields["displacement"] - by_hand.u).max() < 1e-9 * np.abs(by_hand.u).max()


# ------------------------------------------------------------------------------ typed controls and refusals
def test_the_typed_controls_are_read():
    pull = [ForceLoad(faces=faces(2), vector=(1e3, 0.0, 0.0))]
    hold = [Fixed(faces=faces(1))]
    plan = plan_study(study(pull, hold, residual_tolerance=1e-6, correction_tolerance=1e-4, max_iterations=7, arc_length=True,
                            load_stiffness="full", pressure="dead", extra={"nl_arc_increments": 5}))
    c = plan.controls
    assert not plan.problems and plan.pressure == "dead" and plan.load_stiffness == "full"
    assert (c.residual_tolerance, c.correction_tolerance, c.max_iterations, c.arc_length, c.arc_increments) == (1e-6, 1e-4, 7, True, 5)
    default = plan_study(study(pull, hold)).controls
    assert default.max_iterations == 20 and default.residual_tolerance == 1e-8 and default.arc_length is False
    older = plan_study(study(pull, hold, extra={"nl_max_iterations": 7, "nl_arc_length": True})).controls
    assert older.max_iterations == 7 and older.arc_length is True  # stored studies keep their meaning


def test_a_control_given_twice_is_refused_even_past_the_contract():
    spec = study([ForceLoad(faces=faces(2), vector=(1e3, 0.0, 0.0))], [Fixed(faces=faces(1))], extra={"nl_max_iterations": 7})
    both = spec.model_copy(update={"nonlinear": spec.nonlinear.model_copy(update={"max_iterations": 9})})
    ok, why = supported(both)
    assert not ok and "nonlinear.max_iterations is also given as solver.extra['nl_max_iterations']" in why


def test_messages_name_the_control_as_the_study_gave_it():
    press = [PressureLoad(faces=faces(2), magnitude=1e6)]
    hold = [Fixed(faces=faces(1))]
    ok, why = supported(study(press, hold, large_deformation=False, pressure="follower"))
    assert not ok and why.startswith("nonlinear.pressure = 'follower' needs large_deformation")
    ok, why = supported(study(press, hold, large_deformation=False, extra={"nl_pressure": "follower"}))
    assert not ok and why.startswith("nl_pressure = 'follower' needs large_deformation")
    assert any("nonlinear.pressure = 'dead'" in note for note in plan_study(study(press, hold, pressure="dead")).notes)


def test_temperatures_of_a_stored_result_are_needed_and_used():
    hold, mesh = [Fixed(faces=faces(1))], strip((2, 1, 1))
    spec = study([TemperatureFromResult(result_id="r1", bodies=BodiesById(ids=[1]))], hold, WARM)
    assert supported(spec) == (True, "") and "loads.temperature_result" in HANDLED
    with pytest.raises(InputError, match="'r1', which was not passed in"):
        run_nonlinear_study(mesh, spec, {1: WARM})
    field = 300.0 + 40.0 * mesh.nodes[:, 0] / np.ptp(mesh.nodes[:, 0])
    a = run_nonlinear_study(mesh, spec, {1: WARM}, temperatures={"r1": field}).steps[-1].node_fields["displacement"]
    b = run_nonlinear_study(mesh, spec, {1: WARM}, temperatures={"r1": field + 10.0}).steps[-1].node_fields["displacement"]
    assert np.abs(b).max() > 1.05 * np.abs(a).max()


def test_an_input_missing_from_the_list_is_refused_by_name(monkeypatch):
    spec = study([TemperatureFromResult(result_id="r1", bodies=BodiesById(ids=[1]))], [Fixed(faces=faces(1))], WARM)
    monkeypatch.setattr("fea.nonlinear.study.HANDLED", HANDLED - {"loads.temperature_result"})
    ok, why = supported(spec)
    assert not ok and "it cannot use temperatures from a stored result" in why
