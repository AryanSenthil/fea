"""Moments that keep their size and direction while their faces turn, in the explicit engine.

The forces on a deformed shape against the nonlinear solver's moment load (``fea.nonlinear.moment``) and against what a
moment is (no net force, the moment about every point); the time loop against the spin-up of a free block and against the
static solver on a strip rolled into a quarter circle.
"""

import numpy as np
import pytest
from explicit_cases import dofs, material, rotation

from fea.core.errors import InputError, MeshError
from fea.core.geometry import BodiesById, FacesById
from fea.core.study import (
    Amplitude,
    Fixed,
    MaterialAssignment,
    MomentLoad,
    NonlinearOptions,
    SolverOptions,
    StudySpec,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import (
    ExplicitOptions,
    FaceMoment,
    NodalLoad,
    lumped_mass,
    moment_forces,
    run_explicit,
    run_explicit_study,
    supported,
)
from fea.explicit.study_plan import face_moments, nodal_loads, plan_study
from fea.fem.loads import moment_vector
from fea.nonlinear.moment import FaceMoment as NewtonMoment
from fea.nonlinear.study import run_nonlinear_study

pytestmark = pytest.mark.gpu

X0, X1, Y0, Y1, Z0, Z1 = (BOX_FACES[name] for name in ("x0", "x1", "y0", "y1", "z0", "z1"))
STEEL = material(E=200e9, nu=0.3, rho=7800.0)

#: Largest difference between the kernels' nodal forces and the host reference, over the largest force
#: (measured: 1.6e-15 in float64, 1.5e-7 in float32).
FORCE_TOL = {"float64": 1e-13, "float32": 2e-6}
#: Net force over the largest nodal force, and error of the moment about a point over the moment (measured: 3e-15 and
#: 2e-15 in float64, 1e-7 in float32).
BALANCE_TOL = {"float64": 1e-12, "float32": 2e-6}
#: A free block spun up by a moment: its angular momentum against M t, over M T (measured: 6e-16; central differences
#: keep it to round-off), and its angle after half a turn against M t^2 / (2 I), over the angle (measured: 5.6e-6).
MOMENTUM_TOL = 1e-12
ANGLE_TOL = 1e-4
#: A strip rolled into a quarter circle: its tip against the static Newton solver, over the deflection (measured: 2e-8),
#: and against the beam formula (measured: 0.22 %, the error of ten elements along the strip).
STRIP_TOL = 1e-5
STRIP_BEAM_TOL = 5e-3


def bent(mesh, amount=0.2):
    """A displacement field that stretches, shears and curves every face: positions are quadratic in the coordinates."""
    size = np.ptp(mesh.nodes, axis=0).max()
    x = mesh.nodes / size
    u = np.column_stack([0.3 * x[:, 0] + x[:, 1] * x[:, 2] + 0.5 * x[:, 1] ** 2,
                         -0.2 * x[:, 1] + 0.7 * x[:, 0] * x[:, 2] - 0.4 * x[:, 0] ** 2,
                         0.25 * x[:, 2] + 0.6 * x[:, 0] * x[:, 1] + 0.3 * x[:, 2] ** 2])
    return amount * size * u


# ------------------------------------------------------------------------------------------ the forces
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_the_forces_on_a_deformed_shape_are_those_of_the_nonlinear_solver(dtype):
    mesh = box_mesh((0.1, 0.08, 0.06), (3, 2, 2))
    loads = [FaceMoment([X1], (3.0, -2.0, 5.0)), FaceMoment([Y1, Z0], (0.0, 4.0, 1.0)), FaceMoment([X1, Z1], (-1.5, 0.5, 2.0))]  # x1 is under two
    references = [NewtonMoment(mesh, load.faces, load.vector) for load in loads]
    for u in (np.zeros((mesh.n_nodes, 3)), bent(mesh), bent(mesh, -0.35) + np.array([0.3, -0.2, 0.1])):
        force = moment_forces(mesh, {1: STEEL}, loads, u, dtype=dtype)
        expect = sum(reference.evaluate(u.reshape(-1)) for reference in references).reshape(-1, 3)
        assert np.abs(force - expect).max() / np.abs(expect).max() < FORCE_TOL[dtype]
    loaded = np.unique(mesh.tris[mesh.face_tris([X1, Y1, Z0, Z1])])
    assert not force[np.setdiff1d(np.arange(mesh.n_nodes), loaded)].any()  # no force on a node no moment touches
    on_cpu = moment_forces(mesh, {1: STEEL}, loads, u, dtype=dtype, device="cpu")  # Warp's CPU device: the same kernels
    assert np.abs(on_cpu - force).max() / np.abs(expect).max() < FORCE_TOL[dtype]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_they_add_up_to_no_force_and_to_the_moment_however_the_faces_have_turned(dtype):
    """What makes the load a moment: no net force, and the same moment about every point. Its vector stays where it is
    in space when the part is turned, bent and stretched; the nodal forces of the undeformed faces lose it."""
    mesh = box_mesh((0.1, 0.08, 0.06), (3, 2, 2))
    vector = np.array([3.0, -2.0, 5.0])
    turn = rotation((1.0, 2.0, -1.0), 1.9)
    dead = moment_vector(mesh, [X1, Y1], vector).reshape(-1, 3)
    for moved in (mesh.nodes, mesh.nodes + bent(mesh), (mesh.nodes + bent(mesh, 0.3)) @ turn.T + np.array([0.4, 0.1, -0.2])):
        force = moment_forces(mesh, {1: STEEL}, FaceMoment([X1, Y1], vector), moved - mesh.nodes, dtype=dtype)
        assert np.abs(force.sum(axis=0)).max() < BALANCE_TOL[dtype] * np.abs(force).max()
        for about in (np.zeros(3), np.array([5.0, -3.0, 2.0])):
            assert np.abs(np.cross(moved - about, force).sum(axis=0) - vector).max() < BALANCE_TOL[dtype] * np.abs(vector).max() * (1.0 + np.abs(about).max() / 0.1)
    lost = np.cross(moved, dead).sum(axis=0)
    assert np.abs(lost - vector).max() > 0.5 * np.abs(vector).max()  # the same nodes with the forces of the start


def test_at_rest_it_is_the_load_of_the_linear_path_and_the_history_scales_it():
    mesh = box_mesh((0.1, 0.08, 0.06), (2, 2, 2))
    vector, still = (1.0, 2.0, -3.0), np.zeros((mesh.n_nodes, 3))
    dead = moment_vector(mesh, [X1, Y0], vector).reshape(-1, 3)
    at_rest = moment_forces(mesh, {1: STEEL}, FaceMoment([X1, Y0], vector), still)
    assert np.abs(at_rest - dead).max() / np.abs(dead).max() < 1e-13
    ramped = FaceMoment([X1, Y0], vector, amplitude=lambda t: t / 4.0e-3)
    for time, factor in ((0.0, 0.0), (1.0e-3, 0.25), (4.0e-3, 1.0)):
        force = moment_forces(mesh, {1: STEEL}, ramped, still, time=time)
        assert np.abs(force - factor * dead).max() / np.abs(dead).max() < 1e-13


def test_a_record_that_is_no_moment_is_refused():
    mesh = box_mesh((0.1, 0.08, 0.06), (1, 1, 1))
    still = np.zeros((mesh.n_nodes, 3))
    with pytest.raises(InputError, match="FaceMoment records"):
        moment_forces(mesh, {1: STEEL}, [([X1], (0.0, 0.0, 1.0))], still)
    with pytest.raises(InputError, match="three finite components"):
        moment_forces(mesh, {1: STEEL}, FaceMoment([X1], (0.0, np.nan, 1.0)), still)
    with pytest.raises(InputError, match="three finite components"):
        moment_forces(mesh, {1: STEEL}, FaceMoment([X1], (0.0, 1.0)), still)
    with pytest.raises(InputError, match="selects no faces") as err:
        moment_forces(mesh, {1: STEEL}, FaceMoment([], (0.0, 0.0, 1.0)), still)
    assert err.value.code == "no_faces"
    with pytest.raises(MeshError) as err:
        moment_forces(mesh, {1: STEEL}, FaceMoment([99], (0.0, 0.0, 1.0)), still)
    assert err.value.code == "unknown_face"
    with pytest.raises(InputError, match="no moment was given"):
        moment_forces(mesh, {1: STEEL}, [], still)
    with pytest.raises(InputError, match="dtype must be 'float32' or 'float64'"):  # it was taken as single precision
        moment_forces(mesh, {1: STEEL}, FaceMoment([X1], (0.0, 0.0, 1.0)), still, dtype="double")


# ------------------------------------------------------------------------------------------ the time loop
def test_a_free_block_is_spun_up_as_the_rigid_body_is():
    """A free block at rest with a moment M about k on one face, k a principal axis of its lumped masses with the moment
    of inertia I. Its angular momentum is M t: exactly, because the forces add up to M about every point at every step,
    and central differences keep the angular momentum. It turns by M t^2 / (2 I), here half a turn. With the nodal forces
    of the undeformed face the moment falls off as the face turns: the block ends 23 % short, with 38 % less spin.

    k is the axis of ``test_follower_pressure``: the lumped masses of this mesh have products of inertia about the
    axes of the cube.
    """
    side, time = 0.02, 3.0e-3
    mesh = box_mesh((side, side, side), (2, 2, 2))
    mass = lumped_mass(mesh, {1: STEEL})
    centre = (mass[:, None] * mesh.nodes).sum(axis=0) / mass.sum()
    r = mesh.nodes - centre
    inertia = (mass[:, None, None] * ((r * r).sum(axis=1)[:, None, None] * np.eye(3) - r[:, :, None] * r[:, None, :])).sum(axis=0)
    k = np.cross([1.0, 0.0, 0.0], np.ones(3))
    k /= np.linalg.norm(k)
    about_k = k @ inertia @ k
    assert np.abs(inertia @ k - about_k * k).max() < 1e-12 * about_k
    size = np.pi * 2.0 * about_k / time**2  # half a turn in the time

    def state(step):
        """Angular momentum about the centre of mass, velocity of that centre, and the angle about k of the best rigid fit."""
        u, v = step.node_fields["displacement"], step.node_fields["velocity"]
        v_centre = (mass[:, None] * v).sum(axis=0) / mass.sum()
        x = r + u - (mass[:, None] * u).sum(axis=0) / mass.sum()
        left, _, right = np.linalg.svd((mass[:, None, None] * x[:, :, None] * r[:, None, :]).sum(axis=0))
        fit = left @ np.diag([1.0, 1.0, np.linalg.det(left @ right)]) @ right
        axis = np.array([fit[2, 1] - fit[1, 2], fit[0, 2] - fit[2, 0], fit[1, 0] - fit[0, 1]])
        angle = np.arctan2(0.5 * axis @ k, 0.5 * (np.trace(fit) - 1.0))
        return (mass[:, None] * np.cross(x, v - v_centre)).sum(axis=0), v_centre, angle % (2.0 * np.pi)

    options = ExplicitOptions(material_model="neo_hookean")
    out = run_explicit(mesh, {1: STEEL}, duration=time, moment=FaceMoment([X1], size * k), output_interval=time / 8, dtype="float64", options=options)
    rim_speed = size * time / about_k * side
    for step in out.steps:
        momentum, v_centre, angle = state(step)
        exact = 0.5 * size / about_k * step.value**2
        assert np.abs(momentum - size * step.value * k).max() < MOMENTUM_TOL * size * time
        assert np.abs(v_centre).max() < MOMENTUM_TOL * rim_speed  # no net force: the centre of mass stays where it is
        assert abs(angle - exact) < ANGLE_TOL * np.pi, (step.value, angle, exact)
    assert angle == pytest.approx(np.pi, rel=ANGLE_TOL)
    assert abs(out.energy["balance_error"][-1]) < 1e-4  # the work of the moment is in the external work
    # the nodal forces of the undeformed face, for the size of what is told apart
    dead = run_explicit(mesh, {1: STEEL}, duration=time, f_ext=NodalLoad(moment_vector(mesh, [X1], size * k).reshape(-1, 3)),
                        output_interval=time, dtype="float64", options=options)
    momentum, _, angle = state(dead.steps[-1])
    assert angle < 0.8 * np.pi and momentum @ k < 0.65 * size * time


# ------------------------------------------------------------------------------------------ studies
def faces(*ids):
    return FacesById(ids=list(ids))


def event(kind="dynamic", *, duration=1.0e-4, mat=STEEL, large=True, extra=None, solver=None, **fields) -> StudySpec:
    """A resolved study of one body with large deformation on."""
    timing = {key: fields.pop(key) for key in ("output_interval", "rayleigh_alpha") if key in fields}
    return StudySpec(
        name="turned", type=kind, materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=mat)],
        transient=TransientOptions(duration=duration, scheme="explicit", **timing),
        nonlinear=NonlinearOptions(large_deformation=large), solver=SolverOptions(extra=extra or {}, **(solver or {})), **fields)


def table(amplitude):
    times, factors = np.array(amplitude.points).T
    return lambda t: float(np.interp(t, times, factors))


def same_fields(result, direct):
    assert len(result.steps) == len(direct.steps) and result.summary["time_steps"] == direct.n_steps
    for mine, theirs in zip(result.steps, direct.steps, strict=True):
        assert mine.value == theirs.value
        for name in ("displacement", "velocity", "stress", "reaction_force"):
            assert np.array_equal(mine.node_fields[name], theirs.node_fields[name]), name


def test_with_large_deformation_a_study_gives_its_moments_to_the_engine_to_work_out_on_the_deformed_faces():
    """It was refused (``moment_with_large_deformation``): the engine had nodal forces that stay as they are only."""
    mesh, duration = box_mesh((0.1, 0.05, 0.05), (4, 2, 2)), 1.0e-4
    pulse = Amplitude(name="pulse", points=[(0.0, 0.0), (2.0e-5, 1.0), (1.0e-4, 0.4)])
    loads = [MomentLoad(faces=faces(X1), vector=(0.0, 2.0e3, 5.0e2), amplitude="pulse"), MomentLoad(faces=faces(Z1), vector=(3.0e2, 0.0, 0.0)),
             MomentLoad(faces=faces(Y1), vector=(0.0, 0.0, 0.0))]
    study = event(duration=duration, output_interval=duration / 4, amplitudes=[pulse], solver={"precision": "double"},
                  supports=[Fixed(faces=faces(X0))], loads=loads)
    assert supported(study) == (True, "") and supported(study, mesh=mesh, materials={1: STEEL}) == (True, "")
    plan = plan_study(study, mesh, {1: STEEL})
    (rest,) = nodal_loads(mesh, study, {1: STEEL}, plan)
    assert plan.deformed_moments == (0, 1) and not rest.pattern.any()  # the one of size zero stays a nodal force: none
    common = {"duration": duration, "output_interval": duration / 4, "dtype": "float64", "fixed_dofs": dofs(mesh.face_nodes(X0)),
              "options": ExplicitOptions(material_model={1: "neo_hookean"}, energy_interval=duration / 200, energy_min_steps=10)}
    result = run_explicit_study(mesh, study, {1: STEEL})
    same_fields(result, run_explicit(mesh, {1: STEEL}, moment=[FaceMoment([X1], (0.0, 2.0e3, 5.0e2), table(pulse)),
                                                               FaceMoment([Z1], (3.0e2, 0.0, 0.0))], **common))
    assert result.summary["moment"] == "deformed" and result.summary["pressure"] is None
    said = [a.text for a in result.assumptions]
    assert any("A moment keeps its size and its direction in space while its faces turn" in text and "not a conservative load" in text
               for text in said)
    assert any(text.startswith("Forces keep their original direction") for text in said) and not any(text.startswith("Loads keep") for text in said)

    # without large deformation the moment is the nodal forces of the undeformed faces, as before
    small = event(duration=duration, output_interval=duration / 4, amplitudes=[pulse], solver={"precision": "double"}, large=False,
                  supports=[Fixed(faces=faces(X0))], loads=loads)
    plan = plan_study(small, mesh, {1: STEEL})
    assert plan.deformed_moments == () and not face_moments(small, plan)
    stays = run_explicit_study(mesh, small, {1: STEEL})
    same_fields(stays, run_explicit(mesh, {1: STEEL}, f_ext=[
        NodalLoad(moment_vector(mesh, [X1], (0.0, 2.0e3, 5.0e2)).reshape(-1, 3), table(pulse)),
        NodalLoad((moment_vector(mesh, [Z1], (3.0e2, 0.0, 0.0)) + moment_vector(mesh, [Y1], (0.0, 0.0, 0.0))).reshape(-1, 3), None)],
        **{**common, "options": ExplicitOptions(material_model={1: "linear"}, energy_interval=duration / 200, energy_min_steps=10)}))
    assert stays.summary["moment"] == "dead" and not any("A moment keeps its size" in a.text for a in stays.assumptions)


def test_a_moment_on_a_body_whose_model_keeps_the_undeformed_shape_stays_as_it_is_at_the_start():
    """As in the nonlinear solver: a small-deformation model named by the owner says that the body turns little."""
    mesh = box_mesh((0.1, 0.05, 0.05), (2, 1, 1))
    study = event(loads=[MomentLoad(faces=faces(X1), vector=(0.0, 10.0, 0.0))], supports=[Fixed(faces=faces(X0))],
                  extra={"explicit_material_model": "linear"})
    assert supported(study, mesh=mesh, materials={1: STEEL}) == (True, "")
    plan = plan_study(study, mesh, {1: STEEL})
    assert plan.deformed_moments == () and not face_moments(study, plan)
    (pattern,) = nodal_loads(mesh, study, {1: STEEL}, plan)
    assert np.array_equal(pattern.pattern, moment_vector(mesh, [X1], (0.0, 10.0, 0.0)).reshape(-1, 3))
    assert any("load 0 (a moment) keeps the nodal forces of the undeformed faces although large deformation is on" in note for note in plan.notes)
    result = run_explicit_study(mesh, study, {1: STEEL})
    assert result.summary["moment"] == "dead" and any("load 0 (a moment)" in note for note in result.provenance.notes)


def test_a_slow_event_ramps_a_moment_like_every_other_load():
    mesh, duration = box_mesh((0.1, 0.05, 0.05), (2, 1, 1)), 2.0e-3
    study = event("quasi_static", duration=duration, supports=[Fixed(faces=faces(X0))], loads=[MomentLoad(faces=faces(X1), vector=(40.0, 0.0, 0.0))])
    plan = plan_study(study, mesh, {1: STEEL})
    (load,) = face_moments(study, plan)
    assert [load.amplitude(t) for t in (0.0, duration / 4, duration)] == [0.0, 0.25, 1.0] and load.vector == (40.0, 0.0, 0.0) and list(load.faces) == [X1]
    result = run_explicit_study(mesh, study, {1: STEEL})
    held = mesh.face_nodes(X0)
    reaction = result.steps[-1].node_fields["reaction_force"][held]
    moved = (mesh.nodes + result.steps[-1].node_fields["displacement"])[held]
    carried = np.cross(moved, reaction).sum(axis=0)
    assert carried[0] == pytest.approx(-40.0, rel=0.02) and np.abs(carried[1:]).max() < 0.8  # the held end carries the twisting moment
    assert np.abs(reaction.sum(axis=0)).max() < 0.02 * 40.0 / 0.05  # and no force to speak of


def test_a_strip_rolled_into_a_quarter_circle_comes_to_rest_where_the_static_solver_puts_it():
    """A clamped strip with a moment on its end face that bends it into a quarter of a circle (surface strain 8 %). The
    event ramps the moment, holds it and damps the motion; the answer it settles on is that of the Newton solver
    (``fea.nonlinear``, the same moment with its load stiffness), on the same mesh with the same material law, and both
    are the beam's arc of radius E I / M within the error of the mesh. Poisson's ratio is zero so that the solid bends as
    the beam does. Measured: the tip is 2e-8 of its deflection from the static solver's (7e-8 at three eighths of a
    circle) and 0.22 % from the arc.

    What the load cannot do: it is not a conservative one, and at a half circle on this strip (surface strain 16 % at the
    loaded face) it feeds the vibration of that face. The strip reaches the static answer and then starts to shake, which
    the energy record shows as work that grows while the part is at rest.
    """
    length, width, thick, angle = 0.05, 0.01, 0.005, np.pi / 2.0
    rubber = material(name="rubber", E=1.0e7, nu=0.0, rho=1000.0)
    mesh = box_mesh((length, width, thick), (10, 2, 1))
    tip = mesh.face_nodes(X1)
    size = angle * 1.0e7 * width * thick**3 / 12.0 / length  # M = angle E I / L
    held = [Fixed(faces=faces(X0))]
    omega = 1.875**2 * np.sqrt(1.0e7 * thick**2 / (12.0 * 1000.0 * length**4))  # the first bending mode
    moving = event(duration=0.12, mat=rubber, rayleigh_alpha=2.0 * omega, output_interval=0.12, supports=held,
                   loads=[MomentLoad(faces=faces(X1), vector=(0.0, size, 0.0), amplitude="turn")],
                   amplitudes=[Amplitude(name="turn", points=[(0.0, 0.0), (0.02, 1.0), (1.0, 1.0)])])
    at_rest = run_explicit_study(mesh, moving, {1: rubber})
    assert at_rest.summary["energy_history"]["kinetic"][-1] < 1e-9 * max(at_rest.summary["energy_history"]["internal"])
    assert at_rest.summary["moment"] == "deformed"
    static = StudySpec(name="rolled", type="nonlinear_static", materials=moving.materials, supports=held,
                       loads=[MomentLoad(faces=faces(X1), vector=(0.0, size, 0.0))], nonlinear=NonlinearOptions(large_deformation=True),
                       solver=SolverOptions(device="cpu", extra={"nl_model": "neo_hookean"}))
    newton = run_nonlinear_study(mesh, static, {1: rubber}).steps[-1].node_fields["displacement"][tip].mean(axis=0)
    radius = length / angle
    arc = np.array([radius * np.sin(angle) - length, 0.0, -radius * (1.0 - np.cos(angle))])
    deflection = abs(arc[2])
    here = at_rest.steps[-1].node_fields["displacement"][tip].mean(axis=0)
    assert np.abs(here - newton).max() < STRIP_TOL * deflection, np.abs(here - newton).max() / deflection
    assert np.abs(here - arc).max() < STRIP_BEAM_TOL * deflection, np.abs(here - arc).max() / deflection
