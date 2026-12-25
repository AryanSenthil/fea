"""Pressures that follow the surface in the explicit engine.

The force on a deformed shape against the nonlinear solver's follower load (``fea.nonlinear.follower``) and against
closed forms; the time loop against the flight of a spinning block and the hydrostatic compression of a soft one.
"""

import numpy as np
import pytest
from explicit_cases import dofs, material, rotation
from scipy.optimize import brentq

from fea.core.errors import InputError, MeshError, NotSupportedError
from fea.core.geometry import BodiesById, FacesById
from fea.core.study import (
    Amplitude,
    Fixed,
    MaterialAssignment,
    NonlinearOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import (
    ExplicitOptions,
    FacePressure,
    NodalLoad,
    lumped_mass,
    pressure_forces,
    run_explicit,
    run_explicit_study,
    supported,
)
from fea.explicit.study_plan import face_pressures, nodal_loads, plan_study
from fea.fem.loads import pressure_vector
from fea.nonlinear.follower import FollowerPressure
from fea.nonlinear.study import run_nonlinear_study

pytestmark = pytest.mark.gpu

X0, X1, Y0, Y1, Z0, Z1 = (BOX_FACES[name] for name in ("x0", "x1", "y0", "y1", "z0", "z1"))
STEEL = material(E=200e9, nu=0.3, rho=7800.0)

#: Largest difference between the kernel's nodal forces and the host reference, over the largest force.
FORCE_TOL = {"float64": 1e-13, "float32": 2e-6}
#: Resultant force and moment of a uniform pressure on a closed surface, over pressure times area (times the size).
CLOSED_TOL = {"float64": 1e-13, "float32": 2e-6}
#: A spinning block under a pressure on one face: velocity and place of its centre of mass against the rigid body
#: (measured: velocity 2.4e-5 of the largest speed, place 1.5e-5 of the drift after one turn, 9576 time steps).
SPIN_TOL = 2e-4
#: A soft block pressed from all sides: stretch against the closed form (measured: 1e-16 in float64, 1.1e-8 in float32)
#: and stress over the pressure (4e-15, 9e-7), where a pressure on the undeformed faces is 7.2 % away in strain.
HYDROSTATIC_TOL = {"float64": 1e-12, "float32": 1e-6}
HYDROSTATIC_STRESS_TOL = {"float64": 1e-11, "float32": 2e-5}
#: A strip bent far by a pressure: its tip against the static Newton solver, over the deflection (measured: 5e-8).
STRIP_TOL = 1e-5


def bent(mesh, amount=0.2):
    """A displacement field that stretches, shears and curves every face: positions are quadratic in the coordinates."""
    size = np.ptp(mesh.nodes, axis=0).max()
    x = mesh.nodes / size
    u = np.column_stack([0.3 * x[:, 0] + x[:, 1] * x[:, 2] + 0.5 * x[:, 1] ** 2,
                         -0.2 * x[:, 1] + 0.7 * x[:, 0] * x[:, 2] - 0.4 * x[:, 0] ** 2,
                         0.25 * x[:, 2] + 0.6 * x[:, 0] * x[:, 1] + 0.3 * x[:, 2] ** 2])
    return amount * size * u


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_the_force_on_a_deformed_shape_is_that_of_the_nonlinear_solver(dtype):
    mesh = box_mesh((0.1, 0.08, 0.06), (3, 2, 2))
    loads = [FacePressure([X1], 3.0e5), FacePressure([Y1, Z0], -1.2e5), FacePressure([X1, Z1], 0.4e5)]  # x1 is under two of them
    reference = FollowerPressure(mesh, [(load.faces, load.magnitude) for load in loads])
    for u in (np.zeros((mesh.n_nodes, 3)), bent(mesh), bent(mesh, -0.35) + np.array([0.3, -0.2, 0.1])):
        force = pressure_forces(mesh, {1: STEEL}, loads, u, dtype=dtype)
        expect = reference.evaluate(u).reshape(-1, 3)
        assert np.abs(force - expect).max() / np.abs(expect).max() < FORCE_TOL[dtype]
    loaded = np.unique(mesh.tris[mesh.face_tris([X1, Y1, Z0, Z1])])
    assert not force[np.setdiff1d(np.arange(mesh.n_nodes), loaded)].any()  # no force on a node no pressure touches
    on_cpu = pressure_forces(mesh, {1: STEEL}, loads, u, dtype=dtype, device="cpu")  # Warp's CPU device: the same kernels
    assert np.abs(on_cpu - force).max() / np.abs(expect).max() < FORCE_TOL[dtype]


def test_at_rest_it_is_the_dead_load_and_the_history_scales_it():
    mesh = box_mesh((0.1, 0.08, 0.06), (2, 2, 2))
    dead = pressure_vector(mesh, [X1, Y0], 2.5e5).reshape(-1, 3)
    at_rest = pressure_forces(mesh, {1: STEEL}, FacePressure([X1, Y0], 2.5e5), np.zeros((mesh.n_nodes, 3)))
    assert np.abs(at_rest - dead).max() / np.abs(dead).max() < 1e-13
    ramped = FacePressure([X1, Y0], 2.5e5, amplitude=lambda t: t / 4.0e-3)
    for time, factor in ((0.0, 0.0), (1.0e-3, 0.25), (4.0e-3, 1.0)):
        force = pressure_forces(mesh, {1: STEEL}, ramped, np.zeros((mesh.n_nodes, 3)), time=time)
        assert np.abs(force - factor * dead).max() / np.abs(dead).max() < 1e-13


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_a_rigid_turn_turns_the_force_with_the_face(dtype):
    mesh = box_mesh((0.1, 0.08, 0.06), (2, 2, 2))
    load = FacePressure([X1, Z1], 4.0e5)
    rot = rotation((1.0, 2.0, -0.5), np.deg2rad(137.0))
    u = mesh.nodes @ rot.T - mesh.nodes + np.array([0.02, -0.01, 0.03])
    start = pressure_forces(mesh, {1: STEEL}, load, np.zeros((mesh.n_nodes, 3)), dtype=dtype)
    turned = pressure_forces(mesh, {1: STEEL}, load, u, dtype=dtype)
    assert np.abs(turned - start @ rot.T).max() / np.abs(start).max() < FORCE_TOL[dtype]
    assert np.abs(turned - start).max() / np.abs(start).max() > 0.5  # a dead load would have stayed


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_a_uniform_pressure_on_a_closed_surface_has_no_resultant_on_any_shape(dtype):
    """The integral of the normal over a closed surface is zero, and so is its moment; the rule is exact on curved faces."""
    mesh = box_mesh((0.1, 0.08, 0.06), (3, 2, 2))
    p, area, size = 2.0e5, 2 * (0.1 * 0.08 + 0.1 * 0.06 + 0.08 * 0.06), 0.1
    for u in (np.zeros((mesh.n_nodes, 3)), bent(mesh), bent(mesh, -0.3)):
        force = pressure_forces(mesh, {1: STEEL}, FacePressure(list(range(1, 7)), p), u, dtype=dtype)
        assert np.abs(force).max() > 1e-3 * p * area / mesh.n_nodes  # there is a load
        assert np.abs(force.sum(axis=0)).max() / (p * area) < CLOSED_TOL[dtype]
        moment = np.cross(mesh.nodes + u, force).sum(axis=0)
        assert np.abs(moment).max() / (p * area * size) < CLOSED_TOL[dtype]
    one_face = pressure_forces(mesh, {1: STEEL}, FacePressure([X1], p), np.zeros((mesh.n_nodes, 3)), dtype=dtype)
    assert one_face.sum(axis=0) == pytest.approx([-p * 0.08 * 0.06, 0.0, 0.0], rel=1e-5, abs=1e-5 * p * 0.08 * 0.06)


def test_what_a_pressure_record_refuses():
    mesh = box_mesh((0.1, 0.08, 0.06), (1, 1, 1))
    still = np.zeros((mesh.n_nodes, 3))
    with pytest.raises(MeshError) as err:
        pressure_forces(mesh, {1: STEEL}, FacePressure([99], 1.0e5), still)
    assert err.value.code == "unknown_face"
    with pytest.raises(InputError, match="finite"):
        pressure_forces(mesh, {1: STEEL}, FacePressure([X1], float("nan")), still)
    with pytest.raises(InputError, match="FacePressure"):
        pressure_forces(mesh, {1: STEEL}, [([X1], 1.0e5)], still)
    with pytest.raises(InputError, match="no pressure"):
        pressure_forces(mesh, {1: STEEL}, [], still)
    with pytest.raises(InputError, match="dtype must be 'float32' or 'float64'"):  # it was taken as single precision
        pressure_forces(mesh, {1: STEEL}, FacePressure([X1], 1.0e5), still, dtype="double")


# ------------------------------------------------------------------------------------------ the time loop
def test_a_spinning_block_under_a_pressure_on_one_face_flies_as_the_rigid_body_does():
    """A block that spins at ``w`` about an axis k through its centre, with a pressure p on a face whose normal n0 is square
    to k. The force pA turns with the block, so with m = k x n0 and a = pA / mass the centre of mass moves on a cycloid:
    v = -(a / w) (sin wt n0 + (1 - cos wt) m), x = -(a / w^2) ((1 - cos wt) n0 + (wt - sin wt) m). After one turn it is at
    rest again, 2 pi a / w^2 to the side of where it started. A pressure that kept its first direction would have it at
    speed a t along n0.

    k is a principal axis of the lumped masses, not of the cube: on this mesh the lumped masses have products of inertia
    of 3 % (every cell is cut along the same diagonal), and a block spun about z wobbles by 10 degrees with or without
    the pressure.
    """
    side, p, w = 0.02, 1.0e6, 2000.0
    mesh = box_mesh((side, side, side), (2, 2, 2))
    mass = lumped_mass(mesh, {1: STEEL})
    centre = (mass[:, None] * mesh.nodes).sum(axis=0) / mass.sum()
    r = mesh.nodes - centre
    inertia = (mass[:, None, None] * ((r * r).sum(axis=1)[:, None, None] * np.eye(3) - r[:, :, None] * r[:, None, :])).sum(axis=0)
    assert abs(inertia[0, 1]) > 0.02 * inertia[0, 0]  # the reason for the choice of axis
    n0 = np.array([1.0, 0.0, 0.0])
    k = np.cross(n0, np.ones(3))  # square to the normal and to the one axis of symmetry the lumped masses have
    k /= np.linalg.norm(k)
    assert np.abs(inertia @ k - (k @ inertia @ k) * k).max() < 1e-12 * inertia[0, 0]
    m = np.cross(k, n0)
    turn = 2.0 * np.pi / w
    options = ExplicitOptions(material_model="neo_hookean")
    out = run_explicit(mesh, {1: STEEL}, duration=turn, pressure=FacePressure([X1], p), initial_velocity=np.cross(w * k, r),
                       output_interval=turn / 8, dtype="float64", options=options)
    a = p * side * side / mass.sum()
    worst_v = worst_x = 0.0
    for step in out.steps:
        t = step.value
        v = (mass[:, None] * step.node_fields["velocity"]).sum(axis=0) / mass.sum()
        x = (mass[:, None] * step.node_fields["displacement"]).sum(axis=0) / mass.sum()
        v_exact = -(a / w) * (np.sin(w * t) * n0 + (1.0 - np.cos(w * t)) * m)
        x_exact = -(a / w**2) * ((1.0 - np.cos(w * t)) * n0 + (w * t - np.sin(w * t)) * m)
        worst_v, worst_x = max(worst_v, np.abs(v - v_exact).max()), max(worst_x, np.abs(x - x_exact).max())
    largest_speed, drift = 2.0 * a / w, 2.0 * np.pi * a / w**2
    assert worst_v < SPIN_TOL * largest_speed and worst_x < SPIN_TOL * drift, (worst_v / largest_speed, worst_x / drift)
    assert np.abs(v).max() < SPIN_TOL * largest_speed  # at rest again after one turn
    assert abs(out.energy["balance_error"][-1]) < 1e-3  # the work of the pressure is in the external work
    # the same block with the pressure as a dead load, for the size of what is told apart
    dead = run_explicit(mesh, {1: STEEL}, duration=turn, f_ext=NodalLoad(pressure_vector(mesh, [X1], p)), initial_velocity=np.cross(w * k, r),
                        output_interval=turn, dtype="float64", options=options)
    v_dead = (mass[:, None] * dead.steps[-1].node_fields["velocity"]).sum(axis=0) / mass.sum()
    assert v_dead @ n0 == pytest.approx(-a * turn, rel=1e-6) and a * turn > 3.0 * largest_speed


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_a_soft_block_pressed_from_all_sides_shrinks_as_its_material_law_says(dtype):
    """Pressure p on three faces of a cube, the three opposite ones on symmetry planes: every direction shrinks by the same
    stretch s, and the true stress is -p. With the engine's neo-Hookean law, tau = mu (s^2 - 1) + 3 lambda ln s = -p s^3.
    A pressure on the undeformed faces would give -p s instead (7.2 % more strain here)."""
    side, p = 0.02, 1.0e6
    rubber = material(E=1.0e7, nu=0.3, rho=1000.0)
    lam, mu = 1.0e7 * 0.3 / (1.3 * 0.4), 1.0e7 / 2.6
    mesh = box_mesh((side, side, side), (2, 2, 2))
    held = np.concatenate([dofs(mesh.face_nodes(face), (axis,)) for face, axis in ((X0, 0), (Y0, 1), (Z0, 2))])
    omega = np.pi / (2.0 * side) * np.sqrt((lam + 2.0 * mu) / 1000.0)  # the lowest mode along one axis
    out = run_explicit(mesh, {1: rubber}, duration=40.0 / omega, pressure=FacePressure([X1, Y1, Z1], p), fixed_dofs=held,
                       output_interval=40.0 / omega, dtype=dtype, options=ExplicitOptions(material_model="neo_hookean", mass_damping=2.0 * omega))
    follows = brentq(lambda s: mu * (s * s - 1.0) + 3.0 * lam * np.log(s) + p * s**3, 0.8, 1.0)
    dead = brentq(lambda s: mu * (s * s - 1.0) + 3.0 * lam * np.log(s) + p * s, 0.8, 1.0)
    assert (1.0 - dead) / (1.0 - follows) == pytest.approx(1.072, abs=1e-3)
    u = out.steps[-1].node_fields["displacement"]
    stretch = 1.0 + u / np.where(mesh.nodes > 0.0, mesh.nodes, 1.0)
    moved = mesh.nodes > 0.0
    assert np.abs(stretch[moved] - follows).max() < HYDROSTATIC_TOL[dtype], np.abs(stretch[moved] - follows).max()
    assert abs(follows - dead) > 1e-3  # far more than the tolerance: the answer is that of a pressure on the deformed faces
    stress, tol = out.steps[-1].node_fields["stress"], HYDROSTATIC_STRESS_TOL[dtype] * p
    assert np.abs(stress[:, :3] + p).max() < tol and np.abs(stress[:, 3:]).max() < tol


# ------------------------------------------------------------------------------------------ studies
def faces(*ids):
    return FacesById(ids=list(ids))


def event(kind="dynamic", *, duration=1.0e-4, mat=STEEL, pressure="auto", large=True, extra=None, solver=None, **fields) -> StudySpec:
    """A resolved study of one body with large deformation on."""
    timing = {key: fields.pop(key) for key in ("output_interval", "rayleigh_alpha") if key in fields}
    return StudySpec(
        name="pressed", type=kind, materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=mat)],
        transient=TransientOptions(duration=duration, scheme="explicit", **timing),
        nonlinear=NonlinearOptions(large_deformation=large, pressure=pressure), solver=SolverOptions(extra=extra or {}, **(solver or {})), **fields)


def table(amplitude):
    times, factors = np.array(amplitude.points).T
    return lambda t: float(np.interp(t, times, factors))


def same_fields(result, direct):
    assert len(result.steps) == len(direct.steps) and result.summary["time_steps"] == direct.n_steps
    for mine, theirs in zip(result.steps, direct.steps, strict=True):
        assert mine.value == theirs.value
        for name in ("displacement", "velocity", "stress", "reaction_force"):
            assert np.array_equal(mine.node_fields[name], theirs.node_fields[name]), name


def test_with_large_deformation_a_study_gives_its_pressures_to_the_engine_as_ones_that_follow():
    mesh, duration = box_mesh((0.1, 0.05, 0.05), (4, 2, 2)), 1.0e-4
    pulse = Amplitude(name="pulse", points=[(0.0, 0.0), (2.0e-5, 1.0), (1.0e-4, 0.4)])
    loads = [PressureLoad(faces=faces(Z1), magnitude=3.0e7, amplitude="pulse"), PressureLoad(faces=faces(Y1), magnitude=1.0e7)]
    study = event(duration=duration, output_interval=duration / 4, amplitudes=[pulse], solver={"precision": "double"},
                  supports=[Fixed(faces=faces(X0))], loads=loads)
    assert supported(study, mesh=mesh, materials={1: STEEL}) == (True, "") and plan_study(study).pressure == "follower"
    common = {"duration": duration, "output_interval": duration / 4, "dtype": "float64", "fixed_dofs": dofs(mesh.face_nodes(X0)),
              "options": ExplicitOptions(material_model={1: "neo_hookean"}, energy_interval=duration / 200, energy_min_steps=10)}
    result = run_explicit_study(mesh, study, {1: STEEL})
    same_fields(result, run_explicit(mesh, {1: STEEL}, pressure=[FacePressure([Z1], 3.0e7, table(pulse)), FacePressure([Y1], 1.0e7)], **common))
    assert result.summary["pressure"] == "follower"
    said = [a.text for a in result.assumptions]
    assert any("A pressure follows the surface" in text for text in said) and not any("pressures included" in text for text in said)

    # the owner's word keeps them dead loads, as before
    kept = study.model_copy(update={"nonlinear": NonlinearOptions(large_deformation=True, pressure="dead")})
    assert plan_study(kept).pressure == "dead"
    dead = run_explicit_study(mesh, kept, {1: STEEL})
    same_fields(dead, run_explicit(mesh, {1: STEEL}, f_ext=[NodalLoad(pressure_vector(mesh, [Z1], 3.0e7).reshape(-1, 3), table(pulse)),
                                                           NodalLoad(pressure_vector(mesh, [Y1], 1.0e7).reshape(-1, 3), None)], **common))
    assert any("pressures included, by nonlinear.pressure = 'dead'" in a.text for a in dead.assumptions) and dead.summary["pressure"] == "dead"
    assert any("keep their original direction and area (dead loads) although large deformation is on" in note for note in dead.provenance.notes)
    moved, stayed = result.steps[-1].node_fields["displacement"], dead.steps[-1].node_fields["displacement"]
    assert 1e-4 < np.abs(moved - stayed).max() / np.abs(stayed).max() < 0.1  # the two loads differ, by the size of the strain

    # the older key says the same as the field
    older = event(duration=duration, loads=loads, amplitudes=[pulse], extra={"explicit_pressure": "dead"})
    assert plan_study(older).pressure == "dead" and plan_study(event(duration=duration, loads=loads, amplitudes=[pulse], large=False)).pressure == "dead"


def test_a_slow_event_ramps_a_pressure_that_follows_like_every_other_load():
    mesh, duration = box_mesh((0.1, 0.05, 0.05), (2, 1, 1)), 2.0e-3
    study = event("quasi_static", duration=duration, supports=[Fixed(faces=faces(X0))], loads=[PressureLoad(faces=faces(X1), magnitude=2.0e6)])
    plan = plan_study(study, mesh, {1: STEEL})
    (load,) = face_pressures(study, plan)
    assert plan.pressure == "follower" and not nodal_loads(mesh, study, {1: STEEL}, plan)
    assert [load.amplitude(t) for t in (0.0, duration / 4, duration)] == [0.0, 0.25, 1.0] and load.magnitude == 2.0e6 and list(load.faces) == [X1]
    result = run_explicit_study(mesh, study, {1: STEEL})
    pull = result.steps[-1].node_fields["reaction_force"][mesh.face_nodes(X0)].sum(axis=0)
    assert pull[0] == pytest.approx(2.0e6 * 0.05 * 0.05, rel=0.02)  # the held end carries the pressure at the end of the ramp


def test_a_pressure_cannot_follow_a_body_whose_model_keeps_the_undeformed_shape():
    mesh = box_mesh((0.1, 0.05, 0.05), (2, 1, 1))
    push = PressureLoad(faces=faces(X1), magnitude=1.0e5)
    study = event(loads=[push], extra={"explicit_material_model": "linear"})
    assert supported(study)[0]  # the study alone does not show which body the faces belong to
    ok, reason = supported(study, mesh=mesh, materials={1: STEEL})
    assert not ok and "with the 'linear' model" in reason and "body id(s) [1]" in reason
    with pytest.raises(NotSupportedError) as err:
        run_explicit_study(mesh, study, {1: STEEL})
    assert err.value.code == "follower_pressure_not_supported" and "nonlinear.pressure to 'dead'" in err.value.hint
    assert supported(event(loads=[push], pressure="dead", extra={"explicit_material_model": "linear"}), mesh=mesh, materials={1: STEEL}) == (True, "")
    assert supported(event(loads=[push], large=False), mesh=mesh, materials={1: STEEL}) == (True, "")  # small deformation: a dead load


def test_a_strip_bent_far_by_a_pressure_comes_to_rest_where_the_static_solver_puts_it():
    """A clamped strip under a pressure on its top that bends it until the tip has moved down by 0.72 of the length. The
    event ramps the pressure, holds it and damps the motion; the answer it settles on is that of the Newton solver
    (``fea.nonlinear``: follower pressure with its load stiffness), on the same mesh with the same material law.
    Measured: the tip is 5e-8 of its deflection away (1.2e-7 at 0.82 of the length, 3e-8 at 0.29); a dead pressure
    leaves the tip 10 % of the deflection higher and 15 % of it further out."""
    length, width, thick, p = 0.05, 0.01, 0.005, 6000.0
    rubber = material(name="rubber", E=1.0e7, nu=0.3, rho=1000.0)
    mesh = box_mesh((length, width, thick), (10, 2, 1))
    tip = mesh.face_nodes(X1)
    common = {"supports": [Fixed(faces=faces(X0))], "loads": [PressureLoad(faces=faces(Z1), magnitude=p, amplitude="press")],
              "amplitudes": [Amplitude(name="press", points=[(0.0, 0.0), (0.02, 1.0), (1.0, 1.0)])]}
    omega = 1.875**2 * np.sqrt(1.0e7 * thick**2 / (12.0 * 1000.0 * length**4))  # the first bending mode
    moving = event(duration=0.12, mat=rubber, rayleigh_alpha=2.0 * omega, output_interval=0.12, **common)
    at_rest = run_explicit_study(mesh, moving, {1: rubber})
    assert at_rest.summary["energy_history"]["kinetic"][-1] < 1e-9 * max(at_rest.summary["energy_history"]["internal"])

    def static(pressure):
        study = StudySpec(name="bent", type="nonlinear_static", materials=moving.materials, supports=common["supports"],
                          loads=[PressureLoad(faces=faces(Z1), magnitude=p)], nonlinear=NonlinearOptions(large_deformation=True, pressure=pressure),
                          solver=SolverOptions(device="cpu", extra={"nl_model": "neo_hookean"}))
        return run_nonlinear_study(mesh, study, {1: rubber}).steps[-1].node_fields["displacement"][tip].mean(axis=0)

    follows, dead = static("auto"), static("dead")
    deflection = abs(follows[2])
    assert 0.65 * length < deflection < 0.8 * length
    here = at_rest.steps[-1].node_fields["displacement"][tip].mean(axis=0)
    assert np.abs(here - follows).max() < STRIP_TOL * deflection, np.abs(here - follows).max() / deflection
    assert abs(dead[2] - follows[2]) > 0.09 * deflection and abs(dead[0] - follows[0]) > 0.13 * deflection  # the two loads are far apart
    # and with the owner's 'dead' the event settles on the static solver's dead answer
    kept = run_explicit_study(mesh, moving.model_copy(update={"nonlinear": NonlinearOptions(large_deformation=True, pressure="dead")}), {1: rubber})
    assert np.abs(kept.steps[-1].node_fields["displacement"][tip].mean(axis=0) - dead).max() < STRIP_TOL * deflection
