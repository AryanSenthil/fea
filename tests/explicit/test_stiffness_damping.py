"""Stiffness-proportional damping in the explicit engine (the ``beta`` of Rayleigh damping).

The kernels against a stiffness matrix of scikit-fem (the damping force is ``beta K v``) and under a rigid motion; the
time loop against the recurrence of the scheme for one mode of the mesh and against the damped oscillator, and against
the stability limit of that scheme; an event against the half of its work a suddenly applied load must lose; the step
with contact and with mass scaling; and how a study's ``transient.rayleigh_beta`` reaches the engine.
"""

import math

import numpy as np
import pytest
import scipy.linalg
from explicit_cases import dofs, face_traction, material, rotation, skfem_matrices
from test_contact_support import Particles

from fea.core.errors import InputError, NotSupportedError
from fea.core.geometry import BodiesById, FacesById
from fea.core.study import (
    Fixed,
    ForceLoad,
    MaterialAssignment,
    NonlinearOptions,
    SolverOptions,
    StudySpec,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import (
    ContactSetup,
    ExplicitOptions,
    internal_forces,
    lumped_mass,
    run_explicit,
    run_explicit_study,
    supported,
)
from fea.explicit.contact import ContactOptions, RigidWall
from fea.explicit.contact_fake import FakeContact

pytestmark = pytest.mark.gpu

E, RHO = 200e9, 7800.0
MAT = material(E=E, nu=0.3, rho=RHO)
#: A bar whose axial motion is one-dimensional: no lateral strain.
BAR = material(name="bar", E=E, nu=0.0, rho=RHO)
RUBBER = material(name="rubber", E=1.0e7, nu=0.4, rho=1000.0)
NO_VISCOSITY = {"bulk_viscosity_linear": 0.0, "bulk_viscosity_quadratic": 0.0}
X0, X1 = BOX_FACES["x0"], BOX_FACES["x1"]

#: Nodal damping forces against beta K v with the stiffness matrix of scikit-fem (measured: 7e-15 in float64, 1e-6 in float32).
FORCE_TOL = {"float64": 1e-12, "float32": 5e-6}
#: Damping force of a rigid motion over beta E |omega| times a face area (measured: 2e-16 in float64, 8e-8 in float32).
RIGID_TOL = {"float64": 1e-13, "float32": 1e-6}
#: One mode of the mesh against the recurrence of the scheme for that mode, over the largest value (measured: 4e-12 in
#: float64, 6e-7 in float32), and what the other modes hold (measured: 2e-12 and 2e-8).
MODE_TOL = {"float64": 1e-9, "float32": 1e-5}
#: The same mode against the damped oscillator in continuous time (measured: 7.7e-5 at the step stiffness damping asks for).
OSCILLATOR_TOL = 5e-4
#: Leapfrog energy balance of a linear model at a fixed step (measured: 2e-15 in float64, 8e-8 in float32).
BALANCE_TOL = {"float64": 1e-12, "float32": 1e-6}
#: A bar under a load put on at once: tip deflection, work and loss against their closed forms (measured: 2e-7).
STEP_LOAD_TOL = 1e-5


def modes(mesh, mat, fixed=()):
    """Angular frequencies and shapes (mass-normalised, one column each) of the mesh with the stiffness matrix of scikit-fem
    and the lumped mass of the engine, and that mass per dof."""
    stiff, _ = skfem_matrices(mesh, mat)
    mass = np.repeat(lumped_mass(mesh, {1: mat}), 3)
    free = np.setdiff1d(np.arange(mesh.n_dof), np.asarray(fixed, dtype=np.int64))
    root = np.sqrt(mass[free])
    w2, vec = scipy.linalg.eigh(stiff.toarray()[np.ix_(free, free)] / np.outer(root, root))
    shapes = np.zeros((mesh.n_dof, free.size))
    shapes[free] = vec / root[:, None]
    return np.sqrt(np.maximum(w2, 0.0)), shapes, mass


def usable(dt0: float, beta: float, b1: float = 0.0) -> float:
    """The stable step of a motion whose step without damping, 2 / omega, is ``dt0``."""
    xi = b1 + beta / dt0
    return dt0 / (math.sqrt(1.0 + xi * xi) + xi)


def scheme(w2: float, beta: float, dt: float, steps: int, speed: float) -> float:
    """Displacement after ``steps`` steps of one mode started at rest position with ``speed``: central differences in the
    form the engine has them, the damping force taken with the velocity of the half step before."""
    q, v = 0.0, speed
    a = -w2 * q - beta * w2 * v
    for _ in range(steps):
        half = v + 0.5 * dt * a
        q += dt * half
        a = -w2 * q - beta * w2 * half
        v = half + 0.5 * dt * a
    return q


def smooth_field(mesh):
    x = mesh.nodes / np.ptp(mesh.nodes, axis=0).max()
    return np.column_stack([np.sin(2 * x[:, 1]) + x[:, 2] ** 2, np.cos(3 * x[:, 0]) * x[:, 2], x[:, 0] * x[:, 1] + np.sin(x[:, 2])])


# ------------------------------------------------------------------------------------------ the kernels
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("model", ["linear", "neo_hookean", "svk"])
def test_the_damping_force_is_beta_times_the_stiffness_matrix_times_the_velocity(model, dtype):
    """At the undeformed shape every model has the stiffness matrix of linear elasticity, so the damping forces of a
    velocity field are beta K v; the linear model keeps that matrix at any displacement."""
    mesh = box_mesh((0.1, 0.08, 0.06), (3, 2, 2))
    stiff, _ = skfem_matrices(mesh, MAT)
    beta = 2.0e-6
    u = 1e-5 * smooth_field(mesh) if model == "linear" else np.zeros((mesh.n_nodes, 3))
    v = 3.0 * smooth_field(mesh)[:, ::-1] * np.array([1.0, -0.7, 0.4])
    options = ExplicitOptions(material_model=model, stiffness_damping=beta, **NO_VISCOSITY)
    f, stress = internal_forces(mesh, {1: MAT}, u, dtype=dtype, options=options, velocity=v)
    expect = (stiff @ (u + beta * v).reshape(-1)).reshape(-1, 3)
    assert np.abs(f - expect).max() / np.abs(expect).max() < FORCE_TOL[dtype]
    # the stress that is reported is that of the material alone
    _, alone = internal_forces(mesh, {1: MAT}, u, dtype=dtype, options=ExplicitOptions(material_model=model, **NO_VISCOSITY))
    assert np.array_equal(stress, alone)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("model", ["neo_hookean", "svk"])
def test_a_rigid_motion_has_no_damping_force(model, dtype):
    """A body that has turned far and goes on turning and flying: its rate of deformation is zero."""
    mesh = box_mesh((0.1, 0.08, 0.06), (2, 2, 2))
    beta = 2.0e-6
    u = mesh.nodes @ rotation((1.0, 2.0, -0.5), np.deg2rad(137.0)).T - mesh.nodes + np.array([0.02, -0.01, 0.03])
    omega = np.array([300.0, -120.0, 210.0])
    v = np.cross(omega, mesh.nodes + u) + np.array([5.0, 1.0, -2.0])
    damped, _ = internal_forces(mesh, {1: MAT}, u, dtype=dtype, velocity=v,
                                options=ExplicitOptions(material_model=model, stiffness_damping=beta, **NO_VISCOSITY))
    plain, _ = internal_forces(mesh, {1: MAT}, u, dtype=dtype, options=ExplicitOptions(material_model=model, **NO_VISCOSITY))
    assert np.abs(damped - plain).max() / (beta * E * np.linalg.norm(omega) * 0.06 * 0.08) < RIGID_TOL[dtype]
    # a rate of strain of the same size is answered in full
    strained, _ = internal_forces(mesh, {1: MAT}, u, dtype=dtype, velocity=np.linalg.norm(omega) * (mesh.nodes + u),
                                  options=ExplicitOptions(material_model=model, stiffness_damping=beta, **NO_VISCOSITY))
    assert np.abs(strained - plain).max() / (beta * E * np.linalg.norm(omega) * 0.06 * 0.08) > 0.1


def test_a_negative_stiffness_damping_is_refused():
    mesh = box_mesh((0.1, 0.08, 0.06), (1, 1, 1))
    for value in (-1e-9, float("nan")):
        with pytest.raises(InputError, match="cannot be negative"):
            run_explicit(mesh, {1: MAT}, duration=1e-6, output_interval=1e-6, options=ExplicitOptions(stiffness_damping=value))


# ------------------------------------------------------------------------------------------ the time loop
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_a_mode_of_the_mesh_decays_as_the_scheme_and_the_damped_oscillator_say(dtype):
    """A clamped bar started in its first mode, with 5 % of critical damping in that mode (beta = 2 zeta / omega). The
    semi-discrete model is then one damped oscillator, and the engine must follow the recurrence of its own scheme for it
    to round-off; that recurrence is within its step error of the oscillator ``exp(-zeta omega t) sin(omega_d t)``."""
    mesh = box_mesh((0.1, 0.02, 0.02), (4, 1, 1))
    fixed = dofs(np.flatnonzero(mesh.nodes[:, 0] < 1e-12))
    w, shapes, mass = modes(mesh, MAT, fixed)
    zeta, phi = 0.05, shapes[:, 0]
    beta = 2.0 * zeta / w[0]
    period = 2.0 * math.pi / w[0]
    interval = period / 8.0
    per_record = math.ceil(interval / (0.9 * usable(2.0 / w[-1], beta)))  # nine tenths of the limit of the fastest mode
    dt = interval / per_record
    speed = 1.0 / np.abs(phi).max()  # the fastest node starts at 1 m/s
    result = run_explicit(mesh, {1: MAT}, duration=3.0 * period, fixed_dofs=fixed, initial_velocity=(speed * phi).reshape(-1, 3),
                          output_interval=interval, dtype=dtype, options=ExplicitOptions(stiffness_damping=beta, dt_fixed=dt, **NO_VISCOSITY))
    assert result.n_steps == 24 * per_record and result.dt_min == pytest.approx(dt, rel=1e-12) and result.dt_max == pytest.approx(dt, rel=1e-12)
    moved = np.array([s.node_fields["displacement"].reshape(-1) for s in result.steps])
    q = moved @ (mass * phi)  # the share of the mode
    top = np.abs(q).max()
    by_scheme = np.array([scheme(w[0] ** 2, beta, dt, i * per_record, speed) for i in range(len(result.steps))])
    assert np.abs(q - by_scheme).max() / top < MODE_TOL[dtype], np.abs(q - by_scheme).max() / top
    rest = np.sqrt((((moved - np.outer(q, phi)) ** 2) * mass).sum(axis=1))  # what the other modes hold
    assert rest.max() / top < MODE_TOL[dtype], rest.max() / top
    t = np.array([s.value for s in result.steps])
    damped = w[0] * math.sqrt(1.0 - zeta**2)
    oscillator = speed / damped * np.exp(-zeta * w[0] * t) * np.sin(damped * t)
    assert np.abs(q - oscillator).max() / top < OSCILLATOR_TOL, np.abs(q - oscillator).max() / top
    # the energy: what the motion lost is in the record as damping, and the balance holds as it does without damping
    energy = result.energy
    assert energy["leapfrog_balance_error"].max() < BALANCE_TOL[dtype], energy["leapfrog_balance_error"].max()
    left = (energy["kinetic"][-1] + energy["strain"][-1]) / energy["kinetic"][0]
    assert left == pytest.approx(math.exp(-2.0 * zeta * w[0] * t[-1]), rel=0.01)  # three periods: 15 % is left
    assert energy["damping"][-1] / energy["kinetic"][0] == pytest.approx(1.0 - left, abs=1e-6)
    assert np.all(np.diff(energy["damping"]) >= 0.0) and result.info["stiffness_damping"] == beta


@pytest.mark.parametrize("ratio", [0.5, 3.0, 40.0])
def test_the_stable_step_is_where_the_damping_ratio_of_the_fastest_mode_puts_it(ratio):
    """Central differences with the damping force of the half step before are stable up to
    ``(2 / omega)(sqrt(1 + xi^2) - xi)`` for a mode of damping ratio ``xi = beta omega / 2``, and the fastest mode of
    the mesh sets the limit. Started in that mode, a run 2 % under the limit dies away and one 2 % over it blows up;
    the engine's own estimate, element by element, is on the safe side of it."""
    mesh = box_mesh((0.1, 0.08, 0.06), (2, 2, 2))
    w, shapes, _ = modes(mesh, MAT)
    phi = shapes[:, -1]
    beta = 2.0 * ratio / w[-1]
    limit = usable(2.0 / w[-1], beta)
    kinetic = {}
    for factor in (0.98, 1.02):
        result = run_explicit(mesh, {1: MAT}, duration=600 * factor * limit, initial_velocity=(phi / np.abs(phi).max()).reshape(-1, 3),
                              output_interval=600 * factor * limit, dtype="float64",
                              options=ExplicitOptions(stiffness_damping=beta, dt_fixed=factor * limit, energy_balance_limit=None, **NO_VISCOSITY))
        kinetic[factor] = result.energy["kinetic"][-1] / result.energy["kinetic"][0]
    assert kinetic[0.98] < 1e-6 and kinetic[1.02] > 1e6, kinetic
    assert 0.7 * limit < result.stable_dt_estimate < limit  # measured: 0.77 to 0.83 of the limit, as without damping
    # the estimate is that of the run without damping, shortened by the factor of its smallest element
    plain = run_explicit(mesh, {1: MAT}, duration=limit, output_interval=limit, dtype="float64", options=ExplicitOptions(**NO_VISCOSITY))
    assert result.stable_dt_estimate == pytest.approx(usable(plain.stable_dt_estimate, beta), rel=1e-12)
    assert result.info["stiffness_damping_step_factor"] == pytest.approx(usable(plain.stable_dt_estimate, beta) / plain.stable_dt_estimate, rel=1e-12)
    assert plain.info["stiffness_damping_step_factor"] == 1.0


def test_the_step_factor_keeps_its_digits_in_single_precision():
    """With a damping ratio of thousands in the smallest element, ``sqrt(1 + xi^2) - xi`` has no digits left in single
    precision; the kernel takes it as ``1 / (sqrt(1 + xi^2) + xi)``."""
    mesh = box_mesh((0.1, 0.08, 0.06), (2, 2, 2))
    plain = run_explicit(mesh, {1: MAT}, duration=1e-9, output_interval=1e-9, dtype="float32", options=ExplicitOptions(**NO_VISCOSITY))
    beta = 2000.0 * plain.stable_dt_estimate  # xi = 2000
    result = run_explicit(mesh, {1: MAT}, duration=1e-9, output_interval=1e-9, dtype="float32",
                          options=ExplicitOptions(stiffness_damping=beta, **NO_VISCOSITY))
    assert result.stable_dt_estimate == pytest.approx(usable(plain.stable_dt_estimate, beta), rel=1e-5)
    assert result.stable_dt_estimate == pytest.approx(plain.stable_dt_estimate / 4000.0, rel=1e-5)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_a_load_put_on_at_once_loses_half_its_work_to_the_damping(dtype):
    """A bar held at one end, pulled at the other by a force that is there from the first instant, with half of critical
    damping in its first mode: it comes to rest at the static stretch F L / (E A). The force has then done the work F u,
    the bar holds F u / 2, and the damping took the other half, whatever its size."""
    length, side, force = 0.1, 0.0125, 1000.0
    mesh = box_mesh((length, side, side), (8, 1, 1))
    first = 0.5 * math.pi * math.sqrt(E / RHO) / length  # the first axial frequency of the bar, rad/s
    zeta = 0.5
    duration = 24.0 / (zeta * first)  # exp(-24) is left of the motion
    result = run_explicit(mesh, {1: BAR}, duration=duration, f_ext=face_traction(mesh, X1, (force / side**2, 0.0, 0.0)),
                          fixed_dofs=dofs(np.flatnonzero(mesh.nodes[:, 0] < 1e-12)), output_interval=duration, dtype=dtype,
                          options=ExplicitOptions(stiffness_damping=2.0 * zeta / first, **NO_VISCOSITY))
    stretch = force * length / (E * side**2)
    last, energy = result.steps[-1].node_fields, result.energy
    tip = last["displacement"][mesh.nodes[:, 0] > length - 1e-12, 0]
    assert tip.mean() == pytest.approx(stretch, rel=STEP_LOAD_TOL)
    assert energy["external"][-1] == pytest.approx(force * stretch, rel=STEP_LOAD_TOL)
    assert energy["strain"][-1] == pytest.approx(0.5 * force * stretch, rel=STEP_LOAD_TOL)
    assert energy["damping"][-1] == pytest.approx(0.5 * force * stretch, rel=STEP_LOAD_TOL)
    assert energy["kinetic"][-1] < 1e-6 * force * stretch and energy["viscous"][-1] == 0.0
    assert np.abs(last["stress"][:, 0] / (force / side**2) - 1.0).max() < 1e-3  # at rest the stress is that of the load alone
    assert 0.01 < result.info["stiffness_damping_step_factor"] < 0.05  # measured: 0.023, over forty times the steps


def test_a_spinning_body_keeps_its_spin():
    """Stiffness damping takes nothing from a rigid motion: a soft block that spins and flies keeps its momentum and its
    angular momentum, and loses no more than the small vibration that the spin itself starts (the block stretches
    outwards when it is let go). Damping by mass at a rate that would calm the same vibration stops the flight."""
    mesh = box_mesh((0.1, 0.08, 0.06), (2, 2, 2))
    mass = lumped_mass(mesh, {1: RUBBER})
    centre = (mass[:, None] * mesh.nodes).sum(axis=0) / mass.sum()
    omega = 20.0 * np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    v0 = np.cross(omega, mesh.nodes - centre) + np.array([2.0, 0.0, -1.0])
    half_turn = math.pi / 20.0

    def run(**damping):
        return run_explicit(mesh, {1: RUBBER}, duration=half_turn, initial_velocity=v0, output_interval=half_turn, dtype="float64",
                            options=ExplicitOptions(material_model="neo_hookean", **damping, **NO_VISCOSITY))

    result = run(stiffness_damping=2.0e-4)
    last, energy = result.steps[-1].node_fields, result.energy
    x, v = mesh.nodes + last["displacement"], last["velocity"]
    now = (mass[:, None] * x).sum(axis=0) / mass.sum()
    assert np.allclose(now, centre + half_turn * np.array([2.0, 0.0, -1.0]), rtol=0.0, atol=1e-12)
    spin0 = np.cross(mesh.nodes - centre, mass[:, None] * v0).sum(axis=0)
    spin = np.cross(x - now, mass[:, None] * v).sum(axis=0)
    assert np.linalg.norm(spin - spin0) < 1e-12 * np.linalg.norm(spin0)
    stretch = run().energy["strain"].max() / energy["kinetic"][0]  # what the spin puts into the stretch, without damping (5e-6)
    assert stretch < 1e-5 and energy["damping"][-1] / energy["kinetic"][0] < 2.0 * stretch
    assert energy["kinetic"][-1] / energy["kinetic"][0] > 1.0 - 2e-5
    by_mass = run(mass_damping=40.0)
    assert by_mass.energy["kinetic"][-1] / by_mass.energy["kinetic"][0] < 1e-5


# ------------------------------------------------------------------------------------------ the step with contact and mass scaling
def test_the_step_with_contact_counts_the_contact_stiffness_as_damped():
    """With stiffness damping the factor between 2 / omega and the step depends on omega, so the contact frequency cannot
    be added to the damped step of the elements. The rule takes the elements back to their 2 / omega, adds the contact
    frequency, and applies the factor of the sum. For one mass on an element spring (damped) and a contact spring (not
    damped) the exact limit is known, and the rule must stay under it and come back to the old rule without damping."""
    mesh = box_mesh((0.01, 0.01, 0.01), (2, 2, 2), origin=(0.0, 0.0, -1.0e-6))
    floor = RigidWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), name="floor")
    options = ContactOptions(initial_penetration="allow", penalty=0.2)
    free = Particles(mesh).stable_dt  # 2 / omega of the elements
    without = Particles(mesh, walls=[floor], options=options, element_bound=free)
    assert without.contact.limit_dt(free) == pytest.approx(free / math.sqrt(1.2), rel=1e-12)
    contact2 = without.contact.omega2_floor  # the contact frequency squared, 1/s^2
    element2 = (2.0 / free) ** 2
    for ratio in (0.01, 0.5, 3.0, 200.0):
        beta = ratio * free
        p = Particles(mesh, walls=[floor], options=options, element_bound=usable(free, beta))
        p.contact.set_stiffness_damping(beta)
        step = p.contact.limit_dt(usable(free, beta))
        both = 1.0 / math.sqrt(1.0 / free**2 + 0.25 * contact2)
        assert step == pytest.approx(usable(both, beta), rel=1e-12)
        # one mass: m a = -(k_e + k_c) u - beta k_e v is stable while (w_e^2 + w_c^2) dt^2 + 2 beta w_e^2 dt <= 4
        exact = (-beta * element2 + math.sqrt((beta * element2) ** 2 + 4.0 * (element2 + contact2))) / (element2 + contact2)
        assert step <= exact * (1.0 + 1e-12) and step > 0.8 * exact, (ratio, step / exact)
        # the old rule on the damped step of the elements is over that limit (by up to an eighth at large damping)
        if ratio >= 0.5:
            assert 1.0 / math.sqrt(1.0 / usable(free, beta) ** 2 + 0.25 * contact2) > exact
        p.run(0.5 * step, 1)
        assert p.bound == pytest.approx(step, rel=2e-5)  # what the device left in scal[2] is the same number
    with pytest.raises(InputError, match="cannot be negative"):
        without.contact.set_stiffness_damping(-1.0)


def test_a_damped_block_on_a_wall_keeps_its_energy_balance_and_stops_ringing():
    """The whole engine with contact and stiffness damping: a block is thrown at a rigid wall and bounces. Without damping
    the impact leaves it ringing (3 % of its energy goes round as strain); with damping that is gone twenty crossings of
    a wave later, the flight goes on, and the energy balance holds as it does without."""
    mesh = box_mesh((0.02, 0.02, 0.02), (2, 2, 2), origin=(0.0, 0.0, 1.0e-4))
    wall = RigidWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), name="floor")
    crossing = 0.02 / math.sqrt(E / RHO)
    still = run_explicit(mesh, {1: MAT}, duration=crossing, output_interval=crossing, dtype="float64", options=ExplicitOptions())
    beta = 5.0 * still.stable_dt_estimate
    results = {}
    for name, damping in (("damped", beta), ("plain", 0.0)):
        results[name] = run_explicit(mesh, {1: MAT}, duration=60.0 * crossing, initial_velocity=(0.0, 0.0, -5.0), output_interval=60.0 * crossing,
                                     dtype="float64", contact=ContactSetup(walls=[wall]),
                                     options=ExplicitOptions(stiffness_damping=damping, energy_interval=crossing))
    damped, plain = results["damped"], results["plain"]
    assert damped.energy["balance_error"].max() < 1e-3 and damped.energy["leapfrog_balance_error"].max() < 1e-9  # measured: 2e-5, 4e-15
    assert damped.steps[-1].node_fields["velocity"][:, 2].mean() > 0.0  # it came back
    late = plain.energy["time"] > 40.0 * crossing  # the impact is over after a few crossings
    ringing = plain.energy["strain"][late].max() / plain.energy["kinetic"][0]
    assert ringing > 0.01  # measured: 0.031
    assert damped.energy["strain"][damped.energy["time"] > 40.0 * crossing].max() / damped.energy["kinetic"][0] < 1e-6 * ringing
    assert damped.energy["damping"][-1] > 0.1 * damped.energy["kinetic"][0] and plain.energy["damping"][-1] == 0.0
    assert damped.n_steps > 5 * plain.n_steps  # the damping ratio of the smallest element is 5: ten times the steps


def test_a_contact_object_that_does_not_know_stiffness_damping_is_refused():
    mesh = box_mesh((0.1, 0.05, 0.05), (2, 1, 1))
    made = []

    def build(mesh, materials, *, device, dtype, mass, **_):
        made.append(FakeContact(mesh.n_nodes, dtype, device, k=2.0e4, mass_min=float(np.min(mass))))
        return made[-1]

    with pytest.raises(NotSupportedError) as info:
        run_explicit(mesh, {1: MAT}, duration=1e-6, output_interval=1e-6, contact=ContactSetup(builder=build),
                     options=ExplicitOptions(stiffness_damping=1e-8))
    assert info.value.code == "contact_stiffness_damping" and "stable step" in info.value.message
    run_explicit(mesh, {1: MAT}, duration=1e-6, output_interval=1e-6, contact=ContactSetup(builder=build), options=ExplicitOptions())


@pytest.mark.parametrize("ratio", [0.0, 0.3, 20.0])
def test_mass_scaling_reaches_the_step_it_was_asked_for_with_damping(ratio):
    """Mass is added to the small elements until their usable step is the one asked for. With stiffness damping that step
    is shortened by a factor that depends on the element, and the scaling has to allow for it."""
    mesh = box_mesh((0.1, 0.02, 0.02), (10, 3, 3))
    plain = run_explicit(mesh, {1: MAT}, duration=1e-9, output_interval=1e-9, dtype="float64", options=ExplicitOptions())
    asked = 3.0 * 0.9 * plain.stable_dt_estimate  # three times the step the mesh gives
    beta = ratio * plain.stable_dt_estimate
    result = run_explicit(mesh, {1: MAT}, duration=1e-9, output_interval=1e-9, dtype="float64",
                          options=ExplicitOptions(mass_scaling_dt=asked, stiffness_damping=beta, dt_safety=0.9))
    assert result.mass_scaled_elements == mesh.n_tets and result.mass_added > 0.0
    assert 0.9 * result.stable_dt_estimate == pytest.approx(asked, rel=1e-6)


# ------------------------------------------------------------------------------------------ the study
def event(**timing) -> StudySpec:
    return StudySpec(
        name="pulled", type="dynamic", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material="bar")],
        supports=[Fixed(faces=FacesById(ids=[X0]))], loads=[ForceLoad(faces=FacesById(ids=[X1]), vector=(1000.0, 0.0, 0.0))],
        transient=TransientOptions(scheme="explicit", **timing), nonlinear=NonlinearOptions(large_deformation=False),
        solver=SolverOptions(precision="double", extra={"explicit_bulk_viscosity": [0.0, 0.0]}))


def test_the_damping_of_a_study_reaches_the_engine():
    """``transient.rayleigh_beta`` of an explicit event is the engine's stiffness damping: the study of the bar pulled at
    once comes to rest on its static stretch, and says what the damping did and what it cost."""
    length, side = 0.1, 0.0125
    mesh = box_mesh((length, side, side), (8, 1, 1))
    first = 0.5 * math.pi * math.sqrt(E / RHO) / length
    duration = 24.0 / (0.5 * first)
    study = event(duration=duration, output_interval=duration, rayleigh_beta=1.0 / first)
    assert supported(study, mesh=mesh, materials={1: BAR}) == (True, "")
    result = run_explicit_study(mesh, study, {1: BAR})
    stretch = 1000.0 * length / (E * side**2)
    tip = result.steps[-1].node_fields["displacement"][mesh.nodes[:, 0] > length - 1e-12, 0]
    assert tip.mean() == pytest.approx(stretch, rel=STEP_LOAD_TOL)
    summary = result.summary
    assert summary["damping_beta"] == 1.0 / first and summary["damping_alpha"] == 0.0
    assert 0.01 < summary["damping_step_factor"] < 0.05
    assert summary["energy_history"]["damping"][-1] == pytest.approx(0.5 * 1000.0 * stretch, rel=STEP_LOAD_TOL)
    said = [a.text for a in result.assumptions]
    physics = [text for text in said if text.startswith("Stiffness damping (transient.rayleigh_beta")]
    assert len(physics) == 1 and "pi * beta * f" in physics[0] and "a rigid motion has none" in physics[0] and "not in the stresses" in physics[0]
    cost = [text for text in said if text.startswith("Stiffness damping shortened the stable time step")]
    assert len(cost) == 1 and f"to {100.0 * summary['damping_step_factor']:.2g} % of" in cost[0] and "rayleigh_alpha" in cost[0]
    # without it nothing is said about it, and the bar is still ringing
    ringing = run_explicit_study(mesh, event(duration=duration, output_interval=duration), {1: BAR})
    assert ringing.summary["damping_beta"] == 0.0 and ringing.summary["damping_step_factor"] == 1.0
    assert not any("Stiffness damping" in a.text for a in ringing.assumptions)
    assert ringing.summary["energy_history"]["kinetic"][-1] > 1e-3 * 1000.0 * stretch


def test_a_negative_damping_of_a_study_is_an_input_error():
    mesh = box_mesh((0.1, 0.0125, 0.0125), (2, 1, 1))
    study = event(duration=1e-5)
    study = study.model_copy(update={"transient": study.transient.model_copy(update={"rayleigh_beta": -1e-7})})
    ok, reason = supported(study, mesh=mesh, materials={1: BAR})
    assert not ok and "transient.rayleigh_beta cannot be negative" in reason
    with pytest.raises(InputError) as info:
        run_explicit_study(mesh, study, {1: BAR})
    assert info.value.code == "bad_damping"
