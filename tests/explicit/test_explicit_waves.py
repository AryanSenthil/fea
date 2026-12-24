"""Wave propagation, energy conservation, vibration period and the stability limit of the explicit core."""

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from explicit_cases import dofs, face_traction, material, skfem_matrices, wave_speeds

from fea.core.errors import SolverError
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import ExplicitOptions, lumped_mass, run_explicit, stable_time_step

pytestmark = pytest.mark.gpu

NO_VISCOSITY = dict(bulk_viscosity_linear=0.0, bulk_viscosity_quadratic=0.0)

#: Wave front arrival time against L / c, relative.
ARRIVAL_TOL = 0.01
#: Stress behind the front against the applied traction, relative (mean over a stretch of the bar).
PLATEAU_TOL = 0.01
#: Largest |total - initial| / initial allowed over 100 periods: the bounded O((omega dt)^2) ripple of central differences.
ENERGY_RIPPLE_TOL = 2e-3
#: Drift of the leapfrog energy over 100 periods, relative: round-off only.
SHADOW_DRIFT_TOL = {"float64": 1e-11, "float32": 2e-5}


# ----------------------------------------------------------------------------------------- 1D wave
def run_bar_wave(dtype, viscosity=True):
    """A step traction on the x1 end of a free bar with nu = 0, so the wave is one-dimensional with c = sqrt(E / rho)."""
    mat = material(E=200e9, nu=0.0, rho=7800.0)
    length, cells = 0.2, 80
    mesh = box_mesh((length, length / cells, length / cells), (cells, 1, 1))
    _, c = wave_speeds(mat)
    sigma0 = 1.0e6
    load = face_traction(mesh, BOX_FACES["x1"], (sigma0, 0.0, 0.0))
    transit = length / c
    opts = ExplicitOptions() if viscosity else ExplicitOptions(**NO_VISCOSITY)
    result = run_explicit(mesh, {1: mat}, duration=1.4 * transit, f_ext=load, output_interval=transit / 200, dtype=dtype, options=opts)
    return mesh, mat, result, transit, sigma0, cells


def front_profile(mesh, result, transit, fraction):
    """Mean axial stress on each cross-section of nodes at time ``fraction * transit``."""
    step = min(result.steps, key=lambda s: abs(s.value - fraction * transit))
    x = mesh.nodes[:, 0]
    stations = np.unique(np.round(x, 9))
    sxx = np.array([step.node_fields["stress"][np.isclose(x, s), 0].mean() for s in stations])
    return stations, sxx


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_step_wave_arrives_on_time_and_carries_the_applied_stress(dtype):
    mesh, mat, result, transit, sigma0, cells = run_bar_wave(dtype)
    _, c = wave_speeds(mat)
    v_behind = sigma0 / (mat.density * c)
    far = mesh.face_nodes(BOX_FACES["x0"])
    times = np.array([s.value for s in result.steps])
    v_far = np.array([s.node_fields["velocity"][far, 0].mean() for s in result.steps])
    # the free far end doubles the particle velocity; the front has arrived when it passes half of that
    k = int(np.argmax(v_far >= v_behind))
    arrival = np.interp(v_behind, v_far[k - 1 : k + 1], times[k - 1 : k + 1])
    assert arrival / transit == pytest.approx(1.0, abs=ARRIVAL_TOL)
    late = times > 1.2 * transit
    assert v_far[late].mean() / (2 * v_behind) == pytest.approx(1.0, abs=0.02)

    stations, sxx = front_profile(mesh, result, transit, 0.6)  # front at x = 0.4 L, travelling toward x = 0
    behind = (stations > 0.55 * 0.2) & (stations < 0.9 * 0.2)
    ahead = stations < 0.25 * 0.2
    assert sxx[behind].mean() / sigma0 == pytest.approx(1.0, abs=PLATEAU_TOL)
    assert np.abs(sxx[behind] / sigma0 - 1.0).max() < 0.05
    assert np.abs(sxx[ahead]).max() / sigma0 < 0.01
    e = result.energy
    assert e["balance_error"].max() < 0.05  # the first records, when hardly any energy is in the bar yet (measured 2.1 %)
    assert e["balance_error"][len(e["time"]) // 4 :].max() < 0.005
    assert abs(e["shadow_total"][-1] - e["shadow_total"][0]) / e["external"][-1] < 1e-5  # the leapfrog balance closes


def test_lumped_mass_dispersion_shows_as_ringing_behind_the_front():
    mesh, _, plain, transit, sigma0, cells = run_bar_wave("float64", viscosity=False)
    _, _, damped, _, _, _ = run_bar_wave("float64", viscosity=True)
    width = {}
    overshoot = {}
    for name, result in (("plain", plain), ("damped", damped)):
        stations, sxx = front_profile(mesh, result, transit, 0.6)
        r = sxx / sigma0
        overshoot[name] = r.max() - 1.0
        # stations run from the unloaded end toward the load: the front rises from 10 % to 90 % over this many cells
        width[name] = (stations[np.argmax(r > 0.9)] - stations[np.argmax(r > 0.1)]) / (0.2 / cells)
    # short waves lag behind (lumped mass), so the front is smeared over a few cells and followed by an overshoot
    assert 2.0 <= width["plain"] <= 5.0  # measured 3.0 cells
    assert 2.0 <= width["damped"] <= 5.0  # measured 3.5 cells
    assert 0.2 < overshoot["plain"] < 0.4  # measured 0.29
    assert overshoot["damped"] < 0.7 * overshoot["plain"]  # measured 0.185 with the default bulk viscosity
    assert damped.energy["viscous"][-1] > 0.0 and plain.energy["viscous"][-1] == 0.0


# ------------------------------------------------------------------------------------- energy
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_undamped_vibration_conserves_energy_over_a_hundred_periods(dtype):
    mat = material()
    mesh = box_mesh((0.1, 0.05, 0.05), (6, 3, 3))
    x = mesh.nodes
    v0 = np.column_stack([np.sin(np.pi * x[:, 0] / 0.1), 0.3 * np.cos(np.pi * x[:, 0] / 0.1), 0.2 * np.sin(2 * np.pi * x[:, 1] / 0.05)])
    cd, _ = wave_speeds(mat)
    period = 2 * 0.1 / cd  # first axial mode of the free block
    result = run_explicit(
        mesh, {1: mat}, duration=100 * period, initial_velocity=v0, output_interval=100 * period, dtype=dtype,
        options=ExplicitOptions(energy_interval=period / 7.3, **NO_VISCOSITY),
    )
    e = result.energy
    e0 = e["kinetic"][0]
    assert e["strain"].max() > 0.15 * e0  # energy really moves between kinetic and strain (part of it is rigid motion)
    assert np.abs(e["total"] - e0).max() / e0 < ENERGY_RIPPLE_TOL
    assert abs(e["shadow_total"][-1] - e["shadow_total"][0]) / e0 < SHADOW_DRIFT_TOL[dtype]
    assert result.n_steps > 5_000 and result.rollbacks == 0  # 6570 steps on this mesh
    # the work of the assembled nodal forces equals the stored energy: kernel and energy function agree
    assert abs(e["nodal_work"][-1] - e["strain"][-1]) / e0 < (1e-10 if dtype == "float64" else 1e-4)


# ---------------------------------------------------------------------------- vibration period
def zero_crossings(times, u):
    """Times at which ``u`` changes sign, by linear interpolation."""
    out = []
    for i in range(1, len(u) - 1):
        if u[i] * u[i + 1] < 0:
            out.append(times[i] - u[i] * (times[i + 1] - times[i]) / (u[i + 1] - u[i]))
    return out


def test_lowest_period_matches_the_eigenvalue_within_the_lumping_error():
    mat = material()
    mesh = box_mesh((0.1, 0.025, 0.025), (8, 2, 2))
    stiff, mass = skfem_matrices(mesh, mat)
    fixed = dofs(mesh.face_nodes(BOX_FACES["x0"]))
    free = np.setdiff1d(np.arange(mesh.n_dof), fixed)
    k_ff = stiff[free][:, free].tocsc()
    lumped = sp.diags(np.repeat(lumped_mass(mesh, {1: mat}), 3)[free]).tocsc()
    w2_c = spla.eigsh(k_ff, k=1, M=mass[free][:, free].tocsc(), sigma=0, which="LM", return_eigenvectors=False)[0]
    w2_l, phi = spla.eigsh(k_ff, k=1, M=lumped, sigma=0, which="LM")
    t_consistent, t_lumped = 2 * np.pi / np.sqrt(w2_c), 2 * np.pi / np.sqrt(w2_l[0])

    shape = np.zeros(mesh.n_dof)
    shape[free] = phi[:, 0] / np.abs(phi[:, 0]).max()
    probe = int(np.argmax(np.abs(shape)))
    result = run_explicit(
        mesh, {1: mat}, duration=3.2 * t_lumped, initial_velocity=0.1 * shape.reshape(-1, 3), fixed_dofs=fixed,
        output_interval=t_lumped / 400, dtype="float64", options=ExplicitOptions(**NO_VISCOSITY),
    )
    times = np.array([s.value for s in result.steps])
    u = np.array([s.node_fields["displacement"].reshape(-1)[probe] for s in result.steps])
    crossings = zero_crossings(times, u)
    assert len(crossings) >= 6
    t_measured = crossings[5] / 3.0  # the sixth zero crossing closes the third period
    assert t_measured / t_lumped == pytest.approx(1.0, abs=2e-4)  # time integration and read-off error
    assert abs(t_lumped / t_consistent - 1.0) < 0.01  # what lumping costs on this mesh (measured 0.3 %)
    assert t_measured / t_consistent == pytest.approx(t_lumped / t_consistent, abs=2e-4)
    assert np.abs(np.array([s.node_fields["displacement"].reshape(-1)[fixed] for s in result.steps])).max() == 0.0


# ------------------------------------------------------------------------- stability limit
def true_limit(mesh, mat):
    stiff, _ = skfem_matrices(mesh, mat)
    d = sp.diags(1.0 / np.sqrt(np.repeat(lumped_mass(mesh, {1: mat}), 3)))
    return 2.0 / np.sqrt(spla.eigsh(d @ stiff @ d, k=1, which="LA", return_eigenvectors=False, tol=1e-10)[0])


def run_fixed_step(mesh, mat, dt, n_steps, limit):
    v0 = np.random.default_rng(3).normal(size=(mesh.n_nodes, 3))  # every mode gets some energy
    return run_explicit(
        mesh, {1: mat}, duration=n_steps * dt, initial_velocity=v0, output_interval=n_steps * dt, dtype="float64",
        options=ExplicitOptions(dt_fixed=dt, energy_balance_limit=limit, energy_interval=50 * dt, **NO_VISCOSITY),
    )


def test_time_step_estimate_is_stable_and_the_true_limit_is_sharp():
    mat = material()
    mesh = box_mesh((0.1, 0.1, 0.1), (2, 2, 2))
    estimate = stable_time_step(mesh, {1: mat})
    limit = true_limit(mesh, mat)
    assert estimate < limit

    safe = run_fixed_step(mesh, mat, 0.9 * estimate, 4000, None)
    e0 = safe.energy["kinetic"][0]
    assert (safe.energy["kinetic"] + safe.energy["strain"]).max() < 1.5 * e0
    assert abs(safe.energy["shadow_total"][-1] / e0 - 1.0) < 1e-10
    assert safe.dt_max == pytest.approx(0.9 * estimate, rel=1e-9)

    edge = run_fixed_step(mesh, mat, 0.99 * limit, 4000, None)  # just below the true limit: still bounded
    assert np.isfinite(edge.energy["kinetic"]).all() and edge.energy["kinetic"].max() < 1e3 * e0

    with pytest.raises(SolverError) as info:  # ten percent above the true limit: blows up and is caught
        run_fixed_step(mesh, mat, 1.1 * limit, 4000, 0.05)
    assert info.value.code in ("energy_balance", "diverged")
    assert info.value.details["steps"] < 4000


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_body_that_comes_back_to_rest_is_not_taken_for_an_energy_error(dtype):
    """Shaken once and at rest again, every energy is back at about zero (as at the top of a bounce): the round-off left over is
    measured against the largest energy the run has had, not against what is left. Against what is left it reads as 100 %."""
    mesh = box_mesh((0.02,) * 3, (3, 3, 3))
    period = 2.0e-4

    def shake(t):
        return (0.0, 0.0, 500.0 * np.cos(2.0 * np.pi * t / period))

    result = run_explicit(mesh, {1: material()}, duration=period, output_interval=period, dtype=dtype,
                          options=ExplicitOptions(body_acceleration=shake, energy_interval=period / 200))
    energy = result.energy
    assert energy["kinetic"][-1] < 1e-9 * energy["kinetic"].max()
    assert energy["balance_error"].max() < 1e-4 and energy["leapfrog_balance_error"].max() < 1e-4  # measured 1e-5 and 1e-7


def test_default_step_is_the_safety_factor_times_the_estimate_with_viscosity():
    mat = material()
    mesh = box_mesh((0.1, 0.1, 0.1), (2, 2, 2))
    estimate = stable_time_step(mesh, {1: mat})
    plain = run_explicit(mesh, {1: mat}, duration=20 * estimate, output_interval=1.0, options=ExplicitOptions(**NO_VISCOSITY))
    assert plain.stable_dt_estimate == pytest.approx(estimate, rel=1e-5)
    assert plain.dt_max <= 0.9 * estimate * (1 + 1e-6)
    viscous = run_explicit(mesh, {1: mat}, duration=20 * estimate, output_interval=1.0)
    b1 = 0.06
    assert viscous.stable_dt_estimate == pytest.approx(estimate * (np.sqrt(1 + b1 * b1) - b1), rel=1e-5)


# ------------------------------------------------------------------------------- rigid rotation
#: Angular momentum kept by a free spinning block over a quarter turn, relative.
SPIN_MOMENTUM_TOL = {"float64": 1e-11, "float32": 1e-5}


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("model", ["neo_hookean", "svk", "j2"])
def test_spinning_block_turns_a_quarter_without_spurious_stress(model, dtype):
    mat = material(yield_strength=2.0e9)  # far above the centrifugal stress: the j2 model stays elastic
    length = 0.1
    mesh = box_mesh((length, 0.05, 0.05), (4, 2, 2))
    omega = 2000.0  # rad/s about z through the centre: the ends move at 100 m/s
    centre = np.array([0.05, 0.025, 0.025])
    r = mesh.nodes - centre
    v0 = np.column_stack([-omega * r[:, 1], omega * r[:, 0], np.zeros(mesh.n_nodes)])
    duration = 0.5 * np.pi / omega
    result = run_explicit(mesh, {1: mat}, duration=duration, initial_velocity=v0, output_interval=duration / 4, dtype=dtype,
                          options=ExplicitOptions(material_model=model, **NO_VISCOSITY))
    mass = lumped_mass(mesh, {1: mat})

    def momentum(step):
        x = mesh.nodes + step.node_fields["displacement"] - centre
        v = step.node_fields["velocity"]
        return float((mass * (x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0])).sum())

    l0 = momentum(result.steps[0])
    centrifugal = mat.density * omega**2 * length**2 / 8  # 39 MPa at the centre of a spinning bar in steady state
    for step in result.steps[1:]:
        assert momentum(step) / l0 == pytest.approx(1.0, abs=SPIN_MOMENTUM_TOL[dtype])
        # the block starts unstressed, so it rings about the centrifugal state: a few times that stress at most.
        # A kernel that read the rotation as strain would show E (1 - cos 90 deg) = 200 GPa here.
        assert np.abs(step.node_fields["stress"]).max() < 4 * centrifugal
    e = result.energy
    assert np.abs(e["total"] / e["total"][0] - 1.0).max() < 2e-3
    # nonlinear, so the leapfrog energy is kept to the order of the step error only (measured 1e-6)
    assert abs(e["shadow_total"][-1] / e["shadow_total"][0] - 1.0) < (1e-5 if dtype == "float64" else 1e-4)
    # the block really turned: its long axis now points along y
    end = mesh.nodes + result.steps[-1].node_fields["displacement"] - centre
    tip = int(np.argmax(r[:, 0] - np.abs(r[:, 1]) - np.abs(r[:, 2])))
    assert end[tip, 1] == pytest.approx(r[tip, 0], rel=2e-3) and abs(end[tip, 0] + r[tip, 1]) < 2e-3 * length


@pytest.mark.parametrize("speed", [1.0, 4.0, 10.0])
def test_a_falling_body_gains_the_speed_gravity_gives_it_in_single_precision(speed):
    # one step adds g dt = 6e-7 m/s: below half the spacing of float32 at 10 m/s, where a float32 sum drops all of it
    mesh, mat, steps = box_mesh((0.004,) * 3, (2,) * 3), material(), 6000
    dt = 0.84 * stable_time_step(mesh, {1: mat})
    fall = run_explicit(mesh, {1: mat}, duration=steps * dt, output_interval=steps * dt, dtype="float32", initial_velocity=(0.0, 0.0, -speed),
                        options=ExplicitOptions(body_acceleration=(0.0, 0.0, -9.81)))
    end, T = fall.steps[-1].node_fields, fall.time_reached
    assert -end["velocity"][:, 2] - speed == pytest.approx(9.81 * T, rel=1e-4)
    assert -end["displacement"][:, 2] == pytest.approx(speed * T + 0.5 * 9.81 * T**2, rel=1e-6)
    assert np.abs(fall.energy["balance_error"]).max() < 2e-6
