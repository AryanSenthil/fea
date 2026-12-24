"""Transient heat conduction (backward Euler) on TET10 against closed-form histories."""

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.materials import Material
from fea.core.study import StudySpec
from fea.core.testing import box_mesh
from fea.fem import thermal as th

BALANCE_RTOL = 1e-9


def _mat(k, rho, c, name="m"):
    return Material(name=name, youngs_modulus=1e9, poisson_ratio=0.3, density=rho, conductivity=k, specific_heat=c)


def _study(thermal):
    return StudySpec(name="t", type="thermal", materials=[{"material": "steel"}], thermal=thermal)


def _faces(*ids):
    return {"by": "id", "ids": list(ids)}


ALL_FACES = _faces(1, 2, 3, 4, 5, 6)


def test_time_step_rule():
    assert th.transient_steps(10.0) == (10.0 / th.DEFAULT_TRANSIENT_STEPS, th.DEFAULT_TRANSIENT_STEPS)
    assert th.transient_steps(10.0, 3.0) == (2.5, 4)
    assert th.transient_steps(10.0, 2.5) == (2.5, 4)
    with pytest.raises(InputError):
        th.transient_steps(0.0)


@pytest.mark.parametrize("lumped", [True, False])
def test_lumped_capacitance_cooling(lumped):
    """A small, highly conductive block cooling by convection: T - Ta = (T0 - Ta) exp(-t / tau)."""
    a, k, rho, c, h, Ta, T0 = 0.01, 400.0, 8960.0, 385.0, 10.0, 300.0, 400.0
    mesh = box_mesh((a, a, a), (2, 2, 2))
    mats = {1: _mat(k, rho, c)}
    tau = rho * c * a**3 / (h * 6 * a * a)
    biot = h * (a / 6) / k  # 4.2e-5; the 3D field departs from the lumped model by about this much
    system = th.assemble_thermal(mesh, _study([
        {"kind": "convection", "faces": ALL_FACES, "coefficient": h, "ambient_temperature": Ta}]), mats)
    C = th.assemble_capacity(mesh, mats, lumped=lumped)
    errors, discrete = [], []
    for n in (10, 20, 40, 80):
        run = th.solve_transient(system, C, initial=T0, duration=tau, dt=tau / n)
        theta = (run.temperatures[-1] - Ta) / (T0 - Ta)
        assert run.n_steps == n and np.isclose(run.times[-1], tau, rtol=1e-14)
        errors.append(np.abs(theta - np.exp(-1.0)).max())
        discrete.append(np.abs(theta - (1.0 + 1.0 / n) ** -n).max())  # the exact backward-Euler recurrence
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    print(f"lumped={lumped}: error at t = tau vs dt = tau/10..tau/80: {[f'{e:.3e}' for e in errors]}, "
          f"rates {np.round(rates, 3).tolist()}, vs recurrence max {max(discrete):.1e}")
    assert np.all(np.abs(rates - 1.0) < 0.1)  # first order in time
    assert max(discrete) < 2 * biot  # measured 0.9-1.2 Bi, and it falls linearly with Bi
    assert errors[-1] < 3e-3


def test_slab_transient_against_fourier_series():
    """Slab at T0, face x = 0 held at Tb from t = 0, x = L insulated; compare at Fourier number 0.2."""
    L, k, rho, c, T0, Tb = 0.05, 20.0, 8000.0, 500.0, 300.0, 400.0
    alpha = k / (rho * c)
    t_end = 0.2 * L**2 / alpha
    mesh = box_mesh((L, 0.01, 0.01), (12, 1, 1))
    mats = {1: _mat(k, rho, c)}
    system = th.assemble_thermal(mesh, _study([{"kind": "fixed_temperature", "faces": _faces(1), "temperature": Tb}]), mats)
    C = th.assemble_capacity(mesh, mats)
    x = mesh.nodes[:, 0]
    j = np.arange(200)
    lam = (2 * j + 1) * np.pi / (2 * L)
    series = (4 / ((2 * j + 1) * np.pi) * np.sin(np.outer(x, lam)) * np.exp(-(lam**2) * alpha * t_end)).sum(axis=1)
    exact = Tb + (T0 - Tb) * series
    errs = []
    for n in (50, 100, 200):
        run = th.solve_transient(system, C, initial=T0, duration=t_end, dt=t_end / n, output_every=n)
        assert len(run.times) == 2
        errs.append(np.abs(run.temperatures[-1] - exact).max() / (Tb - T0))
    print(f"slab transient: max error / (Tb - T0) at Fo = 0.2 for 50, 100, 200 steps: {[f'{e:.2e}' for e in errs]}")
    assert errs[-1] < 2e-3 and errs[0] / errs[-1] > 3.0


def test_transient_reaches_steady_state_and_balance_closes():
    L, k, rho, c = 0.1, 50.0, 7850.0, 460.0
    mesh = box_mesh((L, 0.03, 0.02), (6, 2, 1))
    mats = {1: _mat(k, rho, c)}
    study = _study([
        {"kind": "fixed_temperature", "faces": _faces(1), "temperature": 350.0},
        {"kind": "convection", "faces": _faces(2), "coefficient": 200.0, "ambient_temperature": 290.0},
        {"kind": "internal_heat", "power": 4.0}])
    system = th.assemble_thermal(mesh, study, mats)
    C = th.assemble_capacity(mesh, mats)
    steady = th.solve_steady(system)
    tau = L**2 * rho * c / k
    run = th.solve_transient(system, C, initial=300.0, duration=tau, dt=tau / 40)
    # every stored step balances with its stored heat
    for i in (1, 5, len(run.times) - 1):
        rate = (run.temperatures[i] - run.temperatures[i - 1]) / run.dt
        hb = th.heat_balance(system, run.temperatures[i], capacity=C, rate=rate)
        assert hb.relative < BALANCE_RTOL, (i, hb)
    long = th.solve_transient(system, C, initial=run.temperatures[-1], duration=50 * tau, dt=5 * tau)
    assert np.abs(long.temperatures[-1] - steady).max() / steady.max() < 1e-9


def test_radiative_cooling_of_a_block():
    """Radiation to a 0 K ambient from a lumped block: 1/T^3 = 1/T0^3 + 3 eps sigma A t / (rho c V)."""
    a, k, rho, c, eps, T0 = 0.01, 400.0, 8960.0, 385.0, 0.9, 900.0
    mesh = box_mesh((a, a, a), (1, 1, 1))
    mats = {1: _mat(k, rho, c)}
    system = th.assemble_thermal(mesh, _study([
        {"kind": "radiation", "faces": ALL_FACES, "emissivity": eps, "ambient_temperature": 0.0}]), mats)
    assert system.nonlinear
    C = th.assemble_capacity(mesh, mats, lumped=True)
    beta = 3 * eps * th.STEFAN_BOLTZMANN * 6 * a * a / (rho * c * a**3)
    t_end = 600.0
    exact = (T0**-3 + beta * t_end) ** (-1.0 / 3.0)
    errs = []
    for n in (20, 40, 80):
        run = th.solve_transient(system, C, initial=T0, duration=t_end, dt=t_end / n, output_every=n)
        errs.append(np.abs(run.temperatures[-1] - exact).max() / (T0 - exact))
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    print(f"radiative cooling: T(600 s) exact {exact:.4f} K; relative error {[f'{e:.2e}' for e in errs]}, "
          f"rates {np.round(rates, 3).tolist()}, Newton iterations {run.stats['newton_iterations']}")
    assert np.all(np.abs(rates - 1.0) < 0.15) and errs[-1] < 5e-3
