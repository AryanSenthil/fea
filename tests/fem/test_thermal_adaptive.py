"""Transient heat conduction with a time step that adapts (``solve_transient_adaptive``), against closed forms.

The scheme is backward Euler, first order: the tolerance bounds what one step adds. So the tests state three
things: the answers meet closed forms, the steps go where the temperatures bend in time (a sudden wall temperature,
a short pulse of power), and a run costs few factorizations.
"""

import math

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.materials import Material
from fea.core.study import StudySpec
from fea.core.testing import box_mesh
from fea.fem import thermal as th


def _mat(k, rho, c):
    return Material(name="m", youngs_modulus=1e9, poisson_ratio=0.3, density=rho, conductivity=k, specific_heat=c)


def _study(thermal, **extra):
    return StudySpec(name="t", type="thermal", materials=[{"material": "steel"}], thermal=thermal, **extra)


def _faces(*ids):
    return {"by": "id", "ids": list(ids)}


ALL_FACES = _faces(1, 2, 3, 4, 5, 6)


def _on_grid(run, base):
    """Every step is base / 2^k long and ends on a multiple of its own length."""
    lengths = run.steps[1:]
    halvings = np.log2(base / lengths)
    assert np.abs(halvings - np.round(halvings)).max() < 1e-9 and halvings.min() > -1e-9
    assert np.abs(run.times[1:] / lengths - np.round(run.times[1:] / lengths)).max() < 1e-6


# ----------------------------------------------------------------- a cooling block
A, K_CU, RHO_CU, C_CU, H_FILM, T_AIR, T_HOT = 0.01, 400.0, 8960.0, 385.0, 10.0, 300.0, 400.0
TAU = RHO_CU * C_CU * A**3 / (H_FILM * 6 * A * A)


@pytest.fixture(scope="module")
def block():
    mesh = box_mesh((A, A, A), (2, 2, 2))
    mats = {1: _mat(K_CU, RHO_CU, C_CU)}
    system = th.assemble_thermal(mesh, _study([
        {"kind": "convection", "faces": ALL_FACES, "coefficient": H_FILM, "ambient_temperature": T_AIR}]), mats)
    return mesh, system, th.assemble_capacity(mesh, mats)


def test_a_cooling_block_follows_the_exponential(block):
    """T - Ta = (T0 - Ta) exp(-t / tau) over six time constants, every step stored.

    The steps grow as the block comes to rest: the longest is far above the shortest. Against equal steps, the same
    number of them leaves about twice the error (measured 2.0 at each tolerance).
    """
    _, system, C = block
    errors, counts = {}, {}
    for tolerance in (1e-2, 1e-3, 1e-4):
        run = th.solve_transient_adaptive(system, C, initial=T_HOT, duration=6 * TAU, first_step=TAU / 10, tolerance=tolerance)
        assert run.times[0] == 0.0 and run.times[-1] == pytest.approx(6 * TAU, rel=1e-14)
        assert len(run.times) == run.n_steps + 1 and np.nansum(run.steps) == pytest.approx(6 * TAU, rel=1e-12)
        _on_grid(run, 6 * TAU)
        exact = T_AIR + (T_HOT - T_AIR) * np.exp(-run.times / TAU)
        errors[tolerance] = float(np.abs(run.temperatures - exact[:, None]).max() / (T_HOT - T_AIR))
        counts[tolerance] = run.n_steps
        equal = th.solve_transient(system, C, initial=T_HOT, duration=6 * TAU, dt=6 * TAU / run.n_steps)
        exact = T_AIR + (T_HOT - T_AIR) * np.exp(-equal.times / TAU)
        with_equal_steps = float(np.abs(equal.temperatures - exact[:, None]).max() / (T_HOT - T_AIR))
        print(f"[measured] tolerance {tolerance:g}: {run.n_steps} steps from {run.stats['shortest_step'] / TAU:.2e} to "
              f"{run.stats['longest_step'] / TAU:.2e} tau, {run.stats['rejected_steps']} taken again, "
              f"{run.stats['factorizations']} factorizations, error {errors[tolerance]:.2e}; equal steps {with_equal_steps:.2e}")
        assert errors[tolerance] < 0.7 * with_equal_steps
        assert run.stats["longest_step"] >= 16 * run.stats["shortest_step"]
        assert run.stats["factorizations"] <= run.n_steps / 4 and run.stats["steps_over_tolerance"] == 0
    assert errors[1e-2] < 2e-2 and errors[1e-3] < 6e-3 and errors[1e-4] < 2e-3
    # first order: a tolerance ten times tighter gives about sqrt(10) times the steps and that much less error
    assert 2.0 < errors[1e-3] / errors[1e-4] < 5.0 and 2.0 < counts[1e-4] / counts[1e-3] < 5.0


def test_stored_times_are_the_multiples_of_the_output_interval(block):
    _, system, C = block
    run = th.solve_transient_adaptive(system, C, initial=T_HOT, duration=2 * TAU, first_step=TAU / 50, output_interval=TAU / 4)
    assert np.allclose(run.times, TAU / 4 * np.arange(9), rtol=1e-14, atol=0.0)
    assert run.stats["longest_step"] <= TAU / 4 * (1 + 1e-12) and run.n_steps > 8
    exact = T_AIR + (T_HOT - T_AIR) * np.exp(-run.times / TAU)
    assert np.abs(run.temperatures - exact[:, None]).max() < 5e-3 * (T_HOT - T_AIR)
    # an interval that does not divide the duration is evened out, as the equal steps are
    odd = th.solve_transient_adaptive(system, C, initial=T_HOT, duration=TAU, first_step=TAU / 50, output_interval=0.3 * TAU)
    assert np.allclose(odd.times, TAU / 3 * np.arange(4), rtol=1e-14, atol=0.0)


def test_the_heat_balance_of_every_step_closes(block):
    _, system, C = block
    run = th.solve_transient_adaptive(system, C, initial=T_HOT, duration=2 * TAU, first_step=TAU / 20)
    for i in range(1, len(run.times)):
        rate = (run.temperatures[i] - run.temperatures[i - 1]) / run.steps[i]
        assert th.heat_balance(system, run.temperatures[i], capacity=C, rate=rate).relative < 1e-9, i
    assert np.array_equal(run.final_rate, (run.temperatures[-1] - run.temperatures[-2]) / run.steps[-1])
    assert run.dt == run.steps[-1] and math.isnan(run.steps[0])


# ----------------------------------------------------------------- a wall that turns hot
def test_a_sudden_wall_temperature_gets_short_steps_first():
    """Slab at T0, face x = 0 held at Tb from t = 0, the other insulated, to Fourier number 0.2, stored 64 times.

    Short steps come first and grow: the worst error over all the stored times is a fraction of what the same number
    of equal steps leaves, whose first stored times are far off.
    """
    L, k, rho, c, T0, Tb = 0.05, 20.0, 8000.0, 500.0, 300.0, 400.0
    alpha = k / (rho * c)
    t_end = 0.2 * L**2 / alpha
    mesh = box_mesh((L, 0.01, 0.01), (24, 1, 1))
    mats = {1: _mat(k, rho, c)}
    system = th.assemble_thermal(mesh, _study([{"kind": "fixed_temperature", "faces": _faces(1), "temperature": Tb}]), mats)
    C = th.assemble_capacity(mesh, mats)
    x = mesh.nodes[:, 0]
    j = np.arange(2000)
    lam = (2 * j + 1) * np.pi / (2 * L)

    def worst(result) -> float:
        out = 0.0
        for time, T in zip(result.times[1:], result.temperatures[1:], strict=True):
            series = (4 / ((2 * j + 1) * np.pi) * np.sin(np.outer(x, lam)) * np.exp(-(lam**2) * alpha * time)).sum(axis=1)
            out = max(out, float(np.abs(T - (Tb + (T0 - Tb) * series)).max() / (Tb - T0)))
        return out

    run = th.solve_transient_adaptive(system, C, initial=T0, duration=t_end, output_interval=t_end / 64)
    assert len(run.times) == 65 and run.stats["steps_over_tolerance"] == 0
    n = 64 * math.ceil(run.n_steps / 64)  # equal steps that store the same times, and no fewer of them
    equal = th.solve_transient(system, C, initial=T0, duration=t_end, dt=t_end / n, output_every=n // 64)
    assert np.allclose(equal.times, run.times)
    ours, theirs = worst(run), worst(equal)
    print(f"[measured] slab: {run.n_steps} steps from {run.stats['shortest_step'] / t_end:.2e} to "
          f"{run.stats['longest_step'] / t_end:.2e} of the duration, {run.stats['factorizations']} factorizations; worst error "
          f"over the stored times {ours:.2e}, with {n} equal steps {theirs:.2e}")
    assert run.stats["longest_step"] >= 64 * run.stats["shortest_step"]
    assert ours < 1.5e-2 and ours < 0.5 * theirs


# ----------------------------------------------------------------- a short pulse of power
def test_a_short_pulse_of_power_is_not_stepped_over():
    """An insulated block gets 2 s of power in a 2000 s run: afterwards T = T0 + E / (rho c V), whatever the steps.

    A hundred equal steps of 20 s fall on either side of the pulse and put in no heat at all.
    """
    size, power, T0 = (0.02, 0.02, 0.02), 50.0, 300.0
    k, rho, c = 200.0, 2700.0, 900.0
    pulse = {"name": "pulse", "points": [(0.0, 0.0), (601.0, 0.0), (602.0, 1.0), (603.0, 0.0), (2000.0, 0.0)]}
    mesh = box_mesh(size, (2, 2, 2))
    mats = {1: _mat(k, rho, c)}
    system = th.assemble_thermal(mesh, _study([{"kind": "internal_heat", "power": power, "amplitude": "pulse"}],
                                              amplitudes=[pulse]), mats)
    C = th.assemble_capacity(mesh, mats)
    rise = power * 1.0 / (rho * c * np.prod(size))  # the pulse holds 50 J
    equal = th.solve_transient(system, C, initial=T0, duration=2000.0, dt=20.0)
    assert np.abs(equal.temperatures[-1] - T0).max() < 1e-6 * rise and equal.stats["heat_input"][0]["applied"] == 0.0
    assert any("asks for" in note for note in equal.notes)

    run = th.solve_transient_adaptive(system, C, initial=T0, duration=2000.0, first_step=20.0)
    put_in = run.stats["heat_input"][0]
    print(f"[measured] pulse: {run.n_steps} steps from {run.stats['shortest_step']:.3g} s to {run.stats['longest_step']:.3g} s, "
          f"{run.stats['factorizations']} factorizations; energy put in {put_in['applied']:.4f} J of {put_in['specified']:.4f} J")
    assert put_in["specified"] == pytest.approx(50.0, rel=1e-12) and put_in["applied"] == pytest.approx(50.0, rel=5e-3)
    assert not run.notes
    assert np.abs(run.temperatures[-1] - (T0 + put_in["applied"] / 50.0 * rise)).max() < 1e-9 * rise  # what went in stays
    assert np.abs(run.temperatures[-1] - (T0 + rise)).max() < 5e-3 * rise
    assert run.stats["shortest_step"] <= 0.5 and run.stats["longest_step"] >= 100.0 and run.n_steps < 400
    before = run.temperatures[run.times <= 601.0]
    assert np.abs(before - T0).max() < 1e-6 * rise


# ----------------------------------------------------------------- radiation
def test_radiative_cooling_of_a_block_with_a_step_that_adapts():
    """Radiation to a 0 K ambient from a lumped block: 1/T^3 = 1/T0^3 + 3 eps sigma A t / (rho c V). Newton in each step."""
    a, k, rho, c, eps, T0 = 0.01, 400.0, 8960.0, 385.0, 0.9, 900.0
    mesh = box_mesh((a, a, a), (1, 1, 1))
    mats = {1: _mat(k, rho, c)}
    system = th.assemble_thermal(mesh, _study([
        {"kind": "radiation", "faces": ALL_FACES, "emissivity": eps, "ambient_temperature": 0.0}]), mats)
    C = th.assemble_capacity(mesh, mats, lumped=True)
    beta = 3 * eps * th.STEFAN_BOLTZMANN * 6 * a * a / (rho * c * a**3)
    run = th.solve_transient_adaptive(system, C, initial=T0, duration=6000.0, first_step=60.0)
    exact = (T0**-3 + beta * run.times) ** (-1.0 / 3.0)
    error = float(np.abs(run.temperatures - exact[:, None]).max() / (T0 - exact[-1]))
    print(f"[measured] radiation: {run.n_steps} steps, {run.stats['newton_iterations']} Newton iterations, error {error:.2e}")
    assert error < 8e-3 and run.stats["newton_iterations"] >= run.n_steps and run.stats["factorizations"] == 0
    assert run.stats["longest_step"] >= 8 * run.stats["shortest_step"]


# ----------------------------------------------------------------- what a run costs, and what is refused
def test_even_heating_needs_no_short_steps():
    """A constant rate has no second derivative: nothing is taken again and the step doubles up to the whole run."""
    size, power = (0.02, 0.02, 0.02), 5.0
    mesh = box_mesh(size, (2, 2, 2))
    mats = {1: _mat(200.0, 2700.0, 900.0)}
    system = th.assemble_thermal(mesh, _study([{"kind": "internal_heat", "power": power}]), mats)
    C = th.assemble_capacity(mesh, mats)
    run = th.solve_transient_adaptive(system, C, initial=300.0, duration=640.0, first_step=10.0)
    rate = power / (2700.0 * 900.0 * np.prod(size))
    assert np.abs(run.temperatures - (300.0 + rate * run.times)[:, None]).max() < 1e-9 * rate * 640.0
    assert run.stats["rejected_steps"] == 0 and run.stats["shortest_step"] == 10.0 and run.stats["longest_step"] >= 160.0
    # the floor of the error scale: the nodal powers by size (a quadratic element has negative ones at its corners,
    # so their sizes add up to more than the power) heat the body for one first step
    assert run.n_steps <= 16 and rate * 10.0 <= run.stats["scale_floor"] <= 1.5 * rate * 10.0


def test_a_change_of_step_length_is_what_costs_a_factorization(block):
    _, system, C = block
    seen = []

    def spy(A, b):
        if not any(A is known for known in seen):
            seen.append(A)
        return th.default_solve(A, b)

    run = th.solve_transient_adaptive(system, C, initial=T_HOT, duration=6 * TAU, first_step=TAU / 10, solve=spy)
    assert len(seen) == run.stats["factorizations"] <= 12 < run.n_steps
    plain = th.solve_transient_adaptive(system, C, initial=T_HOT, duration=6 * TAU, first_step=TAU / 10)
    assert np.allclose(plain.temperatures, run.temperatures, rtol=1e-12, atol=0.0)


def test_the_shortest_length_is_kept_and_said(block, monkeypatch):
    _, system, C = block
    monkeypatch.setattr(th, "ADAPTIVE_HALVINGS", 1)
    run = th.solve_transient_adaptive(system, C, initial=T_HOT, duration=TAU, first_step=TAU / 2, tolerance=1e-6)
    assert run.stats["steps_over_tolerance"] > 0 and run.stats["shortest_step"] == pytest.approx(TAU / 4)
    assert any("above the tolerance" in note for note in run.notes)


def test_what_the_adaptive_run_refuses(block):
    _, system, C = block
    ok = dict(initial=T_HOT, duration=TAU)
    for bad in (dict(tolerance=0.0), dict(tolerance=1.0), dict(first_step=0.0), dict(output_interval=-1.0), dict(duration=0.0),
                dict(start_time=math.inf)):
        with pytest.raises(InputError):
            th.solve_transient_adaptive(system, C, **{**ok, **bad})
    with pytest.raises(InputError) as err:
        th.solve_transient_adaptive(system, C, **ok, max_stored_values=5 * system.n)
    assert err.value.code == "too_many_stored_times" and "output interval" in err.value.hint
    kept = th.solve_transient_adaptive(system, C, **ok, output_interval=TAU / 2, max_stored_values=5 * system.n)
    assert len(kept.times) == 3
