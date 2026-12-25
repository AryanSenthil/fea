"""Heat conduction in time with BDF2, second order: ``scheme="bdf2"`` of ``solve_transient`` and ``solve_transient_adaptive``.

Held here, against closed forms: the order (the error falls by four when the step is halved, by two with backward
Euler), how far a temperature can pass the value it is heading for, the heat balance of every step, the energy a
power in time puts in, the step control (fewer steps than backward Euler at one tolerance, a short pulse found),
radiation by Newton inside a step, and that backward Euler, the default, gives what it gave before BDF2 was added.
"""

import math

import numpy as np
import pytest

from fea.core.errors import InputError, NotSupportedError
from fea.core.materials import Material
from fea.core.study import StudySpec
from fea.core.testing import box_mesh
from fea.fem import thermal as th
from fea.fem.loads import amplitude_value

BE, BDF2 = th.BACKWARD_EULER, th.BDF2
#: The limit the transient tests of this folder use for the heat balance of a step (tests/fem/test_thermal_transient.py).
BALANCE_RTOL = 1e-9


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


def _one_mode(z, n_steps, start_steps=th.BDF2_START_STEPS):
    """y' = -y by hand, in steps of length z: ``start_steps`` of backward Euler, then BDF2. The values after each step."""
    y = [1.0]
    for n in range(n_steps):
        y.append(y[-1] / (1.0 + z) if n < start_steps else (2.0 * y[-1] - 0.5 * y[-2]) / (1.5 + z))
    return np.array(y)


# ----------------------------------------------------------------- the formula of a step
@pytest.mark.parametrize("ratio", [1.0, 0.5, 0.25, 0.125, 2.0])
def test_the_weights_give_the_slope_of_the_parabola_through_three_temperatures(ratio):
    """Exact for a constant, a line and a parabola; on t^3 the slope is off by -dt (dt + gap), which the step control uses."""
    dt, end = 0.7, 3.1
    gap = dt / ratio
    times = np.array([end, end - dt, end - dt - gap])
    weights = th._bdf2_weights(ratio)

    def slope(f):
        return float(np.dot(weights, f(times))) / dt

    assert sum(weights) == pytest.approx(0.0, abs=1e-15)
    assert slope(lambda t: 4.0 + 0.0 * t) == pytest.approx(0.0, abs=1e-13)
    assert slope(lambda t: 2.0 - 3.0 * t) == pytest.approx(-3.0, rel=1e-13)
    assert slope(lambda t: 0.5 * t * t - t) == pytest.approx(end - 1.0, rel=1e-13)
    assert slope(lambda t: t**3) - 3.0 * end**2 == pytest.approx(-dt * (dt + gap), rel=1e-11)
    values = np.cos(times)[:, None] * np.ones(3)
    assert np.allclose(th._step_rate(weights, *values, dt), slope(np.cos), rtol=1e-12, atol=0.0)


def test_equal_steps_have_the_known_weights_and_a_scheme_that_is_not_built_is_refused_by_name(uniform_block):
    system, C = uniform_block
    assert th._bdf2_weights(1.0) == (1.5, -2.0, 0.5)
    assert th.TIME_SCHEMES == ("backward_euler", "bdf2") and th.check_time_scheme("bdf2") == "bdf2"
    for name in ("crank_nicolson", "BDF2", "", None, 2):
        for call in (lambda name=name: th.check_time_scheme(name),
                     lambda name=name: th.solve_transient(system, C, initial=T_HOT, duration=TAU, scheme=name),
                     lambda name=name: th.solve_transient_adaptive(system, C, initial=T_HOT, duration=TAU, scheme=name)):
            with pytest.raises(NotSupportedError) as refused:
                call()
            assert refused.value.code == "heat_time_scheme" and f"'{name}'" in refused.value.message
            assert refused.value.details["built"] == ["backward_euler", "bdf2"]


# ----------------------------------------------------------------- backward Euler is what it was
def test_backward_euler_is_the_default_and_gives_what_it_gave_before_bdf2():
    """The numbers of the code before BDF2 was added (commit 83e8f75), written down there with 17 digits.

    Counts are held exactly and sums to 1e-12: that is round-off between two builds of the linear algebra, far below
    anything a change of the scheme would do (the same runs with BDF2 differ from these in the third digit).
    """
    mesh = box_mesh((0.1, 0.03, 0.02), (6, 2, 1))
    mats = {1: _mat(50.0, 7850.0, 460.0)}
    ramp = {"name": "ramp", "points": [(0.0, 0.0), (300.0, 1.0), (600.0, 0.25), (2000.0, 0.25)]}
    system = th.assemble_thermal(mesh, _study([
        {"kind": "fixed_temperature", "faces": _faces(1), "temperature": 350.0},
        {"kind": "convection", "faces": _faces(2), "coefficient": 200.0, "ambient_temperature": 290.0},
        {"kind": "internal_heat", "power": 4.0, "amplitude": "ramp"}], amplitudes=[ramp]), mats)
    C = th.assemble_capacity(mesh, mats)
    same = pytest.approx

    run = th.solve_transient(system, C, initial=300.0, duration=1200.0, dt=40.0, output_every=7)
    assert (run.n_steps, len(run.times), run.dt) == (30, 6, 40.0) and run.stats["max_residual"] < 1e-13
    assert float(run.temperatures[-1].sum()) == same(66712.01315344321, rel=1e-12) and float(run.temperatures[-1].max()) == 350.0
    assert float(run.temperatures[2].min()) == same(330.689613289454, rel=1e-12)
    assert float(np.nansum(run.fixed_heat[-1])) == same(4.419588306532165, rel=1e-10)
    assert run.stats["heat_input"][0]["applied"] == same(1965.3333333333326, rel=1e-13)
    assert run.stats["scheme"] == "backward_euler" and run.back is None
    named = th.solve_transient(system, C, initial=300.0, duration=1200.0, dt=40.0, output_every=7, scheme="backward_euler")
    assert np.array_equal(named.temperatures, run.temperatures) and np.array_equal(named.fixed_heat, run.fixed_heat, equal_nan=True)
    other = th.solve_transient(system, C, initial=300.0, duration=1200.0, dt=40.0, output_every=7, scheme="bdf2")
    print(f"[measured] the same run with BDF2 differs by {np.abs(other.temperatures - run.temperatures).max():.3f} K")
    assert np.abs(other.temperatures - run.temperatures).max() > 0.05

    run = th.solve_transient_adaptive(system, C, initial=300.0, duration=1200.0, first_step=40.0, output_interval=300.0)
    stats = run.stats
    assert (run.n_steps, stats["rejected_steps"], stats["factorizations"]) == (178, 20, 20)
    assert (stats["shortest_step"], stats["longest_step"], run.dt, stats["scale"]) == (0.03662109375, 75.0, 75.0, 50.0)
    assert float(run.temperatures[-1].sum()) == same(66718.45075196205, rel=1e-12)
    assert float(run.temperatures[2].min()) == same(331.8682059819907, rel=1e-12)
    assert float(np.nansum(run.fixed_heat[-1])) == same(4.3928917568457955, rel=1e-10)
    assert float(run.final_rate.sum()) == same(0.11473775723039353, rel=1e-9)
    assert stats["heat_input"][0]["applied"] == same(1942.9467380046838, rel=1e-13) and stats["scheme"] == "backward_euler"

    a = 0.01  # radiation: Newton inside the step
    mesh = box_mesh((a, a, a), (1, 1, 1))
    mats = {1: _mat(400.0, 8960.0, 385.0)}
    system = th.assemble_thermal(mesh, _study([
        {"kind": "radiation", "faces": ALL_FACES, "emissivity": 0.9, "ambient_temperature": 0.0}]), mats)
    C = th.assemble_capacity(mesh, mats, lumped=True)
    run = th.solve_transient(system, C, initial=900.0, duration=600.0, dt=30.0)
    assert (run.n_steps, run.stats["newton_iterations"]) == (20, 79)
    assert float(run.temperatures[-1].sum()) == same(10687.693344703548, rel=1e-12)
    assert float(run.temperatures[-1].min()) == same(395.83237316689167, rel=1e-12)
    run = th.solve_transient_adaptive(system, C, initial=900.0, duration=6000.0, first_step=60.0)
    assert (run.n_steps, run.stats["newton_iterations"], run.stats["rejected_steps"]) == (132, 457, 10)
    assert float(run.temperatures[-1].sum()) == same(5025.156830888825, rel=1e-12)
    assert float(run.final_rate.sum()) == same(-0.28756919276365, rel=1e-9)


def test_backward_euler_with_equal_steps_keeps_the_rate_of_its_last_step(block):
    """So the heat balance of the end can be made when the step before the last was not stored."""
    system, C = block
    every = th.solve_transient(system, C, initial=T_HOT, duration=TAU, dt=TAU / 12)
    assert np.array_equal(every.final_rate, (every.temperatures[-1] - every.temperatures[-2]) / every.dt)
    for i in range(1, 13):
        assert np.array_equal(every.rate(i), (every.temperatures[i] - every.temperatures[i - 1]) / every.dt)
    few = th.solve_transient(system, C, initial=T_HOT, duration=TAU, dt=TAU / 12, output_every=5)
    assert len(few.times) == 4 and np.array_equal(few.final_rate, every.final_rate) and np.array_equal(few.rate(), every.rate())
    assert th.heat_balance(system, few.temperatures[-1], capacity=C, rate=few.final_rate).relative < BALANCE_RTOL
    with pytest.raises(InputError) as missing:
        few.rate(1)
    assert missing.value.code == "rate_not_stored" and "were not stored" in missing.value.message
    with pytest.raises(InputError) as start:
        few.rate(0)
    assert start.value.code == "rate_not_stored"
    adapts = th.solve_transient_adaptive(system, C, initial=T_HOT, duration=TAU, first_step=TAU / 12)  # and with steps that adapt
    for i in range(1, len(adapts.times)):
        assert np.array_equal(adapts.rate(i), (adapts.temperatures[i] - adapts.temperatures[i - 1]) / adapts.steps[i])


# ----------------------------------------------------------------- a block that cools through a film: one mode
A, RHO_CU, C_CU, H_FILM, T_AIR, T_HOT = 0.01, 8960.0, 385.0, 10.0, 300.0, 400.0
#: A conductivity a thousand times that of copper: the block is uniform to 4e-8 (its Biot number), so it follows the
#: one exponential far more closely than the time error that is measured here (1e-5 at the finest step).
K_UNIFORM = 4.0e5
TAU = RHO_CU * C_CU * A**3 / (H_FILM * 6 * A * A)


def _block(conductivity):
    mesh = box_mesh((A, A, A), (2, 2, 2))
    mats = {1: _mat(conductivity, RHO_CU, C_CU)}
    system = th.assemble_thermal(mesh, _study([
        {"kind": "convection", "faces": ALL_FACES, "coefficient": H_FILM, "ambient_temperature": T_AIR}]), mats)
    return system, th.assemble_capacity(mesh, mats)


@pytest.fixture(scope="module")
def uniform_block():
    return _block(K_UNIFORM)


@pytest.fixture(scope="module")
def block():
    """Copper, for the heat balances: with ``K_UNIFORM`` the round-off of ``K T`` is a thousand times larger, and the
    balance of a step closes to 4e-8 (backward Euler) and 1e-7 (BDF2) only, which says nothing of the scheme."""
    return _block(400.0)


def test_the_error_falls_by_four_when_the_step_is_halved_and_by_two_with_backward_euler(uniform_block):
    """T - Ta = (T0 - Ta) exp(-t / tau), read at t = tau with 10, 20, 40, 80 and 160 steps."""
    system, C = uniform_block
    counts = (10, 20, 40, 80, 160)
    errors = {}
    for scheme in (BE, BDF2):
        runs = [th.solve_transient(system, C, initial=T_HOT, duration=TAU, dt=TAU / n, scheme=scheme) for n in counts]
        errors[scheme] = np.array([np.abs((run.temperatures[-1] - T_AIR) / (T_HOT - T_AIR) - math.exp(-1.0)).max() for run in runs])
        if scheme == BDF2:  # and the solver does what the formula of the scheme says, step for step
            for n, run in zip(counts, runs, strict=True):
                by_hand = _one_mode(1.0 / n, n)
                assert np.abs((run.temperatures - T_AIR) / (T_HOT - T_AIR) - by_hand[:, None]).max() < 1e-6  # measured 9e-8
                assert run.stats["scheme"] == "bdf2" and run.stats["start_steps"] == 2
    falls = {scheme: errors[scheme][:-1] / errors[scheme][1:] for scheme in errors}
    for scheme in errors:
        print(f"[measured] {scheme}: errors at one time constant {', '.join(f'{e:.3e}' for e in errors[scheme])}; "
              f"they fall by {', '.join(f'{f:.3f}' for f in falls[scheme])}; orders {', '.join(f'{math.log2(f):.3f}' for f in falls[scheme])}")
    # measured: backward Euler falls by 1.960, 1.980, 1.990, 1.994 (orders 0.97 to 1.00); BDF2 by 4.122, 4.043, 4.016,
    # 3.996 (orders 2.04 to 2.00). The limits are on the factor itself, not ten times anything.
    assert np.all((falls[BE] > 1.94) & (falls[BE] < 2.02))
    assert np.all((falls[BDF2] > 3.9) & (falls[BDF2] < 4.2))
    # measured errors with 160 steps: backward Euler 1.147e-3, BDF2 1.324e-5
    assert errors[BDF2][-1] < 2e-5 and 5e-4 < errors[BE][-1] < 2e-3


def test_a_part_that_decays_can_dip_below_its_end_value_by_less_than_a_hundredth(uniform_block):
    """The block cools from T0 towards Ta in steps of z time constants, z from 0.1 to 100: how far below Ta it gets.

    Backward Euler never passes Ta. BDF2 does, a little: the worst is 0.77 % of T0 - Ta, at z = 2.4 in the fourth step.
    With one backward-Euler step at the start in place of two it would be 2.9 % (z = 7.2, second step), which is why
    ``BDF2_START_STEPS`` is 2. A part far faster than the step (z = 100) is simply gone.
    """
    system, C = uniform_block
    lowest = {BE: (math.inf, 0.0), BDF2: (math.inf, 0.0)}
    for z in np.geomspace(0.1, 100.0, 61):
        for scheme in lowest:
            run = th.solve_transient(system, C, initial=T_HOT, duration=10 * z * TAU, dt=z * TAU, scheme=scheme)
            theta = (run.temperatures - T_AIR) / (T_HOT - T_AIR)
            lowest[scheme] = min(lowest[scheme], (float(theta.min()), float(z)))
            if scheme == BDF2:
                assert np.abs(theta - _one_mode(z, 10)[:, None]).max() < 1e-6
    by_hand = {start: min((float(_one_mode(z, 12, start).min()), float(z)) for z in np.geomspace(0.1, 100.0, 4001)) for start in (1, 2, 3)}
    print(f"[measured] lowest (T - Ta) / (T0 - Ta): backward Euler {lowest[BE][0]:.2e}, BDF2 {lowest[BDF2][0]:.5f} at z = {lowest[BDF2][1]:.2f}; "
          f"by hand with 1, 2, 3 backward-Euler steps first: "
          + ", ".join(f"{by_hand[s][0]:.5f} at z = {by_hand[s][1]:.2f}" for s in (1, 2, 3)))
    assert lowest[BE][0] > -1e-7  # measured -8.5e-9: zero to the round-off of so conducting a block
    assert -0.0078 < lowest[BDF2][0] < -0.0070  # measured -0.00766 on this grid of z; the lowest there is, by hand: -0.00768
    assert by_hand[2][0] == pytest.approx(-0.00768, abs=1e-5) and by_hand[1][0] == pytest.approx(-0.02944, abs=1e-5)
    stiff = th.solve_transient(system, C, initial=T_HOT, duration=600 * TAU, dt=100 * TAU, scheme=BDF2)
    assert np.abs(stiff.temperatures[1:] - T_AIR).max() < 0.011 * (T_HOT - T_AIR)  # 1 / 101 after the first step, then less


def test_a_jump_of_a_power_is_passed_by_about_two_hundredths_at_worst():
    """A block at rest in air gets a power from one instant on: it should rise to Ta + P / (h A) and stay below.

    The jump comes after the start steps, so it is BDF2 that meets it. Backward Euler stays below the end value. BDF2
    passes it by up to 2.2 % of the rise (z = 3.6 time constants per step, in the third step that has the power).
    """
    mesh = box_mesh((A, A, A), (2, 2, 2))
    mats = {1: _mat(K_UNIFORM, RHO_CU, C_CU)}
    power = 0.5
    rise = power / (H_FILM * 6 * A * A)
    highest = {BE: (-math.inf, 0.0), BDF2: (-math.inf, 0.0)}
    for z in np.geomspace(0.3, 30.0, 41):
        dt = z * TAU
        on = {"name": "on", "points": [(0.0, 0.0), (4 * dt, 0.0), (4 * dt, 1.0), (40 * dt, 1.0)]}
        system = th.assemble_thermal(mesh, _study([
            {"kind": "convection", "faces": ALL_FACES, "coefficient": H_FILM, "ambient_temperature": T_AIR},
            {"kind": "internal_heat", "power": power, "amplitude": "on"}], amplitudes=[on]), mats)
        C = th.assemble_capacity(mesh, mats)
        for scheme in highest:
            run = th.solve_transient(system, C, initial=T_AIR, duration=16 * dt, dt=dt, scheme=scheme)
            assert np.abs(run.temperatures[:4] - T_AIR).max() < 1e-7 * rise  # at rest; measured 4.7e-9, round-off as above
            highest[scheme] = max(highest[scheme], (float((run.temperatures.max() - T_AIR) / rise - 1.0), float(z)))
    print(f"[measured] highest (T - Ta) / rise - 1: backward Euler {highest[BE][0]:.2e}, BDF2 {highest[BDF2][0]:.5f} at z = {highest[BDF2][1]:.2f}")
    assert highest[BE][0] < 1e-6  # measured 1.4e-7: the middle of a heated block is that much warmer than Ta + P / (h A)
    assert 0.020 < highest[BDF2][0] < 0.0225  # measured 0.02201 at z = 3.78 on this grid of z


def test_why_bdf2_and_not_another_second_order_scheme():
    """One decaying part, y' = -y from 1, in steps of z, by hand: the lowest value each scheme takes it to.

    Crank-Nicolson multiplies by (1 - z/2) / (1 + z/2) each step: a part far faster than the step goes to minus
    itself and rings. TR-BDF2 (the trapezoid over the first 2 - sqrt(2) of the step, then BDF2 over the rest) dips to
    -0.21. BDF2 after two backward-Euler steps dips to -0.008. All three are second order.
    """
    grid = np.geomspace(0.01, 1.0e4, 6001)

    def crank_nicolson(z, n):
        return ((1.0 - 0.5 * z) / (1.0 + 0.5 * z)) ** np.arange(n + 1)

    def tr_bdf2(z, n):
        gamma = 2.0 - math.sqrt(2.0)
        a0, a1, a2 = th._bdf2_weights((1.0 - gamma) / gamma)
        y = [1.0]
        for _ in range(n):
            middle = y[-1] * (1.0 - 0.5 * gamma * z) / (1.0 + 0.5 * gamma * z)
            y.append(-(a1 * middle + a2 * y[-1]) / (a0 + (1.0 - gamma) * z))
        return np.array(y)

    lowest = {name: min((float(scheme(z, 12).min()), float(z)) for z in grid)
              for name, scheme in (("crank_nicolson", crank_nicolson), ("tr_bdf2", tr_bdf2), ("bdf2", _one_mode))}
    orders = {}
    for name, scheme in (("crank_nicolson", crank_nicolson), ("tr_bdf2", tr_bdf2), ("bdf2", _one_mode)):
        errors = [abs(scheme(1.0 / n, n)[-1] - math.exp(-1.0)) for n in (40, 80)]
        orders[name] = math.log2(errors[0] / errors[1])
    print("[measured] lowest value of a part that should fall from 1 to 0: "
          + ", ".join(f"{name} {low:.4f} at z = {z:.3g} (order {orders[name]:.2f})" for name, (low, z) in lowest.items()))
    assert lowest["crank_nicolson"][0] == pytest.approx(-0.9996, abs=1e-4) and lowest["crank_nicolson"][1] == 1.0e4
    assert lowest["tr_bdf2"][0] == pytest.approx(-0.2071, abs=1e-4) and lowest["tr_bdf2"][1] == pytest.approx(8.24, rel=0.01)
    assert lowest["bdf2"][0] == pytest.approx(-0.00768, abs=1e-5) and lowest["bdf2"][1] == pytest.approx(2.41, rel=0.01)
    assert all(1.95 < order < 2.05 for order in orders.values())


# ----------------------------------------------------------------- a slab whose wall turns hot
L_SLAB, K_SLAB, RHO_SLAB, C_SLAB, T_START, T_WALL = 0.05, 20.0, 8000.0, 500.0, 300.0, 400.0
ALPHA = K_SLAB / (RHO_SLAB * C_SLAB)


@pytest.fixture(scope="module")
def slab():
    mesh = box_mesh((L_SLAB, 0.01, 0.01), (24, 1, 1))
    mats = {1: _mat(K_SLAB, RHO_SLAB, C_SLAB)}
    system = th.assemble_thermal(mesh, _study([{"kind": "fixed_temperature", "faces": _faces(1), "temperature": T_WALL}]), mats)
    return mesh, system, th.assemble_capacity(mesh, mats)


def _slab_series(x, time):
    """Slab at T0, face x = 0 held at Tb from t = 0, the other face insulated (the series of the textbooks)."""
    j = np.arange(2000)
    lam = (2 * j + 1) * np.pi / (2 * L_SLAB)
    series = (4 / ((2 * j + 1) * np.pi) * np.sin(np.outer(x, lam)) * np.exp(-(lam**2) * ALPHA * time)).sum(axis=1)
    return T_WALL + (T_START - T_WALL) * series


def test_a_sudden_wall_temperature_against_the_series_with_nothing_above_the_wall(slab):
    """To Fourier number 0.2 in 25, 50, 100 and 200 equal steps, every step stored.

    The error at the end falls by four per halving with BDF2 until the mesh error is reached, by two with backward
    Euler, and with neither scheme is any stored temperature above the wall temperature.
    """
    mesh, system, C = slab
    t_end = 0.2 * L_SLAB**2 / ALPHA
    exact = _slab_series(mesh.nodes[:, 0], t_end)
    errors, above, below = {}, {}, {}
    for scheme in (BE, BDF2):
        runs = [th.solve_transient(system, C, initial=T_START, duration=t_end, dt=t_end / n, scheme=scheme) for n in (25, 50, 100, 200)]
        errors[scheme] = np.array([np.abs(run.temperatures[-1] - exact).max() / (T_WALL - T_START) for run in runs])
        above[scheme] = max(float(run.temperatures.max() - T_WALL) for run in runs) / (T_WALL - T_START)
        below[scheme] = max(float(T_START - run.temperatures.min()) for run in runs) / (T_WALL - T_START)
        print(f"[measured] slab, {scheme}: errors at the end {', '.join(f'{e:.3e}' for e in errors[scheme])}; highest above the wall "
              f"{above[scheme]:.1e}, lowest below the start {below[scheme]:.1e} of the jump")
    # measured: backward Euler 4.24e-3, 2.10e-3, 1.04e-3, 5.21e-4; BDF2 3.85e-4, 9.41e-5, 2.36e-5, 6.31e-6
    assert np.all(errors[BE][:-1] / errors[BE][1:] > 1.9) and np.all(errors[BE][:-1] / errors[BE][1:] < 2.1)
    falls = errors[BDF2][:-1] / errors[BDF2][1:]
    assert 3.8 < falls[0] < 4.3 and 3.8 < falls[1] < 4.3 and 3.4 < falls[2] < 4.3  # 4.09, 3.99, 3.74: the last meets the mesh error
    assert errors[BDF2][0] < 5e-4 and errors[BDF2][-1] < 1e-5 and errors[BDF2][-1] < errors[BE][-1] / 50
    for scheme in (BE, BDF2):  # measured: nothing above the wall at all; below the start 0 (a round-off at most)
        assert above[scheme] <= 1e-12 and below[scheme] <= 1e-9


def test_with_steps_as_long_as_the_slab_takes_a_temperature_passes_the_wall_by_a_hundredth(slab):
    """Eight steps of 0.1 to 10 times L^2 / alpha, far too long to follow the slab: where the schemes differ in kind.

    Backward Euler stays at or below the wall temperature whatever the step. BDF2 goes above it by up to 0.97 % of the
    jump (steps of L^2 / alpha, at the insulated face): its slowest part alone is what the one-mode test measures,
    0.77 % times the 4 / pi that part has at that face.
    """
    _, system, C = slab
    own = L_SLAB**2 / ALPHA
    above = {BE: (0.0, 0.0), BDF2: (0.0, 0.0)}
    for factor in np.geomspace(0.1, 10.0, 21):
        for scheme in above:
            run = th.solve_transient(system, C, initial=T_START, duration=8 * factor * own, dt=factor * own, scheme=scheme)
            above[scheme] = max(above[scheme], (float(run.temperatures.max() - T_WALL) / (T_WALL - T_START), float(factor)))
    print(f"[measured] slab, long steps: above the wall by {above[BE][0]:.1e} (backward Euler) and {above[BDF2][0]:.2e} of the jump "
          f"(BDF2, steps of {above[BDF2][1]:.2f} L^2/alpha)")
    assert above[BE][0] <= 1e-12
    assert 0.008 < above[BDF2][0] < 0.0105  # measured 9.72e-3 with steps of L^2 / alpha


def test_the_step_control_takes_fewer_steps_on_the_slab_and_stays_below_the_wall(slab):
    """The run of ``tests/fem/test_thermal_adaptive.py``: stored 64 times to Fourier number 0.2, default tolerance."""
    mesh, system, C = slab
    t_end = 0.2 * L_SLAB**2 / ALPHA
    x = mesh.nodes[:, 0]
    found = {}
    for scheme in (BE, BDF2):
        run = th.solve_transient_adaptive(system, C, initial=T_START, duration=t_end, output_interval=t_end / 64, scheme=scheme)
        assert len(run.times) == 65 and run.stats["steps_over_tolerance"] == 0
        worst = max(float(np.abs(T - _slab_series(x, time)).max()) for time, T in zip(run.times[1:], run.temperatures[1:], strict=True))
        found[scheme] = (run.n_steps, worst / (T_WALL - T_START), run.stats["factorizations"],
                         float(run.temperatures.max() - T_WALL) / (T_WALL - T_START), float(T_START - run.temperatures.min()) / (T_WALL - T_START))
        print(f"[measured] slab, steps that adapt, {scheme}: {run.n_steps} steps, {run.stats['factorizations']} factorizations, worst error "
              f"over the stored times {found[scheme][1]:.2e}, above the wall {found[scheme][3]:.1e}, below the start {found[scheme][4]:.1e}")
    # measured: backward Euler 206 steps, 18 factorizations, error 5.09e-3; BDF2 128 steps, 21 factorizations, error 2.52e-3
    assert found[BDF2][0] < 0.7 * found[BE][0] and found[BDF2][1] < 0.6 * found[BE][1] and found[BDF2][1] < 5e-3
    assert found[BDF2][2] <= found[BE][2] + 5
    for scheme in found:  # nothing above the wall; below the start by 4e-6 of the jump (BDF2) and 2e-6 (backward Euler):
        assert found[scheme][3] <= 1e-12 and found[scheme][4] < 4e-5  # the first, very short steps on quadratic elements


# ----------------------------------------------------------------- the heat balance of every step
def test_the_heat_balance_of_every_step_closes_with_the_rate_of_the_scheme():
    """A bar with a held face, a film and a power on a history, 40 equal steps, then steps that adapt."""
    mesh = box_mesh((0.1, 0.03, 0.02), (6, 2, 1))
    mats = {1: _mat(50.0, 7850.0, 460.0)}
    ramp = {"name": "ramp", "points": [(0.0, 0.0), (300.0, 1.0), (600.0, 0.25), (2000.0, 0.25)]}
    system = th.assemble_thermal(mesh, _study([
        {"kind": "fixed_temperature", "faces": _faces(1), "temperature": 350.0},
        {"kind": "convection", "faces": _faces(2), "coefficient": 200.0, "ambient_temperature": 290.0},
        {"kind": "internal_heat", "power": 4.0, "amplitude": "ramp"}], amplitudes=[ramp]), mats)
    C = th.assemble_capacity(mesh, mats)
    worst = {}
    for name, run in (("equal steps", th.solve_transient(system, C, initial=300.0, duration=1200.0, dt=30.0, scheme=BDF2)),
                      ("steps that adapt", th.solve_transient_adaptive(system, C, initial=300.0, duration=1200.0, first_step=40.0, scheme=BDF2))):
        assert math.isnan(run.back[0]) and np.isnan(run.back[1:3]).all() and not np.isnan(run.back[3:]).any()  # two start steps
        closes = []
        for i in range(1, len(run.times)):
            time = float(run.times[i])
            closes.append(th.heat_balance(system, run.temperatures[i], capacity=C, rate=run.rate(i), time=time).relative)
            heat = th.reaction_heat(system, run.temperatures[i], capacity=C, rate=run.rate(i), time=time)
            assert np.allclose(run.reaction_heat(i), heat, rtol=1e-9, atol=1e-9 * np.abs(heat).max())
        worst[name] = max(closes)
        assert np.array_equal(run.rate(), run.final_rate) and run.rate(len(run.times) - 1) is not run.final_rate
        # the rate is the slope of the parabola through three temperatures, not the change over the step
        i = len(run.times) - 1
        dt, gap = (run.dt, run.dt) if run.steps is None else (float(run.steps[i]), float(run.back[i]))
        before = run.temperatures[int(np.argmin(np.abs(run.times - (run.times[i] - dt - gap))))]
        by_hand = th._step_rate(th._bdf2_weights(dt / gap), run.temperatures[i], run.temperatures[i - 1], before, dt)
        assert np.allclose(run.final_rate, by_hand, rtol=1e-12, atol=1e-15)
        print(f"[measured] heat balance of every step, {name}: {run.n_steps} steps, worst {worst[name]:.1e}")
    assert max(worst.values()) < BALANCE_RTOL  # measured 9.6e-13 (40 equal steps) and 7.4e-13 (91 steps that adapt)
    few = th.solve_transient(system, C, initial=300.0, duration=1200.0, dt=30.0, output_every=7, scheme=BDF2)
    assert th.heat_balance(system, few.temperatures[-1], capacity=C, rate=few.rate(), time=1200.0).relative < BALANCE_RTOL
    with pytest.raises(InputError) as missing:
        few.rate(2)
    assert missing.value.code == "rate_not_stored"


# ----------------------------------------------------------------- the step control
def test_the_step_control_needs_fewer_steps_than_backward_euler_for_one_tolerance(uniform_block):
    """The block cools over six time constants. Fewer steps and less error at each tolerance; three more factorizations.

    A tolerance ten times tighter costs BDF2 about the cube root of ten times the steps (2.15), backward Euler the
    square root (3.16).
    """
    system, C = uniform_block
    found = {}
    for scheme in (BE, BDF2):
        for tolerance in (1e-2, 1e-3, 1e-4):
            run = th.solve_transient_adaptive(system, C, initial=T_HOT, duration=6 * TAU, first_step=TAU / 10, tolerance=tolerance, scheme=scheme)
            assert run.times[-1] == pytest.approx(6 * TAU, rel=1e-14) and np.nansum(run.steps) == pytest.approx(6 * TAU, rel=1e-12)
            assert len(run.times) == run.n_steps + 1 and run.stats["steps_over_tolerance"] == 0
            _on_grid(run, 6 * TAU)
            exact = T_AIR + (T_HOT - T_AIR) * np.exp(-run.times / TAU)
            found[scheme, tolerance] = (run.n_steps, float(np.abs(run.temperatures - exact[:, None]).max() / (T_HOT - T_AIR)),
                                        run.stats["factorizations"], run.stats["rejected_steps"])
            print(f"[measured] {scheme}, tolerance {tolerance:g}: {run.n_steps} steps from {run.stats['shortest_step'] / TAU:.2e} to "
                  f"{run.stats['longest_step'] / TAU:.2e} tau, {run.stats['rejected_steps']} taken again, "
                  f"{run.stats['factorizations']} factorizations, error {found[scheme, tolerance][1]:.2e}")
            if scheme == BDF2:
                assert run.stats["scheme"] == "bdf2" and run.stats["start_steps"] == 2 and run.stats["tolerance"] == tolerance
                gaps = run.back[3:] / run.steps[3:]  # the older gap over the step: 1, or a power of two after a cut
                assert np.isnan(run.back[:3]).all() and np.all(gaps >= 1.0) and np.abs(np.log2(gaps) - np.round(np.log2(gaps))).max() < 1e-12
    for tolerance in (1e-2, 1e-3, 1e-4):
        # measured steps, backward Euler against BDF2: 40 and 23, 110 and 42, 348 and 83; errors 1.3e-2 and 5.3e-3,
        # 4.6e-3 and 1.3e-3, 1.5e-3 and 3.0e-4; factorizations 6 and 9, 7 and 10, 10 and 13
        assert found[BDF2, tolerance][0] < 0.65 * found[BE, tolerance][0]
        assert found[BDF2, tolerance][1] < 0.5 * found[BE, tolerance][1]
        assert found[BDF2, tolerance][2] <= found[BE, tolerance][2] + 4
    # measured 83 / 42 = 1.98 and 348 / 110 = 3.16
    assert 1.6 < found[BDF2, 1e-4][0] / found[BDF2, 1e-3][0] < 2.8 and 2.8 < found[BE, 1e-4][0] / found[BE, 1e-3][0] < 3.5


def test_a_short_pulse_of_power_is_not_stepped_over():
    """An insulated block gets 2 s of power in a 2000 s run: afterwards T = T0 + E / (rho c V).

    Equal steps of 20 s fall on either side of the pulse and put in nothing, with either scheme, and say so. The step
    control finds the pulse. At the default tolerance and at a tighter one it takes fewer steps than backward Euler
    does, and leaves a larger error at the end (backward Euler's errors on the way up and on the way down of this pulse
    cancel). At a tolerance of 1e-2 it takes more steps, 60 against 52: the pulse is all bends, where a BDF2 step is
    judged as a backward-Euler step is.
    """
    size, power, T0 = (0.02, 0.02, 0.02), 50.0, 300.0
    k, rho, c = 200.0, 2700.0, 900.0
    pulse = {"name": "pulse", "points": [(0.0, 0.0), (601.0, 0.0), (602.0, 1.0), (603.0, 0.0), (2000.0, 0.0)]}
    mesh = box_mesh(size, (2, 2, 2))
    mats = {1: _mat(k, rho, c)}
    system = th.assemble_thermal(mesh, _study([{"kind": "internal_heat", "power": power, "amplitude": "pulse"}], amplitudes=[pulse]), mats)
    C = th.assemble_capacity(mesh, mats)
    rise = power * 1.0 / (rho * c * np.prod(size))  # the pulse holds 50 J
    equal = th.solve_transient(system, C, initial=T0, duration=2000.0, dt=20.0, scheme=BDF2)
    assert np.abs(equal.temperatures[-1] - T0).max() < 1e-6 * rise and equal.stats["heat_input"][0]["applied"] == 0.0
    assert any("asks for 50 J" in note and "shorter time step" in note for note in equal.notes)

    found = {}
    for scheme in (BE, BDF2):
        for tolerance in (1e-2, 1e-3, 1e-4):
            run = th.solve_transient_adaptive(system, C, initial=T0, duration=2000.0, first_step=20.0, tolerance=tolerance, scheme=scheme)
            put_in = run.stats["heat_input"][0]
            after = (run.temperatures[run.times >= 603.0] - T0) / rise
            found[scheme, tolerance] = (run.n_steps, float(np.abs(run.temperatures[-1] - (T0 + rise)).max() / rise))
            print(f"[measured] pulse, {scheme}, tolerance {tolerance:g}: {run.n_steps} steps from {run.stats['shortest_step']:.3g} s to "
                  f"{run.stats['longest_step']:.3g} s, {run.stats['factorizations']} factorizations; put in {put_in['applied']:.4f} J of "
                  f"{put_in['specified']:.4f} J; rise at the end off by {found[scheme, tolerance][1]:.2e}; after the pulse between "
                  f"{after.min():.5f} and {after.max():.5f} of the rise")
            if scheme == BDF2:
                assert put_in["specified"] == pytest.approx(50.0, rel=1e-12) and not run.notes
                assert np.abs(run.temperatures[run.times <= 601.0] - T0).max() < 1e-6 * rise
                assert run.stats["shortest_step"] <= 0.25 and run.stats["longest_step"] >= 100.0
            if scheme == BDF2 and tolerance < 1e-2:
                assert put_in["applied"] == pytest.approx(50.0, rel=3e-3)  # measured 50.0128 J and 50.0041 J
                assert run.stats["shortest_step"] <= 0.1
                assert 0.995 < after.min() and after.max() < 1.005  # measured 0.99976 to 1.00046 (1e-3), 1.00009 to 1.00013 (1e-4)
    # measured, tolerances 1e-2, 1e-3, 1e-4: backward Euler 52 steps with 2.7e-2, 105 with 3.5e-4, 174 with 1.9e-5;
    # BDF2 60 steps with 2.8e-2, 72 with 4.6e-4, 87 with 1.3e-4
    assert found[BDF2, 1e-3][0] < 0.8 * found[BE, 1e-3][0] and found[BDF2, 1e-4][0] < 0.6 * found[BE, 1e-4][0]
    assert found[BDF2, 1e-2][0] <= 1.25 * found[BE, 1e-2][0]  # not fewer there: 60 against 52
    assert found[BDF2, 1e-2][1] < 0.1 and found[BDF2, 1e-3][1] < 4.6e-3 and found[BDF2, 1e-4][1] < 1.3e-3


def test_what_a_power_in_time_puts_in_is_counted_as_the_scheme_takes_it():
    """An insulated block under a ramp of power, and under one that rises and falls: the heat it holds at the end.

    Backward Euler puts in the power at the end of each step times its length, which leads a ramp by half a step. BDF2
    gives the body the power at the step ends joined by straight lines (its start steps as backward Euler), to within
    the error of the scheme, and ``stats["heat_input"]`` adds up that. A ramp makes the temperature a parabola in
    time, which BDF2 follows exactly: all its error is that of the two start steps, ``dt^2 T''``, and stays.
    """
    size, power, T0, t_end = (0.02, 0.02, 0.02), 50.0, 300.0, 2000.0
    mesh = box_mesh(size, (2, 2, 2))
    mats = {1: _mat(200.0, 2700.0, 900.0)}
    C = th.assemble_capacity(mesh, mats)
    heat_capacity = float(C.sum())
    histories = {"ramp": [(0.0, 0.0), (t_end, 1.0)], "saw": [(0.0, 0.0), (300.0, 1.0), (650.0, 0.2), (1300.0, 0.9), (t_end, 0.4)]}
    worst = 0.0
    for name, points in histories.items():
        system = th.assemble_thermal(mesh, _study([{"kind": "internal_heat", "power": power, "amplitude": "h"}],
                                                  amplitudes=[{"name": "h", "points": points}]), mats)
        history = system.terms[0].history
        for label, run in (("100 equal steps", th.solve_transient(system, C, initial=T0, duration=t_end, dt=20.0, scheme=BDF2)),
                           ("steps that adapt", th.solve_transient_adaptive(system, C, initial=T0, duration=t_end, first_step=20.0, scheme=BDF2))):
            got = float((C @ (run.temperatures[-1] - T0)).sum())  # J the body holds more than at the start
            put_in = run.stats["heat_input"][0]
            at_ends = float(np.diff(run.times) @ np.array([power * amplitude_value(history, t) for t in run.times[1:]]))
            print(f"[measured] {name}, {label} ({run.n_steps}): the body gained {got:.3f} J, counted {put_in['applied']:.3f} J "
                  f"({put_in['applied'] / got - 1:+.1e}), asked {put_in['specified']:.3f} J; the power at the step ends times their "
                  f"lengths is {at_ends:.1f} J ({at_ends / got - 1:+.1e})")
            worst = max(worst, abs(put_in["applied"] / got - 1.0))
            assert not run.notes and put_in["relative_error"] < 2e-3
            if name == "ramp":
                assert abs(at_ends / got - 1.0) > 9e-3  # backward Euler's count would be 1 % off with equal steps, 17 % with these
            if name == "ramp" and run.steps is None:
                # a backward-Euler step on the parabola a t^2 is a dt^2 too high; BDF2 adds nothing to the two start steps
                # and carries their error on as 3/2 e(n+1) - 2 e(n) + 1/2 e(n-1) = 0: e(n) = a dt^2 (5/2 - 9/2 / 3^n)
                a_dt2 = power / (2 * t_end * heat_capacity) * run.dt**2
                error = run.temperatures - (T0 + power * run.times[:, None] ** 2 / (2 * t_end * heat_capacity))
                steps = np.arange(1, run.n_steps + 1)
                assert np.abs(error[1:] / a_dt2 - (2.5 - 4.5 / 3.0**steps)[:, None]).max() < 1e-6  # measured 2e-8
    # measured: ramp -5.0e-5 (equal steps) and -1.2e-5 (steps that adapt); saw +6.1e-5 and +4.9e-4
    assert worst < 2e-3


def test_even_heating_is_followed_exactly_and_needs_no_short_steps():
    """A constant power into an insulated block: the temperature is a line in time, which both schemes follow."""
    size, power = (0.02, 0.02, 0.02), 5.0
    mesh = box_mesh(size, (2, 2, 2))
    mats = {1: _mat(200.0, 2700.0, 900.0)}
    system = th.assemble_thermal(mesh, _study([{"kind": "internal_heat", "power": power}]), mats)
    C = th.assemble_capacity(mesh, mats)
    slope = power / float(C.sum())
    equal = th.solve_transient(system, C, initial=300.0, duration=1000.0, dt=50.0, scheme=BDF2)
    assert np.abs(equal.temperatures - (300.0 + slope * equal.times[:, None])).max() < 1e-9 * slope * 1000.0
    run = th.solve_transient_adaptive(system, C, initial=300.0, duration=1000.0, first_step=10.0, scheme=BDF2)
    print(f"[measured] even heating: {run.n_steps} steps, {run.stats['rejected_steps']} taken again, {run.stats['factorizations']} factorizations")
    assert np.abs(run.temperatures - (300.0 + slope * run.times[:, None])).max() < 1e-9 * slope * 1000.0
    assert run.stats["rejected_steps"] == 0 and run.stats["longest_step"] >= 250.0 and run.n_steps <= 14  # measured 14 steps


def test_the_stored_values_limit_and_the_output_interval_hold_as_with_backward_euler(block):
    system, C = block
    run = th.solve_transient_adaptive(system, C, initial=T_HOT, duration=2 * TAU, first_step=TAU / 50, output_interval=TAU / 4, scheme=BDF2)
    assert np.allclose(run.times, TAU / 4 * np.arange(9), rtol=1e-14, atol=0.0)
    assert run.stats["longest_step"] <= TAU / 4 * (1 + 1e-12) and run.n_steps > 8
    exact = T_AIR + (T_HOT - T_AIR) * np.exp(-run.times / TAU)
    assert np.abs(run.temperatures - exact[:, None]).max() < 2e-3 * (T_HOT - T_AIR)
    assert th.heat_balance(system, run.temperatures[-1], capacity=C, rate=run.final_rate).relative < BALANCE_RTOL
    with pytest.raises(InputError) as full:
        th.solve_transient_adaptive(system, C, initial=T_HOT, duration=2 * TAU, first_step=TAU / 50, scheme=BDF2,
                                    max_stored_values=10 * system.n)
    assert full.value.code == "too_many_stored_times"
    for bad in ({"tolerance": 0.0}, {"tolerance": 1.0}, {"first_step": -1.0}, {"output_interval": 0.0}, {"duration": 0.0}):
        with pytest.raises(InputError):
            th.solve_transient_adaptive(system, C, initial=T_HOT, **{"duration": TAU, "scheme": BDF2, **bad})


def test_start_time_places_a_run_on_the_load_histories():
    """A run that starts at 500 s on a history is the run from 0 on the same history moved 500 s earlier."""
    mesh = box_mesh((0.1, 0.03, 0.02), (6, 2, 1))
    mats = {1: _mat(50.0, 7850.0, 460.0)}
    points = [(0.0, 0.0), (700.0, 0.0), (800.0, 1.0), (1100.0, 0.25), (3000.0, 0.25)]

    def system(shift):
        history = {"name": "h", "points": [(time - shift, factor) for time, factor in points]}
        return th.assemble_thermal(mesh, _study([
            {"kind": "fixed_temperature", "faces": _faces(1), "temperature": 350.0},
            {"kind": "convection", "faces": _faces(2), "coefficient": 200.0, "ambient_temperature": 290.0},
            {"kind": "internal_heat", "power": 4.0, "amplitude": "h"}], amplitudes=[history]), mats)

    C = th.assemble_capacity(mesh, mats)
    for solve, how in ((th.solve_transient, {"dt": 25.0}), (th.solve_transient_adaptive, {"first_step": 25.0})):
        late = solve(system(0.0), C, initial=300.0, duration=800.0, start_time=500.0, scheme=BDF2, **how)
        moved = solve(system(500.0), C, initial=300.0, duration=800.0, scheme=BDF2, **how)
        assert late.times[0] == 500.0 and np.allclose(late.times - 500.0, moved.times, rtol=0.0, atol=1e-9)
        assert np.allclose(late.temperatures, moved.temperatures, rtol=1e-12, atol=0.0) and late.n_steps == moved.n_steps
        assert late.stats["heat_input"][0]["specified"] == pytest.approx(moved.stats["heat_input"][0]["specified"], rel=1e-12)
        put_in = late.stats["heat_input"][0]  # the power came on inside the run: 4 W times 50 s + 187.5 s + 50 s
        assert put_in["specified"] == pytest.approx(1150.0, rel=1e-12) and put_in["applied"] == pytest.approx(1150.0, rel=1e-3)  # measured 1150.00 J
        print(f"[measured] run from 500 s, {how}: {late.n_steps} steps, put in {put_in['applied']:.2f} J of 1150 J")
        i = len(late.times) - 1
        assert th.heat_balance(system(0.0), late.temperatures[i], capacity=C, rate=late.rate(i), time=float(late.times[i])).relative < BALANCE_RTOL


def test_a_solve_that_is_given_is_used_and_can_stop_the_run(uniform_block):
    """The study runner hands in its own linear solve, which is also where a run is cancelled."""
    system, C = uniform_block
    calls = []

    def solve(matrix, rhs):
        calls.append(matrix.shape[0])
        return th.default_solve(matrix, rhs)

    own = th.solve_transient(system, C, initial=T_HOT, duration=TAU, dt=TAU / 8, scheme=BDF2)
    given = th.solve_transient(system, C, initial=T_HOT, duration=TAU, dt=TAU / 8, scheme=BDF2, solve=solve)
    assert len(calls) == 8 and np.allclose(given.temperatures, own.temperatures, rtol=1e-12, atol=0.0)
    calls.clear()
    given = th.solve_transient_adaptive(system, C, initial=T_HOT, duration=TAU, first_step=TAU / 8, scheme=BDF2, solve=solve)
    own = th.solve_transient_adaptive(system, C, initial=T_HOT, duration=TAU, first_step=TAU / 8, scheme=BDF2)
    assert len(calls) >= given.n_steps and np.allclose(given.temperatures, own.temperatures, rtol=1e-12, atol=0.0)

    class Stop(Exception):
        pass

    def stopping(matrix, rhs):
        if len(calls) >= 5:
            raise Stop
        return solve(matrix, rhs)

    for run in (lambda: th.solve_transient(system, C, initial=T_HOT, duration=TAU, dt=TAU / 8, scheme=BDF2, solve=stopping),
                lambda: th.solve_transient_adaptive(system, C, initial=T_HOT, duration=TAU, first_step=TAU / 8, scheme=BDF2, solve=stopping)):
        calls.clear()
        with pytest.raises(Stop):
            run()
        assert len(calls) == 5


# ----------------------------------------------------------------- radiation: Newton inside a step
def test_radiative_cooling_by_newton_inside_a_step():
    """Radiation to a 0 K ambient from a lumped block: 1/T^3 = 1/T0^3 + 3 eps sigma A t / (rho c V).

    Equal steps: the error at the end falls by four per halving with BDF2, by two with backward Euler, for the same
    number of Newton iterations. Steps that adapt: half the steps of backward Euler for a third of its error.
    """
    a, rho, c, eps, T0 = 0.01, 8960.0, 385.0, 0.9, 900.0
    mesh = box_mesh((a, a, a), (1, 1, 1))
    beta = 3 * eps * th.STEFAN_BOLTZMANN * 6 * a * a / (rho * c * a**3)

    def radiating(conductivity):
        mats = {1: _mat(conductivity, rho, c)}
        system = th.assemble_thermal(mesh, _study([
            {"kind": "radiation", "faces": ALL_FACES, "emissivity": eps, "ambient_temperature": 0.0}]), mats)
        return system, th.assemble_capacity(mesh, mats, lumped=True)

    system, C = radiating(K_UNIFORM)  # uniform to 6e-7 (the Biot number of the radiation at the start)
    t_end = 120.0  # the block cools from 900 K to 639 K
    exact = (T0**-3 + beta * t_end) ** (-1.0 / 3.0)
    errors, newton = {}, {}
    for scheme in (BE, BDF2):
        runs = [th.solve_transient(system, C, initial=T0, duration=t_end, dt=t_end / n, scheme=scheme) for n in (10, 20, 40, 80)]
        errors[scheme] = np.array([np.abs(run.temperatures[-1] - exact).max() / (T0 - exact) for run in runs])
        newton[scheme] = [run.stats["newton_iterations"] for run in runs]
        print(f"[measured] radiation, {scheme}: errors {', '.join(f'{e:.3e}' for e in errors[scheme])}, they fall by "
              f"{', '.join(f'{f:.2f}' for f in errors[scheme][:-1] / errors[scheme][1:])}; Newton iterations {newton[scheme]}")
    # measured: backward Euler 3.578e-2, 1.840e-2, 9.336e-3, 4.704e-3 (falls by 1.94, 1.97, 1.98); BDF2 8.615e-3, 2.295e-3,
    # 6.048e-4, 1.565e-4 (falls by 3.75, 3.79, 3.87, on its way to 4); Newton iterations 40, 71, 121, 240 and 40, 67, 121, 240
    falls = errors[BDF2][:-1] / errors[BDF2][1:]
    assert np.all((falls > 3.6) & (falls < 4.2)) and falls[2] > falls[0] and np.all(errors[BE][:-1] / errors[BE][1:] < 2.05)
    assert errors[BDF2][-1] < 2e-4 and errors[BDF2][-1] < errors[BE][-1] / 20 and newton[BDF2][-1] <= newton[BE][-1]

    system, C = radiating(400.0)  # copper, as in tests/fem/test_thermal_adaptive.py; the heat balances are read on this one
    run = th.solve_transient(system, C, initial=T0, duration=600.0, dt=30.0, scheme=BDF2)
    closes = max(th.heat_balance(system, run.temperatures[i], capacity=C, rate=run.rate(i)).relative for i in range(1, 21))
    print(f"[measured] radiation, 20 equal steps: worst heat balance of a step {closes:.1e}")
    assert closes < BALANCE_RTOL  # measured 6e-12
    found = {}
    for scheme in (BE, BDF2):
        run = th.solve_transient_adaptive(system, C, initial=T0, duration=6000.0, first_step=60.0, scheme=scheme)
        curve = (T0**-3 + beta * run.times) ** (-1.0 / 3.0)
        found[scheme] = (run.n_steps, float(np.abs(run.temperatures - curve[:, None]).max() / (T0 - curve[-1])), run.stats["newton_iterations"])
        balance = max(th.heat_balance(system, run.temperatures[i], capacity=C, rate=run.rate(i)).relative for i in range(1, len(run.times)))
        print(f"[measured] radiation, steps that adapt, {scheme}: {run.n_steps} steps, {found[scheme][2]} Newton iterations, error "
              f"{found[scheme][1]:.2e}, worst heat balance of a step {balance:.1e}")
        assert balance < BALANCE_RTOL and run.stats["factorizations"] == 0 and run.stats["steps_over_tolerance"] == 0
    # measured: backward Euler 132 steps, 457 iterations, 3.8e-3; BDF2 63 steps, 273 iterations, 1.2e-3
    assert found[BDF2][0] < 0.6 * found[BE][0] and found[BDF2][2] < 0.7 * found[BE][2] and found[BDF2][1] < 0.5 * found[BE][1]
    assert found[BDF2][1] < 4e-3


# ----------------------------------------------------------------- what the module says of radiation
def test_radiation_is_to_one_ambient_per_face_set_with_a_scalar_view_factor_and_no_exchange():
    """The words of the module docstring, and that the solver does what they say."""
    words = " ".join(th.__doc__.split())
    assert "no view factors" not in words
    assert "to one ambient temperature" in words and "a scalar view factor" in words and "no exchange between surfaces" in words.lower()
    a = 0.01
    mesh = box_mesh((a, a, a), (1, 1, 1))
    mats = {1: _mat(400.0, 8960.0, 385.0)}
    T = 500.0 + 300.0 * mesh.nodes[:, 0] / a  # 500 K at the face x = 0, 800 K at x = a

    def leaving(conditions):
        system = th.assemble_thermal(mesh, _study(conditions), mats)
        return [surface.residual(system.n, T) for surface in system.radiation_surfaces()]

    plain = {"kind": "radiation", "faces": _faces(1), "emissivity": 0.8, "ambient_temperature": 300.0}
    # a view factor of 0.5 is a lower emissivity, 1 / ((1 - e) / e + 1 / F), and nothing else
    (lowered,) = leaving([{**plain, "view_factor": 0.5}])
    (same,) = leaving([{**plain, "emissivity": 1.0 / (0.2 / 0.8 + 1.0 / 0.5)}])
    (full,) = leaving([plain])
    assert np.allclose(lowered, same, rtol=1e-13, atol=0.0) and lowered.sum() == pytest.approx(full.sum() * (1.0 / 2.25) / 0.8, rel=1e-12)
    assert full.sum() == pytest.approx(0.8 * th.STEFAN_BOLTZMANN * (500.0**4 - 300.0**4) * a * a, rel=1e-12)  # one ambient, the whole face
    # two faces that look at each other, each with its own ambient: what one gives off does not depend on the other
    both = leaving([plain, {"kind": "radiation", "faces": _faces(2), "emissivity": 0.6, "ambient_temperature": 400.0}])
    assert np.array_equal(both[0], full)
    assert both[1].sum() == pytest.approx(0.6 * th.STEFAN_BOLTZMANN * (800.0**4 - 400.0**4) * a * a, rel=1e-12)
