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
from fea.fem.loads import amplitude_integral, amplitude_value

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


def _block_with_a_power(points, conductivity=None, power=0.5):
    """The block in air with an internal power on a load history; also the rise P / (h A) the power heads for."""
    mesh = box_mesh((A, A, A), (2, 2, 2))
    mats = {1: _mat(K_UNIFORM if conductivity is None else conductivity, RHO_CU, C_CU)}
    system = th.assemble_thermal(mesh, _study([
        {"kind": "convection", "faces": ALL_FACES, "coefficient": H_FILM, "ambient_temperature": T_AIR},
        {"kind": "internal_heat", "power": power, "amplitude": "h"}], amplitudes=[{"name": "h", "points": points}]), mats)
    return system, th.assemble_capacity(mesh, mats), power / (H_FILM * 6 * A * A)


def test_a_jump_of_a_power_is_passed_by_a_hundredth_on_a_time_level_and_two_between_levels():
    """A block at rest in air gets a power from one instant on: it should rise to Ta + P / (h A) and stay below.

    Backward Euler stays below the end value. With the jump on a time level BDF2 starts again there, so it passes the
    end value as after a sudden start: by 0.77 % of the rise (z = 2.4 time constants per step). With the jump between
    two time levels it is a BDF2 step that meets it, wherever between them it falls: 2.2 % (z = 3.6, in the third
    step that has the power).
    """
    highest = {(scheme, where): (-math.inf, 0.0) for scheme in (BE, BDF2) for where in (0.0, 0.25, 0.75)}
    for z in np.geomspace(0.3, 30.0, 41):
        dt = z * TAU
        for where in (0.0, 0.25, 0.75):  # the jump after 4 steps, and that far into the fifth
            at = (4 + where) * dt
            system, C, rise = _block_with_a_power([(0.0, 0.0), (at, 0.0), (at, 1.0), (40 * dt, 1.0)])
            for scheme in (BE, BDF2):
                run = th.solve_transient(system, C, initial=T_AIR, duration=16 * dt, dt=dt, scheme=scheme)
                assert np.abs(run.temperatures[:5] - T_AIR).max() < 1e-7 * rise or scheme == BE  # at rest; measured 4.7e-9, round-off as above
                highest[scheme, where] = max(highest[scheme, where], (float((run.temperatures.max() - T_AIR) / rise - 1.0), float(z)))
                if scheme == BDF2:  # the scheme starts again after a jump on a time level, and only there
                    assert run.stats["restarts"] == (1 if where == 0.0 else 0)
                    assert np.isnan(run.back[5:7]).all() == (where == 0.0) and not np.isnan(run.back[7:]).any()
    for (scheme, where), (value, z) in highest.items():
        print(f"[measured] highest (T - Ta) / rise - 1, {scheme}, the jump {where:g} of a step after a time level: {value:.5f} at z = {z:.2f}")
    for where in (0.0, 0.25, 0.75):
        assert highest[BE, where][0] < 1e-6  # measured 1.4e-7: the middle of a heated block is that much warmer than Ta + P / (h A)
    assert 0.0070 < highest[BDF2, 0.0][0] < 0.0078  # measured 0.00766 at z = 2.38 on this grid of z; by hand 0.00768
    for where in (0.25, 0.75):
        assert 0.020 < highest[BDF2, where][0] < 0.0225  # measured 0.02201 at z = 3.78 on this grid of z; by hand 0.02205


def _heated_then_off(time, off):
    """(T - Ta) / rise of the block with the power on from t = 0 and off from ``off``, at times in time constants."""
    time = np.asarray(time, dtype=np.float64)
    up = 1.0 - np.exp(-np.minimum(time, off))
    return np.where(time <= off, up, up * np.exp(-(time - off)))


def test_across_a_jump_of_a_power_on_a_time_level_the_error_still_falls_by_four():
    """The block is heated from t = 0 and the power is switched off at 4 tau; read there and at 8 tau, closed form.

    BDF2 takes the power from before the jump in the step that ends on it and starts again after it: the error falls by
    four per halving at the jump and at the end. Before that was built it fell by two (2.03 at the finest steps here),
    with 1.46e-4 at the end where it is 3.9e-7 now. Backward Euler falls by two.

    With the jump between two time levels (at 8 tau / 3, a third or two thirds into a step) the order is first with
    both schemes: the body gets the new power as if the jump fell halfway between the two levels, which leaves
    ``(1/2 - where) dt / tau exp(-(t_end - t_jump) / tau)`` of the rise at the end, ``where`` being how far into its
    step the power goes off.
    """
    counts = (16, 32, 64, 128, 256, 512)
    system, C, rise = _block_with_a_power([(0.0, 1.0), (4 * TAU, 1.0), (4 * TAU, 0.0), (100 * TAU, 0.0)])
    falls = {}
    for scheme in (BE, BDF2):
        at_end, at_jump = [], []
        for n in counts:
            run = th.solve_transient(system, C, initial=T_AIR, duration=8 * TAU, dt=8 * TAU / n, scheme=scheme)
            error = np.abs((run.temperatures.mean(axis=1) - T_AIR) / rise - _heated_then_off(run.times / TAU, 4.0))
            at_end.append(float(error[-1]))
            at_jump.append(float(error[n // 2]))
        falls[scheme] = (np.array(at_end[:-1]) / np.array(at_end[1:]), np.array(at_jump[:-1]) / np.array(at_jump[1:]), at_end, at_jump)
        print(f"[measured] power off at 4 tau, a time level, {scheme}: errors at the end {', '.join(f'{e:.3e}' for e in at_end)} (fall by "
              f"{', '.join(f'{f:.2f}' for f in falls[scheme][0])}); at the jump {', '.join(f'{e:.3e}' for e in at_jump)} (fall by "
              f"{', '.join(f'{f:.2f}' for f in falls[scheme][1])})")
    # measured, BDF2: at the end 9.205e-4, 2.238e-4, 3.985e-5, 7.882e-6, 1.695e-6, 3.913e-7 (falls by 4.11, 5.62, 5.06, 4.65,
    # 4.33, coming down to 4); at the jump 9.545e-4 ... 4.124e-7 (4.11, 5.61, 5.07, 4.58, 4.32). Backward Euler: at the
    # end 6.510e-3 ... 2.633e-4 (1.74, 1.88, 1.94, 1.97, 1.99); at the jump 3.540e-1 ... 1.596e-2 (1.69 ... 1.97)
    for which in (0, 1):
        assert np.all((falls[BDF2][which] > 3.9) & (falls[BDF2][which] < 5.8)) and falls[BDF2][which][-1] < 4.5
        assert np.all((falls[BE][which] > 1.6) & (falls[BE][which] < 2.05))
    assert falls[BDF2][2][-1] < 6e-7 and falls[BDF2][3][-1] < 6e-7 and falls[BE][2][-1] > 2e-4

    off = 8.0 / 3.0  # between two time levels of every run: a third into a step, or two thirds
    system, C, rise = _block_with_a_power([(0.0, 1.0), (off * TAU, 1.0), (off * TAU, 0.0), (100 * TAU, 0.0)])
    for n, where in ((512, 2.0 / 3.0), (1024, 1.0 / 3.0), (2048, 2.0 / 3.0)):
        run = th.solve_transient(system, C, initial=T_AIR, duration=8 * TAU, dt=8 * TAU / n, scheme=BDF2)
        assert run.stats["restarts"] == 0
        error = float((run.temperatures[-1].mean() - T_AIR) / rise - _heated_then_off(8.0, off))
        # the power is taken off halfway between the two levels, not where - 1/2 of a step later: that much heating is missing
        first_order = -(where - 0.5) * (8.0 / n) * math.exp(-(8.0 - off))
        print(f"[measured] power off at 8 tau / 3, between two time levels, bdf2, {n} steps: error at the end {error:+.3e}, "
              f"half a step of the jump would leave {first_order:+.3e}")
        # measured -1.381e-5 against -1.257e-5, +5.980e-6 against +6.286e-6, -3.196e-6 against -3.143e-6: off by 9.8 %, 4.9 %
        # and 1.7 %, which is the second-order part that is left
        assert error == pytest.approx(first_order, rel=0.2 * 512 / n)
    assert abs(error) > 5 * falls[BDF2][2][-1]  # with four times the steps, still far above the jump on a time level


def test_the_step_that_ends_on_a_jump_of_a_power_adds_no_more_than_the_others():
    """Steps that adapt: the block is heated from t = 0 and the power is switched off at 3 tau, or at 4.5 tau, of 6 tau.

    Both are step ends. BDF2 takes the power from before the jump in the step that ends on it, so that step adds what
    any other adds, and starts again after it. (Before that was built the step that ended on the jump took the power
    from after it against a rate made of temperatures from before: it added 3.2 to 6.0 times the tolerance, and the
    worst error of the run sat at the jump.) What a step adds is read against the closed form, over the tolerance times
    the largest change so far.
    """
    for off in (3.0, 4.5):
        system, C, rise = _block_with_a_power([(0.0, 1.0), (off * TAU, 1.0), (off * TAU, 0.0), (100 * TAU, 0.0)])
        for tolerance in (1e-2, 1e-3, 1e-4):
            run = th.solve_transient_adaptive(system, C, initial=T_AIR, duration=6 * TAU, first_step=TAU / 10, tolerance=tolerance, scheme=BDF2)
            theta = (run.temperatures.mean(axis=1) - T_AIR) / rise
            error = theta - _heated_then_off(run.times / TAU, off)
            grown = np.maximum.accumulate(np.maximum(np.abs(theta), run.stats["scale_floor"] / rise))
            added = np.abs(np.diff(error)) / (tolerance * grown[1:])
            k = int(np.argmin(np.abs(run.times - off * TAU)))
            assert run.times[k] == pytest.approx(off * TAU, rel=1e-12) and run.jump_at[k] == off * TAU and run.stats["restarts"] == 1
            assert np.isnan(run.back[k + 1:k + 3]).all() and not np.isnan(run.back[k]) and np.isnan(run.jump_at[np.arange(len(run.times)) != k]).all()
            _on_grid(run, 6 * TAU)
            print(f"[measured] power off at {off:g} tau, tolerance {tolerance:g}: {run.n_steps} steps, {run.stats['factorizations']} "
                  f"factorizations; the step that ends on the jump ({run.steps[k] / TAU:.4f} tau) added {added[k - 1]:.2f} of the tolerance, "
                  f"the most any step added {added.max():.2f} (at {run.times[1 + int(np.argmax(added))] / TAU:.4f} tau); worst error "
                  f"{np.abs(error).max() / tolerance:.2f} tolerances, at the end {abs(error[-1]) / tolerance:.2f}")
            # measured, off at 3 tau: 0.04, 0.08, 0.10 of the tolerance at the jump, at most 0.73, 0.48, 0.64 anywhere; off at
            # 4.5 tau: 0.02, 0.02, 0.08 and 0.73, 0.48, 0.65. One tolerance is what a step may add.
            assert added[k - 1] < 0.3 and added.max() < 1.0
            # the heat balance of the step that ended on the jump closes with the power from before it, not after
            before = th.heat_balance(run.system_at(system, k), run.temperatures[k], capacity=C, rate=run.rate(k))
            after = th.heat_balance(system, run.temperatures[k], capacity=C, rate=run.rate(k), time=float(run.times[k]))
            print(f"[measured]    heat balance of that step: {before.relative:.1e} with the power from before the jump, {after.relative:.2f} with the one after")
            assert before.relative < 2e-7 and after.relative > 0.5  # measured 1.9e-8 at worst (round-off of so conducting a block) and 1.01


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


def test_a_corner_between_three_hot_walls_passes_them_by_more_than_one_part_alone():
    """A slab, a plate and a cube at T0 with one, two and three faces held at Tw from t = 0, in eight steps of 2 to 3
    time constants of their slowest part: the highest temperature of each, over Tw - T0.

    One decaying part passes its end value by 0.77 % at worst (the one-mode test). A temperature is a sum of parts. At
    the corner away from the held faces the slowest part is 4 / pi of the jump for each direction that has a held face,
    so that corner goes further: 0.97 %, 1.19 % and 1.40 % of the jump above the wall temperature. (The slowest part
    alone would give 0.98 %, 1.24 % and 1.59 %; the faster parts take some of it back.) Backward Euler: nothing.
    """
    above = {}
    for held, cells in (((1,), (24, 1, 1)), ((1, 3), (8, 8, 1)), ((1, 3, 5), (6, 6, 6))):
        size = tuple(L_SLAB if n > 1 else 0.01 for n in cells)
        mesh = box_mesh(size, cells)
        mats = {1: _mat(K_SLAB, RHO_SLAB, C_SLAB)}
        system = th.assemble_thermal(mesh, _study([{"kind": "fixed_temperature", "faces": _faces(*held), "temperature": T_WALL}]), mats)
        C = th.assemble_capacity(mesh, mats)
        slowest = L_SLAB**2 / (len(held) * (math.pi / 2) ** 2 * ALPHA)  # s: the time constant of the slowest part
        worst = (0.0, 0.0, -1)
        for z in np.linspace(2.0, 3.0, 11):
            run = th.solve_transient(system, C, initial=T_START, duration=8 * z * slowest, dt=z * slowest, scheme=BDF2)
            node = int(np.argmax(run.temperatures.max(axis=0)))
            worst = max(worst, (float(run.temperatures.max() - T_WALL) / (T_WALL - T_START), float(z), node))
            euler = th.solve_transient(system, C, initial=T_START, duration=8 * z * slowest, dt=z * slowest)
            assert euler.temperatures.max() <= T_WALL + 1e-10  # measured: nothing above the wall
        above[len(held)] = worst[0]
        far = [L_SLAB if n > 1 else None for n in cells]  # the corner away from the held faces
        assert all(want is None or abs(have - want) < 1e-12 for have, want in zip(mesh.nodes[worst[2]], far, strict=True))
        print(f"[measured] {len(held)} face(s) held hot, {mesh.n_nodes} nodes: BDF2 goes {worst[0]:.5f} of the jump above the wall "
              f"(steps of {worst[1]:.1f} time constants of the slowest part); that part alone {0.00768 * (4 / math.pi) ** len(held):.5f}")
    # measured 0.00973 (z = 2.4), 0.01194 (z = 2.5), 0.01403 (z = 2.5)
    assert 0.0090 < above[1] < 0.0105 and 0.0110 < above[2] < 0.0128 and 0.0130 < above[3] < 0.0150
    assert all(above[d] < 0.00768 * (4 / math.pi) ** d for d in above)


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
    """A bar with a held face, a film and a power on a history, 40 equal steps, then steps that adapt.

    Once with a power that bends, once with one that also jumps at 600 s, which is a time level of both runs: the
    step that ends there took the power from before the jump, and ``system_at`` gives the system as each step took it.
    """
    mesh = box_mesh((0.1, 0.03, 0.02), (6, 2, 1))
    mats = {1: _mat(50.0, 7850.0, 460.0)}
    histories = {"bends": [(0.0, 0.0), (300.0, 1.0), (600.0, 0.25), (2000.0, 0.25)],
                 "bends and jumps": [(0.0, 0.0), (300.0, 1.0), (600.0, 1.0), (600.0, 0.25), (2000.0, 0.25)]}
    C = th.assemble_capacity(mesh, mats)
    worst = {}
    for history, points in histories.items():
        system = th.assemble_thermal(mesh, _study([
            {"kind": "fixed_temperature", "faces": _faces(1), "temperature": 350.0},
            {"kind": "convection", "faces": _faces(2), "coefficient": 200.0, "ambient_temperature": 290.0},
            {"kind": "internal_heat", "power": 4.0, "amplitude": "ramp"}], amplitudes=[{"name": "ramp", "points": points}]), mats)
        for name, run in (("equal steps", th.solve_transient(system, C, initial=300.0, duration=1200.0, dt=30.0, scheme=BDF2)),
                          ("steps that adapt", th.solve_transient_adaptive(system, C, initial=300.0, duration=1200.0, first_step=40.0, scheme=BDF2))):
            euler = np.isnan(run.back[1:])  # the steps that were backward Euler: the two of the start, and two after a jump
            at_jump = int(np.argmin(np.abs(run.times - 600.0)))
            assert run.times[at_jump] == 600.0 and math.isnan(run.back[0]) and euler[:2].all()
            if history == "bends":
                assert not euler[2:].any() and np.isnan(run.jump_at).all() and run.stats["restarts"] == 0
            else:
                assert np.flatnonzero(euler).tolist() == [0, 1, at_jump, at_jump + 1] and run.stats["restarts"] == 1
                assert run.jump_at[at_jump] == 600.0 and np.isnan(np.delete(run.jump_at, at_jump)).all()
                taken = run.system_at(system, at_jump).terms[2].f.sum(), system.at_time(600.0).terms[2].f.sum()
                assert taken == (pytest.approx(4.0, rel=1e-12), pytest.approx(1.0, rel=1e-12))  # W: before the jump, after it
                # what a result step of that time carries, so that its powers can be worked out from the study later
                assert run.jump_meta(at_jump) == {th.POWERS_BEFORE_JUMP: 600.0} == {"powers_before_jump_at": 600.0}
                assert all(run.jump_meta(i) == {} for i in range(len(run.times)) if i != at_jump)
                history_of_power = system.terms[2].history
                assert th.history_factor(history_of_power, 600.0, before_jump=True) == 1.0 and th.history_factor(history_of_power, 600.0) == 0.25
                assert th.history_factor(history_of_power, 450.0, before_jump=True) == th.history_factor(history_of_power, 450.0) == 1.0
            if history == "bends":
                assert all(run.jump_meta(i) == {} for i in range(len(run.times)))
            closes = []
            for i in range(1, len(run.times)):
                now = run.system_at(system, i)
                closes.append(th.heat_balance(now, run.temperatures[i], capacity=C, rate=run.rate(i)).relative)
                heat = th.reaction_heat(now, run.temperatures[i], capacity=C, rate=run.rate(i))
                assert np.allclose(run.reaction_heat(i), heat, rtol=1e-9, atol=1e-9 * np.abs(heat).max())
            worst[history, name] = max(closes)
            assert np.array_equal(run.rate(), run.final_rate) and run.rate(len(run.times) - 1) is not run.final_rate
            # the rate is the slope of the parabola through three temperatures, not the change over the step
            i = len(run.times) - 1
            dt, gap = (run.dt, run.dt) if run.steps is None else (float(run.steps[i]), float(run.back[i]))
            before = run.temperatures[int(np.argmin(np.abs(run.times - (run.times[i] - dt - gap))))]
            by_hand = th._step_rate(th._bdf2_weights(dt / gap), run.temperatures[i], run.temperatures[i - 1], before, dt)
            assert np.allclose(run.final_rate, by_hand, rtol=1e-12, atol=1e-15)
            print(f"[measured] heat balance of every step, a power that {history}, {name}: {run.n_steps} steps, worst {worst[history, name]:.1e}")
            if history == "bends and jumps":  # read after the jump instead, the balance of that one step is off by the jump
                off = th.heat_balance(system, run.temperatures[at_jump], capacity=C, rate=run.rate(at_jump), time=600.0).relative
                print(f"[measured]    with the power after the jump the balance of the step that ended on it is off by {off:.2f}")
                assert off > 0.3  # measured 0.56 in both runs
    # measured, a power that bends: 9.6e-13 (40 equal steps) and 7.4e-13 (91 steps that adapt); one that bends and jumps:
    # 1.0e-12 and 9.6e-13 (90 steps)
    assert max(worst.values()) < BALANCE_RTOL
    few = th.solve_transient(system, C, initial=300.0, duration=1200.0, dt=30.0, output_every=7, scheme=BDF2)
    assert th.heat_balance(few.system_at(system), few.temperatures[-1], capacity=C, rate=few.rate()).relative < BALANCE_RTOL
    with pytest.raises(InputError) as missing:
        few.rate(2)
    assert missing.value.code == "rate_not_stored"
    # a run that ends on the jump: its last step took the power from before it, and so does the balance of the end
    ends = th.solve_transient(system, C, initial=300.0, duration=600.0, dt=30.0, output_every=7, scheme=BDF2)
    assert ends.jump_at[-1] == 600.0 and ends.stats["restarts"] == 0 and ends.jump_meta() == {th.POWERS_BEFORE_JUMP: 600.0}
    assert th.solve_transient(system, C, initial=300.0, duration=600.0, dt=30.0).jump_meta() == {}  # backward Euler: after the jump
    assert th.heat_balance(ends.system_at(system), ends.temperatures[-1], capacity=C, rate=ends.rate()).relative < BALANCE_RTOL
    assert ends.stats["heat_input"][0]["specified"] == pytest.approx(4.0 * (150.0 + 300.0), rel=1e-12)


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
    cancel). At a tolerance of 1e-2 it takes more steps, 61 against 52: the pulse is all bends, where a BDF2 step is
    judged as a backward-Euler step is. What is asserted of the end is the sum of what the steps added, with signs.
    The most any one step adds is 0.67, 1.11 and 0.47 of the allowance at the three tolerances (1.74, 1.11 and 1.30
    before a step with a bend in it was charged by where the bend lies): the 1.11 is the step over the peak, where the
    rise before the peak hides half of the fall after it from the change of the rate that the step is judged by.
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
            # what each step added to the heat of the block, over the tolerance times the largest rise so far
            held = np.array([float((C @ (T - T0)).sum()) for T in run.temperatures]) / float(C.sum())
            exact = np.array([amplitude_integral(system.terms[0].history, 0.0, time) if time > 0.0 else 0.0 for time in run.times]) * rise
            grown = np.maximum.accumulate(np.maximum(np.abs(held), run.stats["scale_floor"]))
            most = float((np.abs(np.diff(held - exact)) / (tolerance * grown[1:])).max())
            print(f"[measured] pulse, {scheme}, tolerance {tolerance:g}: {run.n_steps} steps from {run.stats['shortest_step']:.3g} s to "
                  f"{run.stats['longest_step']:.3g} s, {run.stats['factorizations']} factorizations; put in {put_in['applied']:.4f} J of "
                  f"{put_in['specified']:.4f} J; rise at the end off by {found[scheme, tolerance][1]:.2e}; after the pulse between "
                  f"{after.min():.5f} and {after.max():.5f} of the rise; the most a step added {most:.2f} of the allowance")
            if scheme == BDF2:
                assert put_in["specified"] == pytest.approx(50.0, rel=1e-12) and not run.notes
                assert np.abs(run.temperatures[run.times <= 601.0] - T0).max() < 1e-6 * rise
                assert run.stats["shortest_step"] <= 0.25 and run.stats["longest_step"] >= 100.0
            if scheme == BDF2:  # the count is what the block gained (the count test holds that to 3e-9 of the asked heat)
                gained = float((C @ (run.temperatures[-1] - T0)).sum())
                assert put_in["applied"] == pytest.approx(gained, rel=1e-8)
            if scheme == BDF2:
                assert most < 1.25  # measured 0.67, 1.11, 0.47: one allowance is what a step may add (the 1.11: see above)
            if scheme == BDF2 and tolerance < 1e-2:
                # measured 49.9670 J and 50.0042 J: 6.6e-4 and 8.4e-5 off
                assert put_in["applied"] == pytest.approx(50.0, rel=9e-4 if tolerance == 1e-3 else 1.2e-4)
                assert run.stats["shortest_step"] <= 0.1
                assert 0.9989 < after.min() and after.max() < 1.0003  # measured 0.99921 to 0.99934 (1e-3), 1.00004 to 1.00008 (1e-4)
    # measured, tolerances 1e-2, 1e-3, 1e-4: backward Euler 52 steps with 2.66e-2, 105 with 3.52e-4, 174 with 1.85e-5;
    # BDF2 61 steps with 1.02e-2, 74 with 6.59e-4, 88 with 8.44e-5. (Before a step with a bend in it was charged by where
    # the bend lies: 60 with 2.84e-2, 72 with 4.58e-4, 87 with 1.29e-4. The middle one is larger now: it is a sum with
    # signs, and the step into the pulse adds less than it did, so less of what the way down adds is taken off.)
    assert found[BDF2, 1e-3][0] < 0.8 * found[BE, 1e-3][0] and found[BDF2, 1e-4][0] < 0.6 * found[BE, 1e-4][0]
    assert found[BDF2, 1e-2][0] <= 1.25 * found[BE, 1e-2][0]  # not fewer there: 61 against 52
    assert found[BDF2, 1e-2][1] < 1.5e-2 and found[BDF2, 1e-3][1] < 9e-4 and found[BDF2, 1e-4][1] < 1.2e-4


@pytest.mark.parametrize("ratio", [1.0, 0.5, 0.25, 2.0, 1.0 / 32.0])
def test_what_a_step_adds_across_a_jump_or_the_start_of_a_ramp_by_hand(ratio):
    """One BDF2 step of a body that only stores heat, by hand: what the step control charges a step with a bend in it.

    The body warms at ``s`` K/s until the power changes, ``late`` of the step after its start: it jumps (the rate
    becomes ``s + J``), or it starts to ramp (the rate grows by ``R`` K/s each second). The older temperatures are
    exact. What the step adds, over its length times the change of its mean rate from the step before, is the two
    shares of ``_bend_share``, and the function gives the larger.
    """
    dt, s, J, R = 0.7, 0.3, 1.9, 2.3
    gap = dt / ratio
    a0, a1, a2 = th._bdf2_weights(ratio)
    T_now, T_before = 5.0, 5.0 - s * gap
    for late in (0.0, 0.1, ratio / (1.0 + 2.0 * ratio), 1.0 / 3.0, 0.5, 0.8, 0.999):
        u = late * (1.0 + 2.0 * ratio)
        # the step takes the rate of its end for all of its length
        T_new = (dt * (s + J) - a1 * T_now - a2 * T_before) / a0
        exact = T_now + s * late * dt + (s + J) * (1.0 - late) * dt
        jump = abs(T_new - exact) / (dt * abs((T_new - T_now) / dt - s))
        assert jump == pytest.approx(abs(u - ratio) / (1.0 + ratio), abs=1e-12)
        T_new = (dt * (s + R * (1.0 - late) * dt) - a1 * T_now - a2 * T_before) / a0
        exact = T_now + s * dt + 0.5 * R * ((1.0 - late) * dt) ** 2
        ramp = abs(T_new - exact) / (dt * abs((T_new - T_now) / dt - s))
        assert ramp == pytest.approx((1.0 + u) / (2.0 * (1.0 + ratio)), abs=1e-9)
        assert th._bend_share(ratio, late) == pytest.approx(max(jump, ramp), abs=1e-9)
    assert th._bend_share(ratio, 0.0) == pytest.approx(max(ratio, 0.5) / (1.0 + ratio), rel=1e-15)
    assert th._bend_share(ratio, 1.0) == pytest.approx(1.0, rel=1e-15)  # at the end: all of the change, for both


def test_no_step_adds_more_than_it_may_across_a_jump_or_a_bend_that_is_no_step_end():
    """Steps that adapt on an insulated block: a power that comes on, is on for 7.3 s, or ramps for 10 s and jumps off,
    at twelve times between 300 and 1700 s that no step ends on (the step ends are multiples of 2000 s / 2^k).

    What each step added to the heat of the block, against the integral of the history, over the tolerance times the
    largest rise so far: at most the tolerance. Before a step with a bend in it was charged by where the bend lies
    (``_bend_share``) the worst over these runs was 6.7 to 76 tolerances: a step that has a jump late in it takes the
    new power nearly a whole step too early, and its rate shows little of that.
    """
    times = np.sort(np.random.default_rng(5).uniform(300.0, 1700.0, 12))
    histories = {
        "comes on": lambda t: [(0.0, 0.0), (t, 0.0), (t, 1.0), (2000.0, 1.0)],
        "on for 7.3 s": lambda t: [(0.0, 0.0), (t, 0.0), (t, 1.0), (t + 7.3, 1.0), (t + 7.3, 0.0), (2000.0, 0.0)],
        "ramps for 10 s and jumps off": lambda t: [(0.0, 0.0), (t - 10.0, 0.0), (t, 1.0), (t, 0.0), (2000.0, 0.0)],
    }
    worst = {}
    for name, points in histories.items():
        for tolerance in (1e-2, 1e-3):
            most, steps, away = [], [], []
            for at in times:
                system, C = _insulated_block(points(float(at)))
                run = th.solve_transient_adaptive(system, C, initial=300.0, duration=2000.0, first_step=20.0, tolerance=tolerance, scheme=BDF2)
                assert run.stats["restarts"] == 0 and run.stats["steps_over_tolerance"] == 0
                held = np.array([float((C @ (T - 300.0)).sum()) for T in run.temperatures])  # J
                asked = 50.0 * np.array([amplitude_integral(system.terms[0].history, 0.0, time) if time > 0.0 else 0.0 for time in run.times])
                grown = np.maximum.accumulate(np.maximum(np.abs(held), run.stats["scale_floor"] * float(C.sum())))
                most.append(float((np.abs(np.diff(held - asked)) / (tolerance * grown[1:])).max()))
                steps.append(run.n_steps)
                away.append(abs(held[-1] - asked[-1]) / asked[-1])
            worst[name, tolerance] = max(most)
            print(f"[measured] a power that {name}, tolerance {tolerance:g}: the most a step added {max(most):.2f} of the allowance "
                  f"(mean of the runs {np.mean(most):.2f}); {np.mean(steps):.1f} steps; heat at the end off by {max(away):.2e} at worst")
    # measured: 0.53 and 0.69 (comes on, 41 and 52 steps), 0.94 and 0.96 (on for 7.3 s, 60 and 78 steps), 1.00 and 0.95
    # (ramps and jumps off, 54 and 69 steps). With the rule before: 11.4 and 17.7 (38 and 47 steps), 6.7 and 48.5 (54
    # and 72 steps), 6.8 and 75.5 (2658 and 7845 steps: that history got no floor of the scale then, see the next test)
    assert max(worst.values()) < 1.05  # one allowance is what a step may add


def test_a_history_that_falls_back_from_its_peak_in_a_jump_still_gives_the_scale_a_floor():
    """50 W that ramp up from 500 s to 510 s and are gone at 510 s, into an insulated block at rest until then.

    The floor of the error scale is what the power at its largest gives the block in one first step, or all the heat of
    the history where that is less: here the 5 s of full power that the ramp holds. The BDF2 run takes the largest
    over the points of the history themselves. (Read at the times of the points, which at a jump gives the side after
    it, the peak of this history counts as nothing: the floor was 1.8e-11 K, and the run took 1087 steps at a tolerance
    of 1e-2, 1024 of them of 0.49 s while the block was at rest, against 70 at 2e-2. The backward-Euler run still reads
    it so: its steps for such a history are a matter of their own, since they change what the default gives.)
    """
    system, C = _insulated_block([(0.0, 0.0), (500.0, 0.0), (510.0, 1.0), (510.0, 0.0), (2000.0, 0.0)])
    by_hand = float(np.abs(system.terms[0].f_full).sum()) * 5.0 / float(C.sum())  # K: the sizes of the nodal powers, 5 s
    for tolerance, most in ((2e-2, 60), (1e-2, 66)):
        run = th.solve_transient_adaptive(system, C, initial=300.0, duration=2000.0, first_step=20.0, tolerance=tolerance, scheme=BDF2)
        at_rest = int(np.sum(run.times[1:] <= 500.0))
        print(f"[measured] up to 510 s and off, tolerance {tolerance:g}: floor {run.stats['scale_floor']:.4g} K, {run.n_steps} steps, "
              f"{at_rest} of them in the 500 s at rest, shortest {run.stats['shortest_step']:.3g} s")
        # 18.0 K; the 250 J of the ramp are 12.9 K of this block, and the sizes of the nodal powers add up to more than the
        # power. Off by 1e-12: the round-off of K T of a block at a uniform 300 K counts as a power too (1.8e-11 K)
        assert run.stats["scale_floor"] == pytest.approx(by_hand, rel=1e-10) and by_hand > 12.8
        assert run.n_steps <= most and at_rest <= 12 and run.stats["steps_over_tolerance"] == 0  # measured 49 and 55 steps, 10 at rest
    euler = th.solve_transient_adaptive(system, C, initial=300.0, duration=2000.0, first_step=20.0, tolerance=2e-2)
    assert euler.stats["scale_floor"] < 1e-9  # as it was before BDF2 was added (1.8e-11 K)


def _insulated_block(points, power=50.0):
    """A block that loses no heat, with an internal power on a load history: what it gains is what the steps put in."""
    mesh = box_mesh((0.02, 0.02, 0.02), (2, 2, 2))
    mats = {1: _mat(200.0, 2700.0, 900.0)}
    system = th.assemble_thermal(mesh, _study([{"kind": "internal_heat", "power": power, "amplitude": "h"}],
                                              amplitudes=[{"name": "h", "points": points}]), mats)
    return system, th.assemble_capacity(mesh, mats)


def test_what_a_power_in_time_puts_in_is_counted_as_the_scheme_takes_it():
    """An insulated block under powers that ramp, bend, pulse and jump: the heat it holds at the end is the count.

    Backward Euler puts in the power at the end of each step times its length, which leads a ramp by half a step. A
    BDF2 step does not, and ``stats["heat_input"]`` counts what the body gets with the recursion of the scheme, on the
    factor of the power alone: exact for a body that loses no heat, for long steps and short, equal or not. (A count of
    the power at the step ends joined by straight lines, which was here first, was off from the gained heat by up to
    5.6 % of the asked heat on these cases.) A ramp makes the temperature a parabola in time, which BDF2 follows
    exactly: all its error is that of the two start steps, ``dt^2 T''``, and stays.
    """
    power, T0, t_end = 50.0, 300.0, 2000.0
    histories = {
        "ramp": [(0.0, 0.0), (t_end, 1.0)],
        "saw": [(0.0, 0.0), (300.0, 1.0), (650.0, 0.2), (1300.0, 0.9), (t_end, 0.4)],
        "pulse of 2 s": [(0.0, 0.0), (601.0, 0.0), (602.0, 1.0), (603.0, 0.0), (t_end, 0.0)],
        "on for 1 s": [(0.0, 0.0), (1000.0, 0.0), (1000.0, 1.0), (1001.0, 1.0), (1001.0, 0.0), (t_end, 0.0)],
        "on from 1937.5 s": [(0.0, 0.0), (1937.5, 0.0), (1937.5, 1.0), (t_end, 1.0)],
        "up to 510 s and off": [(0.0, 0.0), (500.0, 0.0), (510.0, 1.0), (510.0, 0.0), (t_end, 0.0)],
    }
    worst, away = 0.0, {}
    for name, points in histories.items():
        system, C = _insulated_block(points, power)
        heat_capacity = float(C.sum())
        history = system.terms[0].history
        runs = [("100 equal steps", th.solve_transient, {"dt": 20.0}), ("32 equal steps", th.solve_transient, {"dt": 62.5})]
        runs += [(f"steps that adapt, tolerance {tolerance:g}", th.solve_transient_adaptive, {"first_step": 20.0, "tolerance": tolerance})
                 for tolerance in (5e-2, 1e-2, 1e-3)]
        for label, solve, how in runs:
            run = solve(system, C, initial=T0, duration=t_end, scheme=BDF2, **how)
            got = float((C @ (run.temperatures[-1] - T0)).sum())  # J the body holds more than at the start
            put_in = run.stats["heat_input"][0]
            at_ends = float(np.diff(run.times) @ np.array([power * amplitude_value(history, t) for t in run.times[1:]]))
            off = abs(put_in["applied"] - got) / put_in["specified"]
            away[name, label] = got / put_in["specified"] - 1.0
            print(f"[measured] {name}, {label} ({run.n_steps}): the body gained {got:.4f} J, counted {put_in['applied']:.4f} J (off by "
                  f"{off:.1e} of the asked heat), asked {put_in['specified']:.4f} J ({away[name, label]:+.2e}); the power at the step "
                  f"ends times their lengths is {at_ends:.1f} J")
            worst = max(worst, off)
            # the note is written when the body got more than HISTORY_ENERGY_WARN away from what was asked, and only then
            size = max(abs(got), abs(put_in["specified"]))
            assert any("asks for" in note for note in run.notes) == (abs(got - put_in["specified"]) / size > th.HISTORY_ENERGY_WARN)
            if name == "ramp":
                assert abs(at_ends / got - 1.0) > 9e-3  # backward Euler's count would be 1 % off with 100 equal steps, 17 % with steps that adapt
            if name == "ramp" and label == "100 equal steps":
                # a backward-Euler step on the parabola a t^2 is a dt^2 too high; BDF2 adds nothing to the two start steps
                # and carries their error on as 3/2 e(n+1) - 2 e(n) + 1/2 e(n-1) = 0: e(n) = a dt^2 (5/2 - 9/2 / 3^n)
                a_dt2 = power / (2 * t_end * heat_capacity) * run.dt**2
                error = run.temperatures - (T0 + power * run.times[:, None] ** 2 / (2 * t_end * heat_capacity))
                steps = np.arange(1, run.n_steps + 1)
                assert np.abs(error[1:] / a_dt2 - (2.5 - 4.5 / 3.0**steps)[:, None]).max() < 1e-6  # measured 2e-8
    # measured: the count is off from the gained heat by 2.9e-10 of the asked heat at worst (where nothing was put in and
    # the round-off of 300 K temperatures is all there is), 1e-11 or less in most runs
    assert worst < 3e-9
    # What the body got against what was asked, measured. Ramp: +2.50e-4 (100 equal steps) and +2.44e-3 (32), which is
    # the error of the start steps by the closed form above, 5/2 (dt / t_end)^2; +4.27e-5 at the default tolerance.
    # Saw: +1.22e-3 (100 equal steps), -6.38e-4 (default tolerance). The pulse and the second of power are missed by
    # equal steps (-1) and found by steps that adapt: the pulse to +3.0e-2, +1.02e-2 and -6.59e-4 at the tolerances 5e-2,
    # 1e-2 and 1e-3, the second of power to +9.0e-3, +9.7e-4 and +9.5e-4 (it goes off between two step ends; 0.047 J are
    # 0.7 of what one step may add at 1e-3). The power from 1937.5 s on is exact where that is a time level (32 equal
    # steps, and steps that adapt: 1.3e-12 and 3.8e-12) and +12.2 % with 100 equal steps, which have it between two
    # levels. Up to 510 s and off: +8.9 %, +1.53 % and +0.17 % at the three tolerances
    assert away["ramp", "100 equal steps"] == pytest.approx(2.5 / 100**2, rel=1e-6) and away["ramp", "32 equal steps"] == pytest.approx(2.5 / 32**2, rel=1e-6)
    assert abs(away["ramp", "steps that adapt, tolerance 0.001"]) < 1e-4 and abs(away["saw", "100 equal steps"]) < 2e-3
    assert abs(away["pulse of 2 s", "steps that adapt, tolerance 0.001"]) < 9e-4 and abs(away["on for 1 s", "steps that adapt, tolerance 0.001"]) < 1.4e-3
    assert abs(away["pulse of 2 s", "steps that adapt, tolerance 0.01"]) < 1.5e-2 and abs(away["on for 1 s", "steps that adapt, tolerance 0.01"]) < 1.5e-3
    assert away["pulse of 2 s", "100 equal steps"] == pytest.approx(-1.0, abs=1e-9)
    assert abs(away["on from 1937.5 s", "32 equal steps"]) < 1e-11 and abs(away["on from 1937.5 s", "steps that adapt, tolerance 0.001"]) < 2e-11
    assert away["on from 1937.5 s", "100 equal steps"] == pytest.approx(0.122, abs=0.002)
    assert abs(away["up to 510 s and off", "steps that adapt, tolerance 0.01"]) < 0.02 and abs(away["up to 510 s and off", "steps that adapt, tolerance 0.001"]) < 3e-3


def test_a_few_long_steps_are_counted_as_what_they_put_in():
    """Five watts up to 100 s and down to a fifth at 240 s into an insulated block, in 4, 6, 8, 12 and 24 equal steps.

    The count is the heat the block gained in every row, as backward Euler's is. With 8 steps the block got 700.8 J
    for the 670 J asked: 4.4 % of the larger of the two, which is under the 5 % of the note, so there is none. (The
    count of the power at the step ends joined by straight lines said 707.1 J, 5.3 %, and wrote the note.)
    """
    points = [(0.0, 0.0), (100.0, 1.0), (240.0, 0.2)]
    system, C = _insulated_block(points, power=5.0)
    for n in (4, 6, 8, 12, 24):
        for scheme in (BE, BDF2):
            run = th.solve_transient(system, C, initial=300.0, duration=240.0, dt=240.0 / n, scheme=scheme)
            got = float((C @ (run.temperatures[-1] - 300.0)).sum())
            put_in = run.stats["heat_input"][0]
            print(f"[measured] {n} steps, {scheme}: gained {got:.3f} J, counted {put_in['applied']:.3f} J, asked {put_in['specified']:.1f} J, "
                  f"relative_error {put_in['relative_error']:.4f}, note {bool(run.notes)}")
            assert put_in["specified"] == pytest.approx(670.0, rel=1e-12)
            assert put_in["applied"] == pytest.approx(got, rel=1e-9)  # measured 3e-12 at worst, either scheme
            assert put_in["relative_error"] == pytest.approx(abs(got - 670.0) / max(got, 670.0), rel=1e-6)
            assert bool(run.notes) == (put_in["relative_error"] > th.HISTORY_ENERGY_WARN)
    # measured, BDF2: 748.57 J (4 steps, note), 723.39 J (6, note), 700.82 J (8, 0.044, no note), 687.15 J (12), 674.29 J (24);
    # backward Euler: 668.57, 674.29, 677.14, 680.00, 675.00 J, no note
    eight = th.solve_transient(system, C, initial=300.0, duration=240.0, dt=30.0, scheme=BDF2)
    assert eight.stats["heat_input"][0]["applied"] == pytest.approx(700.82, abs=0.01) and not eight.notes
    four = th.solve_transient(system, C, initial=300.0, duration=240.0, dt=60.0, scheme=BDF2)
    assert four.stats["heat_input"][0]["applied"] == pytest.approx(748.57, abs=0.01)
    assert any("put in 748.6 J" in note and "asks for 670 J" in note and "shorter time step" in note for note in four.notes)


def test_a_jump_between_two_time_levels_reaches_the_body_as_if_it_fell_halfway():
    """An insulated block, the power on from 12 steps and ``where`` of a step into the run of 60 equal steps.

    With the jump on a time level (``where`` 0) the block gains what was asked, to round-off. Between two levels it
    gains ``(where - 1/2)`` of a step of the power more: BDF2 has the jump halfway, backward Euler at the level before
    (``where`` of a step more).
    """
    power, dt = 50.0, 20.0
    for where in (0.0, 0.1, 0.3, 0.5, 0.8):
        at = (12 + where) * dt
        system, C = _insulated_block([(0.0, 0.0), (at, 0.0), (at, 1.0), (4000.0, 1.0)], power)
        more = {}
        for scheme in (BE, BDF2):
            run = th.solve_transient(system, C, initial=300.0, duration=60 * dt, dt=dt, scheme=scheme)
            got = float((C @ (run.temperatures[-1] - 300.0)).sum())
            put_in = run.stats["heat_input"][0]
            more[scheme] = (got - put_in["specified"]) / (power * dt)
            assert put_in["applied"] == pytest.approx(got, rel=1e-10) and put_in["specified"] == pytest.approx(power * (60 * dt - at), rel=1e-12)
        print(f"[measured] the jump {where:g} of a step after a time level: the block gained {more[BDF2]:+.6f} of a step of the power more "
              f"than asked with BDF2, {more[BE]:+.6f} with backward Euler")
        assert more[BDF2] == pytest.approx(0.0 if where == 0.0 else where - 0.5, abs=1e-8)  # measured to 1e-10
        assert more[BE] == pytest.approx(1.0 if where == 0.0 else where, abs=1e-8)  # on a level it takes the power one step early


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
        assert put_in["specified"] == pytest.approx(1150.0, rel=1e-12)
        # what the steps put in, by the recursion of the scheme. Measured: 1149.99976 J with the 32 equal steps (2.1e-7
        # off: the bends are on time levels) and 1151.6155 J with the 88 steps that adapt (1.4e-3 off)
        assert put_in["applied"] == pytest.approx(1150.0, rel=2e-6 if "dt" in how else 2e-3)
        print(f"[measured] run from 500 s, {how}: {late.n_steps} steps, put in {put_in['applied']:.5f} J of 1150 J")
        i = len(late.times) - 1
        assert th.heat_balance(late.system_at(system(0.0), i), late.temperatures[i], capacity=C, rate=late.rate(i)).relative < BALANCE_RTOL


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
