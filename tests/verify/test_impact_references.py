"""Impact references in ``fea.verify.analytic``: each closed form against an independent derivation.

The independent side is a small numerical solve written here (a one-dimensional bar model with a penalty
contact, an ODE of the Hertz spring, an event simulation of a bouncing body, a Coulomb friction integration,
a time integration of Taylor's rod, Lamb's integral along a damped axis) or an identity the closed form
must obey (momentum, energy, symmetry, a limit).
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.verify import analytic as an

G = an.STANDARD_GRAVITY


# ------------------------------------------------------------------------------------ independent bar model
def _bars_fe(Z1, T1, v1, Z2, T2, v2, *, n=400, t_end=None, wall=False, probes=()):
    """Two bars of 2-node elements with lumped mass, central differences and a penalty spring between them.

    Unit wave speed in each bar (length = transit time T, mass per length = stiffness = impedance Z). With
    ``wall`` bar 2 is left out and the penalty spring ties the front end of bar 1 to a fixed point.
    Returns mean speeds, vibration energies, the time the force ends, and snapshots at the probe times.
    """
    t_end = t_end or 6.0 * max(T1, T2)
    h1, h2 = T1 / n, T2 / n
    k1, k2 = Z1 / h1, Z2 / h2
    kp = k1 if wall else min(k1, k2)
    dt = 0.4 * math.sqrt(min(Z1 * h1, Z2 * h2) / (kp + max(k1, k2)))
    ma = np.full(n + 1, Z1 * h1)
    mb = np.full(n + 1, Z2 * h2)
    ma[[0, -1]] *= 0.5
    mb[[0, -1]] *= 0.5
    ua, ub = np.zeros(n + 1), np.zeros(n + 1)
    va, vb = np.full(n + 1, float(v1)), np.full(n + 1, float(v2))
    scale = Z1 * v1 if wall else Z1 * Z2 * (v1 - v2) / (Z1 + Z2)
    impulse = last_force = 0.0
    snaps = {}
    for i in range(int(t_end / dt)):
        fa, fb = np.zeros(n + 1), np.zeros(n + 1)
        ea = k1 * np.diff(ua)
        fa[:-1] += ea
        fa[1:] -= ea
        if not wall:
            eb = k2 * np.diff(ub)
            fb[:-1] += eb
            fb[1:] -= eb
        pen = ua[-1] - (0.0 if wall else ub[0])
        fc = kp * pen if pen > 0 else 0.0
        fa[-1] -= fc
        fb[0] += fc
        va += dt * fa / ma
        ua += dt * va
        if not wall:
            vb += dt * fb / mb
            ub += dt * vb
        now = (i + 1) * dt
        impulse += fc * dt
        if fc > 1e-3 * scale:
            last_force = now
        for p in probes:
            if p not in snaps and now >= p:
                snaps[p] = {"t": now, "ua": ua.copy(), "va": va.copy(), "ub": ub.copy(), "vb": vb.copy(), "force": fc, "dt": dt}
    m1, m2 = Z1 * T1, Z2 * T2
    V1, V2 = float(np.sum(ma * va) / m1), float(np.sum(mb * vb) / m2)
    e1 = 0.5 * float(np.sum(ma * va * va)) + 0.5 * k1 * float(np.sum(np.diff(ua) ** 2))
    e2 = 0.5 * float(np.sum(mb * vb * vb)) + 0.5 * k2 * float(np.sum(np.diff(ub) ** 2))
    return {"V1": V1, "V2": V2, "vib1": e1 - 0.5 * m1 * V1 * V1, "vib2": e2 - 0.5 * m2 * V2 * V2,
            "force_end": last_force, "impulse": impulse, "snaps": snaps}


def _unit_bars(Z1, T1, v1, Z2, T2, v2):
    """The reference for bars of unit modulus and density: length = transit time, area = impedance."""
    return an.bar_bar_impact(T1, T2, 1.0, 1.0, v1, speed_2=v2, area=Z1, area_2=Z2)


# ------------------------------------------------------------------------------------ bar on a rigid wall
def test_bar_wall_values_are_the_wave_results():
    L, E, rho, v, A = 0.5, 210e9, 7850.0, 2.0, 1e-4
    ref = an.bar_wall_impact(L, E, rho, v, area=A)
    c = math.sqrt(E / rho)
    assert ref["wave_speed"] == pytest.approx(c, rel=1e-14)
    assert ref["contact_time"] == pytest.approx(2 * L / c, rel=1e-14)
    assert ref["wall_force"] == pytest.approx(rho * c * v * A, rel=1e-14)
    assert ref["contact_stress"] == pytest.approx(-rho * c * v, rel=1e-14)
    assert ref["rebound_speed"] == v and ref["restitution"] == 1.0
    # the wall's impulse turns the momentum round: force x contact time = 2 m v
    assert ref["wall_force"] * ref["contact_time"] == pytest.approx(2 * rho * A * L * v, rel=1e-13)
    assert ref["impulse"] == pytest.approx(2 * rho * A * L * v, rel=1e-14)
    # at t = L/c the bar is at rest and uniformly strained: the strain energy is the whole kinetic energy
    strain_energy = 0.5 * ref["contact_stress"] ** 2 / E * A * L
    assert strain_energy == pytest.approx(0.5 * rho * A * L * v * v, rel=1e-13)
    assert ref["peak_strain_energy"] == pytest.approx(strain_energy, rel=1e-13)
    assert ref["max_shortening"] == pytest.approx(v * L / c, rel=1e-14)
    assert ref["peak_strain"] == pytest.approx(-ref["contact_stress"] / E, rel=1e-13)


def test_bar_wall_stress_history_at_a_point():
    L, E, rho, v = 0.5, 70e9, 2700.0, 3.0
    ref = an.bar_wall_impact(L, E, rho, v)
    c, sigma = ref["wave_speed"], ref["contact_stress"]
    for x in (0.0, 0.1, 0.25, 0.4):
        arrive, leave = x / c, (2 * L - x) / c
        eps = 1e-9 * L / c
        t = np.array([arrive - eps, arrive + eps, 0.5 * (arrive + leave), leave - eps, leave + eps, 3 * L / c])
        assert ref["stress"](x, t) == pytest.approx([0.0, sigma, sigma, sigma, 0.0, 0.0])
        # the pulse at a point lasts 2 (L - x) / c
        fine = np.linspace(0.0, 2.5 * L / c, 200001)
        loaded = np.count_nonzero(ref["stress"](x, fine)) * (fine[1] - fine[0])
        assert loaded == pytest.approx(2 * (L - x) / c, rel=1e-4)
        assert ref["velocity"](x, t) == pytest.approx([-v, 0.0, 0.0, 0.0, v, v])
    assert ref["stress"](L, np.linspace(0, 3 * L / c, 50)) == pytest.approx(0.0)  # the free end carries no stress


def test_bar_wall_fields_obey_momentum_and_kinematics():
    L, E, rho, v, A = 0.3, 110e9, 4500.0, 1.5, 2e-4
    ref = an.bar_wall_impact(L, E, rho, v, area=A)
    T = ref["transit_time"]
    x = (np.arange(4000) + 0.5) * L / 4000
    tt = np.linspace(0.0, 3 * T, 30001)
    force = ref["force"](tt)
    for t in (0.3 * T, T, 1.6 * T, 2.4 * T):
        momentum = rho * A * L * float(np.mean(ref["velocity"](x, t)))
        given = float(np.trapezoid(np.where(tt <= t, force, 0.0), tt))
        assert momentum == pytest.approx(-rho * A * L * v + given, abs=2e-3 * rho * A * L * v)
        # strain = du/dx, and the displacement is the time integral of the velocity
        strain = np.gradient(ref["displacement"](x, t), x)
        inside = np.abs(x - (t if t < T else 2 * T - t) * L / T) > 0.01 * L  # away from the front
        assert strain[inside] == pytest.approx(ref["stress"](x, t)[inside] / E, abs=1e-9)
    times = np.linspace(0, 3 * T, 60001)
    travelled = np.trapezoid(ref["velocity"](0.7 * L, times), times)
    assert ref["displacement"](0.7 * L, 3 * T) == pytest.approx(travelled, abs=1e-4 * v * T)
    assert ref["displacement"](0.0, tt[tt <= 2 * T]) == pytest.approx(0.0, abs=1e-18)  # the struck end stays on the wall


def test_bar_wall_against_an_independent_bar_model():
    ref = an.bar_wall_impact(1.0, 1.0, 1.0, 1.0)  # unit bar: c = 1, stress 1, contact time 2
    fe = _bars_fe(1.0, 1.0, 1.0, 1.0, 1.0, 0.0, n=400, t_end=3.0, wall=True, probes=(0.5, 1.0, 1.5, 2.6))
    assert fe["V1"] == pytest.approx(-ref["rebound_speed"], abs=0.01)  # the model's +x points at the wall
    assert fe["force_end"] == pytest.approx(ref["contact_time"], abs=0.03)
    assert fe["impulse"] == pytest.approx(ref["impulse"], rel=0.01)
    assert fe["vib1"] < 0.01 * ref["kinetic_energy"]
    xs = np.linspace(0, 1, 401)  # model nodes from the free end to the wall
    mid = 1.0 - 0.5 * (xs[1:] + xs[:-1])  # distance of each element from the wall
    for p, snap in fe["snaps"].items():
        got = np.diff(snap["ua"]) / (xs[1] - xs[0])  # strain = stress in a unit bar
        want = ref["stress"](mid, snap["t"])
        assert np.mean(np.abs(got - want)) < 0.05, p  # the model rings behind a step front


def test_bar_wall_yield_speed_and_note():
    ref = an.bar_wall_impact(0.2, 210e9, 7850.0, 2.0, yield_strength=250e6)
    assert ref["yield_speed"] == pytest.approx(250e6 / math.sqrt(210e9 * 7850.0), rel=1e-13)
    assert ref.notes == ()
    fast = an.bar_wall_impact(0.2, 210e9, 7850.0, 1.01 * ref["yield_speed"], yield_strength=250e6)
    assert len(fast.notes) == 1 and "yield" in fast.notes[0]
    assert "yield_speed" not in an.bar_wall_impact(0.2, 210e9, 7850.0, 2.0).values


# ------------------------------------------------------------------------------------ two bars end on
def test_two_bars_first_interface_state():
    ref = an.bar_bar_impact(0.3, 0.5, 210e9, 7850.0, 4.0, speed_2=-1.0, area=2e-4, modulus_2=70e9, density_2=2700.0, area_2=3e-4)
    z1 = math.sqrt(210e9 * 7850.0) * 2e-4
    z2 = math.sqrt(70e9 * 2700.0) * 3e-4
    assert ref["impedance_1"] == pytest.approx(z1, rel=1e-14) and ref["impedance_2"] == pytest.approx(z2, rel=1e-14)
    assert ref["interface_speed"] == pytest.approx((z1 * 4.0 - z2 * 1.0) / (z1 + z2), rel=1e-13)
    assert ref["contact_force"] == pytest.approx(z1 * z2 * 5.0 / (z1 + z2), rel=1e-13)
    assert ref["contact_stress_1"] == pytest.approx(-ref["contact_force"] / 2e-4, rel=1e-14)
    assert ref["contact_stress_2"] == pytest.approx(-ref["contact_force"] / 3e-4, rel=1e-14)
    # each bar's own jump condition: stress = -rho c (change of particle speed)
    assert ref["contact_stress_1"] == pytest.approx(-math.sqrt(210e9 * 7850.0) * (4.0 - ref["interface_speed"]), rel=1e-12)
    assert ref["contact_stress_2"] == pytest.approx(-math.sqrt(70e9 * 2700.0) * (ref["interface_speed"] + 1.0), rel=1e-12)


def test_equal_bars_exchange_their_speeds():
    L, E, rho = 0.4, 210e9, 7850.0
    ref = an.bar_bar_impact(L, L, E, rho, 3.0, speed_2=0.5)
    assert ref["final_speed_1"] == pytest.approx(0.5, abs=1e-12)
    assert ref["final_speed_2"] == pytest.approx(3.0, abs=1e-12)
    assert ref["contact_time"] == pytest.approx(2 * L / math.sqrt(E / rho), rel=1e-12)
    assert ref["restitution"] == pytest.approx(1.0, abs=1e-12)
    assert ref["vibration_energy_1"] == 0.0 and ref["vibration_energy_2"] == 0.0
    assert ref["contacts"] == 1.0


@pytest.mark.parametrize(("short", "long"), [(0.2, 0.5), (0.1, 0.9), (0.3, 0.31)])
def test_same_section_bars_of_unequal_length_saint_venant(short, long):
    E, rho, A, v1, v2 = 70e9, 2700.0, 1e-4, 5.0, 1.0
    c = math.sqrt(E / rho)
    m_short = rho * A * short
    for first_is_short in (True, False):
        l1, l2 = (short, long) if first_is_short else (long, short)
        ref = an.bar_bar_impact(l1, l2, E, rho, v1, speed_2=v2, area=A)
        # the shorter bar leaves with the other's first speed; momentum gives the longer bar's mean speed
        if first_is_short:
            assert ref["final_speed_1"] == pytest.approx(v2, abs=1e-12)
            assert ref["final_speed_2"] == pytest.approx(v2 + short / long * (v1 - v2), rel=1e-12)
            vib_short, vib_long = ref["vibration_energy_1"], ref["vibration_energy_2"]
        else:
            assert ref["final_speed_2"] == pytest.approx(v1, abs=1e-12)
            assert ref["final_speed_1"] == pytest.approx(v1 - short / long * (v1 - v2), rel=1e-12)
            vib_short, vib_long = ref["vibration_energy_2"], ref["vibration_energy_1"]
        assert ref["restitution"] == pytest.approx(short / long, rel=1e-12)
        assert vib_short == 0.0
        assert vib_long == pytest.approx(0.5 * m_short * (v1 - v2) ** 2 * (1 - short / long), rel=1e-11)
        assert ref["contact_time"] == pytest.approx(2 * short / c, rel=1e-12)
        # equal impedances: the ends stay together without force until the longer bar's wave is back
        assert ref["separation_time"] == pytest.approx(2 * long / c, rel=1e-12)


@pytest.mark.parametrize(("z1", "z2"), [(3.0, 1.0), (1.0, 7.5), (0.2, 0.9)])
def test_equal_transit_times_part_like_rigid_elastic_bodies(z1, z2):
    T, v1, v2 = 1.3, 2.0, -0.4
    ref = _unit_bars(z1, T, v1, z2, T, v2)
    m1, m2 = z1 * T, z2 * T
    assert ref["final_speed_1"] == pytest.approx(((m1 - m2) * v1 + 2 * m2 * v2) / (m1 + m2), abs=1e-12)
    assert ref["final_speed_2"] == pytest.approx(((m2 - m1) * v2 + 2 * m1 * v1) / (m1 + m2), abs=1e-12)
    assert ref["restitution"] == pytest.approx(1.0, abs=1e-12)
    assert ref["vibration_energy_1"] == 0.0 and ref["vibration_energy_2"] == 0.0
    assert ref["contact_time"] == pytest.approx(2 * T, rel=1e-12)


def test_stiff_short_bar_on_a_soft_long_bar_unloads_in_steps():
    # impedance 4:1, transit times 1:6: the force falls by (Z1 - Z2)/(Z1 + Z2) = 0.6 every 2 T1 until 2 T2 = 12
    ref = _unit_bars(4.0, 1.0, 1.0, 1.0, 6.0, 0.0)
    times = np.arange(6) * 2.0 + 1.0
    assert ref["force"](times) == pytest.approx(0.8 * 0.6 ** np.arange(6), rel=1e-12)
    assert ref["contact_time"] == pytest.approx(12.0, rel=1e-12)
    assert ref["force"](12.5) == 0.0
    # each round trip of bar 1's wave multiplies its speed by 0.6
    assert ref["final_speed_1"] == pytest.approx(0.6**6, rel=1e-12)
    assert ref["final_speed_2"] == pytest.approx(4.0 * (1 - 0.6**6) / 6.0, rel=1e-12)  # momentum
    assert ref["vibration_energy_1"] == 0.0
    assert ref["vibration_energy_2"] > 0.0


def test_a_very_stiff_heavy_second_bar_is_a_rigid_wall():
    L, E, rho, v, A = 0.5, 210e9, 7850.0, 2.0, 1e-4
    wall = an.bar_wall_impact(L, E, rho, v, area=A)
    bars = an.bar_bar_impact(L, 10 * L, E, rho, v, area=A, area_2=1e9 * A)
    assert bars["contact_force"] == pytest.approx(wall["wall_force"], rel=2e-9)
    assert bars["contact_time"] == pytest.approx(wall["contact_time"], rel=1e-12)
    assert bars["final_speed_1"] == pytest.approx(-wall["rebound_speed"], rel=1e-8)
    assert bars["impulse"] == pytest.approx(wall["impulse"], rel=1e-8)
    assert abs(bars["final_speed_2"]) < 1e-8 * v
    T = wall["transit_time"]
    s = np.array([0.1, 0.5, 0.9]) * L
    for t in np.array([0.3, 0.8, 1.4, 1.95, 2.5]) * T:
        assert bars["stress_1"](s, t) == pytest.approx(wall["stress"](s, t), rel=1e-8, abs=1e-6)
        assert bars["velocity_1"](s, t) == pytest.approx(-wall["velocity"](s, t), abs=1e-8 * v)


def test_two_bars_conserve_momentum_and_energy_and_never_gain_speed():
    rng = np.random.default_rng(11)
    for i in range(300):
        z1, t1 = 10 ** rng.uniform(-1.3, 1.3), 10 ** rng.uniform(-1.0, 1.0)
        if i % 5 == 0:  # ratios of small whole numbers, where waves of both bars arrive together
            z1, t1 = float(rng.integers(1, 9)) / float(rng.integers(1, 9)), float(rng.integers(1, 9)) / float(rng.integers(1, 9))
        v1, v2 = rng.uniform(0.2, 2.0), rng.uniform(-1.0, 0.1)
        ref = _unit_bars(z1, t1, v1, 1.0, 1.0, v2)
        m1, m2 = z1 * t1, 1.0
        assert m1 * ref["final_speed_1"] + m2 * ref["final_speed_2"] == pytest.approx(m1 * v1 + m2 * v2, rel=1e-12, abs=1e-12)
        total = ref["kinetic_energy_final"] + ref["vibration_energy_1"] + ref["vibration_energy_2"]
        assert total == pytest.approx(ref["kinetic_energy"], rel=1e-12)
        assert ref["vibration_energy_1"] >= 0.0 and ref["vibration_energy_2"] >= 0.0
        assert 0.0 < ref["restitution"] <= 1.0 + 1e-12
        assert ref["impulse"] == pytest.approx(m1 * (v1 - ref["final_speed_1"]), rel=1e-12)
        assert ref["contact_duration"] <= ref["contact_time"] + 1e-12
        assert ref["contacts"] >= 1.0


def test_two_bars_do_not_depend_on_the_observer_or_on_which_bar_is_named_first():
    base = _unit_bars(2.0, 1.0, 1.5, 1.0, 1.7, -0.5)
    moved = _unit_bars(2.0, 1.0, 1.5 + 3.0, 1.0, 1.7, -0.5 + 3.0)
    for key in ("final_speed_1", "final_speed_2"):
        assert moved[key] == pytest.approx(base[key] + 3.0, abs=1e-12)
    for key in ("contact_time", "restitution", "impulse", "vibration_energy_1", "vibration_energy_2", "contact_force"):
        assert moved[key] == pytest.approx(base[key], rel=1e-12, abs=1e-12)
    mirror = _unit_bars(1.0, 1.7, 0.5, 2.0, 1.0, -1.5)  # the same event seen from the other side
    assert mirror["final_speed_1"] == pytest.approx(-base["final_speed_2"], abs=1e-12)
    assert mirror["final_speed_2"] == pytest.approx(-base["final_speed_1"], abs=1e-12)
    assert mirror["vibration_energy_1"] == pytest.approx(base["vibration_energy_2"], rel=1e-12)
    assert mirror["contact_time"] == pytest.approx(base["contact_time"], rel=1e-12)
    # only the ratios of impedance and transit time and the closing speed matter
    scaled = an.bar_bar_impact(0.3, 0.51, 9.0, 4.0, 1.5, speed_2=-0.5, area=2e-3, area_2=1e-3)
    assert scaled["restitution"] == pytest.approx(base["restitution"], rel=1e-12)
    assert scaled["contact_time"] / scaled["transit_time_1"] == pytest.approx(base["contact_time"], rel=1e-12)


@pytest.mark.parametrize("bars", [(2.0, 1.0, 1.5, 1.0, 1.7, -0.5), (1.0, 2.2, 1.0, 2.5, 1.0, 0.0), (5.0, 3.0, 1.0, 1.0, 1.0, 0.0)])
def test_two_bars_against_an_independent_bar_model(bars):
    z1, t1, v1, z2, t2, v2 = bars
    ref = _unit_bars(*bars)
    probe = 0.6 * ref["contact_time"]
    fe = _bars_fe(*bars, n=400, t_end=ref["contact_time"] + 4.2 * max(t1, t2), probes=(probe,))
    closing = v1 - v2
    assert fe["V1"] == pytest.approx(ref["final_speed_1"], abs=0.005 * closing)
    assert fe["V2"] == pytest.approx(ref["final_speed_2"], abs=0.005 * closing)
    assert fe["force_end"] == pytest.approx(ref["contact_time"], abs=0.03 * ref["contact_time"])
    assert fe["impulse"] == pytest.approx(ref["impulse"], rel=0.01)
    assert fe["vib1"] == pytest.approx(ref["vibration_energy_1"], abs=0.01 * ref["kinetic_energy"])
    assert fe["vib2"] == pytest.approx(ref["vibration_energy_2"], abs=0.01 * ref["kinetic_energy"])
    snap = fe["snaps"][probe]
    half = snap["t"] - 0.5 * snap["dt"]  # leapfrog velocities live half a step back
    xa, xb = np.linspace(0, t1, 401), np.linspace(0, t2, 401)
    # the model rings behind every step front: mean errors of a few percent of the step are its own
    assert np.mean(np.abs(ref["velocity_1"](t1 - xa, half) - snap["va"])) < 0.03 * closing
    assert np.mean(np.abs(ref["velocity_2"](xb, half) - snap["vb"])) < 0.03 * closing
    stress_1 = np.diff(snap["ua"]) / (xa[1] - xa[0])
    stress_2 = np.diff(snap["ub"]) / (xb[1] - xb[0])
    assert np.mean(np.abs(ref["stress_1"](t1 - 0.5 * (xa[1:] + xa[:-1]), snap["t"]) - stress_1)) < 0.05 * abs(ref["contact_stress_1"])
    assert np.mean(np.abs(ref["stress_2"](0.5 * (xb[1:] + xb[:-1]), snap["t"]) - stress_2)) < 0.05 * abs(ref["contact_stress_2"])


def test_two_bar_fields_carry_the_whole_momentum_and_energy():
    z1, t1, v1, z2, t2, v2 = 2.0, 1.0, 1.5, 1.0, 1.7, -0.5
    ref = _unit_bars(z1, t1, v1, z2, t2, v2)
    s1 = (np.arange(4000) + 0.5) * t1 / 4000
    s2 = (np.arange(4000) + 0.5) * t2 / 4000
    for t in (-1.0, 0.7, 2.9, 3.4, 12.3, 55.5):
        u1, u2 = ref["velocity_1"](s1, t), ref["velocity_2"](s2, t)
        momentum = z1 * t1 * np.mean(u1) + z2 * t2 * np.mean(u2)
        energy = (0.5 * z1 * t1 * np.mean(u1**2) + 0.5 * z2 * t2 * np.mean(u2**2)
                  + 0.5 * z1 * t1 * np.mean(ref["stress_1"](s1, t) ** 2) + 0.5 * z2 * t2 * np.mean(ref["stress_2"](s2, t) ** 2))
        assert momentum == pytest.approx(z1 * t1 * v1 + z2 * t2 * v2, abs=1e-3)
        assert energy == pytest.approx(ref["kinetic_energy"], rel=1e-3)
    # at the touching ends the fields are the end histories; the free ends carry no stress
    for t in (0.5, 2.5, 3.0, 7.7):
        assert ref["velocity_1"](0.0, t) == pytest.approx(ref["end_speed_1"](t), abs=1e-12)
        assert ref["velocity_2"](0.0, t) == pytest.approx(ref["end_speed_2"](t), abs=1e-12)
        assert ref["stress_1"](0.0, t) == pytest.approx(-ref["force"](t) / z1, abs=1e-12)
        assert ref["stress_2"](0.0, t) == pytest.approx(-ref["force"](t) / z2, abs=1e-12)
        assert ref["stress_1"](t1, t) == pytest.approx(0.0, abs=1e-12)
        assert ref["stress_2"](t2, t) == pytest.approx(0.0, abs=1e-12)
    assert ref["velocity_1"](0.3, -2.0) == pytest.approx(v1) and ref["velocity_2"](0.3, -2.0) == pytest.approx(v2)


def test_two_bar_gap_is_the_integral_of_the_end_speeds_and_never_closes_again():
    ref = _unit_bars(2.0, 1.0, 1.5, 1.0, 1.7, -0.5)
    t = np.linspace(0.0, 120.0, 1_200_001)
    mid = 0.5 * (t[1:] + t[:-1])
    travelled = np.concatenate([[0.0], np.cumsum((ref["end_speed_2"](mid) - ref["end_speed_1"](mid)) * np.diff(t))])
    assert ref["gap"](t[::1000]) == pytest.approx(travelled[::1000], abs=1e-6)
    assert ref["gap"](-2.0) == pytest.approx(4.0)  # closing at 2 m/s before the bars touch
    late = t[t > ref["separation_time"] + 1e-9]
    assert np.all(ref["gap"](late) > 0.0)
    # the impulse of the force history is the momentum handed over
    fine = np.linspace(0.0, ref["contact_time"], 400001)
    assert np.trapezoid(ref["force"](fine), fine) == pytest.approx(ref["impulse"], rel=1e-5)
    # after the last contact the mean speed of the ends is the mean speed of the bars
    far = np.array([4000.0, 8000.0])
    assert np.diff(ref["gap"](far))[0] / 4000.0 == pytest.approx(ref["final_speed_2"] - ref["final_speed_1"], rel=1e-3)


def test_two_bars_refuse_bars_that_do_not_meet():
    with pytest.raises(InputError):
        an.bar_bar_impact(1.0, 1.0, 1.0, 1.0, 1.0, speed_2=1.0)
    with pytest.raises(InputError):
        an.bar_bar_impact(1.0, 1.0, 1.0, 1.0, 0.5, speed_2=1.0)
    with pytest.raises(InputError):
        an.bar_bar_impact(1.0, -1.0, 1.0, 1.0, 1.0)
    with pytest.raises(InputError):
        an.bar_bar_impact(1.0, 1.0, 1.0, 1.0, 1.0, area_2=0.0)


# ------------------------------------------------------------------------------------ Hertz impact
STEEL_BALL = {"speed": 1.0, "radius_1": 0.010, "modulus_1": 210e9, "poisson_1": 0.3, "density_1": 7850.0}


def _hertz_ode(K, m, v, t_end):
    from scipy.integrate import solve_ivp

    def rhs(_t, y):
        return [y[1], -K * max(y[0], 0.0) ** 1.5 / m]

    return solve_ivp(rhs, (0.0, t_end), [0.0, v], rtol=1e-11, atol=1e-18, dense_output=True, max_step=t_end / 600)


def test_hertz_impact_constants_from_their_integrals():
    from scipy.integrate import quad

    ref = an.hertz_impact(**STEEL_BALL, modulus_2=math.inf)
    m = 4 / 3 * math.pi * 7850.0 * 0.010**3
    es = 210e9 / (1 - 0.3**2)
    assert ref["effective_mass"] == pytest.approx(m, rel=1e-14) and ref["effective_modulus"] == pytest.approx(es, rel=1e-14)
    dm = (15 * m * 1.0**2 / (16 * es * math.sqrt(0.010))) ** 0.4
    assert ref["peak_approach"] == pytest.approx(dm, rel=1e-13)
    # contact time = 2 (dm / v) * integral of dx / sqrt(1 - x^(5/2)); with x = 1 - s^2 the end point is regular
    integral = quad(lambda s: 2 * s / math.sqrt(1 - (1 - s * s) ** 2.5), 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)[0]
    assert integral == pytest.approx(1.4716376, rel=1e-7)
    assert ref["contact_time"] == pytest.approx(2 * integral * dm / 1.0, rel=1e-10)
    other_form = 2 * integral * (15 / 16) ** 0.4  # the same time as (m^2 / (R E*^2 v))^(1/5) times this
    assert other_form == pytest.approx(2.87, abs=0.005)  # the textbook constant
    assert ref["contact_time"] == pytest.approx(other_form * (m**2 / (0.010 * es**2 * 1.0)) ** 0.2, rel=1e-9)
    # the spring's work up to the peak approach is the kinetic energy: (2/5) K dm^(5/2) = m v^2 / 2
    assert 0.4 * ref["stiffness"] * dm**2.5 == pytest.approx(0.5 * m, rel=1e-13)
    assert ref["peak_force"] == pytest.approx(4 / 3 * es * math.sqrt(0.010) * dm**1.5, rel=1e-13)
    assert ref["peak_pressure"] == pytest.approx(2 * es / math.pi * math.sqrt(dm / 0.010), rel=1e-13)
    assert ref["impulse"] == pytest.approx(2 * m, rel=1e-14)
    assert ref["restitution"] == 1.0 and ref["rebound_speed"] == 1.0
    assert "wave_loss_fraction" not in ref.values  # a rigid plane takes no energy


def test_hertz_impact_against_a_time_integration():
    ref = an.hertz_impact(**STEEL_BALL, modulus_2=math.inf)
    tc = ref["contact_time"]
    sol = _hertz_ode(ref["stiffness"], ref["effective_mass"], 1.0, 1.3 * tc)
    fine = np.linspace(0, 1.3 * tc, 400001)
    depth, speed = sol.sol(fine)
    assert depth.max() == pytest.approx(ref["peak_approach"], rel=1e-7)
    assert fine[np.argmax(depth)] == pytest.approx(ref["time_of_peak"], rel=1e-4)
    left = fine[(depth <= 0) & (fine > 0.5 * tc)][0]
    assert left == pytest.approx(tc, rel=1e-4)
    assert speed[-1] == pytest.approx(-1.0, rel=1e-7)  # leaves at the speed it came with
    t = np.array([0.03, 0.1, 0.3, 0.45, 0.62, 0.8, 0.97]) * tc
    assert ref["approach"](t) == pytest.approx(sol.sol(t)[0], rel=1e-6)
    assert ref["closing_speed"](t) == pytest.approx(sol.sol(t)[1], rel=1e-5, abs=1e-6)
    assert ref["force"](t) == pytest.approx(ref["stiffness"] * sol.sol(t)[0] ** 1.5, rel=1e-6)


def test_hertz_impact_fields_outside_and_across_the_contact():
    ref = an.hertz_impact(**STEEL_BALL)
    tc = ref["contact_time"]
    assert ref["force"]([-1e-6, 0.0, tc, 2 * tc]) == pytest.approx(0.0)
    assert ref["approach"]([-1e-6, tc * 1.0001]) == pytest.approx(0.0)
    assert ref["closing_speed"]([-1e-6, 2 * tc]) == pytest.approx([1.0, -1.0])
    t = np.linspace(0.01, 0.49, 25) * tc
    assert ref["force"](t) == pytest.approx(ref["force"](tc - t), rel=1e-9)  # the elastic pulse is symmetric
    assert ref["force"](0.5 * tc) == pytest.approx(ref["peak_force"], rel=1e-12)
    assert ref["approach"](0.5 * tc) == pytest.approx(ref["peak_approach"], rel=1e-12)
    fine = np.linspace(0, tc, 200001)
    assert np.trapezoid(ref["force"](fine), fine) == pytest.approx(ref["impulse"], rel=1e-8)


def test_hertz_impact_peak_state_is_the_static_hertz_contact():
    ref = an.hertz_impact(**STEEL_BALL)
    static = an.hertz_sphere(ref["peak_force"], 0.010, 210e9, 0.3)
    assert static["contact_radius"] == pytest.approx(ref["peak_contact_radius"], rel=1e-12)
    assert static["peak_pressure"] == pytest.approx(ref["peak_pressure"], rel=1e-12)
    assert static["approach"] == pytest.approx(ref["peak_approach"], rel=1e-12)


def test_two_equal_spheres_are_one_sphere_on_a_rigid_frictionless_plane():
    # by symmetry the plane between two equal spheres closing at v is a rigid plane met at v / 2
    two = an.hertz_impact(2.0, 0.010, 210e9, 0.3, 7850.0, radius_2=0.010)
    one = an.hertz_impact(1.0, 0.010, 210e9, 0.3, 7850.0, modulus_2=math.inf)
    assert two["contact_time"] == pytest.approx(one["contact_time"], rel=1e-12)
    assert two["peak_force"] == pytest.approx(one["peak_force"], rel=1e-12)
    assert two["peak_approach"] == pytest.approx(2 * one["peak_approach"], rel=1e-12)
    assert two["peak_pressure"] == pytest.approx(one["peak_pressure"], rel=1e-12)
    assert two["effective_mass"] == pytest.approx(0.5 * one["effective_mass"], rel=1e-14)


def test_hertz_impact_of_two_different_spheres_uses_the_reduced_mass():
    ref = an.hertz_impact(2.0, 0.010, 210e9, 0.3, 7850.0, radius_2=0.025, modulus_2=70e9, poisson_2=0.33, density_2=2700.0)
    m1, m2 = 4 / 3 * math.pi * 7850.0 * 0.010**3, 4 / 3 * math.pi * 2700.0 * 0.025**3
    assert ref["effective_mass"] == pytest.approx(m1 * m2 / (m1 + m2), rel=1e-13)
    assert ref["effective_radius"] == pytest.approx(1 / (1 / 0.010 + 1 / 0.025), rel=1e-13)
    es = 1 / ((1 - 0.3**2) / 210e9 + (1 - 0.33**2) / 70e9)
    assert ref["effective_modulus"] == pytest.approx(es, rel=1e-13)
    sol = _hertz_ode(ref["stiffness"], ref["effective_mass"], 2.0, 0.5 * ref["contact_time"])
    assert sol.y[0][-1] == pytest.approx(ref["peak_approach"], rel=1e-7)


@pytest.mark.parametrize(("nu", "tresca", "mises"), [(0.3, 1.6128, 1.6128), (0.0, 1.2993, 1.2993), (0.45, 1.8061, 1.8061),
                                                     (-0.3, 0.9375, 1.0578), (-0.5, 0.75, 0.8660)])
def test_first_yield_pressure_by_criterion(nu, tresca, mises):
    # axis: sigma_r = sigma_t, so both criteria read |sigma_r - sigma_z|; edge: pure shear (1 - 2 nu) p0 / 3
    z = np.linspace(0.0, 3.0, 300001)
    axis = np.abs(-(1 + nu) * (1 - z * np.arctan2(1.0, z)) + 1.5 / (1 + z * z)).max()
    edge = (1 - 2 * nu) / 3
    assert 1 / max(axis, 2 * edge) == pytest.approx(tresca, abs=6e-5)
    assert 1 / max(axis, math.sqrt(3) * edge) == pytest.approx(mises, abs=6e-5)
    ref = an.hertz_impact(1.0, 0.010, 210e9, nu, 7850.0, yield_strength=1500e6)
    assert ref["first_yield_pressure_ratio_tresca"] == pytest.approx(1 / max(axis, 2 * edge), rel=1e-8)
    assert ref["first_yield_pressure_ratio"] == pytest.approx(1 / max(axis, math.sqrt(3) * edge), rel=1e-8)


def test_hertz_yield_speed_is_where_the_peak_pressure_reaches_first_yield():
    kw = {**STEEL_BALL, "yield_strength": 1500e6}
    ref = an.hertz_impact(**kw)
    at_limit = an.hertz_impact(**{**kw, "speed": ref["yield_speed"]})
    assert at_limit["peak_pressure"] == pytest.approx(ref["first_yield_pressure_ratio"] * 1500e6, rel=1e-12)
    assert at_limit.notes == ()
    above = an.hertz_impact(**{**kw, "speed": 1.01 * ref["yield_speed"]})
    assert any("yields" in note for note in above.notes)
    # kinetic energy at first yield: (pi^5 / 60) R^3 p^5 / E*^4; with p = 1.60 Y that is the textbook 53 R^3 Y^5 / E*^4
    energy = 0.5 * ref["effective_mass"] * ref["yield_speed"] ** 2
    p = ref["first_yield_pressure_ratio"] * 1500e6
    assert energy == pytest.approx(math.pi**5 / 60 * 0.010**3 * p**5 / ref["effective_modulus"] ** 4, rel=1e-12)
    assert math.pi**5 / 60 * 1.60**5 == pytest.approx(53.0, abs=0.5)
    # for a sphere on a rigid plane rho v_Y^2 / Y = (pi^4 / 40) (p/Y)^5 (Y/E*)^4: the textbook 26 (Y/E*)^4 at 1.60 Y
    rigid = an.hertz_impact(**kw, modulus_2=math.inf)
    lhs = 7850.0 * rigid["yield_speed"] ** 2 / 1500e6
    assert lhs == pytest.approx(math.pi**4 / 40 * rigid["first_yield_pressure_ratio"] ** 5 * (1500e6 / rigid["effective_modulus"]) ** 4, rel=1e-12)
    assert math.pi**4 / 40 * 1.60**5 == pytest.approx(26.0, abs=0.5)


def _lamb_damped(nu, eps):
    """Radiating part of Lamb's point-load response with a small damping: the integral runs along the real axis."""
    from scipy.integrate import quad

    k2 = (1 - 2 * nu) / (2 * (1 - nu))
    ks = 1 - 1j * eps

    def f(s):
        a = np.sqrt(s * s - k2 * ks * ks + 0j)
        b = np.sqrt(s * s - ks * ks + 0j)
        a = a if a.real >= 0 else -a
        b = b if b.real >= 0 else -b
        return (ks * ks * s * a / ((2 * s * s - ks * ks) ** 2 - 4 * s * s * a * b)).imag

    speeds = an.wave_speeds(1.0, nu, 1.0)
    rayleigh = speeds["shear"] / speeds["rayleigh"]  # the pole of the integrand, in units of the shear wavenumber
    return abs(quad(f, 0.0, 60.0, points=[math.sqrt(k2), 1.0, rayleigh], limit=4000, epsabs=1e-13, epsrel=1e-11)[0])


@pytest.mark.parametrize("nu", [0.0, 0.25, 0.3, 0.4])
def test_lamb_radiation_integral_against_a_damped_real_axis_integration(nu):
    coarse, fine = _lamb_damped(nu, 2e-3), _lamb_damped(nu, 1e-3)
    assert an._im_lamb_radiation(nu) == pytest.approx(2 * fine - coarse, rel=2e-4)  # extrapolated to no damping


def test_lamb_radiation_integral_is_miller_and_purseys_total_power():
    # Miller & Pursey (1955), Poisson's ratio 1/4: W = 4.836 omega^2 F^2 / (4 pi rho c_d^3), c_d = sqrt(3) c_s
    assert an._im_lamb_radiation(0.25) == pytest.approx(4.836 / 3**1.5, rel=2e-4)


def test_hertz_wave_loss_into_an_elastic_half_space():
    from scipy.integrate import quad

    ref = an.hertz_impact(**STEEL_BALL)
    # energy radiated by the pulse = J / (2 pi mu c_s) * integral of (dF/dt)^2 dt, here by plain numerical work
    tc, mu, rho = ref["contact_time"], 210e9 / 2.6, 7850.0
    t = np.linspace(0.0, tc, 2_000_001)
    rate = np.gradient(ref["force"](t), t)
    pulse = float(np.trapezoid(rate**2, t))
    radiated = an._im_lamb_radiation(0.3) / (2 * math.pi * mu * math.sqrt(mu / rho)) * pulse
    assert ref["wave_loss_fraction"] == pytest.approx(radiated / ref["kinetic_energy"], rel=2e-4)
    assert ref["restitution_with_wave_loss"] == pytest.approx(math.sqrt(1 - ref["wave_loss_fraction"]), rel=1e-14)
    assert 0.005 < ref["wave_loss_fraction"] < 0.01  # under one percent for a steel ball at 1 m/s
    # the pulse integral in closed form: (9/2) * (2/5) B(4/5, 3/2) * F_max^2 v / d_max
    # with x = approach / peak: dF/dt = (3/2) F_max sqrt(x) dx/dt and dx/dt = (v / d_max) sqrt(1 - x^(5/2))
    shape = quad(lambda x: x * math.sqrt(1 - x**2.5), 0, 1, epsabs=1e-14)[0]
    assert shape == pytest.approx(0.353736587, rel=1e-8)
    assert pulse == pytest.approx(2 * 2.25 * shape * ref["peak_force"] ** 2 * 1.0 / ref["peak_approach"], rel=2e-4)


def _wave_loss_constant(nu):
    """C in loss = C (v/c0)^(3/5) for one material, from first principles in units E = rho = R = 1 (so c0 = 1).

    Energy radiated by a force pulse: J / (2 pi mu c_s) times the integral of (dF/dt)^2, J from the damped real-axis
    integration above; the pulse comes from the Hertz spring by quadrature over the approach.
    """
    from scipy.integrate import quad

    v, mass, mu = 1e-3, 4 / 3 * math.pi, 1 / (2 * (1 + nu))
    es = 1 / (2 * (1 - nu**2))  # both bodies elastic
    stiffness = 4 / 3 * es
    depth = (0.5 * mass * v * v / (0.4 * stiffness)) ** 0.4  # the spring's energy at the deepest point
    # dF/dt = (3/2) K sqrt(d) w with w = sqrt(v^2 - (4/5) K d^(5/2) / m); twice the way in, dt = dd / w
    way_in = quad(lambda d: 2.25 * stiffness**2 * d * math.sqrt(max(v * v - 0.8 * stiffness * d**2.5 / mass, 0.0)), 0.0, depth,
                  epsabs=0.0, epsrel=1e-10)[0]
    lamb = 2 * _lamb_damped(nu, 1e-3) - _lamb_damped(nu, 2e-3)
    return lamb / (2 * math.pi * mu * math.sqrt(mu)) * 2 * way_in / (0.5 * mass * v * v) / v**0.6


@pytest.mark.parametrize("nu", [0.0, 0.25, 0.3, 0.4])
def test_hertz_wave_loss_scales_with_speed_to_the_three_fifths(nu):
    constant = _wave_loss_constant(nu)
    c0 = math.sqrt(210e9 / 7850.0)
    slow = an.hertz_impact(0.05, 0.010, 210e9, nu, 7850.0)
    fast = an.hertz_impact(3.0, 0.020, 210e9, nu, 7850.0)  # the radius does not matter
    assert slow["wave_loss_fraction"] / (0.05 / c0) ** 0.6 == pytest.approx(constant, rel=2e-4)
    assert fast["wave_loss_fraction"] / (3.0 / c0) ** 0.6 == pytest.approx(constant, rel=2e-4)


def test_the_wave_loss_constant_is_above_the_one_usually_quoted():
    # texts quote loss = 1.04 (v/c0)^(3/5) after Hunter (recalled, not looked up); the derivation gives 7 % more at nu = 1/4
    assert _wave_loss_constant(0.25) == pytest.approx(1.11, abs=0.005)


def test_hertz_impact_flags_a_fast_impact_and_a_large_contact():
    quick = an.hertz_impact(400.0, 0.010, 210e9, 0.3, 7850.0, modulus_2=math.inf)
    assert quick["wave_transits"] < an.HERTZ_IMPACT_MIN_TRANSITS
    assert any("quasi-static" in note for note in quick.notes)
    assert any("contact radius" in note for note in quick.notes)
    assert an.hertz_impact(**STEEL_BALL, modulus_2=math.inf).notes == ()


def test_hertz_impact_refuses_bad_input():
    for bad in ({"speed": 0.0}, {"radius_1": -1.0}, {"density_1": 0.0}, {"poisson_1": 0.5}, {"modulus_1": math.nan}):
        with pytest.raises(InputError):
            an.hertz_impact(**{**STEEL_BALL, **bad})
    with pytest.raises(InputError):
        an.hertz_impact(**STEEL_BALL, radius_2=-0.005)  # a seat tighter than the ball
    with pytest.raises(InputError):
        an.hertz_impact(**STEEL_BALL, yield_strength=-1.0)


# ------------------------------------------------------------------------------------ bouncing ball
def _bounce_events(h0, e, g, n):
    """Impact time and speed, then apex height and time, by following the body flight by flight."""
    out, t, h, up = [], 0.0, h0, 0.0
    for _ in range(n):
        flight = (up + math.sqrt(up * up + 2 * g * h)) / g
        t += flight
        hit = math.sqrt(up * up + 2 * g * h)
        up, h = e * hit, 0.0
        out.append((t, hit, up * up / (2 * g), t + up / g))
    return out


@pytest.mark.parametrize(("h0", "e"), [(1.0, 0.8), (0.05, 0.35), (2.5, 0.99)])
def test_bouncing_ball_times_speeds_and_heights(h0, e):
    ref = an.bouncing_ball(h0, e, bounces=6)
    for k, (t_hit, speed, apex, t_apex) in enumerate(_bounce_events(h0, e, G, 6), start=1):
        assert ref[f"impact_time_{k}"] == pytest.approx(t_hit, rel=1e-12)
        assert ref[f"impact_speed_{k}"] == pytest.approx(speed, rel=1e-12)
        assert ref[f"apex_height_{k}"] == pytest.approx(apex, rel=1e-12)
        assert ref[f"apex_time_{k}"] == pytest.approx(t_apex, rel=1e-12)
        assert ref["impact_time"](k) == pytest.approx(t_hit, rel=1e-12)
        assert ref["apex_height"](k) == pytest.approx(apex, rel=1e-12)
    events = _bounce_events(h0, e, G, 4000)
    assert ref["rest_time"] == pytest.approx(events[-1][0], rel=1e-9)
    path = h0 + 2 * sum(apex for _, _, apex, _ in events)
    assert ref["total_distance"] == pytest.approx(path, rel=1e-9)
    assert ref["energy_kept_per_bounce"] == pytest.approx(e * e)


def test_bouncing_ball_height_and_velocity_histories():
    h0, e = 1.0, 0.8
    ref = an.bouncing_ball(h0, e, bounces=3)
    events = _bounce_events(h0, e, G, 12)
    t1 = events[0][0]
    t = np.linspace(0, t1, 50)
    assert ref["height"](t) == pytest.approx(h0 - 0.5 * G * t**2, abs=1e-12)
    assert ref["velocity"](t[:-1]) == pytest.approx(-G * t[:-1], abs=1e-12)
    for k, (t_hit, speed, apex, t_apex) in enumerate(events[:8], start=1):
        assert ref["height"](t_hit) == pytest.approx(0.0, abs=1e-9)
        assert ref["height"](t_apex) == pytest.approx(apex, rel=1e-9)
        assert ref["velocity"](t_apex) == pytest.approx(0.0, abs=1e-7)
        eps = 1e-9
        assert ref["velocity"](t_hit - eps) == pytest.approx(-speed, rel=1e-6)
        assert ref["velocity"](t_hit + eps) == pytest.approx(e * speed, rel=1e-6), k  # Newton's law of restitution
    fine = np.linspace(0, ref["rest_time"], 1_000_001)
    assert np.trapezoid(np.abs(ref["velocity"](fine)), fine) == pytest.approx(ref["total_distance"], rel=1e-5)
    assert ref["height"]([ref["rest_time"], 2 * ref["rest_time"]]) == pytest.approx(0.0)
    assert ref["velocity"](2 * ref["rest_time"]) == 0.0
    assert ref["height"](-1.0) == pytest.approx(h0)


def test_bouncing_ball_limits_of_restitution():
    elastic = an.bouncing_ball(0.5, 1.0, bounces=3)
    t0 = math.sqrt(2 * 0.5 / G)
    assert [elastic[f"impact_time_{k}"] for k in (1, 2, 3)] == pytest.approx([t0, 3 * t0, 5 * t0])
    assert [elastic[f"apex_height_{k}"] for k in (1, 2, 3)] == pytest.approx([0.5, 0.5, 0.5])
    assert math.isinf(elastic["rest_time"]) and math.isinf(elastic["total_distance"])
    assert elastic["height"](2 * t0 * 37) == pytest.approx(0.5, abs=1e-9)  # periodic for ever
    dead = an.bouncing_ball(0.5, 0.0, bounces=2)
    assert dead["rest_time"] == pytest.approx(t0) and dead["total_distance"] == pytest.approx(0.5)
    assert dead["height"]([0.5 * t0, t0, 3 * t0]) == pytest.approx([0.375, 0.0, 0.0])
    assert dead["velocity"](2 * t0) == 0.0
    for bad in ({"drop_height": 0.0}, {"restitution": 1.2}, {"restitution": -0.1}, {"gravity": 0.0}, {"bounces": 0}):
        with pytest.raises(InputError):
            an.bouncing_ball(**{"drop_height": 1.0, "restitution": 0.5, **bad})


def test_an_elastic_hertz_impact_gives_restitution_one_and_a_ball_that_returns_to_its_height():
    hit = an.hertz_impact(math.sqrt(2 * G * 0.005), 0.010, 10e6, 0.4, 1000.0, modulus_2=math.inf)
    assert hit["restitution"] == 1.0
    ball = an.bouncing_ball(0.005, hit["restitution"], bounces=2)
    assert ball["apex_height_1"] == pytest.approx(0.005) and ball["apex_height_2"] == pytest.approx(0.005)
    # the contact is short against the flight, and the weight small against the peak force
    assert hit["contact_time"] < 0.03 * 2 * ball["first_impact_time"]
    assert hit["effective_mass"] * G < 0.02 * hit["peak_force"]


# ------------------------------------------------------------------------------------ sliding block
def _slide(v0, mu, theta, up, mu_s, t_end, dt=2e-5):
    """Coulomb friction on a slope by small steps with exact stops. x and v are positive down the slope."""
    x, v, t = 0.0, (-v0 if up else v0), 0.0
    stop = None
    for _ in range(int(round(t_end / dt))):
        drive = G * math.sin(theta)
        if v == 0.0:
            a = 0.0 if math.tan(theta) <= mu_s else drive - mu * G * math.cos(theta)
        else:
            a = drive - math.copysign(mu * G * math.cos(theta), v)
        new = v + a * dt
        if v != 0.0 and new * v < 0.0:
            part = -v / a
            x += v * part + 0.5 * a * part * part
            stop = stop or (t + part, abs(x))
            v = 0.0
        else:
            x += v * dt + 0.5 * a * dt * dt
            v = new
        t += dt
    return x, v, stop


def test_sliding_block_on_a_level_plane():
    ref = an.sliding_block(3.0, 0.25, mass=2.0)
    assert ref["stopping_distance"] == pytest.approx(3.0**2 / (2 * 0.25 * G), rel=1e-14)
    assert ref["stopping_time"] == pytest.approx(3.0 / (0.25 * G), rel=1e-14)
    assert ref["friction_work"] == pytest.approx(0.5 * 2.0 * 3.0**2, rel=1e-13)  # all the kinetic energy
    assert ref["normal_force"] == pytest.approx(2.0 * G) and ref["friction_force"] == pytest.approx(0.25 * 2.0 * G)
    assert ref["friction_angle"] == pytest.approx(math.atan(0.25))
    x, v, stop = _slide(3.0, 0.25, 0.0, False, 0.25, 2.0)
    assert stop == pytest.approx((ref["stopping_time"], ref["stopping_distance"]), rel=1e-6)
    assert ref["position"](2.0) == pytest.approx(x, rel=1e-6) and ref["velocity"](2.0) == 0.0
    t = np.linspace(0, ref["stopping_time"], 20)
    assert ref["velocity"](t) == pytest.approx(3.0 - 0.25 * G * t, abs=1e-12)
    assert ref["position"](t) == pytest.approx(3.0 * t - 0.125 * G * t**2, abs=1e-12)


@pytest.mark.parametrize("offset", [-0.15, -0.02, 0.0, 0.02, 0.15])
def test_block_sliding_down_a_slope_around_the_friction_angle(offset):
    mu, v0 = 0.3, 2.0
    theta = math.atan(mu) + offset
    ref = an.sliding_block(v0, mu, slope_angle=theta)
    accel = G * (math.sin(theta) - mu * math.cos(theta))
    assert ref["acceleration"] == pytest.approx(accel, abs=1e-12)
    x, v, stop = _slide(v0, mu, theta, False, mu, 3.0)
    assert ref["position"](3.0) == pytest.approx(x, rel=1e-5) and ref["velocity"](3.0) == pytest.approx(v, abs=1e-5)
    if offset < 0:  # below the friction angle friction wins and the block stops
        assert ref["stopping_distance"] == pytest.approx(v0**2 / (2 * G * (mu * math.cos(theta) - math.sin(theta))), rel=1e-12)
        assert ref["stopping_time"] == pytest.approx(v0 / -accel, rel=1e-12)
        if stop is not None:
            assert stop == pytest.approx((ref["stopping_time"], ref["stopping_distance"]), rel=1e-5)
        assert ref["holds"] == 1.0
        # energy: kinetic + the drop in height = friction work
        drop = 1.0 * G * math.sin(theta) * ref["stopping_distance"]
        assert ref["friction_work"] == pytest.approx(0.5 * v0**2 + drop, rel=1e-12)
    else:
        assert math.isinf(ref["stopping_distance"]) and math.isinf(ref["stopping_time"])
        if offset == 0.0:  # at the friction angle it keeps its speed
            assert ref["velocity"]([0.5, 5.0, 50.0]) == pytest.approx(v0, abs=1e-12)


def test_block_sent_up_a_slope_stops_and_holds_or_comes_back():
    mu, v0 = 0.3, 2.0
    low = math.atan(mu) - 0.1
    ref = an.sliding_block(v0, mu, slope_angle=low, direction="up")
    decel = G * (math.sin(low) + mu * math.cos(low))
    assert ref["stopping_distance"] == pytest.approx(v0**2 / (2 * decel), rel=1e-13)
    assert ref["stopping_time"] == pytest.approx(v0 / decel, rel=1e-13)
    assert ref["holds"] == 1.0 and "return_speed" not in ref.values
    assert ref["position"](5.0) == pytest.approx(ref["stopping_distance"]) and ref["velocity"](5.0) == 0.0
    steep = math.atan(mu) + 0.2
    back = an.sliding_block(v0, mu, slope_angle=steep, direction="up", mass=3.0)
    assert back["holds"] == 0.0
    ratio = (math.sin(steep) - mu * math.cos(steep)) / (math.sin(steep) + mu * math.cos(steep))
    assert back["return_speed"] == pytest.approx(v0 * math.sqrt(ratio), rel=1e-13)
    # energy over the round trip: friction works over twice the distance
    lost = 0.5 * 3.0 * (v0**2 - back["return_speed"] ** 2)
    assert lost == pytest.approx(2 * back["friction_force"] * back["stopping_distance"], rel=1e-12)
    x, v, stop = _slide(v0, mu, steep, True, mu, 1.5)
    assert stop == pytest.approx((back["stopping_time"], back["stopping_distance"]), rel=1e-5)
    assert back["position"](1.5) == pytest.approx(-x, rel=1e-4)  # the reference counts up the slope as positive
    assert back["velocity"](1.5) == pytest.approx(-v, rel=1e-4)


def test_block_released_on_a_slope_holds_up_to_the_static_friction_angle():
    mu = 0.3
    still = an.sliding_block(0.0, mu, slope_angle=math.atan(mu) - 1e-6)
    assert still["holds"] == 1.0 and still["acceleration"] == 0.0 and still["stopping_distance"] == 0.0
    assert still["position"](10.0) == 0.0
    theta = math.atan(mu) + 0.05
    slides = an.sliding_block(0.0, mu, slope_angle=theta)
    accel = G * (math.sin(theta) - mu * math.cos(theta))
    assert slides["holds"] == 0.0 and slides["acceleration"] == pytest.approx(accel, rel=1e-13)
    assert slides["position"](2.0) == pytest.approx(0.5 * accel * 4.0, rel=1e-13)
    assert math.isinf(slides["stopping_time"])
    sticky = an.sliding_block(0.0, mu, slope_angle=theta, static_friction=0.4)  # between the two friction angles
    assert sticky["holds"] == 1.0 and sticky["critical_angle"] == pytest.approx(math.atan(0.4))
    assert an.sliding_block(1.0, 0.0)["friction_work"] == 0.0 and math.isinf(an.sliding_block(1.0, 0.0)["stopping_time"])
    for bad in ({"speed": -1.0}, {"friction": -0.1}, {"slope_angle": math.pi / 2}, {"slope_angle": -0.1}, {"direction": "sideways"},
                {"static_friction": 0.1}, {"mass": 0.0}):
        with pytest.raises(InputError):
            an.sliding_block(**{"speed": 1.0, "friction": 0.3, **bad})


# ------------------------------------------------------------------------------------ Taylor bar
def _taylor_rod(q0):
    """Taylor's rod by time integration in units L0 = rho = Y = 1: rigid length x, speed u, plastic length h."""
    from scipy.integrate import solve_ivp

    def strain(u):  # rho u^2 / Y = e^2 / (1 - e)
        q = u * u
        return 0.5 * (-q + math.sqrt(q * q + 4 * q))

    def rhs(_t, y):
        x, u, _h = y
        e = strain(u)
        return [-u / e, -1.0 / x, u * (1 - e) / e]  # front speed from mass balance, yield stress slows the rigid part

    def stopped(_t, y):
        return y[1] - 1e-9

    stopped.terminal = True
    sol = solve_ivp(rhs, (0.0, 50.0), [1.0, math.sqrt(q0), 0.0], events=stopped, rtol=1e-11, atol=1e-13)
    x, _, h = sol.y[:, -1]
    return x + h, x, sol.t[-1]


@pytest.mark.parametrize("q0", [0.05, 0.5, 1.1504, 4.0])
def test_taylor_bar_against_a_time_integration_of_the_rod(q0):
    ref = an.taylor_bar(1.0, 1.0, 1.0, math.sqrt(q0))
    total, rigid, duration = _taylor_rod(q0)
    assert ref["final_length_ratio"] == pytest.approx(total, rel=2e-7)
    assert ref["undeformed_length"] == pytest.approx(rigid, rel=2e-7)
    assert ref["duration"] == pytest.approx(duration, rel=1e-6)
    e0 = ref["initial_strain"]
    assert e0**2 / (1 - e0) == pytest.approx(q0, rel=1e-13)  # jump conditions at the first instant
    assert rigid == pytest.approx(math.sqrt(1 - e0) * math.exp(-e0 / (2 * (1 - e0))), rel=2e-7)
    assert ref["plastic_length"] == pytest.approx(total - rigid, rel=1e-6)
    assert ref["foot_area_ratio"] == pytest.approx(1 / (1 - e0), rel=1e-13)
    assert ref["foot_radius_ratio"] == pytest.approx(1 / math.sqrt(1 - e0), rel=1e-13)


@pytest.mark.parametrize("q0", [0.2, 1.0, 2.0])
def test_taylor_bar_in_metres_and_seconds_is_the_unit_rod_scaled(q0):
    L0, rho, Y = 0.05, 2700.0, 300e6
    total, rigid, duration = _taylor_rod(q0)
    ref = an.taylor_bar(L0, rho, Y, math.sqrt(q0 * Y / rho))
    assert ref["dynamic_parameter"] == pytest.approx(q0, rel=1e-13)
    assert ref["final_length"] == pytest.approx(total * L0, rel=2e-7)
    assert ref["undeformed_length"] == pytest.approx(rigid * L0, rel=2e-7)
    assert ref["duration"] == pytest.approx(duration * L0 * math.sqrt(rho / Y), rel=1e-6)
    assert ref["length_ratio"](q0) == pytest.approx(total, rel=2e-7)


def test_taylor_bar_copper_rod_and_the_other_estimates():
    L0, rho, Y, U = 32.4e-3, 8930.0, 400e6, 227.0
    ref = an.taylor_bar(L0, rho, Y, U)
    q0 = rho * U * U / Y
    total, rigid, duration = _taylor_rod(q0)
    l1, x = total * L0, rigid * L0
    assert ref["final_length"] == pytest.approx(l1, rel=2e-7)
    assert ref["undeformed_length"] == pytest.approx(x, rel=2e-7)
    assert ref["duration"] == pytest.approx(duration * L0 * math.sqrt(rho / Y), rel=1e-6)
    assert ref["final_length_wilkins_guinan"] == pytest.approx(L0 * (0.88 * math.exp(-q0 / 2) + 0.12), rel=1e-13)
    # Taylor's simple formula (uniform deceleration) applied to these lengths gives back too low a yield strength
    simple = rho * U * U * (L0 - x) / (2 * (L0 - l1) * math.log(L0 / x))
    assert ref["taylor_formula_yield"] == pytest.approx(simple, rel=1e-6)
    assert ref["taylor_formula_ratio"] == pytest.approx(simple / Y, rel=1e-6)
    assert 0.85 < simple / Y < 0.87
    # measured against this project's explicit engine (scratch/fix_verify/check_taylor_engine.txt): perfectly
    # plastic 20.954 mm (3 x 30 elements) and 20.938 mm (4 x 40), with 100 MPa hardening 21.540 mm
    assert 0.007 < 1 - ref["final_length"] / 20.938e-3 < 0.008 and 0.007 < 1 - ref["final_length"] / 20.954e-3 < 0.0085
    assert 1 - ref["final_length"] / 21.540e-3 == pytest.approx(0.035, abs=0.001)


def test_taylor_bar_limits_and_shape():
    slow = an.taylor_bar(1.0, 1.0, 1.0, 1e-3)  # a slow rod shortens by the kinetic energy over the yield work
    assert 1 - slow["final_length_ratio"] == pytest.approx(0.5 * 1e-6, rel=5e-3)
    speeds = np.sqrt(np.array([0.01, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0]))
    totals = [an.taylor_bar(1.0, 1.0, 1.0, u)["final_length_ratio"] for u in speeds]
    assert np.all(np.diff(totals) < 0) and totals[0] < 1.0 and totals[-1] > 0.0
    # Taylor's simple formula always reads low: by 2 % at rho U^2/Y = 0.01, most (18.5 %) near 4, less again beyond
    ratios = []
    for u in speeds:
        total, rigid, _ = _taylor_rod(u * u)
        ratios.append(u * u * (1 - rigid) / (2 * (1 - total) * math.log(1 / rigid)))
        assert an.taylor_bar(1.0, 1.0, 1.0, u)["taylor_formula_ratio"] == pytest.approx(ratios[-1], rel=1e-5)
    assert max(ratios) < 1.0 and np.argmin(ratios) == 5
    assert 1 - ratios[0] == pytest.approx(0.02, abs=0.005) and 1 - ratios[5] == pytest.approx(0.185, abs=0.001)
    assert an.taylor_bar(1.0, 1.0, 1.0, 1.0)["length_ratio"]([0.0, 1.0]) == pytest.approx([1.0, _taylor_rod(1.0)[0]], rel=2e-7)
    # the area profile of the final rod holds the first volume
    ref = an.taylor_bar(32.4e-3, 8930.0, 400e6, 227.0)
    d = np.linspace(0, ref["final_length"], 200001)
    assert np.trapezoid(ref["area_ratio"](d), d) == pytest.approx(32.4e-3, rel=1e-6)
    assert ref["area_ratio"](0.0) == pytest.approx(ref["foot_area_ratio"], rel=1e-12)
    assert ref["area_ratio"](ref["plastic_length"] * 1.001) == pytest.approx(1.0, abs=1e-12)
    assert np.isnan(ref["area_ratio"](1.01 * ref["final_length"]))
    for bad in ({"length": 0.0}, {"density": -1.0}, {"yield_strength": 0.0}, {"speed": 0.0}):
        with pytest.raises(InputError):
            an.taylor_bar(**{"length": 1.0, "density": 1.0, "yield_strength": 1.0, "speed": 1.0, **bad})


# ------------------------------------------------------------------------------------ the module's rules
IMPACT_REFERENCES = {
    "bar_wall_impact": lambda: an.bar_wall_impact(0.5, 210e9, 7850.0, 2.0, yield_strength=250e6),
    "bar_bar_impact": lambda: an.bar_bar_impact(0.3, 0.5, 210e9, 7850.0, 4.0, modulus_2=70e9, density_2=2700.0),
    "hertz_impact": lambda: an.hertz_impact(**STEEL_BALL, yield_strength=1500e6),
    "bouncing_ball": lambda: an.bouncing_ball(1.0, 1.0),
    "sliding_block": lambda: an.sliding_block(2.0, 0.3, slope_angle=0.4),
    "taylor_bar": lambda: an.taylor_bar(32.4e-3, 8930.0, 400e6, 227.0),
}


@pytest.mark.parametrize("name", sorted(IMPACT_REFERENCES))
def test_impact_references_follow_the_reference_style(name):
    ref = IMPACT_REFERENCES[name]()
    assert name in an.__all__ and ref.name == name
    assert isinstance(ref, an.Reference) and ref.citation and ref.validity
    doc = getattr(an, name).__doc__
    assert "Source:" in doc and "Valid:" in doc
    summary = ref.to_dict()
    text = json.dumps(summary, allow_nan=False)  # strict JSON: no nan, no infinity
    assert json.loads(text)["name"] == name
    assert all(v is None or isinstance(v, float) for v in summary["values"].values())
    for field in ref.fields.values():
        assert callable(field)


def test_impact_constants_are_exported():
    for name in ("STANDARD_GRAVITY", "HERTZ_IMPACT_MIN_TRANSITS", "WILKINS_GUINAN_REAR_FRACTION", "BAR_IMPACT_MAX_EVENTS"):
        assert name in an.__all__
    assert an.STANDARD_GRAVITY == 9.80665 and an.WILKINS_GUINAN_REAR_FRACTION == 0.12
