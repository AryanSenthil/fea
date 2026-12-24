"""Impact between two free bodies through the whole engine: bars end on (Saint-Venant) and the momentum of a glancing hit."""

import numpy as np
import pytest
from explicit_cases import material
from impact_cases import join

from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import ContactSetup, ExplicitOptions, lumped_mass, run_explicit
from fea.verify.analytic import bar_bar_impact

contact = pytest.importorskip("fea.explicit.contact")
pytestmark = pytest.mark.gpu

STEEL = material(name="steel")
BAR = material(name="steel bar", nu=0.0)  # the theory of bars is exact without lateral strain
LENGTH, WIDTH, SPEED, CELLS = 0.2, 0.01, 5.0, 20
#: Measured with 20 cells along 200 mm: final speeds within 1.2 % of the impact speed, contact 0.01 to 2.02 L/c (equal
#: bars) and to 2.09 L/c (second bar twice as long), plateau force 1.0007 and 1.0003 of the theory.
SPEED_TOL = 0.02
CONTACT_TIME_TOL = 0.06
FORCE_TOL = 0.01
#: Momentum of the pair in single precision, as a share of the momentum the first bar came with (measured 1e-7).
MOMENTUM_F32 = 1e-6


def bars(ratio: float, dtype="float32"):
    """Bar 1 (moving) behind bar 2 (at rest, ``ratio`` times as long), touching; the run until well after they part."""
    ref = bar_bar_impact(LENGTH, ratio * LENGTH, BAR.youngs_modulus, BAR.density, SPEED, area=WIDTH * WIDTH)
    mesh = join([box_mesh((LENGTH, WIDTH, WIDTH), (CELLS, 2, 2)),
                 box_mesh((ratio * LENGTH, WIDTH, WIDTH), (round(ratio * CELLS), 2, 2), origin=(LENGTH, 0.0, 0.0))])
    mats = {1: BAR, 2: BAR}
    mass = lumped_mass(mesh, mats)
    first = np.zeros(mesh.n_nodes, dtype=bool)
    first[np.unique(mesh.tets[mesh.tet_body == 1])] = True
    start = np.where(first[:, None], np.array([SPEED, 0.0, 0.0]), 0.0)
    transit = ref["transit_time_1"]
    duration = ref["separation_time"] + 2.0 * ratio * transit
    pair = contact.SurfacePair(faces_a=(BOX_FACES["x1"],), faces_b=(6 + BOX_FACES["x0"],))
    result = run_explicit(mesh, mats, duration=duration, initial_velocity=start, output_interval=duration / 10, dtype=dtype,
                          options=ExplicitOptions(energy_interval=0.01 * transit), contact=ContactSetup(pairs=(pair,)))
    return ref, mass, first, start, result


def mean_speeds(mass, first, step):
    v = step.node_fields["velocity"][:, 0]
    return mass[first] @ v[first] / mass[first].sum(), mass[~first] @ v[~first] / mass[~first].sum()


def push(ref, result):
    """Time [s] and the force [N] with which bar 2 pushes bar 1 back."""
    return result.contact["time"], -result.contact["pair_force"][:, 0, 0]


def test_two_equal_bars_end_on_exchange_their_speeds():
    ref, mass, first, start, result = bars(1.0)
    assert (ref["final_speed_1"], ref["final_speed_2"]) == (0.0, SPEED)
    v1, v2 = mean_speeds(mass, first, result.steps[-1])
    assert abs(v1) < SPEED_TOL * SPEED and v2 == pytest.approx(SPEED, rel=SPEED_TOL)
    time, force = push(ref, result)
    transit = ref["transit_time_1"]
    pushing = time[force > 0.05 * ref["contact_force"]]
    assert pushing[0] < 0.03 * transit and pushing[-1] == pytest.approx(ref["contact_time"], rel=CONTACT_TIME_TOL)  # 2 L / c
    plateau = (time > 0.5 * transit) & (time < 1.5 * transit)
    assert force[plateau].mean() == pytest.approx(ref["contact_force"], rel=FORCE_TOL)  # rho c v A / 2
    assert np.trapezoid(force, time) == pytest.approx(ref["impulse"], rel=0.02)
    # sideways the pair force is not zero: the split of the cells into tetrahedra has no mirror symmetry (measured 2.7 %)
    assert np.abs(result.contact["pair_force"][:, 0, 1:]).max() < 0.05 * ref["contact_force"]

    before, after = mass @ start, mass @ result.steps[-1].node_fields["velocity"]
    assert np.abs(after - before).max() < MOMENTUM_F32 * before[0]
    energy = result.energy
    assert energy["balance_error"].max() < 1e-3 and np.abs(energy["contact_energy_error"]).max() < 1e-4 * energy["kinetic"][0]
    assert energy["contact_friction"].max() == 0.0 and result.contact["active"][-1] == 0
    assert result.contact["released"].max() == 0 and result.contact["missed"].max() == 0


def test_a_short_bar_stops_on_a_long_one_and_leaves_it_ringing():
    ref, mass, first, start, result = bars(2.0)
    assert ref["restitution"] == pytest.approx(0.5) and ref["final_speed_2"] == pytest.approx(0.5 * SPEED)
    v1, v2 = mean_speeds(mass, first, result.steps[-1])
    assert abs(v1 - ref["final_speed_1"]) < SPEED_TOL * SPEED and abs(v2 - ref["final_speed_2"]) < SPEED_TOL * SPEED
    time, force = push(ref, result)
    pushing = time[force > 0.05 * ref["contact_force"]]
    assert pushing[-1] == pytest.approx(ref["contact_time"], rel=CONTACT_TIME_TOL)  # two transits of the short bar
    assert np.trapezoid(force, time) == pytest.approx(ref["impulse"], rel=0.02)
    # half of the energy now travels up and down the long bar as a wave
    mean_motion = 0.5 * (mass[first].sum() * v1**2 + mass[~first].sum() * v2**2)
    energy = result.energy
    ringing = energy["kinetic"][-1] + energy["strain"][-1] - mean_motion
    theory = ref["vibration_energy_1"] + ref["vibration_energy_2"]
    assert ringing + energy["viscous"][-1] == pytest.approx(theory, rel=0.03)  # bulk viscosity has taken 7 % of it by now
    assert 0.85 * theory < ringing < theory
    before, after = mass @ start, mass @ result.steps[-1].node_fields["velocity"]
    assert np.abs(after - before).max() < MOMENTUM_F32 * before[0]


def glancing_blocks(friction: float):
    """A cube that hits a second one off centre, both free, in double precision with the finite-strain model."""
    side, gap, speed = 0.02, 0.5e-3, 20.0
    mesh = join([box_mesh((side,) * 3, (2, 2, 2)), box_mesh((side,) * 3, (2, 2, 2), origin=(side + gap, 0.6 * side, 0.3 * side))])
    mats = {1: STEEL, 2: STEEL}
    mass = lumped_mass(mesh, mats)
    first = np.zeros(mesh.n_nodes, dtype=bool)
    first[np.unique(mesh.tets[mesh.tet_body == 1])] = True
    start = np.where(first[:, None], np.array([speed, 0.0, 0.0]), 0.0)
    duration = 1.6e-4
    pair = contact.SurfacePair(faces_a=tuple(range(1, 7)), faces_b=tuple(range(7, 13)), friction=friction)
    result = run_explicit(mesh, mats, duration=duration, initial_velocity=start, output_interval=duration / 4, dtype="float64",
                          options=ExplicitOptions(material_model="neo_hookean", energy_interval=duration / 200),
                          contact=ContactSetup(pairs=(pair,)))

    def momenta(step):
        x, v = mesh.nodes + step.node_fields["displacement"], step.node_fields["velocity"]
        return mass @ v, (mass[:, None] * np.cross(x, v)).sum(axis=0)

    return result, momenta(result.steps[0]), momenta(result.steps[-1])


def test_a_glancing_hit_without_friction_keeps_linear_and_angular_momentum():
    result, (p0, l0), (p1, l1) = glancing_blocks(0.0)
    force = np.linalg.norm(result.contact["pair_force"][:, 0], axis=1)
    assert force.max() > 0.0 and force[-1] == 0.0  # they met and have parted
    spin = result.steps[-1].node_fields["velocity"]
    assert np.abs(spin[:, 1]).max() > 0.5  # the hit set the cubes turning
    assert np.abs(p1 - p0).max() < 1e-12 * np.linalg.norm(p0)  # measured 1e-16
    assert np.abs(l1 - l0).max() < 1e-10 * np.linalg.norm(l0)  # measured 6e-14: the contact force is central
    energy = result.energy
    assert energy["balance_error"].max() < 1e-3
    kept = energy["kinetic"][-1] + energy["strain"][-1] + energy["viscous"][-1]  # bulk viscosity damps the ringing (1 %)
    assert kept == pytest.approx(energy["kinetic"][0], rel=2e-3) and energy["viscous"][-1] < 0.02 * energy["kinetic"][0]


def test_a_glancing_hit_with_friction_keeps_momentum_and_what_it_loses_went_into_friction():
    result, (p0, l0), (p1, l1) = glancing_blocks(0.2)
    assert np.abs(p1 - p0).max() < 1e-12 * np.linalg.norm(p0)
    # friction acts on the node and on the facet a penetration depth apart: a couple of that arm (measured 1.8e-4)
    assert np.abs(l1 - l0).max() < 1e-3 * np.linalg.norm(l0)
    energy = result.energy
    start = energy["kinetic"][0]
    assert 0.05 * start < energy["contact_friction"][-1] < 0.15 * start  # measured 8.9 %
    left = energy["kinetic"][-1] + energy["strain"][-1] + energy["viscous"][-1]
    assert left + energy["contact_friction"][-1] == pytest.approx(start, rel=2e-3)
    assert energy["balance_error"].max() < 1e-3 and result.contact["released"].max() == 0
