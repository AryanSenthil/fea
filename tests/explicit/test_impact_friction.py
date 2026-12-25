"""Coulomb friction through the whole engine: a block sliding to a stop on a rigid plane, and on a slope around the friction angle."""

import numpy as np
import pytest
from explicit_cases import material

from fea.core.testing import box_mesh
from fea.explicit import ContactSetup, ExplicitOptions, lumped_mass, run_explicit
from fea.verify.analytic import sliding_block

contact = pytest.importorskip("fea.explicit.contact")
pytestmark = pytest.mark.gpu

STEEL = material(name="steel")
SIZE = (0.04, 0.02, 0.01)  # m: long and low, so that friction at the base does not tip it
MU = 0.3
SPEED = 2.0  # m/s
#: The block is to stop in this many periods of its own axial vibration, so that it moves as a rigid body.
STOP_PERIODS = 60.0
#: Measured: stopping distance 1.0014 of v^2 / (2 mu g), friction work 0.9935 of the kinetic energy.
STOP_TOL = 0.01
WORK_TOL = 0.02
#: A block released just above the friction angle may be this much faster than the rigid-block formula (see the test).
SLOW_SLIDE_EXCESS = 0.10
#: Multiple of the friction angle -> speed at the end with contact at (nodes, points): below the angle over the speed without
#: friction, above it over the speed of a rigid block. No damping. The warning of a run with friction and contact at points
#: (check contact_points_friction) quotes these.
NEAR_THE_ANGLE = {0.9: (0.0002, -0.0001), 0.95: (-0.0001, 0.0336), 1.05: (1.527, 1.669)}
#: A block counts as held below this share of the speed it would have without friction.
HELD = 2e-3


def block():
    mesh = box_mesh(SIZE, (4, 2, 1))
    return mesh, lumped_mass(mesh, {1: STEEL})


def gravity_for_the_stop() -> tuple[float, float]:
    """A gravity under which the block stops after ``STOP_PERIODS`` of its own vibration, and that time."""
    period = 2.0 * SIZE[0] / np.sqrt(STEEL.youngs_modulus / STEEL.density)
    stop = STOP_PERIODS * period
    return SPEED / (MU * stop), stop


def slide(mesh, gravity, duration, speed=0.0, dtype="float32", records=400, scheme=None):
    floor = contact.RigidWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), friction=MU)
    how = None if scheme is None else contact.ContactOptions(scheme=scheme)
    return run_explicit(
        mesh, {1: STEEL}, duration=duration, initial_velocity=(speed, 0.0, 0.0) if speed else None, output_interval=duration / 20, dtype=dtype,
        options=ExplicitOptions(body_acceleration=gravity, energy_interval=duration / records), contact=ContactSetup(walls=(floor,), options=how))


def tilted_gravity(g, settle, angle):
    """The weight comes on smoothly square to the plane; the part along the plane is switched on once the block rests."""
    def gravity(t):
        ramp = min(t / settle, 1.0)
        return np.array([g * np.sin(angle) if t >= settle else 0.0, 0.0, -g * np.cos(angle) * ramp * ramp * (3.0 - 2.0 * ramp)])

    return gravity


def centre(mass, step, field):
    return mass @ step.node_fields[field] / mass.sum()


def test_a_sliding_block_stops_after_the_distance_coulomb_friction_gives():
    mesh, mass = block()
    g, stop = gravity_for_the_stop()
    ref = sliding_block(SPEED, MU, gravity=g, mass=float(mass.sum()))
    assert ref["stopping_time"] == pytest.approx(stop)
    result = slide(mesh, (0.0, 0.0, -g), 1.5 * stop, SPEED)
    times = np.array([s.value for s in result.steps])
    x = np.array([centre(mass, s, "displacement")[0] for s in result.steps])
    v = np.array([centre(mass, s, "velocity")[0] for s in result.steps])
    assert x[-1] == pytest.approx(ref["stopping_distance"], rel=STOP_TOL)  # v^2 / (2 mu g)
    assert abs(v[-1]) < 2e-3 * SPEED and abs(x[-1] - x[-4]) < 1e-3 * x[-1]  # and it stays there
    half = 0.5 * stop
    assert np.interp(half, times, v) == pytest.approx(float(ref["velocity"](half)), rel=0.02)  # it slows down at mu g
    assert np.interp(half, times, x) == pytest.approx(float(ref["position"](half)), rel=0.01)

    energy = result.energy
    start = energy["kinetic"][0]
    assert energy["contact_friction"][-1] == pytest.approx(ref["friction_work"], rel=WORK_TOL)  # the kinetic energy went into friction
    assert energy["balance_error"].max() < 1e-3 and np.abs(energy["contact_energy_error"]).max() < 0.005 * start  # measured 0.24 %
    assert result.contact["released"].max() == 0 and result.contact["max_penetration"].max() < 1e-4 * SIZE[2]
    lift = np.ptp(result.steps[10].node_fields["displacement"][:, 2])
    assert lift < 1e-3 * SIZE[2]  # it slides flat: no tipping


def test_a_block_on_a_slope_holds_below_the_friction_angle_and_slides_above_it():
    mesh, mass = block()
    g, stop = gravity_for_the_stop()
    settle, duration = 0.1 * stop, 0.5 * stop

    def tilted(angle):
        return tilted_gravity(g, settle, angle)

    below = slide(mesh, tilted(0.8 * np.arctan(MU)), duration)
    moved, speed = centre(mass, below.steps[-1], "displacement")[0], centre(mass, below.steps[-1], "velocity")[0]
    pull = g * np.sin(0.8 * np.arctan(MU))
    free_fall = 0.5 * pull * (duration - settle) ** 2  # how far it would go without friction
    # it holds: it has given by the stretch of the stick spring (measured 0.04 micrometres) and rings on it a little
    assert 0.0 < moved < 1e-3 * free_fall and abs(speed) < 1e-2 * pull * (duration - settle)
    # sticking dissipates next to nothing: measured 2e-4 of what sliding that far would
    assert below.energy["contact_friction"][-1] < 1e-3 * MU * mass.sum() * g * free_fall

    angle = 1.2 * np.arctan(MU)
    ref = sliding_block(0.0, MU, slope_angle=angle, gravity=g, mass=float(mass.sum()))
    assert ref["holds"] == 0.0
    above = slide(mesh, tilted(angle), duration)
    time = duration - settle
    # g (sin - mu cos) t is a small difference of two forces, and this block has no damping: once friction acts it
    # chatters on the penalty springs (the normal force swings between 0.06 and 2.5 times the weight), and while it
    # slides slower than it vibrates, friction on some nodes turns round. Measured: 7.4 % more speed than the formula,
    # which is 1.3 % less friction. With a start speed the same slope agrees to 0.2 % (the next test).
    speed = centre(mass, above.steps[-1], "velocity")[0]
    assert float(ref["velocity"](time)) < speed < (1.0 + SLOW_SLIDE_EXCESS) * float(ref["velocity"](time))
    assert centre(mass, above.steps[-1], "displacement")[0] == pytest.approx(float(ref["position"](time)), rel=1.5 * SLOW_SLIDE_EXCESS)


@pytest.mark.parametrize("factor", [0.8, 1.0, 1.2])
def test_a_block_sliding_down_a_slope_slows_keeps_its_speed_or_speeds_up_around_the_friction_angle(factor):
    mesh, mass = block()
    g, stop = gravity_for_the_stop()
    angle, duration = factor * np.arctan(MU), 0.5 * stop
    ref = sliding_block(SPEED, MU, slope_angle=angle, gravity=g, mass=float(mass.sum()))
    result = slide(mesh, (g * np.sin(angle), 0.0, -g * np.cos(angle)), duration, SPEED)
    speed = centre(mass, result.steps[-1], "velocity")[0]
    assert speed == pytest.approx(float(ref["velocity"](duration)), rel=5e-3)  # measured within 0.2 %
    assert centre(mass, result.steps[-1], "displacement")[0] == pytest.approx(float(ref["position"](duration)), rel=2e-3)
    assert np.sign(round(speed - SPEED, 2)) == np.sign(factor - 1.0)  # slower below the friction angle, the same at it, faster above


@pytest.mark.parametrize("factor", sorted(NEAR_THE_ANGLE))
def test_near_the_friction_angle_contact_at_points_slips_sooner_and_slides_faster_than_contact_at_nodes(factor):
    """Friction with the contact method 'points' near the friction angle, against the default method on the same block.

    Both hold at 0.9 times the angle. At 0.95 times 'points' slides (3.4 % of the speed without friction) and 'nodes' holds.
    Just above the angle neither follows the rigid block, because this block has no damping and chatters on the penalty
    springs: 1.53 times its speed with 'nodes', 1.67 times with 'points'.
    """
    mesh, mass = block()
    g, stop = gravity_for_the_stop()
    settle, duration = 0.1 * stop, 0.5 * stop
    angle, time = factor * np.arctan(MU), duration - settle
    pull = g * np.sin(angle)
    scale = (pull if factor < 1.0 else pull - MU * g * np.cos(angle)) * time
    got = {}
    for scheme in ("nodes", "points"):
        result = slide(mesh, tilted_gravity(g, settle, angle), duration, scheme=scheme)
        assert result.contact["released"].max() == 0
        got[scheme] = centre(mass, result.steps[-1], "velocity")[0] / scale
    print(f"[measured] {factor:g} times the friction angle: nodes {got['nodes']:.4f}, points {got['points']:.4f}")
    for scheme, measured in zip(("nodes", "points"), NEAR_THE_ANGLE[factor], strict=True):
        assert got[scheme] == pytest.approx(measured, abs=max(0.15 * abs(measured), HELD / 4)), scheme
    if factor < 1.0:
        assert abs(got["nodes"]) < HELD and (abs(got["points"]) < HELD) == (factor <= 0.9)
    else:
        assert got["points"] > got["nodes"] > 1.0 + SLOW_SLIDE_EXCESS
