"""Coulomb friction through the whole engine: a block sliding to a stop on a rigid plane, on a slope around the friction angle, and
a slanted hit. Both contact methods ("nodes" and "points") are held to the same closed forms.

What the tests near the friction angle show (measured, 2026-12-25): the friction law is exact in both methods wherever a rigid block
is a fair reference. The block that slides far too fast just above the friction angle is an elastic block without damping. Steady
sliding with Coulomb friction makes such a block vibrate by itself (two of its modes merge into a growing one, as in a squealing
brake). Linearised about steady sliding, this block has a mode near 60 kHz with negative damping: 3.8 % of critical with "nodes"
and 5.8 % with "points" at the default penalty (4.6 % at 109 kHz with an almost rigid contact), which is a growth of 0.0042 and
0.0064 a time step; the runs grow by 0.0043 and 0.0062 a step. While the block slides slower than it vibrates, contact points
turn round and stick, and the friction it feels is below mu times the normal force. Mass damping above that negative damping,
or a pull that comes on without a jolt below the friction angle, gives the rigid block's answer.
"""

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
#: Mass damping [1/s] that stops the vibration that sliding feeds: 6.6 % of critical at its 60 kHz (alpha / (2 omega)), where it
#: needs 3.8 % ("nodes") and 5.8 % ("points") to stop growing.
CALM = 5.0e4
#: Multiple of the friction angle -> speed at the end over that of a rigid block with the same damping, (nodes, points), with CALM.
#: At 1.05 times the angle 1 % of that speed is 0.05 % of the friction force. The warning quotes these and UNDERDAMPED too.
DAMPED = {1.05: (1.0007, 0.9951), 1.2: (1.0001, 0.9992), 1.5: (1.0000, 0.9993)}
DAMPED_TOL = {1.05: 0.01, 1.2: 2e-3, 1.5: 2e-3}
#: With less damping than the vibration needs (2.6 % of critical), at 1.05 times the angle: (nodes, points). This is the kind of
#: run behind the "3.4 times too fast, damped block" of the first report on contact at points.
TOO_LITTLE_DAMPING = 2.0e4
UNDERDAMPED = (1.092, 3.336)
#: A slanted hit: tangential momentum lost over normal momentum gained, measured 0.29970 (nodes) and 0.29990 (points) of mu = 0.3.
HIT_TOL = 2e-3


def block():
    mesh = box_mesh(SIZE, (4, 2, 1))
    return mesh, lumped_mass(mesh, {1: STEEL})


def gravity_for_the_stop() -> tuple[float, float]:
    """A gravity under which the block stops after ``STOP_PERIODS`` of its own vibration, and that time."""
    period = 2.0 * SIZE[0] / np.sqrt(STEEL.youngs_modulus / STEEL.density)
    stop = STOP_PERIODS * period
    return SPEED / (MU * stop), stop


def slide(mesh, gravity, duration, speed=0.0, dtype="float32", records=400, scheme=None, damping=0.0, velocity=None, **how):
    """The block on a rough rigid plane through z = 0. ``how``: other contact options (penalty); ``velocity``: start velocity."""
    floor = contact.RigidWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), friction=MU)
    options = None if scheme is None and not how else contact.ContactOptions(scheme=scheme or contact.DEFAULT_SCHEME, **how)
    start = velocity if velocity is not None else ((speed, 0.0, 0.0) if speed else None)
    return run_explicit(
        mesh, {1: STEEL}, duration=duration, initial_velocity=start, output_interval=duration / 20, dtype=dtype,
        options=ExplicitOptions(body_acceleration=gravity, energy_interval=duration / records, mass_damping=damping),
        contact=ContactSetup(walls=(floor,), options=options))


def tilted_gravity(g, settle, angle, rise=0.0):
    """The weight comes on smoothly square to the plane; the part along the plane is switched on once the block rests (a jolt),
    or comes on smoothly over the time ``rise`` after that."""
    def gravity(t):
        ramp = min(t / settle, 1.0)
        along = float(t >= settle)
        if rise > 0.0:
            part = min(max((t - settle) / rise, 0.0), 1.0)
            along = part * part * (3.0 - 2.0 * part)
        return np.array([g * np.sin(angle) * along if along else 0.0, 0.0, -g * np.cos(angle) * ramp * ramp * (3.0 - 2.0 * ramp)])

    return gravity


def centre(mass, step, field):
    return mass @ step.node_fields[field] / mass.sum()


@pytest.mark.parametrize("scheme", contact.SCHEMES)
def test_a_sliding_block_stops_after_the_distance_coulomb_friction_gives(scheme):
    # Measured with contact at points: stopping distance 1.0007 of v^2 / (2 mu g), friction work 0.9982 of the kinetic energy.
    mesh, mass = block()
    g, stop = gravity_for_the_stop()
    ref = sliding_block(SPEED, MU, gravity=g, mass=float(mass.sum()))
    assert ref["stopping_time"] == pytest.approx(stop)
    result = slide(mesh, (0.0, 0.0, -g), 1.5 * stop, SPEED, scheme=scheme)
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


@pytest.mark.parametrize("scheme", contact.SCHEMES)
@pytest.mark.parametrize("factor", [0.8, 1.0, 1.2])
def test_a_block_sliding_down_a_slope_slows_keeps_its_speed_or_speeds_up_around_the_friction_angle(factor, scheme):
    # It slides far faster than it vibrates, so every contact slides one way and friction is mu times the normal force however that
    # force swings (it swings between 0 and 3.5 times the weight here, with both methods: the weight comes on at once).
    mesh, mass = block()
    g, stop = gravity_for_the_stop()
    angle, duration = factor * np.arctan(MU), 0.5 * stop
    ref = sliding_block(SPEED, MU, slope_angle=angle, gravity=g, mass=float(mass.sum()))
    result = slide(mesh, (g * np.sin(angle), 0.0, -g * np.cos(angle)), duration, SPEED, scheme=scheme)
    speed = centre(mass, result.steps[-1], "velocity")[0]
    assert speed == pytest.approx(float(ref["velocity"](duration)), rel=5e-3)  # measured within 0.22 % (nodes) and 0.08 % (points)
    assert centre(mass, result.steps[-1], "displacement")[0] == pytest.approx(float(ref["position"](duration)), rel=2e-3)
    assert np.sign(round(speed - SPEED, 2)) == np.sign(factor - 1.0)  # slower below the friction angle, the same at it, faster above


@pytest.mark.parametrize("factor", sorted(NEAR_THE_ANGLE))
def test_near_the_friction_angle_contact_at_points_slips_sooner_and_slides_faster_than_contact_at_nodes(factor):
    """Friction with the contact method 'points' near the friction angle, against the default method on the same block, when the
    pull comes on with a jolt and nothing damps the block.

    Both hold at 0.9 times the angle. At 0.95 times 'points' slides (3.4 % of the speed without friction) and 'nodes' holds.
    Just above the angle neither follows the rigid block: 1.53 times its speed with 'nodes', 1.67 times with 'points'.

    The cause is the block's own vibration, which sliding feeds (see the top of this file), not the friction law: a contact 200
    and 800 times stiffer gives 1.73 and 1.74 ('nodes'), 1.82 and 1.84 ('points') at 1.05 times the angle, and a run three times
    as long gives 1.36 and 1.43. The jolt makes most contacts slide at once; below the friction angle that vibration then dies
    with 'nodes' and grows with 'points', whose growth is the faster one on this mesh at this penalty (5.8 against 3.8 % of
    critical per cycle). On a mesh twice as fine both slip at 0.95 times the angle (3.8 and 11 % of the speed without friction).
    The tests below hold what stops it.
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



@pytest.mark.parametrize("scheme", contact.SCHEMES)
def test_just_below_the_friction_angle_a_stiffer_contact_holds_the_block_with_both_methods(scheme):
    # Where 'points' slips at the default penalty (0.95 times the friction angle, the pull coming on with a jolt). With four times
    # the penalty the vibration that sliding feeds no longer outgrows the sticking: measured 2e-5 of the speed without friction.
    mesh, mass = block()
    g, stop = gravity_for_the_stop()
    settle, duration = 0.1 * stop, 0.5 * stop
    angle = 0.95 * np.arctan(MU)
    result = slide(mesh, tilted_gravity(g, settle, angle), duration, scheme=scheme, penalty=4.0 * contact.DEFAULT_PENALTY)
    assert abs(centre(mass, result.steps[-1], "velocity")[0]) < HELD / 4 * g * np.sin(angle) * (duration - settle)


@pytest.mark.parametrize("scheme", contact.SCHEMES)
@pytest.mark.parametrize("factor", [0.95, 0.98])
def test_a_pull_that_comes_on_smoothly_is_held_below_the_friction_angle_by_both_methods(factor, scheme):
    # No jolt, so no contact slides, and nothing feeds a vibration: the block holds up to 0.98 times the friction angle without any
    # damping. Measured: 9e-5 of the speed without friction at most, moved 0.03 micrometres (the stretch of the stick springs).
    mesh, mass = block()
    g, stop = gravity_for_the_stop()
    settle, duration = 0.1 * stop, 0.5 * stop
    angle = factor * np.arctan(MU)
    result = slide(mesh, tilted_gravity(g, settle, angle, rise=settle), duration, scheme=scheme)
    free = g * np.sin(angle) * (duration - 1.5 * settle)  # the speed without friction: the smooth step is worth half its length
    assert abs(centre(mass, result.steps[-1], "velocity")[0]) < HELD / 4 * free
    assert 0.0 < centre(mass, result.steps[-1], "displacement")[0] < 1e-7 and result.contact["released"].max() == 0
    push = result.contact["wall_force"][result.contact["time"] > 2.0 * settle, 0, 2] / (mass.sum() * g * np.cos(angle))
    assert 0.99 < push.min() and push.max() < 1.01  # the normal force stays at the weight: measured within 0.5 %


@pytest.mark.parametrize("scheme", contact.SCHEMES)
@pytest.mark.parametrize("factor", [0.9, 0.98, *sorted(DAMPED)])
def test_a_damped_block_holds_below_the_friction_angle_and_slides_as_a_rigid_block_above_it(factor, scheme):
    """The closed form of a rigid block with mass damping alpha, the pull switched on at once: at rest below the friction angle;
    above it dv/dt = g (sin - mu cos) - alpha v, so v = g (sin - mu cos) (1 - exp(-alpha t)) / alpha.

    The damping stops the vibration that sliding feeds; with it both methods give the rigid block's speed to 0.5 % at 1.05 times
    the friction angle (0.03 % of the friction force) and to 0.1 % further up."""
    mesh, mass = block()
    g, stop = gravity_for_the_stop()
    settle, duration = 0.1 * stop, 0.5 * stop
    angle, time = factor * np.arctan(MU), duration - settle
    result = slide(mesh, tilted_gravity(g, settle, angle), duration, scheme=scheme, damping=CALM)
    speed = centre(mass, result.steps[-1], "velocity")[0]
    gain = (1.0 - np.exp(-CALM * time)) / CALM
    assert result.contact["released"].max() == 0
    if factor < 1.0:
        assert abs(speed) < 1e-4 * g * np.sin(angle) * gain  # measured 2e-6 of the speed the pull alone would give
        return
    rigid = g * (np.sin(angle) - MU * np.cos(angle)) * gain
    print(f"[measured] damped, {factor:g} times the friction angle, {scheme}: {speed / rigid:.4f} of the rigid block's speed")
    assert speed == pytest.approx(rigid, rel=DAMPED_TOL[factor])
    assert speed / rigid == pytest.approx(DAMPED[factor][contact.SCHEMES.index(scheme)], abs=DAMPED_TOL[factor] / 4)


def test_with_too_little_damping_contact_at_points_slides_three_times_too_fast_just_above_the_friction_angle():
    """The fault that keeps 'points' from being the default, as measured: damping that is enough for 'nodes' (it needs 3.8 % of
    critical at the 60 kHz of the vibration, and gets 2.6 %, which holds it to 9 %) is not enough for 'points' (5.8 %). The
    vibration then costs 'points' 8 % of the friction force, which at 1.05 times the friction angle is 3.3 times the speed."""
    mesh, mass = block()
    g, stop = gravity_for_the_stop()
    settle, duration = 0.1 * stop, 0.5 * stop
    angle, time = 1.05 * np.arctan(MU), duration - settle
    rigid = g * (np.sin(angle) - MU * np.cos(angle)) * (1.0 - np.exp(-TOO_LITTLE_DAMPING * time)) / TOO_LITTLE_DAMPING
    got = [centre(mass, slide(mesh, tilted_gravity(g, settle, angle), duration, scheme=scheme, damping=TOO_LITTLE_DAMPING).steps[-1], "velocity")[0] / rigid
           for scheme in contact.SCHEMES]
    print(f"[measured] damping {TOO_LITTLE_DAMPING:g} 1/s, 1.05 times the friction angle: nodes {got[0]:.4f}, points {got[1]:.4f}")
    for measured, expected in zip(got, UNDERDAMPED, strict=True):
        assert measured == pytest.approx(expected, rel=0.15)
    assert got[1] > 2.5 and got[0] < 1.0 + SLOW_SLIDE_EXCESS


@pytest.mark.parametrize("scheme", contact.SCHEMES)
def test_a_slanted_hit_takes_mu_times_the_normal_momentum_out_of_the_sliding(scheme):
    """The block hits the plane flat at 1 m/s while it moves along it at 4 m/s, fast enough to slide all through the contact. Every
    contact is then at the limit, so the plane takes mu times the momentum along itself that it gives square to itself: the
    closed form for any body, elastic or not."""
    lifted = box_mesh(SIZE, (4, 2, 1), origin=(0.0, 0.0, 1.0e-6))
    mass = lumped_mass(lifted, {1: STEEL})
    along, down = 4.0, 1.0
    transit = SIZE[2] / np.sqrt(STEEL.youngs_modulus / STEEL.density)
    result = slide(lifted, None, 40.0 * transit, scheme=scheme, velocity=(along, 0.0, -down), records=800)
    after = centre(mass, result.steps[-1], "velocity")
    assert result.contact["active"][-1] == 0 and after[2] > 0.9 * down  # it has left the plane: measured 0.934 and 0.975 of the speed
    lost, gained = along - after[0], down + after[2]
    assert lost / gained == pytest.approx(MU, rel=HIT_TOL)
    impulse = result.contact["wall_impulse"][-1, 0]
    assert -impulse[0] / impulse[2] == pytest.approx(MU, rel=HIT_TOL) and abs(impulse[1]) < 0.01 * impulse[2]
    assert impulse[2] == pytest.approx(mass.sum() * gained, rel=1e-5)  # what the plane gave is what the block has
    assert np.abs(result.energy["contact_energy_error"]).max() < 1e-3 * result.energy["kinetic"][0]  # measured 7e-5
