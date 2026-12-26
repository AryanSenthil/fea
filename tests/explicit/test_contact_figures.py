"""Figures that the comments of the contact module state, held with the values measured when this was written.

The comments named a report of the builders for them, and that report is not in the repository. Where another test already holds
a figure, the comment now names that test. The figures that had none are held here: the step a wall contact costs, the contact
frequency at the first touch that ``PAIR_FREQUENCY_FACTOR`` stands for, and the two reasons for "nodes" as the default scheme that
can be measured (how deep the foot of a Taylor bar goes behind the wall, how far a block slides just above the friction angle,
and how well it keeps its speed there when it starts with one).
A test here that fails because a figure moved says: the comment in ``fea.explicit.contact`` that names it is out of date.

Every run below sets the penalty by name (``PENALTY``), and the limits about the figures of the two schemes are five percent
either way: the comments give two or three digits, and each of these runs came out the same to five digits in three or four
runs on one card. What another card or version of Warp does to them was not measured: the five percent are room for that.
"""

import math

import numpy as np
import pytest
import test_impact_friction as slope
import test_impact_wall as rod
from test_contact_limits import A_BOTTOM, B_TOP, SIDE, true_and_reported
from test_contact_support import Particles, merge, placed, rotation, two_boxes

from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import ContactSetup, ExplicitOptions, run_explicit, run_explicit_study
from fea.explicit.contact import PAIR_FREQUENCY_FACTOR, ContactOptions, RigidWall, SurfacePair
from fea.explicit.contact_surface import exterior_faces
from fea.verify.analytic import sliding_block

#: The penalty the comments speak of. It is the default today; the figures below are those of this value, whatever the default.
PENALTY = 0.05
FIRST_TOUCH = 0.01  # of the cut-off depth


# ------------------------------------------------------------------------------- what a contact costs in time step
def test_a_penalty_of_a_twentieth_lowers_the_stable_step_of_a_node_on_a_wall_by_2_4_percent():
    # closed form: the contact adds the penalty to the frequency squared, so the step falls to 1 / sqrt(1 + penalty)
    assert 1.0 - 1.0 / math.sqrt(1.0 + PENALTY) == pytest.approx(0.0241, abs=5e-5)
    mesh = box_mesh((SIDE,) * 3, (2, 2, 2), origin=(0.0, 0.0, -1.0e-6))  # the bottom face starts a micrometre behind the wall
    stable = Particles(mesh).stable_dt
    p = Particles(mesh, walls=[RigidWall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), penalty=PENALTY)], options=ContactOptions(initial_penetration="allow"),
                  element_bound=stable)
    assert p.contact.limit_dt(stable) == pytest.approx(stable / math.sqrt(1.0 + PENALTY), rel=1e-12)  # what the solver plans with
    p.run(0.5 * stable, 1)
    # what the device found with the nodes on the wall. Measured 1.5e-6 below the closed form: it counts the frequency in whole
    # units and rounds up
    assert p.bound == pytest.approx(stable / math.sqrt(1.0 + PENALTY), rel=1.5e-5)
    assert p.bound <= stable / math.sqrt(1.0 + PENALTY)


# --------------------------------------------------------------- the contact frequency of a pair at the first touch
def first_touch(rng, kind: str):
    """Two boxes of one density that have just met, without friction: face on face, or an edge or a corner on a face, at a random
    offset and with one to three elements along an edge on either side. The scenes of ``test_contact_limits.random_scene`` at
    a hundredth of the cut-off depth."""
    na, nb = (int(n) for n in rng.integers(1, 4, 2))
    dx, dy = rng.uniform(0.0, 0.4 * SIDE, 2)
    depth = FIRST_TOUCH * 0.5 * SIDE / max(na, nb)
    if kind == "face":
        mesh = two_boxes((SIDE,) * 3, (na,) * 3, (dx, dy, SIDE - depth), (1.4 * SIDE, 1.4 * SIDE, SIDE), (nb,) * 3, (0.0, 0.0, 0.0))
        return mesh, SurfacePair([A_BOTTOM], [B_TOP])
    turn = rotation("x", np.pi / 4) if kind == "edge" else rotation("x", 0.04) @ rotation("y", 0.03)
    upper = placed(box_mesh((SIDE,) * 3, (na,) * 3), turn @ rotation("z", 0.2))
    upper = placed(upper, shift=(dx, dy, SIDE - depth - upper.nodes[:, 2].min()))
    mesh = merge([upper, box_mesh((1.6 * SIDE, 1.6 * SIDE, SIDE), (nb,) * 3)])
    faces = exterior_faces(mesh)
    return mesh, SurfacePair(faces[:6], faces[6:])


# The range of the contact frequency squared over the penalty times the element frequency squared, in the 24 scenes of each kind
# below, and in the scenes of that kind at this depth, without friction and with one density, of a sweep of 3000 random scenes
# (seed 1001, not kept). The limits are the wider of the two with a twentieth of room: the comment gives the range, so the test
# holds the range and not ten times it.
@pytest.mark.parametrize("kind, lowest, highest", [
    ("face", 1.3, 2.2),  # measured here 1.45 to 2.03; in the sweep 1.39 to 2.03 (58 scenes)
    ("edge", 0.38, 1.05),  # measured here 0.49 to 0.99; in the sweep 0.40 to 0.99 (25 scenes)
    ("corner", 0.49, 1.05),  # measured here 0.72 to 1.00; in the sweep 0.52 to 1.00 (30 scenes)
])
def test_the_contact_frequency_of_a_pair_at_the_first_touch(kind, lowest, highest):
    rng, seen = np.random.default_rng(7), []
    for _ in range(24):
        mesh, pair = first_touch(rng, kind)
        true, reported = true_and_reported(mesh, pair)
        assert true <= reported  # the bound of the device is above it
        seen.append(true / PENALTY)
    assert lowest < min(seen) and max(seen) < highest
    assert max(seen) < PAIR_FREQUENCY_FACTOR  # what the step allows for before the touch covers these


def test_a_node_on_a_node_has_twice_the_penalty_and_like_meshes_stay_near_it():
    def factor(cells, lower, lower_cells, dx, dy):
        mesh = two_boxes((SIDE,) * 3, (cells,) * 3, (dx, dy, SIDE - 1.0e-6), (lower * SIDE, lower * SIDE, SIDE), lower_cells, (0.0, 0.0, 0.0))
        return true_and_reported(mesh, SurfacePair([A_BOTTOM], [B_TOP]))[0] / PENALTY

    assert factor(2, 1.0, (2, 2, 2), 0.0, 0.0) == pytest.approx(2.0, rel=1e-6)  # measured 2.000000004
    # elements of one size on both sides (the lower box twice as wide, with twice the cells), three cells a side, at five offsets:
    # measured 1.89 to 2.00
    offsets = ((0.0, 0.0), (0.0013, 0.0021), (0.004, 0.001), (0.0031, 0.0047), (0.005, 0.005))
    same = [factor(3, 2.0, (6, 6, 3), dx, dy) for dx, dy in offsets]
    assert 1.8 < min(same) and max(same) < 2.1
    # the lower elements 1.4 times wider: measured 1.93 to 2.32
    wider = [factor(3, 1.4, (3, 3, 3), dx, dy) for dx, dy in offsets]
    assert 1.8 < min(wider) and max(wider) < 2.45


def test_one_layer_of_flat_wide_elements_under_fine_ones_has_more_than_the_step_allows_for_before_the_touch():
    # The lower box is one layer of elements a sixteenth of the side high and 1.4 sides wide; the upper box has four cells a side.
    # Measured: 3.85 times the penalty, where the step allows for 3 before the touch; the device bound is 9.4 times the penalty.
    # So the factor is not a bound: at the touch the bound of the device takes over, the step falls and the chunk is repeated.
    mesh = two_boxes((SIDE,) * 3, (4,) * 3, (0.0013, 0.0021, SIDE / 16 - 1.0e-6), (1.4 * SIDE, 1.4 * SIDE, SIDE / 16), (1, 1, 1), (0.0, 0.0, 0.0))
    true, reported = true_and_reported(mesh, SurfacePair([A_BOTTOM], [B_TOP]))
    assert PAIR_FREQUENCY_FACTOR < true / PENALTY < 4.3
    assert true < reported


# ------------------------------------------------------------------- the reasons for "nodes" as the default scheme
@pytest.mark.gpu
def test_the_foot_of_a_taylor_bar_goes_less_deep_behind_the_wall_with_contact_at_nodes():
    # The copper rod of ``test_impact_wall`` for a quarter of its time. Measured: the deepest node of the foot is 35.18 micrometres
    # behind the wall with "nodes" and 74.17 with "points" (after the whole 80 microseconds 32.6 and 142.7, which no test
    # repeats); the largest depth of the records is 61.58 and 105.24 micrometres.
    # The figures are those of this penalty. Measured with others, which no test repeats: 57.8 and 101.7 micrometres at 0.03,
    # 18.0 and 32.2 at 0.1.
    copper = rod.taylor_study(True).materials[0].material
    mesh = rod.quarter_cylinder(rod.ROD_RADIUS, rod.ROD_LENGTH, 2, 20)
    foot = mesh.face_nodes(BOX_FACES["z0"])
    deepest, recorded = {}, {}
    for scheme in ("nodes", "points"):
        study = rod.taylor_study(False)
        study.transient.duration, study.transient.output_interval = rod.ROD_TIME / 4, rod.ROD_TIME / 4
        study.solver.extra["explicit_contact_scheme"] = scheme
        study.solver.extra["explicit_contact_penalty"] = PENALTY
        result = run_explicit_study(mesh, study, {1: copper})
        assert result.summary["completed"] and {c.name: c.status for c in result.checks}["contact_penetration"] == "pass"
        deepest[scheme] = -(mesh.nodes + result.steps[-1].node_fields["displacement"])[foot, 2].min()
        recorded[scheme] = result.summary["contact"]["max_penetration"]
    assert deepest["nodes"] == pytest.approx(35.2e-6, rel=0.05) and deepest["points"] == pytest.approx(74.2e-6, rel=0.05)
    assert recorded["nodes"] == pytest.approx(61.6e-6, rel=0.05) and recorded["points"] == pytest.approx(105.2e-6, rel=0.05)


def on_the_slope(scheme: str, speed: float):
    """The block of ``test_impact_friction`` on a plane at 1.05 times the friction angle, with contact at ``scheme``. ``speed``
    0: let go once it rests, without damping; else started with that speed along the plane. Returns the distance it went and
    its speed at the end, each over that of the closed form."""
    mesh, mass = slope.block()
    g, stop = slope.gravity_for_the_stop()
    settle, duration, angle = 0.1 * stop, 0.5 * stop, 1.05 * np.arctan(slope.MU)

    def let_go(t):
        ramp = min(t / settle, 1.0)
        return np.array([g * np.sin(angle) if t >= settle else 0.0, 0.0, -g * np.cos(angle) * ramp * ramp * (3.0 - 2.0 * ramp)])

    ref = sliding_block(speed, slope.MU, slope_angle=angle, gravity=g, mass=float(mass.sum()))
    assert ref["holds"] == 0.0
    floor = RigidWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), friction=slope.MU, penalty=PENALTY)
    result = run_explicit(
        mesh, {1: slope.STEEL}, duration=duration, initial_velocity=(speed, 0.0, 0.0) if speed else None, output_interval=duration / 20,
        dtype="float32", contact=ContactSetup(walls=(floor,), options=ContactOptions(scheme=scheme)),
        options=ExplicitOptions(body_acceleration=(g * np.sin(angle), 0.0, -g * np.cos(angle)) if speed else let_go, energy_interval=duration / 400))
    time = duration if speed else duration - settle
    return (slope.centre(mass, result.steps[-1], "displacement")[0] / float(ref["position"](time)),
            slope.centre(mass, result.steps[-1], "velocity")[0] / float(ref["velocity"](time)))


@pytest.mark.gpu
def test_let_go_just_above_the_friction_angle_a_block_slides_too_far_and_further_with_contact_at_points():
    # Measured: 1.458 times the distance of the closed form with "nodes" and 1.868 times with "points"; the speed at the end 1.527
    # and 1.669 times.
    # Not held by a test: with stiffness damping the two are closer (measured 1.23 and 1.42 at a damping ratio of 0.05 of the
    # first axial mode, 1.20 and 1.24 at 0.3). And the figures are those of this penalty: measured 1.35 and 1.53 at 0.03, 1.22
    # and 1.25 at 0.1, 1.35 and 1.25 at 0.2, where "points" is the closer one.
    far, fast = zip(*(on_the_slope(scheme, 0.0) for scheme in ("nodes", "points")), strict=True)
    assert far[0] == pytest.approx(1.458, rel=0.05) and far[1] == pytest.approx(1.868, rel=0.05)
    assert fast[0] == pytest.approx(1.527, rel=0.05) and fast[1] == pytest.approx(1.669, rel=0.05)


@pytest.mark.gpu
def test_with_a_start_speed_on_that_slope_contact_at_points_keeps_the_speed_of_the_closed_form_closer():
    # The same slope, the block started at 2 m/s. Measured, the speed at the end against the closed form: 0.206 % too fast with
    # "nodes", 0.077 % too slow with "points" (the distance: 0.003 % short and 0.002 % long). The limits are a quarter either
    # way: these are errors of a thousandth and less of a float32 run, and a quarter still tells 0.2 % from 0.08 %.
    # The figures are those of this penalty. Measured with others, which no test repeats: 0.32 % and 0.43 % too fast at 0.03,
    # 0.05 % and 0.10 % too fast at 0.1, 0.03 % too fast and 0.12 % too slow at 0.2: there "nodes" is the closer one.
    (far_nodes, fast_nodes), (far_points, fast_points) = (on_the_slope(scheme, slope.SPEED) for scheme in ("nodes", "points"))
    assert fast_nodes - 1.0 == pytest.approx(2.06e-3, rel=0.25) and fast_points - 1.0 == pytest.approx(-0.77e-3, rel=0.25)
    assert abs(far_nodes - 1.0) < 3.0e-4 and abs(far_points - 1.0) < 3.0e-4  # measured 3.3e-5 and 2.0e-5
