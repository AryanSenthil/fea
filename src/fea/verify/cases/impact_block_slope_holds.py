"""A block released on a slope below the friction angle stays where it is."""

from __future__ import annotations

import math
from pathlib import Path

from fea.verify import analytic

from . import _impact_block as blk
from ._impact import TOL_IMPACT_FORCE_FAIL, TOL_IMPACT_FORCE_WARN, at_point, contact_force, motion_bands
from ._spec import cite, closed_form
from .base import BenchmarkCase, GeometryFacts

CASE_ID = "impact_block_slope_holds"
PARAMS = blk.PARAMS
ANGLE = math.atan(blk.SLOPE_FRICTION) - math.radians(blk.SLOPE_OFFSET_DEG)
#: A held block may creep by these shares of the distance it would slide without friction.
TOL_HOLD_WARN = 0.002
TOL_HOLD_FAIL = 0.01


def build_geometry(out_dir: Path, *, length: float, width: float, height: float) -> Path:
    return blk.write_block(out_dir, CASE_ID, length, width, height)


def geometry_facts(*, length: float, width: float, height: float) -> GeometryFacts:
    return blk.block_facts(length, width, height)


def reference() -> analytic.Reference:
    return analytic.sliding_block(0.0, blk.SLOPE_FRICTION, slope_angle=ANGLE, gravity=blk.GRAVITY, mass=blk.mass())


def case() -> BenchmarkCase:
    ref = reference()
    centre = blk.block_points(**PARAMS)["centre"]
    duration = blk.SLOPE_DURATION
    free_slide = blk.ramped_slide(blk.GRAVITY * math.sin(ANGLE), duration)[0]  # what the block would move without friction
    source = cite(ref)
    weight = blk.mass() * blk.GRAVITY
    targets = [
        closed_form("centre_ux_held", "displacement x (down the slope) of the centre of the block at the end of the run",
                    at_point("displacement", "x", centre), float(ref["position"](duration)), "m",
                    motion_bands(free_slide, TOL_HOLD_WARN, TOL_HOLD_FAIL), source,
                    "0: tan(theta) < mu, so friction holds the block"),
        closed_form("holding_friction_force", "force x of the plane on the resting block: mean after the ramp of gravity",
                    contact_force("wall_force", "x", "mean", blk.RAMP), -weight * math.sin(ANGLE), "N",
                    motion_bands(weight * math.sin(ANGLE), TOL_IMPACT_FORCE_WARN, TOL_IMPACT_FORCE_FAIL), source,
                    "-m g sin(theta), less than the limit mu m g cos(theta)"),
        closed_form("normal_force", "force z of the plane on the block: mean after the ramp of gravity",
                    contact_force("wall_force", "z", "mean", blk.RAMP), ref["normal_force"], "N",
                    motion_bands(ref["normal_force"], TOL_IMPACT_FORCE_WARN, TOL_IMPACT_FORCE_FAIL), source, "m g cos(theta)"),
    ]
    study = blk.block_study(CASE_ID, duration=duration, output_interval=duration / blk.OUTPUTS,
                            gravity=blk.slope_gravity(ANGLE), velocity=None, friction=blk.SLOPE_FRICTION, ramp=True,
                            assumptions=[f"the plane is tilted by {math.degrees(ANGLE):.3f} degrees, stated as gravity turned "
                                         "in the axes of the plane", "the block is released from rest"])
    return blk.block_case(
        __name__, CASE_ID, "Block held by friction on a slope below the friction angle",
        "A soft 40 x 20 x 10 mm block lies at rest on a rigid plane with a friction coefficient of 0.2, tilted 5 degrees "
        "less than the friction angle atan(0.2) = 11.31 degrees. The slope is stated by turning gravity in the axes of the "
        "plane; gravity comes on over 10 ms. Friction holds the block: it does not move.",
        study, targets, blk.SLOPE_FRICTION,
        ["Put on at once, the weight makes the normal force swing, the friction limit swings with it, and the block creeps "
         "each time the limit dips below the pull of gravity (0.084 mm in 60 ms at a coefficient of 0.5, measured with this "
         "project's explicit engine). The ramp of gravity removes that.",
         "A regularised friction law (one that needs a little sliding speed to build its force) lets the block drift "
         "for ever: that is what this case is for."],
        [f"slope {math.degrees(ANGLE):.3f} degrees, friction angle {math.degrees(ref['friction_angle']):.3f} degrees; without "
         f"friction the block would slide {free_slide * 1e3:.3f} mm in {duration * 1e3:.0f} ms"],
    )
