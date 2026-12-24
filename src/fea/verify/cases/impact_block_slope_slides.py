"""A block released on a slope above the friction angle slides with g (sin - mu cos)."""

from __future__ import annotations

import math
from pathlib import Path

from fea.verify import analytic

from . import _impact_block as blk
from ._impact import (
    TOL_IMPACT_FORCE_FAIL,
    TOL_IMPACT_FORCE_WARN,
    TOL_SLOPE_FAIL,
    TOL_SLOPE_WARN,
    at_point,
    contact_force,
    mean_velocity,
    motion_bands,
    relative_bands,
)
from ._spec import cite, closed_form
from .base import BenchmarkCase, GeometryFacts

CASE_ID = "impact_block_slope_slides"
PARAMS = blk.PARAMS
ANGLE = math.atan(blk.SLOPE_FRICTION) + math.radians(blk.SLOPE_OFFSET_DEG)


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
    step = duration / blk.OUTPUTS
    half = (blk.OUTPUTS // 2) * step
    source = cite(ref)
    bands = relative_bands(TOL_SLOPE_WARN, TOL_SLOPE_FAIL)
    accel = ref["acceleration"]
    formula = "a (t^2 / 2 - t t_r / 2 + t_r^2 / 6), a = g (sin(theta) - mu cos(theta)), t_r the ramp of gravity"
    (x_half, _), (x_end, v_end) = blk.ramped_slide(accel, half), blk.ramped_slide(accel, duration)
    targets = [
        closed_form("centre_ux_half_time", "displacement x (down the slope) of the centre of the block at half the run",
                    at_point("displacement", "x", centre, half), x_half, "m", bands, source, formula),
        closed_form("centre_ux_final", "displacement x (down the slope) of the centre of the block at the end of the run",
                    at_point("displacement", "x", centre), x_end, "m", bands, source, formula),
        closed_form("final_speed", "mean velocity x of the block at the end of the run", mean_velocity("block", "x"), v_end, "m/s",
                    bands, source, "g (sin(theta) - mu cos(theta)) (t - t_r / 2)"),
        closed_form("friction_force", "force x of the plane on the sliding block: mean after the ramp of gravity",
                    contact_force("wall_force", "x", "mean", blk.RAMP), -ref["friction_force"], "N",
                    motion_bands(ref["friction_force"], TOL_IMPACT_FORCE_WARN, TOL_IMPACT_FORCE_FAIL), source, "-mu m g cos(theta)"),
    ]
    study = blk.block_study(CASE_ID, duration=duration, output_interval=step, gravity=blk.slope_gravity(ANGLE), velocity=None,
                            friction=blk.SLOPE_FRICTION, ramp=True,
                            assumptions=[f"the plane is tilted by {math.degrees(ANGLE):.3f} degrees, stated as gravity turned "
                                         "in the axes of the plane", "the block is released from rest"])
    sensitivity = blk.SLOPE_FRICTION / (math.tan(ANGLE) - blk.SLOPE_FRICTION)
    return blk.block_case(
        __name__, CASE_ID, "Block sliding down a slope above the friction angle",
        "A soft 40 x 20 x 10 mm block starts from rest on a rigid plane with a friction coefficient of 0.2, tilted 5 degrees "
        "more than the friction angle atan(0.2) = 11.31 degrees. The slope is stated by turning gravity in the axes of the "
        "plane; gravity comes on over 10 ms. From then on the block slides down with the constant acceleration "
        "g (sin(theta) - mu cos(theta)).",
        study, targets, blk.SLOPE_FRICTION,
        [f"The acceleration is the small difference of gravity along the slope and friction: an error of 1 % in the "
         f"friction force changes it by {sensitivity:.1f} %. That is why the bands are those of a stress.",
         "The formula is for a rigid block. With a coefficient of 0.5 this elastic block chatters as it starts to slide: the "
         "normal force falls to zero again and again, the mean friction is 2.4 % below mu N and the block slides 14 % too far "
         "(measured with this project's explicit engine). At 0.2 it follows the formula."],
        [f"slope {math.degrees(ANGLE):.3f} degrees, acceleration {ref['acceleration']:.5f} m/s^2, slide "
         f"{x_end * 1e3:.4f} mm in {duration * 1e3:.0f} ms",
         f"results are needed at every run time / {blk.OUTPUTS}; the targets read output {blk.OUTPUTS // 2} and the last"],
    )
