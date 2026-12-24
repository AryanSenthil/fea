"""A block sliding on a level plane with Coulomb friction: stopping distance and time."""

from __future__ import annotations

from pathlib import Path

from fea.core.geometry import BodiesByName
from fea.core.results import BodyMean, HistoryValue
from fea.verify import analytic

from . import _impact_block as blk
from ._impact import (
    TOL_ENERGY_FAIL,
    TOL_ENERGY_WARN,
    TOL_EVENT_TIME_FAIL,
    TOL_EVENT_TIME_WARN,
    TOL_IMPACT_FORCE_FAIL,
    TOL_IMPACT_FORCE_WARN,
    at_point,
    contact_force,
    motion_bands,
    relative_bands,
)
from ._spec import cite, closed_form
from .base import BenchmarkCase, GeometryFacts

CASE_ID = "impact_sliding_block"
PARAMS = blk.PARAMS
SPEED = 0.3  # m/s along +x at t = 0
#: The run lasts this many outputs; the block stands still from output ``blk.OUTPUTS`` on.
RUN_OUTPUTS = 50
#: The block counts as stopped when its mean speed stays below this share of the start speed: a soft block keeps
#: trembling after it has stopped, so the moment its speed is exactly zero cannot be read.
STOPPED_SHARE = 0.05


def build_geometry(out_dir: Path, *, length: float, width: float, height: float) -> Path:
    return blk.write_block(out_dir, CASE_ID, length, width, height)


def geometry_facts(*, length: float, width: float, height: float) -> GeometryFacts:
    return blk.block_facts(length, width, height)


def reference() -> analytic.Reference:
    return analytic.sliding_block(SPEED, blk.FRICTION, gravity=blk.GRAVITY, mass=blk.mass())


def case() -> BenchmarkCase:
    ref = reference()
    centre = blk.block_points(**PARAMS)["centre"]
    stop_time, stop_distance = ref["stopping_time"], ref["stopping_distance"]
    step = stop_time / blk.OUTPUTS
    half = (blk.OUTPUTS // 2) * step
    source = cite(ref)
    weight = blk.mass() * blk.GRAVITY
    sliding = (0.1 * stop_time, 0.9 * stop_time)
    targets = [
        closed_form("centre_ux_half_way", "displacement x of the centre of the block at half the stopping time",
                    at_point("displacement", "x", centre, half), float(ref["position"](half)), "m",
                    motion_bands(stop_distance), source, "v t - mu g t^2 / 2 = (3/4) v^2 / (2 mu g)"),
        closed_form("centre_ux_at_rest", "displacement x of the centre of the block after it has come to rest (the "
                    "stopping distance)", at_point("displacement", "x", centre), stop_distance, "m",
                    motion_bands(stop_distance), source, "v^2 / (2 mu g)"),
        closed_form("stopping_time", f"last time at which the mean speed x of the block is above {STOPPED_SHARE:g} of its start",
                    HistoryValue(series=BodyMean(field="velocity", component="x", bodies=BodiesByName(names=["block"])),
                                 reduce="last_time", level=STOPPED_SHARE * SPEED),
                    (1 - STOPPED_SHARE) * stop_time, "s", relative_bands(TOL_EVENT_TIME_WARN, TOL_EVENT_TIME_FAIL), source,
                    f"(1 - {STOPPED_SHARE:g}) v / (mu g)"),
        closed_form("friction_force", "force x of the plane on the sliding block: mean over 10 to 90 % of the stopping time",
                    contact_force("wall_force", "x", "mean", *sliding), -ref["friction_force"], "N",
                    motion_bands(ref["friction_force"], TOL_IMPACT_FORCE_WARN, TOL_IMPACT_FORCE_FAIL), source, "-mu m g"),
        closed_form("normal_force", "force z of the plane on the block: mean over 10 to 90 % of the stopping time",
                    contact_force("wall_force", "z", "mean", *sliding), weight, "N",
                    motion_bands(weight, TOL_IMPACT_FORCE_WARN, TOL_IMPACT_FORCE_FAIL), source, "m g"),
        closed_form("friction_work", "energy dissipated by friction up to the end of the run",
                    HistoryValue(series="contact_friction", reduce="last"), ref["friction_work"], "J",
                    motion_bands(ref["friction_work"], TOL_ENERGY_WARN, TOL_ENERGY_FAIL), source, "m v^2 / 2"),
    ]
    study = blk.block_study(CASE_ID, duration=RUN_OUTPUTS * step, output_interval=step, gravity=(0.0, 0.0, -blk.GRAVITY),
                            velocity=(SPEED, 0.0, 0.0), friction=blk.FRICTION,
                            assumptions=["level plane", "the block starts at 0.3 m/s along +x"])
    return blk.block_case(
        __name__, CASE_ID, "Block sliding to rest on a level plane with friction",
        "A soft 40 x 20 x 10 mm block lies on a rigid level plane with a friction coefficient of 0.5 and starts with "
        "0.3 m/s along the plane. Friction slows it at mu g: it stops after v / (mu g) and v^2 / (2 mu g).",
        study, targets, blk.FRICTION,
        ["Once the block stands it must stay: a friction law that keeps pushing a resting block shows as a drift "
         "after the stop."],
        [f"stopping time {stop_time * 1e3:.4f} ms, stopping distance {stop_distance * 1e3:.4f} mm, mass "
         f"{blk.mass() * 1e3:.1f} g, friction force {ref['friction_force'] * 1e3:.3f} mN",
         f"results are needed at every stopping time / {blk.OUTPUTS}; the targets read output {blk.OUTPUTS // 2} and the last"],
    )
