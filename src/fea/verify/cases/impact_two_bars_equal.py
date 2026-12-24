"""Two equal elastic bars meet end on: they exchange their speeds and are left quiet."""

from __future__ import annotations

from pathlib import Path

from ._impact import two_bar_facts, write_two_bars
from ._impact_bars import bar_points, two_bar_case
from ._materials import elastic
from .base import BenchmarkCase, GeometryFacts

CASE_ID = "impact_two_bars_equal"
PARAMS = {"length_1": 100.0, "length_2": 100.0, "side": 10.0}
#: Poisson's ratio 0: no lateral motion, so the one-dimensional bar theory is exact for the solid.
MATERIAL = elastic("benchmark_bar_steel_nu0", 210e9, 0.0, 7850.0, "benchmark definition (closed-form case)")
SPEED = 4.0  # m/s, the striker along +x; the target starts at rest


def build_geometry(out_dir: Path, *, length_1: float, length_2: float, side: float) -> Path:
    return write_two_bars(out_dir, CASE_ID, length_1, length_2, side)


def geometry_facts(*, length_1: float, length_2: float, side: float) -> GeometryFacts:
    return two_bar_facts(length_1, length_2, side, bar_points(length_1, length_2, side))


def case() -> BenchmarkCase:
    return two_bar_case(
        __name__, CASE_ID, "Two equal elastic bars meeting end on",
        "A 100 mm steel bar of 10 mm square section and Poisson's ratio 0 moving at 4 m/s meets an equal bar at rest, end "
        "on. Both ends move at half the speed under the stress rho c v / 2 until the waves have crossed each bar twice "
        "(2 L/c). Then the striker is at rest and free of stress and the target moves on at the striker's speed: the "
        "bars exchange their speeds and no vibration is left.",
        PARAMS, MATERIAL, MATERIAL, SPEED,
        ["the limit in which bars behave like perfectly elastic particles: restitution 1"],
    )
