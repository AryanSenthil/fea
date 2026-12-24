"""A short steel bar strikes a longer aluminium bar end on: Saint-Venant's impact with vibration left."""

from __future__ import annotations

from pathlib import Path

from ._impact import two_bar_facts, write_two_bars
from ._impact_bars import bar_points, two_bar_case
from ._materials import elastic
from .base import BenchmarkCase, GeometryFacts

CASE_ID = "impact_two_bars_unequal"
PARAMS = {"length_1": 50.0, "length_2": 150.0, "side": 10.0}
#: Poisson's ratio 0 in both: no lateral motion, so the one-dimensional bar theory is exact for the solids.
STRIKER = elastic("benchmark_bar_steel_nu0", 210e9, 0.0, 7850.0, "benchmark definition (closed-form case)")
TARGET = elastic("benchmark_bar_aluminium_nu0", 70e9, 0.0, 2700.0, "benchmark definition (closed-form case)")
SPEED = 4.0  # m/s, the striker along +x; the target starts at rest


def build_geometry(out_dir: Path, *, length_1: float, length_2: float, side: float) -> Path:
    return write_two_bars(out_dir, CASE_ID, length_1, length_2, side)


def geometry_facts(*, length_1: float, length_2: float, side: float) -> GeometryFacts:
    return two_bar_facts(length_1, length_2, side, bar_points(length_1, length_2, side))


def case() -> BenchmarkCase:
    return two_bar_case(
        __name__, CASE_ID, "Short steel bar striking a longer aluminium bar end on",
        "A 50 mm steel bar of 10 mm square section moving at 4 m/s meets a 150 mm aluminium bar of the same section at "
        "rest, end on (Poisson's ratio 0 in both). The striker has about three times the impedance and a third of the "
        "transit time of the target, so the contact force falls in steps each time the striker's wave has made a round "
        "trip, until the target's own wave returns and the bars part. The striker keeps about an eighth of its speed "
        "and nearly a quarter of the energy stays in the target as vibration, so the restitution is 0.74 although "
        "nothing is dissipated.",
        PARAMS, STRIKER, TARGET, SPEED,
        ["unequal lengths and materials: the general case of Saint-Venant's solution, followed wave by wave in "
         "fea.verify.analytic.bar_bar_impact"],
    )
