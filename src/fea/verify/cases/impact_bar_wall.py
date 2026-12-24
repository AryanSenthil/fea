"""An elastic bar strikes a rigid wall end on: the stress wave, the wall force, the rebound."""

from __future__ import annotations

from pathlib import Path

from fea.core.study import RigidWall, StudyType
from fea.verify import analytic

from ._impact import (
    TOL_EVENT_TIME_FAIL,
    TOL_EVENT_TIME_WARN,
    TOL_IMPACT_FORCE_FAIL,
    TOL_IMPACT_FORCE_WARN,
    TOL_SPEED_FAIL,
    TOL_SPEED_WARN,
    at_point,
    contact_force,
    explicit_study,
    mean_velocity,
    motion_bands,
    relative_bands,
)
from ._materials import elastic
from ._parts import box_facts, write_box
from ._spec import cite, closed_form, recipe
from .base import BenchmarkCase, Citation, GeometryFacts, MeshGuidance, stress_bands

CASE_ID = "impact_bar_wall"
PARAMS = {"length": 100.0, "side": 10.0}
#: Poisson's ratio 0: no lateral motion, so the one-dimensional bar theory is exact for the solid.
MATERIAL = elastic("benchmark_bar_steel_nu0", 210e9, 0.0, 7850.0, "benchmark definition (closed-form case)")
SPEED = 2.0  # m/s towards the wall (-x)
NAMES = {"x0": "struck_end", "x1": "free_end", "y0": "side", "y1": "side", "z0": "side", "z1": "side"}
#: Results are written this many times per wave transit L/c; the targets sit on these times.
OUTPUTS_PER_TRANSIT = 20
SOURCE = Citation(document="Timoshenko & Goodier, Theory of Elasticity, 3rd ed. (McGraw-Hill, 1970)",
                  section="ch. 14, longitudinal impact of bars", access="paid")


def _points(length: float, side: float) -> dict[str, tuple[float, float, float]]:
    return {"middle": (length / 2, side / 2, side / 2), "free_end": (length, side / 2, side / 2)}


def build_geometry(out_dir: Path, *, length: float, side: float) -> Path:
    """The bar on 0 <= x <= length with a square section; the struck end is the face x = 0."""
    return write_box(out_dir, CASE_ID, (length, side, side), (0.0, 0.0, 0.0), NAMES, "bar")


def geometry_facts(*, length: float, side: float) -> GeometryFacts:
    return box_facts((length, side, side), NAMES, "bar", _points(length, side))


def reference() -> analytic.Reference:
    L, a = PARAMS["length"] * 1e-3, PARAMS["side"] * 1e-3
    return analytic.bar_wall_impact(L, MATERIAL.youngs_modulus, MATERIAL.density, SPEED, area=a * a)


def case() -> BenchmarkCase:
    ref = reference()
    points = _points(**PARAMS)
    L = PARAMS["length"] * 1e-3
    transit, sigma = ref["transit_time"], ref["contact_stress"]
    step = transit / OUTPUTS_PER_TRANSIT
    # fronts pass the middle at every odd half of L/c: both stress targets sit half a transit away from one
    t1, t3 = OUTPUTS_PER_TRANSIT * step, 3 * OUTPUTS_PER_TRANSIT * step
    reach = SPEED * transit  # how far the free end moves before the wave reaches it
    source = cite(ref)
    wall = RigidWall(name="wall", point=(0.0, 0.0, 0.0), normal=(1.0, 0.0, 0.0))
    targets = [
        closed_form("stress_xx_middle_loaded", "stress xx at the middle of the bar at t = L/c, when the whole bar is "
                    "compressed and at rest", at_point("stress", "xx", points["middle"], t1), float(ref["stress"](L / 2, t1)),
                    "Pa", stress_bands(), source, "-rho c v, c = sqrt(E / rho)"),
        closed_form("stress_xx_middle_released", "stress xx at the middle of the bar at t = 3 L/c, after the wave has "
                    "come back and the bar has left the wall", at_point("stress", "xx", points["middle"], t3),
                    float(ref["stress"](L / 2, t3)), "Pa",
                    motion_bands(sigma, TOL_IMPACT_FORCE_WARN, TOL_IMPACT_FORCE_FAIL), source,
                    "0 (the stress at x lasts from x/c to (2 L - x)/c)"),
        closed_form("free_end_ux_at_transit", "displacement x of the free end at t = L/c (the largest shortening of the bar)",
                    at_point("displacement", "x", points["free_end"], t1), float(ref["displacement"](L, t1)), "m",
                    motion_bands(reach), source, "-v L / c"),
        closed_form("free_end_ux_after_rebound", "displacement x of the free end at t = 3 L/c: back at the start at 2 L/c, "
                    "then moving away at the speed it came with", at_point("displacement", "x", points["free_end"], t3),
                    float(ref["displacement"](L, t3)), "m", motion_bands(reach), source,
                    "+v L / c (contact ends at 2 L/c and the rebound speed is v)"),
        closed_form("wall_force", "force x of the wall on the bar while they touch: mean over 10 to 90 % of the contact time",
                    contact_force("wall_force", "x", "mean", 0.1 * ref["contact_time"], 0.9 * ref["contact_time"]),
                    ref["wall_force"], "N", relative_bands(TOL_IMPACT_FORCE_WARN, TOL_IMPACT_FORCE_FAIL), source,
                    "rho c v A (constant)"),
        closed_form("contact_time", "time from first touch (t = 0) to the end of the wall force",
                    contact_force("wall_force", "x", "last_time"), ref["contact_time"], "s",
                    relative_bands(TOL_EVENT_TIME_WARN, TOL_EVENT_TIME_FAIL), source, "2 L / c"),
        closed_form("rebound_speed", "mean velocity x of the bar after it has left the wall", mean_velocity("bar", "x"),
                    ref["rebound_speed"], "m/s", motion_bands(SPEED, TOL_SPEED_WARN, TOL_SPEED_FAIL), source,
                    "v (restitution 1, no vibration left)"),
        closed_form("wall_impulse", "impulse x of the wall force over the contact", contact_force("wall_force", "x", "impulse"),
                    ref["impulse"], "N s", relative_bands(TOL_SPEED_WARN, TOL_SPEED_FAIL), source, "2 m v"),
    ]
    study = explicit_study(
        CASE_ID, MATERIAL, duration=t3, output_interval=step, velocity=(-SPEED, 0.0, 0.0), walls=[wall],
        assumptions=["linear elastic, Poisson's ratio 0", "rigid frictionless wall", "the bar touches the wall at t = 0",
                     "no gravity, no damping"],
    )
    case = BenchmarkCase(
        id=CASE_ID,
        title="Elastic bar striking a rigid wall",
        study_type=StudyType.DYNAMIC,
        tier="T1",
        summary="A 100 mm steel bar of 10 mm square section and Poisson's ratio 0 flies end on into a rigid wall at 2 m/s. "
        "A compression wave of stress rho c v runs up the bar, comes back from the free end as an unloading wave, and at "
        "2 L/c the bar leaves the wall at the speed it came with, free of stress.",
        source=SOURCE,
        geometry=recipe(__name__, PARAMS, "a 100 x 10 x 10 mm bar along x with its struck end on the plane x = 0"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.005, 0.0025, 0.00125), curved=False,
                          notes="the wave front spreads over a few elements and rings behind itself; the targets sit in "
                          "the middle of plateaus, away from the front"),
        traps=[
            "The stress step is not a smooth field: bulk viscosity smears it and the mesh rings behind it. Read plateaus, "
            "not the front. A front passes the middle of the bar at 0.5, 1.5 and 2.5 L/c; at 2.5 L/c theory has no stress "
            "there, but what the contact did a little early or late as the bar left the wall arrives then (measured: 12 to 30 % "
            "of the stress step, more on a finer mesh, against 1 to 2 % at 3 L/c).",
            "A penalty contact lets the end sink into the wall by a small depth and so delays the rebound a little; the "
            "displacement after the rebound shows it.",
            "With Poisson's ratio above 0 the lateral inertia disperses the front (Pochhammer-Chree) and the bar theory "
            "is only approximate.",
            "If the bar starts a gap g away from the wall, every time below shifts by g / v.",
        ],
        notes=[f"wave speed {ref['wave_speed']:.1f} m/s, transit time L/c = {transit * 1e6:.3f} us, contact stress "
               f"{-sigma / 1e6:.2f} MPa, wall force {ref['wall_force']:.1f} N",
               "results are needed at every L/(20 c); the targets read the outputs 20 and 60"],
    )
    return case
