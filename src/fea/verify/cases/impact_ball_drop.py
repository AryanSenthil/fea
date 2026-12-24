"""An elastic ball dropped on a rigid plane under gravity: fall, Hertz impact, return to its height."""

from __future__ import annotations

import math
from pathlib import Path

from fea.core.results import HistoryValue
from fea.core.study import Gravity, RigidWall, StudyType
from fea.verify import analytic

from ._impact import (
    TOL_IMPACT_FORCE_FAIL,
    TOL_IMPACT_FORCE_WARN,
    TOL_SPEED_FAIL,
    TOL_SPEED_WARN,
    at_point,
    contact_force,
    displacement_at,
    explicit_study,
    mean_velocity,
    motion_bands,
    quarter_ball_facts,
    relative_bands,
    write_quarter_ball,
)
from ._materials import elastic
from ._spec import cite, closed_form, recipe, rollers
from .base import BenchmarkCase, Citation, Combined, GeometryFacts, LocalSizeHint, MeshGuidance, SymmetryPlane

CASE_ID = "impact_ball_drop"
#: ``cap``: radius of the contact face around the lowest point, between two and three times the largest contact radius.
PARAMS = {"radius": 10.0, "clearance": 5.0, "cap": 2.0}
#: A soft, light solid: the fall lasts tens of milliseconds, which a stiff ball's time step would not bear.
MATERIAL = elastic("benchmark_soft_ball", 50e6, 0.4, 1000.0, "benchmark definition (closed-form case)")
GRAVITY = analytic.STANDARD_GRAVITY
#: Results are written this many times per fall time sqrt(2 h / g); the targets sit on these times.
OUTPUTS_PER_FALL = 64
#: The contact is short against the run: forces are recorded this many times per contact time.
RECORDS_PER_CONTACT = 40
#: Free fall is rigid motion: a displacement on the way down is held to these shares of the drop height.
TOL_FALL_WARN = 0.002
TOL_FALL_FAIL = 0.01
MODEL_FRACTION = 0.25
SOURCE = Citation(document="Johnson, K. L., Contact Mechanics (Cambridge University Press, 1985)",
                  section="sec. 11.4, impact of elastic spheres (section number from memory); free fall and Newton's "
                  "law of restitution from any dynamics text", access="paid")


def _points(radius: float, clearance: float) -> dict[str, tuple[float, float, float]]:
    return {"centre": (0.0, 0.0, clearance + radius), "bottom": (0.0, 0.0, clearance)}


def build_geometry(out_dir: Path, *, radius: float, clearance: float, cap: float) -> Path:
    """A quarter of the ball (x >= 0, y >= 0) with its lowest point ``clearance`` above the plane z = 0."""
    return write_quarter_ball(out_dir, CASE_ID, radius, clearance, cap)


def geometry_facts(*, radius: float, clearance: float, cap: float) -> GeometryFacts:
    return quarter_ball_facts(radius, cap, _points(radius, clearance))


def references() -> tuple[analytic.Reference, analytic.Reference]:
    """The flight (restitution 1) and the Hertz impact at the speed the ball arrives with."""
    flight = analytic.bouncing_ball(PARAMS["clearance"] * 1e-3, 1.0, gravity=GRAVITY, bounces=2)
    hit = analytic.hertz_impact(flight["first_impact_speed"], PARAMS["radius"] * 1e-3, MATERIAL.youngs_modulus,
                                MATERIAL.poisson_ratio, MATERIAL.density, modulus_2=math.inf)
    return flight, hit


def case() -> BenchmarkCase:
    flight, hit = references()
    points = _points(PARAMS["radius"], PARAMS["clearance"])
    drop = PARAMS["clearance"] * 1e-3
    fall, contact_time, patch = flight["first_impact_time"], hit["contact_time"], hit["peak_contact_radius"]
    step = fall / OUTPUTS_PER_FALL
    half, touch = (OUTPUTS_PER_FALL // 2) * step, OUTPUTS_PER_FALL * step
    apex_time = 2 * fall + contact_time  # the flight back up starts one contact time after the touch
    k_apex = round(apex_time / step)
    apex_output = k_apex * step
    duration = (k_apex + OUTPUTS_PER_FALL // 8) * step
    # the two speeds of the restitution: the first output well after the contact, and as long before the middle of it
    after = (OUTPUTS_PER_FALL + math.ceil(contact_time / step) + 1) * step
    before = 2 * touch + contact_time - after
    source, hertz = cite(flight), cite(hit)
    floor = RigidWall(name="floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    weight = hit["effective_mass"] * GRAVITY
    targets = [
        closed_form("centre_uz_half_fall", "displacement z of the centre of the ball at half the fall time",
                    at_point("displacement", "z", points["centre"], half), -0.5 * GRAVITY * half**2, "m",
                    motion_bands(drop, TOL_FALL_WARN, TOL_FALL_FAIL), source, "-g t^2 / 2 = -h / 4"),
        closed_form("centre_uz_at_touch", "displacement z of the centre of the ball when its lowest point reaches the plane",
                    at_point("displacement", "z", points["centre"], touch), -drop, "m",
                    motion_bands(drop, TOL_FALL_WARN, TOL_FALL_FAIL), source, "-h at t = sqrt(2 h / g)"),
        closed_form("centre_uz_at_apex", "displacement z of the centre of the ball at the top of its first bounce "
                    "(0 = back at the height it was dropped from)",
                    at_point("displacement", "z", points["centre"], apex_output),
                    -0.5 * GRAVITY * (apex_output - apex_time) ** 2, "m", motion_bands(drop), source,
                    "(e^2 - 1) h with restitution e = 1 from Hertz's theory, read at the output nearest "
                    "t = 2 sqrt(2 h / g) + t_c"),
        closed_form("first_touch_time", "time at which the force of the plane begins", contact_force("wall_force", "z", "first_time"),
                    fall, "s", motion_bands(fall, TOL_FALL_WARN, TOL_FALL_FAIL), source, "sqrt(2 h / g)"),
        closed_form("impact_speed", "mean downward speed of the ball at first touch", mean_velocity("ball", "magnitude", touch),
                    flight["first_impact_speed"], "m/s", motion_bands(flight["first_impact_speed"], TOL_FALL_WARN, TOL_FALL_FAIL),
                    source, "sqrt(2 g h)"),
        closed_form("restitution", "mean speed of the ball after the contact over that before, at equal times from the middle of "
                    "the contact (gravity then takes the same from both)",
                    Combined(of=mean_velocity("ball", "magnitude", after), over=mean_velocity("ball", "magnitude", before)),
                    hit["restitution"], "1", motion_bands(1.0, TOL_SPEED_WARN, TOL_SPEED_FAIL), hertz,
                    "1 in Hertz's theory on a rigid plane (energy left as vibration is not counted by it)"),
        closed_form("bottom_uz_highest_after_bounce", "largest displacement z of the lowest point of the ball after the bounce "
                    "(0 = back at the height it was dropped from)",
                    HistoryValue(series=displacement_at(points["bottom"], "z"), reduce="max", since=touch), 0.0, "m",
                    motion_bands(drop), source, "(e^2 - 1) h with e = 1"),
        closed_form("contact_time", "time from first touch to the end of the force of the plane",
                    contact_force("wall_force", "z", "duration"), contact_time, "s",
                    relative_bands(TOL_IMPACT_FORCE_WARN, TOL_IMPACT_FORCE_FAIL), hertz, "2.9433 d / v, d the peak approach"),
        closed_form("peak_floor_force", "largest force z of the plane on the quarter model", contact_force("wall_force", "z", "max"),
                    MODEL_FRACTION * hit["peak_force"], "N", relative_bands(TOL_IMPACT_FORCE_WARN, TOL_IMPACT_FORCE_FAIL), hertz,
                    "(1/4) (4/3) E* sqrt(R) d^(3/2) (the weight adds less than a percent)"),
    ]
    study = explicit_study(
        CASE_ID, MATERIAL, duration=duration, output_interval=step, walls=[floor],
        supports=rollers("ball_sym_x", "ball_sym_y"), loads=[Gravity(acceleration=(0.0, 0.0, -GRAVITY))],
        record_interval=contact_time / RECORDS_PER_CONTACT,
        assumptions=["linear elastic", "rigid frictionless plane", "released from rest", "no air, no damping"],
    )
    case = BenchmarkCase(
        id=CASE_ID,
        title="Elastic ball dropped on a rigid plane",
        study_type=StudyType.DYNAMIC,
        tier="T2",
        summary="A soft elastic ball of 10 mm radius is released from rest with its lowest point 5 mm above a rigid "
        "frictionless plane and falls under gravity. A quarter of the ball is modelled. It reaches the plane after "
        "sqrt(2 h / g), goes through a Hertz impact that is short against the flight, and with the restitution 1 of "
        "Hertz's theory it climbs back to the height it was dropped from.",
        source=SOURCE,
        geometry=recipe(__name__, PARAMS, "a quarter of a 10 mm ball with its lowest point 5 mm above the plane z = 0"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.003, 0.002, 0.0015),
                          local=[LocalSizeHint(faces=["ball_contact"], sizes=(patch / 2, patch / 3, patch / 5))],
                          notes="the contact patch needs its own finer size around the lowest point of the ball"),
        model_fraction=MODEL_FRACTION,
        symmetry=[SymmetryPlane(normal=(1, 0, 0), faces=["ball_sym_x"]), SymmetryPlane(normal=(0, 1, 0), faces=["ball_sym_y"])],
        traps=[
            "Gravity must act on the lumped nodal masses so that the free ball falls without straining.",
            "One step adds g dt, about a millionth of a m/s, to a velocity of 0.3 m/s: a velocity kept in single precision "
            "alone rounds that to a percent or two, always the same way, and the ball lands with the wrong energy. This "
            "project's explicit engine keeps the velocity in double precision whatever solver.precision says; on the coarse "
            "mesh its default agrees with a run in full double precision to 0.05 nm. Another engine may need double.",
            f"The flight lasts {2 * fall * 1e3:.1f} ms against a contact of {contact_time * 1e3:.2f} ms: the run is long "
            "in time steps, and the energy balance over it is part of the check.",
            f"The weight is {weight / hit['peak_force'] * 100:.1f} % of the peak contact force and is left out of the "
            "Hertz numbers.",
            f"The contact lasts {hit['wave_transits']:.1f} wave transits of the ball's diameter: a little energy stays "
            "in the ball as vibration, so it returns slightly below its first height.",
            "A restitution given as a number (below 1) is a property of a material model with dissipation; an elastic "
            "ball on a rigid plane has none to give.",
        ],
        notes=[f"fall time {fall * 1e3:.4f} ms, impact speed {flight['first_impact_speed']:.5f} m/s, contact time "
               f"{contact_time * 1e3:.4f} ms, peak approach {hit['peak_approach'] * 1e6:.1f} um, peak force "
               f"{hit['peak_force']:.3f} N on the whole ball",
               f"results are needed at every fall time / {OUTPUTS_PER_FALL}; the targets read the outputs "
               f"{OUTPUTS_PER_FALL // 2}, {OUTPUTS_PER_FALL} and {k_apex}; the restitution compares the speeds at "
               f"{before * 1e3:.4f} and {after * 1e3:.4f} ms, both in free flight"],
    )
    return case
