"""An elastic ball strikes a rigid plane: Hertz's quasi-static impact (quarter model)."""

from __future__ import annotations

import math
from pathlib import Path

from fea.core.geometry import BodiesByName
from fea.core.results import BodyMean, HistoryValue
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
    quarter_ball_facts,
    relative_bands,
    write_quarter_ball,
)
from ._materials import elastic
from ._spec import cite, closed_form, recipe, rollers
from .base import (
    BenchmarkCase,
    Citation,
    GeometryFacts,
    LocalSizeHint,
    MeshGuidance,
    SymmetryPlane,
    stress_bands,
)

CASE_ID = "impact_hertz_sphere"
#: ``cap``: radius of the contact face around the lowest point, between two and three times the largest contact radius.
PARAMS = {"radius": 10.0, "clearance": 0.0, "cap": 2.0}
MATERIAL = elastic("benchmark_contact_steel", 210e9, 0.3, 7850.0, "benchmark definition (closed-form case)")
SPEED = 5.0  # m/s towards the plane (-z)
#: Results are written this many times per contact time; the targets sit on these times.
OUTPUTS_PER_CONTACT = 40
MODEL_FRACTION = 0.25
SOURCE = Citation(document="Johnson, K. L., Contact Mechanics (Cambridge University Press, 1985)",
                  section="sec. 11.4, impact of elastic spheres (section number from memory)", access="paid")


def _points(radius: float, clearance: float) -> dict[str, tuple[float, float, float]]:
    return {"contact": (0.0, 0.0, clearance), "centre": (0.0, 0.0, clearance + radius),
            "top": (0.0, 0.0, clearance + 2 * radius)}


def build_geometry(out_dir: Path, *, radius: float, clearance: float, cap: float) -> Path:
    """A quarter of the ball (x >= 0, y >= 0) touching the plane z = 0 at the origin."""
    return write_quarter_ball(out_dir, CASE_ID, radius, clearance, cap)


def geometry_facts(*, radius: float, clearance: float, cap: float) -> GeometryFacts:
    return quarter_ball_facts(radius, cap, _points(radius, clearance))


def reference() -> analytic.Reference:
    return analytic.hertz_impact(SPEED, PARAMS["radius"] * 1e-3, MATERIAL.youngs_modulus, MATERIAL.poisson_ratio,
                                 MATERIAL.density, modulus_2=math.inf)


def case() -> BenchmarkCase:
    ref = reference()
    points = _points(PARAMS["radius"], PARAMS["clearance"])
    contact_time, depth, patch = ref["contact_time"], ref["peak_approach"], ref["peak_contact_radius"]
    step = contact_time / OUTPUTS_PER_CONTACT
    peak, after = (OUTPUTS_PER_CONTACT // 2) * step, 2 * OUTPUTS_PER_CONTACT * step
    source = cite(ref)
    floor = RigidWall(name="floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    targets = [
        closed_form("contact_szz_at_peak", "stress zz at the first point of contact at half the contact time (minus the "
                    "peak contact pressure)", at_point("stress", "zz", points["contact"], peak), -ref["peak_pressure"], "Pa",
                    stress_bands(), source, "-(2 E* / pi) sqrt(d / R), d the peak approach"),
        closed_form("top_uz_after_rebound", "displacement z of the top of the ball one contact time after it has left the "
                    "plane", at_point("displacement", "z", points["top"], after), SPEED * contact_time, "m",
                    motion_bands(SPEED * contact_time), source,
                    "+v t_c: back at the touch position at t_c, then moving away at the speed it came with"),
        closed_form("peak_floor_force", "largest force z of the plane on the quarter model", contact_force("wall_force", "z", "max"),
                    MODEL_FRACTION * ref["peak_force"], "N", relative_bands(TOL_IMPACT_FORCE_WARN, TOL_IMPACT_FORCE_FAIL), source,
                    "(1/4) (4/3) E* sqrt(R) d^(3/2)"),
        closed_form("contact_time", "time from first touch (t = 0) to the end of the force of the plane",
                    contact_force("wall_force", "z", "last_time"), contact_time, "s",
                    relative_bands(TOL_EVENT_TIME_WARN, TOL_EVENT_TIME_FAIL), source,
                    "2.9433 d / v = 2.8683 (m^2 / (R E*^2 v))^(1/5)"),
        closed_form("peak_approach", "lowest displacement z of the centre of mass of the ball",
                    HistoryValue(series=BodyMean(field="displacement", component="z", bodies=BodiesByName(names=["ball"])), reduce="min"),
                    -depth, "m", relative_bands(TOL_IMPACT_FORCE_WARN, TOL_IMPACT_FORCE_FAIL), source,
                    "-(15 m v^2 / (16 E* sqrt(R)))^(2/5)"),
        closed_form("rebound_speed", "mean velocity z of the ball after it has left the plane", mean_velocity("ball", "z"),
                    ref["rebound_speed"], "m/s", motion_bands(SPEED, TOL_SPEED_WARN, TOL_SPEED_FAIL), source,
                    "v: restitution 1 in Hertz's theory (the energy left as vibration is not counted by it)"),
        closed_form("floor_impulse", "impulse z of the plane on the quarter model over the contact",
                    contact_force("wall_force", "z", "impulse"), MODEL_FRACTION * ref["impulse"], "N s",
                    relative_bands(TOL_SPEED_WARN, TOL_SPEED_FAIL), source, "(1/4) 2 m v"),
    ]
    study = explicit_study(
        CASE_ID, MATERIAL, duration=after, output_interval=step, velocity=(0.0, 0.0, -SPEED), walls=[floor],
        supports=rollers("ball_sym_x", "ball_sym_y"),
        assumptions=["linear elastic at any stress (the peak pressure is far above the yield strength of real steel)",
                     "rigid frictionless plane", "the ball touches the plane at t = 0", "no gravity, no damping"],
    )
    case = BenchmarkCase(
        id=CASE_ID,
        title="Hertz impact of an elastic ball on a rigid plane",
        study_type=StudyType.DYNAMIC,
        tier="T2",
        summary="A steel ball of 10 mm radius strikes a rigid frictionless plane at 5 m/s. A quarter of the ball is "
        "modelled. In Hertz's quasi-static theory the ball is a point mass on the contact spring F = K d^(3/2): the "
        "theory gives the peak approach, the peak force and pressure and the contact time, and the ball leaves at the "
        "speed it came with.",
        source=SOURCE,
        geometry=recipe(__name__, PARAMS, "a quarter of a 10 mm ball resting on the plane z = 0 at the origin"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.002, 0.0015, 0.001),
                          local=[LocalSizeHint(faces=["ball_contact"], sizes=(patch / 3, patch / 5, patch / 8))],
                          notes="the contact patch needs its own fine size; the small elements there set the time step"),
        model_fraction=MODEL_FRACTION,
        symmetry=[SymmetryPlane(normal=(1, 0, 0), faces=["ball_sym_x"]), SymmetryPlane(normal=(0, 1, 0), faces=["ball_sym_y"])],
        traps=[
            f"The contact radius reaches only {patch * 1e3:.2f} mm on a 10 mm ball, and the approach {depth * 1e6:.1f} um: "
            "a penalty contact must not sink in by a comparable depth.",
            f"The contact lasts {ref['wave_transits']:.1f} wave transits of the ball's diameter. The theory is "
            "quasi-static: a little energy stays in the ball as vibration, so the rebound is slightly slower than v.",
            "Forces of the plane are for the quarter model: a quarter of the ball's.",
            "The approach of the theory is the motion of the centre of mass, not of the top or the centre point.",
            "The stress at one point of the patch does not converge with this project's default explicit contact, which pushes on every "
            "node by itself: neighbouring nodes carry unequal shares. Measured at half the contact time on the coarse, medium and fine "
            "mesh: 3, 7 and 17 % below Hertz at the first point of contact. The mean over the nodes within half the contact radius "
            "is 5 % below on the fine mesh, single nodes there lie between 0.68 and 1.07 of the peak pressure. Force, impulse, contact "
            "time and approach are not touched by it. With solver.extra['explicit_contact_scheme'] = 'points' the same three meshes "
            "give 0.9 % below, 1.3 % above and 0.7 % below, and the nodes lie between 0.97 and 1.00 on the fine mesh: the case "
            "impact_hertz_sphere_points runs that and holds the stress to 3 %.",
            "The material is elastic by definition; real steel would yield at "
            f"{analytic.hertz_impact(SPEED, 0.010, 210e9, 0.3, 7850.0, modulus_2=math.inf, yield_strength=1.5e9)['yield_speed']:.3f}"
            " m/s even with a yield strength of 1500 MPa.",
        ],
        notes=[f"peak approach {depth * 1e6:.2f} um, peak force {ref['peak_force']:.1f} N on the whole ball, contact time "
               f"{contact_time * 1e6:.3f} us, peak pressure {ref['peak_pressure'] / 1e9:.3f} GPa",
               f"results are needed at every contact time / {OUTPUTS_PER_CONTACT}; the targets read the outputs "
               f"{OUTPUTS_PER_CONTACT // 2} and {2 * OUTPUTS_PER_CONTACT}"],
    )
    return case
