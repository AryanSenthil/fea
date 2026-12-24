"""Taylor bar: a copper rod strikes a rigid wall and shortens plastically; Taylor's estimate of the final length."""

from __future__ import annotations

from pathlib import Path

from fea.core.study import RigidWall, StudyType
from fea.verify import analytic

from ._impact import (
    TOL_TAYLOR_FAIL,
    TOL_TAYLOR_WARN,
    displacement_at,
    explicit_study,
    motion_bands,
    quarter_rod_facts,
    write_quarter_rod,
)
from ._materials import elastic
from ._spec import cite, closed_form, recipe, rollers
from .base import BenchmarkCase, Citation, Combined, GeometryFacts, MeshGuidance, SymmetryPlane

CASE_ID = "impact_taylor_bar"
PARAMS = {"radius": 3.2, "length": 32.4}
#: The copper rod of the usual Taylor benchmark, here without hardening: the material of Taylor's own theory.
MATERIAL = elastic("benchmark_copper_perfectly_plastic", 117e9, 0.35, 8930.0, "benchmark definition (Taylor's theory has no "
                   "hardening)", yield_strength=400e6)
SPEED = 227.0  # m/s towards the wall (-z)
DURATION = 80e-6  # s, as in the explicit engine's own Taylor test
OUTPUTS = 40
MODEL_FRACTION = 0.25
#: Measured with this project's explicit engine for this rod without hardening (scratch/fix_verify/check_taylor_engine.txt).
ENGINE_FINAL_LENGTH = (20.954e-3, 20.938e-3)  # m, 3 x 30 and 4 x 40 elements
SOURCE = Citation(document="Taylor, G. I. (1948) 'The use of flat-ended projectiles for determining dynamic yield stress I: "
                  "theoretical considerations', Proc. R. Soc. Lond. A 194:289-299", access="paid")


def _points(radius: float, length: float) -> dict[str, tuple[float, float, float]]:
    return {"front_centre": (0.0, 0.0, 0.0), "rear_centre": (0.0, 0.0, length)}


def build_geometry(out_dir: Path, *, radius: float, length: float) -> Path:
    """A quarter of the rod (x >= 0, y >= 0) along z with its struck end on the plane z = 0."""
    return write_quarter_rod(out_dir, CASE_ID, radius, length)


def geometry_facts(*, radius: float, length: float) -> GeometryFacts:
    return quarter_rod_facts(radius, length, _points(radius, length))


def reference() -> analytic.Reference:
    return analytic.taylor_bar(PARAMS["length"] * 1e-3, MATERIAL.density, MATERIAL.yield_strength, SPEED)


def case() -> BenchmarkCase:
    ref = reference()
    points = _points(**PARAMS)
    first, final = PARAMS["length"] * 1e-3, ref["final_length"]
    source = cite(ref)
    wall = RigidWall(name="wall", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    short = [1 - final / engine for engine in ENGINE_FINAL_LENGTH]
    accuracy = (f"Taylor's one-dimensional estimate: {min(short) * 100:.1f} to {max(short) * 100:.1f} % shorter than this "
                "project's explicit engine with the same material")
    shortening = closed_form(
        "length_change", "change of the distance between the centres of the two end faces at the end of the run (minus the "
        "shortening); its bands are 2 and 4 % of the final length",
        Combined(of=displacement_at(points["rear_centre"], "z"), minus=displacement_at(points["front_centre"], "z")), final - first,
        "m", motion_bands(final, TOL_TAYLOR_WARN, TOL_TAYLOR_FAIL), source,
        "L1 - L0, L1 = X + integral of x(e) (2 - e) / (2 (1 - e)) de over 0..e0, e0^2 / (1 - e0) = rho U^2 / Y",
        confirmation=f"closed form re-derived (SymPy) and checked against a time integration; {accuracy}")
    study = explicit_study(
        CASE_ID, MATERIAL, duration=DURATION, output_interval=DURATION / OUTPUTS, velocity=(0.0, 0.0, -SPEED), walls=[wall],
        supports=rollers("rod_sym_x", "rod_sym_y"), large_deformation=True, plasticity=True,
        assumptions=["perfectly plastic copper (yield 400 MPa, no hardening, no rate effect)", "rigid frictionless wall",
                     "the rod touches the wall at t = 0", "no heating"],
    )
    case = BenchmarkCase(
        id=CASE_ID,
        title="Taylor bar: copper rod on a rigid wall",
        study_type=StudyType.DYNAMIC,
        tier="T2",
        summary="A copper rod of 3.2 mm radius and 32.4 mm length strikes a rigid frictionless wall end on at 227 m/s. A "
        "quarter of the rod is modelled, with a perfectly plastic material. The struck end mushrooms and the rod "
        "shortens. Taylor's one-dimensional theory of a rigid-perfectly-plastic rod gives an estimate of the final "
        "length; it is an estimate with a stated accuracy, not an exact solution.",
        source=SOURCE,
        geometry=recipe(__name__, PARAMS, "a quarter of a round rod along z, radius 3.2 mm, length 32.4 mm, struck end on z = 0"),
        study=study,
        targets=[shortening],
        mesh=MeshGuidance(sizes=(0.0012, 0.0009, 0.0007),
                          notes="elements at the struck end are flattened to a fraction of their height: the time step falls "
                          "during the run"),
        model_fraction=MODEL_FRACTION,
        symmetry=[SymmetryPlane(normal=(1, 0, 0), faces=["rod_sym_x"]), SymmetryPlane(normal=(0, 1, 0), faces=["rod_sym_y"])],
        traps=[
            "Taylor's theory has no radial inertia and no elastic strain: its foot radius "
            f"({PARAMS['radius'] * ref['foot_radius_ratio']:.2f} mm) is far below what a solid model gives and is not a target.",
            "The usual benchmark of this rod has linear hardening of 100 MPa and published final lengths near 21.5 mm; "
            "this case has no hardening because Taylor's theory has none. With that hardening this project's engine "
            f"gives 21.540 mm, {(1 - final / 21.540e-3) * 100:.1f} % above Taylor's estimate.",
            f"The empirical formula of Wilkins and Guinan gives {ref['final_length_wilkins_guinan'] * 1e3:.2f} mm here.",
            "The rod rebounds elastically at a few m/s once it has stopped: the length must be read as a distance between "
            "its ends, not as the displacement of one end.",
        ],
        notes=[f"rho U^2 / Y = {ref['dynamic_parameter']:.4f}; Taylor: final length {final * 1e3:.3f} mm, undeformed length "
               f"{ref['undeformed_length'] * 1e3:.3f} mm, duration {ref['duration'] * 1e6:.2f} us",
               f"measured with this project's explicit engine, same material: {ENGINE_FINAL_LENGTH[0] * 1e3:.3f} mm (3 x 30 "
               f"elements) and {ENGINE_FINAL_LENGTH[1] * 1e3:.3f} mm (4 x 40)"],
    )
    return case
