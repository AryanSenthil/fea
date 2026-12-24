"""Cantilever bent into a full circle by an end moment: large rotation, elastic (in-house nonlinear solver)."""

from __future__ import annotations

import math
from pathlib import Path

from fea.core.study import (
    Fixed,
    MaterialAssignment,
    MomentLoad,
    NonlinearOptions,
    SolverOptions,
    StudySpec,
    StudyType,
)

from . import _beam
from ._materials import elastic
from ._spec import closed_form, on, recipe
from .base import (
    TOL_DISPLACEMENT,
    BenchmarkCase,
    Citation,
    GeometryFacts,
    MeshGuidance,
    PointValue,
    fail_within,
    mm,
)

CASE_ID = "end_moment_cantilever"
PARAMS = {"length": 1000.0, "width": 10.0, "height": 10.0}
#: Poisson's ratio is zero so that the solid bends exactly like the beam (no anticlastic curvature).
MATERIAL = elastic("benchmark_elastic_strip", 210e9, 0.0, 7850.0, "benchmark definition (closed-form case)")
FREE_SOURCE = Citation(document="code_aster validation manual V6.02.103, test SSNL103 (cantilever under an end moment)",
                       access="free", note="uses the same closed form; the moment 2 pi E I / L closes the circle")
#: How far the tip of a perfectly solved solid strip of this height lies from the beam formula, as a share of the length, at
#: the half and at the full circle: finite strain, exact through the height (worked out in tests/verify/test_cases.py).
SOLID_TIP_OFFSET = (0.00049, 0.00198)
SOLUTION = "u_x = R sin(L / R) - L, u_z = R (1 - cos(L / R)), R = E I / M"


def build_geometry(out_dir: Path, *, length: float, width: float, height: float) -> Path:
    """The strip, root at x = 0."""
    return _beam.write(out_dir, CASE_ID, length, width, height)


def geometry_facts(*, length: float, width: float, height: float) -> GeometryFacts:
    return _beam.facts(length, width, height, {"tip_centre": (length, 0.0, 0.0)})


def tip_position(fraction: float, length: float) -> tuple[float, float]:
    """Tip displacement (u_x, u_z) at a fraction of the moment that closes the circle, m."""
    if fraction == 0.0:
        return 0.0, 0.0
    radius = length / (2 * math.pi * fraction)
    angle = length / radius
    return radius * math.sin(angle) - length, radius * (1 - math.cos(angle))


def case() -> BenchmarkCase:
    L, b, h = (PARAMS[k] * 1e-3 for k in ("length", "width", "height"))
    _, inertia, _ = _beam.section(b, h)
    moment = 2 * math.pi * MATERIAL.youngs_modulus * inertia / L
    strain = math.pi * h / L  # at the surface of the full circle
    tip = mm((PARAMS["length"], 0.0, 0.0))
    band = fail_within(absolute=TOL_DISPLACEMENT * L)
    targets = []
    for fraction, tag in ((0.5, "half"), (1.0, "full")):
        ux, uz = tip_position(fraction, L)
        shape = "half circle" if fraction == 0.5 else "full circle"
        for axis, value in (("x", ux), ("z", uz)):
            targets.append(closed_form(
                f"u{axis}_{tag}", f"tip displacement {axis} at {fraction:g} of the moment ({shape})",
                PointValue(field="displacement", component=axis, point=tip, at=fraction),
                round(value, 15), "m", band, FREE_SOURCE, SOLUTION))
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.NONLINEAR_STATIC,
        materials=[MaterialAssignment(material=MATERIAL)],
        supports=[Fixed(faces=on("root"))],
        loads=[MomentLoad(faces=on("tip"), vector=(0.0, -moment, 0.0))],
        nonlinear=NonlinearOptions(large_deformation=True, plasticity=False, initial_increment=0.02, max_increment=0.05),
        solver=SolverOptions(extra={"nl_load_points": [0.5]}),  # a result exactly at the half circle
        assumptions=["elastic at any stress", "large rotation, small strain", "the end moment keeps its axis (global y)",
                     "the tip face is free to warp and stretch: the moment is spread over it as the linear bending stress, not "
                     "put on a rigid plate"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Cantilever bent into a circle by an end moment",
        study_type=StudyType.NONLINEAR_STATIC,
        tier="T1",
        summary="A strip 1000 x 10 x 10 mm is fixed at one end and turned by a moment at the other. At half of the moment "
        "2 pi E I / L it forms a half circle and at the full moment the tip comes back to the root.",
        source=FREE_SOURCE,
        geometry=recipe(__name__, PARAMS, "strip 1000 x 10 x 10 mm, root at x = 0, section centred"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.01, 0.005, 0.0033), min_layers=1, notes="100 or more TET10 along the length"),
        traps=[
            f"The negative y sign of the {moment:.1f} N m turns the tip towards +z. The load is a traction that adds up to the "
            "moment at every rotation (a distributing coupling). Finite-element benchmarks often put the moment on a rigid "
            "coupling instead, which also keeps the tip face plane and its size. With Poisson's ratio 0 the sections of a bent "
            f"strip stay plane by themselves and change their height by only (pi h / L)^2 / 2 = {100 * strain**2 / 2:.2f} %, so here the two "
            "loads differ within about one height of the tip and give the same circle; with a Poisson's ratio they need not.",
            "The run must report results at load factor 0.5 as well as at the end.",
            f"The surface strain reaches {100 * strain:.1f} %. That is small enough for the beam solution within the "
            "1 % band, but the stress is far beyond any real yield: this is a kinematics test, not a real part.",
            f"A perfect solution of the solid strip misses these targets by {SOLID_TIP_OFFSET[0]:.5f} L at the half circle and "
            f"{SOLID_TIP_OFFSET[1]:.5f} L at the full circle (largest component; the band is 0.01 L), and a finer mesh does not bring it "
            "closer. The beam formula takes the strain as small; at finite strain the solid strip turns (2 pi h / L)^2 / 2 = "
            f"{200 * strain**2:.2f} % further than E I / M says.",
            "The tip passes through the root at the end; self-contact must stay off.",
            "The bands are 1 % of the length for every component, because two of the exact values are zero.",
        ],
        notes=["CalculiX does not run this case: it refuses a moment load together with large rotation, because its nodal forces do "
               "not turn with the face. With the moment on a rigid body instead it stopped at 0.16 to 0.20 of the load."],
    )
