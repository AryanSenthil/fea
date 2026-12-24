"""Cantilever bar with a tip load: tip deflection, bending stress and root reaction from beam theory."""

from __future__ import annotations

from pathlib import Path

from fea.core.geometry import FacesByName
from fea.core.study import Fixed, ForceLoad, MaterialAssignment, StudySpec, StudyType

from . import _beam
from ._materials import STEEL
from ._sources import BEAM_THEORY
from .base import (
    TOL_DISPLACEMENT,
    TOL_EQUILIBRIUM,
    BenchmarkCase,
    GeometryFacts,
    GeometryRecipe,
    MeshGuidance,
    PointValue,
    ReactionResultant,
    Target,
    Tolerance,
    fail_within,
    mm,
    stress_bands,
)

CASE_ID = "cantilever_static"
PARAMS = dict(_beam.DEFAULTS)
LOAD = 100.0  # N, downward (-z) on the tip face
#: Shear correction factor of a rectangle used in the Timoshenko term (classical 5/6).
KAPPA = 5.0 / 6.0
#: Day-1 smoke gate in review-07 s4: the cantilever within 2 %.
TOL_TIP_FAIL = 0.02

TIP_MM = (1000.0, 0.0, 0.0)
MID_TOP_MM = (500.0, 0.0, 10.0)


def build_geometry(out_dir: Path, *, length: float, width: float, height: float) -> Path:
    """The bar, root at x = 0."""
    return _beam.write(out_dir, CASE_ID, length, width, height)


def geometry_facts(*, length: float, width: float, height: float) -> GeometryFacts:
    return _beam.facts(length, width, height, {"tip_centre": (length, 0.0, 0.0), "mid_top": (length / 2, 0.0, height / 2)})


def tip_deflection(P: float, L: float, E: float, nu: float, b: float, h: float) -> tuple[float, float]:
    """Bending and shear parts of the tip deflection of an end-loaded cantilever, m."""
    area, inertia, _ = _beam.section(b, h)
    shear_modulus = E / (2 * (1 + nu))
    return P * L**3 / (3 * E * inertia), P * L / (KAPPA * shear_modulus * area)


def case() -> BenchmarkCase:
    E, nu = STEEL.youngs_modulus, STEEL.poisson_ratio
    L, b, h = PARAMS["length"] * 1e-3, PARAMS["width"] * 1e-3, PARAMS["height"] * 1e-3
    bending, shear = tip_deflection(LOAD, L, E, nu, b, h)
    _, inertia, _ = _beam.section(b, h)
    sigma_mid = LOAD * (L / 2) * (h / 2) / inertia
    cite = BEAM_THEORY
    targets = [
        Target(
            name="tip_uz", quantity="vertical displacement at the centre of the tip face",
            extraction=PointValue(field="displacement", component="z", point=mm(TIP_MM)),
            value=-(bending + shear), unit="m",
            tolerances=[Tolerance(kind="warn", relative=TOL_DISPLACEMENT), Tolerance(kind="fail", relative=TOL_TIP_FAIL)],
            status="confirmed", basis="closed_form", citation=cite,
            formula="-(P L^3 / (3 E I) + P L / (kappa G A)), kappa = 5/6",
            confirmation=f"closed form evaluated in code; bending part {bending:.6e} m, shear part {shear:.3e} m",
        ),
        Target(
            name="sxx_mid_top", quantity="bending stress xx on the top surface at mid-span",
            extraction=PointValue(field="stress", component="xx", point=mm(MID_TOP_MM)),
            value=sigma_mid, unit="Pa", tolerances=stress_bands(), status="confirmed", basis="closed_form",
            citation=cite, formula="P (L/2) (h/2) / I",
            confirmation="beam theory; exact in Saint-Venant flexure away from the ends",
        ),
        Target(
            name="root_reaction_z", quantity="reaction force z on the fixed root face",
            extraction=ReactionResultant(faces=["root"], component="z"),
            value=LOAD, unit="N", tolerances=fail_within(TOL_EQUILIBRIUM), status="confirmed", basis="closed_form",
            citation=cite, formula="P", confirmation="equilibrium",
        ),
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.STATIC,
        materials=[MaterialAssignment(material=STEEL)],
        supports=[Fixed(faces=FacesByName(names=["root"]))],
        loads=[ForceLoad(faces=FacesByName(names=["tip"]), vector=(0.0, 0.0, -LOAD))],
        assumptions=["linear elastic", "small strain", "root face fully fixed", "tip load as uniform traction"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Cantilever bar with a tip load (beam theory)",
        study_type=StudyType.STATIC,
        tier="T0",
        summary="A steel bar 1000 mm long with a 30 mm wide (y) by 20 mm deep (z) section is fixed at x = 0 and "
        "carries 100 N downward spread over its tip face. Beam theory gives the tip deflection (with a small "
        "Timoshenko shear term), the mid-span bending stress and the root reaction.",
        source=BEAM_THEORY,
        geometry=GeometryRecipe(builder=f"{__name__}:build_geometry", facts=f"{__name__}:geometry_facts",
                                params=PARAMS, description="bar 1000 x 30 x 20 mm, root at x = 0, section centred"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.01, 0.005, 0.0025), min_layers=2,
                          notes="at least two TET10 through the 20 mm depth; coarse = 2, fine = 8"),
        traps=[
            "The fully fixed root face also stops Poisson contraction and warping there: a local stiffening of a "
            "few tenths of a percent (estimate), so the 3D tip deflection sits slightly below beam theory.",
            "Shear deformation adds only about 0.03 % at L/h = 50; it is in the target anyway.",
            "Stress at the root is singular at the clamped corners; the stress target is at mid-span on purpose.",
        ],
    )
