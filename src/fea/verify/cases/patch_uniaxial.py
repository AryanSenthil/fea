"""Uniaxial patch test: a block in uniform tension must give the exact linear displacement field."""

from __future__ import annotations

from pathlib import Path

from fea.core.geometry import FacesByName
from fea.core.study import ForceLoad, Frictionless, MaterialAssignment, SolverOptions, StudySpec, StudyType

from . import _parts
from ._materials import STEEL
from .base import (
    TOL_PATCH,
    BenchmarkCase,
    Citation,
    FieldExtreme,
    GeometryFacts,
    GeometryRecipe,
    MeshGuidance,
    PointValue,
    ReactionResultant,
    SymmetryPlane,
    Target,
    fail_within,
    mm,
)

CASE_ID = "patch_uniaxial"
PARAMS = {"length": 100.0, "width": 40.0, "height": 20.0}
NAMES = {"x0": "sym_x", "x1": "load_end", "y0": "sym_y", "y1": "side_y", "z0": "sym_z", "z1": "side_z"}
SIGMA0 = 100e6  # Pa, applied uniform tension
CORNER_MM = (100.0, 40.0, 20.0)

SOURCE = Citation(
    document="Uniform uniaxial stress in a linear-elastic block (Hooke's law); patch-test idea of Irons, "
    "solid patch test in MacNeal and Harder (1985)",
    access="paid",
    note="the exact field is u = (s/E) x, v = -nu (s/E) y, w = -nu (s/E) z; every element reproducing linear "
    "fields must match it to round-off",
)


def build_geometry(out_dir: Path, *, length: float, width: float, height: float) -> Path:
    """A block from the origin, faces named for the symmetry supports and the loaded end."""
    return _parts.write_box(out_dir, CASE_ID, (length, width, height), (0.0, 0.0, 0.0), NAMES, "block")


def geometry_facts(*, length: float, width: float, height: float) -> GeometryFacts:
    return _parts.box_facts((length, width, height), NAMES, "block", {"corner": (length, width, height)})


def case() -> BenchmarkCase:
    E, nu = STEEL.youngs_modulus, STEEL.poisson_ratio
    L, W, H = (PARAMS["length"] * 1e-3, PARAMS["width"] * 1e-3, PARAMS["height"] * 1e-3)
    force = SIGMA0 * W * H
    strain = SIGMA0 / E
    exact = Citation(document=SOURCE.document, access=SOURCE.access, note="closed form evaluated in code")
    zero_band = fail_within(absolute=TOL_PATCH * SIGMA0)

    def zero_stress(component: str) -> Target:
        return Target(
            name=f"s{component}_zero",
            quantity=f"largest |stress {component}| over all nodes (exactly zero in uniaxial tension)",
            extraction=FieldExtreme(field="stress", component=component, statistic="max_abs"),
            value=0.0, unit="Pa", tolerances=zero_band, status="confirmed", basis="closed_form", citation=exact,
            formula="0", confirmation="exact solution of the boundary-value problem",
        )

    targets = [
        Target(name="sxx_max", quantity="largest stress xx over all nodes",
               extraction=FieldExtreme(field="stress", component="xx", statistic="max"),
               value=SIGMA0, unit="Pa", tolerances=fail_within(TOL_PATCH), status="confirmed", basis="closed_form",
               citation=exact, formula="F / (W H)", confirmation="exact solution"),
        Target(name="sxx_min", quantity="smallest stress xx over all nodes",
               extraction=FieldExtreme(field="stress", component="xx", statistic="min"),
               value=SIGMA0, unit="Pa", tolerances=fail_within(TOL_PATCH), status="confirmed", basis="closed_form",
               citation=exact, formula="F / (W H)", confirmation="exact solution"),
        *(zero_stress(c) for c in ("yy", "zz", "xy", "yz", "zx")),
        Target(name="ux_corner", quantity="displacement x at the far corner",
               extraction=PointValue(field="displacement", component="x", point=mm(CORNER_MM)),
               value=strain * L, unit="m", tolerances=fail_within(TOL_PATCH), status="confirmed",
               basis="closed_form", citation=exact, formula="sigma0 L / E", confirmation="exact solution"),
        Target(name="uy_corner", quantity="displacement y at the far corner",
               extraction=PointValue(field="displacement", component="y", point=mm(CORNER_MM)),
               value=-nu * strain * W, unit="m", tolerances=fail_within(TOL_PATCH), status="confirmed",
               basis="closed_form", citation=exact, formula="-nu sigma0 W / E", confirmation="exact solution"),
        Target(name="uz_corner", quantity="displacement z at the far corner",
               extraction=PointValue(field="displacement", component="z", point=mm(CORNER_MM)),
               value=-nu * strain * H, unit="m", tolerances=fail_within(TOL_PATCH), status="confirmed",
               basis="closed_form", citation=exact, formula="-nu sigma0 H / E", confirmation="exact solution"),
        Target(name="reaction_x", quantity="reaction force x on the x = 0 symmetry face",
               extraction=ReactionResultant(faces=["sym_x"], component="x"),
               value=-force, unit="N", tolerances=fail_within(TOL_PATCH), status="confirmed", basis="closed_form",
               citation=exact, formula="-sigma0 W H", confirmation="equilibrium"),
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.STATIC,
        materials=[MaterialAssignment(material=STEEL)],
        supports=[Frictionless(faces=FacesByName(names=[n])) for n in ("sym_x", "sym_y", "sym_z")],
        loads=[ForceLoad(faces=FacesByName(names=["load_end"]), vector=(force, 0.0, 0.0))],
        solver=SolverOptions(precision="double", tolerance=1e-13),
        assumptions=["linear elastic", "small strain", "uniform traction on the loaded end"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Uniaxial patch test (block in uniform tension)",
        study_type=StudyType.STATIC,
        tier="T0",
        summary="A 100 x 40 x 20 mm steel block, held by three frictionless symmetry planes, carries 100 MPa of "
        "uniform tension on its far x face. The exact solution is a linear displacement field and a constant "
        "stress; TET10 must reproduce it to round-off on any valid mesh.",
        source=SOURCE,
        geometry=GeometryRecipe(builder=f"{__name__}:build_geometry", facts=f"{__name__}:geometry_facts",
                                params=PARAMS, description="block 100 x 40 x 20 mm from the origin"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.02, 0.01, 0.005),
                          notes="any valid mesh passes; distorted meshes are the real test"),
        model_fraction=0.125,
        symmetry=[SymmetryPlane(normal=(1, 0, 0), faces=["sym_x"]), SymmetryPlane(normal=(0, 1, 0), faces=["sym_y"]),
                  SymmetryPlane(normal=(0, 0, 1), faces=["sym_z"])],
        traps=[
            "The tolerance is round-off: run the linear solve in FP64 to a residual near 1e-13 "
            "(the mixed-precision path stops at 1e-10 and may not reach 1e-10 in stress).",
            "Curved TET10 is irrelevant here (all faces are flat), but a mesher that moves mid-side nodes off "
            "straight edges would break the patch test.",
        ],
    )
