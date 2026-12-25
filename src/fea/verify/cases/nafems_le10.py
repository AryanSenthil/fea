"""NAFEMS LE10, thick plate under pressure (quarter model, mid-plane line support)."""

from __future__ import annotations

from pathlib import Path

from fea.core.geometry import FacesByName
from fea.core.study import (
    Displacement,
    EdgeDisplacement,
    Frictionless,
    MaterialAssignment,
    PressureLoad,
    StudySpec,
    StudyType,
)

from . import _ellipse
from ._materials import elastic
from ._sources import ABQ_LE10, NAFEMS_TNSB
from ._spec import between
from .base import (
    BenchmarkCase,
    Citation,
    GeometryFacts,
    GeometryRecipe,
    LocalSizeHint,
    MeshGuidance,
    PointValue,
    SymmetryPlane,
    Target,
    mm,
    stress_bands,
)

CASE_ID = "nafems_le10"
#: z = 0 is the mid-plane; top face (loaded) at +half_thickness.
PARAMS = {"half_thickness": 300.0}
NAMES = {"inner": "inner", "outer": "outer", "x0": "face_ab", "y0": "face_cd", "bottom": "bottom", "top": "top"}
SPLIT = ("outer_lower", "outer_upper")
MATERIAL = elastic("nafems_le10_steel", 210e9, 0.3, 7800.0, "NAFEMS LE10: E = 210 GPa, nu = 0.3 (density unused)")
PRESSURE = 1e6  # Pa, downward on the top face
TARGET = -5.38e6
#: The quarter-model volume the build plan quotes (mm^3, four digits); the exact value is pi/4 * 6.9375e6 * 600.
PLAN_VOLUME = 3.269e9


def build_geometry(out_dir: Path, *, half_thickness: float) -> Path:
    """The LE10 quarter plate, z from -half_thickness to +half_thickness, outer face split at z = 0."""
    h = half_thickness
    return _ellipse.write(out_dir, CASE_ID, -h, h, NAMES, "plate", split_z=0.0, split_names=SPLIT)


def geometry_facts(*, half_thickness: float) -> GeometryFacts:
    h = half_thickness
    return _ellipse.facts(-h, h, NAMES, "plate", {"D": (2000.0, 0.0, h)}, split_z=0.0, split_names=SPLIT)


def case() -> BenchmarkCase:
    h = PARAMS["half_thickness"]
    target = Target(
        name="sigma_yy_D", quantity="sigma_yy at D = (2000, 0, 300) mm, on the loaded top face",
        extraction=PointValue(field="stress", component="yy", point=mm((2000.0, 0.0, h))),
        value=TARGET, unit="Pa", tolerances=stress_bands(), status="confirmed", basis="published",
        citation=Citation(document="FeenoX / Fino NAFEMS LE10 case (restates the NAFEMS target)", access="free",
                          url="https://www.seamplex.com/fino/cases/012-nafems-le10",
                          note="also COMSOL thick_plate model doc and the Abaqus Benchmarks mirror (unsigned there)"),
        confirmation="read 2026-12-21: -5.38 MPa on the FeenoX/Fino and COMSOL pages; Abaqus, Altair and SimScale "
        "print it unsigned while their computed values are negative",
        correction="fable-03 gave 5.38 MPa without the sign; review-07 corrected it to -5.38 MPa",
    )
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.STATIC,
        materials=[MaterialAssignment(material=MATERIAL)],
        supports=[
            Frictionless(faces=FacesByName(names=["face_cd"])),
            Frictionless(faces=FacesByName(names=["face_ab"])),
            Displacement(faces=FacesByName(names=list(SPLIT)), ux=0.0, uy=0.0),
            EdgeDisplacement(edges=between(*SPLIT), uz=0.0),
        ],
        loads=[PressureLoad(faces=FacesByName(names=["top"]), magnitude=PRESSURE)],
        assumptions=["linear elastic", "uz = 0 on the outer mid-plane line EE' (edge support)"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="NAFEMS LE10 thick plate under pressure",
        study_type=StudyType.STATIC,
        tier="T1",
        summary="A 0.6 m thick plate with the LE1 elliptic-annulus plan shape (quarter model) carries 1 MPa downward "
        "pressure on its top face. uy = 0 on the y = 0 face DCD'C', ux = 0 on the x = 0 face ABA'B', ux = uy = 0 on "
        "the whole outer curved face BCB'C', and uz = 0 only along the outer edge's mid-thickness line EE'. "
        "Steel, E = 210 GPa, nu = 0.3. Target: sigma_yy = -5.38 MPa at D on the top face.",
        source=NAFEMS_TNSB.model_copy(update={"section": "LE10 thick plate pressure"}),
        geometry=GeometryRecipe(builder=f"{__name__}:build_geometry", facts=f"{__name__}:geometry_facts",
                                params=PARAMS,
                                description="LE10 quarter plate, z from -300 to 300 mm, outer face split at z = 0"),
        study=study,
        targets=[target],
        mesh=MeshGuidance(sizes=(0.15, 0.075, 0.0375),
                          local=[LocalSizeHint(faces=["inner"], sizes=(0.075, 0.0375, 0.01875))], min_layers=2,
                          notes="refine along the inner edge where D sits; the EE' line support is singular, so "
                          "do not refine there to chase convergence"),
        model_fraction=0.25,
        symmetry=[SymmetryPlane(normal=(1, 0, 0), faces=["face_ab"]), SymmetryPlane(normal=(0, 1, 0), faces=["face_cd"])],
        traps=[
            "The uz = 0 support acts on a line: the outer face is split at z = 0 so the line exists, and the "
            "study names it by the two faces that meet there, outer_lower and outer_upper.",
            "The line support is singular (COMSOL notes it); stresses near the outer edge are mesh dependent, D is "
            "far enough away.",
            "Abaqus's own C3D10 results are -5.44 (coarse) and -5.77 MPa (fine): quadratic tets scatter by several "
            "percent at D on NAFEMS-like meshes.",
            "Sources disagree on where z = 0 is; here it is the mid-plane, so D = (2000, 0, +300) mm.",
            f"Geometry check: the build plan quotes {PLAN_VOLUME:.4g} mm^3 for the quarter, which is the exact "
            "pi/4 (3250 * 2750 - 2000 * 1000) * 600 = 3.26922e9 mm^3 rounded to four digits; the exact closed form "
            "is the check (the rounded number agrees to 7e-5, not to 1e-6).",
        ],
        notes=[ABQ_LE10.text() + " " + (ABQ_LE10.url or "")],
    )
