"""NAFEMS LE1, elliptic membrane, as an exact plane-strain slice of the quarter annulus."""

from __future__ import annotations

from pathlib import Path

from fea.core.geometry import FacesByName
from fea.core.study import Frictionless, MaterialAssignment, PressureLoad, StudySpec, StudyType

from . import _ellipse
from ._materials import elastic
from ._sources import ABQ_LE1, NAFEMS_TNSB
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

CASE_ID = "nafems_le1"
#: Slice thickness along z (mm); any value works for the plane-strain slice; 100 mm is the NAFEMS thickness.
PARAMS = {"thickness": 100.0}
NAMES = {"inner": "edge_ad", "outer": "edge_bc", "x0": "edge_ab", "y0": "edge_cd", "bottom": "face_z0", "top": "face_z1"}
MATERIAL = elastic("nafems_le1_steel", 210e9, 0.3, 7800.0, "NAFEMS LE1: E = 210 GPa, nu = 0.3 (density unused)")
PRESSURE = 10e6  # Pa, outward (tension) on the outer edge BC
TARGET = 92.7e6
COMSOL_2D = 92.65817e6  # a more precise 2D reference quoted by COMSOL

LE1_TARGET_CITE = ABQ_LE1.model_copy(update={"note": "target sigma_yy at D = 92.7 MPa; also on help.altair.com "
                                             "nafems_test_problem_le1_r.htm"})

LE1_TRAPS = [
    "D = (2000, 0) mm is the end of the inner ellipse's major axis on the y = 0 face; there sigma_yy is the hoop "
    "(tangential) stress. Some vendors rotate axes (Fusion reports it as sigma_zz).",
    "Positive pressure in StudySpec pushes into the body: the outward 10 MPa tension is magnitude -10 MPa.",
    "Review-07 corrected an earlier claim: TET4 is 28-42 % low here, not '39-74 % off'; TET10 lands 2.8-3.5 % high "
    "on Altair's NAFEMS meshes (95.96 and 95.28 MPa).",
    "Nodal averaging at D mixes the inner-edge and symmetry-face elements; coarse meshes overshoot.",
]


def build_geometry(out_dir: Path, *, thickness: float) -> Path:
    """The LE1 quarter annulus extruded from z = 0 to z = thickness."""
    return _ellipse.write(out_dir, CASE_ID, 0.0, thickness, NAMES, "membrane")


def geometry_facts(*, thickness: float) -> GeometryFacts:
    return _ellipse.facts(0.0, thickness, NAMES, "membrane", {"D": (2000.0, 0.0, thickness / 2)})


def case() -> BenchmarkCase:
    t = PARAMS["thickness"]
    target = Target(
        name="sigma_yy_D", quantity="tangential (hoop) stress sigma_yy at D = (2000, 0) mm, mid-slice",
        extraction=PointValue(field="stress", component="yy", point=mm((2000.0, 0.0, t / 2))),
        value=TARGET, unit="Pa", tolerances=stress_bands(), status="confirmed", basis="published",
        citation=LE1_TARGET_CITE,
        confirmation="read on the Abaqus Benchmarks mirror and Altair's LE1 page (2026-12-21); COMSOL quotes "
        f"{COMSOL_2D / 1e6:.5f} MPa as a more precise 2D value",
    )
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.STATIC,
        materials=[MaterialAssignment(material=MATERIAL)],
        supports=[Frictionless(faces=FacesByName(names=[n])) for n in ("edge_ab", "edge_cd", "face_z0", "face_z1")],
        loads=[PressureLoad(faces=FacesByName(names=["edge_bc"]), magnitude=-PRESSURE)],
        assumptions=["linear elastic", "plane strain slice: in-plane stresses equal the plane-stress benchmark's"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="NAFEMS LE1 elliptic membrane (plane-strain slice)",
        study_type=StudyType.STATIC,
        tier="T1",
        summary="A quarter of an elliptic annulus (inner semi-axes 2 m by 1 m, outer 3.25 m by 2.75 m) carries 10 MPa "
        "outward pressure on its outer edge; the inner edge is free; ux = 0 on the x = 0 edge AB and uy = 0 on the "
        "y = 0 edge CD. Steel, E = 210 GPa, nu = 0.3. The benchmark is plane stress. Here it is a 100 mm slice with "
        "both z faces held (plane strain). The in-plane stresses of this traction problem do not depend on the "
        "elastic constants (Michell's theorem: the hole is traction free), so plane strain reproduces the plane-"
        "stress sigma_yy at D exactly: the slice adds no modelling error. The free-faced 3D version is "
        "nafems_le1_plane_stress_3d.",
        source=NAFEMS_TNSB.model_copy(update={"section": "LE1 elliptic membrane"}),
        geometry=GeometryRecipe(builder=f"{__name__}:build_geometry", facts=f"{__name__}:geometry_facts",
                                params=PARAMS, description="LE1 quarter annulus, z from 0 to 100 mm"),
        study=study,
        targets=[target],
        mesh=MeshGuidance(sizes=(0.1, 0.05, 0.025),
                          local=[LocalSizeHint(faces=["edge_ad"], sizes=(0.05, 0.025, 0.0125))],
                          notes="one or two TET10 layers through the slice suffice (the field is uniform in z)"),
        model_fraction=0.25,
        symmetry=[SymmetryPlane(normal=(1, 0, 0), faces=["edge_ab"]), SymmetryPlane(normal=(0, 1, 0), faces=["edge_cd"])],
        traps=LE1_TRAPS,
        notes=["Plane strain changes displacements and adds sigma_zz = nu (sigma_xx + sigma_yy); only in-plane "
               "stresses are compared, and those are exact.",
               Citation(document="COMSOL Application Gallery, Elliptic Membrane", access="free",
                        url="https://doc.comsol.com/6.1/doc/com.comsol.help.models.sme.elliptic_membrane/"
                        "elliptic_membrane.html").text()],
    )
