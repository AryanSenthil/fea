"""NAFEMS LE1 as a free-faced 3D plate of the NAFEMS thickness (half thickness, mid-plane symmetry)."""

from __future__ import annotations

from pathlib import Path

from fea.core.geometry import FacesByName
from fea.core.study import Frictionless, MaterialAssignment, PressureLoad, StudySpec, StudyType

from . import _ellipse
from ._sources import NAFEMS_TNSB
from .base import (
    BenchmarkCase,
    Citation,
    GeometryFacts,
    GeometryRecipe,
    LineAverage,
    LocalSizeHint,
    MeshGuidance,
    SymmetryPlane,
    Target,
    mm,
    stress_bands,
)
from .nafems_le1 import LE1_TARGET_CITE, LE1_TRAPS, MATERIAL, PRESSURE, TARGET

CASE_ID = "nafems_le1_plane_stress_3d"
#: Half of the NAFEMS 0.1 m membrane thickness; z = 0 is the mid-plane.
PARAMS = {"half_thickness": 50.0}
NAMES = {"inner": "edge_ad", "outer": "edge_bc", "x0": "edge_ab", "y0": "edge_cd", "bottom": "mid_plane",
         "top": "face_top"}
FUSION_3D = 92.83e6  # Fusion's 100 mm solid, parabolic tets, 150 mm elements


def build_geometry(out_dir: Path, *, half_thickness: float) -> Path:
    """The LE1 quarter annulus from the mid-plane z = 0 to the free face z = half_thickness."""
    return _ellipse.write(out_dir, CASE_ID, 0.0, half_thickness, NAMES, "membrane")


def geometry_facts(*, half_thickness: float) -> GeometryFacts:
    h = half_thickness
    return _ellipse.facts(0.0, h, NAMES, "membrane", {"D_mid": (2000.0, 0.0, 0.0), "D_face": (2000.0, 0.0, h)})


def case() -> BenchmarkCase:
    h = PARAMS["half_thickness"]
    target = Target(
        name="sigma_yy_D_mean", quantity="sigma_yy at D averaged through the thickness (mid-plane to free face)",
        extraction=LineAverage(field="stress", component="yy", start=mm((2000.0, 0.0, 0.0)), end=mm((2000.0, 0.0, h))),
        value=TARGET, unit="Pa", tolerances=stress_bands(), status="confirmed", basis="published",
        citation=LE1_TARGET_CITE,
        confirmation="the 2D plane-stress target (read 2026-12-21); a 3D plate departs from it by a small "
        "through-thickness effect (Fusion's 100 mm solid: 92.83 MPa, +0.14 %)",
    )
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.STATIC,
        materials=[MaterialAssignment(material=MATERIAL)],
        supports=[Frictionless(faces=FacesByName(names=[n])) for n in ("edge_ab", "edge_cd", "mid_plane")],
        loads=[PressureLoad(faces=FacesByName(names=["edge_bc"]), magnitude=-PRESSURE)],
        assumptions=["linear elastic", "3D plate of the NAFEMS 0.1 m thickness, faces free", "mid-plane symmetry"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="NAFEMS LE1 elliptic membrane as a 3D plate (plane stress by free faces)",
        study_type=StudyType.STATIC,
        tier="T1",
        summary="LE1 as a real 3D plate of the NAFEMS 0.1 m thickness. Half the thickness is modelled: the mid-plane "
        "z = 0 has a frictionless (symmetry) support, the face z = 50 mm is free, so the plate thins freely as "
        "plane stress assumes. The 3D solution departs from 2D plane stress near D by a through-thickness effect "
        "that grows like (t / rho)^2, with rho = b^2/a = 500 mm the inner ellipse's radius of curvature at D and "
        "t / rho = 0.2; Fusion's own 100 mm solid model reports 92.83 MPa (+0.14 %). The thickness average is "
        "compared, which is what plane stress represents.",
        source=NAFEMS_TNSB.model_copy(update={"section": "LE1 elliptic membrane"}),
        geometry=GeometryRecipe(builder=f"{__name__}:build_geometry", facts=f"{__name__}:geometry_facts",
                                params=PARAMS, description="LE1 quarter annulus, z from 0 (mid-plane) to 50 mm"),
        study=study,
        targets=[target],
        mesh=MeshGuidance(sizes=(0.1, 0.05, 0.025),
                          local=[LocalSizeHint(faces=["edge_ad"], sizes=(0.05, 0.025, 0.0125))], min_layers=2,
                          notes="two or more TET10 layers through the 50 mm half thickness to resolve the 3D effect"),
        model_fraction=0.125,
        symmetry=[SymmetryPlane(normal=(1, 0, 0), faces=["edge_ab"]), SymmetryPlane(normal=(0, 1, 0), faces=["edge_cd"]),
                  SymmetryPlane(normal=(0, 0, 1), faces=["mid_plane"])],
        traps=[*LE1_TRAPS,
               "Do not hold uz on a full face of a full-thickness model: that blocks the Poisson thinning and "
               "breaks plane stress. Mid-plane symmetry is the clean way to remove the z rigid-body motion."],
        notes=[Citation(document="Autodesk Fusion verification: NAFEMS LE1 with solid elements", access="free",
                        url="https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/"
                        "GUID-D258911F-A85E-44C3-A510-74585BA992A2.htm",
                        note=f"{FUSION_3D / 1e6:.2f} MPa with 150 mm parabolic tets").text()],
    )
