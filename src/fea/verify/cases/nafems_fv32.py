"""NAFEMS FV32: in-plane vibration of a cantilevered tapered membrane (half-thickness solid)."""

from __future__ import annotations

import math
from pathlib import Path

from build123d import Polyline, extrude, make_face

from fea.core.study import Displacement, MaterialAssignment, ModalOptions, StudySpec, StudyType

from ._geom import name_faces, plane, single_solid, write_named_step
from ._materials import elastic
from ._sources import ABQ_FV32, NAFEMS_R0015
from ._spec import on, recipe, rollers
from .base import (
    TOL_FREQUENCY,
    BenchmarkCase,
    FaceFact,
    GeometryFacts,
    MeshGuidance,
    ModeFrequency,
    SymmetryPlane,
    Target,
    fail_within,
)

CASE_ID = "nafems_fv32"
#: Trapezium along x: half-depths at the root and at the tip; ``half_thickness`` along z from the mid-plane.
PARAMS = {"length": 10000.0, "root_half_depth": 2500.0, "tip_half_depth": 500.0, "half_thickness": 25.0}
MATERIAL = elastic("nafems_fv32_steel", 200e9, 0.3, 8000.0, "NAFEMS FV32 definition")
#: NAFEMS reference frequencies, Hz (R0015, as restated on the Abaqus page).
FREQUENCIES = (44.623, 130.03, 162.70, 246.05, 379.90, 391.44)
AXIAL_MODES = (3, 6)


def build_geometry(out_dir: Path, *, length: float, root_half_depth: float, tip_half_depth: float,
                   half_thickness: float) -> Path:
    """Half the membrane thickness, mid-plane at z = 0."""
    corners = [(0, -root_half_depth), (length, -tip_half_depth), (length, tip_half_depth), (0, root_half_depth)]
    solid = single_solid(extrude(make_face(Polyline(*corners, close=True)), amount=half_thickness, dir=(0, 0, 1)))
    slope = (root_half_depth - tip_half_depth, length)
    offset = root_half_depth * length / math.hypot(*slope)
    rules = {
        "root": plane((-1, 0, 0), 0.0),
        "tip": plane((1, 0, 0), length),
        "edge_low": plane((slope[0], -slope[1], 0), offset),
        "edge_high": plane((slope[0], slope[1], 0), offset),
        "mid_plane": plane((0, 0, -1), 0.0),
        "free_face": plane((0, 0, 1), half_thickness),
    }
    return write_named_step(out_dir, CASE_ID, {"membrane": solid}, name_faces(solid, rules))


def geometry_facts(*, length: float, root_half_depth: float, tip_half_depth: float,
                   half_thickness: float) -> GeometryFacts:
    L, r, e, t = length, root_half_depth, tip_half_depth, half_thickness
    area = L * (r + e)
    side = math.hypot(L, r - e)
    n = ((r - e) / side, L / side)
    faces = [
        FaceFact(name="root", count=1, area=2 * r * t, surface="plane", normal=(-1.0, 0.0, 0.0)),
        FaceFact(name="tip", count=1, area=2 * e * t, surface="plane", normal=(1.0, 0.0, 0.0)),
        FaceFact(name="edge_low", count=1, area=side * t, surface="plane", normal=(n[0], -n[1], 0.0)),
        FaceFact(name="edge_high", count=1, area=side * t, surface="plane", normal=(n[0], n[1], 0.0)),
        FaceFact(name="mid_plane", count=1, area=area, surface="plane", normal=(0.0, 0.0, -1.0)),
        FaceFact(name="free_face", count=1, area=area, surface="plane", normal=(0.0, 0.0, 1.0)),
    ]
    return GeometryFacts(volume=area * t, bodies={"membrane": area * t}, faces=faces,
                         formula="length * (root_half_depth + tip_half_depth) * half_thickness")


def case() -> BenchmarkCase:
    targets = [
        Target(
            name=f"f{i}",
            quantity=f"in-plane natural frequency {i} ({'axial' if i in AXIAL_MODES else 'bending'} mode)",
            extraction=ModeFrequency(mode=i), value=f, unit="Hz", tolerances=fail_within(TOL_FREQUENCY),
            status="confirmed", basis="published", citation=ABQ_FV32,
            confirmation="read from the free Abaqus benchmark page, which restates the NAFEMS reference; published "
            "quadratic plane-stress meshes land within 0.6 %",
        )
        for i, f in enumerate(FREQUENCIES, start=1)
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.MODAL,
        materials=[MaterialAssignment(material=MATERIAL)],
        supports=[Displacement(faces=on("root"), ux=0.0, uy=0.0), *rollers("mid_plane")],
        modal=ModalOptions(n_modes=8),
        assumptions=["linear elastic", "undamped", "plane stress: the outer face is free, only the mid-plane is held"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="NAFEMS FV32: cantilevered tapered membrane, in-plane modes",
        study_type=StudyType.MODAL,
        tier="T1",
        summary="A flat plate 10 m long tapers from 5 m deep at the clamped root to 1 m at the tip and is 0.05 m "
        "thick. Only in-plane motion is wanted. Half the thickness is modelled as a solid with a symmetry support "
        "on the mid-plane, which removes out-of-plane bending and keeps plane stress.",
        source=NAFEMS_R0015.model_copy(update={"section": "test FV32"}),
        geometry=recipe(__name__, PARAMS, "trapezium 10000 long, 5000 to 1000 deep, 25 mm (half) thick"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.5, 0.25, 0.125), min_layers=1,
                          notes="elements much wider than the 25 mm thickness are fine here: the fields are nearly "
                          "constant through it; if the mesher rejects the aspect ratio, use 0.1 m or less"),
        model_fraction=0.5,
        symmetry=[SymmetryPlane(normal=(0, 0, 1), faces=["mid_plane"])],
        traps=[
            "Do not hold u_z on both faces: that is plane strain and raises the frequencies by up to about 4.8 %.",
            "Without the mid-plane support the plate's out-of-plane bending modes come first and the numbering is lost.",
            "The root holds u_x and u_y only. Fixing u_z there as well changes little but is not the definition.",
            "No published three-dimensional solid result was found, so the solid's own offset is not known.",
        ],
    )
