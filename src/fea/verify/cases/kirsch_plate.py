"""Kirsch: a wide plate with a small circular hole in uniaxial tension, Kt -> 3 (plane-strain slice)."""

from __future__ import annotations

import math
from pathlib import Path

from build123d import Align, Box, Cylinder, GeomType

from fea.core.geometry import FacesByName
from fea.core.study import ForceLoad, Frictionless, MaterialAssignment, StudySpec, StudyType

from ._geom import name_faces, of_type, plane, single_solid, write_named_step
from ._materials import STEEL
from ._sources import TIMOSHENKO_GOODIER
from .base import (
    TOL_EQUILIBRIUM,
    BenchmarkCase,
    FaceFact,
    GeometryFacts,
    GeometryRecipe,
    LocalSizeHint,
    MeshGuidance,
    PointValue,
    ReactionResultant,
    SymmetryPlane,
    Target,
    fail_within,
    mm,
    stress_bands,
)

CASE_ID = "kirsch_plate"
#: Quarter plate: half-length along x (load), half-width along y, slice thickness along z; hole radius.
PARAMS = {"half_length": 400.0, "half_width": 200.0, "thickness": 10.0, "hole_radius": 10.0}
SIGMA0 = 100e6  # Pa, far-field tension along x
#: Heywood's finite-width estimate for d/W = 0.05 (gross section): Kt = (2 + (1 - d/W)^3) / (1 - d/W).
HEYWOOD_KT = (2 + 0.95**3) / 0.95


def build_geometry(out_dir: Path, *, half_length: float, half_width: float, thickness: float,
                   hole_radius: float) -> Path:
    """Quarter plate x in [0, half_length], y in [0, half_width], z in [0, thickness], hole at the origin."""
    plate = Box(half_length, half_width, thickness, align=(Align.MIN, Align.MIN, Align.MIN))
    hole = Cylinder(hole_radius, thickness + 2.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).translate((0, 0, -1))
    solid = single_solid(plate - hole)
    rules = {
        "hole": of_type(GeomType.CYLINDER),
        "sym_x": plane((-1, 0, 0), 0.0),
        "sym_y": plane((0, -1, 0), 0.0),
        "end_z0": plane((0, 0, -1), 0.0),
        "end_z1": plane((0, 0, 1), thickness),
        "load_end": plane((1, 0, 0), half_length),
        "side": plane((0, 1, 0), half_width),
    }
    return write_named_step(out_dir, CASE_ID, {"plate": solid}, name_faces(solid, rules))


def geometry_facts(*, half_length: float, half_width: float, thickness: float, hole_radius: float) -> GeometryFacts:
    L, W, t, r = half_length, half_width, thickness, hole_radius
    face_area = L * W - math.pi * r * r / 4
    faces = [
        FaceFact(name="hole", count=1, area=math.pi / 2 * r * t, surface="cylinder"),
        FaceFact(name="sym_x", count=1, area=(W - r) * t, surface="plane", normal=(-1.0, 0.0, 0.0)),
        FaceFact(name="sym_y", count=1, area=(L - r) * t, surface="plane", normal=(0.0, -1.0, 0.0)),
        FaceFact(name="end_z0", count=1, area=face_area, surface="plane", normal=(0.0, 0.0, -1.0)),
        FaceFact(name="end_z1", count=1, area=face_area, surface="plane", normal=(0.0, 0.0, 1.0)),
        FaceFact(name="load_end", count=1, area=W * t, surface="plane", normal=(1.0, 0.0, 0.0)),
        FaceFact(name="side", count=1, area=L * t, surface="plane", normal=(0.0, 1.0, 0.0)),
    ]
    points = {"hole_top": (0.0, r, t / 2), "hole_side": (r, 0.0, t / 2)}
    return GeometryFacts(volume=face_area * t, bodies={"plate": face_area * t}, faces=faces, points=points,
                         formula="(L W - pi r^2 / 4) t")


def case() -> BenchmarkCase:
    L, W, t, r = (PARAMS[k] for k in ("half_length", "half_width", "thickness", "hole_radius"))
    force = SIGMA0 * W * 1e-3 * t * 1e-3
    cite = TIMOSHENKO_GOODIER.model_copy(update={"section": "s35 (Kirsch, 1898: circular hole in a plate in tension)"})
    conf = ("Kirsch closed form for an infinite plate, evaluated in code; the in-plane stresses of this traction "
            "problem do not depend on the elastic constants (Michell), so plane strain gives the plane-stress values")
    targets = [
        Target(name="kt_hole_top", quantity="stress xx at the hole edge on the y axis (peak hoop stress)",
               extraction=PointValue(field="stress", component="xx", point=mm((0.0, r, t / 2))),
               value=3 * SIGMA0, unit="Pa", tolerances=stress_bands(), status="confirmed", basis="closed_form",
               citation=cite, formula="3 sigma0 (infinite plate)", confirmation=conf),
        Target(name="hoop_hole_side", quantity="stress yy at the hole edge on the x axis (load axis)",
               extraction=PointValue(field="stress", component="yy", point=mm((r, 0.0, t / 2))),
               value=-SIGMA0, unit="Pa", tolerances=stress_bands(), status="confirmed", basis="closed_form",
               citation=cite, formula="-sigma0 (infinite plate)", confirmation=conf),
        Target(name="reaction_x", quantity="reaction force x on the x = 0 symmetry face",
               extraction=ReactionResultant(faces=["sym_x"], component="x"),
               value=-force, unit="N", tolerances=fail_within(TOL_EQUILIBRIUM), status="confirmed",
               basis="closed_form", citation=cite, formula="-sigma0 W t", confirmation="equilibrium"),
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.STATIC,
        materials=[MaterialAssignment(material=STEEL)],
        supports=[Frictionless(faces=FacesByName(names=[n])) for n in ("sym_x", "sym_y", "end_z0", "end_z1")],
        loads=[ForceLoad(faces=FacesByName(names=["load_end"]), vector=(force, 0.0, 0.0))],
        assumptions=["linear elastic", "small strain", "plane strain slice (both z faces held)"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Kirsch plate with a circular hole in tension (Kt = 3)",
        study_type=StudyType.STATIC,
        tier="T1",
        summary="A plate 800 mm long and 400 mm wide with a 20 mm central hole carries 100 MPa far-field tension "
        "along x. A quarter of a 10 mm slice is modelled with both z faces held (plane strain). The peak hoop "
        "stress at the hole is 3 x 100 MPa and the stress on the load axis at the hole is -100 MPa.",
        source=cite,
        geometry=GeometryRecipe(builder=f"{__name__}:build_geometry", facts=f"{__name__}:geometry_facts",
                                params=PARAMS, description="quarter plate 400 x 200 x 10 mm, hole radius 10 mm"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.01, 0.005, 0.0025),
                          local=[LocalSizeHint(faces=["hole"], sizes=(0.002, 0.001, 0.0005))],
                          notes="about 8, 16, 32 TET10 around the quarter hole"),
        model_fraction=0.25,
        symmetry=[SymmetryPlane(normal=(1, 0, 0), faces=["sym_x"]), SymmetryPlane(normal=(0, 1, 0), faces=["sym_y"])],
        traps=[
            f"Finite width: d/W = 0.05 raises the gross-section Kt to about {HEYWOOD_KT:.4f} by Heywood's "
            "approximation (estimate, +0.26 %); the target is the infinite-plate 3.",
            "Plane strain is chosen on purpose: a free-faced thin slice would add a 3D through-thickness effect at "
            "the hole (mid-plane Kt rises with t/r); holding both faces removes it exactly.",
            "Nodal stresses are averaged from integration points; with coarse hole meshes the peak is low.",
        ],
    )
