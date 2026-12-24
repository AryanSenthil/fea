"""Lame thick cylinder under internal pressure, plane strain (a quarter ring slice)."""

from __future__ import annotations

from pathlib import Path

from fea.core.geometry import FacesByName
from fea.core.study import Frictionless, MaterialAssignment, PressureLoad, StudySpec, StudyType

from . import _parts
from ._materials import STEEL
from ._sources import SAP2000_4002, TIMOSHENKO_GOODIER
from .base import (
    TOL_DISPLACEMENT,
    BenchmarkCase,
    GeometryFacts,
    GeometryRecipe,
    MeshGuidance,
    PointValue,
    SymmetryPlane,
    Target,
    fail_within,
    stress_bands,
)

CASE_ID = "lame_cylinder"
PARAMS = {"inner_radius": 100.0, "outer_radius": 200.0, "height": 20.0}
NAMES = {"inner": "bore", "outer": "outer", "x0": "sym_x", "y0": "sym_y", "z0": "end_z0", "z1": "end_z1"}
PRESSURE = 100e6  # Pa on the bore


def lame(p: float, a: float, b: float, E: float, nu: float, r: float) -> dict[str, float]:
    """Plane-strain Lame solution at radius r: sigma_r, sigma_t, sigma_z (Pa) and u_r (m)."""
    A = p * a * a / (b * b - a * a)
    B = p * a * a * b * b / (b * b - a * a)
    return {
        "sigma_r": A - B / r**2,
        "sigma_t": A + B / r**2,
        "sigma_z": 2 * nu * A,
        "u_r": (1 + nu) / E * ((1 - 2 * nu) * A * r + B / r),
    }


def build_geometry(out_dir: Path, *, inner_radius: float, outer_radius: float, height: float) -> Path:
    """The x >= 0, y >= 0 quarter of a ring slice, z from 0 to ``height``."""
    return _parts.write_quarter_ring(out_dir, CASE_ID, inner_radius, outer_radius, height, NAMES, "cylinder")


def geometry_facts(*, inner_radius: float, outer_radius: float, height: float) -> GeometryFacts:
    a, b, h = inner_radius, outer_radius, height
    points = {"bore": (a, 0.0, h / 2), "outer": (b, 0.0, h / 2), "mid": ((a + b) / 2, 0.0, h / 2)}
    return _parts.quarter_ring_facts(a, b, h, NAMES, "cylinder", points)


def plane_strain_targets(case_id: str, p: float, a_mm: float, b_mm: float, h_mm: float, E: float, nu: float,
                         cite, confirmation: str, stresses: bool = True) -> list[Target]:
    """Targets of the plane-strain Lame solution, shared with the MacNeal-Harder case."""
    a, b, z = a_mm * 1e-3, b_mm * 1e-3, h_mm * 1e-3 / 2
    at_a, at_b = lame(p, a, b, E, nu, a), lame(p, a, b, E, nu, b)
    mid = lame(p, a, b, E, nu, (a + b) / 2)
    disp = fail_within(TOL_DISPLACEMENT)
    out = [
        Target(name="ur_bore", quantity="radial displacement (x) at the bore, on the y = 0 plane",
               extraction=PointValue(field="displacement", component="x", point=(a, 0.0, z)),
               value=at_a["u_r"], unit="m", tolerances=disp, status="confirmed", basis="closed_form", citation=cite,
               formula="(1+nu) p a [(1-2nu) a^2 + b^2] / (E (b^2 - a^2))", confirmation=confirmation),
        Target(name="ur_outer", quantity="radial displacement (x) at the outer surface, on the y = 0 plane",
               extraction=PointValue(field="displacement", component="x", point=(b, 0.0, z)),
               value=at_b["u_r"], unit="m", tolerances=disp, status="confirmed", basis="closed_form", citation=cite,
               formula="(1+nu)/E [(1-2nu) A b + B/b], A = p a^2/(b^2-a^2), B = A b^2", confirmation=confirmation),
    ]
    if stresses:
        out += [
            Target(name="hoop_bore", quantity="hoop stress (yy on the y = 0 plane) at the bore",
                   extraction=PointValue(field="stress", component="yy", point=(a, 0.0, z)),
                   value=at_a["sigma_t"], unit="Pa", tolerances=stress_bands(), status="confirmed",
                   basis="closed_form", citation=cite, formula="p (b^2 + a^2) / (b^2 - a^2)",
                   confirmation=confirmation),
            Target(name="radial_bore", quantity="radial stress (xx on the y = 0 plane) at the bore",
                   extraction=PointValue(field="stress", component="xx", point=(a, 0.0, z)),
                   value=at_a["sigma_r"], unit="Pa", tolerances=stress_bands(), status="confirmed",
                   basis="closed_form", citation=cite, formula="-p", confirmation=confirmation),
            Target(name="hoop_outer", quantity="hoop stress (yy on the y = 0 plane) at the outer surface",
                   extraction=PointValue(field="stress", component="yy", point=(b, 0.0, z)),
                   value=at_b["sigma_t"], unit="Pa", tolerances=stress_bands(), status="confirmed",
                   basis="closed_form", citation=cite, formula="2 p a^2 / (b^2 - a^2)", confirmation=confirmation),
            Target(name="axial_mid", quantity="axial stress zz at mid-wall (uniform in plane strain)",
                   extraction=PointValue(field="stress", component="zz", point=((a + b) / 2, 0.0, z)),
                   value=mid["sigma_z"], unit="Pa", tolerances=stress_bands(), status="confirmed",
                   basis="closed_form", citation=cite, formula="2 nu p a^2 / (b^2 - a^2)", confirmation=confirmation),
        ]
    return out


def ring_study(name: str, material, pressure: float) -> StudySpec:
    """Plane strain: frictionless on both symmetry planes and both end faces; pressure on the bore."""
    return StudySpec(
        name=name,
        type=StudyType.STATIC,
        materials=[MaterialAssignment(material=material)],
        supports=[Frictionless(faces=FacesByName(names=[n])) for n in ("sym_x", "sym_y", "end_z0", "end_z1")],
        loads=[PressureLoad(faces=FacesByName(names=["bore"]), magnitude=pressure)],
        assumptions=["linear elastic", "small strain", "plane strain (both end faces held axially)"],
    )


RING_SYMMETRY = [
    SymmetryPlane(normal=(1, 0, 0), faces=["sym_x"]),
    SymmetryPlane(normal=(0, 1, 0), faces=["sym_y"]),
    SymmetryPlane(normal=(0, 0, 1), faces=["end_z0"]),
    SymmetryPlane(normal=(0, 0, 1), offset=PARAMS["height"] * 1e-3, faces=["end_z1"]),
]


def case() -> BenchmarkCase:
    a, b, h = PARAMS["inner_radius"], PARAMS["outer_radius"], PARAMS["height"]
    confirmation = ("closed form evaluated in code; the same formula reproduces the independent u(a) values of "
                    "SAP2000 Verification Example 4-002 (0.004582 at nu = 0.3) and MacNeal-Harder Table 5")
    targets = plane_strain_targets(CASE_ID, PRESSURE, a, b, h, STEEL.youngs_modulus, STEEL.poisson_ratio,
                                   TIMOSHENKO_GOODIER.model_copy(update={"section": "s33 (thick cylinder)"}),
                                   confirmation)
    return BenchmarkCase(
        id=CASE_ID,
        title="Lame thick cylinder under internal pressure (plane strain)",
        study_type=StudyType.STATIC,
        tier="T0",
        summary="A steel cylinder with 100 mm bore and 200 mm outer radius carries 100 MPa internal pressure. "
        "A 20 mm axial slice of one quarter is modelled; frictionless supports on both cut planes and both end "
        "faces make it exact plane strain, so Lame's solution holds everywhere.",
        source=TIMOSHENKO_GOODIER.model_copy(update={"section": "s33 (thick cylinder)"}),
        geometry=GeometryRecipe(builder=f"{__name__}:build_geometry", facts=f"{__name__}:geometry_facts",
                                params=PARAMS, description="quarter ring a = 100, b = 200 mm, 20 mm along z"),
        study=ring_study(CASE_ID, STEEL, PRESSURE),
        targets=targets,
        mesh=MeshGuidance(sizes=(0.025, 0.0125, 0.00625),
                          notes="coarse = 4 TET10 through the wall; the 1/r^2 field converges fast"),
        model_fraction=0.25,
        symmetry=RING_SYMMETRY,
        traps=[
            "Points sit on the y = 0 symmetry face, so radial = x and hoop = y there.",
            "Frictionless on both end faces is plane strain; free ends would change u_r and sigma_z but not "
            "sigma_r or sigma_t.",
        ],
        notes=["SAP2000 VE 4-002 is cited as the free page that confirms the displacement formula: "
               + SAP2000_4002.url],
    )
