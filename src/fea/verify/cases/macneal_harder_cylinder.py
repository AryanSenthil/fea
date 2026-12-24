"""MacNeal-Harder thick-walled cylinder at nu = 0.4999: a volumetric-locking check (plane strain)."""

from __future__ import annotations

from pathlib import Path

from . import _parts
from ._materials import elastic
from ._sources import MACNEAL_HARDER, SAP2000_4002
from .base import BenchmarkCase, GeometryFacts, GeometryRecipe, MeshGuidance, mm
from .lame_cylinder import NAMES, lame, plane_strain_targets, ring_study
from .lame_cylinder import RING_SYMMETRY as _RING_SYMMETRY

CASE_ID = "macneal_harder_cylinder"
#: MacNeal and Harder use radii 3 and 9 and thickness 1 (consistent units); here they are scaled to mm x 10.
PARAMS = {"inner_radius": 30.0, "outer_radius": 90.0, "height": 10.0}
POISSON = 0.4999
#: E / p = 1000 as in the paper (E = 1000, p = 1).
MATERIAL = elastic("macneal_harder_near_incompressible", 1e9, POISSON, 1000.0,
                   "MacNeal and Harder (1985) thick-walled cylinder: E = 1000, nu = 0.4999 (E scaled to 1 GPa)")
PRESSURE = 1e6  # Pa, so p / E = 1e-3 as in the paper
#: The paper's Table 5 value of u(a) for radii 3 and 9 at nu = 0.4999 (consistent units).
PUBLISHED_UR = 5.0623e-3


def build_geometry(out_dir: Path, *, inner_radius: float, outer_radius: float, height: float) -> Path:
    """Quarter ring slice, radii 30 and 90 mm, 10 mm along z."""
    return _parts.write_quarter_ring(out_dir, CASE_ID, inner_radius, outer_radius, height, NAMES, "cylinder")


def geometry_facts(*, inner_radius: float, outer_radius: float, height: float) -> GeometryFacts:
    a, b, h = inner_radius, outer_radius, height
    return _parts.quarter_ring_facts(a, b, h, NAMES, "cylinder",
                                     {"bore": (a, 0.0, h / 2), "outer": (b, 0.0, h / 2), "mid": ((a + b) / 2, 0.0, h / 2)})


def case() -> BenchmarkCase:
    a, b, h = PARAMS["inner_radius"], PARAMS["outer_radius"], PARAMS["height"]
    exact = lame(PRESSURE, a * 1e-3, b * 1e-3, MATERIAL.youngs_modulus, POISSON, a * 1e-3)["u_r"]
    scaled_published = PUBLISHED_UR * a * 1e-3 / 3.0
    confirmation = (
        f"Lame plane-strain closed form gives u(a) = {exact:.6e} m; MacNeal-Harder Table 5 gives 5.0623e-3 for "
        f"radius 3, i.e. {scaled_published:.4e} m at this scale; SAP2000 VE 4-002 (free) lists 0.005062"
    )
    targets = plane_strain_targets(CASE_ID, PRESSURE, a, b, h, MATERIAL.youngs_modulus, POISSON, MACNEAL_HARDER,
                                   confirmation)
    return BenchmarkCase(
        id=CASE_ID,
        title="MacNeal-Harder thick-walled cylinder, nu = 0.4999 (locking check)",
        study_type="static",
        tier="T1",
        summary="MacNeal and Harder's near-incompressible cylinder: radii 3 and 9, unit internal pressure, E = 1000, "
        "nu = 0.4999, plane strain. Here radii 30 and 90 mm, a 10 mm slice of one quarter, E = 1 GPa and "
        "p = 1 MPa keep p/E = 1e-3. The answer is Lame's; an element that locks shows a stiff bore displacement "
        "and oscillating pressure.",
        source=MACNEAL_HARDER,
        geometry=GeometryRecipe(builder=f"{__name__}:build_geometry", facts=f"{__name__}:geometry_facts",
                                params=PARAMS, description="quarter ring a = 30, b = 90 mm, 10 mm along z"),
        study=ring_study(CASE_ID, MATERIAL, PRESSURE),
        targets=targets,
        mesh=MeshGuidance(sizes=(0.012, 0.006, 0.003),
                          notes="coarse = 5 elements across the wall, as in the paper's 5 x 1 mesh"),
        model_fraction=0.25,
        symmetry=[*_RING_SYMMETRY[:3],
                  _RING_SYMMETRY[3].model_copy(update={"offset": h * 1e-3})],
        traps=[
            "The paper used a 10-degree segment (as restated by SAP2000 VE 4-002); a quarter gives the same Lame "
            "field.",
            "Plain TET10 (C3D10) is quadratic and does not lock badly in displacement, but its pressure and "
            "sigma_zz oscillate at nu = 0.4999: compare the stress targets, not only u(a).",
            "Keep the linear solve in FP64: the bulk-to-shear modulus ratio is about 1.7e4, which degrades an "
            "FP32 factorization.",
        ],
        notes=[f"Free restatement with the same numbers: {SAP2000_4002.url}",
               f"Point of the bore target: {mm((a, 0.0, h / 2))} m."],
    )
