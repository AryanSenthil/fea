"""Free thermal expansion: a uniformly heated block on three rollers must stay stress free."""

from __future__ import annotations

from pathlib import Path

from fea.core.study import MaterialAssignment, StudySpec, StudyType, TemperatureChange
from fea.verify import analytic

from . import _parts
from ._materials import STEEL
from ._sources import THERMOELASTICITY
from ._spec import cite, closed_form, recipe, rollers
from .base import (
    BenchmarkCase,
    FieldExtreme,
    GeometryFacts,
    MeshGuidance,
    PointValue,
    exact_bands,
    mm,
)

CASE_ID = "free_expansion"
PARAMS = {"length": 100.0, "width": 50.0, "height": 20.0}
NAMES = {"x0": "roller_x", "x1": "free_x", "y0": "roller_y", "y1": "free_y", "z0": "roller_z", "z1": "free_z"}
DELTA_T = 100.0  # K


def build_geometry(out_dir: Path, *, length: float, width: float, height: float) -> Path:
    """The block with one corner at the origin."""
    return _parts.write_box(out_dir, CASE_ID, (length, width, height), (0.0, 0.0, 0.0), NAMES, "block")


def geometry_facts(*, length: float, width: float, height: float) -> GeometryFacts:
    return _parts.box_facts((length, width, height), NAMES, "block", {"far_corner": (length, width, height)})


def case() -> BenchmarkCase:
    E, nu, alpha = STEEL.youngs_modulus, STEEL.poisson_ratio, STEEL.thermal_expansion
    ref = analytic.restrained_thermal_stress(E, nu, alpha, DELTA_T, restraint="free")
    corner = (PARAMS["length"], PARAMS["width"], PARAMS["height"])
    targets = [
        closed_form("von_mises_max", "largest von Mises stress anywhere (must vanish)",
                    FieldExtreme(field="von_mises", statistic="max"), ref["von_mises"], "Pa",
                    exact_bands(E * alpha * DELTA_T), cite(ref), "0"),
        *[closed_form(f"u{axis}_corner", f"displacement {axis} of the corner opposite the rollers",
                      PointValue(field="displacement", component=axis, point=mm(corner)),
                      ref["free_strain"] * size * 1e-3, "m", exact_bands(ref["free_strain"] * size * 1e-3), cite(ref),
                      f"alpha dT L{axis}")
          for axis, size in zip("xyz", corner, strict=True)],
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.STATIC,
        materials=[MaterialAssignment(material=STEEL)],
        supports=rollers("roller_x", "roller_y", "roller_z"),
        loads=[TemperatureChange(delta=DELTA_T)],
        assumptions=["linear elastic", "uniform temperature change", "rollers do not resist sliding"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Free thermal expansion of a block",
        study_type=StudyType.STATIC,
        tier="T0",
        summary="A steel block 100 x 50 x 20 mm rests on three mutually perpendicular rollers and is heated by 100 K. It "
        "grows by alpha dT in every direction and carries no stress.",
        source=THERMOELASTICITY,
        geometry=recipe(__name__, PARAMS, "block 100 x 50 x 20 mm, rollers on x = 0, y = 0 and z = 0"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.02, 0.01, 0.005), notes="any mesh gives the exact field"),
        traps=[
            "The stress is the small difference of two large numbers (total minus thermal strain), so round-off shows as "
            "a few Pa. The stress bands scale with E alpha dT = 252 MPa.",
            "Stress that does appear means the thermal strain is missing from stress recovery or a roller holds more "
            "than its normal direction.",
        ],
    )
