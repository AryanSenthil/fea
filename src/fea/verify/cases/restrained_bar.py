"""Heated bar held between two rigid walls: uniform stress -E alpha dT through the thermal-stress chain."""

from __future__ import annotations

from pathlib import Path

from fea.core.study import FixedTemperature, MaterialAssignment, StudySpec, StudyType
from fea.verify import analytic

from . import _parts
from ._materials import STEEL
from ._sources import THERMOELASTICITY
from ._spec import cite, closed_form, on, recipe, rollers
from .base import (
    BenchmarkCase,
    GeometryFacts,
    MeshGuidance,
    PointValue,
    ReactionResultant,
    exact_bands,
    mm,
)

CASE_ID = "restrained_bar"
PARAMS = {"length": 200.0, "width": 20.0, "height": 20.0}
NAMES = {"x0": "wall_x0", "x1": "wall_x1", "y0": "roller_y", "y1": "free_y", "z0": "roller_z", "z1": "free_z"}
T_REFERENCE, T_HOT = 293.15, 393.15  # K


def build_geometry(out_dir: Path, *, length: float, width: float, height: float) -> Path:
    """The bar with one corner at the origin, walls at x = 0 and x = length."""
    return _parts.write_box(out_dir, CASE_ID, (length, width, height), (0.0, 0.0, 0.0), NAMES, "bar")


def geometry_facts(*, length: float, width: float, height: float) -> GeometryFacts:
    points = {"centre": (length / 2, width / 2, height / 2), "free_side": (length / 2, width, height / 2)}
    return _parts.box_facts((length, width, height), NAMES, "bar", points)


def case() -> BenchmarkCase:
    ref = analytic.restrained_thermal_stress(STEEL.youngs_modulus, STEEL.poisson_ratio, STEEL.thermal_expansion,
                                             T_HOT - T_REFERENCE, restraint="axial")
    L, w, h = PARAMS["length"], PARAMS["width"], PARAMS["height"]
    stress, side = ref["blocked_stress"], ref["strain_yy"] * w * 1e-3
    force = stress * w * h * 1e-6
    targets = [
        closed_form("sxx_centre", "axial stress xx at the centre", PointValue(field="stress", component="xx",
                    point=mm((L / 2, w / 2, h / 2))), stress, "Pa", exact_bands(stress), cite(ref), "-E alpha dT"),
        closed_form("uy_free_side", "sideways displacement y of the free face at mid-length",
                    PointValue(field="displacement", component="y", point=mm((L / 2, w, h / 2))), side, "m",
                    exact_bands(side), cite(ref), "(1 + nu) alpha dT w"),
        closed_form("wall_reaction_x", "reaction force x of the wall at x = L on the bar",
                    ReactionResultant(faces=["wall_x1"], component="x"), force, "N", exact_bands(force), cite(ref),
                    "-E alpha dT A"),
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.THERMAL_STRESS,
        materials=[MaterialAssignment(material=STEEL)],
        supports=rollers("wall_x0", "wall_x1", "roller_y", "roller_z"),
        thermal=[FixedTemperature(faces=on("wall_x0", "wall_x1"), temperature=T_HOT)],
        reference_temperature=T_REFERENCE,
        assumptions=["linear elastic", "steady state", "walls rigid and frictionless", "stress free at 20 degC"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Heated bar between rigid walls",
        study_type=StudyType.THERMAL_STRESS,
        tier="T0",
        summary="A steel bar 200 x 20 x 20 mm fits exactly between two rigid frictionless walls. Both ends are set to "
        "120 degC, so the steady temperature is uniform and 100 K above the stress-free state. The bar cannot grow "
        "in length, so it carries -E alpha dT along x and swells sideways.",
        source=THERMOELASTICITY,
        geometry=recipe(__name__, PARAMS, "bar 200 x 20 x 20 mm, walls at both x ends"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.02, 0.01, 0.005), notes="any mesh gives the exact field"),
        traps=[
            "The run goes through the thermal solve first; it checks the hand-over of temperatures and the reference "
            "temperature. Using the 393.15 K field as the temperature change would give a stress 3.9 times too large.",
            "Walls are frictionless. Fully fixed ends would add local stress at the corners and are a different problem.",
        ],
    )
