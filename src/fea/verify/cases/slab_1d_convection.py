"""Plane wall: one face at a fixed temperature, the opposite face cooled by convection (linear field)."""

from __future__ import annotations

from pathlib import Path

from fea.core.study import Convection, FixedTemperature, MaterialAssignment, StudySpec, StudyType
from fea.verify import analytic

from . import _parts
from ._materials import STEEL
from ._sources import HEAT_CONDUCTION
from ._spec import cite, closed_form, on, recipe
from .base import (
    TOL_HEAT_FLOW,
    BenchmarkCase,
    GeometryFacts,
    HeatFlow,
    MeshGuidance,
    PointValue,
    exact_bands,
    fail_within,
    mm,
)

CASE_ID = "slab_1d_convection"
PARAMS = {"length": 100.0, "width": 50.0, "height": 50.0}
NAMES = {"x0": "hot", "x1": "cooled", "y0": "insulated", "y1": "insulated", "z0": "insulated", "z1": "insulated"}
T_HOT, T_AMBIENT = 373.15, 293.15  # K
FILM = 100.0  # W/(m^2 K)


def build_geometry(out_dir: Path, *, length: float, width: float, height: float) -> Path:
    """The slab, hot face at x = 0."""
    return _parts.write_box(out_dir, CASE_ID, (length, width, height), (0.0, 0.0, 0.0), NAMES, "slab")


def geometry_facts(*, length: float, width: float, height: float) -> GeometryFacts:
    points = {"cooled_centre": (length, width / 2, height / 2), "mid": (length / 2, width / 2, height / 2)}
    return _parts.box_facts((length, width, height), NAMES, "slab", points)


def case() -> BenchmarkCase:
    L, w, h = PARAMS["length"], PARAMS["width"], PARAMS["height"]
    ref = analytic.slab_conduction(L * 1e-3, STEEL.conductivity, left=("temperature", T_HOT),
                                   right=("film", FILM, T_AMBIENT))
    power = ref["heat_in_left"] * w * h * 1e-6
    span = T_HOT - T_AMBIENT
    formula = "T_hot - q x / k, q = (T_hot - T_inf) / (L/k + 1/h)"
    targets = [
        closed_form("t_cooled", "temperature at the centre of the convective face",
                    PointValue(field="temperature", point=mm((L, w / 2, h / 2))), ref["temperature_right"], "K",
                    exact_bands(span), cite(ref), formula),
        closed_form("t_mid", "temperature at mid-thickness",
                    PointValue(field="temperature", point=mm((L / 2, w / 2, h / 2))),
                    0.5 * (ref["temperature_left"] + ref["temperature_right"]), "K", exact_bands(span), cite(ref), formula),
        closed_form("heat_in_hot", "heat flow into the body through the hot face", HeatFlow(faces=["hot"]), power, "W",
                    fail_within(TOL_HEAT_FLOW), cite(ref), "q A"),
        closed_form("heat_in_cooled", "heat flow into the body through the convective face (negative: it leaves)",
                    HeatFlow(faces=["cooled"]), -power, "W", fail_within(TOL_HEAT_FLOW), cite(ref), "-q A"),
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.THERMAL,
        materials=[MaterialAssignment(material=STEEL)],
        thermal=[FixedTemperature(faces=on("hot"), temperature=T_HOT),
                 Convection(faces=on("cooled"), coefficient=FILM, ambient_temperature=T_AMBIENT)],
        assumptions=["steady state", "constant conductivity", "side faces insulated (no condition set)"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Plane wall with a fixed temperature and a convective face",
        study_type=StudyType.THERMAL,
        tier="T0",
        summary="A steel slab 100 mm thick (50 x 50 mm section) is held at 100 degC on one face and cooled by a film of "
        "100 W/(m^2 K) to 20 degC air on the other. The side faces are insulated, so the temperature is linear and "
        "quadratic elements reproduce it exactly.",
        source=HEAT_CONDUCTION.model_copy(update={"section": "plane wall with convection"}),
        geometry=recipe(__name__, PARAMS, "slab 100 x 50 x 50 mm, heat flows along x"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.05, 0.025, 0.0125), notes="any mesh gives the exact field"),
        traps=[
            "The temperature must be exact on every mesh, so a miss here is a formulation or unit error and not a mesh "
            "error. The bands scale with the 80 K span, not with the absolute temperature.",
            "Heat flow is counted positive into the body.",
        ],
    )
