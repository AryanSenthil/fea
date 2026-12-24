"""Plane wall with uniform internal heat and both faces at the same temperature (quadratic field)."""

from __future__ import annotations

from pathlib import Path

from fea.core.study import FixedTemperature, InternalHeat, MaterialAssignment, StudySpec, StudyType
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

CASE_ID = "slab_1d_generation"
PARAMS = {"length": 100.0, "width": 50.0, "height": 50.0}
NAMES = {"x0": "end_x0", "x1": "end_x1", "y0": "insulated", "y1": "insulated", "z0": "insulated", "z1": "insulated"}
T_ENDS = 293.15  # K
POWER = 250.0  # W in the whole slab, 1 MW/m^3


def build_geometry(out_dir: Path, *, length: float, width: float, height: float) -> Path:
    """The slab, cooled faces at x = 0 and x = length."""
    return _parts.write_box(out_dir, CASE_ID, (length, width, height), (0.0, 0.0, 0.0), NAMES, "slab")


def geometry_facts(*, length: float, width: float, height: float) -> GeometryFacts:
    points = {"centre": (length / 2, width / 2, height / 2), "quarter": (length / 4, width / 2, height / 2)}
    return _parts.box_facts((length, width, height), NAMES, "slab", points)


def case() -> BenchmarkCase:
    L, w, h = PARAMS["length"], PARAMS["width"], PARAMS["height"]
    generation = POWER / (L * w * h * 1e-9)
    ref = analytic.slab_conduction(L * 1e-3, STEEL.conductivity, left=("temperature", T_ENDS),
                                   right=("temperature", T_ENDS), heat_generation=generation)
    rise = ref["max_temperature"] - T_ENDS
    formula = "T_end + g x (L - x) / (2 k)"
    targets = [
        closed_form("t_centre", "temperature at the centre of the slab",
                    PointValue(field="temperature", point=mm((L / 2, w / 2, h / 2))), ref["max_temperature"], "K",
                    exact_bands(rise), cite(ref), formula),
        closed_form("t_quarter", "temperature a quarter of the way through",
                    PointValue(field="temperature", point=mm((L / 4, w / 2, h / 2))),
                    float(ref["temperature"](L * 1e-3 / 4)), "K", exact_bands(rise), cite(ref), formula),
        closed_form("heat_in_x0", "heat flow into the body through the x = 0 face (negative: it leaves)",
                    HeatFlow(faces=["end_x0"]), ref["heat_in_left"] * w * h * 1e-6, "W", fail_within(TOL_HEAT_FLOW),
                    cite(ref), "-P / 2"),
        closed_form("heat_in_x1", "heat flow into the body through the x = L face (negative: it leaves)",
                    HeatFlow(faces=["end_x1"]), ref["heat_in_right"] * w * h * 1e-6, "W", fail_within(TOL_HEAT_FLOW),
                    cite(ref), "-P / 2"),
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.THERMAL,
        materials=[MaterialAssignment(material=STEEL)],
        thermal=[FixedTemperature(faces=on("end_x0", "end_x1"), temperature=T_ENDS), InternalHeat(power=POWER)],
        assumptions=["steady state", "constant conductivity", "heat generated uniformly", "side faces insulated"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Plane wall with uniform heat generation",
        study_type=StudyType.THERMAL,
        tier="T0",
        summary="The same slab generates 250 W uniformly while both 50 x 50 mm faces stay at 20 degC. The temperature is "
        "a parabola that peaks 25 K higher at the centre; half the heat leaves through each face.",
        source=HEAT_CONDUCTION.model_copy(update={"section": "plane wall with uniform generation"}),
        geometry=recipe(__name__, PARAMS, "slab 100 x 50 x 50 mm, heat leaves at both x ends"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.05, 0.025, 0.0125), notes="TET10 holds the parabola exactly on straight-sided meshes"),
        traps=[
            "InternalHeat is a total power in W, not a power density.",
            "Taking the heat flow from element fluxes at the face gives an approximation; the nodal heat reactions give "
            "the exact 125 W. The band allows for the first.",
        ],
    )
