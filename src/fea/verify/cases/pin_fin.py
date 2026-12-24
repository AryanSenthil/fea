"""Pin fin: conduction along a rod with convection from its side (one-dimensional fin theory)."""

from __future__ import annotations

import math
from pathlib import Path

from build123d import Align, Axis, Cylinder, GeomType

from fea.core.study import Convection, FixedTemperature, MaterialAssignment, StudySpec, StudyType
from fea.verify import analytic

from ._geom import name_faces, of_type, plane, single_solid, write_named_step
from ._materials import elastic
from ._sources import HEAT_CONDUCTION
from ._spec import cite, closed_form, on, recipe
from .base import (
    TOL_HEAT_FLOW,
    TOL_TEMPERATURE_SPAN,
    BenchmarkCase,
    FaceFact,
    GeometryFacts,
    HeatFlow,
    MeshGuidance,
    PointValue,
    fail_within,
    mm,
)

CASE_ID = "pin_fin"
PARAMS = {"diameter": 10.0, "length": 100.0}
MATERIAL = elastic("benchmark_aluminium", 70e9, 0.33, 2700.0, "benchmark definition (closed-form case)",
                   conductivity=200.0, specific_heat=900.0)
T_BASE, T_AMBIENT = 373.15, 293.15  # K
FILM = 25.0  # W/(m^2 K)


def build_geometry(out_dir: Path, *, diameter: float, length: float) -> Path:
    """A rod along x with its base at x = 0."""
    rod = Cylinder(diameter / 2, length, align=(Align.CENTER, Align.CENTER, Align.MIN)).rotate(Axis.Y, 90)
    solid = single_solid(rod)
    rules = {"base": plane((-1, 0, 0), 0.0), "tip": plane((1, 0, 0), length), "side": of_type(GeomType.CYLINDER)}
    return write_named_step(out_dir, CASE_ID, {"fin": solid}, name_faces(solid, rules))


def geometry_facts(*, diameter: float, length: float) -> GeometryFacts:
    area = math.pi * diameter**2 / 4
    faces = [
        FaceFact(name="base", count=1, area=area, surface="plane", normal=(-1.0, 0.0, 0.0)),
        FaceFact(name="tip", count=1, area=area, surface="plane", normal=(1.0, 0.0, 0.0)),
        FaceFact(name="side", count=1, area=math.pi * diameter * length, surface="cylinder"),
    ]
    points = {"tip_centre": (length, 0.0, 0.0), "mid": (length / 2, 0.0, 0.0)}
    return GeometryFacts(volume=area * length, bodies={"fin": area * length}, faces=faces, points=points,
                         formula="pi d^2 / 4 * length")


def case() -> BenchmarkCase:
    d, L = PARAMS["diameter"] * 1e-3, PARAMS["length"] * 1e-3
    ref = analytic.straight_fin(L, MATERIAL.conductivity, math.pi * d, math.pi * d * d / 4, FILM, T_BASE, T_AMBIENT,
                                tip="adiabatic")
    biot = FILM * (d / 2) / MATERIAL.conductivity
    band = fail_within(absolute=TOL_TEMPERATURE_SPAN * (T_BASE - T_AMBIENT))
    formula = "T_inf + (T_base - T_inf) cosh(m (L - x)) / cosh(m L), m = sqrt(4 h / (k d))"
    targets = [
        closed_form("t_tip", "temperature at the centre of the tip", PointValue(field="temperature", point=mm((L * 1e3, 0, 0))),
                    ref["tip_temperature"], "K", band, cite(ref), formula),
        closed_form("t_mid", "temperature on the axis at mid-length",
                    PointValue(field="temperature", point=mm((L * 500, 0, 0))), float(ref["temperature"](L / 2)), "K",
                    band, cite(ref), formula),
        closed_form("heat_in_base", "heat flow into the fin through its base", HeatFlow(faces=["base"]), ref["heat_rate"],
                    "W", fail_within(TOL_HEAT_FLOW), cite(ref), "sqrt(h P k A) (T_base - T_inf) tanh(m L)"),
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.THERMAL,
        materials=[MaterialAssignment(material=MATERIAL)],
        thermal=[FixedTemperature(faces=on("base"), temperature=T_BASE),
                 Convection(faces=on("side"), coefficient=FILM, ambient_temperature=T_AMBIENT)],
        assumptions=["steady state", "constant conductivity and film coefficient", "insulated tip", "no radiation"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Pin fin with convection from its side",
        study_type=StudyType.THERMAL,
        tier="T1",
        summary="A rod 10 mm in diameter and 100 mm long conducts heat from a base at 100 degC and loses it to 20 degC "
        "air through its side; the tip is insulated. Fin theory gives the temperature along the axis and the total "
        "heat flow.",
        source=HEAT_CONDUCTION.model_copy(update={"section": "fins of uniform cross-section, adiabatic tip"}),
        geometry=recipe(__name__, PARAMS, "rod of 10 mm diameter, 100 mm long, axis x"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.005, 0.0025, 0.00125), notes="at least two TET10 across the diameter"),
        traps=[
            f"Fin theory assumes a uniform temperature over the section. The Biot number h r / k is {biot:.1e}, so the "
            "3D difference is far below the band.",
            "The tip is insulated (no condition). Convection on the tip too is a different closed form.",
            "A faceted cylinder has slightly less side area than the true one: use curved elements.",
        ],
    )
