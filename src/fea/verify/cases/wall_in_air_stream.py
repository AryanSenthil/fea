"""Wall heated on one side with air blowing along the other: forced convection in an electronics cooling study."""

from __future__ import annotations

from pathlib import Path

from fea.core.study import (
    CoolingEnvironment,
    MaterialAssignment,
    SolverOptions,
    StudySpec,
    StudyType,
)
from fea.core.study import HeatFlow as HeatFlowIn

from . import _cooled_plates, _parts
from ._cooled_plates import cited as cite
from ._materials import elastic
from ._sources import FORCED_CONVECTION
from ._spec import closed_form, on, recipe
from .base import (
    TOL_HEAT_FLOW,
    TOL_TEMPERATURE_SPAN,
    BenchmarkCase,
    GeometryFacts,
    HeatFlow,
    MeshGuidance,
    PointValue,
    fail_within,
    mm,
)

CASE_ID = "wall_in_air_stream"
PARAMS = {"length": 100.0, "width": 100.0, "thickness": 20.0}
NAMES = {"x0": "side", "x1": "side", "y0": "side", "y1": "side", "z0": "heated", "z1": "cooled"}
#: A wall that conducts poorly, so that the drop across it is a target of its own.
MATERIAL = elastic("benchmark_polymer", 3e9, 0.35, 1200.0, "benchmark definition (closed-form case)",
                   conductivity=2.0, specific_heat=1500.0)
POWER = 8.0  # W, entering through the heated face
T_AIR = 303.15  # K
SPEED = 3.0  # m/s, along +x over the cooled face
FILM_TOLERANCE = 1.0e-3  # K


def _size(length: float, width: float, thickness: float) -> tuple[float, float, float]:
    return (length, width, thickness)


def build_geometry(out_dir: Path, *, length: float, width: float, thickness: float) -> Path:
    """The wall, one corner at the origin: the air runs along x, the heat goes through it along z."""
    return _parts.write_box(out_dir, CASE_ID, _size(length, width, thickness), (0.0, 0.0, 0.0), NAMES, "wall")


def geometry_facts(*, length: float, width: float, thickness: float) -> GeometryFacts:
    points = {"cooled_centre": (length / 2, width / 2, thickness), "heated_centre": (length / 2, width / 2, 0.0)}
    return _parts.box_facts(_size(length, width, thickness), NAMES, "wall", points)


def case() -> BenchmarkCase:
    length, width, t = (PARAMS[k] for k in ("length", "width", "thickness"))
    L, B, d = length * 1e-3, width * 1e-3, t * 1e-3
    flux = POWER / (L * B)
    ref = _cooled_plates.plate_in_air_stream(L, SPEED, flux, T_AIR)
    T, film = ref["surface_temperature"], ref["film_coefficient"]
    drop = flux * d / MATERIAL.conductivity
    span = T + drop - T_AIR
    band = fail_within(absolute=TOL_TEMPERATURE_SPAN * span)
    formula = "T_air + q / h, h = 0.664 Re_L^(1/2) Pr^(1/3) k / L"
    targets = [
        closed_form("t_cooled_face", "temperature at the centre of the cooled face",
                    PointValue(field="temperature", point=mm((length / 2, width / 2, t))), float(T), "K", band, cite(ref), formula),
        closed_form("t_heated_face", "temperature at the centre of the heated face",
                    PointValue(field="temperature", point=mm((length / 2, width / 2, 0.0))), float(T + drop), "K", band, cite(ref),
                    formula + ", plus q t / k_wall across the wall"),
        closed_form("q_cooled", "heat into the wall through the cooled face (negative: it leaves)", HeatFlow(faces=["cooled"]),
                    -POWER, "W", fail_within(relative=TOL_HEAT_FLOW), cite(ref), "-P"),
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.ELECTRONICS_COOLING,
        materials=[MaterialAssignment(material=MATERIAL)],
        thermal=[HeatFlowIn(faces=on("heated"), power=POWER)],
        environment=CoolingEnvironment(air_temperature=T_AIR, velocity=(SPEED, 0.0, 0.0), gravity=(0.0, 0.0, 0.0), faces=on("cooled")),
        solver=SolverOptions(extra={"film_tolerance": FILM_TOLERANCE}),
        assumptions=["air at one atmosphere blows along the cooled face", "no gravity, so no buoyancy", "no radiation",
                     "the four sides give off nothing"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Wall heated on one side, air blowing along the other (forced convection)",
        study_type=StudyType.ELECTRONICS_COOLING,
        tier="T0",
        summary=f"A wall of {length:g} x {width:g} mm, {t:g} mm thick, takes {POWER:g} W through one face. Air at 30 degC blows at "
        f"{SPEED:g} m/s along the other face. The layer along it stays laminar (Re_L = {ref['reynolds']:.0f}), and the formula for "
        f"such a plate with textbook air properties gives a film coefficient of {film:.1f} W/(m^2 K): the cooled face is "
        f"{T - T_AIR:.1f} K above the air and the heated face another {drop:g} K above that.",
        source=FORCED_CONVECTION,
        geometry=recipe(__name__, PARAMS, "wall with one corner at the origin, air along +x over the face at z = thickness"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.02, 0.01, 0.005), notes="the temperature is linear through the wall: TET10 holds it on any mesh"),
        traps=[
            "The reference takes the air properties from a textbook table, the engine from formulas of its own (ideal gas, "
            "Sutherland). The engine's kinematic viscosity is 1.2 to 1.7 % below the table, so its Reynolds number is that much "
            "higher and its cooled face about 0.3 K cooler than the reference: most of the band, and not a mesh error.",
            "One film coefficient, the average of a plate at one temperature, is applied to the whole face. In a real flow a "
            "face with a uniform flux is hotter at its trailing edge. The case checks the film estimate, not the flow.",
            "Gravity is set to zero so that only the fan cools. With gravity the engine adds natural convection on this "
            "upward face and the closed form no longer applies.",
            "The bands are 1 % of the rise of the heated face above the air.",
            "CalculiX has no film correlations, so this case runs on the in-house solver only.",
        ],
    )
