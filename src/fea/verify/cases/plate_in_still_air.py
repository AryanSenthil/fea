"""Heated plate standing in still air: an electronics cooling study whose film coefficient has a textbook value."""

from __future__ import annotations

from pathlib import Path

from fea.core.study import (
    CoolingEnvironment,
    InternalHeat,
    MaterialAssignment,
    SolverOptions,
    StudySpec,
    StudyType,
)

from . import _cooled_plates, _parts
from ._cooled_plates import cited as cite
from ._materials import elastic
from ._sources import FREE_CONVECTION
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

CASE_ID = "plate_in_still_air"
PARAMS = {"width": 100.0, "thickness": 4.0, "height": 120.0}
NAMES = {"x0": "edge", "x1": "edge", "y0": "front", "y1": "back", "z0": "edge", "z1": "edge"}
MATERIAL = elastic("benchmark_aluminium", 70e9, 0.33, 2700.0, "benchmark definition (closed-form case)",
                   conductivity=200.0, specific_heat=900.0)
POWER = 12.0  # W, generated evenly in the plate
T_AIR = 293.15  # K
EMISSIVITY = 0.85
#: The films are settled when no face moves by more than this, in K: far below the band, so the iteration is not what is judged.
FILM_TOLERANCE = 1.0e-3


def _size(width: float, thickness: float, height: float) -> tuple[float, float, float]:
    return (width, thickness, height)


def build_geometry(out_dir: Path, *, width: float, thickness: float, height: float) -> Path:
    """The plate, one corner at the origin: wide along x, thin along y, standing along z."""
    return _parts.write_box(out_dir, CASE_ID, _size(width, thickness, height), (0.0, 0.0, 0.0), NAMES, "plate")


def geometry_facts(*, width: float, thickness: float, height: float) -> GeometryFacts:
    points = {"centre": (width / 2, thickness / 2, height / 2)}
    return _parts.box_facts(_size(width, thickness, height), NAMES, "plate", points)


def case() -> BenchmarkCase:
    w, t, h = (PARAMS[k] for k in ("width", "thickness", "height"))
    W, H, d = w * 1e-3, h * 1e-3, t * 1e-3
    ref = _cooled_plates.plate_in_still_air(H, W, POWER, T_AIR, emissivity=EMISSIVITY)
    T, film = ref["surface_temperature"], ref["film_coefficient"]
    rise = T - T_AIR
    #: The mid-plane above the faces: heat per volume times t^2 / (8 k), a few millikelvin.
    inside = POWER * d / (8.0 * MATERIAL.conductivity * W * H)
    balance = ("P = 2 W H [h (T - T_air) + eps sigma (T^4 - T_air^4)] for the faces, h = Nu k / H, Nu from Churchill and Chu; "
               "plus P t / (8 k W H) from the faces to the mid-plane")
    targets = [
        closed_form("t_plate", "temperature at the centre of the plate", PointValue(field="temperature", point=mm((w / 2, t / 2, h / 2))),
                    float(T + inside), "K", fail_within(absolute=TOL_TEMPERATURE_SPAN * rise), cite(ref), balance),
        closed_form("q_front", "heat into the plate through the front face (negative: it leaves)", HeatFlow(faces=["front"]), -POWER / 2, "W",
                    fail_within(relative=TOL_HEAT_FLOW), cite(ref), "-P / 2, by symmetry"),
        closed_form("q_back", "heat into the plate through the back face (negative: it leaves)", HeatFlow(faces=["back"]), -POWER / 2, "W",
                    fail_within(relative=TOL_HEAT_FLOW), cite(ref), "-P / 2, by symmetry"),
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.ELECTRONICS_COOLING,
        materials=[MaterialAssignment(material=MATERIAL)],
        thermal=[InternalHeat(power=POWER)],
        environment=CoolingEnvironment(air_temperature=T_AIR, emissivity=EMISSIVITY, faces=on("front", "back")),
        solver=SolverOptions(extra={"film_tolerance": FILM_TOLERANCE}),
        assumptions=["still air at one atmosphere", "the four edges give off nothing", "large surroundings at the air temperature"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Heated plate standing in still air (natural convection and radiation)",
        study_type=StudyType.ELECTRONICS_COOLING,
        tier="T0",
        summary=f"An aluminium plate of {w:g} x {h:g} mm, {t:g} mm thick, stands upright in still air at 20 degC and "
        f"generates {POWER:g} W. Its two large faces lose that heat by natural convection and, with an emissivity of "
        f"{EMISSIVITY:g}, by radiation. Churchill and Chu's formula with textbook air properties puts the film coefficient at "
        f"{film:.2f} W/(m^2 K) and the plate {rise:.1f} K above the air; about half of the heat leaves by radiation.",
        source=FREE_CONVECTION,
        geometry=recipe(__name__, PARAMS, "upright plate, one corner at the origin, gravity along -z"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.02, 0.01, 0.005), notes="the plate has one temperature, so the mesh hardly matters"),
        traps=[
            "The reference takes the air properties from a textbook table, the engine from formulas of its own (ideal gas, "
            "Sutherland). The engine's kinematic viscosity and diffusivity are 1.2 to 1.7 % below the table at these "
            "temperatures, which puts its plate 0.1 to 0.2 K below the reference: a third of the band, and not a mesh error.",
            "The film coefficient depends on the plate temperature and the temperature on the film coefficient. The run "
            f"repeats both until no face moves by {FILM_TOLERANCE:g} K.",
            "Only the two large faces are cooled. With the edges cooled as well the plate would run about 1 K cooler than "
            "this closed form.",
            "The band is 1 % of the rise above the air, not of the absolute temperature.",
            "CalculiX has no film correlations, so this case runs on the in-house solver only.",
        ],
    )
