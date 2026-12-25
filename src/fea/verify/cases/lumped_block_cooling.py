"""Hot block cooling in air: a transient with a uniform temperature (lumped capacity, exponential decay)."""

from __future__ import annotations

from pathlib import Path

from fea.core.study import (
    Convection,
    MaterialAssignment,
    StudySpec,
    StudyType,
    ThermalOptions,
    TransientOptions,
)
from fea.verify import analytic

from . import _parts
from ._materials import elastic
from ._sources import TRANSIENT_CONDUCTION
from ._spec import cite, closed_form, on, recipe
from .base import (
    TOL_TEMPERATURE_SPAN,
    BenchmarkCase,
    GeometryFacts,
    MeshGuidance,
    PointValue,
    fail_within,
    mm,
)

CASE_ID = "lumped_block_cooling"
PARAMS = {"side": 20.0}
NAMES = dict.fromkeys(_parts.BOX_SIDES, "cooled")
MATERIAL = elastic("benchmark_aluminium", 70e9, 0.33, 2700.0, "benchmark definition (closed-form case)",
                   conductivity=200.0, specific_heat=900.0)
T_INITIAL, T_AMBIENT = 373.15, 293.15  # K
FILM = 20.0  # W/(m^2 K)
#: Time steps per time constant. Backward Euler is first order: at one time constant the computed temperature is
#: above the closed form by 0.5 e^-1 / STEPS_PER_TAU of the span (0.18 % here), a fifth of the band.
STEPS_PER_TAU = 100
#: Stored states per time constant; the targets are read at stored times.
STORED_PER_TAU = 4
#: The run lasts this many time constants.
DURATION_IN_TAU = 2


def build_geometry(out_dir: Path, *, side: float) -> Path:
    """The cube, one corner at the origin; all six faces are cooled."""
    return _parts.write_box(out_dir, CASE_ID, (side, side, side), (0.0, 0.0, 0.0), NAMES, "block")


def geometry_facts(*, side: float) -> GeometryFacts:
    points = {"centre": (side / 2, side / 2, side / 2), "corner": (side, side, side)}
    return _parts.box_facts((side, side, side), NAMES, "block", points)


def case() -> BenchmarkCase:
    a = PARAMS["side"]
    s = a * 1e-3
    ref = analytic.lumped_cooling(s**3, 6 * s**2, MATERIAL.density, MATERIAL.specific_heat, FILM, T_INITIAL, T_AMBIENT,
                                  conductivity=MATERIAL.conductivity)
    tau, biot = ref["time_constant"], ref["biot"]
    span = T_INITIAL - T_AMBIENT
    band = fail_within(absolute=TOL_TEMPERATURE_SPAN * span)
    formula = "T_inf + (T_i - T_inf) exp(-t / tau), tau = rho c V / (h A)"
    centre, corner = mm((a / 2, a / 2, a / 2)), mm((a, a, a))

    def at(name: str, where: str, point, time: float, text: str):
        return closed_form(name, f"temperature at the {where} after {text} ({time:g} s)",
                           PointValue(field="temperature", point=point, at=time), float(ref["temperature"](time)), "K",
                           band, cite(ref), formula)

    targets = [
        at("t_centre_half_tau", "centre", centre, 0.5 * tau, "half a time constant"),
        at("t_centre_tau", "centre", centre, tau, "one time constant"),
        at("t_corner_tau", "corner", corner, tau, "one time constant"),
        at("t_centre_end", "centre", centre, DURATION_IN_TAU * tau, "two time constants"),
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.THERMAL,
        materials=[MaterialAssignment(material=MATERIAL)],
        thermal=[Convection(faces=on("cooled"), coefficient=FILM, ambient_temperature=T_AMBIENT)],
        thermal_options=ThermalOptions(transient=True, initial_temperature=T_INITIAL),
        transient=TransientOptions(duration=DURATION_IN_TAU * tau, initial_increment=tau / STEPS_PER_TAU,
                                   output_interval=tau / STORED_PER_TAU),
        assumptions=["constant properties and film coefficient", "uniform start temperature", "no radiation"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Hot block cooling in air (lumped capacity)",
        study_type=StudyType.THERMAL,
        tier="T0",
        summary="An aluminium cube of 20 mm starts at 100 degC and is cooled on all six faces by a film of 20 W/(m^2 K) "
        "to 20 degC air. It conducts heat far faster than the film takes it away, so its temperature stays uniform "
        f"and falls exponentially with a time constant of {tau:g} s. The run covers two time constants.",
        source=TRANSIENT_CONDUCTION.model_copy(update={"section": "lumped capacitance method, sec. 5.1-5.2"}),
        geometry=recipe(__name__, PARAMS, "cube of 20 mm, one corner at the origin"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.01, 0.005, 0.0025), notes="the temperature is uniform, so the mesh hardly matters"),
        traps=[
            f"The time step sets the error, not the mesh. Backward Euler with {STEPS_PER_TAU} steps per time constant is "
            "0.18 % of the 80 K span too warm after one time constant; halving the step halves that. A finer mesh "
            "does not lower it.",
            f"The closed form takes the block as one temperature. The Biot number h (V/A) / k is {biot:.1e}, so the "
            "corner is 0.04 K colder than the centre after one time constant, far below the band.",
            "The bands scale with the 80 K span, not with the absolute temperature.",
            "The targets are read at stored times: the output interval must divide half a time constant.",
        ],
    )
