"""Cooling commands: a plate-fin heat sink estimated from published formulas, and the point where a fan meets what it blows through.

Both are estimates for a first choice of heat sink and fan, before any study: no geometry, no mesh, and nothing is stored.
The numbers come from ``fea.cooling.heatsink``. The commands read the arguments with their units, call it, and pass on
everything it reports: the formula behind the film coefficient with its typical error, the simpler formulas that bound the
resistance, the flags and the assumptions. What it does not model and a caller can ask for is refused by name: fins that
do not stand upright in still air, a duct around the fins in still air, a heat source under 1/200 of the base, and a heat
sink in series with another resistance.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from fea.commands._resultio import Args, js, listed
from fea.core.errors import InputError, NotFoundError, NotSupportedError
from fea.core.materials import LIBRARY
from fea.core.study import AirPressure, CoolingTemperature
from fea.core.units import Conductivity, Length, Power, Velocity, VolumeFlow, _quantity
from fea.engine.registry import Context, command

# ------------------------------------------------------------ named constants (the owner may change them)
#: The arguments that say how the air moves. One of them is a fan; none of them is still air.
AIR_FLOWS = ("flow_rate", "approach_velocity", "channel_velocity", "fan_curve")
#: Significant figures of the numbers in the sentences of an answer.
TEXT_DIGITS = 3
#: The pressure of a fan or across the fins: tens of pascals. ``Pressure`` shows a stiffness as its example ('200 GPa').
FanPressure = _quantity("Pa", "40 Pa")
FanCurve = list[tuple[VolumeFlow, FanPressure]]

HEAT_SINK_DOC = (
    "The heat sink: a flat base with straight parallel fins, for example {'base_width': '100 mm', 'length': '100 mm', 'fin_height': '30 mm', "
    "'fin_thickness': '1.5 mm', 'fin_count': 15, 'base_thickness': '5 mm', 'material': 'aluminum_6061_t6'}. Lengths are numbers in m, or text with units.")
FAN_CURVE_DOC = (
    "The curve from the fan's data sheet as [[flow, pressure], ...] by rising flow, from the shut-off pressure at zero flow to zero pressure at the "
    "free flow, for example [[0, '40 Pa'], ['36 m^3/h', '25 Pa'], ['72 m^3/h', 0]]. Flows are numbers in m^3/s and pressures in Pa, or text with "
    "units. At least two points; a smooth curve is drawn through them.")
FAN_CURVE_HINT = ("list the points of the fan curve by rising flow, starting at zero flow or above, for example "
                  "[[0, '40 Pa'], ['36 m^3/h', '25 Pa'], ['72 m^3/h', 0]]")
#: Said of every fan that is set against the fins of a heat sink.
FAN_ON_FINS = ("The pressure drop of the heat sink is that of its fins alone: entrance loss, friction along the fins and exit loss. All the air of "
               "the fan passes between the fins, and nothing else stands in its way.")
#: Said in its place when the duct is larger than the fins.
FAN_AROUND_FINS = ("The pressure drop of the heat sink is that of its fins alone: entrance loss, friction along the fins and exit loss. Part of the "
                   "air of the fan passes around the fins: the fan is set against the pressure drop of the fins at the part that passes between "
                   "them (Simons, Electronics Cooling, Feb. 2004), and nothing else stands in its way.")
#: The duct, in both commands.
DUCT_WIDTH_DOC = ("inside width of a duct wider than the base, so that air also passes around the fins: a number in m, or text such as '140 mm'. "
                  "Default: the base width.")
DUCT_HEIGHT_DOC = ("its inside height above the foot of the fins, a number in m, or text such as '40 mm'; room beside the base is not counted. "
                   "Default: the fin height.")


class HeatSink(Args):
    """A plate-fin heat sink: a flat base with straight parallel fins of one height, the outer fins at the edges of the base."""

    base_width: Length = Field(gt=0, description=(
        "Width of the base across the fins, from the outside of the first fin to the outside of the last: a number in m, or text such as '100 mm'."))
    length: Length = Field(gt=0, description=(
        "Length of the fins, which is the way the air runs: a number in m, or text such as '100 mm'. In still air the fins stand upright over this length."))
    fin_height: Length = Field(gt=0, description="Height of a fin above the base: a number in m, or text such as '30 mm'.")
    fin_thickness: Length = Field(gt=0, description="Thickness of one fin: a number in m, or text such as '1.5 mm'.")
    fin_count: int = Field(ge=2, description=(
        "How many fins there are, at least 2. The gap between two fins follows from it: (base_width - fin_count x fin_thickness) / (fin_count - 1)."))
    base_thickness: Length = Field(0.0, ge=0, description=(
        "Thickness of the base plate, which the heat crosses on its way to the fins: a number in m, or text such as '5 mm'. Default: 0, a base without resistance."))
    material: str | None = Field(None, description=(
        "Library material the heat sink is made of, e.g. 'aluminum_6061_t6' (materials.list shows them). Only its conductivity is used. Give this or conductivity."))
    conductivity: Conductivity | None = Field(None, gt=0, description=(
        "Thermal conductivity of the heat sink, in place of a library material: a number in W/(m*K), or text such as '200 W/(m*K)'."))


class AssumptionRow(BaseModel):
    text: str
    source: str = Field(description="default: a default nobody chose. engine: decided by the software.")
    topic: str


class FanPoint(BaseModel):
    """Where a fan curve meets a system curve."""

    flow_rate: float = Field(description="m^3/s")
    pressure: float = Field(description="Pa: the pressure of the fan and the pressure drop of the system at that flow.")
    air_power: float = Field(description="W: flow times pressure, the power the fan puts into the air.")
    flags: list[str] = Field(description=(
        "Cautions: curves that cross more than once, a system that loses less pressure as the flow rises, a point in the stall region of the "
        "fan, air outside the range of its properties. Empty: one stable crossing."))


def _row(text: str, source: str = "engine", topic: str = "physics") -> AssumptionRow:
    return AssumptionRow(text=text, source=source, topic=topic)


def _hinted(exc: InputError, hint: str) -> InputError:
    """A refusal of ``fea.cooling`` as it is, with ``hint`` when it carries none: every refused input says what to do next."""
    return exc if exc.hint else InputError(exc.message, code=exc.code, hint=hint, details=exc.details)


def _plate_fin(given: HeatSink) -> tuple[Any, list[AssumptionRow]]:
    """The heat sink as ``fea.cooling`` takes it, and what was assumed about its material."""
    from fea.cooling import PlateFinHeatSink
    from fea.studies.describe import format_quantity

    rows: list[AssumptionRow] = []
    if (given.material is None) == (given.conductivity is None):
        raise InputError("heat_sink: " + ("neither material nor conductivity is given" if given.material is None else "material and conductivity are both given"),
                         code="missing_value" if given.material is None else "bad_value",
                         hint="give one of the two: a library material such as 'aluminum_6061_t6' (materials.list), or its conductivity such as '200 W/(m*K)'")
    conductivity = given.conductivity
    if given.material is not None:
        material = LIBRARY.get(given.material)
        if material is None:
            raise NotFoundError(f"no material '{given.material}' in the library", code="unknown_material",
                                hint=f"library materials: {listed(LIBRARY, 30)}; or give heat_sink.conductivity in place of a material")
        if material.conductivity is None:
            raise InputError(f"the library material '{material.name}' has no conductivity", code="missing_value",
                             hint="give heat_sink.conductivity in place of the material")
        conductivity = material.conductivity
        rows.append(_row(f"The heat sink conducts {format_quantity(conductivity, 'conductivity', TEXT_DIGITS)}: the generic library value of "
                         f"'{material.name}', not a supplier's data sheet.", "default", "material"))
    try:
        sink = PlateFinHeatSink(base_width=given.base_width, length=given.length, fin_height=given.fin_height, fin_thickness=given.fin_thickness,
                                fin_count=given.fin_count, base_thickness=given.base_thickness, conductivity=conductivity)
    except ValidationError as exc:  # a rule between its sizes, which only the heat sink itself knows
        said = "; ".join(str(error.get("msg", "")).removeprefix("Value error, ") for error in exc.errors(include_url=False))
        raise InputError(f"heat_sink: {said}", code="bad_value",
                         hint=f"{given.fin_count} fins of {format_quantity(given.fin_thickness, 'length', TEXT_DIGITS)} have to leave gaps on a base "
                              f"{format_quantity(given.base_width, 'length', TEXT_DIGITS)} wide: use fewer or thinner fins, or a wider base") from None
    return sink, rows


def _fins_as_system(sink: Any, air_temperature: float, pressure: float, duct_width: float | None = None,
                    duct_height: float | None = None) -> tuple[Any, list[str]]:
    """The pressure drop of the fins as a function of the flow, for air as it enters, and the flags of that air. In a duct
    larger than the fins the flow is that of the duct, and the pressure drop that of the part which passes between the fins."""
    from fea.cooling import air, bypass_split

    state = air(air_temperature, pressure)
    return (lambda flow: bypass_split(sink, flow, state, duct_width=duct_width, duct_height=duct_height).pressure_drop), list(state.flags)


def _meet(fan_curve: FanCurve, system: Any, more_flags: list[str] | None = None) -> FanPoint:
    """Where the fan curve meets the system curve, as ``fea.cooling`` finds it. Curves that do not meet are its refusal."""
    from fea.cooling import fan_operating_point

    try:
        point = fan_operating_point(fan_curve, system)
    except InputError as exc:
        raise _hinted(exc, FAN_CURVE_HINT) from None
    except (ArithmeticError, ValueError) as exc:  # numbers so far from any fan that the search overflows
        raise InputError(f"the fan curve and what it blows through could not be compared: {exc}", code="bad_value",
                         hint="check the values and their units: flows are numbers in m^3/s and pressures in Pa, or text with units") from None
    return FanPoint(flow_rate=point.flow_rate, pressure=point.pressure, air_power=point.air_power, flags=[*point.flags, *(more_flags or [])])


def _fan_curve_row(fan_curve: FanCurve) -> AssumptionRow:
    held = " Below its first point the fan keeps the pressure of that point." if fan_curve[0][0] > 0.0 else ""
    return _row(f"The fan curve is a smooth line through its {len(fan_curve)} points (a shape-preserving cubic); nothing is read beyond its last "
                f"point.{held} Where the curves cross more than once, the stable crossing at the highest flow is taken, and a flag says so.")


def _air_defaults(args: Any, with_temperature: str, in_thin_air: str) -> list[AssumptionRow]:
    """Rows for the air temperature and the air pressure that nobody chose, each with what it changes."""
    from fea.studies.describe import format_quantity

    rows = []
    if "air_temperature" not in args.model_fields_set:
        rows.append(_row(f"The air reaches the fins at {format_quantity(args.air_temperature, 'temperature', TEXT_DIGITS)} (the default). "
                         f"{with_temperature}", "default", "load"))
    if "pressure" not in args.model_fields_set:
        rows.append(_row(f"The air pressure is {format_quantity(args.pressure, 'pressure', 4)} (the default, sea level). {in_thin_air}", "default", "load"))
    return rows


def _flow(value: float) -> str:
    return f"{value:.{TEXT_DIGITS + 1}g} m³/s"


# ============================================================================================ heat sink
class HeatSinkArgs(Args):
    heat_sink: HeatSink = Field(description=HEAT_SINK_DOC)
    power: Power | None = Field(None, gt=0, description=(
        "Heat that enters the base and leaves through the fins: a number in W, or text such as '50 W'. The answer then gives the temperature of the "
        "base. Give this or base_temperature; in still air one of the two is needed."))
    base_temperature: CoolingTemperature | None = Field(None, gt=0, description=(
        "Temperature of the underside of the base, where the part sits, in place of the power: a number in K, or text such as '70 degC'. The answer "
        "then gives the heat the fins carry away."))
    air_temperature: CoolingTemperature = Field(293.15, gt=0, description=(
        "Temperature of the air before it reaches the fins: a number in K, or text such as '25 degC'. Default: 293.15 K (20 degC)."))
    pressure: AirPressure = Field(101325.0, gt=0, description=(
        "Pressure of the air: a number in Pa, or text such as '101.3 kPa'. Thinner air at altitude cools less. Default: 101325 Pa (sea level)."))
    flow_rate: VolumeFlow | None = Field(None, gt=0, description=(
        "A fan, by the volume of air it moves: a number in m^3/s, or text such as '20 m^3/h'. Of flow_rate, approach_velocity, "
        "channel_velocity and fan_curve give one, or none of them for still air."))
    approach_velocity: Velocity | None = Field(None, gt=0, description=(
        "A fan, by the speed of the air in the duct in front of the fins: a number in m/s, or text such as '2 m/s'."))
    channel_velocity: Velocity | None = Field(None, gt=0, description=(
        "A fan, by the speed of the air between the fins: a number in m/s, or text such as '2.5 m/s'."))
    fan_curve: FanCurve | None = Field(None, min_length=2, description=(
        "A fan, by its curve: the flow is the one at which the fan meets the pressure drop of the fins, as cooling.fan_point finds it. " + FAN_CURVE_DOC))
    orientation: Literal["vertical", "horizontal"] = Field("vertical", description=(
        "How the fins stand in still air. vertical: upright, so that the warmed air rises along them; this is the only one that is built. "
        "horizontal: any other way, with the base lying flat or the fins running sideways; it is refused in still air. With a fan it plays no "
        "part. Default: vertical."))
    emissivity: float | None = Field(None, gt=0, le=1, description=(
        "Emissivity of the fins and the base, above 0 and up to 1: about 0.9 for paint and anodised metal, below 0.1 for bare polished metal. With it "
        "the heat sink also radiates to the surroundings. Default: radiation is left out, and the answer says so."))
    surroundings_temperature: CoolingTemperature | None = Field(None, gt=0, description=(
        "Temperature of what the heat sink radiates to (walls, an enclosure), which counts only with emissivity: a number in K, or text such as "
        "'25 degC'. Default: the air temperature."))
    duct_width: Length | None = Field(None, gt=0, description="With a fan: " + DUCT_WIDTH_DOC)
    duct_height: Length | None = Field(None, gt=0, description="With a fan: " + DUCT_HEIGHT_DOC)
    source_width: Length | None = Field(None, gt=0, description=(
        "Width across the fins of a heat source smaller than the base: a number in m, or text such as '30 mm'. Default: the base width."))
    source_length: Length | None = Field(None, gt=0, description=(
        "Its length along the fins: a number in m, or text such as '20 mm'. Default: the base length."))
    source_offset: list[Length] = Field([0.0, 0.0], min_length=2, max_length=2, description=(
        "Its middle from the middle of the base, as [across, along] the fins: ['20 mm', 0]. Default: [0, 0]."))


class CorrelationRow(BaseModel):
    """The published formula behind the film coefficient, with its evidence."""

    name: str
    source: str = Field(description="Where the formula is published.")
    regime: str
    nusselt: float = Field(description="The Nusselt number it gave.")
    length_basis: str = Field(description="The length that Nusselt number is built on.")
    uncertainty: float = Field(description="Typical relative error of the film coefficient: 0.1 is 10 %.")
    uncertainty_basis: str = Field(description="Whether a source states that error or it is a judgement.")
    inputs: dict[str, float] = Field(description="The dimensionless numbers the formula was given.")
    validity: dict[str, list[float | None]] = Field(description="The published range of each input as [low, high]; null: no bound on that side.")
    flags: list[str] = Field(description="Inputs outside the published range. Empty: inside it.")
    in_range: bool = Field(description="True when no input is outside the published range.")


class HeatSinkOutput(BaseModel):
    text: str = Field(description="The estimate in words, ready to show.")
    resistance: float = Field(description=(
        "K/W: the underside of the base above the entering air, per watt. Convection, radiation when an emissivity is given, conduction through the base "
        "and, under a heat source smaller than the base, the spreading in it."))
    spreading_resistance: float = Field(description="K/W: the part of 'resistance' that a heat source smaller than the base adds. 0 without one.")
    base_temperature: float | None = Field(description=(
        "K: the mean over the heat source when one smaller than the base is given. null when neither power nor base_temperature was given."))
    base_temperature_rise: float | None = Field(description="K: the base above the entering air. null when neither power nor base_temperature was given.")
    power: float | None = Field(description="W: as given, or worked out from base_temperature. null when neither was given.")
    air_temperature: float = Field(description="K: the entering air, as given.")
    regime: str = Field(description="natural, or forced with the kind of flow between the fins: laminar, transition or turbulent.")
    film_coefficient: float = Field(description="W/(m^2*K): convection on the fins, wall minus entering air.")
    uncertainty: float = Field(description=(
        "Typical relative error of the film coefficient: 0.1 is 10 %. It is the only error figure there is: no band on the resistance or the temperature is worked out."))
    correlation: CorrelationRow
    limits: dict[str, float] = Field(description=(
        "K/W from simpler formulas, to compare with 'resistance': perfect_fins (fin efficiency 1, a lower bound), exact_convective_tip (the full "
        "straight-fin formula in place of the efficiency), bare_base (the same film coefficient without fins, an upper bound) and, with a fan, "
        "air_capacity (1 / (mass flow x specific heat), another lower bound)."))
    fin_efficiency: float
    radiation_coefficient: float = Field(description="W/(m^2*K), averaged over the wetted area. 0 without an emissivity.")
    spacing: float = Field(description="m: the gap between two fins.")
    optimum_spacing: float | None = Field(description="m: the gap that would cool best in still air. null with a fan.")
    wetted_area: float = Field(description="m^2: the fins and the base between them.")
    conductivity: float = Field(description="W/(m*K) of the heat sink: as given, or of the library material.")
    flow_rate: float | None = Field(description="m^3/s between the fins. null in still air.")
    channel_velocity: float | None = Field(description="m/s between the fins. null in still air.")
    reynolds: float | None = Field(description="Reynolds number on the hydraulic diameter of one channel. null in still air.")
    pressure_drop: float | None = Field(description="Pa across the fins at that flow: entrance loss, friction and exit loss. null in still air.")
    air_temperature_rise: float | None = Field(description=(
        "K: how much warmer the air between the fins leaves. null in still air, and when neither power nor base_temperature was given."))
    duct_flow_rate: float | None = Field(description="m^3/s: all the air in a duct larger than the fins; 'flow_rate' is the part between the fins. null without such a duct.")
    bypass_fraction: float | None = Field(description="The share of the air in such a duct that passes around the fins: 0.6 is 60 %. null without such a duct.")
    fan: FanPoint | None = Field(description="With fan_curve: where the fan settles against the fins. null otherwise.")
    flags: list[str] = Field(description=(
        "Cautions, such as an input outside the range of a formula or of the air properties and, with fan_curve, those of the fan point. Read them "
        "before quoting a number."))
    assumptions: list[AssumptionRow] = Field(description="What the estimate rests on. Pass them on with the numbers.")


def _estimate_in_words(found: Any, args: HeatSinkArgs, fan: FanPoint | None, cautions: int) -> str:
    from fea.studies.describe import format_quantity

    def q(value: float, kind: str) -> str:
        return format_quantity(value, kind, TEXT_DIGITS)

    spread = (f", of which {found.spreading_resistance:.{TEXT_DIGITS}g} K/W is the spreading from the heat source into the base"
              if found.spreading_resistance > 0.0 else "")
    said = [f"Thermal resistance {found.resistance:.{TEXT_DIGITS}g} K/W, from the underside of the base to the entering air{spread}. Convection is {found.regime}: "
            f"film coefficient {q(found.film_coefficient, 'film')}, with a typical error of {100 * found.uncertainty:.0f} %."]
    if found.base_temperature is None:
        said.append("Neither a power nor a base temperature was given, so there is no temperature to quote.")
    else:
        rise = found.base_temperature - args.air_temperature
        above = f"{q(abs(rise), 'temperature_delta')} {'above' if rise >= 0 else 'below'} the air at {q(args.air_temperature, 'temperature')}"
        heat = f"gives off {q(found.power, 'power')}" if found.power >= 0 else f"takes up {q(-found.power, 'power')}"  # a base colder than the air
        said.append(f"With {q(found.power, 'power')} the base is at {q(found.base_temperature, 'temperature')}, {above}." if args.power is not None
                    else f"A base at {q(found.base_temperature, 'temperature')}, {above}, {heat}.")
    if found.flow_rate is None:
        said.append(f"The gap between the fins is {q(found.spacing, 'length')}; {q(found.optimum_spacing, 'length')} would cool best in still air.")
    else:
        warmed = found.air_temperature_rise
        warmer = "" if warmed is None else f"; it leaves {q(abs(warmed), 'temperature_delta')} {'warmer' if warmed >= 0 else 'colder'}"
        said.append(f"The air passes at {_flow(found.flow_rate)}, {q(found.channel_velocity, 'velocity')} between the fins, and loses "
                    f"{q(found.pressure_drop, 'pressure')} across them{warmer}.")
        if found.bypass_fraction is not None:
            said.append(f"That is what passes between the fins: of the {_flow(found.duct_flow_rate)} in the duct, {100 * found.bypass_fraction:.0f} % "
                        "passes around them.")
    if fan is not None:
        said.append(f"{'That' if found.bypass_fraction is None else 'The flow in the duct'} is the flow at which the fan meets the fins, at "
                    f"{q(fan.pressure, 'pressure')} on its curve.")
    if cautions:
        said.append(f"Read 'flags' before quoting it: {cautions} {'caution' if cautions == 1 else 'cautions'}.")
    return " ".join(said)


@command("cooling.heat_sink", summary="Estimate a plate-fin heat sink: thermal resistance, base temperature and pressure drop, in still air or with a fan.",
         input=HeatSinkArgs, output=HeatSinkOutput, tags=("cooling",))
def heat_sink(ctx: Context, args: HeatSinkArgs) -> HeatSinkOutput:
    """A first estimate from published formulas, before any study: it needs no geometry and no mesh, and stores nothing. Give the
    power to get the temperature of the base, or the base temperature to get the power; with a fan the resistance alone needs
    neither. The film coefficient comes from one formula, named in 'correlation' with its typical error, and 'limits' holds
    simpler formulas that bound the resistance. A duct larger than the fins (duct_width, duct_height) lets part of the air pass
    around them, and a heat source smaller than the base (source_width, source_length) adds the spreading of the heat in the
    base plate; both count only when given. The base is taken to lie in the floor of the duct, so room beside the base is
    not counted. Not modelled: fins that do not stand upright in still air, a duct in still air, and friction of the air that
    passes around the fins. Pass 'flags' and 'assumptions' on with the numbers."""
    from fea.cooling import heat_sink_estimate
    from fea.studies.describe import format_quantity

    flows = {name: getattr(args, name) for name in AIR_FLOWS if getattr(args, name) is not None}
    if len(flows) > 1:
        raise InputError(f"{listed(flows)} are given together, and each of them says how the air moves", code="bad_value",
                         hint=f"give one of {listed(AIR_FLOWS)}, or none of them for still air")
    if not flows and args.orientation != "vertical":
        raise NotSupportedError(
            f"orientation '{args.orientation}' in still air is not built: the natural convection formula is for upright fins, along which the warmed air rises",
            code="fin_orientation_not_supported",
            hint="mount the heat sink with its fins upright and leave orientation out, or give a fan (flow_rate, approach_velocity, channel_velocity or "
                 "fan_curve); or run an electronics cooling study of the part, which is given the direction of gravity")
    if args.power is not None and args.base_temperature is not None:
        raise InputError("power and base_temperature are both given, and each of them follows from the other", code="bad_value",
                         hint="give the power to get the base temperature, or the base temperature to get the power")
    if not flows and args.power is None and args.base_temperature is None:
        raise InputError("in still air the estimate needs power or base_temperature: the air moves only as fast as the fins warm it", code="missing_value",
                         hint="give power, for example '10 W', or base_temperature, for example '70 degC'; or a fan, for the resistance alone")
    if args.surroundings_temperature is not None and args.emissivity is None:
        raise InputError("surroundings_temperature counts only with emissivity, and none is given", code="missing_value",
                         hint="give emissivity (about 0.9 for paint and anodised metal) to add radiation, or leave surroundings_temperature out")
    sink, rows = _plate_fin(args.heat_sink)
    fan = None
    if args.fan_curve is not None:
        fan = _meet(args.fan_curve, *_fins_as_system(sink, args.air_temperature, args.pressure, args.duct_width, args.duct_height))
        flows = {"flow_rate": fan.flow_rate}
    try:
        found = heat_sink_estimate(sink, base_temperature=args.base_temperature, power=args.power, air_temperature=args.air_temperature,
                                   pressure=args.pressure, emissivity=args.emissivity, surroundings_temperature=args.surroundings_temperature,
                                   duct_width=args.duct_width, duct_height=args.duct_height, source_width=args.source_width,
                                   source_length=args.source_length, source_offset=tuple(args.source_offset), **flows)
    except InputError as exc:
        radiating = exc.code == "no_solution" and args.emissivity is not None
        raise _hinted(exc, "surroundings much hotter than the base heat it more than the air cools it: check surroundings_temperature, base_temperature "
                           "and emissivity" if radiating else "check the sizes of the heat sink, the power and the air against each other") from None

    rows = [*(_row(a.text, a.source, a.topic) for a in found.assumptions), *rows,
            *_air_defaults(args, "The temperature of the base rises and falls with it; inside a cabinet the air is often much warmer.",
                           "Thinner air at altitude cools less.")]
    if fan is not None:
        rows += [_fan_curve_row(args.fan_curve), _row(
            f"{FAN_ON_FINS if found.bypass_fraction is None else FAN_AROUND_FINS} The flow of the fan is found for air as it enters; the fins then warm it, so the pressure drop of the estimate at that "
            f"flow ({format_quantity(found.pressure_drop, 'pressure', TEXT_DIGITS)}) is not exactly the pressure of the fan "
            f"({format_quantity(fan.pressure, 'pressure', TEXT_DIGITS)}).")]
    formula = dataclasses.asdict(found.correlation)
    rise = None if found.base_temperature is None else found.base_temperature - args.air_temperature
    flags = list(dict.fromkeys([*found.flags, *(fan.flags if fan is not None else [])]))  # a caution of the fan point is one of the estimate too
    return HeatSinkOutput(
        text=_estimate_in_words(found, args, fan, len(flags)), resistance=found.resistance, spreading_resistance=found.spreading_resistance,
        base_temperature=found.base_temperature, base_temperature_rise=rise,
        power=found.power, air_temperature=args.air_temperature, regime=found.regime, film_coefficient=found.film_coefficient,
        uncertainty=found.uncertainty, correlation=CorrelationRow(**js(formula), in_range=found.correlation.in_range), limits=js(found.limits),
        fin_efficiency=found.fin_efficiency, radiation_coefficient=found.radiation_coefficient, spacing=found.spacing,
        optimum_spacing=found.optimum_spacing, wetted_area=found.wetted_area, conductivity=sink.conductivity, flow_rate=found.flow_rate,
        channel_velocity=found.channel_velocity, reynolds=found.reynolds, pressure_drop=found.pressure_drop,
        air_temperature_rise=found.air_temperature_rise, duct_flow_rate=found.duct_flow_rate, bypass_fraction=found.bypass_fraction, fan=fan,
        flags=flags, assumptions=rows)


# ============================================================================================ fan point
class SystemResistance(Args):
    """Everything the fan blows through, as one resistance: it drops ``pressure`` at ``flow`` and follows dp = K Q^exponent."""

    pressure: FanPressure = Field(ge=0, description="Pressure drop of the system at the flow given with it: a number in Pa, or text such as '25 Pa'.")
    flow: VolumeFlow = Field(gt=0, description="The flow at which the system drops that pressure: a number in m^3/s, or text such as '50 m^3/h'.")
    exponent: float = Field(2.0, ge=1.0, le=2.0, description=(
        "How the pressure drop grows with the flow, from 1 to 2: 2 for the turbulent losses of grilles, bends and most enclosures, towards 1 for slow "
        "flow through filters and narrow gaps. Default: 2."))


class FanPointArgs(Args):
    fan_curve: FanCurve = Field(min_length=2, description=FAN_CURVE_DOC)
    heat_sink: HeatSink | None = Field(None, description=(
        "What the fan blows through, when that is a heat sink and nothing else: the same object as cooling.heat_sink takes, material included, "
        "although the pressure drop does not depend on the material. Give this or system. " + HEAT_SINK_DOC))
    system: SystemResistance | None = Field(None, description=(
        "What the fan blows through, as one resistance, for example {'pressure': '25 Pa', 'flow': '50 m^3/h'}: an enclosure or a duct whose pressure "
        "drop is known at one flow. Give this or heat_sink."))
    air_temperature: CoolingTemperature = Field(293.15, gt=0, description=(
        "With heat_sink: temperature of the air that enters the fins, a number in K, or text such as '25 degC'. Default: 293.15 K (20 degC)."))
    pressure: AirPressure = Field(101325.0, gt=0, description=(
        "With heat_sink: pressure of the air, a number in Pa, or text such as '101.3 kPa'. Default: 101325 Pa (sea level)."))
    duct_width: Length | None = Field(None, gt=0, description="With heat_sink: " + DUCT_WIDTH_DOC)
    duct_height: Length | None = Field(None, gt=0, description="With heat_sink: " + DUCT_HEIGHT_DOC)


class FanPointOutput(FanPoint):
    text: str = Field(description="The operating point in words, ready to show.")
    system: str = Field(description="What the fan was set against, in words.")
    bypass_fraction: float | None = Field(description=(
        "With a heat sink in a duct larger than its fins: the share of the flow that passes around the fins, 0.6 is 60 %. null otherwise."))
    assumptions: list[AssumptionRow] = Field(description="What the point rests on. Pass them on with the numbers.")


@command("cooling.fan_point", summary="Find the flow and pressure at which a fan settles against a heat sink or a system resistance.",
         input=FanPointArgs, output=FanPointOutput, tags=("cooling",))
def fan_point(ctx: Context, args: FanPointArgs) -> FanPointOutput:
    """Give the curve of the fan and what it blows through: a heat sink (the pressure drop of its fins, with all the air passing
    between them unless duct_width or duct_height makes the duct larger than the fins) or a system resistance (a pressure drop
    at one flow, and how it grows with the flow). The answer is the stable crossing of the two curves; a fan with a stall dip
    can cross twice, and 'flags' then says so. Curves that do not cross are refused with the reason: the fan curve ends before
    it comes down to the system, or the fan gives no pressure. A heat sink in series with another resistance is not built. For
    the temperatures at that flow, give the same fan_curve to cooling.heat_sink."""
    from fea.cooling import air, bypass_split, system_curve
    from fea.studies.describe import format_quantity

    def q(value: float, kind: str) -> str:
        return format_quantity(value, kind, TEXT_DIGITS)

    around = None
    if args.heat_sink is not None and args.system is not None:
        raise NotSupportedError("a heat sink in series with another resistance is not built: the fan is set against one of the two", code="series_resistance_not_supported",
                                hint="give the system alone, as the pressure drop of everything in the way of the air at one flow, or the heat sink alone")
    if args.heat_sink is None and args.system is None:
        raise InputError("neither heat_sink nor system is given, so the fan has nothing to work against", code="missing_value",
                         hint="give heat_sink (the object cooling.heat_sink takes) or system, for example {'pressure': '25 Pa', 'flow': '50 m^3/h'}")
    rows = [_fan_curve_row(args.fan_curve)]
    if args.heat_sink is not None:
        sink, _ = _plate_fin(args.heat_sink)
        point = _meet(args.fan_curve, *_fins_as_system(sink, args.air_temperature, args.pressure, args.duct_width, args.duct_height))
        split = bypass_split(sink, point.flow_rate, air(args.air_temperature, args.pressure), duct_width=args.duct_width, duct_height=args.duct_height)
        around = split.bypass_fraction if split.bypass_velocity > 0.0 else None  # no room around the fins: no bypass to speak of
        against = (f"a heat sink of {sink.fin_count} fins, {q(sink.spacing, 'length')} apart, {q(sink.fin_height, 'length')} high and {q(sink.length, 'length')} long, "
                   f"with air at {q(args.air_temperature, 'temperature')} and {format_quantity(args.pressure, 'pressure', 4)}")
        if around is not None:
            against += f", in a duct that lets {100 * around:.0f} % of the air pass around the fins"
        rows.append(_row(f"{FAN_ON_FINS if around is None else FAN_AROUND_FINS} The air keeps the temperature it enters with: cooling.heat_sink "
                         "with the same fan_curve adds the heat."))
        rows += _air_defaults(args, "The pressure drop of the fins changes with it.",
                              "Thinner air loses less pressure across the fins, and a fan gives less pressure in it: the fan curve has to be for the same air.")
    else:
        unused = sorted({"air_temperature", "pressure", "duct_width", "duct_height"} & args.model_fields_set)
        if unused:
            raise InputError(f"{listed(unused)} {'counts' if len(unused) == 1 else 'count'} only with heat_sink: a system resistance is the pressure drop "
                             "that was measured or worked out, whatever the air was", code="bad_value", hint=f"leave {listed(unused)} out")
        given = args.system
        at_flow = given.flow**given.exponent
        if at_flow == 0.0 or not math.isfinite(given.pressure / at_flow):  # dp = K Q^n needs a K that is a number
            raise InputError(f"system: {given.flow:g} m^3/s is too small a flow to tell how the pressure drop grows from", code="bad_value",
                             hint="give the pressure drop at a flow the fan can reach, for example {'pressure': '25 Pa', 'flow': '50 m^3/h'}")
        point = _meet(args.fan_curve, system_curve(given.pressure / at_flow, given.exponent))
        against = f"a system that drops {q(given.pressure, 'pressure')} at {_flow(given.flow)} and grows with the flow to the power {given.exponent:g}"
        rows.append(_row(f"The system is one resistance: {q(given.pressure, 'pressure')} at {_flow(given.flow)}, growing with the flow to the power "
                         f"{given.exponent:g} at every flow."))
    text = f"The fan settles at {_flow(point.flow_rate)} and {q(point.pressure, 'pressure')}, against {against}. It puts {q(point.air_power, 'power')} into the air."
    if point.flags:
        text += f" Read 'flags' before quoting it: {len(point.flags)} {'caution' if len(point.flags) == 1 else 'cautions'}."
    return FanPointOutput(text=text, system=against, bypass_fraction=around, assumptions=rows, **point.model_dump())
