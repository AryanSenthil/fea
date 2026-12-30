"""Plate-fin heat sinks and fans: thermal resistance, pressure drop and the fan operating point.

A heat sink is a flat base with straight parallel fins. Air runs along the fins, and only between them unless a
duct larger than the fins is given: then part of it passes around them (``bypass_split``). A heat source smaller than
the base adds the spreading resistance of the base plate (``spreading_resistance``). In natural convection the fins
stand vertical. All numbers are SI.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal, NamedTuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from fea.cooling import correlations as corr
from fea.cooling.fluids import STANDARD_PRESSURE, FluidState, air
from fea.core.errors import InputError, NotSupportedError
from fea.core.results import Assumption
from fea.core.units import Conductivity, Length

#: Flow contraction and expansion losses at the fin entrance and exit: K_c = 0.42 (1 - s^2), K_e = (1 - s^2)^2.
CONTRACTION_COEFFICIENT = 0.42
#: Base temperatures above air that a power-driven search may reach before it gives up, K.
MAX_TEMPERATURE_RISE = 2000.0
#: Points used to look for crossings of the fan and system curves.
FAN_SEARCH_POINTS = 2001
#: Waves of the spreading series in each direction: this many for each time the source fits into the base, within the two
#: bounds. Measured against 8000 waves: the sum is then short by under 1e-4 of itself, and by 1.2e-3 at the smallest source taken.
SPREADING_WAVES_PER_RATIO = 40
SPREADING_MIN_WAVES, SPREADING_MAX_WAVES = 200, 2000
#: The smallest heat source that is taken, as a share of the side of the base it lies along.
SMALLEST_SOURCE_RATIO = 1.0 / 200.0
#: A wave z of the spreading series is "short" when z times the thickness is above this: tanh of it is then 1 to the last digit.
SHORT_WAVE = 20.0
#: Two lengths this close, as a share of the longer, are one length: the same size written in another unit can be one float away.
SAME_SIZE = 1e-9

Tip = Literal["corrected", "adiabatic"]
Curve = Callable[[float], float]


class PlateFinHeatSink(BaseModel):
    """A plate-fin heat sink. ``length`` is along the air flow; the outer fins sit at the edges of the base."""

    model_config = ConfigDict(extra="forbid")

    base_width: Length  # across the fins
    length: Length  # along the flow
    fin_height: Length
    fin_thickness: Length
    fin_count: int = Field(ge=2)
    base_thickness: Length = 0.0
    conductivity: Conductivity

    @model_validator(mode="after")
    def _check(self) -> PlateFinHeatSink:
        for name in ("base_width", "length", "fin_height", "fin_thickness", "conductivity"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.base_thickness < 0.0:
            raise ValueError("base_thickness must not be negative")
        if self.fin_count * self.fin_thickness >= self.base_width:
            raise ValueError("the fins fill the whole base; there is no gap between them")
        return self

    @property
    def spacing(self) -> float:
        """Gap between neighbouring fins, m."""
        return (self.base_width - self.fin_count * self.fin_thickness) / (self.fin_count - 1)

    @property
    def flow_area(self) -> float:
        """Open area between the fins, m^2."""
        return (self.fin_count - 1) * self.spacing * self.fin_height


@dataclass(frozen=True)
class HeatSinkEstimate:
    """The answer of ``heat_sink_estimate``. ``resistance`` is base underside minus entering air, per watt."""

    resistance: float  # K/W, convection + radiation + base conduction + spreading from a small heat source
    film_coefficient: float  # W/(m^2 K), convection on the fins, wall minus entering air
    fin_efficiency: float
    base_temperature: float | None  # K
    power: float | None  # W
    regime: str
    spacing: float  # m
    wetted_area: float  # m^2
    uncertainty: float  # relative, on the film coefficient
    correlation: corr.Correlation
    radiation_coefficient: float = 0.0  # W/(m^2 K), averaged over the wetted area
    channel_velocity: float | None = None  # m/s
    flow_rate: float | None = None  # m^3/s, between the fins
    reynolds: float | None = None  # on the hydraulic diameter
    pressure_drop: float | None = None  # Pa
    air_temperature_rise: float | None = None  # K, when the power is known
    optimum_spacing: float | None = None  # m, natural convection only
    spreading_resistance: float = 0.0  # K/W, the part of ``resistance`` that a heat source smaller than the base adds
    duct_flow_rate: float | None = None  # m^3/s, in a duct larger than the fins: all its air; ``flow_rate`` is what passes between the fins
    bypass_fraction: float | None = None  # in a duct larger than the fins: the share of its air that passes around them
    #: Resistances (K/W) from simpler fin formulas to compare with ``resistance``; see ``heat_sink_estimate``.
    limits: dict[str, float] = field(default_factory=dict)
    flags: tuple[str, ...] = ()
    assumptions: tuple[Assumption, ...] = ()


def fin_efficiency(film_coefficient: float, conductivity: float, thickness: float, height: float) -> float:
    """Efficiency tanh(mH)/(mH) of a straight fin with an adiabatic tip, m = sqrt(2h / (k t))."""
    mh = math.sqrt(2.0 * film_coefficient / (conductivity * thickness)) * height
    return math.tanh(mh) / mh if mh > 1e-8 else 1.0


def _exact_fin_conductance(h: float, sink: PlateFinHeatSink) -> float:
    """Heat per kelvin of one wide fin with a convecting tip (Incropera Table 3.4, case A), W/K."""
    k, t, H = sink.conductivity, sink.fin_thickness, sink.fin_height
    m = math.sqrt(2.0 * h / (k * t))
    r = h / (m * k)
    return math.sqrt(2.0 * h * k * t) * sink.length * (math.tanh(m * H) + r) / (1.0 + r * math.tanh(m * H))


def fin_channel_friction(reynolds: float, diameter_over_length: float, aspect: float) -> float:
    """Fanning friction factor of the flow between two fins, entry length included, with no step in the Reynolds number.

    Up to Re 2300 it is the laminar apparent friction of ``correlations.channel_apparent_friction``; from Re 4000 it is
    Petukhov's smooth-duct value. Between the two, f Re^2 goes in a straight line in Re from its laminar value at 2300
    to its turbulent value at 4000. f Re^2 is the pressure lost to friction for given air and fins, so the pressure drop
    is continuous and, where the two ends are in order, rises all the way. The range is the one over which
    ``correlations.duct`` blends the Nusselt number.

    The two formulas are not in order for very short fins: below about 6 hydraulic diameters of length (5.9 for
    flat channels, 5.5 for square ones) the turbulent value at Re 4000 is less than the laminar one at 2300, and
    the friction then falls across the range. ``heat_sink_estimate`` flags an answer that lies there, and
    ``fan_operating_point`` a point that it finds where the pressure drop falls.
    """
    low, high = corr.LAMINAR_DUCT_LIMIT, corr.TURBULENT_DUCT_LIMIT
    if reynolds <= low:
        return corr.channel_apparent_friction(reynolds, diameter_over_length, aspect)
    if reynolds >= high:
        return corr.petukhov_friction(reynolds) / 4.0
    share = (reynolds - low) / (high - low)
    laminar, turbulent = _blend_ends(diameter_over_length, aspect)
    return ((1.0 - share) * laminar + share * turbulent) / reynolds**2


def _blend_ends(diameter_over_length: float, aspect: float) -> tuple[float, float]:
    """f Re^2 at the two ends of the blend of ``fin_channel_friction``: the laminar formula at Re 2300, the turbulent one at Re 4000."""
    low, high = corr.LAMINAR_DUCT_LIMIT, corr.TURBULENT_DUCT_LIMIT
    return corr.channel_apparent_friction(low, diameter_over_length, aspect) * low**2, corr.petukhov_friction(high) / 4.0 * high**2


def heat_sink_pressure_drop(sink: PlateFinHeatSink, flow_rate: float, fluid: FluidState, *,
                            hydraulic_diameter: Literal["exact", "2b"] = "exact") -> float:
    """Pressure drop [Pa] of a flow [m^3/s] through the fins: entrance loss, friction with entry length, exit loss.

    dp = (K_c + 4 f_app L / D_h + K_e) rho V^2 / 2 (Culham & Muzychka 2001; Simons, Electronics Cooling, May 2003).
    ``exact`` uses D_h = 2 b H / (b + H); ``2b`` is Simons's approximation for tall fins. The friction factor is
    ``fin_channel_friction``: laminar, turbulent, and a blend between Re 2300 and 4000.
    """
    if flow_rate == 0.0:
        return 0.0
    if not (math.isfinite(flow_rate) and flow_rate > 0.0):
        raise InputError("flow_rate must be zero or a positive number", code="bad_value")
    b, H, L = sink.spacing, sink.fin_height, sink.length
    V = flow_rate / sink.flow_area
    Dh = 2.0 * b if hydraulic_diameter == "2b" else 2.0 * b * H / (b + H)
    Re = corr.reynolds(V, Dh, fluid)
    f = fin_channel_friction(Re, Dh / L, min(b, H) / max(b, H))
    sigma2 = (1.0 - sink.fin_count * sink.fin_thickness / sink.base_width) ** 2
    losses = CONTRACTION_COEFFICIENT * (1.0 - sigma2) + (1.0 - sigma2) ** 2
    return (losses + 4.0 * f * L / Dh) * 0.5 * fluid.density * V**2


@dataclass(frozen=True)
class BypassSplit:
    """How the air of a duct divides between the fins and the room around them."""

    duct_flow: float  # m^3/s, all the air that approaches the heat sink
    fin_flow: float  # m^3/s, the part that passes between the fins
    bypass_velocity: float  # m/s, the air around the fins where it leaves them
    pressure_drop: float  # Pa, across the fins at their flow

    @property
    def bypass_fraction(self) -> float:
        """The share of the duct's air that passes around the fins."""
        return 1.0 - self.fin_flow / self.duct_flow if self.duct_flow > 0.0 else 0.0


def split_duct_flow(duct_flow: float, fin_area: float, bypass_area: float, density: float, fin_pressure_drop: Curve, *,
                    fin_flow: float | None = None) -> BypassSplit:
    """Divide the air of a duct between fins of open area ``fin_area`` and the room of area ``bypass_area`` around them.

    The method of Simons & Schmidt (Electronics Cooling, May 1997). The air between the fins and the air around them
    start at one pressure and one speed and leave the fins at one pressure. Around the fins nothing is lost (their
    eq. 1, with the pressure drop of the bypass left out as they leave it out); between the fins the pressure
    ``fin_pressure_drop(flow)`` [Pa] is lost (eq. 2). With V_f between the fins and V_b around them:

        rho V_b^2 / 2 = rho V_f^2 / 2 + dp_f      (their eq. 3)
        duct flow = V_f A_f + V_b A_b             (their eq. 4)

    Give ``duct_flow`` [m^3/s] to get the flow between the fins. Or give ``fin_flow`` (and any ``duct_flow``) to get
    the duct flow it takes, which is the way they use it. The source states no range and no error: it offers itself for
    an initial estimate. Friction around the fins is left out, so narrow room passes less air than this says; side and
    top room count alike, by their area; air that leaves the channels through the open fin tips is not followed.
    """
    A_f, A_b, rho = _positive("fin_area", fin_area), _positive("bypass_area", bypass_area), _positive("density", density)
    if fin_flow is not None:
        through = _positive("fin_flow", fin_flow, zero=True)
        lost = fin_pressure_drop(through)
        around = math.sqrt((through / A_f) ** 2 + 2.0 * lost / rho)
        return BypassSplit(through + around * A_b, through, around, lost)
    total = _positive("duct_flow", duct_flow, zero=True)
    if total == 0.0:
        return BypassSplit(0.0, 0.0, 0.0, 0.0)

    def unbalance(through: float) -> float:  # what the air around the fins has over the air between them, Pa
        return 0.5 * rho * (((total - through) / A_b) ** 2 - (through / A_f) ** 2) - fin_pressure_drop(through)

    through = brentq(unbalance, 0.0, total, xtol=1e-15 * total, rtol=1e-14)
    return BypassSplit(total, through, (total - through) / A_b, fin_pressure_drop(through))


def _same_size(one: float, other: float) -> bool:
    return abs(one - other) <= SAME_SIZE * max(abs(one), abs(other))


class _Duct(NamedTuple):
    """The duct where the heat sink stands in it."""

    wide: float  # m, inside
    high: float  # m, inside, from the foot of the fins, or from under the base when the base stands in the duct
    area: float  # m^2, the whole section
    room: float  # m^2, the part of the section that is free around the heat sink
    face: float  # m, the height of what stands in the duct: the fins, with the base under them when it stands in the duct too
    base_inside: bool


def _duct(sink: PlateFinHeatSink, duct_width: float | None, duct_height: float | None, base_in_duct: bool = False) -> _Duct:
    """The duct at the heat sink. A size left out is that of the heat sink itself, and so is one within ``SAME_SIZE`` of it."""
    if base_in_duct and duct_width is None and duct_height is None:
        raise InputError("base_in_duct is given without a duct", code="missing_value",
                         hint="give duct_width or duct_height, the inside size of the duct, or leave base_in_duct out")
    face = sink.fin_height + (sink.base_thickness if base_in_duct else 0.0)
    wide = sink.base_width if duct_width is None else _positive("duct_width", duct_width)
    high = face if duct_height is None else _positive("duct_height", duct_height)
    if _same_size(wide, sink.base_width):
        wide = sink.base_width
    if _same_size(high, face):
        high = face
    if wide < sink.base_width or high < face:
        lower = "lower than the fins and the base together" if base_in_duct else "lower than the fins"
        raise InputError("the duct is " + ("narrower than the base" if wide < sink.base_width else lower) + " of the heat sink",
                         code="bad_value", hint="duct_width is the inside width across the fins, at least base_width; duct_height is the "
                                                "inside height from the foot of the fins to the ceiling, at least fin_height"
                                                + (", and with base_in_duct from under the base, at least fin_height + base_thickness" if base_in_duct else ""))
    return _Duct(wide, high, wide * high, wide * high - sink.base_width * face, face, base_in_duct)


def bypass_split(sink: PlateFinHeatSink, duct_flow: float, fluid: FluidState, *, duct_width: float | None = None,
                 duct_height: float | None = None, base_in_duct: bool = False) -> BypassSplit:
    """How ``duct_flow`` [m^3/s] divides between the fins and the room around them in a duct larger than the fins.

    ``duct_width`` is the inside width of the duct across the fins and ``duct_height`` its inside height from the foot
    of the fins to the ceiling; one left out is the size of the fins themselves. The base then lies in the floor of the
    duct, and the room is the section of the duct less the face of the fins, W_d H_d - W H.

    With ``base_in_duct`` the heat sink stands on the floor of the duct, base and all: ``duct_height`` is then the
    whole inside height, from under the base (left out: the fins and the base), and the room beside the base counts
    too, W_d H_d - W (H + t_b), which is the bypass area of Simons & Schmidt.

    Where the heat sink stands across the duct does not matter: only the area of the room does. The division is
    ``split_duct_flow`` with ``heat_sink_pressure_drop`` between the fins. With no room around the heat sink all the
    air passes between the fins.
    """
    room = _duct(sink, duct_width, duct_height, base_in_duct).room
    if room <= 0.0:
        return BypassSplit(duct_flow, duct_flow, 0.0, heat_sink_pressure_drop(sink, duct_flow, fluid))
    return split_duct_flow(duct_flow, sink.flow_area, room, fluid.density, lambda flow: heat_sink_pressure_drop(sink, flow, fluid))


@lru_cache(maxsize=16)
def _spreading_waves(width: float, length: float, thickness: float, source_width: float, source_length: float,
                     across: float, along: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """The part of the spreading series that does not depend on the film: ``(z, tanh(z t), weight, rest)``.

    Wave i adds ``weight_i * phi(z_i)`` to k W L R. Short waves have phi = 1 whatever the film, so their weights are
    summed once into ``rest`` and only the long ones are kept.
    """
    def one_way(side: float, size: float, centre: float) -> tuple[np.ndarray, np.ndarray]:
        count = min(max(math.ceil(SPREADING_WAVES_PER_RATIO * side / size), SPREADING_MIN_WAVES), SPREADING_MAX_WAVES)
        z = np.arange(1, count + 1) * (math.pi / side)
        mean = 2.0 * np.cos(z * centre) * np.sin(0.5 * z * size) / (z * size)  # the mean of cos(z x) over the source
        return z, mean * mean

    zx, wx = one_way(width, source_width, 0.5 * width + across)
    zy, wy = one_way(length, source_length, 0.5 * length + along)
    kept_z, kept_weight, rest = [zx, zy], [2.0 * wx / zx, 2.0 * wy / zy], 0.0
    for start in range(0, len(zx), 256):  # the waves that run both ways, a block of rows at a time
        z = np.hypot(zx[start:start + 256, None], zy[None, :]).ravel()
        weight = 4.0 * np.outer(wx[start:start + 256], wy).ravel() / z
        long = z * thickness < SHORT_WAVE
        rest += float(weight[~long].sum())
        kept_z.append(z[long])
        kept_weight.append(weight[long])
    z, weight = np.concatenate(kept_z), np.concatenate(kept_weight)
    for values in (z, weight):
        values.setflags(write=False)  # they are shared between calls
    tanh = np.tanh(z * thickness)
    tanh.setflags(write=False)
    return z, tanh, weight, rest


def spreading_resistance(width: float, length: float, thickness: float, conductivity: float, film_coefficient: float,
                         source_width: float, source_length: float, offset: tuple[float, float] = (0.0, 0.0)) -> float:
    """Resistance [K/W] added when heat enters a plate through a rectangle smaller than its face.

    The plate is ``width`` x ``length`` and ``thickness`` thick. The heat enters evenly over a ``source_width`` x
    ``source_length`` rectangle on one face, its centre ``offset`` (along the width, along the length) from the centre
    of the plate. A uniform film cools the whole opposite face and the edges are insulated. The answer is the mean
    temperature of the source minus what it would be with the heat spread over the whole face, per watt; it is zero
    when the source covers the plate.

    It is the Fourier series of that conduction problem. With z_m = m pi / W, z_n = n pi / L, I_m and J_n the means of
    cos(z_m x) and cos(z_n y) over the source, and e_0 = 1, e_m = 2 otherwise:

        R = 1 / (k W L) * sum over (m, n) other than (0, 0) of e_m e_n I_m^2 J_n^2 phi(z) / z,   z = sqrt(z_m^2 + z_n^2),
        phi(z) = (z + (h/k) tanh(z t)) / (z tanh(z t) + h/k).

    For a source in the middle this is the solution of Yovanovich, Muzychka & Culham (J. Thermophysics and Heat Transfer
    13:495, 1999) as Hossain's thesis prints it (University of Waterloo 2006, eq. 4.64). The series is cut after
    ``SPREADING_WAVES_PER_RATIO`` waves per time the source fits into the plate.
    """
    W, L, t, k, h = (_positive(name, value, zero=name == "thickness") for name, value in (
        ("width", width), ("length", length), ("thickness", thickness), ("conductivity", conductivity), ("film_coefficient", film_coefficient)))
    w, l = _positive("source_width", source_width), _positive("source_length", source_length)
    across, along = _two_numbers("offset", offset)
    edge = SAME_SIZE * max(W, L)
    if abs(across) + 0.5 * w > 0.5 * W + edge or abs(along) + 0.5 * l > 0.5 * L + edge:
        raise InputError("the heat source reaches beyond the base", code="bad_value",
                         hint="make the source smaller or move it: its offset is measured from the middle of the base to the middle of the source")
    if w < SMALLEST_SOURCE_RATIO * W or l < SMALLEST_SOURCE_RATIO * L:
        raise NotSupportedError(
            f"a heat source under 1/{1.0 / SMALLEST_SOURCE_RATIO:.0f} of the side of the base is not built: the spreading series is not summed that far",
            code="tiny_heat_source_not_supported", hint="use a conduction study of the base with the source as a heated face")
    w, l = W if w > W or _same_size(w, W) else w, L if l > L or _same_size(l, L) else l
    if w == W and l == L:
        return 0.0
    z, tanh, weight, rest = _spreading_waves(W, L, t, w, l, across, along)
    biot = h / k
    return (rest + float(weight @ ((z + biot * tanh) / (z * tanh + biot)))) / (k * W * L)


def _two_numbers(name: str, pair: Sequence[float]) -> tuple[float, float]:
    """``pair`` as two finite numbers. A comparison with a NaN is never true, so one would pass every check of a range."""
    try:
        first, second = (float(value) for value in pair)
    except (TypeError, ValueError):
        raise InputError(f"{name} must be two numbers, got {pair!r}", code="bad_value") from None
    if not (math.isfinite(first) and math.isfinite(second)):
        raise InputError(f"{name} must be two finite numbers, got {(first, second)}", code="bad_value")
    return first, second


def _positive(name: str, value: float, *, zero: bool = False) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0.0 or (value == 0.0 and not zero):
        raise InputError(f"{name} must be {'zero or ' if zero else ''}a positive number, got {value}", code="bad_value")
    return value


def heat_sink_estimate(
    sink: PlateFinHeatSink,
    *,
    base_temperature: float | None = None,
    power: float | None = None,
    air_temperature: float = 293.15,
    pressure: float = STANDARD_PRESSURE,
    flow_rate: float | None = None,
    approach_velocity: float | None = None,
    channel_velocity: float | None = None,
    emissivity: float | None = None,
    surroundings_temperature: float | None = None,
    gravity: float = 9.80665,
    fluid: FluidState | None = None,
    tip: Tip = "corrected",
    duct_width: float | None = None,
    duct_height: float | None = None,
    source_width: float | None = None,
    source_length: float | None = None,
    source_offset: tuple[float, float] = (0.0, 0.0),
    base_in_duct: bool = False,
) -> HeatSinkEstimate:
    """Thermal resistance (and pressure drop) of a plate-fin heat sink.

    Give at most one of ``flow_rate`` [m^3/s], ``approach_velocity`` (duct as wide and tall as the fins) and
    ``channel_velocity`` (between the fins) for a fan; give none for natural convection with vertical fins.
    Natural convection needs ``base_temperature`` or ``power``. ``emissivity`` adds radiation (natural or forced).
    ``fluid`` fixes the properties; otherwise air at the mean of base and entering air temperature.

    ``duct_width`` and ``duct_height`` [m] are a duct larger than the face of the fins, as ``bypass_split`` takes
    them. ``flow_rate`` and ``approach_velocity`` are then the air in the duct, and only part of it passes between
    the fins; ``channel_velocity`` stays the speed between the fins, and the duct flow it takes is worked out.
    With ``base_in_duct`` the heat sink stands on the floor of the duct, base and all: ``duct_height`` is then
    measured from under the base, the room beside the base counts, and ``approach_velocity`` is the speed over that
    whole section. A duct within one part in 1e9 of the size of the heat sink is no duct.

    ``source_width`` (across the fins) and ``source_length`` (along them) [m] are a heat source smaller than the base,
    its centre ``source_offset`` (across, along) from the centre of the base; one left out is the whole side of the
    base, and so is one within one part in 1e9 of it. ``spreading_resistance`` of the base plate is then part of
    ``resistance``, with the fins taken as an even film on the plate, and the base temperature is the mean over the
    source. The formulas for the fins see the temperature that the base would have without the spreading.

    ``limits`` holds resistances to compare against: ``perfect_fins`` (efficiency 1, a lower bound),
    ``exact_convective_tip`` (the full straight-fin formula in place of the efficiency), ``bare_base`` (same film
    coefficient, no fins, an upper bound) and, with a fan, ``air_capacity`` 1/(m c_p) (another lower bound). With a
    heat source each of the first three has the spreading resistance that goes with its own film.
    """
    given = [v for v in (flow_rate, approach_velocity, channel_velocity) if v is not None]
    if len(given) > 1:
        raise InputError("give only one of flow_rate, approach_velocity and channel_velocity", code="bad_value")
    if given and not (math.isfinite(given[0]) and given[0] > 0.0):
        raise InputError("the air flow must be a positive number", code="bad_value")
    if base_temperature is not None and power is not None:
        raise InputError("give base_temperature or power, not both", code="bad_value")
    forced = bool(given)
    if not forced and base_temperature is None and power is None:
        raise InputError("natural convection needs base_temperature or power", code="missing_value")
    flow = None
    if forced:
        area = sink.flow_area
        flow = (flow_rate if flow_rate is not None else
                approach_velocity * sink.base_width * sink.fin_height if approach_velocity is not None else channel_velocity * area)
    duct = _duct(sink, duct_width, duct_height, base_in_duct)
    if approach_velocity is not None and (duct.room > 0.0 or base_in_duct):
        flow = approach_velocity * duct.area  # the speed in front of everything that stands in the duct
    if duct.room <= 0.0:
        duct = None  # no room around the heat sink
    elif not forced:
        raise NotSupportedError("a duct around the heat sink in still air is not built: the natural convection formula is for fins open to the room",
                                code="duct_in_still_air_not_supported",
                                hint="leave duct_width and duct_height out, or give a fan, which moves the air through the duct")
    source = _source(sink, source_width, source_length, source_offset)

    def at(Tb: float) -> HeatSinkEstimate:
        return _estimate_at(sink, Tb, flow, air_temperature, pressure, emissivity,
                            air_temperature if surroundings_temperature is None else surroundings_temperature,
                            gravity, fluid, tip, duct, channel_velocity is None, source)

    def fins(found: HeatSinkEstimate) -> float:  # the resistance from the base as the fins see it
        return found.resistance - found.spreading_resistance

    if power is None:
        Tb = air_temperature if base_temperature is None else float(base_temperature)
        result = at(Tb if source is None or base_temperature is None else _under_the_spreading(at, fins, Tb, air_temperature))
        P = (Tb - air_temperature) / result.resistance if base_temperature is not None else None
    else:
        P = float(power)
        if not (math.isfinite(P) and P > 0.0):
            raise InputError("power must be a positive number", code="bad_value")

        def excess(rise: float) -> float:
            return rise - P * fins(at(air_temperature + rise))

        high = 10.0
        while excess(high) < 0.0:
            high *= 2.0
            if high > MAX_TEMPERATURE_RISE:
                raise InputError(f"{P:g} W heats this heat sink more than {MAX_TEMPERATURE_RISE:g} K above the air",
                                 code="no_solution", hint="check the power and the dimensions")
        Tb = air_temperature + brentq(excess, 1e-6, high, xtol=1e-9)
        result = at(Tb)
        Tb += P * result.spreading_resistance  # the source is that much warmer than the base as the fins see it
    rise = None if P is None or flow is None else P / _capacity(result.flow_rate, fluid or air(air_temperature, pressure))
    return HeatSinkEstimate(**{**result.__dict__, "base_temperature": Tb if (P is not None) else None, "power": P,
                               "air_temperature_rise": rise})


def _capacity(flow: float, fluid: FluidState) -> float:
    return flow * fluid.density * fluid.specific_heat


def _source(sink: PlateFinHeatSink, width: float | None, length: float | None,
            offset: tuple[float, float]) -> tuple[float, float, tuple[float, float]] | None:
    """The heat source as ``(width, length, offset)``, or None when the heat enters over the whole base."""
    across, along = _two_numbers("source_offset", offset)
    if width is None and length is None:
        if across != 0.0 or along != 0.0:
            raise InputError("source_offset is given without a heat source", code="missing_value",
                             hint="give source_width or source_length, the size of the heat source, or leave source_offset out")
        return None
    wide = sink.base_width if width is None else _positive("source_width", width)
    long = sink.length if length is None else _positive("source_length", length)
    if _same_size(wide, sink.base_width):
        wide = sink.base_width
    if _same_size(long, sink.length):
        long = sink.length
    if wide > sink.base_width or long > sink.length:
        raise InputError("the heat source is larger than the base", code="bad_value",
                         hint="source_width lies across the fins, along base_width; source_length lies along the fins, along length")
    if wide == sink.base_width and long == sink.length and abs(across) <= SAME_SIZE * wide and abs(along) <= SAME_SIZE * long:
        return None
    if sink.base_thickness <= 0.0:
        raise InputError("a heat source smaller than the base needs base_thickness: the heat spreads sideways in the base plate",
                         code="missing_value", hint="give the thickness of the base plate of the heat sink")
    spreading_resistance(sink.base_width, sink.length, sink.base_thickness, sink.conductivity, 1.0, wide, long, (across, along))  # refuses what it cannot take
    return wide, long, (across, along)


def _under_the_spreading(at: Callable[[float], HeatSinkEstimate], fins: Callable[[HeatSinkEstimate], float], source: float,
                         air_temperature: float) -> float:
    """The base temperature that the fins see when the heat source is at ``source``: lower by the heat times the spreading."""
    if source == air_temperature:
        return source

    def unbalance(wall: float) -> float:  # the same heat crosses the spreading and the fins
        found = at(wall)
        return (source - wall) * fins(found) - (wall - air_temperature) * found.spreading_resistance

    low, high = min(source, air_temperature), max(source, air_temperature)
    if unbalance(low) * unbalance(high) > 0.0:
        raise InputError("no base temperature between the air and the heat source carries the same heat through the fins and the spreading",
                         code="no_solution", hint="check base_temperature, surroundings_temperature and emissivity against each other")
    return brentq(unbalance, low, high, xtol=1e-10)


def _estimate_at(sink: PlateFinHeatSink, Tb: float, flow: float | None, Ta: float, pressure: float,
                 emissivity: float | None, Ts: float, gravity: float, fluid: FluidState | None, tip: Tip,
                 duct: _Duct | None = None, flow_is_in_duct: bool = True,
                 source: tuple[float, float, tuple[float, float]] | None = None) -> HeatSinkEstimate:
    b, H, L, N = sink.spacing, sink.fin_height, sink.length, sink.fin_count
    state = fluid or air(0.5 * (Tb + Ta), pressure)
    Hc = H + sink.fin_thickness / 2.0 if tip == "corrected" else H
    A_fin, A_base = 2.0 * N * Hc * L, (N - 1) * b * L
    flags: list[str] = list(state.flags)
    extra: dict = {}
    capacity = None
    around = ""
    if flow is not None:
        if duct is not None:  # only part of the air passes between the fins
            wide, high = duct.wide, duct.high
            split = split_duct_flow(flow, sink.flow_area, duct.room, state.density, lambda q: heat_sink_pressure_drop(sink, q, state),
                                    fin_flow=None if flow_is_in_duct else flow)
            flow = split.fin_flow
            extra = {"duct_flow_rate": split.duct_flow, "bypass_fraction": split.bypass_fraction}
            measured, floor = (("with the base in it", "the heat sink stands on the floor of the duct, so the room beside its base counts too.")
                               if duct.base_inside else ("at the fins", "the base lies in the floor of the duct."))
            around = (f" Of the air in the duct ({1e3 * wide:.4g} x {1e3 * high:.4g} mm {measured}), {100 * split.bypass_fraction:.0f} % passes around "
                      "the fins: it leaves them at the pressure of the air between them and loses nothing on its way (Simons & Schmidt, "
                      f"Electronics Cooling, May 1997). Friction around the fins is left out, side and top room count alike, and {floor}")
            narrow = [f"{1e3 * gap:.3g} mm {where} the fins" for gap, where in ((0.5 * (wide - sink.base_width), "beside"), (high - duct.face, "above")) if 0.0 < gap < b]
            if narrow:
                flags.append(f"the room of {' and '.join(narrow)} is narrower than the gap between two fins ({1e3 * b:.3g} mm): friction in it, "
                             "which is left out, lets less air pass around the fins than estimated")
        V = flow / sink.flow_area
        Dh = 2.0 * b * H / (b + H)
        Re = corr.reynolds(V, Dh, state)
        if corr.LAMINAR_DUCT_LIMIT < Re < corr.TURBULENT_DUCT_LIMIT:
            laminar, turbulent = _blend_ends(Dh / L, min(b, H) / max(b, H))
            if laminar > turbulent:  # see fin_channel_friction
                flags.append(f"the flow is between laminar and turbulent (Re {Re:.0f}) and the fins are only {L / Dh:.2g} hydraulic diameters long: "
                             "for fins this short the turbulent friction formula gives less pressure loss at Re 4000 than the laminar one at "
                             "Re 2300, so between the two the loss to friction falls as the flow rises, and the pressure drop is not reliable here")
        if Re <= corr.LAMINAR_DUCT_LIMIT:
            result = corr.fin_channel_forced(corr.reynolds(V, b, state) * b / L, state.prandtl)
            h = result.nusselt * state.conductivity / b
        else:
            result = corr.duct(Re, state.prandtl, diameter_over_length=Dh / L, aspect=min(b, H) / max(b, H))
            h = result.nusselt * state.conductivity / Dh
            capacity = _capacity(flow, state)
        extra = {**extra, "channel_velocity": V, "flow_rate": flow, "reynolds": Re,
                 "pressure_drop": heat_sink_pressure_drop(sink, flow, state)}
        regime = f"forced, {result.regime}"
    else:
        dT = max(abs(Tb - Ta), 1e-6)
        Ra_L = corr.rayleigh(dT, L, state, gravity)
        result = corr.vertical_channel(Ra_L * (b / L) ** 3, b / L)
        h = result.nusselt * state.conductivity / b
        extra = {"optimum_spacing": corr.optimum_spacing_natural(Ra_L, L)}
        regime = "natural"
        if b > 2.0 * H:
            flags.append("the fins are shorter than half their spacing: the two-plate channel model is doubtful")
    flags.extend(result.flags)

    h_rad = 0.0
    if emissivity is not None:
        channel = corr.effective_emissivity(emissivity, corr.view_factor_fin_channel(b, H, L))
        A_channel, A_outer = (N - 1) * (b + 2.0 * H) * L, 2.0 * H * L
        black = corr.radiation_coefficient(1.0, Tb, Ts)
        scale = 1.0 if Tb == Ta else (Tb - Ts) / (Tb - Ta)  # refer radiation to the air temperature
        h_rad = black * scale * (channel * A_channel + emissivity * A_outer) / (A_channel + A_outer)
        if Tb != Ta and h + h_rad <= 0.0:
            raise InputError("radiation from the surroundings exceeds the convective cooling", code="no_solution")
    h_tot = h + h_rad
    eta = fin_efficiency(h_tot, sink.conductivity, sink.fin_thickness, Hc)
    R_base = sink.base_thickness / (sink.conductivity * sink.base_width * L)

    def convective(conductance: float) -> float:
        if capacity is None:
            return 1.0 / conductance
        return 1.0 / (-capacity * math.expm1(-conductance / capacity))

    def spreading(film: float) -> float:
        """Spreading resistance of the base plate under fins and air that are an even film of this resistance."""
        if source is None:
            return 0.0
        return spreading_resistance(sink.base_width, L, sink.base_thickness, sink.conductivity, 1.0 / (film * sink.base_width * L), *source)

    def from_base(conductance: float) -> float:
        film = convective(conductance)
        return R_base + film + spreading(film)

    limits = {
        "perfect_fins": from_base(h_tot * (A_fin + A_base)),
        "exact_convective_tip": from_base(N * _exact_fin_conductance(h_tot, sink) + h_tot * A_base),
        "bare_base": from_base(h_tot * sink.base_width * L),
    }
    if flow is not None:
        limits["air_capacity"] = 1.0 / _capacity(flow, state)
    text = (f"Plate-fin heat sink: {result.name} ({result.source}); h = {h:.3g} W/(m^2 K) +/-{100 * result.uncertainty:.0f} % "
            f"on {A_fin + A_base:.3g} m^2, fin efficiency {eta:.3f}.")
    film = convective(h_tot * (eta * A_fin + A_base))
    spread = spreading(film)
    if source is None:
        base = "The base is at one temperature (no spreading resistance from a small heat source)."
    else:
        (across, along), sizes = source[2], f"{1e3 * source[0]:.4g} x {1e3 * source[1]:.4g} mm"
        where = "in the middle of the base" if across == 0.0 and along == 0.0 else (
            f"its middle {1e3 * across:.4g} mm across the fins and {1e3 * along:.4g} mm along them from the middle of the base")
        base = (f"The heat enters the base over {sizes}, {where}: {spread:.3g} K/W of the resistance is the spreading in the base plate "
                "(Fourier series after Yovanovich, Muzychka & Culham 1999, the fins taken as an even film on the plate). The base "
                "temperature is the mean over the heat source; its middle is hotter.")
    assumptions = [
        Assumption(text=text, source="engine", topic="physics"),
        Assumption(text=base + ((around or " All air passes between the fins: no duct larger than the fins is given.") if flow is not None
                                else " The fins stand vertical in still air with nothing blocking the ends."),
                   source="engine", topic="physics"),
        Assumption(text=(f"Radiation is included with emissivity {emissivity:g}; neighbouring fins see each other."
                         if emissivity is not None else "Radiation is left out, which makes the estimate hotter than reality."),
                   source="engine", topic="physics"),
    ]
    return HeatSinkEstimate(
        resistance=R_base + film + spread, film_coefficient=h, fin_efficiency=eta,
        base_temperature=Tb, power=None, regime=regime, spacing=b, wetted_area=A_fin + A_base,
        uncertainty=result.uncertainty, correlation=result, radiation_coefficient=h_rad, limits=limits,
        spreading_resistance=spread, flags=tuple(flags), assumptions=tuple(assumptions), **extra,
    )


# ------------------------------------------------------------------ fan against a system
@dataclass(frozen=True)
class OperatingPoint:
    """Where a fan curve meets a system curve."""

    flow_rate: float  # m^3/s
    pressure: float  # Pa
    air_power: float  # W, flow times pressure
    flags: tuple[str, ...] = ()


def _as_curve(curve: Curve | Sequence[tuple[float, float]], what: str) -> tuple[Curve, float | None]:
    if callable(curve):
        return curve, None
    pts = np.asarray(curve, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2 or not np.isfinite(pts).all():
        raise InputError(f"the {what} curve must be a function or at least two (flow, pressure) points", code="bad_value")
    if (np.diff(pts[:, 0]) <= 0.0).any() or pts[0, 0] < 0.0:
        raise InputError(f"the {what} curve's flows must be increasing and not negative", code="bad_value")
    spline = PchipInterpolator(pts[:, 0], pts[:, 1])
    first, last = pts[0, 0], pts[-1, 0]
    return (lambda q: float(spline(min(max(q, first), last)))), float(last)


def system_curve(coefficient: float, exponent: float = 2.0) -> Curve:
    """The usual system impedance dp = K Q^n: n = 2 for turbulent losses, towards 1 for laminar flow."""
    if coefficient < 0.0 or not 1.0 <= exponent <= 2.0:
        raise InputError("the coefficient must not be negative and the exponent must be between 1 and 2", code="bad_value")
    return lambda q: coefficient * q**exponent


def fan_operating_point(
    fan_curve: Curve | Sequence[tuple[float, float]], system: Curve | Sequence[tuple[float, float]], *,
    max_flow: float | None = None,
) -> OperatingPoint:
    """Flow [m^3/s] and pressure [Pa] at which a fan drives a system.

    Curves are functions of flow or (flow, pressure) points, joined by a shape-preserving cubic. Where they
    cross more than once (a fan with a stall dip) the stable crossing at the highest flow is returned, with a flag.
    A second flag says so when the system curve falls with rising flow between the crossings: the cause can then be
    the system and not the fan (``fin_channel_friction`` of very short fins does that between Re 2300 and 4000).
    However often they cross, a flag says so when the system curve falls with rising flow at the point that is
    returned (from one step of the search below it, or to one step above it): the point is then found on a curve that
    no real resistance has.
    ``max_flow`` bounds the search and is needed only when both curves are functions.
    """
    fan, fan_end = _as_curve(fan_curve, "fan")
    load, load_end = _as_curve(system, "system")
    ends = [e for e in (fan_end, load_end, max_flow) if e is not None]
    if not ends:
        raise InputError("max_flow is needed when both curves are functions", code="missing_value")
    grid = np.linspace(0.0, min(ends), FAN_SEARCH_POINTS)
    lost = np.array([load(q) for q in grid])
    gap = np.array([fan(q) for q in grid]) - lost
    # a stable crossing goes from "fan stronger" to "system stronger" as the flow rises
    stable = [i for i in range(len(grid) - 1) if gap[i] > 0.0 >= gap[i + 1]]
    crossings = int(np.count_nonzero(np.sign(gap[:-1]) * np.sign(gap[1:]) < 0)) + int(np.count_nonzero(gap[1:-1] == 0.0))
    if not stable:
        weak = gap[0] <= 0.0
        raise InputError(
            "the fan and system curves do not cross in the given range", code="no_operating_point",
            hint="the fan is weaker than the system at every flow" if weak else
            "the fan is still stronger at the end of its curve; extend the fan curve to zero pressure",
        )
    i = stable[-1]
    q = brentq(lambda x: fan(x) - load(x), grid[i], grid[i + 1], xtol=1e-15, rtol=1e-12)
    flags = []
    if crossings > 1:
        flags.append("the curves cross more than once: the fan can settle at a lower flow (stall)")
        crossed = np.flatnonzero(np.sign(gap[:-1]) * np.sign(gap[1:]) <= 0)  # the steps of the grid with a crossing
        falls = crossed[0] + np.flatnonzero(np.diff(lost[crossed[0]:crossed[-1] + 2]) < 0.0)
        if len(falls):  # a real resistance loses more pressure at a higher flow
            flags.append(f"between the crossings the system loses less pressure as the flow rises ({grid[falls[0]]:.4g} to {grid[falls[-1] + 1]:.4g} m^3/s): "
                         "the curves can cross more than once because of that, without a stall of the fan")
    step = grid[1] - grid[0]
    p = load(q)
    if p < load(max(q - step, 0.0)) or load(min(q + step, grid[-1])) < p:  # whatever the number of crossings
        flags.append("the system loses less pressure as the flow rises at this point: a real resistance loses more at a higher flow, "
                     "so the system curve is not reliable here, and neither is the point found on it")
    if fan(min(q + step, grid[-1])) > fan(max(q - step, 0.0)):
        flags.append("the fan curve rises with flow here: the operating point is in the fan's unstable (stall) region")
    return OperatingPoint(float(q), float(p), float(q * p), tuple(flags))
