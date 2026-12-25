"""Plate-fin heat sinks and fans: thermal resistance, pressure drop and the fan operating point.

A heat sink is a flat base with straight parallel fins. Air runs along the fins and only between them (ducted,
no bypass). In natural convection the fins stand vertical. All numbers are SI.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from fea.cooling import correlations as corr
from fea.cooling.fluids import STANDARD_PRESSURE, FluidState, air
from fea.core.errors import InputError
from fea.core.results import Assumption
from fea.core.units import Conductivity, Length

#: Flow contraction and expansion losses at the fin entrance and exit: K_c = 0.42 (1 - s^2), K_e = (1 - s^2)^2.
CONTRACTION_COEFFICIENT = 0.42
#: Base temperatures above air that a power-driven search may reach before it gives up, K.
MAX_TEMPERATURE_RISE = 2000.0
#: Points used to look for crossings of the fan and system curves.
FAN_SEARCH_POINTS = 2001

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

    resistance: float  # K/W, convection + radiation + base conduction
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
    flow_rate: float | None = None  # m^3/s
    reynolds: float | None = None  # on the hydraulic diameter
    pressure_drop: float | None = None  # Pa
    air_temperature_rise: float | None = None  # K, when the power is known
    optimum_spacing: float | None = None  # m, natural convection only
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
    the friction then falls across the range.
    """
    low, high = corr.LAMINAR_DUCT_LIMIT, corr.TURBULENT_DUCT_LIMIT
    if reynolds <= low:
        return corr.channel_apparent_friction(reynolds, diameter_over_length, aspect)
    if reynolds >= high:
        return corr.petukhov_friction(reynolds) / 4.0
    share = (reynolds - low) / (high - low)
    laminar = corr.channel_apparent_friction(low, diameter_over_length, aspect) * low**2
    turbulent = corr.petukhov_friction(high) / 4.0 * high**2
    return ((1.0 - share) * laminar + share * turbulent) / reynolds**2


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
) -> HeatSinkEstimate:
    """Thermal resistance (and pressure drop) of a plate-fin heat sink.

    Give at most one of ``flow_rate`` [m^3/s], ``approach_velocity`` (duct as wide and tall as the fins) and
    ``channel_velocity`` (between the fins) for a fan; give none for natural convection with vertical fins.
    Natural convection needs ``base_temperature`` or ``power``. ``emissivity`` adds radiation (natural or forced).
    ``fluid`` fixes the properties; otherwise air at the mean of base and entering air temperature.

    ``limits`` holds resistances to compare against: ``perfect_fins`` (efficiency 1, a lower bound),
    ``exact_convective_tip`` (the full straight-fin formula in place of the efficiency), ``bare_base`` (same film
    coefficient, no fins, an upper bound) and, with a fan, ``air_capacity`` 1/(m c_p) (another lower bound).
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

    def at(Tb: float) -> HeatSinkEstimate:
        return _estimate_at(sink, Tb, flow, air_temperature, pressure, emissivity,
                            air_temperature if surroundings_temperature is None else surroundings_temperature,
                            gravity, fluid, tip)

    if power is None:
        Tb = air_temperature if base_temperature is None else float(base_temperature)
        result = at(Tb)
        P = (Tb - air_temperature) / result.resistance if base_temperature is not None else None
    else:
        P = float(power)
        if not (math.isfinite(P) and P > 0.0):
            raise InputError("power must be a positive number", code="bad_value")

        def excess(rise: float) -> float:
            return rise - P * at(air_temperature + rise).resistance

        high = 10.0
        while excess(high) < 0.0:
            high *= 2.0
            if high > MAX_TEMPERATURE_RISE:
                raise InputError(f"{P:g} W heats this heat sink more than {MAX_TEMPERATURE_RISE:g} K above the air",
                                 code="no_solution", hint="check the power and the dimensions")
        Tb = air_temperature + brentq(excess, 1e-6, high, xtol=1e-9)
        result = at(Tb)
    rise = None if P is None or flow is None else P / _capacity(flow, fluid or air(air_temperature, pressure))
    return HeatSinkEstimate(**{**result.__dict__, "base_temperature": Tb if (P is not None) else None, "power": P,
                               "air_temperature_rise": rise})


def _capacity(flow: float, fluid: FluidState) -> float:
    return flow * fluid.density * fluid.specific_heat


def _estimate_at(sink: PlateFinHeatSink, Tb: float, flow: float | None, Ta: float, pressure: float,
                 emissivity: float | None, Ts: float, gravity: float, fluid: FluidState | None, tip: Tip) -> HeatSinkEstimate:
    b, H, L, N = sink.spacing, sink.fin_height, sink.length, sink.fin_count
    state = fluid or air(0.5 * (Tb + Ta), pressure)
    Hc = H + sink.fin_thickness / 2.0 if tip == "corrected" else H
    A_fin, A_base = 2.0 * N * Hc * L, (N - 1) * b * L
    flags: list[str] = list(state.flags)
    extra: dict = {}
    capacity = None
    if flow is not None:
        V = flow / sink.flow_area
        Dh = 2.0 * b * H / (b + H)
        Re = corr.reynolds(V, Dh, state)
        if Re <= corr.LAMINAR_DUCT_LIMIT:
            result = corr.fin_channel_forced(corr.reynolds(V, b, state) * b / L, state.prandtl)
            h = result.nusselt * state.conductivity / b
        else:
            result = corr.duct(Re, state.prandtl, diameter_over_length=Dh / L, aspect=min(b, H) / max(b, H))
            h = result.nusselt * state.conductivity / Dh
            capacity = _capacity(flow, state)
        extra = {"channel_velocity": V, "flow_rate": flow, "reynolds": Re,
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

    limits = {
        "perfect_fins": R_base + convective(h_tot * (A_fin + A_base)),
        "exact_convective_tip": R_base + convective(N * _exact_fin_conductance(h_tot, sink) + h_tot * A_base),
        "bare_base": R_base + convective(h_tot * sink.base_width * L),
    }
    if flow is not None:
        limits["air_capacity"] = 1.0 / _capacity(flow, state)
    text = (f"Plate-fin heat sink: {result.name} ({result.source}); h = {h:.3g} W/(m^2 K) +/-{100 * result.uncertainty:.0f} % "
            f"on {A_fin + A_base:.3g} m^2, fin efficiency {eta:.3f}.")
    assumptions = [
        Assumption(text=text, source="engine", topic="physics"),
        Assumption(text="The base is at one temperature (no spreading resistance from a small heat source)."
                        + (" All air passes between the fins; bypass around them is not modelled." if flow is not None
                           else " The fins stand vertical in still air with nothing blocking the ends."),
                   source="engine", topic="physics"),
        Assumption(text=(f"Radiation is included with emissivity {emissivity:g}; neighbouring fins see each other."
                         if emissivity is not None else "Radiation is left out, which makes the estimate hotter than reality."),
                   source="engine", topic="physics"),
    ]
    return HeatSinkEstimate(
        resistance=R_base + convective(h_tot * (eta * A_fin + A_base)), film_coefficient=h, fin_efficiency=eta,
        base_temperature=Tb, power=None, regime=regime, spacing=b, wetted_area=A_fin + A_base,
        uncertainty=result.uncertainty, correlation=result, radiation_coefficient=h_rad, limits=limits,
        flags=tuple(flags), assumptions=tuple(assumptions), **extra,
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
    ``max_flow`` bounds the search and is needed only when both curves are functions.
    """
    fan, fan_end = _as_curve(fan_curve, "fan")
    load, load_end = _as_curve(system, "system")
    ends = [e for e in (fan_end, load_end, max_flow) if e is not None]
    if not ends:
        raise InputError("max_flow is needed when both curves are functions", code="missing_value")
    grid = np.linspace(0.0, min(ends), FAN_SEARCH_POINTS)
    gap = np.array([fan(q) - load(q) for q in grid])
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
    step = grid[1] - grid[0]
    if fan(min(q + step, grid[-1])) > fan(max(q - step, 0.0)):
        flags.append("the fan curve rises with flow here: the operating point is in the fan's unstable (stall) region")
    p = load(q)
    return OperatingPoint(float(q), float(p), float(q * p), tuple(flags))
