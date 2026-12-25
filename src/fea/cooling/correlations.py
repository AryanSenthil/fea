"""Published heat-transfer correlations, each a small function of dimensionless groups.

Every function returns a ``Correlation``: the Nusselt number, where it comes from, a typical relative uncertainty
and flags. Outside its published range a correlation still returns its value, with a flag; it never raises for
that. ``uncertainty_basis`` says whether the uncertainty was stated by a source or is this module's judgement.

Default uncertainties are suggestions for the owner to review (``UNCERTAINTY``).
Short citations: "Incropera" is Incropera, DeWitt, Bergman & Lavine, Fundamentals of Heat and Mass Transfer.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Literal

from fea.cooling.fluids import FluidState
from fea.core.errors import InputError

STEFAN_BOLTZMANN = 5.670374419e-8  # W/(m^2 K^4)

#: Typical relative uncertainty per correlation and where the number comes from.
UNCERTAINTY: dict[str, tuple[float, str]] = {
    "vertical_plate_laminar": (0.10, "judgement; Churchill-Chu fits laminar data sets within 5-14 % rms (Jaffer 2023)"),
    "vertical_plate_turbulent": (0.17, "Churchill-Chu against Cheesewright's turbulent data, 16 % rms (Jaffer 2023)"),
    "horizontal_up": (0.15, "judgement; spread between published forms is about 14 %"),
    "horizontal_up_low_ra": (0.10, "judgement; source states 5.4 % rms over four data sets"),
    "horizontal_down": (0.30, "judgement; published forms for this face differ by about 30 %"),
    "inclined_plate": (0.25, "judgement"),
    "vertical_cylinder": (0.15, "judgement"),
    "horizontal_cylinder": (0.15, "judgement"),
    "sphere_natural": (0.15, "judgement"),
    "vertical_channel": (0.15, "judgement"),
    "air_layer": (0.15, "judgement"),
    "flat_plate_laminar": (0.10, "judgement; exact for a smooth plate in uniform flow"),
    "flat_plate_turbulent": (0.20, "judgement; the transition point adds more"),
    "duct_laminar": (0.10, "judgement; the fully developed values are exact"),
    "duct_transition": (0.35, "judgement; flow in this range is unsteady"),
    "duct_turbulent": (0.15, "judgement; smooth ducts"),
    "fin_channel_forced": (0.10, "judgement; source states 2.1 % rms against its own data"),
    "cylinder_crossflow": (0.20, "source guidance: accurate to about 20 %"),
    "sphere_forced": (0.30, "judgement"),
    "jet": (0.20, "judgement; nozzle shape alone can change it by more"),
    "mixed": (0.25, "judgement"),
}

CRITICAL_REYNOLDS_PLATE = 5.0e5
LAMINAR_DUCT_LIMIT = 2300.0
TURBULENT_DUCT_LIMIT = 4000.0
FIN_CHANNEL_MAX_REYNOLDS = 175.0  # channel Reynolds number Re*, top of the published range
#: Regimes that do not meet exactly are blended over this many decades either side of the switch point.
REGIME_BLEND_DECADES = 0.25
VERTICAL_LAMINAR_LIMIT = 1.0e9  # Rayleigh number


@dataclass(frozen=True)
class Correlation:
    """A Nusselt number with its evidence. ``length_basis`` names the length it is built on."""

    nusselt: float
    name: str
    source: str
    regime: str
    uncertainty: float
    uncertainty_basis: str
    length_basis: str = ""
    inputs: dict[str, float] = field(default_factory=dict)
    flags: tuple[str, ...] = ()
    validity: dict[str, tuple[float, float]] = field(default_factory=dict)  # published range of each input

    @property
    def in_range(self) -> bool:
        return not self.flags


class _Flags(list[str]):
    """Cautions collected while a correlation is evaluated, with the ranges that were checked."""

    def __init__(self) -> None:
        super().__init__()
        self.validity: dict[str, tuple[float, float]] = {}


def _make(value: float, key: str, name: str, source: str, regime: str, length: str,
          inputs: dict[str, float], flags: _Flags) -> Correlation:
    u, basis = UNCERTAINTY[key]
    return Correlation(float(value), name, source, regime, u, basis, length, inputs, tuple(flags), dict(flags.validity))


def _range(name: str, value: float, low: float, high: float, flags: _Flags) -> None:
    flags.validity[name] = (low, high)
    if not low <= value <= high:
        flags.append(f"{name} = {value:.3g} is outside the correlation's range {low:.3g} to {high:.3g}")


def _need(name: str, value: float, *, zero: bool = False) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0.0 or (value == 0.0 and not zero):
        raise InputError(f"{name} must be {'zero or ' if zero else ''}a positive number, got {value}", code="bad_value")
    return value


def _blend(x: float, switch: float, low: float, high: float) -> float:
    """``low`` below the switch point, ``high`` above it, linear in log10(x) across the blend band."""
    if x <= 0.0:
        return low
    w = (math.log10(x / switch) / REGIME_BLEND_DECADES + 1.0) / 2.0
    w = min(1.0, max(0.0, w))
    return (1.0 - w) * low + w * high


# ------------------------------------------------------------------ dimensionless groups
def reynolds(velocity: float, length: float, fluid: FluidState) -> float:
    return abs(velocity) * length / fluid.nu


def grashof(delta_t: float, length: float, fluid: FluidState, gravity: float = 9.80665) -> float:
    return gravity * fluid.expansion * abs(delta_t) * length**3 / fluid.nu**2


def rayleigh(delta_t: float, length: float, fluid: FluidState, gravity: float = 9.80665) -> float:
    return grashof(delta_t, length, fluid, gravity) * fluid.prandtl


# ------------------------------------------------------------------ natural convection, open surfaces
def vertical_plate(Ra: float, Pr: float) -> Correlation:
    """Average Nu over a vertical isothermal plate of height L (Churchill & Chu 1975, all Ra up to 1e12)."""
    Ra, Pr, flags = _need("Ra", Ra, zero=True), _need("Pr", Pr), _Flags()
    _range("Ra", Ra, 0.1, 1e12, flags)
    nu = (0.825 + 0.387 * Ra ** (1 / 6) / (1 + (0.492 / Pr) ** (9 / 16)) ** (8 / 27)) ** 2
    laminar = Ra <= VERTICAL_LAMINAR_LIMIT
    return _make(nu, f"vertical_plate_{'laminar' if laminar else 'turbulent'}", "vertical plate, Churchill-Chu",
                 "Churchill & Chu, IJHMT 18:1323 (1975); Incropera eq. 9.26",
                 "laminar" if laminar else "turbulent", "height", {"Ra": Ra, "Pr": Pr}, flags)


def vertical_plate_laminar(Ra: float, Pr: float) -> Correlation:
    """Churchill & Chu's laminar form, slightly better than the all-Ra form below Ra = 1e9."""
    Ra, Pr, flags = _need("Ra", Ra, zero=True), _need("Pr", Pr), _Flags()
    _range("Ra", Ra, 0.0, 1e9, flags)
    nu = 0.68 + 0.670 * Ra**0.25 / (1 + (0.492 / Pr) ** (9 / 16)) ** (4 / 9)
    return _make(nu, "vertical_plate_laminar", "vertical plate, Churchill-Chu laminar",
                 "Churchill & Chu, IJHMT 18:1323 (1975); Incropera eq. 9.27", "laminar", "height",
                 {"Ra": Ra, "Pr": Pr}, flags)


def horizontal_plate_up(Ra: float, Pr: float = 0.71) -> Correlation:
    """Hot plate facing up, or cold plate facing down; L = area / perimeter.

    0.54 Ra^(1/4) from 1e4 to 1e7, 0.15 Ra^(1/3) to 1e11 (Lloyd & Moran 1974; McAdams), and below 1e4
    Jaffer's (0.642 + 0.370 Ra^(1/6))^2. The published pieces step by 3 % and 6 % where they meet, so they
    are blended over +/- ``REGIME_BLEND_DECADES``.
    """
    Ra, Pr, flags = _need("Ra", Ra, zero=True), _need("Pr", Pr), _Flags()
    _range("Ra", Ra, 1.0, 1e11, flags)
    _range("Pr", Pr, 0.7 - 0.02, math.inf, flags)
    low = (0.642 + 0.370 * Ra ** (1 / 6)) ** 2
    mid = 0.54 * Ra**0.25
    high = 0.15 * Ra ** (1 / 3)
    nu = _blend(Ra, 1e4, low, mid) if Ra < 1e5 else _blend(Ra, 1e7, mid, high)
    key = "horizontal_up_low_ra" if Ra < 1e4 else "horizontal_up"
    source = ("Jaffer, Thermo 3:148 (2023), upward plate" if Ra < 1e4 else
              "Lloyd & Moran, J. Heat Transfer 96:443 (1974); Incropera eqs. 9.30-9.31")
    return _make(nu, key, "horizontal plate, hot face up", source,
                 "laminar" if Ra < 1e7 else "turbulent", "area/perimeter", {"Ra": Ra, "Pr": Pr}, flags)


def horizontal_plate_down(Ra: float, Pr: float = 0.71, *, form: Literal["0.52Ra^0.2", "0.27Ra^0.25"] = "0.52Ra^0.2",
                          ) -> Correlation:
    """Hot plate facing down, or cold plate facing up; L = area / perimeter.

    Default 0.52 Ra^(1/5), 1e4 to 1e9 (Incropera 7th ed.). The older 0.27 Ra^(1/4), 1e5 to 1e10 (McAdams;
    Incropera 6th ed.) is kept for comparison: the two differ by up to about 30 %.
    """
    Ra, Pr, flags = _need("Ra", Ra, zero=True), _need("Pr", Pr), _Flags()
    _range("Pr", Pr, 0.7 - 0.02, math.inf, flags)
    if form == "0.52Ra^0.2":
        _range("Ra", Ra, 1e4, 1e9, flags)
        nu, source = 0.52 * Ra**0.2, "Incropera 7th ed., eq. 9.32"
    elif form == "0.27Ra^0.25":
        _range("Ra", Ra, 1e5, 1e10, flags)
        nu, source = 0.27 * Ra**0.25, "McAdams, Heat Transmission (1954); Incropera 6th ed., eq. 9.32"
    else:
        raise InputError(f"unknown form '{form}'", code="bad_value", hint="use '0.52Ra^0.2' or '0.27Ra^0.25'")
    return _make(nu, "horizontal_down", "horizontal plate, hot face down", source, "laminar",
                 "area/perimeter", {"Ra": Ra, "Pr": Pr}, flags)


def vertical_cylinder(Ra: float, Pr: float, length_over_diameter: float) -> Correlation:
    """Vertical cylinder of height L: the vertical-plate value times Popiel's curvature factor.

    Factor 1 + B [32^0.5 Gr^(-1/4) L/D]^C with B and C functions of Pr; it tends to 1 for a thick cylinder.
    """
    Ra, Pr, flags = _need("Ra", Ra), _need("Pr", Pr), _Flags()
    ratio = _need("length_over_diameter", length_over_diameter)
    _range("Pr", Pr, 0.01, 100.0, flags)
    _range("Ra", Ra, 0.1, 1e9, flags)
    B = 0.0571322 + 0.20305 * Pr**-0.43
    C = 0.9165 - 0.0043 * Pr**0.5 + 0.01333 * math.log(Pr) + 0.0004809 / Pr
    factor = 1.0 + B * (math.sqrt(32.0) * (Ra / Pr) ** -0.25 * ratio) ** C
    return _make(vertical_plate(Ra, Pr).nusselt * factor, "vertical_cylinder", "vertical cylinder",
                 "Churchill-Chu plate with the slender-cylinder factor of Popiel, Wojtkowiak & Bober, ETFS 32:607 (2007)",
                 "laminar" if Ra <= 1e9 else "turbulent", "height",
                 {"Ra": Ra, "Pr": Pr, "L/D": ratio, "curvature_factor": factor}, flags)


def horizontal_cylinder(Ra: float, Pr: float) -> Correlation:
    """Long horizontal cylinder, L = diameter (Churchill & Chu 1975, Ra up to 1e12)."""
    Ra, Pr, flags = _need("Ra", Ra, zero=True), _need("Pr", Pr), _Flags()
    _range("Ra", Ra, 1e-5, 1e12, flags)
    nu = (0.60 + 0.387 * Ra ** (1 / 6) / (1 + (0.559 / Pr) ** (9 / 16)) ** (8 / 27)) ** 2
    return _make(nu, "horizontal_cylinder", "horizontal cylinder, Churchill-Chu",
                 "Churchill & Chu, IJHMT 18:1049 (1975); Incropera sec. 9.6",
                 "laminar" if Ra <= 1e9 else "turbulent", "diameter", {"Ra": Ra, "Pr": Pr}, flags)


def sphere_natural(Ra: float, Pr: float) -> Correlation:
    """Sphere, L = diameter (Churchill 1983)."""
    Ra, Pr, flags = _need("Ra", Ra, zero=True), _need("Pr", Pr), _Flags()
    _range("Ra", Ra, 0.0, 1e11, flags)
    _range("Pr", Pr, 0.7 - 0.02, math.inf, flags)
    nu = 2 + 0.589 * Ra**0.25 / (1 + (0.469 / Pr) ** (9 / 16)) ** (4 / 9)
    return _make(nu, "sphere_natural", "sphere, Churchill", "Churchill (1983); Incropera sec. 9.6", "laminar",
                 "diameter", {"Ra": Ra, "Pr": Pr}, flags)


# ------------------------------------------------------------------ natural convection, fin channels
def vertical_channel(Ra_s: float, spacing_over_length: float, *, heated_walls: Literal[1, 2] = 2) -> Correlation:
    """Open vertical channel between isothermal plates, L = spacing S (Bar-Cohen & Rohsenow 1984).

    ``Ra_s`` uses S and the difference between the wall and the entering air; h is based on that same difference.
    ``heated_walls=1`` is one wall insulated; the inputs of the answer then say so.
    """
    Ra_s, r = _need("Ra_s", Ra_s), _need("spacing_over_length", spacing_over_length)
    if heated_walls not in (1, 2):
        raise InputError("heated_walls must be 1 or 2", code="bad_value")
    flags = _Flags()
    El = Ra_s * r
    _range("Ra_S S/L", El, 0.1, 1e5, flags)
    C1, C2 = (576.0, 2.87) if heated_walls == 2 else (144.0, 2.87)
    nu = (C1 / El**2 + C2 / math.sqrt(El)) ** -0.5
    one_wall = {"heated walls": 1.0} if heated_walls == 1 else {}
    return _make(nu, "vertical_channel", "vertical parallel-plate channel, Bar-Cohen & Rohsenow",
                 "Bar-Cohen & Rohsenow, J. Heat Transfer 106:116 (1984); Incropera eq. 9.45, Table 9.3",
                 "natural", "plate spacing", {"Ra_S": Ra_s, "S/L": r, "Ra_S S/L": El, **one_wall}, flags)


def vertical_channel_elenbaas(Ra_s: float, spacing_over_length: float) -> Correlation:
    """Elenbaas's (1942) original fit for two isothermal plates in air; used as a cross-check."""
    Ra_s, r = _need("Ra_s", Ra_s), _need("spacing_over_length", spacing_over_length)
    flags = _Flags()
    El = Ra_s * r
    _range("Ra_S S/L", El, 0.1, 1e5, flags)
    nu = El / 24.0 * (-math.expm1(-35.0 / El)) ** 0.75
    return _make(nu, "vertical_channel", "vertical parallel-plate channel, Elenbaas",
                 "Elenbaas, Physica 9:1 (1942); Incropera eq. 9.36", "natural", "plate spacing",
                 {"Ra_S": Ra_s, "S/L": r, "Ra_S S/L": El}, flags)


def optimum_spacing_natural(Ra_l: float, length: float) -> float:
    """Spacing of vertical isothermal fins that moves the most heat from a base of fixed width.

    S = 2.714 L / Ra_L^(1/4) (Bar-Cohen & Rohsenow 1984); there Nu_S = 1.31. Fin thickness is neglected.
    """
    return 2.714 * _need("length", length) * _need("Ra_l", Ra_l) ** -0.25


# ------------------------------------------------------------------ natural convection, enclosed air layers
def air_layer(Ra: float, Pr: float = 0.71, *, tilt_deg: float = 90.0, height_over_gap: float = 20.0) -> Correlation:
    """Closed flat layer of gas between a hot and a cold plate; L = gap, Ra on the hot-cold difference.

    ``tilt_deg``: 0 is horizontal heated from below, 90 vertical, 180 horizontal heated from above.
    0-60 deg: Hollands et al. (1976). 90 deg: ElSherbiny et al. (1982). Between them: linear in the angle.
    Above 90 deg: 1 + (Nu_90 - 1) sin(tilt) (Arnold et al.). Nu = 1 is pure conduction.
    """
    Ra, Pr, flags = _need("Ra", Ra, zero=True), _need("Pr", Pr), _Flags()
    A = _need("height_over_gap", height_over_gap)
    if not 0.0 <= tilt_deg <= 180.0:
        raise InputError("tilt_deg must be between 0 and 180", code="bad_value")
    _range("Pr", Pr, 0.65, 0.8, flags)

    def hollands(tau_deg: float) -> float:
        tau = math.radians(tau_deg)
        Rc = Ra * math.cos(tau)
        if Rc <= 0.0:
            return 1.0
        first = max(0.0, 1 - 1708 / Rc) * (1 - 1708 * math.sin(1.8 * tau) ** 1.6 / Rc)
        return 1 + 1.44 * first + max(0.0, (Rc / 5830) ** (1 / 3) - 1)

    def vertical() -> float:
        if Ra == 0.0:
            return 1.0
        nu1 = 0.0605 * Ra ** (1 / 3)
        nu2 = (1 + (0.104 * Ra**0.293 / (1 + (6310 / Ra) ** 1.36)) ** 3) ** (1 / 3)
        return max(1.0, nu1, nu2, 0.242 * (Ra / A) ** 0.272)

    if tilt_deg < 90.0:
        _range("Ra", Ra, 0.0, 1e5 if tilt_deg > 0 else 1e8, flags)
        _range("height/gap", A, 12.0, math.inf, flags)
    if tilt_deg > 60.0:
        _range("height/gap", A, 5.0, 110.0, flags)
        _range("Ra", Ra, 0.0, 2e7, flags)
    if tilt_deg <= 60.0:
        nu, src = hollands(tilt_deg), "Hollands et al., J. Heat Transfer 98:189 (1976); Incropera sec. 9.8"
    elif tilt_deg <= 90.0:
        w = (tilt_deg - 60.0) / 30.0
        nu = (1 - w) * hollands(60.0) + w * vertical()
        src = "ElSherbiny, Raithby & Hollands, J. Heat Transfer 104:96 (1982)"
        if tilt_deg < 90.0:
            src += ", interpolated to Hollands et al. (1976) at 60 deg"
    else:
        nu = 1 + (vertical() - 1) * math.sin(math.radians(tilt_deg))
        src = "Arnold et al. sine rule on ElSherbiny et al. (1982)"
    return _make(nu, "air_layer", "enclosed air layer", src, "conduction" if nu <= 1.0 else "natural", "gap",
                 {"Ra": Ra, "Pr": Pr, "tilt_deg": tilt_deg, "H/L": A}, flags)


# ------------------------------------------------------------------ forced convection, external
def flat_plate(Re: float, Pr: float, *, critical_reynolds: float = CRITICAL_REYNOLDS_PLATE, tripped: bool = False,
               unheated_fraction: float = 0.0) -> Correlation:
    """Average Nu over a flat plate of length L in parallel flow, isothermal.

    Laminar 0.664 Re^(1/2) Pr^(1/3); beyond ``critical_reynolds`` the mixed form (0.037 Re^(4/5) - A) Pr^(1/3)
    with A chosen so the two meet; ``tripped`` makes the layer turbulent from the leading edge.
    ``unheated_fraction`` = x0 / L is an unheated length before heating starts; Nu then averages the heated part only.
    """
    Re, Pr, flags = _need("Re", Re, zero=True), _need("Pr", Pr), _Flags()
    xi, Rc = _need("unheated_fraction", unheated_fraction, zero=True), _need("critical_reynolds", critical_reynolds)
    if xi >= 1.0:
        raise InputError("unheated_fraction must be below 1", code="bad_value")
    laminar = Re <= Rc and not tripped
    if laminar:
        _range("Pr", Pr, 0.6, math.inf, flags)
        nu, regime = 0.664 * math.sqrt(Re) * Pr ** (1 / 3), "laminar"
    else:
        _range("Pr", Pr, 0.6, 60.0, flags)
        _range("Re", Re, 5e5 if tripped else 0.0, 1e8, flags)
        A = 0.0 if tripped else 0.037 * Rc**0.8 - 0.664 * math.sqrt(Rc)
        nu, regime = (0.037 * Re**0.8 - A) * Pr ** (1 / 3), "turbulent" if tripped else "mixed laminar-turbulent"
    if xi > 0.0:
        p = 2.0 if laminar else 8.0
        nu *= (1 - xi ** ((p + 1) / (p + 2))) ** (p / (p + 1)) / (1 - xi)
        if regime.startswith("mixed"):
            flags.append("the unheated-length factor for a fully turbulent layer was applied to a mixed layer")
    return _make(nu, "flat_plate_laminar" if laminar else "flat_plate_turbulent", f"flat plate, {regime}",
                 "Incropera sec. 7.2" + (", unheated starting length (Thomas 1977)" if xi else ""), regime, "length along the flow",
                 {"Re": Re, "Pr": Pr, "Re_critical": 0.0 if tripped else Rc, "x0/L": xi}, flags)


def cylinder_crossflow(Re: float, Pr: float) -> Correlation:
    """Long cylinder across the flow, L = diameter (Churchill & Bernstein 1977; film properties)."""
    Re, Pr, flags = _need("Re", Re, zero=True), _need("Pr", Pr), _Flags()
    _range("Re Pr", Re * Pr, 0.2, math.inf, flags)
    _range("Re", Re, 0.0, 1e7, flags)
    nu = 0.3 + 0.62 * math.sqrt(Re) * Pr ** (1 / 3) / (1 + (0.4 / Pr) ** (2 / 3)) ** 0.25 * (
        1 + (Re / 282000) ** (5 / 8)) ** 0.8
    return _make(nu, "cylinder_crossflow", "cylinder in cross flow, Churchill-Bernstein",
                 "Churchill & Bernstein, J. Heat Transfer 99:300 (1977); Incropera sec. 7.4", "forced", "diameter",
                 {"Re": Re, "Pr": Pr}, flags)


def cylinder_crossflow_hilpert(Re: float, Pr: float) -> Correlation:
    """Hilpert's power-law fit for a cylinder across the flow; used as a cross-check."""
    Re, Pr, flags = _need("Re", Re), _need("Pr", Pr), _Flags()
    _range("Re", Re, 0.4, 4e5, flags)
    _range("Pr", Pr, 0.7 - 0.02, math.inf, flags)
    table = ((4.0, 0.989, 0.330), (40.0, 0.911, 0.385), (4e3, 0.683, 0.466), (4e4, 0.193, 0.618), (math.inf, 0.027, 0.805))
    C, m = next((C, m) for top, C, m in table if Re <= top)
    return _make(C * Re**m * Pr ** (1 / 3), "cylinder_crossflow", "cylinder in cross flow, Hilpert",
                 "Hilpert (1933); Incropera sec. 7.4, Table 7.2", "forced", "diameter", {"Re": Re, "Pr": Pr}, flags)


def sphere_forced(Re: float, Pr: float, viscosity_ratio: float = 1.0) -> Correlation:
    """Sphere in a stream, L = diameter (Whitaker 1972; free-stream properties)."""
    Re, Pr, flags = _need("Re", Re, zero=True), _need("Pr", Pr), _Flags()
    _range("Re", Re, 3.5, 7.6e4, flags)
    _range("Pr", Pr, 0.7 - 0.02, 380.0, flags)
    nu = 2 + (0.4 * math.sqrt(Re) + 0.06 * Re ** (2 / 3)) * Pr**0.4 * viscosity_ratio**0.25
    return _make(nu, "sphere_forced", "sphere, Whitaker", "Whitaker, AIChE J. 18:361 (1972); Incropera sec. 7.5",
                 "forced", "diameter", {"Re": Re, "Pr": Pr}, flags)


def jet_round(Re: float, Pr: float, height_over_diameter: float, radius_over_diameter: float) -> Correlation:
    """Single round air jet on a flat target, averaged out to radius r; L = nozzle diameter (Martin 1977)."""
    Re, Pr, flags = _need("Re", Re), _need("Pr", Pr), _Flags()
    h, r = _need("height_over_diameter", height_over_diameter), _need("radius_over_diameter", radius_over_diameter)
    _range("Re", Re, 2000.0, 4e5, flags)
    _range("H/D", h, 2.0, 12.0, flags)
    _range("r/D", r, 2.5, 7.5, flags)
    G = (1 / r) * (1 - 1.1 / r) / (1 + 0.1 * (h - 6) / r)
    F = 2 * math.sqrt(Re) * math.sqrt(1 + 0.005 * Re**0.55)
    return _make(max(0.0, G * F * Pr**0.42), "jet", "round impinging jet, Martin",
                 "Martin, Advances in Heat Transfer 13:1 (1977); Incropera sec. 7.7", "forced", "nozzle diameter",
                 {"Re": Re, "Pr": Pr, "H/D": h, "r/D": r}, flags)


def jet_array(Re: float, Pr: float, height_over_diameter: float, open_fraction: float) -> Correlation:
    """Array of round jets on a flat target; ``open_fraction`` = nozzle area / target area (Martin 1977)."""
    Re, Pr, flags = _need("Re", Re), _need("Pr", Pr), _Flags()
    h, f = _need("height_over_diameter", height_over_diameter), _need("open_fraction", open_fraction)
    _range("Re", Re, 2000.0, 1e5, flags)
    _range("H/D", h, 2.0, 12.0, flags)
    _range("open fraction", f, 0.004, 0.04, flags)
    s = math.sqrt(f)
    K = (1 + (h / (0.6 / s)) ** 6) ** -0.05
    G = 2 * s * (1 - 2.2 * s) / (1 + 0.2 * (h - 6) * s)
    return _make(max(0.0, K * G * 0.5 * Re ** (2 / 3) * Pr**0.42), "jet", "round-jet array, Martin",
                 "Martin, Advances in Heat Transfer 13:1 (1977); Incropera sec. 7.7", "forced", "nozzle diameter",
                 {"Re": Re, "Pr": Pr, "H/D": h, "open_fraction": f}, flags)


# ------------------------------------------------------------------ forced convection, ducts
def _poly(alpha: float, lead: float, coeffs: tuple[float, ...]) -> float:
    return lead * (1 + sum(c * alpha ** (i + 1) for i, c in enumerate(coeffs)))


def duct_nusselt_developed(aspect: float | None, wall: Literal["temperature", "flux"] = "temperature") -> float:
    """Fully developed laminar Nu on the hydraulic diameter. ``aspect`` = short/long side; 0 parallel plates; None circular."""
    if wall not in ("temperature", "flux"):
        raise InputError("wall must be 'temperature' or 'flux'", code="bad_value")
    if aspect is None:
        return 3.66 if wall == "temperature" else 4.36
    if not 0.0 <= aspect <= 1.0:
        raise InputError("aspect is short side / long side, between 0 and 1", code="bad_value")
    if wall == "temperature":
        return _poly(aspect, 7.541, (-2.610, 4.970, -5.119, 2.702, -0.548))
    return _poly(aspect, 8.235, (-2.0421, 3.0853, -2.4765, 1.0578, -0.1861))


def duct_friction_developed(aspect: float | None) -> float:
    """Fanning f Re on the hydraulic diameter for fully developed laminar flow (Shah & London 1978)."""
    if aspect is None:
        return 16.0
    if not 0.0 <= aspect <= 1.0:
        raise InputError("aspect is short side / long side, between 0 and 1", code="bad_value")
    return _poly(aspect, 24.0, (-1.3553, 1.9467, -1.7012, 0.9564, -0.2537))


def petukhov_friction(Re: float) -> float:
    """Darcy friction factor of a smooth duct in turbulent flow, (0.790 ln Re - 1.64)^-2."""
    return (0.790 * math.log(Re) - 1.64) ** -2


def duct(Re: float, Pr: float, *, diameter_over_length: float = 0.0, aspect: float | None = None,
         wall: Literal["temperature", "flux"] = "temperature") -> Correlation:
    """Average Nu in a smooth duct, L = hydraulic diameter; h is on the wall minus mixed-mean air difference.

    Laminar (Re < 2300): Shah & London's fully developed value plus Hausen's thermal-entry term.
    Turbulent (Re > 4000): Gnielinski with the entry factor 1 + (D/L)^(2/3). In between: linear in Re.
    """
    Re, Pr, flags = _need("Re", Re), _need("Pr", Pr), _Flags()
    dl = _need("diameter_over_length", diameter_over_length, zero=True)

    def laminar(R: float) -> float:
        Gz = dl * R * Pr
        return duct_nusselt_developed(aspect, wall) + 0.0668 * Gz / (1 + 0.04 * Gz ** (2 / 3))

    def turbulent(R: float) -> float:
        f8 = petukhov_friction(R) / 8
        return f8 * (R - 1000) * Pr / (1 + 12.7 * math.sqrt(f8) * (Pr ** (2 / 3) - 1)) * (1 + dl ** (2 / 3))

    inputs = {"Re": Re, "Pr": Pr, "D/L": dl, **({} if aspect is None else {"aspect": aspect})}
    fd = "Shah & London, Laminar Flow Forced Convection in Ducts (1978); Hausen entry term, Incropera sec. 8.4"
    gn = "Gnielinski, Int. Chem. Eng. 16:359 (1976); Incropera sec. 8.5"
    if Re <= LAMINAR_DUCT_LIMIT:
        if dl > 0 and (aspect is not None or wall == "flux"):
            flags.append("Hausen's entry term is for a round tube at constant wall temperature; used here on the hydraulic diameter")
        return _make(laminar(Re), "duct_laminar", "duct, laminar", fd, "laminar", "hydraulic diameter", inputs, flags)
    _range("Pr", Pr, 0.5, 2000.0, flags)
    if Re < TURBULENT_DUCT_LIMIT:
        w = (Re - LAMINAR_DUCT_LIMIT) / (TURBULENT_DUCT_LIMIT - LAMINAR_DUCT_LIMIT)
        nu = (1 - w) * laminar(LAMINAR_DUCT_LIMIT) + w * turbulent(TURBULENT_DUCT_LIMIT)
        return _make(nu, "duct_transition", "duct, transition", "Gnielinski, IJHMT 63:134 (2013), linear between 2300 and 4000",
                     "transition", "hydraulic diameter", inputs, flags)
    _range("Re", Re, 3000.0, 5e6, flags)
    return _make(turbulent(Re), "duct_turbulent", "duct, turbulent, Gnielinski", gn, "turbulent", "hydraulic diameter", inputs, flags)


def fin_channel_forced(Re_star: float, Pr: float) -> Correlation:
    """Laminar developing flow between parallel fins, L = spacing b (Teertstra, Yovanovich & Culham).

    ``Re_star`` = (V b / nu)(b / L) with V the speed between the fins. h is on the wall minus *entering* air
    difference, so the warming of the air along the fins is already in it.
    """
    Re_star, Pr, flags = _need("Re*", Re_star), _need("Pr", Pr), _Flags()
    _range("Re*", Re_star, 0.1, FIN_CHANNEL_MAX_REYNOLDS, flags)
    root = math.sqrt(Re_star)
    developed = Re_star * Pr / 2
    developing = 0.664 * root * Pr ** (1 / 3) * math.sqrt(1 + 3.65 / root)
    nu = (developed**-3 + developing**-3) ** (-1 / 3)
    return _make(nu, "fin_channel_forced", "parallel-fin channel, Teertstra et al.",
                 "Teertstra, Yovanovich & Culham, IEEE Semi-Therm (1999) pp. 34-41; Simons, Electronics Cooling, Feb. 2003",
                 "laminar", "fin spacing", {"Re*": Re_star, "Pr": Pr, "Nu_developed": developed, "Nu_developing": developing}, flags)


def channel_apparent_friction(Re_dh: float, diameter_over_length: float, aspect: float) -> float:
    """Average Fanning friction factor of a laminar duct including its entry length (Muzychka & Yovanovich).

    Re f = [(3.44 / sqrt(L*))^2 + (f Re)^2]^(1/2), L* = L / (Dh Re).
    """
    Re = _need("Re_dh", Re_dh)
    L_star = 1.0 / (_need("diameter_over_length", diameter_over_length) * Re)
    return math.hypot(3.44 / math.sqrt(L_star), duct_friction_developed(aspect)) / Re


# ------------------------------------------------------------------ natural and forced together
def combine_mixed(forced: float, natural: float, direction: Literal["assisting", "transverse", "opposing"] = "assisting",
                  *, exponent: float = 3.0) -> float:
    """Churchill's rule Nu^n = Nu_F^n +/- Nu_N^n (Incropera sec. 9.9); minus only for opposing flow. Works on h too."""
    F, N = _need("forced", forced, zero=True), _need("natural", natural, zero=True)
    if direction not in ("assisting", "transverse", "opposing"):
        raise InputError(f"unknown direction '{direction}'", code="bad_value")
    sign = -1.0 if direction == "opposing" else 1.0
    return abs(F**exponent + sign * N**exponent) ** (1.0 / exponent)


# ------------------------------------------------------------------ radiation
def radiation_coefficient(emissivity: float, surface_temperature: float, surroundings_temperature: float) -> float:
    """h_r = eps sigma (Ts + Tsur)(Ts^2 + Tsur^2), W/(m^2 K), so that q = h_r (Ts - Tsur) exactly."""
    if not 0.0 <= emissivity <= 1.0:
        raise InputError("emissivity must be between 0 and 1", code="bad_value")
    Ts, Tw = _need("surface_temperature", surface_temperature), _need("surroundings_temperature", surroundings_temperature)
    return emissivity * STEFAN_BOLTZMANN * (Ts + Tw) * (Ts**2 + Tw**2)


def view_factor_parallel(a: float, b: float, gap: float) -> float:
    """View factor between equal, directly opposed a x b rectangles ``gap`` apart (Howell catalogue C-11)."""
    c = _need("gap", gap)
    X, Y = _need("a", a) / c, _need("b", b) / c
    sx, sy = math.sqrt(1 + X * X), math.sqrt(1 + Y * Y)
    total = (0.5 * math.log((1 + X * X) * (1 + Y * Y) / (1 + X * X + Y * Y)) + X * sy * math.atan(X / sy)
             + Y * sx * math.atan(Y / sx) - X * math.atan(X) - Y * math.atan(Y))
    return 2 * total / (math.pi * X * Y)


def view_factor_perpendicular(width: float, height: float, edge: float) -> float:
    """View factor from a ``width`` x ``edge`` rectangle to a perpendicular ``height`` x ``edge`` one sharing the edge (C-14)."""
    e = _need("edge", edge)
    W, H = _need("width", width) / e, _need("height", height) / e
    w2, h2 = W * W, H * H
    s = w2 + h2
    logs = (math.log((1 + w2) * (1 + h2) / (1 + s)) + w2 * math.log(w2 * (1 + s) / ((1 + w2) * s))
            + h2 * math.log(h2 * (1 + s) / ((1 + h2) * s)))
    return (W * math.atan(1 / W) + H * math.atan(1 / H) - math.sqrt(s) * math.atan(1 / math.sqrt(s)) + 0.25 * logs) / (math.pi * W)


def view_factor_fin_channel(spacing: float, height: float, length: float) -> float:
    """View factor from the inside of a U-shaped fin channel (base and two fins) to the surroundings.

    The channel is open at the top and at both ends. Exact for a channel of diffuse surfaces (Shabany 2008, eq. 3).
    """
    S, H, L = _need("spacing", spacing), _need("height", height), _need("length", length)
    base, fin = S * L, H * L
    from_base = view_factor_parallel(S, L, H) + 2 * view_factor_perpendicular(L, H, S)
    from_fin = view_factor_perpendicular(H, S, L) + 2 * view_factor_perpendicular(L, S, H)
    return (base * from_base + 2 * fin * from_fin) / (base + 2 * fin)


def box_opening_view_factor(size: tuple[float, float, float], open_sides: Collection[tuple[int, int]]) -> float:
    """Mean view factor from the closed sides of a rectangular box to its open sides, 0 to 1.

    A side is ``(axis, end)`` with end 0 or 1. The general form of ``view_factor_fin_channel``: two facing
    plates have four open sides, a fin channel three, a duct two.
    """
    sides = [(axis, end) for axis in range(3) for end in (0, 1)]
    opened = [s for s in sides if s in set(open_sides)]

    def area(side: tuple[int, int]) -> float:
        return math.prod(size) / size[side[0]]

    def between(k: tuple[int, int], m: tuple[int, int]) -> float:
        p, q = k[0], m[0]
        if p == q:
            a, b = (size[i] for i in range(3) if i != p)
            return view_factor_parallel(a, b, size[p])
        return view_factor_perpendicular(size[q], size[p], size[3 - p - q])

    closed_area = sum(area(s) for s in sides if s not in opened)
    if not opened or closed_area <= 0.0:
        return 0.0 if not opened else 1.0
    leaving = sum(area(k) * (1.0 - sum(between(k, m) for m in opened if m != k)) for k in opened)
    return min(1.0, max(0.0, leaving / closed_area))


def effective_emissivity(emissivity: float, view_factor: float) -> float:
    """Emissivity that gives the right radiation when a surface sees the surroundings with ``view_factor``.

    1 / ((1 - eps)/eps + 1/F): the rest of the view must be surfaces at the same temperature, such as the
    neighbouring fins. Apply it to the full wetted area with the surroundings' temperature.
    """
    if not 0.0 < emissivity <= 1.0 or not 0.0 < view_factor <= 1.0:
        raise InputError("emissivity and view_factor must be in (0, 1]", code="bad_value")
    return 1.0 / ((1.0 - emissivity) / emissivity + 1.0 / view_factor)


