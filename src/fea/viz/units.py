"""How a number in SI units is written in a picture or an answer: one table of display units, one formatter.

Every text in ``fea.viz`` that carries a unit comes from ``format_value`` or ``format_vector``. A value is named by its
SI unit (``"Pa"``, ``"m"``: results) or by its quantity (``"length"``, ``"pressure"``: setups, faces, meshes). Most
quantities are written exactly like their SI unit. Lengths and times in a setup are the exception: they stay in mm and
ms further down, as on a drawing (0.15 mm), where a result switches to the unit that reads best (150 µm).

A set-up picture takes some of its lines from ``fea.studies.describe``, which has a table of its own. So that one legend
follows one rule, a quantity here changes its unit at the same size as there (``tests/viz/test_units.py`` holds the two
together). Three things still differ: areas and volumes, the unit of an exact zero, and the digits (3 here, up to 4 there).

Only the standard library is imported at module level.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from fea.core.errors import InputError

__all__ = ["CELSIUS", "DisplayUnit", "canonical_unit", "display_unit", "format_number", "format_quantity", "format_value", "format_vector"]

#: Digits written after rounding, unless a caller asks for another number.
SIGNIFICANT_DIGITS = 3
#: A component of a vector below this fraction of the largest one is round-off and is written as 0.
VECTOR_ZERO_FRACTION = 1e-9
#: A value this close below the start of a unit (relative) already counts as reaching it.
_ROUND_OFF = 1e-12


@dataclass(frozen=True)
class DisplayUnit:
    """A unit for display: ``shown = si * scale + offset``."""

    symbol: str
    scale: float = 1.0
    offset: float = 0.0

    def to_display(self, si: Any) -> Any:
        """SI values in this unit: a float for a float, else a NumPy array."""
        si = _numeric(si)
        if self.scale >= 1.0:
            return si * self.scale + self.offset
        size = 1.0 / self.scale  # dividing by an exact 1000 rounds once; multiplying by 0.001 rounds twice
        return si / (round(size) if abs(size - round(size)) < 1e-9 * size else size) + self.offset

    def to_si(self, shown: Any) -> Any:
        """The inverse of ``to_display``."""
        return (_numeric(shown) - self.offset) / self.scale


def _numeric(x: Any) -> Any:
    if isinstance(x, (int, float)):
        return float(x)
    import numpy as np

    return np.asarray(x, dtype=np.float64)


@dataclass(frozen=True)
class _Ladder:
    """The display units of one kind of value, from small to large, and the unit in which zero is written."""

    steps: tuple[tuple[str, float, float], ...]  # symbol, shown per SI, smallest |SI value| written in it
    zero: str

    def pick(self, magnitude: float) -> DisplayUnit:
        m = abs(float(magnitude))
        if m == 0.0 or not math.isfinite(m):
            return next(DisplayUnit(symbol, scale) for symbol, scale, _ in self.steps if symbol == self.zero)
        chosen = self.steps[0]
        for step in self.steps:
            if m >= step[2] * (1.0 - _ROUND_OFF):
                chosen = step
        return DisplayUnit(chosen[0], chosen[1])


def _from_one(zero: str, *units: tuple[str, float]) -> _Ladder:
    """The usual rule: the largest unit in which the value is at least 1 (245e6 Pa is 245 MPa)."""
    return _Ladder(tuple((symbol, scale, 1.0 / scale) for symbol, scale in units), zero)


#: Absolute temperatures (SI kelvin) are always shown in degrees Celsius.
CELSIUS = DisplayUnit("°C", 1.0, -273.15)

_PRESSURE = (("Pa", 1.0), ("kPa", 1e-3), ("MPa", 1e-6), ("GPa", 1e-9))
_LADDERS: dict[str, _Ladder] = {
    # by SI unit
    "Pa": _from_one("MPa", *_PRESSURE),
    "m": _from_one("mm", ("nm", 1e9), ("µm", 1e6), ("mm", 1e3), ("m", 1.0)),
    "m/s": _from_one("m/s", ("mm/s", 1e3), ("m/s", 1.0)),
    "m/s^2": _from_one("m/s²", ("mm/s²", 1e3), ("m/s²", 1.0), ("km/s²", 1e-3)),
    "N": _from_one("N", ("mN", 1e3), ("N", 1.0), ("kN", 1e-3), ("MN", 1e-6)),
    "N*m": _from_one("N·m", ("N·mm", 1e3), ("N·m", 1.0), ("kN·m", 1e-3)),
    "W": _from_one("W", ("mW", 1e3), ("W", 1.0), ("kW", 1e-3), ("MW", 1e-6)),
    "W/m^2": _from_one("W/m²", ("W/m²", 1.0), ("kW/m²", 1e-3), ("MW/m²", 1e-6)),
    "W/m^3": _from_one("W/m³", ("W/m³", 1.0), ("kW/m³", 1e-3), ("MW/m³", 1e-6)),
    "J/m^3": _from_one("J/m³", ("J/m³", 1.0), ("kJ/m³", 1e-3), ("MJ/m³", 1e-6)),
    "Hz": _from_one("Hz", ("Hz", 1.0), ("kHz", 1e-3)),
    "s": _from_one("s", ("µs", 1e6), ("ms", 1e3), ("s", 1.0)),
    "K_delta": _from_one("K", ("K", 1.0)),
    "strain": _from_one("µm/m", ("µm/m", 1e6), ("%", 100.0)),
    "": _from_one("", ("", 1.0)),
    # by quantity, where the text differs from that of the SI unit
    "length": _Ladder((("µm", 1e6, 0.0), ("mm", 1e3, 1e-5), ("m", 1.0, 2.0)), "m"),
    "area": _Ladder((("mm²", 1e6, 0.0), ("m²", 1.0, 0.1)), "m²"),
    "volume": _Ladder((("mm³", 1e9, 0.0), ("cm³", 1e6, 1e-6), ("m³", 1.0, 0.1)), "m³"),
    "pressure": _from_one("Pa", *_PRESSURE),
    "stress": _from_one("Pa", *_PRESSURE),
    "acceleration": _from_one("m/s²", ("m/s²", 1.0)),  # gravity
    "force": _Ladder((("mN", 1e3, 0.0), ("N", 1.0, 0.1), ("kN", 1e-3, 1e3), ("MN", 1e-6, 1e6)), "N"),
    "moment": _from_one("N·m", ("N·mm", 1e3), ("N·m", 1.0), ("kN·m", 1e-3), ("MN·m", 1e-6)),
    "velocity": _Ladder((("mm/s", 1e3, 0.0), ("m/s", 1.0, 0.1)), "m/s"),
    "frequency": _Ladder((("Hz", 1.0, 0.0), ("kHz", 1e-3, 1e4)), "Hz"),
    "heat_flux": _Ladder((("W/m²", 1.0, 0.0), ("kW/m²", 1e-3, 1e4), ("MW/m²", 1e-6, 1e7)), "W/m²"),
    "mass": _Ladder((("mg", 1e6, 0.0), ("g", 1e3, 1e-3), ("kg", 1.0, 1.0), ("t", 1e-3, 1e3)), "kg"),
    "film_coefficient": _from_one("W/(m²·K)", ("W/(m²·K)", 1.0)),
    "time": _Ladder((("µs", 1e6, 0.0), ("ms", 1e3, 1e-3), ("s", 1.0, 1.0), ("h", 1.0 / 3600.0, 1e4)), "s"),
}
#: Quantities written like their SI unit.
_QUANTITIES = {
    "power": "W", "temperature": "K", "temperature_delta": "K_delta", "dimensionless": "",
}
_OWN_LADDER = ("length", "area", "volume", "force", "moment", "pressure", "stress", "velocity", "acceleration", "mass", "heat_flux",
               "film_coefficient", "frequency", "time")
_ALIASES = {
    "pa": "Pa", "N.m": "N*m", "N·m": "N*m", "Nm": "N*m", "W/m2": "W/m^2", "W/m²": "W/m^2", "W/m3": "W/m^3",
    "W/m³": "W/m^3", "J/m3": "J/m^3", "J/m³": "J/m^3", "m/s2": "m/s^2", "m/s²": "m/s^2", "delta_K": "K_delta", "dK": "K_delta", "ΔK": "K_delta", "1": "", "-": "", "m/m": "strain",
}


def canonical_unit(si_unit: str) -> str:
    """Normalise the spelling of an SI unit name (``"W/m2"`` -> ``"W/m^2"``); a quantity name gives its SI unit if it has no own rule."""
    u = (si_unit or "").strip()
    return _QUANTITIES.get(u) if u in _QUANTITIES else _ALIASES.get(u, u)


def display_unit(si_unit: str, magnitude: float) -> DisplayUnit:
    """Pick the engineering unit to show values of size ``magnitude`` (SI) in. An unknown unit is shown as given."""
    u = canonical_unit(si_unit)
    if u == "K":
        return CELSIUS
    ladder = _LADDERS.get(u)
    return DisplayUnit(u) if ladder is None else ladder.pick(magnitude)


def format_number(x: float, digits: int = SIGNIFICANT_DIGITS) -> str:
    """``x`` with ``digits`` significant digits, plain between 1e-3 and 1e6, else in e-notation."""
    x = float(x)
    if not math.isfinite(x):
        return "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")
    if x == 0.0:
        return "0"
    e = int(f"{x:.{max(0, digits - 1)}e}".partition("e")[2])  # after rounding: 9.999 is written as 10.0, not 10.00
    if -3 <= e < 6:
        return f"{x:.{max(0, digits - 1 - e)}f}"
    return f"{x:.{max(0, digits - 1)}e}"


def format_value(value: float, si_unit: str, *, unit: DisplayUnit | None = None, digits: int = SIGNIFICANT_DIGITS) -> str:
    """An SI value as text in an engineering unit, e.g. ``2.45e8, "Pa"`` -> ``"245 MPa"``. ``si_unit`` may also be a quantity."""
    value = float(value)
    unit = unit or display_unit(si_unit, value)
    return f"{format_number(unit.to_display(value), digits)} {unit.symbol}".rstrip()


def format_vector(values: Any, si_unit: str) -> str:
    """An SI vector with one shared unit, e.g. ``(0, 0, -1000), "force"`` -> ``"(0, 0, -1.00) kN"``."""
    v = [float(c) for c in values]
    big = max((abs(c) for c in v), default=0.0)
    unit = display_unit(si_unit, big)
    parts = ["0" if abs(c) <= VECTOR_ZERO_FRACTION * big else format_number(unit.to_display(c)) for c in v]
    return f"({', '.join(parts)}) {unit.symbol}".rstrip()


def format_quantity(value: float, quantity: str) -> str:
    """An SI value of a named quantity, e.g. ``1500.0, "force"`` -> ``"1.50 kN"``. An unknown quantity is an error.

    Quantities: length, area, volume, force, moment, pressure, stress, velocity, acceleration, mass, power, heat_flux, film_coefficient,
    temperature (kelvin in, degrees Celsius out), temperature_delta, time, frequency, dimensionless.
    """
    if quantity not in _QUANTITIES and quantity not in _OWN_LADDER:
        raise InputError(f"no display unit for quantity '{quantity}'", hint=f"one of: {', '.join(sorted([*_QUANTITIES, *_OWN_LADDER]))}")
    return format_value(value, quantity)
