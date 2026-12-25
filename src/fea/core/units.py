"""Units. Everything inside the engine is SI: m, kg, s, N, Pa, K, W, J.

Public inputs accept either a bare number (taken as SI) or text with units such as
``"2 mm"``, ``"200 GPa"`` or ``"25 degC"``. Conversion happens once, at the boundary.

A text is one number and then one unit. Anything more is refused and never read: a second number ('1 001 N'), a
comma ('0,1 MPa'), a comment, or a name that is a number ('5 pi mm'). A unit that is not known, or of the wrong
kind, is refused too; when a spelling near it would read ('250 mpa': '250 MPa'), the message names it.
"""

from __future__ import annotations

import itertools
import math
import re
from fractions import Fraction
from functools import lru_cache
from typing import Annotated, Any

import pint
from pint.util import UnitsContainer
from pydantic import BeforeValidator, WithJsonSchema

from fea.core.errors import UnitError

#: Whole powers up to this size are worked out exactly. No real unit has a larger one, and a text may ask for any.
_EXACT_POWER_MAX = 16


class _Scale(float):
    """The size of one unit in another (a yard is 0.9144 m), with whole powers rounded once from the exact value.

    ``float ** n`` is the C library's ``pow``, which may be one unit in the last place off and is so on some systems
    only: 0.9144**-3 ends in ...922 with one library and in ...924, the nearest float, with another. '0.284 lb/in^3'
    then gave two densities on two machines, and a study two ids.
    """

    __slots__ = ()

    def __pow__(self, power: Any, mod: None = None) -> float:
        if not self or not math.isfinite(self) or abs(power) > _EXACT_POWER_MAX or power != int(power):
            return float(self) ** power
        return float(Fraction(float(self)) ** int(power))


class _Registry(pint.UnitRegistry):
    """pint's registry with conversion factors that are the same on every system (``_Scale``)."""

    def _get_root_units_recurse(self, ref: Any, exp: Any, accumulators: Any, fraction: dict[str, dict[Any, Any]]) -> None:
        # pint collects the sizes and their powers here and multiplies them in this order afterwards
        super()._get_root_units_recurse(ref, exp, accumulators, fraction)
        for part, sizes in fraction.items():
            fraction[part] = {_Scale(size) if isinstance(size, (int, float)) else size: power for size, power in sizes.items()}


ureg = _Registry(autoconvert_offset_to_baseunit=True)
ureg.define("micron = micrometer")

_NUM_UNIT = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(.*?)\s*$")
#: Units that count cycles per time. pint treats an angle as a pure number, so it would turn 120 rpm into
#: 12.57 "Hz" (radians per second); a rotation rate is converted through whole turns instead.
_CYCLE_UNITS = {"Hz": "turn/s"}

#: The numbers that belong to a unit: an exponent (m^2, m**-1, m^(1/2)) and the 1 of "1/K". pint multiplies any
#: other number after the first one into the value, or drops it ('1 001 N' and '1,1 MPa' were read as 1 N and 1 MPa).
_EXPONENT = re.compile(r"(?:\^|\*\*)\s*(?:[-+]?\d+(?:\.\d+)?|\(\s*[-+]?\d+(?:\.\d+)?(?:\s*/\s*\d+)?\s*\))")
_ONE_OVER = re.compile(r"^1\s*(?=/)")
_SECOND_NUMBER = re.compile(r"(?<!\w)\d[\d.]*")
_DECIMAL_COMMA = re.compile(r"^\s*([-+]?\d+),(\d+)(\s*[^\d\s,.].*?)?\s*$")
_ONE_NUMBER = "write one number and then its unit, with a dot as the decimal point and nothing between thousands"
#: Names without a dimension that stand in real unit spellings: 12 ppm/K, 12 microstrain/K, 10 count/s. Every other
#: name that is only a number (pi, percent, dB) is no unit: pint would multiply it into the value.
_NUMBER_UNITS = frozenset({"ppm", "strain", "count"})

#: Words written for a unit of another name, by their lower-case form (C is the coulomb, mil an angle).
_MEANT = {"c": "degC", "f": "degF", "mil": "thou", "mils": "thou"}
#: The prefixes an engineer writes; a name in the wrong case is looked up behind each of them.
_PREFIXES = ("", "k", "M", "G", "m", "µ", "u", "n", "c", "d", "T", "p")
_NAME = re.compile(r"[^\W\d]\w*")
_NEAR_TEXT_MAX = 40  # characters of a unit text for which near spellings are looked for
_NEAR_NAME_MAX = 12  # characters of one name that is tried as two units written together
_NEAR_TRIES = 200  # spellings tried for one text
_NEAR_SHOWN = 2  # spellings named in the message
#: An example of each SI unit that a quantity type was made for (``_quantity``): the usual size of such a value.
_EXAMPLES: dict[str, tuple[str, bool]] = {}


def _angle_power(quantity: pint.Quantity) -> float:
    """The power of the angle in a quantity's unit: 1 for rpm or rad/s, 0 for Hz or mm."""
    return dict(quantity.to_root_units().unit_items()).get("radian", 0)


@lru_cache(maxsize=256)
def _unit_angle_power(unit: str) -> float:
    return _angle_power(ureg.Quantity(1.0, unit))


def _as_difference(quantity: pint.Quantity) -> pint.Quantity:
    """The same number in the matching difference unit when a unit has an offset: 50 degC becomes 50 delta_degC.

    Units are recognised by pint's own name for them, so every spelling (degC, celsius, degree_Celsius) and a
    ``pint.Quantity`` are treated alike.
    """
    registry = getattr(quantity, "_REGISTRY", ureg)
    units = {(f"delta_{name}" if f"delta_{name}" in registry else name): power for name, power in quantity.unit_items()}
    if set(units) == {name for name, _ in quantity.unit_items()}:
        return quantity
    return quantity.__class__(quantity.magnitude, UnitsContainer(units))


def _is_difference(quantity: pint.Quantity) -> bool:
    """Whether the quantity is a temperature difference and nothing else: 20 delta_degC, not 20 degC or 1/delta_degC."""
    items = list(quantity.unit_items())
    return len(items) == 1 and items[0][0].startswith("delta_") and items[0][1] == 1


class _WrongKind(UnitError):
    """The unit is known and measures something else. Raised only inside this module."""


def _convert(quantity: pint.Quantity, si_unit: str, shown: str, delta: bool) -> float:
    """The magnitude of ``quantity`` in ``si_unit``; ``shown`` is how the input reads in an error message."""
    wrong_kind = f"{shown} has the wrong kind of unit; expected something convertible to {si_unit}"
    try:
        if delta:
            quantity = _as_difference(quantity)
        elif si_unit == "K" and _is_difference(quantity):
            raise UnitError(f"{shown} is a temperature difference, and a temperature is asked here; write it like '25 degC' or '298.15 K'")
        angle = _angle_power(quantity)
        if angle == _unit_angle_power(si_unit):
            result = quantity.to(si_unit).magnitude
        elif angle == 1 and si_unit in _CYCLE_UNITS:
            result = quantity.to(_CYCLE_UNITS[si_unit]).magnitude
        else:
            raise _WrongKind(f"{wrong_kind} (it contains an angle)")
        result = float(result)
    except UnitError:
        raise
    except pint.DimensionalityError as exc:
        raise _WrongKind(wrong_kind) from exc
    except Exception as exc:  # noqa: BLE001 - pint raises many types for text it cannot use; all mean the same here
        raise UnitError(f"cannot convert {shown} to {si_unit}") from exc
    if not math.isfinite(result):
        raise UnitError(f"{shown} is not a finite number in {si_unit}")
    return result


# ------------------------------------------------------------------- a unit text holds a unit and nothing else
def _only_a_unit(value: str, unit: str) -> None:
    """Refuse what stands after the number when it holds more than a unit: a comma, a comment or a second number."""
    if "," in unit:
        found = _DECIMAL_COMMA.match(value)
        example = f"'{found[1]}.{found[2]}{found[3] or ''}'" if found and len(found[2]) != 3 else "'0.1 MPa' or '1000 N'"
        raise UnitError(f"'{value}' has a comma; write the decimal point as a dot and nothing between thousands, for example {example}")
    if "#" in unit:
        raise UnitError(f"'{value}' has text after its unit; write only a number and its unit, for example '2 mm'")
    second = _SECOND_NUMBER.search(_ONE_OVER.sub("", _EXPONENT.sub("", unit)))
    if second:
        raise UnitError(f"'{value}' has a second number ('{second.group()}') where its unit should be; {_ONE_NUMBER}, "
                        "for example '0.1 MPa' or '1000 N'")


@lru_cache(maxsize=512)
def _is_number(name: str) -> bool:
    """Whether a name of the registry stands for a number and no unit: pi, percent, dB. An angle is not one."""
    one = ureg.Quantity(1.0, name)
    if not one.dimensionless or _angle_power(one):
        return False
    return not any(unit in _NUMBER_UNITS for _, unit, _ in ureg.parse_unit_name(name))


def _with_unit(number: float, unit: str) -> pint.Quantity:
    """``number`` in the unit that the text spells. pint's own error when it does not know the unit; a ``UnitError``
    when a name in it is a number."""
    quantity = ureg.Quantity(number, unit)
    for name, _ in quantity.unit_items():
        if _is_number(name):
            raise UnitError(f"'{name}' is a number and no unit; write the value as one number and then its unit, for example '15.7 mm'")
    return quantity


# ---------------------------------------------------------------------------- spellings near a unit that was refused
@lru_cache(maxsize=1)
def _spellings() -> dict[str, tuple[str, ...]]:
    """Every unit name of the registry by its lower-case form: 'pa' gives ('Pa',), 'hz' gives ('Hz',)."""
    found: dict[str, list[str]] = {}
    for name in ureg:
        found.setdefault(name.lower(), []).append(name)
    return {low: tuple(names) for low, names in found.items()}


def _known(name: str) -> bool:
    try:
        return name in ureg
    except Exception:  # noqa: BLE001 - pint raises its own errors for a name it cannot look up
        return False


def _spelt(name: str) -> list[str]:
    """What a name in a unit text may stand for, the name itself first: a word for another unit (C: degC), a power
    without '^' (mm2: mm^2), another case (mpa: MPa, mPa), two units written as one (Nm: N*m)."""
    low = name.lower()
    cased = [prefix + unit for prefix in _PREFIXES if low.startswith(prefix.lower()) for unit in _spellings().get(low[len(prefix):], ())]
    out = [name, *([_MEANT[low]] if low in _MEANT else [])]
    power = re.fullmatch(r"(.*\D)(\d)", name)
    if power:
        out.append(f"{power[1]}^{power[2]}")
    out += cased
    for i in range(1, len(name) if len(name) <= _NEAR_NAME_MAX else 1):
        left, right = name[:i], name[i:]
        for rest in (right, right[1:] if right[0] in "xX" else ""):
            if rest and _known(left) and _known(rest):
                out.append(f"{left}*{rest}")
    return list(dict.fromkeys(out))


def _respelt(unit: str) -> str:
    """The unit text with the spellings that pint does not read turned into those it does: '/K' into '1/K', 'N.m'
    into 'N*m', 'deg C' into 'degC', an inch mark into 'in'."""
    text = unit.replace("℃", "degC").replace("℉", "degF").replace('"', "in").replace("″", "in")
    text = re.sub(r"^(?:per\s+|/)", "1/", text)
    text = re.sub(r"\b[oº]C\b", "degC", text)
    text = re.sub(r"\bdeg\s+(?=[CFK]\b)", "deg", text)
    text = re.sub(r"(?:(?<=[^\W\d])|(?<=\)))[.\-×](?=[^\W\d]|\()", "*", text)  # a dot, dash or cross between two units
    return re.sub(r"(?:(?<=\^\d)|(?<=[²³]))(?=[^\W\d])", "*", text)  # 'm^2K' is 'm^2*K'


def _grouped(text: str) -> str | None:
    """'W/m*K' as 'W/(m*K)': what follows the one '/' taken together, which is how such a unit is meant."""
    head, slash, tail = text.partition("/")
    tail = tail.strip()
    if not slash or any(c in tail for c in "/()") or not re.search(r"[*·\s]", tail):
        return None
    together = re.sub(r"\s*[*·\s]\s*", "*", tail)
    return f"{head}/({together})"


def _usual(si_unit: str) -> float | None:
    """The size of the example that a quantity type gives for this SI unit, in SI: 2e11 for Pa, 0.002 for m."""
    example = _EXAMPLES.get(si_unit)
    try:
        return abs(to_si(example[0], si_unit, delta=example[1])) if example else None
    except UnitError:
        return None


def _did_you_mean(number: str, unit: str, si_unit: str, delta: bool) -> str:
    """"did you mean '250 MPa'?" for a unit text that was refused, or nothing when no spelling near it reads as
    ``si_unit``. Of several, the one nearest to the usual size of such a value comes first. None is ever taken
    without the caller writing it: mPa and MPa differ by a factor of a thousand million."""
    if len(unit) > _NEAR_TEXT_MAX:
        return ""
    pieces = _NAME.split(_respelt(unit))
    names = _NAME.findall(_respelt(unit))
    choices = [part for pair in zip(([p] for p in pieces), (_spelt(n) for n in names), strict=False) for part in pair] + [[pieces[-1]]]
    found: dict[str, tuple[float, str]] = {}
    for combination in itertools.islice(itertools.product(*choices), _NEAR_TRIES):
        plain = "".join(combination)
        for candidate in (plain, _grouped(plain)):
            if candidate is None or candidate == unit:
                continue
            try:
                quantity = _with_unit(float(number), candidate)
                found.setdefault(str(quantity.units), (_convert(quantity, si_unit, "", delta), candidate))
            except Exception:  # noqa: BLE001 - a spelling that does not read is no suggestion
                continue
    usual = _usual(si_unit)

    def distance(item: tuple[float, str]) -> float:
        return abs(math.log10(abs(item[0]) / usual)) if usual and item[0] else 0.0
    near = [f"'{number} {candidate}'" for _, candidate in sorted(found.values(), key=distance)[:_NEAR_SHOWN]]
    return f"did you mean {' or '.join(near)}?" if near else ""


def to_si(value: Any, si_unit: str, *, delta: bool = False) -> float:
    """Convert ``value`` to a float in ``si_unit``.

    A number is returned unchanged (it is assumed to be SI already). Text is parsed as
    ``"<number> <unit>"``; a ``pint.Quantity`` is converted the same way. With ``delta=True`` a temperature is
    a difference, so ``"50 degC"`` means 50 K; without it a difference is refused where a temperature in K is asked.
    A frequency counts whole turns: ``"120 rpm"`` is 2 Hz and ``"120 rad/s"`` is 19.1 Hz. NaN and infinity are
    refused: a quantity is a finite number. So is a text that holds more than one number and one unit.
    """
    if isinstance(value, bool):
        raise UnitError(f"expected a quantity in {si_unit}, got a boolean")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise UnitError(f"expected a finite number in {si_unit}, got {value}")
        return float(value)
    if isinstance(value, pint.Quantity):
        return _convert(value, si_unit, str(value), delta)
    if not isinstance(value, str):
        raise UnitError(f"expected a number or text with units for {si_unit}, got {type(value).__name__}")
    match = _NUM_UNIT.match(value)
    if not match:
        raise UnitError(f"cannot read '{value}' as a quantity; write it like '2 mm'")
    number, unit = float(match.group(1)), match.group(2)
    if not math.isfinite(number):
        raise UnitError(f"'{value}' is not a finite number")
    if not unit:
        return number
    _only_a_unit(value, unit)
    try:
        quantity = _with_unit(number, unit)
    except UnitError as exc:
        raise UnitError(f"'{value}' cannot be read: {exc.message}") from exc
    except Exception as exc:  # noqa: BLE001 - pint's parser raises its own errors, TokenError, AssertionError, ...
        meant = _did_you_mean(match.group(1), unit, si_unit, delta)
        raise UnitError(f"unknown unit in '{value}'" + (f"; {meant}" if meant else "")) from exc
    try:
        return _convert(quantity, si_unit, f"'{value}'", delta)
    except _WrongKind as exc:
        meant = _did_you_mean(match.group(1), unit, si_unit, delta)
        raise UnitError(exc.message + (f" ({meant})" if meant else "")) from exc


def from_si(value: float, unit: str, si_unit: str) -> float:
    """Convert an SI float to ``unit`` for display (a frequency in Hz to rpm or rad/s counts whole turns)."""
    source = si_unit
    if si_unit in _CYCLE_UNITS and _unit_angle_power(unit) == 1:
        source = _CYCLE_UNITS[si_unit]
    return float(ureg.Quantity(value, source).to(unit).magnitude)


def _quantity(si_unit: str, example: str, *, delta: bool = False, absolute: bool = False):
    def convert(v: Any) -> float:
        si = to_si(v, si_unit, delta=delta)
        if absolute and si < 0.0:
            shown = f"'{v}' ({si:g} {si_unit})" if isinstance(v, str) else f"{si:g} {si_unit}"
            raise UnitError(f"{shown} is below absolute zero; a bare number is kelvin, so write Celsius as '25 degC'")
        return si

    _EXAMPLES.setdefault(si_unit, (example, delta))
    schema = {
        "anyOf": [{"type": "number"}, {"type": "string"}],
        "description": f"A number in {si_unit}, or text with units such as '{example}'.",
    }
    return Annotated[float, BeforeValidator(convert), WithJsonSchema(schema)]


Length = _quantity("m", "2 mm")
Area = _quantity("m^2", "40 mm^2")
Pressure = _quantity("Pa", "200 GPa")
Force = _quantity("N", "500 N")
Moment = _quantity("N*m", "12 N*m")
Density = _quantity("kg/m^3", "7850 kg/m^3")
Acceleration = _quantity("m/s^2", "9.81 m/s^2")
Time = _quantity("s", "5 ms")
Frequency = _quantity("Hz", "120 Hz")
Temperature = _quantity("K", "25 degC", absolute=True)  # an absolute temperature: never below 0 K
TemperatureDelta = _quantity("K", "50 K", delta=True)
Power = _quantity("W", "15 W")
HeatFlux = _quantity("W/m^2", "500 W/m^2")
VolumetricHeat = _quantity("W/m^3", "1e5 W/m^3")
Conductivity = _quantity("W/(m*K)", "167 W/(m*K)")
FilmCoefficient = _quantity("W/(m^2*K)", "25 W/(m^2*K)")
SpecificHeat = _quantity("J/(kg*K)", "900 J/(kg*K)")
Expansion = _quantity("1/K", "23e-6 1/K", delta=True)
Velocity = _quantity("m/s", "2 m/s")
VolumeFlow = _quantity("m^3/s", "20 l/min")

ForceVector = tuple[Force, Force, Force]
AccelerationVector = tuple[Acceleration, Acceleration, Acceleration]
VelocityVector = tuple[Velocity, Velocity, Velocity]
Point = tuple[Length, Length, Length]
Direction = tuple[float, float, float]
