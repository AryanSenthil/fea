"""Unit conversion at the boundary: temperature differences, rotation rates, values that are not numbers.

Each expected value is worked out by hand in the comment beside it, not taken from the code under test.
"""

import math

import pytest
from pydantic import ValidationError

from fea.core.errors import UnitError
from fea.core.study import Convection, ModalOptions, Radiation, TemperatureChange
from fea.core.units import from_si, to_si, ureg


# ------------------------------------------------------------------ temperature differences (review finding 1)
@pytest.mark.parametrize("unit", ["degC", "°C", "celsius", "degree_Celsius", "degreeC", "delta_degC", "K", "kelvin"])
def test_a_difference_in_celsius_or_kelvin_keeps_its_number(unit):
    # a step of one degree Celsius is a step of one kelvin, whatever the spelling
    assert to_si(f"50 {unit}", "K", delta=True) == pytest.approx(50.0, abs=1e-12)


@pytest.mark.parametrize("unit", ["degF", "°F", "fahrenheit", "degree_Fahrenheit", "degreeF", "delta_degF", "degR"])
def test_a_difference_in_fahrenheit_is_five_ninths_of_a_kelvin(unit):
    # 50 F of difference = 50 * 5/9 K = 27.777... K (no 459.67 offset)
    assert to_si(f"50 {unit}", "K", delta=True) == pytest.approx(50.0 * 5.0 / 9.0, rel=1e-12)


def test_a_pint_quantity_is_a_difference_too_when_asked():
    assert to_si(ureg.Quantity(50, "degC"), "K", delta=True) == pytest.approx(50.0, abs=1e-12)
    assert to_si(ureg.Quantity(50, "degF"), "K", delta=True) == pytest.approx(50.0 * 5.0 / 9.0, rel=1e-12)
    assert to_si(ureg.Quantity(50, "delta_degC"), "K", delta=True) == pytest.approx(50.0, abs=1e-12)
    # without delta the same quantity is an absolute temperature: 50 degC = 323.15 K
    assert to_si(ureg.Quantity(50, "degC"), "K") == pytest.approx(323.15, abs=1e-9)


def test_temperature_change_load_reads_every_spelling_as_a_difference():
    for text in ("50 degC", "50 degree_Celsius", "50 K"):
        assert TemperatureChange(delta=text).delta == pytest.approx(50.0, abs=1e-12)
    assert TemperatureChange(delta=ureg.Quantity(-20, "degC")).delta == pytest.approx(-20.0, abs=1e-12)
    assert TemperatureChange(delta="90 degree_Fahrenheit").delta == pytest.approx(50.0, rel=1e-12)


@pytest.mark.parametrize(("text", "kelvin"), [
    ("25 degC", 298.15), ("25 degree_Celsius", 298.15), ("77 degF", 298.15), ("77 fahrenheit", 298.15), ("0 degC", 273.15),
    ("-40 degF", 233.15), ("-40 degC", 233.15), ("491.67 degR", 273.15), ("300 K", 300.0),
])
def test_absolute_temperatures(text, kelvin):
    # K = degC + 273.15 = (degF + 459.67) * 5/9 = degR * 5/9
    assert to_si(text, "K") == pytest.approx(kelvin, abs=1e-9)


def test_expansion_per_degree():
    assert to_si("23e-6 1/degC", "1/K", delta=True) == pytest.approx(23e-6, rel=1e-12)
    assert to_si("13e-6 1/degF", "1/K", delta=True) == pytest.approx(13e-6 * 1.8, rel=1e-12)  # per F is 9/5 per K
    assert to_si("23 um/(m*degC)", "1/K", delta=True) == pytest.approx(23e-6, rel=1e-12)


# ------------------------------------------------------------- rotation rates and angles (missed by the review)
@pytest.mark.parametrize(("text", "hertz"), [
    ("120 Hz", 120.0), ("2 kHz", 2000.0), ("120 1/s", 120.0), ("7200 1/min", 120.0),
    ("120 rpm", 2.0),  # 120 turns a minute = 2 turns a second
    ("120 rps", 120.0), ("120 turn/s", 120.0), ("120 cycle/s", 120.0), ("120 revolution/min", 2.0),
    ("120 rad/s", 120.0 / (2.0 * math.pi)),  # one turn is 2 pi radians
    ("120 deg/s", 120.0 / 360.0),  # one turn is 360 degrees
])
def test_frequency_counts_turns_not_radians(text, hertz):
    assert to_si(text, "Hz") == pytest.approx(hertz, rel=1e-12)


def test_modal_bounds_in_rpm():
    m = ModalOptions(min_frequency="600 rpm", max_frequency="6000 rpm")
    assert (m.min_frequency, m.max_frequency) == (pytest.approx(10.0), pytest.approx(100.0))


def test_from_si_shows_a_frequency_as_a_rotation_rate():
    assert from_si(2.0, "rpm", "Hz") == pytest.approx(120.0, rel=1e-12)
    assert from_si(1.0, "rad/s", "Hz") == pytest.approx(2.0 * math.pi, rel=1e-12)
    assert from_si(120.0, "kHz", "Hz") == pytest.approx(0.12, rel=1e-12)
    assert from_si(0.002, "mm", "m") == pytest.approx(2.0) and from_si(298.15, "degC", "K") == pytest.approx(25.0)


@pytest.mark.parametrize(("text", "unit"), [("2 degree*mm", "m"), ("2 rad*mm", "m"), ("5 rad", "Hz"), ("3 rpm*N", "N")])
def test_a_stray_angle_is_refused(text, unit):
    # pint counts an angle as a pure number: 2 degree*mm would silently become 0.0349 mm
    with pytest.raises(UnitError):
        to_si(text, unit)


# ------------------------------------------------------------------------ not a number (review finding 19)
@pytest.mark.parametrize("value", ["1e999", "-1e999 mm", "1e400 GPa", float("nan"), float("inf"), -float("inf")])
def test_a_quantity_must_be_finite(value):
    with pytest.raises(UnitError):
        to_si(value, "m" if not isinstance(value, str) or "GPa" not in value else "Pa")


@pytest.mark.parametrize("text", ['2 "', "2 __import__('os')", "4 mm/0", "2 mm +", "2 (mm", "2 mm)"])
def test_unreadable_text_is_a_unit_error_not_a_crash(text):
    with pytest.raises(UnitError):
        to_si(text, "m")


# -------------------------------------------------------------- below absolute zero (review finding 20)
@pytest.mark.parametrize("value", ["-300 degC", "-500 degF", -5, "-0.1 K"])
def test_an_absolute_temperature_below_zero_kelvin_is_refused(value):
    with pytest.raises(ValidationError) as err:
        Radiation(faces={"by": "id", "ids": [1]}, emissivity=0.8, ambient_temperature=value)
    assert "absolute zero" in str(err.value)
    with pytest.raises(ValidationError):
        Convection(faces={"by": "id", "ids": [1]}, coefficient=10.0, ambient_temperature=value)


def test_cold_but_possible_temperatures_and_negative_differences_pass():
    assert Radiation(faces={"by": "id", "ids": [1]}, emissivity=0.8, ambient_temperature="-270 degC").ambient_temperature == pytest.approx(3.15)
    assert Radiation(faces={"by": "id", "ids": [1]}, emissivity=0.8, ambient_temperature=0).ambient_temperature == 0.0
    assert TemperatureChange(delta="-300 degC").delta == pytest.approx(-300.0)  # a difference may be negative
    assert TemperatureChange(delta=-500).delta == -500.0
