"""A quantity text is one number and one unit: a second number is refused, never dropped or multiplied in.

Before this, pint was given everything after the first number as "the unit": '1,1 MPa' was read as 1 MPa,
'0,1 MPa' as 0, '-1 001 N' as -1 N, '12,1 mm' as 12 mm and '5 pi mm' as 15.7 mm, each without a word.
Expected values are worked out by hand in the comment beside them, not taken from the code under test.
"""

import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from fea.core.errors import UnitError
from fea.core.materials import Material
from fea.core.study import (
    Displacement,
    ForceLoad,
    Load,
    MeshRecipe,
    ModalOptions,
    PressureLoad,
    Support,
    ThermalCondition,
    TransientOptions,
)
from fea.core.units import Temperature, TemperatureDelta, to_si

UP = {"by": "extreme", "direction": [1, 0, 0]}


# ------------------------------------------------------------------------------- the examples of the finding
@pytest.mark.parametrize(("text", "unit", "written", "si"), [
    ("1,1 MPa", "Pa", "1.1 MPa", 1.1e6), ("0,1 MPa", "Pa", "0.1 MPa", 1e5), ("12,1 mm", "m", "12.1 mm", 0.0121), ("2,1 mm", "m", "2.1 mm", 0.0021),
    ("2,5 mm", "m", "2.5 mm", 0.0025), ("0,1 mm", "m", "0.1 mm", 1e-4), ("0,1 m", "m", "0.1 m", 0.1), ("25,1 degC", "K", "25.1 degC", 298.25),
    ("200,1 GPa", "Pa", "200.1 GPa", 200.1e9), ("1,1 kN", "N", "1.1 kN", 1100.0), ("-0,5 mm", "m", "-0.5 mm", -5e-4), ("1,5", "m", "1.5", 1.5),
])
def test_a_decimal_comma_is_refused_and_the_message_shows_the_text_with_a_dot(text, unit, written, si):
    with pytest.raises(UnitError) as err:  # '1,1 MPa' was read as 1 MPa and '0,1 MPa' as 0
        to_si(text, unit)
    assert err.value.message == f"'{text}' has a comma; write the decimal point as a dot and nothing between thousands, for example '{written}'"
    assert to_si(written, unit) == pytest.approx(si, rel=1e-12)  # what the message shows is the value that was meant


@pytest.mark.parametrize("text", ["1,001 N", "1,000 N", "200,000 MPa", "1,2,3 mm", "5 mm, about"])
def test_a_comma_that_may_stand_between_thousands_is_refused_without_a_guess(text):
    with pytest.raises(UnitError) as err:
        to_si(text, "N" if text.endswith("N") else "Pa" if "MPa" in text else "m")
    assert "has a comma" in err.value.message and err.value.message.endswith("for example '0.1 MPa' or '1000 N'")


@pytest.mark.parametrize(("text", "unit", "second"), [
    ("-1 001 N", "N", "001"), ("1 001 N", "N", "001"), ("1 000 N", "N", "000"), ("200 000 MPa", "Pa", "000"), ("200'000 MPa", "Pa", "000"),
    ("2×10^11 Pa", "Pa", "10"), ("2*10^11 Pa", "Pa", "10"), ("1/10 mm", "m", "10"), ("1.5.2 mm", "m", "2"), ("5 2 mm", "m", "2"),
    ("5 mm 3", "m", "3"), ("5 N/1 000", "N", "1"), ("1 1/1 K", "K", "1"), ("250 MPa (0.2%)", "Pa", "0.2"), ("5 1e3 N", "N", "1"),
])
def test_a_second_number_is_refused_and_named(text, unit, second):
    with pytest.raises(UnitError) as err:
        to_si(text, unit)
    assert f"'{text}' has a second number ('{second}') where its unit should be" in err.value.message
    assert "write one number and then its unit" in err.value.message and "'1000 N'" in err.value.message


@pytest.mark.parametrize(("text", "name"), [
    ("5 pi mm", "pi"), ("5 π mm", "pi"), ("5 percent m", "percent"), ("5 % m", "percent"), ("5 dB mm", "decibel"), ("5 byte mm", "byte"),
    ("5 permille m", "permille"), ("5 eulers_number mm", "eulers_number"),
])
def test_a_name_that_is_a_number_is_no_unit(text, name):
    # pint would multiply it in: 5 pi mm = 15.7 mm, 5 percent m = 0.05 m, 5 byte mm = 40 mm
    with pytest.raises(UnitError) as err:
        to_si(text, "m")
    assert f"'{text}' cannot be read: '{name}' is a number and no unit" in err.value.message


def test_a_comment_after_the_unit_is_refused():
    with pytest.raises(UnitError, match="has text after its unit"):
        to_si("5 mm # note", "m")


def test_the_input_models_refuse_them_too():
    with pytest.raises(ValidationError, match="has a comma"):
        PressureLoad(faces=UP, magnitude="1,1 MPa")
    with pytest.raises(ValidationError, match="has a second number"):
        ForceLoad(faces=UP, vector=[0, 0, "-1 001 N"])
    with pytest.raises(ValidationError, match="has a comma"):
        MeshRecipe(fidelity="custom", size="2,1 mm")
    with pytest.raises(ValidationError, match="has a comma"):
        Displacement(faces=UP, uz="0,1 mm")
    with pytest.raises(ValidationError, match="has a comma"):
        Material(name="m", youngs_modulus="200,1 GPa", poisson_ratio=0.3, density=7850)


# ------------------------------------------------------------------- good spellings keep working, by hand
@pytest.mark.parametrize(("text", "unit", "si"), [
    ("200 GPa", "Pa", 200e9), ("200GPa", "Pa", 200e9), ("2e11Pa", "Pa", 2e11), ("2.0E+11 Pa", "Pa", 2e11), ("200000 N/mm^2", "Pa", 2e11),
    ("200 kN/mm^2", "Pa", 2e11), ("200 GN/m²", "Pa", 2e11), ("0.2 TPa", "Pa", 2e11), ("2 Mbar", "Pa", 2e11), ("-1 MPa", "Pa", -1e6),
    ("1 N/mm^2", "Pa", 1e6), ("10 bar", "Pa", 1e6), ("1 hPa", "Pa", 100.0), (".5 MPa", "Pa", 5e5), ("+3 kPa", "Pa", 3e3),
    ("7850 kg/m^3", "kg/m^3", 7850.0), ("7850 kg/m**3", "kg/m^3", 7850.0), ("7850 kg/m³", "kg/m^3", 7850.0), ("7850 kg m^-3", "kg/m^3", 7850.0),
    ("7.85 g/cm^3", "kg/m^3", 7850.0), ("7.85 g/cc", "kg/m^3", 7850.0), ("7.85e-9 t/mm^3", "kg/m^3", 7850.0), ("7.85 kg/l", "kg/m^3", 7850.0),
    ("7850 kg/(m^3)", "kg/m^3", 7850.0), ("7850 kg*m^(-3)", "kg/m^3", 7850.0),
    ("50 W/m/K", "W/(m*K)", 50.0), ("50 W/(m K)", "W/(m*K)", 50.0), ("50 W/(m*K)", "W/(m*K)", 50.0), ("50 W m^-1 K^-1", "W/(m*K)", 50.0),
    ("0.05 W/mm/K", "W/(m*K)", 50.0), ("0.5 W/cm/K", "W/(m*K)", 50.0),
    ("50 W/m^2/K", "W/(m^2*K)", 50.0), ("50 W/(m^2 K)", "W/(m^2*K)", 50.0), ("50 W m^-2 K^-1", "W/(m^2*K)", 50.0), ("50 W/(m²·K)", "W/(m^2*K)", 50.0),
    ("480 J/kg/K", "J/(kg*K)", 480.0), ("0.48 kJ/kg/K", "J/(kg*K)", 480.0), ("480 J/(kg·K)", "J/(kg*K)", 480.0),
    ("100 N", "N", 100.0), ("0.1 kN", "N", 100.0), ("100N", "N", 100.0), ("1e2 N", "N", 100.0), ("100 daN", "N", 1000.0), ("100 newtons", "N", 100.0),
    ("1 N*m", "N*m", 1.0), ("1 N m", "N*m", 1.0), ("1 N·m", "N*m", 1.0), ("1000 N*mm", "N*m", 1.0), ("1 kN*m", "N*m", 1000.0), ("1 J", "N*m", 1.0),
    ("0.1 mm", "m", 1e-4), ("0.1mm", "m", 1e-4), ("100 um", "m", 1e-4), ("100 µm", "m", 1e-4), ("100 micron", "m", 1e-4), ("0.01 cm", "m", 1e-4),
    ("1e-4 m", "m", 1e-4), ("4 thou", "m", 4 * 25.4e-6), ("0.004 in", "m", 0.004 * 0.0254), ("0.08 inch", "m", 0.08 * 0.0254),
    ("2 ms", "s", 2e-3), ("120 us", "s", 1.2e-4), ("0.5 min", "s", 30.0), ("1 h", "s", 3600.0), ("2 seconds", "s", 2.0),
    ("10 Hz", "Hz", 10.0), ("10 kHz", "Hz", 1e4), ("600 rpm", "Hz", 10.0), ("10 1/s", "Hz", 10.0), ("600 1/min", "Hz", 10.0), ("10 s^-1", "Hz", 10.0),
    ("10 cps", "Hz", 10.0), ("10 count/s", "Hz", 10.0), ("10 cycles/s", "Hz", 10.0),
    ("10 W", "W", 10.0), ("0.01 kW", "W", 10.0), ("10 J/s", "W", 10.0), ("10 N*m/s", "W", 10.0),
    ("1000 W/m^2", "W/m^2", 1000.0), ("0.1 W/cm^2", "W/m^2", 1000.0), ("1 kW/m^2", "W/m^2", 1000.0), ("1000 W/m²", "W/m^2", 1000.0),
    ("9.81 m/s^2", "m/s^2", 9.81), ("9810 mm/s^2", "m/s^2", 9.81), ("2 g_0", "m/s^2", 2 * 9.80665), ("20 l/min", "m^3/s", 20e-3 / 60.0),
    ("40 mm^2", "m^2", 40e-6), ("2 m/s", "m/s", 2.0), ("7.2 km/h", "m/s", 2.0), ("3000 rpm", "rad/s", 3000 * 2 * 3.141592653589793 / 60),
    ("1 inH2O", "Pa", 249.0889), ("1 mmHg", "Pa", 133.322387415),  # names with a digit inside are units, not second numbers
])
def test_spellings_that_were_read_right_still_read_the_same(text, unit, si):
    assert to_si(text, unit) == pytest.approx(si, rel=1e-6)


@pytest.mark.parametrize(("text", "si"), [
    ("12e-6 1/K", 12e-6), ("12e-6 K^-1", 12e-6), ("12e-6 1/degC", 12e-6), ("12e-6 1/°C", 12e-6), ("12 um/m/K", 12e-6), ("12 µm/m/K", 12e-6),
    ("12 ppm/K", 12e-6), ("12 µstrain/K", 12e-6), ("12 1/MK", 12e-6), ("12E-6 1/K", 12e-6), ("6.67e-6 1/degF", 6.67e-6 * 1.8), ("12e-6 1 / K", 12e-6),
])
def test_expansion_spellings_with_a_one_over_or_parts_per_million_still_read(text, si):
    # the 1 of "1/K" belongs to the unit, and ppm and microstrain are how data sheets write 1e-6
    assert to_si(text, "1/K", delta=True) == pytest.approx(si, rel=1e-9)


SPELLINGS = json.loads((Path(__file__).parent / "units_369_spellings.json").read_text(encoding="utf-8"))
_LOAD, _SUPPORT, _THERMAL, _TEMPERATURE = TypeAdapter(Load), TypeAdapter(Support), TypeAdapter(ThermalCondition), TypeAdapter(Temperature)
_READ = {
    "force": lambda v: _LOAD.validate_python({"kind": "force", "faces": UP, "vector": [0, 0, v]}).vector[2],
    "pressure": lambda v: _LOAD.validate_python({"kind": "pressure", "faces": UP, "magnitude": v}).magnitude,
    "moment": lambda v: _LOAD.validate_python({"kind": "moment", "faces": UP, "vector": [v, 0, 0]}).vector[0],
    "temperature change": lambda v: _LOAD.validate_python({"kind": "temperature_change", "delta": v}).delta,
    "prescribed displacement": lambda v: _SUPPORT.validate_python({"kind": "displacement", "faces": UP, "uz": v}).uz,
    "fixed temperature": lambda v: _THERMAL.validate_python({"kind": "fixed_temperature", "faces": UP, "temperature": v}).temperature,
    "convection coefficient": lambda v: _THERMAL.validate_python(
        {"kind": "convection", "faces": UP, "coefficient": v, "ambient_temperature": "25 degC"}).coefficient,
    "heat flux": lambda v: _THERMAL.validate_python({"kind": "heat_flux", "faces": UP, "flux": v}).flux,
    "heat power": lambda v: _THERMAL.validate_python({"kind": "heat_flow", "faces": UP, "power": v}).power,
    "transient.duration": lambda v: TransientOptions(duration=v, scheme="explicit").duration,
    "modal.max_frequency": lambda v: ModalOptions(max_frequency=v).max_frequency,
    "reference_temperature (study)": _TEMPERATURE.validate_python,
    "mesh.size": lambda v: MeshRecipe(fidelity="custom", size=v).size,
}
#: The three of the 369 that were read and should not have been (the sweep's own verdict): now refused.
NOW_REFUSED = {("prescribed displacement", "0,1 mm"), ("material.reference_temperature", "20 delta_degC"), ("fixed temperature", "50 delta_degC")}


def _read(kind: str, text: str) -> float:
    if kind.startswith("material."):
        data = {"name": "m", "youngs_modulus": "200 GPa", "poisson_ratio": 0.3, "density": "7850 kg/m^3", kind.split(".", 1)[1]: text}
        return getattr(Material(**data), kind.split(".", 1)[1])
    return _READ[kind](text)


@pytest.mark.parametrize("row", SPELLINGS, ids=[f"{r['kind']}: {r['text']}" for r in SPELLINGS])
def test_the_369_spellings_of_the_sweep_read_as_before(row):
    """``value`` is what the input models gave before the second-number check (None: refused). Nothing that was read
    may be refused or change its value, except the three that the sweep itself judged wrongly accepted."""
    kind, text, before = row["kind"], row["text"], row["value"]
    if before is None or (kind, text) in NOW_REFUSED:
        with pytest.raises(ValidationError):
            _read(kind, text)
    else:
        assert _read(kind, text) == before


def test_the_sweep_file_is_whole():
    assert len(SPELLINGS) == 369
    assert sum(r["value"] is not None for r in SPELLINGS) == 249 and NOW_REFUSED <= {(r["kind"], r["text"]) for r in SPELLINGS}


# ---------------------------------------------------------------------------- a near spelling is named, never taken
@pytest.mark.parametrize(("text", "unit", "meant", "si"), [
    ("250 mpa", "Pa", "250 MPa", 250e6), ("250 Mpa", "Pa", "250 MPa", 250e6), ("250 MPA", "Pa", "250 MPa", 250e6), ("200 gpa", "Pa", "200 GPa", 200e9),
    ("1000 KPa", "Pa", "1000 kPa", 1e6), ("2e11 pa", "Pa", "2e11 Pa", 2e11), ("100 KN", "N", "100 kN", 1e5), ("100 kn", "N", "100 kN", 1e5),
    ("100 n", "N", "100 N", 100.0), ("10 w", "W", "10 W", 10.0), ("10 hz", "Hz", "10 Hz", 10.0), ("10 KHz", "Hz", "10 kHz", 1e4),
    ("2 MM", "m", "2 mm", 2e-3), ("2 MS", "s", "2 ms", 2e-3),
    ("200000 N/mm2", "Pa", "200000 N/mm^2", 2e11), ("7850 kg/m3", "kg/m^3", "7850 kg/m^3", 7850.0), ("7.85 g/cm3", "kg/m^3", "7.85 g/cm^3", 7850.0),
    ("50 W/m2/K", "W/(m^2*K)", "50 W/m^2/K", 50.0), ("1000 W/m2", "W/m^2", "1000 W/m^2", 1000.0),
    ("1 Nm", "N*m", "1 N*m", 1.0), ("1000 Nmm", "N*m", "1000 N*mm", 1.0), ("1 kNm", "N*m", "1 kN*m", 1000.0), ("1 N.m", "N*m", "1 N*m", 1.0),
    ("1 N-m", "N*m", "1 N*m", 1.0), ("1 Nxm", "N*m", "1 N*m", 1.0),
    ("50 W/mK", "W/(m*K)", "50 W/(m*K)", 50.0), ("50 W/m-K", "W/(m*K)", "50 W/(m*K)", 50.0), ("50 W/m·K", "W/(m*K)", "50 W/(m*K)", 50.0),
    ("50 W/(m.K)", "W/(m*K)", "50 W/(m*K)", 50.0), ("480 J/kgK", "J/(kg*K)", "480 J/(kg*K)", 480.0), ("50 W/m^2K", "W/(m^2*K)", "50 W/(m^2*K)", 50.0),
    ("10 /s", "Hz", "10 1/s", 10.0), ("20 C", "K", "20 degC", 293.15), ("68 F", "K", "68 degF", 293.15), ("20 c", "K", "20 degC", 293.15),
    ("293 k", "K", "293 K", 293.0), ("20 deg C", "K", "20 degC", 293.15), ("20 oC", "K", "20 degC", 293.15), ("20 ℃", "K", "20 degC", 293.15),
    ("4 mil", "m", "4 thou", 4 * 25.4e-6), ('0.08"', "m", "0.08 in", 0.08 * 0.0254),
])
def test_a_refused_unit_names_the_spelling_that_was_meant_and_that_spelling_reads(text, unit, meant, si):
    with pytest.raises(UnitError) as err:  # never read silently: mPa and MPa differ by a factor of 1e9
        to_si(text, unit)
    assert f"did you mean '{meant}'" in err.value.message
    assert to_si(meant, unit) == pytest.approx(si, rel=1e-6)


def test_two_spellings_are_named_when_both_read_and_the_usual_size_comes_first():
    with pytest.raises(UnitError) as err:
        to_si("250 mpa", "Pa")
    assert err.value.message == "unknown unit in '250 mpa'; did you mean '250 MPa' or '250 mPa'?"  # a stress is far nearer to MPa than to mPa
    with pytest.raises(UnitError) as err:
        to_si("2 MM", "m")
    assert err.value.message == "'2 MM' has the wrong kind of unit; expected something convertible to m (did you mean '2 mm' or '2 Mm'?)"


@pytest.mark.parametrize(("text", "unit", "message"), [
    ("2 bananas", "m", "unknown unit in '2 bananas'"),
    ("3 kg", "m", "'3 kg' has the wrong kind of unit; expected something convertible to m"),
    ("100 lb", "N", "'100 lb' has the wrong kind of unit; expected something convertible to N"),
    ("0.1 rad", "m", "'0.1 rad' has the wrong kind of unit; expected something convertible to m (it contains an angle)"),
])
def test_without_a_near_spelling_the_message_is_as_it_was(text, unit, message):
    with pytest.raises(UnitError) as err:
        to_si(text, unit)
    assert err.value.message == message


def test_expansion_and_temperature_differences_get_a_spelling_too():
    with pytest.raises(UnitError, match=r"did you mean '12e-6 1/K'\?"):
        to_si("12e-6 /K", "1/K", delta=True)
    with pytest.raises(UnitError, match=r"did you mean '12e-6 1/K'\?"):
        to_si("12e-6 per K", "1/K", delta=True)
    with pytest.raises(UnitError, match=r"did you mean '50 degC'\?"):
        to_si("50 C", "K", delta=True)


def test_a_long_text_is_refused_without_a_search_for_spellings():
    with pytest.raises(UnitError) as err:
        to_si("5 " + "x" * 3000, "m")
    assert "did you mean" not in err.value.message


# ------------------------------------------------------- a difference where an absolute temperature is asked
@pytest.mark.parametrize("text", ["20 delta_degC", "50 Δ°C", "20 delta_degF"])
def test_a_temperature_difference_is_refused_where_a_temperature_is_asked(text):
    # it was read as that many kelvin: '20 delta_degC' became 20 K, which is -253 degC
    with pytest.raises(UnitError, match="is a temperature difference, and a temperature is asked here"):
        to_si(text, "K")
    with pytest.raises(ValidationError, match="is a temperature difference"):
        TypeAdapter(Temperature).validate_python(text)
    with pytest.raises(ValidationError, match="is a temperature difference"):
        Material(name="m", youngs_modulus=2e11, poisson_ratio=0.3, density=7850, reference_temperature=text)


def test_a_difference_is_still_read_where_a_difference_is_asked():
    assert TypeAdapter(TemperatureDelta).validate_python("20 delta_degC") == pytest.approx(20.0)
    assert to_si("50 Δ°C", "K", delta=True) == pytest.approx(50.0)
    assert to_si("5 K/mm", "K/m", delta=True) == pytest.approx(5000.0)
    assert to_si("23e-6 1/delta_degC", "1/K") == pytest.approx(23e-6)  # per degree is a difference by itself
