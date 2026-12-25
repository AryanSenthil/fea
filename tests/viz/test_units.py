"""One formatter for every number in a picture: by SI unit for results, by quantity for setups."""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.viz import faces, style, units

SRC = Path(units.__file__).resolve().parents[2]


def test_both_families_use_it():
    assert style.format_value is units.format_value and faces.format_quantity is units.format_quantity and faces.format_vector is units.format_vector


@pytest.mark.parametrize(("value", "by_unit", "by_quantity", "text", "setup_text"), [
    (1.5e-4, "m", "length", "150 µm", "0.150 mm"),  # a drawing stays in mm, a result takes the unit that reads best
    (5e-7, "m", "length", "500 nm", "0.500 µm"),
    (0.0, "m", "length", "0 mm", "0 m"),
    (0.0, "Pa", "pressure", "0 MPa", "0 Pa"),
    (2.45e8, "Pa", "stress", "245 MPa", "245 MPa"),
    (1500.0, "N", "force", "1.50 kN", "1.50 kN"),
    (0.02, "s", "time", "20.0 ms", "20.0 ms"),
    (293.15, "K", "temperature", "20.0 °C", "20.0 °C"),
    (5e4, "W/m2", "heat_flux", "50.0 kW/m²", "50.0 kW/m²"),
    (1.0, "Hz", "frequency", "1.00 Hz", "1.00 Hz"),
    (9.80665, "m/s^2", "acceleration", "9.81 m/s²", "9.81 m/s²"),
    (0.02, "m/s2", "acceleration", "20.0 mm/s²", "0.0200 m/s²"),  # gravity stays in m/s²
    (999.9999999999999, "N", "force", "1.00 kN", "1.00 kN"),  # round-off below a step
])
def test_by_unit_and_by_quantity(value, by_unit, by_quantity, text, setup_text):
    assert units.format_value(value, by_unit) == text
    assert units.format_quantity(value, by_quantity) == setup_text


def test_fields_of_a_dynamic_result():
    assert [units.format_value(v, "m/s") for v in (0.0, 2e-3, 0.5, 5.0, 350.0)] == ["0 m/s", "2.00 mm/s", "500 mm/s", "5.00 m/s", "350 m/s"]
    assert [units.format_value(v, "m/s²") for v in (0.0, 0.5, 250.0, 5e4, 3.2e6)] == ["0 m/s²", "500 mm/s²", "250 m/s²", "50.0 km/s²", "3200 km/s²"]
    assert units.format_vector((0, 0, -4e4), "m/s^2") == "(0, 0, -40.0) km/s²"


def test_quantities_and_vectors():
    assert units.format_quantity(0.02, "area") == "20000 mm²" and units.format_quantity(3e-6, "volume") == "3.00 cm³"
    assert units.format_quantity(0.25, "mass") == "250 g" and units.format_quantity(12.0, "temperature_delta") == "12.0 K"
    assert units.format_vector((0, 1e-9, -1000), "force") == "(0, 0, -1.00) kN"
    assert units.format_vector(np.zeros(3), "N") == "(0, 0, 0) N" and units.format_vector((1, 0), "dimensionless") == "(1.00, 0)"
    with pytest.raises(InputError):
        units.format_quantity(1.0, "colour")


def test_rounding_happens_once():
    """2.345 MPa in Pa: times 1e-6 it is 2.3449999999999998 and would read 2.34."""
    assert units.format_value(2.345e6, "Pa") == f"{2.345:.2f} MPa" == "2.35 MPa"
    unit = units.display_unit("Pa", 2.345e6)
    assert unit.to_display(2.345e6) == 2.345 and np.array_equal(unit.to_display([1e6, 2.345e6]), [1.0, 2.345])
    assert unit.to_si(unit.to_display(2.345e6)) == pytest.approx(2.345e6)


def test_numbers():
    assert units.format_number(math.nan) == "nan" and units.format_number(-math.inf) == "-inf"
    assert units.format_number(1e-4) == "1.00e-04" and units.format_number(0.001234) == "0.00123" and units.format_number(1234567.0, 4) == "1.235e+06"


def test_a_setup_picture_and_the_study_text_change_units_at_the_same_size():
    """Lines of both stand in one legend: 0.5 N was '500 mN' in one and '0.5 N' in the other."""
    from fea.studies.describe import UNIT_LADDERS

    shared = ("length", "force", "pressure", "moment", "mass", "time", "frequency", "power", "heat_flux", "acceleration", "velocity", "temperature_delta")
    for quantity in shared:
        for size in (m * 10.0**e for e in range(-9, 10) for m in (1.01, 1.9, 2.1, 5.0, 9.9)):
            there = next(symbol for bound, symbol, _ in UNIT_LADDERS[quantity] if size < bound)
            assert units.display_unit(quantity, size).symbol == there, (quantity, size)
    assert units.format_quantity(0.5, "force") == "0.500 N" and units.format_quantity(5e-6, "mass") == "5.00 mg" and units.format_quantity(1.5, "length") == "1500 mm"
    assert units.format_value(0.5, "N") == "500 mN"  # a result still takes the unit that reads best


def test_loads_no_numpy():
    code = (f"import sys; sys.path.insert(0, r'{SRC}'); import fea.viz.units as u, fea.viz.info, fea.viz.helper; u.format_value(1.0, 'Pa'); "
            "u.format_vector((1.0, 2.0), 'N'); print([m for m in ('numpy', 'vtkmodules') if m in sys.modules])")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"
