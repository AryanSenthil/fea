"""Conversion factors are the same on every system: a whole power of a unit's size is the exact power, rounded once.

``float ** n`` is the C library's ``pow``. Where that is one unit in the last place off, '0.284 lb/in^3' and '490 lb/ft^3'
read one unit in the last place lower than elsewhere, and a study with such a density got another id on that machine.
"""

import math
from fractions import Fraction

import pytest

from fea.core.errors import UnitError
from fea.core.units import _Scale, from_si, to_si


@pytest.mark.parametrize("size", [0.9144, 0.3048, 1 / 36, 1 / 3, 1609.344, 0.001, 1000.0, 7000.0])
@pytest.mark.parametrize("power", [-4, -3, -2, -1, 1, 2, 3, 4])
def test_a_whole_power_of_a_size_is_the_exact_one_rounded_once(size, power):
    got = _Scale(size) ** power
    exact = Fraction(size) ** power  # exact in rational numbers
    assert abs(Fraction(got) - exact) <= Fraction(math.ulp(got)) / 2


def test_a_cubed_yard_is_the_nearest_float_and_a_root_still_reads():
    # 0.9144^-3 = 1.30795061931439238...; one C library gives ...3922, two hundred-millionths of a millionth lower
    assert _Scale(0.9144) ** -3 == 1.3079506193143924
    assert _Scale(4.0) ** 0.5 == 2.0
    assert _Scale(2.0) ** 40 == 2.0**40  # past the size that is worked out exactly


def test_densities_in_pounds():
    # 0.45359237 kg over 0.0254^3 m^3 is 27679.9047..., times 0.284; over 0.3048^3 m^3 it is 16.01846..., times 490
    assert to_si("0.284 lb/in^3", "kg/m^3") == 7861.092937697688
    assert to_si("490 lb/ft^3", "kg/m^3") == 7849.047053240472
    assert from_si(7861.092937697688, "lb/in^3", "kg/m^3") == pytest.approx(0.284, rel=1e-14)


def test_an_absurd_power_is_refused_at_once():
    with pytest.raises(UnitError):
        to_si("5 yd^99999999", "m")
