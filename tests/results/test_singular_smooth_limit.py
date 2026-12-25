"""From which angle a surface counts as smooth where a tangential load stops: the numbers beside SMOOTH_SURFACE_ANGLE_DEG, worked out again.

Plane strain, traction-free sides, interior angle a: the stress near the corner goes as r^m, with m the first root above 0 of
sin((1 + m) a) = -(1 + m) sin(a) (Williams 1952). On a flat side (a = 180 degrees) m is 0 and a step q in the tangential load gives a
logarithm: the stress along the side is (2 q / pi) ln(1 / r), so von Mises grows by (2/pi) ln 2 sqrt(1 - nu + nu^2) q per halving.
"""

import numpy as np
import pytest
from scipy.optimize import brentq

from fea.results import singular

NU = 0.3
FLAT = 2.0 / np.pi * np.log(2.0) * np.sqrt(1.0 - NU + NU**2)


def exponent(turn_deg: float) -> float:
    a = np.pi - np.radians(turn_deg)
    return brentq(lambda m: np.sin((1 + m) * a) + (1 + m) * np.sin(a), 1e-3, 0.75)


def growth(turn_deg: float, h_over_s: float = 1e-3) -> float:
    return FLAT * h_over_s ** exponent(turn_deg)


def test_the_numbers_beside_the_limit():
    assert pytest.approx(0.39, abs=0.005) == FLAT
    for turn, stated in ((10.0, 0.17), (15.0, 0.10), (20.0, 0.05), (30.0, 0.01)):
        assert growth(turn) == pytest.approx(stated, abs=0.0051), turn


def test_the_limit_is_where_the_peak_settles():
    turn = 180.0 - singular.SMOOTH_SURFACE_ANGLE_DEG
    assert turn == 20.0
    assert growth(turn) < 0.15 * FLAT < growth(turn - 5.0)
