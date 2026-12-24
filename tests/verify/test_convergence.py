"""Observed order, Richardson extrapolation and the GCI on synthetic data with a known answer."""

import math

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.testing import box_mesh
from fea.verify.convergence import (
    GCI_SAFETY_THREE_GRID,
    GCI_SAFETY_TWO_GRID,
    characteristic_size,
    grid_convergence_index,
    observed_order,
    richardson_extrapolate,
    two_grid_convergence_index,
)


# =============================================================================== observed order
@pytest.mark.parametrize("p", [1.0, 2.0, 3.0, 4.5])
def test_observed_order_recovers_a_pure_power_law(p):
    h = np.array([0.4, 0.2, 0.1, 0.05])
    e = 3.7 * h**p
    res = observed_order(e, h, expected=p)
    assert abs(res.order - p) < 1e-12 and abs(res.fit_all - p) < 1e-12
    assert np.allclose(res.pairwise, p, atol=1e-12)
    assert np.isclose(res.constant, 3.7, rtol=1e-10)
    assert res.in_asymptotic_range and res.matches()


def test_observed_order_is_independent_of_input_order():
    h = np.array([0.05, 0.4, 0.1, 0.2])
    res = observed_order(2.0 * h**3, h)
    assert abs(res.order - 3.0) < 1e-12 and len(res.pairwise) == 3


def test_pre_asymptotic_data_is_flagged():
    """e = h^3 (1 + 5 h): the coarse pairs are far from 3, the fine pairs approach it."""
    h = 0.5 ** np.arange(1, 10)
    e = h**3 * (1 + 5 * h)
    coarse = observed_order(e[:3], h[:3], expected=3.0)
    fine = observed_order(e[-3:], h[-3:], expected=3.0)
    assert not coarse.in_asymptotic_range and not coarse.matches()
    assert fine.in_asymptotic_range and fine.matches()
    assert abs(fine.pairwise[-1] - 3.0) < abs(coarse.pairwise[-1] - 3.0)


def test_two_meshes_give_an_order_but_no_asymptotic_verdict():
    res = observed_order([8e-3, 1e-3], [0.2, 0.1])
    assert np.isclose(res.order, 3.0) and res.in_asymptotic_range is None
    with pytest.raises(InputError):
        res.matches()  # no expected order given


@pytest.mark.parametrize(
    ("errors", "sizes"),
    [([1.0], [1.0]), ([1.0, 0.0], [1.0, 0.5]), ([1.0, 0.5], [1.0, 1.0]), ([1.0, 0.5], [1.0, -0.5]), ([1.0, np.nan], [1, 0.5])],
)
def test_observed_order_rejects_bad_input(errors, sizes):
    with pytest.raises(InputError):
        observed_order(errors, sizes)


# =============================================================================== Richardson and GCI
def synthetic(f_exact, c, p, h):
    return [f_exact + c * hi**p for hi in h]


def test_gci_on_an_exact_power_law():
    f_exact, c, p, r = 12.5, -4.0, 2.0, 2.0
    f3, f2, f1 = synthetic(f_exact, c, p, [0.4, 0.2, 0.1])
    g = grid_convergence_index(f3, f2, f1, r, expected_order=2.0)
    assert np.isclose(g.order, 2.0, atol=1e-12)
    assert np.isclose(g.extrapolated, f_exact, rtol=1e-14)
    assert np.isclose(g.error_estimate, abs(c) * 0.1**2, rtol=1e-10)
    expected_band = GCI_SAFETY_THREE_GRID * abs((f1 - f2) / f1) / (r**p - 1)
    assert np.isclose(g.band, expected_band, rtol=1e-14)
    assert np.isclose(g.band_abs, expected_band * abs(f1), rtol=1e-14)
    assert g.convergence == "monotone" and g.in_asymptotic_range
    # Roache's ratio GCI_23 / (r^p GCI_12) reduces to f1 / f2 for an exact power law
    assert np.isclose(g.asymptotic_ratio, f1 / f2, rtol=1e-12)
    # the band covers the true error of the fine value
    assert abs(f1 - f_exact) <= g.band_abs


def test_gci_with_non_uniform_refinement_ratios():
    """Celik et al. (2008) order equation: exact data with r32 = 1.5, r21 = 2 recovers p."""
    f_exact, c, p = 1.0, 0.3, 2.7
    h = [0.6, 0.4, 0.2]
    f3, f2, f1 = synthetic(f_exact, c, p, h)
    g = grid_convergence_index(f3, f2, f1, (1.5, 2.0))
    assert np.isclose(g.order, p, atol=1e-9)
    assert np.isclose(g.extrapolated, f_exact, rtol=1e-12)


def test_order_is_recovered_for_any_ratio_pair():
    """The published fixed-point iteration failed on 24% of these series; the bracketed solve must not."""
    rng = np.random.default_rng(0)
    for _ in range(2000):
        r32, r21, p, c = rng.uniform(1.1, 3.0), rng.uniform(1.1, 3.0), rng.uniform(0.5, 5.0), rng.uniform(0.1, 1.0)
        h = [0.1 * r21 * r32, 0.1 * r21, 0.1]
        g = grid_convergence_index(*synthetic(10.0, c, p, h), (r32, r21), expected_order=p)
        assert g.convergence == "monotone" and g.in_asymptotic_range
        assert np.isclose(g.order, p, rtol=1e-8) and np.isclose(g.extrapolated, 10.0, rtol=1e-9)
        # the same power law with an error that changes sign on every mesh
        f = [10.0 + sign * c * hi**p for sign, hi in zip((1, -1, 1), h, strict=True)]
        osc = grid_convergence_index(*f, (r32, r21))
        assert osc.convergence == "oscillatory" and np.isclose(osc.order, p, rtol=1e-8)


def test_converging_series_may_change_more_on_the_last_refinement():
    """h = 0.26, 0.2, 0.1 at order 2: e21 > e32 only because the last step is larger; it still converges."""
    f3, f2, f1 = synthetic(10.0, 0.5, 2.0, [0.26, 0.2, 0.1])
    assert abs(f2 - f1) > abs(f3 - f2)
    g = grid_convergence_index(f3, f2, f1, (1.3, 2.0), expected_order=2.0)
    assert g.convergence == "monotone" and np.isclose(g.order, 2.0) and g.in_asymptotic_range


@pytest.mark.parametrize("r", [2.0, (1.5, 2.2)])
@pytest.mark.parametrize("p", [0.14, 1.0, 3.0, 9.3])
def test_the_roache_ratio_says_nothing_about_the_order(p, r):
    """With the order from the same three values the ratio is |f_fine / f_medium| for any order, so the
    in-range flag compares the observed order with the expected one instead."""
    r32, r21 = (r, r) if isinstance(r, float) else r
    f3, f2, f1 = synthetic(100.0, 0.1, p, [0.1 * r21 * r32, 0.1 * r21, 0.1])
    g = grid_convergence_index(f3, f2, f1, r, expected_order=3.0)
    assert np.isclose(g.asymptotic_ratio, abs(f1 / f2), rtol=1e-10)
    assert g.in_asymptotic_range is (p == 3.0)
    assert grid_convergence_index(f3, f2, f1, r).in_asymptotic_range is None  # nothing to judge it by


def test_growing_oscillation_is_divergent():
    g = grid_convergence_index(1.0, 1.01, 0.95, 2.0, expected_order=2.0)
    assert g.convergence == "divergent" and math.isinf(g.band) and g.in_asymptotic_range is False


def test_equal_fine_values_extrapolate_to_themselves():
    for g in (grid_convergence_index(2.1, 2.0, 2.0, 2.0), richardson_extrapolate([2.1, 2.0, 2.0], 2.0)):
        assert g.convergence == "converged" and g.extrapolated == 2.0 and g.band == 0.0


def test_gci_reproduces_the_celik_2008_worked_example():
    """Celik et al. (2008), J. Fluids Eng. 130:078001, Table 1, first column (published: p = 1.53,
    phi_ext = 6.1685, GCI_fine = 2.2%), with N = 18000, 8000, 4500 cells in 2D."""
    r21, r32 = math.sqrt(18000 / 8000), math.sqrt(8000 / 4500)
    g = grid_convergence_index(5.863, 5.972, 6.063, (r32, r21))
    assert abs(g.order - 1.53) < 0.005
    assert abs(g.extrapolated - 6.1685) < 5e-4
    assert abs(g.band - 0.022) < 5e-4


def test_gci_classifies_oscillatory_divergent_and_converged():
    osc = grid_convergence_index(1.10, 0.98, 1.005, 2.0)
    assert osc.convergence == "oscillatory" and osc.notes
    div = grid_convergence_index(1.00, 1.01, 1.05, 2.0)
    assert div.convergence == "divergent" and not div.in_asymptotic_range and math.isinf(div.band)
    same = grid_convergence_index(2.0, 2.0, 2.0, 2.0)
    assert same.convergence == "converged" and same.band == 0.0


def test_gci_flags_an_order_far_from_the_expected_one():
    f3, f2, f1 = synthetic(5.0, 1.0, 1.0, [0.4, 0.2, 0.1])
    g = grid_convergence_index(f3, f2, f1, 2.0, expected_order=3.0)
    assert np.isclose(g.order, 1.0) and not g.in_asymptotic_range and g.notes


def test_two_grid_gci_uses_safety_three():
    f_exact, c, p, r = 3.0, 0.5, 3.0, 2.0
    f2, f1 = synthetic(f_exact, c, p, [0.2, 0.1])
    g = two_grid_convergence_index(f2, f1, r, p)
    assert g.safety == GCI_SAFETY_TWO_GRID == 3.0
    assert np.isclose(g.band, 3.0 * abs((f1 - f2) / f1) / (r**p - 1), rtol=1e-14)
    assert np.isclose(g.extrapolated, f_exact, rtol=1e-14)
    assert g.in_asymptotic_range is None


def test_richardson_two_and_three_values():
    f_exact, c, p = -7.0, 2.0, 2.0
    f3, f2, f1 = synthetic(f_exact, c, p, [0.3, 0.15, 0.075])
    two = richardson_extrapolate([f2, f1], 2.0, order=2.0)
    three = richardson_extrapolate([f3, f2, f1], 2.0)
    assert np.isclose(two.extrapolated, f_exact, rtol=1e-13) and two.order == 2.0
    assert np.isclose(three.extrapolated, f_exact, rtol=1e-13) and np.isclose(three.order, 2.0)
    assert np.isclose(three.band, abs(f1 - f_exact) / abs(f1), rtol=1e-9)
    with pytest.raises(InputError):
        richardson_extrapolate([f2, f1], 2.0)  # two values need an assumed order


@pytest.mark.parametrize("r", [1.0, 0.5, -2.0, (2.0, 1.0)])
def test_refinement_ratio_must_exceed_one(r):
    with pytest.raises(InputError):
        grid_convergence_index(1.0, 1.1, 1.2, r)


def test_characteristic_size_of_a_box_mesh():
    mesh = box_mesh((2.0, 1.0, 1.0), (4, 2, 2))
    assert np.isclose(characteristic_size(mesh), (2.0 / mesh.n_tets) ** (1 / 3), rtol=1e-14)
    assert mesh.n_tets == 6 * 16
