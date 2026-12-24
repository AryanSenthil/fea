"""Error bands on synthetic series with a known order and exact answer, and the other band methods."""

import math

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.studies.errorband import (
    CalibrationPair,
    ErrorBand,
    QuickCalibration,
    calibrated_band,
    combine_bands,
    convergence_band,
    estimator_bands,
    leaving_out,
    mode_band,
    representative_size,
    solver_agreement_band,
    stated_band,
    temperature_band,
    unknown_band,
)
from fea.studies.gates import DEFAULTS, GateDefaults
from fea.verify import convergence as shared


def _series(exact, c, p, h, d=0.0):
    """f(h) = exact * (1 + c h^p + d h^(p+1)): a known order plus a higher-order term."""
    h = np.asarray(h, dtype=float)
    return exact * (1.0 + c * h**p + d * h ** (p + 1))


def _true_rel_error(band: ErrorBand, exact: float) -> float:
    return abs(band.value - exact) / abs(band.value)


# ----------------------------------------------------------------------------- three meshes
@pytest.mark.parametrize(("quantity", "p"), [("stress", 2.0), ("displacement", 3.0), ("frequency", 4.0)])
def test_three_mesh_asymptotic_contains_exact(quantity, p):
    h = [0.1, 0.2, 0.4]
    exact = 250.0
    f = _series(exact, 0.8, p, h, d=0.2)
    b = convergence_band(quantity, f, h)
    assert b.method == "gci_three_mesh" and b.convergence == "monotonic"
    assert b.asymptotic is True and b.safety_factor == 1.25
    assert b.observed_order == pytest.approx(p, rel=DEFAULTS.order_match_tolerance)
    true = _true_rel_error(b, exact)
    assert b.band >= true  # the band holds the exact answer
    assert b.band <= 6.0 * true  # and is not absurdly wide
    # the grid convergence index is the smaller part here; the least-squares fit at the formal order sets the band
    assert true <= b.parts["grid_convergence_index"] <= 3.0 * true
    assert b.band == b.parts["least_squares"] > b.parts["grid_convergence_index"]
    assert b.extrapolated == pytest.approx(exact, rel=0.2 * b.band)


def test_three_mesh_pure_power_law_nonuniform_ratios_is_exact():
    h = [0.1, 0.15, 0.3]  # r21 = 1.5, r32 = 2
    exact = -5.38
    f = _series(exact, 0.5, 2.0, h)
    b = convergence_band("stress", f, h)
    assert b.observed_order == pytest.approx(2.0, abs=1e-8)
    assert b.extrapolated == pytest.approx(exact, rel=1e-10)
    true = _true_rel_error(b, exact)
    assert b.parts["grid_convergence_index"] == pytest.approx(1.25 * true, rel=1e-8)  # GCI = Fs x true error here
    # the fit of a pure power law is exact: no scatter, and the band is its factor 3 times the true error
    assert b.parts["fit_extrapolated"] == pytest.approx(exact, rel=1e-10)
    assert b.band == pytest.approx(DEFAULTS.least_squares_safety * true, rel=1e-8)


def test_three_mesh_unequal_ratios_second_order_is_not_called_divergent():
    """Ratios 2.0 and 1.3: the changes shrink by less than 1, yet the series converges with order 2."""
    h = [0.1, 0.2, 0.26]
    exact = 7.0
    f = _series(exact, 0.5, 2.0, h)
    assert (f[1] - f[0]) / (f[2] - f[1]) > 1.0  # the finest change is the larger one: the old test said divergent
    b = convergence_band("stress", f, h)
    assert b.convergence == "monotonic" and b.asymptotic is True and b.safety_factor == 1.25
    assert b.observed_order == pytest.approx(2.0, abs=1e-6)
    assert b.extrapolated == pytest.approx(exact, rel=1e-9)
    assert b.parts["grid_convergence_index"] == pytest.approx(1.25 * _true_rel_error(b, exact), rel=1e-6)
    assert b.band == pytest.approx(3.0 * _true_rel_error(b, exact), rel=1e-6)


@pytest.mark.parametrize(("h", "p", "settles"), [
    ([0.1, 0.2, 0.26], 0.05, True),    # slow but converging: changes ratio just above ln r32 / ln r21
    ([0.1, 0.2, 0.26], -0.05, False),  # growing as the mesh is refined
    ([0.1, 0.13, 0.26], -0.3, False),  # ratios 1.3 then 2.0: the old test (e21/e32 >= 1) called this converging
    ([0.1, 0.2, 0.4], -0.4, False),
])
def test_three_mesh_divergence_limit_follows_the_refinement_ratios(h, p, settles):
    f = 3.0 + 2.0 * np.asarray(h) ** p
    b = convergence_band("stress", f, h)
    assert (b.convergence == "monotonic") is settles and (b.band is not None) is settles
    if not settles:
        assert b.convergence == "divergent" and "does not settle" in b.summary
        assert b.observed_order is None and "nan" not in b.model_dump_json().lower()


def test_three_mesh_shared_module_gets_the_expected_order_and_no_nan_reaches_json(monkeypatch):
    seen = {}
    real = shared.grid_convergence_index

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(shared, "grid_convergence_index", spy)
    h = [0.1, 0.2, 0.4]
    b = convergence_band("displacement", _series(2.0, 0.4, 3.0, h), h)
    assert seen["expected_order"] == 3.0
    assert seen["order_tolerance"] == pytest.approx(DEFAULTS.order_match_tolerance * 3.0)
    assert b.asymptotic is True
    monkeypatch.undo()
    assert ErrorBand(quantity="stress", band=math.nan, method="none", observed_order=math.nan, summary="x").band is None
    for series in ([1.0, 1.06, 1.01], 100.0 * np.array(h) ** -0.4, [2.0, 2.0, 2.0], [1.0, 1.02, 0.99]):
        text = convergence_band("stress", series, h).model_dump_json()
        assert "nan" not in text.lower() and "infinity" not in text.lower()


def test_every_band_says_how_it_was_obtained():
    h = [0.1, 0.2, 0.4]
    assert convergence_band("stress", _series(1.0, 0.5, 2.0, h), h).method_text == "3-mesh convergence study"
    assert convergence_band("stress", _series(1.0, 0.5, 2.0, h[:2]), h[:2]).method_text == "2-mesh convergence study"
    assert estimator_bands(0.03)[0].method_text == "error estimate on one mesh, an estimate rather than a bound"
    assert estimator_bands(0.03)[1].method_text == "error estimate on one mesh, rough"
    assert stated_band("temperature", 0.01, reason="hand check").method_text == "stated: hand check"
    assert calibrated_band("stress").method_text.startswith("unknown: ")
    assert unknown_band("stress", "the peak is singular").method_text == "unknown: the peak is singular"
    assert convergence_band("stress", 100.0 * np.array(h) ** -0.4, h).method_text.startswith(
        "unknown: the value does not settle")
    both = combine_bands([estimator_bands(0.03)[0], solver_agreement_band("stress", 1.0, 1.01)])["stress"]
    assert both.method_text == "error estimate on one mesh, an estimate rather than a bound plus solver agreement"


def test_monotone_series_index_is_the_shared_modules_with_our_safety_factor():
    for h in ([0.1, 0.15, 0.3], [0.05, 0.08, 0.2], [0.1, 0.2, 0.4]):
        f = _series(3.0, 0.7, 2.0, h, d=0.4)
        f1, f2, f3 = f
        b = convergence_band("stress", f, h)
        theirs = shared.grid_convergence_index(f3, f2, f1, (h[2] / h[1], h[1] / h[0]), safety=b.safety_factor)
        assert b.observed_order == pytest.approx(theirs.order, rel=1e-12)
        if b.asymptotic or b.observed_order <= 2.0:  # the observed order is the one used
            assert b.order_used == pytest.approx(theirs.order, rel=1e-12)
            assert b.parts["grid_convergence_index"] == pytest.approx(theirs.band, rel=1e-9)
            assert b.extrapolated == pytest.approx(theirs.extrapolated, rel=1e-9)
        else:  # clearly above the formal order: the band uses the formal order, which is wider
            assert b.order_used == 2.0 and b.parts["grid_convergence_index"] > theirs.band


def test_alternating_series_takes_its_order_and_limit_from_the_shared_module():
    """Errors of alternating sign: 16, 8, 11 on ratios 3 and 2 are 10 + 6, 10 - 2, 10 + 1 (order 1)."""
    values, sizes = [11.0, 8.0, 16.0], [1.0, 2.0, 6.0]
    theirs = shared.grid_convergence_index(16.0, 8.0, 11.0, (3.0, 2.0))
    assert theirs.convergence == "oscillatory" and theirs.extrapolated == pytest.approx(10.0)
    b = convergence_band("stress", values, sizes)
    assert b.convergence == "oscillatory" and b.asymptotic is False
    assert b.observed_order == pytest.approx(theirs.order) == pytest.approx(1.0)
    assert b.extrapolated == pytest.approx(10.0)  # not 14, which the monotone formula gives
    # the band is 3 x half the spread of the three values: at least 3 times the fitted error of the finest mesh
    assert b.band == pytest.approx(1.5 * 8.0 / 11.0)
    assert b.band >= DEFAULTS.oscillation_safety * theirs.error_estimate / 11.0
    assert "Errors of alternating sign fitted with order 1.00 put the converged value 9.1 percent" in b.detail
    # a swing that barely shrinks: the limit still lies between the last two values, well inside the band
    slow = convergence_band("stress", [10.0 + 0.90, 10.0 - 0.95, 10.0 + 1.0], [1.0, 2.0, 4.0])
    assert slow.convergence == "oscillatory" and slow.band >= 3.0 * abs(slow.extrapolated - slow.value) / abs(slow.value)
    # a swing that grows is refused, here and there
    assert convergence_band("stress", [1.0, 1.06, 1.01], [0.1, 0.2, 0.4]).convergence == "divergent"
    assert shared.grid_convergence_index(1.01, 1.06, 1.0, 2.0).convergence == "divergent"


def test_two_mesh_band_is_the_shared_modules():
    for f_fine, f_coarse, r, quantity, p in ((1.01, 1.04, 2.0, "stress", 2.0), (-3.0, -3.3, 1.5, "displacement", 3.0),
                                              (5.0, 5.0, 2.0, "frequency", 4.0), (2.0, 1.9, 1.2, "temperature", 3.0)):
        theirs = shared.two_grid_convergence_index(f_coarse, f_fine, r, DEFAULTS.two_mesh_order)  # the band: order 1
        formal = shared.two_grid_convergence_index(f_coarse, f_fine, r, p)  # the best guess of the limit: the formal order
        b = convergence_band(quantity, [f_fine, f_coarse], [1.0, r])
        assert b.method == "gci_two_mesh" and b.safety_factor == theirs.safety == 3.0 and b.order_used == 1.0
        assert b.band == pytest.approx(max(theirs.band, DEFAULTS.round_off_band), rel=1e-13, abs=0.0)
        assert b.band >= formal.band and b.extrapolated == pytest.approx(formal.extrapolated)
    # a zero value on the fine mesh: an absolute band there (not nan), an infinite relative one; no relative band here
    theirs = shared.two_grid_convergence_index(0.3, 0.0, 2.0, 2.0)
    assert theirs.band_abs == pytest.approx(0.3) and math.isinf(theirs.band)
    b = convergence_band("stress", [0.0, 0.3], [1.0, 2.0])
    assert b.band is None and "the finest-mesh value is zero" in b.summary and "inf" not in b.model_dump_json().lower()


def test_near_zero_order_series_agree_with_the_shared_module():
    # an order of 2.7e-14 is no convergence at all: divergent there (infinite band), no band here
    theirs = shared.grid_convergence_index(5 + 2.0**-44, 3, 2, (4, 2))
    assert theirs.convergence == "divergent" and math.isinf(theirs.band)
    b = convergence_band("stress", [2.0, 3.0, 5 + 2.0**-44], [1.0, 2.0, 8.0])
    assert b.band is None and b.convergence == "divergent" and "does not settle" in b.summary
    assert "inf" not in b.model_dump_json().lower() and "nan" not in b.model_dump_json().lower()
    # an order of 1e-6 is solved and used: the band is finite and enormous, as it is there
    p = 1e-6
    coarse = 3.0 + math.exp(p * math.log(2.0)) * math.expm1(p * math.log(4.0)) / math.expm1(p * math.log(2.0))
    theirs = shared.grid_convergence_index(coarse, 3.0, 2.0, (4, 2), safety=3.0)
    b = convergence_band("stress", [2.0, 3.0, coarse], [1.0, 2.0, 8.0])
    assert b.observed_order == pytest.approx(p, rel=1e-6) and b.order_used == pytest.approx(p, rel=1e-6)
    assert b.band == b.parts["grid_convergence_index"] == pytest.approx(theirs.band, rel=1e-9) and b.band > 1e5
    # a slow order is used as it is, not raised to 0.5: the band is the series' own power law times 3
    h = [0.1, 0.2, 0.4]
    for p in (0.05, 0.3):
        f = 3.0 + 2.0 * np.asarray(h) ** p
        theirs = shared.grid_convergence_index(f[2], f[1], f[0], 2.0, safety=3.0)
        b = convergence_band("stress", f, h)
        assert b.convergence == "monotonic" and b.safety_factor == 3.0
        assert b.observed_order == pytest.approx(theirs.order, rel=1e-6) == pytest.approx(p, rel=1e-3)
        assert b.order_used == pytest.approx(p, rel=1e-3)
        assert b.band == b.parts["grid_convergence_index"] == pytest.approx(theirs.band, rel=1e-6)
        assert b.band >= 3.0 * 0.999 * _true_rel_error(b, 3.0)  # 3 times the true error of this pure power law
        assert "inf" not in b.model_dump_json().lower()


def test_three_mesh_many_asymptotic_series_all_contain_exact():
    rng = np.random.default_rng(7)
    ratios = []
    for _ in range(400):
        p = float(rng.choice([2.0, 3.0]))
        q = "stress" if p == 2.0 else "displacement"
        h0 = float(rng.uniform(0.02, 0.08))
        r = float(rng.uniform(1.5, 2.0))
        h = [h0, h0 * r, h0 * r * float(rng.uniform(1.5, 2.0))]
        c = float(rng.uniform(-2.0, 2.0)) or 1.0
        d = float(rng.uniform(-0.5, 0.5)) * abs(c)
        exact = float(rng.uniform(-500.0, 500.0)) or 1.0
        b = convergence_band(q, _series(exact, c, p, h, d=d), h)
        if b.band is None:
            continue
        true = _true_rel_error(b, exact)
        ratios.append(b.band / true if true > 0 else math.inf)
        assert b.band >= true, (p, h, c, d, exact, b)
    assert len(ratios) > 380
    assert min(ratios) >= 1.0


def test_three_mesh_order_mismatch_uses_fs3_and_is_still_conservative():
    h = [0.1, 0.2, 0.4]
    exact = 100.0
    f = _series(exact, 0.3, 1.0, h)  # a stress converging at order 1 (reduced regularity)
    b = convergence_band("stress", f, h)
    assert b.asymptotic is False and b.safety_factor == 3.0
    assert b.observed_order == pytest.approx(1.0, abs=1e-9) and b.order_used == pytest.approx(1.0)
    assert "not clearly in the asymptotic range" in b.detail
    assert b.band >= _true_rel_error(b, exact)
    # super-convergent looking series: the formal order caps the order used
    g = _series(exact, 0.3, 3.0, h)
    b = convergence_band("stress", g, h)
    assert b.order_used == pytest.approx(2.0) and b.band >= _true_rel_error(b, exact)


# Measured on real solves (tests/studies/test_evidence_series.py): the peak von Mises stress of a smooth field on 2, 4
# and 8 elements a side, and the tip deflection of a cantilever 1, 2 and 4 elements deep.
SMOOTH_PEAK = ([7.01761e8, 6.93221e8, 6.92325e8], [0.5, 0.25, 0.125], 6.8853e8)
CANTILEVER_TIP = ([-1.87286e-4, -1.89830e-4, -1.90413e-4], [0.1, 0.05, 0.025])


def test_last_step_small_by_accident_the_least_squares_fit_sets_the_band():
    values, sizes, exact = SMOOTH_PEAK
    b = convergence_band("stress", values, sizes)
    true = abs(values[-1] - exact) / abs(values[-1])
    # the last refinement moved the peak by 0.13 percent only, and the index believes it
    assert b.convergence == "monotonic" and b.observed_order == pytest.approx(3.25, abs=0.05)
    assert b.parts["grid_convergence_index"] == pytest.approx(0.00129, abs=2e-5)
    assert true == pytest.approx(0.0055, abs=1e-4)  # 4.3 times the index
    # the fit of all three meshes at the element's order 2 does not: the band is 0.67 percent and holds
    assert b.band == b.parts["least_squares"] == pytest.approx(0.0067, abs=2e-4) and b.band >= true
    assert b.parts["fit_extrapolated"] == pytest.approx(6.909e8, rel=1e-3)
    assert b.summary == "Stress within about 0.7 percent (3-mesh convergence study)."
    assert "Grid convergence index 0.13 percent." in b.detail
    assert "A least-squares fit of the three meshes at order 2 puts the converged value" in b.detail
    assert b.detail.endswith("which sets the band.")


def test_slow_series_the_grid_convergence_index_sets_the_band():
    values, sizes = CANTILEVER_TIP
    b = convergence_band("displacement", values, sizes)
    # order 2.1 where the element's is 3 (a singular rim elsewhere): a fit at order 3 would be too hopeful
    assert b.observed_order == pytest.approx(2.13, abs=0.05) and b.safety_factor == 3.0
    assert b.parts["least_squares"] < b.parts["grid_convergence_index"] == b.band == pytest.approx(0.0027, abs=3e-4)
    assert b.detail.endswith("is the smaller figure, so the grid convergence index sets the band.")


def test_least_squares_part_uses_every_mesh_and_its_own_safety_factor():
    h = [0.05, 0.1, 0.2, 0.4]
    f = _series(1.0, 0.5, 2.0, h)
    three, four = convergence_band("stress", f[:3], h[:3]), convergence_band("stress", f, h)
    assert four.n_meshes == 3 and "The grid convergence index uses the three finest of 4 meshes." in four.detail
    assert "A least-squares fit of all 4 meshes at order 2" in four.detail
    assert four.parts["grid_convergence_index"] == pytest.approx(three.parts["grid_convergence_index"])
    assert four.band == pytest.approx(three.band, rel=1e-9)  # a pure power law: the fit is exact with 3 or 4 meshes
    noisy = list(f)
    noisy[3] *= 1.01  # the coarsest mesh is off the power law: the fit shows scatter, and the band grows
    wider = convergence_band("stress", noisy, h)
    assert wider.parts["grid_convergence_index"] == pytest.approx(four.parts["grid_convergence_index"])
    assert wider.band > 1.05 * four.band
    soft = convergence_band("stress", f, h, defaults=DEFAULTS.model_copy(update={"least_squares_safety": 1.0}))
    assert soft.band == soft.parts["grid_convergence_index"] == pytest.approx(1.25 / 3.0 * four.band, rel=1e-9)


def test_series_with_no_formal_order_fits_at_the_order_it_uses():
    h = [0.1, 0.2, 0.4]
    assert DEFAULTS.formal_order["heat_flux"] == DEFAULTS.formal_order["stress"] == 2.0  # a gradient, like stress
    b = convergence_band("reaction_force", _series(40.0, 0.3, 1.5, h), h)
    assert b.asymptotic is None and b.order_used == pytest.approx(1.5) and b.safety_factor == 3.0
    assert set(b.parts) == {"grid_convergence_index", "least_squares", "fit_extrapolated"}
    assert b.band == pytest.approx(b.parts["grid_convergence_index"], rel=1e-6)  # same order, same factor: they agree
    assert "at order 1.5" in b.detail


def test_three_mesh_non_monotonic_says_so():
    b = convergence_band("stress", [1.00, 1.02, 0.99], [0.1, 0.2, 0.4])
    assert b.convergence == "oscillatory" and b.asymptotic is False
    assert b.warnings and "not in the asymptotic range" in b.warnings[-1]
    assert b.band == pytest.approx(1.5 * 0.03)
    b = convergence_band("stress", [1.0, 1.06, 1.01], [0.1, 0.2, 0.4])  # swing grows (0.05, then 0.06): diverges
    assert b.band is None and b.convergence == "divergent"


def test_three_mesh_singular_series_has_no_band():
    h = np.array([0.1, 0.2, 0.4])
    f = 100.0 * h**-0.4  # peak stress at a re-entrant corner keeps rising
    b = convergence_band("stress", f, h)
    assert b.band is None and b.convergence == "divergent" and b.asymptotic is False
    assert "does not settle" in b.summary and "singularity" in b.detail


def test_three_mesh_edge_cases():
    b = convergence_band("stress", [2.0, 2.0, 2.0], [0.1, 0.2, 0.4])
    assert b.convergence == "converged" and b.band == DEFAULTS.round_off_band == 1e-9  # never reported as exactly zero
    assert "less than 0.001 percent" in b.summary and not b.parts
    b = convergence_band("stress", [0.0, 0.1, 0.2], [0.1, 0.2, 0.4])
    assert b.band is None and "zero" in b.summary
    # unsorted input is sorted finest first
    h = [0.4, 0.1, 0.2]
    f = _series(1.0, 0.5, 2.0, h)
    assert convergence_band("stress", f, h).value == pytest.approx(_series(1.0, 0.5, 2.0, [0.1])[0])
    # four meshes: the three finest are used
    h4 = [0.05, 0.1, 0.2, 0.4]
    b = convergence_band("stress", _series(1.0, 0.5, 2.0, h4), h4)
    assert b.n_meshes == 3 and "three finest of 4" in b.detail
    # meshes too alike
    h = [0.1, 0.11, 0.121]
    assert convergence_band("stress", _series(1.0, 0.5, 2.0, h), h).warnings
    # a quantity with no formal order: Fs 3 and a warning
    b = convergence_band("max_contact_pressure", _series(1.0, 0.5, 2.0, [0.1, 0.2, 0.4]), [0.1, 0.2, 0.4])
    assert b.safety_factor == 3.0 and b.asymptotic is None and b.warnings
    with pytest.raises(InputError):
        convergence_band("stress", [1.0], [0.1])
    with pytest.raises(InputError):
        convergence_band("stress", [1.0, 2.0], [0.1, 0.1])
    with pytest.raises(InputError):
        convergence_band("stress", [1.0, math.nan], [0.1, 0.2])


# ----------------------------------------------------------------------------- two meshes
def test_two_mesh_form_contains_exact_with_larger_safety_factor():
    h = [0.1, 0.2]
    exact = 40.0
    f = _series(exact, 1.0, 2.0, h, d=0.3)
    b = convergence_band("stress", f, h)
    assert b.method == "gci_two_mesh" and b.safety_factor == 3.0 and b.order_used == 1.0
    assert b.asymptotic is None and "cannot show the asymptotic range" in b.detail
    assert "assumes order 1, not the element's order 2" in b.detail and "agree by accident" in b.detail
    expected = 3.0 * abs((f[1] - f[0]) / f[0]) / (2.0**1 - 1.0)  # the change itself times 3 when the size halves
    assert b.band == pytest.approx(expected, rel=1e-12)
    assert b.band >= _true_rel_error(b, exact)
    assert b.extrapolated == pytest.approx((4.0 * f[0] - f[1]) / 3.0)  # still Richardson at the element's order
    assert convergence_band("thing", f, h).band is None  # no order to assume
    formal = convergence_band("stress", f, h, defaults=GateDefaults(two_mesh_order=2.0))  # the owner can change it
    assert formal.order_used == 2.0 and formal.band == pytest.approx(expected / 3.0, rel=1e-12)
    assert "assumes the element's order 2" in formal.detail
    assert convergence_band("stress", [5.0, 5.0], h).band == DEFAULTS.round_off_band  # equal values: the floor, not zero


def test_two_mesh_band_at_the_formal_order_missed_a_slow_series_and_order_one_holds_it():
    """A stress that converges with order 0.7 on coarse meshes (measured: 1 in 5 summary series was missed)."""
    h, exact = [0.1, 0.2], 100.0
    f = [exact + 80.0 * x**0.7 for x in h]
    true = abs(f[0] - exact) / f[0]
    old = convergence_band("stress", f, h, defaults=GateDefaults(two_mesh_order=2.0))
    assert old.band == pytest.approx((2.0**0.7 - 1.0) * true) and old.band < 0.63 * true  # 3 |e| / (2^2 - 1): too small
    new = convergence_band("stress", f, h)
    assert new.band == pytest.approx(3.0 * old.band) and new.band > 1.8 * true


def test_error_estimate_bands_are_never_stated_as_zero():
    stress, displacement = estimator_bands(0.0)
    assert stress.band == displacement.band == DEFAULTS.round_off_band
    stress, displacement = estimator_bands(1e-14, peak_error=3e-15)
    assert stress.band == displacement.band == 1e-9
    assert "band of the peak stress" in stress.detail


def test_representative_size():
    assert representative_size(1000, 1e-3) == pytest.approx(1e-2)
    with pytest.raises(InputError):
        representative_size(0, 1.0)


# ----------------------------------------------------------------------------- estimator
def test_estimator_bands_scale_as_expected():
    low = DEFAULTS.estimator_effectivity[0]
    assert DEFAULTS.estimator_effectivity == (0.73, 1.05)  # measured with patch recovery, see estimator_bands
    s, u = estimator_bands(0.04)
    assert s.quantity == "stress" and u.quantity == "displacement"
    assert s.band == pytest.approx(0.04 / low) and u.band == pytest.approx(0.04 / low)
    assert "0.73 to 1.05 (measured on test problems with patch recovery, not on this mesh)" in s.detail
    assert s.estimate_not_bound and "not a bound" in u.detail and "estimate" in s.summary
    s2, u2 = estimator_bands(0.08)
    assert s2.band == pytest.approx(2.0 * s.band) and u2.band == pytest.approx(2.0 * u.band)
    s3, _ = estimator_bands(0.04, effectivity=(0.5, 2.0))
    assert s3.band == pytest.approx(0.08) and "given by the caller" in s3.detail
    s4, u4 = estimator_bands(0.04, peak_error=0.10)
    assert s4.band == pytest.approx(0.10 / low) and u4.band == pytest.approx(u.band)
    assert not s.warnings and estimator_bands(0.4)[0].warnings
    with pytest.raises(InputError):
        estimator_bands(-0.1)
    with pytest.raises(InputError):
        estimator_bands(0.1, effectivity=(1.2, 0.8))


def test_mode_band_is_four_times_the_estimate_or_refused():
    for quantity in ("frequency", "buckling_factor"):
        b = mode_band(quantity, 0.002, 2.0, value=100.0)
        assert b.band == pytest.approx(4.0 * 0.002) and b.method == "estimator" and b.value == 100.0 and b.safety_factor == 4.0
        assert "rather than a bound" in b.summary and "lowest" in b.detail
    assert mode_band("frequency", 0.0, 3.0).band == DEFAULTS.round_off_band
    for estimate, across, why in ((0.002, 1.99, "fewer than 2 elements"), (0.002, None, "was not measured"),
                                  (0.1001, 5.0, "not resolved by this mesh (estimated error 10 percent)")):
        b = mode_band("buckling_factor", estimate, across)
        assert b.band is None and why in b.how and b.summary.startswith("Buckling factor band unknown: ")
    assert mode_band("frequency", 0.002, 1.0, defaults=GateDefaults(mode_min_through_thickness=1.0)).band is not None
    for bad in (-1.0, math.nan, math.inf):
        with pytest.raises(InputError):
            mode_band("frequency", bad, 2.0)


def test_temperature_band_is_a_share_of_the_span_over_the_absolute_temperature():
    b = temperature_band(0.02, 50.0, 350.0)
    assert b.band == pytest.approx(0.02 * 50.0 / 350.0) and "1 K on the highest temperature" in b.how and not b.warnings
    assert temperature_band(1e-9, 50.0, 350.0).band == pytest.approx(1e-4 * 50.0 / 350.0)  # the floor: the curved shape
    settled = temperature_band(0.02, 50.0, 350.0, unsettled=0.5)
    assert settled.band == pytest.approx(1.5 / 350.0) and "plus the 0.5 K by which the film iteration last changed" in settled.detail
    assert temperature_band(0.3, 0.0, 300.0).band == DEFAULTS.round_off_band  # one temperature everywhere
    assert "too coarse" in temperature_band(0.31, 50.0, 350.0).warnings[0]
    for bad in ((-0.1, 1.0, 300.0), (0.1, -1.0, 300.0), (0.1, 1.0, 0.0), (math.nan, 1.0, 300.0)):
        with pytest.raises(InputError):
            temperature_band(*bad)


# ----------------------------------------------------------------------------- quick calibration
def test_quick_band_refuses_to_invent_without_calibration():
    for cal in (None, QuickCalibration(quantity="stress")):
        b = calibrated_band("stress", cal)
        assert b.band is None and b.method == "quick_calibration"
        assert "does not invent" in b.summary
    zero = QuickCalibration(quantity="stress", pairs=[CalibrationPair(quick=1.0, accurate=0.0)])
    assert calibrated_band("stress", zero).band is None


def test_quick_band_from_calibration():
    pairs = [CalibrationPair(quick=q, accurate=a) for q, a in ((95, 100), (196, 200), (288, 300), (49, 50))]
    b = calibrated_band("stress", QuickCalibration(quantity="stress", pairs=pairs, source="4 brackets"))
    assert b.band == pytest.approx(1.5 * 0.05) and not b.warnings
    assert "low on average" in b.detail and "4 brackets" in b.detail
    thin = calibrated_band("stress", QuickCalibration(quantity="stress", pairs=pairs[:2]))
    assert thin.band == pytest.approx(3.0 * 0.05) and "Thin calibration" in thin.warnings[0]
    with pytest.raises(InputError):
        calibrated_band("displacement", QuickCalibration(quantity="stress", pairs=pairs))


# ----------------------------------------------------------------------------- solver agreement and combining
def test_solver_agreement_is_about_the_solver_only():
    a = np.array([[0.0, 0.0, 1.0e-3], [0.0, 2.0e-4, 5.0e-4]])
    b = a.copy()
    b[0, 2] += 1e-9
    s = solver_agreement_band("displacement", a, b, solver_a="in-house", solver_b="CalculiX")
    assert s.component == "solver" and s.band == pytest.approx(1e-6, rel=1e-5)
    assert "says nothing about mesh error" in s.detail and "discretisation" in s.not_covered
    alone = combine_bands([s])["displacement"]
    assert alone.band is None and "no mesh-error evidence" in alone.summary
    with pytest.raises(InputError):
        solver_agreement_band("displacement", a, b[:1])


def test_combine_is_conservative():
    gci = convergence_band("stress", _series(1.0, 0.5, 2.0, [0.1, 0.2, 0.4]), [0.1, 0.2, 0.4])
    est = estimator_bands(0.05)[0]
    solv = solver_agreement_band("stress", 1.0, 1.001)
    out = combine_bands([gci, est, solv, unknown_band("stress", "no calibration")])
    c = out["stress"]
    assert c.method == "combined" and c.component == "total"
    assert c.band == pytest.approx(max(gci.band, est.band) + solv.band)
    assert "added linearly" in c.detail
    assert set(c.members) == {"gci_three_mesh", "estimator", "solver_agreement", "none"}
    single = combine_bands([gci])
    assert single["stress"] is gci
    both = combine_bands([gci, estimator_bands(0.05)[1]])
    assert set(both) == {"stress", "displacement"}


def test_two_meshes_wider_than_the_estimate_on_the_finer_one_show_both_and_say_what_settles_it():
    """The replay case: a plate with a hole, 261.8 then 272.7 MPa on a 2.7 and a 1.8 mm mesh, and a peak that is resolved.

    One mesh gave 9.6 percent and passed; with the second mesh the card said 29 percent and warned, as if the finer mesh
    had made the result worse. The wider band still stands and is graded: the text now leads with both figures and with
    the third mesh that settles it.
    """
    from fea.studies.confidence import band_check

    two = convergence_band("stress", [272.7e6, 261.8e6], [1.8e-3, 2.7e-3])
    one = estimator_bands(0.05)[0]
    assert two.method == "gci_two_mesh" and two.band == pytest.approx(0.2398, abs=1e-3) and one.band == pytest.approx(0.05 / 0.73)
    c = combine_bands([two, one])["stress"]
    assert c.band == two.band and c.how == "2-mesh convergence study plus error estimate on one mesh, an estimate rather than a bound"
    assert c.detail.startswith("Two figures were found: about 24 percent from the two meshes and about 7 percent from the error estimate on "
                               "the finer mesh alone. The wider one is stated and graded: two meshes cannot show how fast the value settles, "
                               "so their band assumes that it settles slowly. A third mesh settles it: mesh the same geometry with smaller "
                               "elements once more and run this study on that mesh: three meshes show how fast the value settles, and the "
                               "band then rests on that instead of on an assumed order. Taken as the largest mesh-error band")
    assert "Also stress within" not in c.detail  # the estimate is not said twice
    graded, alone = band_check(c, "accurate"), band_check(two, "accurate")
    assert (graded.status, graded.value, graded.limit) == (alone.status, alone.value, alone.limit) == ("warn", two.band, 0.05)  # the grade is the same
    assert graded.message.startswith("Stress within about 24 percent (2-mesh convergence study plus error estimate on one mesh, an estimate "
                                     "rather than a bound). Two figures were found: about 24 percent from the two meshes and about 7 percent")
    # the estimate is the wider one: nothing to explain, and the text is as it was
    rough = combine_bands([two, estimator_bands(0.25)[0]])["stress"]
    assert rough.band == pytest.approx(0.25 / 0.73) and "Two figures were found" not in rough.detail
    assert "Also stress within about 24 percent (2-mesh convergence study)." in rough.detail
    # three meshes rest on the order they show: no such sentence
    three = combine_bands([convergence_band("stress", _series(1.0, 0.5, 2.0, [0.1, 0.2, 0.4]), [0.1, 0.2, 0.4]), estimator_bands(1e-4)[0]])["stress"]
    assert "Two figures were found" not in three.detail and "Also stress within" in three.detail


def test_bands_round_trip_json():
    bands = [
        convergence_band("stress", _series(1.0, 0.5, 2.0, [0.1, 0.2, 0.4]), [0.1, 0.2, 0.4]),
        convergence_band("stress", [1.0, 1.02, 0.99], [0.1, 0.2, 0.4]),
        convergence_band("stress", 100.0 * np.array([0.1, 0.2, 0.4]) ** -0.4, [0.1, 0.2, 0.4]),
        *estimator_bands(0.03), calibrated_band("stress"), stated_band("temperature", 0.01),
        solver_agreement_band("frequency", [10.0, 20.0], [10.0, 20.001]),
        *combine_bands([estimator_bands(0.03)[0], solver_agreement_band("stress", 1.0, 1.01)]).values(),
    ]
    for b in bands:
        again = ErrorBand.model_validate_json(b.model_dump_json())
        assert again == b


def test_calibration_round_trips_json():
    cal = QuickCalibration(quantity="stress", source="x", pairs=[CalibrationPair(quick=1.0, accurate=1.1, label="a")])
    assert QuickCalibration.model_validate_json(cal.model_dump_json()) == cal


def test_a_series_that_does_not_settle_outranks_every_other_figure():
    series = convergence_band("stress", [130.0, 115.0, 105.0], [0.5, 1.0, 2.0])  # each halving changes it more
    estimate = estimator_bands(0.03)[0]
    assert series.band is None and series.convergence == "divergent" and estimate.band is not None
    both = combine_bands([estimate, series])["stress"]
    assert both.band is None and both.convergence == "divergent" and both.method == "combined"
    assert both.how == series.how and "does not settle" in both.summary
    assert "outranks every other figure" in both.detail and "Not used: stress within about 5 percent" in both.detail
    # a band that is unknown only for want of evidence does not outrank a real figure
    kept = combine_bands([estimate, unknown_band("stress", "no evidence was given")])["stress"]
    assert kept.band == pytest.approx(estimate.band)
    # ... and a singularity found some other way can be marked the same way
    marked = unknown_band("stress", "the peak sits on a suspected singularity", convergence="divergent")
    assert combine_bands([marked, convergence_band("stress", [100.0, 101.0, 103.0], [0.5, 1.0, 2.0])])["stress"].band is None


def test_a_band_names_the_error_sources_it_leaves_out():
    mesh_only = convergence_band("temperature", [350.0, 350.4, 352.0], [0.5, 1.0, 2.0])
    films = "the film coefficients, which alone put the highest temperature between 59.9 and 63.7 degC"
    band = leaving_out(mesh_only, "film coefficients", films + ".", low=333.05, high=336.85, unit="K")
    assert band.band == mesh_only.band and mesh_only.other_errors == [] and mesh_only.also == ""
    assert band.other_errors == [{"source": "film coefficients", "text": films, "low": 333.05, "high": 336.85, "unit": "K"}]
    assert band.also == films
    assert band.full_summary == mesh_only.summary.rstrip(".") + f"; not in this band: {films}."
    assert band.method_text == f"3-mesh convergence study; not in this band: {films}"
    # a second source is added; naming a source again replaces its entry
    two = leaving_out(band, "contact resistance", "the thermal resistance of the joints, which is not modelled")
    assert [e["source"] for e in two.other_errors] == ["film coefficients", "contact resistance"]
    assert "low" not in two.other_errors[1]  # not measured: no range
    assert two.also == f"{films}; the thermal resistance of the joints, which is not modelled"
    again = leaving_out(two, "film coefficients", "the film coefficients")
    assert [e["text"] for e in again.other_errors] == ["the thermal resistance of the joints, which is not modelled",
                                                       "the film coefficients"]
    for other in (unknown_band("temperature", "no evidence was given"), solver_agreement_band("temperature", 350.0, 350.1)):
        assert combine_bands([two, other])["temperature"].other_errors == two.other_errors  # combining never drops them
    assert combine_bands([band, two])["temperature"].other_errors == two.other_errors  # and never lists one twice
    assert ErrorBand.model_validate_json(two.model_dump_json()) == two
    for bad in ({"source": "", "text": "x"}, {"source": "films", "text": " "},
                {"source": "films", "text": "x", "low": 1.0}, {"source": "films", "text": "x", "low": 2.0, "high": 1.0, "unit": "K"},
                {"source": "films", "text": "x", "low": 1.0, "high": 2.0}, {"source": "films", "text": "x", "low": 1.0, "high": math.nan, "unit": "K"}):
        with pytest.raises(InputError) as caught:
            leaving_out(mesh_only, bad.pop("source"), bad.pop("text"), **bad)
        assert caught.value.code == "bad_error_source"


