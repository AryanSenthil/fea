"""One test (or more) per finding of the independent review of ``fea.verify.mms``, numbered M1..M18 as there (it is not in the repository).

Every expected number is worked out here from the definition (a series with a known limit, an exact
integral, a hand calculation), not taken from the code under test.
"""

import inspect
import math

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.mesh import Mesh
from fea.core.testing import box_mesh
from fea.fem.shape import TET10_NODES
from fea.verify import convergence as cv
from fea.verify import mms


def _one_element(curved: bool) -> Mesh:
    """The reference TET10, straight or mapped by z = zeta (1 + xi) (corners unchanged, Jacobian 1 + xi)."""
    nodes = TET10_NODES.copy()
    if curved:
        nodes[:, 2] = TET10_NODES[:, 2] * (1.0 + TET10_NODES[:, 0])
    return Mesh(nodes=nodes, tets=np.arange(10, dtype=np.int32)[None], tet_body=np.ones(1, dtype=np.int32),
                tris=np.zeros((0, 6), dtype=np.int32), tri_face=np.zeros(0, dtype=np.int32),
                tri_tet=np.zeros(0, dtype=np.int32), tri_local=np.zeros(0, dtype=np.int8))


# ------------------------------------------------------------------------------------------------ M1
def test_m1_oscillatory_extrapolation_uses_the_alternating_error():
    """Values 16, 8, 11 on sizes 6h, 2h, h: limit 10, errors +6, -2, +1 (order 1, alternating sign)."""
    est = cv.grid_convergence_index(16, 8, 11, (3, 2))
    assert est.convergence == "oscillatory" and est.order == pytest.approx(1.0, abs=1e-12)
    assert est.extrapolated == pytest.approx(10.0, rel=1e-13)
    assert est.error_estimate == pytest.approx(1.0, rel=1e-12)
    # the band keeps Roache's denominator r^p - 1, which is the larger (conservative) one, and says so
    assert est.band_abs == pytest.approx(1.25 * 3.0 / (2.0 - 1.0), rel=1e-12)
    assert est.band == pytest.approx(est.band_abs / 11.0, rel=1e-13)
    assert est.band_abs > 1.25 * est.error_estimate
    assert any("oscillatory" in n and "conservative" in n for n in est.notes)
    rich = cv.richardson_extrapolate([16, 8, 11], (3, 2))
    assert rich.extrapolated == pytest.approx(10.0, rel=1e-13) and rich.error_estimate == pytest.approx(1.0, rel=1e-12)
    assert rich.band == pytest.approx(1.0 / 11.0, rel=1e-12)
    given = cv.richardson_extrapolate([16, 8, 11], (3, 2), order=1.0)
    assert given.convergence == "oscillatory" and given.extrapolated == pytest.approx(10.0, rel=1e-13)


@pytest.mark.parametrize(("p", "ratios"), [(1.0, (2.0, 2.0)), (2.0, (1.5, 2.5)), (3.3, (2.0, 1.3)), (0.4, (3.0, 2.0))])
def test_m1_oscillatory_series_with_a_known_limit(p, ratios):
    limit, c, h1 = -7.25, 0.9, 0.1
    h2, h3 = h1 * ratios[1], h1 * ratios[1] * ratios[0]
    f3, f2, f1 = limit + c * h3**p, limit - c * h2**p, limit + c * h1**p
    est = cv.grid_convergence_index(f3, f2, f1, ratios)
    assert est.convergence == "oscillatory" and est.order == pytest.approx(p, rel=1e-10)
    assert est.extrapolated == pytest.approx(limit, rel=1e-11)
    assert est.error_estimate == pytest.approx(c * h1**p, rel=1e-9)
    assert est.band_abs >= est.error_estimate  # the reported band covers the true error


def test_m1_monotone_series_is_unchanged():
    limit, c, p = 12.5, -4.0, 2.0
    f3, f2, f1 = (limit + c * h**p for h in (0.45, 0.15, 0.1))
    est = cv.grid_convergence_index(f3, f2, f1, (3.0, 1.5))
    assert est.convergence == "monotone" and est.extrapolated == pytest.approx(limit, rel=1e-13)
    assert est.error_estimate == pytest.approx(abs(c) * 0.1**p, rel=1e-10)
    assert est.band_abs == pytest.approx(1.25 * est.error_estimate, rel=1e-12)


# ------------------------------------------------------------------------------------------------ M2
def test_m2_two_grid_absolute_band_at_a_zero_fine_value():
    est = cv.two_grid_convergence_index(1, 0, 2, 2)
    assert est.extrapolated == pytest.approx(-1.0 / 3.0, rel=1e-15)
    assert est.band_abs == pytest.approx(3.0 * 1.0 / (2.0**2 - 1.0), rel=1e-15)  # = 1
    assert est.band == math.inf  # a relative band of a zero value has no meaning
    assert est.error_estimate == pytest.approx(1.0 / 3.0, rel=1e-15)


# ------------------------------------------------------------------------------------------------ M3
def test_m3_richardson_correction_is_not_lost_to_rounding():
    tiny = 2.0**-52
    est = cv.richardson_extrapolate([1 + tiny, 1], 2, order=3)
    assert est.error_estimate == pytest.approx(tiny / 7.0, rel=1e-14, abs=0.0)
    assert est.band == pytest.approx(tiny / 7.0, rel=1e-14, abs=0.0)
    two = cv.two_grid_convergence_index(1 + tiny, 1, 2, 3)
    assert two.error_estimate == pytest.approx(tiny / 7.0, rel=1e-14, abs=0.0)
    assert two.band_abs == pytest.approx(3.0 * tiny / 7.0, rel=1e-14, abs=0.0)
    three = cv.grid_convergence_index(1 + 5 * tiny, 1 + tiny, 1, 2)  # differences 4 : 1, order 2
    assert three.order == pytest.approx(2.0, rel=1e-12)
    assert three.error_estimate == pytest.approx(tiny / 3.0, rel=1e-12, abs=0.0)


# ------------------------------------------------------------------------------------------------ M4
def test_m4_an_order_below_the_cutoff_is_not_reported_as_an_order():
    """u = 2^p solves u (u + 1) = 2 + 2^-44: the order is 2.7e-14, no convergence in any useful sense."""
    est = cv.grid_convergence_index(4 + 2.0**-44, 2, 1, (4, 2))
    assert est.convergence == "divergent" and math.isnan(est.order)
    assert est.band == math.inf and est.band_abs == math.inf and math.isnan(est.extrapolated)
    assert est.in_asymptotic_range is False
    assert any("no positive observed order" in n for n in est.notes)
    rich = cv.richardson_extrapolate([4 + 2.0**-44, 2, 1], (4, 2))
    assert rich.convergence == "divergent" and math.isnan(rich.extrapolated)


def test_m4_a_small_order_above_the_cutoff_is_solved_accurately():
    p = 1e-6
    f1, f2 = 0.0, 1.0
    # ratios (4, 2): e32 / e21 = r21^p (r32^p - 1) / (r21^p - 1), written with expm1 so the data keep their digits
    f3 = f2 + math.exp(p * math.log(2.0)) * math.expm1(p * math.log(4.0)) / math.expm1(p * math.log(2.0))
    est = cv.grid_convergence_index(f3, f2, f1, (4, 2))
    assert est.convergence == "monotone" and est.order == pytest.approx(p, rel=1e-6)
    assert est.band_abs == pytest.approx(1.25 / math.expm1(est.order * math.log(2.0)), rel=1e-12)


# ------------------------------------------------------------------------------------------------ M5
def test_m5_two_grid_power_difference_is_stable():
    est = cv.two_grid_convergence_index(2, 1, 2, 1e-20)
    assert est.band_abs == pytest.approx(3.0 / (1e-20 * math.log(2.0)), rel=1e-12)
    big = cv.two_grid_convergence_index(2, 1, 2, 5000.0)  # 2^5000 overflows: the correction is zero
    assert big.band_abs == 0.0 and big.extrapolated == 1.0
    usual = cv.two_grid_convergence_index(1.04, 1.01, 2.0, 2.0)
    assert usual.band == pytest.approx(3.0 * abs((1.01 - 1.04) / 1.01) / 3.0, rel=1e-13)


# ------------------------------------------------------------------------------------------------ M6
def test_m6_max_error_does_not_hide_nan():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    nodes = mesh.nodes

    def nan_between_nodes(p):
        on_node = (np.abs(p[..., None, :] - nodes).sum(axis=-1) < 1e-12).any(axis=-1)
        return np.where(on_node, 0.0, np.nan)

    assert math.isnan(mms.max_error(mesh, np.zeros(mesh.n_nodes), nan_between_nodes))
    assert math.isnan(mms.max_error(mesh, np.zeros(mesh.n_nodes), nan_between_nodes, relative=True))
    field = mms.thermal_field(300 + mms.X, conductivity=1)
    u = np.asarray(field.temperature(mesh.nodes)).copy()
    assert mms.max_error(mesh, u, field) == pytest.approx(0.0, abs=1e-12)
    u[3] = np.nan
    assert math.isnan(mms.max_error(mesh, u, field))


# ------------------------------------------------------------------------------------------------ M7
def test_m7_fields_cannot_be_changed_after_their_forcing_terms_are_derived():
    f = mms.thermal_field(300 + mms.X, conductivity=1)
    with pytest.raises(AttributeError):
        f.temperature_expr = 300 + mms.X**2  # the source would stay at zero; -2 W/m^3 is needed
    with pytest.raises(AttributeError):
        f.conductivity = 5
    assert float(f.heat_source(np.array([0.5, 0.0, 0.0]))) == 0.0
    quad = mms.thermal_field(300 + mms.X**2, conductivity=1)
    assert float(quad.heat_source(np.array([0.5, 0.0, 0.0]))) == pytest.approx(-2.0)
    assert float(quad.temperature(np.array([0.5, 0.0, 0.0]))) == pytest.approx(300.25)
    e = mms.elastic_field((mms.X, 0, 0), youngs_modulus=1, poisson_ratio=0.25)
    with pytest.raises(AttributeError):
        e.displacement_expr = (mms.X**2, 0, 0)
    with pytest.raises(AttributeError):
        e.youngs_modulus = 2
    assert e.equilibrium_residual() == mms.sp.zeros(3, 1)
    assert np.allclose(e.strain(np.zeros(3)), [1, 0, 0, 0, 0, 0])


# ------------------------------------------------------------------------------------------------ M8
def test_m8_relative_norms_refuse_a_zero_reference():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    uniform = mms.thermal_field(300, conductivity=1)  # no gradient: zero energy norm
    with pytest.raises(InputError) as err:
        mms.energy_error(mesh, np.full(mesh.n_nodes, 300.0), uniform, relative=True)
    assert err.value.code == "zero_reference"
    assert mms.energy_error(mesh, np.full(mesh.n_nodes, 300.0), uniform) == pytest.approx(0.0, abs=1e-9)
    still = mms.elastic_field((0, 0, 0), youngs_modulus=1, poisson_ratio=0.3)
    with pytest.raises(InputError):
        mms.l2_error(mesh, np.zeros(mesh.n_dof), still, relative=True)
    with pytest.raises(InputError):
        mms.max_error(mesh, np.zeros(mesh.n_dof), still, relative=True)
    rigid = mms.elastic_field((1, 0, 0), youngs_modulus=1, poisson_ratio=0.3)  # rigid translation: zero strain energy
    with pytest.raises(InputError):
        mms.energy_error(mesh, np.tile([1.0, 0.0, 0.0], mesh.n_nodes), rigid, relative=True)
    assert mms.l2_error(mesh, np.tile([1.0, 0.0, 0.0], mesh.n_nodes), rigid, relative=True) == pytest.approx(0.0, abs=1e-12)


# ------------------------------------------------------------------------------------------------ M9
@pytest.mark.parametrize("safety", [-1.0, 0.0, 0.5, math.nan, math.inf])
def test_m9_safety_factor_must_be_finite_and_at_least_one(safety):
    with pytest.raises(InputError):
        cv.two_grid_convergence_index(4, 1, 2, 2, safety=safety)
    with pytest.raises(InputError):
        cv.two_grid_convergence_index(1, 1, 2, 2, safety=safety)  # also when the values are equal
    with pytest.raises(InputError):
        cv.grid_convergence_index(8, 2, 1, 2, safety=safety)
    with pytest.raises(InputError):
        cv.grid_convergence_index(8, 1, 1, 2, safety=safety)


def test_m9_safety_of_one_is_allowed():
    assert cv.two_grid_convergence_index(4, 1, 2, 2, safety=1.0).band_abs == pytest.approx(1.0)
    assert cv.grid_convergence_index(7, 3, 1, 2, safety=1.0).band_abs == pytest.approx(2.0)


# ------------------------------------------------------------------------------------------------ M10
@pytest.mark.parametrize("order", [-1.0, 0.0, math.nan, math.inf])
def test_m10_an_assumed_order_must_be_finite_and_positive(order):
    with pytest.raises(InputError):
        cv.richardson_extrapolate([2, 1], 2, order=order)
    with pytest.raises(InputError):
        cv.richardson_extrapolate([4, 2, 1], 2, order=order)
    with pytest.raises(InputError):
        cv.two_grid_convergence_index(2, 1, 2, order)


# ------------------------------------------------------------------------------------------------ M11
def test_m11_a_component_major_displacement_array_is_refused():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    n = mesh.n_nodes
    field = mms.elastic_field((1, 0, 0), youngs_modulus=1, poisson_ratio=0.3)
    node_major = np.tile([1.0, 0.0, 0.0], (n, 1))
    assert mms.max_error(mesh, node_major, field) == pytest.approx(0.0, abs=1e-14)
    assert mms.max_error(mesh, node_major.ravel(), field) == pytest.approx(0.0, abs=1e-14)
    for bad in (np.vstack([np.ones(n), np.zeros(n), np.zeros(n)]), node_major.reshape(1, -1), node_major.reshape(-1, 1)):
        with pytest.raises(InputError):
            mms.max_error(mesh, bad, field)
        with pytest.raises(InputError):
            mms.l2_error(mesh, bad, field)
        with pytest.raises(InputError):
            mms.energy_error(mesh, bad, field)


def test_m11_callable_fields_take_node_major_arrays_only():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    n = mesh.n_nodes

    def exact(p):
        return np.stack([np.ones(p.shape[:-1]), np.zeros(p.shape[:-1])], axis=-1)

    good = np.tile([1.0, 0.0], (n, 1))
    assert mms.max_error(mesh, good, exact) == pytest.approx(0.0, abs=1e-14)
    assert mms.max_error(mesh, good.ravel(), exact) == pytest.approx(0.0, abs=1e-14)
    with pytest.raises(InputError):
        mms.max_error(mesh, good.T.copy(), exact)  # (2, n): components first
    with pytest.raises(InputError):
        mms.max_error(mesh, np.ones(n + 1), lambda p: np.ones(p.shape[:-1]))


# ------------------------------------------------------------------------------------------------ M12
def test_m12_characteristic_size_uses_the_volume_of_curved_elements():
    """z = zeta (1 + xi): the volume is the integral of 1 + xi over the reference tetrahedron, 1/6 + 1/24 = 5/24."""
    curved = _one_element(curved=True)
    assert float(curved.corner_volumes().sum()) == pytest.approx(1.0 / 6.0, rel=1e-14)  # corners do not move
    assert cv.characteristic_size(curved) == pytest.approx((5.0 / 24.0) ** (1.0 / 3.0), rel=1e-13)
    assert cv.characteristic_size(_one_element(curved=False)) == pytest.approx((1.0 / 6.0) ** (1.0 / 3.0), rel=1e-13)
    box = box_mesh((2.0, 1.0, 1.0), (4, 2, 2))
    assert cv.characteristic_size(box) == pytest.approx((2.0 / box.n_tets) ** (1.0 / 3.0), rel=1e-14)


# ------------------------------------------------------------------------------------------------ M13
def test_m13_two_values_take_exactly_one_ratio():
    with pytest.raises(InputError):
        cv.richardson_extrapolate([4, 1], [2, 3], order=2)
    with pytest.raises(InputError):
        cv.richardson_extrapolate([4, 1], [], order=2)
    one = cv.richardson_extrapolate([4, 1], [2], order=2)
    assert one.extrapolated == pytest.approx(0.0, abs=1e-15)
    assert cv.richardson_extrapolate([4, 1], 2, order=2).extrapolated == one.extrapolated


# ------------------------------------------------------------------------------------------------ M14
def test_m14_negative_polynomial_temperature_degree_is_refused():
    with pytest.raises(InputError):
        mms.polynomial_temperature(degree=-1)
    constant = mms.polynomial_temperature(degree=0)
    assert constant.free_symbols == set() and mms.sp.degree(mms.polynomial_temperature(degree=3), mms.X) == 3


# ------------------------------------------------------------------------------------------------ M15
def test_m15_quadratic_reproduction_needs_straight_sided_elements():
    """z^2 on the element z = zeta (1 + xi) is zeta^2 (1 + xi)^2 in reference coordinates: degree 4, not in TET10."""

    def z_squared(p):
        return p[..., 2] ** 2

    straight, curved = _one_element(curved=False), _one_element(curved=True)
    assert mms.max_error(straight, z_squared(straight.nodes), z_squared) < 1e-14
    assert mms.max_error(curved, z_squared(curved.nodes), z_squared) > 1e-3
    for fn in (mms.polynomial_displacement, mms.polynomial_temperature):
        assert "straight" in fn.__doc__


# ------------------------------------------------------------------------------------------------ M16
def test_m16_body_quadrature_claim_is_about_the_source_degree():
    f = mms.thermal_field(300 + mms.X**4, conductivity=1 + mms.X**4)
    assert mms.sp.degree(mms.sp.expand(f.source_expr), mms.X) == 6  # degree-4 temperature, degree-6 source
    comment = inspect.getsource(mms).split("BODY_QUAD_DEGREE = ")[0].rsplit("#: Coordinates", 1)[1]
    assert "source" in comment and "constant" in comment
    # with constant conductivity a degree-4 temperature has a degree-2 source: the load vector is exact
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    exact_field = mms.thermal_field(300 + mms.X**4, conductivity=2)
    load = mms.heat_source_vector(mesh, exact_field)
    assert float(load.sum()) == pytest.approx(-2.0 * 12.0 / 3.0, rel=1e-12)  # integral of -24 x^2 over the unit cube


# ------------------------------------------------------------------------------------------------ M17
def test_m17_asymptotic_ratio_identity_holds_for_monotone_series_only():
    f3, f2, f1 = (12.5 - 4.0 * h**2 for h in (0.45, 0.15, 0.1))
    mono = cv.grid_convergence_index(f3, f2, f1, (3.0, 1.5))
    assert mono.asymptotic_ratio == pytest.approx(abs(f1 / f2), rel=1e-11)
    osc = cv.grid_convergence_index(16, 8, 11, (3, 2))
    assert osc.asymptotic_ratio == pytest.approx(11.0 / 12.0, rel=1e-12)  # not |f_fine / f_medium| = 11/8
    doc = " ".join(cv.grid_convergence_index.__doc__.split())
    assert "monotone convergence it equals |f_fine / f_medium|" in doc
    assert "|q|" in " ".join(cv._solve_order.__doc__.split())


# ------------------------------------------------------------------------------------------------ M18
def test_m18_no_positive_order_is_not_called_moving_apart():
    est = cv.grid_convergence_index(4, 2, 1, (8, 2))  # differences 2 then 1: shrinking, yet no power law fits
    assert est.convergence == "divergent" and est.band == math.inf
    assert any("no positive observed order" in n for n in est.notes)
    assert not any("move apart" in n for n in est.notes)
    apart = cv.grid_convergence_index(1, 2, 4, 2)  # differences 1 then 2: growing
    assert apart.convergence == "divergent" and any("no positive observed order" in n for n in apart.notes)


# ------------------------------------------------------------------------------------------------ extras
# Defects of the same kinds found on a fresh read of the two modules (not in the review).
def test_extra_convergence_results_are_strict_json():
    import json

    cases = {
        "divergent": cv.grid_convergence_index(1, 2, 4, 2),  # order and extrapolated nan, band inf
        "converged": cv.grid_convergence_index(3, 1, 1, 2),  # order nan
        "zero fine value": cv.two_grid_convergence_index(1, 0, 2, 2),  # relative band inf
        "ordinary": cv.grid_convergence_index(7, 3, 1, 2),
    }
    for est in cases.values():
        assert json.loads(json.dumps(est.to_dict(), allow_nan=False))["convergence"] == est.convergence
    assert cases["divergent"].to_dict()["band"] is None and cases["divergent"].band == math.inf
    assert cases["zero fine value"].to_dict()["band_abs"] == pytest.approx(1.0)
    assert cases["ordinary"].to_dict()["order"] == pytest.approx(1.0)
    order = cv.observed_order([8e-3, 1e-3], [0.2, 0.1])
    assert json.loads(json.dumps(order.to_dict(), allow_nan=False))["order"] == pytest.approx(3.0)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_extra_field_builders_refuse_a_length_scale_that_is_not_positive(bad):
    for call in (
        lambda: mms.polynomial_displacement(length=bad),
        lambda: mms.polynomial_temperature(length=bad),
        lambda: mms.trigonometric_displacement(wavelength=bad),
        lambda: mms.trigonometric_displacement(decay_length=bad),
        lambda: mms.exponential_displacement(length=bad),
        lambda: mms.trigonometric_temperature(wavelength=bad),
        lambda: mms.exponential_temperature(length=bad),
        lambda: mms.vanishing_on_faces(mms.X, ["x0"], size=(bad, 1.0, 1.0)),
    ):
        with pytest.raises(InputError):
            call()


def test_extra_film_load_and_component_counts_are_checked():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    elastic = mms.elastic_field((mms.X, 0, 0), youngs_modulus=1, poisson_ratio=0.3)
    with pytest.raises(InputError):
        mms.film_load_vector(mesh, [1], elastic, 10.0)

    def three_components(p):
        return np.stack([p[..., 0], p[..., 1], p[..., 2]], axis=-1)

    with pytest.raises(InputError):  # one value per node against a three-component field: no silent broadcast
        mms.l2_error(mesh, np.ones(mesh.n_nodes), three_components)
    with pytest.raises(InputError):
        mms.max_error(mesh, np.ones(mesh.n_nodes), three_components)
    assert mms.l2_error(mesh, mesh.nodes.copy(), three_components) == pytest.approx(0.0, abs=1e-14)
