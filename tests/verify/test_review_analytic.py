"""Regression tests for the independent review of ``fea.verify.analytic`` (scratch/codex/review-analytic.md).

One test (or a small group) per finding, numbered A1..A22 as in the review. Every expected number here is worked
out in the test from the governing equations, an ODE solve, high-precision arithmetic or a value derived in
``scratch/fix_verify/derive_*.py``; none is copied from the function under test.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.verify import analytic as an

SQ3 = math.sqrt(3.0)


def _mises_plane_stress(sr, st):
    return np.sqrt(sr**2 - sr * st + st**2)


# ------------------------------------------------------------------------------------------------ A1
@pytest.mark.parametrize(("a", "b", "c"), [(0.09, 0.1, 0.095), (0.1, 0.2, 0.15), (0.1, 0.25, 0.2), (1.0, 2.0, 2.0)])
def test_a1_mises_plane_stress_ring_obeys_yield_and_equilibrium(a, b, c):
    """Plane stress (sigma_z = 0): the plastic zone sits ON the Mises ellipse, the pressure matches an ODE solve."""
    from scipy.integrate import solve_ivp

    sy = 300e6
    ref = an.elastic_plastic_cylinder(a, b, sy, plastic_radius=c, criterion="mises", ends="plane_stress")
    sr, st = ref["radial_stress"], ref["hoop_stress"]
    rp = np.linspace(a, c, 41)
    np.testing.assert_allclose(_mises_plane_stress(sr(rp), st(rp)), sy, rtol=1e-10)
    if c < b:
        re = np.linspace(c, b, 41)[1:]
        assert np.all(_mises_plane_stress(sr(re), st(re)) < sy)
        assert float(sr(c * (1 - 1e-12))) == pytest.approx(float(sr(c * (1 + 1e-12))), rel=1e-9)
        assert float(st(c * (1 - 1e-12))) == pytest.approx(float(st(c * (1 + 1e-12))), rel=1e-9)
    assert float(sr(a)) == pytest.approx(-ref["pressure"], rel=1e-12)
    assert float(sr(b)) == pytest.approx(0.0, abs=1e-9 * sy)
    # independent: integrate d sigma_r/dr = (sigma_t - sigma_r)/r inward from the elastic ring's inner edge
    A = sy * c**2 / math.sqrt(c**4 + 3 * b**4)  # Lame ring c..b that just yields at r = c (plane-stress Mises)

    def rhs(r, y):
        return [(0.5 * (y[0] + math.sqrt(max(4 * sy**2 - 3 * y[0] ** 2, 0.0))) - y[0]) / r]

    sol = solve_ivp(rhs, (c, a), [A * (1 - b**2 / c**2)], rtol=1e-12, atol=1e-3)
    assert ref["pressure"] == pytest.approx(-float(sol.y[0, -1]), rel=1e-9)


def test_a1_mises_plane_stress_onset_limit_and_the_review_example():
    a, b, sy = 0.09, 0.1, 300e6
    hoop_per_p = (b**2 + a**2) / (b**2 - a**2)
    onset = sy / math.sqrt(1 + hoop_per_p + hoop_per_p**2)  # Lame bore state (-p, hoop, 0) on the Mises ellipse
    ref = an.elastic_plastic_cylinder(a, b, sy, pressure=31e6, criterion="mises", ends="plane_stress")
    assert onset == pytest.approx(29.810264e6, rel=1e-7)
    assert ref["yield_onset_pressure"] == pytest.approx(onset, rel=1e-12)
    assert ref["yield_onset_pressure_exact"] == pytest.approx(onset, rel=1e-12)
    assert a < ref["plastic_radius"] < b  # 31 MPa is above the onset: partly plastic, not elastic
    full = an.elastic_plastic_cylinder(a, b, sy, plastic_radius=b, criterion="mises", ends="plane_stress")
    assert float(full["hoop_stress"](b)) == pytest.approx(sy, rel=1e-10)  # uniaxial at the free surface
    assert full["limit_pressure"] == pytest.approx(full["pressure"], rel=1e-12)
    assert full["limit_pressure"] == pytest.approx(32.409312e6, rel=1e-7)  # derive_nadai.py (closed form = ODE)
    assert full["limit_pressure"] < 2 * sy / SQ3 * math.log(b / a)  # the plane-strain value would be 36.50 MPa


def test_a1_mises_plane_stress_thick_ring_cannot_become_fully_plastic():
    """Above b/a = 2.9615 the bore reaches sigma_r = -2 sigma_y/sqrt(3) first (Nadai): that is the limit."""
    a, b, sy = 0.01, 0.04, 300e6
    ref = an.elastic_plastic_cylinder(a, b, sy, pressure=100e6, criterion="mises", ends="plane_stress")
    assert ref["limit_pressure"] == pytest.approx(2 * sy / SQ3, rel=1e-10)
    assert a < ref["max_plastic_radius"] < b
    with pytest.raises(InputError):
        an.elastic_plastic_cylinder(a, b, sy, plastic_radius=b, criterion="mises", ends="plane_stress")
    thin = an.elastic_plastic_cylinder(0.01, 0.0296, sy, pressure=1e6, criterion="mises", ends="plane_stress")
    assert thin["max_plastic_radius"] == pytest.approx(0.0296, rel=1e-12)


def test_a1_other_end_conditions_keep_the_two_k_solution():
    a, b, sy, c = 0.1, 0.2, 250e6, 0.15
    k = sy / SQ3
    for ends in ("plane_strain", "closed"):
        ref = an.elastic_plastic_cylinder(a, b, sy, plastic_radius=c, ends=ends)
        assert ref["pressure"] == pytest.approx(2 * k * math.log(c / a) + k * (1 - c**2 / b**2), rel=1e-13)
        assert ref["limit_pressure"] == pytest.approx(2 * k * math.log(b / a), rel=1e-13)


# ------------------------------------------------------------------------------------------------ A2
def test_a2_lame_max_shear_uses_all_three_principal_stresses():
    kw = {"inner_pressure": 100e6, "outer_pressure": 100e6}
    ps = an.lame_cylinder(0.05, 0.1, ends="plane_stress", **kw)
    assert ps["max_shear"] == pytest.approx(50e6, rel=1e-12)  # principal (-100, -100, 0) MPa
    assert ps["max_shear_in_plane"] == pytest.approx(0.0, abs=1e-3)
    pe = an.lame_cylinder(0.05, 0.1, ends="plane_strain", poisson_ratio=0.3, **kw)
    assert pe["max_shear"] == pytest.approx(20e6, rel=1e-12)  # principal (-100, -100, -60) MPa
    cl = an.lame_cylinder(0.05, 0.1, ends="closed", **kw)
    assert cl["max_shear"] == pytest.approx(0.0, abs=1e-3)  # hydrostatic
    unknown = an.lame_cylinder(0.05, 0.1, ends="plane_strain", **kw)  # no Poisson ratio: sigma_z unknown
    assert "max_shear" not in unknown.values and "max_shear_in_plane" in unknown.values


@pytest.mark.parametrize(("ends", "nu"), [("plane_stress", None), ("plane_strain", 0.3), ("closed", None)])
def test_a2_lame_max_shear_matches_a_scan_of_the_wall(ends, nu):
    a, b = 0.05, 0.1
    for pi, po in ((80e6, 0.0), (0.0, 60e6), (30e6, 90e6), (90e6, 30e6)):
        ref = an.lame_cylinder(a, b, inner_pressure=pi, outer_pressure=po, poisson_ratio=nu, ends=ends)
        r = np.linspace(a, b, 2001)
        s = np.stack([ref["radial_stress"](r), ref["hoop_stress"](r), ref["axial_stress"](r)])
        assert ref["max_shear"] == pytest.approx(float((0.5 * (s.max(axis=0) - s.min(axis=0))).max()), rel=1e-12)
    inner_only = an.lame_cylinder(a, b, inner_pressure=80e6, poisson_ratio=nu, ends=ends)
    assert inner_only["max_shear"] == pytest.approx(80e6 * b**2 / (b**2 - a**2), rel=1e-12)  # unchanged case


# ------------------------------------------------------------------------------------------------ A3
def test_a3_fin_efficiency_with_its_own_tip_film():
    L, k, P, A, h, ht, tb, tinf = 0.1, 200.0, 0.04, 1e-4, 10.0, 100.0, 400.0, 300.0
    m = math.sqrt(h * P / (k * A))
    big_m = math.sqrt(h * P * k * A) * (tb - tinf)
    beta = ht / (m * k)
    q = big_m * (math.sinh(m * L) + beta * math.cosh(m * L)) / (math.cosh(m * L) + beta * math.sinh(m * L))
    ref = an.straight_fin(L, k, P, A, h, tb, tinf, tip="convective", tip_film=ht)
    assert ref["heat_rate"] == pytest.approx(q, rel=1e-12)
    assert ref["efficiency"] == pytest.approx(q / ((h * P * L + ht * A) * (tb - tinf)), rel=1e-12)
    assert ref["efficiency"] == pytest.approx(0.908, abs=5e-4) and ref["efficiency"] < 1.0
    zero_tip = an.straight_fin(L, k, P, A, h, tb, tinf, tip="convective", tip_film=0.0)
    adiabatic = an.straight_fin(L, k, P, A, h, tb, tinf, tip="adiabatic")
    assert zero_tip["efficiency"] == pytest.approx(adiabatic["efficiency"], rel=1e-12)
    same = an.straight_fin(L, k, P, A, h, tb, tinf, tip="convective")  # default tip film = side film: unchanged
    assert same["efficiency"] == pytest.approx(same["heat_rate"] / (h * (P * L + A) * (tb - tinf)), rel=1e-12)


# ------------------------------------------------------------------------------------------------ A4
def test_a4_tresca_plane_stress_pressure_cannot_exceed_the_yield_strength():
    a, b, sy = 0.01, 0.04, 300e6  # b/a = 4 > e: 2k ln(b/a) = 415.9 MPa is not reachable with sigma_z = 0
    with pytest.raises(InputError):
        an.elastic_plastic_cylinder(a, b, sy, pressure=330e6, criterion="tresca", ends="plane_stress")
    ref = an.elastic_plastic_cylinder(a, b, sy, pressure=299e6, criterion="tresca", ends="plane_stress")
    assert ref["limit_pressure"] == pytest.approx(sy, rel=1e-12)
    assert a < ref["max_plastic_radius"] < b
    r = np.linspace(a, b, 801)
    s = np.stack([ref["radial_stress"](r), ref["hoop_stress"](r), np.zeros_like(r)])
    assert float((s.max(axis=0) - s.min(axis=0)).max()) <= sy * (1 + 1e-12)  # Tresca with the real sigma_z = 0
    with pytest.raises(InputError):
        an.elastic_plastic_cylinder(a, b, sy, plastic_radius=b, criterion="tresca", ends="plane_stress")
    thin = an.elastic_plastic_cylinder(0.01, 0.02, sy, plastic_radius=0.02, criterion="tresca", ends="plane_stress")
    assert thin["limit_pressure"] == pytest.approx(sy * math.log(2.0), rel=1e-13)  # b/a < e: unchanged


def test_a4_tresca_needs_sigma_z_intermediate_for_the_other_ends():
    """Koiter (1953): at nu = 0.3 the solution holds to b/a = 5.75 (plane strain) and 5.43 (closed ends)."""
    sy, nu, a = 200e6, 0.3, 0.01
    for ends, ok, bad in (("plane_strain", 5.7, 5.8), ("closed", 5.4, 5.5)):
        fine = an.elastic_plastic_cylinder(a, ok * a, sy, plastic_radius=ok * a, criterion="tresca", ends=ends,
                                           poisson_ratio=nu)
        assert fine["pressure"] == pytest.approx(sy * math.log(ok), rel=1e-12)
        with pytest.raises(InputError):
            an.elastic_plastic_cylinder(a, bad * a, sy, plastic_radius=bad * a, criterion="tresca", ends=ends,
                                        poisson_ratio=nu)


# ------------------------------------------------------------------------------------------------ A5
def test_a5_tresca_closed_end_outer_displacement_from_the_axial_force_balance():
    from scipy.integrate import quad

    a, b, c, E, nu, sy = 0.01, 0.02, 0.015, 200e9, 0.3, 200e6
    ref = an.elastic_plastic_cylinder(a, b, sy, plastic_radius=c, criterion="tresca", ends="closed",
                                      youngs_modulus=E, poisson_ratio=nu)
    sr, st, p = ref["radial_stress"], ref["hoop_stress"], ref["pressure"]
    # no plastic axial strain on the Tresca face sigma_t - sigma_r = Y: sigma_z = E eps_z + nu (sigma_r + sigma_t)
    in_plane = quad(lambda r: float(sr(r) + st(r)) * r, a, b, points=[c], epsabs=0, epsrel=1e-13)[0]
    e_eps_z = (p * a**2 / 2 - nu * in_plane) / ((b**2 - a**2) / 2)  # axial force = p pi a^2
    sz_b = e_eps_z + nu * float(sr(b) + st(b))
    u_b = b * (float(st(b)) - nu * (float(sr(b)) + sz_b)) / E
    assert u_b == pytest.approx(9.738128e-6, rel=1e-6)  # the review's number, SymPy in derive_tresca_closed.py
    assert ref["outer_displacement"] == pytest.approx(u_b, rel=1e-11)
    elastic = an.elastic_plastic_cylinder(a, b, sy, pressure=10e6, criterion="tresca", ends="closed",
                                          youngs_modulus=E, poisson_ratio=nu)
    lame = an.lame_cylinder(a, b, inner_pressure=10e6, youngs_modulus=E, poisson_ratio=nu, ends="closed")
    assert elastic["outer_displacement"] == pytest.approx(lame["radial_displacement_outer"], rel=1e-12)


# ------------------------------------------------------------------------------------------------ A6
@pytest.mark.parametrize("nu", [0.0, 0.1, 0.2, 0.3, 0.45, -0.3])
def test_a6_hertz_cylinder_max_shear_includes_the_out_of_plane_stress(nu):
    ref = an.hertz_cylinders(1e5, 0.01, 200e9, nu)
    p0, b = ref["peak_pressure"], ref["half_width"]
    z = np.linspace(0.0, 3.0 * b, 300001)
    s = np.stack([ref["axis_stress_x"](z), ref["axis_stress_y"](z), ref["axis_stress_z"](z)])
    tau = 0.5 * (s.max(axis=0) - s.min(axis=0))
    i = int(np.argmax(tau))
    assert ref["max_shear"] == pytest.approx(float(tau[i]), rel=1e-8)
    assert ref["max_shear_depth"] == pytest.approx(float(z[i]), abs=2e-4 * b)
    np.testing.assert_allclose(ref["axis_max_shear"](z), tau, rtol=1e-12, atol=1e-12 * p0)
    assert ref["max_shear_in_plane"] / p0 == pytest.approx(0.30028, abs=1e-5)  # Johnson: 0.30 p0 at 0.78 b
    assert ref["max_shear_in_plane_depth"] / b == pytest.approx(0.7861, abs=1e-3)


def test_a6_hertz_cylinder_max_shear_numbers():
    zero = an.hertz_cylinders(1e5, 0.01, 200e9, 0.0)
    assert zero["max_shear"] / zero["peak_pressure"] == pytest.approx(0.5, rel=1e-9)  # at the surface: (-p0, 0, -p0)
    assert zero["max_shear_depth"] == pytest.approx(0.0, abs=1e-6 * zero["half_width"])
    steel = an.hertz_cylinders(1e5, 0.01, 200e9, 0.3)
    assert steel["max_shear"] == pytest.approx(steel["max_shear_in_plane"], rel=1e-12)  # unchanged at nu = 0.3


# ------------------------------------------------------------------------------------------------ A7
def test_a7_hertz_sphere_max_shear_moves_to_the_contact_edge_for_auxetic_materials():
    ref = an.hertz_sphere(100.0, 0.01, 200e9, -0.9)
    p0, a = ref["peak_pressure"], ref["contact_radius"]
    edge = 0.5 * abs(float(ref["surface_radial_stress"](a)) - float(ref["surface_hoop_stress"](a)))
    assert edge / p0 == pytest.approx((1 + 1.8) / 3, rel=1e-12)  # pure shear (1 - 2 nu) p0 / 3 at r = a
    assert ref["max_shear"] == pytest.approx(edge, rel=1e-12)
    assert ref["max_shear_depth"] == 0.0 and ref["max_shear_radius"] == pytest.approx(a, rel=1e-15)
    assert ref["max_shear_axis"] / p0 == pytest.approx(0.70193, abs=1e-5)  # the axis value is still reported
    steel = an.hertz_sphere(100.0, 0.01, 200e9, 0.3)
    assert steel["max_shear"] / steel["peak_pressure"] == pytest.approx(0.31002, abs=1e-5)
    assert steel["max_shear"] == steel["max_shear_axis"] and steel["max_shear_radius"] == 0.0
    assert steel["max_shear_depth"] / steel["contact_radius"] == pytest.approx(0.4809, abs=1e-3)


# ------------------------------------------------------------------------------------------------ A8
@pytest.mark.parametrize("which", ["cantilever", "simply_supported", "fixed_fixed"])
def test_a8_timoshenko_moment_is_ei_times_the_rotation_gradient(which):
    """With shear deformation M = E I psi' (psi the section rotation); E I v'' is off by -w E I / (kappa G A)."""
    L, E, I, kGA, w = 2.0, 2e11, 1e-6, 1e8, 1000.0
    fn = {"cantilever": an.cantilever_beam, "simply_supported": an.simply_supported_beam,
          "fixed_fixed": an.fixed_fixed_beam}[which]
    ref = fn(L, E, I, distributed=w, shear_stiffness=kGA)
    x, h = np.linspace(0.2, 1.8, 9), 1e-3
    dpsi = (ref["rotation"](x + h) - ref["rotation"](x - h)) / (2 * h)
    d2v = (ref["deflection"](x + h) - 2 * ref["deflection"](x) + ref["deflection"](x - h)) / h**2
    m = ref["moment"](x)
    scale = float(np.abs(m).max())
    np.testing.assert_allclose(E * I * dpsi, m, atol=1e-6 * scale)
    np.testing.assert_allclose(E * I * d2v, m - w * E * I / kGA, atol=1e-5 * scale)
    assert w * E * I / kGA > 1e-3 * scale  # the two differ visibly for this beam
    assert "E I psi'" in an.cantilever_beam.__doc__ and "E I psi'" in an.__doc__


# ------------------------------------------------------------------------------------------------ A9
#: Ritz solutions of Engesser's energy functional (scratch/fix_verify/derive_column.py), L = 1, EI = 1.
RITZ_FIXED_PINNED = {20.1907: 9.635616474, 200.0: 18.174664641, 2000.0: 19.969168381}


@pytest.mark.parametrize("shear", sorted(RITZ_FIXED_PINNED))
def test_a9_fixed_pinned_column_with_shear_solves_its_own_characteristic_equation(shear):
    ref = an.euler_column(1.0, 1.0, 1.0, ends="fixed-pinned", shear_stiffness=shear)
    P = ref["critical_load_shear_corrected"]
    assert P == pytest.approx(RITZ_FIXED_PINNED[shear], rel=1e-9)
    t = math.sqrt(P / (1.0 - P / shear))  # k L with k^2 = P / (EI (1 - P/S))
    assert math.tan(t) == pytest.approx((1.0 - P / shear) * t, rel=1e-9)
    assert P < ref["critical_load"] / (1.0 + ref["critical_load"] / shear)  # below Engesser applied to Euler


@pytest.mark.parametrize(("ends", "kl"), [("pinned-pinned", math.pi), ("fixed-free", math.pi / 2), ("fixed-fixed", 2 * math.pi)])
def test_a9_other_ends_keep_the_exact_engesser_form(ends, kl):
    ref = an.euler_column(1.0, 1.0, 1.0, ends=ends, shear_stiffness=50.0)
    assert ref["critical_load_shear_corrected"] == pytest.approx(kl**2 / (1 + kl**2 / 50.0), rel=1e-13)


def test_a9_fixed_pinned_tends_to_euler_for_a_stiff_web():
    ref = an.euler_column(1.0, 1.0, 1.0, ends="fixed-pinned", shear_stiffness=1e12)
    assert ref["critical_load_shear_corrected"] == pytest.approx(ref["critical_load"], rel=1e-9)


# ------------------------------------------------------------------------------------------------ A10
def test_a10_badly_scaled_but_well_posed_conduction_is_solved():
    ref = an.cylinder_conduction(1e-6, 1.0, 400.0, inner=("film", 1.0, 300.0), outer=("flux", 0.0))
    np.testing.assert_allclose(ref["temperature"](np.array([1e-6, 1e-3, 1.0])), 300.0, rtol=1e-12)
    # heat balance of a scaled problem: film inside, flux in at the outside
    ref = an.cylinder_conduction(1e-6, 1.0, 400.0, inner=("film", 1.0, 300.0), outer=("flux", 5.0))
    assert ref["heat_rate_inner"] + ref["heat_rate_outer"] == pytest.approx(0.0, abs=1e-9 * abs(ref["heat_rate_outer"]))
    assert ref["temperature_inner"] == pytest.approx(300.0 + 5.0 * 1.0 / (1.0 * 1e-6), rel=1e-10)  # q b = h a (T - T_inf)
    with pytest.raises(InputError) as err:
        an.cylinder_conduction(0.1, 0.2, 10.0, inner=("flux", 1.0), outer=("flux", -0.5))
    assert err.value.code == "ill_posed"
    with pytest.raises(InputError):
        an.slab_conduction(0.1, 10.0, left=("flux", 1.0), right=("flux", -1.0))


# ------------------------------------------------------------------------------------------------ A11
def _thermal_cylinder_exact(a, b, ta, tb, tref, r, nu=0.0, ends="plane_stress"):
    """60-digit evaluation of the Timoshenko & Goodier integral solution (E = alpha = 1)."""
    import mpmath as mp

    with mp.workdps(60):
        a, b, ta, tb, tref, r, nu = (mp.mpf(v) for v in (a, b, ta, tb, tref, r, nu))
        c0, c1 = ta - tref, (tb - ta) / mp.log(b / a)
        e_eff = mp.mpf(1) if ends == "plane_stress" else 1 / (1 - nu)

        def integral(x):
            return c0 * (x**2 - a**2) / 2 + c1 * (x**2 * mp.log(x / a) / 2 - (x**2 - a**2) / 4)

        dt = c0 + c1 * mp.log(r / a)
        ib, span = integral(b), b**2 - a**2
        sr = e_eff / r**2 * ((r**2 - a**2) / span * ib - integral(r))
        st = e_eff / r**2 * ((r**2 + a**2) / span * ib + integral(r) - dt * r**2)
        sz = e_eff * (2 * ib / span - dt) if ends == "free_ends" else mp.mpf(0)
        return float(sr), float(st), float(sz)


@pytest.mark.parametrize("wall", [2.0**-27, 1e-6, 1e-3, 0.05, 0.5, 3.0])
def test_a11_thermal_cylinder_keeps_its_digits_in_thin_walls(wall):
    a, b = 1.0, 1.0 + wall
    ref = an.cylinder_thermal_stress(a, b, 1.0, 0.0, 1.0, 300.0, 400.0, ends="plane_stress", reference_temperature=300.0)
    # the hoop stress changes sign near mid-wall: errors are measured against the larger surface stress there
    peak = abs(_thermal_cylinder_exact(a, b, 300.0, 400.0, 300.0, a)[1])
    for frac in (0.0, 0.25, 0.5, 0.8, 1.0):
        r = a + frac * (b - a)
        sr, st, _ = _thermal_cylinder_exact(a, b, 300.0, 400.0, 300.0, r)
        assert float(ref["hoop_stress"](r)) == pytest.approx(st, rel=1e-11, abs=1e-13 * peak)
        assert float(ref["radial_stress"](r)) == pytest.approx(sr, rel=1e-9, abs=1e-13 * wall * 100.0)
    free = an.cylinder_thermal_stress(a, b, 1.0, 0.3, 1.0, 300.0, 400.0, ends="free_ends", reference_temperature=250.0)
    peak = abs(_thermal_cylinder_exact(a, b, 300.0, 400.0, 250.0, a, nu=0.3, ends="free_ends")[1])
    for frac in (0.0, 0.5, 0.8, 1.0):
        r = a + frac * (b - a)
        _, st, sz = _thermal_cylinder_exact(a, b, 300.0, 400.0, 250.0, r, nu=0.3, ends="free_ends")
        assert float(free["hoop_stress"](r)) == pytest.approx(st, rel=1e-11, abs=1e-13 * peak)
        assert float(free["axial_stress"](r)) == pytest.approx(sz, rel=1e-11, abs=1e-13 * peak)


def test_a11_thin_wall_limit_and_uniform_temperature():
    """A thin wall with a linear gradient: hoop = -+ E alpha dT / (2 (1 - nu)) at the hot and cold faces."""
    ref = an.cylinder_thermal_stress(1.0, 1.0 + 2.0**-27, 200e9, 0.3, 1.2e-5, 400.0, 300.0, ends="free_ends")
    expect = 200e9 * 1.2e-5 * 100.0 / (2 * 0.7)
    assert ref["hoop_stress_inner"] == pytest.approx(-expect, rel=1e-7)
    assert ref["hoop_stress_outer"] == pytest.approx(expect, rel=1e-7)
    flat = an.cylinder_thermal_stress(1.0, 1.5, 200e9, 0.3, 1.2e-5, 350.0, 350.0, ends="free_ends", reference_temperature=20.0)
    assert flat["hoop_stress_inner"] == 0.0 and flat["axial_stress_outer"] == 0.0  # uniform heating: no stress at all


# ------------------------------------------------------------------------------------------------ A12
def test_a12_free_end_validity_names_the_shell_decay_length():
    ref = an.cylinder_thermal_stress(1.0, 1.001, 200e9, 0.3, 1.2e-5, 400.0, 300.0, ends="free_ends")
    assert "one wall thickness" not in ref.validity and "one wall thickness" not in an.cylinder_thermal_stress.__doc__
    assert "sqrt(R t)" in ref.validity
    assert ref["end_effect_decay_length"] == pytest.approx(math.sqrt(1.0005 * 0.001) / (3 * (1 - 0.09)) ** 0.25, rel=1e-12)
    assert ref["end_effect_decay_length"] > 20 * 0.001  # about 25 wall thicknesses for R/t = 1000


# ------------------------------------------------------------------------------------------------ A13
def _ss_timoshenko_exact(n_modes, L, EI, kGA, rhoA, rhoI):
    """Lowest frequencies of the simply supported Timoshenko beam (exact): w = sin(k x), psi = cos(k x), k = n pi / L.

    Each n >= 1 gives the two roots of rho A rho I w^4 - [rho A (E I k^2 + kGA) + rho I kGA k^2] w^2 + E I kGA k^4 = 0
    (one root when rho I = 0); n = 0 (w = 0, psi uniform) is the thickness-shear mode sqrt(kGA / rho I).
    """
    out = [math.sqrt(kGA / rhoI)] if rhoI > 0 else []
    for n in range(1, n_modes + 3):
        kk = n * math.pi / L
        qa = rhoA * rhoI
        qb = rhoA * (EI * kk**2 + kGA) + rhoI * kGA * kk**2
        qc = EI * kGA * kk**4
        root = qb + math.sqrt(qb**2 - 4 * qa * qc)
        out.append(math.sqrt(2 * qc / root))  # first spectrum (stable form of the smaller root)
        if rhoI > 0:
            out.append(math.sqrt(root / (2 * qa)))  # second spectrum
    return sorted(out)[:n_modes]


@pytest.mark.parametrize(("kGA", "rhoI"), [(1e-3, 0.0), (1e-3, 1e-4), (10.0, 0.0), (1e3, 5.0), (1e9, 1e-3), (2e5, 40.0)])
def test_a13_timoshenko_search_finds_the_lowest_modes_of_a_very_shear_soft_beam(kGA, rhoI):
    L, EI, rhoA = 1.0, 1e6, 1.0
    ref = an.beam_frequencies(L, EI, 1.0, rhoA, 1.0, ends="simply-supported", n_modes=5, shear_stiffness=kGA,
                              rotary_inertia=rhoI)
    exact = _ss_timoshenko_exact(5, L, EI, kGA, rhoA, rhoI)
    if (kGA, rhoI) == (1e-3, 0.0):  # the review's example
        np.testing.assert_allclose(exact[:2], [0.09935, 0.19869], rtol=1e-4)
    if (kGA, rhoI) == (1e3, 5.0):  # the thickness-shear mode lies below every bending mode here
        assert exact[0] == pytest.approx(math.sqrt(200.0)) and exact[1] == pytest.approx(99.34082483455369)
    np.testing.assert_allclose([ref[f"omega{n}"] for n in range(1, 6)], exact, rtol=1e-9)


@pytest.mark.parametrize("ends", ["cantilever", "free-free", "fixed-fixed", "fixed-pinned"])
def test_a13_shear_beam_limit_for_the_other_ends(ends):
    """Bending rigid compared with shear and no rotary inertia: the section rotation psi0 is uniform along the
    beam and w obeys the string equation with speed c = sqrt(kGA / rho A), k = omega / c.

    A clamp makes psi0 = 0: a shear beam, k L = (2n - 1) pi / 2 (cantilever) or n pi (fixed-fixed, fixed-pinned).
    Free-free: zero shear at both ends, w'(0) = w'(L) = psi0, and zero net moment, w(L) - w(0) = psi0 L, give
    k L = 2 n pi (psi0 = 0) or tan(k L / 2) = k L / 2 (k L / 2 = 4.4934, 7.7253, ...).
    """
    L, EI, rhoA, kGA = 1.0, 1e8, 1.0, 1e-2
    ref = an.beam_frequencies(L, EI, 1.0, rhoA, 1.0, ends=ends, n_modes=4, shear_stiffness=kGA, rotary_inertia=0.0)
    c = math.sqrt(kGA / rhoA)
    if ends == "cantilever":
        expect = [(2 * n - 1) * math.pi * c / (2 * L) for n in range(1, 5)]
    elif ends == "free-free":
        expect = [2 * math.pi * c / L, 2 * 4.493409457909064 * c / L, 4 * math.pi * c / L, 2 * 7.725251836937707 * c / L]
    else:
        expect = [n * math.pi * c / L for n in range(1, 5)]
    got = [ref[f"omega{n}"] for n in range(1, 5)]
    assert got[0] < 1e-3 * ref["omega1_eb"]  # shear-beam scale, far below the Euler-Bernoulli frequencies
    np.testing.assert_allclose(got, expect, rtol=1e-6)


# ------------------------------------------------------------------------------------------------ A14
def test_a14_the_stability_limit_itself_is_not_a_stable_step():
    with pytest.raises(InputError):
        an.explicit_time_step(1.0, 1.0, 0.0, 1.0, element="bar2", safety=1.0)
    ref = an.explicit_time_step(1.0, 1.0, 0.0, 1.0, element="bar2", safety=0.99)
    assert ref["critical_time_step"] == pytest.approx(1.0, rel=1e-15) and ref["time_step"] == pytest.approx(0.99)
    # central difference on the highest mode (omega = 2 c / L): bounded below the limit, linear growth at it
    for step, bounded in ((ref["time_step"], True), (ref["critical_time_step"], False)):
        u = [0.0, 1.0]
        for _ in range(2000):
            u.append((2 - (2.0 * step) ** 2) * u[-1] - u[-2])
        assert (max(abs(v) for v in u) < 10.0) is bounded


# ------------------------------------------------------------------------------------------------ A15
def test_a15_hertz_flags_a_contact_patch_that_is_not_small_against_each_body():
    seat = an.hertz_sphere(1333.0, 0.01, 200e9, 0.3, radius_2=-0.010001, modulus_2=200e9, poisson_2=0.3)
    assert seat["contact_radius"] / seat["effective_radius"] < 1e-3  # small against R*, and yet
    assert seat["contact_to_radius"] == pytest.approx(seat["contact_radius"] / 0.01, rel=1e-12)
    assert seat["contact_to_radius"] > 0.9 and any("half-space" in n for n in seat.notes)
    ball = an.hertz_sphere(10.0, 0.01, 200e9, 0.3)
    assert ball["contact_to_radius"] < an.HERTZ_CONTACT_RATIO_LIMIT and ball.notes == ()
    line = an.hertz_cylinders(5e6, 0.01, 200e9, 0.3, radius_2=-0.0101)
    assert line["contact_to_radius"] == pytest.approx(line["half_width"] / 0.01, rel=1e-12)
    assert any("half-space" in n for n in line.notes)


# ------------------------------------------------------------------------------------------------ A16
def test_a16_infinite_fin_tip_temperature_agrees_with_its_own_field():
    ref = an.straight_fin(0.1, 200.0, 0.04, 1e-4, 50.0, 400.0, 300.0, tip="infinite")  # m L = 1
    assert ref["tip_temperature"] == pytest.approx(300.0 + 100.0 * math.exp(-1.0), rel=1e-13)
    assert ref["tip_temperature"] == pytest.approx(float(ref["temperature"](0.1)), rel=1e-15)
    assert any("infinite" in n for n in ref.notes)  # m L = 1 is far too short for the infinite-fin model
    long = an.straight_fin(1.0, 200.0, 0.04, 1e-4, 50.0, 400.0, 300.0, tip="infinite")  # m L = 10
    assert long["tip_temperature"] == pytest.approx(300.0, abs=0.01) and not any("infinite" in n for n in long.notes)


# ------------------------------------------------------------------------------------------------ A17
def test_a17_mindlin_frequency_field_matches_the_headline_values():
    kw = dict(n_modes=4, shear_coefficient=math.pi**2 / 12)
    ref = an.plate_frequencies_ss(1.0, 1.2, 0.1, 200e9, 0.3, 8000.0, **kw)
    for i in range(1, 5):
        m, n = int(ref[f"m{i}"]), int(ref[f"n{i}"])
        assert float(ref["frequency"](m, n)) == pytest.approx(ref[f"f{i}"], rel=1e-13)
        assert float(ref["frequency_kirchhoff"](m, n)) == pytest.approx(ref[f"f{i}_kirchhoff"], rel=1e-13)
    assert float(ref["frequency_kirchhoff"](1, 1)) > 1.02 * float(ref["frequency"](1, 1))
    thin = an.plate_frequencies_ss(1.0, 1.2, 0.1, 200e9, 0.3, 8000.0, n_modes=4)
    assert float(thin["frequency"](1, 1)) == pytest.approx(thin["f1"], rel=1e-13)
    assert float(thin["frequency_kirchhoff"](2, 1)) == pytest.approx(float(thin["frequency"](2, 1)), rel=1e-15)


# ------------------------------------------------------------------------------------------------ A18
@pytest.mark.parametrize("ends", ["cantilever", "free-free", "fixed-fixed", "fixed-pinned"])
def test_a18_mode_shapes_do_not_overflow_at_high_mode_numbers(ends):
    n = 240  # beta L is about 750: sinh and cosh overflow there
    ref = an.beam_frequencies(1.0, 1.0, 1.0, 1.0, 1.0, ends=ends, n_modes=n)
    x = np.linspace(0.0, 1.0, 2001)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        shape = ref["mode_shape"](x, n)
    assert np.all(np.isfinite(shape)) and 1.0 < float(np.abs(shape).max()) < 2.5
    end = {"cantilever": (2.0, 1.0), "free-free": (2.0, 0.0)}.get(ends)
    if end is not None:
        assert abs(float(ref["mode_shape"](end[1], n))) == pytest.approx(end[0], rel=1e-9)  # classical end value
    else:
        assert float(ref["mode_shape"](1.0, n)) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("ends", ["cantilever", "free-free", "fixed-fixed", "fixed-pinned"])
def test_a18_low_modes_equal_the_textbook_hyperbolic_form(ends):
    ref = an.beam_frequencies(1.0, 1.0, 1.0, 1.0, 1.0, ends=ends, n_modes=3)
    x = np.linspace(0.0, 1.0, 101)
    for kk in (1, 2, 3):
        bl = ref[f"beta_L{kk}"]
        b = bl * x
        if ends == "cantilever":
            sig = (math.sinh(bl) - math.sin(bl)) / (math.cosh(bl) + math.cos(bl))  # Blevins Table 8-1
            sig = (math.cosh(bl) + math.cos(bl)) / (math.sinh(bl) + math.sin(bl))  # equal at a root; used here
            classic = np.cosh(b) - np.cos(b) - sig * (np.sinh(b) - np.sin(b))
        else:
            sig = (math.cosh(bl) - math.cos(bl)) / (math.sinh(bl) - math.sin(bl))
            if ends == "free-free":
                classic = np.cosh(b) + np.cos(b) - sig * (np.sinh(b) + np.sin(b))
            else:
                classic = np.cosh(b) - np.cos(b) - sig * (np.sinh(b) - np.sin(b))
        np.testing.assert_allclose(ref["mode_shape"](x, kk), classic, rtol=1e-9, atol=1e-9)


# ------------------------------------------------------------------------------------------------ A19
def test_a19_hertz_line_contact_sigma_x_keeps_its_digits_at_depth():
    import mpmath as mp

    ref = an.hertz_cylinders(1e5, 0.01, 200e9, 0.3)
    p0, b = ref["peak_pressure"], ref["half_width"]
    for t in (0.0, 0.5, 10.0, 1e3, 8192.0, 1e6):
        with mp.workdps(60):
            tt = mp.mpf(t)
            exact = float(-((1 + 2 * tt**2) / mp.sqrt(1 + tt**2) - 2 * tt))  # Johnson's form, 60 digits
        assert float(ref["axis_stress_x"](t * b)) / p0 == pytest.approx(exact, rel=1e-13, abs=0.0)
    assert float(ref["axis_stress_x"](8192.0 * b)) / p0 == pytest.approx(-4.547473e-13, rel=1e-6, abs=0.0)


# ------------------------------------------------------------------------------------------------ A20
def test_a20_zero_mode_count_uses_the_magnitude_of_complex_frequencies():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "discarding the imaginary part"
        assert an.count_zero_modes(np.array([0j, 10j, 1e-3 + 0j, 3 + 4j]), 100.0) == 2  # |f| = 0, 10, 1e-3, 5
    assert an.count_zero_modes([0.0, -1e-3, 5.0], 100.0) == 2


# ------------------------------------------------------------------------------------------------ A21
def test_a21_to_dict_is_strict_json():
    for ref in (
        an.hertz_cylinders(1e5, 0.01, 200e9, 0.3),  # approach is undefined against a flat; radius_2 is inf
        an.kirsch_plate(0.0, 0.01),  # kt is undefined without a load
        an.beam_frequencies(1.0, 1.0, 1.0, 1.0, 1.0, shear_stiffness=1.0, rotary_inertia=0.0),  # cutoff is inf
        an.hertz_sphere(10.0, 0.01, 200e9, 0.3, modulus_2=math.inf),
    ):
        text = json.dumps(ref.to_dict(), allow_nan=False)
        assert json.loads(text)["name"] == ref.name
    d = an.hertz_cylinders(1e5, 0.01, 200e9, 0.3).to_dict()
    assert d["values"]["approach"] is None and d["inputs"]["radius_2"] == "inf"
    assert d["values"]["half_width"] > 0


# ------------------------------------------------------------------------------------------------ A22
def test_a22_tet4_lumped_mass_is_a_mass():
    ref = an.explicit_time_step(1e-3, 210e9, 0.3, 7800.0, element="tet4")
    assert "rho V/4" in an.explicit_time_step.__doc__ and "rho V/4" in ref.validity
    assert "mass V/4" not in an.explicit_time_step.__doc__.replace("\n    ", " ")


# ------------------------------------------------------------------------------------------------ extra
def test_extra_timoshenko_modes_at_the_cutoff_are_flagged():
    """Found while fixing A13: with heavy rotary inertia the thickness-shear mode comes first; say so."""
    ref = an.beam_frequencies(1.0, 1e6, 1.0, 1.0, 1.0, ends="simply-supported", n_modes=5, shear_stiffness=1e3,
                              rotary_inertia=5.0)
    assert ref["omega1"] == pytest.approx(ref["cutoff_omega"], rel=1e-9)
    assert any("cutoff_omega" in n and "5 of the 5" in n for n in ref.notes)
    slender = an.beam_frequencies(1.0, 200e9, 8.33e-6, 0.01, 7800.0, n_modes=5, shear_stiffness=6.5e8)
    assert slender["omega5"] < slender["cutoff_omega"] and len(slender.notes) == 1
