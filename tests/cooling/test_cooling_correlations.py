"""Correlations and fluid properties against published worked examples, tables, limits and continuity.

Sources of the worked numbers (URLs in scratch/cooling/research_*.md):
Incropera = Incropera, DeWitt et al., Fundamentals of Heat and Mass Transfer (5th/6th ed. numbers);
Cengel = Heat and Mass Transfer; Simons = Electronics Cooling magazine, Calculation Corner.
Each example feeds the book's own property values in, so only the correlation is tested.
"""

import math

import numpy as np
import pytest
from scipy.integrate import quad

from fea.cooling import correlations as c
from fea.cooling.fluids import air, fluid_state, water
from fea.core.errors import InputError


# ------------------------------------------------------------------ properties
@pytest.mark.parametrize("T, rho, cp, mu, nu, k, alpha, Pr", [
    (250, 1.3947, 1006, 159.6e-7, 11.44e-6, 22.3e-3, 15.9e-6, 0.720),
    (300, 1.1614, 1007, 184.6e-7, 15.89e-6, 26.3e-3, 22.5e-6, 0.707),
    (350, 0.9950, 1009, 208.2e-7, 20.92e-6, 30.0e-3, 29.9e-6, 0.700),
    (400, 0.8711, 1014, 230.1e-7, 26.41e-6, 33.8e-3, 38.3e-6, 0.690),
])
def test_air_against_incropera_table_a4(T, rho, cp, mu, nu, k, alpha, Pr):
    # The table is headed "atmospheric pressure"; its densities are those of 1.000 bar, not 1.01325 bar.
    s = air(T, 1.0e5)
    for ours, table in ((s.density, rho), (s.specific_heat, cp), (s.viscosity, mu), (s.nu, nu), (s.conductivity, k), (s.prandtl, Pr)):
        assert ours == pytest.approx(table, rel=0.011)
    assert s.alpha == pytest.approx(alpha, rel=0.015)
    assert not s.flags


@pytest.mark.parametrize("T, rho, mu, k, Pr, beta", [
    (300, 997.0, 855e-6, 0.613, 5.83, 276.1e-6), (350, 973.7, 365e-6, 0.668, 2.29, 624.2e-6)])
def test_water_against_incropera_table_a6(T, rho, mu, k, Pr, beta):
    s = water(T)
    for ours, table in ((s.density, rho), (s.viscosity, mu), (s.conductivity, k), (s.prandtl, Pr), (s.expansion, beta)):
        assert ours == pytest.approx(table, rel=0.011)


def test_property_limits_are_flagged_and_pressure_scales_density():
    assert air(1500.0).flags and water(400.0).flags
    assert air(300.0, 50e3).density == pytest.approx(air(300.0, 100e3).density / 2)
    assert air(300.0, 50e3).prandtl == air(300.0, 100e3).prandtl
    with pytest.raises(InputError):
        air(-5.0)
    with pytest.raises(InputError):
        fluid_state("mercury", 300.0)


# ------------------------------------------------------------------ worked examples
CASES = [
    # name, ours, printed, relative tolerance
    ("Incropera 9.2 fireplace door, Nu", lambda: c.vertical_plate(1.813e9, 0.690).nusselt, 147.0, 0.004),
    ("Incropera 9.3 duct side, h", lambda: c.vertical_plate_laminar(7.07e7, 0.71).nusselt * 0.0265 / 0.3, 4.23, 0.003),
    ("Incropera 9.3 duct top, h", lambda: c.horizontal_plate_up(1.38e8, 0.71).nusselt * 0.0265 / 0.375, 5.47, 0.003),
    ("Incropera 6th 9.3 duct bottom, h",
     lambda: c.horizontal_plate_down(1.38e8, 0.71, form="0.27Ra^0.25").nusselt * 0.0265 / 0.375, 2.07, 0.003),
    # The book prints 23.3; the formula at its own Ra gives 23.09, which the Waterloo worksheet also prints (23.094).
    ("Incropera 9.4 steam pipe, Nu (Waterloo)", lambda: c.horizontal_cylinder(5.0757e6, 0.697).nusselt, 23.094, 0.0005),
    ("Incropera 9.4 steam pipe, Nu (book)", lambda: c.horizontal_cylinder(5.073e6, 0.697).nusselt, 23.3, 0.010),
    ("Incropera 7.1 plate at 6 kPa, Nu", lambda: c.flat_plate(9597, 0.687).nusselt, 57.4, 0.001),
    ("Incropera 7.4 Churchill-Bernstein, Nu", lambda: c.cylinder_crossflow(6071, 0.700).nusselt, 40.6, 0.002),
    ("Incropera 7.4 Hilpert, Nu", lambda: c.cylinder_crossflow_hilpert(6071, 0.700).nusselt, 37.3, 0.002),
    # The printed Re is used; the example's own rho V D / mu gives 2.09e5, and with that Nu would be 2 % higher.
    ("Cankaya ME313 Ex. 8 Gnielinski, Nu", lambda: c.duct(2.04e5, 3.02).nusselt, 740.3, 0.001),
    ("ht library Hausen at Gz = 11000, Nu", lambda: c.duct(2000, 1.1, diameter_over_length=5.0).nusselt, 39.01352358988535, 1e-6),
    ("Cengel 12-70 sphere, Nu", lambda: c.sphere_forced(5.597e4, 0.7282, 1.872 / 2.934).nusselt, 145.6, 0.002),
    ("EES sphere, natural, Nu", lambda: c.sphere_natural(1.5e6, 2.0).nusselt, 19.52, 0.001),
    ("ht library Popiel vertical cylinder, Nu", lambda: c.vertical_cylinder(0.7e10, 0.7, 2.5).nusselt, 228.89790055149896, 1e-10),
    ("Zuckerman & Lior round jet Re 2000, Nu", lambda: c.jet_round(2000, 0.7, 6, 3).nusselt, 19.0, 0.02),
    ("Zuckerman & Lior round jet Re 1e5, Nu", lambda: c.jet_round(1e5, 0.7, 6, 3).nusselt, 212.0, 0.06),
    ("SimScale heat sink, Nu_b", lambda: c.fin_channel_forced(47.9, 0.707).nusselt, 5.02, 0.002),
    ("Cengel optimum fin spacing, mm", lambda: 1000 * c.optimum_spacing_natural(1.845e7, 0.18), 7.45, 0.001),
    ("Cengel fins at the optimum, h",
     lambda: c.vertical_channel(1.845e7 * (0.00745 / 0.18) ** 3, 0.00745 / 0.18).nusselt * 0.02772 / 0.00745, 4.863, 0.001),
    ("Simons 2002, Elenbaas at 7 mm and 30 K, h", lambda: c.vertical_channel_elenbaas(51.4, 1.0).nusselt, 1.262, 0.001),
]


@pytest.mark.parametrize("name, ours, printed, tol", CASES, ids=[x[0] for x in CASES])
def test_worked_example(name, ours, printed, tol):
    assert ours() == pytest.approx(printed, rel=tol)


def test_incropera_9_3_total_loss():
    h = [c.vertical_plate_laminar(7.07e7, 0.71).nusselt / 0.3, c.horizontal_plate_up(1.38e8, 0.71).nusselt / 0.375,
         c.horizontal_plate_down(1.38e8, 0.71, form="0.27Ra^0.25").nusselt / 0.375]
    q = 0.0265 * (2 * h[0] * 0.3 + (h[1] + h[2]) * 0.75) * 30
    assert q == pytest.approx(246.0, rel=0.003)  # W/m, printed


def test_incropera_9_4_radiation_and_total():
    hr = c.radiation_coefficient(0.85, 438.0, 296.0)
    assert hr * math.pi * 0.1 * 142 == pytest.approx(441.0, rel=0.003)
    total = c.horizontal_cylinder(5.0757e6, 0.697).nusselt * 0.0313 * math.pi * 142 + hr * math.pi * 0.1 * 142
    assert total == pytest.approx(763.5, rel=0.002)  # W/m, Waterloo worksheet


def test_incropera_7_2_strip_heaters_mixed_boundary_layer():
    """Heater 6 draws the most power, then heater 1, then heater 5 (the book's conclusion); q1 = 1370 W."""
    def total(L):  # W for a 1 m wide plate heated over the first L metres
        return c.flat_plate(60 * L / 26.41e-6, 0.690).nusselt * 0.0338 * 205

    q = {n: total(0.05 * n) - (total(0.05 * (n - 1)) if n > 1 else 0.0) for n in range(1, 8)}
    assert q[1] == pytest.approx(1370, rel=0.002)
    assert max(q, key=q.get) == 6 and q[6] > q[1] > q[5]


def test_simons_optimum_spacing_figure():
    """Simons (2002) prints 8.9, 7.6 and 7.0 mm for 10, 20 and 30 K on a 100 mm tall plate in 30 degC air."""
    for dT, printed in ((10, 8.9), (20, 7.6), (30, 7.0)):
        s = air(303.15 + dT / 2)
        # Simons's constant is 50^(1/4) = 2.659, 2 % below Bar-Cohen & Rohsenow's 2.714
        assert 1000 * c.optimum_spacing_natural(c.rayleigh(dT, 0.1, s), 0.1) * 2.659 / 2.714 == pytest.approx(printed, rel=0.02)


def test_air_layer_against_two_published_windows():
    """Both sources use MacGregor & Emery's correlation; ours is ElSherbiny's. They must agree within our stated 15 %."""
    for Ra, A, printed in ((10502, 40, 1.401), (37937, 20, 2.37)):
        r = c.air_layer(Ra, 0.72, height_over_gap=A)
        assert r.nusselt == pytest.approx(printed, rel=r.uncertainty)


# ------------------------------------------------------------------ tables
@pytest.mark.parametrize("ratio, nu_h, nu_t, f_re", [
    (1.0, 3.61, 2.98, 57), (1.43, 3.73, 3.08, 59), (2.0, 4.12, 3.39, 62), (3.0, 4.79, 3.96, 69), (4.0, 5.33, 4.44, 73),
    (8.0, 6.49, 5.60, 82), (math.inf, 8.23, 7.54, 96)])
def test_developed_ducts_against_incropera_table_8_1(ratio, nu_h, nu_t, f_re):
    a = 1 / ratio
    assert c.duct_nusselt_developed(a, "flux") == pytest.approx(nu_h, rel=0.007)
    assert c.duct_nusselt_developed(a) == pytest.approx(nu_t, rel=0.004)
    assert 4 * c.duct_friction_developed(a) == pytest.approx(f_re, rel=0.010)


def test_round_duct_limits():
    assert c.duct(1000, 0.7).nusselt == 3.66 and c.duct(1000, 0.7, wall="flux").nusselt == 4.36
    assert c.duct_friction_developed(None) == 16.0


# ------------------------------------------------------------------ limits and continuity
def test_channel_limits():
    tiny, wide = 1e-1, 1e5
    assert c.vertical_channel(tiny, 1.0).nusselt == pytest.approx(tiny / 24, rel=1e-3)
    assert c.vertical_channel(tiny, 1.0, heated_walls=1).nusselt == pytest.approx(tiny / 12, rel=1e-3)
    assert c.vertical_channel(wide, 1.0).nusselt == pytest.approx(2.87**-0.5 * wide**0.25, rel=1e-3)
    for El in np.geomspace(0.1, 1e5, 60):  # the two published fits of the same data
        assert c.vertical_channel(El, 1.0).nusselt == pytest.approx(c.vertical_channel_elenbaas(El, 1.0).nusselt, rel=0.09)


def test_optimum_spacing_maximises_heat():
    """Heat from a base of fixed width goes as h / S; its maximum over S is at the published optimum."""
    Ra_l = 1e7
    S = np.geomspace(0.01, 0.2, 4001)
    q = [c.vertical_channel(Ra_l * s**3, s).nusselt / s**2 for s in S]
    assert S[int(np.argmax(q))] == pytest.approx(c.optimum_spacing_natural(Ra_l, 1.0), rel=0.003)


def test_fin_channel_limits():
    small, large = c.fin_channel_forced(0.1, 0.7), c.fin_channel_forced(1e5, 0.7)
    assert small.nusselt == pytest.approx(0.1 * 0.7 / 2, rel=0.01)  # the air leaves at the fin temperature
    assert large.nusselt == pytest.approx(0.664 * math.sqrt(1e5) * 0.7 ** (1 / 3), rel=0.01)  # a flat plate
    assert large.flags and not small.flags


def test_air_layer_limits():
    assert c.air_layer(1700, tilt_deg=0).nusselt == 1.0  # still below the critical Rayleigh number 1708
    assert c.air_layer(1720, tilt_deg=0).nusselt > 1.0
    assert c.air_layer(1e6, tilt_deg=180).nusselt == pytest.approx(1.0)  # heated from above
    assert c.air_layer(10.0).nusselt == pytest.approx(1.0, abs=1e-6)
    turbulent = 0.0605 * 1e7 ** (1 / 3)
    assert c.air_layer(1e7, height_over_gap=40).nusselt == pytest.approx(turbulent, rel=0.05)


def _largest_step(fn, lo, hi, n=20001):
    x = np.geomspace(lo, hi, n)
    y = np.array([fn(v) for v in x])
    assert (np.diff(y) > -1e-12 * y[1:]).all(), "Nu must not fall as the driving number rises"
    return float(np.max(np.abs(np.diff(y)) / y[1:]))


@pytest.mark.parametrize("fn, lo, hi", [
    (lambda x: c.vertical_plate(x, 0.71).nusselt, 1e-1, 1e12),
    (lambda x: c.horizontal_plate_up(x).nusselt, 1.0, 1e11),
    (lambda x: c.horizontal_plate_down(x).nusselt, 1.0, 1e10),
    (lambda x: c.air_layer(x, tilt_deg=0).nusselt, 10.0, 1e8),
    (lambda x: c.air_layer(x, tilt_deg=45).nusselt, 10.0, 1e7),
    (lambda x: c.air_layer(x).nusselt, 10.0, 1e7),
    (lambda x: c.flat_plate(x, 0.71).nusselt, 1.0, 1e8),
    (lambda x: c.duct(x, 0.71, diameter_over_length=0.02).nusselt, 10.0, 1e6),
    (lambda x: c.duct(x, 0.71, diameter_over_length=0.0, aspect=0.1).nusselt, 10.0, 1e6),
    (lambda x: c.cylinder_crossflow(x, 0.71).nusselt, 1.0, 1e7),
], ids=["vertical", "up", "down", "layer0", "layer45", "layer90", "plate", "duct", "duct_fd", "cylinder"])
def test_regimes_join_without_a_jump(fn, lo, hi):
    assert _largest_step(fn, lo, hi) < 0.004  # a smooth curve steps by about 0.1 % on this grid


def test_published_steps_that_are_blended():
    """How far apart the published pieces are where they meet; outside the blend band the published value is exact."""
    assert 0.15 * 1e7 ** (1 / 3) / (0.54 * 1e7**0.25) - 1 == pytest.approx(0.064, abs=0.001)
    assert (0.642 + 0.370 * 1e4 ** (1 / 6)) ** 2 / (0.54 * 1e4**0.25) - 1 == pytest.approx(0.030, abs=0.002)
    for Ra in (3e4, 1e5, 1e6, 5e6):
        assert c.horizontal_plate_up(Ra).nusselt == pytest.approx(0.54 * Ra**0.25, rel=1e-12)
    for Ra in (2e7, 1e9):
        assert c.horizontal_plate_up(Ra).nusselt == pytest.approx(0.15 * Ra ** (1 / 3), rel=1e-12)


def test_air_layer_is_continuous_in_tilt():
    nu = [c.air_layer(5e4, tilt_deg=t).nusselt for t in np.linspace(0, 180, 1801)]
    assert np.max(np.abs(np.diff(nu))) < 0.02


@pytest.mark.parametrize("p, Re, xi", [(2, 1e5, 0.5), (2, 1e5, 0.1), (8, 1e6, 0.5), (8, 1e6, 1 / 9)])
def test_unheated_length_equals_the_integral_of_the_local_law(p, Re, xi):
    """The average factor against numerical integration of the published local forms."""
    m, a, b = (0.5, 3 / 4, 1 / 3) if p == 2 else (0.2, 9 / 10, 1 / 9)

    def local(u):  # x = xi + u^3 removes the end singularity
        x = xi + u**3
        return x**-m / (1 - (xi / x) ** a) ** b * 3 * u**2

    integral = quad(local, 0, (1 - xi) ** (1 / 3), epsabs=1e-12, epsrel=1e-10)[0] / (1 - xi)
    plain = 1 / (1 - m)
    ours = c.flat_plate(Re, 0.7, tripped=p == 8, unheated_fraction=xi).nusselt / c.flat_plate(Re, 0.7, tripped=p == 8).nusselt
    assert ours == pytest.approx(integral / plain, rel=2e-3)


def test_mixed_rule():
    assert c.combine_mixed(10, 0) == pytest.approx(10) and c.combine_mixed(3, 3) == pytest.approx(3 * 2 ** (1 / 3))
    assert c.combine_mixed(3, 3, "opposing") == 0.0
    with pytest.raises(InputError):
        c.combine_mixed(1, 1, "sideways")


def test_outside_the_range_returns_a_value_with_a_flag():
    for r in (c.vertical_plate(1e14, 0.7), c.horizontal_plate_down(10.0), c.duct(1e7, 0.7), c.jet_round(100, 0.7, 6, 3),
              c.cylinder_crossflow(0.01, 0.7), c.vertical_channel(1e7, 1.0), c.flat_plate(1e9, 0.7)):
        assert r.flags and not r.in_range and math.isfinite(r.nusselt) and r.nusselt > 0
        assert r.source and 0 < r.uncertainty < 1 and r.uncertainty_basis
    with pytest.raises(InputError):
        c.vertical_plate(-1.0, 0.7)


# ------------------------------------------------------------------ radiation
def test_view_factors_of_a_cube_close():
    p, q = c.view_factor_parallel(1, 1, 1), c.view_factor_perpendicular(1, 1, 1)
    assert p == pytest.approx(0.1998, abs=5e-5) and q == pytest.approx(0.2000, abs=5e-5)
    assert p + 4 * q == pytest.approx(1.0, abs=1e-12)


def test_view_factors_of_any_box_close_and_reciprocate():
    a, b, h = 0.3, 1.1, 0.7
    total = c.view_factor_parallel(a, b, h) + 2 * c.view_factor_perpendicular(b, h, a) + 2 * c.view_factor_perpendicular(a, h, b)
    assert total == pytest.approx(1.0, abs=1e-12)
    assert a * c.view_factor_perpendicular(a, h, b) == pytest.approx(h * c.view_factor_perpendicular(h, a, b), rel=1e-12)


def test_fin_channel_view_factor_limits_and_published_fit():
    f = c.view_factor_fin_channel
    assert f(1, 1e-4, 5) == pytest.approx(1.0, abs=3e-4)  # no fins: a flat base
    assert f(1, 3, 1e5) == pytest.approx(1 / 7, rel=1e-3)  # long channel: S / (S + 2H)
    for H in (0.5, 2.0, 5.0, 10.0):
        for L in (0.7, 2.0, 5.0, 20.0):
            r = math.sqrt(1 + L * L) - 1
            fit = 1 - 2 * H * r / (2 * H * L + r)  # Shabany (2008) eq. 5, stated within 11 % of exact
            assert f(1, H, L) == pytest.approx(fit, rel=0.11)


def test_effective_emissivity_is_the_cavity_formula():
    S, H, L, eps = 8e-3, 40e-3, 100.0, 0.3
    cavity = 1 / (1 + S / (S + 2 * H) * (1 / eps - 1))  # apparent emissivity of a long groove, on its opening
    ours = c.effective_emissivity(eps, c.view_factor_fin_channel(S, H, L)) * (S + 2 * H) / S
    assert ours == pytest.approx(cavity, rel=2e-3)
    assert c.effective_emissivity(0.8, 1.0) == pytest.approx(0.8)
    assert c.radiation_coefficient(1.0, 300, 300) == pytest.approx(4 * c.STEFAN_BOLTZMANN * 300**3)
