"""Thermal closed forms in fea.verify.analytic, checked against independent derivations, limits and published numbers.

No solver is involved. Each test names its tolerance; "round-off" means 1e-12 relative or tighter.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import sympy as sp
from scipy.integrate import quad, solve_bvp, solve_ivp

from fea.core.errors import InputError
from fea.verify.analytic import (
    FIN_BIOT_LIMIT,
    LUMPED_BIOT_LIMIT,
    bimetal_strip,
    cylinder_conduction,
    cylinder_thermal_stress,
    lumped_cooling,
    restrained_thermal_stress,
    slab_conduction,
    straight_fin,
)

RT = 1e-12  # round-off tolerance (relative)


# ------------------------------------------------------------------ helpers
def _sympy_bc(kind_spec, T, dT, s, k):
    """The boundary equation for one face, built in SymPy from the condition's physical meaning."""
    kind = kind_spec[0]
    q_in = s * k * dT  # heat flowing into the solid through a face with outward sign s
    if kind == "temperature":
        return sp.Eq(T, kind_spec[1])
    if kind == "flux":
        return sp.Eq(q_in, kind_spec[1])
    h, t_inf = kind_spec[1], kind_spec[2]
    return sp.Eq(q_in, h * (t_inf - T))


SIDE_CASES = [
    (("temperature", 400.0), ("temperature", 300.0)),
    (("temperature", 400.0), ("film", 25.0, 290.0)),
    (("flux", 5.0e3), ("film", 40.0, 300.0)),
    (("film", 15.0, 350.0), ("film", 60.0, 280.0)),
    (("film", 30.0, 310.0), ("flux", -2.0e3)),
    (("temperature", 320.0), ("flux", 1.5e3)),
]


# ------------------------------------------------------------------ slab
@pytest.mark.parametrize("gen", [0.0, 2.0e5, -5.0e4])
@pytest.mark.parametrize("left,right", SIDE_CASES)
def test_slab_matches_sympy_derivation(left, right, gen):
    """SymPy dsolve of -k T'' = g with the same conditions built independently; tolerance 1e-10 relative."""
    L, k = 0.04, 3.5
    x = sp.symbols("x", real=True)
    Tf = sp.Function("T")
    general = sp.dsolve(sp.Eq(sp.nsimplify(k) * Tf(x).diff(x, 2), -sp.nsimplify(gen)), Tf(x)).rhs  # floats recurse in dsolve
    consts = sorted(general.free_symbols - {x}, key=str)
    eqs = []
    for spec, s, x0 in ((left, -1, 0.0), (right, 1, L)):
        eqs.append(_sympy_bc(spec, general.subs(x, x0), general.diff(x).subs(x, x0), s, k))
    sol = sp.solve(eqs, consts, dict=True)[0]
    exact = sp.lambdify(x, general.subs(sol), "numpy")
    ref = slab_conduction(L, k, left=left, right=right, heat_generation=gen)
    xs = np.linspace(0.0, L, 41)
    np.testing.assert_allclose(ref["temperature"](xs), exact(xs) * np.ones_like(xs), rtol=1e-10)
    # energy balance: heat in through both faces plus generation is zero (round-off)
    total = ref["heat_in_left"] + ref["heat_in_right"] + ref["heat_generated"]
    scale = abs(ref["heat_in_left"]) + abs(ref["heat_in_right"]) + abs(ref["heat_generated"])
    assert abs(total) <= 1e-10 * scale
    # the reported maximum is the maximum of the field (to the sampling of a fine grid)
    fine = np.linspace(0.0, L, 20001)
    assert ref["max_temperature"] >= ref["temperature"](fine).max() - 1e-9


def test_slab_fixed_temperatures_and_generation_closed_forms():
    """Incropera eqs. 3.3 and 3.41 written out by hand: linear profile, and T0 + gL^2/(8k) at the middle."""
    L, k, t0, t1, g = 0.1, 2.0, 400.0, 300.0, 0.0
    ref = slab_conduction(L, k, left=("temperature", t0), right=("temperature", t1))
    assert ref["heat_flux"](0.03) == pytest.approx(k * (t0 - t1) / L, rel=RT)
    g = 1.0e5
    ref = slab_conduction(L, k, left=("temperature", t0), right=("temperature", t0), heat_generation=g)
    assert ref["max_temperature"] == pytest.approx(t0 + g * L**2 / (8 * k), rel=RT)
    assert ref["x_max_temperature"] == pytest.approx(L / 2, rel=1e-12)
    # flux in on the left, film on the right: T(L) = T_inf + (q0 + gL)/h
    q0, h, tinf = 3.0e3, 50.0, 290.0
    ref = slab_conduction(L, k, left=("flux", q0), right=("film", h, tinf), heat_generation=g)
    assert ref["temperature_right"] == pytest.approx(tinf + (q0 + g * L) / h, rel=RT)


def test_slab_rejects_flux_on_both_sides_and_bad_input():
    with pytest.raises(InputError):
        slab_conduction(0.1, 1.0, left=("flux", 100.0), right=("flux", -100.0))
    with pytest.raises(InputError):
        slab_conduction(0.1, 1.0, left=("flux", 100.0), right=("flux", 50.0))
    with pytest.raises(InputError):
        slab_conduction(0.1, 1.0, left=("radiation", 1.0), right=("temperature", 1.0))
    with pytest.raises(InputError):
        slab_conduction(0.1, -1.0, left=("temperature", 1.0), right=("temperature", 1.0))
    with pytest.raises(InputError):
        slab_conduction(0.1, 1.0, left=("film", 10.0), right=("temperature", 1.0))


# ------------------------------------------------------------------ cylinder conduction
@pytest.mark.parametrize("gen", [0.0, 3.0e6])
@pytest.mark.parametrize("inner,outer", SIDE_CASES)
def test_cylinder_matches_sympy_derivation(inner, outer, gen):
    """SymPy dsolve of (1/r)(r T')' = -g/k with conditions built independently; tolerance 1e-9 relative."""
    a, b, k = 0.02, 0.05, 16.0
    r = sp.symbols("r", positive=True)
    Tf = sp.Function("T")
    general = sp.dsolve(sp.Eq((r * Tf(r).diff(r)).diff(r) / r, -sp.nsimplify(gen) / sp.nsimplify(k)), Tf(r)).rhs
    consts = sorted(general.free_symbols - {r}, key=str)
    eqs = [
        _sympy_bc(spec, general.subs(r, r0), general.diff(r).subs(r, r0), s, k)
        for spec, s, r0 in ((inner, -1, a), (outer, 1, b))
    ]
    sol = sp.solve(eqs, consts, dict=True)[0]
    exact = sp.lambdify(r, general.subs(sol), "numpy")
    ref = cylinder_conduction(a, b, k, inner=inner, outer=outer, heat_generation=gen)
    rs = np.linspace(a, b, 31)
    np.testing.assert_allclose(ref["temperature"](rs), exact(rs) * np.ones_like(rs), rtol=1e-9)
    total = ref["heat_rate_inner"] + ref["heat_rate_outer"] + ref["heat_generated"]
    scale = abs(ref["heat_rate_inner"]) + abs(ref["heat_rate_outer"]) + abs(ref["heat_generated"])
    assert abs(total) <= 1e-10 * scale


def test_cylinder_resistance_network_and_thin_wall_limit():
    """Series resistances ln(b/a)/(2 pi k) + 1/(2 pi b h) (Incropera eq. 3.32); thin wall tends to the slab."""
    a, b, k, h, tinf, t_in = 0.01, 0.03, 0.2, 12.0, 295.0, 360.0
    ref = cylinder_conduction(a, b, k, inner=("temperature", t_in), outer=("film", h, tinf))
    r_total = math.log(b / a) / (2 * math.pi * k) + 1 / (2 * math.pi * b * h)
    assert ref["heat_rate_inner"] == pytest.approx((t_in - tinf) / r_total, rel=1e-12)
    ref0 = cylinder_conduction(a, b, k, inner=("temperature", 400.0), outer=("temperature", 300.0))
    assert ref0["thermal_resistance"] == pytest.approx(math.log(b / a) / (2 * math.pi * k), rel=RT)
    # thin wall t/a = 1e-4: flux at the bore within 1e-4 of the slab value k dT / t
    a, t = 1.0, 1e-4
    thin = cylinder_conduction(a, a + t, 10.0, inner=("temperature", 310.0), outer=("temperature", 300.0))
    assert thin["heat_in_inner"] == pytest.approx(10.0 * 10.0 / t, rel=1e-4)


def test_cylinder_rejects_bad_geometry():
    with pytest.raises(InputError):
        cylinder_conduction(0.05, 0.02, 1.0, inner=("temperature", 1.0), outer=("temperature", 0.0))
    with pytest.raises(InputError):
        cylinder_conduction(0.01, 0.02, 1.0, inner=("flux", 1.0), outer=("flux", 1.0))


# ------------------------------------------------------------------ fin
FIN = {"length": 0.05, "conductivity": 180.0, "perimeter": math.pi * 0.005, "area": math.pi * 0.005**2 / 4,
       "film_coefficient": 100.0, "base_temperature": 373.15, "ambient_temperature": 298.15}


def _fin(**kw):
    args = {**FIN, **kw}
    tip_kw = {k: args.pop(k) for k in ("tip", "tip_temperature", "tip_film") if k in args}
    return straight_fin(*args.values(), **tip_kw)


def test_fin_convective_tip_matches_solve_bvp():
    """scipy solve_bvp of theta'' = m^2 theta, -k theta'(L) = h theta(L); tolerance 1e-6 relative."""
    ref = _fin(tip="convective")
    m = ref["m"]
    L, k, h = FIN["length"], FIN["conductivity"], FIN["film_coefficient"]
    th_b = FIN["base_temperature"] - FIN["ambient_temperature"]

    def ode(x, y):
        return np.vstack([y[1], m**2 * y[0]])

    def bc(y0, yl):
        return np.array([y0[0] - th_b, k * yl[1] + h * yl[0]])

    xs = np.linspace(0, L, 51)
    sol = solve_bvp(ode, bc, xs, np.vstack([np.full_like(xs, th_b), np.zeros_like(xs)]), tol=1e-10, max_nodes=100000)
    assert sol.success
    np.testing.assert_allclose(ref["temperature"](xs) - FIN["ambient_temperature"], sol.sol(xs)[0], rtol=1e-6)
    q_bvp = -k * FIN["area"] * sol.sol(0.0)[1]
    assert ref["heat_rate"] == pytest.approx(q_bvp, rel=1e-6)


@pytest.mark.parametrize("tip", ["convective", "adiabatic"])
def test_fin_energy_balance(tip):
    """Base heat rate = integral of h P theta along the fin + tip loss h A theta(L); quad, 1e-9 relative."""
    ref = _fin(tip=tip)
    h, P, A, L = FIN["film_coefficient"], FIN["perimeter"], FIN["area"], FIN["length"]
    tinf = FIN["ambient_temperature"]
    side, _ = quad(lambda x: h * P * (float(ref["temperature"](x)) - tinf), 0, L, epsabs=0, epsrel=1e-12)
    tip_loss = h * A * (ref["tip_temperature"] - tinf) if tip == "convective" else 0.0
    assert ref["heat_rate"] == pytest.approx(side + tip_loss, rel=1e-9)


def test_fin_tip_condition_limits():
    """The four Table 3.4 cases agree in their common limits."""
    adiabatic = _fin(tip="adiabatic")
    # convective tip with a vanishing tip film is the adiabatic fin (1e-9 relative at h_tip = 1e-9 h)
    near = _fin(tip="convective", tip_film=1e-7)
    assert near["heat_rate"] == pytest.approx(adiabatic["heat_rate"], rel=1e-9)
    exact0 = _fin(tip="convective", tip_film=0.0)
    assert exact0["heat_rate"] == pytest.approx(adiabatic["heat_rate"], rel=RT)
    # prescribed tip temperature equal to the adiabatic tip temperature reproduces the adiabatic fin
    tt = _fin(tip="temperature", tip_temperature=adiabatic["tip_temperature"])
    xs = np.linspace(0, FIN["length"], 21)
    np.testing.assert_allclose(tt["temperature"](xs), adiabatic["temperature"](xs), rtol=1e-12)
    assert tt["heat_rate"] == pytest.approx(adiabatic["heat_rate"], rel=1e-10)
    # long fins (mL = 40): every finite-tip case tends to the infinite fin (1e-12 relative)
    long_l = 40.0 / adiabatic["m"]
    inf = _fin(tip="infinite")
    for tip, extra in (("convective", {}), ("adiabatic", {}), ("temperature", {"tip_temperature": FIN["ambient_temperature"]})):
        q = _fin(tip=tip, length=long_l, **extra)["heat_rate"]
        assert q == pytest.approx(inf["heat_rate"], rel=1e-12)
    # extreme mL = 2000 must not overflow
    huge = _fin(tip="convective", length=2000.0 / adiabatic["m"])
    assert huge["heat_rate"] == pytest.approx(inf["heat_rate"], rel=RT)
    assert np.isfinite(huge["temperature"](np.linspace(0, 2000.0 / adiabatic["m"], 7))).all()


def test_fin_corrected_length_approximates_convective_tip():
    """Adiabatic fin of length L + A/P approximates the convective tip (Incropera sec. 3.6.4); 0.5% here."""
    conv = _fin(tip="convective")
    corrected = _fin(tip="adiabatic", length=FIN["length"] + FIN["area"] / FIN["perimeter"])
    assert corrected["heat_rate"] == pytest.approx(conv["heat_rate"], rel=5e-3)


@pytest.mark.parametrize("k,published", [(398.0, 8.3), (180.0, 5.6), (14.0, 1.6)])
def test_fin_published_long_rods(k, published):
    """Incropera's worked example of long 5 mm rods (h = 100, base 100 C, air 25 C): 8.3, 5.6 and 1.6 W.

    The published values have two significant figures; tolerance is half the last digit (0.05 W).
    """
    ref = _fin(tip="infinite", conductivity=k)
    assert abs(ref["heat_rate"] - published) <= 0.05


def test_fin_efficiency_and_biot_flag():
    """Adiabatic efficiency tanh(mL)/(mL) (Incropera eq. 3.89); the Biot flag appears above its limit."""
    ref = _fin(tip="adiabatic")
    mL = ref["mL"]
    assert ref["efficiency"] == pytest.approx(math.tanh(mL) / mL, rel=RT)
    assert ref["effectiveness"] == pytest.approx(ref["heat_rate"] / (FIN["film_coefficient"] * FIN["area"] * 75.0), rel=RT)
    assert ref.notes == ()
    fat = _fin(tip="adiabatic", conductivity=0.5)
    assert fat["biot"] > FIN_BIOT_LIMIT and fat.notes
    with pytest.raises(InputError):
        _fin(tip="temperature")


# ------------------------------------------------------------------ lumped capacity
def test_lumped_matches_ode_and_energy():
    """solve_ivp of rho V c dT/dt = -h A (T - T_inf) (rtol 1e-11) and heat released = integral of h A theta dt."""
    V, As, rho, c, h, ti, tinf = 1e-6, 6e-4, 7800.0, 460.0, 25.0, 800.0, 300.0
    ref = lumped_cooling(V, As, rho, c, h, ti, tinf, conductivity=40.0)
    ts = np.linspace(0, 5 * ref["time_constant"], 11)
    sol = solve_ivp(lambda t, T: -h * As * (T - tinf) / (rho * V * c), (0, ts[-1]), [ti], t_eval=ts, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ref["temperature"](ts), sol.y[0], rtol=1e-9)
    t_end = 3 * ref["time_constant"]
    released, _ = quad(lambda t: h * As * (float(ref["temperature"](t)) - tinf), 0, t_end, epsrel=1e-12)
    assert float(ref["heat_released"](t_end)) == pytest.approx(released, rel=1e-10)
    assert float(ref["temperature"](ref["time_constant"])) == pytest.approx(tinf + (ti - tinf) / math.e, rel=RT)
    assert float(ref["heat_released"](1e9)) == pytest.approx(ref["total_heat"], rel=RT)
    assert ref["biot"] < LUMPED_BIOT_LIMIT and ref.notes == ()


def test_lumped_published_thermocouple_example():
    """Incropera's thermocouple example: D = 0.706 mm gives tau = 1 s; 25 C to 199 C in 200 C gas takes 5.2 s."""
    rho, c, h, k = 8500.0, 400.0, 400.0, 20.0
    d = 6 * h * 1.0 / (rho * c)
    assert d == pytest.approx(0.706e-3, abs=0.5e-6)
    ref = lumped_cooling(math.pi * d**3 / 6, math.pi * d**2, rho, c, h, 298.15, 473.15, conductivity=k)
    assert ref["time_constant"] == pytest.approx(1.0, rel=RT)
    assert ref["biot"] == pytest.approx(2.35e-3, rel=0.01)
    t = ref["time_constant"] * math.log((298.15 - 473.15) / (472.15 - 473.15))
    assert t == pytest.approx(5.2, abs=0.05)
    assert float(ref["temperature"](t)) == pytest.approx(472.15, rel=RT)


def test_lumped_flags_large_biot():
    ref = lumped_cooling(1e-3, 0.06, 2700.0, 900.0, 500.0, 500.0, 300.0, conductivity=0.5)
    assert ref["biot"] >= LUMPED_BIOT_LIMIT and ref.notes


# ------------------------------------------------------------------ restrained thermal stress
def _iso_stiffness(E, nu):
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[np.arange(3), np.arange(3)] += 2 * mu
    C[np.arange(3, 6), np.arange(3, 6)] = mu  # tensor shear strain: sigma_xy = 2 mu e_xy
    return C


@pytest.mark.parametrize("restraint", ["free", "axial", "biaxial", "triaxial"])
def test_restrained_stress_matches_generalized_hooke(restraint):
    """sigma = C (eps - a dT I) with the reported strains reproduces the stresses, and free directions carry none."""
    E, nu, alpha, dT = 200e9, 0.3, 12e-6, 150.0
    ref = restrained_thermal_stress(E, nu, alpha, dT, restraint=restraint)
    eps = np.array([ref["strain_xx"], ref["strain_yy"], ref["strain_zz"], 0, 0, 0])
    sig = _iso_stiffness(E, nu) @ (eps - alpha * dT * np.array([1, 1, 1, 0, 0, 0]))
    np.testing.assert_allclose(sig[:3], [ref["stress_xx"], ref["stress_yy"], ref["stress_zz"]], rtol=1e-12, atol=1e-3)
    expected = {"free": 0.0, "axial": -E * alpha * dT, "biaxial": -E * alpha * dT / (1 - nu),
                "triaxial": -E * alpha * dT / (1 - 2 * nu)}[restraint]
    assert ref["blocked_stress"] == pytest.approx(expected, rel=RT, abs=1e-6)
    field = ref["stress"](np.zeros((4, 3)))
    assert field.shape == (4, 6) and np.allclose(field[:, 0], ref["stress_xx"])


# ------------------------------------------------------------------ bimetal strip
@pytest.mark.parametrize("t1,t2,e1,e2", [(1e-3, 1e-3, 200e9, 200e9), (0.4e-3, 1.1e-3, 70e9, 210e9),
                                         (2e-3, 0.3e-3, 110e9, 140e9), (0.5e-3, 0.5e-3, 400e9, 50e9)])
def test_bimetal_balance_equals_timoshenko(t1, t2, e1, e2):
    """Force-and-moment balance curvature equals Timoshenko's closed form (1e-12); stresses carry no force or moment."""
    a1, a2, dT = 1.5e-6, 18e-6, 120.0
    ref = bimetal_strip(t1, t2, e1, e2, a1, a2, dT, length=0.05)
    assert ref["curvature"] == pytest.approx(ref["curvature_timoshenko"], rel=1e-12)
    h = t1 + t2
    stress = ref["stress"]
    force = quad(lambda y: float(stress(y)), 0, t1, epsrel=1e-13)[0] + quad(lambda y: float(stress(y)), t1, h, epsrel=1e-13)[0]
    moment = (quad(lambda y: float(stress(y)) * y, 0, t1, epsrel=1e-13)[0]
              + quad(lambda y: float(stress(y)) * y, t1, h, epsrel=1e-13)[0])
    scale = ref["max_abs_stress"] * h
    assert abs(force) <= 1e-10 * scale
    assert abs(moment) <= 1e-10 * scale * h
    assert ref["curvature"] > 0  # layer 2 expands more and ends on the convex side
    assert ref["tip_deflection"] == pytest.approx(-ref["curvature"] * 0.05**2 / 2, rel=RT)


def test_bimetal_classic_special_cases():
    """Equal layers: kappa = 3 (a2 - a1) dT / (2h) (Timoshenko 1925); swapping layers flips the sign; no mismatch, no stress."""
    t, E, a1, a2, dT = 0.5e-3, 190e9, 10e-6, 17e-6, 80.0
    ref = bimetal_strip(t, t, E, E, a1, a2, dT)
    assert ref["curvature"] == pytest.approx(1.5 * (a2 - a1) * dT / (2 * t), rel=1e-12)
    swapped = bimetal_strip(0.7e-3, 0.3e-3, 100e9, 200e9, a2, a1, dT)
    direct = bimetal_strip(0.3e-3, 0.7e-3, 200e9, 100e9, a1, a2, dT)
    assert swapped["curvature"] == pytest.approx(-direct["curvature"], rel=1e-12)
    same = bimetal_strip(1e-3, 2e-3, 70e9, 200e9, 12e-6, 12e-6, 100.0)
    assert same["curvature"] == 0.0 and same["max_abs_stress"] <= 1e-6
    assert same["interface_strain"] == pytest.approx(12e-6 * 100.0, rel=1e-12)


def test_bimetal_plate_uses_biaxial_modulus():
    """width_factor='plate' equals the beam result with E / (1 - nu) for each layer (round-off)."""
    args = (0.4e-3, 0.6e-3, 70e9, 200e9, 23e-6, 12e-6, 50.0)
    plate = bimetal_strip(*args, width_factor="plate", poisson_1=0.33, poisson_2=0.29)
    beam = bimetal_strip(0.4e-3, 0.6e-3, 70e9 / 0.67, 200e9 / 0.71, 23e-6, 12e-6, 50.0)
    assert plate["curvature"] == pytest.approx(beam["curvature"], rel=1e-12)
    assert plate["stress_top"] == pytest.approx(beam["stress_top"], rel=1e-12)
    with pytest.raises(InputError):
        bimetal_strip(*args, width_factor="plate")


# ------------------------------------------------------------------ thick cylinder, radial temperature gradient
CYL = {"inner_radius": 0.05, "outer_radius": 0.12, "youngs_modulus": 200e9, "poisson_ratio": 0.3,
       "expansion": 12e-6, "inner_temperature": 420.0, "outer_temperature": 300.0}


def _cyl(ends, **kw):
    args = {**CYL, **kw}
    t_ref = args.pop("reference_temperature", 300.0)
    return cylinder_thermal_stress(*args.values(), ends=ends, reference_temperature=t_ref)


ENDS = ["plane_strain", "plane_stress", "free_ends"]


@pytest.mark.parametrize("ends", ENDS)
def test_cylinder_thermal_equilibrium_boundaries_compatibility(ends):
    """Radial equilibrium and compatibility by central differences (1e-6 of the peak stress / strain);
    traction-free surfaces (round-off)."""
    ref = _cyl(ends)
    a, b, E, nu, alpha = (CYL[k] for k in ("inner_radius", "outer_radius", "youngs_modulus", "poisson_ratio", "expansion"))
    r = np.linspace(a * 1.01, b * 0.99, 50)
    d = 1e-6 * a
    sr, st, sz = ref["radial_stress"], ref["hoop_stress"], ref["axial_stress"]
    peak = max(np.abs(st(np.linspace(a, b, 200))).max(), 1.0)
    resid = (sr(r + d) - sr(r - d)) / (2 * d) + (sr(r) - st(r)) / r
    assert np.abs(resid * r).max() <= 1e-6 * peak
    assert abs(float(sr(a))) <= 1e-9 * peak and abs(float(sr(b))) <= 1e-9 * peak
    u = ref["radial_displacement"]
    dT = ref["temperature"](r) - 300.0
    eps_r_hooke = (sr(r) - nu * (st(r) + sz(r))) / E + alpha * dT
    eps_r_kin = (u(r + d) - u(r - d)) / (2 * d)
    assert np.abs(eps_r_kin - eps_r_hooke).max() <= 1e-6 * np.abs(eps_r_hooke).max()


def test_cylinder_thermal_matches_navier_bvp():
    """Independent derivation: plane-strain Navier ODE u'' + u'/r - u/r^2 = (1+nu)/(1-nu) alpha T' with
    sigma_r(a) = sigma_r(b) = 0, solved by solve_bvp (tol 1e-10); displacement and stresses within 1e-6."""
    a, b, E, nu, alpha = (CYL[k] for k in ("inner_radius", "outer_radius", "youngs_modulus", "poisson_ratio", "expansion"))
    ta, tb, tref = CYL["inner_temperature"], CYL["outer_temperature"], 300.0
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    beta = (3 * lam + 2 * mu) * alpha
    c1 = (tb - ta) / math.log(b / a)

    def dT(r):
        return ta - tref + c1 * np.log(r / a)

    def ode(r, y):
        return np.vstack([y[1], -y[1] / r + y[0] / r**2 + (1 + nu) / (1 - nu) * alpha * c1 / r])

    def sig_r(r, u, du):
        return lam * (du + u / r) + 2 * mu * du - beta * dT(r)

    def bc(ya, yb):
        return np.array([sig_r(a, ya[0], ya[1]), sig_r(b, yb[0], yb[1])])

    rs = np.linspace(a, b, 60)
    sol = solve_bvp(ode, bc, rs, np.vstack([np.full_like(rs, 1e-5), np.zeros_like(rs)]), tol=1e-10, max_nodes=200000)
    assert sol.success
    u, du = sol.sol(rs)
    ref = _cyl("plane_strain")
    np.testing.assert_allclose(ref["radial_displacement"](rs), u, rtol=1e-6)
    hoop = lam * (du + u / rs) + 2 * mu * u / rs - beta * dT(rs)
    peak = np.abs(hoop).max()
    assert np.abs(ref["hoop_stress"](rs) - hoop).max() <= 1e-6 * peak
    assert np.abs(ref["radial_stress"](rs) - sig_r(rs, u, du)).max() <= 1e-6 * peak


def test_cylinder_thermal_matches_textbook_log_formulas():
    """Timoshenko & Goodier's explicit steady-flow formulas (outer surface at the reference temperature,
    T_i the inner excess temperature): sigma_r, sigma_t and sigma_z (free ends); round-off (1e-11)."""
    a, b, E, nu, alpha = (CYL[k] for k in ("inner_radius", "outer_radius", "youngs_modulus", "poisson_ratio", "expansion"))
    ti = CYL["inner_temperature"] - CYL["outer_temperature"]
    ref = _cyl("free_ends", reference_temperature=CYL["outer_temperature"])
    r = np.linspace(a, b, 25)
    lb = math.log(b / a)
    pre = alpha * E * ti / (2 * (1 - nu) * lb)
    k2 = a**2 / (b**2 - a**2)
    s_r = pre * (-np.log(b / r) - k2 * (1 - b**2 / r**2) * lb)
    s_t = pre * (1 - np.log(b / r) - k2 * (1 + b**2 / r**2) * lb)
    s_z = pre * (1 - 2 * np.log(b / r) - 2 * k2 * lb)
    peak = np.abs(s_t).max()
    assert np.abs(ref["radial_stress"](r) - s_r).max() <= 1e-11 * peak
    assert np.abs(ref["hoop_stress"](r) - s_t).max() <= 1e-11 * peak
    assert np.abs(ref["axial_stress"](r) - s_z).max() <= 1e-11 * peak
    # free ends: sigma_z equals sigma_t at both surfaces (sigma_r = 0 there)
    assert ref["axial_stress_inner"] == pytest.approx(ref["hoop_stress_inner"], rel=1e-10)
    assert ref["axial_stress_outer"] == pytest.approx(ref["hoop_stress_outer"], rel=1e-10)
    # plane strain: sigma_z = nu (sigma_r + sigma_t) - E alpha T
    ps = _cyl("plane_strain", reference_temperature=CYL["outer_temperature"])
    T = ps["temperature"](r) - CYL["outer_temperature"]
    np.testing.assert_allclose(ps["axial_stress"](r), nu * (s_r + s_t) - E * alpha * T, rtol=1e-10, atol=1e-11 * peak)


def test_cylinder_thermal_free_ends_zero_axial_force_and_uniform_strain():
    """Free ends: integral of sigma_z r dr is zero (64-point Gauss, 1e-10 of peak x area) and the axial strain is uniform."""
    ref = _cyl("free_ends")
    a, b = CYL["inner_radius"], CYL["outer_radius"]
    xg, wg = np.polynomial.legendre.leggauss(64)  # smooth integrand (log and polynomial): 64 points suffice
    rg = 0.5 * (b - a) * xg + 0.5 * (b + a)
    force = float(np.sum(0.5 * (b - a) * wg * ref["axial_stress"](rg) * 2 * math.pi * rg))
    peak = abs(ref["axial_stress_inner"])
    assert abs(force) <= 1e-10 * peak * math.pi * (b**2 - a**2)
    eps = ref["axial_strain"](np.linspace(a, b, 30))
    assert np.ptp(eps) <= 1e-12 * abs(eps).max()
    assert ref["uniform_axial_strain"] == pytest.approx(float(eps[0]), rel=1e-12)


@pytest.mark.parametrize("ends", ENDS)
def test_cylinder_uniform_temperature(ends):
    """A uniform rise gives no stress, except sigma_z = -E alpha dT in plane strain (round-off)."""
    dT = 75.0
    ref = _cyl(ends, inner_temperature=300.0 + dT, outer_temperature=300.0 + dT)
    r = np.linspace(CYL["inner_radius"], CYL["outer_radius"], 20)
    scale = CYL["youngs_modulus"] * CYL["expansion"] * dT
    assert np.abs(ref["radial_stress"](r)).max() <= 1e-9 * scale
    assert np.abs(ref["hoop_stress"](r)).max() <= 1e-9 * scale
    expected_z = -scale if ends == "plane_strain" else 0.0
    assert np.abs(ref["axial_stress"](r) - expected_z).max() <= 1e-9 * scale
    if ends != "plane_strain":  # free thermal growth u = alpha dT r
        np.testing.assert_allclose(ref["radial_displacement"](r), CYL["expansion"] * dT * r, rtol=1e-9)


def test_cylinder_thin_wall_limit():
    """Thin tube with dT across the wall: sigma_t = sigma_z = -/+ E alpha dT / (2 (1 - nu)) at the hot/cold surface
    (Timoshenko & Goodier, thin-wall limit); within 0.2% at t/a = 1e-3."""
    a = 1.0
    ref = _cyl("free_ends", inner_radius=a, outer_radius=a * 1.001, inner_temperature=350.0, outer_temperature=300.0)
    limit = CYL["youngs_modulus"] * CYL["expansion"] * 50.0 / (2 * (1 - CYL["poisson_ratio"]))
    assert ref["hoop_stress_inner"] == pytest.approx(-limit, rel=2e-3)
    assert ref["hoop_stress_outer"] == pytest.approx(limit, rel=2e-3)


def test_cylinder_cartesian_stress_rotates_polar():
    """stress(x, y, z) is the polar tensor rotated: on the x axis xx = sigma_r, yy = sigma_t; invariants match."""
    ref = _cyl("free_ends")
    r0 = 0.08
    on_x = ref["stress"](r0, 0.0, 0.3)
    assert on_x[0] == pytest.approx(float(ref["radial_stress"](r0)), rel=RT)
    assert on_x[1] == pytest.approx(float(ref["hoop_stress"](r0)), rel=RT)
    th = np.linspace(0, 2 * np.pi, 9)
    s = ref["stress"](r0 * np.cos(th), r0 * np.sin(th), np.zeros_like(th))
    assert s.shape == (9, 6)
    np.testing.assert_allclose(s[:, 0] + s[:, 1], float(ref["radial_stress"](r0) + ref["hoop_stress"](r0)), rtol=1e-12)
    det2 = s[:, 0] * s[:, 1] - s[:, 3] ** 2
    np.testing.assert_allclose(det2, float(ref["radial_stress"](r0) * ref["hoop_stress"](r0)), rtol=1e-10)
    assert np.all(s[:, 4:] == 0.0)


def test_reference_to_dict_is_json_safe():
    import json

    for ref in (_cyl("plane_stress"), _fin(tip="adiabatic"),
                slab_conduction(0.1, 1.0, left=("temperature", 1.0), right=("film", 5.0, 0.0))):
        out = json.loads(json.dumps(ref.to_dict()))
        assert out["citation"] and out["validity"] and out["values"]


def test_cylinder_thermal_published_roark_case():
    """Roark & Young, Roark's Formulas for Stress and Strain, 5th ed. (1975) p. 585, sec. 15.6 case 16, as
    restated in Autodesk's Fusion verification 'Thermal stress 01': a = 1 in, b = 2 in, E = 3e7 psi,
    nu = 0.3, alpha = 6e-6 /F, 10 F across the wall, free ends. Hoop stress -1574 psi at the hotter bore and
    +998 psi outside. The formulas are unit-consistent, so psi, inch and F are passed as is; tolerance 0.5 psi."""
    ref = cylinder_thermal_stress(1.0, 2.0, 3.0e7, 0.3, 6.0e-6, 10.0, 0.0, ends="free_ends", reference_temperature=0.0)
    assert abs(ref["hoop_stress_inner"] - (-1574.0)) <= 0.5
    assert abs(ref["hoop_stress_outer"] - 998.0) <= 0.5
