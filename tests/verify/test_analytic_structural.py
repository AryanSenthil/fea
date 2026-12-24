"""Structural closed forms in fea.verify.analytic, checked against independent derivations.

Independent checks used here: SymPy solutions of the governing ODEs (bar, Euler-Bernoulli and Timoshenko
beams, Lame cylinder and sphere), an Airy stress function for Kirsch, SymPy integration of the Kirsch strains
for its displacement, finite differences of the returned fields (equilibrium, compatibility), limits (thin
wall, infinite shear stiffness, small hole) and textbook coefficients (PL^3/3EI and similar).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.verify import analytic as an

sp = pytest.importorskip("sympy")

RTOL = 1e-11  # closed form vs SymPy evaluated in floating point
FD_STEP = 1e-6  # relative central-difference step
FD_RTOL = 1e-6  # finite-difference checks, relative to the field scale


def _close(a, b, rtol=RTOL, scale=None):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    s = scale if scale is not None else max(np.max(np.abs(b)), 1e-300)
    assert np.max(np.abs(a - b)) <= rtol * s, (a, b)


# ------------------------------------------------------------------------------------------ axial bar
def test_axial_bar_matches_ode_solution():
    L, A, E, F, q = 2.0, 3e-4, 70e9, 1.5e4, -2.0e3
    x, c1, c2 = sp.symbols("x c1 c2")
    Ls, EAs, Fs, qs = sp.Integer(2), sp.Integer(21 * 10**6), sp.Integer(15000), sp.Integer(-2000)
    gen = sp.integrate(sp.integrate(-qs / EAs, x), x) + c1 * x + c2  # E A u'' = -q
    consts = sp.solve([gen.subs(x, 0), EAs * sp.diff(gen, x).subs(x, Ls) - Fs], [c1, c2], dict=True)[0]
    sol = gen.subs(consts)
    ref = an.axial_bar(L, A, E, end_force=F, distributed=q)
    xs = np.linspace(0, L, 7)
    _close(ref["displacement"](xs), [float(sol.subs(x, v)) for v in xs])
    assert ref["elongation"] == pytest.approx(float(sol.subs(x, L)), rel=RTOL)
    # equilibrium dN/dx + q = 0 and constitutive N = EA u'
    h = FD_STEP * L
    xm = np.linspace(0.1, 1.9, 5)
    dN = (ref["axial_force"](xm + h) - ref["axial_force"](xm - h)) / (2 * h)
    _close(dN + q, 0.0 * xm, rtol=FD_RTOL, scale=abs(q))
    du = (ref["displacement"](xm + h) - ref["displacement"](xm - h)) / (2 * h)
    _close(du, ref["strain"](xm), rtol=FD_RTOL)
    assert ref["max_stress"] == pytest.approx(F / A)  # |F| > |F + qL| here: the free end governs
    assert an.axial_bar(L, A, E, end_force=F, distributed=-q)["max_stress"] == pytest.approx((F - q * L) / A)
    assert ref["stiffness"] == pytest.approx(E * A / L)


# ------------------------------------------------------------------------------------------------ beams
def _timoshenko_sympy(L, EI, kGA, w, left, right, x_end=None):
    """Solve EI psi'' = -Q, Q' = -w, v' = psi + Q/kGA (kGA None: v' = psi) on [0, x_end] with given BCs.

    BC kinds: ("clamped",) v = psi = 0; ("pinned",) v = 0, EI psi' = 0; ("free", P, M0) Q = P, EI psi' = M0;
    ("symmetry", Q) psi = 0 and Q = given. Returns sympy expressions (v, psi, M, Q) in x.
    """
    x = sp.symbols("x")
    Q0, c1, c2, c3 = sp.symbols("Q0 c1 c2 c3")
    Q = Q0 - w * x
    psi = -(Q0 * x**2 / 2 - w * x**3 / 6) / EI + c1 * x + c2
    slope = psi + (0 if kGA is None else Q / kGA)
    v = sp.integrate(slope, x) + c3
    M = EI * sp.diff(psi, x)
    x_end = L if x_end is None else x_end
    eqs = []
    for bc, at in ((left, 0), (right, x_end)):
        kind = bc[0]
        if kind == "clamped":
            eqs += [v.subs(x, at), psi.subs(x, at)]
        elif kind == "pinned":
            eqs += [v.subs(x, at), M.subs(x, at)]
        elif kind == "free":
            eqs += [Q.subs(x, at) - bc[1], M.subs(x, at) - bc[2]]
        elif kind == "symmetry":
            eqs += [psi.subs(x, at), Q.subs(x, at) - bc[1]]
    sol = sp.solve(eqs, [Q0, c1, c2, c3], dict=True)[0]
    return x, v.subs(sol), psi.subs(sol), M.subs(sol), Q.subs(sol)


def _num(expr, x, xs):
    f = sp.lambdify(x, expr, "numpy")
    return np.broadcast_to(np.asarray(f(xs), dtype=float), xs.shape)


L_B, E_B, I_B, KGA = 2.0, 3.0, 1.0, 5.0  # EI = 3; a stubby beam so the shear part is large
W_B, P_B, M_B = 7.0, 11.0, 13.0


@pytest.mark.parametrize("kga", [None, KGA])
def test_cantilever_matches_timoshenko_ode(kga):
    x, v, psi, M, Q = _timoshenko_sympy(L_B, E_B * I_B, kga, W_B, ("clamped",), ("free", P_B, M_B))
    ref = an.cantilever_beam(L_B, E_B, I_B, end_force=P_B, end_moment=M_B, distributed=W_B, shear_stiffness=kga)
    xs = np.linspace(0, L_B, 9)
    _close(ref["deflection"](xs), _num(v, x, xs))
    _close(ref["rotation"](xs), _num(psi, x, xs))
    _close(ref["moment"](xs), _num(M, x, xs))
    _close(ref["shear_force"](xs), _num(Q, x, xs))


@pytest.mark.parametrize("kga", [None, KGA])
def test_simply_supported_matches_timoshenko_ode(kga):
    EI = E_B * I_B
    x, v1, psi1, M1, Q1 = _timoshenko_sympy(L_B, EI, kga, W_B, ("pinned",), ("pinned",))
    _, v2, psi2, M2, Q2 = _timoshenko_sympy(L_B, EI, kga, 0, ("pinned",), ("symmetry", P_B / 2), x_end=L_B / 2)
    ref = an.simply_supported_beam(L_B, E_B, I_B, distributed=W_B, center_force=P_B, shear_stiffness=kga)
    xs = np.linspace(0, L_B / 2, 7)
    _close(ref["deflection"](xs), _num(v1 + v2, x, xs))
    _close(ref["rotation"](xs), _num(psi1 + psi2, x, xs))
    _close(ref["moment"](xs), _num(M1 + M2, x, xs))
    _close(ref["shear_force"](xs[:-1]), _num(Q1 + Q2, x, xs[:-1]))
    # symmetry about mid-span
    _close(ref["deflection"](L_B - xs), ref["deflection"](xs))
    _close(ref["rotation"](L_B - xs), -ref["rotation"](xs), scale=1.0)


@pytest.mark.parametrize("kga", [None, KGA])
def test_fixed_fixed_matches_timoshenko_ode(kga):
    EI = E_B * I_B
    x, v1, psi1, M1, Q1 = _timoshenko_sympy(L_B, EI, kga, W_B, ("clamped",), ("clamped",))
    _, v2, psi2, M2, Q2 = _timoshenko_sympy(L_B, EI, kga, 0, ("clamped",), ("symmetry", P_B / 2), x_end=L_B / 2)
    ref = an.fixed_fixed_beam(L_B, E_B, I_B, distributed=W_B, center_force=P_B, shear_stiffness=kga)
    xs = np.linspace(0, L_B / 2, 7)
    _close(ref["deflection"](xs), _num(v1 + v2, x, xs))
    _close(ref["rotation"](xs), _num(psi1 + psi2, x, xs), scale=1.0)
    _close(ref["moment"](xs), _num(M1 + M2, x, xs))
    _close(ref["deflection"](L_B - xs), ref["deflection"](xs))


def test_beam_textbook_coefficients():
    L, E, I, P, w, M0 = 1.7, 210e9, 3.2e-7, 900.0, 1200.0, 250.0
    EI = E * I
    c = an.cantilever_beam(L, E, I, end_force=P)
    assert c["tip_deflection"] == pytest.approx(P * L**3 / (3 * EI), rel=1e-14)
    assert c["tip_rotation"] == pytest.approx(P * L**2 / (2 * EI), rel=1e-14)
    assert an.cantilever_beam(L, E, I, end_moment=M0)["tip_deflection"] == pytest.approx(M0 * L**2 / (2 * EI))
    cw = an.cantilever_beam(L, E, I, distributed=w)
    assert cw["tip_deflection"] == pytest.approx(w * L**4 / (8 * EI))
    assert cw["tip_rotation"] == pytest.approx(w * L**3 / (6 * EI))
    ss = an.simply_supported_beam(L, E, I, distributed=w)
    assert ss["mid_deflection"] == pytest.approx(5 * w * L**4 / (384 * EI))
    assert ss["end_rotation"] == pytest.approx(w * L**3 / (24 * EI))
    assert ss["max_moment"] == pytest.approx(-w * L**2 / 8)
    assert an.simply_supported_beam(L, E, I, center_force=P)["mid_deflection"] == pytest.approx(P * L**3 / (48 * EI))
    ff = an.fixed_fixed_beam(L, E, I, distributed=w)
    assert ff["mid_deflection"] == pytest.approx(w * L**4 / (384 * EI))
    assert ff["end_moment"] == pytest.approx(w * L**2 / 12)
    assert ff["mid_moment"] == pytest.approx(-w * L**2 / 24)
    fp = an.fixed_fixed_beam(L, E, I, center_force=P)
    assert fp["mid_deflection"] == pytest.approx(P * L**3 / (192 * EI))
    assert fp["end_moment"] == pytest.approx(P * L / 8)
    # bending stress -M y / I at the root of the cantilever, extreme fibre c
    cc = an.cantilever_beam(L, E, I, end_force=P, extreme_fibre=0.02)
    assert cc["max_bending_stress"] == pytest.approx(P * L * 0.02 / I)
    assert cc["bending_stress"](0.0, 0.02) == pytest.approx(-P * L * 0.02 / I)  # top fibre in compression


def test_timoshenko_reduces_to_euler_bernoulli():
    L, E, I, P, w = 0.5, 200e9, 1e-8, 100.0, 50.0
    for fn, kw, key in ((an.cantilever_beam, {"end_force": P, "distributed": w}, "tip_deflection"),
                        (an.simply_supported_beam, {"distributed": w, "center_force": P}, "mid_deflection"),
                        (an.fixed_fixed_beam, {"distributed": w, "center_force": P}, "mid_deflection")):
        eb = fn(L, E, I, **kw)[key]
        stiff = fn(L, E, I, shear_stiffness=1e30, **kw)[key]
        assert stiff == pytest.approx(eb, rel=1e-12)
        soft = fn(L, E, I, shear_stiffness=1e4, **kw)
        assert soft[key] > eb  # shear adds deflection


def test_cantilever_shear_deflection_by_castigliano():
    """Unit-load method: delta = int M m / EI + int V v / kGA, independent of the closed form."""
    L, EI, kGA, P, w = 1.3, 2.0, 0.7, 3.0, 5.0
    x = sp.symbols("x")
    M = P * (L - x) + w * (L - x) ** 2 / 2
    V = P + w * (L - x)
    delta = sp.integrate(M * (L - x) / EI + V * 1 / kGA, (x, 0, L))
    ref = an.cantilever_beam(L, EI, 1.0, end_force=P, distributed=w, shear_stiffness=kGA)
    assert ref["tip_deflection"] == pytest.approx(float(delta), rel=RTOL)
    assert ref["tip_shear_deflection"] == pytest.approx(float(sp.integrate(V / kGA, (x, 0, L))), rel=RTOL)


# ---------------------------------------------------------------------------------------------- Kirsch
def _airy_kirsch():
    """Stresses from the Airy function of Kirsch's problem, uniaxial S along x (Barber, Elasticity, ch. 8)."""
    r, t, a, S = sp.symbols("r theta a S", positive=True)
    phi = S / 4 * (r**2 - 2 * a**2 * sp.log(r) - (r**2 - 2 * a**2 + a**4 / r**2) * sp.cos(2 * t))
    srr = sp.diff(phi, r) / r + sp.diff(phi, t, 2) / r**2
    stt = sp.diff(phi, r, 2)
    srt = -sp.diff(sp.diff(phi, t) / r, r)
    return (r, t, a, S), phi, (srr, stt, srt)


def test_kirsch_airy_function_is_exact():
    (r, t, a, S), phi, (srr, stt, srt) = _airy_kirsch()

    def lap(f):
        return sp.diff(f, r, 2) + sp.diff(f, r) / r + sp.diff(f, t, 2) / r**2

    assert sp.simplify(lap(lap(phi))) == 0  # compatibility: biharmonic
    eq_r = sp.diff(srr, r) + sp.diff(srt, t) / r + (srr - stt) / r
    eq_t = sp.diff(srt, r) + sp.diff(stt, t) / r + 2 * srt / r
    assert sp.simplify(eq_r) == 0 and sp.simplify(eq_t) == 0  # equilibrium, no body force
    assert sp.simplify(srr.subs(r, a)) == 0 and sp.simplify(srt.subs(r, a)) == 0  # traction-free hole
    assert sp.simplify(stt.subs({r: a, t: sp.pi / 2})) == 3 * S
    assert sp.simplify(stt.subs({r: a, t: 0})) == -S
    far = [sp.limit(e, r, sp.oo) for e in (srr, stt, srt)]  # remote uniaxial S along x
    assert sp.simplify(far[0] - S * sp.cos(t) ** 2) == 0
    assert sp.simplify(far[1] - S * sp.sin(t) ** 2) == 0
    assert sp.simplify(far[2] + S * sp.sin(t) * sp.cos(t)) == 0


def test_kirsch_matches_airy_numerically():
    (r, t, a, S), _, comps = _airy_kirsch()
    S1, S2, aa = 80e6, -30e6, 0.004
    fx = [sp.lambdify((r, t), c.subs({a: aa, S: S1}), "numpy") for c in comps]
    fy = [sp.lambdify((r, t), c.subs({a: aa, S: S2}), "numpy") for c in comps]
    rng = np.random.default_rng(3)
    rr, th = aa * (1 + 9 * rng.random(40)), 2 * np.pi * rng.random(40)
    expect = np.column_stack([f(rr, th) + g(rr, th - np.pi / 2) for f, g in zip(fx, fy, strict=True)])
    ref = an.kirsch_plate(S1, aa, remote_stress_y=S2)
    _close(ref["stress_polar"](rr, th), expect, rtol=1e-12)
    assert ref["kt"] == pytest.approx(max(abs(3 * S1 - S2), abs(3 * S2 - S1)) / abs(S1))


def test_kirsch_cartesian_far_field_hole_and_equilibrium():
    S1, S2, a = 100e6, 40e6, 0.01
    ref = an.kirsch_plate(S1, a, remote_stress_y=S2, poisson_ratio=0.3)
    far = ref["stress"](np.array([300 * a]), np.array([170 * a]))[0]
    _close(far[[0, 1, 3]], [S1, S2, 0.0], rtol=2e-4, scale=S1)  # (a/r)^2 ~ 1e-5
    assert far[2] == pytest.approx(0.3 * (S1 + S2), rel=2e-4)  # plane strain sigma_zz
    # traction-free hole in Cartesian form: sigma . n = 0 on r = a
    th = np.linspace(0, 2 * np.pi, 13)
    x, y = a * np.cos(th), a * np.sin(th)
    s = ref["stress_plane"](x, y)
    tx = s[:, 0] * np.cos(th) + s[:, 2] * np.sin(th)
    ty = s[:, 2] * np.cos(th) + s[:, 1] * np.sin(th)
    _close(np.r_[tx, ty], 0.0 * np.r_[tx, ty], rtol=1e-12, scale=S1)
    # equilibrium by central differences: d(sxx)/dx + d(sxy)/dy = 0, d(sxy)/dx + d(syy)/dy = 0
    rng = np.random.default_rng(5)
    rad, ang = a * (1.2 + 4 * rng.random(20)), 2 * np.pi * rng.random(20)
    x, y, h = rad * np.cos(ang), rad * np.sin(ang), FD_STEP * a
    f = ref["stress_plane"]
    dx = (f(x + h, y) - f(x - h, y)) / (2 * h)
    dy = (f(x, y + h) - f(x, y - h)) / (2 * h)
    scale = S1 / a
    _close(dx[:, 0] + dy[:, 2], 0 * x, rtol=1e-6, scale=scale)
    _close(dx[:, 2] + dy[:, 1], 0 * x, rtol=1e-6, scale=scale)
    # load cases with known factors
    assert an.kirsch_plate(-50e6, a)["kt"] == pytest.approx(3.0)
    assert an.kirsch_plate(50e6, a, remote_stress_y=50e6)["kt"] == pytest.approx(2.0)
    assert an.kirsch_plate(50e6, a, remote_stress_y=-50e6)["kt"] == pytest.approx(4.0)
    assert "stress" not in an.kirsch_plate(1.0, a).fields  # plane strain sigma_zz needs nu


@pytest.mark.parametrize("plane", ["strain", "stress"])
def test_kirsch_displacement_from_integrated_strains(plane):
    """u_r = int eps_rr dr, u_t = int (r eps_tt - u_r) dt in SymPy, then the shear strain must match."""
    (r, t, a, S), _, (srr, stt, srt) = _airy_kirsch()
    Ex, nux = sp.Integer(70 * 10**9), sp.Rational(33, 100)  # exact, so simplify sees no round-off
    mux = Ex / (2 * (1 + nux))
    kx = 3 - 4 * nux if plane == "strain" else (3 - nux) / (1 + nux)
    cx = (3 - kx) / 4  # plane compliance: eps = (sigma - c tr(sigma) I) / (2 mu)
    tr = srr + stt
    err, ett, ert = (srr - cx * tr) / (2 * mux), (stt - cx * tr) / (2 * mux), srt / (2 * mux)
    E, nu, aa, S1 = 70e9, 0.33, 0.02, 60e6
    mu, c = float(mux), float(cx)
    ur = sp.integrate(sp.expand(err), r)
    ut = sp.integrate(sp.expand(r * ett - ur), t)
    assert sp.simplify((sp.diff(ur, t) / r + sp.diff(ut, r) - ut / r) / 2 - ert) == 0
    fur = sp.lambdify((r, t), ur.subs({a: aa, S: S1}), "numpy")
    fut = sp.lambdify((r, t), ut.subs({a: aa, S: S1}), "numpy")
    rng = np.random.default_rng(11)
    rad, th = aa * (1 + 5 * rng.random(25)), 2 * np.pi * rng.random(25)
    ref = an.kirsch_plate(S1, aa, youngs_modulus=E, poisson_ratio=nu, plane=plane)
    u = ref["displacement"](rad * np.cos(th), rad * np.sin(th))
    ux = fur(rad, th) * np.cos(th) - fut(rad, th) * np.sin(th)
    uy = fur(rad, th) * np.sin(th) + fut(rad, th) * np.cos(th)
    _close(u[:, :2], np.column_stack([ux, uy]), rtol=1e-11)
    # finite-difference strains of the returned field equal the compliance times the returned stress
    x, y, h = rad * np.cos(th), rad * np.sin(th), FD_STEP * aa
    dux = (ref["displacement"](x + h, y) - ref["displacement"](x - h, y)) / (2 * h)
    duy = (ref["displacement"](x, y + h) - ref["displacement"](x, y - h)) / (2 * h)
    s = ref["stress_plane"](x, y)
    trs = s[:, 0] + s[:, 1]
    exx, eyy, exy = (s[:, 0] - c * trs) / (2 * mu), (s[:, 1] - c * trs) / (2 * mu), s[:, 2] / (2 * mu)
    scale = S1 / E
    _close(dux[:, 0], exx, rtol=1e-5, scale=scale)
    _close(duy[:, 1], eyy, rtol=1e-5, scale=scale)
    _close(0.5 * (dux[:, 1] + duy[:, 0]), exy, rtol=1e-5, scale=scale)


# ---------------------------------------------------------------------------------- finite-width hole
def test_finite_width_kt_limits_and_agreement():
    small = an.finite_width_hole_kt(1e-6, 1.0)
    for key in ("kt_net_polynomial", "kt_net_heywood", "kt_net_peterson"):
        assert small[key] == pytest.approx(3.0, abs=5e-3)  # Kirsch limit as d/W -> 0
    ratios = np.linspace(0.0, 0.5, 11)
    ref = an.finite_width_hole_kt(0.3, 1.0)
    poly, hey, pet = (ref[k](ratios) for k in ("net_polynomial", "net_heywood", "net_peterson"))
    assert np.max(np.abs(hey / poly - 1)) < 0.02  # independent fits agree within 2 % up to d/W = 0.5
    assert np.max(np.abs(pet / poly - 1)) < 0.02
    assert ref["net_polynomial"](1.0) == pytest.approx(2.0, abs=1e-3)  # net-section limit as d/W -> 1
    assert ref["kt_gross"] == pytest.approx(ref["kt_net"] / 0.7)
    with pytest.raises(InputError):
        an.finite_width_hole_kt(0.95, 1.0)


# ----------------------------------------------------------------------------------------------- Lame
def _lame_sympy(a, b, pi_, po, E, nu, ends):
    """Lame by SymPy from the displacement ODE u'' + u'/r - u/r^2 = 0 and 3D Hooke with uniform eps_z."""
    r = sp.symbols("r", positive=True)
    u = sp.Function("u")
    gen = sp.dsolve(u(r).diff(r, 2) + u(r).diff(r) / r - u(r) / r**2, u(r)).rhs
    C = sorted(gen.free_symbols - {r}, key=str)
    ez = sp.symbols("ez")
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    er, et = sp.diff(gen, r), gen / r
    sr = lam * (er + et + ez) + 2 * mu * er
    st = lam * (er + et + ez) + 2 * mu * et
    sz = lam * (er + et + ez) + 2 * mu * ez
    eqs = [sr.subs(r, a) + pi_, sr.subs(r, b) + po]
    axial_force = sp.integrate(sz * 2 * sp.pi * r, (r, a, b))
    if ends == "plane_strain":
        eqs.append(ez)
    elif ends == "plane_stress":
        eqs.append(axial_force)
    else:
        eqs.append(axial_force - sp.pi * (pi_ * a**2 - po * b**2))
    sol = sp.solve(eqs, [*C, ez], dict=True)[0]
    return r, gen.subs(sol), sr.subs(sol), st.subs(sol), sz.subs(sol), sol[ez]


@pytest.mark.parametrize("ends", ["plane_strain", "plane_stress", "closed"])
def test_lame_cylinder_matches_sympy_ode(ends):
    a, b, pi_, po, E, nu = 0.05, 0.08, 30e6, 4e6, 200e9, 0.3
    r, u, sr, st, sz, ez = _lame_sympy(sp.Rational(5, 100), sp.Rational(8, 100), 30 * 10**6, 4 * 10**6,
                                       200 * 10**9, sp.Rational(3, 10), ends)
    ref = an.lame_cylinder(a, b, inner_pressure=pi_, outer_pressure=po, youngs_modulus=E, poisson_ratio=nu, ends=ends)
    rs = np.linspace(a, b, 6)
    _close(ref["radial_stress"](rs), _num(sr, r, rs))
    _close(ref["hoop_stress"](rs), _num(st, r, rs))
    _close(ref["axial_stress"](rs), _num(sz, r, rs), scale=pi_)
    _close(ref["radial_displacement"](rs), _num(u, r, rs))
    assert ref["axial_strain"] == pytest.approx(float(ez), abs=1e-12 * pi_ / E)
    # Cartesian field: divergence-free and the bore traction is -p n
    rng = np.random.default_rng(2)
    rad, ang, z = a + (b - a) * (0.1 + 0.8 * rng.random(10)), 2 * np.pi * rng.random(10), rng.random(10)
    x, y, h = rad * np.cos(ang), rad * np.sin(ang), FD_STEP * a
    f = ref["stress"]
    dx = (f(x + h, y, z) - f(x - h, y, z)) / (2 * h)
    dy = (f(x, y + h, z) - f(x, y - h, z)) / (2 * h)
    _close(dx[:, 0] + dy[:, 3], 0 * x, rtol=1e-6, scale=pi_ / a)
    _close(dx[:, 3] + dy[:, 1], 0 * x, rtol=1e-6, scale=pi_ / a)
    s = f(a * np.cos(ang), a * np.sin(ang), z)
    tx = s[:, 0] * np.cos(ang) + s[:, 3] * np.sin(ang)
    _close(tx, -pi_ * np.cos(ang), rtol=1e-12, scale=pi_)
    # compatibility: d(u_r)/dr equals the Hooke radial strain of the returned stresses
    du = (ref["radial_displacement"](rad + h) - ref["radial_displacement"](rad - h)) / (2 * h)
    sr_, st_, sz_ = ref["radial_stress"](rad), ref["hoop_stress"](rad), ref["axial_stress"](rad)
    _close(du, (sr_ - nu * (st_ + sz_)) / E, rtol=1e-6, scale=pi_ / E)


def test_lame_equilibrium_symbolic_and_thin_wall_limit():
    r, a, b, p = sp.symbols("r a b p", positive=True)
    A, B = p * a**2 / (b**2 - a**2), p * a**2 * b**2 / (b**2 - a**2)
    sr, st = A - B / r**2, A + B / r**2
    assert sp.simplify(sp.diff(sr, r) + (sr - st) / r) == 0
    assert sp.simplify(sr.subs(r, a) + p) == 0 and sp.simplify(sr.subs(r, b)) == 0
    # thin-wall limits: cylinder hoop -> p r_m / t, sphere hoop -> p r_m / (2 t), error O(t / r)
    pr, rad = 2e6, 1.0
    for t in (1e-2, 1e-3):
        cyl = an.lame_cylinder(rad, rad + t, inner_pressure=pr, ends="closed")
        sph = an.lame_sphere(rad, rad + t, inner_pressure=pr)
        rm = rad + t / 2
        assert cyl["hoop_stress"](rm) == pytest.approx(pr * rm / t, rel=2 * t / rad)
        assert cyl["axial_uniform"] == pytest.approx(pr * rad / (2 * t), rel=2 * t / rad)
        assert sph["hoop_stress"](rm) == pytest.approx(pr * rm / (2 * t), rel=2 * t / rad)


def test_lame_sphere_matches_sympy_ode():
    a, b, pi_, po, E, nu = 0.1, 0.25, 50e6, 5e6, 110e9, 0.34
    r = sp.symbols("r", positive=True)
    C1, C2 = sp.symbols("C1 C2")
    u = C1 * r + C2 / r**2  # general solution of (r^-2 (r^2 u)')' = 0
    Ex, nux = sp.Integer(110 * 10**9), sp.Rational(34, 100)
    lam, mu = Ex * nux / ((1 + nux) * (1 - 2 * nux)), Ex / (2 * (1 + nux))
    sr = (lam + 2 * mu) * sp.diff(u, r) + 2 * lam * u / r
    st = lam * sp.diff(u, r) + 2 * (lam + mu) * u / r
    assert sp.simplify(sp.diff(sr, r) + 2 * (sr - st) / r) == 0  # spherical equilibrium
    bcs = [sr.subs(r, sp.Rational(1, 10)) + 50 * 10**6, sr.subs(r, sp.Rational(1, 4)) + 5 * 10**6]
    sol = sp.solve(bcs, [C1, C2], dict=True)[0]
    ref = an.lame_sphere(a, b, inner_pressure=pi_, outer_pressure=po, youngs_modulus=E, poisson_ratio=nu)
    rs = np.linspace(a, b, 6)
    _close(ref["radial_stress"](rs), _num(sr.subs(sol), r, rs))
    _close(ref["hoop_stress"](rs), _num(st.subs(sol), r, rs))
    _close(ref["radial_displacement"](rs), _num(u.subs(sol), r, rs))
    # Cartesian field is divergence-free
    rng = np.random.default_rng(4)
    d = rng.normal(size=(10, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    pts = d * (a + (b - a) * (0.1 + 0.8 * rng.random(10)))[:, None]
    h, f = FD_STEP * a, ref["stress"]
    comp = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (0, 1): 3, (1, 0): 3, (1, 2): 4, (2, 1): 4, (2, 0): 5, (0, 2): 5}
    div = np.zeros((10, 3))
    for j in range(3):
        e = np.zeros(3)
        e[j] = h
        dj = (f(*(pts + e).T) - f(*(pts - e).T)) / (2 * h)
        for i in range(3):
            div[:, i] += dj[:, comp[(i, j)]]
    _close(div, 0 * div, rtol=1e-6, scale=pi_ / a)


# --------------------------------------------------------------------------- elastic-plastic cylinder
@pytest.mark.parametrize("criterion", ["mises", "tresca"])
def test_elastic_plastic_cylinder_relations(criterion):
    a, b, sy = 0.1, 0.3, 300e6
    k = sy / math.sqrt(3) if criterion == "mises" else sy / 2
    onset = an.elastic_plastic_cylinder(a, b, sy, plastic_radius=a, criterion=criterion)
    assert onset["pressure"] == pytest.approx(k * (1 - a**2 / b**2), rel=1e-14)  # p(c = a) = p_e
    full = an.elastic_plastic_cylinder(a, b, sy, plastic_radius=b, criterion=criterion)
    assert full["pressure"] == pytest.approx(2 * k * math.log(b / a), rel=1e-14)  # p(c = b) = p_L
    mid = an.elastic_plastic_cylinder(a, b, sy, plastic_radius=0.17, criterion=criterion)
    back = an.elastic_plastic_cylinder(a, b, sy, pressure=mid["pressure"], criterion=criterion)
    assert back["plastic_radius"] == pytest.approx(0.17, rel=1e-12)  # c(p) inverts p(c)
    c, p = 0.17, mid["pressure"]
    sr, st = mid["radial_stress"], mid["hoop_stress"]
    assert sr(a) == pytest.approx(-p) and sr(b) == pytest.approx(0.0, abs=1e-9 * p)
    eps = 1e-9 * c
    assert sr(c - eps) == pytest.approx(sr(c + eps), rel=1e-7)  # radial stress continuous at r = c
    assert st(c - eps) == pytest.approx(st(c + eps), rel=1e-7)  # so is the hoop stress
    rp = np.linspace(a * 1.01, c * 0.99, 5)
    _close(st(rp) - sr(rp), 2 * k + 0 * rp, rtol=1e-12)  # yield condition in the plastic zone
    for zone in (np.linspace(a * 1.05, c * 0.95, 5), np.linspace(c * 1.05, b * 0.95, 5)):
        h = FD_STEP * a
        dsr = (sr(zone + h) - sr(zone - h)) / (2 * h)
        _close(dsr + (sr(zone) - st(zone)) / zone, 0 * zone, rtol=1e-6, scale=k / a)  # equilibrium


def test_elastic_plastic_residual_and_reverse_yield():
    from scipy.integrate import quad

    a, b, sy = 0.1, 0.3, 300e6
    ref = an.elastic_plastic_cylinder(a, b, sy, plastic_radius=0.2)
    rr, rh = ref["residual_radial"], ref["residual_hoop"]
    p = ref["pressure"]
    assert rr(a) == pytest.approx(0.0, abs=1e-9 * p) and rr(b) == pytest.approx(0.0, abs=1e-9 * p)
    hoop_integral = quad(lambda r: float(rh(r)), a, b, points=[0.2], epsabs=1e-12 * p * b)[0]
    assert abs(hoop_integral) < 1e-9 * p * b  # self-equilibrated: int sigma_t dr = [r sigma_r] = 0
    p_e = ref["yield_onset_pressure"]
    assert ref["reverse_yield"] == float(p > 2 * p_e)
    deep = an.elastic_plastic_cylinder(a, b, sy, pressure=0.99 * ref["limit_pressure"])
    assert deep["reverse_yield"] == 1.0 and deep["pressure"] > 2 * p_e
    assert deep["residual_hoop"](a) - deep["residual_radial"](a) < -2 * deep["yield_shear_stress"]


def test_elastic_plastic_exact_onset_and_displacement():
    a, b, sy, E = 0.1, 0.2, 250e6, 200e9
    A, B = a**2 / (b**2 - a**2), a**2 * b**2 / (b**2 - a**2)  # Lame per unit pressure
    closed = an.elastic_plastic_cylinder(a, b, sy, pressure=1e6, ends="closed")
    assert closed["yield_onset_pressure_exact"] == pytest.approx(closed["yield_onset_pressure"], rel=1e-12)
    for nu in (0.0, 0.3, 0.49):  # plane strain: vm^2 = 3 B^2/a^4 + A^2 (1 - 2 nu)^2 at the bore
        ps = an.elastic_plastic_cylinder(a, b, sy, pressure=1e6, ends="plane_strain", poisson_ratio=nu)
        assert ps["yield_onset_pressure_exact"] == pytest.approx(
            sy / math.sqrt(3 * B**2 / a**4 + A**2 * (1 - 2 * nu) ** 2), rel=1e-12)
    pst = an.elastic_plastic_cylinder(a, b, sy, pressure=1e6, ends="plane_stress")
    assert pst["yield_onset_pressure_exact"] == pytest.approx(sy / math.sqrt(3 * B**2 / a**4 + A**2), rel=1e-12)
    tr = an.elastic_plastic_cylinder(a, b, sy, pressure=1e6, criterion="tresca", ends="plane_stress")
    assert tr["yield_onset_pressure_exact"] == pytest.approx(tr["yield_onset_pressure"], rel=1e-12)
    # elastic state below onset equals Lame; the outer displacement is continuous through p = p_e
    for ends in ("plane_strain", "plane_stress", "closed"):
        el = an.elastic_plastic_cylinder(a, b, sy, pressure=50e6, youngs_modulus=E, poisson_ratio=0.3, ends=ends)
        lame = an.lame_cylinder(a, b, inner_pressure=50e6, youngs_modulus=E, poisson_ratio=0.3, ends=ends)
        rs = np.linspace(a, b, 5)
        _close(el["hoop_stress"](rs), lame["hoop_stress"](rs))
        assert el["outer_displacement"] == pytest.approx(lame["radial_displacement_outer"], rel=1e-12)
        pe = el["yield_onset_pressure"]
        below = an.elastic_plastic_cylinder(a, b, sy, pressure=pe, youngs_modulus=E, poisson_ratio=0.3, ends=ends)
        at = an.elastic_plastic_cylinder(a, b, sy, plastic_radius=a * (1 + 1e-12), youngs_modulus=E,
                                         poisson_ratio=0.3, ends=ends)
        assert below["outer_displacement"] == pytest.approx(at["outer_displacement"], rel=1e-9)
    # incompressible: plane strain and closed ends give u(b) = 3 k c^2 / (2 E b)
    k = sy / math.sqrt(3)
    for ends in ("plane_strain", "closed"):
        inc = an.elastic_plastic_cylinder(a, b, sy, plastic_radius=0.15, youngs_modulus=E, poisson_ratio=0.4999999,
                                          ends=ends)
        assert inc["outer_displacement"] == pytest.approx(1.5 * k * 0.15**2 / (E * b), rel=1e-6)


# ---------------------------------------------------------------------------------------- input checks
def test_structural_inputs_are_checked():
    with pytest.raises(InputError):
        an.axial_bar(-1.0, 1.0, 1.0)
    with pytest.raises(InputError):
        an.lame_cylinder(0.2, 0.1, inner_pressure=1.0)
    with pytest.raises(InputError):
        an.lame_cylinder(0.1, 0.2, ends="open")
    with pytest.raises(InputError):
        an.elastic_plastic_cylinder(0.1, 0.2, 1e8, pressure=1.0, plastic_radius=0.15)
    with pytest.raises(InputError):
        an.elastic_plastic_cylinder(0.1, 0.2, 1e8, pressure=1e9)  # above the limit pressure
    with pytest.raises(InputError):
        an.kirsch_plate(1.0, 0.0)
    with pytest.raises(InputError):
        an.cantilever_beam(1.0, 1.0, 1.0, shear_stiffness=0.0)
    ref = an.cantilever_beam(1.0, 2.0, 3.0, end_force=1.0)
    with pytest.raises(KeyError):
        ref["no_such_field"]
    assert ref.to_dict()["citation"].startswith("Euler-Bernoulli")
