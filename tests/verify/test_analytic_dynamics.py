"""Checks of the vibration, buckling, contact and dynamics references in ``fea.verify.analytic``.

No solver is involved: every formula is compared with an independent derivation (a 1D finite-element
eigenproblem, a direct 3x3 Mindlin eigenproblem, Boussinesq/Flamant superposition, SymPy), a limit, or a
published number. Tolerances are stated at each assertion.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.linalg as sl
from scipy import integrate, sparse
from scipy.sparse.linalg import eigsh

from fea.core.errors import InputError
from fea.verify import analytic as an

BEAM_ENDS = ("cantilever", "simply-supported", "free-free", "fixed-fixed", "fixed-pinned")
#: beta_n L to 8 decimals, Blevins (1979) Table 8-1.
BLEVINS_BETA_L = {
    "cantilever": (1.87510407, 4.69409113, 7.85475744, 10.99554073, 14.13716839),
    "free-free": (4.73004074, 7.85320462, 10.99560784, 14.13716549, 17.27875966),
    "fixed-fixed": (4.73004074, 7.85320462, 10.99560784, 14.13716549, 17.27875966),
    "fixed-pinned": (3.92660231, 7.06858275, 10.21017612, 13.35176878, 16.49336143),
}
_BC_OF = {
    "cantilever": ("clamped", "free"), "simply-supported": ("pinned", "pinned"), "free-free": ("free", "free"),
    "fixed-fixed": ("clamped", "clamped"), "fixed-pinned": ("clamped", "pinned"),
    "pinned-pinned": ("pinned", "pinned"), "fixed-free": ("clamped", "free"),
}


# ----------------------------------------------------------------------------- 1D finite elements
def _hermite_beam(n_el: int, L: float, EI: float, rhoA: float):
    """Euler-Bernoulli Hermite-cubic beam: stiffness, consistent mass and unit-compression geometric stiffness."""
    h = L / n_el
    k = EI / h**3 * np.array([[12, 6 * h, -12, 6 * h], [6 * h, 4 * h**2, -6 * h, 2 * h**2],
                              [-12, -6 * h, 12, -6 * h], [6 * h, 2 * h**2, -6 * h, 4 * h**2]])
    m = rhoA * h / 420 * np.array([[156, 22 * h, 54, -13 * h], [22 * h, 4 * h**2, 13 * h, -3 * h**2],
                                   [54, 13 * h, 156, -22 * h], [-13 * h, -3 * h**2, -22 * h, 4 * h**2]])
    g = 1 / (30 * h) * np.array([[36, 3 * h, -36, 3 * h], [3 * h, 4 * h**2, -3 * h, -h**2],
                                 [-36, -3 * h, 36, -3 * h], [3 * h, -h**2, -3 * h, 4 * h**2]])
    n = 2 * (n_el + 1)
    K, M, G = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
    for e in range(n_el):
        s = slice(2 * e, 2 * e + 4)
        K[s, s] += k
        M[s, s] += m
        G[s, s] += g
    return K, M, G


def _keep(n_dof: int, bc: tuple[str, str], per_node: dict[str, tuple[int, ...]]) -> np.ndarray:
    drop = [i for i in per_node[bc[0]]] + [n_dof - 2 + i for i in per_node[bc[1]]]
    return np.setdiff1d(np.arange(n_dof), drop)


_HERMITE_BC = {"clamped": (0, 1), "pinned": (0,), "free": ()}


def _timoshenko_fe(n_el: int, L: float, EI: float, kGA: float, rhoA: float, rhoI: float, bc, n_modes: int):
    """Linear Timoshenko elements with one-point shear integration (converges at h^2 to the exact beam)."""
    h = L / n_el
    kb = EI / h * np.array([[0, 0, 0, 0], [0, 1, 0, -1], [0, 0, 0, 0], [0, -1, 0, 1]])
    Bs = np.array([-1 / h, -0.5, 1 / h, -0.5])
    ke = kb + kGA * h * np.outer(Bs, Bs)
    me = np.zeros((4, 4))
    me[np.ix_([0, 2], [0, 2])] = rhoA * h / 6 * np.array([[2, 1], [1, 2]])
    me[np.ix_([1, 3], [1, 3])] = rhoI * h / 6 * np.array([[2, 1], [1, 2]])
    rows, cols, kv, mv = [], [], [], []
    for e in range(n_el):
        idx = np.arange(2 * e, 2 * e + 4)
        rows.append(np.repeat(idx, 4))
        cols.append(np.tile(idx, 4))
        kv.append(ke.ravel())
        mv.append(me.ravel())
    n = 2 * (n_el + 1)
    r, c = np.concatenate(rows), np.concatenate(cols)
    K = sparse.csr_matrix((np.concatenate(kv), (r, c)), shape=(n, n))
    M = sparse.csr_matrix((np.concatenate(mv), (r, c)), shape=(n, n))
    keep = _keep(n, bc, {"clamped": (0, 1), "pinned": (0,), "free": ()})  # dofs (w, psi) per node
    K, M = K[keep][:, keep], M[keep][:, keep]
    n_rigid = 2 if bc == ("free", "free") else 0
    vals = eigsh(K.tocsc(), k=n_modes + n_rigid, M=M.tocsc(), sigma=-1.0, which="LM", return_eigenvectors=False)
    return np.sqrt(np.sort(np.abs(vals))[n_rigid:])


# ----------------------------------------------------------------------------- bars
@pytest.mark.parametrize("ends", ["fixed-free", "fixed-fixed", "free-free"])
def test_bar_axial_matches_finite_elements(ends):
    L, E, rho = 2.0, 70e9, 2700.0
    ref = an.bar_axial_frequencies(L, E, rho, ends=ends, n_modes=4)
    c = math.sqrt(E / rho)
    assert ref["wave_speed"] == pytest.approx(c, rel=1e-15)

    def fe(n_el):
        h = L / n_el
        n = n_el + 1
        K = sparse.diags([np.full(n - 1, -1.0), np.r_[1.0, np.full(n - 2, 2.0), 1.0], np.full(n - 1, -1.0)],
                         [-1, 0, 1]) * (E / h)
        M = sparse.diags([np.full(n - 1, 1.0), np.r_[2.0, np.full(n - 2, 4.0), 2.0], np.full(n - 1, 1.0)],
                         [-1, 0, 1]) * (rho * h / 6)
        keep = {"fixed-free": np.arange(1, n), "fixed-fixed": np.arange(1, n - 1), "free-free": np.arange(n)}[ends]
        K, M = K.tocsr()[keep][:, keep], M.tocsr()[keep][:, keep]
        vals = np.sort(eigsh(K.tocsc(), k=5, M=M.tocsc(), sigma=-1e3, return_eigenvectors=False))
        w = np.sqrt(np.abs(vals))
        return w[1:5] if ends == "free-free" else w[:4]

    w = (4 * fe(1600) - fe(800)) / 3  # Richardson on the h^2 error of linear elements
    expected = np.array([ref[f"omega{k}"] for k in range(1, 5)])
    np.testing.assert_allclose(w, expected, rtol=1e-7)  # tolerance: 1e-7 relative
    assert ref["n_rigid"] == (1.0 if ends == "free-free" else 0.0)
    # mode shape satisfies the end conditions
    shape = ref["mode_shape"]
    if ends != "free-free":
        assert abs(shape(0.0, 2)) < 1e-14
    if ends == "fixed-fixed":
        assert abs(shape(L, 3)) < 1e-12


# ----------------------------------------------------------------------------- beams
@pytest.mark.parametrize("ends", list(BLEVINS_BETA_L))
def test_beam_beta_l_matches_blevins(ends):
    ref = an.beam_frequencies(1.0, 1.0, 1.0, 1.0, 1.0, ends=ends, n_modes=5)
    got = np.array([ref[f"beta_L{k}"] for k in range(1, 6)])
    np.testing.assert_allclose(got, BLEVINS_BETA_L[ends], atol=6e-9)  # published to 8 decimals


@pytest.mark.parametrize("ends", BEAM_ENDS)
def test_beam_frequencies_match_hermite_fe(ends):
    L, E, I, A, rho = 1.5, 200e9, 2e-8, 3e-4, 7800.0
    ref = an.beam_frequencies(L, E, I, A, rho, ends=ends, n_modes=5)
    n_rigid = int(ref["n_rigid"])

    def fe(n_el):  # nondimensional (round-off grows with the condition number), omega = w_hat sqrt(EI/(rho A L^4))
        K, M, _ = _hermite_beam(n_el, 1.0, 1.0, 1.0)
        keep = _keep(K.shape[0], _BC_OF[ends], _HERMITE_BC)
        w2 = sl.eigh(K[np.ix_(keep, keep)], M[np.ix_(keep, keep)], eigvals_only=True)
        return np.sqrt(np.abs(w2)) * math.sqrt(E * I / (rho * A * L**4))

    coarse, fine = fe(40), fe(80)
    assert np.all(fine[:n_rigid] < 1e-3 * fine[n_rigid])  # free-free: two rigid modes (sqrt of round-off)
    sel = slice(n_rigid, n_rigid + 5)
    w = (16 * fine[sel] - coarse[sel]) / 15  # Richardson on the h^4 eigenvalue error
    expected = np.array([ref[f"omega{k}"] for k in range(1, 6)])
    np.testing.assert_allclose(w, expected, rtol=1e-7)  # tolerance 1e-7 relative


@pytest.mark.parametrize("ends", BEAM_ENDS)
def test_beam_mode_shapes_satisfy_ode_and_ends(ends):
    L = 1.0
    ref = an.beam_frequencies(L, 1.0, 1.0, 1.0, 1.0, ends=ends, n_modes=3)
    h = 1e-3
    for k in (1, 3):
        beta = ref[f"beta_L{k}"] / L
        phi = ref["mode_shape"]
        x = np.linspace(0.1, 0.9, 9)
        d4 = (phi(x - 2 * h, k) - 4 * phi(x - h, k) + 6 * phi(x, k) - 4 * phi(x + h, k) + phi(x + 2 * h, k)) / h**4
        scale = np.max(np.abs(phi(np.linspace(0, L, 201), k)))
        np.testing.assert_allclose(d4, beta**4 * phi(x, k), atol=2e-4 * beta**4 * scale)  # FD error ~ h^2

        def d(order, x0, phi=phi, k=k):
            pts = x0 + h * np.arange(-2, 3)
            coeff = {1: [1, -8, 0, 8, -1], 2: [-1, 16, -30, 16, -1], 3: [-1, 2, 0, -2, 1]}[order]
            div = {1: 12 * h, 2: 12 * h**2, 3: -2 * h**3}[order]
            return float(np.dot(coeff, phi(pts, k)) / div)

        tol = 1e-5 * scale
        for end, x0 in zip(_BC_OF[ends], (0.0, L), strict=True):
            if end in ("clamped", "pinned"):
                assert abs(float(phi(x0, k))) < 1e-9 * scale
            if end == "clamped":
                assert abs(d(1, x0)) < tol * beta
            if end in ("pinned", "free"):
                assert abs(d(2, x0)) < 1e-4 * scale * beta**2
            if end == "free":
                assert abs(d(3, x0)) < 1e-3 * scale * beta**3


def test_timoshenko_tends_to_euler_bernoulli():
    for ends in BEAM_ENDS:
        eb = an.beam_frequencies(1.0, 1.0, 1.0, 1.0, 1.0, ends=ends, n_modes=5)
        tb = an.beam_frequencies(1.0, 1.0, 1.0, 1.0, 1.0, ends=ends, n_modes=5, shear_stiffness=1e12, rotary_inertia=1e-14)
        for k in range(1, 6):
            # beta L from the Timoshenko frequency, against the Euler-Bernoulli root: 1e-6 relative
            assert math.sqrt(tb[f"omega{k}"]) == pytest.approx(eb[f"beta_L{k}"], rel=1e-6)
            assert tb[f"omega{k}_eb"] == pytest.approx(eb[f"omega{k}"], rel=1e-14)


def test_timoshenko_simply_supported_exact_quadratic():
    L, E, nu, rho, depth = 1.0, 1.0, 0.3, 1.0, 0.25  # L/depth = 4: a thick beam
    sec = an.rectangle_section(1.0, depth)
    kappa = an.shear_correction_factor("rectangle", nu)
    kGA = kappa * E / (2 * (1 + nu)) * sec["area"]
    EI, rhoA, rhoI = E * sec["I_z"], rho * sec["area"], rho * sec["I_z"]
    ref = an.beam_frequencies(L, E, sec["I_z"], sec["area"], rho, ends="simply-supported", n_modes=4, shear_stiffness=kGA)
    for n in range(1, 5):
        k = n * math.pi / L
        # (EI k^2 + kGA - rhoI w^2)(kGA k^2 - rhoA w^2) - (kGA k)^2 = 0, smaller root in w^2
        qa, qb, qc = rhoI * rhoA, rhoA * (EI * k**2 + kGA) + rhoI * kGA * k**2, EI * kGA * k**4
        w2 = (qb - math.sqrt(qb**2 - 4 * qa * qc)) / (2 * qa)
        assert ref[f"omega{n}"] == pytest.approx(math.sqrt(w2), rel=1e-8)  # tolerance 1e-8
        assert ref[f"omega{n}"] < ref[f"omega{n}_eb"]


@pytest.mark.parametrize("ends", ["cantilever", "free-free"])
def test_timoshenko_matches_independent_fe(ends):
    L, E, nu, rho, depth = 1.0, 1.0, 0.3, 1.0, 0.2
    sec = an.rectangle_section(1.0, depth)
    kGA = an.shear_correction_factor("rectangle", nu) * E / (2 * (1 + nu)) * sec["area"]
    EI, rhoA, rhoI = E * sec["I_z"], rho * sec["area"], rho * sec["I_z"]
    ref = an.beam_frequencies(L, E, sec["I_z"], sec["area"], rho, ends=ends, n_modes=3, shear_stiffness=kGA)
    coarse = _timoshenko_fe(1200, L, EI, kGA, rhoA, rhoI, _BC_OF[ends], 3)
    fine = _timoshenko_fe(2400, L, EI, kGA, rhoA, rhoI, _BC_OF[ends], 3)
    w = (4 * fine - coarse) / 3
    np.testing.assert_allclose(w, [ref[f"omega{k}"] for k in range(1, 4)], rtol=1e-6)  # tolerance 1e-6


# ----------------------------------------------------------------------------- plates
def test_plate_kirchhoff_square_and_ordering():
    a, h, E, nu, rho = 1.0, 0.01, 210e9, 0.3, 7850.0
    ref = an.plate_frequencies_ss(a, a, h, E, nu, rho, n_modes=6)
    D = ref["flexural_rigidity"]
    lam = [ref[f"omega{k}"] * a**2 * math.sqrt(rho * h / D) for k in range(1, 7)]
    np.testing.assert_allclose(lam, np.pi**2 * np.array([2, 5, 5, 8, 10, 10]), rtol=1e-14)
    assert (ref["m2"], ref["n2"], ref["m3"], ref["n3"]) == (1.0, 2.0, 2.0, 1.0)
    rect = an.plate_frequencies_ss(2.0, 1.0, h, E, nu, rho, n_modes=3)
    assert rect["f1"] == pytest.approx(float(rect["frequency"](1, 1)), rel=1e-14)
    assert (rect["m2"], rect["n2"]) == (2.0, 1.0)  # (2,1) on the long side is next


def _mindlin_direct(a, b, h, E, nu, rho, kappa, m, n):
    """Lowest omega of the 3x3 Mindlin system (w, psi_x, psi_y) for the hard simply supported mode (m, n)."""
    al, be = m * math.pi / a, n * math.pi / b
    D, G, J = E * h**3 / (12 * (1 - nu**2)), E / (2 * (1 + nu)), rho * h**3 / 12
    s = kappa * G * h
    K = np.array([
        [s * (al**2 + be**2), -s * al, -s * be],
        [-s * al, D * al**2 + D * (1 - nu) / 2 * be**2 + s, D * nu * al * be + D * (1 - nu) / 2 * al * be],
        [-s * be, D * nu * al * be + D * (1 - nu) / 2 * al * be, D * be**2 + D * (1 - nu) / 2 * al**2 + s],
    ])
    w2 = sl.eigh(K, np.diag([rho * h, J, J]), eigvals_only=True)
    return math.sqrt(w2.min())


def test_plate_mindlin_against_direct_system_and_literature():
    a, b, E, nu, rho = 1.0, 1.4, 1.0, 0.3, 1.0
    ref = an.plate_frequencies_ss(a, b, 0.15, E, nu, rho, n_modes=5, shear_coefficient=5 / 6)
    for k in range(1, 6):
        m, n = int(ref[f"m{k}"]), int(ref[f"n{k}"])
        assert ref[f"omega{k}"] == pytest.approx(_mindlin_direct(a, b, 0.15, E, nu, rho, 5 / 6, m, n), rel=1e-12)
    # thin limit: Mindlin -> Kirchhoff
    thin = an.plate_frequencies_ss(1.0, 1.0, 1e-4, E, nu, rho, shear_coefficient=5 / 6)
    assert thin["kirchhoff_over_mindlin"] == pytest.approx(1.0, abs=1e-6)
    # Mindlin, square SSSS, nu = 0.3, kappa = 5/6: lambda = omega a^2 sqrt(rho h / D) = 19.067 (h/a = 0.1),
    # 17.450 (h/a = 0.2), per the Mindlin column of the table in arXiv:1501.05604; tolerance 3e-4 relative.
    for ha, published in ((0.1, 19.067), (0.2, 17.450)):
        r = an.plate_frequencies_ss(1.0, 1.0, ha, E, nu, rho, shear_coefficient=5 / 6)
        lam = r["omega1"] * math.sqrt(rho * ha / r["flexural_rigidity"])
        assert lam == pytest.approx(published, rel=3e-4)
    thick = an.plate_frequencies_ss(1.0, 1.0, 0.1, E, nu, rho, shear_coefficient=math.pi**2 / 12)
    assert 1.03 < thick["kirchhoff_over_mindlin"] < 1.04  # Kirchhoff about 3.6% high at h/a = 0.1


def test_rigid_mode_rules():
    assert an.rigid_body_mode_count()["n_rigid"] == 6
    assert an.rigid_body_mode_count(n_bodies=2)["n_rigid"] == 12
    assert an.rigid_body_mode_count(dimension=2)["n_rigid"] == 3
    freqs = np.array([1e-7, -2e-6, 3e-6, 1e-8, 0.0, 5e-7, 12.0, 30.0])
    assert an.count_zero_modes(freqs, 12.0) == 6  # threshold 1e-4 x 12 Hz
    with pytest.raises(InputError):
        an.rigid_body_mode_count(dimension=4)


# ----------------------------------------------------------------------------- buckling
@pytest.mark.parametrize("ends", ["pinned-pinned", "fixed-free", "fixed-pinned", "fixed-fixed"])
def test_euler_column_matches_hermite_fe(ends):
    L, E, I = 2.0, 200e9, 8e-8
    ref = an.euler_column(L, E, I, ends=ends)
    K, _, G = _hermite_beam(200, L, E * I, 1.0)
    keep = _keep(K.shape[0], _BC_OF[ends], _HERMITE_BC)
    P = sl.eigh(K[np.ix_(keep, keep)], G[np.ix_(keep, keep)], eigvals_only=True)
    assert P.min() == pytest.approx(ref["critical_load"], rel=1e-7)  # tolerance: Hermite h^4 error


def test_euler_column_constants_and_shapes():
    assert an.euler_column(1, 1, 1, ends="fixed-pinned")["effective_length_factor"] == pytest.approx(
        math.pi / 4.493409457909064, rel=1e-15)  # first root of tan x = x
    # fixed-free of length L equals pinned-pinned of length 2L (symmetry)
    assert an.euler_column(1.0, 1.0, 1.0, ends="fixed-free")["critical_load"] == pytest.approx(
        an.euler_column(2.0, 1.0, 1.0)["critical_load"], rel=1e-15)
    h = 1e-3
    for ends in ("pinned-pinned", "fixed-free", "fixed-pinned", "fixed-fixed"):
        ref = an.euler_column(1.0, 1.0, 1.0, ends=ends)
        k2 = ref["critical_load"]  # EI = 1
        w = ref["mode_shape"]
        x = np.linspace(0.2, 0.8, 7)
        d2 = (w(x - h) - 2 * w(x) + w(x + h)) / h**2
        d4 = (w(x - 2 * h) - 4 * w(x - h) + 6 * w(x) - 4 * w(x + h) + w(x + 2 * h)) / h**4
        np.testing.assert_allclose(d4 + k2 * d2, 0.0, atol=1e-3 * k2**2)  # EI w'''' + P w'' = 0
        assert abs(float(w(0.0))) < 1e-14  # every case starts at a fixed or pinned end
    ff = an.euler_column(1.0, 1.0, 1.0, ends="fixed-pinned")["mode_shape"]
    assert abs(float(ff(1.0))) < 1e-12


def test_euler_column_shear_and_yield():
    L, E, nu = 0.5, 200e9, 0.3
    sec = an.rectangle_section(0.02, 0.02)
    ref = an.euler_column(L, E, sec["I_z"], area=sec["area"], yield_strength=250e6, poisson_ratio=nu, section="rectangle")
    kGA = an.shear_correction_factor("rectangle", nu) * E / (2 * (1 + nu)) * sec["area"]
    P = ref["critical_load"]
    assert ref["shear_stiffness"] == pytest.approx(kGA, rel=1e-15)
    assert ref["critical_load_shear_corrected"] == pytest.approx(P / (1 + P / kGA), rel=1e-15)
    assert ref["critical_load_shear_corrected"] < P
    assert ref["slenderness"] == pytest.approx(L / math.sqrt(sec["I_z"] / sec["area"]), rel=1e-15)
    assert ref["elastic"] == (1.0 if P / sec["area"] < 250e6 else 0.0)
    stiff = an.euler_column(L, E, sec["I_z"], shear_stiffness=1e30)
    assert stiff["critical_load_shear_corrected"] == pytest.approx(stiff["critical_load"], rel=1e-12)


def test_plate_buckling_coefficient():
    for r in (1.0, 2.0, 3.0):
        assert an.plate_buckling_k(r) == pytest.approx(4.0, rel=1e-15)
    assert an.plate_buckling_k(math.sqrt(2.0)) == pytest.approx(4.5, rel=1e-14)
    assert an.plate_buckling_k(math.sqrt(2.0), m=1) == pytest.approx(an.plate_buckling_k(math.sqrt(2.0), m=2), rel=1e-14)
    assert an.plate_buckling_k(0.5) == pytest.approx(6.25, rel=1e-15)
    assert an.plate_buckling_k(50.5) == pytest.approx(4.0, rel=1e-3)
    rng = np.random.default_rng(3)
    for r in rng.uniform(0.2, 8.0, 50):  # brute force over m = 1..200
        brute = min((m / r + r / m) ** 2 for m in range(1, 201))
        assert an.plate_buckling_k(r) == pytest.approx(brute, rel=1e-14)
    ref = an.plate_buckling_ss(0.9, 0.3, 0.003, 70e9, 0.33)
    D = 70e9 * 0.003**3 / (12 * (1 - 0.33**2))
    assert ref["m"] == 3.0 and ref["k"] == pytest.approx(4.0)
    np.testing.assert_allclose(ref["k_of_aspect"](np.array([1.0, math.sqrt(2.0), 0.5])), [4.0, 4.5, 6.25], rtol=1e-14)
    assert ref["critical_stress"] == pytest.approx(4 * math.pi**2 * D / 0.3**2 / 0.003, rel=1e-14)


# ----------------------------------------------------------------------------- contact
def test_hertz_sphere_closed_form_relations():
    F, R, E, nu = 500.0, 0.0125, 210e9, 0.3
    ref = an.hertz_sphere(F, R, E, nu)  # steel ball on a steel flat
    a, p0 = ref["contact_radius"], ref["peak_pressure"]
    Es = 1 / (2 * (1 - nu**2) / E)
    assert ref["effective_modulus"] == pytest.approx(Es, rel=1e-15)
    assert p0 == pytest.approx(1.5 * ref["mean_pressure"], rel=1e-14)
    assert p0 == pytest.approx((6 * F * Es**2 / (math.pi**3 * R**2)) ** (1 / 3), rel=1e-14)  # alternative form
    total, _ = integrate.quad(lambda r: float(ref["pressure"](r)) * 2 * math.pi * r, 0, a, epsabs=0, epsrel=1e-12)
    assert total == pytest.approx(F, rel=1e-9)
    # contact stiffness dF/d(delta) = 2 E* a, by a central difference in the force
    dF = 1e-4 * F
    d_plus = an.hertz_sphere(F + dF, R, E, nu)["approach"]
    d_minus = an.hertz_sphere(F - dF, R, E, nu)["approach"]
    assert 2 * dF / (d_plus - d_minus) == pytest.approx(2 * Es * a, rel=1e-7)
    # two equal spheres: R = R1 / 2; a rigid flat: E* = E / (1 - nu^2)
    assert an.hertz_sphere(F, R, E, nu, radius_2=R)["effective_radius"] == pytest.approx(R / 2)
    assert an.hertz_sphere(F, R, E, nu, modulus_2=math.inf)["effective_modulus"] == pytest.approx(E / (1 - nu**2))


def test_hertz_sphere_stresses():
    F, R, E, nu = 500.0, 0.0125, 210e9, 0.3
    ref = an.hertz_sphere(F, R, E, nu)
    a, p0 = ref["contact_radius"], ref["peak_pressure"]
    # published (Johnson 1985): tau_max ~ 0.31 p0 at z ~ 0.48 a for nu = 0.3
    assert ref["max_shear"] / p0 == pytest.approx(0.31, abs=0.005)
    assert ref["max_shear_depth"] / a == pytest.approx(0.48, abs=0.01)
    # axis stresses against Boussinesq point-load superposition (independent formula), 1e-8 relative
    for z in (0.1 * a, 0.48 * a, a, 2.5 * a):
        def sz(s, z=z):
            rho_ = math.hypot(s, z)
            return -3 * z**3 / (2 * math.pi * rho_**5) * float(ref["pressure"](s)) * 2 * math.pi * s

        def sr(s, z=z):
            rho_ = math.hypot(s, z)
            unit = (-3 * z * s**2 / rho_**5 + (1 - 2 * nu) * z / rho_**3) / (2 * math.pi)
            return 0.5 * unit * float(ref["pressure"](s)) * 2 * math.pi * s

        Sz, _ = integrate.quad(sz, 0, a, epsabs=0, epsrel=1e-12, limit=200)
        Sr, _ = integrate.quad(sr, 0, a, epsabs=0, epsrel=1e-12, limit=200)
        assert float(ref["axis_stress_z"](z)) == pytest.approx(Sz, rel=1e-8)
        assert float(ref["axis_stress_r"](z)) == pytest.approx(Sr, rel=1e-8)
    # surface: centre matches the axis formula at z = 0; tensile ring stress (1-2nu) p0 / 3 at r = a;
    # outside the contact sigma_r = -sigma_theta (pure shear)
    centre = -(1 + 2 * nu) / 2 * p0
    assert float(ref["axis_stress_r"](0.0)) == pytest.approx(centre, rel=1e-14)
    assert float(ref["surface_radial_stress"](0.0)) == pytest.approx(centre, rel=1e-12)
    assert float(ref["surface_hoop_stress"](1e-9 * a)) == pytest.approx(centre, rel=1e-8)
    assert float(ref["surface_radial_stress"](a)) == pytest.approx((1 - 2 * nu) * p0 / 3, rel=1e-12)
    r_out = np.array([1.2, 2.0, 3.0]) * a
    np.testing.assert_allclose(ref["surface_radial_stress"](r_out), -ref["surface_hoop_stress"](r_out), rtol=1e-12)


def test_hertz_cylinders():
    Fp, R1, R2, E, nu = 2.0e5, 0.02, 0.05, 210e9, 0.3
    ref = an.hertz_cylinders(Fp, R1, E, nu, radius_2=R2)
    b, p0 = ref["half_width"], ref["peak_pressure"]
    R, Es = 1 / (1 / R1 + 1 / R2), E / (2 * (1 - nu**2))
    assert p0 == pytest.approx(4 / math.pi * ref["mean_pressure"], rel=1e-14)
    assert p0 == pytest.approx(math.sqrt(Fp * Es / (math.pi * R)), rel=1e-14)
    total, _ = integrate.quad(lambda x: float(ref["pressure"](x)), -b, b, epsabs=0, epsrel=1e-12)
    assert total == pytest.approx(Fp, rel=1e-9)
    # axis stresses against Flamant line-load superposition (independent formula), 1e-8 relative
    for z in (0.2 * b, 0.78 * b, 2 * b):
        Sz, _ = integrate.quad(lambda s, z=z: -2 * z**3 / (math.pi * (s * s + z * z) ** 2) * float(ref["pressure"](s)),
                               -b, b, epsabs=0, epsrel=1e-12, limit=200)
        Sx, _ = integrate.quad(lambda s, z=z: -2 * z * s * s / (math.pi * (s * s + z * z) ** 2) * float(ref["pressure"](s)),
                               -b, b, epsabs=0, epsrel=1e-12, limit=200)
        assert float(ref["axis_stress_z"](z)) == pytest.approx(Sz, rel=1e-8)
        assert float(ref["axis_stress_x"](z)) == pytest.approx(Sx, rel=1e-8)
    # published: tau_max ~ 0.30 p0 at z ~ 0.78 b
    assert ref["max_shear"] / p0 == pytest.approx(0.30, abs=0.005)
    assert ref["max_shear_depth"] / b == pytest.approx(0.78, abs=0.01)
    assert math.isnan(an.hertz_cylinders(Fp, R1, E, nu)["approach"])  # undefined against a flat


def test_hertz_cylinders_ansys_vm191():
    """ANSYS VM191 (Hertz contact of two cylinders): b = 1.20 mm; the approach target 0.4181 mm is not met."""
    ref = an.hertz_cylinders(3200e3, 0.010, 30000e6, 0.25, radius_2=0.013, modulus_2=29120e6, poisson_2=0.3)
    assert ref["half_width"] == pytest.approx(1.20e-3, rel=5e-3)  # published to 3 digits
    # The approach formula (Johnson's, between cylinder axes) gives 0.3995 mm: 4.4% below VM191's 0.4181 mm,
    # whose reference measures the approach differently. Recorded here so a change is noticed; flagged.
    assert ref["approach"] == pytest.approx(0.4181e-3, rel=0.05)
    # The whole gap is one constant: 2/3 - 2 ln 2 in place of -1 beside the logarithms meets the published number.
    share = 3200e3 / math.pi * ((1 - 0.25**2) / 30000e6 + (1 - 0.3**2) / 29120e6)
    assert ref["approach"] == pytest.approx(0.39953e-3, rel=1e-4)
    assert ref["approach"] + share * (1 + 2 / 3 - 2 * math.log(2)) == pytest.approx(0.4181e-3, rel=3e-3)


# ----------------------------------------------------------------------------- waves and time step
def test_wave_speeds():
    E, rho = 210e9, 7850.0
    for nu in (0.0, 0.1, 0.25, 0.3, 0.4, 0.49):
        ref = an.wave_speeds(E, nu, rho)
        cs, cd, cr = ref["shear"], ref["dilatational"], ref["rayleigh"]
        assert cd**2 == pytest.approx(cs**2 * 2 * (1 - nu) / (1 - 2 * nu), rel=1e-14)
        assert ref["bar"] == pytest.approx(math.sqrt(E / rho), rel=1e-15)
        x, k2 = cr / cs, cs**2 / cd**2
        assert (2 - x * x) ** 2 == pytest.approx(4 * math.sqrt(1 - x * x) * math.sqrt(1 - k2 * x * x), rel=1e-12)
        assert x == pytest.approx((0.87 + 1.12 * nu) / (1 + nu), rel=5e-3)  # Viktorov's approximation, 0.5%
        assert cr < cs < cd
    poisson_solid = an.wave_speeds(E, 0.25, rho)
    # exact for nu = 1/4: (c_R / c_s)^2 = 2 - 2/sqrt(3)
    assert poisson_solid["rayleigh"] / poisson_solid["shear"] == pytest.approx(math.sqrt(2 - 2 / math.sqrt(3)), rel=1e-12)


def test_explicit_step_one_dimensional_elements():
    L, E, rho = 0.01, 70e9, 2700.0
    c = math.sqrt(E / rho)
    K2 = E / L * np.array([[1, -1], [-1, 1]])
    M2 = rho * L * np.diag([0.5, 0.5])
    K3 = E / (3 * L) * np.array([[7, -8, 1], [-8, 16, -8], [1, -8, 7]])
    M3 = rho * L * np.diag([1 / 6, 2 / 3, 1 / 6])
    for name, K, M in (("bar2", K2, M2), ("bar3", K3, M3)):
        w_max = math.sqrt(sl.eigh(K, M, eigvals_only=True).max())
        ref = an.explicit_time_step(L, E, 0.3, rho, element=name)
        assert ref["critical_time_step"] == pytest.approx(2 / w_max, rel=1e-12)
        assert ref["time_step"] == pytest.approx(an.EXPLICIT_SAFETY * 2 / w_max, rel=1e-12)
    assert an.explicit_time_step(L, E, 0.3, rho, element="bar3")["factor"] == pytest.approx(1 / math.sqrt(6))
    # a chain of 3-node elements: the element bound is safe (Irons-Treharne)
    n_el = 20
    n = 2 * n_el + 1
    K, M = np.zeros((n, n)), np.zeros((n, n))
    for e in range(n_el):
        s = slice(2 * e, 2 * e + 3)
        K[s, s] += K3
        M[s, s] += M3
    w_glob = math.sqrt(sl.eigh(K, M, eigvals_only=True).max())
    assert 2 / w_glob >= an.explicit_time_step(L, E, 0.3, rho, element="bar3")["critical_time_step"] * (1 - 1e-12)
    assert c > 0


def test_tet10_hrz_mass_from_shape_functions():
    from fea.fem.shape import tet10_shape, tet_rule_degree

    pts, w = tet_rule_degree(4)  # exact for N_i N_j (degree 4)
    N = tet10_shape(pts)
    diag = np.einsum("q,qa,qa->a", w, N, N) / w.sum()
    assert diag[0] == pytest.approx(1 / 70, rel=1e-12) and diag[4] == pytest.approx(8 / 105, rel=1e-12)
    hrz = diag / diag.sum()
    np.testing.assert_allclose(hrz[:4], an.TET10_HRZ_MASS[0], rtol=1e-12)
    np.testing.assert_allclose(hrz[4:], an.TET10_HRZ_MASS[1], rtol=1e-12)


def _tet4_omega_max_rotated(h, E, nu, rho, rotation):
    """Independent TET4 element eigenvalue (rotated regular tetrahedron, own B-matrix code)."""
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    X = h * np.array([[0, 0, 0], [1, 0, 0], [0.5, math.sqrt(3) / 2, 0], [0.5, math.sqrt(3) / 6, math.sqrt(2 / 3)]])
    X = X @ rotation.T + np.array([3.0, -1.0, 2.0])
    J = np.column_stack([X[1] - X[0], X[2] - X[0], X[3] - X[0]])
    g = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float) @ np.linalg.inv(J)
    V = abs(np.linalg.det(J)) / 6
    B = np.zeros((6, 12))
    for i in range(4):
        gx, gy, gz = g[i]
        B[:, 3 * i:3 * i + 3] = [[gx, 0, 0], [0, gy, 0], [0, 0, gz], [gy, gx, 0], [0, gz, gy], [gz, 0, gx]]
    C = lam * np.outer([1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0]) + mu * np.diag([2, 2, 2, 1, 1, 1])
    K = V * B.T @ C @ B
    return math.sqrt(sl.eigh(K, np.eye(12) * rho * V / 4, eigvals_only=True).max())


def test_explicit_step_tetrahedra():
    h, E, nu, rho = 2e-3, 210e9, 0.3, 7850.0
    rot = sl.expm(np.array([[0, -0.3, 0.2], [0.3, 0, -0.7], [-0.2, 0.7, 0]]))
    t4 = an.explicit_time_step(h, E, nu, rho, element="tet4")
    assert t4["critical_time_step"] == pytest.approx(2 / _tet4_omega_max_rotated(h, E, nu, rho, rot), rel=1e-10)
    t10 = an.explicit_time_step(h, E, nu, rho, element="tet10")
    # measured factors dt c_d / h at nu = 0.3 (regular element, lumped mass); quadratic is about half of linear
    assert t4["factor"] == pytest.approx(0.51887, rel=1e-4)
    assert t10["factor"] == pytest.approx(0.26100, rel=1e-4)
    # scaling: dt ~ h sqrt(rho / E)
    t10b = an.explicit_time_step(2 * h, 4 * E, nu, rho, element="tet10")
    assert t10b["critical_time_step"] == pytest.approx(t10["critical_time_step"], rel=1e-10)


def test_bad_inputs_raise():
    with pytest.raises(InputError):
        an.beam_frequencies(1, 1, 1, 1, 1, ends="hinged")
    with pytest.raises(InputError):
        an.beam_frequencies(1, 1, 1, 1, 1, rotary_inertia=1.0)
    with pytest.raises(InputError):
        an.bar_axial_frequencies(-1.0, 1.0, 1.0)
    with pytest.raises(InputError):
        an.hertz_sphere(1.0, 0.01, 1e9, 0.3, radius_2=-0.005)  # concave seat tighter than the ball
    with pytest.raises(InputError):
        an.explicit_time_step(1e-3, 1e9, 0.3, 1e3, safety=1.5)
    with pytest.raises(InputError):
        an.euler_column(1, 1, 1, ends="free-free")
    ref = an.beam_frequencies(1, 1, 1, 1, 1, n_modes=2)
    assert ref.to_dict()["values"]["beta_L1"] == pytest.approx(1.87510407, abs=1e-8)
