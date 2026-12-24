"""Manufactured solutions: symbolic identities, consistent loads, global balance and interpolation rates.

No solver is involved: the error norms are exercised on the TET10 interpolant of the exact field, whose
known rates (3 in L2, 2 in energy) test the norms themselves.
"""

import numpy as np
import pytest
import sympy as sp

from fea.core.errors import InputError
from fea.core.materials import Material
from fea.core.mesh import Mesh, boundary_tris
from fea.core.testing import BOX_FACES, box_mesh, tet4_to_tet10
from fea.verify import mms
from fea.verify.convergence import TET10_EXPECTED_ORDER, characteristic_size, observed_order
from fea.verify.mms import TIME, X, Y, Z

STEEL = Material(name="mms_steel", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0,
                 conductivity=45.0, specific_heat=460.0, thermal_expansion=12e-6, reference_temperature=293.15)
XYZ = (X, Y, Z)


def laplacian(f):
    return sum(sp.diff(f, s, 2) for s in XYZ)


def navier_body_force(u, lam, mu, alpha=0, dtemp=0):
    """b = -(mu lap u + (lambda + mu) grad div u) + (3 lambda + 2 mu) alpha grad T: an independent derivation."""
    div = sum(sp.diff(u[i], XYZ[i]) for i in range(3))
    return [-(mu * laplacian(u[i]) + (lam + mu) * sp.diff(div, XYZ[i])) + (3 * lam + 2 * mu) * alpha * sp.diff(dtemp, XYZ[i])
            for i in range(3)]


FIELDS = {
    "poly2": lambda: mms.polynomial_displacement(2),
    "poly3": lambda: mms.polynomial_displacement(3, seed=4),
    "trig": lambda: mms.trigonometric_displacement(wavelength=0.8, decay_length=0.6),
    "exp": lambda: mms.exponential_displacement(length=0.7),
}


# =============================================================================== symbolic identities
@pytest.mark.parametrize("name", sorted(FIELDS))
def test_body_force_matches_navier_symbolically(name):
    E, nu = sp.symbols("E nu", positive=True)
    f = mms.elastic_field(FIELDS[name](), youngs_modulus=E, poisson_ratio=nu)
    lam, mu = f.lame
    expected = navier_body_force(f.displacement_expr, lam, mu)
    for i in range(3):
        assert sp.simplify(f.body_force_expr[i] - expected[i]) == 0
    assert f.equilibrium_residual() == sp.zeros(3, 1)


def test_thermoelastic_body_force_matches_navier_symbolically():
    E, nu, alpha, t_ref = sp.symbols("E nu alpha T_ref", positive=True)
    temp = mms.trigonometric_temperature(wavelength=0.9)
    u = mms.exponential_displacement()
    f = mms.thermoelastic_field(u, temp, youngs_modulus=E, poisson_ratio=nu, expansion=alpha, reference_temperature=t_ref)
    lam, mu = f.lame
    expected = navier_body_force(u, lam, mu, alpha, temp - t_ref)
    for i in range(3):
        assert sp.simplify(f.body_force_expr[i] - expected[i]) == 0


def test_free_thermal_expansion_is_stress_free():
    """T = T_ref + a.x and u = alpha (a.x) x - alpha/2 |x|^2 a give eps = alpha dT I: no stress, no body force."""
    alpha, t_ref = sp.symbols("alpha T_ref", positive=True)
    a = (sp.Rational(3), sp.Rational(-2), sp.Rational(5))
    ax = sum(ai * s for ai, s in zip(a, XYZ, strict=True))
    r2 = X**2 + Y**2 + Z**2
    u = [alpha * ax * XYZ[i] - alpha * r2 * a[i] / 2 for i in range(3)]
    f = mms.thermoelastic_field(u, t_ref + ax, youngs_modulus=sp.Symbol("E"), poisson_ratio=sp.Rational(3, 10),
                                expansion=alpha, reference_temperature=t_ref)
    assert sp.simplify(f.stress_expr) == sp.zeros(3, 3)
    assert sp.simplify(f.body_force_expr) == sp.zeros(3, 1)


def test_heat_source_symbolic_with_varying_conductivity_and_time():
    k0, rc = sp.symbols("k0 rho_c", positive=True)
    k = k0 * (1 + X / 3 + Y * Z / 5)
    temp = 300 + 20 * sp.exp(-TIME) * sp.sin(X) * sp.cos(2 * Y) * sp.exp(Z / 2)
    f = mms.thermal_field(temp, conductivity=k, heat_capacity=rc)
    grad = [sp.diff(temp, s) for s in XYZ]
    expected = rc * sp.diff(temp, TIME) - k * laplacian(temp) - sum(sp.diff(k, s) * g for s, g in zip(XYZ, grad, strict=True))
    assert sp.simplify(f.source_expr - expected) == 0
    assert f.balance_residual() == 0
    assert f.transient


# =============================================================================== pointwise numerics
def test_body_force_equals_minus_divergence_of_stress_by_finite_differences():
    f = mms.elastic_field(FIELDS["trig"](), STEEL)
    rng = np.random.default_rng(7)
    x = rng.uniform(0.0, 1.0, (20, 3))
    h = 1e-5
    div = np.zeros((20, 3))
    for j in range(3):
        dx = np.zeros(3)
        dx[j] = h
        ds = (mms._from_voigt(f.stress(x + dx)) - mms._from_voigt(f.stress(x - dx))) / (2 * h)
        div += ds[:, :, j]
    b = f.body_force(x)
    # central differences: truncation ~ (h k)^2 ~ 6e-9 relative; round-off ~ 1e-16 sigma / h, far below the bound
    assert np.abs(div + b).max() <= 1e-6 * np.abs(b).max()


def test_traction_is_stress_times_unit_normal():
    f = mms.elastic_field(FIELDS["exp"](), STEEL)
    x = np.array([[0.2, 0.4, 0.6], [0.9, 0.1, 0.3]])
    n = np.array([1.0, 2.0, -2.0])
    s = mms._from_voigt(f.stress(x))
    assert np.allclose(f.traction(x, n), s @ (n / 3.0), rtol=1e-14, atol=0)
    sym = f.traction_expr(n.tolist())
    num = [float(sym[i].subs({X: 0.2, Y: 0.4, Z: 0.6})) for i in range(3)]
    assert np.allclose(num, f.traction(x[0], n), rtol=1e-12)


def test_film_ambient_makes_the_film_condition_exact():
    f = mms.thermal_field(mms.trigonometric_temperature(), STEEL)
    x = np.array([[1.0, 0.3, 0.2], [1.0, 0.7, 0.9]])
    n = np.array([1.0, 0.0, 0.0])
    h = 25.0
    amb = f.film_ambient(x, n, h)
    dtdn = f.gradient(x) @ n
    # -k dT/dn = h (T - T_amb)
    assert np.allclose(-STEEL.conductivity * dtdn, h * (f.temperature(x) - amb), rtol=1e-13)


def test_strain_uses_tensor_shear_in_results_order():
    f = mms.elastic_field((Y, 0, 0), STEEL)  # simple shear: du_x/dy = 1
    eps = f.strain(np.zeros(3))
    assert np.allclose(eps, [0, 0, 0, 0.5, 0, 0])
    assert np.isclose(f.stress(np.zeros(3))[3], STEEL.shear_modulus)


# =============================================================================== consistent loads
def single_tet_mesh(points) -> Mesh:
    nodes, tets = tet4_to_tet10(np.asarray(points, dtype=float), np.array([[0, 1, 2, 3]]))
    tris, tri_tet, tri_local = boundary_tris(tets)
    mesh = Mesh(nodes=nodes, tets=tets, tet_body=[1], tris=tris, tri_face=np.arange(1, 5), tri_tet=tri_tet,
                tri_local=tri_local)
    mesh.validate()
    return mesh


def test_constant_body_force_gives_the_tet10_consistent_shares():
    """A constant body force on a straight TET10: corners -V/20, mid-edge nodes +V/5 (Zienkiewicz)."""
    mesh = single_tet_mesh([(0, 0, 0), (2, 0, 0), (0.3, 1.5, 0), (0.2, 0.4, 1.7)])
    f = mms.elastic_field(mms.polynomial_displacement(2, seed=3), STEEL)
    b = f.body_force(np.zeros(3))
    vol = mesh.corner_volumes()[0]
    load = mms.body_force_vector(mesh, f).reshape(-1, 3)
    assert np.allclose(load[:4], -vol / 20 * b, rtol=1e-12, atol=0)
    assert np.allclose(load[4:], vol / 5 * b, rtol=1e-12, atol=0)


def test_constant_stress_traction_resultant_is_stress_times_area():
    mesh = box_mesh((0.5, 0.8, 1.1), (2, 3, 2))
    f = mms.elastic_field(mms.polynomial_displacement(1, seed=5), STEEL)
    sigma = mms._from_voigt(f.stress(np.zeros(3)))
    for name, normal, area in (("x1", (1, 0, 0), 0.8 * 1.1), ("y0", (0, -1, 0), 0.5 * 1.1), ("z1", (0, 0, 1), 0.5 * 0.8)):
        total = mms.traction_vector(mesh, [BOX_FACES[name]], f).reshape(-1, 3).sum(axis=0)
        assert np.allclose(total, sigma @ np.array(normal, float) * area, rtol=1e-12, atol=1e-6)


def _balance(mesh, f):
    body = mms.body_force_vector(mesh, f).reshape(-1, 3)
    surf = sum(mms.traction_vector(mesh, [i], f) for i in range(1, 7)).reshape(-1, 3)
    force = body.sum(0) + surf.sum(0)
    moment = np.cross(mesh.nodes, body).sum(0) + np.cross(mesh.nodes, surf).sum(0)
    return force, moment, np.abs(body).sum(0).max(), np.abs(np.cross(mesh.nodes, body)).sum(0).max()


def test_global_equilibrium_exact_for_quadratic_field():
    mesh = box_mesh((1.0, 0.8, 1.2), (2, 2, 3), origin=(0.1, -0.2, 0.3))
    force, moment, fscale, mscale = _balance(mesh, mms.elastic_field(mms.polynomial_displacement(2), STEEL))
    assert np.abs(force).max() <= 1e-13 * fscale
    assert np.abs(moment).max() <= 1e-13 * mscale


def test_global_equilibrium_to_quadrature_accuracy_for_smooth_field():
    """Body force integral + boundary traction resultant -> 0 at the rate of the quadrature rule."""
    f = mms.elastic_field(mms.trigonometric_displacement(wavelength=0.7, decay_length=0.5), STEEL)
    res = []
    for n in (2, 4, 8):
        mesh = box_mesh((1.0, 0.8, 1.2), (n, n, n), origin=(0.1, -0.2, 0.3))
        force, moment, fscale, mscale = _balance(mesh, f)
        res.append((np.abs(force).max() / fscale, np.abs(moment).max() / mscale))
    assert res[-1][0] < 1e-7 and res[-1][1] < 1e-7
    assert res[1][0] / res[2][0] > 2**6 and res[1][1] / res[2][1] > 2**6


def test_global_heat_balance_to_quadrature_accuracy():
    f = mms.thermal_field(mms.trigonometric_temperature(wavelength=0.7), STEEL)
    res = []
    for n in (2, 4, 8):
        mesh = box_mesh((1.0, 0.8, 1.2), (n, n, n), origin=(0.1, -0.2, 0.3))
        q = mms.heat_source_vector(mesh, f)
        flux = sum(mms.heat_flux_vector(mesh, [i], f) for i in range(1, 7))
        res.append(abs(q.sum() + flux.sum()) / np.abs(q).sum())
    assert res[-1] < 1e-7
    assert res[1] / res[2] > 2**6


def test_film_load_is_linear_in_h_with_the_flux_as_offset():
    """film(h) = h * integral(N T) + flux load, so film(2) - 2 film(1) = -flux load, node by node."""
    mesh = box_mesh((1, 1, 1), (2, 2, 2))
    f = mms.thermal_field(mms.exponential_temperature(), STEEL)
    face = [BOX_FACES["x1"], BOX_FACES["z0"]]
    lhs = mms.film_load_vector(mesh, face, f, 2.0) - 2.0 * mms.film_load_vector(mesh, face, f, 1.0)
    rhs = -mms.heat_flux_vector(mesh, face, f)
    assert np.allclose(lhs, rhs, rtol=1e-10, atol=1e-9 * np.abs(rhs).max())


def test_thermoelastic_global_equilibrium():
    f = mms.thermoelastic_field(mms.trigonometric_displacement(wavelength=1.3), mms.exponential_temperature(), STEEL)
    mesh = box_mesh((1.0, 0.8, 1.2), (6, 6, 6), origin=(0.1, -0.2, 0.3))
    force, moment, fscale, mscale = _balance(mesh, f)
    assert np.abs(force).max() <= 1e-8 * fscale
    assert np.abs(moment).max() <= 1e-8 * mscale


# =============================================================================== interpolation and norms
@pytest.mark.parametrize("kind", ["elastic", "thermal"])
def test_quadratic_fields_are_interpolated_exactly(kind):
    mesh = box_mesh((1.0, 0.5, 2.0), (2, 1, 3), origin=(-0.3, 0.2, 0.1))
    if kind == "elastic":
        f = mms.elastic_field(mms.polynomial_displacement(2, seed=11), STEEL)
    else:
        f = mms.thermal_field(mms.polynomial_temperature(2, seed=12), STEEL)
    uh = mms.nodal_values(mesh, f)
    assert mms.l2_error(mesh, uh, f, relative=True) < 1e-14
    assert mms.energy_error(mesh, uh, f, STEEL, relative=True) < 1e-13
    assert mms.max_error(mesh, uh, f, relative=True) < 1e-14


def test_cubic_field_is_not_interpolated_exactly():
    mesh = box_mesh((1, 1, 1), (2, 2, 2))
    f = mms.elastic_field(mms.polynomial_displacement(3, seed=2), STEEL)
    assert mms.l2_error(mesh, mms.nodal_values(mesh, f), f, relative=True) > 1e-4


def _rates(f, meshes):
    l2, en, h = [], [], []
    for mesh in meshes:
        uh = mms.nodal_values(mesh, f)
        l2.append(mms.l2_error(mesh, uh, f))
        en.append(mms.energy_error(mesh, uh, f))
        h.append(characteristic_size(mesh))
    return (observed_order(l2, h, expected=TET10_EXPECTED_ORDER["l2"]),
            observed_order(en, h, expected=TET10_EXPECTED_ORDER["energy"]))


def test_interpolation_error_rates_elastic():
    """Measured 2026-12-21: L2 pairwise orders 2.60, 2.87, 2.97; energy 1.63, 1.88, 1.97 (meshes 2..16)."""
    f = mms.elastic_field(mms.trigonometric_displacement(wavelength=1.0), STEEL)
    l2, en = _rates(f, [box_mesh((1, 1, 1), (n, n, n)) for n in (2, 4, 8, 16)])
    assert l2.matches() and en.matches()
    assert l2.in_asymptotic_range and en.in_asymptotic_range
    assert abs(l2.pairwise[-1] - 3.0) < 0.1 and abs(en.pairwise[-1] - 2.0) < 0.1


def test_interpolation_error_rates_thermal():
    f = mms.thermal_field(mms.trigonometric_temperature(wavelength=1.5), STEEL)
    l2, en = _rates(f, [box_mesh((1, 1, 1), (n, n, n)) for n in (2, 4, 8, 16)])
    assert l2.matches() and en.matches()
    assert abs(l2.pairwise[-1] - 3.0) < 0.1 and abs(en.pairwise[-1] - 2.0) < 0.1


def curved_box(n: int) -> Mesh:
    """A box mapped by a smooth bijection, so its TET10 elements are curved (isoparametric)."""
    mesh = box_mesh((1, 1, 1), (n, n, n))
    x = mesh.nodes
    eps = 0.06
    mapped = x + eps * np.column_stack([
        np.sin(np.pi * x[:, 1]) * np.sin(np.pi * x[:, 2]),
        np.sin(np.pi * x[:, 2]) * np.sin(np.pi * x[:, 0]),
        np.sin(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1]),
    ])
    out = Mesh(nodes=mapped, tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face,
               tri_tet=mesh.tri_tet, tri_local=mesh.tri_local)
    out.validate()
    return out


def test_interpolation_error_rates_on_curved_elements():
    f = mms.elastic_field(mms.exponential_displacement(length=0.5), STEEL)
    l2, en = _rates(f, [curved_box(n) for n in (2, 4, 8)])
    assert abs(l2.pairwise[-1] - 3.0) < 0.2 and abs(en.pairwise[-1] - 2.0) < 0.2


def test_composite_rule_integrates_like_its_parent():
    pts, w = mms.composite_tet_rule(6, 2)
    assert len(w) == 24 * 64 and np.isclose(w.sum(), 1 / 6, rtol=1e-14)
    # integral of x^a y^b z^c over the reference tetrahedron = a! b! c! / (a + b + c + 3)!
    exact = sp.factorial(2) * sp.factorial(3) * sp.factorial(1) / sp.factorial(2 + 3 + 1 + 3)
    assert np.isclose((w * pts[:, 0] ** 2 * pts[:, 1] ** 3 * pts[:, 2]).sum(), float(exact), rtol=1e-13)


def test_error_quadrature_is_accurate_enough():
    """The default degree-6 rule against a 192-point composite reference: the gap is small and shrinks with h.

    Measured 2026-12-21 (L2): 0.28% at 4 divisions, about 0.07% at 8. A degree-5 rule is 7% low.
    """
    f = mms.elastic_field(mms.trigonometric_displacement(wavelength=1.0), STEEL)
    gaps = []
    for n in (4, 8):
        mesh = box_mesh((1, 1, 1), (n, n, n))
        uh = mms.nodal_values(mesh, f)
        for norm in (mms.l2_error, mms.energy_error):
            ref = norm(mesh, uh, f, refine=1)
            gaps.append(abs(norm(mesh, uh, f) - ref) / ref)
    assert max(gaps) < 5e-3
    assert gaps[2] < gaps[0] / 2 and gaps[3] < gaps[1] / 2
    mesh = box_mesh((1, 1, 1), (4, 4, 4))
    uh = mms.nodal_values(mesh, f)
    low = mms.l2_error(mesh, uh, f, degree=5)
    assert abs(low - mms.l2_error(mesh, uh, f, refine=1)) / low > 0.03  # why the default is degree 6


def test_energy_error_uses_given_material_per_body():
    mesh = box_mesh((1, 1, 1), (2, 2, 2))
    f = mms.elastic_field(mms.polynomial_displacement(3), STEEL)
    uh = mms.nodal_values(mesh, f)
    soft = STEEL.model_copy(update={"youngs_modulus": STEEL.youngs_modulus / 4})
    e_own = mms.energy_error(mesh, uh, f)
    assert np.isclose(mms.energy_error(mesh, uh, f, STEEL), e_own, rtol=1e-12)
    assert np.isclose(mms.energy_error(mesh, uh, f, {1: soft}), e_own / 2, rtol=1e-12)
    with pytest.raises(InputError):
        mms.energy_error(mesh, uh, f, {2: STEEL})


def test_errors_accept_flat_dof_vectors_and_callables():
    mesh = box_mesh((1, 1, 1), (2, 2, 2))
    f = mms.elastic_field(mms.exponential_displacement(), STEEL)
    uh = mms.nodal_values(mesh, f)
    assert mms.l2_error(mesh, uh.ravel(), f) == mms.l2_error(mesh, uh, f)
    g = mms.l2_error(mesh, uh, f.displacement)  # a plain function of points works too
    assert np.isclose(g, mms.l2_error(mesh, uh, f), rtol=1e-14)
    with pytest.raises(InputError):
        mms.l2_error(mesh, uh[:-1], f)


# =============================================================================== library and inputs
def test_vanishing_field_is_zero_on_chosen_faces():
    size, origin = (2.0, 1.0, 0.5), (0.5, -1.0, 0.0)
    u = mms.vanishing_on_faces(mms.exponential_displacement(), ["x0", "z1"], size=size, origin=origin)
    f = mms.elastic_field(u, STEEL)
    mesh = box_mesh(size, (2, 2, 2), origin=origin)
    vals = mms.nodal_values(mesh, f)
    on = mesh.face_nodes([BOX_FACES["x0"], BOX_FACES["z1"]])
    assert np.abs(vals[on]).max() < 1e-18
    assert np.abs(vals).max() > 1e-4
    temp = mms.vanishing_on_faces(mms.trigonometric_temperature(offset=0.0), ["y1"], size=size, origin=origin)
    vals_t = mms.nodal_values(mesh, mms.thermal_field(temp, STEEL))
    assert np.abs(vals_t[mesh.face_nodes(BOX_FACES["y1"])]).max() < 1e-12


def test_polynomial_library_is_deterministic():
    assert mms.polynomial_displacement(2, seed=3) == mms.polynomial_displacement(2, seed=3)
    assert mms.polynomial_displacement(2, seed=3) != mms.polynomial_displacement(2, seed=4)


def test_bad_inputs_raise_input_errors():
    E = sp.Symbol("E")
    f = mms.elastic_field(mms.polynomial_displacement(1), youngs_modulus=E, poisson_ratio=0.3)
    with pytest.raises(InputError):
        f.stress(np.zeros(3))
    with pytest.raises(InputError):
        mms.elastic_field((X, Y))
    with pytest.raises(InputError):
        mms.thermal_field(300 + TIME * X, conductivity=1.0)
    with pytest.raises(InputError):
        mms.vanishing_on_faces(X, ["w0"])
    with pytest.raises(InputError):
        mms.elastic_field(("a * x", 0, 0), STEEL).displacement(np.zeros(3))


def test_text_expressions_are_accepted():
    f = mms.elastic_field(("1e-3 * x * y", "0", "2e-3 * z**2"), STEEL)
    assert np.allclose(f.displacement(np.array([2.0, 3.0, 1.0])), [6e-3, 0, 2e-3])
