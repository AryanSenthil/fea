"""Finite deformation: rigid rotation, uniaxial closed forms, the elastica, and finite-strain J2."""

import numpy as np
import pytest
from nonlinear_helpers import face_dofs, traction_vector, uniaxial_supports
from scipy.optimize import brentq
from scipy.special import ellipe, ellipeinc, ellipk, ellipkinc

from fea.core.materials import Material
from fea.core.study import NonlinearOptions
from fea.core.testing import box_mesh
from fea.nonlinear import NewtonControls, solve_nonlinear, tangent_and_force
from fea.nonlinear.kernels import ElementKernel

#: Stress under a rigid rotation, relative to Young's modulus ("round-off").
ROTATION_TOL = 1.0e-12
#: Homogeneous uniaxial states against closed forms, relative.
UNIAXIAL_TOL = 1.0e-8
#: Cantilever tip displacement against the elastica, relative.
ELASTICA_TOL = 0.02

E, NU = 200e9, 0.3
MU, LAM = E / (2 * (1 + NU)), E * NU / ((1 + NU) * (1 - 2 * NU))
ELASTIC = Material(name="elastic", youngs_modulus=E, poisson_ratio=NU, density=7800.0)
FINITE = ("svk", "neo_hookean", "hencky", "j2_log")


def _rotation(angle: float, axis=(0.0, 0.0, 1.0)) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


@pytest.mark.parametrize("model", FINITE)
def test_rigid_rotation_of_90_degrees_gives_zero_stress(model):
    mesh = box_mesh((0.3, 0.2, 0.1), (2, 2, 1))
    for axis in ((0, 0, 1), (1, 2, 3)):
        u = (mesh.nodes @ (_rotation(np.pi / 2, axis) - np.eye(3)).T).reshape(-1)
        kernel = ElementKernel(mesh, {1: ELASTIC}, model, threads=1)
        ev = kernel.evaluate(u, kernel.new_state(), tangent=False)
        assert ev.ok
        assert np.abs(ev.stress_ip).max() < ROTATION_TOL * E
        assert np.abs(ev.f_int).max() < ROTATION_TOL * E * 0.3 * 0.2  # against the force of unit strain on a face


@pytest.mark.parametrize("model", FINITE)
def test_rotation_imposed_on_the_boundary_is_followed_by_the_interior(model):
    """Boundary nodes are turned by 90 degrees in steps; the solver must find the stress-free interior."""
    mesh = box_mesh((0.2, 0.2, 0.2), (2, 2, 2))
    boundary = np.unique(mesh.tris)
    interior = np.setdiff1d(np.arange(mesh.n_nodes), boundary)
    assert interior.size > 0
    fixed = (3 * boundary[:, None] + np.arange(3)).reshape(-1)

    def values(t):
        return (mesh.nodes[boundary] @ (_rotation(t * np.pi / 2) - np.eye(3)).T).reshape(-1)

    res = solve_nonlinear(mesh, {1: ELASTIC}, f_ext=np.zeros(mesh.n_dof), fixed_dofs=fixed, fixed_values=values, model=model,
                          options=NonlinearOptions(initial_increment=0.1, max_increment=0.2))
    exact = mesh.nodes @ (_rotation(np.pi / 2) - np.eye(3)).T
    stress = np.abs(res.steps[-1].elem_fields["stress_ip"]).max() / E
    print(f"{model}: rotation in {len(res.steps)} increments, max |stress| / E = {stress:.1e}, "
          f"max interior position error = {np.abs(res.u - exact).max():.1e} m")
    assert stress < 1e-10
    assert np.abs(res.u - exact).max() < 1e-10 * 0.2
    assert np.abs(res.steps[-1].node_fields["strain"]).max() < 1e-10


def _stretch_block(model, stretch, material=ELASTIC, increments=0.1, **controls):
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    pulled = face_dofs(mesh, 2, 0)
    fixed = np.concatenate([uniaxial_supports(mesh), pulled])
    if callable(stretch):
        def values(t):
            out = np.zeros(fixed.size)
            out[-pulled.size :] = 2.0 * (stretch(t) - 1.0)
            return out
    else:
        values = np.concatenate([np.zeros(fixed.size - pulled.size), np.full(pulled.size, 2.0 * (stretch - 1.0))])
    res = solve_nonlinear(mesh, {1: material}, f_ext=np.zeros(mesh.n_dof), fixed_dofs=fixed, fixed_values=values, model=model,
                          options=NonlinearOptions(initial_increment=increments, max_increment=increments),
                          controls=NewtonControls(**controls))
    return mesh, res


def _uniaxial_closed_form(model: str, stretch: float) -> tuple[float, float]:
    """Cauchy stress and lateral stretch of a block in uniaxial stress at the given axial stretch."""
    if model == "neo_hookean":  # S_lateral = 0: mu (lt^2 - 1) + lam ln(l lt^2) = 0
        lt = brentq(lambda x: MU * (x * x - 1.0) + LAM * np.log(stretch * x * x), 0.2, 3.0, xtol=1e-15, rtol=1e-15)
        j = stretch * lt * lt
        return (MU * (stretch**2 - 1.0) + LAM * np.log(j)) / j, lt
    if model == "svk":  # S11 = E E11, E_lateral = -nu E11
        e11 = 0.5 * (stretch**2 - 1.0)
        lt = np.sqrt(1.0 - 2.0 * NU * e11)
        return stretch * E * e11 / lt**2, lt
    lt = stretch**-NU  # Hencky: Kirchhoff stress = E ln(stretch), lateral log strain = -nu ln(stretch)
    return E * np.log(stretch) / (stretch * lt * lt), lt


@pytest.mark.parametrize("model", ["neo_hookean", "svk", "hencky"])
@pytest.mark.parametrize("stretch", [1.5, 0.8])
def test_uniaxial_stretch_matches_the_closed_form(model, stretch):
    mesh, res = _stretch_block(model, stretch)
    sigma, lt = _uniaxial_closed_form(model, stretch)
    stress = res.steps[-1].elem_fields["stress_ip"]
    assert np.abs(stress[..., 0] - sigma).max() < UNIAXIAL_TOL * abs(sigma)
    assert np.abs(stress[..., 1:]).max() < UNIAXIAL_TOL * abs(sigma)
    assert np.abs(res.u[mesh.face_nodes(4), 1] - (lt - 1.0)).max() < UNIAXIAL_TOL
    assert np.abs(res.u[mesh.face_nodes(6), 2] - (lt - 1.0)).max() < UNIAXIAL_TOL
    # the reaction is the first Piola-Kirchhoff stress times the undeformed area (1 m^2)
    force = res.steps[-1].node_fields["reaction_force"][mesh.face_nodes(2), 0].sum()
    assert abs(force - sigma * lt * lt) < UNIAXIAL_TOL * abs(sigma)
    e11 = 0.5 * (stretch**2 - 1.0)
    assert np.abs(res.steps[-1].elem_fields["strain_ip"][..., 0] - e11).max() < UNIAXIAL_TOL  # Green-Lagrange strain


def elastica_tip(load: float) -> tuple[float, float]:
    """Tip deflection w/L and shortening u/L of a cantilever under an end force, ``load = P L^2 / (E I)``.

    Bisshopp and Drucker, Quart. Appl. Math. 3 (1945) 272-275: with modulus p and sin(phi) = 1 / (p sqrt 2),
    sqrt(load) = K(p) - F(phi, p), w/L = 1 - 2 (E(p) - E(phi, p)) / sqrt(load), u/L = 1 - sqrt(2 (2 p^2 - 1) / load).
    """
    root = np.sqrt(load)

    def phi(p):
        return np.arcsin(1.0 / (p * np.sqrt(2.0)))

    p = brentq(lambda q: ellipk(q * q) - ellipkinc(phi(q), q * q) - root, 1.0 / np.sqrt(2.0) + 1e-12, 1.0 - 1e-12, xtol=1e-14)
    w = 1.0 - 2.0 * (ellipe(p * p) - ellipeinc(phi(p), p * p)) / root
    u = 1.0 - np.sqrt(2.0 * (2.0 * p * p - 1.0) / load)
    return float(w), float(u)


def test_elastica_formula_reproduces_the_published_table():
    """Mattiasson, Int. J. Numer. Meth. Engng 17 (1981) 145-153, table 1 (cantilever, end force)."""
    table = {1.0: (0.30172, 0.05643), 2.0: (0.49346, 0.16064), 4.0: (0.66996, 0.32894), 10.0: (0.81061, 0.55500)}
    for load, (w, u) in table.items():
        assert elastica_tip(load) == pytest.approx((w, u), abs=6e-6)


@pytest.mark.parametrize("model", ["svk", "hencky"])
def test_cantilever_under_a_large_end_force_matches_the_elastica(model):
    """P L^2 / (E I) = 4: w/L = 0.66996, u/L = 0.32894 (Mattiasson 1981; Bisshopp and Drucker 1945)."""
    length, width, depth = 1.0, 0.05, 0.05
    mesh = box_mesh((length, width, depth), (20, 1, 1))
    mat = Material(name="beam", youngs_modulus=E, poisson_ratio=0.0, density=7800.0)
    inertia = width * depth**3 / 12.0
    force = 4.0 * E * inertia / length**2
    f_ext = traction_vector(mesh, 2, (0.0, 0.0, force / (width * depth)))
    fixed = np.concatenate([face_dofs(mesh, 1, k) for k in range(3)])
    res = solve_nonlinear(mesh, {1: mat}, f_ext=f_ext, fixed_dofs=fixed, model=model,
                          options=NonlinearOptions(initial_increment=0.05, max_increment=0.25))
    tip = res.u[mesh.face_nodes(2)].mean(axis=0)
    w_ref, u_ref = elastica_tip(4.0)
    print(f"{model} cantilever, {mesh.n_tets} elements, {len(res.steps)} increments, {res.summary['iterations']} iterations: "
          f"w/L = {tip[2]:.5f} (elastica {w_ref:.5f}, {100 * (tip[2] / w_ref - 1):+.2f} %), "
          f"u/L = {-tip[0]:.5f} (elastica {u_ref:.5f}, {100 * (-tip[0] / u_ref - 1):+.2f} %)")
    assert abs(tip[2] - w_ref) < ELASTICA_TOL * w_ref
    assert abs(-tip[0] - u_ref) < ELASTICA_TOL * u_ref
    # a linear analysis would give w/L = 4/3: the response is far into the nonlinear range
    assert tip[2] < 0.55 * (4.0 / 3.0)
    assert abs(res.steps[-1].node_fields["reaction_force"][:, 2].sum() + force) < 1e-6 * force


# --------------------------------------------------------------- finite-strain J2 (logarithmic strain space)
SY, H = 250e6, 2e9
ET = E * H / (E + H)
HARDENING = Material(name="hardening", youngs_modulus=E, poisson_ratio=NU, density=7800.0, plastic_curve=[(SY, 0.0), (SY + H, 1.0)])


def _log_history(t: float) -> float:
    """Axial log strain: load to 10 %, unload to 9.8 %, reload to 20 %."""
    return float(np.interp(t, [0.0, 0.4, 0.5, 1.0], [0.0, 0.10, 0.098, 0.20]))


def _log_closed_form(t: float) -> tuple[float, float]:
    """Kirchhoff stress and plastic log strain at load factor ``t`` (linear hardening in log strain)."""
    eps = _log_history(t)

    def monotonic(e):
        return E * e if e <= SY / E else SY + ET * (e - SY / E)

    if t <= 0.4:
        tau = monotonic(eps)
    else:
        tau = monotonic(0.10) - E * (0.10 - eps) if eps <= 0.10 else monotonic(eps)
    return tau, eps - tau / E


def test_finite_strain_j2_follows_the_true_stress_log_strain_curve():
    """Uniaxial tension to 20 % log strain with unloading: Kirchhoff stress against log strain is the 1D law."""
    mesh, res = _stretch_block("j2_log", lambda t: np.exp(_log_history(t)), HARDENING, increments=0.05, load_points=(0.4, 0.5))
    worst = 0.0
    for step in res.steps:
        tau, ep = _log_closed_form(step.value)
        lateral = -NU * tau / E - 0.5 * ep  # lateral log strain
        j = np.exp(_log_history(step.value) + 2.0 * lateral)
        stress = step.elem_fields["stress_ip"]
        worst = max(
            worst,
            np.abs(stress[..., 0] - tau / j).max() / SY,  # the solver reports Cauchy stress = Kirchhoff / J
            np.abs(stress[..., 1:]).max() / SY,
            np.abs(step.elem_fields["plastic_strain_ip"] - ep).max() / 0.2,
            np.abs(res.u[mesh.face_nodes(4), 1] - (np.exp(lateral) - 1.0)).max() if step is res.steps[-1] else 0.0,
        )
    print(f"finite-strain J2 bar: worst relative deviation over {len(res.steps)} increments: {worst:.2e}")
    assert worst < UNIAXIAL_TOL
    assert res.state.peeq.max() == pytest.approx(_log_closed_form(1.0)[1], rel=1e-9)
    assert res.state.peeq.max() > 0.19


def test_finite_strain_j2_reduces_to_small_strain_j2():
    """At strains of 1e-5 the two models agree to the size of the strain."""
    mat = Material(name="soft yield", youngs_modulus=E, poisson_ratio=NU, density=7800.0, plastic_curve=[(1e6, 0.0), (1e6 + H, 1.0)])
    small = _stretch_block("j2_small", 1.0 + 2e-5, mat)[1]
    finite = _stretch_block("j2_log", 1.0 + 2e-5, mat)[1]
    assert small.state.peeq.min() > 0.0
    s0, s1 = small.steps[-1].elem_fields["stress_ip"][..., 0], finite.steps[-1].elem_fields["stress_ip"][..., 0]
    assert np.abs(s1 - s0).max() < 1e-4 * np.abs(s0).max()
    assert np.abs(finite.state.peeq - small.state.peeq).max() < 1e-4 * small.state.peeq.max()


def test_finite_strain_j2_is_objective():
    """Stretch a block into the plastic range, then turn it by 90 degrees: the stress turns with it, nothing yields."""
    mesh = box_mesh((0.2, 0.1, 0.1), (2, 1, 1))
    stretch = np.diag([1.04, 0.985, 0.98])
    axis = (1.0, 2.0, 3.0)
    fixed = np.arange(mesh.n_dof)

    def values(t):
        if t <= 0.5:
            f = np.eye(3) + 2.0 * t * (stretch - np.eye(3))
        else:
            f = _rotation((2.0 * t - 1.0) * np.pi / 2, axis) @ stretch
        return (mesh.nodes @ (f - np.eye(3)).T).reshape(-1)

    res = solve_nonlinear(mesh, {1: HARDENING}, f_ext=np.zeros(mesh.n_dof), fixed_dofs=fixed, fixed_values=values, model="j2_log",
                          options=NonlinearOptions(initial_increment=0.05, max_increment=0.05), controls=NewtonControls(load_points=(0.5,)))
    before = next(s for s in res.steps if abs(s.value - 0.5) < 1e-12)
    after = res.steps[-1]
    r = _rotation(np.pi / 2, axis)
    idx = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2]])
    s0 = before.elem_fields["stress_ip"][..., idx]
    s1 = after.elem_fields["stress_ip"][..., idx]
    assert np.abs(s1 - r @ s0 @ r.T).max() < 1e-10 * np.abs(s0).max()
    assert np.abs(after.elem_fields["plastic_strain_ip"] - before.elem_fields["plastic_strain_ip"]).max() < 1e-13
    assert before.elem_fields["plastic_strain_ip"].min() > 0.01
    assert all(rep.yielding_points == 0 for rep in res.reports if rep.load_factor > 0.5 + 1e-9)


def test_tangent_at_zero_displacement_is_the_same_for_every_model():
    mesh = box_mesh((0.1, 0.1, 0.1), (2, 2, 2))
    u = np.zeros(mesh.n_dof)
    k0 = tangent_and_force(mesh, {1: ELASTIC}, u, model="linear_elastic")[0]
    for model in FINITE + ("j2_small",):
        k = tangent_and_force(mesh, {1: ELASTIC}, u, model=model)[0]
        assert abs(k - k0).max() < 1e-12 * abs(k0).max()
