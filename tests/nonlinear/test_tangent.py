"""Tangent consistency: the analytic tangent equals the derivative of the internal force, and Newton converges quadratically."""

import numpy as np
import pytest
from nonlinear_helpers import face_dofs, pressure_vector, quarter_cylinder

from fea.core.materials import Material
from fea.core.study import NonlinearOptions
from fea.core.testing import box_mesh
from fea.fem.shape import TET10_NODES
from fea.nonlinear import (
    MODELS,
    NewtonControls,
    NonlinearState,
    element_response,
    solve_nonlinear,
    tangent_and_force,
)

#: Analytic tangent against central differences, relative to the largest tangent entry.
TANGENT_FD_TOL = 1.0e-6
#: Observed order of convergence that counts as quadratic.
QUADRATIC_ORDER = 1.7

STEEL = Material(name="hardening steel", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0,
                 plastic_curve=[(250e6, 0.0), (350e6, 0.05), (400e6, 0.2)])
PLASTIC = ("j2_small", "j2_log")


def _element(seed: int = 1) -> np.ndarray:
    """A 10 mm element with every node moved at random, so its edges are curved."""
    rng = np.random.default_rng(seed)
    return TET10_NODES * 0.01 + rng.uniform(-3e-4, 3e-4, (10, 3))


def _fd_error(xe, ue, model, step=1e-9, **state):
    _, k, new = element_response(xe, ue, STEEL, model, **state)
    kn = np.zeros((30, 30))
    for a in range(30):
        d = np.zeros(30)
        d[a] = step
        fp, _, _ = element_response(xe, ue + d.reshape(10, 3), STEEL, model, **state)
        fm, _, _ = element_response(xe, ue - d.reshape(10, 3), STEEL, model, **state)
        kn[:, a] = (fp - fm) / (2.0 * step)
    scale = np.abs(k).max()
    return np.abs(k - kn).max() / scale, np.abs(k - k.T).max() / scale, new


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("regime", ["elastic", "beyond"])
def test_element_tangent_matches_finite_difference(model, regime):
    xe = _element()
    rng = np.random.default_rng(7)
    if regime == "elastic":
        amplitude = 2e-6  # strain about 2e-4, below the yield strain 1.25e-3
    else:
        amplitude = 4e-5 if model in PLASTIC or model == "linear_elastic" else 2e-3  # 0.4 % strain (plastic), or 20 %
    ue = rng.uniform(-1.0, 1.0, (10, 3)) * amplitude
    err, asym, new = _fd_error(xe, ue, model)
    if model in PLASTIC:
        assert (new.peeq > 0).all() == (regime == "beyond")  # every point yields in the plastic case, none in the elastic one
    assert err < TANGENT_FD_TOL
    assert asym < 1e-12


@pytest.mark.parametrize("model", PLASTIC)
@pytest.mark.parametrize("rule_points", [4, 14])
def test_element_tangent_from_a_hardened_state(model, rule_points):
    """Start from plastic strain on the second segment of the curve, then load on: the tangent still matches."""
    xe = _element(3)
    rng = np.random.default_rng(11)
    # 6 % strain puts every point on the second segment of the curve
    first = rng.uniform(-1.0, 1.0, (10, 3)) * 6e-4
    _, _, state = element_response(xe, first, STEEL, model, rule_points=rule_points)
    assert state.peeq.min() > 0.0 and state.peeq.max() > 0.05
    ue = first * 1.05 + rng.uniform(-1.0, 1.0, (10, 3)) * 2e-5
    err, _, new = _fd_error(xe, ue, model, plastic_strain=state.plastic_strain[0], peeq=state.peeq[0], rule_points=rule_points)
    assert (new.peeq > state.peeq).any()
    assert err < TANGENT_FD_TOL


@pytest.mark.parametrize("model", ["hencky", "j2_log"])
def test_log_strain_tangent_with_equal_stretches(model):
    """Equal and nearly equal principal stretches are the delicate case of the log-strain derivatives."""
    xe = _element(5)
    x0 = xe - xe.mean(axis=0)
    for stretch in (np.diag([1.2, 1.2, 1.2]), np.diag([1.1, 1.1, 0.9]), np.diag([1.0 + 1e-7, 1.0, 1.0 - 2e-7]),
                    np.diag([1.05, 1.05 * (1 + 1e-9), 0.95])):
        ue = x0 @ (stretch - np.eye(3)).T
        err, _, _ = _fd_error(xe, ue, model, step=1e-8)
        assert err < TANGENT_FD_TOL


@pytest.mark.parametrize("model", MODELS)
def test_assembled_tangent_is_the_derivative_of_the_internal_force(model):
    """On a two-body mesh: K v equals the directional derivative of f_int, and K is symmetric."""
    mesh = box_mesh((0.02, 0.02, 0.02), (2, 2, 2))
    mesh.tet_body[mesh.n_tets // 2 :] = 2
    soft = Material(name="soft", youngs_modulus=70e9, poisson_ratio=0.33, density=2700.0, yield_strength=150e6)
    materials = {1: STEEL, 2: soft}
    rng = np.random.default_rng(3)
    u = rng.uniform(-1.0, 1.0, mesh.n_dof) * (4e-5 if model in (*PLASTIC, "linear_elastic") else 5e-4)
    v = rng.uniform(-1.0, 1.0, mesh.n_dof)
    k, _ = tangent_and_force(mesh, materials, u, model=model)
    h = 1e-9
    fp = tangent_and_force(mesh, materials, u + h * v, model=model)[1]
    fm = tangent_and_force(mesh, materials, u - h * v, model=model)[1]
    kv = k @ v
    assert np.abs(kv - (fp - fm) / (2 * h)).max() < TANGENT_FD_TOL * np.abs(kv).max()
    assert abs(k - k.T).max() < 1e-12 * abs(k).max()
    assert k.has_sorted_indices and k.dtype == np.float64


def _orders(residuals):
    """Observed convergence orders log(r2/r1) / log(r1/r0) over the tail that is above round-off."""
    r = [x for x in residuals[1:] if x > 1e-13]
    return [np.log(r[i + 1] / r[i]) / np.log(r[i] / r[i - 1]) for i in range(1, len(r) - 1) if r[i] < 1e-2]


def test_newton_converges_quadratically_in_plasticity():
    """An elastic, perfectly plastic cylinder taken to 90 % of its limit pressure in two increments."""
    mesh = quarter_cylinder(1.0, 2.0, 0.25, (4, 6, 1))
    mat = Material(name="epp", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0, yield_strength=250e6)
    fixed = np.concatenate([face_dofs(mesh, 3, 1), face_dofs(mesh, 4, 0), face_dofs(mesh, 5, 2), face_dofs(mesh, 6, 2)])
    p = 0.9 * 2.0 * 250e6 / np.sqrt(3.0) * np.log(2.0)
    res = solve_nonlinear(mesh, {1: mat}, f_ext=pressure_vector(mesh, 1, p), fixed_dofs=fixed, model="j2_small",
                          options=NonlinearOptions(initial_increment=0.5, max_increment=0.5))
    orders = [o for r in res.reports for o in _orders(r.residuals)]
    print("residual histories:", [[f"{x:.1e}" for x in r.residuals] for r in res.reports], "orders:", np.round(orders, 2))
    assert res.reports[-1].yielding_points > 0
    assert max(orders) > QUADRATIC_ORDER
    assert all(r.residuals[-1] < 1e-8 for r in res.reports)


@pytest.mark.parametrize("model", ["neo_hookean", "j2_log"])
def test_newton_converges_quadratically_in_large_deformation(model):
    """A block pulled to 10 % stretch with clamped ends (a non-uniform state) in two increments."""
    mesh = box_mesh((0.02, 0.01, 0.01), (2, 1, 1))
    fixed = np.concatenate([face_dofs(mesh, 1, k) for k in range(3)] + [face_dofs(mesh, 2, k) for k in range(3)])
    values = np.zeros(fixed.size)
    values[3 * mesh.face_nodes(1).size : 4 * mesh.face_nodes(1).size] = 0.002
    res = solve_nonlinear(mesh, {1: STEEL}, f_ext=np.zeros(mesh.n_dof), fixed_dofs=fixed, fixed_values=values, model=model,
                          options=NonlinearOptions(initial_increment=0.5, max_increment=0.5), controls=NewtonControls(line_search=False))
    orders = [o for r in res.reports for o in _orders(r.residuals)]
    print(model, "residual histories:", [[f"{x:.1e}" for x in r.residuals] for r in res.reports], "orders:", np.round(orders, 2))
    assert max(orders) > QUADRATIC_ORDER
    assert isinstance(res.state, NonlinearState)
