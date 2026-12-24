"""Elasticity matrix and strain-displacement matrix against closed forms."""

from __future__ import annotations

import numpy as np
import pytest

from fea.core.materials import Material, get_material
from fea.core.testing import box_mesh
from fea.fem.elasticity import STRAIN_OPERATOR, VOIGT, b_matrix, d_matrix
from fea.fem.elemgeom import tet_geometry
from fea.fem.shape import tet_rule

RTOL = 1e-13  # round-off level checks


def test_voigt_order_matches_results_contract():
    from fea.core.results import STRESS_COMPONENTS

    assert VOIGT == STRESS_COMPONENTS == ("xx", "yy", "zz", "xy", "yz", "zx")


def test_d_matrix_is_hookes_law():
    mat = get_material("steel")
    E, nu = mat.youngs_modulus, mat.poisson_ratio
    D = d_matrix(mat)
    assert D.shape == (6, 6)
    assert np.array_equal(D, D.T)
    assert np.linalg.eigvalsh(D).min() > 0.0
    # the compliance of an isotropic solid is known in closed form
    S = np.zeros((6, 6))
    S[:3, :3] = -nu / E
    S[np.arange(3), np.arange(3)] = 1.0 / E
    S[np.arange(3, 6), np.arange(3, 6)] = 2.0 * (1.0 + nu) / E
    assert np.abs(D @ S - np.eye(6)).max() < RTOL
    # uniaxial stress along x: strain (1, -nu, -nu) / E gives stress (1, 0, 0)
    stress = D @ (np.array([1.0, -nu, -nu, 0.0, 0.0, 0.0]) / E)
    assert np.abs(stress - np.array([1.0, 0, 0, 0, 0, 0])).max() < RTOL
    # engineering shear: tau = G * gamma
    assert D[3, 3] == D[4, 4] == D[5, 5] == pytest.approx(mat.shear_modulus, rel=RTOL)


@pytest.mark.parametrize("nu", [-0.5, 0.0, 0.3, 0.499])
def test_d_matrix_bulk_modulus(nu):
    mat = Material(name="m", youngs_modulus=1.0e9, poisson_ratio=nu, density=1.0)
    D = d_matrix(mat)
    # unit volumetric strain gives pressure K = E / (3 (1 - 2 nu))
    stress = D @ np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]) / 3.0
    bulk = mat.youngs_modulus / (3.0 * (1.0 - 2.0 * nu))
    assert stress[:3] == pytest.approx(np.full(3, bulk), rel=1e-12)
    assert np.abs(stress[3:]).max() == 0.0


def test_strain_operator_entries():
    grad = np.arange(9.0).reshape(3, 3) + 1.0  # grad[i, m] = d u_i / d x_m
    strain = np.einsum("kim,im->k", STRAIN_OPERATOR, grad)
    expect = [grad[0, 0], grad[1, 1], grad[2, 2], grad[0, 1] + grad[1, 0], grad[1, 2] + grad[2, 1], grad[2, 0] + grad[0, 2]]
    assert np.array_equal(strain, np.array(expect))


def test_b_matrix_gives_strain_of_a_linear_field():
    rng = np.random.default_rng(1)
    mesh = box_mesh((1.0, 0.7, 0.4), (2, 2, 1))
    nodes = mesh.nodes + 0.02 * rng.uniform(-1, 1, mesh.nodes.shape)  # curved elements
    pts, w = tet_rule(4)
    dN_dx, _, _ = tet_geometry(nodes, mesh.tets, pts, w)
    B = b_matrix(dN_dx)
    assert B.shape == (mesh.n_tets, 4, 6, 30)
    grad = rng.uniform(-1, 1, (3, 3))  # u = grad @ x + c
    u = nodes @ grad.T + rng.uniform(-1, 1, 3)
    ue = u[mesh.tets].reshape(mesh.n_tets, 30)  # 3 * local_node + component
    strain = np.einsum("eqki,ei->eqk", B, ue)
    expect = np.einsum("kim,im->k", STRAIN_OPERATOR, grad)
    assert np.abs(strain - expect).max() < 1e-12
    # the same matrix written with the operator
    assert np.array_equal(B, np.einsum("kim,eqam->eqkai", STRAIN_OPERATOR, dN_dx).reshape(B.shape))


def test_b_matrix_shapes_and_errors():
    assert b_matrix(np.zeros((10, 3))).shape == (6, 30)
    assert b_matrix(np.zeros((5, 4, 3))).shape == (5, 6, 12)
    with pytest.raises(ValueError):
        b_matrix(np.zeros((10, 2)))
