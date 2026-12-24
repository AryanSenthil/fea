"""Isotropic linear elasticity in Voigt notation and the strain-displacement matrix.

Voigt order is xx, yy, zz, xy, yz, zx (the same order as ``fea.core.results.STRESS_COMPONENTS``).
Strains here are engineering strains: the three shear entries are gamma_ij = 2 e_ij, so that
``stress = D @ strain`` and the strain energy density is ``0.5 * strain @ D @ strain``.
``fea.core.results`` stores tensor shear strains (e_ij); halve the last three entries for that field.

Element degrees of freedom are ordered ``3 * local_node + component``.
"""

from __future__ import annotations

import numpy as np

from fea.core.materials import Material

#: Component order of every 6-vector and 6x6 matrix in this module.
VOIGT = ("xx", "yy", "zz", "xy", "yz", "zx")


def _strain_operator() -> np.ndarray:
    S = np.zeros((6, 3, 3))
    for k, (i, m) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))):
        S[k, i, m] = 1.0
        S[k, m, i] = 1.0
    return S


#: ``strain[k] = sum over i, m of STRAIN_OPERATOR[k, i, m] * d u_i / d x_m`` (engineering shear).
STRAIN_OPERATOR = _strain_operator()
STRAIN_OPERATOR.flags.writeable = False


def d_matrix(material: Material) -> np.ndarray:
    """Isotropic elasticity matrix (6, 6) in Pa: stress = D @ engineering strain."""
    lam, mu = material.lame_lambda, material.shear_modulus
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2.0 * mu
    D[np.arange(3, 6), np.arange(3, 6)] = mu
    return D


def b_matrix(dN_dx: np.ndarray) -> np.ndarray:
    """Strain-displacement matrices (..., 6, 3 n) from shape-function gradients (..., n, 3).

    ``strain = B @ u_e`` with ``u_e`` ordered ``3 * local_node + component``. For TET10 pass the
    ``dN_dx`` of ``fea.fem.elemgeom.tet_geometry`` and get (ne, nq, 6, 30).
    """
    g = np.asarray(dN_dx, dtype=np.float64)
    if g.ndim < 2 or g.shape[-1] != 3:
        raise ValueError(f"dN_dx must have shape (..., n, 3), got {g.shape}")
    n = g.shape[-2]
    B = np.zeros(g.shape[:-2] + (6, 3 * n))
    Bv = B.reshape(g.shape[:-2] + (6, n, 3))  # a view: Bv[..., k, a, i] is B[..., k, 3 a + i]
    gx, gy, gz = g[..., 0], g[..., 1], g[..., 2]
    Bv[..., 0, :, 0] = gx
    Bv[..., 1, :, 1] = gy
    Bv[..., 2, :, 2] = gz
    Bv[..., 3, :, 0] = gy
    Bv[..., 3, :, 1] = gx
    Bv[..., 4, :, 1] = gz
    Bv[..., 4, :, 2] = gy
    Bv[..., 5, :, 0] = gz
    Bv[..., 5, :, 2] = gx
    return B
