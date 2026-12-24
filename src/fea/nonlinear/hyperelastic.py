"""Hyperelastic laws in total Lagrangian form: second Piola-Kirchhoff stress and its tangent.

Both take the displacement gradient ``H = du/dX`` (..., 3, 3) and return the stress ``S`` as six
tensor components and the material tangent ``dS/dE`` (6, 6) acting on engineering Green-Lagrange strain.
The Green-Lagrange strain is formed as ``E = (H + H^T + H^T H) / 2`` so that small strains are not
lost in the difference ``F^T F - I``.

* St. Venant-Kirchhoff: ``S = lambda tr(E) I + 2 mu E``. Linear in E; only for small strains.
* Compressible neo-Hookean: ``W = mu/2 (I1 - 3) - mu ln J + lambda/2 (ln J)^2``, so
  ``S = mu (I - C^-1) + lambda ln J C^-1``
  (Bonet and Wood, Nonlinear Continuum Mechanics for Finite Element Analysis, 2nd ed., eq. 6.28).
"""

from __future__ import annotations

import numpy as np

from fea.nonlinear.voigt import I_DEV, UNIT, VOIGT_I, VOIGT_J, to_voigt


def green_lagrange(h: np.ndarray) -> np.ndarray:
    """Green-Lagrange strain tensors (..., 3, 3) from displacement gradients."""
    ht = np.swapaxes(h, -1, -2)
    return 0.5 * (h + ht + np.matmul(ht, h))


def det_minus_one(h: np.ndarray) -> np.ndarray:
    """``det(I + H) - 1`` without cancellation: ``tr H + (tr(H)^2 - tr(H^2)) / 2 + det H``."""
    tr = h[..., 0, 0] + h[..., 1, 1] + h[..., 2, 2]
    tr2 = np.einsum("...ij,...ji->...", h, h)
    return tr + 0.5 * (tr * tr - tr2) + np.linalg.det(h)


def st_venant_kirchhoff(h: np.ndarray, bulk: float, shear: float, *, tangent: bool = True):
    """St. Venant-Kirchhoff stress (..., 6) and tangent (6, 6); the tangent is constant."""
    e = to_voigt(green_lagrange(h))
    tr = e[..., 0] + e[..., 1] + e[..., 2]
    s = 2.0 * shear * e
    s[..., :3] += ((bulk - 2.0 * shear / 3.0) * tr)[..., None]
    d = bulk * np.outer(UNIT, UNIT) + 2.0 * shear * I_DEV if tangent else None
    return s, d


def neo_hookean(h: np.ndarray, bulk: float, shear: float, *, tangent: bool = True):
    """Compressible neo-Hookean stress (..., 6) and tangent (..., 6, 6).

    The deformation must be admissible (``det F > 0``); the caller checks that.
    """
    lam = bulk - 2.0 * shear / 3.0
    e = green_lagrange(h)
    c = 2.0 * e
    c[..., 0, 0] += 1.0
    c[..., 1, 1] += 1.0
    c[..., 2, 2] += 1.0
    ci = np.linalg.inv(c)
    ci = 0.5 * (ci + np.swapaxes(ci, -1, -2))
    log_j = np.log1p(det_minus_one(h))
    ci_e = np.matmul(ci, e)  # C^-1 and E commute; I - C^-1 = 2 C^-1 E
    s_t = shear * (ci_e + np.swapaxes(ci_e, -1, -2)) + (lam * log_j)[..., None, None] * ci
    s = to_voigt(s_t)
    if not tangent:
        return s, None
    civ = to_voigt(ci)
    i, j = VOIGT_I, VOIGT_J
    ik = ci[..., i[:, None], i[None, :]]
    jl = ci[..., j[:, None], j[None, :]]
    il = ci[..., i[:, None], j[None, :]]
    jk = ci[..., j[:, None], i[None, :]]
    d = lam * civ[..., :, None] * civ[..., None, :] + (shear - lam * log_j)[..., None, None] * (ik * jl + il * jk)
    return s, d
