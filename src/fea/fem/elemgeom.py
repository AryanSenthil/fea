"""Element geometry at quadrature points: Jacobians, physical gradients and surface normals.

Every FEM module builds on these two functions, so the mapping is written once.
For large meshes call them on slices of ``tets`` to bound memory (1e5 elements at a time is a good size).
"""

from __future__ import annotations

import numpy as np

from fea.core.errors import MeshError
from fea.fem.shape import tet10_grad, tet10_shape, tri6_grad, tri6_shape


def tet_geometry(nodes: np.ndarray, tets: np.ndarray, points: np.ndarray, weights: np.ndarray):
    """Map TET10 elements at quadrature points.

    Returns ``(dN_dx, wdet, xq)``:
    ``dN_dx`` (ne, nq, 10, 3) shape-function gradients in x, y, z;
    ``wdet`` (ne, nq) quadrature weight times Jacobian determinant. Its sum is the element volume for a
    straight-sided element; on a curved one the determinant is cubic, so the sum is the rule's estimate
    of the volume (exact from degree 3, that is 14 points, on);
    ``xq`` (ne, nq, 3) physical coordinates of the quadrature points.

    Raises ``MeshError`` when a determinant is not a positive, finite number at a quadrature point. That
    checks these points only: a curved element can fold between them, which the mesh quality gate finds.
    """
    dN = tet10_grad(points)  # (nq, 10, 3)
    N = tet10_shape(points)  # (nq, 10)
    X = nodes[tets]  # (ne, 10, 3)
    det, inv = _det_inv(_jacobian(X, dN))  # checks the determinants
    dN_dx = np.ascontiguousarray(np.einsum("qak,eqki->eqai", dN, inv, optimize=True))
    xq = np.ascontiguousarray(np.tensordot(X, N, axes=([1], [1])).transpose(0, 2, 1))
    return dN_dx, det * weights[None, :], xq


def tet_jacobian_det(nodes: np.ndarray, tets: np.ndarray, points: np.ndarray, weights: np.ndarray):
    """Weights times Jacobian determinant only, ``(ne, nq)``, plus the quadrature-point coordinates ``(ne, nq, 3)``.

    For integrands that need no gradients (mass, capacity, body loads): about three times cheaper than
    :func:`tet_geometry`.
    """
    X = nodes[tets]
    det = _det(_jacobian(X, tet10_grad(points)))
    _check_det(det)
    xq = np.ascontiguousarray(np.tensordot(X, tet10_shape(points), axes=([1], [1])).transpose(0, 2, 1))
    return det * weights[None, :], xq


def _jacobian(X: np.ndarray, dN: np.ndarray) -> np.ndarray:
    """``J[e, q, i, k] = d x_i / d xi_k`` (BLAS matrix product: an order of magnitude faster than einsum)."""
    return np.ascontiguousarray(np.tensordot(X, dN, axes=([1], [1])).transpose(0, 2, 1, 3))


def _det(J: np.ndarray) -> np.ndarray:
    """Determinant of ``(..., 3, 3)`` matrices by the explicit formula (several times faster than LAPACK here)."""
    a, b, c = J[..., 0, 0], J[..., 0, 1], J[..., 0, 2]
    d, e, f = J[..., 1, 0], J[..., 1, 1], J[..., 1, 2]
    g, h, i = J[..., 2, 0], J[..., 2, 1], J[..., 2, 2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def _det_inv(J: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Determinant and inverse of ``(ne, nq, 3, 3)`` Jacobians by cofactors; raises on a bad determinant."""
    a, b, c = J[..., 0, 0], J[..., 0, 1], J[..., 0, 2]
    d, e, f = J[..., 1, 0], J[..., 1, 1], J[..., 1, 2]
    g, h, i = J[..., 2, 0], J[..., 2, 1], J[..., 2, 2]
    c00, c01, c02 = e * i - f * h, f * g - d * i, d * h - e * g
    det = a * c00 + b * c01 + c * c02
    _check_det(det)  # before the reciprocal: a flat or NaN element must end as a MeshError, nothing else
    inv = np.empty_like(J)
    r = 1.0 / det
    inv[..., 0, 0] = c00 * r
    inv[..., 0, 1] = (c * h - b * i) * r
    inv[..., 0, 2] = (b * f - c * e) * r
    inv[..., 1, 0] = c01 * r
    inv[..., 1, 1] = (a * i - c * g) * r
    inv[..., 1, 2] = (c * d - a * f) * r
    inv[..., 2, 0] = c02 * r
    inv[..., 2, 1] = (b * g - a * h) * r
    inv[..., 2, 2] = (a * e - b * d) * r
    return det, inv


def _check_det(det: np.ndarray) -> None:
    """Raise ``MeshError`` unless every determinant (ne, nq) is a positive, finite number."""
    if det.size == 0 or (det.min() > 0.0 and det.max() < np.inf):  # a NaN fails both comparisons
        return
    per_element = det.reshape(len(det), -1)
    nonfinite = int((~np.isfinite(per_element)).any(axis=1).sum())
    inverted = int((per_element <= 0.0).any(axis=1).sum())
    if nonfinite:
        also = f"; {inverted} more have a non-positive Jacobian" if inverted else ""
        raise MeshError(
            f"{nonfinite} elements have a Jacobian that is not finite{also}",
            code="nonfinite_geometry",
            hint="a node coordinate is NaN or infinite",
        )
    raise MeshError(f"{inverted} elements have a non-positive Jacobian", code="inverted_elements")


def tri_geometry(nodes: np.ndarray, tris: np.ndarray, points: np.ndarray, weights: np.ndarray):
    """Map TRI6 surface elements at quadrature points.

    Returns ``(N, wdA, normal, xq)``:
    ``N`` (nq, 6) shape functions; ``wdA`` (nt, nq) weight times surface Jacobian (sums to the area of a
    flat triangle; on a curved one the Jacobian is not a polynomial and the sum is the rule's estimate);
    ``normal`` (nt, nq, 3) unit normal, outward for boundary triangles wound as ``Mesh.tris`` (the rows of
    ``TET_FACES``). Where the surface Jacobian is zero (a collapsed triangle) there is no normal: the
    vector returned is zero, and so is the weight. ``xq`` (nt, nq, 3).

    Raises ``MeshError`` when a surface Jacobian is not finite (a NaN or infinite node coordinate).
    """
    N = tri6_shape(points)
    dN = tri6_grad(points)
    X = nodes[tris]  # (nt, 6, 3)
    t1 = np.tensordot(X, dN[:, :, 0], axes=([1], [1])).transpose(0, 2, 1)
    t2 = np.tensordot(X, dN[:, :, 1], axes=([1], [1])).transpose(0, 2, 1)
    n = np.cross(t1, t2)
    dA = np.linalg.norm(n, axis=2)
    if dA.size and not dA.max() < np.inf:  # a NaN fails the comparison too
        bad = int((~np.isfinite(dA)).any(axis=1).sum())
        raise MeshError(
            f"{bad} surface triangles have a Jacobian that is not finite",
            code="nonfinite_geometry",
            hint="a node coordinate is NaN or infinite",
        )
    normal = n / np.where(dA > 0, dA, 1.0)[..., None]
    xq = np.ascontiguousarray(np.tensordot(X, N, axes=([1], [1])).transpose(0, 2, 1))
    return N, dA * weights[None, :], normal, xq
