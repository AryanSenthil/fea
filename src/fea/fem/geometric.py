"""Geometric (initial-stress) stiffness of TET10 elements, for linear buckling and prestress.

Sign convention (used by every buckling path in the engine):

    K_g[3a+i, 3b+j] = delta_ij * integral( dN_a/dx_k * sigma_kl * dN_b/dx_l ) dV

with ``sigma`` the Cauchy stress of a reference load case, evaluated on the undeformed geometry.
Tension (sigma > 0) stiffens, compression softens. Linear buckling solves

    (K + lambda * K_g) phi = 0,

so ``lambda`` is the factor on the reference load at which the structure buckles. With SciPy:
``eigsh(K_g, M=K, Minv=K^-1, which="SA")`` gives ``mu = -1 / lambda``, and
``eigsh(K, M=-K_g, sigma=s, mode="buckling")`` gives ``lambda`` near ``s`` directly.
Prebuckling rotations are neglected (classical linear, or "eigenvalue", buckling).

Stress at integration points must be given at the points of ``fea.fem.shape.tet_rule(nq)``, in that order.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from fea.core.errors import InputError
from fea.core.mesh import Mesh
from fea.fem.elemgeom import tet_geometry
from fea.fem.shape import tet_rule

#: Elements processed per batch; bounds peak memory (roughly 0.3 GB of temporaries per 1e5 elements).
CHUNK_ELEMENTS = 100_000

# Voigt index of each Cauchy tensor entry, in the order xx, yy, zz, xy, yz, zx.
_VOIGT_TO_TENSOR = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2]], dtype=np.int64)
_IA, _IB = np.triu_indices(10)  # the 55 local node pairs a <= b


def stress_tensor(stress6: np.ndarray) -> np.ndarray:
    """Symmetric (..., 3, 3) tensors from (..., 6) components xx, yy, zz, xy, yz, zx."""
    s = np.asarray(stress6, dtype=np.float64)
    if s.shape[-1:] != (6,):
        raise InputError(f"stress needs 6 components (xx, yy, zz, xy, yz, zx), got shape {s.shape}")
    return s[..., _VOIGT_TO_TENSOR]


def _scalar_blocks(dN_dx: np.ndarray, wdet: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Per-element (ne, 10, 10) matrices G_ab = sum_q w det (dN_a . sigma . dN_b), exactly symmetric."""
    t = np.matmul(dN_dx, sigma)  # (ne, nq, 10, 3)
    g = np.matmul(t * wdet[:, :, None, None], np.swapaxes(dN_dx, 2, 3)).sum(axis=1)  # (ne, 10, 10)
    return 0.5 * (g + np.swapaxes(g, 1, 2))


def _stress_at_points(stress_ip, n_tets: int, nq: int) -> np.ndarray:
    """Broadcast stress input to (n_tets, nq, 6); a single point per element is spread to every point."""
    s = np.asarray(stress_ip, dtype=np.float64)
    if s.shape[-1:] != (6,):  # checked before broadcasting, which would spread one number over all six components
        raise InputError(
            f"stress_ip needs 6 components (xx, yy, zz, xy, yz, zx) on its last axis, got shape {s.shape}",
            hint="give the Cauchy stress as (n_tets, nq, 6), or (6,) for a uniform stress",
        )
    if s.ndim == 3 and s.shape[1] not in (1, nq):
        raise InputError(
            f"stress_ip has {s.shape[1]} integration points per element but the rule has {nq}",
            hint="pass rule_points equal to the number of stress points, or one value per element",
        )
    if s.ndim == 2 and nq > 1 and s.shape[0] == n_tets == nq:
        raise InputError(
            f"stress_ip of shape {s.shape} can be read two ways: the mesh has {n_tets} elements and the rule {nq} points",
            code="ambiguous_stress_shape",
            hint="give (n_tets, 1, 6) for one stress per element or (n_tets, nq, 6) for one per integration point",
        )
    try:
        out = np.broadcast_to(s, (n_tets, nq, 6))
    except ValueError as exc:
        raise InputError(
            f"stress_ip of shape {s.shape} does not broadcast to (n_tets={n_tets}, nq={nq}, 6)",
            hint="give the Cauchy stress as (n_tets, nq, 6) in the order xx, yy, zz, xy, yz, zx",
        ) from exc
    if not np.isfinite(s).all():
        raise InputError("stress_ip contains NaN or infinity")
    return out


def _rule(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    try:
        return tet_rule(int(n_points))
    except ValueError as exc:
        raise InputError(str(exc), code="bad_rule", hint="use 4 (the CalculiX rule), 14, 15 or 24 points") from exc


def element_geometric_stiffness(xe: np.ndarray, stress_ip: np.ndarray, *, rule_points: int = 4) -> np.ndarray:
    """Geometric stiffness (30, 30) of one TET10 with nodes ``xe`` (10, 3) and stress (nq, 6) or (6,)."""
    xe = np.asarray(xe, dtype=np.float64)
    if xe.shape != (10, 3):
        raise InputError(f"xe must have shape (10, 3), got {xe.shape}")
    pts, w = _rule(rule_points)
    s = np.asarray(stress_ip, dtype=np.float64)
    sigma = stress_tensor(_stress_at_points(s[None] if s.ndim == 2 else s, 1, len(w)))
    dN_dx, wdet, _ = tet_geometry(xe, np.arange(10)[None, :], pts, w)
    g = _scalar_blocks(dN_dx, wdet, sigma)[0]
    return np.einsum("ab,ij->aibj", g, np.eye(3)).reshape(30, 30)


def assemble_geometric_stiffness(mesh: Mesh, stress_ip: np.ndarray, *, rule_points: int = 4) -> sp.csr_matrix:
    """Global geometric stiffness (3n, 3n) CSR from Cauchy stress at integration points (n_tets, nq, 6).

    ``stress_ip`` may be any shape that broadcasts to (n_tets, nq, 6): (6,) for a uniform stress,
    (n_tets, 1, 6) for one value per element. ``rule_points`` picks ``fea.fem.shape.tet_rule``
    (4 is the C3D10 stiffness rule). The sparsity pattern depends only on the mesh, never on the
    stress values, and the matrix is exactly (bitwise) symmetric. Sign convention: module docstring.
    """
    pts, w = _rule(rule_points)
    ne, nn = mesh.n_tets, mesh.n_nodes
    stress = _stress_at_points(stress_ip, ne, len(w))
    rows, cols, vals = [], [], []
    for start in range(0, ne, CHUNK_ELEMENTS):
        tets = mesh.tets[start : start + CHUNK_ELEMENTS]
        dN_dx, wdet, _ = tet_geometry(mesh.nodes, tets, pts, w)
        g = _scalar_blocks(dN_dx, wdet, stress_tensor(stress[start : start + CHUNK_ELEMENTS]))[:, _IA, _IB]
        r, c = tets[:, _IA], tets[:, _IB]
        part = sp.coo_matrix((g.ravel(), (np.minimum(r, c).ravel(), np.maximum(r, c).ravel())), shape=(nn, nn))
        part = part.tocsr().tocoo()  # sum duplicates inside the chunk to bound memory
        rows.append(part.row)
        cols.append(part.col)
        vals.append(part.data)
    if not vals:
        return sp.csr_matrix((3 * nn, 3 * nn))
    upper = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nn, nn))
    upper = upper.tocsr().tocoo()
    # Mirror the upper triangle so (i, j) and (j, i) hold the same number.
    off = upper.row != upper.col
    scalar = sp.csr_matrix(
        (np.concatenate([upper.data, upper.data[off]]),
         (np.concatenate([upper.row, upper.col[off]]), np.concatenate([upper.col, upper.row[off]]))),
        shape=(nn, nn),
    )
    scalar.sum_duplicates()
    return _expand_to_components(scalar)


def _expand_to_components(g: sp.csr_matrix) -> sp.csr_matrix:
    """Scalar (n, n) CSR with sorted indices -> (3n, 3n) CSR with entry (3r+i, 3c+i) = g[r, c] for i = 0, 1, 2."""
    n = g.shape[0]
    counts = np.repeat(np.diff(g.indptr).astype(np.int64), 3)  # entries in each of the 3n rows
    indptr = np.zeros(3 * n + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    nnz = int(indptr[-1])
    src = np.arange(nnz, dtype=np.int64)
    src -= np.repeat(indptr[:-1] - np.repeat(g.indptr[:-1].astype(np.int64), 3), counts)
    indices = 3 * g.indices[src].astype(np.int64)
    indices += np.repeat(np.tile(np.arange(3, dtype=np.int64), n), counts)
    idx = np.int32 if max(nnz, 3 * n) < np.iinfo(np.int32).max else np.int64
    out = sp.csr_matrix((g.data[src], indices.astype(idx), indptr.astype(idx)), shape=(3 * n, 3 * n))
    out.has_sorted_indices = True
    return out
