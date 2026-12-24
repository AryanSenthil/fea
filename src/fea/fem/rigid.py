"""Rigid-body tools: rigid modes, null-space counts, and mass properties of a TET10 mesh.

Rigid modes are the near-null-space for smoothed-aggregation AMG (pyamg ``B``) and the vectors
that deflate a free-free modal problem. Structural dof = 3 * node + component.
"""

from __future__ import annotations

import logging

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from fea.core.errors import InputError, NotSupportedError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.fem.elemgeom import tet_jacobian_det
from fea.fem.shape import tet_rule_degree
from fea.solvers.base import LinearSolver

log = logging.getLogger(__name__)

#: A direction whose strain energy is below this fraction of its diagonal energy (u^T D u, D = diag K)
#: counts as zero-energy. Measured 2026-12-21 on box meshes up to 28k dof: rigid modes 1e-17 to 1e-16;
#: flexible modes 1e-9 and up for ordinary parts, 2.6e-12 for a 1000:1 wire one element thick.
COUNT_TOL = 1e-13
#: A negative diagonal entry smaller than this fraction of the largest entry of its own row counts as round-off.
NEGATIVE_DIAGONAL_TOL = 1e-14
#: Shift added to the Jacobi-scaled matrix before factoring, so a singular matrix still factors.
COUNT_SHIFT = 1e-14
#: Starting block size of the inverse subspace iteration; doubled while the block fills with zero modes.
COUNT_BLOCK = 12
#: Inverse iterations per block (each one shrinks flexible content of the null block by 1e2 or more).
COUNT_ITERATIONS = 4
#: Largest matrix the built-in SuperLU path factors. Single-threaded; measured on a solid cube:
#: 9.5 s at 28k dof, 95 s at 73k dof (thin parts are much faster).
COUNT_MAX_DOF = 60_000
#: Singular values of the fixed rows of the rigid modes below this, relative to the largest, count as zero.
RANK_TOL = 1e-8
#: Quadrature degree for mass properties: exact for straight-sided TET10, 24 points.
MASS_RULE_DEGREE = 6
#: Elements per batch in quadrature loops.
CHUNK_ELEMENTS = 100_000


def _raw_modes(x: np.ndarray, centre: np.ndarray, length: float = 1.0) -> np.ndarray:
    """(3n, 6) translations and rotations (about x, y, z through ``centre``, divided by ``length``)."""
    d = (x - centre) / length
    n = len(x)
    r = np.zeros((3 * n, 6))
    for k in range(3):
        r[k::3, k] = 1.0
    r[1::3, 3], r[2::3, 3] = -d[:, 2], d[:, 1]  # about x: (0, -z, y)
    r[0::3, 4], r[2::3, 4] = d[:, 2], -d[:, 0]  # about y: (z, 0, -x)
    r[0::3, 5], r[1::3, 5] = -d[:, 1], d[:, 0]  # about z: (-y, x, 0)
    return r


def _apply(mass, v: np.ndarray) -> np.ndarray:
    """``mass @ v`` for a matrix, or the diagonal product for a vector of length 3n."""
    if mass is None:
        return v
    if isinstance(mass, np.ndarray) and mass.ndim == 1:
        return mass[:, None] * v
    return np.asarray(mass @ v)


def _orthonormalize(r: np.ndarray, mass) -> np.ndarray:
    """Gram-Schmidt in column order through two Cholesky-QR passes, in the ``mass`` inner product."""
    for _ in range(2):
        g = r.T @ _apply(mass, r)
        g = 0.5 * (g + g.T)
        try:
            lower = la.cholesky(g, lower=True)
        except la.LinAlgError as exc:
            raise InputError(
                "rigid modes are linearly dependent in this inner product",
                hint="the mesh may be degenerate (all nodes on a line) or the mass matrix is not positive definite",
            ) from exc
        r = la.solve_triangular(lower, r.T, lower=True).T
    return r


def rigid_body_modes(mesh: Mesh, *, orthonormal: bool = True, mass=None) -> np.ndarray:
    """Rigid-body modes (3n, 6): translations x, y, z, then rotations about x, y, z through the centroid.

    Without ``mass`` the centre is the mean of the nodes and orthonormal means ``R.T @ R = I``.
    With ``mass`` (a (3n, 3n) matrix, or a vector of length 3n for a lumped mass) the centre is the
    centre of mass and orthonormal means ``R.T @ M @ R = I``. Orthonormalisation keeps the column
    order (Gram-Schmidt), so column 0 is still the x translation. For AMG on a system with the fixed
    dofs removed, pass ``R[free]`` as pyamg's ``B``. The modes span the whole mesh: a mesh of
    several unconnected bodies has 6 rigid modes per body, and only the global six are returned.
    """
    x = mesh.nodes
    n3 = 3 * len(x)
    if mass is not None:
        mass = np.asarray(mass, dtype=np.float64) if not sp.issparse(mass) else mass
        if mass.shape not in ((n3,), (n3, n3)):
            raise InputError(f"mass must be (3n, 3n) or (3n,) with 3n = {n3}, got {mass.shape}")
        t = _raw_modes(x, np.zeros(3))[:, :3]
        mt = _apply(mass, t)
        centre = np.linalg.solve(t.T @ mt, mt.T @ x.ravel())
    else:
        centre = x.mean(axis=0)
    r = _raw_modes(x, centre)
    return _orthonormalize(r, mass) if orthonormal else r


def count_rigid_modes(K, *, tol: float = COUNT_TOL, solver: LinearSolver | None = None,
                      max_dof: int = COUNT_MAX_DOF) -> int:
    """Estimate the null-space dimension of a symmetric positive semi-definite stiffness matrix.

    Scales ``K`` to unit diagonal, factors it with a tiny shift, runs a few steps of block inverse
    iteration and counts Ritz values below ``tol``. Rows with a zero diagonal (unconnected dofs)
    count one each. Works for free matrices, matrices with constrained rows removed, and matrices
    with constrained rows set to the identity or a penalty of any size (every positive diagonal is
    scaled, so the count does not depend on how far apart the diagonal entries are). Deterministic.

    The factorization is SciPy SuperLU, limited to ``max_dof``; pass ``solver`` (any
    ``fea.solvers.base.LinearSolver`` with an exact FP64 factor, e.g. MUMPS or cuDSS) for larger matrices.
    """
    K = sp.csr_matrix(K, dtype=np.float64)
    n = K.shape[0]
    if K.shape != (n, n):
        raise InputError(f"K must be square, got {K.shape}")
    if solver is None and n > max_dof:
        raise NotSupportedError(
            f"count_rigid_modes factors with SuperLU and is limited to {max_dof} dofs (got {n})",
            hint="pass solver= an exact FP64 LinearSolver, or use constrained_rigid_modes(mesh, fixed_dofs)",
        )
    if not np.isfinite(K.data).all():
        raise InputError("K contains NaN or infinity")
    diag = K.diagonal()
    # Each row is judged against its own entries. A cutoff relative to the largest entry of the whole
    # matrix would drop ordinary dofs next to a large penalty and count each of them as a rigid mode.
    row_scale = np.zeros(n)
    filled = np.diff(K.indptr) > 0
    if K.nnz:
        row_scale[filled] = np.maximum.reduceat(np.abs(K.data), K.indptr[:-1][filled])
    if (diag < -NEGATIVE_DIAGONAL_TOL * row_scale).any():
        raise InputError("K has a negative diagonal entry, so it is not positive semi-definite")
    live = diag > 0.0
    n_dead = int(n - live.sum())
    m = int(live.sum())
    if m == 0:
        return n_dead
    s = 1.0 / np.sqrt(diag[live])
    ks = (sp.diags(s) @ K[live][:, live] @ sp.diags(s)).tocsr()
    if m <= 2 * COUNT_BLOCK:
        theta = la.eigvalsh(ks.toarray())
        return int((theta < tol).sum()) + n_dead
    shifted = (ks + COUNT_SHIFT * sp.identity(m)).tocsr()
    if solver is None:
        lu = splu(sp.csc_matrix(shifted), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                  options={"SymmetricMode": True, "Equil": False})
        solve, free = lu.solve, None
    else:
        fact = solver.factorize(shifted, symmetric=True, positive_definite=False)
        if not fact.exact:
            fact.free()
            raise InputError(f"solver '{solver.name}' gave an inexact factor; count_rigid_modes needs exact FP64")
        solve, free = fact.solve, fact.free
    try:
        return _count_by_inverse_iteration(ks, solve, tol) + n_dead
    finally:
        if free is not None:
            free()


def _count_by_inverse_iteration(ks: sp.csr_matrix, solve, tol: float) -> int:
    """Ritz values below ``tol`` after block inverse iteration; grows the block while it fills up."""
    m = ks.shape[0]
    rng = np.random.default_rng(0)
    block = COUNT_BLOCK
    while True:
        x = rng.standard_normal((m, block))
        for _ in range(COUNT_ITERATIONS):
            x, _ = np.linalg.qr(np.asarray(solve(x)).reshape(m, block))
        theta = la.eigvalsh(x.T @ (ks @ x))
        count = int((theta < tol).sum())
        log.debug("count_rigid_modes: n=%d block=%d smallest Ritz values %s", m, block, theta[: count + 2])
        if count < block - 3 or block >= m:
            return count
        block = min(2 * block, m)


def _component_labels(mesh: Mesh) -> tuple[int, np.ndarray, np.ndarray]:
    """Connected components of the element graph: ``(count, label per node, node is in an element)``."""
    n = mesh.n_nodes
    tets = mesh.tets.astype(np.int64)
    graph = sp.coo_matrix(
        (np.ones(tets.shape[0] * 9), (np.repeat(tets[:, 0], 9), tets[:, 1:].ravel())), shape=(n, n)
    )
    count, labels = connected_components(graph, directed=False)
    used = np.zeros(n, dtype=bool)
    used[tets.ravel()] = True
    return count, labels, used


def constrained_rigid_modes(mesh: Mesh, fixed_dofs) -> int:
    """Rigid-body modes left after fixing ``fixed_dofs`` (indices 3 * node + component), from geometry.

    Each connected piece of the mesh has six rigid modes; fixed dofs remove the combinations they
    touch (6 minus the rank of the fixed rows of that piece's modes). Free dofs of nodes that belong
    to no element count one each. Pieces that touch only at a node or along an edge are treated as
    one rigid body, so hinges and ball joints between them are not counted.
    """
    n3 = mesh.n_dof
    fixed = np.unique(np.asarray(fixed_dofs, dtype=np.int64).ravel())
    if fixed.size and (fixed[0] < 0 or fixed[-1] >= n3):
        raise InputError(f"fixed_dofs must lie in [0, {n3})")
    is_fixed = np.zeros(n3, dtype=bool)
    is_fixed[fixed] = True
    _, labels, used = _component_labels(mesh)
    total = int((~is_fixed.reshape(-1, 3)[~used]).sum())
    for comp in np.unique(labels[used]):
        nodes = np.flatnonzero((labels == comp) & used)
        x = mesh.nodes[nodes]
        centre = x.mean(axis=0)
        radius = float(np.sqrt(((x - centre) ** 2).sum(axis=1).mean())) or 1.0
        rows = is_fixed.reshape(-1, 3)[nodes].ravel()
        if not rows.any():
            total += 6
            continue
        r_fixed = _raw_modes(x, centre, radius)[rows]
        upper = np.linalg.qr(r_fixed, mode="r") if r_fixed.shape[0] > 6 else r_fixed
        sv = np.linalg.svd(upper, compute_uv=False)
        total += 6 - int((sv > RANK_TOL * sv[0]).sum())
    return total


def total_mass_and_inertia(
    mesh: Mesh, materials: dict[int, Material], *, rule_degree: int = MASS_RULE_DEGREE
) -> tuple[float, np.ndarray, np.ndarray]:
    """Mass [kg], centre of mass (3,) [m] and inertia tensor about the centre of mass (3, 3) [kg m^2].

    The inertia tensor is ``integral rho (|r|^2 I - r r^T) dV`` with ``r`` measured from the centre
    of mass, in global axes. Exact for straight-sided elements; for curved TET10 the integrand is
    degree 7 and the default rule is degree 6.

    Two quadrature passes: the first finds the centre of mass, the second takes the second moments
    about it, so nothing large is subtracted (a slender body keeps its small axial inertia, and a
    light part far from a heavy one does not swamp it).
    """
    present = mesh.body_ids()
    missing = sorted(set(present.tolist()) - set(materials))
    if missing:
        raise InputError(f"no material for body id(s) {missing}", hint="materials is keyed by body id")
    # density per element, looked up among the bodies that are present (an unused material id costs nothing)
    rho = np.array([materials[int(b)].density for b in present])[np.searchsorted(present, mesh.tet_body)]
    try:
        pts, w = tet_rule_degree(int(rule_degree))
    except ValueError as exc:
        raise InputError(str(exc), code="bad_rule", hint="rule_degree is a polynomial degree from 1 to 6") from exc

    def moments(ref: np.ndarray, *, second: bool) -> tuple[float, np.ndarray, np.ndarray]:
        """Mass, first moments and (optionally) second moments of the mesh about ``ref``."""
        m, s1, s2 = 0.0, np.zeros(3), np.zeros((3, 3))
        for start in range(0, mesh.n_tets, CHUNK_ELEMENTS):
            sl = slice(start, start + CHUNK_ELEMENTS)
            wdet, xq = tet_jacobian_det(mesh.nodes, mesh.tets[sl], pts, w)
            dm = rho[sl][:, None] * wdet
            y = xq - ref
            m += float(dm.sum())
            s1 += np.einsum("eq,eqi->i", dm, y)
            if second:
                s2 += np.einsum("eq,eqi,eqj->ij", dm, y, y)
        return m, s1, s2

    box_centre = 0.5 * np.add(*mesh.bbox())
    m, s1, _ = moments(box_centre, second=False)
    if m <= 0.0:
        raise InputError("the mesh has no mass")
    centre = box_centre + s1 / m  # the centre of mass, to the round-off of the first pass
    m, s1, s2 = moments(centre, second=True)
    offset = s1 / m  # what the first pass missed: tiny, so the parallel-axis term below is a small correction
    second = s2 - m * np.outer(offset, offset)
    # Each diagonal entry is the sum of two second moments. ``trace(second) * I - second`` gives the same
    # in exact arithmetic but subtracts the largest moment from itself, which wipes out a small one.
    inertia = -second
    inertia[0, 0] = second[1, 1] + second[2, 2]
    inertia[1, 1] = second[0, 0] + second[2, 2]
    inertia[2, 2] = second[0, 0] + second[1, 1]
    return m, centre + offset, 0.5 * (inertia + inertia.T)
