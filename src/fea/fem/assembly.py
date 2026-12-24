"""CPU reference assembly of stiffness and mass matrices for TET10 meshes (vectorised NumPy, float64).

Global matrices are SciPy CSR with both triangles stored and sorted indices; structural
dof = 3 * node + component. Element matrices are computed in chunks on a small thread pool and
added to the CSR values in element order, so the result is exactly symmetric and, for a given
``CHUNK_ELEMENTS``, the same bit for bit whatever the thread count. Another chunk size can change
the last bits (NumPy and BLAS pick their summation order per batch).

Integration rules.

* Stiffness: ``rule_points=4`` is the rule CalculiX uses for C3D10. It is exact for straight-sided
  elements (the integrand is then quadratic). On elements with curved edges no rule is exact: the
  integrand ``B^T D B det J`` is a ratio of polynomials. What a rule can still do there is pass the
  patch test, whose constant-stress nodal force ``B^T sigma det J`` is a cubic polynomial: the
  4-point rule (degree 2) fails it by a small amount that grows with the edge curvature, and 14
  points or more (degree 4 and up) pass it.
* Mass: CalculiX integrates the C3D10 mass matrix with the same four points (read in its source,
  and confirmed by a same-mesh frequency run), which under-integrates it. The default here is the
  15-point rule, exact for a straight-sided element. Pass ``rule_points=4`` to ``assemble_mass``
  for same-mesh parity with CalculiX frequencies.
"""

from __future__ import annotations

import logging
import os
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from fea.core.errors import InputError, MeshError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.fem.elasticity import STRAIN_OPERATOR, d_matrix
from fea.fem.elemgeom import tet_geometry, tet_jacobian_det
from fea.fem.shape import MASS_RULE_POINTS, STIFFNESS_RULE_POINTS, tet10_shape, tet_rule

log = logging.getLogger(__name__)

# The default rule sizes STIFFNESS_RULE_POINTS (4, the CalculiX C3D10 rule) and MASS_RULE_POINTS
# (15, exact for straight-sided elements; 4 reproduces CalculiX) live in ``fea.fem.shape``.
#: Elements per chunk. One chunk of 30x30 matrices with its CSR positions takes about 60 MB.
CHUNK_ELEMENTS = 4096
#: Worker threads that compute element matrices. Measured: more than about 4 does not help. The
#: per-element BLAS calls (one symmetric rank update per element) appear to queue inside OpenBLAS,
#: and the adds into the CSR values run on one thread.
ASSEMBLY_THREADS = 4
#: Finished chunks allowed to wait for the adding thread, beyond one per worker. Bounds memory.
QUEUE_EXTRA_CHUNKS = 2
#: Elements looked up at a time while building the element-to-CSR map.
PATTERN_CHUNK_ELEMENTS = 100_000

_INT32_MAX = np.iinfo(np.int32).max
# Packed upper triangle of a 10x10 block: _TRI_A, _TRI_B list the 55 pairs, _TRI_OF[a, b] finds one.
_TRI_A, _TRI_B = np.triu_indices(10)
_TRI_OF = np.zeros((10, 10), dtype=np.int64)
_TRI_OF[_TRI_A, _TRI_B] = np.arange(55)
_TRI_OF[_TRI_B, _TRI_A] = np.arange(55)


# ------------------------------------------------------------------ pattern
@dataclass(frozen=True, eq=False)
class Pattern:
    """Sparsity of a nodal matrix on a mesh, and where each element-matrix entry goes in it."""

    n_nodes: int
    dofs_per_node: int
    indptr: np.ndarray  # (n_dof + 1,) CSR row pointers
    indices: np.ndarray  # (nnz,) CSR column indices, sorted within each row
    #: (n_tets, 10, 10) CSR position of (first dof of local node a, first dof of local node b).
    entry: np.ndarray
    #: (n_tets, 10) the connectivity this pattern was built from: a private read-only copy, so a
    #: later in-place change of ``mesh.tets`` cannot make ``entry`` point at the wrong places unnoticed.
    tets: np.ndarray

    @property
    def n_dof(self) -> int:
        return self.n_nodes * self.dofs_per_node

    @property
    def nnz(self) -> int:
        return int(self.indices.shape[0])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n_dof, self.n_dof)

    def slots(self, elements: slice | np.ndarray) -> np.ndarray:
        """CSR positions (ne, 10 d, 10 d) of the element-matrix entries of the given elements."""
        d = self.dofs_per_node
        entry = self.entry[elements].astype(np.intp)  # (ne, 10, 10)
        if d == 1:
            return entry
        conn = self.tets[elements].astype(np.intp)  # before the arithmetic: d * node must not wrap in a narrow type
        # every dof row of a node has the same length; the next component's row starts that much later
        stride = (self.indptr[d * conn + 1] - self.indptr[d * conn]).astype(np.intp)  # (ne, 10)
        comp = np.arange(d, dtype=np.intp)
        cols = np.repeat(entry, d, axis=2)  # (ne, 10, 10 d): the first dof row of local node a
        cols += np.tile(comp, 10)
        out = np.repeat(cols, d, axis=1)  # (ne, 10 d, 10 d): one copy per component row
        out += (stride[:, :, None] * comp).reshape(len(entry), 10 * d, 1)
        return out

    def matrix(self, data: np.ndarray, *, copy_structure: bool = True) -> sp.csr_matrix:
        """Wrap CSR values (nnz,) in a SciPy matrix on this pattern.

        The values are used as they are, in their own dtype (the assemblies in this module pass
        float64). The index arrays are copied by default, so an in-place change to the matrix (for
        example ``eliminate_zeros``) cannot damage the pattern.
        """
        data = np.asarray(data)
        if data.shape != (self.nnz,):
            raise InputError(f"expected {self.nnz} values, got an array of shape {data.shape}", code="pattern_mismatch")
        indices = self.indices.copy() if copy_structure else self.indices
        indptr = self.indptr.copy() if copy_structure else self.indptr
        A = sp.csr_matrix((data, indices, indptr), shape=self.shape, copy=False)
        A.has_sorted_indices = True
        A.has_canonical_format = True
        return A

    def matches(self, mesh: Mesh) -> bool:
        """True when this pattern was built for the connectivity of ``mesh``."""
        if self.n_nodes != mesh.n_nodes or self.tets.shape != mesh.tets.shape:
            return False
        return bool(np.array_equal(self.tets, mesh.tets))


def csr_pattern(mesh: Mesh, dofs_per_node: int = 3) -> Pattern:
    """Find the CSR sparsity of a nodal matrix on ``mesh`` and the element-to-CSR map.

    Build it once per connectivity; assembling again with new coordinates or materials then
    needs no sorting. ``dofs_per_node`` is 3 for structural matrices and 1 for thermal ones.
    """
    d = int(dofs_per_node)
    if d < 1:
        raise InputError("dofs_per_node must be at least 1", code="bad_dofs_per_node")
    n, ne, tets = mesh.n_nodes, mesh.n_tets, mesh.tets
    if ne and (tets.min() < 0 or tets.max() >= n):
        raise MeshError("tets reference nodes that do not exist")
    t0 = time.perf_counter()

    # Node graph: two nodes are coupled when they share an element (incidence times its transpose).
    # The int32 counts cannot cancel, so no coupling is dropped.
    element_of = np.repeat(np.arange(ne, dtype=np.int32), 10)
    incidence = sp.csr_matrix((np.ones(tets.size, dtype=np.int32), (tets.ravel(), element_of)), shape=(n, ne))
    graph = sp.csr_matrix(incidence @ incidence.T)
    graph.sort_indices()
    node_ptr, node_idx = graph.indptr, graph.indices
    blocks = int(node_idx.shape[0])
    nnz = blocks * d * d
    slot_dtype = np.int32 if nnz <= _INT32_MAX else np.int64

    # Position of every element node pair in the node graph: one row-local binary search per pair.
    # Positions are stored 1-based so a pair that is missing (it cannot be) shows up as zero.
    lookup = sp.csr_matrix((np.arange(1, blocks + 1, dtype=slot_dtype), node_idx, node_ptr), shape=(n, n))
    entry = np.empty((ne, 10, 10), dtype=slot_dtype)
    for lo in range(0, ne, PATTERN_CHUNK_ELEMENTS):
        conn = tets[lo : lo + PATTERN_CHUNK_ELEMENTS]
        rows = np.repeat(conn, 10, axis=1).ravel()
        cols = np.tile(conn, (1, 10)).ravel()
        found = np.asarray(lookup[rows, cols]).ravel()
        if found.size and found.min() < 1:
            raise MeshError("internal error: an element node pair is missing from the sparsity pattern")
        block = found.astype(np.int64) - 1
        # scalar position of (dof 0 of node a, dof 0 of node b); see Pattern.slots for the other dofs
        entry[lo : lo + len(conn)] = (d * block + (d * d - d) * node_ptr[rows].astype(np.int64)).reshape(-1, 10, 10)

    if d == 1:
        indptr, indices = node_ptr, node_idx
    else:
        # every node pair becomes a dense d x d block; SciPy's BSR-to-CSR conversion lays the rows out
        ones = np.ones((blocks, d, d), dtype=np.int8)
        scalar = sp.bsr_matrix((ones, node_idx, node_ptr), shape=(d * n, d * n)).tocsr()
        indptr, indices = scalar.indptr, scalar.indices
    log.debug("csr_pattern: %d elements, %d dof, %d nonzeros in %.2f s", ne, d * n, nnz, time.perf_counter() - t0)
    snapshot = tets.copy()  # 40 bytes per element, a tenth of ``entry``
    snapshot.flags.writeable = False
    return Pattern(n_nodes=n, dofs_per_node=d, indptr=indptr, indices=indices, entry=entry, tets=snapshot)


# ----------------------------------------------------------------- chunking
def _thread_count(threads: int | None) -> int:
    wanted = ASSEMBLY_THREADS if threads is None else int(threads)
    return max(1, min(wanted, os.cpu_count() or 1))


def _in_order(
    n_elements: int,
    work: Callable[[slice], Any],
    consume: Callable[[Any], None],
    *,
    threads: int | None,
    chunk_elements: int | None,
) -> None:
    """Run ``work`` on element chunks in worker threads; hand results to ``consume`` in element order.

    At most ``threads + QUEUE_EXTRA_CHUNKS`` chunks exist at a time, which bounds memory.
    """
    chunk = CHUNK_ELEMENTS if chunk_elements is None else max(1, int(chunk_elements))
    slices = [slice(lo, min(lo + chunk, n_elements)) for lo in range(0, n_elements, chunk)]
    workers = min(_thread_count(threads), len(slices))
    if workers <= 1:
        for sl in slices:
            consume(work(sl))
        return
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fea-assembly")
    pending: deque = deque()
    try:
        for sl in slices:
            pending.append(pool.submit(work, sl))
            if len(pending) >= workers + QUEUE_EXTRA_CHUNKS:
                consume(pending.popleft().result())
        while pending:
            consume(pending.popleft().result())
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def assemble_on_pattern(
    pattern: Pattern,
    element_matrices: Callable[[slice], np.ndarray],
    *,
    threads: int | None = None,
    chunk_elements: int | None = None,
) -> np.ndarray:
    """Sum element matrices into CSR values (nnz,) on ``pattern``.

    ``element_matrices(slice)`` returns the matrices (ne, 10 d, 10 d) of that slice of elements,
    with element dofs ordered ``d * local_node + component``. Wrap the result with ``pattern.matrix``.
    """
    data = np.zeros(pattern.nnz)
    size = 10 * pattern.dofs_per_node

    def work(sl: slice) -> tuple[np.ndarray, np.ndarray]:
        ke = np.ascontiguousarray(element_matrices(sl), dtype=np.float64)
        if ke.shape != (sl.stop - sl.start, size, size):
            raise InputError(
                f"element matrices have shape {ke.shape}, expected {(sl.stop - sl.start, size, size)}", code="pattern_mismatch"
            )
        return pattern.slots(sl).ravel(), ke.ravel()

    def consume(result: tuple[np.ndarray, np.ndarray]) -> None:
        np.add.at(data, result[0], result[1])

    _in_order(pattern.entry.shape[0], work, consume, threads=threads, chunk_elements=chunk_elements)
    return data


# ------------------------------------------------------------------ helpers
def _rule(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    try:
        return tet_rule(int(n_points))
    except ValueError as exc:
        raise InputError(str(exc), code="bad_rule", hint="use 4 (the CalculiX rule), 14, 15 or 24 points") from exc


def _select(mesh: Mesh, tets: Any) -> slice | np.ndarray:
    """Normalise an element selection: None (all), a slice, indices or a boolean mask."""
    if tets is None:
        return slice(None)
    if isinstance(tets, slice):
        return tets
    idx = np.atleast_1d(np.asarray(tets))
    if idx.dtype == bool:
        if idx.shape != (mesh.n_tets,):
            raise InputError("a boolean element mask must have one entry per tetrahedron", code="bad_selection")
        return np.flatnonzero(idx)
    if idx.size and (idx.min() < -mesh.n_tets or idx.max() >= mesh.n_tets):
        raise InputError("element indices are out of range", code="bad_selection")
    return idx.astype(np.intp)


def _require_materials(materials: dict[int, Material], bodies: np.ndarray) -> list[int]:
    """Body ids present in ``bodies``; raises when one has no material."""
    present = [int(b) for b in np.unique(bodies)]
    missing = [b for b in present if b not in materials]
    if missing:
        raise InputError(
            f"no material was given for body id(s) {missing}",
            code="missing_material",
            hint="pass materials as {body_id: Material} with an entry for every id in mesh.tet_body",
        )
    return present


def _use_pattern(mesh: Mesh, pattern: Pattern | None, dofs_per_node: int) -> tuple[Pattern, bool]:
    """The pattern to assemble on, and whether it was built here (then its arrays can be handed over)."""
    if pattern is None:
        return csr_pattern(mesh, dofs_per_node), True
    if pattern.dofs_per_node != dofs_per_node:
        raise InputError(
            f"this matrix needs a pattern with dofs_per_node={dofs_per_node}, got {pattern.dofs_per_node}",
            code="pattern_mismatch",
        )
    if not pattern.matches(mesh):
        raise InputError(
            "the pattern was built for a different mesh connectivity", code="pattern_mismatch", hint="call csr_pattern(mesh) again"
        )
    return pattern, False


# ---------------------------------------------------------------- stiffness
def _stiffness_factor(material: Material) -> np.ndarray:
    """(3, 18) factor F with F[m, 6 i + k] = sum_l L[l, k] S[l, i, m], where D = L L^T.

    ``dN_dx @ F`` is then ``L^T B`` laid out per node and component, so K = sum_q w (L^T B)^T (L^T B).
    """
    L = np.linalg.cholesky(d_matrix(material))
    T = np.tensordot(L.T, STRAIN_OPERATOR, axes=1)  # (k, i, m)
    return np.ascontiguousarray(T.transpose(2, 1, 0).reshape(3, 18))


def _stiffness_blocks(
    nodes: np.ndarray, conn: np.ndarray, bodies: np.ndarray, factors: dict[int, np.ndarray], pts: np.ndarray, w: np.ndarray
) -> np.ndarray:
    """Element stiffness (ne, 30, 30) = sum over quadrature points of w det(J) B^T D B."""
    dN_dx, wdet, _ = tet_geometry(nodes, conn, pts, w)
    ne, nq = wdet.shape
    G = dN_dx * np.sqrt(wdet)[:, :, None, None]  # (ne, nq, 10, 3)
    first = int(bodies[0]) if ne else 0
    if ne == 0 or bool((bodies == first).all()):
        C = G @ factors[first] if ne else np.zeros((0, nq, 10, 18))
    else:
        C = np.empty((ne, nq, 10, 18))
        for body in np.unique(bodies):
            sel = bodies == body
            C[sel] = G[sel] @ factors[int(body)]
    # C[e, q, a, (i, k)] -> rows (a, i), columns (q, k); then K = C C^T, which NumPy forms with one
    # symmetric rank update per element, so every element matrix is exactly symmetric.
    C = C.reshape(ne, nq, 10, 3, 6).transpose(0, 2, 3, 1, 4).reshape(ne, 30, nq * 6)
    return C @ C.transpose(0, 2, 1)


def element_stiffness(
    mesh: Mesh,
    materials: dict[int, Material],
    *,
    rule_points: int = STIFFNESS_RULE_POINTS,
    tets: Any = None,
) -> np.ndarray:
    """Element stiffness matrices (ne, 30, 30) in N/m, for every element or for the selection ``tets``.

    Element dof order is ``3 * local_node + component``. ``tets`` may be a slice, indices or a mask.
    The default rule is 4 points (``fea.fem.shape.STIFFNESS_RULE_POINTS``, the CalculiX C3D10 rule).
    """
    sel = _select(mesh, tets)
    conn, bodies = mesh.tets[sel], mesh.tet_body[sel]
    factors = {b: _stiffness_factor(materials[b]) for b in _require_materials(materials, bodies)}
    pts, w = _rule(rule_points)
    out = np.empty((len(conn), 30, 30))
    for lo in range(0, len(conn), CHUNK_ELEMENTS):
        hi = lo + CHUNK_ELEMENTS
        out[lo:hi] = _stiffness_blocks(mesh.nodes, conn[lo:hi], bodies[lo:hi], factors, pts, w)
    return out


def assemble_stiffness(
    mesh: Mesh,
    materials: dict[int, Material],
    *,
    rule_points: int = STIFFNESS_RULE_POINTS,
    pattern: Pattern | None = None,
    threads: int | None = None,
) -> sp.csr_matrix:
    """Global stiffness matrix (3 n, 3 n) in N/m: CSR, both triangles, sorted, exactly symmetric.

    The default rule is 4 points (``fea.fem.shape.STIFFNESS_RULE_POINTS``, the CalculiX C3D10 rule).
    A load vector that this stiffness must balance exactly, such as the thermal-strain load, has to be
    integrated with the same rule; on curved elements another rule leaves a spurious stress.
    Pass a ``pattern`` from ``csr_pattern(mesh, 3)`` to skip the sparsity analysis on a repeat run.
    """
    factors = {b: _stiffness_factor(materials[b]) for b in _require_materials(materials, mesh.tet_body)}
    pts, w = _rule(rule_points)
    pattern, own = _use_pattern(mesh, pattern, 3)
    nodes, conn, bodies = mesh.nodes, mesh.tets, mesh.tet_body
    t0 = time.perf_counter()
    data = assemble_on_pattern(
        pattern, lambda sl: _stiffness_blocks(nodes, conn[sl], bodies[sl], factors, pts, w), threads=threads
    )
    log.debug("assemble_stiffness: %d elements in %.2f s", mesh.n_tets, time.perf_counter() - t0)
    return pattern.matrix(data, copy_structure=not own)


# --------------------------------------------------------------------- mass
def _densities(mesh: Mesh, materials: dict[int, Material], bodies: np.ndarray) -> np.ndarray:
    """Density of every element in ``bodies`` (kg/m^3)."""
    rho = np.empty(len(bodies))
    for body in _require_materials(materials, bodies):
        rho[bodies == body] = materials[body].density
    return rho


def _mass_blocks(nodes: np.ndarray, conn: np.ndarray, rho: np.ndarray, pts: np.ndarray, w: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Element mass per node pair in packed upper-triangle form (ne, 55): rho * integral of N_a N_b."""
    wdet, _ = tet_jacobian_det(nodes, conn, pts, w)
    return (rho[:, None] * wdet) @ pairs


def _lumped_blocks(nodes: np.ndarray, conn: np.ndarray, rho: np.ndarray, pts: np.ndarray, w: np.ndarray, squares: np.ndarray) -> np.ndarray:
    """HRZ-lumped element masses (ne, 10): the consistent diagonal scaled to carry the element mass."""
    wdet, _ = tet_jacobian_det(nodes, conn, pts, w)
    diagonal = wdet @ squares  # (ne, 10) = integral of N_a^2
    # The density is uniform in an element, so it cancels in the HRZ ratio and multiplies the result
    # (as in the GPU kernel). Taking the ratio of two density-weighted sums would be 0/0 for a massless body.
    return diagonal * (rho * wdet.sum(axis=1) / diagonal.sum(axis=1))[:, None]


def _shape_pairs(pts: np.ndarray) -> np.ndarray:
    """N_a N_b at the quadrature points for the 55 pairs a <= b: (nq, 55)."""
    N = tet10_shape(pts)
    return np.ascontiguousarray(N[:, _TRI_A] * N[:, _TRI_B])


def element_mass(
    mesh: Mesh,
    materials: dict[int, Material],
    *,
    lumped: bool = False,
    rule_points: int = MASS_RULE_POINTS,
    tets: Any = None,
) -> np.ndarray:
    """Element mass per node pair, in kg: consistent (ne, 10, 10), or HRZ-lumped (ne, 10).

    The same numbers apply to each of x, y and z; the 30x30 element mass is this block times I3.
    """
    sel = _select(mesh, tets)
    conn = mesh.tets[sel]
    rho = _densities(mesh, materials, mesh.tet_body[sel])
    pts, w = _rule(rule_points)
    if lumped:
        squares = np.ascontiguousarray(tet10_shape(pts) ** 2)
        out = np.empty((len(conn), 10))
        for lo in range(0, len(conn), CHUNK_ELEMENTS):
            hi = lo + CHUNK_ELEMENTS
            out[lo:hi] = _lumped_blocks(mesh.nodes, conn[lo:hi], rho[lo:hi], pts, w, squares)
        return out
    pairs = _shape_pairs(pts)
    out = np.empty((len(conn), 10, 10))
    for lo in range(0, len(conn), CHUNK_ELEMENTS):
        hi = lo + CHUNK_ELEMENTS
        out[lo:hi] = _mass_blocks(mesh.nodes, conn[lo:hi], rho[lo:hi], pts, w, pairs)[:, _TRI_OF]
    return out


def _one_block_per_component(pattern: Pattern, values: np.ndarray, d: int = 3) -> sp.csr_matrix:
    """Turn a nodal matrix (n, n) into (d n, d n) acting on each component alone, without stored zeros."""
    n = pattern.n_nodes
    node_ptr, node_idx = pattern.indptr, pattern.indices
    count = np.diff(node_ptr)  # entries per node row; each of its d dof rows gets one copy
    nnz = d * int(node_idx.shape[0])
    idx_dtype = np.int32 if max(nnz, d * n) <= _INT32_MAX else np.int64
    indptr = np.zeros(d * n + 1, dtype=idx_dtype)
    np.cumsum(np.repeat(count, d), out=indptr[1:])
    indices = np.empty(nnz, dtype=idx_dtype)
    data = np.empty(nnz)
    # entry t of node row I goes to t + (d - 1) * node_ptr[I] for component 0, one row length later for the next
    target = np.arange(node_idx.shape[0], dtype=idx_dtype) + np.repeat((d - 1) * node_ptr[:-1].astype(idx_dtype), count)
    row_length = np.repeat(count.astype(idx_dtype), count)
    column = d * node_idx.astype(idx_dtype)
    for _ in range(d):
        indices[target] = column
        data[target] = values
        target += row_length
        column += 1
    A = sp.csr_matrix((data, indices, indptr), shape=(d * n, d * n), copy=False)
    A.has_sorted_indices = True
    A.has_canonical_format = True
    return A


def assemble_mass(
    mesh: Mesh,
    materials: dict[int, Material],
    *,
    lumped: bool = False,
    rule_points: int = MASS_RULE_POINTS,
    pattern: Pattern | None = None,
    threads: int | None = None,
) -> sp.csr_matrix:
    """Global mass matrix (3 n, 3 n) in kg: consistent, or diagonal HRZ-lumped with ``lumped=True``.

    The consistent matrix couples a component only with itself, so it stores a third of the
    stiffness pattern. ``pattern`` is an optional ``csr_pattern(mesh, 1)`` for repeat runs.
    """
    rho = _densities(mesh, materials, mesh.tet_body)
    pts, w = _rule(rule_points)
    nodes, conn, n = mesh.nodes, mesh.tets, mesh.n_nodes
    t0 = time.perf_counter()
    if lumped:
        squares = np.ascontiguousarray(tet10_shape(pts) ** 2)
        nodal = np.zeros(n)

        def add(result: tuple[np.ndarray, np.ndarray]) -> None:
            np.add.at(nodal, result[0], result[1])

        _in_order(
            mesh.n_tets,
            lambda sl: (conn[sl].ravel().astype(np.intp), _lumped_blocks(nodes, conn[sl], rho[sl], pts, w, squares).ravel()),
            add,
            threads=threads,
            chunk_elements=None,
        )
        idx_dtype = np.int32 if 3 * n <= _INT32_MAX else np.int64
        M = sp.csr_matrix((np.repeat(nodal, 3), np.arange(3 * n, dtype=idx_dtype), np.arange(3 * n + 1, dtype=idx_dtype)), shape=(3 * n, 3 * n))
        M.has_sorted_indices = True
        M.has_canonical_format = True
    else:
        pairs = _shape_pairs(pts)
        pattern, _ = _use_pattern(mesh, pattern, 1)
        values = assemble_on_pattern(
            pattern, lambda sl: _mass_blocks(nodes, conn[sl], rho[sl], pts, w, pairs)[:, _TRI_OF], threads=threads
        )
        M = _one_block_per_component(pattern, values)
    log.debug("assemble_mass: %d elements in %.2f s (lumped=%s)", mesh.n_tets, time.perf_counter() - t0, lumped)
    return M
