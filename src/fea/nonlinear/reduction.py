"""The unknowns of the Newton solve: the free degrees of freedom, or fewer of them when meshes are tied.

The driver holds single degrees of freedom (the fixed set) and iterates on the others (the free set), all in
its own nodal axes (``fea.nonlinear.frame``). A tie between separate meshes (``fea.fem.ties``) makes some free
degrees of freedom follow others. With ``k`` the kept free degrees of freedom, ``d`` the dependent ones and
``c`` the held ones, the composed map of ``fea.fem.mpc`` says, in the driver's axes,

    u_d = C u_k + C_c u_c + offset = C u_k + lam c0,

because the held values and the offsets grow with the load factor ``lam``: ``c0 = C_c u_c(1) + offset``. When the held
values have a history of their own (``fea.nonlinear.history``), ``C_c u_c(lam)`` takes the place of ``lam c0``. The
unknowns are ``q = u_k``, and on the free set

    u_free = Tc q + e,      Tc = [I; C],      e = [0; lam c0].

One Newton step from a state ``u`` to the load factor ``lam`` moves the held degrees of freedom by ``duc`` and
the unknowns by ``dq``. The dependent ones go to their place for the new state, so with
``e = [0; C u_k + lam c0 - u_d]`` (what they are short of it now; zero once the state meets the tie at ``lam``)

    du_free = Tc dq + e,
    (Tc^T K_ff Tc) dq = Tc^T (-r_free - K_fc duc - K_ff e).

``r`` is the out-of-balance force. Equilibrium is ``Tc^T r_free = 0``: the residual at a dependent degree of
freedom is the force of the tie, and it is not zero. So the residual norm, the force scale and the load
stiffness outside the matrix are all taken through ``restrict`` (``Tc^T v``), and the increments of the state
through ``expand`` (``Tc dq``). The tie forces of dependents whose masters are held belong to the supports:

    reaction_c = r_c + C_c^T r_d.

``Reduction`` is the case without a tie: ``restrict`` and ``expand`` return their argument, so a run without
a tie computes exactly what it did before this module existed. ``TieReduction`` holds ``C``, ``c0`` and
``C_c`` and builds the reduced tangent

    Tc^T K_ff Tc = K_kk + K_kd C + C^T K_dk + C^T K_dd C

from four gathers of the tangent blocks and three small products on the rows and columns of the dependent
degrees of freedom. The result is written into one sparsity pattern, fixed once from the same products with
every value set to 1 (no entry can cancel there). Entries that a later tangent does not fill stay as stored
zeros, so every tangent of a run has the same pattern and the linear solver analyses it once.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import scipy.sparse as sp

from fea.core.errors import InputError, NotSupportedError
from fea.nonlinear.assembly import SubPattern, TangentPattern

#: Stored entries a reduced tangent may have: 32-bit indices, which the linear solvers take, address fewer than 2^31.
MAX_PATTERN_ENTRIES = 2**31 - 1
#: The rows of the composed map at the kept unknowns must be those of the identity to this (largest entry off).
KEPT_ROWS_TOL = 1.0e-10
#: The shift of a tie must be that of its prescribed displacements to this share of them when a load history moves these.
OFFSET_TOL = 1.0e-12
#: Why the tangent of a tied run is put together on the host.
HOST_TANGENT_NOTE = ("with a tie the tangent is reduced to its unknowns on the host (four gathers and three small sparse "
                     "products per tangent), also when the elements are evaluated on the GPU")

__all__ = ["HOST_TANGENT_NOTE", "MAX_PATTERN_ENTRIES", "Reduction", "TieReduction", "make_reduction"]


class Reduction:
    """No tie: the unknowns are the free degrees of freedom themselves."""

    #: Whether some free degrees of freedom follow others (``TieReduction``).
    tied = False

    def __init__(self, free: Any = (), fixed: Any = ()):
        self.free = np.asarray(free, dtype=np.int64).reshape(-1)  # free degrees of freedom (sorted), in the driver's axes
        self.fixed = np.asarray(fixed, dtype=np.int64).reshape(-1)  # held degrees of freedom (sorted)
        self.n_free = int(self.free.size)

    @property
    def n_unknowns(self) -> int:
        """Unknowns of the linear solve."""
        return self.n_free

    @property
    def moved_masters(self) -> bool:
        """Whether a prescribed displacement or an offset moves the dependent degrees of freedom with the load factor."""
        return False

    def restrict(self, v: np.ndarray) -> np.ndarray:
        """``Tc^T v``: a force on the free degrees of freedom, (n_free,) or (n_free, m), as the unknowns feel it."""
        return v

    def expand(self, q: np.ndarray) -> np.ndarray:
        """``Tc q``: the move of the free degrees of freedom, (n_free,) or (n_free, m), for a move of the unknowns."""
        return q

    def held_shift(self, u: np.ndarray, lam: float, held: np.ndarray | None = None) -> np.ndarray | None:
        """What the dependent degrees of freedom of the state ``u`` (n_dof,) are short of their place at load factor
        ``lam``, on the free set; ``None`` when nothing follows. ``held`` (n_fixed,) are the displacements of the held
        degrees of freedom there when they have a history of their own; without it they are ``lam`` times those of load factor 1."""
        return None

    def support_force(self, v: np.ndarray) -> np.ndarray:
        """The share of a force ``v`` (n_dof,) that the held degrees of freedom carry, (n_fixed,)."""
        return v[self.fixed]

    def summary(self, moved_masters: bool | None = None) -> dict[str, Any]:
        """What the run's summary says about the reduction (nothing without a tie). ``moved_masters`` is what a run with a
        load history found over its corners; without it the property of that name counts."""
        return {}


class TieReduction(Reduction):
    """Free degrees of freedom that follow others: ``u_free = Tc q + e`` (see the module text).

    ``kept`` and ``dependent`` are positions in ``free`` (sorted, together all of it). ``weights`` is ``C``
    (n_dependent, n_kept), ``shift`` is ``c0`` (n_dependent,) and ``held_weights`` is ``C_c``
    (n_dependent, n_fixed). ``bind`` must be called with the tangent pattern before ``tangent`` and
    ``shift_force``.
    """

    tied = True

    def __init__(self, free: np.ndarray, fixed: np.ndarray, kept: np.ndarray, dependent: np.ndarray, weights: Any,
                 shift: np.ndarray, held_weights: Any):
        super().__init__(free, fixed)
        self.kept = np.asarray(kept, dtype=np.int64)
        self.dependent = np.asarray(dependent, dtype=np.int64)
        n_k, n_d = int(self.kept.size), int(self.dependent.size)
        both = np.concatenate([self.kept, self.dependent])
        if both.size != self.n_free or not np.array_equal(np.sort(both), np.arange(self.n_free)):
            raise InputError("the kept and the dependent degrees of freedom of a tie must together be the free ones, each once",
                             code="bad_reduction")
        if np.any(np.diff(self.kept) < 0) or np.any(np.diff(self.dependent) < 0):
            raise InputError("the kept and the dependent degrees of freedom of a tie must be sorted", code="bad_reduction")
        self.weights = _canonical(weights, (n_d, n_k))
        self.held_weights = _canonical(held_weights, (n_d, int(self.fixed.size)))
        self.shift = np.asarray(shift, dtype=np.float64).reshape(-1)
        if self.shift.shape != (n_d,) or not np.isfinite(self.shift).all():
            raise InputError(f"the shift of a tie must hold {n_d} finite values", code="bad_reduction")
        self._weights_t = sp.csr_array(self.weights.T)
        self._held_t = sp.csr_array(self.held_weights.T)
        self.kept_dofs = self.free[self.kept]  # the same sets as degrees of freedom of the mesh, in the driver's axes
        self.dependent_dofs = self.free[self.dependent]
        self._bound = False
        self.tangent_seconds = 0.0  # time spent in ``tangent``
        self.tangent_builds = 0

    # ------------------------------------------------------------------ from the composed map
    @classmethod
    def from_supports(cls, supports: Any) -> TieReduction:
        """The reduction of a composed map that ``fea.nonlinear.frame.supports_from_constraints`` accepted.

        ``supports.tied`` is the ``fea.fem.mpc.TiedConstraints``, ``supports.unknowns`` the degree of freedom of the
        driver behind each column of the map of its supports, and ``supports.frame`` the local axes. The unknowns
        of the reduction are the kept degrees of freedom in rising order, which is the order of the columns of the
        composed map whenever the columns of the supports are in rising order (as ``build_constraints`` makes them).
        """
        tied = supports.tied
        if tied is None or supports.unknowns is None:
            raise InputError("these supports hold no tie", code="bad_reduction",
                             hint="a tie reduction is made from a map that fea.fem.ties.build_tied_constraints built")
        n = int(tied.n_dof)
        fixed = np.asarray(supports.fixed, dtype=np.int64)
        mask = np.ones(n, dtype=bool)
        mask[fixed] = False
        free = np.flatnonzero(mask)
        F = sp.csc_array(tied.supports.T, dtype=np.float64)
        unknowns = np.asarray(supports.unknowns, dtype=np.int64)
        n_cols = int(F.shape[1])
        if unknowns.shape != (n_cols,) or not np.array_equal(np.sort(unknowns), free):
            raise InputError("the columns of the supports' map are not the free degrees of freedom of the driver",
                             code="bad_reduction")
        # the columns that the relation takes lie wholly on dependent degrees of freedom (fea.fem.mpc._split)
        on_dependent = np.zeros(n, dtype=bool)
        on_dependent[np.asarray(tied.relation.dependent, dtype=np.int64)] = True
        column = np.repeat(np.arange(n_cols), np.diff(F.indptr))
        taken = np.bincount(column[(F.data != 0.0) & on_dependent[F.indices]], minlength=n_cols) > 0
        d_cols, k_cols = np.flatnonzero(taken), np.flatnonzero(~taken)  # the second in the order of the columns of tied.T
        if k_cols.size != tied.T.shape[1] or d_cols.size != tied.F_d.shape[1]:
            raise _not_the_built_map("the composed map does not fit its supports and its relation")
        # rows and columns in rising order of the driver's degrees of freedom
        by_dof = np.argsort(unknowns[k_cols], kind="stable")
        k_cols, d_cols = k_cols[by_dof], d_cols[np.argsort(unknowns[d_cols], kind="stable")]
        # the map in the driver's axes: row j is what the free direction of column j of F does
        local = sp.csr_array(sp.csc_array(F.T @ sp.csc_array(tied.T, dtype=np.float64))[:, by_dof])
        own = sp.csr_array(local[k_cols] - sp.eye_array(k_cols.size, format="csr"))
        if own.nnz and float(np.abs(own.data).max()) > KEPT_ROWS_TOL:
            raise _not_the_built_map("the composed map moves a kept unknown with another one")
        along = F.T @ np.asarray(tied.u0, dtype=np.float64)
        held = sp.csr_array(F.T @ (sp.csr_array(tied.B, dtype=np.float64) @ _held_axes(supports.frame, fixed, n)))
        position = np.searchsorted(free, unknowns)
        return cls(free, fixed, position[k_cols], position[d_cols], sp.csr_array(local[d_cols]), along[d_cols], held[d_cols])

    # ------------------------------------------------------------------ vectors
    @property
    def n_unknowns(self) -> int:
        return int(self.kept.size)

    @property
    def n_dependent(self) -> int:
        """Free degrees of freedom that follow others."""
        return int(self.dependent.size)

    @property
    def moved_masters(self) -> bool:
        return bool(self.shift.any())

    @property
    def matrix(self) -> sp.csr_array:
        """``Tc`` (n_free, n_unknowns): the identity on the kept rows, ``C`` on the dependent rows."""
        n_k = self.n_unknowns
        weights = self.weights.tocoo()
        rows = np.concatenate([self.kept, self.dependent[weights.row]])
        cols = np.concatenate([np.arange(n_k), weights.col])
        out = sp.csr_array((np.concatenate([np.ones(n_k), weights.data]), (rows, cols)), shape=(self.n_free, n_k))
        out.sort_indices()
        return out

    def restrict(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float64)
        if v.shape[0] != self.n_free:
            raise InputError(f"expected {self.n_free} values on the free degrees of freedom, got {v.shape[0]}", code="bad_vector")
        return v[self.kept] + self._weights_t @ v[self.dependent]

    def expand(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        if q.shape[0] != self.n_unknowns:
            raise InputError(f"expected {self.n_unknowns} unknowns, got {q.shape[0]}", code="bad_vector")
        out = np.empty((self.n_free, *q.shape[1:]))
        out[self.kept] = q
        out[self.dependent] = self.weights @ q
        return out

    def held_shift(self, u: np.ndarray, lam: float, held: np.ndarray | None = None) -> np.ndarray:
        shift = lam * self.shift if held is None else self.held_weights @ held
        out = np.zeros(self.n_free)
        out[self.dependent] = self.weights @ u[self.kept_dofs] + shift - u[self.dependent_dofs]
        return out

    def check_no_offset(self, prescribed: np.ndarray) -> None:
        """Refuse a tie whose shift is more than ``C_c u_c`` of the ``prescribed`` displacements (n_fixed,) it was built with.

        With a history the shift is made from the held displacements of each moment alone, so an offset would be lost.
        ``fea.fem.ties`` builds ties without one.
        """
        prescribed = np.asarray(prescribed, dtype=np.float64)
        rest = float(np.abs(self.shift - self.held_weights @ prescribed).max(initial=0.0))
        size = max(float(np.abs(self.shift).max(initial=0.0)), float(np.abs(prescribed).max(initial=0.0)))
        if rest > OFFSET_TOL * size:
            raise InputError(f"the tie moves its dependent nodes by {rest:.3g} m more than the supports do, and a load history has no "
                             "place for that offset", code="bad_reduction",
                             hint="build the map with fea.fem.ties.build_tied_constraints, whose ties have no offset")

    def support_force(self, v: np.ndarray) -> np.ndarray:
        return v[self.fixed] + self._held_t @ v[self.dependent_dofs]

    def summary(self, moved_masters: bool | None = None) -> dict[str, Any]:
        return {"tie": {
            "n_unknowns": self.n_unknowns, "n_dependent_dofs": self.n_dependent,
            "moved_masters": self.moved_masters if moved_masters is None else bool(moved_masters),
            "tangent": "host", "tangent_entries": int(self._indices.size) if self._bound else None,
            "tangent_builds": int(self.tangent_builds), "tangent_seconds": float(self.tangent_seconds),
            "note": HOST_TANGENT_NOTE,
        }}

    # ------------------------------------------------------------------ the reduced tangent
    def bind(self, pattern: TangentPattern, free_free: SubPattern | None = None) -> TieReduction:
        """Fix the sparsity pattern of the reduced tangent for one mesh (once per run).

        ``free_free`` is ``pattern.submatrix(free, free)`` when the caller has it already (the driver does).
        """
        n_k = self.n_unknowns
        if free_free is None:
            free_free = pattern.submatrix(self.free, self.free)
        if free_free.shape != (self.n_free, self.n_free):
            raise InputError("the pattern of the free-free tangent does not fit the free degrees of freedom of the tie", code="bad_reduction")
        kk, self._kd, self._dk, self._dd = _quarters(free_free, self.kept, self.dependent)
        # the three products with every value 1: nothing cancels, so these are all the places a tangent can fill
        products = self._products(_ones_of(self._kd), _ones_of(self._dk), _ones_of(self._dd), _ones(self.weights), _ones(self._weights_t))
        correction = _sorted(products[0] + products[1] + products[2])
        correction = _ones(_sorted(correction + correction.T))  # the pattern of a tangent is symmetric
        _checked_entries(max(int(kk.indices.size), int(correction.nnz)))  # the union below is not smaller than either
        # one sum tells where each part lies in the union: 1 marks a place of K_kk, 2 one of the products, 4 the diagonal
        whole = _sorted(_ones_of(kk) + 2.0 * correction + 4.0 * sp.eye_array(n_k, format="csr"))
        n_entries = _checked_entries(int(whole.nnz))
        marks = whole.data.astype(np.int64)
        at_kk = np.flatnonzero(marks & 1)  # where the values of K_kk go, in their own order (both are sorted row by row)
        self._at_correction = np.flatnonzero(marks & 2)
        #: Places of the diagonal in the values of the reduced tangent.
        self.diagonal = np.flatnonzero(marks & 4)
        if at_kk.size != kk.indices.size or self._at_correction.size != correction.nnz or self.diagonal.size != n_k:
            raise InputError("the parts of the reduced tangent do not fit its sparsity pattern", code="bad_reduction")
        # K_kk is gathered straight into the pattern of the reduced tangent. A place beside K_kk reads some value of
        # the tangent too (a gather has no empty source); ``tangent`` sets these places to zero before it adds to them.
        source = np.zeros(n_entries, dtype=kk.source.dtype)
        source[at_kk] = kk.source
        self._beside_kk = np.flatnonzero((marks & 1) == 0)
        # 32-bit index arrays, which fit (the number of entries was checked): SciPy then shares them between all tangents
        self._whole = SubPattern((n_k, n_k), np.asarray(whole.indptr, dtype=np.int32), np.asarray(whole.indices, dtype=np.int32), source)
        self._indices = self._whole.indices
        self._correction_keys = _keys(correction, n_k)  # for a product that comes with fewer entries than its pattern
        # the places of every product in the order SciPy returns its entries, which depends on the patterns alone
        self._places = [(np.array(p.indptr), np.array(p.indices), self._at_correction[_places_in(correction, p)]) for p in products]
        self._bound = True
        return self

    def _need_bound(self) -> None:
        if not self._bound:
            raise InputError("TieReduction.bind(pattern) must be called before the tangent is reduced", code="bad_reduction")

    @staticmethod
    def _products(kd: Any, dk: Any, dd: Any, c: Any, ct: Any) -> list[Any]:
        """``K_kd C``, ``C^T K_dk`` and ``C^T K_dd C``: what the dependent degrees of freedom add to ``K_kk``."""
        return [kd @ c, ct @ dk, ct @ (dd @ c)]

    def tangent(self, blocks: Any) -> sp.csr_matrix:
        """``Tc^T K_ff Tc`` for the tangent blocks of ``TangentPattern`` (a host array or a tangent on the card).

        SciPy CSR on the host with the pattern of ``bind``: the index arrays are the same for every call and
        entries that this tangent does not fill are stored zeros. The matrix is as symmetric as the blocks are
        (to rounding, like the free-free tangent of a run without a tie).
        """
        self._need_bound()
        t0 = time.perf_counter()
        n_k = self.n_unknowns
        out = self._whole.matrix(blocks)
        data = out.data
        data[self._beside_kk] = 0.0
        products = self._products(self._kd.matrix(blocks), self._dk.matrix(blocks), self._dd.matrix(blocks), self.weights, self._weights_t)
        for product, (indptr, indices, places) in zip(products, self._places, strict=True):
            if product.indices.size == indices.size and np.array_equal(product.indices, indices) and np.array_equal(product.indptr, indptr):
                data[places] += product.data  # each place once: a product holds no entry twice
            else:  # SciPy left out entries that came out as exactly zero: the others are looked up one by one
                product = _sorted(product)
                data[self._at_correction[_find(self._correction_keys, _keys(product, n_k))]] += product.data
        self.tangent_seconds += time.perf_counter() - t0
        self.tangent_builds += 1
        return out

    def shift_force(self, blocks: Any, shift: np.ndarray) -> np.ndarray:
        """``K_ff e`` on the free degrees of freedom for a move ``e`` (n_free,) of the dependent ones only."""
        self._need_bound()
        e = np.asarray(shift, dtype=np.float64)[self.dependent]
        out = np.empty(self.n_free)
        out[self.kept] = self._kd.matrix(blocks) @ e
        out[self.dependent] = self._dd.matrix(blocks) @ e
        return out


def make_reduction(free: np.ndarray, fixed: np.ndarray, supports: Any = None) -> Reduction:
    """The reduction of a run: ``TieReduction`` when the supports read from its constraints hold a tie, else ``Reduction``."""
    if supports is None or getattr(supports, "tied", None) is None:
        return Reduction(free, fixed)
    reduction = TieReduction.from_supports(supports)
    if not (np.array_equal(reduction.free, free) and np.array_equal(reduction.fixed, fixed)):
        raise InputError("the tie was built for other supports than the driver holds", code="bad_reduction")
    return reduction


# ---------------------------------------------------------------------------------------------- helpers
def _checked_entries(nnz: int) -> int:
    """The number of stored entries of a reduced tangent, refused by name when 32-bit indices cannot address it."""
    if nnz > MAX_PATTERN_ENTRIES:
        raise NotSupportedError(
            f"the tangent of the tied model would hold {nnz:,} values, more than 32-bit matrix indices can address",
            code="tie_pattern_too_large",
            hint="use a coarser mesh, or mesh with conformal_interfaces on, so that the bodies share nodes and no tie is needed",
            details={"entries": int(nnz), "limit": MAX_PATTERN_ENTRIES},
        )
    return nnz


def _not_the_built_map(message: str) -> InputError:
    return InputError(message, code="bad_reduction",
                      hint="build the map with fea.fem.ties.build_tied_constraints and do not change it afterwards")


def _canonical(matrix: Any, shape: tuple[int, int]) -> sp.csr_array:
    """A weight matrix as CSR with sorted indices and no stored zeros."""
    if not sp.issparse(matrix) or matrix.shape != shape:
        raise InputError(f"a weight matrix of a tie must be a SciPy sparse matrix of {shape[0]} x {shape[1]}", code="bad_reduction")
    out = sp.csr_array(matrix, dtype=np.float64)
    out.sum_duplicates()
    out.eliminate_zeros()
    out.sort_indices()
    if not np.isfinite(out.data).all():
        raise InputError("a weight of a tie is not a finite number", code="bad_reduction")
    return out


def _held_axes(frame: Any, fixed: np.ndarray, n_dof: int) -> sp.csr_array:
    """The direction in global axes of every held degree of freedom of the driver, as columns (n_dof, n_fixed)."""
    node, axis = fixed // 3, fixed % 3
    column = np.arange(fixed.size)
    turned = np.zeros(fixed.size, dtype=bool)
    rows, cols, values = [], [], []
    if frame is not None and frame.nodes.size:
        where = np.full(n_dof // 3, -1, dtype=np.int64)
        where[frame.nodes] = np.arange(frame.nodes.size)
        turned = where[node] >= 0
        rows.append((3 * node[turned][:, None] + np.arange(3)[None, :]).ravel())
        cols.append(np.repeat(column[turned], 3))
        values.append(frame.q[where[node[turned]], :, axis[turned]].ravel())
    rows.append(fixed[~turned])
    cols.append(column[~turned])
    values.append(np.ones(int((~turned).sum())))
    return sp.csr_array((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(n_dof, fixed.size))


def _ones(matrix: Any) -> sp.csr_array:
    """The same pattern with every stored value 1."""
    matrix = sp.csr_array(matrix)
    return sp.csr_array((np.ones(matrix.indices.size), matrix.indices, matrix.indptr), shape=matrix.shape)


def _ones_of(sub: SubPattern) -> sp.csr_array:
    return sp.csr_array((np.ones(sub.indices.size), sub.indices, sub.indptr), shape=sub.shape)


def _sorted(matrix: Any) -> sp.csr_array:
    """CSR with each place once and the columns of a row in rising order; stored zeros are kept."""
    out = sp.csr_array(matrix)
    out.sum_duplicates()
    out.sort_indices()
    return out


def _keys(matrix: sp.csr_array, n_cols: int) -> np.ndarray:
    """One int64 number per stored entry, rising in CSR order: row times the number of columns plus column."""
    rows = np.repeat(np.arange(matrix.shape[0], dtype=np.int64), np.diff(matrix.indptr))
    return rows * n_cols + matrix.indices.astype(np.int64)


def _quarters(free_free: SubPattern, kept: np.ndarray, dependent: np.ndarray) -> list[SubPattern]:
    """The free-free pattern cut along the kept and the dependent rows and columns: ``kk``, ``kd``, ``dk`` and ``dd``."""
    n = free_free.shape[0]
    row = np.repeat(np.arange(n, dtype=np.int64), np.diff(free_free.indptr))
    own = np.empty(n, dtype=np.int32)  # the number of every free degree of freedom within its own set; rising within each
    own[kept] = np.arange(kept.size, dtype=np.int32)
    own[dependent] = np.arange(dependent.size, dtype=np.int32)
    follows = np.zeros(n, dtype=bool)
    follows[dependent] = True
    row_follows, col_follows = follows[row], follows[free_free.indices]
    size = {False: int(kept.size), True: int(dependent.size)}
    parts = []
    for rows_follow, cols_follow in ((False, False), (False, True), (True, False), (True, True)):
        keep = (row_follows == rows_follow) & (col_follows == cols_follow)
        counts = np.bincount(own[row[keep]], minlength=size[rows_follow])
        indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        parts.append(SubPattern((size[rows_follow], size[cols_follow]), indptr, own[free_free.indices[keep]], free_free.source[keep]))
    return parts


def _places_in(pattern: sp.csr_array, product: Any) -> np.ndarray:
    """Where each stored entry of ``product`` (in its own order, which need not be sorted) lies among the entries of
    ``pattern`` (sorted, every value 1)."""
    numbered = sp.csr_array((np.arange(product.indices.size, dtype=np.float64), np.array(product.indices), np.array(product.indptr)),
                            shape=product.shape)
    numbered.sort_indices()
    order = numbered.data.astype(np.int64)  # the entry of the product behind each entry of the sorted copy
    marked = _sorted(pattern + 2.0 * _ones(numbered))  # 3 where the product has an entry, 1 elsewhere
    inside = np.flatnonzero(marked.data > 2.0)
    if marked.nnz != pattern.nnz or inside.size != order.size:
        raise InputError("an entry of the reduced tangent is outside its sparsity pattern", code="bad_reduction")
    places = np.empty(order.size, dtype=np.int64)
    places[order] = inside
    return places


def _find(keys: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Positions of ``wanted`` in the rising ``keys``; every one must be there."""
    at = np.searchsorted(keys, wanted)
    if wanted.size and (at.max(initial=0) >= keys.size or not np.array_equal(keys[at], wanted)):
        raise InputError("an entry of the reduced tangent is outside its sparsity pattern", code="bad_reduction")
    return at
