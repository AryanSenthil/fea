"""Relations that couple several nodes or dofs, and the reduction maps built from them.

A relation says that some unknowns follow others: ``u[dependent] = weights @ u + offset``. A tie between
two separate meshes is such a relation between nodes (``NodeRelation``): each node of the dependent side
moves as a weighted mean of nodes of the other side. ``DofRelation`` is the same thing between single dofs.

``compose`` puts a relation on top of the supports. The supports are the map ``u = u0s + F @ q`` of
``fea.fem.constraints.build_constraints``, with orthonormal columns in ``F``. Every column of ``F`` either
lies wholly on dependent dofs (``F_d``) or touches none (``F_k``). The constraints are then

    (I - F F^T) (u - u0s) = 0          the supports, as before
    F_d^T (u - B u - c) = 0            the relation, in the directions the supports leave free

with ``B`` the square matrix that holds the relation rows and ``c`` their offsets. So a support on a
dependent dof wins in the directions it holds, oblique or not. Writing ``u = u0s + F_k q_k + F_d q_d`` and
solving the second line for ``q_d`` gives ``(I - N) q_d = F_d^T (B u0s + c - u0s) + F_d^T B F_k q_k`` with
``N = F_d^T B F_d``, the part of the relation that runs from one dependent dof to another (a chain). With
``Z = (I - N)^-1`` and

    B_eff = F_d Z F_d^T B (I - F_d F_d^T),      c_eff = F_d Z F_d^T c

the map is ``u = u0 + T q_k`` with

    T = (I + B_eff) F_k,      u0 = u0s + F_d F_d^T (B_eff u0s + c_eff - u0s).

``B_eff F_d = 0`` and ``F_k^T T = I``, so the unknowns are still the kept coordinates. The columns of ``T``
are not orthonormal. The reduced system ``T^T K T`` stays symmetric positive definite, and its solution is
the solution of the saddle-point problem with the constraints above, because both minimise the same energy
over the same set. A chain that passes through a dof held by a support stops there: the dof that follows it
gets the held value. That is why chains are followed here, after the supports took their directions, and
not by ``DofRelation.resolve`` beforehand.

Forces. With ``r = K u - f``, ``lam = F_d^T r`` are the multipliers of the relation rows,
``tau = F_d lam - B_eff^T F_d lam`` the forces the relation puts on the nodes, and
``R = (I - F F^T) (r - tau)`` the reactions of the supports.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from fea.core.errors import InputError, NotSupportedError
from fea.core.mesh import Mesh
from fea.fem.constraints import (
    MOTION_SHARE_TOL,
    Constraints,
    _describe_motions,
    _null_space,
    _one_vector,
    _reduced,
    _rigid_pieces,
)

log = logging.getLogger(__name__)

#: The weights of one dependent node must add up to 1 within this, so that a rigid translation passes through.
ROW_SUM_TOL = 1e-9
#: Two rows for the same dependent dof say the same when their weights differ by less than this fraction of the
#: largest weight, and their offsets by less than this fraction of the larger offset.
DUPLICATE_TOL = 1e-12
#: The columns of the support map must be orthonormal to this (largest entry of F^T F - I).
ORTHONORMAL_TOL = 1e-10
#: A rigid-body motion counts as free when the relation rows, each scaled to length 1, miss it by less than this (root
#: mean square over the rows, for a motion of length 1 with the turns scaled by the size of the piece). A gap that varies
#: by ``s`` misses the turns by about ``s`` over the size of the piece, and the stiffness feels the square of that. The
#: eigen solver calls a mode rigid below an energy share of 1e-13 (``fea.solvers.eigen.RIGID_ENERGY_TOL``). Measured on
#: tied pairs of blocks, that is reached at a miss of 5e-7 to 5e-6, depending on the mesh and the motion, so close to the
#: limit the two can differ. A gap that the tie builder takes on a free body (it varies by 1e-6 of an element edge at
#: most) missed by 1e-7 at most there, and its energy share was below 1e-15.
RELATION_MOTION_TOL = 2e-6
#: Rows taken at a time when the rigid-body test is reduced to its row space.
CHUNK_ROWS = 4096

__all__ = [
    "DofRelation", "NodeRelation", "ScalarReduction", "TiedConstraints", "compose", "joint_conductance",
]

_NO_CONTACTS = SimpleNamespace(contacts=())


def _bad_relation(message: str, **details) -> InputError:
    return InputError(message, code="bad_relation", hint="a relation is built by the tie builder; check its input", details=details)


def _row_max(a) -> np.ndarray:
    """Largest absolute entry of each row of a sparse matrix, (m,); 0 for an empty row."""
    coo = sp.coo_array(a)
    out = np.zeros(coo.shape[0])
    np.maximum.at(out, coo.row, np.abs(coo.data))
    return out


def _plain(value: Any) -> Any:
    """A copy of a small report as plain JSON data."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(v) for v in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    return value if value is None or isinstance(value, (str, bool, int, float)) else str(value)


def _checked_basis(basis: Any, n_dep: int) -> sp.csr_array:
    """The change of basis of a ``NodeRelation`` as CSR, or ``bad_relation`` when it is not of the form described there."""
    if not sp.issparse(basis) or basis.shape != (n_dep, n_dep):
        raise _bad_relation(f"the change of basis of a relation must be a SciPy sparse matrix of {n_dep} x {n_dep}")
    basis = sp.csr_array(basis, dtype=np.float64)
    basis.sum_duplicates()
    basis.sort_indices()
    if not np.all(np.isfinite(basis.data)):
        raise _bad_relation("an entry of the change of basis of a relation is not a finite number")
    if n_dep:
        off = np.abs(np.asarray(basis.sum(axis=1)).ravel() - 1.0)
        if np.any(off > ROW_SUM_TOL):
            raise _bad_relation("the rows of the change of basis of a relation do not add up to 1", largest_defect=float(off.max()))
        mixed = _off_diagonal(basis)
        if np.any(basis.diagonal() == 0.0) or np.any(np.diff(mixed.indptr)[mixed.indices] > 0):
            raise _bad_relation("a row of the change of basis of a relation leaves out its own node or names a node whose row is not a plain 1")
    return basis


def _off_diagonal(a: sp.csr_array) -> sp.csr_array:
    out = sp.csr_array(a - sp.diags_array(a.diagonal()))
    out.eliminate_zeros()
    return out


# ------------------------------------------------------------------- relations
@dataclass(eq=False)
class NodeRelation:
    """Nodes that follow other nodes: ``value[dependent] = weights @ value`` plus, for positions, ``shift``.

    One scalar weight per pair of nodes, so the relation knows nothing about the field it is used for: a
    displacement uses each weight for all three components, a temperature uses the weights as they are.
    """

    n_nodes: int  # nodes of the mesh
    dependent: np.ndarray  # (n_dep,) ids of the nodes that follow, each at most once
    weights: sp.csr_array  # (n_dep, n_nodes): row i holds the weights of the nodes that dependent[i] follows; sums to 1
    area: np.ndarray  # (n_dep,) m^2: share of the tied surface that belongs to each dependent node; sums to the tied area
    shift: np.ndarray  # (n_dep, 3) m: position of the dependent node minus the weighted position of the nodes it follows
    #: (n_dep, n_dep) or None: the values at the dependent nodes from the coefficients of the functions whose integrals
    #: are ``area``. The tie builder's mortar functions are not the shape functions, so there it is not the identity.
    #: Only ``joint_conductance`` needs it. A row is either the plain 1 of its own node or its own share plus shares of
    #: nodes with such a plain row.
    nodal_from_area_basis: sp.csr_array | None = None
    #: The weights hand a uniform flux or pressure over exactly, as mortar weights do. The tie builder sets it to False
    #: for collocation, and ``joint_conductance`` then refuses the relation.
    exact_transfer: bool = True

    def __post_init__(self) -> None:
        self.n_nodes = int(self.n_nodes)
        if self.n_nodes < 0:
            raise _bad_relation("the number of nodes of a relation cannot be negative", n_nodes=self.n_nodes)
        dependent = np.asarray(self.dependent)
        if dependent.ndim != 1 or (dependent.size and dependent.dtype.kind not in "iu"):
            raise _bad_relation("the dependent nodes of a relation must be a flat list of node ids")
        dependent = dependent.astype(np.int64)
        n_dep = int(dependent.size)
        if n_dep and (dependent.min() < 0 or dependent.max() >= self.n_nodes):
            raise _bad_relation(f"a dependent node of a relation is outside the mesh of {self.n_nodes} nodes")
        if np.unique(dependent).size != n_dep:
            raise _bad_relation("a node is listed twice as dependent in one relation")
        if not sp.issparse(self.weights):
            raise _bad_relation("the weights of a relation must be a SciPy sparse matrix")
        if self.weights.shape != (n_dep, self.n_nodes):
            raise _bad_relation(
                f"the weights of a relation must be {n_dep} x {self.n_nodes}, got {self.weights.shape[0]} x {self.weights.shape[1]}"
            )
        weights = sp.csr_array(self.weights, dtype=np.float64)
        weights.sum_duplicates()
        weights.sort_indices()
        if not np.all(np.isfinite(weights.data)):
            raise _bad_relation("a weight of a relation is not a finite number")
        if n_dep:
            row = np.repeat(np.arange(n_dep), np.diff(weights.indptr))
            own = row[(weights.indices == dependent[row]) & (weights.data != 0.0)]
            if own.size:
                raise _bad_relation("a dependent node of a relation follows itself", nodes=dependent[own][:20].tolist())
            off = np.abs(np.asarray(weights.sum(axis=1)).ravel() - 1.0)
            if np.any(off > ROW_SUM_TOL):
                raise _bad_relation(
                    "the weights of a dependent node do not add up to 1, so a rigid translation would not pass through",
                    nodes=dependent[off > ROW_SUM_TOL][:20].tolist(), largest_defect=float(off.max()),
                )
        area = np.asarray(self.area, dtype=np.float64)
        if area.shape != (n_dep,) or not np.all(np.isfinite(area)):
            raise _bad_relation(f"the areas of a relation must be {n_dep} finite numbers, got shape {area.shape}")
        shift = np.asarray(self.shift, dtype=np.float64)
        if shift.shape != (n_dep, 3) or not np.all(np.isfinite(shift)):
            raise _bad_relation(f"the shifts of a relation must be finite numbers of shape ({n_dep}, 3), got shape {shift.shape}")
        self.dependent, self.weights, self.area, self.shift = dependent, weights, area, shift
        if self.nodal_from_area_basis is not None:
            self.nodal_from_area_basis = _checked_basis(self.nodal_from_area_basis, n_dep)

    @property
    def n_dependent(self) -> int:
        return int(self.dependent.size)

    @property
    def masters(self) -> np.ndarray:
        """Nodes (sorted) that at least one dependent node follows."""
        return np.unique(self.weights.indices[self.weights.data != 0.0]).astype(np.int64)


@dataclass(eq=False)
class DofRelation:
    """Dofs that follow other dofs: ``u[dependent] = weights @ u + offset``, one row per dependent dof.

    This is the general form of a constraint that couples several unknowns. A dof may be listed twice when
    both rows say the same, and a row may name another dependent dof (a chain); ``resolve`` tidies both.
    """

    n_dof: int  # dofs of the model
    dependent: np.ndarray  # (m,) dofs that follow
    weights: sp.csr_array  # (m, n_dof + n_extra): row i holds the weights of the dofs that dependent[i] follows
    offset: np.ndarray  # (m,) in the unit of the field: what is added to the weighted sum
    n_extra: int = 0  # unknowns that are not dofs of the mesh (a reference node, a rigid pilot); not built
    _unique: bool = field(default=False, init=False, repr=False)
    _resolved: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.n_dof, self.n_extra = int(self.n_dof), int(self.n_extra)
        if self.n_dof < 0 or self.n_extra < 0:
            raise _bad_relation("the number of dofs of a relation cannot be negative")
        dependent = np.asarray(self.dependent)
        if dependent.ndim != 1 or (dependent.size and dependent.dtype.kind not in "iu"):
            raise _bad_relation("the dependent dofs of a relation must be a flat list of dof numbers")
        dependent = dependent.astype(np.int64)
        m = int(dependent.size)
        if m and (dependent.min() < 0 or dependent.max() >= self.n_dof):
            raise _bad_relation(f"a dependent dof of a relation is outside the model of {self.n_dof} dofs")
        if not sp.issparse(self.weights):
            raise _bad_relation("the weights of a relation must be a SciPy sparse matrix")
        columns = self.n_dof + self.n_extra
        if self.weights.shape != (m, columns):
            raise _bad_relation(
                f"the weights of a relation must be {m} x {columns}, got {self.weights.shape[0]} x {self.weights.shape[1]}"
            )
        weights = sp.csr_array(self.weights, dtype=np.float64)
        weights.sum_duplicates()
        weights.sort_indices()
        offset = np.asarray(self.offset, dtype=np.float64)
        if offset.shape != (m,):
            raise _bad_relation(f"the offsets of a relation must be {m} numbers, got shape {offset.shape}")
        if not (np.all(np.isfinite(weights.data)) and np.all(np.isfinite(offset))):
            raise _bad_relation("a weight or an offset of a relation is not a finite number")
        self.dependent, self.weights, self.offset = dependent, weights, offset

    @property
    def n_dependent(self) -> int:
        return int(self.dependent.size)

    @classmethod
    def from_nodes(cls, relation: NodeRelation | Sequence[NodeRelation], ndim: int = 3) -> DofRelation:
        """What a relation between nodes means for a field with ``ndim`` values per node (dof = ndim * node + i).

        Each weight is used for every component alike: 3 for a displacement, 1 for a temperature. The offset
        is zero: the dependent node follows the others, its ``shift`` in position stays as it is. Several
        relations are put one after the other.
        """
        items = [relation] if isinstance(relation, NodeRelation) else list(relation)
        if not items or not all(isinstance(item, NodeRelation) for item in items):
            raise _bad_relation("from_nodes takes a NodeRelation or a list of them")
        ndim = int(ndim)
        if ndim < 1:
            raise _bad_relation("a field has at least one value per node", ndim=ndim)
        n_nodes = items[0].n_nodes
        if any(item.n_nodes != n_nodes for item in items):
            raise _bad_relation("the relations are for meshes of different size", n_nodes=[item.n_nodes for item in items])
        component = np.arange(ndim, dtype=np.int64)[None, :]
        dependent = np.concatenate([(ndim * item.dependent[:, None] + component).ravel() for item in items])
        spread = sp.eye_array(ndim, format="csr")
        weights = sp.vstack([sp.csr_array(sp.kron(item.weights, spread, format="csr")) for item in items], format="csr")
        return cls(ndim * n_nodes, dependent, weights, np.zeros(dependent.size))

    def _merged(self) -> DofRelation:
        """Each dependent dof once, in rising order; refuses added unknowns, differing repeats and cycles."""
        if self._unique:
            return self
        if self.n_extra:
            raise NotSupportedError(
                f"the relation has {self.n_extra} unknown(s) of its own (a reference node or a rigid pilot)",
                code="mpc_extra_unknowns",
                hint="only relations between the dofs of the mesh are built; couple the nodes to each other instead",
                details={"n_extra": self.n_extra},
            )
        weights = self.weights.copy()
        weights.eliminate_zeros()
        dependent, first, inverse = np.unique(self.dependent, return_index=True, return_inverse=True)
        m, n = int(dependent.size), self.n_dof
        if m != self.dependent.size:
            largest = _row_max(weights)[first][inverse]
            apart = _row_max(weights - weights[first][inverse]) > DUPLICATE_TOL * largest
            given = self.offset[first][inverse]
            apart |= np.abs(self.offset - given) > DUPLICATE_TOL * np.maximum(np.abs(self.offset), np.abs(given))
            if apart.any():
                dofs = np.unique(self.dependent[apart])
                raise NotSupportedError(
                    f"{dofs.size} dof(s) are given by two relations that differ",
                    code="mpc_conflict",
                    hint="one dof can follow one relation only; drop one of the two, or make them the same",
                    details={"n_dofs": int(dofs.size), "dofs": dofs[:20].tolist()},
                )
        weights, offset = weights[first], self.offset[first]
        where = np.full(n, -1, dtype=np.int64)
        where[dependent] = np.arange(m)
        coo = weights.tocoo()
        to = where[coo.col]
        on = to >= 0
        if on.any():
            graph = sp.csr_array((np.ones(int(on.sum())), (coo.row[on], to[on])), shape=(m, m))
            n_parts, label = connected_components(graph, directed=True, connection="strong")
            looped = np.bincount(label, minlength=n_parts)[label] > 1
            looped[coo.row[on][coo.row[on] == to[on]]] = True
            if looped.any():
                raise NotSupportedError(
                    f"{int(looped.sum())} dof(s) are defined through themselves by the relations",
                    code="mpc_cycle",
                    hint="a dof that follows others must not be followed by them in turn; pick one side as the one that follows",
                    details={"n_dofs": int(looped.sum()), "dofs": dependent[looped][:20].tolist()},
                )
        out = DofRelation(n, dependent, weights, offset)
        out._unique = True
        return out

    def resolve(self) -> DofRelation:
        """The same relation with each dependent dof once (in rising order) and given through kept dofs only.

        Rows that repeat each other are merged; two rows that differ for one dof raise ``mpc_conflict``. A
        row that names another dependent dof has that dof's own row put in its place, as often as needed
        (``a`` follows ``b`` and ``b`` follows ``c`` becomes ``a`` follows ``c``); dofs that follow each other
        in a circle raise ``mpc_cycle``. A relation with unknowns of its own raises ``mpc_extra_unknowns``.
        ``compose`` does not need this: it follows chains itself, and stops them at a dof that a support holds.
        """
        if self._resolved:
            return self
        rel = self._merged()
        m, n = rel.n_dependent, rel.n_dof
        where = np.full(n, -1, dtype=np.int64)
        where[rel.dependent] = np.arange(m)
        coo = rel.weights.tocoo()
        to = where[coo.col]
        on = to >= 0
        kept = sp.csr_array((coo.data[~on], (coo.row[~on], coo.col[~on])), shape=(m, n))
        chain = sp.csr_array((coo.data[on], (coo.row[on], to[on])), shape=(m, m))
        # u_d = term u_d + weights u + offset; putting the rows themselves in for u_d shortens every chain by one
        weights, offset, term = kept, rel.offset.copy(), chain
        while term.nnz:
            weights = weights + term @ kept
            offset = offset + term @ rel.offset
            term = (term @ chain).tocsr()
        out = DofRelation(n, rel.dependent, weights, offset)
        out._unique = out._resolved = True
        return out

    def square(self) -> tuple[sp.csr_array, np.ndarray]:
        """``(B, c)`` over all dofs: ``u = B @ u + c`` on the dependent rows; the other rows of both are empty."""
        rel = self._merged()
        m, n = rel.n_dependent, rel.n_dof
        lift = sp.csr_array((np.ones(m), (rel.dependent, np.arange(m))), shape=(n, m))
        c = np.zeros(n)
        c[rel.dependent] = rel.offset
        return sp.csr_array(lift @ rel.weights), c

    def residual(self, u: np.ndarray) -> np.ndarray:
        """``u[dependent] - weights @ u - offset`` for a vector over all dofs: zero where the relation holds."""
        u = np.asarray(u, dtype=np.float64)
        if u.shape != (self.n_dof + self.n_extra,):
            raise InputError(f"the vector must have {self.n_dof + self.n_extra} entries", code="bad_vector")
        return u[self.dependent] - self.weights @ u - self.offset


def _joined(relation: Any, n_dof: int | None, ndim: int) -> tuple[DofRelation, tuple]:
    """One relation between dofs from a relation or a list of them, and the items as they were given."""
    items = (relation,) if isinstance(relation, (NodeRelation, DofRelation)) else tuple(relation)
    parts = [DofRelation.from_nodes(item, ndim) if isinstance(item, NodeRelation) else item for item in items]
    if not parts or not all(isinstance(part, DofRelation) for part in parts):
        raise _bad_relation("expected a NodeRelation, a DofRelation or a list of them")
    n = parts[0].n_dof if n_dof is None else int(n_dof)
    if any(part.n_dof != n for part in parts):
        raise _bad_relation(f"the relation is for {[part.n_dof for part in parts]} dofs, the model has {n}")
    for part in parts:
        if part.n_extra:
            part._merged()  # raises mpc_extra_unknowns
    if len(parts) == 1:
        return parts[0], items
    return DofRelation(
        n, np.concatenate([part.dependent for part in parts]), sp.vstack([part.weights for part in parts], format="csr"),
        np.concatenate([part.offset for part in parts]),
    ), items


def _split(F: sp.csc_array, relation: DofRelation) -> tuple[np.ndarray, np.ndarray, sp.csr_array, np.ndarray]:
    """Columns of a support map that stay unknowns and those the relation takes, and the relation as it acts.

    Returns ``(kept columns, dependent columns, B_eff, c_eff)`` of the module text. A column that lies partly
    on dependent dofs raises ``mpc_on_oblique_node``.
    """
    n, n_cols = F.shape
    rel = relation._merged()
    B, c = rel.square()
    is_dep = np.zeros(n, dtype=bool)
    is_dep[rel.dependent] = True
    column = np.repeat(np.arange(n_cols), np.diff(F.indptr))
    live = F.data != 0.0
    total = np.bincount(column[live], minlength=n_cols)
    on = np.bincount(column[live & is_dep[F.indices]], minlength=n_cols)
    straddle = (on > 0) & (on < total)
    if straddle.any():
        nodes = np.unique(F.indices[np.isin(column, np.flatnonzero(straddle))] // 3)
        raise NotSupportedError(
            f"at {nodes.size} node(s) a support along an oblique direction meets a relation on some of the node's dofs only",
            code="mpc_on_oblique_node",
            hint="relate all three displacements of such a node (as a tie does), or hold it along x, y or z",
            details={"n_nodes": int(nodes.size), "nodes": nodes[:20].tolist()},
        )
    d_cols, k_cols = np.flatnonzero(on > 0), np.flatnonzero(on == 0)
    F_d = sp.csr_array(F[:, d_cols])
    rows = sp.csr_array(F_d.T @ B)  # the relation rows in the free directions of the dependent dofs
    shift = F_d.T @ c
    chain = sp.csr_array(rows @ F_d)  # N: what runs from one free dependent direction to another
    chain.eliminate_zeros()
    if chain.nnz:
        # Single dofs that do not follow each other in a circle can still do so as oblique directions of two
        # nodes: each direction mixes the node's dofs.
        n_parts, label = connected_components(chain, directed=True, connection="strong")
        looped = np.bincount(label, minlength=n_parts)[label] > 1
        looped |= chain.diagonal() != 0.0
        if looped.any():
            entry = F_d.tocoo()
            nodes = np.unique(entry.row[looped[entry.col]] // 3)
            raise NotSupportedError(
                f"at {nodes.size} node(s) held along oblique directions the relations define displacements through themselves",
                code="mpc_cycle",
                hint="let all three displacements of such a node follow nodes that do not follow it in turn, or hold it "
                     "along x, y or z",
                details={"n_nodes": int(nodes.size), "nodes": nodes[:20].tolist()},
            )
        rows = sp.csr_array(rows - chain @ F_d.T)
        rows.eliminate_zeros()
        term, step = rows, shift
        for _ in range(len(d_cols)):  # Z = I + N + N^2 + ...: no circle, so a chain of m directions ends within m steps
            term, step = sp.csr_array(chain @ term), chain @ step
            term.eliminate_zeros()
            if not term.nnz and not step.any():
                break
            rows, shift = rows + term, shift + step
    return k_cols, d_cols, sp.csr_array(F_d @ rows), F_d @ shift


# ------------------------------------------------------------ the composed map
@dataclass(eq=False, repr=False, kw_only=True)
class TiedConstraints(Constraints):
    """Supports and relations together as one map ``u = u0 + T @ q`` (see the module text).

    The unknowns ``q`` are the free unknowns of the supports that no relation takes away, in their order.
    The columns of ``T`` are not orthonormal and ``free_dofs`` is None, so ``reduce_matrix`` forms
    ``T^T A T``. The fields that describe the supports (``fixed_dofs``, ``general_nodes``,
    ``constrained_nodes``, ``rows``, ``n_supports`` ...) are those of ``supports``, unchanged. Only ``compose``
    builds this class: made by hand it would take over the count of free motions, 0, that ``Constraints`` starts with.
    """

    supports: Constraints  # the map of the supports alone: F = supports.T
    relation: DofRelation  # the relation as given, each dependent dof once
    F_k: sp.csr_array  # (n_dof, n_free): columns of F that stay unknowns
    F_d: sp.csr_array  # (n_dof, n_tied_dofs): columns of F that the relation takes; they lie wholly on dependent dofs
    B: sp.csr_array  # (n_dof, n_dof): the relation rows as they act (B_eff of the module text); B @ F_d = 0
    offset: np.ndarray  # (n_dof,): their offsets (c_eff)
    ties: tuple = ()  # the relations as they were given to compose, one per tie
    #: What the tie builder says about each of them, in the same order: a mapping, a dataclass, or an object
    #: with ``to_dict()``. Its ``warnings`` and ``notes`` (texts) go into ``summary()["tie_notes"]``.
    reports: tuple = ()

    def __repr__(self) -> str:
        return f"TiedConstraints(n_dof={self.n_dof}, n_free={self.n_free}, n_constrained={self.n_constrained}, n_tied_dofs={self.n_tied_dofs})"

    # The two counts below are fields of Constraints. Here they are known only once the mesh was seen, and
    # reading them before that must not look like "no motion is free".
    @property
    def rigid_body_modes(self) -> int:
        """Rigid-body motions that the supports and the relations together leave free."""
        if self._rigid_body_modes is None:
            raise self._not_counted()
        return self._rigid_body_modes

    @rigid_body_modes.setter
    def rigid_body_modes(self, value: int | None) -> None:
        self._rigid_body_modes = None if value is None else int(value)

    @property
    def free_motions(self) -> list[str]:
        """Those motions in plain words."""
        if self._rigid_body_modes is None:
            raise self._not_counted()
        return self._free_motions

    @free_motions.setter
    def free_motions(self, value: list[str]) -> None:
        self._free_motions = list(value)

    @staticmethod
    def _not_counted() -> InputError:
        return InputError(
            "the rigid-body motions that this tied map leaves free were not counted",
            code="rigid_modes_not_counted",
            hint="give the mesh to compose(supports, relation, mesh=mesh), or call count_free_motions(mesh)",
        )

    @property
    def n_constrained(self) -> int:
        """Dofs that the supports hold and those of nodes in no element, as for the supports alone."""
        return self.supports.n_constrained

    @property
    def n_tied_dofs(self) -> int:
        """Unknowns of the supports that a relation takes away: they follow other unknowns."""
        return int(self.F_d.shape[1])

    def count_free_motions(self, mesh: Mesh) -> tuple[int, list[str]]:
        """Count the rigid-body motions left free (see ``rigid_body_modes``), keep the answer and return it."""
        count, motions = _free_rigid_motions(mesh, self)
        self.rigid_body_modes, self.free_motions = count, motions
        return count, motions

    def summary(self) -> dict:
        """Counts for logs and the confidence card (JSON-safe).

        The keys of ``Constraints.summary`` keep their meaning: ``n_constrained`` counts what the supports
        hold, so ``n_free + n_constrained + n_tied_dofs = n_dof``. ``ties`` has one entry per relation: its
        size, and what the report of the tie builder says. ``tie_notes`` lists the ``warnings`` and ``notes``
        of all reports, to be written into the run notes.
        """
        counted = self._rigid_body_modes is not None
        out = self.supports.summary()
        out.update(
            n_free=self.n_free, n_tied_dofs=self.n_tied_dofs,
            rigid_body_modes=self._rigid_body_modes if counted else None,
            free_motions=list(self._free_motions) if counted else [],
        )
        ties, notes = [], []
        for k, item in enumerate(self.ties):
            if isinstance(item, NodeRelation):
                entry = {
                    "n_dependent_nodes": item.n_dependent, "n_master_nodes": int(item.masters.size),
                    "area": float(item.area.sum()),
                    "max_shift": float(np.linalg.norm(item.shift, axis=1).max()) if item.n_dependent else 0.0,
                }
            else:
                entry = {"n_dependent_dofs": item.n_dependent}
            if self.reports:
                entry.update(_report_dict(self.reports[k]))
                for key in ("warnings", "notes"):
                    said = entry.get(key) or []
                    notes += [said] if isinstance(said, str) else [str(text) for text in said]
            ties.append(entry)
        out["ties"], out["tie_notes"] = ties, notes
        return out

    # ------------------------------------------------------------------ forces
    def _multipliers(self, K, u: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``r = K u - f`` and the multipliers ``lam = F_d^T r`` of the relation rows."""
        n = self.n_dof
        r = K @ _one_vector(u, n, "the displacement vector") - _one_vector(f, n, "the load vector")
        return r, self.F_d.T @ r

    def tie_forces(self, K, u: np.ndarray, f: np.ndarray) -> np.ndarray:
        """Forces the relations put on the nodes, (n_nodes, 3) in N: ``K u = f + reactions + tie forces``.

        They act on the dependent nodes and, with the other sign and spread by the weights, on the nodes
        these follow. Their sum is zero when the weights of every dependent node add up to 1.
        """
        _, lam = self._multipliers(K, u, f)
        along = self.F_d @ lam
        return (along - self.B.T @ along).reshape(-1, 3)

    def tie_resultants(self, K, u: np.ndarray, f: np.ndarray) -> np.ndarray:
        """Force (n_ties, 3) in N that each tie puts on its dependent side; the other side gets the opposite.

        Where nodes of one tie follow dependent nodes of another, each tie is counted with its own rows only.
        A dof that two ties give alike is counted for both.
        """
        _, lam = self._multipliers(K, u, f)
        # lam belongs to the rows after chains were followed; those of the rows as given are (I - N^T)^-1 lam
        chain = sp.csr_array(self.F_d.T @ self.relation.square()[0] @ self.F_d)
        chain.eliminate_zeros()
        term = lam
        for _ in range(chain.shape[0] if chain.nnz else 0):
            term = chain.T @ term
            if not term.any():
                break
            lam = lam + term
        along = self.F_d @ lam
        out = np.zeros((len(self.ties), 3))
        for k, item in enumerate(self.ties):
            ndim = 3 if isinstance(item, NodeRelation) else 1
            dofs = (ndim * item.dependent[:, None] + np.arange(ndim)[None, :]).ravel()
            np.add.at(out[k], dofs % 3, along[dofs])
        return out

    def reactions(self, K, u: np.ndarray, f: np.ndarray) -> np.ndarray:
        """Reaction forces of the supports (n_nodes, 3) in N, exactly zero at dofs that no support holds.

        ``K u - f`` less the forces of the relations, and of that only the directions the supports hold.
        """
        r, lam = self._multipliers(K, u, f)
        along = self.F_d @ lam
        rest = r - along + self.B.T @ along
        F = self.supports.T
        return (rest - F @ (F.T @ rest)).reshape(-1, 3)

    def near_nullspace(self, modes: np.ndarray) -> np.ndarray:
        """Vectors over all dofs, (n_dof,) or (n_dof, k), as the unknowns see them: ``F_k^T modes``.

        ``F_k^T T = I``, so a vector that the map can make (a rigid-body motion that fits supports and
        relations) comes back as exactly the unknowns that make it.
        """
        modes = np.asarray(modes, dtype=np.float64)
        if modes.shape[0] != self.n_dof:
            raise InputError(f"the vectors must have {self.n_dof} rows", code="bad_vector")
        return np.asarray(self.F_k.T @ modes)


def _report_dict(report: Any) -> dict:
    """What a tie report says, as plain JSON data: a mapping, an object with ``summary()`` or ``to_dict()``, or a dataclass."""
    if isinstance(report, Mapping):
        return _plain(report)
    for name in ("summary", "to_dict"):
        method = getattr(report, name, None)
        if callable(method):
            return _plain(method())
    if dataclasses.is_dataclass(report) and not isinstance(report, type):
        return _plain(dataclasses.asdict(report))
    raise _bad_relation(f"a tie report of type {type(report).__name__} cannot be read")


def compose(supports: Constraints, relation: Any, *, mesh: Mesh | None = None, reports: Sequence[Any] = ()) -> TiedConstraints:
    """Put a relation on top of the supports: one map ``u = u0 + T @ q`` that meets both (see the module text).

    ``supports`` is the result of ``build_constraints`` and is not changed. ``relation`` is a
    ``NodeRelation`` (used for all three displacements of each node), a ``DofRelation``, or a list of them,
    one per tie. A support on a dependent dof wins in the directions it holds. With ``mesh`` the rigid-body
    motions that supports and relations together leave free are counted; without it, reading
    ``rigid_body_modes`` raises. ``reports`` holds one report of the tie builder per relation.

    Raises ``mpc_conflict``, ``mpc_cycle``, ``mpc_extra_unknowns`` and ``mpc_on_oblique_node``
    (``NotSupportedError``).
    """
    if not isinstance(supports, Constraints) or isinstance(supports, TiedConstraints):
        raise InputError(
            "compose takes the map of the supports alone", code="bad_constraints",
            hint="give the result of build_constraints, and every relation in one call",
        )
    n = int(supports.n_dof)
    joined, items = _joined(relation, n, 3)
    reports = tuple(reports)
    if reports and len(reports) != len(items):
        raise _bad_relation(f"{len(reports)} report(s) were given for {len(items)} relation(s)")
    F = sp.csc_array(supports.T, dtype=np.float64)
    gram = sp.csr_array(F.T @ F) - sp.eye_array(F.shape[1], format="csr")
    if gram.nnz and np.abs(gram.data).max() > ORTHONORMAL_TOL:
        raise InputError(
            "the map of the supports does not have orthonormal columns", code="bad_constraints",
            hint="give the result of build_constraints",
        )
    rel = joined._merged()
    k_cols, d_cols, B, offset = _split(F, rel)
    F_k, F_d = sp.csr_array(F[:, k_cols]), sp.csr_array(F[:, d_cols])
    T = sp.csr_array(F_k + B @ F_k)
    T.sort_indices()
    u0s = np.asarray(supports.u0, dtype=np.float64)
    u0 = u0s - F_d @ (F_d.T @ u0s) + B @ u0s + offset
    tied = TiedConstraints(
        n_dof=n, T=T, u0=u0, free_dofs=None,
        fixed_dofs=supports.fixed_dofs, fixed_values=supports.fixed_values,
        general_nodes=supports.general_nodes, constrained_nodes=supports.constrained_nodes,
        rigid_body_modes=None, free_motions=[],
        n_duplicates=supports.n_duplicates, n_supports=supports.n_supports, rows=supports.rows,
        unused_nodes=supports.unused_nodes, near_parallel_nodes=supports.near_parallel_nodes,
        supports=supports, relation=rel, F_k=F_k, F_d=F_d, B=B, offset=offset, ties=items, reports=reports,
    )
    if mesh is not None:
        tied.count_free_motions(mesh)
    log.debug("tied constraints: %s", tied.summary())
    return tied


# ----------------------------------------------------------- rigid-body check
def _row_space(M: sp.csr_array) -> np.ndarray:
    """Dense rows with the row space of ``M``, at most as many as it has columns."""
    out = np.zeros((0, M.shape[1]))
    for start in range(0, M.shape[0], CHUNK_ROWS):
        out = _reduced(np.vstack([out, M[start : start + CHUNK_ROWS].toarray()]))
    return out


def _free_rigid_motions(mesh: Mesh, tied: TiedConstraints) -> tuple[int, list[str]]:
    """Count the rigid-body motions that supports and relations together do not resist, and name them.

    The stiffness resists nothing when every piece of the mesh (tetrahedra joined through faces) moves as a
    rigid body and pieces that share a node move it alike. Such a motion is free when it also fits the map:
    no part of it along a direction a support holds, and the relation rows met. Each piece has six unknowns
    (a translation and a rotation about its own centre); the rows of the test are the held directions, the
    relation rows and the shared nodes, and the free motions are their null space. Pieces that no row joins
    are tested apart. This is the count ``build_constraints`` makes, with the relation rows added and the
    contact pairs of the study no longer taken as rigid joints. A tie over a gap of one size everywhere
    leaves all six motions of the pair free; a gap that varies takes some away, once it varies by enough for
    the stiffness to feel it (``RELATION_MOTION_TOL``). Held directions and shared nodes are exact and are
    judged with the tolerance of ``build_constraints``.
    """
    if mesh.n_dof != tied.n_dof:
        raise InputError(f"the constraints are for {tied.n_dof} dofs, the mesh has {mesh.n_dof}", code="bad_constraints")
    piece = _rigid_pieces(mesh, _NO_CONTACTS)
    if piece.size == 0:
        return 0, []
    n_pieces = int(piece.max()) + 1
    tets = mesh.tets.astype(np.int64)
    key = np.unique(tets.ravel() * n_pieces + np.repeat(piece, tets.shape[1]))  # sorted by node, then piece
    inc_node, inc_piece = key // n_pieces, key % n_pieces
    x = mesh.nodes[inc_node]
    centre = np.column_stack([np.bincount(inc_piece, weights=x[:, k], minlength=n_pieces) for k in range(3)])
    centre /= np.bincount(inc_piece, minlength=n_pieces)[:, None]
    lo, hi = np.full((n_pieces, 3), np.inf), np.full((n_pieces, 3), -np.inf)
    np.minimum.at(lo, inc_piece, x)
    np.maximum.at(hi, inc_piece, x)
    size = np.maximum(0.5 * np.linalg.norm(hi - lo, axis=1), np.finfo(float).tiny)
    first = np.r_[True, inc_node[1:] != inc_node[:-1]]  # the first piece of a node says how the node moves

    # only nodes that a row can touch need their motion written out
    F = sp.csr_array(tied.supports.T)
    per_row = np.diff(F.indptr)
    per_column = np.bincount(F.indices[F.data != 0.0], minlength=F.shape[1])
    alone = np.zeros(tied.n_dof, dtype=bool)  # dofs that are one unknown of the supports each
    single = np.flatnonzero(per_row == 1)
    alone[single] = (F.data[F.indptr[single]] == 1.0) & (per_column[F.indices[F.indptr[single]]] == 1)
    need = ~alone.reshape(-1, 3).all(axis=1)
    relation_rows = sp.csr_array(tied.F_d.T - tied.F_d.T @ tied.B)
    relation_rows.eliminate_zeros()
    length = np.sqrt(np.asarray(relation_rows.multiply(relation_rows).sum(axis=1)).ravel())  # never 0: F_d^T has rows of length 1
    relation_rows = sp.csr_array(sp.diags_array(1.0 / length) @ relation_rows)
    need[relation_rows.indices // 3] = True
    need[inc_node[~first]] = True
    take = np.flatnonzero(need[inc_node])
    inc_node, inc_piece, first = inc_node[take], inc_piece[take], first[take]
    arm = (mesh.nodes[inc_node] - centre[inc_piece]) / size[inc_piece, None]
    # the motion of a point: u = t + w x arm, component i is e_i . t + (arm x e_i) . w
    moves = np.concatenate([np.broadcast_to(np.eye(3), (len(arm), 3, 3)), np.cross(arm[:, None, :], np.eye(3)[None])], axis=2)

    def entries(which: np.ndarray, row_start: np.ndarray, sign: float):
        rows = row_start[:, None, None] + np.arange(3)[None, :, None] + np.zeros((1, 1, 6), dtype=np.int64)
        cols = 6 * inc_piece[which][:, None, None] + np.arange(6)[None, None, :] + np.zeros((1, 3, 1), dtype=np.int64)
        return sign * moves[which].ravel(), rows.ravel(), cols.ravel()

    own = np.flatnonzero(first)
    data, rows, cols = entries(own, 3 * inc_node[own], 1.0)
    V = sp.csr_array((data, (rows, cols)), shape=(tied.n_dof, 6 * n_pieces))
    held = sp.csr_array(V - F @ (F.T @ V))
    link = np.flatnonzero(~first)
    owner = own[np.cumsum(first) - 1][link]
    start = 3 * np.arange(link.size, dtype=np.int64)
    parts = [entries(owner, start, 1.0), entries(link, start, -1.0)]
    shared = sp.csr_array(
        (np.concatenate([p[0] for p in parts]), (np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]))),
        shape=(3 * link.size, 6 * n_pieces),
    )
    M = sp.csr_array(sp.vstack([held, relation_rows @ V, shared], format="csr"))
    is_tie_row = np.zeros(M.shape[0], dtype=bool)
    is_tie_row[held.shape[0] : held.shape[0] + relation_rows.shape[0]] = True
    M.eliminate_zeros()
    filled = np.diff(M.indptr) > 0
    M, is_tie_row = M[filled], is_tie_row[filled]

    # pieces that a row joins are tested together
    touch = sp.csr_array((np.ones(M.nnz), M.indices // 6, M.indptr), shape=(M.shape[0], n_pieces))
    n_groups, group = connected_components(sp.csr_array(touch.T @ touch), directed=False)
    row_group = group[M.indices[M.indptr[:-1]] // 6]
    tet_group = group[piece]
    order = np.argsort(group, kind="stable")
    bounds = np.searchsorted(group[order], np.arange(n_groups + 1))
    row_order = np.argsort(row_group, kind="stable")
    row_bounds = np.searchsorted(row_group[row_order], np.arange(n_groups + 1))

    def bodies_of(tets_) -> str:
        bodies = np.unique(mesh.tet_body[tets_]).tolist()
        return f"bodies {bodies}" if len(bodies) > 1 else f"body {bodies[0]}"

    total, motions = 0, []
    for g in range(n_groups):
        pieces = order[bounds[g] : bounds[g + 1]]
        columns = (6 * pieces[:, None] + np.arange(6)[None, :]).ravel()
        mine = np.sort(row_order[row_bounds[g] : row_bounds[g + 1]])
        by_tie = is_tie_row[mine]
        null = _null_space(_row_space(sp.csr_array(M[mine[~by_tie]][:, columns])), 6 * len(pieces))
        if by_tie.any() and len(null):
            missed = _row_space(sp.csr_array(M[mine[by_tie]][:, columns])) @ null.T
            _, s, vh = np.linalg.svd(missed, full_matrices=True)
            null = vh[int((s > RELATION_MOTION_TOL * np.sqrt(by_tie.sum())).sum()):] @ null
        if len(null) == 0:
            continue
        total += len(null)
        whole = f"{bodies_of(tet_group == g)}: " if n_groups > 1 else ""
        if len(pieces) == 1:
            motions += [whole + text for text in _describe_motions(null)]
            continue
        tied_here = bool(by_tie.any())
        left = len(null)
        for i, p in enumerate(pieces):  # the motions of each piece in turn, with the pieces before it held still
            if len(null) == 0:
                break
            u, s, vh = np.linalg.svd(null[:, 6 * i : 6 * i + 6], full_matrices=True)
            share = int((s > MOTION_SHARE_TOL).sum())
            if share:
                in_piece = piece == p
                if tied_here and i == 0 and share == left:  # every free motion moves the first piece: the group moves as one
                    where = whole
                elif tied_here:
                    where = (f"{bodies_of(in_piece)}, a part of {int(in_piece.sum())} element(s) that can move against "
                             "the parts it is tied or joined to: ")
                else:
                    where = (f"{bodies_of(in_piece)}, a part of {int(in_piece.sum())} element(s) joined to the rest only "
                             "at a point or along an edge: ")
                motions += [where + text for text in _describe_motions(vh[:share])]
            null = (u.T @ null)[share:]
    return total, motions


# ------------------------------------------------------------- scalar fields
class ScalarReduction:
    """One number per node (a temperature) with held values and a relation: ``t = start + S @ x``.

    ``relation`` is a ``NodeRelation`` (its weights are used as they are), a ``DofRelation`` with one dof
    per node, or a list of them. ``fixed`` are the nodes with a held value and ``values`` those values; a
    held value wins over the relation at a node that has both. The members are those of the reduction the
    thermal solver uses: ``free`` (nodes that are unknowns), ``fixed``, the reduced matrix, ``rhs``,
    ``expand`` and ``residual``. ``rhs`` and ``expand`` take other held values when these change in time.
    """

    def __init__(self, relation: Any, fixed, values):
        joined, _ = _joined(relation, None, 1)
        n = joined.n_dof
        fixed = np.asarray(fixed, dtype=np.int64).reshape(-1)
        if fixed.size and (fixed.min() < 0 or fixed.max() >= n):
            raise InputError(f"a node with a held value is outside the mesh of {n} nodes", code="bad_vector")
        if np.unique(fixed).size != fixed.size:
            raise InputError("a node is listed twice among the held values", code="bad_vector")
        is_open = np.ones(n, dtype=bool)
        is_open[fixed] = False
        open_nodes = np.flatnonzero(is_open)
        F = sp.csc_array((np.ones(open_nodes.size), (open_nodes, np.arange(open_nodes.size))), shape=(n, open_nodes.size))
        k_cols, d_cols, B, shift = _split(F, joined)
        self.n = n
        self.fixed = fixed
        self.values = self._held(values)
        self.free = open_nodes[k_cols]  # nodes that are unknowns (sorted)
        self.dependent = open_nodes[d_cols]  # nodes that follow others (sorted)
        whole = sp.csc_array(sp.eye_array(n, format="csr") + B)
        self._S = sp.csr_array(whole[:, self.free])
        self._S_fixed = sp.csr_array(whole[:, fixed])
        self._shift = shift

    def _held(self, values) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        if values.ndim == 0:
            values = np.full(self.fixed.size, float(values))
        if values.shape != (self.fixed.size,):
            raise InputError(f"expected {self.fixed.size} held value(s), got shape {values.shape}", code="bad_vector")
        return values

    @property
    def n_free(self) -> int:
        return int(self.free.size)

    def start(self, values=None) -> np.ndarray:
        """The field (n,) when every unknown is zero: the held values, and what follows from them."""
        return self._S_fixed @ (self.values if values is None else self._held(values)) + self._shift

    def reduce_matrix(self, A, *, symmetric: bool = True):
        """``S^T A S`` as CSR with sorted indices (conductivity, capacity); made exactly symmetric unless told not to."""
        if not sp.issparse(A) or A.shape != (self.n, self.n):
            raise InputError(f"expected a SciPy sparse matrix of {self.n} x {self.n}", code="bad_matrix")
        out = sp.csr_array(self._S.T @ A @ self._S)
        if symmetric:
            out = sp.csr_array((out + out.T) * 0.5)
        out.sort_indices()
        return out

    def rhs(self, A, b: np.ndarray, values=None) -> np.ndarray:
        """Right-hand side of the reduced system: ``S^T (b - A @ start)``."""
        b = np.asarray(b, dtype=np.float64)
        if b.shape != (self.n,):
            raise InputError(f"the vector must have {self.n} entries", code="bad_vector")
        return self._S.T @ (b - A @ self.start(values))

    def expand(self, x: np.ndarray, values=None) -> np.ndarray:
        """The field at every node (n,) from the unknowns (n_free,)."""
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (self.n_free,):
            raise InputError(f"expected {self.n_free} unknowns, got shape {x.shape}", code="bad_vector")
        return self.start(values) + self._S @ x

    def residual(self, A_ff, x: np.ndarray, rhs: np.ndarray) -> float:
        """Relative residual of the reduced system, ``|rhs - A_ff x| / |rhs|``."""
        den = float(np.linalg.norm(rhs))
        return float(np.linalg.norm(rhs - A_ff @ x)) / (den if den > 0 else 1.0)


def joint_conductance(relation: NodeRelation, h, *, lumped: bool = False) -> sp.csr_array:
    """Matrix (n_nodes, n_nodes) of a joint that conducts instead of tying: ``J^T diag(h * area) J``.

    ``J = G^-1 [I, -weights]`` gives the jump of the field across the joint for each dependent node, ``h`` is the
    conductance per area (one number, or one per dependent node; for heat W/(m^2 K)) and ``area`` the share
    of the joint that belongs to the node. Add the result to the conductivity matrix of the two bodies.

    ``G`` is ``relation.nodal_from_area_basis``: ``area`` holds the integrals of the functions that the tie builder
    made its weights with, so the jump must be written in those functions too. Then a uniform jump gives the nodal
    forces of a uniform flux (nothing at a corner of a six-node facet, a third of its area at a mid-side node) and a
    uniform flux crosses the joint exactly. A relation that does not say what its ``area`` belongs to raises
    ``joint_basis_missing``. With ``lumped=True`` such a relation is taken with ``G = I``, each node with its
    area for itself: right for single nodes joined one to one, but on six-node facets the flux through the joint
    was measured wrong by up to 6 percent.

    A relation whose weights do not hand a uniform flux over (``exact_transfer`` False: a tie by collocation) raises
    ``joint_needs_mortar`` unless ``lumped=True``. On blocks of 2 and 3 facets per side the change of basis alone leaves
    the total heat wrong by up to 0.6 percent, the flux beside the joint by up to 29 percent and the jump by up to 13.
    """
    if not isinstance(relation, NodeRelation):
        raise _bad_relation("joint_conductance takes a NodeRelation")
    m, n = relation.n_dependent, relation.n_nodes
    h = np.asarray(h, dtype=np.float64)
    if h.ndim == 0:
        h = np.full(m, float(h))
    if h.shape != (m,) or not np.all(np.isfinite(h)) or np.any(h < 0.0):
        raise InputError(f"the conductance must be one number or {m} numbers, none negative", code="bad_vector")
    if np.any(relation.area < 0.0):
        raise _bad_relation("a dependent node of the relation has a negative area, so the joint would conduct backwards",
                            nodes=relation.dependent[relation.area < 0.0][:20].tolist())
    basis = relation.nodal_from_area_basis
    if basis is None and not lumped:
        raise NotSupportedError(
            "the relation does not say which functions its areas are the integrals of, so a uniform flux would not cross the joint exactly",
            code="joint_basis_missing",
            hint="build the relation with mortar weights (option tie_method 'mortar'), give it its nodal_from_area_basis, or pass "
                 "lumped=True to join each node by its own area",
        )
    if not relation.exact_transfer and not lumped:
        raise NotSupportedError(
            "the weights of the relation do not hand a uniform flux over (a tie by collocation), so the flux through the joint and the "
            "jump across it would be wrong on meshes that do not match",
            code="joint_needs_mortar",
            hint="build the relation with mortar weights (option tie_method 'mortar'), or pass lumped=True to join each node by "
                 "its own area and accept the error",
        )
    jump = sp.csr_array((np.ones(m), (np.arange(m), relation.dependent)), shape=(m, n)) - relation.weights
    if basis is not None and not lumped:
        # rows that mix nodes name only nodes with a plain row, so one substitution is the whole inverse
        jump = sp.diags_array(1.0 / basis.diagonal()) @ (jump - _off_diagonal(basis) @ jump)
    out = sp.csr_array(jump.T @ sp.diags_array(h * relation.area) @ jump)
    out.sort_indices()
    return out
