"""Supports along oblique directions for the Newton driver: local axes at the nodes they hold.

``fea.fem.constraints.build_constraints`` describes the supports as ``u = u0 + T u_f``. ``T`` has
orthonormal columns and couples only the three displacements of one node, so it is a rotation of the
axes at each node held along an oblique direction (a sliding support on a tilted plane), followed by
removing single degrees of freedom. The driver therefore works in rotated nodal axes,

    u = Q u_local,     Q block diagonal: a 3 x 3 rotation at each such node, the identity elsewhere,

where every support is again a single fixed or prescribed degree of freedom. The columns of each
rotation are the node's free directions, in the order of the columns of ``T``, then its held directions.
The free unknowns are then exactly ``u_f`` in the same order, and

    K_local[free, free] = T^T K T,      f_local[free] = T^T f,      u = u0 + T u_f,

which is the reduction of the linear path (``Constraints.reduce`` and ``expand``); a test holds the two
together. Rotating the tangent touches only the 3 x 3 blocks of the rotated nodes, so it costs far less
than the sparse products ``T^T K T``. Reactions live on the held local directions and are rotated back.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from fea.core.errors import InputError, NotSupportedError
from fea.fem.mpc import TiedConstraints
from fea.nonlinear.assembly import TangentPattern

#: The local axes of a node must be orthonormal to this (largest entry of Q^T Q - I).
ORTHONORMAL_TOL = 1.0e-10


def _complement(t: np.ndarray) -> np.ndarray:
    """Two unit vectors (n, 2, 3) that complete each unit vector (n, 3) to a right-handed orthonormal triad."""
    k = np.abs(t).argmin(axis=1)
    a = np.eye(3)[k] - np.take_along_axis(t, k[:, None], axis=1) * t
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return np.stack([a, np.cross(t, a)], axis=1)


class NodalFrame:
    """Local axes at some nodes: ``u = Q u_local`` with a 3 x 3 rotation ``q[k]`` at node ``nodes[k]``."""

    def __init__(self, nodes: np.ndarray, q: np.ndarray, n_nodes: int):
        self.nodes = np.asarray(nodes, dtype=np.int64)
        self.q = np.asarray(q, dtype=np.float64)
        self.n_nodes = int(n_nodes)
        error = np.abs(np.einsum("nki,nkj->nij", self.q, self.q) - np.eye(3)).max() if self.nodes.size else 0.0
        if error > ORTHONORMAL_TOL:
            raise InputError(f"the local axes of the supports are not orthonormal (error {error:.1e})",
                             hint="the constraint map T must have orthonormal columns")
        self._left: tuple[np.ndarray, np.ndarray] | None = None
        self._right: tuple[np.ndarray, np.ndarray] | None = None

    def bind(self, pattern: TangentPattern) -> NodalFrame:
        """Find the tangent blocks whose row or column node has local axes (once per mesh)."""
        where = np.full(self.n_nodes, -1, dtype=np.int64)
        where[self.nodes] = np.arange(self.nodes.size)
        row_node = np.repeat(np.arange(pattern.n_nodes, dtype=np.int64), np.diff(pattern.indptr))
        left = np.flatnonzero(where[row_node] >= 0)
        right = np.flatnonzero(where[pattern.indices] >= 0)
        self._left = (left, self.q[where[row_node[left]]])
        self._right = (right, self.q[where[pattern.indices[right]]])
        return self

    def to_local(self, v: np.ndarray) -> np.ndarray:
        """``Q^T v`` for a vector over all degrees of freedom (a copy)."""
        out = np.array(v, dtype=np.float64).reshape(-1, 3)
        out[self.nodes] = np.einsum("nki,nk->ni", self.q, out[self.nodes])
        return out.reshape(-1)

    def to_global(self, v: np.ndarray) -> np.ndarray:
        """``Q v`` for a vector over all degrees of freedom (a copy)."""
        out = np.array(v, dtype=np.float64).reshape(-1, 3)
        out[self.nodes] = np.einsum("nik,nk->ni", self.q, out[self.nodes])
        return out.reshape(-1)

    def rotate_blocks(self, blocks: Any) -> None:
        """``Q^T K Q`` in place on a block array of ``TangentPattern`` (row ``3 i + j`` = component (i, j)) or a tangent on the card."""
        if self._left is None or self._right is None:
            raise InputError("NodalFrame.bind(pattern) must be called before rotate_blocks")
        if not isinstance(blocks, np.ndarray):  # fea.nonlinear.gpu_element.DeviceBlocks
            blocks.rotate(*self._left, left=True)
            blocks.rotate(*self._right, left=False)
            return
        idx, q = self._left
        k = blocks[:, idx].T.reshape(-1, 3, 3)
        blocks[:, idx] = np.einsum("nki,nkj->nij", q, k).reshape(-1, 9).T
        idx, q = self._right
        k = blocks[:, idx].T.reshape(-1, 3, 3)
        blocks[:, idx] = np.einsum("nik,nkj->nij", k, q).reshape(-1, 9).T


@dataclass
class Supports:
    """Every support as a single degree of freedom in the driver's nodal axes."""

    fixed: np.ndarray  # held degrees of freedom (sorted), in local axes where ``frame`` rotates a node
    values: np.ndarray  # their prescribed displacement at load factor 1, m
    frame: NodalFrame | None  # None when no support is oblique
    n_free: int


def _coupled() -> NotSupportedError:
    """The refusal of a map that makes the displacement of one node depend on another node."""
    return NotSupportedError(
        "these constraints couple the displacements of different nodes",
        code="multi_point_constraints",
        hint="the in-house nonlinear solver takes supports that act on one node at a time (fixed, prescribed, "
             "frictionless on a plane)",
    )


def _selected(t: Any) -> np.ndarray | None:
    """The degree of freedom behind each unknown when ``T`` only picks single ones out; None for any other map."""
    t = sp.csr_array(t)
    if not t.has_canonical_format or (t.data == 0.0).any():
        t = t.copy()
        t.sum_duplicates()
        t.eliminate_zeros()
    if t.nnz != t.shape[1] or np.any(t.data != 1.0) or np.any(np.diff(t.indptr) > 1):
        return None
    if np.any(np.bincount(t.indices, minlength=t.shape[1]) != 1):
        return None
    rows = np.empty(t.shape[1], dtype=np.int64)
    rows[t.indices] = np.flatnonzero(np.diff(t.indptr))
    return rows


def supports_from_constraints(constraints: Any, n_dof: int) -> Supports:
    """Read a ``fea.fem.constraints.Constraints`` map as single-dof supports in rotated nodal axes.

    A map that couples nodes raises ``NotSupportedError`` (``multi_point_constraints``), whether its supports
    are oblique or not; so does every map with ties (``fea.fem.mpc.TiedConstraints``).
    """
    if int(constraints.n_dof) != n_dof:
        raise InputError(f"the constraints are for {constraints.n_dof} degrees of freedom, the mesh has {n_dof}")
    if isinstance(constraints, TiedConstraints):
        raise _coupled()
    u0 = np.asarray(constraints.u0, dtype=np.float64).reshape(-1)
    general = np.asarray(constraints.general_nodes, dtype=np.int64)
    # nodes in no element are not unknowns of the map either: they are held at zero
    unused = np.asarray(getattr(constraints, "unused_nodes", ()), dtype=np.int64)
    held = np.zeros(n_dof, dtype=bool)
    held[np.asarray(constraints.fixed_dofs, dtype=np.int64)] = True
    held.reshape(-1, 3)[unused] = True
    if general.size == 0:
        if constraints.free_dofs is not None:  # the map's own list of unknowns decides
            held[:] = True
            held[np.asarray(constraints.free_dofs, dtype=np.int64)] = False
        fixed = np.flatnonzero(held)
        if constraints.T.shape[0] != n_dof:
            raise InputError(f"the constraint map T has {constraints.T.shape[0]} rows, the mesh has {n_dof} degrees of freedom")
        unknowns = _selected(constraints.T)  # the lists above say nothing about what T does with the unknowns
        if unknowns is None:
            raise _coupled()
        if n_dof - fixed.size != int(constraints.n_free):
            raise InputError(f"the constraint map has {constraints.n_free} unknowns but the supports leave "
                             f"{n_dof - fixed.size} free")
        if np.any(held[unknowns]):
            raise InputError("the unknowns of the constraint map are not the degrees of freedom that the supports leave free")
        return Supports(fixed, u0[fixed], None, n_dof - fixed.size)

    n_nodes = n_dof // 3
    t = sp.csc_array(constraints.T)
    t.sort_indices()
    n_free = int(t.shape[1])
    per_column = np.diff(t.indptr)
    if n_free and per_column.min() == 0:
        raise InputError("the constraint map T has an empty column")
    col_node = t.indices[t.indptr[:-1]] // 3 if n_free else np.zeros(0, dtype=np.int64)
    if np.any(t.indices // 3 != np.repeat(col_node, per_column)) or np.any(np.diff(col_node) < 0):
        raise _coupled()
    free_per_node = np.bincount(col_node, minlength=n_nodes)
    col_start = np.cumsum(free_per_node) - free_per_node

    # local axes of the oblique nodes: free directions (columns of T) first, then the held directions
    where = np.full(n_nodes, -1, dtype=np.int64)
    where[general] = np.arange(general.size)
    q = np.zeros((general.size, 3, 3))
    rows = np.repeat(t.indices, 1)
    cols = np.repeat(np.arange(n_free), per_column)
    mine = where[rows // 3] >= 0
    r, c = rows[mine], cols[mine]
    q[where[r // 3], r % 3, c - col_start[r // 3]] = t.data[mine]
    count = free_per_node[general]
    two, one, none = count == 2, count == 1, count == 0
    if np.any(count > 2):
        raise InputError("a node listed as oblique has three free directions")
    q[two, :, 2] = np.cross(q[two, :, 0], q[two, :, 1])
    if one.any():
        rest = _complement(q[one, :, 0])
        q[one, :, 1], q[one, :, 2] = rest[:, 0], rest[:, 1]
    q[none] = np.eye(3)
    frame = NodalFrame(general, q, n_nodes)

    local = np.arange(3)[None, :] >= count[:, None]  # (m, 3): local directions that are held
    held.reshape(-1, 3)[general] = local
    fixed = np.flatnonzero(held)
    if n_dof - fixed.size != n_free:
        raise InputError(f"the constraint map has {n_free} unknowns but the supports leave {n_dof - fixed.size} free")
    return Supports(fixed, frame.to_local(u0)[fixed], frame, n_free)
