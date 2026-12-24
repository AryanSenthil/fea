"""Assembly of TET10 element tangents into a sparse matrix with a sparsity pattern built once per mesh.

The pattern is kept at node level (one 3 x 3 block per pair of coupled nodes). Element matrices are
added into a ``(9, n_blocks)`` array, row ``3 i + j`` holding component (i, j) of every block; a
matrix in SciPy CSR (float64, both triangles, sorted indices) is then a single gather from it.
Sub-matrices on chosen rows and columns (free-free, free-fixed) get their own gather, so the Newton
loop never slices a sparse matrix.

A tangent made by the GPU element kernel is a ``fea.nonlinear.gpu_element.DeviceBlocks`` instead of the array;
``SubPattern.matrix`` and ``TangentPattern.diagonal`` take both and answer with host data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from fea.core.errors import InputError


@dataclass(frozen=True)
class SubPattern:
    """CSR structure of a sub-matrix and where its values sit in the block array."""

    shape: tuple[int, int]
    indptr: np.ndarray
    indices: np.ndarray
    source: np.ndarray  # index into blocks.reshape(-1) of every stored value

    def matrix(self, blocks: Any) -> sp.csr_matrix:
        """The sub-matrix for the given block values (a host array or a tangent on the card)."""
        values = blocks.reshape(-1)[self.source] if isinstance(blocks, np.ndarray) else blocks.gather(self)
        m = sp.csr_matrix((values, self.indices, self.indptr), shape=self.shape)
        m.has_sorted_indices = True
        return m


class TangentPattern:
    """Sparsity pattern of the structural tangent of a TET10 mesh (dof = 3 * node + component)."""

    def __init__(self, tets: np.ndarray, n_nodes: int):
        tets = np.asarray(tets, dtype=np.int64)
        if tets.ndim != 2 or tets.shape[1] != 10:
            raise InputError("tets must have shape (n, 10)")
        self.n_nodes = int(n_nodes)
        self.n_dof = 3 * self.n_nodes
        key = tets[:, :, None] * self.n_nodes + tets[:, None, :]
        uniq, inverse = np.unique(key.reshape(-1), return_inverse=True)
        #: block index of local node pair (a, b) of every element
        self.slot = np.ascontiguousarray(inverse.reshape(len(tets), 10, 10), dtype=np.intp)
        self.n_blocks = int(uniq.size)
        rows = uniq // self.n_nodes
        self.indices = (uniq % self.n_nodes).astype(np.int32)  # column node of each block, sorted within a row
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=self.n_nodes))]).astype(np.int64)
        self._full: SubPattern | None = None

    @property
    def nnz(self) -> int:
        """Stored entries of the full matrix."""
        return 9 * self.n_blocks

    def new_blocks(self) -> np.ndarray:
        """A zeroed block array to assemble into."""
        return np.zeros((9, self.n_blocks))

    def add(self, blocks: np.ndarray, elems, kc: np.ndarray) -> None:
        """Add element matrices given as ``kc[i, j, e, a, b]`` (component-major) for elements ``elems``."""
        slot = self.slot[elems].reshape(-1)
        for i in range(3):
            for j in range(3):
                np.add.at(blocks[3 * i + j], slot, kc[i, j].reshape(-1))

    def diagonal(self, blocks: Any) -> np.ndarray:
        """The diagonal entries of the full matrix (nodes without elements left out), for a host array or a tangent on the card."""
        rows = np.repeat(np.arange(self.n_nodes), np.diff(self.indptr))
        slots = np.flatnonzero(rows == self.indices)
        return blocks[np.array([[0], [4], [8]]), slots].T.reshape(-1) if isinstance(blocks, np.ndarray) else blocks.diagonal(slots)

    def add_matrices(self, blocks: np.ndarray, elems, ke: np.ndarray) -> None:
        """Add element matrices given as ``ke[e, 30, 30]`` in dof order (3 * local node + component)."""
        n = ke.shape[0]
        self.add(blocks, elems, np.ascontiguousarray(ke.reshape(n, 10, 3, 10, 3).transpose(2, 4, 0, 1, 3)))

    def _dof_entries(self):
        """Row, column and source index of every stored value of the full matrix, in CSR order."""
        nb = self.n_blocks
        per_node = np.diff(self.indptr)
        row_node = np.repeat(np.arange(self.n_nodes, dtype=np.int64), per_node)
        local = np.arange(nb, dtype=np.int64) - self.indptr[row_node]
        indptr = np.concatenate([[0], np.cumsum(np.repeat(3 * per_node, 3))]).astype(np.int64)
        cols = np.empty(9 * nb, dtype=np.int32)
        source = np.empty(9 * nb, dtype=np.int64)
        block = np.arange(nb, dtype=np.int64)
        for i in range(3):
            start = indptr[3 * row_node + i] + 3 * local
            for j in range(3):
                cols[start + j] = 3 * self.indices + j
                source[start + j] = (3 * i + j) * nb + block
        return indptr, cols, source

    def full(self) -> SubPattern:
        """The pattern of the whole matrix (cached)."""
        if self._full is None:
            indptr, cols, source = self._dof_entries()
            self._full = SubPattern((self.n_dof, self.n_dof), indptr, cols, source)
        return self._full

    def to_csr(self, blocks: np.ndarray) -> sp.csr_matrix:
        """The full tangent as CSR."""
        return self.full().matrix(blocks)

    def submatrix(self, rows: np.ndarray, cols: np.ndarray) -> SubPattern:
        """Pattern of the sub-matrix on sorted dof index arrays ``rows`` and ``cols``."""
        indptr, col_all, source = self._dof_entries()
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        row_new = np.full(self.n_dof, -1, dtype=np.int64)
        row_new[rows] = np.arange(rows.size)
        col_new = np.full(self.n_dof, -1, dtype=np.int32)
        col_new[cols] = np.arange(cols.size, dtype=np.int32)
        row_all = np.repeat(np.arange(self.n_dof, dtype=np.int64), np.diff(indptr))
        keep = (row_new[row_all] >= 0) & (col_new[col_all] >= 0)
        counts = np.bincount(row_new[row_all[keep]], minlength=rows.size)
        sub_indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        return SubPattern((int(rows.size), int(cols.size)), sub_indptr, col_new[col_all[keep]], source[keep])
