"""The matrix products behind the dispatcher's error measures, on the GPU and bit-reproducible from run to run."""

from __future__ import annotations

from functools import cached_property

import cupy as cp
import cupyx.scipy.sparse as csp

from fea.solvers.gpu.factorization import _launch, row_products


class DeviceMatrix:
    """A float64 CSR matrix on one GPU: ``A @ X`` with ``|A| @ |X|``, and its row norms, without a copy of its values.

    The products run in a kernel that adds each row in a fixed order, because cuSPARSE's are not bit-reproducible.
    Nothing here waits for the card: ``norm`` and ``row_top`` are arrays of one number, read with the measures.
    """

    #: Columns measured together: enough to share the waits, few enough to need little memory next to a factor.
    columns_at_once = 8

    def __init__(self, matrix: csp.csr_matrix) -> None:
        self.matrix = matrix
        self.device = int(matrix.data.device.id)

    def products(self, X: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
        """``A @ X`` and ``|A| @ |X|`` for X of shape (n, k), from one pass over the matrix per column."""
        n, count = X.shape
        out, out_abs = (cp.empty((n, count), dtype=cp.float64, order="F") for _ in range(2))
        for k in range(count):
            row_products(self.matrix, cp.ascontiguousarray(X[:, k]), out[:, k], out_abs[:, k])
        return out, out_abs

    @cached_property
    def _row_norms(self) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        n = self.matrix.shape[0]
        tops, sums = cp.empty(n, dtype=cp.float64), cp.empty(n, dtype=cp.float64)
        _launch("csr_row_norms", n, (self.matrix.indptr.astype(cp.int32, copy=False), self.matrix.data, tops, sums))
        return tops, tops.max(), sums.max()

    @property
    def row_norm(self) -> cp.ndarray:
        """The largest magnitude in each row."""
        return self._row_norms[0]

    @property
    def row_top(self) -> cp.ndarray:
        """The largest magnitude of all, as an array of one number."""
        return self._row_norms[1]

    @property
    def norm(self) -> cp.ndarray:
        """The infinity norm (the largest row sum of magnitudes), as an array of one number."""
        return self._row_norms[2]
