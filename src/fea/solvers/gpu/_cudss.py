"""A thin, stateful wrapper over ``nvmath.bindings.cudss`` (the cuDSS C API, one to one).

The high-level ``nvmath.sparse.advanced.DirectSolver`` fixes the right-hand-side shape at construction,
invalidates the plan when a GPU matrix is replaced, and exposes neither deterministic mode nor the
pivot statistics we report. The raw bindings have none of those limits, so this module owns the
handle, the config and data objects and the matrix wrappers directly.

One ``CudssHandle`` belongs to one CUDA device and must be used by one thread at a time (cuDSS is not
thread safe per handle). All arrays handed in must be CuPy arrays on that device.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

import cupy as cp
import numpy as np
from nvmath.bindings import cudss

from fea.core.errors import InputError, SolverError, ToolMissingError
from fea.solvers.base import private_name_error
from fea.solvers.options import ND_LEVELS, OPTIONS

log = logging.getLogger(__name__)

#: The nvmath-python version this module was written for (the pin in pyproject.toml). One private name of it is
#: called: its search for the cuDSS threading layer. See ``_nvmath_threading_search``.
NVMATH_WRITTEN_FOR = "1.1.0"
_NVMATH_SEARCH = ("nvmath.sparse.advanced.direct_solver", "get_threading_lib")
#: Full path of the threading layer, given by hand: with it nvmath is not asked.
THREADING_LIB_ENV = "CUDSS_THREADING_LIB"

# cudaDataType_t codes (library_types.h); cuDSS takes them for offsets, indices and values.
_CUDA_TYPE = {"float32": 0, "float64": 1, "int32": 10, "int64": 24}

MATRIX_TYPES = {
    "spd": cudss.MatrixType.SPD,  # Cholesky, no numerical pivoting
    "symmetric": cudss.MatrixType.SYMMETRIC,  # LDL^T, Bunch-Kaufman inside each supernode
    "general": cudss.MatrixType.GENERAL,  # LDU, partial pivoting inside each supernode
}
REORDERINGS = {
    "default": cudss.ReorderingAlg.DEFAULT,  # nested dissection (METIS based)
    "nd": cudss.ReorderingAlg.NESTED_DISSECTION,
    "amd": cudss.ReorderingAlg.AMD,
}
PIVOTS = {
    "auto": cudss.PivotType.PIVOT_AUTO,
    "none": cudss.PivotType.PIVOT_NONE,
    "diagonal": cudss.PivotType.PIVOT_DIAGONAL,
    "local_block": cudss.PivotType.PIVOT_LOCAL_BLOCK,
    "bunch_kaufman": cudss.PivotType.PIVOT_BUNCH_KAUFMAN,
}

_PINNED_LIBS: dict[str, Any] = {}  # keeps the threading layer DLL loaded for the life of the process


@dataclass
class CudssOptions:
    """cuDSS settings. ``None`` keeps the library default."""

    reordering: str = "default"
    pivot: str = "auto"
    pivot_threshold: float | None = None
    pivot_eps: float | None = None  # library default: 1e-5 (float32), 1e-13 (float64)
    host_threads: int | None = None  # threads for reordering and symbolic factorisation
    deterministic: bool = False  # bit-identical reruns; slower, and about four times the device memory
    hybrid_memory: bool = False  # keep part of the factor in host memory
    hybrid_device_memory_limit: int | None = None  # bytes; only with hybrid_memory
    nd_levels: int | None = None
    use_superpanels: bool | None = None


def _nvmath_threading_search() -> Any:
    """nvmath's own search for cuDSS's threading layer, a function outside its public interface; a clear error without it.

    nvmath exports no call that gives the path: its ``DirectSolver`` finds and loads the layer for itself only.
    The module is read from ``sys.modules`` because the package attribute of the same name is a function. An
    nvmath that does not have the function gives ``ToolMissingError``, which names the installed version and the
    one this module was written for; ``_threading_library`` turns it into a warning.
    """
    module, name = _NVMATH_SEARCH
    try:
        import nvmath.sparse.advanced  # noqa: F401  (loads the module below)

        search = getattr(sys.modules[module], name, None)
    except (ImportError, KeyError):  # the module itself is gone or has another name
        search = None
    if not callable(search):
        raise private_name_error(
            "nvmath-python", NVMATH_WRITTEN_FOR, f"{module}.{name}", used_by="the search for the cuDSS threading layer",
            hint=f"install nvmath-python[cu13]=={NVMATH_WRITTEN_FOR} (the pin in pyproject.toml), or set "
                 f"{THREADING_LIB_ENV} to the full path of the cuDSS threading layer (cudss_mtlayer_*.dll, next "
                 "to the cuDSS library)",
        )
    return search


def _threading_library() -> str | None:
    """Path of cuDSS's OpenMP threading layer, found next to the cuDSS library itself; None when there is none.

    The layer only makes the reordering faster, so nothing here refuses the solver: when this nvmath has no
    search to ask, or the search fails or finds nothing, cuDSS reorders on one thread and a warning says why.
    """
    env = os.environ.get(THREADING_LIB_ENV)
    if env:
        return env
    try:
        return _nvmath_threading_search()()
    except ToolMissingError as exc:  # another nvmath than the one this module was written for
        log.warning("%s; %s", exc.message, exc.hint)
    except Exception as exc:  # the search itself failed (the files, not the layout of nvmath)
        log.warning("the search for the cuDSS threading layer failed: %s", exc)
    return None


def _pin(library: str) -> str | None:
    """Keep the threading layer loaded: cudssDestroy would otherwise unload it while still in use."""
    if not sys.platform.startswith("win"):
        return library
    if library in _PINNED_LIBS:
        return library
    try:
        _PINNED_LIBS[library] = ctypes.WinDLL(library, winmode=0)
    except OSError as exc:
        log.warning("could not load the cuDSS threading layer %s: %s", library, exc)
        return None
    return library


def _set_config(config: int, param: cudss.ConfigParam, value: Any) -> None:
    buf = np.array([value], dtype=cudss.get_config_param_dtype(param))
    try:
        cudss.config_set(config, param, buf.ctypes.data, buf.itemsize)
    except cudss.cuDSSError as exc:
        _raise_cudss(exc, f"the setting {param.name} = {value}", {"setting": param.name, "value": buf[0].item()})


#: The way out of a shortage of card memory that costs time only.
HYBRID_HINT = f"{OPTIONS} cudss_hybrid_memory with cudss_memory_limit_gib (much slower)"


def _raise_cudss(exc: Exception, what: str, details: dict[str, Any], *, offer_hybrid: bool = True) -> None:
    """Turn a cuDSS status into an engine error; allocation failures become an out-of-memory error.

    ``offer_hybrid``: name hybrid memory as a way out (not when it is on, nor beside the deterministic mode).
    """
    status = exc.args[0] if exc.args else str(exc)
    if "ALLOC_FAILED" in str(status):
        raise SolverError(
            f"cuDSS ran out of GPU memory during {what}",
            code="gpu_out_of_memory",
            hint="use a coarser mesh" + (f"; or {HYBRID_HINT}" if offer_hybrid else ""),
            details=details,
        ) from exc
    raise SolverError(f"cuDSS failed during {what}: {status}", code="cudss_error", details=details) from exc


class CudssHandle:
    """One sparse matrix on one GPU with its symbolic analysis and numeric factor."""

    def __init__(
        self,
        n: int,
        indptr: cp.ndarray,
        indices: cp.ndarray,
        values: cp.ndarray,
        *,
        matrix_type: str,
        options: CudssOptions | None = None,
    ) -> None:
        if matrix_type not in MATRIX_TYPES:
            raise InputError(f"unknown matrix type '{matrix_type}'", hint=f"choices: {', '.join(MATRIX_TYPES)}")
        opt = options or CudssOptions()
        if opt.reordering not in REORDERINGS:
            raise InputError(f"unknown reordering '{opt.reordering}'", hint=f"choices: {', '.join(REORDERINGS)}")
        if opt.pivot not in PIVOTS:
            raise InputError(f"unknown pivot type '{opt.pivot}'", hint=f"choices: {', '.join(PIVOTS)}")
        if opt.nd_levels is not None and not ND_LEVELS[0] <= opt.nd_levels <= ND_LEVELS[1]:  # 30 would end the process, with no error to catch
            raise InputError(f"nd_levels must be from {ND_LEVELS[0]} to {ND_LEVELS[1]}, got {opt.nd_levels}", code="solver_option_value",
                             hint="leave it out: cuDSS then chooses")
        if values.dtype.name not in ("float32", "float64"):
            raise InputError(f"cuDSS wrapper supports float32 and float64 values, not {values.dtype}")
        if indptr.dtype != indices.dtype or indptr.dtype.name not in ("int32", "int64"):
            raise InputError("CSR index arrays must both be int32 or both be int64")
        self.n = int(n)
        self.nnz = int(values.size)
        self.dtype = values.dtype
        self.matrix_type = matrix_type
        self.options = opt
        self.device_id = int(values.device.id)
        self._indptr, self._indices, self._values = indptr, indices, values  # keep the buffers alive
        self._rhs: dict[int, tuple[cp.ndarray, cp.ndarray, int, int]] = {}  # nrhs -> (b, x, b_ptr, x_ptr)
        self._user_perm: np.ndarray | None = None
        self.analysed = False
        self.factorized = False
        self.timings = {"analysis": 0.0, "factor": 0.0, "solve": 0.0}
        self.solve_count = 0

        self._handle = cudss.create()
        self._config = cudss.config_create()
        self._data = cudss.data_create(self._handle)
        lib = _threading_library()
        lib = _pin(lib) if lib else None
        self.threaded = lib is not None
        if lib:
            cudss.set_threading_layer(self._handle, lib)
        else:
            log.warning("no cuDSS threading layer found; reordering runs on one thread")
        _set_config(self._config, cudss.ConfigParam.REORDERING_ALG, REORDERINGS[opt.reordering])
        _set_config(self._config, cudss.ConfigParam.PIVOT_TYPE, PIVOTS[opt.pivot])
        if opt.pivot_threshold is not None:
            _set_config(self._config, cudss.ConfigParam.PIVOT_THRESHOLD, opt.pivot_threshold)
        if opt.pivot_eps is not None:
            _set_config(self._config, cudss.ConfigParam.PIVOT_EPSILON, opt.pivot_eps)
        if opt.host_threads is not None and self.threaded:
            _set_config(self._config, cudss.ConfigParam.HOST_NTHREADS, int(opt.host_threads))
        if opt.deterministic:
            _set_config(self._config, cudss.ConfigParam.DETERMINISTIC_MODE, 1)
        if opt.hybrid_memory:
            _set_config(self._config, cudss.ConfigParam.HYBRID_MEMORY_MODE, 1)
            if opt.hybrid_device_memory_limit is not None:
                _set_config(self._config, cudss.ConfigParam.HYBRID_DEVICE_MEMORY_LIMIT, int(opt.hybrid_device_memory_limit))
        if opt.nd_levels is not None:
            _set_config(self._config, cudss.ConfigParam.ND_NLEVELS, int(opt.nd_levels))
        if opt.use_superpanels is not None:
            _set_config(self._config, cudss.ConfigParam.USE_SUPERPANELS, int(opt.use_superpanels))

        itype = _CUDA_TYPE[indptr.dtype.name]
        self._a = cudss.matrix_create_csr(
            self.n, self.n, self.nnz, indptr.data.ptr, 0, indices.data.ptr, values.data.ptr,
            itype, itype, _CUDA_TYPE[self.dtype.name], MATRIX_TYPES[matrix_type],
            cudss.MatrixViewType.FULL, cudss.IndexBase.ZERO,
        )  # fmt: skip
        # Analysis and factorisation ignore the dense operands, but the API wants valid ones.
        self._buffers(1)

    # ------------------------------------------------------------------ helpers

    def _buffers(self, nrhs: int) -> tuple[cp.ndarray, cp.ndarray, int, int]:
        """Persistent right-hand-side and solution buffers (column major) for ``nrhs`` columns."""
        if nrhs not in self._rhs:
            for key in [k for k in self._rhs if k != 1]:  # keep the single-vector pair, drop older wide ones
                self._drop_buffers(key)
            b = cp.zeros((self.n, nrhs), dtype=self.dtype, order="F")
            x = cp.zeros((self.n, nrhs), dtype=self.dtype, order="F")
            vt = _CUDA_TYPE[self.dtype.name]
            b_ptr = cudss.matrix_create_dn(self.n, nrhs, self.n, b.data.ptr, vt, cudss.Layout.COL_MAJOR)
            x_ptr = cudss.matrix_create_dn(self.n, nrhs, self.n, x.data.ptr, vt, cudss.Layout.COL_MAJOR)
            self._rhs[nrhs] = (b, x, b_ptr, x_ptr)
        return self._rhs[nrhs]

    def _drop_buffers(self, nrhs: int) -> None:
        _, _, b_ptr, x_ptr = self._rhs.pop(nrhs)
        cudss.matrix_destroy(b_ptr)
        cudss.matrix_destroy(x_ptr)

    def _execute(self, phase: cudss.Phase, nrhs: int = 1) -> float:
        """Run one phase on the current stream and wait for it; returns wall seconds.

        A solve does not wait for the work queued before it (its time includes that work): on a card that
        another program uses, each wait takes about as long as the solve of a small system.
        """
        _, _, b_ptr, x_ptr = self._buffers(nrhs)
        stream = cp.cuda.get_current_stream()
        cudss.set_stream(self._handle, stream.ptr)
        if phase != cudss.Phase.SOLVE:
            stream.synchronize()
        t0 = time.perf_counter()
        try:
            cudss.execute(self._handle, phase, self._config, self._data, self._a, x_ptr, b_ptr)
            stream.synchronize()
        except cudss.cuDSSError as exc:
            _raise_cudss(exc, phase.name.lower(), {"n": self.n, "nnz": self.nnz, "dtype": self.dtype.name, **self._estimates_safe()},
                         offer_hybrid=not (self.options.hybrid_memory or self.options.deterministic))
        return time.perf_counter() - t0

    def _get(self, param: cudss.DataParam, dtype: Any, count: int = 1) -> np.ndarray:
        out = np.zeros(count, dtype=dtype)
        written = np.zeros(1, dtype=np.uint64)
        cudss.data_get(self._handle, self._data, param, out.ctypes.data, out.nbytes, written.ctypes.data)
        return out

    def _estimates_safe(self) -> dict[str, int]:
        try:
            return self.memory_estimates()
        except Exception:
            return {}

    # ------------------------------------------------------------------ settings

    def set_emulation_bits(self, bits: int) -> None:
        """Use cuDSS's emulated float64 factorisation kernels keeping at least ``bits`` mantissa bits."""
        if self.dtype.name != "float64":
            raise InputError("float64 emulation needs a float64 matrix")
        _set_config(self._config, cudss.ConfigParam.EMULATION_MANTISSA_BIT_COUNT, int(bits))
        self.factorized = False

    def set_user_permutation(self, perm: np.ndarray) -> None:
        """Give the fill-reducing ordering (from ``permutation()`` of another handle) instead of computing one."""
        self._user_perm = np.ascontiguousarray(perm, dtype=self._indptr.dtype)  # cuDSS keeps the pointer
        if self._user_perm.size != self.n:
            raise InputError("the permutation must have one entry per row")
        cudss.data_set(self._handle, self._data, cudss.DataParam.USER_PERM, self._user_perm.ctypes.data, self._user_perm.nbytes)
        self.analysed = self.factorized = False

    def permutation(self) -> np.ndarray:
        """The fill-reducing ordering found by the analysis (row and column orderings are equal)."""
        return self._get(cudss.DataParam.PERM_REORDER_ROW, self._indptr.dtype, self.n)

    # ------------------------------------------------------------------ phases

    def analyse(self) -> float:
        """Reordering and symbolic factorisation (host side, threaded). Needed once per sparsity pattern."""
        dt = self._execute(cudss.Phase.ANALYSIS)
        self.analysed = True
        self.factorized = False
        self.timings["analysis"] = dt
        return dt

    def factorize(self) -> float:
        """Numeric factorisation of the current values. Reuses the analysis."""
        if not self.analysed:
            self.analyse()
        dt = self._execute(cudss.Phase.FACTORIZATION)
        self.timings["factor"] = dt
        self.factorized = True
        return dt

    def set_values(self, values: cp.ndarray) -> None:
        """Overwrite the matrix values in place (same sparsity pattern); the factor becomes stale."""
        if values.size != self.nnz:
            raise InputError(f"expected {self.nnz} values for the stored sparsity pattern, got {values.size}")
        self._values[...] = values
        self.factorized = False

    def solve(self, b: cp.ndarray) -> cp.ndarray:
        """Solve with the factor. ``b`` is (n,) or (n, k) in the factor's dtype.

        Returns a view of an internal buffer that the next call overwrites: copy or convert it first.
        """
        if not self.factorized:
            raise SolverError("solve called before factorize", code="solver_state")
        nrhs = 1 if b.ndim == 1 else int(b.shape[1])
        buf_b, buf_x, _, _ = self._buffers(nrhs)
        buf_b[...] = b.reshape(self.n, nrhs)
        self.timings["solve"] += self._execute(cudss.Phase.SOLVE, nrhs)
        self.solve_count += 1
        return buf_x[:, 0] if b.ndim == 1 else buf_x

    # ------------------------------------------------------------------ queries

    def info(self) -> int:
        """0 on success; for SPD the 1-based index (reordered) of the first non-positive pivot."""
        return int(self._get(cudss.DataParam.INFO, np.int32)[0])

    def factor_nnz(self) -> int:
        return int(self._get(cudss.DataParam.LU_NNZ, np.int64)[0])

    def perturbed_pivots(self) -> int:
        """Number of 1x1 pivots cuDSS replaced by +/- pivot_eps (static pivoting)."""
        return int(self._get(cudss.DataParam.NPIVOTS, self._indptr.dtype)[0])

    def inertia(self) -> tuple[int, int]:
        """(positive, negative) pivot counts of a symmetric indefinite factor."""
        pos, neg = self._get(cudss.DataParam.INERTIA, self._indptr.dtype, 2)
        return int(pos), int(neg)

    def memory_estimates(self) -> dict[str, int]:
        """cuDSS's own byte estimates, available after analysis."""
        e = self._get(cudss.DataParam.MEMORY_ESTIMATES, np.int64, 16)
        return {
            "permanent_device_bytes": int(e[0]),
            "peak_device_bytes": int(e[1]),
            "permanent_host_bytes": int(e[2]),
            "peak_host_bytes": int(e[3]),
            "hybrid_min_device_bytes": int(e[4]),
            "hybrid_max_host_bytes": int(e[5]),
        }

    # ------------------------------------------------------------------ cleanup

    def free(self) -> None:
        """Release the factor and every cuDSS object. Safe to call twice."""
        if self._handle is None:
            return
        try:
            cp.cuda.get_current_stream().synchronize()
            for key in list(self._rhs):
                self._drop_buffers(key)
            cudss.matrix_destroy(self._a)
            cudss.data_destroy(self._handle, self._data)
            cudss.config_destroy(self._config)
            cudss.destroy(self._handle)
        finally:
            self._handle = self._config = self._data = self._a = None
            self._indptr = self._indices = self._values = None
            self.analysed = self.factorized = False

    def __del__(self) -> None:  # last resort; callers should call free()
        try:
            if getattr(self, "_handle", None) is not None:
                with cp.cuda.Device(self.device_id):
                    self.free()
        except Exception:
            pass
