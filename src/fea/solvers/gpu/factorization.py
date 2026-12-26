"""cuDSS factorisations that stay on the GPU: ``CudssSolver`` and ``GpuFactorization``.

Three factor precisions:

* ``"double"``: native float64 factorisation. Exact, and slow on cards with weak float64 (RTX A6000).
* ``"mixed"``: float32 factorisation of a float32 copy of the matrix. Fast, half the memory, and only a
  preconditioner: pair it with ``solve_refined`` (float64 PCG or GMRES on the GPU).
* ``"emulated"``: float64 matrix factorised with cuDSS's emulated float64 kernels. Near float64 accuracy
  at a cost between the other two; exact when ``emulation_bits >= 53``.

What cuDSS does with pivoting (cuDSS 1.0 documentation and measurements here):

* SPD -> Cholesky with no numerical pivoting. A non-positive pivot is reported through ``info`` and
  turns the factor into NaN; this module raises instead of handing back a broken factor.
* symmetric indefinite -> LDL^T with Bunch-Kaufman 1x1 and 2x2 pivots chosen *inside each supernode
  only*; there are no delayed pivots. A pivot smaller than ``pivot_eps`` is replaced by +/- ``pivot_eps``
  and counted in ``stats["perturbed_pivots"]``.
* general -> LDU with partial pivoting inside each supernode plus matching and scaling.

cuDSS's symmetric type fails in the analysis (INTERNAL_ERROR 6) when an entry of the lower triangle has no
stored mirror entry in the upper one, which happens when an assembly drops entries that cancel to exactly
zero on one side and to 1e-17 on the other. ``GpuFactorization`` looks for such entries and stores the missing
mirrors as explicit zeros (``stats["mirrored_entries"]``); the matrix keeps its values.

For shift-invert solves on ``K - sigma M`` this means: the factor is exact only while
``perturbed_pivots == 0``. When cuDSS perturbed pivots the factor is still a good preconditioner, so the
answer has to come from the float64 Krylov loop (``solve_refined``), and the reported inertia (the count
of eigenvalues below the shift) is then only approximate.
"""

from __future__ import annotations

import logging
import time
import weakref
from functools import partial
from typing import Any

import cupy as cp
import cupyx.scipy.sparse as csp
import numpy as np
import psutil
import scipy.sparse as sp

from fea.core.config import settings
from fea.core.errors import ConvergenceError, InputError, NotSupportedError, SolverError
from fea.core.gpu import resolve_device
from fea.solvers.base import SolveResult
from fea.solvers.gpu._cudss import HYBRID_HINT, CudssHandle, CudssOptions
from fea.solvers.gpu.krylov import GMRES_RESTART, KrylovResult, gmres_gpu, pcg_gpu, require_gpu
from fea.solvers.low_memory import gib
from fea.solvers.options import OPTIONS

log = logging.getLogger(__name__)

PRECISIONS = ("double", "mixed", "emulated")
#: Mantissa bits kept by the emulated float64 kernels; 53 is full double precision.
EMULATION_BITS_DEFAULT = 53
#: Bit-identical reruns cost about 1.2-1.7x the time of a factorisation, 4-5x per solve, and about four times the
#: device memory (3.8 times what was used, 4.5 times cuDSS's estimate, on blocks of 70,000 to 105,000 unknowns), so
#: they are opt-in.
DETERMINISTIC_DEFAULT = False
#: Refuse to factorise when cuDSS's peak estimate exceeds this share of the free device memory.
MEMORY_SAFETY_FRACTION = 0.95
#: Hybrid memory puts the factor into host memory: refuse when it would take more than this share of what is free there.
HOST_MEMORY_FRACTION = 0.9
#: Classical refinement steps ``solve`` adds when an exact factor had perturbed pivots.
PERTURBED_PIVOT_REFINE_STEPS = 2
DEFAULT_TOL = 1e-10
DEFAULT_MAXITER = 50
#: What replaces a float32 factor that broke down or stalled the refinement, in this order. The emulated
#: float64 kernels give direct-solve accuracy at a third of the native float64 factor time on this card;
#: native float64 is tried only when cuDSS refuses the emulated ones.
ESCALATION_PRECISIONS = ("emulated", "double")
ORDERING_NAMES = {"default": "nested_dissection", "nd": "nested_dissection", "amd": "amd"}
MAX_INT32 = 2**31 - 1
#: Unknowns of the throw-away system ``warm_up`` solves: large enough to take every code path, small enough to cost nothing.
WARM_UP_SIZE = 256

_KERNELS = r"""
extern "C" __global__ void csr_spmv(const int n, const int* indptr, const int* indices, const double* data,
                                    const double* x, double* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double s = 0.0;
        for (int k = indptr[i]; k < indptr[i + 1]; ++k) s += data[k] * x[indices[k]];
        y[i] = s;
    }
}
extern "C" __global__ void csr_abs_spmv(const int n, const int* indptr, const int* indices, const double* data,
                                        const double* x, double* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double s = 0.0;
        for (int k = indptr[i]; k < indptr[i + 1]; ++k) s += fabs(data[k]) * x[indices[k]];
        y[i] = s;
    }
}
extern "C" __global__ void scale_f64(const int n, const int* indptr, const int* indices, const double* data,
                                     const double* s, double* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) for (int k = indptr[i]; k < indptr[i + 1]; ++k) out[k] = s[i] * data[k] * s[indices[k]];
}
extern "C" __global__ void scale_f32(const int n, const int* indptr, const int* indices, const double* data,
                                     const double* s, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) for (int k = indptr[i]; k < indptr[i + 1]; ++k) out[k] = (float)(s[i] * data[k] * s[indices[k]]);
}
extern "C" __global__ void csr_products(const int n, const int* indptr, const int* indices, const double* data,
                                        const double* x, double* ax, double* abs_ax) {
    // one warp per row: each lane adds every 32nd entry, then the 32 sums are added in pairs, always in this order
    const int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (i >= n) return;
    double s = 0.0, t = 0.0;
    for (int k = indptr[i] + lane; k < indptr[i + 1]; k += 32) {
        const double p = data[k] * x[indices[k]];
        s += p;
        t += fabs(p);
    }
    for (int d = 16; d > 0; d /= 2) {
        s += __shfl_down_sync(0xffffffffu, s, d);
        t += __shfl_down_sync(0xffffffffu, t, d);
    }
    if (lane == 0) { ax[i] = s; abs_ax[i] = t; }
}
extern "C" __global__ void csr_row_norms(const int n, const int* indptr, const double* data, double* tops, double* sums) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double top = 0.0, sum = 0.0;
        for (int k = indptr[i]; k < indptr[i + 1]; ++k) { top = fmax(top, fabs(data[k])); sum += fabs(data[k]); }
        tops[i] = top;
        sums[i] = sum;
    }
}
extern "C" __global__ void missing_mirrors(const int n, const int* indptr, const int* indices, int* missing) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int count = 0;
    for (int k = indptr[i]; k < indptr[i + 1] && indices[k] < i; ++k) {  // columns are sorted: the lower triangle
        const int j = indices[k], end = indptr[j + 1];
        int lo = indptr[j], hi = end;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (indices[mid] < i) lo = mid + 1; else hi = mid;
        }
        if (lo == end || indices[lo] != i) ++count;
    }
    missing[i] = count;
}
"""
_module = cp.RawModule(code=_KERNELS)
_BLOCK = 256


def _launch(name: str, n: int, args: tuple, *, rows_per_block: int = _BLOCK) -> None:
    _module.get_function(name)(((n + rows_per_block - 1) // rows_per_block,), (_BLOCK,), (np.int32(n), *args))


def _row_kernel(name: str, A: csp.csr_matrix, x: cp.ndarray) -> cp.ndarray:
    y = cp.empty(A.shape[0], dtype=cp.float64)
    _launch(name, A.shape[0], (A.indptr, A.indices, A.data, cp.ascontiguousarray(x, dtype=cp.float64), y))
    return y


def _abs_matvec(A: csp.csr_matrix, x: cp.ndarray) -> cp.ndarray:
    if A.indices.dtype != cp.int32:  # the kernels index with int32
        return abs(A) @ x
    return _row_kernel("csr_abs_spmv", A, x)


def _badness(r: KrylovResult) -> tuple[bool, float]:
    """Sort key: unconverged first, then the largest residual."""
    return (not r.converged, r.residual if np.isfinite(r.residual) else np.inf)


def _worst_componentwise(results: list[KrylovResult]) -> float | None:
    """Largest componentwise backward error over the right-hand sides; None when |A| was not available."""
    values = [r.componentwise_backward_error for r in results]
    return None if any(v is None for v in values) else float(max(values))


def floor_note(residual: float, target: float, backward: float, componentwise: float | None = None) -> str:
    """The note of a solve that stopped at the round-off floor of float64, above the target it was given.

    ``target`` is the tolerance of this solve, which need not be the tolerance its caller was asked for:
    ``fea.solvers.api`` aims its refined solves at a tenth of that. The note therefore calls it the solver's own
    target and never "tol": beside a study whose solver.tolerance is another number, "tol = 1e-11" reads as a fault.
    """
    return (f"stopped at the float64 round-off floor: ||b-Ax||/||b|| = {residual:.1e} is above the solver's own target of {target:.0e}; "
            f"backward error {backward:.1e} normwise" + ("" if componentwise is None else f", {componentwise:.1e} componentwise")
            + ", which is what a float64 direct solve gives")


def matrix_type_for(symmetric: bool, positive_definite: bool) -> str:
    """Map the contract's flags to a cuDSS factorisation: Cholesky, LDL^T or LDU."""
    if symmetric and positive_definite:
        return "spd"
    return "symmetric" if symmetric else "general"


def _as_csr(A: Any) -> sp.csr_matrix:
    if not sp.issparse(A):
        raise InputError("the matrix must be a SciPy sparse matrix or a CuPy sparse matrix on the solver's GPU")
    if A.shape[0] != A.shape[1]:
        raise InputError(f"the matrix must be square, got {A.shape}")
    A = A.tocsr()
    if A.dtype != np.float64:
        A = A.astype(np.float64)
    if not A.has_canonical_format:
        A = A.copy()
        A.sum_duplicates()
    return A


def row_products(A: csp.csr_matrix, x: cp.ndarray, ax: cp.ndarray | None = None,
                 abs_ax: cp.ndarray | None = None) -> tuple[cp.ndarray, cp.ndarray]:
    """``A @ x`` and ``|A| @ |x|`` of a float64 CSR matrix in one pass; the same bits from run to run."""
    n = A.shape[0]
    ax, abs_ax = (cp.empty(n, dtype=cp.float64) if out is None else out for out in (ax, abs_ax))
    pattern = A.indptr.astype(cp.int32, copy=False), A.indices.astype(cp.int32, copy=False)
    _launch("csr_products", n, (*pattern, A.data, x, ax, abs_ax), rows_per_block=_BLOCK // 32)
    return ax, abs_ax


def same_arrays(*pairs: tuple[cp.ndarray, cp.ndarray]) -> bool:
    """Whether the arrays of each pair are equal; one wait for the card at most, none for the same objects."""
    pairs = tuple((a, b) for a, b in pairs if a is not b)
    if any(a.size != b.size for a, b in pairs):
        return False
    if not pairs:
        return True
    return not int(cp.concatenate([cp.count_nonzero(a != b).reshape(1) for a, b in pairs]).sum())


def _device_csr(A: Any, device: int) -> csp.csr_matrix:
    """Float64 CSR on the device: a SciPy matrix is uploaded, a CuPy matrix is used as it is (no copy)."""
    if csp.issparse(A):
        if A.shape[0] != A.shape[1]:
            raise InputError(f"the matrix must be square, got {A.shape}")
        if int(A.data.device.id) != device:
            raise InputError(
                f"the matrix lives on GPU {int(A.data.device.id)} but the solver uses GPU {device}",
                hint="pass device= to the solver, or assemble on the solver's GPU",
            )
        A = A.tocsr()
        if A.dtype != cp.float64:
            A = A.astype(cp.float64)
        if not A.has_canonical_format:
            A = A.copy()
            A.sum_duplicates()
        return A
    A = _as_csr(A)
    if max(A.nnz, A.shape[0]) >= MAX_INT32:
        raise NotSupportedError("the GPU solver takes at most 2^31 - 1 stored entries", hint="use a CPU solver")
    indptr = cp.asarray(A.indptr.astype(np.int32, copy=False))
    indices = cp.asarray(A.indices.astype(np.int32, copy=False))
    return csp.csr_matrix((cp.asarray(A.data), indices, indptr), shape=A.shape)


def _missing_mirrors(A: csp.csr_matrix) -> int:
    """How many stored entries of the strict lower triangle have no stored mirror entry in the upper one."""
    missing = cp.empty(A.shape[0], dtype=cp.int32)
    _launch("missing_mirrors", A.shape[0], (A.indptr.astype(cp.int32, copy=False), A.indices.astype(cp.int32, copy=False), missing))
    return int(missing.sum(dtype=cp.int64))


def _with_mirrors(A: csp.csr_matrix) -> tuple[csp.csr_matrix, cp.ndarray]:
    """``A`` with an explicit zero stored for every missing upper mirror entry, and where A's entries are in it."""
    n, nnz = A.shape[0], int(A.nnz)
    rows, cols = A.tocoo(copy=False).row.astype(cp.int64), A.indices.astype(cp.int64)
    keys = rows * n + cols  # ascending: rows in order, columns sorted
    lower = rows > cols
    mirrors = cols[lower] * n + rows[lower]
    del rows, cols, lower
    at = cp.minimum(cp.searchsorted(keys, mirrors), nnz - 1)
    new_keys = cp.sort(cp.concatenate([keys, mirrors[keys[at] != mirrors]]))
    del at, mirrors
    if new_keys.size >= MAX_INT32:
        raise NotSupportedError("the GPU solver takes at most 2^31 - 1 stored entries", hint="use a CPU solver")
    positions = cp.searchsorted(new_keys, keys).astype(cp.int32)
    del keys
    indptr = cp.searchsorted(new_keys, cp.arange(n + 1, dtype=cp.int64) * n).astype(cp.int32)
    indices = (new_keys % n).astype(cp.int32)
    data = cp.zeros(new_keys.size, dtype=cp.float64)
    data[positions] = A.data
    return csp.csr_matrix((data, indices, indptr), shape=A.shape), positions


class GpuFactorization:
    """A matrix factorised by cuDSS on one GPU, with its float64 copy for residuals.

    ``solve`` takes and returns host float64 arrays. ``apply_gpu``, ``matvec_gpu`` and ``refine_gpu`` are
    the device-level methods: they take and return CuPy arrays and never leave the GPU. (They are not
    named ``matvec`` or ``apply`` because host code treats an object with ``matvec`` as the matrix.)
    Use one object from one thread at a time, and call ``free`` when done.
    """

    def __init__(
        self,
        A: Any,
        *,
        matrix_type: str = "spd",
        precision: str = "mixed",
        device: int | str | None = None,
        threads: int | None = None,
        deterministic: bool = DETERMINISTIC_DEFAULT,
        emulation_bits: int = EMULATION_BITS_DEFAULT,
        equilibrate: bool = True,
        reordering: str = "default",
        pivot_eps: float | None = None,
        hybrid_memory: bool = False,
        memory_limit_bytes: int | None = None,
        user_permutation: np.ndarray | None = None,
        escalate: bool = True,
        nd_levels: int | None = None,
        use_superpanels: bool | None = None,
        hybrid_device_memory_limit: int | None = None,
    ) -> None:
        if precision not in PRECISIONS:
            raise InputError(f"unknown precision '{precision}'", hint=f"choices: {', '.join(PRECISIONS)}")
        if deterministic and hybrid_memory:
            raise InputError("cuDSS has no deterministic mode with hybrid memory", code="solver_options_conflict", hint="use one of the two")
        if not (sp.issparse(A) or csp.issparse(A)):
            raise InputError("the matrix must be a SciPy sparse matrix or a CuPy sparse matrix on the solver's GPU")
        self.n = int(A.shape[0])
        self.nnz = int(A.nnz)
        self.precision = precision  # what was asked for; ``factor_label`` says what the factor is now
        self.matrix_type = matrix_type
        self.device = resolve_device(device)
        self.deterministic = bool(deterministic)
        self.emulation_bits = int(emulation_bits) if precision == "emulated" else None
        self.exact = precision == "double" or (precision == "emulated" and emulation_bits >= 53)
        self.factor_dtype = "float32" if precision == "mixed" else "float64"
        #: arithmetic of the factor as it appears in ``SolveResult.precision``: fp32, fp64 or fp64emu<bits>
        self.factor_label = {"mixed": "fp32", "double": "fp64", "emulated": f"fp64emu{int(emulation_bits)}"}[precision]
        #: "fp32" once a float32 factor had to be replaced by a float64 one (see ``notes`` for why). The backend
        #: is still cuDSS, so results say it in ``precision`` and ``notes``, not in ``fallback_from``.
        self.escalated_from: str | None = None
        self.notes: list[str] = []
        self.refine_steps = 0
        self.stats: dict[str, Any] = {}
        self._handle: CudssHandle | None = None
        self._memory_limit = memory_limit_bytes
        self._hybrid = hybrid_memory
        self._escalate_allowed = bool(escalate)
        self._equilibrate_requested = bool(equilibrate) and matrix_type != "general"
        self._equilibrate = self._equilibrate_requested
        self._scale: cp.ndarray | None = None
        self._discarded_seconds = 0.0
        self._pattern: tuple[cp.ndarray, cp.ndarray] | None = None  # (indptr, indices) as the caller stores them
        self._positions: cp.ndarray | None = None  # where the caller's entries are in ``_A`` when mirrors were added
        self._mirrored = 0
        self._options = CudssOptions(
            reordering=reordering, pivot_eps=pivot_eps, host_threads=threads or settings().cpu_threads,
            deterministic=self.deterministic, hybrid_memory=hybrid_memory, hybrid_device_memory_limit=hybrid_device_memory_limit,
            nd_levels=nd_levels, use_superpanels=use_superpanels,
        )  # fmt: skip
        t0 = time.perf_counter()
        try:
            with cp.cuda.Device(self.device) as dev:
                free0, total = dev.mem_info
                self._used_before = total - free0
                self._A = _device_csr(A, self.device)  # a CuPy matrix is shared with the caller, not copied
                self._pattern = (self._A.indptr, self._A.indices)
                if matrix_type == "symmetric":
                    self._mirrored = _missing_mirrors(self._A)
                    if self._mirrored:
                        self._A, self._positions = _with_mirrors(self._A)
                        log.info("%d upper entries were missing from the stored pattern; stored as zeros for cuDSS", self._mirrored)
                self.nnz = int(self._A.nnz)
                cp.cuda.get_current_stream().synchronize()
                self._upload_seconds = time.perf_counter() - t0
                try:
                    self._build(user_permutation)
                except SolverError as exc:
                    if exc.code != "factorization_breakdown" or not self._may_escalate():
                        raise
                    self._escalate(exc.message, other_scaling=True)
                self._update_stats(dev)
        except cp.cuda.memory.OutOfMemoryError as exc:
            self.free()
            raise SolverError(
                "the GPU ran out of memory while preparing the matrix",
                code="gpu_out_of_memory",
                hint="use a CPU solver or a coarser mesh",
                details={"n": self.n, "nnz": self.nnz, "matrix_bytes": self.nnz * 16},
            ) from exc
        except BaseException:
            self.free()
            raise

    # ------------------------------------------------------------------ building and escalating

    def _build(self, user_permutation: np.ndarray | None) -> None:
        """Create the cuDSS objects for the current factor precision, analyse, check the memory and factorise."""
        values = cp.empty(self.nnz, dtype=self.factor_dtype)
        self._fill_factor_values(values)  # the float32 matrix is a cast of the float64 one on the device
        A = self._A
        handle = CudssHandle(self.n, A.indptr, A.indices, values, matrix_type=self.matrix_type, options=self._options)
        self._handle = handle
        if user_permutation is not None:
            handle.set_user_permutation(user_permutation)
        if self.emulation_bits is not None:
            handle.set_emulation_bits(self.emulation_bits)
        handle.analyse()
        self._check_memory(cp.cuda.Device(self.device))
        self._factorize()

    def _discard_handle(self) -> np.ndarray | None:
        """Free the current cuDSS objects; returns their fill ordering (when there is one) for the next attempt."""
        h, self._handle = self._handle, None
        if h is None:
            return None
        self._discarded_seconds += h.timings["analysis"] + h.timings["factor"]
        perm = None
        try:
            perm = h.permutation() if h.analysed else None
        except SolverError:  # the ordering is only an optimisation
            perm = None
        h.free()
        return perm

    def _may_escalate(self) -> bool:
        return self._escalate_allowed and self.factor_dtype == "float32" and self._handle is not None

    def _escalate(self, why: str, *, other_scaling: bool = False) -> None:
        """``_replace_factor``; an error that ends it says what was being replaced and why.

        Without that, a float64 factor that does not fit would read as a plain shortage of memory, and hide that the
        float32 factor had broken down.
        """
        story = {"escalated_from": "fp32", "escalation_reason": why}
        try:
            self._replace_factor(why, other_scaling=other_scaling)
        except SolverError as exc:
            exc.details = {**exc.details, **story}
            raise
        except cp.cuda.memory.OutOfMemoryError as exc:
            raise SolverError("the GPU ran out of memory while a float32 factor was replaced by a float64 one", code="gpu_out_of_memory",
                              hint="use a CPU solver or a coarser mesh", details={"n": self.n, "nnz": self.nnz, **story}) from exc

    def _replace_factor(self, why: str, *, other_scaling: bool) -> None:
        """Replace a float32 factor that failed: float32 with the other scaling first (if asked), then float64.

        Measured on thin plates: at condition 6e10 the scaled float32 Cholesky breaks down and the unscaled
        one works; on a thin-walled tube it is the other way round; from 1e12 on only float64 works.
        """
        perm = self._discard_handle()
        if other_scaling and self.matrix_type != "general":
            # a fresh handle: a second factorisation on a handle whose first one broke down fails too (measured)
            self._equilibrate = not self._equilibrate
            try:
                self._build(perm)
            except SolverError as exc:
                if exc.code not in ("factorization_breakdown", "not_positive_definite"):
                    raise
                kept = self._discard_handle()
                perm = perm if kept is None else kept
            else:
                now, before = ("with", "without") if self._equilibrate else ("without", "with")
                self.notes.append(f"the float32 factorisation broke down {before} diagonal scaling and succeeded {now} it")
                log.info("float32 factorisation redone %s diagonal scaling: %s", now, why)
                return
        self._equilibrate = self._equilibrate_requested
        refused: SolverError | None = None
        for target in ESCALATION_PRECISIONS:
            self.factor_dtype = "float64"
            self.emulation_bits = EMULATION_BITS_DEFAULT if target == "emulated" else None
            self.factor_label = f"fp64emu{EMULATION_BITS_DEFAULT}" if target == "emulated" else "fp64"
            self.exact = True
            try:
                self._build(perm)
            except SolverError as exc:
                if exc.code != "cudss_error":
                    raise  # out of memory, or a breakdown in float64: nothing better to try on the GPU
                refused = exc
                self._discard_handle()
                continue
            self.escalated_from = "fp32"
            self.notes.append(f"float32 factor replaced by a {self.factor_label} factor on the GPU: {why}")
            log.info("float32 factor replaced by %s: %s", self.factor_label, why)
            return
        assert refused is not None
        raise refused

    def _fill_factor_values(self, out: cp.ndarray) -> None:
        """Write the (equilibrated) matrix values in the factor precision into ``out``."""
        A = self._A
        if not self._equilibrate:
            self._scale = None
            out[...] = A.data
            return
        d = cp.abs(A.diagonal())
        if self.matrix_type == "spd" and bool((A.diagonal() <= 0).any()):
            raise SolverError(
                "the matrix has a non-positive diagonal entry, so it is not positive definite",
                code="not_positive_definite",
                hint="check the supports (rigid-body motion) or pass positive_definite=False",
            )
        self._scale = cp.where(d > 0, 1.0 / cp.sqrt(d), 1.0)
        _launch("scale_f32" if out.dtype == cp.float32 else "scale_f64", self.n, (A.indptr, A.indices, A.data, self._scale, out))

    def _check_memory(self, dev: cp.cuda.Device) -> None:
        """Out-of-memory as a clean error with a size estimate, before cuDSS tries to allocate."""
        est = self._handle.memory_estimates()
        need = est["hybrid_min_device_bytes"] if self._hybrid else est["peak_device_bytes"]
        cp.get_default_memory_pool().free_all_blocks()
        free = int(dev.mem_info[0] * MEMORY_SAFETY_FRACTION)
        limit = free if self._memory_limit is None else min(free, int(self._memory_limit))
        if need > limit:
            raise SolverError(
                f"the factorisation needs about {gib(need)} GiB of GPU memory but only {gib(limit)} GiB may be used",
                code="gpu_out_of_memory",
                hint=self._memory_hint(limit, free, est),
                details={"needed_bytes": int(need), "available_bytes": int(limit), "n": self.n, "nnz": self.nnz,
                         "precision": self.precision, **est},
            )  # fmt: skip
        if self._hybrid:  # the factor goes into host memory: look at that side as well
            host_need, host_free = est["hybrid_max_host_bytes"], int(psutil.virtual_memory().available * HOST_MEMORY_FRACTION)
            if host_need > host_free:
                raise SolverError(
                    f"with hybrid memory the factorisation needs up to {gib(host_need)} GiB of host memory but only "
                    f"{gib(host_free)} GiB may be used",
                    code="out_of_memory",
                    hint="use a coarser mesh",
                    details={"needed_bytes": int(host_need), "available_bytes": host_free, "n": self.n, "nnz": self.nnz,
                             "precision": self.precision, **est},
                )  # fmt: skip

    def _memory_hint(self, limit: int, free: int, est: dict[str, int]) -> str:
        """What can be done about a factorisation that does not fit: only what applies to this one."""
        ways = ["a coarser mesh"]
        if self.precision != "mixed":
            ways.append("solver.precision 'mixed' (half the memory)")
        if self.deterministic:
            ways.append(f"{OPTIONS} cudss_deterministic false (it takes about four times the memory)")
        elif not self._hybrid and est["hybrid_min_device_bytes"] <= limit:
            ways.append(HYBRID_HINT)
        if limit < free:
            ways.append(f"a higher {OPTIONS} cudss_memory_limit_gib")
        return f"use {'; or '.join(ways)}; or a CPU solver"

    def _factorize(self) -> None:
        h = self._handle
        h.factorize()
        info = h.info()
        if info != 0:
            if self.matrix_type == "spd":
                if self.factor_dtype == "float32":
                    hint = "float32 rounding on a badly conditioned (thin-walled) matrix; use precision='emulated' or 'double'"
                else:
                    hint = "check the supports (rigid-body motion), or pass positive_definite=False for an indefinite matrix"
                raise SolverError(
                    f"Cholesky factorisation broke down at pivot {info}: the matrix is not positive definite in {self.factor_dtype}",
                    code="factorization_breakdown",
                    hint=hint,
                    details={"info": info, "precision": self.factor_label, "n": self.n},
                )
            raise SolverError(f"cuDSS reported error {info} during factorisation", code="factorization_breakdown", details={"info": info})
        perturbed = h.perturbed_pivots() if self.matrix_type != "spd" else 0
        self.refine_steps = PERTURBED_PIVOT_REFINE_STEPS if (self.exact and perturbed) else 0

    def _update_stats(self, dev: cp.cuda.Device | None = None) -> None:
        h = self._handle
        est = h.memory_estimates()
        own = self._A.data.nbytes + self._A.indices.nbytes + self._A.indptr.nbytes + self.nnz * np.dtype(self.factor_dtype).itemsize
        nnz_factor = h.factor_nnz()
        symmetric = self.matrix_type == "symmetric"
        perturbed = h.perturbed_pivots() if self.matrix_type != "spd" else 0
        inertia = None
        if symmetric:
            positive, negative_count = h.inertia()
            inertia = (positive, negative_count, self.n - positive - negative_count)  # the contract's (positive, negative, zero)
        # a float32 or perturbed factor can miscount eigenvalues close to the shift (measured: 0.15 % away),
        # so its pivot signs are reported apart and never as the eigenvalue count
        reliable = symmetric and self.exact and perturbed == 0
        if self.matrix_type == "spd":
            negative = 0  # the Cholesky factorisation succeeded
            if self.exact:
                inertia, reliable = (self.n, 0, 0), True
        else:
            negative = inertia[1] if reliable else None
        timings = dict(h.timings)
        timings["upload"] = self._upload_seconds
        timings["discarded"] = self._discarded_seconds  # analysis and factorisation of a replaced float32 factor
        self.stats.update(
            n=self.n, nnz=self.nnz, nnz_factor=nnz_factor, fill_ratio=nnz_factor / max(self.nnz, 1),
            precision="fp32" if self.factor_dtype == "float32" else "fp64",  # the contract's key: precision of the factor
            arithmetic=self.factor_label, mode=self.precision, factor_dtype=self.factor_dtype, emulation_bits=self.emulation_bits,
            matrix_type=self.matrix_type, exact=self.exact, equilibrated=self._equilibrate, mirrored_entries=self._mirrored,
            ordering=ORDERING_NAMES.get(self._options.reordering, self._options.reordering),
            deterministic=self.deterministic, device=self.device,
            memory_bytes=est["permanent_device_bytes"] + own, peak_memory_bytes=est["peak_device_bytes"] + own,
            cudss_estimates=est, timings=timings, solves=h.solve_count,
            perturbed_pivots=perturbed,
            inertia=inertia if reliable else None, inertia_unverified=None if reliable else inertia,
            inertia_reliable=reliable, negative_pivots=negative,
            escalated_from=self.escalated_from, notes=list(self.notes),
            refactorizations=self.stats.get("refactorizations", 0),
        )  # fmt: skip
        if dev is not None:
            free, total = dev.mem_info
            self.stats["device_memory_used_bytes"] = int(total - free - self._used_before)

    def _touch_stats(self) -> None:
        h = self._handle
        self.stats["timings"].update(h.timings)
        self.stats["solves"] = h.solve_count

    def _alive(self) -> CudssHandle:
        if self._handle is None:
            raise SolverError("this factorisation was freed", code="solver_state")
        require_gpu()  # GPU use switched off after this factor was built: say so; ``free()`` still works
        return self._handle

    # ------------------------------------------------------------------ device-level API

    @property
    def matrix(self) -> csp.csr_matrix:
        """The float64 matrix on the device (CuPy CSR)."""
        self._alive()
        return self._A

    def matvec_gpu(self, x: cp.ndarray) -> cp.ndarray:
        """Float64 ``A @ x`` on the device; bit-reproducible when ``deterministic`` is set."""
        A = self.matrix
        if not self.deterministic or A.indices.dtype != cp.int32:
            return A @ x  # cuSPARSE: fastest, but not bit-reproducible from run to run
        if x.ndim == 2:
            return cp.stack([self.matvec_gpu(cp.ascontiguousarray(x[:, j])) for j in range(x.shape[1])], axis=1)
        return _row_kernel("csr_spmv", A, x)

    def abs_matvec_gpu(self, x: cp.ndarray) -> cp.ndarray:
        """Float64 ``|A| @ x`` on the device, for the componentwise backward error (no copy of the matrix)."""
        return _abs_matvec(self.matrix, x)

    def apply_gpu(self, r: cp.ndarray) -> cp.ndarray:
        """One solve with the factor: float64 in, float64 out, (n,) or (n, k), all on the device.

        With a float32 factor this is the preconditioner, not the answer. The vector is scaled to unit
        size first so that tiny residuals survive the cast to float32.
        """
        h = self._alive()
        if r.ndim == 2 and (self.deterministic or r.shape[1] == 1):  # deterministic mode takes one vector at a time
            return cp.stack([self.apply_gpu(cp.ascontiguousarray(r[:, j])) for j in range(r.shape[1])], axis=1)
        t = r if self._scale is None else (r * self._scale if r.ndim == 1 else r * self._scale[:, None])
        m = cp.abs(t).max(axis=0)
        m = cp.where(m > 0, m, 1.0)
        z = h.solve((t / m).astype(self.factor_dtype)).astype(cp.float64) * m
        if self._scale is not None:
            z *= self._scale if r.ndim == 1 else self._scale[:, None]
        return z

    def refine_gpu(
        self,
        b: cp.ndarray,
        *,
        tol: float = DEFAULT_TOL,
        maxiter: int = DEFAULT_MAXITER,
        x0: cp.ndarray | None = None,
        method: str = "auto",
        matvec: Any = None,
        abs_matvec: Any = None,
        restart: int = GMRES_RESTART,
    ) -> KrylovResult:
        """Float64 Krylov solve of one right-hand side on the device, preconditioned by this factor.

        ``method``: "pcg", "gmres" or "auto" (PCG for a Cholesky factor, GMRES otherwise; GMRES takes
        over when PCG breaks down). ``matvec`` (with its optional ``abs_matvec``, ``v -> |A| v``) replaces
        the stored matrix, which lets the factor of a neighbouring design precondition a solve with a new
        matrix or a matrix-free operator.
        """
        if method not in ("auto", "pcg", "gmres"):
            raise InputError(f"unknown method '{method}'", hint="choices: auto, pcg, gmres")
        own = matvec is None
        kw: dict[str, Any] = {
            "tol": tol, "maxiter": maxiter, "matvec": matvec or self.matvec_gpu,
            "abs_matvec": self.abs_matvec_gpu if own else abs_matvec, "norm_A": self.stats.get("norm_A") if own else None,
            "products": partial(row_products, self.matrix) if own else None,
        }  # fmt: skip
        if x0 is None and own and self.exact:
            x0 = self.apply_gpu(b)  # a direct solve; the loop only refines it, usually in zero steps
        use_pcg = method == "pcg" or (method == "auto" and self.matrix_type == "spd")
        if use_pcg:
            res = pcg_gpu(None, b, self.apply_gpu, x0=x0, **kw)
            if res.reason != "breakdown" or method == "pcg":
                self._remember_norm(res, matvec)
                return res
            # a float32 Cholesky factor of a very stiff matrix can stop being positive definite: GMRES copes
            kw.update(maxiter=max(maxiter - res.iterations, 1), norm_A=res.norm_A or None)
            start = res.x if bool(cp.isfinite(res.x).all()) else x0
            more = gmres_gpu(None, b, self.apply_gpu, x0=start, restart=restart, **kw)
            more.iterations += res.iterations
            more.history = res.history + more.history
            more.method = "pcg+gmres"
            return more
        res = gmres_gpu(None, b, self.apply_gpu, x0=x0, restart=restart, **kw)
        self._remember_norm(res, matvec)
        return res

    def _remember_norm(self, res: KrylovResult, matvec: Any) -> None:
        if matvec is None and res.norm_A:
            self.stats["norm_A"] = res.norm_A

    # ------------------------------------------------------------------ host-level API

    def _to_device(self, b: Any) -> cp.ndarray:
        """Right-hand side(s) as a float64 device array; a CuPy array is taken as it is."""
        if not isinstance(b, cp.ndarray):
            b = np.asarray(b, dtype=np.float64)
        if b.ndim not in (1, 2) or b.shape[0] != self.n:
            raise InputError(f"the right-hand side must have shape ({self.n},) or ({self.n}, k), got {b.shape}")
        return cp.asarray(b, dtype=cp.float64, order="F")

    def solve(self, b: np.ndarray) -> np.ndarray:
        """Solve with the factor alone (host array out). Exact for ``double``; for ``mixed`` only preconditioner quality.

        Use ``solve_refined`` (or ``fea.solvers.gpu.solve_mixed``) for a float64-accurate answer from a
        float32 factor.
        """
        self._alive()
        with cp.cuda.Device(self.device):
            bg = self._to_device(b)
            x = self.apply_gpu(bg)
            for _ in range(self.refine_steps):  # exact factor whose pivots cuDSS had to perturb
                x += self.apply_gpu(bg - self.matvec_gpu(x))
            out = cp.asnumpy(x)
        self._touch_stats()
        return out

    def solve_refined(
        self,
        b: np.ndarray,
        *,
        tol: float = DEFAULT_TOL,
        maxiter: int = DEFAULT_MAXITER,
        x0: np.ndarray | None = None,
        method: str = "auto",
        matrix: Any = None,
        operator: Any = None,
    ) -> SolveResult:
        """Float64-accurate solve: this factor preconditions PCG or GMRES on the GPU.

        Raises ``ConvergenceError`` (history in ``details``) when a right-hand side stalls, breaks down
        or runs out of iterations. The float64 residual normally uses the stored matrix. Two ways to
        replace it:

        * ``matrix``: a different matrix on the same dofs (a design variant, SciPy or CuPy CSR); the
          stored factor then acts as a neighbour preconditioner.
        * ``operator``: a matrix-free float64 operator, either a callable on CuPy arrays or an object
          with ``matvec`` (and optionally ``abs_matvec`` for the componentwise backward error).

        ``b`` and ``x0`` may be NumPy or CuPy arrays; the answer in the result is a NumPy array.
        """
        self._alive()
        t0 = time.perf_counter()
        if matrix is not None and operator is not None:
            raise InputError("give either a variant matrix or a matrix-free operator, not both")
        fp32_attempt: dict[str, Any] | None = None
        with cp.cuda.Device(self.device) as dev:
            bg = self._to_device(b)
            shape = bg.shape
            cols = bg[:, None] if bg.ndim == 1 else bg
            x0g = None if x0 is None else self._to_device(x0).reshape(cols.shape, order="F")
            mv = amv = None
            if matrix is not None:
                other = _device_csr(matrix, self.device)
                if other.shape != (self.n, self.n):
                    raise InputError("the variant matrix must have the same shape as the factorised one")
                mv = lambda v: other @ v  # noqa: E731
                amv = lambda v: _abs_matvec(other, v)  # noqa: E731
            elif operator is not None:
                mv = operator.matvec if hasattr(operator, "matvec") else operator
                amv = getattr(operator, "abs_matvec", None)
                if not callable(mv):
                    raise InputError("the operator must be a callable on CuPy arrays or an object with matvec()")

            def run() -> list[KrylovResult]:
                return [
                    self.refine_gpu(
                        cp.ascontiguousarray(cols[:, j]), tol=tol, maxiter=maxiter, method=method, matvec=mv, abs_matvec=amv,
                        x0=None if x0g is None else cp.ascontiguousarray(x0g[:, j]),
                    )
                    for j in range(cols.shape[1])
                ]  # fmt: skip

            solves_before = self._handle.solve_count
            results = run()
            if not all(r.converged for r in results) and mv is None and self._may_escalate():
                # the float32 factor is not good enough for this matrix: take a float64 factor and solve again
                bad = max(results, key=_badness)
                fp32_attempt = bad.details()
                self._escalate(
                    f"{bad.method} with the float32 factor stopped with {bad.reason} after {bad.iterations} iterations "
                    f"at a relative residual of {bad.residual:.1e}"
                )
                self.stats.pop("norm_A", None)
                self._update_stats(dev)
                solves_before = 0
                results = run()
            x = cp.asnumpy(cp.stack([r.x for r in results], axis=1)).reshape(shape)
        h = self._handle
        elapsed = time.perf_counter() - t0
        worst = max(results, key=_badness)
        self._touch_stats()
        factor = self.factor_label
        backward = float(max(r.backward_error for r in results))
        omega = _worst_componentwise(results)
        result = SolveResult(
            x=x,
            residual=float(max(r.residual for r in results)),
            backend="cudss",
            precision=f"{factor}-factor+fp64-{worst.method}",
            iterations=int(max(r.iterations for r in results)),
            converged=all(r.converged for r in results),
            timings={"analyse": h.timings["analysis"], "factor": h.timings["factor"], "solve": elapsed},
            notes=list(self.notes),
            stats={
                "backward_error": backward,
                "componentwise_backward_error": omega,
                "reason": worst.reason,
                "history": [float(v) for v in worst.history],
                "true_residual_checks": [[int(i), float(v)] for i, v in worst.true_checks],
                "iterations_per_rhs": [int(r.iterations) for r in results],
                "factor_solves": h.solve_count - solves_before,
                "factorization": {k: v for k, v in self.stats.items() if k != "cudss_estimates"},
            },
            backward_error=backward,
            componentwise_backward_error=omega,
        )
        if fp32_attempt is not None:
            result.stats["fp32_attempt"] = fp32_attempt
        if any(r.reason == "float64_floor" for r in results):
            result.notes.append(floor_note(result.residual, tol, backward, omega))
        if not result.converged:
            raise ConvergenceError(
                f"{worst.method} with a {factor} factor did not converge: {worst.reason} after {worst.iterations} iterations "
                f"(residual {worst.residual:.2e}, backward error {worst.backward_error:.1e}, the solver's own target {tol:.0e})",
                hint="use precision='emulated' or 'double' on the GPU, or a CPU double-precision solver",
                details={**worst.details(), "tol": tol, "maxiter": maxiter, "precision": result.precision,
                         "perturbed_pivots": self.stats.get("perturbed_pivots", 0), "notes": list(self.notes)},
            )  # fmt: skip
        return result

    def refactorize(self, A_new: Any) -> GpuFactorization:
        """Factorise new values on the same sparsity pattern, reusing the symbolic analysis.

        ``A_new`` is a SciPy or CuPy CSR matrix with the pattern of the original one; a CuPy matrix is
        taken by reference, so an in-place update of the caller's values followed by this call works.
        """
        h = self._alive()
        if not (sp.issparse(A_new) or csp.issparse(A_new)):
            raise InputError("the matrix must be a SciPy sparse matrix or a CuPy sparse matrix on the solver's GPU")
        if A_new.shape != (self.n, self.n) or A_new.nnz != self._pattern[1].size:
            raise InputError("refactorize needs the same shape and number of stored entries", hint="build a new factorisation")
        with cp.cuda.Device(self.device) as dev:
            old, new = self._A, _device_csr(A_new, self.device)
            indptr, indices = self._pattern  # as the caller stores the matrix, without the mirrors added for cuDSS
            if not same_arrays((new.indptr, indptr), (new.indices, indices)):
                raise InputError("refactorize needs the same sparsity pattern", hint="build a new factorisation")
            values = new.data
            if self._positions is not None:
                values = cp.zeros(self.nnz, dtype=cp.float64)
                values[self._positions] = new.data
            self._A = csp.csr_matrix((values, old.indices, old.indptr), shape=old.shape)  # cuDSS keeps the old pattern arrays
            del new
            try:
                self._fill_factor_values(h._values)
                h.factorized = False
                self._factorize()
            except SolverError as exc:
                if exc.code != "factorization_breakdown" or not self._may_escalate():
                    raise
                self._escalate(exc.message, other_scaling=True)
            self.stats.pop("norm_A", None)
            self.stats["refactorizations"] = self.stats.get("refactorizations", 0) + 1
            self._update_stats(dev)
        return self

    def permutation(self) -> np.ndarray:
        """The fill-reducing ordering, reusable as ``user_permutation`` for the same sparsity pattern."""
        with cp.cuda.Device(self.device):
            return self._alive().permutation()

    def free(self) -> None:
        """Release the factor and every device array. Safe to call twice."""
        handle, self._handle = getattr(self, "_handle", None), None
        try:
            with cp.cuda.Device(self.device):
                if handle is not None:
                    handle.free()
                self._A = self._scale = self._pattern = self._positions = None
                cp.get_default_memory_pool().free_all_blocks()
        except Exception:  # pragma: no cover - interpreter shutdown
            log.debug("error while freeing a GPU factorisation", exc_info=True)

    def __enter__(self) -> GpuFactorization:
        return self

    def __exit__(self, *exc: object) -> None:
        self.free()


class CudssSolver:
    """The ``cudss`` entry of the solver table: cuDSS on one GPU.

    ``precision="double"`` gives a float64 factorisation (``exact=True``), ``"mixed"`` a float32 one
    (``exact=False``), ``"emulated"`` cuDSS's emulated float64 kernels. Other options go to
    ``GpuFactorization``.
    """

    name = "cudss"
    #: ``factorize`` and ``refactorize`` take a CuPy CSR matrix on ``device`` by reference (the dispatcher asks).
    takes_device_matrix = True

    def __init__(
        self,
        device: int | str | None = None,
        precision: str = "mixed",
        *,
        threads: int | None = None,
        deterministic: bool = DETERMINISTIC_DEFAULT,
        emulation_bits: int = EMULATION_BITS_DEFAULT,
        equilibrate: bool = True,
        reordering: str = "default",
        pivot_eps: float | None = None,
        hybrid_memory: bool = False,
        memory_limit_bytes: int | None = None,
        escalate: bool = True,
        nd_levels: int | None = None,
        use_superpanels: bool | None = None,
        hybrid_device_memory_limit: int | None = None,
        tol: float = DEFAULT_TOL,
        maxiter: int = DEFAULT_MAXITER,
    ) -> None:
        if precision not in PRECISIONS:
            raise InputError(f"unknown precision '{precision}'", hint=f"choices: {', '.join(PRECISIONS)}")
        self.device = resolve_device(device)
        self.precision = precision
        self.tol = float(tol)
        self.maxiter = int(maxiter)
        self.options: dict[str, Any] = {
            "threads": threads, "deterministic": deterministic, "emulation_bits": emulation_bits,
            "equilibrate": equilibrate, "reordering": reordering, "pivot_eps": pivot_eps,
            "hybrid_memory": hybrid_memory, "memory_limit_bytes": memory_limit_bytes, "escalate": escalate,
            "nd_levels": nd_levels, "use_superpanels": use_superpanels, "hybrid_device_memory_limit": hybrid_device_memory_limit,
        }  # fmt: skip
        self._live: weakref.WeakSet[GpuFactorization] = weakref.WeakSet()

    def factorize(self, A: Any, *, symmetric: bool = True, positive_definite: bool = True) -> GpuFactorization:
        """Analyse and factorise ``A`` (SciPy CSR, or CuPy CSR already on the GPU): Cholesky, LDL^T or LDU by the flags.

        With ``precision="mixed"`` a float32 factor that breaks down is replaced by a float64 one on the
        GPU (``stats["precision"] == "fp64"``, ``stats["escalated_from"] == "fp32"`` and ``stats["notes"]``
        say so) unless ``escalate=False``.
        """
        fac = GpuFactorization(
            A, matrix_type=matrix_type_for(symmetric, positive_definite), precision=self.precision, device=self.device, **self.options
        )
        self._live.add(fac)
        return fac

    def close(self) -> None:
        """Free every factorisation of this solver that is still alive and release cached GPU memory. Safe to call twice."""
        for fac in list(self._live):
            fac.free()
        self._live.clear()
        try:
            with cp.cuda.Device(self.device):
                cp.get_default_memory_pool().free_all_blocks()
        except Exception:  # pragma: no cover - interpreter shutdown
            log.debug("error while closing the GPU solver", exc_info=True)

    def __enter__(self) -> CudssSolver:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def solve(
        self,
        A: Any,
        b: np.ndarray,
        *,
        symmetric: bool = True,
        positive_definite: bool = True,
        tol: float | None = None,
        maxiter: int | None = None,
        x0: np.ndarray | None = None,
    ) -> SolveResult:
        """Factorise, solve to ``tol`` in float64 and free the factor; timings cover the whole call."""
        t0 = time.perf_counter()
        tol = self.tol if tol is None else tol
        maxiter = self.maxiter if maxiter is None else maxiter
        with self.factorize(A, symmetric=symmetric, positive_definite=positive_definite) as fac:
            result = fac.solve_refined(b, tol=tol, maxiter=maxiter, x0=x0)
            result.timings["upload"] = fac.stats["timings"].get("upload", 0.0)
        result.timings["total"] = time.perf_counter() - t0
        return result


def warm_up(device: int | str | None = None) -> dict[str, float]:
    """Pay the one-off start-up cost of the GPU solver now, and return what it took in seconds.

    The first cuDSS solve of a process loads the CUDA and cuDSS libraries, creates the CUDA context and
    loads (or, with an empty disk cache, compiles) the CuPy kernels of the float64 loops: measured 1.5 to
    2 s on this machine with warm caches against 0.2 to 0.3 s for the same solve afterwards, and about
    20 s when CuPy has to compile. A server can call this once at start-up (or in a background thread) so
    the first real solve does not carry it. It solves a tiny system in each factor precision, with both
    Krylov loops and both matrix-vector products, and frees everything again.
    """
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    card = resolve_device(device)
    timings["device"] = time.perf_counter() - t0
    n = WARM_UP_SIZE
    A = (sp.diags([4.0] * n) + sp.diags([-1.0] * (n - 1), 1) + sp.diags([-1.0] * (n - 1), -1)).tocsr()
    shifted = (A - 3.0 * sp.identity(n)).tocsr()  # symmetric indefinite: LDL^T and the GMRES loop
    b = np.ones(n)
    for precision in PRECISIONS:
        t = time.perf_counter()
        with GpuFactorization(A, precision=precision, device=card, threads=1) as fac:
            fac.solve(b)
            fac.solve_refined(b)
            fac.refactorize(A)
        with GpuFactorization(shifted, matrix_type="symmetric", precision=precision, device=card, threads=1, deterministic=True) as fac:
            fac.solve_refined(b)
        timings[precision] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - t0
    log.info("GPU solver warm-up on cuda:%d took %.2f s", card, timings["total"])
    return timings
