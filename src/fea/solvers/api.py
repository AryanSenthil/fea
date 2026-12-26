"""Pick a linear-solver backend, fall back when it fails, and always report how good the answer is.

``solve_linear`` and ``factorize`` try the backends of a chain in order: with ``backend="auto"`` that is
cuDSS (when a GPU is allowed and present), then CHOLMOD, MUMPS and SuperLU for a positive definite matrix,
and cuDSS, MUMPS and SuperLU for any other: CHOLMOD is never chosen for a matrix that was not promised to be
positive definite (its LDL^T is unpivoted and runs on one thread: 86 to 118 s where MUMPS takes 12.5 s), only
used when the caller names it. A backend that cannot be built, fails to factor, or misses the tolerance hands
over to the next one; the result names the first choice in ``fallback_from`` and says why in ``notes``. A
result that misses the tolerance on every backend comes back with ``converged=False``.

GPU backends are left out when GPU use is switched off for the process (``FEA_GPU_DEVICE=none``). SuperLU is
single-threaded: above ``SUPERLU_FALLBACK_MAX_DOFS`` unknowns it runs only when the caller names it, and as a
fallback it is refused with an error that says which faster backend was missing.

Worker processes. MUMPS and CHOLMOD run in a worker process that takes 0.5 to 1.3 s to start. A solver made
here by name is therefore not closed after the call: one idle solver per backend stays in this process and
the next ``solve_linear`` or ``factorize`` reuses its worker. The workers end with the process, or earlier
with ``close_pooled_solvers()``; ``keep_workers=False`` closes the worker with the call, as before. A caller
that passes its own solver instance keeps that worker for as long as it likes and closes it itself. One run of
several in a process ends only the workers it used with ``close_pooled_solvers(worker_pids)``, given the process
ids collected from ``FactoredSystem.worker_pids`` or ``SolveResult.stats["worker_pids"]``.

Acceptance: the componentwise backward error is at float64 level (``backward_tol``, or
``DIRECT_BACKWARD_TOL`` for a direct solve), or the relative residual is at or below ``tol``. The relative
residual alone would reject correct answers: for thin walls in bending float64 cannot evaluate
``||b - A x|| / ||b||`` below about ``eps * || |A| |x| || / ||b||`` (1e-7 to 1e-4 measured), whatever the
solver, and fine meshes of thick parts pass 1e-10 too (about 100k dofs under self-weight). The normwise
``SolveResult.backward_error`` is reported but does not decide: on such a plate an answer that is 10 percent
wrong still scores 1e-13. ``stats["accepted_by"]`` and ``notes`` say which test passed.

The matrix is SciPy CSR on the host (the CPU assembly), or a CuPy CSR on a GPU (``fea.fem.gpu`` with
``out="cupy"``). A device matrix is handed to the GPU solver by reference, without a copy on the device or the
host, and the residual is measured on the device; it is copied to the host only for a CPU backend. A host
matrix that goes to the GPU solver is uploaded once, here, and every answer is measured on the card against
that upload (``stats["measured_on"]``). The right-hand side may be a NumPy or a CuPy array; the answer is a
NumPy array. Matrices are taken by reference: change the values only together with ``refactorize``. (A host
matrix whose arrays changed all the same is noticed by a checksum and measured on the host as it now is.)

New values on the same sparsity pattern (a Newton step, a time step): ``FactoredSystem.refactorize(A_new)``
keeps the symbolic analysis where the backend can (cuDSS, MUMPS, CHOLMOD's Cholesky) and factors anew in the
same solver otherwise; later solves are measured against the new matrix. ``warm_up()`` pays the GPU solver's
start-up cost ahead of the first solve and does nothing without a usable GPU.

When nothing fits. A caller that passes ``low_memory`` (what ``fea.solvers.low_memory.LowMemory`` holds about the mesh)
allows one more way: when no direct solver of the chain fits in memory, the system is solved by an iterative solver
that needs little of it, ``pcg_two_level`` on the card and then ``pcg_amg`` on the host. ``stats["low_memory"]`` and a
note say so, and an answer that misses the tolerance there raises an error. Without ``low_memory`` nothing changes.
``solver_options`` takes the keys of ``fea.solvers.options.SOLVER_OPTIONS``.

Perturbed pivots. A backend that replaced tiny pivots (cuDSS always may; MUMPS with ``static_pivoting``)
factored a nearby matrix and says so in ``stats["perturbed_pivots"]``. Such an answer is accepted only when
its componentwise backward error against the original matrix is at or below ``DIRECT_BACKWARD_TOL``, whatever
its residual, and the result's ``notes`` say that pivots were perturbed.
"""

from __future__ import annotations

import atexit
import importlib
import inspect
import logging
import os
import threading
import time
import zlib
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import scipy.sparse as sp

from fea.core.config import settings
from fea.core.errors import (
    ConvergenceError,
    FeaError,
    InputError,
    NotSupportedError,
    SolverError,
    ToolMissingError,
)
from fea.solvers import low_memory as small
from fea.solvers import options as extra
from fea.solvers.base import (
    SOLVER_FACTORIES,
    Factorization,
    LinearSolver,
    SolveResult,
    close_solver,
    column_tops,
    get_solver,
    largest,
    normwise_ratio,
    plain_norms,
    read_numbers,
    residual_ratio,
    safe_norms,
)
from fea.solvers.cpu import _as_square_csr
from fea.solvers.krylov import DEFAULT_BACKWARD_TOL, KrylovInfo, _row_inf_norms, gmres, omegas, pcg
from fea.solvers.low_memory import LowMemory

log = logging.getLogger(__name__)

#: Build plan (R01 s3.2): with a low-precision factor, fall back to a CPU FP64 solver after about 50 iterations.
DEFAULT_MAX_REFINEMENT_ITERATIONS = 50
#: A float64 direct solve is accepted up to this componentwise backward error, after polishing if it is above
#: ``backward_tol``. Iterative and mixed-precision answers must reach ``backward_tol`` itself.
DIRECT_BACKWARD_TOL = 1e-12
#: A solver that measures its own residual aims this factor below ``tol``: near the float64 floor two
#: evaluations of the same residual differ by more than 10 percent, and the dispatcher's has the last word.
REFINED_TOL_MARGIN = 0.1
#: Krylov steps, preconditioned by an exact factor, when its plain solve misses the tolerance.
POLISH_MAX_ITERATIONS = 10
#: Residual target of the float64 loop around a factor with perturbed pivots: out of reach on purpose, so that
#: the loop runs until the componentwise backward error passes (the test such an answer is accepted on).
PERTURBED_RESIDUAL_TOL = 1e-300
#: Backend order for backend="auto", and the CPU chain a named backend falls back to, for positive definite
#: matrices (CHOLMOD is about twice as fast as the MUMPS build here) ...
AUTO_ORDER = ("cudss", "cholmod", "mumps", "superlu")
CPU_FALLBACK_ORDER = ("cholmod", "mumps", "superlu")
#: ... and for symmetric indefinite and nonsymmetric ones (MUMPS pivots and counts negative pivots). CHOLMOD
#: is not in these: a symmetric indefinite system is never routed to it, only sent there by name.
AUTO_ORDER_INDEFINITE = ("cudss", "mumps", "superlu")
CPU_FALLBACK_ORDER_INDEFINITE = ("mumps", "superlu")
#: What a GPU backend is asked for: "mixed" (float32 factor, float64 loop around it), "emulated" (cuDSS's
#: emulated float64 kernels: direct-solve accuracy and a trustworthy inertia) or "double" (native float64).
#: The CPU backends factor in float64 whatever is asked.
PRECISIONS = ("mixed", "emulated", "double")
DEVICES = ("auto", "cpu", "gpu")
#: Why a GPU backend is left out when ``fea.core.gpu.gpu_allowed()`` says no (``FEA_GPU_DEVICE=none``).
GPU_OFF_REASON = "GPU use is switched off for this process"
#: SuperLU is the last resort and runs on one thread: 462 s at 108,000 unknowns of 3D elasticity, hours and
#: tens of GB beyond. Above this size it runs only when the caller names it (``backend="superlu"`` or a
#: SuperLU instance); reached as a fallback it is refused, and the error says what was missing.
SUPERLU_FALLBACK_MAX_DOFS = 100_000
#: Backends whose solver owns a worker process: one idle solver of each is kept between calls.
_POOLED_BACKENDS = frozenset({"mumps", "cholmod"})
_GPU_BACKENDS = frozenset({"cudss", "pcg_two_level"})
_SYMMETRIC_ONLY = frozenset({"cholmod"})
_EPS = float(np.finfo(np.float64).eps)
#: The checksums of a matrix's arrays are taken over parts of this many bytes, by several threads.
_CHECKSUM_PART_BYTES = 4 * 2**20
_CHECKSUM_THREADS = 8


def _refined_aim_note(backend: str, tol: float) -> str:
    """The note that goes with the notes of a solver's own refined solve: what that solve aimed at, beside the tolerance asked for.

    The refined solve works to ``REFINED_TOL_MARGIN`` times the tolerance, and its notes give that target. Both numbers
    are named here, where the margin is applied, so that neither is taken for the other: in a study the tolerance asked
    for is its solver.tolerance.
    """
    return (f"{backend}: its own loop aims at {REFINED_TOL_MARGIN:g} times the tolerance asked for, which is {tol:.0e} "
            "(the solver.tolerance of a study)")


def _gpu_allowed() -> bool:
    """False when GPU use is switched off for this process (``FEA_GPU_DEVICE=none``). Loads no GPU library."""
    try:
        from fea.core import gpu as core_gpu
    except ImportError:
        return True
    allowed = getattr(core_gpu, "gpu_allowed", None)  # start-up code without the switch: nothing is off
    return True if allowed is None else bool(allowed())


@lru_cache(maxsize=1)
def _driver_reports_gpu() -> bool:
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            return pynvml.nvmlDeviceGetCount() > 0
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # no driver, no library: no GPU
        return False


def gpu_present() -> bool:
    """True when GPU use is allowed for this process and the NVIDIA driver reports at least one CUDA device."""
    return _gpu_allowed() and _driver_reports_gpu()


gpu_present.cache_clear = _driver_reports_gpu.cache_clear  # type: ignore[attr-defined]  # as when this was cached


def warm_up(device: int | str | None = None) -> dict[str, float]:
    """Pay the one-off start-up cost of the GPU solver now, and return what it took in seconds.

    This is ``fea.solvers.gpu.warm_up``: library loads, the CUDA context and the kernels of the float64 loops
    (1.5 to 2 s with warm disk caches, about 20 s when CuPy has to compile), so the first real solve does not
    carry them. ``device`` is a card number or ``"cuda:N"``; None is the configured card. Returns an empty
    dict and loads nothing when GPU use is switched off for this process, when the driver reports no GPU, or
    when a GPU library is not installed or is refused as unusable (``ToolMissingError``, also from the warm-up
    solves themselves; the log says why): a server can call it at start-up without asking first.
    """
    if not gpu_present():
        return {}
    try:
        from fea.solvers.gpu import warm_up as gpu_warm_up

        return dict(gpu_warm_up(device))
    except (ImportError, ToolMissingError) as exc:
        log.info("GPU solver warm-up skipped: %s", _describe(exc))
        return {}


def backend_chain(backend: str | LinearSolver = "auto", device: str | int = "auto", *, symmetric: bool = True,
                  positive_definite: bool = True, fallback: bool = True) -> list[str]:
    """The backends ``solve_linear`` would try, in order.

    GPU backends are left out when GPU use is switched off for this process; a GPU backend named without a
    fallback then raises ``ToolMissingError``.
    """
    return _plan_chain(backend, device, symmetric=symmetric, positive_definite=positive_definite,
                       fallback=fallback)[0]


def _plan_chain(backend: str | LinearSolver, device: str | int, *, symmetric: bool, positive_definite: bool,
                fallback: bool) -> tuple[list[str], str, str | None]:
    """The chain, the backend name as asked for ("auto", a name, or the name of an instance), and the GPU
    backend that the caller asked for but the off switch removed (None when there is none)."""
    if isinstance(device, bool) or not (isinstance(device, int) or device in DEVICES):
        raise InputError(f"unknown device {device!r}", hint="choices: 'auto', 'cpu', 'gpu' or a CUDA device index")
    if not isinstance(backend, str):
        if not callable(getattr(backend, "factorize", None)):
            raise InputError(f"backend must be a name or a solver with factorize(), got {type(backend).__name__}")
        name = str(getattr(backend, "name", type(backend).__name__))
    else:
        name = backend
        if name != "auto" and name not in SOLVER_FACTORIES:
            raise InputError(f"unknown linear solver '{name}'",
                             hint=f"choices: auto, {', '.join(sorted(SOLVER_FACTORIES))}")
    spd = symmetric and positive_definite
    given = not isinstance(backend, str)  # the caller's own solver: it exists, so it is tried whatever it is
    if name == "auto":
        asked_gpu = isinstance(device, int) or device == "gpu"
        gpu_wanted = asked_gpu or (device == "auto" and gpu_present())
        chain = [b for b in (AUTO_ORDER if spd else AUTO_ORDER_INDEFINITE) if b not in _GPU_BACKENDS or gpu_wanted]
    else:
        if name in _GPU_BACKENDS and device == "cpu":
            raise InputError(f"backend '{name}' runs on the GPU but device='cpu'",
                             hint="leave device out, or name a solver of the host: cholmod, mumps, superlu or pcg_amg")
        if name in _SYMMETRIC_ONLY and not symmetric:
            raise InputError(f"backend '{name}' needs a symmetric matrix")
        asked_gpu = name in _GPU_BACKENDS and not given
        rest = CPU_FALLBACK_ORDER if spd else CPU_FALLBACK_ORDER_INDEFINITE
        chain = [name] + ([b for b in rest if b != name] if fallback else [])
    if not symmetric:
        chain = [b for b in chain if b not in _SYMMETRIC_ONLY]
    switched_off = None
    if not _gpu_allowed():
        kept = [b for i, b in enumerate(chain) if b not in _GPU_BACKENDS or (given and i == 0)]
        if asked_gpu and len(kept) < len(chain):
            switched_off = next(b for b in chain if b in _GPU_BACKENDS)
        if not kept:
            raise ToolMissingError(
                f"{GPU_OFF_REASON}, and backend '{name}' runs on the GPU",
                hint='name a CPU backend or allow a fallback, or give FEA_GPU_DEVICE a card number instead of "none"',
            )
        chain = kept
    return chain, name, switched_off


def _solver_class(name: str) -> Any:
    module_name, attr = SOLVER_FACTORIES[name].split(":")
    return getattr(importlib.import_module(module_name), attr)


def _accepted(name: str, wanted: dict[str, Any]) -> dict[str, Any]:
    """Those of the wanted options that the constructor of this backend accepts."""
    params = inspect.signature(_solver_class(name)).parameters
    takes_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    return {k: v for k, v in wanted.items() if v is not None and (takes_any or k in params)}


def _construct(name: str, wanted: dict[str, Any]) -> Any:
    """Build a solver with those of the wanted options that its constructor accepts."""
    return get_solver(name, **_accepted(name, wanted))


def _close_quietly(solver: Any) -> None:
    try:
        close_solver(solver)
    except Exception as exc:  # closing must never hide a result
        log.warning("close() of a linear solver failed: %s", _describe(exc))


class _WorkerPool:
    """One idle solver per worker-process backend, kept between factorizations.

    A solver is either idle in here or lent to exactly one ``FactoredSystem``; two systems that are alive at
    the same time each have their own, and the second one to come back is closed. A system that is dropped
    without ``free()`` takes its solver with it: the solver's own finalizer ends the worker process, and
    with it everything the worker held.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._idle: dict[str, tuple[Any, Any]] = {}  # backend -> (options key, solver)
        self._final = False  # the interpreter is exiting: nothing is kept any more

    @staticmethod
    def _key(name: str, wanted: dict[str, Any]) -> Any:
        # the class is part of the key: a registry entry that was replaced must not get the old solver
        key = (_solver_class(name), tuple(sorted(_accepted(name, wanted).items())))
        hash(key)
        return key

    def acquire(self, name: str, wanted: dict[str, Any]) -> tuple[Any, Any]:
        """A solver for ``name`` with these options, and the key to give it back with (None: not pooled)."""
        try:
            key = self._key(name, wanted)
        except TypeError:  # an option that cannot be compared (an array): build it, close it afterwards
            return _construct(name, wanted), None
        with self._lock:
            entry = self._idle.pop(name, None)
        if entry is not None:
            if entry[0] == key and getattr(entry[1], "closed", False) is not True:
                return entry[1], key
            _close_quietly(entry[1])  # other options (another thread count), or closed by someone: replaced
        return _construct(name, wanted), key

    def release(self, name: str, key: Any, solver: Any) -> None:
        """Take a solver back: kept when the place of its backend is free, closed otherwise."""
        with self._lock:
            keep = not (key is None or self._final or name in self._idle or getattr(solver, "closed", False) is True)
            if keep:
                self._idle[name] = (key, solver)
        if not keep:
            _close_quietly(solver)

    def idle(self) -> dict[str, Any]:
        """Backend name -> the idle solver kept for it."""
        with self._lock:
            return {name: solver for name, (_, solver) in self._idle.items()}

    def close(self, worker_pids: Iterable[int] | None = None, *, final: bool = False) -> int:
        """Close every idle solver, or only those whose worker process is among ``worker_pids``; returns how many.

        A solver is taken out of the pool under the lock before it is closed, so no other thread can be given a
        solver that is being closed. The worker processes end within about a second. Safe to call twice.
        """
        wanted = None if worker_pids is None else {pid for pid in worker_pids if pid is not None}
        with self._lock:
            names = [name for name, (_, solver) in self._idle.items()
                     if wanted is None or getattr(solver, "worker_pid", None) in wanted]
            solvers = [self._idle.pop(name)[1] for name in names]
            self._final = self._final or final
        for solver in solvers:
            _close_quietly(solver)
        return len(solvers)


#: The idle MUMPS and CHOLMOD solvers of this process. ``close_solver(WORKER_POOL)`` closes them.
WORKER_POOL = _WorkerPool()
atexit.register(WORKER_POOL.close, final=True)


def close_pooled_solvers(worker_pids: Iterable[int] | None = None) -> int:
    """End the idle MUMPS and CHOLMOD worker processes that ``solve_linear`` and ``factorize`` keep for reuse;
    returns how many were ended.

    ``worker_pids`` limits it to the workers with these process ids (an empty collection ends none): a run that
    shares the process with others collects ``FactoredSystem.worker_pids`` or ``stats["worker_pids"]`` of its
    results, frees its systems, and ends only the workers it used. A worker serves one system after another, so
    one of them may have served another run as well; that run's next solve then starts a new one.

    The next call that needs one starts it again (about a second). Safe to call from any thread at any time,
    also while solves run in other threads: only the solvers that are idle at that moment are closed, each of
    them once. A solver that is lent to a ``FactoredSystem`` (a factorization or a solve in progress, or a
    system that is being kept) is neither touched nor waited for: it goes on working, comes back to the pool
    when its system is freed, and then stays idle until the next call or the end of the process. The call
    returns when the idle workers have stopped (at most about a second each).
    """
    return WORKER_POOL.close(worker_pids)


def _unavailable(exc: BaseException) -> bool:
    return isinstance(exc, ImportError | ToolMissingError | NotSupportedError)


def _describe(exc: BaseException) -> str:
    if isinstance(exc, FeaError):
        return f"{exc.code}: {exc.message}" + (f" ({exc.hint})" if exc.hint else "")
    return f"{type(exc).__name__}: {exc}"


def _thread_count(threads: int | None) -> int:
    """The argument, else ``OMP_NUM_THREADS`` (set per worker lane), else the machine setting. Never the core count."""
    if threads is not None:
        if threads < 1:
            raise InputError(f"threads must be at least 1, got {threads}")
        return int(threads)
    first = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    return int(first) if first.isdigit() and int(first) > 0 else settings().cpu_threads


def _is_cupy_sparse(A: Any) -> bool:
    return type(A).__module__.startswith("cupyx.scipy.sparse")


def _host_rhs(b: Any) -> np.ndarray:
    """The right-hand side as a host float64 array. A CuPy array is downloaded (8 bytes per entry: the one
    transfer the dispatcher adds for a device vector; the matrix never travels with it)."""
    if type(b).__module__.split(".")[0] == "cupy":
        b = b.get()
    return np.asarray(b, dtype=np.float64)


def _same_pattern(old: _Matrix, new: _Matrix) -> bool:
    """True when two matrices store the same entries (compared where both are, on the GPU or on the host)."""
    if old.on_device and new.on_device and old.device == new.device:
        a, b = old.native, new.native
        if a.indptr is b.indptr and a.indices is b.indices:
            return True
        with a.data.device:
            from fea.solvers.gpu.factorization import same_arrays

            return same_arrays((a.indptr, b.indptr), (a.indices, b.indices))
    a, b = old.host, new.host
    if old._uploaded is not None and old._uploaded[1] != _pattern_checksum(a):
        return False  # its index arrays were edited in place since: the factorized pattern was another one
    if a.indptr is b.indptr and a.indices is b.indices:
        return True
    return a.nnz == b.nnz and np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)


def _checksum(values: np.ndarray) -> tuple[int, ...]:
    """CRC-32 of each part of an array's bytes (7 ms for 28.6 million values). It is there to notice a caller's
    mistake: a changed part goes unnoticed with a chance of about one in 4e9."""
    data = memoryview(np.ascontiguousarray(values)).cast("B")
    parts = [data[i:i + _CHECKSUM_PART_BYTES] for i in range(0, len(data), _CHECKSUM_PART_BYTES)]
    if len(parts) < 2:
        return tuple(zlib.crc32(part) for part in parts)
    with ThreadPoolExecutor(min(_CHECKSUM_THREADS, len(parts))) as pool:
        return tuple(pool.map(zlib.crc32, parts))


def _pattern_checksum(A: sp.csr_array) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return _checksum(A.indptr), _checksum(A.indices)


class _HostMatrix:
    """The products and row norms behind the error measures, for a SciPy matrix (on a GPU: ``DeviceMatrix``)."""

    columns_at_once: int | None = None  # all: one sparse product for the whole block

    def __init__(self, A: sp.csr_array):
        self.matrix = A
        self.abs = type(A)((abs(A.data), A.indices, A.indptr), shape=A.shape)  # shares the index arrays
        self.row_norm = _row_inf_norms(self.abs)
        self.row_top = np.max(self.row_norm)
        self.norm = np.max(self.abs.sum(axis=1))  # infinity norm

    def products(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``A @ X`` and ``|A| @ |X|`` for X of shape (n, k)."""
        if X.shape[1] == 1:  # as a vector, which is faster
            x = X[:, 0]
            return (self.matrix @ x).reshape(-1, 1), (self.abs @ abs(x)).reshape(-1, 1)
        return self.matrix @ X, self.abs @ abs(X)  # one sparse product for the whole block


def _error_measures(M: Any, X: Any, B: Any) -> tuple[float, float, float, float]:
    """Relative residual, normwise (contract) and componentwise backward error, and the float64 floor of the
    relative residual; each the maximum over the columns of X. ``M`` is a ``_HostMatrix`` with NumPy blocks or a
    ``DeviceMatrix`` with CuPy blocks: the formulas are the same code for both.

    The first two are made of the same pieces as ``fea.solvers.base.relative_residual`` and ``backward_error``
    and equal them. The matrix is multiplied once for all four, and a GPU is read twice, not once per number.
    """
    step = M.columns_at_once or X.shape[1]
    parts = [_block_measures(M, X[:, i:i + step], B[:, i:i + step]) for i in range(0, X.shape[1], step)]
    residual, normwise, omega, floor = (largest(values) for values in zip(*parts, strict=True))
    return residual, normwise, omega, floor


def _block_measures(M: Any, X: Any, B: Any) -> tuple[float, float, float, float]:
    AX, S = M.products(X)
    with np.errstate(over="ignore", invalid="ignore"):  # an overflow gives inf or NaN, and then an infinite measure
        R, absB = B - AX, abs(B)
        T = S + absB
        tops = [column_tops(V) for V in (R, S, absB, X, T)]
        r_top, s_top, b_top, x_top, t_top, r_norm, b_norm, t_norm, (row_top,), (norm_A,) = read_numbers(
            *tops, *(plain_norms(V) for V in (R, B, T)), M.row_top, M.norm)
        b_norm = safe_norms(B, b_top, b_norm)
        return (
            residual_ratio(safe_norms(R, r_top, r_norm), b_norm),
            largest(normwise_ratio(r, norm_A, x, b) for r, x, b in zip(r_top, x_top, b_top, strict=True)),
            largest(omegas(R, S, absB, M.row_norm, r_top, s_top, b_top, x_top, row_top)),
            largest(_EPS * t / b if b > 0 else 0.0 for t, b in zip(safe_norms(T, t_top, t_norm), b_norm, strict=True)),
        )


class _Matrix:
    """The system matrix where the caller left it (host or GPU), and its float64 error measures.

    A device matrix is measured on its card. So is a host matrix while a GPU backend holds its factor:
    ``upload`` puts it on the card once, the backend takes that copy by reference, and the answers are measured
    against it. It is this class's own upload of the caller's values, never something the backend made, so a
    backend that kept old values or factored something else is still found out.
    """

    def __init__(self, A: Any):
        self.on_device = _is_cupy_sparse(A)
        self._host: sp.csr_array | None = None
        self._host_measures: _HostMatrix | None = None
        self._card: Any = None  # a DeviceMatrix: the caller's device matrix, or the upload of the host one
        self._uploaded: tuple[Any, Any] | None = None  # checksums of the host values and pattern that were uploaded
        self.measured_on = "cpu"  # where the last measures were taken: "cpu" or "cuda:N"
        if self.on_device:
            if A.ndim != 2 or A.shape[0] != A.shape[1]:
                raise InputError(f"the matrix must be square, got shape {A.shape}")
            with A.data.device:
                import cupy as cp

                A = A.tocsr()  # a CSR matrix is taken as it is: no copy on the device, none to the host
                if A.dtype != np.float64:
                    A = A.astype(np.float64)
                if not bool(cp.isfinite(A.data).all()):
                    raise InputError("the matrix contains NaN or inf")
            self.native = A
            self.device: int | None = int(A.data.device.id)
        else:
            self.native = self._host = _as_square_csr(A)
            self.device = None
        self.n = int(self.native.shape[0])

    @property
    def host(self) -> sp.csr_array:
        """The matrix as SciPy CSR (downloaded once when it lives on the GPU)."""
        if self._host is None:
            self._host = _as_square_csr(self.native.get())
        return self._host

    def _on_host(self) -> _HostMatrix:
        if self._host_measures is None:
            self._host_measures = _HostMatrix(self.host)
        return self._host_measures

    @property
    def abs(self) -> sp.csr_array:
        """``|A|`` on the host, sharing the index arrays."""
        return self._on_host().abs

    def upload(self, device: int, like: _Matrix | None = None) -> Any:
        """The host matrix as CuPy CSR on this card, for a GPU backend and for the measures; None when the card
        has no room for it (the backend then takes the host matrix and reports that in its own words).

        ``like`` is a matrix that was uploaded before: when it had the same sparsity pattern then (by checksum),
        its index arrays on the card are used again, so only the values travel.
        """
        import cupy as cp
        import cupyx.scipy.sparse as csp

        from fea.solvers.gpu.factorization import _device_csr
        from fea.solvers.gpu.measure import DeviceMatrix

        self.drop_upload()
        A = self.host
        uploaded = _checksum(A.data), _pattern_checksum(A)
        try:
            with cp.cuda.Device(device):
                old = None if like is None or like._uploaded is None or like._uploaded[1] != uploaded[1] else like._card
                if old is not None and old.device == device:
                    old = old.matrix
                    out = csp.csr_matrix((cp.asarray(A.data), old.indices, old.indptr), shape=A.shape)
                else:
                    out = _device_csr(A, device)
                self._card, self._uploaded = DeviceMatrix(out), uploaded
        except MemoryError:  # CuPy's OutOfMemoryError
            return None
        return out

    def forget_upload(self) -> None:
        """Let go of the uploaded copy without emptying CuPy's pool: a backend may still hold it."""
        if self._uploaded is not None:
            self._card = self._uploaded = None

    def drop_upload(self) -> None:
        """Give the card memory of the uploaded copy back; a device matrix of the caller stays."""
        if self._uploaded is None:
            return
        device = self._card.device
        self.forget_upload()
        import cupy as cp

        with cp.cuda.Device(device):
            cp.get_default_memory_pool().free_all_blocks()

    def _on_card(self) -> Any:
        """The ``DeviceMatrix`` to measure with, or None when the host has to do it."""
        if self.on_device and self._card is None:
            try:
                from fea.solvers.gpu.measure import DeviceMatrix
            except (ImportError, ToolMissingError):  # a CPU backend solved it, so it is on the host too
                return None
            with self.native.data.device:
                self._card = DeviceMatrix(self.native)
        if self._uploaded is not None and self._uploaded != (_checksum(self.host.data), _pattern_checksum(self.host)):
            log.warning("the matrix was changed in place after it was factorized, without refactorize(); "
                        "the answer is measured on the host against the matrix as it is now")
            self.drop_upload()
            self._host_measures = None
        return self._card

    def measure(self, x: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
        """Relative residual, normwise and componentwise backward error and the residual's float64 floor, each
        the maximum over the columns (see ``_error_measures``; 0 for a block without columns)."""
        if x.size == 0:
            return 0.0, 0.0, 0.0, 0.0
        X, B = x.reshape(self.n, -1), b.reshape(self.n, -1)
        card = self._on_card()
        if card is not None:
            import cupy as cp

            try:
                with cp.cuda.Device(card.device):
                    out = _error_measures(card, cp.asarray(X), cp.asarray(B))
                self.measured_on = f"cuda:{card.device}"
                return out
            except MemoryError:  # the factor left no room for a few vectors
                log.info("no GPU memory left to measure the answer on the card; measured on the host")
        self.measured_on = "cpu"
        return _error_measures(self._on_host(), X, B)


def componentwise_error(A: Any, x: np.ndarray, b: np.ndarray) -> float:
    """The componentwise backward error of ``x`` for ``A x = b`` in float64: the number that decides here whether a direct
    answer is accepted (limit ``DIRECT_BACKWARD_TOL``). ``A`` is a SciPy matrix, or a CuPy one, measured on its card."""
    return _Matrix(A).measure(np.asarray(x, dtype=np.float64), np.asarray(b, dtype=np.float64))[2]


@dataclass
class _Candidate:
    """One backend's answer and how good it is."""

    x: np.ndarray
    precision: str
    iterations: int = 0
    reason: str | None = None  # why an iterative solve stopped
    krylov: dict[str, Any] | None = None
    history: list[float] | None = None
    notes: list[str] = field(default_factory=list)
    backend: str = ""
    factor_stats: dict[str, Any] = field(default_factory=dict)
    threads: int | None = None
    seconds: float = 0.0
    residual: float = float("inf")
    direct: bool = False  # from an exact float64 factor
    backward_error: float | None = None  # normwise, as in the contract
    omega: float = float("inf")  # componentwise backward error: this one decides
    floor: float = 0.0
    accepted_by: str | None = None
    measured_on: str = "cpu"  # or "cuda:N": where the four numbers above were computed
    perturbed: int = 0  # pivots the backend replaced: the factor is one of a nearby matrix
    refused: str | None = None  # why an answer within the residual tolerance was still not accepted

    @classmethod
    def from_info(cls, x: np.ndarray, precision: str, info: KrylovInfo, notes: list[str] | None = None) -> _Candidate:
        return cls(x, precision, info.iterations, info.reason, info.to_dict(), list(info.history), notes or [])


class FactoredSystem:
    """A matrix factored by the first backend in a chain that works; ``solve`` may move down the chain."""

    def __init__(self, A: Any, chain: list[str], *, precision: str, device: str | int, tol: float,
                 symmetric: bool, positive_definite: bool, near_nullspace: np.ndarray | None,
                 threads: int | None, max_refinement_iterations: int, backward_tol: float | None,
                 solver: LinearSolver | None = None, requested: str | None = None,
                 gpu_switched_off: str | None = None, keep_workers: bool = True,
                 low_memory: LowMemory | str | None = None, solver_options: Mapping[str, Any] | None = None, fallback: bool = True):
        """``requested`` is the backend as the caller named it ("auto", a name; None: the first of the chain),
        ``gpu_switched_off`` a GPU backend the caller asked for that the off switch removed from the chain,
        ``keep_workers`` whether a worker-process solver made here goes back to the pool when it is released;
        ``low_memory``, ``solver_options`` and ``fallback`` as in ``factorize``."""
        small.check_argument(low_memory)
        self._options = extra.check(solver_options)
        self._two_level_wanted, self._cudss_wanted = extra.two_level_arguments(solver_options), extra.cudss_arguments(solver_options)
        self._worker_wanted = extra.cpu_arguments(solver_options)
        #: The coarse space of a ``pcg_two_level`` that the caller named; closing the route takes nothing from that solver.
        self._coarse_space = getattr(low_memory, "coarse_space", None)
        closed = None
        if isinstance(low_memory, LowMemory):
            named = requested != "auto" and not fallback  # with "auto" the caller named no solver, and the chain is walked anyway
            closed = "off" if self._options.get("low_memory_route") == "off" else "no_fallback" if named else None
        self._low_memory: LowMemory | str | None = closed or low_memory
        self._route: small.Route | None = None  # the low-memory route, once it has opened
        self._route_closed: str | None = None  # why it did not, once that was asked
        self._matrix = _Matrix(A)
        self.n = self._matrix.n
        self.chain = chain
        self.first_choice = gpu_switched_off or chain[0]
        self._requested = chain[0] if requested is None else requested
        self._keep_workers = keep_workers
        self._lease: tuple[str, Any] | None = None  # (backend, pool key) while the solver is the pool's
        self.precision_request = precision
        self.tol = tol
        self.symmetric = symmetric
        self.positive_definite = positive_definite
        self.max_refinement_iterations = max_refinement_iterations
        self.backward_tol = backward_tol
        self.notes: list[str] = []  # chain events (unavailable, failed, not converged); kept for later solves
        self.attempts: list[dict[str, Any]] = []
        self.backend: str | None = None
        self.factor_seconds = 0.0
        self.refactorizations = 0
        #: Process ids of the solver workers this system has used, those of backends that failed included.
        self.worker_pids: set[int] = set()
        self.last_refactorize: dict[str, Any] | None = None  # mode, backend, seconds, reason of the last one
        self._fact: Factorization | None = None
        self._given = solver  # the caller's instance for the first backend: used, never closed
        self._solver: Any = None
        self._pos = 0
        self._device = device
        self._wanted: dict[str, Any] = {"threads": _thread_count(threads), "tol": tol}
        self._cpu_wanted = {"near_nullspace": near_nullspace, "backward_tol": backward_tol, "strict": False}
        if solver is not None and self._options:
            self.notes.append(f"{chain[0]}: solver_options do not reach a solver that the caller made")
        if gpu_switched_off is not None:
            self._record(gpu_switched_off, "unavailable", GPU_OFF_REASON, 0.0)
        if not self._advance():
            raise self._exhausted("factor the matrix")

    # -------------------------------------------------------------------------------------- chain

    def _gpu_index(self) -> int:
        """The CUDA device: where the matrix already is, else the one asked for, else the machine default."""
        if self._matrix.device is not None:
            return self._matrix.device
        from fea.core.gpu import resolve_device  # loads Warp, so only when a GPU backend is tried

        return resolve_device(self._device if isinstance(self._device, int) else None)

    def _wanted_for(self, name: str) -> dict[str, Any]:
        """The options for this backend; its constructor gets those of them that it takes."""
        route = None if self._route is None or name not in small.STEPS else self._route
        if name == "pcg_two_level":
            coarse = self._coarse_space if route is None else route.coarse
            wanted = {**self._wanted, **self._two_level_wanted, "backward_tol": self.backward_tol, "strict": False, "coarse_space": coarse}
        elif name in _GPU_BACKENDS:
            wanted = {**self._wanted, "precision": self.precision_request, **self._cudss_wanted}
        else:
            wanted = {**self._wanted, **self._cpu_wanted, **self._worker_wanted}
        if route is not None:
            wanted["tol"] = min(self.tol, small.TOLERANCE)
            if name == "pcg_amg":
                wanted.update(near_nullspace=route.near_nullspace(), maxiter=small.AMG_MAXITER)
        return wanted

    def _factorize_with(self, name: str, given: LinearSolver | None) -> Factorization:
        wanted = self._wanted_for(name)
        if name in _GPU_BACKENDS and given is None:
            wanted["device"] = self._gpu_index()
        if name == "pcg_amg" and given is None and (self._route is not None or self._worker_wanted):
            small.check_amg_memory(self.n, int(self._matrix.native.nnz), self._worker_wanted.get("memory_limit_bytes"))
        if given is not None:
            self._solver = given
        elif self._keep_workers and name in _POOLED_BACKENDS:
            self._solver, key = WORKER_POOL.acquire(name, wanted)
            self._lease = (name, key)
        else:
            self._solver = _construct(name, wanted)
        return self._factorize_current(name)

    def _factorize_current(self, name: str) -> Factorization:
        """Factor the matrix with the solver at hand. A device matrix goes to a GPU backend as it is."""
        flags = {"symmetric": self.symmetric, "positive_definite": self.positive_definite}
        if self._matrix.on_device and name in _GPU_BACKENDS:
            try:
                return self._solver.factorize(self._matrix.native, **flags)
            except InputError as exc:  # this solver takes host matrices only
                if name == "pcg_two_level":  # this one takes them: something else is wrong
                    raise
                self.notes.append(f"{name}: does not take a device matrix ({exc.message}); copied it to the host")
        try:
            return self._solver.factorize(self._matrix_for(name), **flags)
        finally:  # also when it failed: the worker is there all the same
            self._note_worker()

    def _matrix_for(self, name: str, like: _Matrix | None = None) -> Any:
        """The matrix as this backend gets it: a device matrix as it is and a host matrix uploaded for a GPU
        backend that takes one on its card, the host matrix for any other. ``like``: see ``_Matrix.upload``."""
        if name in _GPU_BACKENDS:
            if self._matrix.on_device:
                return self._matrix.native
            if getattr(self._solver, "takes_device_matrix", False) is True:
                uploaded = self._matrix.upload(int(self._solver.device), like)
                if uploaded is not None:
                    return uploaded
        return self._matrix.host

    def _note_worker(self) -> None:
        pid = getattr(self._solver, "worker_pid", None)
        if isinstance(pid, int):
            self.worker_pids.add(pid)

    def _release_solver(self) -> None:
        """Let go of the current solver: the caller's own stays open, a pooled one (an oracle solver with its
        worker process) goes back to the pool, any other one made here is closed."""
        self._matrix.drop_upload()
        solver, self._solver = self._solver, None
        lease, self._lease = self._lease, None
        if solver is None or solver is self._given:
            return
        if lease is not None:
            WORKER_POOL.release(lease[0], lease[1], solver)
        else:
            _close_quietly(solver)

    def _superlu_refused(self, name: str, given: LinearSolver | None) -> str | None:
        """Why SuperLU is not run here, or None when it may run."""
        if name != "superlu" or given is not None or self._requested == "superlu" or self.n <= SUPERLU_FALLBACK_MAX_DOFS:
            return None
        return (f"not run as a fallback above {SUPERLU_FALLBACK_MAX_DOFS:,} unknowns (this system has {self.n:,}): "
                "it runs on one thread and would take minutes to hours")

    def _exhausted(self, what: str) -> FeaError:
        """The error for a chain that ran out; it says so when SuperLU was held back, and what was missing.

        A caller that passed ``low_memory`` is told what did not fit, in numbers, and why there was no other way.
        """
        if self._low_memory is not None and small.shortages(self.attempts):
            return small.final_error(self.attempts, n=self.n, low_memory=self._low_memory, route=self._route, closed=self._route_closed,
                                     precision=self.precision_request, options=self._options)
        details = {"attempts": self.attempts}
        if not any(a["outcome"] == "refused" for a in self.attempts):
            return SolverError(f"no linear solver backend could {what}",
                               hint="see details for what each backend reported", details=details)
        missing = "; ".join(f"{a['backend']} ({a['outcome'].replace('_', ' ')}: {a['reason']})"
                            for a in self.attempts if a["outcome"] not in ("refused", "factored"))
        details["superlu_fallback_max_dofs"] = SUPERLU_FALLBACK_MAX_DOFS
        return SolverError(
            f"no linear solver backend could {what}: every faster backend failed, and SuperLU, the last resort, "
            f"is not run above {SUPERLU_FALLBACK_MAX_DOFS:,} unknowns (this system has {self.n:,})",
            code="superlu_refused",
            hint=f"what is missing: {missing or 'MUMPS, CHOLMOD or cuDSS'}. Repair that backend (fea doctor), or pass "
                 "backend='superlu' to run SuperLU anyway on one thread",
            details=details,
        )

    def _advance(self) -> bool:
        """Factor with the next backend in the chain that works, then prepare an iterative one if none fits in
        memory and the caller allowed it. False when nothing is left."""
        while self._pos < len(self.chain):
            name = self.chain[self._pos]
            given = self._given if self._pos == 0 else None
            self._pos += 1
            refused = self._superlu_refused(name, given)
            if refused is not None:
                self._record(name, "refused", refused, 0.0)
                continue
            t0 = time.perf_counter()
            try:
                fact = self._factorize_with(name, given)
            except Exception as exc:
                self._release_solver()
                outcome = "unavailable" if _unavailable(exc) else "factor_failed"
                if outcome == "factor_failed":
                    log.warning("linear solver %s failed to factor: %s", name, _describe(exc))
                self._record(name, outcome, _describe(exc), time.perf_counter() - t0, exc)
                continue
            self._took(name, fact, time.perf_counter() - t0)
            return True
        return self._advance_low_memory()

    def _took(self, name: str, fact: Factorization, seconds: float) -> None:
        self.factor_seconds += seconds
        self._fact, self.backend = fact, name
        self.attempts.append({"backend": name, "outcome": "factored", "seconds": seconds})

    def _record(self, name: str, outcome: str, why: str, seconds: float, exc: BaseException | None = None) -> None:
        """Keep a failed attempt; of ``exc`` also the code and the memory it needed, where it says so."""
        self.attempts.append({"backend": name, "outcome": outcome, "reason": why, "seconds": seconds,
                              **({} if exc is None else small.attempt_facts(exc))})
        self.notes.append(f"{name}: {outcome.replace('_', ' ')}: {why}")

    # ----------------------------------------------------------- when no factorisation fits in memory

    def _advance_low_memory(self) -> bool:
        """Prepare the next iterative solver of the low-memory route; False when it does not open or is at its end."""
        if self._low_memory is None or not small.shortages(self.attempts):
            return False
        if self._route is None:
            self._route_closed = small.why_closed(self._low_memory, self.attempts, symmetric=self.symmetric,
                                                  positive_definite=self.positive_definite)
            if self._route_closed is not None:
                return False
            tried = {a["backend"] for a in self.attempts}
            self._route = small.Route(self._low_memory, small.shortages(self.attempts), [s for s in small.STEPS if s not in tried])
            log.warning("no factorisation of %d unknowns fits in memory; trying iterative solvers", self.n)
            if not self._is_held():
                return False
        route = self._route
        route.current = None
        while route.waiting and route.ended is None:
            name = route.waiting.pop(0)
            missing = self._step_missing(name)
            if missing is not None:
                self._record(name, "unavailable", missing, 0.0)
            elif self._prepare_step(name):
                return True
        return False

    def _is_held(self) -> bool:
        """Whether no part of the model can move freely. Direct solvers find that out while they factor, and none got that far."""
        route = self._route
        try:
            route.energy = small.rigid_energy(self._matrix.host, route.near_nullspace())
        except MemoryError as exc:
            log.warning("the check that the model is held failed: %s", _describe(exc))
            self._route, self._route_closed = None, "no host memory for the check that the model is held"
            return False
        except (FeaError, np.linalg.LinAlgError) as exc:  # any other error is one of the caller's code and passes as it is
            log.warning("the check that the model is held failed: %s", _describe(exc))
            self._route, self._route_closed = None, f"the check that the model is held failed ({_describe(exc)})"
            return False
        route.held = route.energy >= small.HELD_LIMIT
        if not route.held:
            route.ended = "the model is not held"
        return route.held

    def _step_missing(self, name: str) -> str | None:
        """Why this iterative solver cannot be tried here, or None. Makes the coarse space of the mesh."""
        if name != "pcg_two_level":
            return None
        if not _gpu_allowed():
            return GPU_OFF_REASON
        if self._device == "cpu":
            return "it runs on the GPU, and device='cpu' was asked for"
        if not gpu_present():
            return "no NVIDIA GPU found"
        if self._route.given.coarse_space is None:
            return "the caller gave no coarse space of the mesh"
        try:
            self._route.coarse = self._route.given.coarse_space()
        except Exception as exc:
            return f"the coarse space could not be made: {_describe(exc)}"
        return None

    def _prepare_step(self, name: str) -> bool:
        """Prepare one iterative solver of the route. A failure that is not about memory ends the route: its small
        factorisation is the only one that has seen the matrix, and what it says must not be passed over."""
        route = self._route
        t0 = time.perf_counter()
        try:
            fact = self._factorize_with(name, None)
        except Exception as exc:
            self._release_solver()
            log.warning("linear solver %s could not be prepared: %s", name, _describe(exc))
            self._record(name, "unavailable" if _unavailable(exc) else "factor_failed", _describe(exc), time.perf_counter() - t0, exc)
            self._end_route_after(name, exc)
            return False
        self._took(name, fact, time.perf_counter() - t0)
        route.current, route.ran = name, True
        return True

    def _end_route_after(self, name: str, exc: BaseException) -> None:
        """End the route unless the error is about memory or something that is not installed."""
        if not (_unavailable(exc) or getattr(exc, "code", None) in small.MEMORY_CODES):
            self._route.ran, self._route.ended = True, f"{name}: {_describe(exc)}"

    def _refactorize_low_memory(self, new: _Matrix) -> FactoredSystem:
        """New values for the iterative solver that holds the system: the same solver, prepared again. The direct
        solvers are not asked again; they did not fit and the pattern is the same."""
        route, name = self._route, str(self.backend)
        t0, seconds_before = time.perf_counter(), self.factor_seconds
        self.free()
        self._matrix = new
        route.current, route.ran, self.backend = None, False, None
        if not (self._is_held() and self._prepare_step(name)):
            raise self._exhausted("factor the matrix")
        self.attempts.pop()  # the same solver again: not an attempt of the chain, as for any other backend
        seconds = time.perf_counter() - t0
        self.factor_seconds = seconds_before + seconds
        self.refactorizations += 1
        self.last_refactorize = {"mode": "new_factorization", "backend": name, "seconds": seconds,
                                 "reason": "an iterative solver is prepared anew for new values"}
        return self

    @property
    def _tol_now(self) -> float:
        """The relative residual an answer needs: in the low-memory route never looser than ``low_memory.TOLERANCE``."""
        return self.tol if self._route is None or self._route.current is None else min(self.tol, small.TOLERANCE)

    def _free_factor(self) -> None:
        if self._fact is not None:
            try:
                self._fact.free()
            except Exception as exc:  # freeing must never hide the result
                log.warning("free() of %s failed: %s", self.backend, _describe(exc))
        self._fact = None

    def free(self) -> None:
        """Release the factorization and close the solver, unless the caller passed it in. Safe to call twice."""
        self._free_factor()
        self._release_solver()

    def refactorize(self, A_new: Any) -> FactoredSystem:
        """Factor new values on the sparsity pattern of the factorized matrix; returns this system.

        For a Newton loop or a time integration: ``A_new`` has the stored entries of the matrix this system
        was made from (SciPy CSR, or CuPy CSR on the same GPU) and other values. The backend that holds the
        factorization now factors again:

        * with its symbolic analysis kept, where it offers ``refactorize`` (cuDSS, MUMPS, CHOLMOD's Cholesky);
        * otherwise, or when that fails, anew in the same solver, so in the same worker process (SuperLU, AMG,
          CHOLMOD's LDL^T of an indefinite matrix).

        ``last_refactorize`` and ``stats["refactorize"]`` of later results say which happened (``mode``:
        "analysis_reused" or "new_factorization", with the ``reason``). If the backend cannot factor the new
        values at all, the chain moves on to the next backend, as in ``factorize``; ``SolverError`` when
        none is left. A matrix of another order or sparsity pattern is refused with ``InputError`` (code
        ``pattern_mismatch``) and this system is unchanged: call ``factorize`` for it.

        Every later ``solve`` is measured and accepted against ``A_new``, never against the old matrix.
        """
        if self._fact is None:
            raise SolverError("this system holds no factorization: it was freed, or every backend failed",
                              hint="factorize again", details={"attempts": self.attempts})
        new = _Matrix(A_new)
        if new.n != self.n:
            raise InputError(f"refactorize needs a matrix of order {self.n}, got order {new.n}", code="pattern_mismatch",
                             hint="call factorize() for a matrix of another size")
        if not _same_pattern(self._matrix, new):
            raise InputError(
                "refactorize needs the sparsity pattern of the factorized matrix "
                f"({self._matrix.native.nnz:,} stored entries; the new matrix stores {new.native.nnz:,})",
                code="pattern_mismatch",
                hint="call factorize() for a new pattern; keep explicit zeros when assembling to keep one pattern",
            )
        if self._route is not None and self._route.current is not None:
            return self._refactorize_low_memory(new)
        t0 = time.perf_counter()
        seconds_before = self.factor_seconds
        name = str(self.backend)
        old, self._matrix = self._matrix, new
        mode, why = "analysis_reused", None
        refactor = getattr(self._fact, "refactorize", None)
        if callable(refactor):
            try:
                A = self._matrix_for(name, like=old)
                old.forget_upload()  # the backend lets go of the old values when it has the new ones
                out = refactor(A)
                del A
                if out is not None:
                    self._fact = out
            except Exception as exc:
                mode, why = "new_factorization", f"refactorize of {name} failed: {_describe(exc)}"
                if not isinstance(exc, NotSupportedError):  # that one is the backend's "no analysis to reuse"
                    log.warning("linear solver %s: %s; factorizing anew", name, why)
                    self.notes.append(f"{name}: {why}; factorized anew")
        else:
            mode, why = "new_factorization", f"{name} keeps no reusable analysis"
        if mode == "new_factorization":
            old.forget_upload()
            self._free_factor()  # first, so that the old and the new factor are never both in memory
            try:
                self._fact = self._factorize_current(name)
            except Exception as exc:
                self._release_solver()
                outcome = "unavailable" if _unavailable(exc) else "factor_failed"
                log.warning("linear solver %s failed to factor the new values: %s", name, _describe(exc))
                self._record(name, outcome, _describe(exc), time.perf_counter() - t0, exc)
                self.backend = None
                if not self._advance():
                    raise self._exhausted("factor the matrix") from exc
                why = f"{why}; {name} could not factor the new values, so the chain moved on to {self.backend}"
        seconds = time.perf_counter() - t0
        self.factor_seconds = seconds_before + seconds
        self.refactorizations += 1
        self.last_refactorize = {"mode": mode, "backend": str(self.backend), "seconds": seconds, "reason": why}
        return self

    def __enter__(self) -> FactoredSystem:
        return self

    def __exit__(self, *exc: object) -> None:
        self.free()

    @property
    def stats(self) -> dict[str, Any]:
        """Statistics of the current factorization."""
        return {} if self._fact is None else dict(self._fact.stats)

    # -------------------------------------------------------------------------------------- solve

    def _judge(self, c: _Candidate, b: np.ndarray, *, final: bool = True) -> _Candidate:
        """Measure a candidate in float64 against the original matrix and decide whether it passes.

        ``final=False`` holds a direct solve to ``backward_tol`` too, to find out whether polishing is worthwhile.
        """
        c.perturbed = self._perturbed_pivots()
        if not np.all(np.isfinite(c.x)):
            return c
        c.residual, c.backward_error, c.omega, c.floor = self._matrix.measure(c.x, b)
        c.measured_on = self._matrix.measured_on
        if c.perturbed and self.backward_tol is not None:
            # The factor is one of a nearby matrix. A small residual does not show how near (measured: residual
            # 4.5e-13 with an answer 1e7 times further off than the unperturbed solve), the componentwise
            # backward error against the original matrix does: it must pass, whatever the residual is.
            limit = max(self.backward_tol, DIRECT_BACKWARD_TOL) if final else self.backward_tol
            if c.omega <= limit:
                c.accepted_by = "relative_residual" if c.residual <= self._tol_now else "backward_error"
            elif c.residual <= self._tol_now:
                c.refused = (f"{c.perturbed} perturbed pivots: the componentwise backward error {c.omega:.2e} must be "
                             f"at or below {limit:.0e} for the answer to count, whatever the residual")
        elif c.residual <= self._tol_now:
            c.accepted_by = "relative_residual"
        elif self.backward_tol is not None:
            limit = max(self.backward_tol, DIRECT_BACKWARD_TOL) if c.direct and final else self.backward_tol
            if c.omega <= limit:
                c.accepted_by = "backward_error"
        return c

    def _perturbed_pivots(self) -> int:
        """Pivots the current factorization replaced, as its backend counted them (0 when it does not say)."""
        count = (getattr(self._fact, "stats", None) or {}).get("perturbed_pivots")
        return int(count) if isinstance(count, int | np.integer) and count > 0 else 0

    def _krylov(self, b: np.ndarray, x0: np.ndarray | None, maxiter: int,
                tol: float | None = None) -> tuple[np.ndarray, KrylovInfo, list[str]]:
        """Float64 PCG or GMRES on the host around the current factor (``tol``: None is the system's)."""
        A = self._matrix.host
        kw: dict[str, Any] = {"preconditioner": self._fact, "tol": self.tol if tol is None else tol, "maxiter": maxiter,
                              "x0": x0, "backward_tol": self.backward_tol}
        if self.backward_tol is not None and not self._matrix.on_device:
            kw["abs_matvec"] = self._matrix.abs
        if not (self.symmetric and self.positive_definite):
            return *gmres(A, b, **kw), []
        x, info = pcg(A, b, **kw)
        if info.reason != "indefinite" or info.iterations >= maxiter:
            return x, info, []
        # a low-precision factor of a stiff SPD matrix can have negative pivots: GMRES copes with that
        kw.update(x0=x, maxiter=maxiter - info.iterations)
        x, more = gmres(A, b, **kw)
        more.iterations += info.iterations
        return x, more, [f"{self.backend}: preconditioner not positive definite; switched to GMRES"]

    def _solve_current(self, b: np.ndarray) -> _Candidate:
        """Solve with the current factorization: its own refined solve, mixed precision, iterative or direct."""
        fact = self._fact
        assert fact is not None
        refined = getattr(fact, "solve_refined", None)
        if callable(refined):  # the GPU factor runs its float64 loop on the device
            def refine(maxiter: int) -> SolveResult:
                try:
                    return refined(b, tol=REFINED_TOL_MARGIN * self.tol, maxiter=maxiter)
                except ConvergenceError as exc:
                    if not float(exc.details.get("residual", np.inf)) <= self.tol:
                        raise
                    return refined(b, tol=self.tol, maxiter=maxiter)  # only the margin was missed

            most = self.max_refinement_iterations
            # a direct solve is polished as briefly as on the CPU, and for longer only when that was not enough
            few = min(POLISH_MAX_ITERATIONS, most) if fact.exact else most
            try:
                try:
                    r = refine(few)
                    if few < most and self._perturbed_pivots() and self.backward_tol is not None:
                        omega = r.componentwise_backward_error  # the test such an answer has to pass in ``_judge``
                        if omega is None or not omega <= max(self.backward_tol, DIRECT_BACKWARD_TOL):
                            r = refine(most)
                except ConvergenceError:
                    if few == most:
                        raise
                    r = refine(most)
            except ConvergenceError as exc:  # keep a measured answer, so the miss can be reported
                d = exc.details
                return _Candidate(np.asarray(fact.solve(b), dtype=np.float64), str(d.get("precision", "fp32-factor")),
                                  int(d.get("iterations", 0)), str(d.get("reason", exc.message)),
                                  history=list(d.get("history", [])), notes=[f"{self.backend}: {exc.message}"])
            aim = [_refined_aim_note(self.backend, self.tol)] if r.notes else []
            return _Candidate(r.x, r.precision, r.iterations, r.stats.get("reason"), notes=list(r.notes) + aim,
                              history=list(r.stats.get("history", [])), direct=bool(fact.exact))
        # a factor with perturbed pivots is accepted on the backward error only: the loop must not stop earlier
        strict = {"tol": PERTURBED_RESIDUAL_TOL} if self._perturbed_pivots() and self.backward_tol is not None else {}
        if not fact.exact:
            x, info, notes = self._krylov(b, None, self.max_refinement_iterations, **strict)
            low = fact.stats.get("precision", "fp32")
            return _Candidate.from_info(x, f"{low}-factor+fp64-{info.method}", info, notes)
        x = np.asarray(fact.solve(b), dtype=np.float64)
        info = getattr(fact, "last_info", None)
        if isinstance(info, KrylovInfo):  # an iterative backend (AMG-PCG, two-level CG)
            return _Candidate.from_info(x, f"{getattr(fact, 'label', 'fp64-amg')}-{info.method}", info)
        direct = self._judge(_Candidate(x, str(fact.stats.get("precision", "fp64")), direct=True), b, final=False)
        if direct.accepted_by or not np.all(np.isfinite(x)):
            return direct
        x, info, notes = self._krylov(b, x, POLISH_MAX_ITERATIONS, **strict)
        notes.append(f"{self.backend}: direct solve polished with {info.iterations} {info.method} steps")
        polished = _Candidate.from_info(x, direct.precision, info, notes)
        polished.direct = True
        return polished

    def solve(self, b: np.ndarray) -> SolveResult:
        """Solve A x = b for b of shape (n,) or (n, k); moves down the chain if the current backend misses.

        ``b`` is a NumPy array, or a CuPy array (downloaded once); ``x`` in the result is a NumPy array.
        """
        b = _host_rhs(b)
        if b.ndim not in (1, 2) or b.shape[0] != self.n:
            raise InputError(f"right-hand side must have shape ({self.n},) or ({self.n}, k), got {b.shape}")
        if not np.all(np.isfinite(b)):
            raise InputError("right-hand side contains NaN or inf")
        if self._fact is None:
            raise SolverError("this system holds no factorization: it was freed, or every backend failed",
                              hint="factorize again", details={"attempts": self.attempts})
        t0 = time.perf_counter()
        factor_before = self.factor_seconds
        if b.size == 0:  # a block without columns: nothing to solve, and nothing a backend could get wrong
            c = _Candidate(np.zeros(b.shape), str(self._fact.stats.get("precision", "fp64")), direct=True,
                           backend=str(self.backend), factor_stats=dict(self._fact.stats), residual=0.0,
                           backward_error=0.0, omega=0.0, accepted_by="relative_residual")
            c.threads = getattr(self._solver, "threads", None) or self._wanted["threads"]
            return self._result(c, t0, factor_before)
        best: _Candidate | None = None
        while self._fact is not None:
            name = str(self.backend)
            ts = time.perf_counter()
            try:
                c = self._solve_current(b)
                c.seconds = time.perf_counter() - ts
                if c.accepted_by is None:
                    self._judge(c, b)
            except Exception as exc:
                log.warning("linear solver %s failed to solve: %s", name, _describe(exc))
                self._record(name, "solve_failed", _describe(exc), time.perf_counter() - ts, exc)
                if self._route is not None and self._route.current is not None:
                    self._end_route_after(name, exc)
            else:
                c.backend, c.factor_stats = name, dict(self._fact.stats)
                c.threads = getattr(self._solver, "threads", None) or self._wanted["threads"]
                if c.perturbed:
                    c.notes.append(
                        f"{name}: {c.perturbed} pivot(s) were perturbed in the factorization, which is therefore one of "
                        "a nearby matrix; the answer was measured in float64 against the original matrix "
                        f"(componentwise backward error {c.omega:.2e})"
                    )
                if c.accepted_by:
                    return self._result(c, t0, factor_before)
                why = (f"missed the tolerance: relative residual {c.residual:.3e} (tol {self._tol_now:.1e}), "
                       f"componentwise backward error {c.omega:.2e} (tol {self.backward_tol})"
                       + (f" after {c.iterations} iterations ({c.reason})" if c.reason else "")
                       + (f"; {c.refused}" if c.refused else ""))
                log.warning("linear solver %s %s", name, why)
                self._record(name, "not_converged", why, c.seconds)
                if self._route is not None and self._route.current is not None and c.reason not in small.GO_ON:
                    self._route.ended = f"{name} stopped with {c.reason}"
                if np.isfinite(c.omega) and (best is None or c.omega < best.omega):
                    best = c
            self.free()
            self._advance()
        if best is None or self._route is not None:  # in the low-memory route a missed tolerance is no result
            raise self._exhausted("solve the system")
        best.notes.append(f"NOT CONVERGED: the best result, from {best.backend}, misses the tolerance")
        return self._result(best, t0, factor_before)

    def _result(self, c: _Candidate, t0: float, factor_before: float) -> SolveResult:
        stats: dict[str, Any] = {
            "factor": c.factor_stats,
            "attempts": list(self.attempts),
            "accepted_by": c.accepted_by,
            "componentwise_backward_error": c.omega,
            "residual_floor_estimate": c.floor,
            "chain": list(self.chain),
            "precision_requested": self.precision_request,
            "threads": c.threads,
            "stop_reason": c.reason,
            "measured_on": c.measured_on,
        }
        if self.worker_pids:
            stats["worker_pids"] = sorted(self.worker_pids)
        for key in ("arithmetic", "escalated_from"):  # a backend that changed precision inside itself says so
            if c.factor_stats.get(key) is not None:  # here; ``fallback_from`` is for a change of backend
                stats[key] = c.factor_stats[key]
        if c.perturbed:
            stats["perturbed_pivots"] = c.perturbed
        if self.last_refactorize is not None:
            stats["refactorize"] = {**self.last_refactorize, "count": self.refactorizations}
        if c.krylov is not None:
            stats["krylov"] = c.krylov
        if c.history is not None:
            stats["residual_history"] = c.history
        notes = self.notes + c.notes
        if self._route is not None and self._route.current == c.backend:
            stats["low_memory"] = small.report(self._route, n=self.n, factor_stats=c.factor_stats, info={
                "iterations": c.iterations, "reason": c.reason, "claimed_residual": c.history[-1] if c.history else None,
                "relative_residual": c.residual, "componentwise_backward_error": c.omega, "rounding_floor": c.floor,
                "accepted_by": "residual" if c.accepted_by == "relative_residual" else c.accepted_by, "tolerance": self._tol_now,
                "backward_tolerance": self.backward_tol, "iteration_limit": self._solver.solve_options["maxiter"],
            })
            notes.append(small.note(self._route, c.iterations))
        if c.accepted_by == "backward_error":
            notes.append(
                f"relative residual {c.residual:.2e} is above the tolerance asked for ({self._tol_now:.1e}) but at the float64 rounding floor "
                f"(about {c.floor:.1e} for this system); accepted on componentwise backward error {c.omega:.2e}"
            )
        return SolveResult(
            x=c.x, residual=c.residual, backend=c.backend, precision=c.precision, iterations=c.iterations,
            converged=c.accepted_by is not None,
            fallback_from=self.first_choice if c.backend != self.first_choice else None,
            timings={"factor": self.factor_seconds - factor_before, "solve": c.seconds, "total": time.perf_counter() - t0},
            notes=notes, stats=stats, backward_error=c.backward_error,
            componentwise_backward_error=c.omega,
        )


def _check_options(precision: str, tol: float, max_refinement_iterations: int, backward_tol: float | None) -> None:
    if precision not in PRECISIONS:
        raise InputError(f"unknown precision {precision!r}", hint="choices: " + ", ".join(repr(p) for p in PRECISIONS))
    if not 0.0 < tol < 1.0:
        raise InputError(f"tol must be in (0, 1), got {tol}")
    if max_refinement_iterations < 1:
        raise InputError(f"max_refinement_iterations must be at least 1, got {max_refinement_iterations}")
    if backward_tol is not None and not 0.0 < backward_tol < 1.0:
        raise InputError(f"backward_tol must be in (0, 1) or None, got {backward_tol}")


def factorize(
    A: Any,
    *,
    backend: str | LinearSolver = "auto",
    precision: str = "mixed",
    device: str | int = "auto",
    tol: float = 1e-10,
    symmetric: bool = True,
    positive_definite: bool = True,
    near_nullspace: np.ndarray | None = None,
    threads: int | None = None,
    max_refinement_iterations: int = DEFAULT_MAX_REFINEMENT_ITERATIONS,
    backward_tol: float | None = DEFAULT_BACKWARD_TOL,
    fallback: bool = True,
    keep_workers: bool = True,
    low_memory: LowMemory | str | None = None,
    solver_options: Mapping[str, Any] | None = None,
) -> FactoredSystem:
    """Factor A once for repeated solves; ``.solve(b)`` returns a ``SolveResult``. Call ``.free()`` when done.

    ``A`` is SciPy CSR, or CuPy CSR on a GPU (taken by reference). For new values on the same sparsity pattern
    call ``.refactorize(A_new)`` on the result instead of factorizing again: the backend keeps its analysis.

    ``backend`` is a name or a solver instance; an instance is used first and is never closed here. A MUMPS
    or CHOLMOD solver made here by name comes from the pool of this process and goes back to it on ``free()``,
    so the next factorization reuses its worker process; ``keep_workers=False`` closes it instead.

    ``precision`` is one of ``PRECISIONS`` and goes to the GPU backend ("emulated": cuDSS emulated float64);
    CPU backends factor in float64 whatever it is. If the backend changes precision by itself, the result's
    ``stats["escalated_from"]`` and ``stats["arithmetic"]`` say so and ``fallback_from`` stays None.

    ``low_memory`` is a ``LowMemory`` object: when no direct solver of the chain fits in memory and the matrix was
    said to be symmetric positive definite, an iterative solver takes over (see the module text), to a tolerance no
    looser than ``fea.solvers.low_memory.TOLERANCE``. A text instead says why that is not for this caller ("eigen",
    "transient", "thermal_stress", "radiation", "off"); it changes the final error only. ``backend="pcg_two_level"``
    takes its coarse space from the same object and is refused without one. ``solver_options`` has the keys of
    ``fea.solvers.options.SOLVER_OPTIONS``: settings of cuDSS and memory limits.

    ``fallback=False`` with a named backend: no other solver answers, the iterative ones of ``low_memory`` included. The
    chain of ``backend="auto"`` is walked either way.

    Every record in ``stats["attempts"]``, and in ``details["attempts"]`` of an error, has ``backend``, ``outcome``, ``seconds``
    and, when it failed, ``reason``. A failure with an engine error adds its ``code``; one for memory also ``needed_bytes``
    and ``available_bytes`` where they are known (and ``hybrid_min_bytes`` from cuDSS); a float32 factor that was being
    replaced adds ``escalated_from`` and ``escalation_reason``.
    """
    _check_options(precision, tol, max_refinement_iterations, backward_tol)
    chain, requested, switched_off = _plan_chain(backend, device, symmetric=symmetric,
                                                 positive_definite=positive_definite, fallback=fallback)
    two_level = getattr(backend, "name", backend) == "pcg_two_level"
    if two_level and getattr(low_memory if isinstance(backend, str) else backend, "coarse_space", None) is None:  # it can never have run
        if not (symmetric and positive_definite):  # and a coarse space would not help
            raise NotSupportedError("the solver 'pcg_two_level' needs a symmetric positive definite matrix", code="iterative_needs_spd",
                                    hint="use a direct solver: cudss or mumps")
        raise InputError("the solver 'pcg_two_level' needs the coarse space of the mesh, and none was given", code="coarse_space_missing",
                         hint="leave the solver out, or name cudss, mumps, cholmod or pcg_amg; a caller with a mesh passes low_memory"
                              ", or coarse_space to a solver of its own")
    return FactoredSystem(A, chain, precision=precision, device=device, tol=tol, symmetric=symmetric,
                          positive_definite=positive_definite, near_nullspace=near_nullspace, threads=threads,
                          max_refinement_iterations=max_refinement_iterations, backward_tol=backward_tol,
                          solver=None if isinstance(backend, str) else backend, requested=requested,
                          gpu_switched_off=switched_off, keep_workers=keep_workers, low_memory=low_memory,
                          solver_options=solver_options, fallback=fallback)


def solve_linear(
    A: Any,
    b: np.ndarray,
    *,
    backend: str | LinearSolver = "auto",
    precision: str = "mixed",
    device: str | int = "auto",
    tol: float = 1e-10,
    symmetric: bool = True,
    positive_definite: bool = True,
    near_nullspace: np.ndarray | None = None,
    threads: int | None = None,
    max_refinement_iterations: int = DEFAULT_MAX_REFINEMENT_ITERATIONS,
    backward_tol: float | None = DEFAULT_BACKWARD_TOL,
    fallback: bool = True,
    keep_workers: bool = True,
    low_memory: LowMemory | str | None = None,
    solver_options: Mapping[str, Any] | None = None,
) -> SolveResult:
    """Solve A x = b with the chosen backend chain; residual and backward error are always measured in float64.

    ``A`` is SciPy CSR or CuPy CSR, ``b`` a NumPy or CuPy array of shape (n,) or (n, k); a block is handed to
    the backend as a block and ``x`` comes back as a NumPy array. ``backend`` is a name or a
    solver instance; an instance stays open and is the caller's to close. A MUMPS or CHOLMOD solver made here
    by name is kept idle in this process for the next call (its worker process takes 0.5 to 1.3 s to start):
    see ``close_pooled_solvers``. ``keep_workers=False`` closes it with this call. Other solvers made here are
    closed here. ``low_memory`` and ``solver_options`` are those of ``factorize``.
    """
    t0 = time.perf_counter()
    b = _host_rhs(b)
    if hasattr(A, "shape") and b.shape[:1] != tuple(A.shape[:1]):
        raise InputError(f"right-hand side has {b.shape[0] if b.ndim else 0} rows, the matrix has {A.shape[0]}")
    system = factorize(A, backend=backend, precision=precision, device=device, tol=tol, symmetric=symmetric,
                       positive_definite=positive_definite, near_nullspace=near_nullspace, threads=threads,
                       max_refinement_iterations=max_refinement_iterations, backward_tol=backward_tol,
                       fallback=fallback, keep_workers=keep_workers, low_memory=low_memory, solver_options=solver_options)
    with system:
        result = system.solve(b)
    result.timings["factor"] = system.factor_seconds
    result.timings["total"] = time.perf_counter() - t0
    return result


# ------------------------------------------------------------------------------------ availability


def _probe_matrix(n: int = 30) -> sp.csr_array:
    main = np.full(n, 2.5)
    off = np.full(n - 1, -1.0)
    return sp.csr_array(sp.diags_array([off, main, off], offsets=[-1, 0, 1]))


def _probe(name: str) -> str:
    if name in _GPU_BACKENDS and not _gpu_allowed():
        return f"unavailable: {GPU_OFF_REASON}"
    if name in _GPU_BACKENDS and not gpu_present():
        return "unavailable: no NVIDIA GPU found"
    A = _probe_matrix()
    b = np.arange(1.0, A.shape[0] + 1.0)
    # the two-level solver needs a coarse space; for a system without a mesh every unknown is one
    spaces = LowMemory(coarse_space=lambda: sp.identity(A.shape[0], format="csr")) if name == "pcg_two_level" else None
    try:  # a one-thread worker of its own, closed with the probe: the pool keeps the workers real solves use
        r = solve_linear(A, b, backend=name, precision="double", threads=1, fallback=False, keep_workers=False, low_memory=spaces)
    except SolverError as exc:
        attempts = exc.details.get("attempts") or [{}]
        return f"unavailable: {attempts[-1].get('reason', exc.message)}"
    except Exception as exc:
        return f"unavailable: {_describe(exc)}"
    return "ok" if r.converged else f"unavailable: wrong answer on a tiny test system (relative residual {r.residual:.1e})"


@lru_cache(maxsize=1)
def _availability() -> tuple[tuple[str, str], ...]:
    return tuple((name, _probe(name)) for name in SOLVER_FACTORIES)


def available_backends(refresh: bool = False) -> dict[str, str]:
    """Each backend name -> "ok" or "unavailable: why", from a tiny solve on this machine (cached)."""
    if refresh:
        _availability.cache_clear()
        _driver_reports_gpu.cache_clear()
    return dict(_availability())
