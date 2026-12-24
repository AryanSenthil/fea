"""The linear solve inside Newton's method. Pluggable: any ``solve(A, b) -> x`` works.

The tangent is symmetric but can be indefinite (near a limit load or a buckling point), so the
default is an LU or LDL^T factorisation, never Cholesky.

``SessionSolve`` is the default. It keeps one solver open for the whole run, because a Newton run solves
the same sparsity pattern dozens of times:

* small systems: SciPy's SuperLU in this process (``SparseLU``);
* a GPU that is present and allowed: cuDSS through ``fea.solvers.base.get_solver("cudss")`` with its emulated
  float64 factor (``GPU_PRECISION``; native float64 when that build of the solver has none), the symbolic
  analysis done once and ``refactorize`` on every later tangent;
* otherwise the CPU chain of ``fea.solvers.api.factorize`` in float64 for an indefinite matrix (MUMPS, then
  SuperLU up to the dispatcher's size limit). The worker process comes from the dispatcher's pool. The
  factored system is kept between the solves of a run and refactorised, so MUMPS analyses the pattern once.
  CHOLMOD is never used: it is for positive definite matrices, and on an indefinite tangent it was measured
  about nine times slower than MUMPS.

The GPU factor is called directly and not through the dispatcher, on purpose: both give the same answers, but the
dispatcher checks and polishes every solve in its own way, which took five times as long on a run to a limit load
(a cylinder of 8,415 unknowns, 234 iterations: 53.9 s against 9.1 s; the numbers are in the study's report).

A matrix may also come as CuPy CSR on the solver's card (``takes_matrix_on`` says when that is welcome): the GPU
element kernel makes it there. The factorisation then uses it in place and the answer is checked on the card; a
system that has to go to the CPU is copied to the host first.

Every answer is checked against the matrix in float64 here. A GPU answer that misses the limit after two
refinement steps is refined on the card with the factor as a preconditioner (``solve_refined``); when that
misses too, the system is solved again on the CPU and the count is kept in ``stats``. Call ``close()`` at the
end (the driver does it for a solver it created).

``AutoSolve`` is the older default (a new ``solve_linear`` call each time) and stays for callers that use it.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fea.core.errors import InputError, SolverError

log = logging.getLogger(__name__)

LinearSolve = Callable[[sp.spmatrix, np.ndarray], np.ndarray]

#: Below this many unknowns the default solve stays in-process (SuperLU); above it, ``solve_linear`` is tried first.
#: Measured 2026-12-21: SuperLU takes 0.5 s at 6k unknowns; a MUMPS worker costs about 1.5 s there and 9 s at 45k.
SMALL_SYSTEM_DOF = 15_000
#: With a GPU that may be used, systems above this many unknowns go to cuDSS. Measured 2026-12-22 (RTX A6000,
#: kept-open solver, per Newton solve): 1,944 unknowns SuperLU 0.05 s, cuDSS 0.007 s; 6,084: 0.62 s against 0.015 s;
#: 13,872: 3.2 s against 0.09 s; 26,460: 13 s against 0.11 s. The first GPU solve of a process costs about 2 s,
#: which a run of 15 solves earns back from about 4,000 unknowns.
GPU_MIN_DOF = 4_000
#: Up to this many unknowns the default solve counts negative pivots (it copies the U factor to do so).
PIVOT_CHECK_MAX_DOF = 150_000
#: Relative residual above which the default solve does one step of iterative refinement.
REFINE_ABOVE = 1.0e-12
#: Relative residual above which the symmetric-mode factorisation is abandoned for a fully pivoted one.
REPIVOT_ABOVE = 1.0e-6
#: SuperLU diagonal pivot threshold in symmetric mode (0 keeps every pivot on the diagonal).
DIAG_PIVOT_THRESHOLD = 0.001
#: A pivot this small against the largest one means the tangent is singular (a free rigid-body motion, a limit load).
SINGULAR_PIVOT_RATIO = 1.0e-13
#: ``SessionSolve``: refinement steps with the same factor when the float64 residual is above ``REFINE_ABOVE``.
MAX_REFINEMENT_STEPS = 2
#: ``SessionSolve``: a relative residual above this after refinement sends the system to the next solver.
ACCEPT_RESIDUAL = 1.0e-6
#: How the dispatcher says that ``refactorize`` kept the symbolic analysis (``last_refactorize["mode"]``).
ANALYSIS_REUSED = "analysis_reused"
#: ``SessionSolve``: an answer whose relative residual is above ``ACCEPT_RESIDUAL`` still counts when its componentwise
#: backward error (each row's residual against ``|A| |x| + |b|`` of that row) is below this, the dispatcher's own limit
#: (``fea.solvers.api.DIRECT_BACKWARD_TOL``). Close to a limit load the tangent is almost singular and ``x`` is huge, so no
#: float64 solver can make ``|r| / |b|`` small; a small backward error says that the answer is exact for a tangent changed
#: in its last digits, which is all that can be had. Row by row, because one number for the whole system cannot see a wrong
#: answer in a very soft part, nor the pivots that cuDSS replaces (they change the tangent by 1e-13 of its largest entry).
ACCEPT_BACKWARD = 1.0e-12
#: ``SessionSolve``: after this many GPU errors in a row (not inaccurate answers) the GPU is dropped for the run.
GPU_FAILURES_BEFORE_CPU = 2
#: ``SessionSolve``: after this many GPU answers in a row that missed the residual limit, the GPU sits out
#: ``GPU_PAUSE_SOLVES`` systems and is then tried again (a tangent near a limit load is close to singular and the
#: GPU factor, which cannot move pivots between its blocks, loses accuracy there; further along it is fine again).
GPU_MISSES_BEFORE_PAUSE = 2
GPU_PAUSE_SOLVES = 8
#: ``SessionSolve``: tolerance asked of the GPU's Krylov refinement, two digits below ``ACCEPT_RESIDUAL``.
GPU_KRYLOV_TOL = 1.0e-8
#: SuperLU in this process is not started as a last resort above this many unknowns (the dispatcher's own limit,
#: ``fea.solvers.api.SUPERLU_FALLBACK_MAX_DOFS``, is read when it can be: one thread, minutes to hours beyond it).
LAST_RESORT_MAX_DOF = 100_000
#: Backends ``SessionSolve`` takes by name. PCG and CHOLMOD are left out: the tangent can be indefinite.
SESSION_BACKENDS = ("auto", "cudss", "mumps", "superlu")
#: Why a solver of the platform that is not in ``SESSION_BACKENDS`` is refused.
REFUSED_BACKENDS = {
    "pcg_amg": "an iterative solver needs a positive definite matrix and the Newton tangent can be indefinite",
    "cholmod": "a Cholesky factorisation needs a positive definite matrix and the Newton tangent can be indefinite",
}
#: Factor precisions of the GPU solver, in the order they are tried: cuDSS's emulated float64 first (direct-solve
#: accuracy, a trustworthy pivot count, and a faster factorisation than native float64 on this card), then native.
GPU_PRECISIONS = ("emulated", "double")
SESSION_DEVICES = ("auto", "cpu", "gpu")


class SparseLU:
    """SciPy SuperLU in symmetric mode, with one refinement step, a singularity test and a count of negative pivots.

    After a call, ``info`` holds ``backend``, ``residual`` (relative, float64), ``seconds`` and
    ``negative_pivots`` (``None`` when pivoting left the diagonal or the system is too large to check).
    """

    def __init__(self, pivot_check_max_dof: int = PIVOT_CHECK_MAX_DOF):
        self.pivot_check_max_dof = pivot_check_max_dof
        self.info: dict[str, Any] = {}
        self._last: tuple[Any, sp.csc_matrix] | None = None  # the factor and the matrix of the last call

    def again(self, b: np.ndarray) -> np.ndarray:
        """Solve another right-hand side with the matrix and the factor of the last call (one refinement step)."""
        if self._last is None:
            raise SolverError("there is no factorisation to solve with again", code="no_factorization")
        lu, a = self._last
        b = np.asarray(b, dtype=np.float64)
        x = lu.solve(b)
        if _residual(a, x, b) > REFINE_ABOVE:
            x = x + lu.solve(b - a @ x)
        return x

    def forget(self) -> None:
        """Drop the factor kept for ``again``."""
        self._last = None

    def __call__(self, a: sp.spmatrix, b: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        self._last = None
        a = sp.csc_matrix(a)
        norm_b = float(np.linalg.norm(b))
        negative: int | None = None
        try:
            lu = spla.splu(a, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=DIAG_PIVOT_THRESHOLD, options={"SymmetricMode": True})
            x = lu.solve(b)
            res = float(np.linalg.norm(b - a @ x)) / norm_b if norm_b > 0 else 0.0
            if res > REFINE_ABOVE:
                x = x + lu.solve(b - a @ x)
                res = float(np.linalg.norm(b - a @ x)) / norm_b
            if a.shape[0] <= self.pivot_check_max_dof:
                pivots = lu.U.diagonal()
                size = np.abs(pivots)
                if size.min() < SINGULAR_PIVOT_RATIO * size.max():
                    raise SolverError(
                        f"the tangent stiffness is singular (smallest pivot {size.min():.2e} against {size.max():.2e})",
                        code="singular_tangent",
                        hint="check the supports: a free rigid-body motion or a limit load makes the tangent singular")
                if np.array_equal(lu.perm_r, lu.perm_c):
                    negative = int(np.count_nonzero(pivots < 0.0))
        except RuntimeError:  # exactly singular in symmetric mode
            res = np.inf
        if not res <= REPIVOT_ABOVE:
            negative = None
            try:
                lu = spla.splu(a)
            except RuntimeError as exc:
                raise SolverError("the tangent stiffness is singular", code="singular_tangent",
                                  hint="check the supports: a free rigid-body motion or a limit load makes the tangent singular") from exc
            x = lu.solve(b)
            res = float(np.linalg.norm(b - a @ x)) / norm_b if norm_b > 0 else 0.0
        self._last = (lu, a)
        self.info = {"backend": "superlu", "residual": res, "negative_pivots": negative, "seconds": time.perf_counter() - t0}
        return x


class AutoSolve:
    """The default: SuperLU for small systems, ``fea.solvers.api.solve_linear`` in float64 for large ones.

    ``device="cpu"`` (the default) keeps the solve on the CPU (the dispatcher's chain for an indefinite matrix:
    MUMPS, then SuperLU); ``device="auto"`` lets ``solve_linear`` use cuDSS in float64 when a GPU is present.
    ``backend`` names one backend.
    """

    def __init__(self, threads: int | None = None, small_system_dof: int = SMALL_SYSTEM_DOF, *, device: str | int = "cpu",
                 backend: str = "auto"):
        self.threads = threads
        self.small_system_dof = small_system_dof
        self.device = device
        self.backend = backend
        self._lu = SparseLU()
        self._api: Any = None
        self.info: dict[str, Any] = {}

    def _solve_linear(self):
        if self._api is None:
            try:
                from fea.solvers.api import solve_linear

                self._api = solve_linear
            except Exception as exc:  # the solver engine is another builder's package and may be absent
                log.info("fea.solvers.api is not available (%s); using SuperLU", exc)
                self._api = False
        return self._api

    def __call__(self, a: sp.spmatrix, b: np.ndarray) -> np.ndarray:
        if a.shape[0] > self.small_system_dof and self._solve_linear():
            t0 = time.perf_counter()
            try:
                res = self._api(a, b, backend=self.backend, precision="double", device=self.device, symmetric=True,
                                positive_definite=False, threads=self.threads)
                if res.converged and np.isfinite(res.x).all():
                    self.info = {"backend": res.backend, "residual": float(res.residual),
                                 "negative_pivots": _negative_pivots(res), "seconds": time.perf_counter() - t0}
                    return res.x
                log.warning("solve_linear did not converge (residual %.2e); using SuperLU", res.residual)
            except Exception as exc:
                log.warning("solve_linear failed (%s); using SuperLU", exc)
        x = self._lu(a, b)
        self.info = self._lu.info
        return x


#: The environment variable that gives a process its card, or ``none`` for no GPU, and the module a job of the engine runs in.
GPU_DEVICE_ENV = "FEA_GPU_DEVICE"
WORKER_MODULE = "fea.engine.worker"


def gpu_off_reason() -> str:
    """Why the settings give this process no GPU: the CPU lane it runs in, its environment, or the machine's own setting.

    The engine starts the worker of a CPU lane with ``FEA_GPU_DEVICE=none``: nobody switched the GPU off there.
    """
    if os.environ.get(GPU_DEVICE_ENV, "").strip().lower() != "none":
        return "GPU use is switched off on this machine (gpu_device is none)"
    main = getattr(sys.modules.get("__main__"), "__spec__", None)
    if getattr(main, "name", None) == WORKER_MODULE:
        return "this job runs on a CPU lane, which is given no GPU"
    return f"GPU use is switched off for this process ({GPU_DEVICE_ENV} is none)"


def gpu_usable() -> tuple[bool, str]:
    """Whether this process may use a GPU for the linear solve and one is present; the reason when not.

    The off switch of the process comes first (``fea.core.gpu.gpu_allowed``, that is ``settings().gpu_device``
    set to "none"), then the machine's lanes (``gpu_lanes`` empty), then whether the driver reports a card.
    Nothing here loads CuPy or Warp.
    """
    try:
        from fea.core.config import settings
    except Exception as exc:
        return False, f"the machine settings cannot be read ({exc})"
    try:
        from fea.core import gpu as core_gpu

        allowed = getattr(core_gpu, "gpu_allowed", None)
    except Exception:  # an older core without the GPU module
        allowed = None
    machine = settings()
    if (callable(allowed) and not allowed()) or machine.gpu_device is None:
        return False, gpu_off_reason()
    if machine.gpu_lanes == ():
        return False, "the machine settings allow no GPU (gpu_lanes is empty)"
    try:
        from fea.solvers.api import gpu_present
    except Exception as exc:  # the solver engine is another package and may be absent
        return False, f"the solver engine cannot be imported ({exc})"
    if not gpu_present():
        return False, "no CUDA device was found"
    return True, ""


class SessionSolve:
    """The default linear solve of a nonlinear run: one solver kept open, the symbolic analysis reused.

    ``device``: ``"auto"`` uses the GPU when one is present and the machine settings allow it, ``"cpu"``
    never does, ``"gpu"`` or a device index asks for it (and falls back to the CPU chain with a note when it
    cannot be used). ``backend`` names one solver: ``"cudss"``, ``"mumps"`` (with the dispatcher's fallback
    to SuperLU, which the notes report) or ``"superlu"``.
    ``gpu_precision`` is the factor precision asked of cuDSS first (``GPU_PRECISIONS``); after a GPU solve
    ``stats["gpu_precision"]`` is the one that was opened and ``stats["gpu_arithmetic"]`` what the factor reports.
    ``accept_residual`` is the relative residual that is always good enough; above it an answer still counts when its
    backward error is at rounding level (``ACCEPT_BACKWARD``), and ``stats["gpu_near_singular"]`` counts those of the GPU.
    With ``backend="auto"``: above ``gpu_min_dof`` unknowns a usable GPU takes the system; without one, systems
    up to ``small_system_dof`` unknowns stay in this process and larger ones go to MUMPS.

    After a call ``info`` holds ``backend``, ``residual``, ``negative_pivots`` and ``seconds`` of that solve;
    ``stats`` holds the totals of the run. ``symmetric`` may be set to ``False`` before the first solve.
    ``again(b)`` solves one more right-hand side with the matrix and the factorisation of the last call (the
    arc-length method needs two per tangent); it leaves ``info`` as it is.
    """

    def __init__(self, threads: int | None = None, *, device: str | int = "auto", backend: str = "auto",
                 small_system_dof: int = SMALL_SYSTEM_DOF, accept_residual: float = ACCEPT_RESIDUAL,
                 gpu_precision: str = GPU_PRECISIONS[0], gpu_min_dof: int = GPU_MIN_DOF):
        if backend not in SESSION_BACKENDS:
            why = REFUSED_BACKENDS.get(backend)
            raise InputError(f"the nonlinear solver cannot use the linear solver '{backend}'" + (f": {why}" if why else ""),
                             hint=f"choices: {', '.join(SESSION_BACKENDS)}")
        if gpu_precision not in GPU_PRECISIONS:
            raise InputError(f"unknown GPU factor precision '{gpu_precision}'", hint=f"choices: {', '.join(GPU_PRECISIONS)}")
        if isinstance(device, bool) or not (isinstance(device, int) or device in SESSION_DEVICES):
            raise InputError(f"unknown device {device!r}", hint="choices: 'auto', 'cpu', 'gpu' or a CUDA device index")
        if backend == "cudss" and device == "cpu":
            raise InputError("the linear solver 'cudss' runs on the GPU but the device is 'cpu'")
        self.threads = threads
        self.device = device
        self.backend = backend
        self.small_system_dof = int(small_system_dof)
        self.gpu_min_dof = min(int(gpu_min_dof), self.small_system_dof)  # a lowered small-system size lowers both
        self.accept_residual = float(accept_residual)
        self.symmetric = True
        self.info: dict[str, Any] = {}
        self.stats: dict[str, Any] = {"solves": 0, "by_backend": {}, "seconds": 0.0, "refactorizations": 0,
                                      "worst_residual": 0.0, "gpu_device": None, "gpu_precision": None,
                                      "gpu_arithmetic": None,
                                      "gpu_krylov_solves": 0, "gpu_missed": 0, "gpu_near_singular": 0,
                                      "gpu_perturbed_pivots": 0,
                                      "further_right_hand_sides": 0,
                                      "notes": []}
        self._last: tuple[str, sp.spmatrix] | None = None  # who answered the last call ("cudss", "cpu", "superlu") and its matrix
        self._gpu_precisions = [gpu_precision, *(q for q in GPU_PRECISIONS if q != gpu_precision)]
        self._lu = SparseLU()
        self._gpu: Any = None  # the cuDSS solver
        self._gpu_fact: Any = None  # its factorisation, refactorised for each tangent
        self._gpu_off = backend in ("mumps", "superlu") or device == "cpu"
        self._gpu_failures = 0  # errors in a row
        self._gpu_misses = 0  # inaccurate answers in a row
        self._gpu_pause = 0  # systems the GPU still sits out
        self._cpu: Any = None  # the factored system of the CPU chain, kept between solves
        self._cpu_off = backend == "superlu"
        self._closed = False
        if not self._gpu_off:  # ask before anything touches the GPU: a switched-off or absent card means the CPU chain
            ok, why = gpu_usable()
            if not ok:
                self._gpu_off = True
                self.stats["gpu_unused"] = why
                if backend == "cudss" or device == "gpu" or isinstance(device, int):
                    self._note(f"the GPU solver was asked for and cannot be used ({why}); the CPU chain is used")

    # ------------------------------------------------------------------ bookkeeping
    def _note(self, text: str) -> None:
        if text not in self.stats["notes"]:
            self.stats["notes"].append(text)
        log.info("%s", text)

    def _done(self, backend: str, residual: float, t0: float, negative: int | None = None) -> None:
        seconds = time.perf_counter() - t0
        self.info = {"backend": backend, "residual": residual, "negative_pivots": negative, "seconds": seconds}
        st = self.stats
        st["solves"] += 1
        st["seconds"] += seconds
        st["by_backend"][backend] = st["by_backend"].get(backend, 0) + 1
        st["worst_residual"] = max(st["worst_residual"], residual)

    @property
    def backends_used(self) -> list[str]:
        """Backends that answered at least one solve, most used first."""
        used = self.stats["by_backend"]
        return sorted(used, key=lambda name: -used[name])

    # ------------------------------------------------------------------ GPU
    def takes_matrix_on(self, device: int, n: int) -> bool:
        """Whether the next system of ``n`` unknowns goes to the GPU solver on card ``device``, so that a matrix there is no detour."""
        if self._closed or not self._wants_gpu(n) or self._gpu_pause > 0:
            return False
        try:
            return self._gpu_index() == int(device)
        except SolverError:
            return False

    def _wants_gpu(self, n: int) -> bool:
        asked = self.backend == "cudss" or self.device == "gpu" or isinstance(self.device, int)
        return not self._gpu_off and (asked or n > self.gpu_min_dof)

    def _gpu_index(self) -> int:
        if isinstance(self.device, int):
            return int(self.device)
        from fea.core.config import settings

        index = settings().gpu_device
        if index is None:  # switched off after this solver was built
            raise SolverError("GPU use is switched off for this process", code="gpu_not_allowed")
        return int(index)

    def _drop_gpu(self, why: str) -> None:
        self._gpu_off = True
        self._free_gpu()
        self._note(f"the GPU solver was dropped for this run: {why}")

    def _free_gpu(self) -> None:
        fact, self._gpu_fact = self._gpu_fact, None
        solver, self._gpu = self._gpu, None
        for obj, method in ((fact, "free"), (solver, "close")):
            call = getattr(obj, method, None)
            if callable(call):
                try:
                    call()
                except Exception:  # releasing must not hide the result of the run
                    log.debug("error while releasing the GPU solver", exc_info=True)

    def _open_gpu(self) -> None:
        """Open cuDSS with the first factor precision this build of the solver takes."""
        from fea.core.config import apply_runtime_env
        from fea.solvers.base import get_solver

        apply_runtime_env()
        index = self._gpu_index()
        for k, precision in enumerate(self._gpu_precisions):
            try:
                self._gpu = get_solver("cudss", device=index, precision=precision, threads=self.threads)
            except InputError:  # a build without this precision
                if k == len(self._gpu_precisions) - 1:
                    raise
                self._note(f"the GPU solver has no '{precision}' factor precision; '{self._gpu_precisions[k + 1]}' is tried")
                continue
            self.stats["gpu_device"], self.stats["gpu_precision"] = index, precision
            return

    def _solve_gpu(self, a: sp.spmatrix, b: np.ndarray) -> tuple[np.ndarray, float, int | None] | None:
        """cuDSS with a float64 factor; ``None`` when the GPU cannot give an acceptable answer for this system."""
        try:
            if self._gpu is None:
                self._open_gpu()
            fact = self._gpu_fact
            if fact is not None and callable(getattr(fact, "refactorize", None)) and fact.n == a.shape[0]:
                try:
                    fact.refactorize(a)
                    self.stats["refactorizations"] += 1
                except InputError:  # another sparsity pattern: start again
                    fact.free()
                    fact = None
            elif fact is not None:
                fact.free()
                fact = None
            if fact is None:
                self._gpu_fact = None
                fact = self._gpu.factorize(a, symmetric=self.symmetric, positive_definite=False)
                self._gpu_fact = fact
            x, res = self._gpu_answer(fact, a, b)
        except Exception as exc:  # no CuPy, no cuDSS, out of memory, a breakdown: the CPU chain takes over
            self._gpu_failures += 1
            self._free_gpu()
            self._note(f"the GPU solver failed ({type(exc).__name__}: {exc}); this system went to the CPU")
            if self._gpu_failures >= GPU_FAILURES_BEFORE_CPU or isinstance(exc, ImportError) or getattr(exc, "code", "") in (
                    "tool_missing", "gpu_out_of_memory", "gpu_not_allowed"):
                self._drop_gpu("it failed repeatedly or cannot be loaded")
            return None
        self._gpu_failures = 0
        if not self._good_enough(a, x, b, res):
            self._gpu_misses += 1
            self.stats["gpu_missed"] += 1
            self._note(f"GPU answers that missed the residual limit ({self.accept_residual:.0e}) were solved again on "
                       "the CPU (their number is in linear_solves['gpu_missed'])")
            if self._gpu_misses >= GPU_MISSES_BEFORE_PAUSE:
                self._gpu_misses, self._gpu_pause = 0, GPU_PAUSE_SOLVES
            return None
        self._gpu_misses = 0
        if res > self.accept_residual:
            self.stats["gpu_near_singular"] += 1
        told = getattr(fact, "stats", None) or {}
        self.stats["gpu_arithmetic"] = told.get("arithmetic") or self.stats["gpu_arithmetic"]  # what the factor itself says it is
        for key in ("memory_bytes", "device_memory_used_bytes"):  # what the factorisation says it holds on the card
            if isinstance(told.get(key), (int, float)):
                name = "gpu_" + key
                self.stats[name] = max(int(told[key]), int(self.stats.get(name, 0)))
        if told.get("perturbed_pivots"):  # the factor is one of a nearby matrix; the answer passed the check above
            self.stats["gpu_perturbed_pivots"] += 1
        negative = told.get("negative_pivots") if self.symmetric else None
        return x, res, None if negative is None else int(negative)

    def _good_enough(self, a: Any, x: np.ndarray, b: np.ndarray, res: float) -> bool:
        """A finite answer with a small relative residual, or with a small backward error (see ``ACCEPT_BACKWARD``)."""
        if not np.isfinite(x).all():
            return False
        return res <= self.accept_residual or _backward_error(a, x, b) <= ACCEPT_BACKWARD

    def _gpu_answer(self, fact: Any, a: sp.spmatrix, b: np.ndarray) -> tuple[np.ndarray, float]:
        """One right-hand side with a GPU factor: the solve, float64 refinement steps, then Krylov refinement on the card."""
        if _on_card(a):
            return self._gpu_answer_on_card(fact, a, b)
        x = np.asarray(fact.solve(b), dtype=np.float64)
        res = _residual(a, x, b)
        steps = 0
        while res > REFINE_ABOVE and steps < MAX_REFINEMENT_STEPS and np.isfinite(res):
            trial = x + np.asarray(fact.solve(b - a @ x), dtype=np.float64)
            trial_res = _residual(a, trial, b)
            steps += 1
            if not trial_res < res:
                break
            x, res = trial, trial_res
        if not self._good_enough(a, x, b, res) and callable(getattr(fact, "solve_refined", None)):
            x, res = self._refine_gpu(fact, a, b, x, res)
        return x, res

    def _gpu_answer_on_card(self, fact: Any, a: Any, b: np.ndarray) -> tuple[np.ndarray, float]:
        """``_gpu_answer`` for a matrix on the card: the same steps, with only the two vectors crossing to the host."""
        import cupy as cp

        with cp.cuda.Device(int(a.data.device.id)):
            rhs = cp.asarray(b)
            norm_b = float(cp.linalg.norm(rhs)) or 1.0
            x = fact.apply_gpu(rhs)
            r = rhs - fact.matvec_gpu(x)
            res = float(cp.linalg.norm(r)) / norm_b
            for _ in range(max(MAX_REFINEMENT_STEPS, int(getattr(fact, "refine_steps", 0)))):
                if not (np.isfinite(res) and res > REFINE_ABOVE):
                    break
                trial = x + fact.apply_gpu(r)
                trial_r = rhs - fact.matvec_gpu(trial)
                trial_res = float(cp.linalg.norm(trial_r)) / norm_b
                if not trial_res < res:
                    break
                x, r, res = trial, trial_r, trial_res
            out = x.get()
        if not self._good_enough(a, out, b, res):
            out, res = self._refine_gpu(fact, a, b, out, res)
        return out, res

    def _refine_gpu(self, fact: Any, a: sp.spmatrix, b: np.ndarray, x: np.ndarray, res: float) -> tuple[np.ndarray, float]:
        """Krylov refinement on the card with the factor as preconditioner; the better of the two answers."""
        try:
            refined = fact.solve_refined(b, tol=GPU_KRYLOV_TOL, x0=x if np.isfinite(x).all() else None)
        except SolverError:  # it stalled or broke down: the answer in hand stands, and is judged by the caller
            return x, res
        trial = np.asarray(refined.x, dtype=np.float64)
        trial_res = _residual(a, trial, b)
        if np.isfinite(trial).all() and trial_res < res:
            self.stats["gpu_krylov_solves"] += 1
            return trial, trial_res
        return x, res

    # ------------------------------------------------------------------ CPU chain
    def _free_cpu(self) -> None:
        system, self._cpu = self._cpu, None
        free = getattr(system, "free", None)
        if callable(free):
            try:
                free()  # the worker process goes back to the dispatcher's pool
            except Exception:
                log.debug("error while releasing the CPU factorisation", exc_info=True)

    def _solve_cpu(self, a: sp.spmatrix, b: np.ndarray) -> tuple[np.ndarray, float, str, int | None] | None:
        """The dispatcher's CPU chain in float64 (MUMPS, then SuperLU up to its size limit).

        ``None`` when it is unavailable or its answer is not acceptable: SuperLU in this process is next. When
        no fast backend works and the system is too large for SuperLU, the dispatcher's error (code
        ``superlu_refused``, with what is missing) is raised as it is.
        """
        if self._cpu_off:
            return None
        try:
            from fea.solvers.api import factorize
        except Exception as exc:
            self._cpu_off = True
            self._note(f"fea.solvers is not available ({exc}); SuperLU in this process is used")
            return None
        system = self._cpu
        if system is not None:  # new values on the same pattern: reuse the analysis when the dispatcher can
            try:
                system.refactorize(a)
                if system.last_refactorize["mode"] == ANALYSIS_REUSED:
                    self.stats["refactorizations"] += 1
            except Exception:  # another pattern, or no backend left in that chain: factor from the start
                log.debug("refactorize was refused; factoring again", exc_info=True)
                self._free_cpu()
                system = None
        try:
            if system is None:
                system = factorize(a, backend="mumps" if self.backend == "mumps" else "auto", precision="double",
                                   device="cpu", symmetric=self.symmetric, positive_definite=False, threads=self.threads)
                self._cpu = system
            res = system.solve(b)
        except Exception as exc:
            self._free_cpu()
            if getattr(exc, "code", "") == "superlu_refused":  # nothing fast works and SuperLU would take hours
                self._note(f"the CPU solver chain could not solve a system: {exc}")
                raise
            self._note(f"the CPU solver chain failed ({type(exc).__name__}: {exc}); SuperLU in this process solved that system")
            return None
        x = np.asarray(res.x, dtype=np.float64)
        residual = _residual(a, x, b)  # measured here: a kept factorisation must answer for the matrix of this call
        if not (res.converged and self._good_enough(a, x, b, residual)):
            self._free_cpu()
            self._note(f"the CPU solver chain left a relative residual of {residual:.1e} on a system "
                       f"(limit {self.accept_residual:.0e}); SuperLU in this process solved it")
            return None
        if res.fallback_from:
            self._note(f"{res.fallback_from} could not solve a system; {res.backend} did")
        return x, residual, str(res.backend), _negative_pivots(res) if self.symmetric else None

    def _last_resort(self, a: sp.spmatrix, b: np.ndarray) -> np.ndarray:
        """SuperLU in this process; refused above the size where it takes minutes to hours, unless it was named."""
        limit = LAST_RESORT_MAX_DOF
        try:
            from fea.solvers.api import SUPERLU_FALLBACK_MAX_DOFS as limit  # noqa: N811
        except Exception:
            log.debug("fea.solvers.api gives no SuperLU size limit; using %d", limit)
        if self.backend != "superlu" and a.shape[0] > limit:
            raise SolverError(
                f"no linear solver could take this system: the faster ones failed and SuperLU, the last resort, is "
                f"not run above {limit:,} unknowns (this system has {a.shape[0]:,})", code="superlu_refused",
                hint="see the notes of the run for what each solver reported; the study's linear_solver 'superlu' runs it anyway, on one thread",
                details={"notes": list(self.stats["notes"])})
        return self._lu(a, b)

    # ------------------------------------------------------------------ the solve
    def __call__(self, a: sp.spmatrix, b: np.ndarray) -> np.ndarray:
        if self._closed:
            raise SolverError("this linear solver was closed", code="solver_closed")
        t0 = time.perf_counter()
        n = a.shape[0]
        b = np.asarray(b, dtype=np.float64)
        self._last = None
        if self._wants_gpu(n):
            if self._gpu_pause > 0:
                self._gpu_pause -= 1
            else:
                answer = self._solve_gpu(a, b)
                if answer is not None:
                    self._done("cudss", answer[1], t0, answer[2])
                    self._last = ("cudss", a)
                    return answer[0]
        if _on_card(a):
            a = a.get()
        if self.backend == "mumps" or (self.backend != "superlu" and n > self.small_system_dof):
            answer = self._solve_cpu(a, b)
            if answer is not None:
                self._done(answer[2], answer[1], t0, answer[3])
                self._last = ("cpu", a)
                return answer[0]
        x = self._last_resort(a, b)
        self._done("superlu", float(self._lu.info["residual"]), t0, self._lu.info.get("negative_pivots"))
        self._last = ("superlu", a)
        return x

    def again(self, b: np.ndarray) -> np.ndarray:
        """Solve another right-hand side with the matrix of the last call, reusing its factorisation where it is still held.

        The answer is checked in float64 like the first one; when the kept factor cannot give an acceptable one
        (or was released), the system is solved from the start. ``info`` keeps the record of the last call.
        """
        if self._closed:
            raise SolverError("this linear solver was closed", code="solver_closed")
        if self._last is None:
            raise SolverError("there is no factorisation to solve with again", code="no_factorization",
                              hint="call the solver with a matrix first")
        who, a = self._last
        b = np.asarray(b, dtype=np.float64)
        t0 = time.perf_counter()
        x: np.ndarray | None = None
        try:
            if who == "cudss" and self._gpu_fact is not None:
                x, res = self._gpu_answer(self._gpu_fact, a, b)
            elif who == "cpu" and self._cpu is not None:
                x = np.asarray(self._cpu.solve(b).x, dtype=np.float64)
                res = _residual(a, x, b)
            elif who == "superlu":
                x = self._lu.again(b)
                res = _residual(a, x, b)
        except Exception as exc:  # the kept factor is gone or broke down: solve from the start below
            log.debug("a further right-hand side could not reuse the factorisation (%s)", exc)
            x = None
        if x is None or not self._good_enough(a, x, b, res):
            info = self.info
            x = self(a, b)
            self.info = info
            return x
        self.stats["further_right_hand_sides"] += 1
        self.stats["seconds"] += time.perf_counter() - t0
        self.stats["worst_residual"] = max(self.stats["worst_residual"], res)
        return x

    def close(self) -> None:
        """Free the factors and the GPU memory; the CPU worker goes back to the dispatcher's pool. Safe to call twice."""
        self._closed = True
        self._last = None
        self._lu.forget()
        self._free_gpu()
        self._free_cpu()

    def __enter__(self) -> SessionSolve:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _negative_pivots(result: Any) -> int | None:
    """Negative pivots of the factorisation behind a ``SolveResult``, when its backend counted them."""
    factor = (getattr(result, "stats", None) or {}).get("factor") or {}
    count = factor.get("negative_pivots") if isinstance(factor, dict) else None
    if count is None and isinstance(factor, dict) and isinstance(factor.get("inertia"), (tuple, list)) and len(factor["inertia"]) == 3:
        count = factor["inertia"][1]  # (positive, negative, zero)
    return None if count is None or isinstance(count, bool) else int(count)


def _on_card(a: Any) -> bool:
    """Whether a sparse matrix is a CuPy one."""
    return not sp.issparse(a) and hasattr(a, "get") and hasattr(getattr(a, "data", None), "device")


def _backward_error(a: Any, x: np.ndarray, b: np.ndarray) -> float:
    """Componentwise backward error in float64, the measure of ``fea.solvers``; ``A`` may be on the card."""
    from fea.solvers.api import componentwise_error

    return componentwise_error(a, x, b)


def _residual(a: sp.spmatrix, x: np.ndarray, b: np.ndarray) -> float:
    """``||b - A x|| / ||b||`` in float64 (zero for a zero right-hand side); ``A`` may be on the card."""
    norm_b = float(np.linalg.norm(b))
    if norm_b == 0.0:
        return 0.0
    if _on_card(a):
        import cupy as cp

        with cp.cuda.Device(int(a.data.device.id)):
            return float(cp.linalg.norm(cp.asarray(b) - a @ cp.asarray(x))) / norm_b
    return float(np.linalg.norm(b - a @ x)) / norm_b
