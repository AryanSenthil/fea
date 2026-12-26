"""``pcg_two_level``: conjugate gradients on the GPU with a coarse factor, for systems whose own factor does not fit.

It needs the matrix twice over in card memory and a small factorisation; a factor of the whole matrix takes 5 to 15
times that. The small matrix ``P^T A P`` is formed on the host: on the card that product took 6.6 sizes of the matrix. The matrix must be symmetric positive definite, and the caller gives the coarse space P of the mesh
(``fea.fem.coarse.coarse_space``): without it the iteration counts of thin parts have no bound that helps.

Preconditioner, one cycle: smooth, correct with the factor of ``P^T A P``, smooth again. The smoother is a Chebyshev
polynomial over the plain diagonal; the small factor comes from cuDSS in float32, which replaces it by a float64 one
when it breaks down. Apart from the rounding of that factor the cycle is symmetric, so CG takes the flexible
(Polak-Ribiere) formula.

The loop. All vectors are float64. CG solves for a correction, and the residual is then computed anew:

    r = b - A x                 stop when it is small enough, or when the backward error is at float64 level
    d = CG on A d = r           until five more digits are gained
    x = x + d

A pass that ends with the backward error just above that level is not given up: the same CG goes on for two more
digits, and x is judged again. A new pass would have to learn the slow directions of a thin part anew (plate of 1/100:
25 to 29 iterations, where 7 are enough).

The residual that CG carries along is never the reason to stop: on a thin plate it claimed 7e-11 where the true one
was 7.5e-8. Both are reported. Five digits a pass matter: with less, nearly incompressible blocks and bent shells
stagnated just above the backward error that counts as float64 accuracy.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Iterator
from typing import Any

import cupy as cp
import cupyx.scipy.sparse as csp
import numpy as np
import psutil
import scipy.sparse as sp

from fea.core.errors import ConvergenceError, InputError, NotSupportedError, SolverError
from fea.core.gpu import resolve_device
from fea.solvers.base import column_tops, read_numbers
from fea.solvers.gpu.factorization import (
    MAX_INT32,
    MEMORY_SAFETY_FRACTION,
    CudssSolver,
    _device_csr,
    _row_kernel,
)
from fea.solvers.gpu.krylov import require_gpu
from fea.solvers.gpu.measure import DeviceMatrix
from fea.solvers.krylov import DEFAULT_BACKWARD_TOL, KrylovInfo, _scale_for, omegas
from fea.solvers.low_memory import HOST_MEMORY_FRACTION, gib
from fea.solvers.options import OPTIONS

log = logging.getLogger(__name__)

DEFAULT_TOL = 1e-10
#: Iterations of all passes together, and passes. The worst sound model measured (a plate of thickness 1/1000) took 4,099.
DEFAULT_MAXITER = 5000
MAX_PASSES = 25
#: A pass of CG ends when it has brought the residual down by this factor (or to half the tolerance, if that is less).
PASS_REDUCTION = 1e-5
#: A pass that ends with a backward error within ``NEARLY`` times the limit goes on until its residual is down by ``FURTHER`` more.
NEARLY = 10.0
FURTHER = 1e-2
#: Passes in a row that improve neither the residual nor the backward error by half: the loop has stagnated.
STALLED_PASSES = 3
#: Chebyshev smoother: degree, and its interval as fractions of the largest eigenvalue of D^-1 A.
SMOOTHER_DEGREE = 3
SMOOTHER_INTERVAL = (0.1, 1.1)
#: Power steps that estimate that eigenvalue, from a fixed start vector.
POWER_STEPS = 25
#: Free card memory asked for before anything is built, in sizes of the matrix. Measured: 1.2 for all but the
#: coarse factor, and 0.7 to 0.8 for that at 100,000 to 160,000 unknowns; it makes a check of its own against what is left.
MATRIX_MEMORY_FACTOR = 2.0
#: Vectors of the loop, the smoother and the backward error at their peak (measured: 20.1 to 21.6, from 900 to 270,000 unknowns).
WORK_VECTORS = 22
#: Free host memory that the product ``P^T A P`` asks for, in sizes of the matrix (measured: 1.14 to 1.21); a matrix on the card is copied to
#: the host first and needs one size more.
HOST_PRODUCT_FACTOR = 1.3


def matrix_bytes(nnz: int, n: int) -> int:
    """Memory of a float64 CSR matrix with 32-bit indices."""
    return 12 * int(nnz) + 4 * (int(n) + 1)


def own_bytes(n: int, nnz: int, nnz_coarse_space: int, n_coarse: int, nnz_coarse: int) -> int:
    """Card memory of the solver without what cuDSS takes for the coarse factor: the matrix, P and its transpose, the coarse matrix
    in float64 with its float32 values, and the vectors."""
    coarse = matrix_bytes(nnz_coarse, n_coarse) + 4 * int(nnz_coarse)
    return matrix_bytes(nnz, n) + 2 * matrix_bytes(nnz_coarse_space, n) + coarse + WORK_VECTORS * 8 * int(n)


def coarse_matrix(A: Any, P: sp.csr_matrix) -> sp.csr_matrix:
    """``P^T A P`` in host memory, exactly symmetric; ``A`` is a SciPy or a CuPy CSR matrix."""
    host = A.get() if csp.issparse(A) else sp.csr_matrix(A)
    Ac = sp.csr_matrix(P.T @ (host @ P))
    Ac = sp.csr_matrix((Ac + Ac.T) * 0.5)  # the products round differently above and below the diagonal
    Ac.sum_duplicates()
    return Ac


class TwoLevelFactorization:
    """The prepared solver; ``solve`` iterates to the tolerance. ``last_info`` says how that went."""

    exact = True  # solve() iterates to the tolerance; check last_info for the outcome
    #: How the arithmetic is named in results, together with the method of ``last_info``.
    label = "fp64-two-level"

    def __init__(self, A: csp.csr_matrix, P: sp.csr_matrix, Ac: sp.csr_matrix, factor_coarse: Callable[[], Any], options: dict[str, Any]):
        """``Ac`` is ``P^T A P`` (``coarse_matrix``), and ``factor_coarse`` makes its factor."""
        t0 = time.perf_counter()
        self.n = int(A.shape[0])
        self.device = int(A.data.device.id)
        self._A: csp.csr_matrix | None = A
        self._measure: DeviceMatrix | None = DeviceMatrix(A)
        self._opts = options
        self._coarse: Any = None
        self.last_info: KrylovInfo | None = None
        d = A.diagonal()
        if not bool((d > 0).all()):
            raise SolverError("the matrix has a diagonal entry that is not positive, so it is not positive definite",
                              code="not_positive_definite", hint="check the supports (rigid-body motion)")
        self._inv_diag = 1.0 / d
        self._P, self._R = _device_rectangle(P), _device_rectangle(P.T.tocsr())
        self._coarse = factor_coarse()
        self._top = SMOOTHER_INTERVAL[1] * self._largest_eigenvalue()
        self._low = SMOOTHER_INTERVAL[0] / SMOOTHER_INTERVAL[1] * self._top
        cs = self._coarse.stats
        own = own_bytes(self.n, int(A.nnz), int(P.nnz), int(Ac.shape[0]), int(Ac.nnz))
        if cs["factor_dtype"] == "float64":  # its values are twice as large then
            own += 4 * int(Ac.nnz)
        self.stats: dict[str, Any] = {
            "backend": TwoLevelSolver.name, "precision": "fp64", "n": self.n, "nnz": int(A.nnz),
            "nnz_factor": int(cs["nnz_factor"]), "memory_bytes": int(own + cs["cudss_estimates"]["peak_device_bytes"]), "ordering": cs["ordering"],
            "coarse_unknowns": int(P.shape[1]), "coarse_precision": cs["arithmetic"], "coarse_escalated_from": cs["escalated_from"],
            "coarse_notes": list(cs["notes"]), "largest_eigenvalue": self._top / SMOOTHER_INTERVAL[1],
            "deterministic": bool(options["deterministic"]), "device": self.device,
            "timings": {"factor": time.perf_counter() - t0, "coarse_factor": float(cs["timings"]["factor"])},
            "inertia": None,  # an iterative method has no pivots to count
            "negative_pivots": None, "perturbed_pivots": 0,
        }

    # ---------------------------------------------------------------------------------- operators

    def _product(self, x: cp.ndarray) -> cp.ndarray:
        """``A x``; bit-reproducible when the solver was asked to be deterministic (cuSPARSE is not)."""
        return _row_kernel("csr_spmv", self._A, x) if self._opts["deterministic"] else self._A @ x

    def _transfer(self, M: csp.csr_matrix, x: cp.ndarray) -> cp.ndarray:
        return _row_kernel("csr_spmv", M, x) if self._opts["deterministic"] else M @ x

    def _largest_eigenvalue(self) -> float:
        """The largest eigenvalue of D^-1 A, from below, by power steps from a fixed vector."""
        v = cp.asarray(np.random.default_rng(0).standard_normal(self.n))
        v /= cp.linalg.norm(v)
        for _ in range(POWER_STEPS):
            v = self._inv_diag * self._product(v)
            v /= cp.linalg.norm(v)
        w = self._product(v)
        value = float(cp.vdot(v, w) / cp.vdot(v, v / self._inv_diag))
        if not (math.isfinite(value) and value > 0.0):
            raise SolverError("the matrix is not positive definite", code="not_positive_definite",
                              hint="check the supports (rigid-body motion)")
        return value

    def _smooth(self, r: cp.ndarray) -> cp.ndarray:
        """Chebyshev polynomial in D^-1 A applied to D^-1 r, from a zero start."""
        center, half = 0.5 * (self._top + self._low), 0.5 * (self._top - self._low)
        sigma = center / half
        rho = 1.0 / sigma
        d = self._inv_diag * r / center
        z = d.copy()
        for _ in range(SMOOTHER_DEGREE - 1):
            rho_new = 1.0 / (2.0 * sigma - rho)
            left = r - self._product(z)
            left *= self._inv_diag
            d *= rho_new * rho
            left *= 2.0 * rho_new / half
            d += left
            z += d
            rho = rho_new
        return z

    def _cycle(self, r: cp.ndarray) -> cp.ndarray:
        """The preconditioner: smooth, correct on the corner nodes, smooth."""
        z = self._smooth(r)
        z += self._transfer(self._P, self._coarse.apply_gpu(self._transfer(self._R, r - self._product(z))))
        z += self._smooth(r - self._product(z))
        return z

    # ---------------------------------------------------------------------------------- the loop

    def _correction(self, r: cp.ndarray, target: float, budget: int, size: float,
                    history: list[float]) -> Iterator[tuple[cp.ndarray, int, str]]:
        """CG on ``A d = r`` until its own residual is at ``target``: d, the iterations and why it ended.

        Asked again after "gained", the same CG goes on until its residual is down by ``FURTHER`` more; d is the whole sum then.
        ``r`` is overwritten; ``size`` is the norm of the right-hand side, for the history.
        """
        d = cp.zeros_like(r)
        z = self._cycle(r)
        rho = float(cp.vdot(r, z))
        if not math.isfinite(rho):
            yield d, 0, "not_finite"
            return
        if rho <= 0.0:
            yield d, 0, "indefinite"
            return
        p = z.copy()
        for it in range(1, budget + 1):
            q = self._product(p)
            curvature = float(cp.vdot(p, q))
            if not math.isfinite(curvature):
                yield d, it, "not_finite"
                return
            if curvature <= 0.0:
                yield d, it, "indefinite"
                return
            alpha = rho / curvature
            d += alpha * p
            q *= alpha
            r -= q  # r_new = r_old - q, so r_new - r_old = -q in the formula for beta below
            norm = float(cp.linalg.norm(r))
            history.append(norm / size)
            if not math.isfinite(norm):
                yield d, it, "not_finite"
                return
            if norm <= target:
                yield d, it, "gained"
                target = FURTHER * norm
            z = self._cycle(r)
            rho_new, change = (float(v) for v in cp.asnumpy(cp.stack([cp.vdot(r, z), cp.vdot(q, z)])))
            if not (math.isfinite(rho_new) and math.isfinite(change)):
                yield d, it, "not_finite"
                return
            if rho_new <= 0.0:
                yield d, it, "indefinite"
                return
            p *= max(-change / rho, 0.0)
            p += z
            rho = rho_new
        yield d, budget, "max_iterations"

    def _checked(self, x: cp.ndarray, b: cp.ndarray, size: float) -> tuple[cp.ndarray, float, float | None, float]:
        """``b - A x`` computed anew, its relative norm, the componentwise backward error (when asked for) and x.Ax."""
        X, B = x.reshape(-1, 1), b.reshape(-1, 1)
        AX, S = self._measure.products(X)
        R = B - AX
        energy = float(cp.vdot(X, AX))
        rel = float(cp.linalg.norm(R)) / size
        omega = None
        if self._opts["backward_tol"] is not None and math.isfinite(rel):
            absB = abs(B)
            r_top, s_top, b_top, x_top, (row_top,) = read_numbers(*(column_tops(V) for V in (R, S, absB, X)), self._measure.row_top)
            omega = omegas(R, S, absB, self._measure.row_norm, r_top, s_top, b_top, x_top, row_top)[0]
        return cp.ascontiguousarray(R[:, 0]), rel, omega, energy

    def _solve_one(self, b: cp.ndarray, x0: cp.ndarray | None) -> tuple[cp.ndarray, KrylovInfo]:
        t0 = time.perf_counter()
        tol, backward_tol, maxiter = self._opts["tol"], self._opts["backward_tol"], self._opts["maxiter"]
        top = float(cp.abs(b).max())
        if top == 0.0:
            return cp.zeros_like(b), KrylovInfo("pcg", True, 0, 0.0, "converged", [0.0], [(0, 0.0)], 0.0)
        scale = _scale_for(top)
        if scale != 1.0:
            b = b / scale
        size = float(cp.linalg.norm(b))
        x = cp.zeros_like(b) if x0 is None else x0 / scale
        history: list[float] = []
        trues: list[tuple[int, float]] = []
        total, stalled, reason = 0, 0, None
        best_rel = best_omega = math.inf
        steps, before, start, went_on = None, x, 0, False  # the pass at hand: its CG, x and the count at its begin, and whether it was continued
        for _ in range(MAX_PASSES + 1):
            r, rel, omega, energy = self._checked(x, b, size)
            trues.append((total, rel))
            history = history or [rel]
            if not math.isfinite(rel):
                reason = "not_finite"
            elif energy < 0.0 or (energy == 0.0 and total):
                reason = "indefinite"  # before the residual: an answer to an indefinite system must not pass as one
            elif rel <= tol:
                reason = "converged"
            elif omega is not None and omega <= backward_tol:
                reason = "backward_error"
            elif total >= maxiter:
                reason = "max_iterations"
            if reason is not None:
                break
            better = rel <= 0.5 * best_rel or (omega is not None and omega <= 0.5 * best_omega)
            stalled = 0 if better else stalled if went_on else stalled + 1  # going on is no pass of its own
            best_rel, best_omega = min(best_rel, rel), min(best_omega, math.inf if omega is None else omega)
            if stalled >= STALLED_PASSES or len(trues) > MAX_PASSES:
                reason = "stagnated"
                break
            went_on = steps is not None and not went_on and omega is not None and omega <= NEARLY * backward_tol
            if not went_on:
                steps, before, start = self._correction(r, min(0.5 * tol, PASS_REDUCTION * rel) * size, maxiter - total, size, history), x, total
            d, its, ended = next(steps)
            total = start + its
            if ended in ("indefinite", "not_finite"):
                reason = ended
                break
            x = before + d  # d was summed on its own: thousands of small updates do not collect their rounding in x
        info = KrylovInfo("pcg", reason in ("converged", "backward_error"), total, rel, str(reason), history, trues, omega,
                          time.perf_counter() - t0)
        return x if scale == 1.0 else x * scale, info

    def solve(self, b: np.ndarray, x0: np.ndarray | None = None) -> np.ndarray:
        """Iterate to the tolerance, for b of shape (n,) or (n, k), one column after the other.

        ``ConvergenceError`` when a column misses it and the solver is strict; otherwise ``last_info`` says so.
        """
        if self._A is None:
            raise SolverError("this two-level solver was freed", code="solver_state", hint="factorize again")
        require_gpu()
        b = np.asarray(b, dtype=np.float64)
        if b.ndim not in (1, 2) or b.shape[0] != self.n:
            raise InputError(f"right-hand side must have shape ({self.n},) or ({self.n}, k), got {b.shape}")
        if not np.all(np.isfinite(b)):
            raise InputError("right-hand side contains NaN or inf")
        t0 = time.perf_counter()
        B = b.reshape(self.n, -1)
        X0 = None if x0 is None else np.asarray(x0, dtype=np.float64).reshape(B.shape)
        X = np.zeros_like(B)
        infos: list[KrylovInfo] = []
        try:
            with cp.cuda.Device(self.device):
                for k in range(B.shape[1]):
                    x, info = self._solve_one(cp.asarray(np.ascontiguousarray(B[:, k])),
                                              None if X0 is None else cp.asarray(np.ascontiguousarray(X0[:, k])))
                    X[:, k] = cp.asnumpy(x)
                    infos.append(info)
        except cp.cuda.memory.OutOfMemoryError as exc:
            raise _out_of_memory("solving", self.n, int(self._A.nnz)) from exc
        info = infos[0] if b.ndim == 1 else self._summary(infos)
        info.seconds = time.perf_counter() - t0
        self.last_info = info
        self.stats["timings"]["solve"] = info.seconds
        self.stats["last_solve"] = {**info.to_dict(), "claimed_residual": info.history[-1] if info.history else None}
        if not info.converged and self._opts["strict"]:
            raise ConvergenceError(
                f"two-level CG stopped after {info.iterations} iterations ({info.reason}) at relative residual {info.residual:.3e}, "
                f"tolerance {self._opts['tol']:.1e}",
                code="low_memory_not_converged",
                hint="look at thin or nearly incompressible bodies more finely, or use a direct solver (a coarser mesh makes one fit)",
                details=self.stats["last_solve"],
            )
        return X.reshape(b.shape)

    @staticmethod
    def _summary(infos: list[KrylovInfo]) -> KrylovInfo:
        """One report for a block: the worst column, with the others in ``per_rhs``."""
        if not infos:
            return KrylovInfo("pcg", True, 0, 0.0, "converged")
        worst = max(infos, key=lambda i: (not i.converged, i.iterations))
        known = [i.componentwise_backward_error for i in infos if i.componentwise_backward_error is not None]
        return KrylovInfo("pcg", all(i.converged for i in infos), max(i.iterations for i in infos), max(i.residual for i in infos),
                          worst.reason, worst.history, worst.true_residuals, max(known) if known else None, per_rhs=infos)

    def free(self) -> None:
        """Release the coarse factor and every device array. Safe to call twice."""
        coarse, self._coarse = self._coarse, None
        self._A = self._measure = self._P = self._R = self._inv_diag = None
        if coarse is not None:
            coarse.free()


def _out_of_memory(what: str, n: int, nnz: int) -> SolverError:
    return SolverError(f"the GPU ran out of memory while {what} with the two-level solver", code="gpu_out_of_memory",
                       hint="use a coarser mesh", details={"n": n, "nnz": nnz})


def _host_out_of_memory(n: int, nnz: int, **known: int) -> SolverError:
    numbers = "" if not known else f": it needs about {gib(known['needed_bytes'])} GiB and {gib(known['available_bytes'])} GiB may be used"
    return SolverError(f"no host memory for the small matrix of the two-level solver{numbers}", code="out_of_memory",
                       hint="close other programs, or use a coarser mesh", details={"n": n, "nnz": nnz, **known})


class TwoLevelSolver:
    """The ``pcg_two_level`` entry of the solver table: CG on one GPU with a coarse factor on the corner nodes.

    ``coarse_space`` is P as a SciPy sparse matrix, or a function that makes it; it is called in ``factorize``.
    ``memory_limit_bytes`` holds for the whole solver on the card, the coarse factor included. Host memory is looked at too, for the
    product that makes the coarse matrix: what is free counts there, and no limit of a study.
    """

    name = "pcg_two_level"
    #: ``factorize`` takes a CuPy CSR matrix on ``device`` by reference (the dispatcher asks).
    takes_device_matrix = True

    def __init__(
        self,
        device: int | str | None = None,
        *,
        coarse_space: sp.spmatrix | Callable[[], sp.spmatrix] | None = None,
        tol: float = DEFAULT_TOL,
        backward_tol: float | None = DEFAULT_BACKWARD_TOL,
        maxiter: int = DEFAULT_MAXITER,
        strict: bool = True,
        threads: int | None = None,
        deterministic: bool = False,
        memory_limit_bytes: int | None = None,
    ) -> None:
        if not 0.0 < tol < 1.0:
            raise InputError(f"tol must be in (0, 1), got {tol}")
        if maxiter < 1:
            raise InputError(f"maxiter must be at least 1, got {maxiter}")
        self.device = resolve_device(device)
        self.coarse_space = coarse_space
        self.threads = threads
        self.memory_limit_bytes = memory_limit_bytes
        self.solve_options = {"tol": float(tol), "backward_tol": backward_tol, "maxiter": int(maxiter), "strict": strict,
                              "deterministic": bool(deterministic)}
        self._coarse_solver = CudssSolver(self.device, "mixed", threads=threads, deterministic=deterministic,
                                          memory_limit_bytes=memory_limit_bytes)

    def _coarse_matrix(self, n: int) -> sp.csr_matrix:
        P = self.coarse_space() if callable(self.coarse_space) else self.coarse_space
        if not sp.issparse(P) or P.shape[0] != n or not 0 < P.shape[1] <= n:
            shape = P.shape if sp.issparse(P) else type(P).__name__
            raise InputError(f"the coarse space must be a sparse matrix with {n} rows and 1 to {n} columns, got {shape}", code="bad_matrix",
                             hint="make it with fea.fem.coarse.coarse_space from the mesh and the constraints of this system")
        P = sp.csr_matrix(P, dtype=np.float64)
        P.sum_duplicates()
        return P

    def _check_memory(self, n: int, nnz: int, on_card: bool) -> int:
        """Refuse before anything is built when there is no room for the matrix twice over; returns what may be used on the card.

        A limit of the caller holds for everything together: the coarse factor may take what the rest leaves of it.
        """
        one = matrix_bytes(nnz, n)
        need = int(MATRIX_MEMORY_FACTOR * one)
        cp.get_default_memory_pool().free_all_blocks()
        free = int(cp.cuda.Device(self.device).mem_info[0] * MEMORY_SAFETY_FRACTION) + (one if on_card else 0)
        limit = free if self.memory_limit_bytes is None else min(free, int(self.memory_limit_bytes))
        if need > limit:
            raise SolverError(
                f"the two-level solver needs about {gib(need)} GiB of GPU memory but only {gib(limit)} GiB may be used",
                code="gpu_out_of_memory",
                hint="use a coarser mesh" + (f"; or a higher {OPTIONS} cudss_memory_limit_gib" if limit < free else ""),
                details={"needed_bytes": need, "available_bytes": limit, "n": n, "nnz": nnz},
            )
        host_need = int((HOST_PRODUCT_FACTOR + (1.0 if on_card else 0.0)) * one)
        host_free = int(psutil.virtual_memory().available * HOST_MEMORY_FRACTION)
        if host_need > host_free:
            raise _host_out_of_memory(n, nnz, needed_bytes=host_need, available_bytes=host_free)
        return limit

    def _factor_coarse(self, Ac: sp.csr_matrix, own: int, limit: int) -> Any:
        """The factor of the coarse matrix, below what the rest (``own``) leaves of ``limit``. A shortage names the need of both."""
        self._coarse_solver.options["memory_limit_bytes"] = max(1, limit - own)
        try:
            return self._coarse_solver.factorize(Ac)
        except SolverError as exc:
            if exc.code != "gpu_out_of_memory":
                raise
            told = exc.details or {}
            facts: dict[str, Any] = {k: told[k] for k in ("escalated_from", "escalation_reason") if k in told}
            text = "the two-level solver did not fit in GPU memory: its small factorisation, of the coarse matrix, ran out of it"
            if "needed_bytes" in told:
                need, room = own + int(told["needed_bytes"]), min(limit, own + int(told["available_bytes"]))
                facts.update(needed_bytes=need, available_bytes=room, coarse_needed_bytes=int(told["needed_bytes"]))
                text = (f"the two-level solver needs about {gib(need)} GiB of GPU memory, {gib(told['needed_bytes'])} GiB of it for the small "
                        f"factorisation of its coarse matrix, but only {gib(room)} GiB may be used")
            ways = ["a coarser mesh"]
            if self.solve_options["deterministic"]:
                ways.append(f"{OPTIONS} cudss_deterministic false (the small factorisation then takes about a quarter of the memory)")
            if self.memory_limit_bytes is not None and limit == int(self.memory_limit_bytes):
                ways.append(f"a higher {OPTIONS} cudss_memory_limit_gib")
            raise SolverError(text, code="gpu_out_of_memory", hint=f"use {'; or '.join(ways)}",
                              details={**facts, "coarse_unknowns": int(Ac.shape[0])}) from exc

    def factorize(self, A: Any, *, symmetric: bool = True, positive_definite: bool = True) -> TwoLevelFactorization:
        """Prepare the solver for a symmetric positive definite matrix (SciPy CSR, or CuPy CSR on the solver's GPU)."""
        require_gpu()
        if not (symmetric and positive_definite):
            raise NotSupportedError("the two-level solver needs a symmetric positive definite matrix", code="iterative_needs_spd",
                                    hint="use a direct solver: cudss or mumps")
        if self.coarse_space is None:
            raise InputError("the two-level solver needs the coarse space of the mesh, and none was given", code="coarse_space_missing",
                             hint="this solver needs the mesh; leave solver.linear_solver out or use pcg_amg")
        on_card = csp.issparse(A)
        if not (on_card or sp.issparse(A)):
            raise InputError("the matrix must be a SciPy sparse matrix or a CuPy sparse matrix on the solver's GPU")
        if A.shape[0] != A.shape[1]:
            raise InputError(f"the matrix must be square, got {A.shape}")
        n, nnz = int(A.shape[0]), int(A.nnz)
        if max(nnz, n) >= MAX_INT32:
            raise NotSupportedError(f"the two-level solver takes at most 2^31 - 1 stored entries, and this matrix has {nnz:,}",
                                    code="too_many_entries", hint="use a coarser mesh")
        with cp.cuda.Device(self.device):
            limit = self._check_memory(n, nnz, on_card)
            P = self._coarse_matrix(n)
            try:
                Ac = coarse_matrix(A, P)
            except MemoryError as exc:
                raise _host_out_of_memory(n, nnz) from exc
            try:
                Ag = _device_csr(A, self.device)
                if Ag.indices.dtype != cp.int32 or Ag.indptr.dtype != cp.int32:  # they fit: checked above
                    Ag = csp.csr_matrix((Ag.data, Ag.indices.astype(cp.int32), Ag.indptr.astype(cp.int32)), shape=Ag.shape)
                own = own_bytes(n, nnz, int(P.nnz), int(Ac.shape[0]), int(Ac.nnz))
                return TwoLevelFactorization(Ag, P, Ac, lambda: self._factor_coarse(Ac, own, limit), self.solve_options)
            except cp.cuda.memory.OutOfMemoryError as exc:
                raise _out_of_memory("preparing", n, nnz) from exc

    def close(self) -> None:
        """Free what is still alive on the card. Safe to call twice."""
        self._coarse_solver.close()

    def __enter__(self) -> TwoLevelSolver:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _device_rectangle(P: sp.csr_matrix) -> csp.csr_matrix:
    """A SciPy CSR matrix of any shape on the current GPU, with 32-bit indices."""
    arrays = (cp.asarray(P.data), cp.asarray(P.indices.astype(np.int32)), cp.asarray(P.indptr.astype(np.int32)))
    return csp.csr_matrix(arrays, shape=P.shape)
