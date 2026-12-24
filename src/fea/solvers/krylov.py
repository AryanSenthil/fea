"""Float64 Krylov loops: preconditioned CG, restarted right-preconditioned GMRES, classical refinement.

These are the outer loops of the mixed-precision path (a low-precision factor used as a preconditioner)
and of AMG-PCG. Everything runs in NumPy float64 on the host.

A right-hand side of shape (n, k) is solved as k independent problems (each column keeps its own iteration
and stopping test), advanced together: whenever several columns need the matrix, ``|A|`` or the
preconditioner, the operator is applied once to the block of their vectors if it takes a block (a sparse
or dense matrix, a ``LinearOperator``, a factorization with ``solve``), and once per vector otherwise (a
plain callable). One block solve of a factor is cheaper than k single ones, and for a factor in a worker
process it is one round trip instead of k.

Stopping: a solve stops when the true relative residual ``||b - A x|| / ||b||`` is at most ``tol``.
For bending-dominated thin walls that target can lie below what float64 can even evaluate (the
rounding floor is about ``eps * || |A| |x| || / ||b||``), so a caller may also pass ``backward_tol``:
the solve then also stops when the componentwise backward error (Arioli, Demmel and Duff) is at most
that value, and ``KrylovInfo.reason`` says which test passed.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp

from fea.core.errors import InputError
from fea.solvers.base import column_tops, read_numbers

log = logging.getLogger(__name__)

#: Iterations between true-residual checks in PCG (the recursive residual drifts from the true one).
TRUE_RESIDUAL_EVERY = 10
#: Default iteration caps (PCG and GMRES count inner iterations; refinement counts corrections).
DEFAULT_MAXITER = 1000
DEFAULT_REFINEMENT_MAXITER = 50
#: GMRES restart length (memory: 2 * restart + 1 vectors of length n).
DEFAULT_GMRES_RESTART = 40
#: Componentwise backward error of a float64-accurate solution (direct solvers reach 5e-16 to 3e-15). This is
#: not the normwise ``fea.solvers.base.backward_error``: on a 0.5 mm plate an answer that is 10 percent wrong
#: has 1e-13 normwise but 1.5e-9 componentwise, so only the componentwise one can decide.
DEFAULT_BACKWARD_TOL = 1e-14
#: Stagnation: the residual must shrink by ``STAGNATION_REDUCTION`` within this many iterations, or within
#: ``STAGNATION_SHARE`` of ``maxiter`` if that is more: healthy PCG with a weak preconditioner sat on plateaus
#: of up to 515 iterations (28 percent of the run). PCG counts from the residual's last peak, because on thin
#: walls the residual first rises 1000-fold while the error already falls.
STAGNATION_WINDOW = 50
STAGNATION_SHARE = 0.5
STAGNATION_REDUCTION = 0.5
#: PCG: how many times the recursive residual may claim convergence that the true residual denies, and
#: the factor by which the recursive target is lowered after each denied claim.
MAX_FALSE_CONVERGENCE = 5
CLAIM_TIGHTENING = 0.1
#: Classical refinement stops as diverged when the residual grows this much above its best value.
DIVERGENCE_FACTOR = 1e3
#: A right-hand side whose largest entry is outside this range is scaled by a power of two for the loop
#: and the answer scaled back (both exact): the loops square the entries (norms, inner products), which
#: underflows to zero below about 1e-154 and overflows above 1e154.
RHS_SCALE_LOW = 1e-100
RHS_SCALE_HIGH = 1e100
#: Memory the Krylov vectors of one group of right-hand sides may take; more columns than fit are solved
#: in groups (GMRES keeps 2 * restart + 5 vectors per column, PCG 6, refinement 4).
BLOCK_MEMORY_BYTES = 2 * 1024**3
#: Binary exponent above which ``_omega`` scales its terms down before adding them (float64 ends at 1024).
_OMEGA_MAX_EXPONENT = 1000

_EPS = float(np.finfo(np.float64).eps)

Apply = Callable[[np.ndarray], np.ndarray]
#: A Krylov loop as a generator: yields ``(operator name, vector)``, is sent the product, returns its result.
Steps = Generator[tuple[str, np.ndarray], np.ndarray, Any]


@dataclass
class KrylovInfo:
    """What a Krylov solve did. For several right-hand sides the top level summarises ``per_rhs``."""

    method: str
    converged: bool
    iterations: int  # max over right-hand sides
    residual: float  # final true relative residual, max over right-hand sides
    reason: str  # converged | backward_error | max_iterations | stagnated | breakdown | indefinite | diverged | not_finite
    history: list[float] = field(default_factory=list)  # relative residual per iteration (estimate for PCG/GMRES)
    true_residuals: list[tuple[int, float]] = field(default_factory=list)  # (iteration, true relative residual)
    componentwise_backward_error: float | None = None  # componentwise backward error at the end, when it was computable
    seconds: float = 0.0
    per_rhs: list[KrylovInfo] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-safe summary (no histories of the individual right-hand sides)."""
        return {
            "method": self.method, "converged": self.converged, "iterations": self.iterations,
            "residual": self.residual, "reason": self.reason, "componentwise_backward_error": self.componentwise_backward_error,
            "seconds": self.seconds, "n_rhs": max(1, len(self.per_rhs)),
            "total_iterations": sum(i.iterations for i in self.per_rhs) if self.per_rhs else self.iterations,
        }


def as_apply(op: Any, what: str = "operator") -> Apply:
    """Turn a sparse matrix, dense array, LinearOperator, factorization or callable into ``v -> op(v)``."""
    if sp.issparse(op) or isinstance(op, np.ndarray):
        return lambda v: op @ v
    if hasattr(op, "matvec"):
        return op.matvec
    if callable(getattr(op, "solve", None)):
        return op.solve
    if callable(op):
        return op
    raise InputError(f"{what} must be a matrix, a LinearOperator, an object with solve() or a callable",
                     hint=f"got {type(op).__name__}")


class _Operator:
    """``v -> op(v)`` for one vector, and ``many`` for several vectors at once when the operator takes a block."""

    def __init__(self, one: Apply, block: Apply | None = None):
        self.one = one
        self.block = block  # takes and returns shape (n, g); None: one vector at a time
        self.block_calls = 0

    def __call__(self, v: np.ndarray) -> np.ndarray:
        return self.one(v)

    def many(self, vectors: list[np.ndarray]) -> list[np.ndarray]:
        """Apply the operator to each vector: as one block when there are several and it takes one."""
        if self.block is not None and len(vectors) > 1:
            V = np.column_stack(vectors)  # a copy: the loops go on changing their vectors
            try:
                Y = np.asarray(self.block(V), dtype=np.float64)
                if Y.shape != V.shape:
                    raise ValueError(f"block of shape {V.shape} came back as {Y.shape}")
            except Exception as exc:  # noqa: BLE001 - one vector at a time is the reference; it re-raises real errors
                log.debug("operator does not take a block (%s: %s); applying it one vector at a time",
                          type(exc).__name__, exc)
                self.block = None
            else:
                self.block_calls += 1
                return [np.ascontiguousarray(Y[:, i]) for i in range(Y.shape[1])]
        return [np.asarray(self.one(v), dtype=np.float64).ravel() for v in vectors]


def _as_operator(op: Any, what: str = "operator") -> _Operator:
    """As ``as_apply``, plus the block form where the operator has one."""
    if sp.issparse(op) or isinstance(op, np.ndarray):
        return _Operator(lambda v: op @ v, lambda V: op @ V)
    if hasattr(op, "matvec"):
        return _Operator(op.matvec, getattr(op, "matmat", None))
    if callable(getattr(op, "solve", None)):
        return _Operator(op.solve, op.solve)  # the ``Factorization`` contract: (n,) or (n, k)
    return _Operator(as_apply(op, what))


def _abs_parts(op: Any, abs_matvec: Any) -> tuple[_Operator | None, np.ndarray | None]:
    """``v -> |A| v`` and the row infinity norms of A, where they can be had."""
    absA = None
    if abs_matvec is not None and (sp.issparse(abs_matvec) or isinstance(abs_matvec, np.ndarray)):
        absA = abs_matvec
    elif sp.issparse(op):
        absA = abs(op)
    elif isinstance(op, np.ndarray):
        absA = np.abs(op)
    if absA is not None:
        return _as_operator(absA), _row_inf_norms(absA)
    if abs_matvec is not None:
        return _as_operator(abs_matvec, "abs_matvec"), None
    return None, None


def _row_inf_norms(absA: Any) -> np.ndarray:
    if sp.issparse(absA):
        return np.asarray(absA.max(axis=1).todense(), dtype=np.float64).ravel()
    return np.asarray(absA, dtype=np.float64).max(axis=1)


def componentwise_backward_error(A: Any, x: np.ndarray, b: np.ndarray, *, abs_A: Any = None) -> float:
    """Componentwise backward error of x for A x = b (Arioli-Demmel-Duff omega1 + omega2), max over columns.

    ``abs_A`` may pass a precomputed ``|A|`` to save a copy of a large matrix.
    """
    if abs_A is None:
        abs_A = abs(A) if sp.issparse(A) else np.abs(np.asarray(A, dtype=np.float64))
    row_norm = _row_inf_norms(abs_A)
    X = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
    Bm = np.asarray(b, dtype=np.float64).reshape(len(b), -1)
    worst = 0.0
    for k in range(X.shape[1]):
        r = Bm[:, k] - A @ X[:, k]
        worst = max(worst, _omega(r, abs_A @ np.abs(X[:, k]), Bm[:, k], row_norm, X[:, k]))
    return worst


def _omega(r: np.ndarray, absAx: np.ndarray, b: np.ndarray, row_norm: np.ndarray | None, x: np.ndarray) -> float:
    """omega1 over well-scaled rows plus omega2 over rows whose denominator is at rounding level.

    Infinite when a term is not finite: a residual that cannot be evaluated never counts as small.
    """
    n = len(r)
    if n == 0:
        return 0.0
    R, S, B, X = (v.reshape(n, 1) for v in (r, absAx, b, x))
    tops = read_numbers(*(column_tops(v) for v in (R, S, B, X)))
    row_top = None if row_norm is None else float(np.max(row_norm))
    return omegas(R, S, abs(B), row_norm, *tops, row_top)[0]


def _beside(R: Any, values: list[float]) -> Any:
    """Numbers as an array of R's kind, on the current GPU for a CuPy one."""
    if isinstance(R, np.ndarray):
        return np.asarray(values)
    import cupy as cp

    return cp.asarray(values)


def omegas(R: Any, S: Any, absB: Any, row_norm: Any, r_top: list[float], s_top: list[float], b_top: list[float],
           x_top: list[float], row_top: float | None) -> list[float]:
    """``_omega`` of each column of a block, NumPy or CuPy, from the residuals R, ``S = |A| |X|`` and ``|B|``.

    ``*_top`` are the largest magnitudes of the columns of R, S, B and X, and ``row_top`` that of ``row_norm``:
    the caller has them already, and with them a GPU is read only once here.
    """
    n, count = R.shape
    down, finite = [1.0] * count, [True] * count
    for k, tops in enumerate(zip(r_top, s_top, b_top, x_top, strict=True)):
        if not all(math.isfinite(t) for t in (*tops, 0.0 if row_top is None else row_top)):
            finite[k] = False
            continue
        # Near the top of the float64 range the sums below overflow to inf, and r / inf would read as a perfect
        # answer. Omega is a ratio, so A, b and r are scaled down together by a power of two first (exact).
        exponent = max(math.frexp(t)[1] for t in tops[:3])
        if row_top is not None:
            exponent = max(exponent, math.frexp(row_top)[1] + math.frexp(tops[3])[1])
        if exponent > _OMEGA_MAX_EXPONENT:
            down[k] = math.ldexp(1.0, _OMEGA_MAX_EXPONENT // 2 - exponent)
    rows = None if row_norm is None else row_norm[:, None]
    with np.errstate(over="ignore", invalid="ignore"):  # only in columns that are infinite anyway
        if any(d != 1.0 for d in down):
            factor = _beside(R, down)
            R, S, absB = R * factor, S * factor, absB * factor
            rows = None if rows is None else rows * factor
        absR, denom1 = abs(R), S + absB
        if rows is None:
            good = denom1 > 0.0
            w2: Any = _beside(R, [0.0] * count)
        else:
            scale = rows * _beside(R, x_top)
            good = denom1 > 1000.0 * n * _EPS * (scale + absB)
            w2 = _beside(R, [0.0] * count)
            if not isinstance(R, np.ndarray) or not good.all():
                denom2 = S + scale
                poor = ~good & (denom2 > 0.0)
                w2 = np.where(poor, absR / np.where(poor, denom2, 1.0), 0.0).T.max(axis=1)
        w1 = np.where(good, absR / np.where(good, denom1, 1.0), 0.0).T.max(axis=1)
    first, second = read_numbers(w1, w2)
    return [a + b if ok else math.inf for a, b, ok in zip(first, second, finite, strict=True)]


class _Problem:
    """One right-hand side with the shared stopping test.

    The loops below are generators: where they need an operator they ``yield ("A" | "M" | "abs", vector)``
    and receive the product, so that ``_solve_columns`` can serve several columns with one block call.
    """

    def __init__(self, b: np.ndarray, tol: float, backward_tol: float | None, row_norm: np.ndarray | None,
                 has_abs: bool):
        self.b = b
        self.bnorm = float(np.linalg.norm(b))
        self.tol = tol
        self.backward_tol = backward_tol
        self.row_norm = row_norm
        self.has_abs = has_abs

    def true_check(self, x: np.ndarray) -> Steps:
        """True residual, its relative norm, the backward error (if asked) and the pass reason (or None)."""
        r = self.b - (yield ("A", x))
        rel = float(np.linalg.norm(r)) / self.bnorm
        if not math.isfinite(rel):
            return r, rel, None, None
        if rel <= self.tol:
            return r, rel, None, "converged"
        omega = None
        if self.has_abs:
            omega = _omega(r, (yield ("abs", np.abs(x))), self.b, self.row_norm, x)
            if omega <= self.backward_tol:
                return r, rel, omega, "backward_error"
        return r, rel, omega, None


def _check_inputs(b: np.ndarray, x0: np.ndarray | None, tol: float, maxiter: int) -> tuple[np.ndarray, np.ndarray | None]:
    b = np.asarray(b, dtype=np.float64)
    if b.ndim not in (1, 2):
        raise InputError(f"right-hand side must have shape (n,) or (n, k), got {b.shape}")
    if not np.all(np.isfinite(b)):
        raise InputError("right-hand side contains NaN or inf")
    if not 0.0 < tol < 1.0:
        raise InputError(f"tol must be in (0, 1), got {tol}")
    if maxiter < 1:
        raise InputError(f"maxiter must be at least 1, got {maxiter}")
    if x0 is not None:
        x0 = np.asarray(x0, dtype=np.float64)
        if x0.shape != b.shape:
            raise InputError(f"x0 shape {x0.shape} does not match b shape {b.shape}")
    return b, x0


def _rhs_scale(b: np.ndarray) -> float:
    """1, or a power of two near the largest entry of b when that is outside ``RHS_SCALE_LOW..RHS_SCALE_HIGH``."""
    return _scale_for(float(np.max(np.abs(b))) if b.size else 0.0)


def _scale_for(top: float) -> float:
    """``_rhs_scale`` for a vector whose largest magnitude is known."""
    if top == 0.0 or RHS_SCALE_LOW <= top <= RHS_SCALE_HIGH:
        return 1.0
    return math.ldexp(1.0, math.frexp(top)[1] - 1)  # 2**(e-1) <= top < 2**e: always representable


def _solve_columns(method: str, steps: Callable[..., Steps], A: Any, b: np.ndarray, x0: np.ndarray | None, *,
                   M: _Operator | None, tol: float, backward_tol: float | None, abs_matvec: Any,
                   vectors_per_column: int, **kw: Any) -> tuple[np.ndarray, KrylovInfo]:
    """Run one ``steps`` generator per column of b and serve their operator requests, in blocks where possible."""
    t0 = time.perf_counter()
    ops: dict[str, _Operator] = {"A": _as_operator(A, "matvec")}
    if M is not None:
        ops["M"] = M
    row_norm = None
    if backward_tol is not None:
        absA, row_norm = _abs_parts(A, abs_matvec)
        if absA is None:
            raise InputError("backward_tol needs |A|", hint="pass A as a sparse matrix, or pass abs_matvec")
        ops["abs"] = absA
    n = len(b)
    B = b.reshape(n, -1)
    X0 = None if x0 is None else x0.reshape(n, -1)
    count = B.shape[1]
    X = np.zeros_like(B)
    infos: list[KrylovInfo | None] = [None] * count
    scales = [1.0] * count

    def start(k: int) -> Steps | None:
        bk = np.ascontiguousarray(B[:, k])
        scales[k] = scale = _rhs_scale(bk)
        if scale != 1.0:
            bk = bk / scale
        P = _Problem(bk, tol, backward_tol, row_norm, "abs" in ops)
        if P.bnorm == 0.0:
            infos[k] = KrylovInfo(method, True, 0, 0.0, "converged", [0.0], [(0, 0.0)], 0.0)
            return None
        guess = None if X0 is None else (X0[:, k] if scale == 1.0 else X0[:, k] / scale)
        return steps(P, guess, has_M=M is not None, **kw)

    def finish(k: int, outcome: tuple[np.ndarray, KrylovInfo]) -> None:
        x, infos[k] = outcome
        X[:, k] = x if scales[k] == 1.0 else x * scales[k]

    group = max(1, int(BLOCK_MEMORY_BYTES // max(1, vectors_per_column * n * 8)))
    for first in range(0, count, group):
        waiting: dict[int, tuple[Steps, tuple[str, np.ndarray]]] = {}
        for k in range(first, min(count, first + group)):
            gen = start(k)
            if gen is not None:
                try:
                    waiting[k] = (gen, next(gen))
                except StopIteration as stop:  # never the case today: every loop starts with a residual
                    finish(k, stop.value)
        while waiting:
            for kind, op in ops.items():  # every column that waits for this operator, in one call
                cols = [k for k, (_, request) in waiting.items() if request[0] == kind]
                if not cols:
                    continue
                answers = op.many([waiting[k][1][1] for k in cols])
                for k, answer in zip(cols, answers, strict=True):
                    gen = waiting[k][0]
                    try:
                        waiting[k] = (gen, gen.send(answer))
                    except StopIteration as stop:
                        del waiting[k]
                        finish(k, stop.value)
    seconds = time.perf_counter() - t0
    done = [info for info in infos if info is not None]
    if b.ndim == 1:
        done[0].seconds = seconds
        return X[:, 0], done[0]
    if not done:  # no columns at all
        return X, KrylovInfo(method, True, 0, 0.0, "converged", seconds=seconds)
    worst = max(done, key=lambda i: (not i.converged, i.iterations))
    omegas = [i.componentwise_backward_error for i in done if i.componentwise_backward_error is not None]
    summary = KrylovInfo(
        method=method, converged=all(i.converged for i in done), iterations=max(i.iterations for i in done),
        residual=max(i.residual for i in done), reason=worst.reason, history=worst.history,
        true_residuals=worst.true_residuals, componentwise_backward_error=max(omegas) if omegas else None,
        seconds=seconds, per_rhs=done,
    )
    return X, summary


# ----------------------------------------------------------------------------------------------- PCG


def pcg(
    matvec: Any,
    b: np.ndarray,
    *,
    preconditioner: Any = None,
    tol: float = 1e-10,
    maxiter: int = DEFAULT_MAXITER,
    x0: np.ndarray | None = None,
    check_every: int = TRUE_RESIDUAL_EVERY,
    backward_tol: float | None = None,
    abs_matvec: Any = None,
) -> tuple[np.ndarray, KrylovInfo]:
    """Preconditioned conjugate gradients in float64 for SPD A (and an SPD preconditioner)."""
    b, x0 = _check_inputs(b, x0, tol, maxiter)
    M = _as_operator(preconditioner, "preconditioner") if preconditioner is not None else None
    return _solve_columns("pcg", _pcg_steps, matvec, b, x0, M=M, tol=tol, backward_tol=backward_tol,
                          abs_matvec=abs_matvec, vectors_per_column=6, maxiter=maxiter,
                          check_every=max(1, int(check_every)))


def _pcg_steps(P: _Problem, x0: np.ndarray | None, *, has_M: bool, maxiter: int, check_every: int) -> Steps:
    b, tol = P.b, P.tol
    x = np.zeros_like(b) if x0 is None else x0.copy()
    r, rel, omega, passed = yield from P.true_check(x)
    hist, trues = [rel], [(0, rel)]
    if passed:
        return x, KrylovInfo("pcg", True, 0, rel, passed, hist, trues, omega)
    target = tol * P.bnorm
    z = (yield ("M", r)) if has_M else r.copy()
    rho = float(r @ z)
    if not math.isfinite(rho) or rho <= 0.0:
        return x, KrylovInfo("pcg", False, 0, rel, "indefinite" if math.isfinite(rho) else "not_finite", hist, trues, omega)
    p = z.copy()
    peak = best = rel  # progress is measured from the residual's last peak, see STAGNATION_WINDOW
    best_it, false_claims = 0, 0
    window = max(STAGNATION_WINDOW, int(STAGNATION_SHARE * maxiter))
    reason = "max_iterations"
    it = 0
    while it < maxiter:
        it += 1
        q = yield ("A", p)
        pq = float(p @ q)
        if not math.isfinite(pq):
            reason = "not_finite"
            break
        if pq <= 0.0:
            reason = "indefinite"
            break
        alpha = rho / pq
        x += alpha * p
        r -= alpha * q
        rnorm = float(np.linalg.norm(r))
        hist.append(rnorm / P.bnorm)
        claim = rnorm <= target
        if claim or it % check_every == 0:
            _, rel, omega, passed = yield from P.true_check(x)
            trues.append((it, rel))
            if passed:
                return x, KrylovInfo("pcg", True, it, rel, passed, hist, trues, omega)
            if not math.isfinite(rel):
                reason = "not_finite"
                break
            # No residual replacement: at the rounding floor the true residual is noise, and feeding it
            # back into the recursion degrades x (measured: backward error 5e-13 with, 7e-16 without).
            if claim:
                false_claims += 1
                if false_claims >= MAX_FALSE_CONVERGENCE:
                    reason = "stagnated"
                    break
                target *= CLAIM_TIGHTENING  # carry on: x still improves below the residual floor
        now = hist[-1]
        if now > peak:
            peak = best = now
            best_it = it
        elif now < STAGNATION_REDUCTION * best:
            best, best_it = now, it
        elif it - best_it >= window:
            reason = "stagnated"
            break
        z = (yield ("M", r)) if has_M else r.copy()
        rho_new = float(r @ z)
        if not math.isfinite(rho_new):
            reason = "not_finite"
            break
        if rho_new <= 0.0:
            reason = "indefinite"  # the preconditioner is not SPD
            break
        p *= rho_new / rho
        p += z
        rho = rho_new
    _, rel, omega, passed = yield from P.true_check(x)
    trues.append((it, rel))
    if passed:
        return x, KrylovInfo("pcg", True, it, rel, passed, hist, trues, omega)
    return x, KrylovInfo("pcg", False, it, rel, reason, hist, trues, omega)


# --------------------------------------------------------------------------------------------- GMRES


def gmres(
    matvec: Any,
    b: np.ndarray,
    *,
    preconditioner: Any = None,
    tol: float = 1e-10,
    restart: int = DEFAULT_GMRES_RESTART,
    maxiter: int = DEFAULT_MAXITER,
    x0: np.ndarray | None = None,
    backward_tol: float | None = None,
    abs_matvec: Any = None,
) -> tuple[np.ndarray, KrylovInfo]:
    """Restarted flexible GMRES(m) in float64, right-preconditioned; for indefinite and nonsymmetric A.

    The preconditioned directions are stored (flexible GMRES), so a preconditioner that is not exactly
    linear (a float32 factor, an AMG cycle) does not break the residual estimate.
    """
    b, x0 = _check_inputs(b, x0, tol, maxiter)
    if restart < 1:
        raise InputError(f"restart must be at least 1, got {restart}")
    M = _as_operator(preconditioner, "preconditioner") if preconditioner is not None else None
    m = min(int(restart), max(1, len(b)))
    return _solve_columns("gmres", _gmres_steps, matvec, b, x0, M=M, tol=tol, backward_tol=backward_tol,
                          abs_matvec=abs_matvec, vectors_per_column=2 * m + 5, restart=int(restart),
                          maxiter=maxiter)


def _gmres_steps(P: _Problem, x0: np.ndarray | None, *, has_M: bool, restart: int, maxiter: int) -> Steps:
    b, tol = P.b, P.tol
    n = len(b)
    m = min(restart, n)
    x = np.zeros_like(b) if x0 is None else x0.copy()
    r, rel, omega, passed = yield from P.true_check(x)
    hist, trues = [rel], [(0, rel)]
    if passed:
        return x, KrylovInfo("gmres", True, 0, rel, passed, hist, trues, omega)
    target = tol * P.bnorm
    V = np.empty((m + 1, n))
    Z = np.empty((m, n))
    H = np.zeros((m + 1, m))
    cs, sn, g = np.zeros(m), np.zeros(m), np.zeros(m + 1)
    total, best, best_it = 0, rel, 0
    window = max(STAGNATION_WINDOW, int(STAGNATION_SHARE * maxiter))
    best_x, best_rel, best_omega = x.copy(), rel, omega
    reason = "max_iterations"
    while total < maxiter:
        beta = rel * P.bnorm
        V[0] = r / beta
        H[:] = 0.0
        g[:] = 0.0
        g[0] = beta
        j_used = 0
        breakdown = False
        for j in range(m):
            if total >= maxiter:
                break
            Z[j] = (yield ("M", V[j])) if has_M else V[j]
            w = yield ("A", Z[j])
            Vj = V[: j + 1]
            h = Vj @ w
            w -= Vj.T @ h
            h2 = Vj @ w  # second Gram-Schmidt pass (CGS2) keeps the basis orthogonal
            w -= Vj.T @ h2
            h += h2
            hn = float(np.linalg.norm(w))
            col = np.empty(j + 2)
            col[: j + 1], col[j + 1] = h, hn
            for i in range(j):
                t = cs[i] * col[i] + sn[i] * col[i + 1]
                col[i + 1] = -sn[i] * col[i] + cs[i] * col[i + 1]
                col[i] = t
            denom = math.hypot(col[j], col[j + 1])
            if not math.isfinite(denom):
                reason, breakdown = "not_finite", True
                break
            if denom == 0.0:
                reason, breakdown = "breakdown", True
                break
            cs[j], sn[j] = col[j] / denom, col[j + 1] / denom
            col[j], col[j + 1] = denom, 0.0
            H[: j + 2, j] = col
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]
            total += 1
            j_used = j + 1
            hist.append(abs(g[j + 1]) / P.bnorm)
            if abs(g[j + 1]) <= target or hn <= _EPS * denom:
                break
            V[j + 1] = w / hn
        if j_used:
            y = _back_substitute(H[:j_used, :j_used], g[:j_used])
            x += Z[:j_used].T @ y
        r, rel, omega, passed = yield from P.true_check(x)
        trues.append((total, rel))
        if passed:
            return x, KrylovInfo("gmres", True, total, rel, passed, hist, trues, omega)
        if not math.isfinite(rel):
            reason = "not_finite"
            break
        if rel < best_rel:  # a restart from a residual at the rounding floor can make x worse
            best_x, best_rel, best_omega = x.copy(), rel, omega
        if breakdown or j_used == 0:
            break
        if rel < STAGNATION_REDUCTION * best:
            best, best_it = rel, total
        elif total - best_it >= max(window, m):
            reason = "stagnated"
            break
    return best_x, KrylovInfo("gmres", False, total, best_rel, reason, hist, trues, best_omega)


def _back_substitute(R: np.ndarray, g: np.ndarray) -> np.ndarray:
    y = np.zeros(len(g))
    for i in range(len(g) - 1, -1, -1):
        y[i] = (g[i] - R[i, i + 1 :] @ y[i + 1 :]) / R[i, i]
    return y


# ------------------------------------------------------------------------------- classical refinement


def iterative_refinement(
    matvec: Any,
    b: np.ndarray,
    solve: Any,
    *,
    tol: float = 1e-10,
    maxiter: int = DEFAULT_REFINEMENT_MAXITER,
    x0: np.ndarray | None = None,
    backward_tol: float | None = None,
    abs_matvec: Any = None,
) -> tuple[np.ndarray, KrylovInfo]:
    """Classical refinement x <- x + solve(b - A x); for comparison with PCG/GMRES (it stalls on stiff systems)."""
    b, x0 = _check_inputs(b, x0, tol, maxiter)
    return _solve_columns("refinement", _ir_steps, matvec, b, x0, M=_as_operator(solve, "solve"), tol=tol,
                          backward_tol=backward_tol, abs_matvec=abs_matvec, vectors_per_column=4, maxiter=maxiter)


def _ir_steps(P: _Problem, x0: np.ndarray | None, *, has_M: bool, maxiter: int) -> Steps:
    b = P.b
    x = np.zeros_like(b) if x0 is None else x0.copy()
    r, rel, omega, passed = yield from P.true_check(x)
    hist, trues = [rel], [(0, rel)]
    best, best_it, best_x = rel, 0, x.copy()
    reason = "max_iterations"
    it = 0
    while not passed and it < maxiter:
        it += 1
        x += yield ("M", r)  # the solve: "M" is the factor here
        r, rel, omega, passed = yield from P.true_check(x)
        hist.append(rel)
        trues.append((it, rel))
        if passed:
            break
        if not math.isfinite(rel):
            reason = "not_finite"
            break
        if rel > DIVERGENCE_FACTOR * best:
            reason = "diverged"
            break
        if rel < STAGNATION_REDUCTION * best:
            best, best_it, best_x = rel, it, x.copy()
        elif rel < best:
            best, best_x = rel, x.copy()
        if it - best_it >= max(3, STAGNATION_WINDOW // 10):
            reason = "stagnated"
            break
    if passed:
        return x, KrylovInfo("refinement", True, it, rel, passed, hist, trues, omega)
    # return the best iterate seen, never a diverged one
    _, rel_best, omega_best, _ = yield from P.true_check(best_x)
    return best_x, KrylovInfo("refinement", False, it, rel_best, reason, hist, trues, omega_best)
