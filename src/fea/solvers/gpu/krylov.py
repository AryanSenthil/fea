"""Float64 Krylov loops on the GPU, preconditioned by a (usually float32) factorisation.

``pcg_gpu`` is for symmetric positive definite systems, ``gmres_gpu`` (flexible, right preconditioned,
restarted) for everything else. Both work on CuPy arrays, never raise on non-convergence and return a
``KrylovResult`` that says why they stopped. The caller decides what a failure means.

Three measured facts shape the stopping rules:

* ``||b - A x|| / ||b||`` cannot go below about ``eps64 * ||A|| * ||x|| / ||b||`` in float64, whatever
  the solver. On thin-walled models that floor is 1e-8 to 1e-6, far above a tolerance of 1e-10.
* The recurrence residual of a Krylov method keeps falling below that floor while the true residual
  ``b - A x`` stays on it. A claim of convergence is therefore always confirmed with a freshly computed
  float64 residual.
* Stopping the moment the true residual reaches the floor leaves a componentwise backward error of
  about 1e-13; a few more iterations *without* replacing the recurrence residual bring it to 1e-15,
  the quality of a float64 direct solve. (Replacing the recurrence residual by the true one at the
  floor stalls it at 1e-13.) So once at the floor the loops carry on until the componentwise backward
  error is small or the recurrence residual is far below the true one.

The relative residual alone is a poor pass test: on a thin plate at condition 1e12 every float64 solver
leaves a relative residual near 1e-4 while its backward error is 4e-16. So:

* the loops stop when the freshly computed relative residual is below ``tol`` (``tol`` keeps its usual
  meaning: ask for a smaller one to get closer to a direct solve), or, when ``tol`` is out of reach, at
  the float64 floor as described above;
* a solve that had to stop (iteration limit, stagnation) counts as converged when the relative residual
  is below ``tol`` or the normwise backward error is below ``backward_tol``.

The result always carries both: the relative residual, the normwise backward error
``||r|| / (||A|| ||x|| + ||b||)`` in infinity norms (the definition of ``fea.solvers.base.backward_error``)
and the componentwise one, ``max_i |r_i| / (|A| |x| + |b|)_i``.

The loops square the entries of their vectors, so a right-hand side around 1e-200 would have norm zero and one
around 1e200 an infinite norm. Such a right-hand side is scaled by a power of two for the loop and the answer
scaled back (both exact), with the limits of the CPU loops (``fea.solvers.krylov.RHS_SCALE_LOW`` and ``_HIGH``).

Every number read from the card is a wait, of about 4 ms while another program uses the card: more than the
arithmetic of a small system. So the loops read as many numbers at once as they can (``_Monitor.look``), look at
an iterate once, and estimate ``||A||`` only when a stopping rule asks for it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import wraps
from typing import Any

import cupy as cp
import numpy as np

from fea.core import gpu as _core_gpu
from fea.solvers.base import normwise_ratio, read_numbers
from fea.solvers.krylov import _scale_for

#: Stop as stagnated when the best residual of the last ``STAGNATION_WINDOW`` iterations is not at least
#: ``STAGNATION_FACTOR`` times smaller than the best residual before them.
STAGNATION_WINDOW = 12
STAGNATION_FACTOR = 0.5
#: Look at the true residual once the recurrence residual is below this multiple of
#: ||A|| ||x|| / ||b|| (the predicted float64 floor), instead of iterating on to an unreachable ``tol``.
FLOOR_TRIGGER = 2.2e-16
#: The loop is at the floor when the true residual exceeds the recurrence residual by this factor ...
FLOOR_DETECT_RATIO = 2.0
#: ... or when the normwise backward error is this small (float64 direct solves give 1e-16 to 5e-16).
FLOOR_BACKWARD_ERROR = 2e-15
#: At the floor, stop once the componentwise backward error is this small (direct solves: 5e-16 to 4e-15;
#: the dispatcher accepts 1e-14 in a measurement of its own, so this leaves a factor of two) ...
COMPONENTWISE_TOL = 5e-15
#: ... or once the recurrence residual is this far below the true one (further steps no longer change x).
FLOOR_GIVE_UP = 1e-3
#: When that happens with the componentwise backward error still above ``COMPONENTWISE_TOL`` (the plateau
#: differs from run to run: 3e-15 to 2e-14 on the thin-walled tube), the loop starts again from the true
#: residual, at most this many times. Measured: one restart of 1 to 7 iterations brings it below 5e-15.
FLOOR_RESTARTS = 2
#: The normwise backward error that makes a solve above ``tol`` count as converged: within about a digit
#: of a float64 direct solve (1e-16 to 7e-16 on the test systems).
BACKWARD_ERROR_TOL = 5e-15
#: Power iterations used to estimate ||A||_2 for the backward error.
NORM_POWER_ITERATIONS = 10
#: Krylov vectors kept per GMRES cycle.
GMRES_RESTART = 30
_EPS = float(np.finfo(np.float64).eps)

Operator = Callable[[cp.ndarray], cp.ndarray]


def require_gpu() -> None:
    """Raise the shared ``ToolMissingError`` when GPU use is switched off for this process (``FEA_GPU_DEVICE=none``)."""
    _core_gpu.cupy()  # the one place that knows the switch; returns the cached module otherwise


@dataclass
class KrylovResult:
    """Outcome of one Krylov solve; ``x`` stays on the device."""

    x: cp.ndarray  # float64 solution on the device
    converged: bool
    reason: str  # "tolerance", "float64_floor", "maxiter", "stagnation", "breakdown"
    iterations: int  # preconditioner applications inside the loop
    residual: float  # true ||b - A x|| / ||b|| in float64 at exit
    backward_error: float  # normwise ||r|| / (||A|| ||x|| + ||b||): infinity norms, or 2-norms when |A| is unknown
    history: list[float] = field(default_factory=list)  # recurrence residual / ||b|| per iteration
    true_checks: list[tuple[int, float]] = field(default_factory=list)  # (iteration, true residual / ||b||)
    method: str = ""
    norm_A: float = 0.0  # the estimate of ||A||_2; 0 when no stopping rule needed it
    componentwise_backward_error: float | None = None  # None when |A| was not available

    def details(self) -> dict[str, Any]:
        """JSON-safe summary for error reports."""
        return {
            "method": self.method,
            "reason": self.reason,
            "iterations": self.iterations,
            "residual": self.residual,
            "backward_error": self.backward_error,
            "componentwise_backward_error": self.componentwise_backward_error,
            "history": [float(v) for v in self.history],
            "true_residual_checks": [[int(i), float(v)] for i, v in self.true_checks],
        }


def _as_matvec(A: Any, matvec: Operator | None) -> Operator:
    if matvec is not None:
        return matvec
    if A is None:
        raise ValueError("give a sparse matrix A or a matvec callable")
    return lambda v: A @ v


def _as_abs_matvec(A: Any, matvec: Operator | None, abs_matvec: Operator | None) -> Operator | None:
    """``v -> |A| v`` when it can be had without the caller's help; matrix-free callers may pass it."""
    if abs_matvec is not None or matvec is not None or A is None:
        return abs_matvec
    cache: list[Any] = []

    def apply(v: cp.ndarray) -> cp.ndarray:
        if not cache:
            cache.append(abs(A))
        return cache[0] @ v

    return apply


def estimate_norm(matvec: Operator, n: int, iterations: int = NORM_POWER_ITERATIONS) -> float:
    """Estimate ||A||_2 of a symmetric (or near-normal) operator by power iteration: a lower bound, within a few %."""
    v = cp.cos(cp.arange(n, dtype=cp.float64) * 0.7310585786300049) + 0.5  # fixed, non-special start vector
    v /= cp.linalg.norm(v)
    sizes = []
    for _ in range(iterations):
        w = matvec(v)
        sizes.append(cp.linalg.norm(w))
        v = w / sizes[-1]
    found = [size for (size,) in read_numbers(*sizes)]  # one wait; after a zero the rest is NaN
    return 0.0 if 0.0 in found or not found else found[-1]


def _stagnated(history: list[float]) -> bool:
    if len(history) < 2 * STAGNATION_WINDOW:
        return False
    recent = min(history[-STAGNATION_WINDOW:])
    before = min(history[:-STAGNATION_WINDOW])
    return recent > STAGNATION_FACTOR * before


@dataclass
class _Look:
    """What the stopping rules know about one iterate."""

    x: cp.ndarray
    iteration: int
    r: cp.ndarray  # b - A x
    rel: float  # ||r|| / ||b||
    eta: float  # normwise backward error
    omega: float | None  # componentwise backward error; None without |A|


class _Monitor:
    """Shared bookkeeping: true-residual checks, the float64 floor and the final verdict."""

    def __init__(
        self, matvec: Operator, b: cp.ndarray, tol: float, norm_A: float | None, backward_tol: float,
        abs_matvec: Operator | None, products: Callable[[cp.ndarray], tuple[cp.ndarray, cp.ndarray]] | None = None,
        b_size: tuple[float, float] | None = None,
    ):  # fmt: skip
        self.matvec, self.abs_matvec, self.b, self.tol, self.backward_tol = matvec, abs_matvec, b, tol, backward_tol
        self.products = products
        self.bnorm, self.binf = _size(b) if b_size is None else b_size
        self._norm_A = None if norm_A is None else float(norm_A)
        self._row_norm = abs_matvec(cp.ones_like(b)) if abs_matvec is not None and self.bnorm > 0 else None
        self._seen: _Look | None = None
        self.history: list[float] = []
        self.true_checks: list[tuple[int, float]] = []
        self.iterations = 0
        self.floor_level: float | None = None  # true residual when the recurrence first fell below the floor
        self.restarts = 0  # restarts from the true residual taken in the floor phase
        #: (componentwise backward error, iterate) at the best plateau: a restart cut short must not make things worse
        self.best: tuple[float, cp.ndarray] | None = None

    @property
    def norm_A(self) -> float:
        """Estimate of ||A||_2: predicts the float64 floor, and stands in for ||A||_inf when |A| is unknown."""
        if self._norm_A is None:
            self._norm_A = estimate_norm(self.matvec, self.b.size)
        return self._norm_A

    def look(self, x: cp.ndarray) -> _Look:
        """The true residual of an iterate and both backward errors, with one wait for the card.

        The normwise error is the smallest relative change to A and b that makes x exact: with |A| available
        the contract's definition (``fea.solvers.base.backward_error``, infinity norms), for a matrix-free
        operator with 2-norms and the estimated ||A||_2. The componentwise one is that of Arioli, Demmel and
        Duff (omega1 + omega2). An iterate is measured once: a second look at it returns the first.
        """
        seen = self._seen
        if seen is not None and seen.x is x and seen.iteration == self.iterations:
            return seen
        abs_ax = None
        if self._row_norm is None:
            ax = self.matvec(x)
        elif self.products is not None:
            ax, abs_ax = self.products(x)
        else:
            ax, abs_ax = self.matvec(x), self.abs_matvec(cp.abs(x))
        r = self.b - ax
        abs_r, xinf = cp.abs(r), cp.abs(x).max()
        numbers = [cp.linalg.norm(r), abs_r.max(), xinf, cp.linalg.norm(x)]
        if abs_ax is not None:
            absb, scale = cp.abs(self.b), self._row_norm * xinf
            den1 = abs_ax + absb
            good = den1 > 1000.0 * x.size * _EPS * (scale + absb)  # rows whose denominator is not rounding noise
            den = cp.where(good, den1, abs_ax + scale)
            ratio = cp.where(den > 0, abs_r / cp.where(den > 0, den, 1.0), 0.0)
            numbers += [cp.where(good, ratio, 0.0).max(), cp.where(good, 0.0, ratio).max(), self._row_norm.max()]
        rnorm, rinf, xmax, xnorm, *rest = (value for (value,) in read_numbers(*numbers))
        rel, eta, omega = rnorm / self.bnorm, float("inf"), None
        if np.isfinite(rel):
            if rest:
                eta, omega = normwise_ratio(rinf, rest[2], xmax, self.binf), rest[0] + rest[1]
            else:
                eta = normwise_ratio(rnorm, self.norm_A, xnorm, self.bnorm)
        if not self.true_checks or self.true_checks[-1][0] != self.iterations:
            self.true_checks.append((self.iterations, rel))
        else:
            self.true_checks[-1] = (self.iterations, rel)
        self._seen = _Look(x, self.iterations, r, rel, eta, omega)
        return self._seen

    def wants_check(self, recurrence: float, xnorm: Callable[[], float]) -> bool:
        """True when the recurrence residual claims the tolerance or is below the predicted float64 floor."""
        if self.floor_level is not None or recurrence <= self.tol:
            return True
        return recurrence <= FLOOR_TRIGGER * self.norm_A * xnorm() / self.bnorm

    def check(self, x: cp.ndarray, recurrence: float) -> str | None:
        """Compare with the true residual; returns the reason to stop, or None to carry on."""
        look = self.look(x)
        rel, eta, omega = look.rel, look.eta, look.omega
        if not np.isfinite(rel):
            return "breakdown"
        if rel <= self.tol:
            return "tolerance"
        if self.floor_level is None and (rel > FLOOR_DETECT_RATIO * recurrence or eta <= FLOOR_BACKWARD_ERROR):
            self.floor_level = rel
        if self.floor_level is not None:
            if omega is not None and omega <= COMPONENTWISE_TOL:
                return "float64_floor"
            if recurrence <= FLOOR_GIVE_UP * self.floor_level:
                # further steps no longer change x; "plateau" asks the loop for a restart from the true residual
                if omega is None:
                    return "float64_floor"
                if self.best is None or omega < self.best[0]:
                    self.best = (omega, x.copy())
                return "plateau" if self.restarts < FLOOR_RESTARTS else "float64_floor"
        return None

    def restart(self, x: cp.ndarray) -> tuple[cp.ndarray, float]:
        """True residual for a restart in the floor phase; the recurrence is measured against it from here on."""
        self.restarts += 1
        look = self.look(x)
        self.floor_level = look.rel
        return look.r, look.rel

    def start(self, x: cp.ndarray) -> tuple[cp.ndarray, float, str | None]:
        """True residual of the start vector and, when it is already good enough, the reason to stop."""
        look = self.look(x)
        r, rel, omega = look.r, look.rel, look.omega
        if not np.isfinite(rel):
            return r, rel, "breakdown"
        if rel <= self.tol:
            return r, rel, "tolerance"
        if look.eta <= FLOOR_BACKWARD_ERROR:
            if omega is None or omega <= COMPONENTWISE_TOL:
                return r, rel, "float64_floor"  # e.g. the start vector is a float64 direct solve
            if self.best is None or omega < self.best[0]:
                self.best = (omega, x.copy())  # at the floor already: the loop must not end with a worse one
        return r, rel, None

    def finish(self, x: cp.ndarray, reason: str, method: str) -> KrylovResult:
        look = self.look(x)
        if self.best is not None and not look.rel <= self.tol and (look.omega is None or look.omega > self.best[0]):
            x = self.best[1]  # the best iterate at the floor beats the one the loop was cut short at
            look = self.look(x)
        rel, eta, omega = look.rel, look.eta, look.omega
        if not np.isfinite(rel):
            reason, converged = "breakdown", False
        elif rel <= self.tol:
            reason, converged = "tolerance", True
        elif eta <= self.backward_tol:
            reason, converged = "float64_floor", True  # as accurate as float64 allows for this system
        else:
            reason, converged = ("stagnation" if reason in ("float64_floor", "tolerance", "plateau") else reason), False
        return KrylovResult(
            x=x, converged=converged, reason=reason, iterations=self.iterations, residual=rel, backward_error=eta,
            history=self.history, true_checks=self.true_checks, method=method, norm_A=self._norm_A or 0.0,
            componentwise_backward_error=omega,
        )  # fmt: skip


def _trivial(b: cp.ndarray, method: str) -> KrylovResult:
    return KrylovResult(
        x=cp.zeros_like(b), converged=True, reason="tolerance", iterations=0, residual=0.0, backward_error=0.0,
        method=method, componentwise_backward_error=0.0,
    )  # fmt: skip


def _size(b: cp.ndarray) -> tuple[float, float]:
    """The 2-norm and the largest magnitude of a vector."""
    (two,), (top,) = read_numbers(cp.linalg.norm(b), cp.abs(b).max())
    return two, top


def _any_magnitude(loop: Callable[..., KrylovResult]) -> Callable[..., KrylovResult]:
    """Run a loop on a right-hand side scaled by a power of two when its own magnitude is extreme."""

    @wraps(loop)
    def run(A: Any, b: cp.ndarray, precond: Operator, *, x0: cp.ndarray | None = None, **kw: Any) -> KrylovResult:
        require_gpu()
        b = cp.asarray(b, dtype=cp.float64)
        size = _size(b)
        scale = _scale_for(size[1])
        if scale == 1.0:
            return loop(A, b, precond, x0=x0, b_size=size, **kw)
        res = loop(A, b / scale, precond, x0=None if x0 is None else cp.asarray(x0, dtype=cp.float64) / scale, **kw)
        res.x = res.x * scale
        if not bool(cp.isfinite(res.x).all()):  # the answer itself is outside the float64 range
            res.converged, res.reason = False, "breakdown"
        return res

    return run


@_any_magnitude
def pcg_gpu(
    A: Any,
    b: cp.ndarray,
    precond: Operator,
    *,
    tol: float = 1e-10,
    maxiter: int = 50,
    x0: cp.ndarray | None = None,
    matvec: Operator | None = None,
    abs_matvec: Operator | None = None,
    norm_A: float | None = None,
    flexible: bool = True,
    backward_tol: float = BACKWARD_ERROR_TOL,
    products: Callable[[cp.ndarray], tuple[cp.ndarray, cp.ndarray]] | None = None,
    b_size: tuple[float, float] | None = None,
) -> KrylovResult:
    """Preconditioned conjugate gradients in float64 for a symmetric positive definite system.

    ``A`` is a float64 CuPy sparse matrix (or ``None`` with ``matvec``, a callable on CuPy arrays, for
    matrix-free operators); ``precond`` maps a float64 residual to a float64 correction. ``flexible``
    uses the Polak-Ribiere update, which tolerates the rounding noise of a float32 preconditioner.
    ``abs_matvec`` (``v -> |A| v``) enables the componentwise backward error for matrix-free operators;
    ``products`` (``v -> (A v, |A| |v|)``) gives both in one pass. ``b_size`` is set by the scaling around the loop.
    """
    mv = _as_matvec(A, matvec)
    mon = _Monitor(mv, b, tol, norm_A, backward_tol, _as_abs_matvec(A, matvec, abs_matvec), products, b_size)
    if mon.bnorm == 0.0:
        return _trivial(b, "pcg")
    if x0 is None:
        x, r = cp.zeros_like(b), b.copy()
    else:
        x = cp.array(x0, dtype=cp.float64)
        r, _, stop = mon.start(x)
        if stop:
            return mon.finish(x, stop, "pcg")
    z = precond(r)
    p = z.copy()
    rz = float(r @ z)
    if not np.isfinite(rz) or rz <= 0.0:
        return mon.finish(x, "breakdown", "pcg")
    while mon.iterations < maxiter:
        Ap = mv(p)
        pAp = float(p @ Ap)
        if not np.isfinite(pAp) or pAp <= 0.0:
            return mon.finish(x, "breakdown", "pcg")
        alpha = rz / pAp
        x += alpha * p
        r_old = r.copy() if flexible else None
        r -= alpha * Ap
        mon.iterations += 1
        (rnorm,), (xnorm,) = read_numbers(cp.linalg.norm(r), cp.linalg.norm(x))
        rel = rnorm / mon.bnorm
        mon.history.append(rel)
        if not np.isfinite(rel):
            return mon.finish(x, "breakdown", "pcg")
        if mon.wants_check(rel, lambda size=xnorm: size):
            stop = mon.check(x, rel)  # the recurrence residual is kept: replacing it stalls the floor phase
            if stop == "plateau":  # a full restart (new residual and new search direction) does not stall
                r, _ = mon.restart(x)
                z = precond(r)
                rz = float(r @ z)
                if not np.isfinite(rz) or rz <= 0.0:
                    return mon.finish(x, "float64_floor", "pcg")
                p = z.copy()
                continue
            if stop:
                return mon.finish(x, stop, "pcg")
        elif _stagnated(mon.history):
            return mon.finish(x, "stagnation", "pcg")
        z = precond(r)
        (rz_new,), (rz_old,) = read_numbers(r @ z, r_old @ z) if flexible else (*read_numbers(r @ z), (0.0,))
        if not np.isfinite(rz_new) or rz_new <= 0.0:
            return mon.finish(x, "breakdown", "pcg")
        beta = (rz_new - rz_old) / rz
        p = z + max(beta, 0.0) * p
        rz = rz_new
    return mon.finish(x, "maxiter", "pcg")


@_any_magnitude
def gmres_gpu(
    A: Any,
    b: cp.ndarray,
    precond: Operator,
    *,
    tol: float = 1e-10,
    maxiter: int = 50,
    restart: int = GMRES_RESTART,
    x0: cp.ndarray | None = None,
    matvec: Operator | None = None,
    abs_matvec: Operator | None = None,
    norm_A: float | None = None,
    backward_tol: float = BACKWARD_ERROR_TOL,
    products: Callable[[cp.ndarray], tuple[cp.ndarray, cp.ndarray]] | None = None,
    b_size: tuple[float, float] | None = None,
) -> KrylovResult:
    """Restarted flexible GMRES in float64 with a right preconditioner; works for indefinite systems.

    Every cycle starts from the true float64 residual, so this is GMRES-based iterative refinement:
    the low-precision factor only ever sees residuals, and each Krylov vector is orthogonalised twice
    (classical Gram-Schmidt with one reorthogonalisation) in float64.
    """
    mv = _as_matvec(A, matvec)
    n = b.size
    mon = _Monitor(mv, b, tol, norm_A, backward_tol, _as_abs_matvec(A, matvec, abs_matvec), products, b_size)
    if mon.bnorm == 0.0:
        return _trivial(b, "gmres")
    x = cp.zeros_like(b) if x0 is None else cp.array(x0, dtype=cp.float64)
    m = max(1, min(restart, maxiter))
    V = Z = None  # allocated once the start vector turns out not to be good enough
    first = True
    while True:
        if first and x0 is None:
            r, rel = b, 1.0
        elif first:
            r, rel, stop = mon.start(x)
            if stop:
                return mon.finish(x, stop, "gmres")
        else:  # restart from the true residual; in the floor phase the checks inside the cycle decide
            r, rel, stop = mon.start(x)
            if stop in ("breakdown", "tolerance") or rel == 0.0:
                return mon.finish(x, stop or "tolerance", "gmres")
        first = False
        if mon.iterations >= maxiter:
            return mon.finish(x, "maxiter", "gmres")
        if mon.floor_level is not None:
            mon.floor_level = rel  # at the floor the estimate is measured against this cycle's true residual
        elif _stagnated(mon.history):
            return mon.finish(x, "stagnation", "gmres")
        beta = rel * mon.bnorm
        if V is None:
            V = cp.empty((n, m + 1), dtype=cp.float64, order="F")
            Z = cp.empty((n, m), dtype=cp.float64, order="F")
        V[:, 0] = r / beta
        H = np.zeros((m + 1, m))
        cs, sn = np.zeros(m), np.zeros(m)
        g = np.zeros(m + 1)
        g[0] = beta
        xj = x
        for j in range(m):
            if mon.iterations >= maxiter:
                break
            Z[:, j] = precond(V[:, j])
            w = mv(Z[:, j])
            Vj = V[:, : j + 1]
            h = Vj.T @ w
            w -= Vj @ h
            h2 = Vj.T @ w  # second pass keeps the basis orthogonal to float64 accuracy
            w -= Vj @ h2
            hlist, (hnext,) = read_numbers(h + h2, cp.linalg.norm(w))
            hcol = np.array(hlist)
            mon.iterations += 1
            for i in range(j):  # apply the earlier Givens rotations to the new column
                hcol[i], hcol[i + 1] = cs[i] * hcol[i] + sn[i] * hcol[i + 1], -sn[i] * hcol[i] + cs[i] * hcol[i + 1]
            denom = float(np.hypot(hcol[j], hnext))
            if denom == 0.0 or not np.isfinite(denom):
                mon.history.append(float("nan"))
                return mon.finish(xj, "breakdown", "gmres")
            cs[j], sn[j] = hcol[j] / denom, hnext / denom
            hcol[j] = denom
            H[: j + 1, j] = hcol
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]
            est = abs(g[j + 1]) / mon.bnorm
            mon.history.append(est)
            y = np.linalg.solve(np.triu(H[: j + 1, : j + 1]), g[: j + 1])
            if not np.all(np.isfinite(y)):
                return mon.finish(xj, "breakdown", "gmres")
            xj = x + Z[:, : j + 1] @ cp.asarray(y)  # the current iterate: cheap next to a factor solve
            if mon.wants_check(est, lambda x=xj: float(cp.linalg.norm(x))):
                stop = mon.check(xj, est)
                if stop == "plateau":
                    mon.restarts += 1
                    break  # leave the cycle: the next one starts from the true residual
                if stop:
                    return mon.finish(xj, stop, "gmres")
            elif _stagnated(mon.history):
                return mon.finish(xj, "stagnation", "gmres")
            if hnext == 0.0:  # exact solution in the Krylov space
                return mon.finish(xj, "tolerance", "gmres")
            V[:, j + 1] = w / hnext
        x = xj
