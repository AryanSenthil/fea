"""``solve_mixed``: float32 cuDSS factor + float64 Krylov loop on the GPU, as one call."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from fea.core.errors import ConvergenceError, SolverError
from fea.solvers.base import SolveResult
from fea.solvers.gpu.factorization import DEFAULT_MAXITER, DEFAULT_TOL, GpuFactorization, matrix_type_for

log = logging.getLogger(__name__)


def solve_mixed(
    A: Any,
    b: np.ndarray,
    *,
    tol: float = DEFAULT_TOL,
    maxiter: int = DEFAULT_MAXITER,
    symmetric: bool = True,
    positive_definite: bool = True,
    device: int | str | None = None,
    x0: np.ndarray | None = None,
    method: str = "auto",
    factorization: GpuFactorization | None = None,
    operator: Any = None,
    escalate: bool = True,
    **options: Any,
) -> SolveResult:
    """Solve ``A x = b`` with a float32 cuDSS factor as the preconditioner of float64 PCG or GMRES.

    SPD systems use Cholesky + PCG, symmetric indefinite ones LDL^T + GMRES, general ones LDU + GMRES.
    The loop stops on the relative residual ``tol`` or at the float64 backward-error floor, and the
    result carries both ``residual`` and ``backward_error``.

    When the float32 factor breaks down or the loop stalls, breaks down or exceeds ``maxiter``:

    * ``escalate=True`` (default): the factor is replaced by a float64 one on the GPU (same fill
      ordering, no second reordering) and the solve is repeated. The backend is still cuDSS, so
      ``fallback_from`` stays empty: ``precision`` then starts with ``fp64`` instead of ``fp32``, a note
      says why, and ``stats["factorization"]["escalated_from"]`` is ``"fp32"``.
    * ``escalate=False``: ``ConvergenceError`` with the residual history in ``details``, so that a
      dispatcher can fall back to a CPU double-precision solver.

    ``ConvergenceError`` is also raised when the float64 factor does not converge either. An answer that
    did not converge is never returned as converged.

    ``A`` is a SciPy CSR matrix or a CuPy CSR matrix already on the GPU (no host round trip; the float32
    matrix for the factor is a cast of it). ``b`` may be a NumPy or CuPy array.
    ``factorization``: an existing factor to reuse (it is not freed); when it belongs to a different
    matrix on the same dofs it acts as a neighbour preconditioner for ``A``.
    ``operator``: a matrix-free float64 operator (callable on CuPy arrays, or an object with ``matvec``)
    for the residuals of the Krylov loop; ``A`` is then only used to build the factor.
    ``options`` go to ``GpuFactorization`` (threads, deterministic, ...).
    """
    t0 = time.perf_counter()
    refine: dict[str, Any] = {"tol": tol, "maxiter": maxiter, "x0": x0, "method": method, "operator": operator}
    if factorization is not None:
        result = factorization.solve_refined(b, matrix=A if operator is None else None, **refine)
        result.timings["total"] = time.perf_counter() - t0
        result.notes.append("reused an existing factorisation as the preconditioner")
        return result
    try:
        fac = GpuFactorization(
            A, matrix_type=matrix_type_for(symmetric, positive_definite), precision="mixed", device=device,
            escalate=escalate, **options,
        )  # fmt: skip
    except SolverError as exc:
        if exc.code != "factorization_breakdown" or escalate:
            raise  # with escalation on, a breakdown means float64 failed too: the matrix is not what the flags say
        raise ConvergenceError(
            f"the float32 factorisation broke down, so the mixed-precision solve cannot start: {exc.message}",
            hint=exc.hint,
            details={**exc.details, "reason": "fp32_factor_breakdown", "iterations": 0, "history": []},
        ) from exc
    with fac:
        result = fac.solve_refined(b, **refine)
        result.timings["upload"] = fac.stats["timings"].get("upload", 0.0)
        result.timings["discarded"] = fac.stats["timings"].get("discarded", 0.0)
    result.timings["total"] = time.perf_counter() - t0
    return result
