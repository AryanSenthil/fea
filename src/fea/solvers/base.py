"""The linear-solver contract shared by the CPU and GPU solver engines.

Matrices arrive as SciPy CSR/CSC, float64, on the host. A solver factorises once and can then solve
many right-hand sides. ``solve_linear`` in ``fea.solvers`` picks a backend and always returns a
``SolveResult`` whose ``residual`` and ``backward_error`` were measured in float64 against the original
matrix.

How a solve is accepted. The relative residual ||b - A x|| / ||b|| of a correct double-precision solve grows
with the condition number (about 1e-4 on a thin plate at condition 1e12, for every solver), so it cannot be
the only test. The normwise ``backward_error`` is reported but is too forgiving on the same matrices: an
answer 10 percent wrong everywhere on a thin plate still shows 1.2e-13. ``solve_linear`` therefore accepts a
result when its residual meets the tolerance or when its ``componentwise_backward_error`` (Oettli-Prager,
``fea.solvers.krylov.componentwise_backward_error``) is at rounding level: 8e-16 for a correct direct solve,
1.5e-9 for the 10 percent case.

A GPU solver's ``factorize`` may also take a CuPy CSR matrix. A factorization may offer
``solve_refined(b, *, tol, maxiter)``; the dispatcher uses it when present. It may also offer
``refactorize(A_new) -> self`` for new values on the same sparsity pattern, which keeps the symbolic analysis
(what a Newton loop or an implicit time integration wants); callers check for it with ``hasattr``.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import scipy.sparse as sp

from fea.core.errors import InputError, ToolMissingError

#: A Euclidean norm squares the entries: below about 1e-154 the squares underflow to zero, above 1e154 they
#: overflow. A vector whose largest entry is outside this range is scaled before its norm is taken.
NORM_SAFE_LOW, NORM_SAFE_HIGH = 1e-140, 1e140

#: name -> "module:attribute" of a class implementing ``LinearSolver``. Imported on first use.
SOLVER_FACTORIES: dict[str, str] = {
    "superlu": "fea.solvers.cpu:SuperLUSolver",  # SciPy, always available, slow: last resort
    "pcg_amg": "fea.solvers.cpu:AmgPcgSolver",  # pyamg smoothed aggregation + CG
    "mumps": "fea.solvers.oracle:MumpsSolver",  # MUMPS in the oracle environment (worker process)
    "cholmod": "fea.solvers.oracle:CholmodSolver",  # CHOLMOD in the oracle environment (worker process)
    "cudss": "fea.solvers.gpu:CudssSolver",  # cuDSS: FP64 direct, or FP32 factor + FP64 PCG/GMRES
    "pcg_two_level": "fea.solvers.gpu.two_level:TwoLevelSolver",  # CG on the GPU, little memory; needs a coarse space
}


@runtime_checkable
class Factorization(Protocol):
    """A factorised matrix. ``solve`` takes and returns host float64 arrays of shape (n,) or (n, k)."""

    n: int
    exact: bool  # False when the factor is lower precision and only good as a preconditioner
    #: Standard keys, each optional: ``nnz_factor``, ``memory_bytes``, ``ordering``, ``timings`` (seconds),
    #: ``negative_pivots`` (int, or None when the backend cannot count them; the eigenvalue engine reads it
    #: as the number of eigenvalues below the shift), ``inertia`` (``(positive, negative, zero)`` or None),
    #: ``perturbed_pivots`` (int), ``precision`` (``"fp64"`` or ``"fp32"``, the precision of the factor),
    #: ``arithmetic`` (the backend's own name for it, e.g. ``"fp64emu53"``) and ``escalated_from`` (set when the
    #: backend itself moved to a higher precision; ``SolveResult.fallback_from`` is for a change of backend).
    stats: dict[str, Any]

    def solve(self, b: np.ndarray) -> np.ndarray: ...

    def free(self) -> None:
        """Release memory (GPU memory in particular). Safe to call twice."""


@runtime_checkable
class LinearSolver(Protocol):
    """A solver may also have ``close()`` when it owns a worker process or GPU memory; use ``close_solver``."""

    name: str

    def factorize(self, A: sp.spmatrix, *, symmetric: bool = True, positive_definite: bool = True) -> Factorization: ...


@dataclass
class SolveResult:
    x: np.ndarray  # float64, same shape as b
    residual: float  # max over right-hand sides of ||b - A x|| / ||b||, in float64
    backend: str  # e.g. "cudss", "mumps"
    precision: str  # e.g. "fp64", "fp32-factor+fp64-pcg"
    iterations: int = 0  # refinement or Krylov iterations (0 for a plain direct solve)
    converged: bool = True
    fallback_from: str | None = None  # set when the first choice failed and another backend finished the job
    timings: dict[str, float] = field(default_factory=dict)  # seconds: analyse, factor, solve, total
    notes: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    backward_error: float | None = None  # normwise, max over right-hand sides; for reporting; None if not measured
    componentwise_backward_error: float | None = None  # decides acceptance together with ``residual``


def get_solver(name: str, **options: Any) -> LinearSolver:
    """Create a solver by name. ``options`` go to its constructor (e.g. ``threads=16``, ``device=1``)."""
    if name not in SOLVER_FACTORIES:
        raise InputError(f"unknown linear solver '{name}'", hint=f"choices: {', '.join(sorted(SOLVER_FACTORIES))}")
    module_name, attr = SOLVER_FACTORIES[name].split(":")
    return getattr(importlib.import_module(module_name), attr)(**options)


def installed_version(package: str) -> str:
    """The version of an installed package (its distribution name, as in pyproject.toml), or "unknown"."""
    from importlib import metadata

    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "unknown"


def private_name_error(package: str, written_for: str, missing: str, *, used_by: str, hint: str) -> ToolMissingError:
    """The error for a private name of a third-party package that the installed package does not have.

    Two spots in the solvers call a name that is not part of a package's public interface, because the package
    offers no public call for the same thing: pyamg's multigrid cycle (``fea.solvers.cpu``) and nvmath's search
    for the cuDSS threading layer (``fea.solvers.gpu._cudss``). Each works with the version pinned in
    pyproject.toml. Another version may not have the name; this error then names the package, the version that is
    installed and the version the code was written for (also in ``details``), where an ``AttributeError`` inside a
    solve would say none of them. AMG cannot run without its cycle and refuses with it; cuDSS runs without the
    threading layer, so there its words are a warning. Returned, not raised: the caller raises it.
    """
    installed = installed_version(package)
    return ToolMissingError(
        f"{package} {installed} is installed, but {used_by} was written for {package} {written_for} and calls a "
        f"private name of it that the installed package does not have: {missing}",
        hint=hint,
        details={"package": package, "installed": installed, "written_for": written_for, "missing": missing},
    )


def _safe_magnitude(top: float) -> bool:
    return top == 0.0 or NORM_SAFE_LOW <= top <= NORM_SAFE_HIGH


def vector_norm(v: Any) -> float:
    """Euclidean norm of a NumPy or CuPy vector that neither underflows nor overflows.

    ``np.linalg.norm`` squares the entries, so a vector of entries around 1e-200 has norm 0 and one around
    1e200 has norm inf. Such a vector is scaled by its largest entry first; inside ``NORM_SAFE_LOW`` ..
    ``NORM_SAFE_HIGH`` the value is NumPy's, bit for bit. NaN or inf in the vector gives NaN or inf.
    """
    top = float(abs(v).max()) if v.size else 0.0
    if not math.isfinite(top):
        return top
    if _safe_magnitude(top):
        return float(np.linalg.norm(v))
    return top * float(np.linalg.norm(v / top))


def read_numbers(*results: Any) -> list[list[float]]:
    """Small float64 results (numbers or vectors, NumPy or CuPy) as lists of floats.

    Those on a GPU come over in one transfer. Every transfer waits for the card, about 4 ms each while another
    program uses it, so a dozen results read one by one cost more than computing them.
    """
    if all(isinstance(v, np.ndarray | np.generic | float) for v in results):
        return [np.ravel(v).tolist() for v in results]
    import cupy as cp

    flat = [v.reshape(-1) for v in results]
    numbers, out, start = cp.concatenate(flat).tolist(), [], 0
    for v in flat:
        out.append(numbers[start:start + v.size])
        start += v.size
    return out


def largest(values: Iterable[float]) -> float:
    """The largest of some error measures, 0 for none; inf when one is NaN, which ``max`` can pass over."""
    return float(max((math.inf if math.isnan(v) else v for v in values), default=0.0))


def column_tops(M: Any) -> Any:
    """The largest magnitude in each column of a block; over the last axis, which CuPy reduces much faster."""
    return abs(M.T).max(axis=1)


def plain_norms(M: Any) -> Any:
    """Euclidean norm of each column as NumPy and CuPy compute it (see ``safe_norms`` for the exceptions)."""
    with np.errstate(over="ignore", under="ignore"):
        # CuPy reduces the last axis up to thirty times faster than the first
        return np.linalg.norm(M, axis=0) if isinstance(M, np.ndarray) else np.linalg.norm(M.T, axis=1)


def safe_norms(M: Any, tops: list[float], norms: list[float]) -> list[float]:
    """``plain_norms`` of a block, with ``vector_norm`` for the columns whose ``column_tops`` ask for scaling."""
    return [norm if _safe_magnitude(top) else vector_norm(M[:, k]) for k, (top, norm) in enumerate(zip(tops, norms, strict=True))]


def column_norms(M: Any) -> list[float]:
    """``vector_norm`` of each column of a block of shape (n, k), with one pass over the block for the
    columns that need no scaling."""
    if M.shape[1] == 0:
        return []
    return safe_norms(M, *read_numbers(column_tops(M), plain_norms(M)))


def normwise_ratio(rmax: float, norm_A: float, xmax: float, bmax: float) -> float:
    """``rmax / (norm_A * xmax + bmax)``, the normwise backward error of one right-hand side from its four
    infinity norms; ``rmax`` itself when the denominator is zero.

    The product and the sum overflow for entries near the top of the float64 range (``norm_A`` = 1e308 with
    ``xmax`` = 1), and an overflowed denominator would read as a perfect answer: the ratio is then taken on
    scaled values. A NaN or inf among the four gives inf, never a small number.
    """
    if not all(math.isfinite(v) for v in (rmax, norm_A, xmax, bmax)):
        return math.inf
    den = norm_A * xmax + bmax
    if math.isfinite(den):
        return rmax / (den if den > 0 else 1.0)
    ea, ex = math.frexp(norm_A)[1], math.frexp(xmax)[1]
    shift = max(ea + ex, math.frexp(bmax)[1])
    den = math.ldexp(norm_A, -ea) * math.ldexp(xmax, -ex) * math.ldexp(1.0, ea + ex - shift) + math.ldexp(bmax, -shift)
    return math.ldexp(rmax, -shift) / den


def residual_ratio(r_norms: Iterable[float], b_norms: Iterable[float]) -> float:
    """The largest ``||r_k|| / ||b_k||``, with ``||r_k||`` itself for a zero right-hand side; inf when one of
    them cannot be evaluated, so that a good column never hides it."""
    return largest(rk / (bk if bk > 0 else 1.0) for rk, bk in zip(r_norms, b_norms, strict=True))


def _columns(v: Any, n: int) -> Any:
    return v.reshape(n, -1)


def relative_residual(A: Any, x: Any, b: Any, *, residual: Any = None) -> float:
    """max_k ||b_k - A x_k|| / ||b_k|| in float64 (the absolute residual for a zero right-hand side).

    ``x`` and ``b`` have shape (n,) or (n, k) and are NumPy arrays, or CuPy arrays next to a CuPy matrix.
    Right-hand sides of any magnitude are measured as they are: one around 1e-200 is not taken for zero
    (see ``vector_norm``). A block without columns gives 0, a residual that cannot be evaluated inf.
    ``residual`` is ``b - A @ x`` when the caller has it already, so the product is not repeated.
    """
    n = b.shape[0]
    r = b - A @ x if residual is None else residual
    return residual_ratio(column_norms(_columns(r, n)), column_norms(_columns(b, n)))


def backward_error(A: Any, x: Any, b: Any, *, residual: Any = None, norm_A: float | None = None) -> float:
    """max_k ||b_k - A x_k|| / (||A|| ||x_k|| + ||b_k||) in float64 with infinity norms: the size of the
    smallest relative change to A and b that makes x exact. About 1e-16 for a correct double-precision solve.

    Entries near the top of the float64 range do not overflow into a ratio of zero (see ``normwise_ratio``);
    a residual that cannot be evaluated gives inf. A block without columns gives 0. ``residual`` is
    ``b - A @ x`` and ``norm_A`` the infinity norm of A when the caller has them already.
    """
    n = b.shape[0]
    r = _columns(b - A @ x if residual is None else residual, n)
    if r.shape[1] == 0:
        return 0.0
    if norm_A is None:
        norm_A = float(abs(A).sum(axis=1).max()) if A.nnz else 0.0
    r_max, x_max, b_max = read_numbers(*(column_tops(v) for v in (r, _columns(x, n), _columns(b, n))))
    return largest(normwise_ratio(rk, norm_A, xk, bk) for rk, xk, bk in zip(r_max, x_max, b_max, strict=True))


def close_solver(solver: Any) -> None:
    """Release what a solver owns (worker process, GPU memory) if it has a ``close`` method."""
    close = getattr(solver, "close", None)
    if callable(close):
        close()
