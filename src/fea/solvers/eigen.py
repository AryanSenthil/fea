"""Eigenvalue engine for modal and buckling studies: ARPACK (SciPy ``eigsh``) on a contract factorization.

Modal: ``K phi = omega^2 M phi``. Shift-invert Lanczos on ``OP = (K - sigma M)^-1 M`` in the M inner
product (ARPACK mode 3), the scheme CalculiX uses for ``*FREQUENCY``.

Buckling: ``(K + lambda K_g) phi = 0`` with ``K_g`` the geometric stiffness of the reference load (see
``fea.fem.geometric`` for its sign). ``K_g`` is indefinite, so it cannot be the inner product and
ARPACK's plain shift-invert and Cayley modes (which need a semidefinite ``M``) do not apply. Two
transformations with the K inner product remain, and both are here:

* default, no shift: ``(-K_g) phi = mu K phi`` with ``mu = 1 / lambda`` (ARPACK mode 2, ``OP = K^-1 (-K_g)``).
  The largest ``mu`` are the smallest positive load factors. It needs only ``K^-1``, so the static
  factorization is reused, K stays positive definite (any solver, including a single-precision factor),
  and no guess of the load factor is needed. Positive and negative factors sit at opposite ends of the
  ``mu`` spectrum, so each set is found on its own.
* ``sigma`` given: ARPACK's buckling mode (mode 4), ``OP = (K + sigma K_g)^-1 K``, ``nu = lambda / (lambda - sigma)``.
  It converges faster when factors are tightly spaced or when negative factors are much smaller in
  size than the positive ones, but costs a new, in general indefinite, factorization and silently
  skips positive factors below ``sigma``. The inertia of the factorization is used to say so when the
  solver reports it.

What is added around ARPACK:

* Float64 Rayleigh-Ritz on the converged vectors with the true K and M (or K_g). Eigenvalues then
  carry the square of the vector error, and every reported residual is measured in float64.
* An inexact factorization (``exact=False``, for example a float32 GPU factor) is wrapped in a float64
  flexible GMRES, so the operator ARPACK sees is accurate (see ``_Solve`` for the tolerance bound).
* Free-free and partly constrained models: the automatic shift is always slightly negative, zero-energy
  modes are recognised by their strain energy, deflated, and the flexible modes are recomputed.
* Determinism: a fixed start vector, a fixed seed for ARPACK's rare internal restarts, a stated sign
  convention, and an optional Sturm-sequence count that detects missed modes.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, LinearOperator, eigsh

from fea.core.errors import ConvergenceError, InputError, SolverError, ToolMissingError
from fea.solvers.base import Factorization, LinearSolver, get_solver

log = logging.getLogger(__name__)

__all__ = ["EigenResult", "ModeMatch", "buckling", "count_below", "mac", "match_modes", "modal"]

# ---------------------------------------------------------------------------------------------------
# Defaults. Every one is a suggestion for the owner to review.
# ---------------------------------------------------------------------------------------------------

#: Solvers tried in order when the caller names none.
DEFAULT_SOLVERS: tuple[str, ...] = ("mumps", "superlu")
#: ARPACK tolerance: a Ritz pair is accepted when its residual estimate is below ``tol * |nu|``.
DEFAULT_TOL = 1e-10
#: A mode counts as converged when its float64 relative residual is below this (or at the rounding floor).
RESIDUAL_LIMIT = 1e-8
#: The residual may sit this many times above the estimated float64 rounding floor and still pass.
RESIDUAL_FLOOR_FACTOR = 10.0
#: One correction pass (a solve per mode) is spent when a residual is above the limit and more than this
#: many times above its rounding floor, so there is room left to improve it.
CORRECTION_FLOOR_FACTOR = 2.0
#: Lanczos basis size: ``max(NCV_FACTOR * k + 1, NCV_MIN)``.
NCV_FACTOR = 2
NCV_MIN = 20
#: Cap on ARPACK implicit restarts.
MAX_RESTARTS = 300
#: Automatic modal shift: ``sigma = -AUTO_SHIFT_FRACTION * trace(K) / trace(M)``.
AUTO_SHIFT_FRACTION = 1e-9
#: An inexact (single precision) factor cannot resolve a shift that small on a singular K: its rounding,
#: about 6e-8 * ||K||, swamps it. When the first inner solve with such a factor stalls or needs more
#: than one FGMRES cycle, the factor is rebuilt once on
#: ``K + INEXACT_SHIFT_FRACTION * trace(K) / trace(M) * M`` and used as the preconditioner of the true,
#: weakly shifted operator. The few modes this misrepresents cost about one inner GMRES step each.
INEXACT_SHIFT_FRACTION = 1e-5
#: A mode is a rigid-body (zero-energy) mode when ``|phi' K phi| <= RIGID_ENERGY_TOL * |phi|' |K| |phi|``.
#: Rounding alone leaves a true rigid mode at about 1e-17 (measured from 675 to 292k dofs, float64 and
#: float32 factors; the bound for 80 entries per row is about 1e-14). The lowest flexible mode of a slender,
#: finely meshed part comes down towards it like (thickness / length)^2 * (element size / length)^2:
#: 1.3e-8 for a 10:1 beam at 291k dofs, an estimated 2e-12 for a 200:1 strip with two elements through
#: the thickness. The default sits ten times above the rounding bound.
RIGID_ENERGY_TOL = 1e-13
#: Passes of "deflate the rigid modes found so far and look again" before giving up.
MAX_DEFLATION_PASSES = 8
#: Inner solve (inexact factor): relative residual target is ``max(INNER_TOL_FLOOR, INNER_TOL_FACTOR * tol)``.
INNER_TOL_FACTOR = 0.1
INNER_TOL_FLOOR = 1e-14
#: Inner solve: residuals below ``INNER_ROUNDING_FACTOR * eps * ||A||_inf * ||x||`` cannot be measured in float64.
INNER_ROUNDING_FACTOR = 4.0
#: Inner solve: Krylov vectors per FGMRES cycle, cap on factor solves per right-hand side, stagnation ratio.
INNER_RESTART = 20
INNER_MAX_ITER = 60
INNER_STAGNATION = 0.5
#: Sign convention: entries within this relative distance of the largest magnitude count as tied.
SIGN_TIE_RTOL = 1e-8
#: Sturm check: the count is taken at the middle of the highest gap wider than this (relative).
STURM_MIN_GAP = 1e-3
#: Buckling: ``mu = 1 / lambda`` below this fraction of the largest ``|mu|`` is treated as "no finite factor".
MU_ZERO_TOL = 1e-12
#: Buckling: K_g counts as having no compressive direction when its smallest eigenvalue is above
#: ``-COMPRESSION_TOL * ||K_g||_inf``. The search for positive factors is then cut to ``NO_COMPRESSION_RESTARTS``.
COMPRESSION_TOL = 1e-3
NO_COMPRESSION_RESTARTS = 20
#: ``match_modes``: neighbours closer than this (relative) form one subspace; values below
#: ``CLUSTER_ZERO * max|value|`` are all treated as zero.
CLUSTER_RTOL = 1e-3
CLUSTER_ZERO = 1e-9
#: Seed of the generator ARPACK draws from when it has to restart from a new vector.
RESTART_SEED = 20261221

_EPS = float(np.finfo(np.float64).eps)
_GOLDEN = 0.6180339887498949


# ---------------------------------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------------------------------


@dataclass(eq=False)
class EigenResult:
    """Eigenpairs of a modal or buckling problem, with the evidence that they are right."""

    kind: Literal["modal", "buckling"]
    #: modal: omega^2 in (rad/s)^2, ascending. buckling: load factors, nearest to zero first.
    eigenvalues: np.ndarray
    #: (n_dof, n_modes); column i belongs to ``eigenvalues[i]``.
    vectors: np.ndarray
    #: modal only: Hz, exactly 0.0 for rigid-body modes.
    frequencies: np.ndarray | None
    #: How the vectors are scaled and signed, in words.
    normalization: str
    #: Float64 relative residual per mode: ``||K phi - lambda M phi|| / (|lambda| ||M phi||)`` for modal (see
    #: ``_modal_quality`` for rigid modes), ``||K phi + lambda K_g phi|| / ||K phi||`` for buckling.
    residuals: np.ndarray
    #: Estimated float64 rounding floor of that residual; a residual near it cannot be improved.
    residual_floor: np.ndarray
    #: ARPACK converged and every residual is below the limit (or at its rounding floor).
    converged: bool
    #: Shift of the factorized matrix: K - sigma M (modal), K + sigma K_g (buckling, 0.0 = no shift).
    sigma: float
    #: Lanczos steps, one operator application each (SciPy's eigsh does not expose the restart count).
    iterations: int
    #: Solves with the factorization, including inner iterations for an inexact factor.
    factor_solves: int
    #: Inner FGMRES iterations (0 for an exact factor).
    inner_iterations: int = 0
    #: modal: True for zero-energy (rigid-body) modes.
    rigid: np.ndarray | None = None
    #: modal: number of rigid-body modes of the model (can exceed the number of modes returned).
    n_rigid: int = 0
    #: modal: (n_modes, n_dir) participation factors phi' M d for M-normalised phi.
    participation: np.ndarray | None = None
    #: modal: (n_modes, n_dir) effective mass in kg, and as a fraction of ``total_mass``.
    effective_mass: np.ndarray | None = None
    effective_mass_fraction: np.ndarray | None = None
    #: modal: (n_dir,) d' M d, the mass that moves in each direction.
    total_mass: np.ndarray | None = None
    #: modal with ``max_frequency``: True when a mode above the band was seen, so the band is complete.
    band_complete: bool | None = None
    #: Sturm-sequence check: shift, expected, counted, passed, note. None when not requested.
    sturm: dict[str, Any] | None = None
    #: buckling with ``n_negative``: the negative load factors, nearest to zero first.
    negative: EigenResult | None = None
    backend: str = ""
    precision: str = "fp64"
    timings: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def n_modes(self) -> int:
        return int(self.eigenvalues.size)

    @property
    def load_factors(self) -> np.ndarray:
        """Buckling load factors (the eigenvalues of a buckling result)."""
        if self.kind != "buckling":
            raise InputError("load_factors exist only on a buckling result", hint="use frequencies or eigenvalues")
        return self.eigenvalues

    def mode_meta(self, index: int) -> dict[str, Any]:
        """JSON-safe scalars of one mode, in the keys ``ResultStep.meta`` and the confidence card expect."""
        if not 0 <= index < self.n_modes:
            raise InputError(f"mode {index} is outside 0..{self.n_modes - 1}", hint="index a mode this result holds")
        meta: dict[str, Any] = {
            "residual": float(self.residuals[index]),
            "residual_floor": float(self.residual_floor[index]),
            "converged": bool(self.converged),
        }
        if self.kind == "modal":
            meta["generalized_mass"] = 1.0  # the vectors are mass-normalised
            meta["rigid"] = bool(self.rigid[index]) if self.rigid is not None else False
            if self.participation is not None and self.effective_mass is not None:
                meta["participation"] = [float(v) for v in self.participation[index]]
                meta["effective_mass"] = [float(v) for v in self.effective_mass[index]]
        return meta


@dataclass(eq=False)
class ModeMatch:
    """How two sets of modes line up. Repeated eigenvalues are compared as subspaces."""

    #: (index in a, index in b); inside a cluster the pairs follow the order of the eigenvalues.
    pairs: list[tuple[int, int]]
    #: Per pair: MAC of the two vectors for a single mode, or the smallest squared cosine between the
    #: two subspaces for a cluster (so one number covers every vector of the cluster).
    mac: np.ndarray
    #: Per pair: (value_b - value_a) / |value_a| (absolute difference when value_a is zero).
    value_error: np.ndarray
    #: Indices in a that were compared together.
    clusters: list[list[int]]
    unmatched_a: list[int]
    unmatched_b: list[int]


# ---------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------


def _csr(A: Any, name: str, n: int | None = None) -> sp.csr_matrix:
    """A square float64 CSR matrix, or an InputError that names the argument."""
    if not sp.issparse(A):
        raise InputError(f"{name} must be a SciPy sparse matrix", hint="pass CSR float64 with both triangles stored")
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise InputError(f"{name} must be square, got shape {A.shape}")
    if n is not None and A.shape[0] != n:
        raise InputError(f"{name} has {A.shape[0]} rows but K has {n}")
    A = sp.csr_matrix(A, dtype=np.float64)
    if not np.isfinite(A.data).all():
        raise InputError(f"{name} contains NaN or infinity")
    return A


def _abs(A: sp.csr_matrix) -> sp.csr_matrix:
    """|A| sharing the index arrays of A."""
    return sp.csr_matrix((np.abs(A.data), A.indices, A.indptr), shape=A.shape)


def _start_vector(n: int) -> np.ndarray:
    """The fixed start vector: the Weyl sequence frac(i * golden ratio) mapped to (-1, 1).

    It depends only on ``n``, has a component in every mode of a generic model, and involves no
    random generator, so it is the same on every machine and library version.
    """
    return 2.0 * np.modf(np.arange(1, n + 1, dtype=np.float64) * _GOLDEN)[0] - 1.0


def _ncv(k: int, n: int, ncv: int | None) -> int:
    return min(n, max(NCV_FACTOR * k + 1, NCV_MIN) if ncv is None else max(int(ncv), k + 2))


def _check_count(n_modes: int, n: int) -> None:
    if n_modes < 1:
        raise InputError(f"n_modes must be at least 1, got {n_modes}")
    if n_modes > n - 2:
        raise InputError(
            f"n_modes={n_modes} is too many for a model with {n} degrees of freedom",
            hint="Lanczos needs n_modes <= n_dof - 2; use scipy.linalg.eigh for a tiny dense problem",
        )


def _negative_count(fact: Factorization) -> int | None:
    """Number of negative pivots the factorization reports, or None when it does not say (or cannot be trusted)."""
    stats = getattr(fact, "stats", None) or {}
    if stats.get("perturbed_pivots"):
        return None  # static pivoting replaced pivots: the signs no longer count eigenvalues
    inertia = stats.get("inertia")
    if isinstance(inertia, dict):
        for key in ("negative", "n_negative", "neg"):
            if inertia.get(key) is not None:
                return int(inertia[key])
    elif inertia is not None and len(inertia) >= 2:
        return int(inertia[1])  # (positive, negative, zero)
    for key in ("n_negative", "negative_pivots", "n_negative_pivots", "num_negative_pivots"):
        if stats.get(key) is not None:
            return int(stats[key])
    return None


def _factorize(
    A: sp.csr_matrix, solver: str | LinearSolver | None, *, positive_definite: bool
) -> tuple[Factorization, Any, list[str]]:
    """Factorize with the named solver, an instance, or the first default that is available.

    Returns the factorization, the solver instance that made it, and notes.
    """
    notes: list[str] = []
    candidates: tuple[Any, ...] = DEFAULT_SOLVERS if solver is None else (solver,)
    last: Exception | None = None
    for candidate in candidates:
        try:
            instance = get_solver(candidate) if isinstance(candidate, str) else candidate
            try:
                return instance.factorize(A, symmetric=True, positive_definite=positive_definite), instance, notes
            except SolverError as exc:
                if not positive_definite:
                    raise
                # A positive definite matrix that a Cholesky-type factor rejects (rounding in a
                # single-precision factor of a nearly singular matrix does this): take the general path.
                notes.append(f"{_name(instance)}: positive definite factorization failed ({exc.message}); used the indefinite one")
                return instance.factorize(A, symmetric=True, positive_definite=False), instance, notes
        except (ImportError, ToolMissingError) as exc:
            if solver is not None:
                raise
            last = exc
            notes.append(f"solver '{candidate}' is not available ({exc})")
            log.info("eigen: solver %s not available: %s", candidate, exc)
    raise ToolMissingError(
        f"no linear solver is available (tried {', '.join(DEFAULT_SOLVERS)})",
        hint="pass solver=<name or LinearSolver instance>",
        details={"last_error": str(last)},
    )


def _name(solver: Any) -> str:
    return str(getattr(solver, "name", type(solver).__name__))


def _precision(fact: Factorization) -> str:
    """"fp64" for an exact factor; "<factor precision>-factor+fp64-fgmres" for an inexact one."""
    label = (getattr(fact, "stats", None) or {}).get("precision")
    if getattr(fact, "exact", True):
        return str(label or "fp64")
    return f"{label or 'inexact'}-factor+fp64-fgmres"


class _Solve:
    """``x = A^-1 b`` in float64 through a factorization of A.

    An exact factorization is applied once. An inexact one (``exact=False``) is used as the
    preconditioner of a float64 flexible GMRES on the true matrix: one preconditioned step first, then
    FGMRES cycles on the correction equation until

        ||b - A x|| <= inner_tol * ||b||  +  INNER_ROUNDING_FACTOR * eps * ||A||_inf * ||x||.

    How ``inner_tol`` is bounded. With residual ``r``, the computed ``y = A^-1 (M x + r)`` differs from
    ``OP x`` by ``A^-1 r``. In the M norm that is at most ``inner_tol * sqrt(cond(M)) * ||OP|| * ||x||``,
    so ARPACK works on an operator perturbed by that much, and a wanted Ritz value ``nu_i`` moves by at
    most ``inner_tol * sqrt(cond(M)) * nu_max / nu_i`` relative to itself. ARPACK's own acceptance test is
    ``tol * |nu_i|``, so ``inner_tol = INNER_TOL_FACTOR * tol`` (0.1 by default) keeps the solve error an
    order below the tolerance asked for. The mass condition number and the spread ``nu_max / nu_i`` (a
    few tens for the lowest modes) are not known in advance, so the bound is not relied on: the final
    Rayleigh-Ritz step uses the true matrices and squares the remaining vector error, every mode's
    residual is then measured in float64, and ``converged`` is False if one misses the limit.
    The second term is the rounding error of the residual itself; no float64 solve can go below it.
    GMRES rather than plain refinement, because a float32 factor of a stiffness matrix with condition
    number above about 1e7 no longer contracts, while GMRES only pays one step per badly resolved mode.
    """

    def __init__(self, A: sp.csr_matrix | None, fact: Factorization, inner_tol: float, rebuild: Any = None):
        self.A = A
        self.fact = fact
        self.exact = bool(getattr(fact, "exact", True))
        self.inner_tol = float(inner_tol)
        self.rebuild = None if self.exact else rebuild  # () -> a better preconditioner, used at most once
        self.rebuilt = False
        self.norm_inf = 0.0 if self.exact else float(np.abs(A).sum(axis=1).max())
        self.factor_solves = 0
        self.inner_iterations = 0
        self.stagnated = 0
        self.worst_residual = 0.0  # largest final ||b - A x|| / ||b|| over all inexact solves

    def _precond(self, b: np.ndarray) -> np.ndarray:
        self.factor_solves += 1
        return np.asarray(self.fact.solve(b), dtype=np.float64).reshape(b.shape)

    def __call__(self, b: np.ndarray) -> np.ndarray:
        b = np.asarray(b, dtype=np.float64)
        if self.exact:
            return self._precond(b)
        bnorm = float(np.linalg.norm(b))
        if bnorm == 0.0:
            return np.zeros_like(b)
        x, rnorm, used, reached = self._refine(b, bnorm)
        if self.rebuild is not None and (not reached or used > INNER_RESTART):
            self.fact.free()
            self.fact, self.rebuild, self.rebuilt = self.rebuild(), None, True
            x, rnorm, used, reached = self._refine(b, bnorm)
        self.stagnated += not reached
        self.worst_residual = max(self.worst_residual, rnorm / bnorm)
        return x

    def _target(self, bnorm: float, x: np.ndarray) -> float:
        return self.inner_tol * bnorm + INNER_ROUNDING_FACTOR * _EPS * self.norm_inf * float(np.linalg.norm(x))

    def _refine(self, b: np.ndarray, bnorm: float) -> tuple[np.ndarray, float, int, bool]:
        """Preconditioned step plus FGMRES cycles; returns x, ||b - A x||, factor solves used, target reached."""
        x = self._precond(b)
        r = b - self.A @ x
        rnorm = float(np.linalg.norm(r))
        used = 1
        while True:
            target = self._target(bnorm, x)
            if rnorm <= target:
                return x, rnorm, used, True
            if used >= INNER_MAX_ITER:
                return x, rnorm, used, False
            d, steps = _fgmres_cycle(self.A, self._precond, r, target, min(INNER_RESTART, INNER_MAX_ITER - used))
            used += steps
            self.inner_iterations += steps
            x_new = x + d
            r_new = b - self.A @ x_new
            new_norm = float(np.linalg.norm(r_new))
            if not np.isfinite(new_norm) or new_norm >= rnorm:
                return x, rnorm, used, False  # the correction did not help: keep the better iterate
            stalled = new_norm > INNER_STAGNATION * rnorm
            x, r, rnorm = x_new, r_new, new_norm
            if stalled:
                return x, rnorm, used, rnorm <= self._target(bnorm, x)


def _fgmres_cycle(A: sp.csr_matrix, precond: Any, r: np.ndarray, target: float, m: int) -> tuple[np.ndarray, int]:
    """One flexible GMRES cycle for ``A d = r`` from ``d = 0``; stops at an estimated residual <= target."""
    beta = float(np.linalg.norm(r))
    V = [r / beta]
    Z: list[np.ndarray] = []
    H = np.zeros((m + 1, m))
    cs = np.zeros(m)
    sn = np.zeros(m)
    g = np.zeros(m + 1)
    g[0] = beta
    steps = 0
    for j in range(m):
        z = precond(V[j])
        w = A @ z
        for i in range(j + 1):  # modified Gram-Schmidt
            H[i, j] = float(V[i] @ w)
            w -= H[i, j] * V[i]
        h_next = float(np.linalg.norm(w))
        H[j + 1, j] = h_next
        Z.append(z)
        for i in range(j):  # earlier Givens rotations
            upper = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
            H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
            H[i, j] = upper
        denom = math.hypot(H[j, j], H[j + 1, j])
        if denom == 0.0 or not math.isfinite(denom):
            break
        cs[j], sn[j] = H[j, j] / denom, H[j + 1, j] / denom
        H[j, j], H[j + 1, j] = denom, 0.0
        g[j + 1] = -sn[j] * g[j]
        g[j] = cs[j] * g[j]
        steps = j + 1
        if abs(g[j + 1]) <= target or h_next == 0.0:
            break
        V.append(w / h_next)
    if steps == 0:
        return np.zeros_like(r), max(len(Z), 1)
    y = sla.solve_triangular(H[:steps, :steps], g[:steps])
    d = np.zeros_like(r)
    for i in range(steps):
        d += y[i] * Z[i]
    return d, steps


def _lanczos(
    A: Any, k: int, *, M: Any = None, Minv: Any = None, OPinv: Any = None, sigma: float | None = None,
    mode: str = "normal", which: str, v0: np.ndarray, ncv: int, tol: float, max_restarts: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """SciPy ``eigsh`` with a fixed restart seed; returns what converged and whether all of it did."""
    try:
        values, vectors = eigsh(
            A, k=k, M=M, sigma=sigma, which=which, v0=v0, ncv=ncv, maxiter=max_restarts, tol=tol,
            Minv=Minv, OPinv=OPinv, mode=mode, rng=np.random.default_rng(RESTART_SEED),
        )
        return values, vectors, True
    except ArpackNoConvergence as exc:
        log.warning("eigen: ARPACK did not converge: %s", exc)
        return np.asarray(exc.eigenvalues), np.asarray(exc.eigenvectors).reshape(v0.size, -1), False
    except ArpackError as exc:
        raise SolverError(f"ARPACK failed: {exc}", hint="check that the shifted matrix is not singular") from exc


def _rayleigh_ritz(A: Any, B: sp.csr_matrix, X: np.ndarray, negate: bool = False):
    """Float64 Rayleigh-Ritz of the pencil (A, B) on span(X): values ascending, B-orthonormal vectors."""
    AX = A @ X
    if negate:
        AX = -AX
    BX = B @ X
    H = X.T @ AX
    G = X.T @ BX
    try:
        theta, C = sla.eigh(0.5 * (H + H.T), 0.5 * (G + G.T))
    except (sla.LinAlgError, ValueError) as exc:
        raise SolverError(f"Rayleigh-Ritz failed: the computed vectors are not independent ({exc})") from exc
    return theta, X @ C, AX @ C, BX @ C


def _worst(residuals: np.ndarray, floor: np.ndarray, limit: float) -> float:
    """Largest residual as a multiple of its gate ``max(limit, RESIDUAL_FLOOR_FACTOR * floor)``; <= 1 passes."""
    if residuals.size == 0:
        return 0.0
    return float(np.max(residuals / np.maximum(limit, RESIDUAL_FLOOR_FACTOR * floor)))


def _needs_correction(residuals: np.ndarray, floor: np.ndarray, limit: float) -> bool:
    """True when some residual is above ``limit`` and far enough above its rounding floor to be improved."""
    if residuals.size == 0:
        return False
    return bool(np.any(residuals > np.maximum(limit, CORRECTION_FLOOR_FACTOR * floor)))


def _orient(X: np.ndarray) -> np.ndarray:
    """Sign of each column: +1 or -1 so that its entry of largest magnitude becomes positive.

    Entries within ``SIGN_TIE_RTOL`` of the largest magnitude are ties (mirror-symmetric modes have
    them); the tie with the lowest dof index decides.
    """
    absX = np.abs(X)
    tied = absX >= (1.0 - SIGN_TIE_RTOL) * absX.max(axis=0)
    first = tied.argmax(axis=0)
    signs = np.sign(X[first, np.arange(X.shape[1])])
    signs[signs == 0] = 1.0
    return signs


def _sturm_shift(values: np.ndarray) -> tuple[float, int] | None:
    """A shift in the highest clear gap of ascending ``values`` and how many values lie below it."""
    for j in range(len(values) - 1, 0, -1):
        lo, hi = values[j - 1], values[j]
        if hi - lo > STURM_MIN_GAP * max(abs(lo), abs(hi)):
            return 0.5 * (lo + hi), j
    return None


def count_below(
    K: sp.spmatrix, B: sp.spmatrix, shift: float, solver: str | LinearSolver | None = None
) -> int | None:
    """Number of eigenvalues of ``K x = lambda B x`` below ``shift``, from the inertia of ``K - shift B``.

    Valid for positive definite B (modal: B = M). For buckling pass ``B = -K_g``: with K positive
    definite the count is the number of load factors between 0 and a positive ``shift``.
    Returns None when the solver does not report inertia.
    """
    K = _csr(K, "K")
    A = sp.csr_matrix(K - shift * _csr(B, "B", K.shape[0]))
    fact = _factorize(A, solver, positive_definite=False)[0]
    try:
        return _negative_count(fact)
    finally:
        fact.free()


def _sturm_check(
    K: sp.csr_matrix, B: sp.csr_matrix, values: np.ndarray, solver: Any, below_shift: int | None = 0
) -> dict[str, Any]:
    """Compare a Sturm-sequence count with the number of computed ``values`` below a shift in a gap."""
    pick = _sturm_shift(np.sort(values))
    if pick is None:
        return {"shift": None, "expected": None, "counted": None, "passed": None,
                "note": "no clear gap between the computed eigenvalues to place the check in"}
    shift, n_found = pick
    if below_shift is None:
        return {"shift": shift, "expected": None, "counted": None, "passed": None,
                "note": "the main factorization reported no inertia, so the modes below its shift are not counted"}
    expected = n_found + below_shift
    counted = count_below(K, B, shift, solver)
    if counted is None:
        return {"shift": shift, "expected": expected, "counted": None, "passed": None,
                "note": "the solver does not report inertia"}
    note = "" if counted == expected else f"{counted - expected:+d} eigenvalues below the shift versus the modes found"
    return {"shift": shift, "expected": expected, "counted": counted, "passed": counted == expected, "note": note}


# ---------------------------------------------------------------------------------------------------
# Modal
# ---------------------------------------------------------------------------------------------------


def _directions(directions: Any, n: int, notes: list[str]) -> np.ndarray | None:
    """Rigid translation columns: the caller's, or the engine layout dof = 3 * node + component."""
    if directions is None:
        return None
    if isinstance(directions, str):
        if directions != "xyz":
            raise InputError(f"unknown directions '{directions}'", hint="use 'xyz', an (n_dof, n_dir) array, or None")
        if n % 3:
            notes.append("participation skipped: n_dof is not a multiple of 3, pass directions=(n_dof, n_dir)")
            return None
        D = np.zeros((n, 3))
        for d in range(3):
            D[d::3, d] = 1.0
        return D
    D = np.asarray(directions, dtype=np.float64)
    D = D.reshape(n, -1) if D.ndim == 1 else D
    if D.ndim != 2 or D.shape[0] != n:
        raise InputError(f"directions must have shape ({n}, n_dir), got {D.shape}")
    return D


def _modal_quality(
    theta: np.ndarray, X: np.ndarray, KX: np.ndarray, MX: np.ndarray, absK, absM, rigid_tol: float,
    fallback_scale: float, rigid: np.ndarray | None = None,
):
    """Rigid flags, relative residuals, their rounding floors and energy ratios for M-normalised Ritz pairs.

    Rigid: the strain energy ``phi' K phi`` is zero to within ``rigid_tol`` of the sum it would be
    without cancellation, ``|phi|' |K| |phi|``. The ratio is scale free, and it does not mistake a
    soft-mounted low-frequency mode for a rigid one unless float64 cannot tell them apart.
    Residual: ``||K phi - lambda M phi|| / (lambda_ref ||M phi||)`` with ``lambda_ref = |lambda|`` for
    a flexible mode (so it is ``||r|| / ||K phi||`` to first order) and the first flexible eigenvalue
    for a rigid mode, whose own eigenvalue is zero. Pass ``rigid`` to keep flags that are already known.
    """
    absX = np.abs(X)
    aKX = absK @ absX
    energy_scale = np.einsum("ij,ij->j", absX, aKX)
    ratio = np.abs(theta) / np.where(energy_scale > 0, energy_scale, 1.0)
    if rigid is None:
        rigid = ratio <= rigid_tol
    flexible = np.abs(theta[~rigid])
    scale = float(flexible.min()) if flexible.size else fallback_scale
    ref = np.where(rigid, scale, np.abs(theta))
    ref = np.where(ref > 0, ref, 1.0)
    denom = ref * np.linalg.norm(MX, axis=0)
    denom = np.where(denom > 0, denom, 1.0)
    residuals = np.linalg.norm(KX - MX * theta, axis=0) / denom
    floor = _EPS * np.linalg.norm(aKX + (absM @ absX) * np.abs(theta), axis=0) / denom
    return rigid, residuals, floor, ratio


def _canonical_rigid_rotation(X: np.ndarray) -> np.ndarray:
    """The rotation that takes M-orthonormal rigid modes to a basis that depends only on their span.

    Inside a zero-energy subspace every basis is as good as another and rounding picks one. Taking
    the eigenvectors of ``X' diag(w) X`` with fixed generic weights ``w`` makes the choice repeatable
    across solvers and precisions, to the accuracy of the subspace itself.
    """
    w = 1.0 + 0.5 * _start_vector(X.shape[0])
    return sla.eigh(X.T @ (X * w[:, None]))[1]


def _polish_rigid(R: np.ndarray, KR: np.ndarray, M: sp.csr_matrix, solve: _Solve) -> tuple[np.ndarray, np.ndarray]:
    """Remove flexible content from rigid modes found through an inexact operator: ``R <- R - A^-1 (K R)``.

    ``K R`` is exactly the flexible contamination seen through K. It has no rigid part, so the inner
    solve is well scaled and reaches its tolerance, and the contamination shrinks by ``|sigma| / lambda``.
    """
    R = R - np.column_stack([solve(KR[:, j]) for j in range(R.shape[1])])
    G = R.T @ (M @ R)
    R = R @ sla.inv(sla.cholesky(0.5 * (G + G.T), lower=False))
    return R, M @ R


def modal(
    K: sp.spmatrix,
    M: sp.spmatrix,
    n_modes: int,
    *,
    sigma: float | None = None,
    solver: str | LinearSolver | None = None,
    tol: float = DEFAULT_TOL,
    v0: np.ndarray | None = None,
    min_frequency: float | None = None,
    max_frequency: float | None = None,
    factorization: Factorization | None = None,
    directions: np.ndarray | str | None = "xyz",
    rigid_tol: float = RIGID_ENERGY_TOL,
    residual_limit: float = RESIDUAL_LIMIT,
    inner_tol: float | None = None,
    ncv: int | None = None,
    max_restarts: int = MAX_RESTARTS,
    sturm_check: bool = False,
) -> EigenResult:
    """Natural frequencies and mode shapes of ``K phi = omega^2 M phi`` by shift-invert Lanczos.

    Which modes: by default the ``n_modes`` lowest, rigid-body modes included and flagged. With
    ``min_frequency`` [Hz] the lowest modes at or above it. With an explicit ``sigma`` [(rad/s)^2] the
    modes nearest to it on both sides (so ``sigma <= 0`` is again "the lowest"). ``max_frequency``
    [Hz] drops modes above it. ``solver`` is a name, a ``LinearSolver``, or None (MUMPS, then
    SuperLU). ``factorization`` is a ready factorization of ``K - sigma M`` (``sigma`` must be given;
    0.0 reuses the static factor of a supported model); the caller keeps ownership of it.
    ``directions`` is ``"xyz"`` for the engine layout dof = 3 * node + component over all nodes, an
    ``(n_dof, n_dir)`` array of rigid translations when dofs were eliminated, or None.

    Vectors are mass-normalised (``phi' M phi = 1``) and signed so that the entry of largest magnitude
    is positive (lowest dof index on a tie). Rigid-body modes come first with frequency 0.0, in a basis
    fixed by ``_canonical_rigid_rotation``.
    """
    t_start = time.perf_counter()
    K = _csr(K, "K")
    n = K.shape[0]
    M = _csr(M, "M", n)
    _check_count(n_modes, n)
    notes: list[str] = []
    D = _directions(directions, n, notes)

    trace_m = float(M.diagonal().sum())
    if trace_m <= 0:
        raise InputError("the mass matrix has no positive diagonal", hint="check the density of every material")
    lower = (2.0 * math.pi * min_frequency) ** 2 if min_frequency else None
    upper = (2.0 * math.pi * max_frequency) ** 2 if max_frequency is not None else None
    if upper is not None and lower is not None and upper <= lower:
        raise InputError("max_frequency must be above min_frequency")
    if factorization is not None and sigma is None:
        raise InputError("a ready factorization needs the sigma it was built with", hint="pass sigma=0.0 for a factor of K")
    scale = float(K.diagonal().sum()) / trace_m
    automatic = sigma is None and lower is None
    if sigma is not None:
        shift, which = float(sigma), "LM"
    elif lower is not None:
        shift, which = lower, "LA"
    else:
        shift, which = -AUTO_SHIFT_FRACTION * scale, "LA"
    lowest = shift <= 0.0 and lower is None

    t0 = time.perf_counter()
    owned = factorization is None
    needs_matrix = owned or not getattr(factorization, "exact", True)
    A = (sp.csr_matrix(K - shift * M) if shift != 0.0 else K) if needs_matrix else None
    rebuild = None
    if owned:
        fact, instance, fnotes = _factorize(A, solver, positive_definite=shift <= 0.0)
        backend = _name(instance)
        notes += fnotes
        if automatic:
            def rebuild() -> Factorization:
                notes.append(f"{backend}: the inexact factor could not resolve the small shift and was rebuilt "
                             f"on K + {INEXACT_SHIFT_FRACTION:g} * trace(K)/trace(M) * M")
                return _factorize(sp.csr_matrix(K + INEXACT_SHIFT_FRACTION * scale * M), instance, positive_definite=True)[0]
    else:
        fact = factorization
        backend = str((getattr(fact, "stats", None) or {}).get("backend", type(fact).__name__))
    t_factor = time.perf_counter() - t0
    solve = _Solve(A, fact, max(INNER_TOL_FLOOR, INNER_TOL_FACTOR * tol) if inner_tol is None else inner_tol, rebuild)
    try:
        start = _start_vector(n) if v0 is None else np.asarray(v0, dtype=np.float64).reshape(n)
        steps = 0

        def run(k: int, R: np.ndarray | None, MR: np.ndarray | None) -> tuple[np.ndarray, bool]:
            """One ARPACK run; R holds rigid modes to deflate (M-orthonormal), MR = M R."""
            nonlocal steps

            def op(b: np.ndarray) -> np.ndarray:
                # Scaled by trace(K)/trace(M) so the wanted Ritz values are of order one or larger:
                # ARPACK's acceptance test turns absolute (and loose) for |nu| below eps^(2/3) = 3.7e-11,
                # which the raw nu = 1 / (lambda - sigma) of a small stiff part would be.
                nonlocal steps
                steps += 1
                if R is None:
                    return scale * solve(b)
                y = solve(b - MR @ (R.T @ b))
                return scale * (y - R @ (MR.T @ y))

            x0 = start if R is None else start - R @ (MR.T @ start)
            _, vecs, ok = _lanczos(
                K, k, M=M, OPinv=LinearOperator((n, n), matvec=op, dtype=np.float64), sigma=shift, which=which,
                v0=x0, ncv=_ncv(k, n, ncv), tol=tol, max_restarts=max_restarts,
            )
            return vecs, ok

        t0 = time.perf_counter()
        absK, absM = _abs(K), _abs(M)
        X, arpack_ok = run(n_modes, None, None)
        if X.shape[1] == 0:
            raise ConvergenceError(
                "ARPACK converged no mode", hint="raise max_restarts or ncv, or move sigma away from an eigenvalue",
                details={"lanczos_steps": steps, "sigma": shift},
            )
        theta, X, KX, MX = _rayleigh_ritz(K, M, X)
        rigid, residuals, floor, ratio = _modal_quality(theta, X, KX, MX, absK, absM, rigid_tol, abs(shift))
        n_rigid = int(rigid.sum())
        passes = 0
        while lowest and n_rigid and max(n_modes - n_rigid, 1) <= n - n_rigid - 2:
            # Rigid modes dominate the shifted operator by |lambda_flexible / sigma| and cost the flexible
            # modes that many digits. Deflate them and solve again for the rest; if the run turns up
            # another zero-energy mode the set was not complete yet, so repeat.
            if passes == MAX_DEFLATION_PASSES:
                notes.append(f"the rigid-body count may be incomplete after {passes} deflation passes")
                break
            passes += 1
            R, MR = X[:, rigid], MX[:, rigid]
            if not solve.exact:
                R, MR = _polish_rigid(R, KX[:, rigid], M, solve)
            Xf, arpack_ok = run(max(n_modes - n_rigid, 1), R, MR)
            theta, X, KX, MX = _rayleigh_ritz(K, M, np.hstack([R, Xf]))
            rigid, residuals, floor, ratio = _modal_quality(theta, X, KX, MX, absK, absM, rigid_tol, abs(shift))
            if int(rigid.sum()) == n_rigid:
                break
            n_rigid = int(rigid.sum())

        polished = False
        if _needs_correction(residuals, floor, residual_limit) and not rigid.all():
            # ARPACK controls the residual in the norm of the shifted inverse, which lets high-frequency
            # error through. One correction X <- X - (K - sigma M)^-1 (K X - M X theta) removes it.
            R, MR, flex = X[:, rigid], MX[:, rigid], np.flatnonzero(~rigid)
            defect = KX[:, flex] - MX[:, flex] * theta[flex]
            defect -= MR @ (R.T @ defect)
            correction = np.column_stack([solve(defect[:, j]) for j in range(flex.size)])
            correction -= R @ (MR.T @ correction)
            trial = _rayleigh_ritz(K, M, np.hstack([R, X[:, flex] - correction]))
            quality = _modal_quality(*trial, absK, absM, rigid_tol, abs(shift))
            if int(quality[0].sum()) == n_rigid and _worst(quality[1], quality[2], residual_limit) < _worst(residuals, floor, residual_limit):
                (theta, X, KX, MX), (rigid, residuals, floor, ratio), polished = trial, quality, True

        # Order: rigid modes first, then ascending eigenvalue. Fix the basis of the rigid block.
        order = np.argsort(np.where(rigid, -np.inf, theta), kind="stable")
        theta, X, KX, MX, rigid = theta[order], X[:, order], KX[:, order], MX[:, order], rigid[order]
        if n_rigid > 1:
            Q = _canonical_rigid_rotation(X[:, :n_rigid])
            theta[:n_rigid] = (Q**2).T @ theta[:n_rigid]
            for block in (X, KX, MX):
                block[:, :n_rigid] = block[:, :n_rigid] @ Q
        rigid, residuals, floor, ratio = _modal_quality(theta, X, KX, MX, absK, absM, rigid_tol, abs(shift), rigid)
        del absK, absM, KX
        t_lanczos = time.perf_counter() - t0
        if not rigid.all() and float(theta[~rigid].min()) < 0.0:
            notes.append("a flexible mode has a negative eigenvalue: K is not positive semidefinite")
        keep = np.ones(theta.size, dtype=bool)
        band_complete = None
        if lower is not None:
            keep &= rigid | (theta >= lower * (1.0 - 1e-12))
        if upper is not None:
            band_complete = bool((theta > upper).any())
            keep &= theta <= upper
        keep &= np.cumsum(keep) <= n_modes
        theta, X, MX, rigid = theta[keep], X[:, keep], MX[:, keep], rigid[keep]
        residuals, floor, ratio = residuals[keep], floor[keep], ratio[keep]

        signs = _orient(X)
        X *= signs
        MX *= signs
        frequencies = np.where(rigid, 0.0, np.sqrt(np.maximum(theta, 0.0)) / (2.0 * math.pi))
        converged = bool(arpack_ok and theta.size and _worst(residuals, floor, residual_limit) <= 1.0)
        if not arpack_ok:
            notes.append("ARPACK stopped at the restart limit before every mode converged")
        if solve.stagnated:
            notes.append(f"{solve.stagnated} inner solves stopped short of the inner tolerance")

        result = EigenResult(
            kind="modal", eigenvalues=theta, vectors=X, frequencies=frequencies,
            normalization="mass-normalised (phi' M phi = 1); entry of largest magnitude positive",
            residuals=residuals, residual_floor=floor, converged=converged, sigma=shift, iterations=steps,
            factor_solves=solve.factor_solves, inner_iterations=solve.inner_iterations, rigid=rigid, n_rigid=n_rigid,
            band_complete=band_complete, backend=backend, precision=_precision(solve.fact), notes=notes,
            stats={"which": which, "deflation_passes": passes, "energy_ratio": ratio, "inner_tol": solve.inner_tol,
                   "inner_worst_residual": solve.worst_residual, "preconditioner_rebuilt": solve.rebuilt, "polished": polished,
                   "factor": dict(getattr(solve.fact, "stats", None) or {})},
        )
        if D is not None:
            MD = M @ D
            result.participation = X.T @ MD
            result.total_mass = np.einsum("ij,ij->j", D, MD)
            result.effective_mass = result.participation**2
            result.effective_mass_fraction = result.effective_mass / np.where(result.total_mass > 0, result.total_mass, 1.0)
        t0 = time.perf_counter()
        if sturm_check:
            below = 0 if shift <= 0.0 else _negative_count(solve.fact)
            result.sturm = _sturm_check(K, M, theta[theta > shift] if shift > 0.0 else theta, solver, below)
            if result.sturm["passed"] is False:
                result.converged = False
                notes.append(f"Sturm check failed: {result.sturm['note']}")
        result.timings = {"factor": t_factor, "lanczos": t_lanczos, "sturm": time.perf_counter() - t0,
                          "total": time.perf_counter() - t_start}
        return result
    finally:
        if owned:
            solve.fact.free()


# ---------------------------------------------------------------------------------------------------
# Buckling
# ---------------------------------------------------------------------------------------------------


def _has_compression(K_g: sp.csr_matrix, start: np.ndarray) -> bool | None:
    """True when K_g has a clearly negative eigenvalue, False when it has none, None when undecided.

    A few Lanczos restarts on ``K_g / ||K_g||_inf + I`` (matrix products only, no solves). A load case
    in pure tension has a positive semidefinite K_g and no positive buckling factor at all; without
    this test ARPACK would spend every restart on the cluster of 1/lambda at zero.
    """
    n = K_g.shape[0]
    norm = float(np.abs(K_g).sum(axis=1).max())
    if norm == 0.0:
        raise InputError("K_g is zero: the reference load case carries no stress", hint="check the prestress step")
    shifted = LinearOperator((n, n), matvec=lambda x: (K_g @ x) / norm + x, dtype=np.float64)
    try:
        value = eigsh(shifted, k=1, which="SA", tol=COMPRESSION_TOL, ncv=min(n, NCV_MIN), maxiter=10, v0=start,
                      return_eigenvectors=False, rng=np.random.default_rng(RESTART_SEED))
    except ArpackNoConvergence:
        return None
    return bool(value[0] < 1.0 - COMPRESSION_TOL)


def buckling(
    K: sp.spmatrix,
    K_g: sp.spmatrix,
    n_modes: int,
    *,
    sigma: float | None = None,
    solver: str | LinearSolver | None = None,
    tol: float = DEFAULT_TOL,
    v0: np.ndarray | None = None,
    n_negative: int = 0,
    factorization: Factorization | None = None,
    residual_limit: float = RESIDUAL_LIMIT,
    inner_tol: float | None = None,
    ncv: int | None = None,
    max_restarts: int = MAX_RESTARTS,
    sturm_check: bool = False,
) -> EigenResult:
    """Smallest positive load factors of ``(K + lambda K_g) phi = 0`` for a supported model (K positive definite).

    Without ``sigma`` the problem is solved as ``(-K_g) phi = (1/lambda) K phi`` and needs only
    ``K^-1``: pass the static ``factorization`` of K to reuse it. With ``sigma`` (a load factor
    below the first positive one) ARPACK's buckling mode is used on a factorization of
    ``K + sigma K_g``; factors below ``sigma`` are then not found, which the result notes when the
    solver reports inertia. Fewer than ``n_modes`` factors come back when the load case has fewer
    positive ones (pure tension has none). ``n_negative`` asks for that many negative factors
    (buckling under the reversed load); they are returned separately in ``result.negative``.

    Vectors are scaled so that the entry of largest magnitude is +1 (lowest dof index on a tie).
    """
    t_start = time.perf_counter()
    K = _csr(K, "K")
    n = K.shape[0]
    K_g = _csr(K_g, "K_g", n)
    _check_count(n_modes, n)
    if n_negative:
        _check_count(n_negative, n)
    if sigma is not None and sigma <= 0.0:
        raise InputError("sigma must be a positive load factor", hint="omit sigma, or ask for n_negative")
    if factorization is not None and sigma is not None:
        raise InputError("a ready factorization is of K itself; do not combine it with sigma")
    notes: list[str] = []
    shift = 0.0 if sigma is None else float(sigma)

    t0 = time.perf_counter()
    owned = factorization is None
    A = K if shift == 0.0 else sp.csr_matrix(K + shift * K_g)
    if owned:
        fact, instance, fnotes = _factorize(A, solver, positive_definite=shift == 0.0)
        backend = _name(instance)
        notes += fnotes
    else:
        fact = factorization
        backend = str((getattr(fact, "stats", None) or {}).get("backend", type(fact).__name__))
    t_factor = time.perf_counter() - t0
    try:
        solve = _Solve(A, fact, max(INNER_TOL_FLOOR, INNER_TOL_FACTOR * tol) if inner_tol is None else inner_tol)
        start = _start_vector(n) if v0 is None else np.asarray(v0, dtype=np.float64).reshape(n)
        steps = 0

        def op(b: np.ndarray) -> np.ndarray:
            nonlocal steps
            steps += 1
            return solve(b)

        op_inv = LinearOperator((n, n), matvec=op, dtype=np.float64)
        # -K_g scaled by ||K|| / ||K_g|| so that 1/lambda is of order one or larger whatever the size of
        # the reference load (ARPACK's acceptance test turns absolute below |mu| = 3.7e-11).
        unit = float(np.linalg.norm(K.data)) / max(float(np.linalg.norm(K_g.data)), np.finfo(np.float64).tiny)
        minus_kg = LinearOperator((n, n), matvec=lambda x: -unit * (K_g @ x), dtype=np.float64)
        absK, absG = _abs(K), _abs(K_g)
        compression = _has_compression(K_g, start)
        restarts = max_restarts if compression is not False else min(max_restarts, NO_COMPRESSION_RESTARTS)

        def run(k: int) -> tuple[np.ndarray, bool]:
            if shift == 0.0:
                _, vecs, ok = _lanczos(minus_kg, k, M=K, Minv=op_inv, which="LA", v0=start,
                                       ncv=_ncv(k, n, ncv), tol=tol, max_restarts=restarts)
            else:
                _, vecs, ok = _lanczos(K, k, OPinv=op_inv, sigma=shift, mode="buckling", which="LA", v0=start,
                                       ncv=_ncv(k, n, ncv), tol=tol, max_restarts=restarts)
            return vecs, ok

        def pairs(X: np.ndarray, wanted: int):
            """Float64 Rayleigh-Ritz, the positive load factors, K-normalised vectors, residuals and floors."""
            if X.shape[1] == 0:
                empty = np.zeros(0)
                return empty, X, X, X, empty, empty
            try:
                mu, X, GX, KX = _rayleigh_ritz(K_g, K, X, negate=True)  # (-K_g) x = mu K x, GX = -K_g X
            except SolverError as exc:
                raise SolverError(
                    "buckling: K is not positive definite on the computed vectors",
                    hint="buckling needs a supported model: constrain every rigid-body motion, as for the static step",
                    details={"cause": exc.message},
                ) from exc
            pick = np.flatnonzero(mu > MU_ZERO_TOL * float(np.abs(mu).max()))
            pick = pick[np.argsort(-mu[pick], kind="stable")][:wanted]
            lam = 1.0 / mu[pick]
            X, GX, KX = X[:, pick], GX[:, pick], KX[:, pick]
            absX = np.abs(X)
            denom = np.linalg.norm(KX, axis=0)
            denom = np.where(denom > 0, denom, 1.0)
            residuals = np.linalg.norm(KX - GX * lam, axis=0) / denom
            floor = _EPS * np.linalg.norm(absK @ absX + (absG @ absX) * np.abs(lam), axis=0) / denom
            return lam, X, GX, KX, residuals, floor

        def finish(X: np.ndarray, ok: bool, wanted: int) -> EigenResult:
            """Eigenpairs from the Lanczos vectors, one correction pass if a residual can be improved, scaling."""
            lam, X, GX, KX, residuals, floor = pairs(X, wanted)
            polished = False
            if _needs_correction(residuals, floor, residual_limit):
                # as in modal: remove the high-frequency error ARPACK's norm lets through
                defect = KX - GX * lam
                trial = pairs(X - np.column_stack([solve(defect[:, j]) for j in range(lam.size)]), wanted)
                if trial[0].size == lam.size and _worst(trial[4], trial[5], residual_limit) < _worst(residuals, floor, residual_limit):
                    (lam, X, GX, KX, residuals, floor), polished = trial, True
            peak = np.abs(X).max(axis=0)
            X = X * (_orient(X) / np.where(peak > 0, peak, 1.0))
            good = bool(ok and lam.size and _worst(residuals, floor, residual_limit) <= 1.0)
            return EigenResult(
                kind="buckling", eigenvalues=lam, vectors=X, frequencies=None,
                normalization="entry of largest magnitude is +1",
                residuals=residuals, residual_floor=floor, converged=good, sigma=shift, iterations=steps,
                factor_solves=solve.factor_solves, inner_iterations=solve.inner_iterations, backend=backend,
                precision=_precision(fact),
                stats={"transformation": "inverse (mu = 1/lambda, OP = K^-1 (-K_g))" if shift == 0.0
                       else "ARPACK buckling mode (OP = (K + sigma K_g)^-1 K)", "polished": polished,
                       "inner_tol": solve.inner_tol, "inner_worst_residual": solve.worst_residual,
                       "factor": dict(getattr(fact, "stats", None) or {})},
            )

        t0 = time.perf_counter()
        X, ok = run(n_modes)
        result = finish(X, ok, n_modes)
        t_lanczos = time.perf_counter() - t0
        if compression is False:
            notes.append("K_g has no compressive direction: the reference load does not buckle the model "
                         f"(search for positive factors cut to {restarts} restarts)")
        elif not ok:
            notes.append("ARPACK stopped at the restart limit before every mode converged")
        if result.n_modes < n_modes:
            notes.append(f"only {result.n_modes} positive load factors were found of {n_modes} asked for")
        below = _negative_count(fact) if shift > 0.0 else 0
        if below:
            result.converged = False
            notes.append(f"{below} positive load factors lie below sigma={shift:g} and were skipped; lower sigma")
        if solve.stagnated:
            notes.append(f"{solve.stagnated} inner solves stopped short of the inner tolerance")
        result.notes = notes
        t0 = time.perf_counter()
        if sturm_check:
            result.sturm = _sturm_check(K, sp.csr_matrix(-K_g), result.eigenvalues, solver, 0)
            if result.sturm["passed"] is False:
                result.converged = False
                notes.append(f"Sturm check failed: {result.sturm['note']}")
        t_sturm = time.perf_counter() - t0
    finally:
        if owned:
            fact.free()

    if n_negative:
        # Negative factors of (K, K_g) are the positive factors of (K, -K_g) with the sign flipped.
        flipped = buckling(
            K, sp.csr_matrix(-K_g), n_negative, sigma=sigma, solver=solver, tol=tol, v0=v0,
            factorization=factorization, residual_limit=residual_limit, inner_tol=inner_tol, ncv=ncv,
            max_restarts=max_restarts,
        )
        flipped.eigenvalues = -flipped.eigenvalues
        flipped.sigma = -flipped.sigma if flipped.sigma else 0.0
        result.negative = flipped
    result.timings = {"factor": t_factor, "lanczos": t_lanczos, "sturm": t_sturm, "total": time.perf_counter() - t_start}
    return result


# ---------------------------------------------------------------------------------------------------
# Comparing mode sets
# ---------------------------------------------------------------------------------------------------


def _weighted(phi: np.ndarray, M: Any) -> np.ndarray:
    return phi if M is None else M @ phi


def mac(phi_a: np.ndarray, phi_b: np.ndarray, M: sp.spmatrix | None = None) -> np.ndarray:
    """Modal assurance criterion: ``MAC[i, j] = (a_i' M b_j)^2 / ((a_i' M a_i) (b_j' M b_j))``; M=None is the identity."""
    a = np.asarray(phi_a, dtype=np.float64)
    b = np.asarray(phi_b, dtype=np.float64)
    a = a.reshape(-1, 1) if a.ndim == 1 else a
    b = b.reshape(-1, 1) if b.ndim == 1 else b
    if a.shape[0] != b.shape[0]:
        raise InputError(f"mode sets have different lengths: {a.shape[0]} and {b.shape[0]}")
    Ma, Mb = _weighted(a, M), _weighted(b, M)
    cross = a.T @ Mb
    na = np.einsum("ij,ij->j", a, Ma)
    nb = np.einsum("ij,ij->j", b, Mb)
    return cross**2 / np.outer(np.where(na > 0, na, 1.0), np.where(nb > 0, nb, 1.0))


def _orthonormal(S: np.ndarray, M: Any) -> np.ndarray:
    """An M-orthonormal basis of span(S)."""
    G = S.T @ _weighted(S, M)
    return S @ sla.inv(sla.cholesky(0.5 * (G + G.T), lower=False))


def match_modes(
    values_a: np.ndarray,
    vectors_a: np.ndarray,
    values_b: np.ndarray,
    vectors_b: np.ndarray,
    M: sp.spmatrix | None = None,
    *,
    cluster_rtol: float = CLUSTER_RTOL,
) -> ModeMatch:
    """Pair the modes of set b with those of set a, comparing repeated eigenvalues as subspaces.

    Neighbouring eigenvalues of a closer than ``cluster_rtol`` form a cluster (all values near zero
    form one). Each cluster takes the modes of b that lie most inside its subspace; the reported MAC
    is the smallest squared cosine of the principal angles between the two subspaces, which for a
    single mode is the ordinary MAC. A rotation inside a repeated pair therefore still scores 1.
    """
    va = np.asarray(values_a, dtype=np.float64).ravel()
    vb = np.asarray(values_b, dtype=np.float64).ravel()
    A = np.asarray(vectors_a, dtype=np.float64).reshape(-1, va.size)
    B = np.asarray(vectors_b, dtype=np.float64).reshape(A.shape[0], vb.size)
    order = np.argsort(va, kind="stable")
    zero = CLUSTER_ZERO * float(np.abs(va).max()) if va.size else 0.0
    clusters: list[list[int]] = []
    for pos, i in enumerate(order):
        prev = order[pos - 1] if pos else None
        near = prev is not None and abs(va[i] - va[prev]) <= cluster_rtol * max(abs(va[i]), abs(va[prev])) + zero
        if near:
            clusters[-1].append(int(i))
        else:
            clusters.append([int(i)])

    MB = _weighted(B, M)
    norm_b = np.einsum("ij,ij->j", B, MB)
    norm_b = np.where(norm_b > 0, norm_b, 1.0)
    free_b = np.ones(vb.size, dtype=bool)
    pairs: list[tuple[int, int]] = []
    macs: list[float] = []
    errors: list[float] = []
    unmatched_a: list[int] = []
    for cluster in clusters:
        QA = _orthonormal(A[:, cluster], M)
        inside = np.einsum("ij,ij->j", QA.T @ MB, QA.T @ MB) / norm_b  # share of each b mode inside span(a cluster)
        inside[~free_b] = -1.0
        chosen = [int(j) for j in np.argsort(-inside, kind="stable")[: len(cluster)] if inside[j] >= 0.0]
        if len(chosen) < len(cluster):
            unmatched_a += cluster[len(chosen):]
        if not chosen:
            continue
        free_b[chosen] = False
        QB = _orthonormal(B[:, chosen], M)
        cosines = sla.svd(QA.T @ _weighted(QB, M), compute_uv=False)
        score = float(min(cosines.min(), 1.0) ** 2) if len(chosen) == len(cluster) else 0.0
        chosen.sort(key=lambda j: vb[j])
        for i, j in zip(cluster, chosen, strict=False):
            pairs.append((i, j))
            macs.append(score)
            errors.append(float((vb[j] - va[i]) / abs(va[i])) if abs(va[i]) > zero else float(vb[j] - va[i]))
    return ModeMatch(
        pairs=pairs, mac=np.asarray(macs), value_error=np.asarray(errors), clusters=clusters,
        unmatched_a=unmatched_a, unmatched_b=[int(j) for j in np.flatnonzero(free_b)],
    )
