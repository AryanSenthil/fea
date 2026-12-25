"""CPU linear solvers in the main environment: SciPy SuperLU (direct) and pyamg smoothed aggregation + CG.

SuperLU is the always-available last resort. It is single-threaded (SciPy's sequential SuperLU), so
it is slow beyond about 100k dofs. AMG-PCG needs the rigid-body near-null-space for elasticity
(``rigid_body_modes``); pyamg's setup and V-cycle are single-threaded too.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from pyamg import MultilevelSolver, smoothed_aggregation_solver

from fea.core.errors import ConvergenceError, InputError, NotSupportedError, SolverError
from fea.solvers.base import private_name_error
from fea.solvers.krylov import DEFAULT_BACKWARD_TOL, DEFAULT_GMRES_RESTART, KrylovInfo, gmres, pcg

log = logging.getLogger(__name__)

#: SuperLU column orderings. For SPD and symmetric matrices a symmetric permutation (minimum degree
#: on A^T + A, diagonal pivots, SymmetricMode) keeps the fill of a Cholesky-like factor.
SUPERLU_SYMMETRIC_ORDERING = "MMD_AT_PLUS_A"
SUPERLU_GENERAL_ORDERING = "COLAMD"
#: Diagonal pivot thresholds: 0 = always take the diagonal (SPD, no pivoting needed); a small value
#: prefers the diagonal for symmetric indefinite matrices; 1 = partial pivoting for nonsymmetric ones.
SUPERLU_SPD_PIVOT_THRESHOLD = 0.0
SUPERLU_SYMMETRIC_PIVOT_THRESHOLD = 0.01
SUPERLU_GENERAL_PIVOT_THRESHOLD = 1.0

#: AMG-PCG defaults (pyamg 5.4.1 smoothed aggregation). The coarse level is factored with SuperLU.
#: theta = 0.05 measured best on P2 elasticity: 29 -> 30 iterations to 1e-10 from 58k to 444k dofs
#: (theta = 0, pyamg's default: 39 -> 53, two levels only, because P2 stencils make huge aggregates).
AMG_DEFAULT_MAXITER = 500
AMG_DEFAULT_OPTIONS: dict[str, Any] = {
    "strength": ("symmetric", {"theta": 0.05}),
    "aggregate": "standard",
    "smooth": ("jacobi", {"omega": 4.0 / 3.0}),
    "presmoother": ("block_gauss_seidel", {"sweep": "symmetric", "iterations": 1}),
    "postsmoother": ("block_gauss_seidel", {"sweep": "symmetric", "iterations": 1}),
    "max_levels": 10,
    "max_coarse": 500,
    "coarse_solver": "splu",
}
AMG_OPTION_KEYS = frozenset(AMG_DEFAULT_OPTIONS) | {"improve_candidates", "diagonal_dominance"}
#: The pyamg version this module was written for (the pin in pyproject.toml). One private name of it is called:
#: the multigrid cycle, ``MultilevelSolver.__solve``, under the name Python stores it by. See ``_amg_cycle``.
PYAMG_WRITTEN_FOR = "5.4.1"
_AMG_CYCLE_NAME = "_MultilevelSolver__solve"


def rigid_body_modes(nodes: np.ndarray) -> np.ndarray:
    """The six rigid-body modes (3 translations, 3 rotations about the centroid) for dof = 3 * node + component."""
    nodes = np.asarray(nodes, dtype=np.float64)
    if nodes.ndim != 2 or nodes.shape[1] != 3:
        raise InputError(f"nodes must have shape (n, 3), got {nodes.shape}")
    x, y, z = (nodes - nodes.mean(axis=0)).T
    n = len(nodes)
    B = np.zeros((3 * n, 6))
    for c in range(3):
        B[c::3, c] = 1.0
    B[1::3, 3], B[2::3, 3] = -z, y  # rotation about x
    B[0::3, 4], B[2::3, 4] = z, -x  # rotation about y
    B[0::3, 5], B[1::3, 5] = -y, x  # rotation about z
    return B


def _whole_nodes(B: np.ndarray) -> bool:
    """True when every three consecutive rows of the rigid-body modes belong to one node.

    Sliding supports remove single components; 3x3 blocks would then straddle nodes. Columns must be
    ordered as in ``rigid_body_modes``. The rows of one node are ``T [I, S]`` with S skew-symmetric (T is
    the node's frame), so ``T^-1`` times the rotation columns must be skew.
    """
    if B.shape[1] not in (3, 6) or B.shape[0] % 3:
        return False
    blocks = B.reshape(-1, 3, B.shape[1])
    t = blocks[:, :, :3]
    if B.shape[1] == 3:
        return bool(np.allclose(t, np.eye(3)))
    if not np.all(np.abs(np.linalg.det(t)) > 0.5):
        return False
    s = np.linalg.solve(t, blocks[:, :, 3:])
    return bool(np.abs(s + s.transpose(0, 2, 1)).max() <= 1e-8 * max(float(np.abs(s).max()), 1e-300))


def _as_square_csr(A: Any) -> sp.csr_array:
    if not sp.issparse(A):
        raise InputError("the matrix must be a SciPy sparse matrix", hint=f"got {type(A).__name__}")
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise InputError(f"the matrix must be square, got shape {A.shape}")
    A = sp.csr_array(A, dtype=np.float64)
    if not np.all(np.isfinite(A.data)):
        raise InputError("the matrix contains NaN or inf")
    if not A.has_canonical_format:
        A = A.copy()  # the arrays may be the caller's
        A.sum_duplicates()
    return A


def _rhs(b: np.ndarray, n: int) -> np.ndarray:
    b = np.asarray(b, dtype=np.float64)
    if b.ndim not in (1, 2) or b.shape[0] != n:
        raise InputError(f"right-hand side must have shape ({n},) or ({n}, k), got {b.shape}")
    return b


# ------------------------------------------------------------------------------------------- SuperLU


class SuperLUFactorization:
    """A SuperLU factor of D A D (D = Jacobi scaling, or identity). float32 factors are preconditioners only."""

    def __init__(self, lu: Any, n: int, scale: np.ndarray | None, dtype: np.dtype, stats: dict[str, Any]):
        self._lu = lu
        self._scale = scale
        self._dtype = dtype
        self.n = n
        self.exact = dtype == np.float64
        self.stats = stats

    def solve(self, b: np.ndarray) -> np.ndarray:
        """Solve with the factor; float64 in and out, shape (n,) or (n, k)."""
        if self._lu is None:
            raise SolverError("this factorization was freed", hint="factorize again")
        b = _rhs(b, self.n)
        d = None if self._scale is None else (self._scale if b.ndim == 1 else self._scale[:, None])
        rhs = b if d is None else d * b
        y = self._lu.solve(np.asarray(rhs, dtype=self._dtype))
        y = np.asarray(y, dtype=np.float64)
        return y if d is None else d * y

    def free(self) -> None:
        """Drop the factor. Safe to call twice."""
        self._lu = None


class SuperLUSolver:
    """SciPy SuperLU, with a symmetric ordering and diagonal pivots for SPD stiffness matrices."""

    name = "superlu"

    def __init__(self, *, dtype: str = "float64", scaling: str = "jacobi", threads: int | None = None,
                 check_pivots: bool | None = None):
        if dtype not in ("float64", "float32"):
            raise InputError(f"SuperLU dtype must be 'float64' or 'float32', got {dtype!r}")
        if scaling not in ("jacobi", "none"):
            raise InputError(f"SuperLU scaling must be 'jacobi' or 'none', got {scaling!r}")
        self.dtype = np.dtype(dtype)
        self.scaling = scaling
        self.threads = threads
        # counting non-positive pivots copies U, so it is on by default only for float32 factors
        self.check_pivots = (dtype == "float32") if check_pivots is None else check_pivots

    def factorize(self, A: sp.spmatrix, *, symmetric: bool = True, positive_definite: bool = True) -> SuperLUFactorization:
        """Factor A once; the result solves any number of right-hand sides."""
        A = _as_square_csr(A)
        n = A.shape[0]
        t0 = time.perf_counter()
        scale = None
        if self.scaling == "jacobi":
            diag = np.abs(A.diagonal())
            scale = 1.0 / np.sqrt(np.where(diag > 0.0, diag, 1.0))
            S = sp.diags_array(scale)
            Ad = sp.csc_array(S @ A @ S)
        else:
            Ad = sp.csc_array(A)
        if symmetric:
            ordering = SUPERLU_SYMMETRIC_ORDERING
            thresh = SUPERLU_SPD_PIVOT_THRESHOLD if positive_definite else SUPERLU_SYMMETRIC_PIVOT_THRESHOLD
            options = {"SymmetricMode": True}
        else:
            ordering, thresh, options = SUPERLU_GENERAL_ORDERING, SUPERLU_GENERAL_PIVOT_THRESHOLD, {}
        Ad = Ad.astype(self.dtype)
        try:
            lu = sla.splu(Ad, permc_spec=ordering, diag_pivot_thresh=thresh, options=options)
        except RuntimeError as exc:
            raise SolverError(f"SuperLU could not factor the matrix: {exc}", code="singular_matrix",
                              hint="check the supports: an unconstrained body has rigid-body motion") from exc
        except MemoryError as exc:
            raise SolverError("SuperLU ran out of memory", code="out_of_memory",
                              hint="use MUMPS, CHOLMOD, cuDSS or AMG-PCG for a matrix this size") from exc
        seconds = time.perf_counter() - t0
        stats: dict[str, Any] = {
            "backend": self.name,
            "precision": "fp64" if self.dtype == np.float64 else "fp32",
            "ordering": ordering,
            "pivot_threshold": thresh,
            "scaling": self.scaling,
            "nnz_matrix": int(A.nnz),
            "nnz_factor": int(lu.nnz),  # SuperLU's supernodal storage of L and U
            "memory_bytes": int(lu.nnz * (self.dtype.itemsize + 4) + 3 * n * 8),
            "threads": 1,  # SciPy's SuperLU is sequential
            "threads_requested": self.threads,
            "timings": {"factor": seconds},
            # The standard keys of the contract. SuperLU's pivot signs are not read unless ``check_pivots``
            # is on (it copies U), so the counts are None by default: "not counted", never "none".
            "inertia": None,
            "negative_pivots": None,
            "perturbed_pivots": 0,  # SciPy's SuperLU does not replace tiny pivots (ReplaceTinyPivot is off)
        }
        if self.check_pivots:
            pivots = lu.U.diagonal()
            stats["nonpositive_pivots"] = int(np.sum(pivots <= 0.0))
            amax = float(np.max(np.abs(pivots))) if n else 0.0
            stats["min_pivot_ratio"] = float(np.min(np.abs(pivots)) / amax) if amax > 0 else 0.0
            if symmetric:
                # With every pivot on the diagonal (row and column permutation equal) the factor is
                # P A P^T = L D L^T, and the signs of D count the eigenvalues by sign (Sylvester); the
                # Jacobi scaling is a congruence and keeps them. After an off-diagonal pivot they do not.
                counts = (int(np.sum(pivots > 0.0)), int(np.sum(pivots < 0.0)), int(np.sum(pivots == 0.0)))
                if self.dtype == np.float64 and np.array_equal(lu.perm_r, lu.perm_c):
                    stats["inertia"], stats["negative_pivots"] = counts, counts[1]
                else:  # a float32 factor, or row interchanges: the signs are those of another matrix
                    stats["inertia_unverified"] = counts
        log.debug("superlu factor n=%d nnz_factor=%d %.3fs", n, lu.nnz, seconds)
        return SuperLUFactorization(lu, n, scale, self.dtype, stats)


# -------------------------------------------------------------------------------------------- AMG-PCG


def _amg_cycle(owner: Any = MultilevelSolver) -> Any:
    """pyamg's multigrid cycle, a private method, from the class or from one hierarchy; a clear error without it.

    pyamg has no public call for the cycle alone. ``solve(b, maxiter=1)`` and ``aspreconditioner()`` run the same
    cycle and give the same numbers bit for bit, but each adds two residual norms on the finest level: 14 to 16
    percent more time per cycle (measured at 4,860 and 63,504 unknowns of P2 elasticity). So the private method
    is called, and a pyamg that does not have it is refused with ``ToolMissingError``, which names the installed
    version and the one this module was written for. ``AmgPcgSolver`` asks when it is made, before any setup.
    Only the name is checked, not the arguments it takes: a new pin means reading the method again.
    """
    cycle = getattr(owner, _AMG_CYCLE_NAME, None)
    if not callable(cycle):
        raise private_name_error(
            "pyamg", PYAMG_WRITTEN_FOR, f"MultilevelSolver.{_AMG_CYCLE_NAME}", used_by="the AMG-PCG solver",
            hint=f"install pyamg=={PYAMG_WRITTEN_FOR} (the pin in pyproject.toml), or use a direct solver "
                 "(cudss, cholmod, mumps or superlu)",
        )
    return cycle


def _cycle_operator(ml: Any, cycle: str) -> Any:
    """One multigrid cycle from a zero guess, as a preconditioner (no residual norms computed)."""
    levels = ml.levels
    if len(levels) == 1:
        return lambda r: np.asarray(ml.coarse_solver(levels[0].A, r), dtype=np.float64)
    run = _amg_cycle(ml)  # the cycle itself; aspreconditioner() adds two residual norms

    def apply(r: np.ndarray) -> np.ndarray:
        x = np.zeros_like(r)
        run(0, x, np.ascontiguousarray(r), cycle)
        return x

    return apply


class AmgFactorization:
    """A smoothed-aggregation hierarchy; ``solve`` runs PCG (or GMRES) with one cycle per iteration."""

    exact = True  # solve() iterates to the tolerance; check last_info for the outcome

    def __init__(self, A: sp.csr_array, ml: Any, method: str, opts: dict[str, Any], stats: dict[str, Any]):
        self._A = A
        self._ml = ml
        self._M = _cycle_operator(ml, opts["cycle"])
        self._opts = opts
        self.n = A.shape[0]
        self.method = method
        self.stats = stats
        self.last_info: KrylovInfo | None = None

    def preconditioner(self, r: np.ndarray) -> np.ndarray:
        """Apply one multigrid cycle to r."""
        if self._ml is None:
            raise SolverError("this AMG hierarchy was freed", hint="factorize again")
        return self._M(np.asarray(r, dtype=np.float64))

    def solve(self, b: np.ndarray, x0: np.ndarray | None = None) -> np.ndarray:
        """Iterate to the tolerance. Raises ConvergenceError if it misses and the solver is strict."""
        if self._ml is None:
            raise SolverError("this AMG hierarchy was freed", hint="factorize again")
        b = _rhs(b, self.n)
        o = self._opts
        t0 = time.perf_counter()
        if self.method == "pcg":
            x, info = pcg(self._A, b, preconditioner=self._M, tol=o["tol"], maxiter=o["maxiter"], x0=x0,
                          backward_tol=o["backward_tol"])
        else:
            x, info = gmres(self._A, b, preconditioner=self._M, tol=o["tol"], maxiter=o["maxiter"], x0=x0,
                            restart=o["restart"], backward_tol=o["backward_tol"])
        self.last_info = info
        self.stats["timings"]["solve"] = time.perf_counter() - t0
        self.stats["last_solve"] = info.to_dict()
        if not info.converged and o["strict"]:
            raise ConvergenceError(
                f"AMG-{self.method.upper()} stopped after {info.iterations} iterations ({info.reason}) "
                f"at relative residual {info.residual:.3e}, tolerance {o['tol']:.1e}",
                hint="use a direct solver, raise maxiter, or check the near-null-space and the supports",
                details=info.to_dict(),
            )
        return x

    def free(self) -> None:
        """Drop the hierarchy. Safe to call twice."""
        self._ml = None
        self._A = None  # type: ignore[assignment]


class AmgPcgSolver:
    """pyamg smoothed aggregation as the preconditioner of float64 CG (GMRES when not SPD)."""

    name = "pcg_amg"

    def __init__(self, *, near_nullspace: np.ndarray | None = None, block_size: int | None = None,
                 tol: float = 1e-10, maxiter: int = AMG_DEFAULT_MAXITER, backward_tol: float | None = DEFAULT_BACKWARD_TOL,
                 strict: bool = True, cycle: str = "V", threads: int | None = None,
                 amg: dict[str, Any] | None = None):
        _amg_cycle()  # a pyamg without the cycle this module calls is refused here, not after the setup
        if near_nullspace is not None:
            near_nullspace = np.asarray(near_nullspace, dtype=np.float64)
            if near_nullspace.ndim == 1:
                near_nullspace = near_nullspace[:, None]
        if block_size is None:
            block_size = 3 if near_nullspace is not None and _whole_nodes(near_nullspace) else 1
        unknown = set(amg or {}) - AMG_OPTION_KEYS
        if unknown:
            raise InputError(f"unknown AMG options: {sorted(unknown)}", hint=f"choices: {sorted(AMG_OPTION_KEYS)}")
        if not 0.0 < tol < 1.0:
            raise InputError(f"tol must be in (0, 1), got {tol}")
        self.near_nullspace = near_nullspace
        self.block_size = int(block_size)
        self.threads = threads
        self.amg_options = {**AMG_DEFAULT_OPTIONS, **(amg or {})}
        self.solve_options = {"tol": tol, "maxiter": int(maxiter), "backward_tol": backward_tol, "strict": strict,
                              "cycle": cycle, "restart": DEFAULT_GMRES_RESTART}

    def factorize(self, A: sp.spmatrix, *, symmetric: bool = True, positive_definite: bool = True) -> AmgFactorization:
        """Build the AMG hierarchy (the expensive setup); solves then iterate."""
        A = _as_square_csr(A)
        n, bs = A.shape[0], self.block_size
        if n % bs:
            raise InputError(f"matrix size {n} is not a multiple of the block size {bs}")
        B = self.near_nullspace
        if B is not None and B.shape[0] != n:
            raise InputError(f"near_nullspace has {B.shape[0]} rows, the matrix has {n}",
                             hint="drop the rows of constrained dofs from the rigid-body modes")
        method = "pcg" if symmetric and positive_definite else "gmres"
        if symmetric and not positive_definite:
            raise NotSupportedError("AMG is not used for symmetric indefinite matrices",
                                    hint="use a direct solver (superlu, mumps) or krylov.gmres with a factor")
        t0 = time.perf_counter()
        Ab = A.tobsr(blocksize=(bs, bs)) if bs > 1 else A
        try:
            ml = smoothed_aggregation_solver(Ab, B=B, symmetry="hermitian" if symmetric else "nonsymmetric",
                                             **self.amg_options)
        except (ValueError, RuntimeError) as exc:
            raise SolverError(f"AMG setup failed: {exc}", hint="check the near-null-space and the matrix") from exc
        setup = time.perf_counter() - t0
        nnz_levels = [int(level.A.nnz) for level in ml.levels]
        nnz_transfer = sum(int(level.P.nnz) + int(level.R.nnz) for level in ml.levels[:-1])
        stats: dict[str, Any] = {
            "backend": self.name,
            "precision": "fp64",
            "method": method,
            "levels": len(ml.levels),
            "level_sizes": [int(level.A.shape[0]) for level in ml.levels],
            "operator_complexity": float(ml.operator_complexity()),
            "grid_complexity": float(ml.grid_complexity()),
            "block_size": bs,
            "near_nullspace_columns": 0 if B is None else int(B.shape[1]),
            "nnz_matrix": int(A.nnz),
            "nnz_factor": int(sum(nnz_levels) + nnz_transfer),  # no factor: the entries the hierarchy stores
            "memory_bytes": int(12 * (sum(nnz_levels) + nnz_transfer) + 8 * n * (2 if B is None else 2 + B.shape[1])),
            "ordering": None,  # no fill-reducing ordering in a multigrid hierarchy
            "threads": 1,  # pyamg and SciPy sparse products are sequential
            "threads_requested": self.threads,
            "timings": {"factor": setup},
            "inertia": None,  # an iterative method has no pivots to count
            "negative_pivots": None,
            "perturbed_pivots": 0,
        }
        log.debug("amg setup n=%d levels=%s %.3fs", n, stats["level_sizes"], setup)
        return AmgFactorization(A, ml, method, self.solve_options, stats)
