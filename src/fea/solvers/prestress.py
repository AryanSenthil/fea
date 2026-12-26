"""Modes of a loaded part, ``(K + K_added) x = omega^2 M x``, after a check that the loaded state is stable.

``K_added`` is what the stress and the pressures of a static state add to the stiffness (``fea.fem.prestress``). Past
the buckling load ``K + K_added`` has a negative eigenvalue: the part leaves the state and has no frequency there. The
eigen engine cannot be relied on to see that. It looks above a small negative shift, whose size depends on the mesh, and
misses what lies below: at 1.05 times the buckling load of a pinned beam it returned a clean, converged 51.28 Hz
(measured; on a finer mesh of the same beam it did find the negative eigenvalue). So the state is checked first:

1. ``K + K_added`` is factorized as a symmetric indefinite matrix. The number of its negative pivots is the number of
   negative eigenvalues (Sylvester), none of which a stable state may have.
2. A solver that does not count (SuperLU, the choice for small models) leaves the count to MUMPS, else to CHOLMOD.
3. With neither installed the lowest buckling factor decides: above 1 the state is stable. A part in pure tension has
   no factor at all, which is stable as well, provided ``K_added`` has no negative eigenvalue of its own.
4. Anything else is refused: a frequency that may belong to a buckled part is not printed.

The factorization of step 1 is then used for the modes, so the check costs no extra factorization, except with a lower
bound on the frequency, where the engine needs its own shift.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import scipy.sparse as sp

from fea.core.errors import FeaError, InputError, SolverError, ToolMissingError
from fea.solvers import eigen
from fea.solvers.base import Factorization, LinearSolver, close_solver, get_solver

log = logging.getLogger(__name__)

__all__ = ["COUNTING_SOLVERS", "beyond_buckling", "count_unstable", "prestressed_modal"]

#: Solvers asked for the number of negative pivots when the study's own solver does not report it, in order.
COUNTING_SOLVERS: tuple[str, ...] = ("mumps", "cholmod")
#: Largest unsymmetric entry of ``K_added``, relative to its largest one, that is taken for round-off.
SYMMETRY_TOL = 1e-9
#: What a factorization says of a matrix it cannot divide by: the state is at its limit, not a fault of the solver.
_SINGULAR_CODES = ("singular_matrix", "factorization_breakdown")


def _count(fact: Factorization) -> int | None:
    """Negative pivots of a double precision factorization; None when it reports none or works in single precision."""
    precision = str((getattr(fact, "stats", None) or {}).get("precision", "fp64"))
    return eigen._negative_count(fact) if getattr(fact, "exact", True) and not precision.startswith("fp32") else None


def count_unstable(A: sp.csr_matrix, notes: list[str], *, threads: int | None = None) -> tuple[int | None, str]:
    """How many negative eigenvalues the symmetric ``A`` has, and the solver that counted them.

    The count is that of the negative pivots of a factorization by the first of ``COUNTING_SOLVERS`` that is there;
    ``(None, "")`` when none is. What a solver that could not do it says goes to ``notes``.
    """
    options = {} if threads is None else {"threads": int(threads)}
    for name in COUNTING_SOLVERS:
        counter = None
        try:
            counter = get_solver(name, **options)
            fact = counter.factorize(A, symmetric=True, positive_definite=False)
            count = _count(fact)
            fact.free()
        except (ImportError, ToolMissingError) as exc:
            log.info("prestress: %s is not available to count negative pivots: %s", name, exc)
            continue
        except SolverError as exc:
            notes.append(f"{name} could not count the negative pivots ({exc.message})")
            continue
        finally:
            close_solver(counter)
        if count is not None:
            return count, name
    return None, ""


def _lowest_factor(K: sp.csr_matrix, K_added: sp.csr_matrix, solver: Any, static_factor: Factorization | None,
                   tol: float) -> tuple[float | None, bool]:
    """The lowest positive load factor of ``(K + lambda K_added) x = 0`` and whether the search converged."""
    found = eigen.buckling(K, K_added, 1, solver=solver, factorization=static_factor, tol=tol)
    return (float(found.eigenvalues[0]) if found.n_modes else None), bool(found.converged)


def _factor_for_message(K: sp.csr_matrix, K_added: sp.csr_matrix, solver: Any, static_factor: Factorization | None, tol: float) -> float | None:
    """The lowest load factor when it can be had, for the hint of a refusal that stands without it."""
    try:
        factor, converged = _lowest_factor(K, K_added, solver, static_factor, tol)
    except FeaError as exc:
        log.info("prestress: no load factor for the message: %s", exc.message)
        return None
    return factor if converged else None


def _limit_text(factor: float | None) -> str:
    if factor is None:
        return ""
    return f"the part gives way at {factor:.4g} times these loads (linear estimate). "


def beyond_buckling(factor: float | None = None, count: int | None = None) -> SolverError:
    """The error of a state past the buckling load, with the lowest load factor and the number of unstable directions when known."""
    how = "" if count is None else f": the stiffness under load has {count} negative direction{'s' if count > 1 else ''}"
    return SolverError(f"the loads are above the buckling load, so the part has no frequencies in this state{how}", code="prestress_beyond_buckling",
                       hint=_limit_text(factor) + "Lower the loads, or run a buckling study to see the load factor and the shape",
                       details={"negative_pivots": count, "lowest_buckling_factor": factor})


def _at_buckling(factor: float | None) -> SolverError:
    return SolverError("under these loads the part has a motion with almost no stiffness left: less than double precision can tell from zero for so "
                       "slender a part, so its lowest frequency cannot be given", code="prestress_at_buckling",
                       hint=_limit_text(factor) + "Lower the loads", details={"lowest_buckling_factor": factor})


def _not_verified(why: str) -> SolverError:
    return SolverError(f"it could not be checked that the part is stable under its loads: {why}", code="prestress_not_verified",
                       hint="set solver.linear_solver to 'mumps', which counts the unstable directions, or run a buckling study first")


def _check_by_buckling(K: sp.csr_matrix, K_added: sp.csr_matrix, solver: Any, static_factor: Factorization | None,
                       tol: float) -> tuple[str, float | None]:
    """The stability of the state without a pivot count: what decided, and the lowest load factor. Raises when it is not stable."""
    if K_added.nnz == 0 or not K_added.data.any():
        return "no_added_stiffness", None
    try:
        factor, converged = _lowest_factor(K, K_added, solver, static_factor, tol)
        compression = eigen._has_compression(K_added, eigen._start_vector(K.shape[0])) if factor is None else None
    except FeaError as exc:
        raise _not_verified(f"the search for the buckling load failed ({exc.message})") from exc
    if factor is None:
        if compression is False:
            return "no_compression", None
        raise _not_verified("no solver here counts the unstable directions, and the search for the buckling load found none although parts are compressed")
    if not converged:
        raise _not_verified("no solver here counts the unstable directions, and the search for the buckling load did not converge")
    if factor <= 1.0:
        raise beyond_buckling(factor, None)
    return "buckling", factor


def _symmetric(K_added: Any, n: int) -> sp.csr_matrix:
    A = eigen._csr(K_added, "K_added", n)
    if A.nnz:
        skew = (A - A.T).tocsr()
        if skew.nnz and float(np.abs(skew.data).max()) > 2.0 * SYMMETRY_TOL * float(np.abs(A.data).max()):
            raise InputError("K_added is not symmetric", hint="pass its symmetric part, as fea.fem.prestress.prestress_stiffness does")
    return A


def prestressed_modal(
    K: sp.spmatrix,
    K_added: sp.spmatrix,
    M: sp.spmatrix,
    n_modes: int,
    *,
    solver: str | LinearSolver | None = None,
    static_factor: Factorization | None = None,
    tol: float = eigen.DEFAULT_TOL,
    min_frequency: float | None = None,
    max_frequency: float | None = None,
) -> eigen.EigenResult:
    """The lowest modes of ``(K + K_added) x = omega^2 M x`` for a held part, after the stability check of this module.

    ``K`` is the stiffness of the unloaded, fully held part and must be positive definite. ``static_factor``, a ready
    factorization of ``K``, is used for the buckling factor only, and the caller keeps it. ``solver``, ``tol`` and the
    bounds in Hz are those of ``eigen.modal``, whose result this returns, with
    ``stats["prestress"] = {"negative_pivots", "checked_by", "lowest_buckling_factor"}``: the count (0, or None when no
    solver gave one), the solver or the rule that decided, and the factor when it was needed for that.

    Raises ``SolverError``: ``prestress_beyond_buckling``, ``prestress_at_buckling`` (a mode without measurable
    stiffness; the engine would call it a rigid-body motion at 0 Hz, which a held part does not have), or
    ``prestress_not_verified``.
    """
    K = eigen._csr(K, "K")
    K_added = _symmetric(K_added, K.shape[0])
    A = sp.csr_matrix(K + K_added)
    A.sort_indices()
    notes: list[str] = []
    try:
        fact, instance, factor_notes = eigen._factorize(A, solver, positive_definite=False)
    except SolverError as exc:
        if exc.code not in _SINGULAR_CODES:
            raise
        raise _at_buckling(_factor_for_message(K, K_added, solver, static_factor, tol)) from exc
    try:
        notes += factor_notes
        count, checked_by, factor = _count(fact), eigen._name(instance), None
        if count is None:
            count, checked_by = count_unstable(A, notes)
        if count is None:
            checked_by, factor = _check_by_buckling(K, K_added, instance, static_factor, tol)
        elif count > 0:
            raise beyond_buckling(_factor_for_message(K, K_added, instance, static_factor, tol), count)

        bounds: dict[str, Any] = {"min_frequency": min_frequency, "max_frequency": max_frequency, "tol": tol, "directions": None}
        if min_frequency:
            fact.free()
            result = eigen.modal(A, M, n_modes, solver=instance, **bounds)
        else:
            result = eigen.modal(A, M, n_modes, sigma=0.0, factorization=fact, **bounds)
            result.backend = eigen._name(instance)
        if result.rigid is not None and result.rigid.any():
            raise _at_buckling(factor or _factor_for_message(K, K_added, instance, static_factor, tol))
    finally:
        fact.free()
        if instance is not solver:  # made here from a name; one that was passed in is the caller's
            close_solver(instance)
    if result.n_modes and float(result.eigenvalues.min()) <= 0.0:  # the check above says no: two solvers disagree
        raise _not_verified("the check found no unstable direction, and the modes hold one")
    result.notes = notes + result.notes
    result.stats["prestress"] = {"negative_pivots": count, "checked_by": checked_by, "lowest_buckling_factor": factor}
    return result
