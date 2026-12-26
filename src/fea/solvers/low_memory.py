"""The way on when no factorisation fits in memory: iterative solvers that need little, and the errors when they cannot help.

``fea.solvers.api`` walks its chain of direct solvers first. When all of them failed and at least one did not fit, it
asks this module whether the route opens (``why_closed``), checks that the model is held (``rigid_energy``) and tries
``STEPS`` in order. A direct solver that said the matrix is singular or not positive definite closes the route: an
iterative solver must not hide that. All three direct solvers look at the memory before they look at a number, though,
so when each of them was refused for memory nobody has seen the matrix yet. Hence the check: conjugate gradients
answer a block that is free to slide as readily as one that is held.

"Does not fit" is decided by error code only (``MEMORY_CODES``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import psutil
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from fea.core.errors import ConvergenceError, FeaError, InputError, SolverError
from fea.solvers.options import OPTIONS

#: Error codes that mean "does not fit", and the memory they are about.
MEMORY_CODES = {"gpu_out_of_memory": "card", "out_of_memory": "host"}
#: The iterative solvers of the route, in order.
STEPS = ("pcg_two_level", "pcg_amg")
#: In the route a study's tolerance is not loosened beyond this. On a plate bent by a prescribed displacement a
#: relative residual of 1e-6 gave stresses wrong by 0.8 percent; whoever loosened it did so for a direct solver.
TOLERANCE = 1e-10
#: Iterations pcg_amg may take in the route (measured: up to 950, for a Poisson's ratio of 0.4999).
AMG_MAXITER = 1000
#: Free host memory pcg_amg needs, in sizes of the matrix (measured: 2.4 to 3.0), and the share of the free memory it may use.
AMG_MEMORY_FACTOR = 4.0
HOST_MEMORY_FRACTION = 0.9
#: A rigid-body motion whose energy is below this, against the diagonal of the matrix, is free. Measured: free motions
#: at most 7e-17; held blocks 3e-3, a held beam of 1:1000 3e-11, a held plate of 1:10,000 2e-12.
HELD_LIMIT = 1e-14
#: Near-null vectors that depend on the others within this (squared, each scaled to length 1) are dropped.
_DEPENDENT = 1e-12
#: How an iterative solver may end so that the next one still gets its turn. Any other end says that the matrix is not
#: positive definite or not finite, and stops the route.
GO_ON = frozenset({"max_iterations", "stagnated", "converged", "backward_error"})
#: Error codes of a direct solver that did fit and says that the model is at fault, and not the memory.
NOT_HELD_CODES = frozenset({"matrix_singular", "not_positive_definite", "factorization_breakdown"})
#: Words in the end of the route that say the same.
_DOUBT = ("indefinite", "breakdown", "not_positive_definite", "matrix_singular")
#: What the callers say when the route is not for them.
REASONS = {
    "eigen": "the eigenvalue solver needs exact factorisations, so no iterative solver was tried",
    "transient": "a transient study solves with one matrix many times, so no iterative solver was tried",
    "thermal_stress": "a thermal stress study solves two systems with one solver, so no iterative solver was tried",
    "radiation": "a study with radiation refactors its matrix in a loop, so no iterative solver was tried",
    "no_fallback": "the caller named one solver and allowed no other (fallback=False), so no iterative solver was tried",
    "off": f"{OPTIONS} low_memory_route is 'off', so no iterative solver was tried",
}


@dataclass(frozen=True)
class LowMemory:
    """What the iterative solvers need to know about the mesh. Both functions are called only when the route opens."""

    #: Rigid-body modes on the unknowns, (n, 6), or a constant vector (n, 1) for heat.
    near_nullspace: Callable[[], np.ndarray] | None = None
    #: ``fea.fem.coarse.coarse_space`` of the mesh and the constraints, (n, n_coarse).
    coarse_space: Callable[[], sp.csr_matrix] | None = None


@dataclass
class Route:
    """How far the route of one system has come."""

    given: LowMemory
    because: list[dict[str, Any]]  # the direct solvers that did not fit
    waiting: list[str] = field(default_factory=lambda: list(STEPS))
    current: str | None = None  # the iterative solver that holds the system
    energy: float | None = None  # ``rigid_energy`` of the matrix
    modes: np.ndarray | None = None
    coarse: sp.csr_matrix | None = None  # the coarse space, once made
    ran: bool = False  # an iterative solver was prepared
    ended: str | None = None  # why nothing more is tried, when that is not for memory
    held: bool = True

    def near_nullspace(self) -> np.ndarray:
        """The rigid-body modes, made once."""
        if self.modes is None:
            modes = np.asarray(self.given.near_nullspace(), dtype=np.float64)
            self.modes = modes[:, None] if modes.ndim == 1 else modes
        return self.modes


def check_argument(low_memory: Any) -> None:
    """Refuse anything but a ``LowMemory``, a reason why not, or None."""
    if low_memory is not None and not isinstance(low_memory, (str, LowMemory)):
        raise InputError(f"low_memory must be a LowMemory object or a reason as text, got {type(low_memory).__name__}")


# ------------------------------------------------------------------------------------------ attempts


def attempt_facts(exc: BaseException) -> dict[str, Any]:
    """What an attempt record keeps of an error besides its text: the code, and the memory it asked for and may use.

    The card solver and the worker processes name the two numbers differently; here they have one pair of names.
    Nothing is written for a number that is not known.
    """
    if not isinstance(exc, FeaError):
        return {}
    facts: dict[str, Any] = {"code": exc.code}
    d = exc.details or {}
    if exc.code in MEMORY_CODES:
        for name, keys in (("needed_bytes", ("needed_bytes", "estimate_bytes")), ("available_bytes", ("available_bytes", "limit_bytes"))):
            value = next((d[k] for k in keys if d.get(k) is not None), None)
            if value is not None:
                facts[name] = int(value)
        if exc.code == "gpu_out_of_memory" and d.get("hybrid_min_device_bytes"):
            facts["hybrid_min_bytes"] = int(d["hybrid_min_device_bytes"])
    for name in ("escalated_from", "escalation_reason"):
        if d.get(name) is not None:
            facts[name] = d[name]
    return facts


def _direct(attempts: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The attempts that decide: a solver whose factor was lost to a shortage later counts by that shortage only."""
    lost = {a["backend"] for a in attempts if a["outcome"] == "solve_failed" and a.get("code") in MEMORY_CODES}
    return [a for a in attempts if not (a["outcome"] == "factored" and a["backend"] in lost)]


def shortages(attempts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The attempts that did not fit, each as ``backend``, ``code`` and the two numbers where they are known."""
    keys = ("backend", "code", "needed_bytes", "available_bytes", "escalated_from", "escalation_reason")
    return [{k: a[k] for k in keys if k in a} for a in attempts if a.get("code") in MEMORY_CODES]


def why_closed(low_memory: LowMemory | str, attempts: Sequence[Mapping[str, Any]], *, symmetric: bool, positive_definite: bool) -> str | None:
    """Why no iterative solver is tried after these attempts; None when the route opens. Some attempt did not fit."""
    if isinstance(low_memory, str):
        return REASONS.get(low_memory, low_memory)
    if not (symmetric and positive_definite):
        return "the iterative solvers need a matrix that is symmetric and positive definite, and this one was not said to be"
    for a in _direct(attempts):
        if a.get("code") in MEMORY_CODES or a["outcome"] in ("unavailable", "refused"):
            continue
        if a["outcome"] in ("factored", "not_converged"):
            return f"{a['backend']} did factor the matrix, so memory is not all that is wrong"
        return f"{a['backend']} failed for another reason than memory, so the model is in doubt and an iterative solver could hide that"
    if low_memory.near_nullspace is None:
        return "the caller gave no rigid-body modes, without which nobody can tell whether the model is held"
    return None


# ---------------------------------------------------------------------------------- is the model held?


def rigid_energy(A: sp.csr_array, modes: np.ndarray) -> float:
    """The smallest energy of a rigid-body motion of any separate part, against the diagonal of the matrix.

    For each connected component of the graph of A, with B the rows of ``modes`` there and D the diagonal of A: the
    smallest eigenvalue of ``B^T A B`` against ``B^T D B``. It is at rounding level when that part can move freely, and
    each part counts: over a whole model a loose body beside a held one is not seen. -1 when the diagonal has an entry
    that is not positive.
    """
    modes = np.asarray(modes, dtype=np.float64)
    if modes.ndim == 1:
        modes = modes[:, None]
    n = A.shape[0]
    if modes.shape[0] != n:
        raise InputError(f"the rigid-body modes have {modes.shape[0]} rows, the matrix has {n}", code="bad_matrix",
                         hint="keep only the rows of the unknowns")
    diagonal = A.diagonal()
    if not np.all(diagonal > 0.0):
        return -1.0
    graph = A
    if not np.all(A.data):  # stored zeros connect nothing
        graph = A.copy()
        graph.eliminate_zeros()
    parts, part = connected_components(graph, directed=False)

    def gram(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """``X^T Y`` of the rows of each part, (parts, k, k), made symmetric."""
        k = X.shape[1]
        out = np.empty((parts, k, k))
        for i in range(k):
            for j in range(k):
                out[:, i, j] = np.bincount(part, weights=X[:, i] * Y[:, j], minlength=parts)
        return 0.5 * (out + out.transpose(0, 2, 1))

    # A basis of the motions that is orthonormal in D, part by part. Once is enough: what is kept is orthonormal to 1e-4 even at the
    # limit of _DEPENDENT, so the energy is right to that share, and a small part 1e8 of its sizes away reads 1e-17 when it is loose.
    G = gram(modes, diagonal[:, None] * modes)
    size = np.sqrt(np.einsum("pii->pi", G))
    inverse = np.divide(1.0, size, out=np.zeros_like(size), where=size > 0.0)
    value, vector = np.linalg.eigh(G * inverse[:, :, None] * inverse[:, None, :])
    kept = value > _DEPENDENT
    turn = inverse[:, :, None] * vector * np.where(kept, 1.0 / np.sqrt(np.where(kept, value, 1.0)), 0.0)[:, None, :]
    B = np.empty_like(modes)
    for j in range(modes.shape[1]):
        B[:, j] = sum(modes[:, i] * turn[part, i, j] for i in range(modes.shape[1]))
    K = gram(B, A @ B)
    K[:, np.arange(K.shape[1]), np.arange(K.shape[1])] += np.where(kept, 0.0, 2.0)  # a dropped column must not count as free
    return float(np.linalg.eigvalsh(K)[:, 0].min())


# ------------------------------------------------------------------------------------- memory of pcg_amg


def check_amg_memory(n: int, nnz: int, limit_bytes: int | None) -> None:
    """Refuse pcg_amg when the host has no room for its hierarchy, or a study's limit is below it."""
    need = int(AMG_MEMORY_FACTOR * (12 * nnz + 4 * (n + 1)))
    free = int(psutil.virtual_memory().available * HOST_MEMORY_FRACTION)
    limit = free if limit_bytes is None else min(free, int(limit_bytes))
    if need > limit:
        raise SolverError(f"pcg_amg needs about {gib(need)} GiB of host memory but only {gib(limit)} GiB may be used", code="out_of_memory",
                          hint="use a coarser mesh", details={"needed_bytes": need, "available_bytes": limit, "n": n, "nnz": nnz})


# -------------------------------------------------------------------------------------------- the endings


def gib(size: float) -> str:
    """A number of bytes in GiB, short enough to read and never rounded to 0."""
    value = size / 2**30
    return f"{value:,.1f}" if value >= 10 else f"{value:.2f}" if value >= 0.1 else f"{value:.2g}"


def sentence(a: Mapping[str, Any]) -> str:
    """One attempt in words, for the message."""
    name = a["backend"]
    memory = MEMORY_CODES.get(a.get("code", ""))
    if memory:
        text = f"{name} did not fit in {memory} memory"
        if "needed_bytes" in a and "available_bytes" in a:
            text = f"{name} needs {gib(a['needed_bytes'])} GiB of {memory} memory and {gib(a['available_bytes'])} GiB may be used"
        if "escalated_from" in a:
            text += " (for a float64 factor, after the float32 one had failed)"
        return text
    if a["outcome"] == "refused":
        return f"{name} was {a['reason']}"
    how = {"unavailable": "is not available", "not_converged": "did not converge", "solve_failed": "failed"}.get(a["outcome"], "failed")
    return f"{name} {how} ({a['reason']})"


def _hint(attempts: Sequence[Mapping[str, Any]], *, precision: str, options: Mapping[str, Any], low_memory: Any) -> str:
    """What a study can set about it: only what applies to these attempts."""
    short = [a for a in attempts if a.get("code") in MEMORY_CODES]
    card = [a for a in short if a["code"] == "gpu_out_of_memory"]
    cudss = [a for a in card if a["backend"] == "cudss"]
    ways = ["a coarser mesh"]
    if cudss:
        if precision != "mixed":
            ways.append("solver.precision 'mixed' (half the card memory)")
        if options.get("cudss_deterministic"):
            ways.append(f"{OPTIONS} cudss_deterministic false (it takes about four times the card memory)")
        elif not options.get("cudss_hybrid_memory") and any(a.get("hybrid_min_bytes", np.inf) <= a.get("available_bytes", 0) for a in cudss):
            ways.append(f"{OPTIONS} cudss_hybrid_memory with cudss_memory_limit_gib (much slower)")
    if card and options.get("cudss_memory_limit_gib"):
        ways.append(f"a higher {OPTIONS} cudss_memory_limit_gib")
    if any(a["code"] == "out_of_memory" for a in short) and options.get("cpu_solver_memory_limit_gib"):
        ways.append(f"a higher {OPTIONS} cpu_solver_memory_limit_gib")
    if low_memory == "off":
        ways.append(f"{OPTIONS} low_memory_route 'auto'")
    if low_memory == "no_fallback":
        ways.append("fallback=True, so that another solver may answer")
    use = "use " + "; or ".join(ways)
    if any(a.get("code") in NOT_HELD_CODES for a in _direct(attempts)):  # a solver that did fit has seen the matrix: more memory does not help
        return f"check the supports of every body, and the contacts between them; if they are right, {use}"
    return use


def final_error(attempts: Sequence[Mapping[str, Any]], *, n: int, low_memory: LowMemory | str, route: Route | None, closed: str | None,
                precision: str, options: Mapping[str, Any]) -> FeaError:
    """The error when something did not fit and nothing else answered."""
    parts = [sentence(a) for a in _direct(attempts) if a["outcome"] != "factored"]
    told: dict[str, Any] = {"taken": route is not None and route.ran, "reason": closed if route is None else route.ended}
    if route is not None:
        told["because"] = route.because
        if route.energy is not None:
            told["rigid_energy"] = route.energy
    details: dict[str, Any] = {"attempts": list(attempts), "unknowns": n, "low_memory": told}
    if route is not None and not route.held:
        return SolverError(
            f"no factorisation of this system of {n:,} unknowns fits in memory, and the model is not held: a part of it can move without resistance, "
            f"and an iterative solver would answer it all the same (relative energy of the free motion {route.energy:.1e}, which is rounding)",
            code="low_memory_not_held", hint="check the supports of every body, and the contacts between them", details=details)
    if route is not None and route.ran:
        doubt = any(word in (route.ended or "") for word in _DOUBT)
        told["reason"] = told["reason"] or "the iterative solvers missed the tolerance"
        return ConvergenceError(
            f"no factorisation of this system of {n:,} unknowns fits in memory, and the iterative solvers gave no answer: {'; '.join(parts)}",
            code="low_memory_not_converged",
            hint="the matrix is not positive definite: check the supports of every body, and the contacts between them" if doubt else
                 "look at thin or nearly incompressible bodies more finely; or use a coarser mesh, so that a direct solver fits", details=details)
    message = f"no solver fits this system of {n:,} unknowns: {'; '.join(parts)}"
    if route is None and closed:
        message += f". No way with less memory: {closed}"
    elif route is not None and told["reason"] is None:
        told["reason"] = "the iterative solvers did not fit or were not available either"
    return SolverError(message, code="no_solver_fits",
                       hint=_hint(attempts, precision=precision, options=options, low_memory=low_memory), details=details)


def report(route: Route, *, n: int, info: Mapping[str, Any], factor_stats: Mapping[str, Any]) -> dict[str, Any]:
    """``SolveResult.stats["low_memory"]`` of an answer of the route."""
    out = {"taken": True, "solver": route.current, "because": route.because, "unknowns": n, "rigid_energy": route.energy, **info}
    for name in ("coarse_unknowns", "coarse_precision", "coarse_escalated_from", "memory_bytes"):
        out[name] = factor_stats.get(name)
    return out


def note(route: Route, iterations: int) -> str:
    """The answer of the route in one sentence."""
    slow = " (it runs on one thread, so large systems take minutes)" if route.current == "pcg_amg" else ""
    return (f"no factorisation fitted in memory ({'; '.join(sentence({**a, 'outcome': 'factor_failed', 'reason': ''}) for a in route.because)}); "
            f"solved with the iterative solver {route.current} in {iterations} iterations{slow}")
