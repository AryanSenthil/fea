"""Modes of a loaded part: the stability check of ``fea.solvers.prestress`` and the modes behind it.

Two masses on springs give every number by hand. The pinned beam of ``loaded_parts`` (tests/fem) at 1.05 times its
buckling load is the case the check was written for: the eigen engine alone returns a clean 51 Hz there.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from fea.core.errors import InputError, SolverError, ToolMissingError
from fea.solvers import eigen, prestress
from fea.solvers.base import close_solver, get_solver
from fea.solvers.prestress import prestressed_modal

sys.path.append(str(Path(__file__).resolve().parents[1] / "fem"))  # the loaded beam of the closed forms

#: Against the hand computation of two masses.
HAND_RTOL = 1e-12
SPRING, MASS = 4.0e5, 2.0
#: Uncoupled stiff masses beside the two, since Lanczos needs more unknowns than the modes it is asked for.
OTHERS = 6
WITHOUT_COUNT = "superlu"


def two_masses(first: float, second: float, coupling: float = 0.0):
    """Wall, spring, mass, spring, mass; ``first``, ``second`` and ``coupling`` are what the load adds (N/m)."""
    K = sp.csr_matrix(sp.block_diag([[[2 * SPRING, -SPRING], [-SPRING, SPRING]], 1e3 * SPRING * sp.diags(np.arange(1.0, OTHERS + 1))]))
    added = sp.csr_matrix(sp.block_diag([[[first, coupling], [coupling, second]], sp.csr_matrix((OTHERS, OTHERS))]))
    return K, added, sp.csr_matrix(MASS * sp.eye(2 + OTHERS))


def by_hand(first: float, second: float, coupling: float = 0.0) -> np.ndarray:
    """Eigenvalues of the 2 x 2 matrix ``[[a, b], [b, d]] / m``: ``(a + d) / 2 -+ sqrt(((a - d) / 2)^2 + b^2)``."""
    a, b, d = 2 * SPRING + first, -SPRING + coupling, SPRING + second
    root = math.hypot((a - d) / 2, b)
    return np.array([(a + d) / 2 - root, (a + d) / 2 + root]) / MASS


@pytest.fixture
def nobody_counts(monkeypatch):
    """A machine without MUMPS and CHOLMOD."""
    monkeypatch.setattr(prestress, "COUNTING_SOLVERS", ())


@pytest.fixture(scope="module")
def beam():
    from loaded_parts import Loaded, pinned_beam

    return Loaded(*pinned_beam(across=(1, 1)))


def refused(code: str, *args, **options) -> SolverError:
    with pytest.raises(SolverError) as raised:
        prestressed_modal(*args, **options)
    assert raised.value.code == code and raised.value.hint, raised.value.message
    return raised.value


# ------------------------------------------------------------------------------------------- two masses
@pytest.mark.parametrize("solver", ["mumps", "cholmod", "superlu"])
@pytest.mark.parametrize("added", [(0.0, 0.0, 0.0), (1e5, 3e5, 0.0), (-1e5, -5e4, 0.0), (2e5, 2e5, -2e5)])
def test_two_masses_on_springs(solver, added):
    K, K_added, M = two_masses(*added)
    result = prestressed_modal(K, K_added, M, 2, solver=solver, tol=1e-14)
    error = abs(result.eigenvalues / by_hand(*added) - 1.0).max()
    print(f"[measured] {solver}, {added}: {error:.1e} (limit {HAND_RTOL:g})")
    assert error <= HAND_RTOL and result.converged
    assert result.frequencies == pytest.approx(np.sqrt(by_hand(*added)) / (2 * math.pi), rel=HAND_RTOL)
    counted_by = "mumps" if solver == WITHOUT_COUNT else solver
    assert result.stats["prestress"] == {"negative_pivots": 0, "checked_by": counted_by, "lowest_buckling_factor": None}
    assert result.backend == solver  # the modes come from the solver that was asked for


@pytest.mark.parametrize("solver", ["mumps", "cholmod", "superlu"])
def test_a_negative_square_is_refused(solver):
    """``det [[2k - p, -k], [-k, k - p]] = 0`` at ``p = k (3 - sqrt 5) / 2``: the load at which the lower eigenvalue is zero."""
    limit = SPRING * (3 - math.sqrt(5)) / 2
    for load in (0.999 * limit, 1.001 * limit, 3.0 * SPRING):
        K, K_added, M = two_masses(-load, -load)
        negative = int((by_hand(-load, -load) < 0.0).sum())
        if not negative:
            assert prestressed_modal(K, K_added, M, 2, solver=solver).eigenvalues[0] > 0.0
            continue
        error = refused("prestress_beyond_buckling", K, K_added, M, 2, solver=solver)
        assert error.details["negative_pivots"] == negative
        assert error.details["lowest_buckling_factor"] == pytest.approx(limit / load, rel=1e-8)
        assert f"{limit / load:.4g} times" in error.hint and "buckling study" in error.hint


def test_a_negative_square_is_refused_without_a_solver_that_counts(nobody_counts):
    limit = SPRING * (3 - math.sqrt(5)) / 2
    K, K_added, M = two_masses(-0.99 * limit, -0.99 * limit)
    state = prestressed_modal(K, K_added, M, 2, solver=WITHOUT_COUNT).stats["prestress"]
    assert state["negative_pivots"] is None and state["checked_by"] == "buckling"
    assert state["lowest_buckling_factor"] == pytest.approx(1 / 0.99, rel=1e-8)
    K, K_added, M = two_masses(-1.01 * limit, -1.01 * limit)
    assert refused("prestress_beyond_buckling", K, K_added, M, 2, solver=WITHOUT_COUNT).details["negative_pivots"] is None


def test_bounds_on_the_frequency_come_after_the_check():
    K, K_added, M = two_masses(1e5, 1e5)
    low, high = np.sqrt(by_hand(1e5, 1e5)) / (2 * math.pi)
    middle = 0.5 * (low + high)
    assert prestressed_modal(K, K_added, M, 1, solver="mumps", min_frequency=middle).frequencies == pytest.approx([high], rel=1e-10)
    assert prestressed_modal(K, K_added, M, 2, solver="mumps", max_frequency=middle).frequencies == pytest.approx([low], rel=1e-10)
    K, K_added, M = two_masses(-2e5, -2e5)  # one negative square: a bound does not hide it
    for bounds in ({"min_frequency": 10.0}, {"max_frequency": 5000.0}, {"min_frequency": 10.0, "max_frequency": 5000.0}):
        refused("prestress_beyond_buckling", K, K_added, M, 1, solver="mumps", **bounds)


# ------------------------------------------------------------------------------------ the rule without a count
def test_no_added_stiffness_and_pure_tension_are_stable(nobody_counts, beam):
    """The buckling search has no factor to find here and says ``converged=False``: that is no reason to refuse."""
    K, K_added, M = two_masses(0.0, 0.0)
    assert prestressed_modal(K, K_added, M, 2, solver=WITHOUT_COUNT).stats["prestress"]["checked_by"] == "no_added_stiffness"
    found = eigen.buckling(beam.K, beam.added.matrix, 1, solver=WITHOUT_COUNT)
    assert found.n_modes == 0 and not found.converged
    pulled = beam.modes(2, 2.0, solver=WITHOUT_COUNT)
    assert pulled.stats["prestress"] == {"negative_pivots": None, "checked_by": "no_compression", "lowest_buckling_factor": None}
    assert pulled.eigenvalues[0] > beam.unloaded(1).eigenvalues[0]


@pytest.mark.parametrize("found, compression, words", [((None, False), True, "found none"), ((None, False), None, "found none"),
                                                       ((1.4, False), True, "did not converge")])
def test_what_cannot_be_checked_is_refused(nobody_counts, monkeypatch, found, compression, words):
    monkeypatch.setattr(prestress, "_lowest_factor", lambda *a: found)
    monkeypatch.setattr(eigen, "_has_compression", lambda *a: compression)
    error = refused("prestress_not_verified", *two_masses(-1e4, -1e4), 2, solver=WITHOUT_COUNT)
    assert words in error.message and "mumps" in error.hint


def test_the_next_counting_solver_is_asked_when_one_is_missing(monkeypatch):
    real, asked = prestress.get_solver, []

    def without_mumps(name, **options):
        asked.append(name)
        if name == "mumps":
            raise ToolMissingError("not installed here", hint="install it")
        return real(name, **options)

    monkeypatch.setattr(prestress, "get_solver", without_mumps)
    assert prestressed_modal(*two_masses(-1e4, -1e4), 2, solver=WITHOUT_COUNT).stats["prestress"]["checked_by"] == "cholmod"
    assert asked == ["mumps", "cholmod"]
    refused("prestress_beyond_buckling", *two_masses(-3e5, -3e5), 2, solver=WITHOUT_COUNT)


def test_a_count_from_a_single_precision_factor_is_not_taken():
    class Single:
        exact, stats = False, {"precision": "fp32", "negative_pivots": 0}

    class Behind(Single):  # a factor behind a checked solve calls itself exact, its pivots are still those of fp32
        exact = True

    class Double(Single):
        exact, stats = True, {"precision": "fp64", "negative_pivots": 3}

    assert [prestress._count(fact()) for fact in (Single, Behind, Double)] == [None, None, 3]


# --------------------------------------------------------------------------------------- the loaded beam
def test_the_engine_alone_does_not_see_the_buckled_state(beam):
    """At 1.05 times the Euler load the closed form gives ``w1^2 = w0^2 (1 - 1.05) < 0``. The engine starts from a small
    negative shift that depends on the mesh, and here the negative eigenvalue lies below it."""
    A = sp.csr_matrix(beam.K - 1.05 * beam.added.matrix)
    alone = eigen.modal(A, beam.M, 4, solver=WITHOUT_COUNT, directions=None)
    print(f"[measured] eigen.modal alone: {alone.frequencies[0]:.4f} Hz, converged {alone.converged}")
    assert alone.converged and alone.frequencies[0] == pytest.approx(51.28, abs=0.01)
    for solver in ("mumps", "cholmod", WITHOUT_COUNT):
        error = refused("prestress_beyond_buckling", beam.K, -1.05 * beam.added.matrix, beam.M, 2, solver=solver)
        assert error.details["negative_pivots"] == 1 and 0.94 < error.details["lowest_buckling_factor"] < 0.96


def test_the_engine_alone_does_not_see_the_buckled_state_without_a_count(nobody_counts, beam):
    for load, stable in ((0.9, True), (1.05, False), (30.0, False)):
        if stable:
            assert beam.modes(1, -load, solver=WITHOUT_COUNT).stats["prestress"]["checked_by"] == "buckling"
        else:
            refused("prestress_beyond_buckling", beam.K, -load * beam.added.matrix, beam.M, 2, solver=WITHOUT_COUNT)


def test_a_state_without_measurable_stiffness_is_not_called_a_rigid_motion(beam):
    """At the program's own buckling load, a hair below it: the engine would print 0 Hz for a held part."""
    critical = beam.buckling_factor(-1.0)
    error = refused("prestress_at_buckling", beam.K, -critical * (1.0 - 1e-8) * beam.added.matrix, beam.M, 2, solver="mumps")
    assert "slender" in error.message and "1e-6" not in error.message + error.hint
    assert error.details["lowest_buckling_factor"] == pytest.approx(1.0, abs=1e-6) and "Lower the loads" in error.hint


# --------------------------------------------------------------------------------- factors and arguments
class Watched:
    """A solver that remembers its factorizations and whether it was closed."""

    def __init__(self, name="mumps"):
        self.inner, self.name, self.made, self.closed = get_solver(name), name, [], False

    def factorize(self, A, **options):
        self.made.append(self.inner.factorize(A, **options))
        return self.made[-1]

    def close(self):
        self.closed = True


def test_the_factor_of_the_check_serves_the_modes_and_is_freed():
    solver = Watched()
    try:
        prestressed_modal(*two_masses(1e5, 1e5), 2, solver=solver)
        assert len(solver.made) == 1 and solver.made[0]._freed and not solver.closed  # the caller's solver stays open
        prestressed_modal(*two_masses(1e5, 1e5), 1, solver=solver, min_frequency=50.0)
        assert len(solver.made) == 3 and all(fact._freed for fact in solver.made)
        refused("prestress_beyond_buckling", *two_masses(-3e5, -3e5), 2, solver=solver)
        assert all(fact._freed for fact in solver.made)
    finally:
        close_solver(solver.inner)


def test_the_static_factor_is_used_for_the_load_factor_and_kept():
    K, K_added, M = two_masses(-3e5, -3e5)
    solver, static = Watched(), Watched()
    try:
        factor = static.factorize(K, symmetric=True, positive_definite=True)
        refused("prestress_beyond_buckling", K, K_added, M, 2, solver=solver, static_factor=factor)
        assert len(solver.made) == 1 and not factor._freed
    finally:
        close_solver(solver.inner)
        close_solver(static.inner)


def test_a_stiffness_that_is_not_symmetric_is_not_taken():
    K, K_added, M = two_masses(1e5, 1e5)
    K_added = K_added.tolil()
    K_added[0, 1] = 1e3
    with pytest.raises(InputError, match="symmetric"):
        prestressed_modal(K, K_added.tocsr(), M, 2, solver="mumps")


@pytest.mark.gpu
def test_the_card_counts_and_gives_the_same_modes(beam):
    """cuDSS with emulated double precision, which eigen runs use, reports the negative pivots."""
    pytest.importorskip("fea.solvers.gpu")
    try:
        solver = get_solver("cudss", precision="emulated")
    except (ImportError, ToolMissingError) as exc:
        pytest.skip(f"cuDSS is not usable here: {exc}")
    try:
        card, host = beam.modes(3, -0.5, solver=solver), beam.modes(3, -0.5)
        error = abs(card.frequencies / host.frequencies - 1.0).max()
        print(f"[measured] card against host: {error:.1e} (limit 1e-9)")
        assert error < 1e-9 and card.stats["prestress"]["checked_by"] == "cudss" and card.stats["prestress"]["negative_pivots"] == 0
        assert refused("prestress_beyond_buckling", beam.K, -1.05 * beam.added.matrix, beam.M, 2, solver=solver).details["negative_pivots"] == 1
    finally:
        close_solver(solver)
