"""Perturbed pivots: counted by the backends that can, and never the quiet reason for a wrong answer.

A backend that replaces a tiny pivot factors a nearby matrix. Two small symmetric indefinite systems, both
solvable in float64:

* ``onto``: a tridiagonal matrix shifted onto one of its eigenvalues (condition 1e16). cuDSS perturbs one pivot
  in every precision; MUMPS does so only with static pivoting switched on, and pivots numerically otherwise.
* ``tiny``: a diagonal of +1 and -1 with one entry of 1e-15 and weak coupling (condition 1e15). cuDSS in emulated
  and mixed precision perturbs that pivot and its float64 loop then stops at a residual of 4e-13 with an answer
  that is 1e3 off, where an unperturbed solve is 5e-4 off: the residual says yes, the backward error says no.

The backward error used as the reference here is computed from dense arrays in this file.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from fea.core.config import settings
from fea.solvers import api, oracle
from fea.solvers.cpu import SuperLUSolver
from fea.solvers.oracle import MumpsSolver

needs_oracle = pytest.mark.skipif(not settings().oracle_python.is_file(), reason="oracle environment not installed")

TOL = 1e-10


def onto_an_eigenvalue() -> sp.csr_array:
    n = 40
    T = sp.diags_array([-np.ones(n - 1), 2.0 * np.ones(n), -np.ones(n - 1)], offsets=[-1, 0, 1]).tocsr()
    lam = np.linalg.eigvalsh(T.toarray())
    return sp.csr_array(T - lam[5] * sp.eye_array(n))


def tiny_diagonal_entry() -> sp.csr_array:
    D = sp.diags_array([np.r_[np.ones(10), 1e-15, -np.ones(9)]], offsets=[0])
    off = 1e-3 * np.ones(19)
    return sp.csr_array(D + sp.diags_array([off], offsets=[1]) + sp.diags_array([off], offsets=[-1]))


def rhs(A: sp.csr_array) -> np.ndarray:
    return A @ np.linspace(1.0, 2.0, A.shape[0])


def dense_omega(A: sp.csr_array, x: np.ndarray, b: np.ndarray) -> float:
    """Componentwise (Oettli-Prager) backward error from dense arrays: max |r_i| / (|A| |x| + |b|)_i."""
    M = A.toarray()
    r = np.abs(b - M @ x)
    den = np.abs(M) @ np.abs(x) + np.abs(b)
    return float(np.max(np.where(den > 0, r / np.where(den > 0, den, 1.0), np.where(r > 0, np.inf, 0.0))))


def dense_residual(A: sp.csr_array, x: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(b - A.toarray() @ x) / np.linalg.norm(b))


def says_perturbed(result) -> bool:
    return any("perturbed" in note and "nearby matrix" in note for note in result.notes)


@pytest.fixture(autouse=True)
def empty_pool():
    api.close_pooled_solvers()
    yield
    api.close_pooled_solvers()
    assert oracle.outstanding_shm_names() == []


# --------------------------------------------------------------------- the rule, without any real backend


class _Perturbed:
    """An exact SuperLU factor that reports perturbed pivots and spoils its answers as told."""

    exact = True

    def __init__(self, A, perturbed, spoil):
        self._f = SuperLUSolver().factorize(A)
        self.n, self._spoil = A.shape[0], spoil
        self.stats = {"precision": "fp64", "perturbed_pivots": perturbed, "inertia": None, "negative_pivots": None}

    def solve(self, b):
        return self._spoil(self._f.solve(b))

    def free(self):
        pass


class PerturbedSolver:
    name = "fake_perturbed"

    def __init__(self, perturbed, spoil=lambda x: x):
        self.perturbed, self.spoil = perturbed, spoil

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        return _Perturbed(A, self.perturbed, self.spoil)


@pytest.fixture
def no_polish(monkeypatch):
    """The float64 loop around the factor finds nothing to improve: the factor's answer is all there is."""
    monkeypatch.setattr(api.FactoredSystem, "_krylov",
                        lambda self, b, x0, maxiter, tol=None: (x0, api.KrylovInfo("gmres", False, 1, 1.0, "stagnated"), []))


def small_residual_large_backward_error():
    """x is wrong in a component that the matrix hardly sees: residual 1e-15, backward error 5e-4."""
    A = sp.csr_array(np.array([[1.0, 0.0], [0.0, 1e-12]]))
    b = A @ np.array([1.0, 1.0])
    return A, b, lambda x: x + np.array([0.0, 1e-3])


def test_a_perturbed_factor_is_not_accepted_on_its_residual_alone(no_polish):
    A, b, spoil = small_residual_large_backward_error()
    kw = {"symmetric": True, "positive_definite": False, "fallback": False}
    clean = api.solve_linear(A, b, backend=PerturbedSolver(0, spoil), **kw)
    assert clean.residual <= TOL < 1e-6 < clean.componentwise_backward_error
    assert clean.converged and clean.stats["accepted_by"] == "relative_residual"  # the standing rule, no pivots touched
    assert not says_perturbed(clean) and "perturbed_pivots" not in clean.stats

    perturbed = api.solve_linear(A, b, backend=PerturbedSolver(3, spoil), **kw)
    assert perturbed.residual == clean.residual and perturbed.componentwise_backward_error == clean.componentwise_backward_error
    assert perturbed.componentwise_backward_error == pytest.approx(dense_omega(A, perturbed.x, b), rel=1e-12)
    assert not perturbed.converged and perturbed.stats["accepted_by"] is None  # same answer, refused
    assert perturbed.stats["perturbed_pivots"] == 3 and perturbed.stats["factor"]["perturbed_pivots"] == 3
    assert says_perturbed(perturbed) and any("NOT CONVERGED" in note for note in perturbed.notes)
    assert any("3 perturbed pivots" in note and "whatever the residual" in note for note in perturbed.notes)


def test_a_perturbed_factor_with_a_good_backward_error_is_accepted_and_says_so(no_polish):
    A = onto_an_eigenvalue()
    b = rhs(A)
    result = api.solve_linear(A, b, backend=PerturbedSolver(2), symmetric=True, positive_definite=False, fallback=False)
    assert result.converged and result.stats["accepted_by"] == "relative_residual"
    assert dense_omega(A, result.x, b) <= api.DIRECT_BACKWARD_TOL and dense_residual(A, result.x, b) <= TOL
    assert says_perturbed(result) and result.stats["perturbed_pivots"] == 2  # accepted, but not silently


def test_the_fallback_takes_over_from_a_perturbed_factor(no_polish, monkeypatch):
    monkeypatch.setattr(api, "CPU_FALLBACK_ORDER_INDEFINITE", ("superlu",))
    A, b, spoil = small_residual_large_backward_error()
    result = api.solve_linear(A, b, backend=PerturbedSolver(1, spoil), symmetric=True, positive_definite=False)
    assert result.converged and result.backend == "superlu" and result.fallback_from == "fake_perturbed"
    assert dense_omega(A, result.x, b) <= api.DIRECT_BACKWARD_TOL
    assert any("fake_perturbed: not converged" in note and "perturbed pivots" in note for note in result.notes)
    assert "perturbed_pivots" not in result.stats  # the factor that answered was not perturbed


def test_the_loop_around_a_perturbed_factor_runs_to_the_backward_error(monkeypatch):
    """Without the stub: the residual target is put out of reach, so the loop stops on the backward error."""
    A, b, spoil = small_residual_large_backward_error()
    seen = {}
    original = api.FactoredSystem._krylov

    def spy(self, b, x0, maxiter, tol=None):
        seen["tol"] = tol
        return original(self, b, x0, maxiter, tol)

    monkeypatch.setattr(api.FactoredSystem, "_krylov", spy)
    solver = PerturbedSolver(1, lambda x: x * np.array([1.0, 1.0 + 1e-3]))  # a consistent, slightly wrong factor
    result = api.solve_linear(A, b, backend=solver, symmetric=True, positive_definite=False, fallback=False)
    assert seen["tol"] == api.PERTURBED_RESIDUAL_TOL
    assert result.converged and result.iterations >= 1 and says_perturbed(result)
    assert dense_omega(A, result.x, b) <= api.DIRECT_BACKWARD_TOL


def test_backward_tol_none_keeps_the_residual_test_and_still_says_so(no_polish):
    A, b, spoil = small_residual_large_backward_error()
    result = api.solve_linear(A, b, backend=PerturbedSolver(3, spoil), symmetric=True, positive_definite=False,
                              fallback=False, backward_tol=None)
    assert result.converged and result.stats["accepted_by"] == "relative_residual"  # the caller asked for the residual only
    assert says_perturbed(result) and result.stats["perturbed_pivots"] == 3


def test_backends_that_cannot_perturb_report_zero():
    A = onto_an_eigenvalue()
    factor = SuperLUSolver().factorize(A, symmetric=True, positive_definite=False)
    assert factor.stats["perturbed_pivots"] == 0
    result = api.solve_linear(A, rhs(A), backend="superlu", positive_definite=False, fallback=False)
    assert result.converged and not says_perturbed(result) and "perturbed_pivots" not in result.stats


# --------------------------------------------------------------------------------------------- MUMPS


@needs_oracle
def test_mumps_counts_a_perturbed_pivot_only_with_static_pivoting():
    A = onto_an_eigenvalue()
    b = rhs(A)
    with MumpsSolver(threads=2) as plain:
        stats = plain.factorize(A, positive_definite=False).stats
        assert stats["perturbed_pivots"] == 0 and stats["static_pivoting"] is None  # MUMPS pivots instead
        assert stats["inertia"] is not None and stats["negative_pivots"] == stats["inertia"][1]
    with MumpsSolver(threads=2, static_pivoting=0.0) as static:
        stats = static.factorize(A, positive_definite=False).stats
        assert stats["perturbed_pivots"] == 1 and stats["static_pivoting"] == 0.0
        # a perturbed factor can miscount eigenvalues next to zero: its counts are kept apart from the inertia
        assert stats["inertia"] is None and stats["negative_pivots"] is None
        assert isinstance(stats["inertia_unverified"], tuple) and sum(stats["inertia_unverified"]) == A.shape[0]
        result = api.solve_linear(A, b, backend=static, positive_definite=False, fallback=False)
        assert result.stats["factor"]["perturbed_pivots"] == 1 and result.stats["perturbed_pivots"] == 1
        assert says_perturbed(result)
        omega = dense_omega(A, result.x, b)
        assert result.converged == (omega <= api.DIRECT_BACKWARD_TOL)  # accepted exactly when the backward error allows
        assert result.converged


@needs_oracle
def test_mumps_answer_from_a_perturbed_factor_is_repaired_not_passed_on():
    """Measured: the perturbed factor alone answers with a residual of 3e-16 and an error of 1.5; a true solve
    is 5e-4 off. The residual test accepts the first; the dispatcher must not."""
    A = tiny_diagonal_entry()
    b = rhs(A)
    x_true = np.linspace(1.0, 2.0, A.shape[0])
    with MumpsSolver(threads=2, static_pivoting=0.0) as static:
        factor = static.factorize(A, positive_definite=False)
        assert factor.stats["perturbed_pivots"] == 1
        raw = factor.solve(b)
        assert dense_residual(A, raw, b) <= TOL  # passes the residual test
        assert dense_omega(A, raw, b) > 1e-14 and np.abs(raw - x_true).max() > 0.1  # and is not a solve of this matrix
        factor.free()

        result = api.solve_linear(A, b, backend=static, positive_definite=False, fallback=False)
        assert result.converged and says_perturbed(result) and result.stats["perturbed_pivots"] == 1
        assert result.iterations >= 1 and any("polished" in note for note in result.notes)  # the float64 loop did it
        assert dense_omega(A, result.x, b) <= api.DIRECT_BACKWARD_TOL
        assert np.abs(result.x - x_true).max() < 1e-2
    with MumpsSolver(threads=2) as plain:  # without static pivoting MUMPS never needs the repair
        result = api.solve_linear(A, b, backend=plain, positive_definite=False, fallback=False)
        assert result.converged and result.iterations == 0 and not says_perturbed(result)
        assert np.abs(result.x - x_true).max() < 1e-2


@needs_oracle
def test_mumps_static_pivoting_is_validated():
    from fea.core.errors import InputError

    for bad in (-1.0, float("nan"), float("inf"), "x"):
        with pytest.raises(InputError, match="static_pivoting"):
            MumpsSolver(static_pivoting=bad)


# --------------------------------------------------------------------------------------------- cuDSS


def _cudss():
    pytest.importorskip("cupy")
    if api.available_backends().get("cudss") != "ok":
        pytest.skip("cuDSS is not available on this machine")
    from fea.solvers.gpu import CudssSolver

    return CudssSolver


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["double", "emulated", "mixed"])
def test_cudss_counts_a_perturbed_pivot_and_the_answer_is_checked(precision):
    CudssSolver = _cudss()
    A = onto_an_eigenvalue()
    b = rhs(A)
    with CudssSolver(precision=precision) as solver:
        stats = solver.factorize(A, symmetric=True, positive_definite=False).stats
        assert stats["perturbed_pivots"] >= 1
        assert stats["inertia"] is None and stats["negative_pivots"] is None and isinstance(stats["inertia_unverified"], tuple)
    result = api.solve_linear(A, b, backend="cudss", precision=precision, positive_definite=False, fallback=False)
    assert result.stats["perturbed_pivots"] >= 1 and says_perturbed(result)
    omega = dense_omega(A, result.x, b)
    # the residual is at rounding level, so two ways of adding it up agree to a few per cent, not to the last digit
    assert result.componentwise_backward_error == pytest.approx(omega, rel=0.25)
    assert result.converged == (omega <= api.DIRECT_BACKWARD_TOL)
    assert result.converged and dense_residual(A, result.x, b) <= TOL


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["emulated", "mixed"])
def test_cudss_answer_from_a_perturbed_factor_is_refused_when_the_backward_error_says_no(precision):
    CudssSolver = _cudss()
    A = tiny_diagonal_entry()
    b = rhs(A)
    x_true = np.linspace(1.0, 2.0, A.shape[0])
    with CudssSolver(precision=precision) as solver:
        stats = solver.factorize(A, symmetric=True, positive_definite=False).stats
    if stats["perturbed_pivots"] == 0:
        pytest.skip("this cuDSS build did not perturb the pivot of this matrix")
    alone = api.solve_linear(A, b, backend="cudss", precision=precision, positive_definite=False, fallback=False)
    omega = dense_omega(A, alone.x, b)
    assert alone.converged == (omega <= api.DIRECT_BACKWARD_TOL)  # the rule, whatever cuDSS made of it
    assert says_perturbed(alone) and alone.stats["perturbed_pivots"] >= 1
    if not alone.converged:  # measured here: residual 4.5e-13, backward error 2.6e-10, error 1.7e3
        assert dense_residual(A, alone.x, b) <= TOL  # the residual test alone would have accepted it
        assert any("NOT CONVERGED" in note for note in alone.notes)
        assert any("perturbed pivots" in note and "whatever the residual" in note for note in alone.notes)
        assert np.abs(alone.x - x_true).max() > 1.0
    # with a fallback the answer comes from a backend that pivots, and it is the good one
    result = api.solve_linear(A, b, backend="cudss", precision=precision, positive_definite=False)
    assert result.converged and dense_omega(A, result.x, b) <= api.DIRECT_BACKWARD_TOL
    if not alone.converged:
        assert result.backend != "cudss" and result.fallback_from == "cudss"
        assert np.abs(result.x - x_true).max() < 1e-2
        assert any("cudss: not converged" in note for note in result.notes)
