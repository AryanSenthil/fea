"""New values on the same sparsity pattern: ``FactoredSystem.refactorize`` and the oracle solvers' own.

What is checked: the symbolic analysis is kept where the backend can (MUMPS, CHOLMOD's Cholesky, cuDSS), a
new factorization in the same solver follows where it cannot, a changed pattern is refused with the system
intact, a backend that fails on the new values hands over to the next one, and every solve afterwards is
measured against the new matrix. References are SciPy's direct solve of the new matrix.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from test_cpu_problems import elasticity

from fea.core.config import settings
from fea.core.errors import InputError, NotSupportedError, SolverError
from fea.solvers import api, oracle
from fea.solvers.base import relative_residual
from fea.solvers.cpu import SuperLUSolver
from fea.solvers.oracle import CholmodSolver, MumpsSolver

needs_oracle = pytest.mark.skipif(not settings().oracle_python.is_file(), reason="oracle environment not installed")

TOL = 1e-10


@pytest.fixture(scope="module")
def block():
    return elasticity((4, 2, 2))


@pytest.fixture(autouse=True)
def empty_pool():
    api.close_pooled_solvers()
    yield
    api.close_pooled_solvers()
    assert oracle.outstanding_shm_names() == []


def stiffer(A: sp.csr_array, factor: float) -> sp.csr_array:
    """The same stored entries with the diagonal scaled up: another matrix (not a multiple), still positive definite."""
    out = sp.csr_array(A.copy())
    out.setdiag(A.diagonal() * factor)
    assert out.nnz == A.nnz and np.array_equal(out.indices, A.indices)
    return out


def shifted(A: sp.csr_array) -> sp.csr_array:
    """Same pattern, symmetric indefinite: the diagonal moved down past a few eigenvalues."""
    lam = np.linalg.eigvalsh(A.toarray())
    out = sp.csr_array(A.copy())
    out.setdiag(A.diagonal() - 0.5 * (lam[3] + lam[4]))
    return out


def reference(A: sp.csr_array, b: np.ndarray) -> np.ndarray:
    return sla.spsolve(sp.csc_matrix(A), b)


def check(result, A, b) -> None:
    """The answer solves the matrix it is said to solve, and the reported residual is that matrix's."""
    assert result.converged
    x = reference(A, b)
    assert np.linalg.norm(result.x - x) <= 1e-8 * np.linalg.norm(x)
    if result.stats["measured_on"] != "cpu":  # the card adds the row products in another way: equal up to rounding
        assert result.residual <= TOL and relative_residual(A, result.x, b) <= TOL
        assert abs(result.residual - relative_residual(A, result.x, b)) <= 10.0 * result.stats["residual_floor_estimate"]
    else:
        assert result.residual == relative_residual(A, result.x, b)


# -------------------------------------------------------------------------------- analysis kept (oracle)


@needs_oracle
@pytest.mark.parametrize("backend, flags", [("mumps", {}), ("mumps", {"positive_definite": False}),
                                            ("mumps", {"symmetric": False}), ("cholmod", {})])  # fmt: skip
def test_the_worker_keeps_its_analysis(backend, flags, block):
    with api.factorize(block.A, backend=backend, fallback=False, **flags) as system:
        first = system.solve(block.b)
        check(first, block.A, block.b)
        assert "refactorize" not in first.stats and system.last_refactorize is None
        pid = first.stats["factor"]["worker_pid"]
        for count, factor in enumerate((1.3, 1.7), start=1):
            A_new = stiffer(block.A, factor)
            assert system.refactorize(A_new) is system
            result = system.solve(block.b)
            check(result, A_new, block.b)
            assert relative_residual(block.A, result.x, block.b) > 1e-3  # and it is not the old matrix's answer
            done = result.stats["refactorize"]
            assert done["mode"] == "analysis_reused" and done["reason"] is None and done["count"] == count
            assert done["backend"] == backend and done["seconds"] > 0.0
            factor_stats = result.stats["factor"]
            assert factor_stats["refactorizations"] == count and factor_stats["analysis_reused"] is True
            assert factor_stats["worker_pid"] == pid  # the same worker process
            assert factor_stats["timings"]["analyse"] == 0.0 and factor_stats["timings"]["factor"] > 0.0
            assert result.fallback_from is None and result.backend == backend
        assert system.refactorizations == 2
        assert api.WORKER_POOL.idle() == {}  # still lent to this system
    assert api.WORKER_POOL.idle()[backend].info()["live_factors"] == []  # one factor all along, freed at the end


@needs_oracle
def test_mumps_inertia_follows_the_new_values(block):
    A_new = shifted(block.A)
    negative = int(np.sum(np.linalg.eigvalsh(A_new.toarray()) < 0))
    assert negative == 4
    with api.factorize(block.A, backend="mumps", positive_definite=False, fallback=False) as system:
        assert system.stats["inertia"] == (block.n, 0, 0)
        system.refactorize(A_new)
        assert system.stats["inertia"] == (block.n - negative, negative, 0) and system.stats["negative_pivots"] == negative
        check(system.solve(block.b), A_new, block.b)
        system.refactorize(block.A)  # and back
        assert system.stats["inertia"] == (block.n, 0, 0)


# ------------------------------------------------------------------ no analysis to keep: factored anew


@pytest.mark.parametrize("backend", ["superlu", "pcg_amg"])
def test_a_backend_without_reusable_analysis_factors_anew(backend, block):
    with api.factorize(block.A, backend=backend, fallback=False, near_nullspace=block.near_nullspace) as system:
        check(system.solve(block.b), block.A, block.b) if backend == "superlu" else None
        A_new = stiffer(block.A, 1.3)
        system.refactorize(A_new)
        result = system.solve(block.b)
        assert result.converged and result.backend == backend and result.fallback_from is None
        assert result.residual == relative_residual(A_new, result.x, block.b) <= TOL
        done = result.stats["refactorize"]
        assert done["mode"] == "new_factorization" and "keeps no reusable analysis" in done["reason"]
        assert not any("refactorize" in note for note in result.notes)  # nothing failed: no warning


@needs_oracle
def test_cholmod_ldl_is_factored_anew_in_the_same_worker(block):
    """The unpivoted LDL^T is not repeated: a new factorization tries the fast Cholesky first."""
    A_indefinite = shifted(block.A)
    with api.factorize(A_indefinite, backend="cholmod", positive_definite=False, fallback=False) as system:
        assert system.stats["factorization"] == "LDL^T simplicial"
        pid = system.stats["worker_pid"]
        system.refactorize(block.A)  # positive definite now
        result = system.solve(block.b)
        check(result, block.A, block.b)
        done = result.stats["refactorize"]
        assert done["mode"] == "new_factorization" and "LDL^T" in done["reason"]
        assert result.stats["factor"]["factorization"].startswith("LL^T") and result.stats["factor"]["worker_pid"] == pid
        system.refactorize(stiffer(block.A, 1.2))  # a Cholesky factor again: its analysis is kept from here on
        assert system.last_refactorize["mode"] == "analysis_reused" and system.stats["worker_pid"] == pid


@needs_oracle
def test_cholesky_that_meets_an_indefinite_matrix_starts_over(block):
    """Not promised positive definite, factorized as LL^T, then really indefinite: LDL^T by a new factorization."""
    A_indefinite = shifted(block.A)
    with api.factorize(block.A, backend="cholmod", positive_definite=False, fallback=False) as system:
        assert system.stats["factorization"].startswith("LL^T")
        system.refactorize(A_indefinite)
        result = system.solve(block.b)
        check(result, A_indefinite, block.b)
        assert result.backend == "cholmod" and result.stats["factor"]["factorization"] == "LDL^T simplicial"
        done = result.stats["refactorize"]
        assert done["mode"] == "new_factorization" and "not_positive_definite" in done["reason"]
        assert any("refactorize of cholmod failed" in note for note in result.notes)  # a failure is never silent


# -------------------------------------------------------------------------------- pattern and state


@pytest.mark.parametrize("backend", ["superlu", pytest.param("mumps", marks=needs_oracle)])
def test_another_pattern_is_refused_and_the_system_stays_as_it_was(backend, block):
    fewer = sp.csr_array(block.A.copy())
    fewer.data[5] = 0.0
    fewer.eliminate_zeros()
    moved = sp.csr_array(block.A.copy())  # same number of entries, one of them elsewhere
    row = int(np.argmin(np.diff(moved.indptr)))
    free_column = next(c for c in range(block.n) if c not in moved.indices[moved.indptr[row]:moved.indptr[row + 1]])
    moved.indices = moved.indices.copy()
    moved.indices[moved.indptr[row]] = free_column
    moved.sort_indices()
    assert moved.nnz == block.A.nnz
    smaller = sp.csr_array(block.A[:-3, :-3])
    with api.factorize(block.A, backend=backend, fallback=False) as system:
        before = dict(system.stats)
        for other in (fewer, moved, smaller):
            with pytest.raises(InputError) as err:
                system.refactorize(other)
            assert err.value.code == "pattern_mismatch" and "factorize()" in err.value.hint
        assert system.refactorizations == 0 and system.last_refactorize is None
        assert system.stats.get("refactorizations", 0) == before.get("refactorizations", 0)
        check(system.solve(block.b), block.A, block.b)  # the old factorization, measured against the old matrix


def test_a_freed_system_cannot_refactorize(block):
    system = api.factorize(block.A, backend="superlu", fallback=False)
    system.free()
    with pytest.raises(SolverError, match="holds no factorization"):
        system.refactorize(block.A)


def test_new_values_through_the_same_arrays(block):
    """The caller changes the values in place and says so with refactorize: the measures follow."""
    A = sp.csr_array(block.A.copy())
    with api.factorize(A, backend="superlu", fallback=False) as system:
        check(system.solve(block.b), A, block.b)
        A.data *= 2.0
        system.refactorize(A)
        result = system.solve(block.b)
        check(result, A, block.b)
        np.testing.assert_allclose(result.x, 0.5 * reference(block.A, block.b), rtol=1e-8)


# ------------------------------------------------------------- acceptance is re-checked: fake backends


class _Stale:
    """A SuperLU factor of the first matrix whose ``refactorize`` does nothing (a backend that lies)."""

    exact = True

    def __init__(self, A, log):
        self._f = SuperLUSolver().factorize(A)
        self.n, self.stats, self._log = A.shape[0], {"precision": "fp64"}, log

    def solve(self, b):
        return self._f.solve(b)

    def refactorize(self, A_new):
        self._log.append("refactorize")
        return self

    def free(self):
        self._log.append("free")


class StaleSolver:
    name = "fake_stale"

    def __init__(self):
        self.log: list[str] = []

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        self.log.append("factorize")
        return _Stale(A, self.log)


def test_a_factor_that_kept_the_old_values_is_caught_by_the_new_matrix(monkeypatch, block):
    # three times the old matrix: the stale factor is then a perfect preconditioner, and its own answer is 3 times off
    A_new = sp.csr_array((3.0 * block.A.data, block.A.indices, block.A.indptr), shape=block.A.shape)
    solver = StaleSolver()
    with api.factorize(block.A, backend=solver, fallback=False) as system:
        system.refactorize(A_new)
        assert solver.log == ["factorize", "refactorize"]
        result = system.solve(block.b)
        # the stale factor answers for the old matrix; measured against the new one that is wrong, so the float64
        # loop has to do the work with the old factor as preconditioner, and says so
        check(result, A_new, block.b)
        assert result.iterations >= 1 and any("polished" in note for note in result.notes)
        assert result.stats["refactorize"]["mode"] == "analysis_reused"

        monkeypatch.setattr(api.FactoredSystem, "_krylov",
                            lambda self, b, x0, maxiter, tol=None: (x0, api.KrylovInfo("pcg", False, 1, 1.0, "stagnated"), []))
        refused = system.solve(block.b)  # without the loop the stale answer is all there is: not accepted
        assert not refused.converged and refused.stats["accepted_by"] is None
        assert refused.residual == relative_residual(A_new, refused.x, block.b) == pytest.approx(2.0, rel=1e-9)
        assert relative_residual(block.A, refused.x, block.b) < TOL  # it is the old matrix's answer


class _Brittle:
    """A SuperLU factor whose ``refactorize`` fails as told."""

    exact = True

    def __init__(self, A, owner):
        self._f = SuperLUSolver().factorize(A)
        self.n, self.stats, self._owner = A.shape[0], dict(self._f.stats), owner

    def solve(self, b):
        return self._f.solve(b)

    def refactorize(self, A_new):
        raise self._owner.refactorize_error

    def free(self):
        self._owner.freed += 1


class BrittleSolver:
    name = "fake_brittle"

    def __init__(self, refactorize_error, factorizations_allowed=10):
        self.refactorize_error, self.allowed = refactorize_error, factorizations_allowed
        self.factorized = self.freed = 0

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        if self.factorized >= self.allowed:
            raise SolverError("boom: cannot factor these values")
        self.factorized += 1
        return _Brittle(A, self)


def test_a_failed_refactorize_is_followed_by_a_new_factorization_and_a_note(block):
    A_new = stiffer(block.A, 1.3)
    solver = BrittleSolver(SolverError("pivot breakdown in the kept analysis", code="factorization_breakdown"))
    with api.factorize(block.A, backend=solver, fallback=False) as system:
        system.refactorize(A_new)
        assert (solver.factorized, solver.freed) == (2, 1)  # the old factor was freed before the new one was made
        result = system.solve(block.b)
        check(result, A_new, block.b)
        done = result.stats["refactorize"]
        assert done["mode"] == "new_factorization" and "factorization_breakdown" in done["reason"]
        assert any("refactorize of fake_brittle failed" in note and "factorized anew" in note for note in result.notes)
        assert result.fallback_from is None


def test_not_supported_is_the_quiet_way_to_say_no_analysis(block):
    solver = BrittleSolver(NotSupportedError("nothing to reuse"))
    with api.factorize(block.A, backend=solver, fallback=False) as system:
        system.refactorize(stiffer(block.A, 1.3))
        result = system.solve(block.b)
        assert result.converged and result.stats["refactorize"]["mode"] == "new_factorization"
        assert not any("refactorize" in note for note in result.notes)


def test_a_backend_that_cannot_factor_the_new_values_hands_over(monkeypatch, block):
    monkeypatch.setattr(api, "CPU_FALLBACK_ORDER", ("superlu",))
    A_new = stiffer(block.A, 1.3)
    solver = BrittleSolver(SolverError("breakdown"), factorizations_allowed=1)
    with api.factorize(block.A, backend=solver) as system:
        assert system.backend == "fake_brittle" and system.chain == ["fake_brittle", "superlu"]
        system.refactorize(A_new)
        assert system.backend == "superlu" and solver.freed == 1
        result = system.solve(block.b)
        check(result, A_new, block.b)
        assert result.backend == "superlu" and result.fallback_from == "fake_brittle"
        assert "chain moved on to superlu" in result.stats["refactorize"]["reason"]
        outcomes = [(a["backend"], a["outcome"]) for a in result.stats["attempts"]]
        assert outcomes == [("fake_brittle", "factored"), ("fake_brittle", "factor_failed"), ("superlu", "factored")]


def test_when_no_backend_can_factor_the_new_values_the_error_says_so(monkeypatch, block):
    solver = BrittleSolver(SolverError("breakdown"), factorizations_allowed=1)
    system = api.factorize(block.A, backend=solver, fallback=False)
    with pytest.raises(SolverError, match="no linear solver backend could factor the matrix") as err:
        system.refactorize(stiffer(block.A, 1.3))
    assert [a["outcome"] for a in err.value.details["attempts"]] == ["factored", "factor_failed"]
    with pytest.raises(SolverError, match="holds no factorization"):
        system.solve(block.b)
    system.free()


@needs_oracle
def test_mumps_that_loses_positive_definiteness_hands_over_down_the_real_chain(monkeypatch, block):
    monkeypatch.setattr(api, "CPU_FALLBACK_ORDER", ("superlu",))
    A_indefinite = shifted(block.A)
    with api.factorize(block.A, backend="mumps") as system:  # promised positive definite
        system.refactorize(A_indefinite)
        result = system.solve(block.b)
        check(result, A_indefinite, block.b)
        assert result.backend == "superlu" and result.fallback_from == "mumps"
        assert any("not positive definite" in note for note in result.notes)
    assert api.WORKER_POOL.idle()["mumps"].info()["live_factors"] == []  # nothing left behind in the worker


# ----------------------------------------------------------------- the oracle factorization on its own


@needs_oracle
@pytest.mark.parametrize("make", [lambda: MumpsSolver(threads=2), lambda: CholmodSolver(threads=2)], ids=["mumps", "cholmod"])
def test_oracle_refactorize_refusals_keep_the_factor_and_failures_free_it(make, block):
    fewer = sp.csr_array(block.A.copy())
    fewer.data[5] = 0.0
    fewer.eliminate_zeros()
    negated = sp.csr_array((-block.A.data, block.A.indices, block.A.indptr), shape=block.A.shape)
    with make() as solver:
        factor = solver.factorize(block.A)
        with pytest.raises(InputError) as err:
            factor.refactorize(fewer)
        assert err.value.code == "pattern_mismatch" and err.value.details["factor_kept"] is True
        with pytest.raises(InputError) as err:
            factor.refactorize(sp.csr_array(block.A[:-3, :-3]))
        assert err.value.code == "pattern_mismatch"
        np.testing.assert_allclose(factor.solve(block.b), reference(block.A, block.b), rtol=1e-8)  # still the old factor
        assert factor.refactorize(stiffer(block.A, 1.3)) is factor
        np.testing.assert_allclose(factor.solve(block.b), reference(stiffer(block.A, 1.3), block.b), rtol=1e-8)
        with pytest.raises(SolverError) as err:  # promised positive definite, and it is not
            factor.refactorize(negated)
        assert err.value.code == "not_positive_definite" and err.value.details["factor_freed"] is True
        with pytest.raises(SolverError) as err:
            factor.solve(block.b)
        assert err.value.code == "factor_lost"
        factor.free()  # safe after the loss
        assert solver.info()["live_factors"] == [] and oracle.outstanding_shm_names() == []


@needs_oracle
def test_oracle_refactorize_on_half_stored_and_csc_matrices(block):
    """The pattern is compared on what the worker reads: any storage of the same symmetric matrix will do."""
    # the condensed test matrix stores a few rounding-level entries on one side of the diagonal only: make
    # the stored pattern symmetric first, so that both triangles hold the same entries
    A = sp.csr_array(0.5 * (block.A + block.A.T))
    A_new = stiffer(A, 1.3)
    with MumpsSolver(threads=2) as solver:
        factor = solver.factorize(A)
        for form in (sp.csc_array(A_new), sp.csr_array(sp.tril(A_new)), sp.csc_array(sp.triu(A_new)),
                     sp.csc_array(sp.tril(A_new)), sp.csr_array(sp.triu(A_new))):  # fmt: skip
            factor.refactorize(form)
            np.testing.assert_allclose(factor.solve(block.b), reference(A_new, block.b), rtol=1e-8)
        assert factor.stats["refactorizations"] == 5
        one_sided = sp.csr_array(A_new.copy())  # an entry dropped on one side only is another pattern
        row = 7
        upper = [k for k in range(one_sided.indptr[row], one_sided.indptr[row + 1]) if one_sided.indices[k] > row]
        one_sided.data[upper[0]] = 0.0
        one_sided.eliminate_zeros()
        with pytest.raises(InputError) as err:
            factor.refactorize(one_sided)
        assert err.value.code == "pattern_mismatch"


# ------------------------------------------------------------------------------------------- cuDSS


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["mixed", "emulated", "double"])
def test_cudss_keeps_its_analysis_for_host_and_device_matrices(precision, block):
    cp = pytest.importorskip("cupy")
    csp = pytest.importorskip("cupyx.scipy.sparse")
    if api.available_backends().get("cudss") != "ok":
        pytest.skip("cuDSS is not available on this machine")
    A_new = stiffer(block.A, 1.3)
    with api.factorize(block.A, backend="cudss", precision=precision, fallback=False) as system:  # host matrices
        check(system.solve(block.b), block.A, block.b)
        system.refactorize(A_new)
        result = system.solve(block.b)
        check(result, A_new, block.b)
        assert result.stats["measured_on"].startswith("cuda:")
        assert result.stats["refactorize"]["mode"] == "analysis_reused" and result.stats["factor"]["refactorizations"] == 1
        assert result.backend == "cudss" and result.fallback_from is None
        with pytest.raises(InputError) as err:
            system.refactorize(sp.csr_array(block.A[:-3, :-3]))
        assert err.value.code == "pattern_mismatch"
    from fea.core.gpu import resolve_device

    device = resolve_device(None)  # the configured card
    with cp.cuda.Device(device):
        A_dev, A_new_dev = csp.csr_matrix(sp.csr_matrix(block.A)), csp.csr_matrix(sp.csr_matrix(A_new))
        downloads = []
        original = csp.csr_matrix.get
        try:
            csp.csr_matrix.get = lambda self, *a, **k: downloads.append(self.shape) or original(self, *a, **k)
            with api.factorize(A_dev, backend="cudss", precision=precision, fallback=False) as system:  # device matrices
                check(system.solve(block.b), block.A, block.b)
                system.refactorize(A_new_dev)
                result = system.solve(block.b)
                assert system._matrix._host is None
        finally:
            csp.csr_matrix.get = original
        assert downloads == []  # neither matrix went to the host
        check(result, A_new, block.b)
        assert result.stats["refactorize"]["mode"] == "analysis_reused"
        fewer = A_dev.copy()
        fewer.data[5] = 0.0
        fewer.eliminate_zeros()
        with api.factorize(A_dev, backend="cudss", precision=precision, fallback=False) as system:
            with pytest.raises(InputError) as err:
                system.refactorize(fewer)
            assert err.value.code == "pattern_mismatch"
            system.refactorize(A_new)  # a host matrix after a device one: compared on the host, then uploaded
            check(system.solve(block.b), A_new, block.b)
