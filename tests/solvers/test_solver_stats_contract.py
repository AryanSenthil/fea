"""The contract of ``fea.solvers.base`` as the CPU and oracle solvers and the dispatcher keep it.

``Factorization.stats`` has the standard keys in the standard shapes for every solver, the pivot counts are
checked against dense eigenvalues, and every ``SolveResult`` carries both backward errors with ``converged``
following the documented rule: relative residual at or below ``tol``, or componentwise backward error at
rounding level. The normwise backward error is reported and decides nothing.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from test_cpu_problems import elasticity

from fea.core.config import settings
from fea.core.errors import InputError, NotSupportedError
from fea.solvers import api, krylov
from fea.solvers.base import SOLVER_FACTORIES, backward_error, relative_residual
from fea.solvers.cpu import AmgPcgSolver, SuperLUSolver
from fea.solvers.krylov import componentwise_backward_error
from fea.solvers.oracle import CholmodSolver, MumpsSolver

needs_oracle = pytest.mark.skipif(not settings().oracle_python.is_file(), reason="oracle environment not installed")

TOL = 1e-10


@pytest.fixture(scope="module")
def block():
    return elasticity((4, 2, 2))


@pytest.fixture(scope="module")
def shifted(block):
    """K - sigma I with sigma between the 4th and 5th eigenvalue: symmetric indefinite, 4 negative eigenvalues."""
    lam = np.linalg.eigvalsh(block.A.toarray())
    sigma = 0.5 * (lam[3] + lam[4])
    return sp.csr_array(block.A - sigma * sp.eye_array(block.n)), int(np.sum(lam < sigma))


@pytest.fixture(scope="module")
def mumps():
    with MumpsSolver(threads=2) as solver:
        yield solver


@pytest.fixture(scope="module")
def cholmod():
    with CholmodSolver(threads=2) as solver:
        yield solver


def check_shapes(stats: dict, n: int) -> None:
    """The standard keys of ``Factorization.stats``, each present and of the documented type."""
    assert isinstance(stats["nnz_factor"], int) and stats["nnz_factor"] > 0
    assert isinstance(stats["memory_bytes"], int) and stats["memory_bytes"] > 0
    assert stats["ordering"] is None or isinstance(stats["ordering"], str)
    assert isinstance(stats["timings"], dict) and stats["timings"]["factor"] >= 0.0
    assert all(isinstance(v, float) for v in stats["timings"].values())
    assert stats["precision"] in ("fp64", "fp32")
    assert isinstance(stats["perturbed_pivots"], int) and stats["perturbed_pivots"] >= 0
    assert stats["negative_pivots"] is None or isinstance(stats["negative_pivots"], int)
    inertia = stats["inertia"]
    assert inertia is None or (isinstance(inertia, tuple) and len(inertia) == 3 and sum(inertia) == n)
    if inertia is not None:
        assert all(isinstance(v, int) for v in inertia) and stats["negative_pivots"] == inertia[1]


# ----------------------------------------------------------------------------------- stats: SuperLU, AMG


def test_superlu_stats_have_the_standard_shapes(block, shifted):
    A, negative = shifted
    n = block.n
    plain = SuperLUSolver().factorize(block.A).stats
    check_shapes(plain, n)
    assert plain["inertia"] is None and plain["negative_pivots"] is None  # pivots are not read by default
    spd = SuperLUSolver(check_pivots=True).factorize(block.A).stats
    check_shapes(spd, n)
    assert spd["inertia"] == (n, 0, 0) and spd["negative_pivots"] == 0
    indefinite = SuperLUSolver(check_pivots=True).factorize(A, positive_definite=False).stats
    check_shapes(indefinite, n)
    assert indefinite["inertia"] == (n - negative, negative, 0) and indefinite["nonpositive_pivots"] == negative


def test_superlu_does_not_count_what_it_cannot_know(shifted):
    A, negative = shifted
    n = A.shape[0]
    single = SuperLUSolver(dtype="float32").factorize(A, positive_definite=False).stats
    check_shapes(single, n)
    assert single["inertia"] is None and single["negative_pivots"] is None and single["precision"] == "fp32"
    assert single["inertia_unverified"] == (n - negative, negative, 0)  # reported, not vouched for
    general = SuperLUSolver(check_pivots=True).factorize(A, symmetric=False, positive_definite=False).stats
    check_shapes(general, n)
    assert general["inertia"] is None and general["negative_pivots"] is None
    # a zero diagonal forces a row interchange: the pivot signs (+, -) are then not the inertia
    swap = sp.csr_array(np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 2.0]]))
    stats = SuperLUSolver(check_pivots=True, scaling="none").factorize(swap, positive_definite=False).stats
    check_shapes(stats, 3)
    assert stats["inertia"] is None and stats["negative_pivots"] is None


def test_amg_stats_have_the_standard_shapes(block):
    stats = AmgPcgSolver(near_nullspace=block.near_nullspace).factorize(block.A).stats
    check_shapes(stats, block.n)
    assert stats["inertia"] is None and stats["negative_pivots"] is None and stats["ordering"] is None


# ------------------------------------------------------------------------------- stats: MUMPS, CHOLMOD


@needs_oracle
def test_mumps_stats_have_the_standard_shapes(mumps, block, shifted):
    A, negative = shifted
    n = block.n
    spd = mumps.factorize(block.A).stats
    check_shapes(spd, n)
    assert spd["inertia"] == (n, 0, 0) and spd["negative_pivots"] == 0
    indefinite = mumps.factorize(A, positive_definite=False).stats
    check_shapes(indefinite, n)
    assert indefinite["inertia"] == (n - negative, negative, 0)
    general = mumps.factorize(A, symmetric=False, positive_definite=False).stats
    check_shapes(general, n)
    assert general["inertia"] is None and general["negative_pivots"] is None


@needs_oracle
def test_single_precision_mumps_reports_its_counts_as_unverified(shifted):
    A, negative = shifted
    n = A.shape[0]
    with MumpsSolver(threads=2, precision="single") as solver:
        f = solver.factorize(A, positive_definite=False)
        check_shapes(f.stats, n)
        assert f.exact is False and f.stats["precision"] == "fp32"
        assert f.stats["inertia"] is None and f.stats["negative_pivots"] is None
        assert f.stats["inertia_unverified"] == (n - negative, negative, 0)


@needs_oracle
def test_cholmod_stats_have_the_standard_shapes(cholmod, block, shifted):
    A, negative = shifted
    n = block.n
    spd = cholmod.factorize(block.A).stats
    check_shapes(spd, n)
    assert spd["inertia"] == (n, 0, 0) and spd["factorization"].startswith("LL^T")
    indefinite = cholmod.factorize(A, positive_definite=False).stats
    check_shapes(indefinite, n)
    assert indefinite["inertia"] == (n - negative, negative, 0) and indefinite["factorization"] == "LDL^T simplicial"
    # not promised to be positive definite, but it is: the fast Cholesky is kept and proves it
    proven = cholmod.factorize(block.A, positive_definite=False).stats
    check_shapes(proven, n)
    assert proven["inertia"] == (n, 0, 0) and proven["factorization"].startswith("LL^T") and proven["notes"] == []


@needs_oracle
def test_cholmod_refuses_a_slow_indefinite_factorization_and_names_the_way_out(block, shifted):
    A, negative = shifted
    with CholmodSolver(threads=2, ldl_max_flops=1.0) as limited:  # any real LDL^T is above one operation
        with pytest.raises(NotSupportedError) as err:
            limited.factorize(A, positive_definite=False)
        assert "MUMPS" in err.value.hint and "ldl_max_flops=None" in err.value.hint
        assert err.value.details["flops"] > err.value.details["ldl_max_flops"] == 1.0
        # the limit is about the indefinite path only, and the worker is still usable after the refusal
        assert limited.factorize(block.A, positive_definite=False).stats["factorization"].startswith("LL^T")
    with CholmodSolver(threads=2, ldl_max_flops=None) as unlimited:
        assert unlimited.factorize(A, positive_definite=False).stats["negative_pivots"] == negative
    with pytest.raises(InputError):
        CholmodSolver(ldl_max_flops=-1.0)


@needs_oracle
@pytest.mark.parametrize("backend", ["mumps", "cholmod", "superlu", "pcg_amg"])
def test_the_dispatcher_hands_the_standard_stats_on(backend, block):
    res = api.solve_linear(block.A, block.b, backend=backend, fallback=False, near_nullspace=block.near_nullspace)
    assert res.converged and res.backend == backend
    check_shapes(res.stats["factor"], block.n)


# ----------------------------------------------------------- SolveResult: both backward errors, converged


class _Wrapped:
    """A SuperLU factor whose answers are changed by ``spoil``."""

    def __init__(self, A, spoil, exact):
        self._f = SuperLUSolver().factorize(A)
        self._spoil = spoil
        self.n, self.exact, self.stats = A.shape[0], exact, {"precision": "fp64" if exact else "fp32"}

    def solve(self, b):
        return self._spoil(self._f.solve(b))

    def free(self):
        self._f.free()


class _Spoiled:
    def __init__(self, name, spoil, exact=True):
        self.name, self._spoil, self._exact = name, spoil, exact

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        return _Wrapped(A, self._spoil, self._exact)


def check_result(res, A, b, *, tol=TOL, backward_tol=api.DEFAULT_BACKWARD_TOL) -> None:
    """Both backward errors are numbers measured against A, and ``converged`` is the documented rule."""
    assert isinstance(res.backward_error, float) and isinstance(res.componentwise_backward_error, float)
    assert res.residual == pytest.approx(relative_residual(A, res.x, b), rel=1e-12, abs=1e-300)
    assert res.backward_error == pytest.approx(backward_error(A, res.x, b), rel=1e-12, abs=1e-300)
    assert res.componentwise_backward_error == pytest.approx(componentwise_backward_error(A, res.x, b), rel=1e-9, abs=1e-300)
    assert res.stats["componentwise_backward_error"] == res.componentwise_backward_error
    direct = res.iterations == 0 or "polished" in " ".join(res.notes)
    limit = max(backward_tol, api.DIRECT_BACKWARD_TOL) if direct else backward_tol
    rule = res.residual <= tol or res.componentwise_backward_error <= limit
    assert res.converged == rule
    assert res.converged == (res.stats["accepted_by"] is not None)
    if res.stats["accepted_by"] == "relative_residual":
        assert res.residual <= tol
    if res.stats["accepted_by"] == "backward_error":
        assert res.residual > tol and res.componentwise_backward_error <= limit


def test_every_path_fills_both_backward_errors_and_follows_the_rule(block, monkeypatch):
    A, b = block.A, block.b
    B = np.column_stack([b, 2.0 * b[::-1]])
    direct = api.solve_linear(A, b, backend="superlu", fallback=False)
    check_result(direct, A, b)
    assert direct.converged and direct.stats["accepted_by"] == "relative_residual"
    blocked = api.solve_linear(A, B, backend="superlu", fallback=False)
    check_result(blocked, A, B)
    amg = api.solve_linear(A, b, backend="pcg_amg", fallback=False, near_nullspace=block.near_nullspace)
    check_result(amg, A, b)
    assert amg.converged and amg.iterations > 0
    # a low-precision factor: the float64 Krylov loop around it
    mixed = api.solve_linear(A, B, backend=_Spoiled("fp32", lambda x: x.astype(np.float32).astype(np.float64), exact=False), fallback=False)
    check_result(mixed, A, B)
    assert mixed.converged and mixed.iterations > 0 and "fp32-factor" in mixed.precision
    # an exact factor that answers sloppily: polished
    polished = api.solve_linear(A, b, backend=_Spoiled("sloppy", lambda x: x * (1.0 + 1e-6)), fallback=False)
    check_result(polished, A, b)
    assert polished.converged and any("polished" in note for note in polished.notes)
    # nothing works: the best answer comes back, measured, and not converged
    monkeypatch.setattr(api.FactoredSystem, "_krylov", lambda self, b, x0, maxiter: (x0, api.KrylovInfo("pcg", False, 1, 1.0, "stagnated"), []))
    wrong = api.solve_linear(A, b, backend=_Spoiled("ten_percent", lambda x: 0.9 * x), fallback=False)
    assert not wrong.converged and wrong.stats["accepted_by"] is None
    assert any("NOT CONVERGED" in note for note in wrong.notes)
    assert wrong.residual > TOL and wrong.componentwise_backward_error > api.DIRECT_BACKWARD_TOL
    assert isinstance(wrong.backward_error, float) and wrong.backward_error > 0.0


def test_the_normwise_backward_error_alone_never_accepts(monkeypatch):
    """A thin plate: 10 percent wrong everywhere, normwise backward error below 1e-12, and still refused."""
    p = elasticity((40, 8, 1), (0.2, 0.04, 0.0005))
    monkeypatch.setattr(api.FactoredSystem, "_krylov", lambda self, b, x0, maxiter: (x0, api.KrylovInfo("pcg", False, 1, 1.0, "stagnated"), []))
    res = api.solve_linear(p.A, p.b, backend=_Spoiled("ten_percent", lambda x: 0.9 * x), fallback=False)
    assert res.backward_error < 1e-12 and not res.converged
    assert res.componentwise_backward_error > 1e-10 and res.residual > 1e-3


def test_backward_tol_none_leaves_only_the_residual(monkeypatch):
    p = elasticity((40, 8, 1), (0.2, 0.04, 0.0005))  # a correct direct solve has a residual far above 1e-10 here
    with_omega = api.solve_linear(p.A, p.b, backend="superlu", fallback=False)
    assert with_omega.converged and with_omega.stats["accepted_by"] == "backward_error" and with_omega.residual > TOL
    monkeypatch.setattr(api, "POLISH_MAX_ITERATIONS", 1)
    without = api.solve_linear(p.A, p.b, backend="superlu", fallback=False, backward_tol=None)
    assert not without.converged and without.residual > TOL
    assert isinstance(without.componentwise_backward_error, float) and isinstance(without.backward_error, float)


def test_a_block_without_columns_is_an_empty_converged_result(block):
    res = api.solve_linear(block.A, np.zeros((block.n, 0)), backend="superlu", fallback=False)
    assert res.x.shape == (block.n, 0) and res.converged and res.backend == "superlu"
    assert (res.residual, res.backward_error, res.componentwise_backward_error) == (0.0, 0.0, 0.0)


# ----------------------------------------------- measures that must not underflow or overflow to "perfect"


def test_a_tiny_right_hand_side_is_not_read_as_zero():
    """b = 1e-200: its squared norm underflows. A solver that answers 0 has a relative residual of 1, not 0."""
    A = sp.csr_array(np.array([[1.0]]))
    b = np.array([1e-200])
    res = api.solve_linear(A, b, backend=_Spoiled("zero", np.zeros_like), fallback=False)
    assert not res.converged and res.residual == pytest.approx(1.0)  # was: converged, residual 0.0
    assert res.componentwise_backward_error == pytest.approx(1.0) and res.backward_error == pytest.approx(1.0)
    right = api.solve_linear(A, b, backend="superlu", fallback=False)
    assert right.converged and right.x[0] == pytest.approx(1e-200, rel=1e-12) and right.residual <= TOL
    m = api._Matrix(A)
    residual, normwise, omega, _ = m.measure(np.array([0.0]), b)
    assert residual == pytest.approx(1.0) and omega == pytest.approx(1.0) and normwise == pytest.approx(1.0)
    block_b = np.column_stack([np.array([1e-200]), np.array([3.0])])
    residual, _, omega, _ = m.measure(np.array([[0.0, 3.0]]), block_b)  # the worst column counts
    assert residual == pytest.approx(1.0) and omega == pytest.approx(1.0)


def test_entries_near_the_top_of_the_range_do_not_overflow_into_acceptance():
    """A = [[1e308]], b = [9e307], x = [1]: the solution is 0.9; the sums in both backward errors overflow."""
    A = sp.csr_array(np.array([[1e308]]))
    b = np.array([9e307])
    x = np.array([1.0])
    with np.errstate(over="ignore"):
        residual, normwise, omega, _ = api._Matrix(A).measure(x, b)
        assert normwise == pytest.approx(1.0 / 19.0, rel=1e-12)  # 1e307 / (1e308 + 9e307)
        assert omega == pytest.approx(1.0 / 19.0, rel=1e-12)
        assert residual == pytest.approx(1.0 / 9.0, rel=1e-12)
        assert componentwise_backward_error(A, x, b) == pytest.approx(1.0 / 19.0, rel=1e-12)
        res = api.solve_linear(A, b, backend=_Spoiled("one", np.ones_like), fallback=False)
    assert res.x[0] == pytest.approx(0.9, rel=1e-12)  # polished to the solution instead of accepted as it was
    assert res.converged and res.componentwise_backward_error <= api.DIRECT_BACKWARD_TOL


def test_omega_is_infinite_when_it_cannot_be_evaluated():
    r = np.array([np.inf, 0.0])
    assert krylov._omega(r, np.ones(2), np.ones(2), np.ones(2), np.ones(2)) == np.inf
    assert krylov._omega(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0)) == 0.0


@pytest.mark.parametrize("magnitude", [1e-200, 1e200])
@pytest.mark.parametrize("method", ["pcg", "gmres", "refinement"])
def test_krylov_loops_solve_tiny_and_huge_right_hand_sides(method, magnitude, block):
    """Before: norm(b)**2 underflowed, b counted as zero and x = 0 came back 'converged' (or overflowed to nan)."""
    f32 = SuperLUSolver(dtype="float32").factorize(block.A)
    reference = SuperLUSolver().factorize(block.A).solve(block.b)
    b = block.b * magnitude
    if method == "pcg":
        x, info = krylov.pcg(block.A, b, preconditioner=f32, tol=TOL)
    elif method == "gmres":
        x, info = krylov.gmres(block.A, b, preconditioner=f32, tol=TOL)
    else:
        x, info = krylov.iterative_refinement(block.A, b, f32, tol=TOL)
    assert info.converged and info.iterations > 0
    assert np.max(np.abs(x / magnitude - reference)) <= 1e-8 * np.max(np.abs(reference))
    same, plain = (krylov.pcg(block.A, block.b, preconditioner=f32, tol=TOL) if method == "pcg" else
                   krylov.gmres(block.A, block.b, preconditioner=f32, tol=TOL) if method == "gmres" else
                   krylov.iterative_refinement(block.A, block.b, f32, tol=TOL))
    assert plain.iterations == info.iterations  # the scaling is exact: the same iteration, scaled


def test_registry_names_are_the_ones_these_tests_cover():
    assert {"superlu", "pcg_amg", "mumps", "cholmod"} <= set(SOLVER_FACTORIES)
