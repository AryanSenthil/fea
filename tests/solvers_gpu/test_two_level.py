"""``pcg_two_level``: answers against a closed form and CHOLMOD, iteration counts, what it reports and what it refuses."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from fea.core.config import settings
from fea.core.errors import ConvergenceError, InputError, NotSupportedError, SolverError
from fea.fem.assembly import assemble_mass
from fea.solvers.api import solve_linear
from fea.solvers.low_memory import LowMemory

pytestmark = pytest.mark.gpu
pytest.importorskip("cupy")

sys.path.append(str(Path(__file__).resolve().parents[1] / "solvers"))
import low_memory_cases as lc  # noqa: E402

from fea.solvers.gpu import two_level  # noqa: E402
from fea.solvers.gpu.two_level import TwoLevelSolver  # noqa: E402

needs_oracle = pytest.mark.skipif(not settings().oracle_python.is_file(), reason="oracle environment not installed")


def solver(model, **kw) -> TwoLevelSolver:
    return TwoLevelSolver(coarse_space=model.coarse, threads=8, **kw)


def relative(model, x) -> float:
    """The relative residual, computed on the host."""
    return float(np.linalg.norm(model.f - model.K @ x) / np.linalg.norm(model.f))


def test_bar_in_tension_is_the_closed_form():
    """nu = 0 and one end held: u = F x / (E A), which the elements hold exactly."""
    model, want = lc.pulled_bar()
    with solver(model) as s:
        x = s.factorize(model.K).solve(model.f)
    assert abs(x - want).max() <= 1e-9 * abs(want).max()


# model, gate on the displacement against CHOLMOD, iterations measured when the solver was designed
CASES = {
    "block": (lc.block, 1e-8, 15),
    "plate 1/100": (lc.plate, 1e-6, 55),
    "nu 0.499": (lambda: lc.block(16, 0.499), 1e-8, 231),
    "shell 1 mm": (lambda: lc.bent_shell(1e-3), 1e-6, 87),
    "shell 5 mm": (lambda: lc.bent_shell(5e-3), 1e-6, 47),
    "tied": (lc.tied, 1e-8, 44),
}


@needs_oracle
@pytest.mark.parametrize("case", CASES)
def test_answers_and_iterations(case):
    """The answer against CHOLMOD, and at most 1.5 times the iterations of the design, in both modes.

    In the default mode the count changes a little from run to run, so the largest of four runs is taken.
    """
    make, gate, iterations = CASES[case]
    model = make()
    counts = []
    for _ in range(4):
        with solver(model) as s:
            fact = s.factorize(model.K)
            default = fact.solve(model.f)
            assert fact.last_info.converged
            counts.append(fact.last_info.iterations)
    with solver(model, deterministic=True) as s:
        fact = s.factorize(model.K)
        x = fact.solve(model.f)
        info = fact.last_info
        again = fact.solve(model.f)
        assert fact.last_info.iterations == info.iterations
    want = solve_linear(model.K, model.f, backend="cholmod", fallback=False, threads=8)
    error = abs(x - want.x).max() / abs(want.x).max()
    print(f"{case}: n {model.n:,}, {counts} iterations by default, deterministic {info.iterations} iterations, {info.reason}, residual {info.residual:.1e}, error {error:.1e}")
    assert info.converged and info.reason in ("converged", "backward_error")
    assert error <= gate and abs(default - want.x).max() <= gate * abs(want.x).max()
    assert info.iterations <= 1.5 * iterations
    assert max(counts) <= 1.5 * iterations
    assert np.array_equal(x, again)


def test_a_pass_that_ends_just_short_goes_on():
    """The plate ends its first pass with a backward error just above 1e-14: a few more steps of the same CG, no second pass."""
    model = lc.plate()
    with solver(model, deterministic=True) as s:
        fact = s.factorize(model.K)
        fact.solve(model.f)
    info = fact.last_info
    counts = [count for count, _ in info.true_residuals]
    assert info.reason == "backward_error" and len(counts) == 3
    assert counts[2] - counts[1] <= 0.25 * counts[1]  # a second pass took half as many as the first


def test_the_true_residual_is_reported_beside_the_claimed_one():
    """On a plate CG claims a residual that float64 cannot reach; the solver reports the one computed anew."""
    model = lc.plate(26)
    with solver(model) as s:
        fact = s.factorize(model.K)
        x = fact.solve(model.f)
    info, true = fact.last_info, relative(model, x)
    assert info.history[-1] <= 1e-10 < true  # what CG claims, and what NumPy finds
    assert info.reason == "backward_error" and info.componentwise_backward_error <= 1e-14
    assert 0.3 * true <= info.residual <= 3.0 * true
    assert fact.stats["last_solve"]["claimed_residual"] == info.history[-1]
    assert fact.stats["last_solve"]["residual"] == info.residual


def test_an_iteration_limit_is_a_named_stop():
    model = lc.block(6)
    with solver(model, maxiter=5) as s, pytest.raises(ConvergenceError) as err:
        s.factorize(model.K).solve(model.f)
    assert err.value.code == "low_memory_not_converged"
    assert err.value.details["reason"] == "max_iterations" and err.value.details["iterations"] == 5
    with solver(model, maxiter=5, strict=False) as s:
        fact = s.factorize(model.K)
        fact.solve(model.f)
        assert not fact.last_info.converged and fact.last_info.reason == "max_iterations"


def test_an_unreachable_target_stagnates_by_name():
    model = lc.block(4)
    with solver(model, tol=1e-30, backward_tol=1e-25, strict=False) as s:
        fact = s.factorize(model.K)
        fact.solve(model.f)
    assert not fact.last_info.converged and fact.last_info.reason == "stagnated"


# ------------------------------------------------------------------------- matrices that are not positive definite


def test_refused_by_the_flags():
    model = lc.block(3)
    for flags in ({"symmetric": False}, {"positive_definite": False}, {"symmetric": False, "positive_definite": False}):
        with solver(model) as s, pytest.raises(NotSupportedError) as err:
            s.factorize(model.K, **flags)
        assert err.value.code == "iterative_needs_spd" and "cudss" in err.value.hint and "mumps" in err.value.hint


@pytest.fixture(scope="module")
def shifted():
    """A held beam, its mass matrix and its first eigenvalue (from ARPACK)."""
    model = lc.held(lc.box_mesh((1.0, 0.1, 0.1), (16, 2, 2)))
    M = sp.csr_array(model.constraints.reduce_matrix(assemble_mass(model.mesh, {1: lc.steel()})))
    first = float(sla.eigsh(sp.csc_matrix(model.K), k=1, M=sp.csc_matrix(M), sigma=0.0, return_eigenvectors=False)[0])
    return model, M, first


def test_below_the_first_eigenvalue_it_answers(shifted):
    model, M, first = shifted
    A = sp.csr_array(model.K - 0.99 * first * M)
    want = sla.spsolve(sp.csc_matrix(A), model.f)
    with solver(model) as s:
        x = s.factorize(A).solve(model.f)
    assert abs(x - want).max() <= 1e-7 * abs(want).max()  # the matrix is 100 times worse conditioned than K


@pytest.mark.parametrize("times", [1.01, 1.05, 1.5, 3.0])
def test_beyond_it_no_answer(shifted, times):
    """K - s M promised positive definite, and it is not: stopped by p.Ap or by the coarse factor, never answered."""
    model, M, first = shifted
    A = sp.csr_array(model.K - times * first * M)
    with solver(model) as s, pytest.raises(SolverError) as err:
        s.factorize(A).solve(model.f)
    stopped = err.value.details.get("reason") if err.value.code == "low_memory_not_converged" else err.value.code
    assert stopped in ("indefinite", "factorization_breakdown", "not_positive_definite")


def test_a_diagonal_that_is_not_positive():
    model = lc.block(3)
    A = model.K.copy()
    A.setdiag(np.where(np.arange(model.n) == 5, -1.0, A.diagonal()))
    with solver(model) as s, pytest.raises(SolverError) as err:
        s.factorize(A)
    assert err.value.code == "not_positive_definite"


# ------------------------------------------------------------------------------------------- input and contract


def test_the_coarse_space_is_needed():
    model = lc.block(3)
    with TwoLevelSolver() as s, pytest.raises(InputError) as err:
        s.factorize(model.K)
    assert err.value.code == "coarse_space_missing" and "pcg_amg" in err.value.hint
    with TwoLevelSolver(coarse_space=sp.identity(7, format="csr")) as s, pytest.raises(InputError, match="rows"):
        s.factorize(model.K)


def test_too_many_entries_for_32_bit_indices(monkeypatch):
    model = lc.block(3)
    monkeypatch.setattr(two_level, "MAX_INT32", model.K.nnz)
    with solver(model) as s, pytest.raises(NotSupportedError) as err:
        s.factorize(model.K)
    assert err.value.code == "too_many_entries"


def test_a_memory_limit_is_respected():
    model = lc.block(6)
    limit = two_level.matrix_bytes(model.K.nnz, model.n)
    with solver(model, memory_limit_bytes=limit) as s, pytest.raises(SolverError) as err:
        s.factorize(model.K)
    d = err.value.details
    assert err.value.code == "gpu_out_of_memory" and d["needed_bytes"] == 2 * limit and d["available_bytes"] == limit


class _Peak:
    """The most memory of CuPy's pool in use while a block of code ran, beyond what was in use before."""

    def __enter__(self):
        import cupy as cp

        pool = cp.get_default_memory_pool()
        pool.free_all_blocks()
        self.before, self.bytes, owner = pool.used_bytes(), 0, self

        class Hook(cp.cuda.memory_hook.MemoryHook):
            name = "peak"

            def malloc_postprocess(self, **_):
                owner.bytes = max(owner.bytes, pool.used_bytes() - owner.before)

        self.hook = Hook()
        self.hook.__enter__()
        return self

    def __exit__(self, *exc):
        self.hook.__exit__(*exc)


@pytest.mark.parametrize("on_card", [False, True])
def test_the_memory_it_takes_is_the_memory_it_asks_for(on_card):
    """The peak on the card stays below the number of the check, and the number that is reported is not below the peak."""
    import cupyx.scipy.sparse as csp

    model = lc.block(14)
    one = two_level.matrix_bytes(model.K.nnz, model.n)
    A = csp.csr_matrix(sp.csr_matrix(model.K)) if on_card else model.K
    with solver(model) as s, _Peak() as peak:
        fact = s.factorize(A)
        fact.solve(model.f)
        coarse = fact._coarse.stats
        rest = fact.stats["memory_bytes"] - coarse["memory_bytes"]
    own = peak.bytes + (one if on_card else 0)  # the caller's matrix is used as it is
    assert one < own <= 1.05 * rest + coarse["memory_bytes"]
    assert own + coarse["cudss_estimates"]["peak_device_bytes"] <= 1.1 * two_level.MATRIX_MEMORY_FACTOR * one


def test_a_memory_limit_holds_for_everything_together():
    """Room for the matrix twice over, and not for the coarse factor beside what the rest takes (a deterministic one is large)."""
    model = lc.block(14)
    P, one = model.coarse(), two_level.matrix_bytes(model.K.nnz, model.n)
    own = two_level.own_bytes(model.n, model.K.nnz, P.nnz)
    with solver(model, deterministic=True) as s:
        coarse = s.factorize(model.K)._coarse.stats["cudss_estimates"]["peak_device_bytes"]
    limit = max(int(two_level.MATRIX_MEMORY_FACTOR * one), own + coarse // 2)
    print(f"in sizes of the matrix: the rest {own / one:.2f}, the coarse factor {coarse / one:.2f}, the limit {limit / one:.2f}")
    assert limit < own + coarse
    with solver(model, deterministic=True, memory_limit_bytes=limit) as s, pytest.raises(SolverError) as err:
        s.factorize(model.K)
    assert err.value.code == "gpu_out_of_memory" and err.value.details["available_bytes"] == limit - own
    with solver(model, deterministic=True, memory_limit_bytes=own + coarse) as s:
        assert s.factorize(model.K).solve(model.f).any()


def test_blocks_vectors_and_zeros():
    model = lc.block(4)
    B = np.column_stack([model.f, np.zeros(model.n), 1e-160 * model.f, np.arange(model.n, dtype=np.float64)])
    with solver(model) as s:
        fact = s.factorize(model.K)
        X = fact.solve(B)
        info = fact.last_info
        assert len(info.per_rhs) == 4 and info.converged and info.iterations == max(i.iterations for i in info.per_rhs)
        assert X.shape == B.shape and not X[:, 1].any()
        for k in (0, 3):
            assert np.linalg.norm(B[:, k] - model.K @ X[:, k]) <= 1.01e-10 * np.linalg.norm(B[:, k])
        np.testing.assert_allclose(X[:, 2] * 1e160, X[:, 0], rtol=0, atol=1e-9 * abs(X[:, 0]).max())
        with pytest.raises(InputError):
            fact.solve(np.ones(model.n + 1))
        with pytest.raises(InputError):
            fact.solve(np.full(model.n, np.nan))
        fact.free()
        fact.free()
        with pytest.raises(SolverError):
            fact.solve(model.f)


def test_the_contract_of_factorization_stats():
    model = lc.block(4)
    with solver(model) as s:
        fact = s.factorize(model.K)
        fact.solve(model.f)
        stats = fact.stats
    assert isinstance(stats["nnz_factor"], int) and stats["nnz_factor"] > 0
    assert isinstance(stats["memory_bytes"], int) and stats["memory_bytes"] > two_level.matrix_bytes(model.K.nnz, model.n)
    assert isinstance(stats["ordering"], str) and stats["precision"] == "fp64" and stats["perturbed_pivots"] == 0
    assert stats["negative_pivots"] is None and stats["inertia"] is None
    assert stats["timings"]["factor"] >= 0.0 and all(isinstance(v, float) for v in stats["timings"].values())
    assert stats["coarse_unknowns"] == model.coarse().shape[1] and stats["coarse_precision"] == "fp32"
    assert not hasattr(fact, "solve_refined")  # the dispatcher would run it with the settings of a direct factor


def test_through_the_front_door_by_name():
    """Host and card matrix; the label says two-level; a missed tolerance hands over to a direct solver, as for pcg_amg."""
    import cupyx.scipy.sparse as csp

    model = lc.block(4)
    for A in (model.K, csp.csr_matrix(sp.csr_matrix(model.K))):
        r = solve_linear(A, model.f, backend="pcg_two_level", low_memory=model.low_memory, fallback=False)
        assert r.converged and r.backend == "pcg_two_level" and r.precision == "fp64-two-level-pcg" and r.fallback_from is None
        assert relative(model, r.x) <= 1.01e-10 and "low_memory" not in r.stats


@pytest.mark.parametrize("fallback", [True, False])
@pytest.mark.parametrize("low_memory", [None, "eigen", LowMemory(near_nullspace=lambda: np.ones((3, 6)))])
def test_named_without_a_coarse_space_it_is_refused(fallback, low_memory):
    """It can never have run, so no other solver answers in its place."""
    model = lc.block(3)
    with pytest.raises(InputError) as err:
        solve_linear(model.K, model.f, backend="pcg_two_level", low_memory=low_memory, fallback=fallback)
    assert err.value.code == "coarse_space_missing" and "pcg_amg" in err.value.hint
