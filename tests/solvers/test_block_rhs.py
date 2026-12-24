"""Several right-hand sides at once: a block goes to the factorization as a block, also inside the float64
Krylov loops, and the answers are those of the columns solved one by one."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse.linalg as sla
from test_cpu_problems import elasticity, thin_plate

from fea.core.config import settings
from fea.solvers import api, krylov
from fea.solvers.cpu import SuperLUSolver
from fea.solvers.oracle import MumpsSolver, OracleWorker

needs_oracle = pytest.mark.skipif(not settings().oracle_python.is_file(), reason="oracle environment not installed")

TOL = 1e-10
#: Block and column-by-column answers differ only by the rounding of a block triangular solve.
AGREE = 1e-10


@pytest.fixture(scope="module")
def block():
    return elasticity((8, 3, 3))


@pytest.fixture(scope="module")
def rhs(block):
    """Five columns: two loads, a zero column, a multiple of the first, and noise."""
    rng = np.random.default_rng(7)
    return np.column_stack([block.b, rng.standard_normal(block.n), np.zeros(block.n), 3.0 * block.b,
                            rng.standard_normal(block.n)])


class CountingFactor:
    """A SuperLU factor that records the shape of every right-hand side it is given."""

    def __init__(self, A, *, exact: bool):
        self._f = SuperLUSolver(dtype="float64" if exact else "float32").factorize(A)
        self.n, self.exact = A.shape[0], exact
        self.stats = {"precision": "fp64" if exact else "fp32"}
        self.shapes: list[tuple[int, ...]] = []

    def solve(self, b):
        self.shapes.append(b.shape)
        return self._f.solve(b)

    def free(self):
        pass

    @property
    def columns(self) -> int:
        return sum(1 if len(shape) == 1 else shape[1] for shape in self.shapes)


class CountingSolver:
    name = "counting"

    def __init__(self, *, exact: bool):
        self.exact = exact
        self.factors: list[CountingFactor] = []

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        self.factors.append(CountingFactor(A, exact=self.exact))
        return self.factors[-1]


def columns_one_by_one(method, A, B, **kw):
    X = np.zeros_like(B)
    infos = []
    for k in range(B.shape[1]):
        X[:, k], info = method(A, np.ascontiguousarray(B[:, k]), **kw)
        infos.append(info)
    return X, infos


def worst_difference(X, Y) -> float:
    scale = np.abs(Y).max(axis=0)
    return float(np.max(np.abs(X - Y).max(axis=0) / np.where(scale > 0, scale, 1.0)))


# ------------------------------------------------------------------------------------------ dispatcher


def test_a_direct_solve_hands_the_block_over_in_one_call(block, rhs):
    solver = CountingSolver(exact=True)
    res = api.solve_linear(block.A, rhs, backend=solver, fallback=False)
    assert res.converged and res.x.shape == rhs.shape and res.iterations == 0
    assert solver.factors[0].shapes == [rhs.shape]


def test_the_mixed_precision_loop_solves_the_block_in_block_calls(block, rhs):
    """One factor call per iteration for the whole block; before, one per iteration and column."""
    solver = CountingSolver(exact=False)
    res = api.solve_linear(block.A, rhs, backend=solver, fallback=False)
    factor = solver.factors[0]
    assert res.converged and res.residual <= TOL and "fp32-factor+fp64-pcg" in res.precision
    k = res.stats["krylov"]
    assert k["n_rhs"] == 5 and k["total_iterations"] > res.iterations  # several columns iterated
    assert len(factor.shapes) == res.iterations  # was: total_iterations
    assert factor.columns == k["total_iterations"]  # the same work, in fewer calls
    assert factor.shapes[0] == (block.n, 4)  # the zero column needs no solve
    reference = SuperLUSolver().factorize(block.A).solve(rhs)
    assert worst_difference(res.x, reference) <= 1e-8
    assert np.all(res.x[:, 2] == 0.0)


def test_a_single_right_hand_side_reaches_the_factor_as_a_vector(block):
    for b in (block.b, block.b[:, None]):
        solver = CountingSolver(exact=False)
        res = api.solve_linear(block.A, b, backend=solver, fallback=False)
        assert res.converged and res.x.shape == b.shape
        assert all(len(shape) == 1 for shape in solver.factors[0].shapes)


def test_measuring_a_block_gives_the_worst_column(block, rhs):
    m = api._Matrix(block.A)
    X = SuperLUSolver(dtype="float32").factorize(block.A).solve(rhs)  # float32 accuracy: every measure is non-trivial
    whole = m.measure(X, rhs)
    single = [m.measure(X[:, k], rhs[:, k]) for k in range(rhs.shape[1])]
    for i in range(4):
        assert whole[i] == pytest.approx(max(s[i] for s in single), rel=1e-12)
    assert whole[0] > 1e-9 and whole[2] > 1e-12


@needs_oracle
def test_mumps_gets_the_block_in_one_request_per_iteration(block, rhs, monkeypatch):
    solves: list[int] = []
    request = OracleWorker.request

    def counting(self, cmd, *args, **kwargs):
        if cmd == "solve":
            solves.append(kwargs["rhs"]["shape"][1])
        return request(self, cmd, *args, **kwargs)

    monkeypatch.setattr(OracleWorker, "request", counting)
    with MumpsSolver(threads=2) as exact:
        res = api.solve_linear(block.A, rhs, backend=exact, fallback=False)
        assert res.converged and solves == [5] and res.stats["factor"]["last_nrhs"] == 5
    solves.clear()
    with MumpsSolver(threads=2, precision="single") as single:
        res = api.solve_linear(block.A, rhs, backend=single, fallback=False)
        assert res.converged and res.residual <= TOL and res.iterations > 0
        assert len(solves) == res.iterations and solves[0] == 4  # one round trip per iteration, not per column
        assert sum(solves) == res.stats["krylov"]["total_iterations"]


# ---------------------------------------------------------------------------------------- Krylov loops


@pytest.mark.parametrize("method", [krylov.pcg, krylov.gmres])
def test_block_and_column_by_column_answers_agree(method, block, rhs):
    f32 = CountingFactor(block.A, exact=False)
    X, info = method(block.A, rhs, preconditioner=f32, tol=TOL)
    Y, infos = columns_one_by_one(method, block.A, rhs, preconditioner=SuperLUSolver(dtype="float32").factorize(block.A), tol=TOL)
    assert info.converged and all(i.converged for i in infos)
    assert [i.iterations for i in info.per_rhs] == [i.iterations for i in infos]
    assert worst_difference(X, Y) <= AGREE
    assert info.iterations == max(i.iterations for i in infos) and info.per_rhs[2].iterations == 0
    assert len(f32.shapes) == info.iterations and f32.columns == sum(i.iterations for i in infos)


def test_refinement_takes_the_block_too(block, rhs):
    f32 = CountingFactor(block.A, exact=False)
    X, info = krylov.iterative_refinement(block.A, rhs, f32, tol=TOL)
    Y, infos = columns_one_by_one(lambda A, b, **kw: krylov.iterative_refinement(A, b, SuperLUSolver(dtype="float32").factorize(A), **kw),
                                  block.A, rhs, tol=TOL)
    assert info.converged and worst_difference(X, Y) <= AGREE
    assert len(f32.shapes) == info.iterations and f32.shapes[0] == (block.n, 4)


def test_columns_that_finish_early_leave_the_block():
    """A thin plate: the columns need different numbers of iterations, and the block shrinks as they finish."""
    plate = thin_plate()
    rng = np.random.default_rng(3)
    B = np.column_stack([plate.b, rng.standard_normal(plate.n) * np.abs(plate.b).max(), plate.b[::-1].copy()])
    f32 = CountingFactor(plate.A, exact=False)
    X, info = krylov.pcg(plate.A, B, preconditioner=f32, tol=TOL, backward_tol=1e-14)
    Y, infos = columns_one_by_one(krylov.pcg, plate.A, B, preconditioner=SuperLUSolver(dtype="float32").factorize(plate.A),
                                  tol=TOL, backward_tol=1e-14)
    its = [i.iterations for i in info.per_rhs]
    assert info.converged and its == [i.iterations for i in infos] and len(set(its)) > 1
    assert worst_difference(X, Y) <= AGREE
    widths = [1 if len(shape) == 1 else shape[1] for shape in f32.shapes]
    assert widths[0] == 3 and widths[-1] < 3 and widths == sorted(widths, reverse=True)
    assert sum(widths) == sum(its) and len(widths) == max(its)
    assert info.componentwise_backward_error == max(i.componentwise_backward_error for i in info.per_rhs)


def test_the_memory_budget_splits_a_block_into_groups(block, rhs, monkeypatch):
    monkeypatch.setattr(krylov, "BLOCK_MEMORY_BYTES", 2 * 6 * block.n * 8)  # room for two PCG columns
    f32 = CountingFactor(block.A, exact=False)
    X, info = krylov.pcg(block.A, rhs, preconditioner=f32, tol=TOL)
    assert info.converged and max(1 if len(s) == 1 else s[1] for s in f32.shapes) == 2
    monkeypatch.undo()
    Y, _ = krylov.pcg(block.A, rhs, preconditioner=SuperLUSolver(dtype="float32").factorize(block.A), tol=TOL)
    assert worst_difference(X, Y) <= AGREE and [i.iterations for i in info.per_rhs][2] == 0


def test_operators_without_a_block_form_get_one_vector_at_a_time(block, rhs):
    exact = SuperLUSolver(dtype="float32").factorize(block.A)
    seen: list[int] = []

    def preconditioner(v):
        seen.append(v.ndim)
        return exact.solve(v)

    def matvec(v):
        seen.append(v.ndim)
        return block.A @ v

    X, info = krylov.pcg(matvec, rhs, preconditioner=preconditioner, tol=TOL)
    assert info.converged and set(seen) == {1}
    op = sla.LinearOperator(block.A.shape, matvec=lambda v: block.A @ v)  # matmat built from matvec by SciPy
    Y, info = krylov.gmres(op, rhs, preconditioner=exact, tol=TOL)
    assert info.converged and worst_difference(Y, X) <= 1e-8


def test_a_solver_that_rejects_blocks_is_used_one_vector_at_a_time(block, rhs):
    """An object with ``solve`` that only takes vectors, against the contract: the loop falls back and goes on."""
    f32 = SuperLUSolver(dtype="float32").factorize(block.A)
    shapes: list[tuple[int, ...]] = []

    class VectorsOnly:
        def solve(self, b):
            shapes.append(b.shape)
            if b.ndim != 1:
                raise ValueError("vectors only")
            return f32.solve(b)

    X, info = krylov.pcg(block.A, rhs, preconditioner=VectorsOnly(), tol=TOL)
    Y, _ = krylov.pcg(block.A, rhs, preconditioner=f32, tol=TOL)
    assert info.converged and worst_difference(X, Y) <= AGREE
    assert shapes[0] == (block.n, 4) and all(len(s) == 1 for s in shapes[1:])  # tried once as a block


def test_an_empty_block_is_an_empty_answer(block):
    X, info = krylov.pcg(block.A, np.zeros((block.n, 0)), tol=TOL)
    assert X.shape == (block.n, 0) and info.converged and info.iterations == 0
