"""fea.solvers.cpu: SuperLU and AMG-PCG on scikit-fem P2 elasticity and Laplace matrices."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from test_cpu_problems import elasticity, laplace_box, thin_plate

from fea.core.config import settings
from fea.core.errors import ConvergenceError, InputError, SolverError, ToolMissingError
from fea.solvers import api
from fea.solvers.base import Factorization, LinearSolver, get_solver, relative_residual
from fea.solvers.cpu import (
    PYAMG_WRITTEN_FOR,
    AmgPcgSolver,
    SuperLUSolver,
    _cycle_operator,
    _whole_nodes,
    rigid_body_modes,
)
from fea.solvers.krylov import componentwise_backward_error

TOL = 1e-10
AGREE = 1e-8  # SuperLU and AMG-PCG solutions, relative 2-norm difference
BACKWARD_TOL = 1e-14
AMG_GROWTH_LIMIT = 1.30  # the plan's limit on iteration growth from about 50k to 400k dofs


@pytest.fixture(scope="module")
def block():
    return elasticity((10, 4, 4))


@pytest.fixture(scope="module")
def laplace():
    return laplace_box((10, 10, 10))


def diff(x, y):
    return np.linalg.norm(x - y) / np.linalg.norm(y)


def test_contract_types(block):
    for solver in (SuperLUSolver(), AmgPcgSolver(near_nullspace=block.near_nullspace)):
        assert isinstance(solver, LinearSolver)
        f = solver.factorize(block.A)
        assert isinstance(f, Factorization)
        assert f.n == block.n and f.exact
        assert "factor" in f.stats["timings"]
        f.free()
        f.free()  # safe twice
        with pytest.raises(SolverError):
            f.solve(block.b)


def test_rigid_body_modes_span_the_null_space():
    p = elasticity((4, 2, 2))
    nodes = p.info["B_full"]  # skfem interleaves x, y, z per point: dof = 3 * point + component
    from skfem import Basis, ElementTetP2, ElementVector, MeshTet

    mesh = MeshTet.init_tensor(*(np.linspace(0.0, s, c + 1) for s, c in zip((1.0, 0.3, 0.3), (4, 2, 2), strict=True)))
    points = Basis(mesh, ElementVector(ElementTetP2())).doflocs[:, ::3].T
    B = rigid_body_modes(points)
    np.testing.assert_allclose(B, nodes, atol=1e-15)
    K = p.info["K_full"]
    assert np.abs(K @ B).max() <= 1e-13 * abs(K).max() * np.abs(B).max()
    assert np.linalg.matrix_rank(B) == 6
    with pytest.raises(InputError):
        rigid_body_modes(np.zeros((4, 2)))


@pytest.mark.parametrize("name", ["block", "laplace"])
def test_superlu_and_amg_reach_tolerance_and_agree(name, request):
    p = request.getfixturevalue(name)
    lu = SuperLUSolver().factorize(p.A)
    x_lu = lu.solve(p.b)
    amg = AmgPcgSolver(near_nullspace=p.near_nullspace).factorize(p.A)
    x_amg = amg.solve(p.b)
    r_lu, r_amg = relative_residual(p.A, x_lu, p.b), relative_residual(p.A, x_amg, p.b)
    print(f"{p.name} n={p.n}: superlu residual {r_lu:.1e}, amg-pcg residual {r_amg:.1e} in "
          f"{amg.last_info.iterations} iterations, levels {amg.stats['level_sizes']}, difference {diff(x_amg, x_lu):.1e}")
    assert r_lu <= TOL
    assert r_amg <= TOL
    assert amg.last_info.converged and amg.last_info.reason == "converged"
    assert diff(x_amg, x_lu) <= AGREE
    assert lu.stats["nnz_factor"] > p.A.nnz
    assert amg.stats["block_size"] == (3 if p.near_nullspace is not None else 1)


def test_superlu_multiple_rhs_and_shapes(block):
    f = SuperLUSolver().factorize(block.A)
    B = np.column_stack([block.b, -block.b, np.ones(block.n)])
    X = f.solve(B)
    assert X.shape == B.shape and X.dtype == np.float64
    assert relative_residual(block.A, X, B) <= TOL
    np.testing.assert_allclose(X[:, 1], -X[:, 0], rtol=0, atol=1e-14 * np.abs(X[:, 0]).max())
    with pytest.raises(InputError):
        f.solve(np.ones(block.n + 1))


def test_superlu_is_deterministic(block):
    x1 = SuperLUSolver().factorize(block.A).solve(block.b)
    x2 = SuperLUSolver().factorize(block.A).solve(block.b)
    np.testing.assert_array_equal(x1, x2)


def test_superlu_unscaled_and_general_modes(block):
    x_ref = SuperLUSolver().factorize(block.A).solve(block.b)
    for kw in ({"scaling": "none"}, {}):
        s = SuperLUSolver(**kw)
        f = s.factorize(block.A, symmetric=bool(kw), positive_definite=bool(kw))
        x = f.solve(block.b)
        assert relative_residual(block.A, x, block.b) <= TOL
        assert diff(x, x_ref) <= AGREE
    f = SuperLUSolver().factorize(block.A, symmetric=False, positive_definite=False)
    assert f.stats["ordering"] == "COLAMD" and f.stats["pivot_threshold"] == 1.0


def test_superlu_float32_is_a_preconditioner_only(block):
    f = SuperLUSolver(dtype="float32").factorize(block.A)
    assert not f.exact
    assert f.stats["precision"] == "fp32"
    x = f.solve(block.b)
    assert x.dtype == np.float64
    assert 1e-10 < relative_residual(block.A, x, block.b) < 1e-2  # an approximation, measured about 1e-6


def test_superlu_thin_wall_is_backward_stable():
    p = thin_plate()
    x = SuperLUSolver().factorize(p.A).solve(p.b)
    assert componentwise_backward_error(p.A, x, p.b) <= BACKWARD_TOL


def test_superlu_singular_matrix_raises():
    A = sp.csr_array(sp.diags_array([1.0, 2.0, 0.0, 4.0]))
    with pytest.raises(SolverError) as err:
        SuperLUSolver().factorize(A)
    assert err.value.code == "singular_matrix"


def test_bad_inputs():
    with pytest.raises(InputError):
        SuperLUSolver(dtype="float16")
    with pytest.raises(InputError):
        SuperLUSolver().factorize(np.eye(3))
    with pytest.raises(InputError):
        SuperLUSolver().factorize(sp.csr_array(np.ones((2, 3))))
    with pytest.raises(InputError):
        AmgPcgSolver(amg={"bogus": 1})
    with pytest.raises(InputError):
        AmgPcgSolver(near_nullspace=np.ones((9, 6))).factorize(sp.csr_array(sp.eye_array(12)))


def test_amg_cycle_matches_pyamg_preconditioner(block):
    f = AmgPcgSolver(near_nullspace=block.near_nullspace).factorize(block.A)
    ml = f._ml
    r = np.random.default_rng(1).standard_normal(block.n)
    ours = _cycle_operator(ml, "V")(r)
    theirs = ml.aspreconditioner(cycle="V") @ r
    np.testing.assert_allclose(ours, theirs, rtol=1e-12, atol=1e-12 * np.abs(theirs).max())


def test_a_pyamg_without_its_private_cycle_is_refused_with_both_versions(block, monkeypatch):
    """The cycle is a private method of pyamg. Without it the solver names the pyamg that is there and the one it needs."""
    from importlib.metadata import version

    from pyamg import MultilevelSolver

    installed = version("pyamg")
    built = AmgPcgSolver(near_nullspace=block.near_nullspace).factorize(block.A)  # a hierarchy from before
    monkeypatch.delattr(MultilevelSolver, "_MultilevelSolver__solve")
    for call in (AmgPcgSolver, lambda: get_solver("pcg_amg"), lambda: _cycle_operator(built._ml, "V")):
        with pytest.raises(ToolMissingError) as err:
            call()
        assert err.value.code == "tool_missing"
        assert err.value.details == {"package": "pyamg", "installed": installed, "written_for": PYAMG_WRITTEN_FOR,
                                     "missing": "MultilevelSolver._MultilevelSolver__solve"}
        assert f"pyamg {installed} is installed" in err.value.message
        assert f"written for pyamg {PYAMG_WRITTEN_FOR}" in err.value.message
        assert f"pyamg=={PYAMG_WRITTEN_FOR}" in err.value.hint
    # the front door reports the same words and goes on with the next backend
    res = api.solve_linear(block.A, block.b, backend="pcg_amg", near_nullspace=block.near_nullspace)
    assert res.converged and res.backend != "pcg_amg" and res.fallback_from == "pcg_amg"
    assert relative_residual(block.A, res.x, block.b) <= TOL
    assert any(note.startswith(f"pcg_amg: unavailable: tool_missing: pyamg {installed} is installed") for note in res.notes)
    with pytest.raises(SolverError) as none_left:
        api.solve_linear(block.A, block.b, backend="pcg_amg", fallback=False, near_nullspace=block.near_nullspace)
    assert f"written for pyamg {PYAMG_WRITTEN_FOR}" in none_left.value.details["attempts"][0]["reason"]


def test_the_pyamg_the_cycle_was_written_for_is_the_pinned_one():
    """A new pin in pyproject.toml means the private cycle has to be read again; then ``PYAMG_WRITTEN_FOR`` follows."""
    import tomllib

    pins = tomllib.loads((settings().root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    assert f"pyamg=={PYAMG_WRITTEN_FOR}" in pins


def test_amg_without_near_nullspace_is_worse(block):
    """The rigid-body modes matter: without them SA uses constants per component."""
    with_b = AmgPcgSolver(near_nullspace=block.near_nullspace).factorize(block.A)
    with_b.solve(block.b)
    without = AmgPcgSolver(block_size=3).factorize(block.A)
    without.solve(block.b)
    print(f"AMG iterations with rigid-body modes {with_b.last_info.iterations}, "
          f"with constants only {without.last_info.iterations}")
    assert with_b.last_info.iterations < without.last_info.iterations


def test_amg_strict_and_lenient_non_convergence(block):
    strict = AmgPcgSolver(near_nullspace=block.near_nullspace, maxiter=3).factorize(block.A)
    with pytest.raises(ConvergenceError) as err:
        strict.solve(block.b)
    assert err.value.code == "not_converged" and err.value.details["iterations"] == 3
    lenient = AmgPcgSolver(near_nullspace=block.near_nullspace, maxiter=3, strict=False).factorize(block.A)
    x = lenient.solve(block.b)
    assert not lenient.last_info.converged and lenient.last_info.reason == "max_iterations"
    assert relative_residual(block.A, x, block.b) == pytest.approx(lenient.last_info.residual)


def test_amg_multiple_rhs(block):
    f = AmgPcgSolver(near_nullspace=block.near_nullspace).factorize(block.A)
    X = f.solve(np.column_stack([block.b, 3.0 * block.b]))
    assert relative_residual(block.A, X, np.column_stack([block.b, 3.0 * block.b])) <= TOL
    assert len(f.last_info.per_rhs) == 2


def test_get_solver_builds_cpu_solvers(block):
    s = get_solver("superlu", threads=8)
    assert isinstance(s, SuperLUSolver) and s.threads == 8
    a = get_solver("pcg_amg", near_nullspace=block.near_nullspace, tol=1e-8)
    x = a.factorize(block.A).solve(block.b)
    assert relative_residual(block.A, x, block.b) <= 1e-8


def test_amg_blocks_follow_whole_nodes_only(block):
    """Sliding supports remove single components; 3x3 blocks would then straddle nodes, so blocks of 1 are used."""
    B = block.near_nullspace
    assert _whole_nodes(B)
    q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((3, 3)))
    assert _whole_nodes(np.einsum("ij,njk->nik", q, B.reshape(-1, 3, 6)).reshape(-1, 6))  # rotated node frames
    keep = np.setdiff1d(np.arange(block.n), [0, 7, 20])  # still a multiple of 3 rows
    assert not _whole_nodes(B[keep])
    A = sp.csr_array(block.A[keep][:, keep])
    fact = AmgPcgSolver(near_nullspace=B[keep]).factorize(A)
    x = fact.solve(block.b[keep])
    assert fact.stats["block_size"] == 1 and relative_residual(A, x, block.b[keep]) <= TOL


@pytest.mark.parametrize("make, limit", [(thin_plate, 160), (lambda: elasticity((20, 10, 1), (0.1, 0.05, 0.001)), 350)],
                         ids=["2mm", "1mm"])
def test_amg_thin_wall(make, limit):
    """The residual norm of PCG first rises by orders of magnitude here; that must not count as stagnation."""
    p = make()
    fact = AmgPcgSolver(near_nullspace=p.near_nullspace, backward_tol=BACKWARD_TOL).factorize(p.A)
    x = fact.solve(p.b)
    assert fact.last_info.converged and fact.last_info.iterations <= limit
    assert diff(x, SuperLUSolver().factorize(p.A).solve(p.b)) <= 1e-6


@pytest.mark.slow
def test_amg_iteration_growth():
    """About 58k to 444k dofs: iterations until the recursive residual reaches 1e-10."""
    counts = []
    for cells in ((27, 9, 9), (54, 18, 18)):
        p = elasticity(cells)
        fact = AmgPcgSolver(near_nullspace=p.near_nullspace, backward_tol=BACKWARD_TOL).factorize(p.A)
        fact.solve(p.b)
        counts.append(next(i for i, r in enumerate(fact.last_info.history) if r <= TOL))
    assert counts[1] <= AMG_GROWTH_LIMIT * counts[0], counts
