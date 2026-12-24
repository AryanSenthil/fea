"""fea.solvers.krylov: PCG, flexible GMRES and classical refinement in float64, on scikit-fem matrices."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from test_cpu_problems import elasticity, laplace_box, thin_plate

from fea.core.errors import InputError
from fea.solvers.cpu import SuperLUSolver
from fea.solvers.krylov import componentwise_backward_error, gmres, iterative_refinement, pcg

TOL = 1e-10
#: The build plan's suggestion for the float32-factor loop (R01 L1): 30 iterations or fewer.
FP32_PCG_MAX_ITERATIONS = 30
#: Accept a componentwise backward error at float64 level where the relative residual cannot reach TOL.
BACKWARD_TOL = 1e-14


@pytest.fixture(scope="module")
def block():
    return elasticity((8, 3, 3))


@pytest.fixture(scope="module")
def plate():
    return thin_plate()


def rel(A, x, b):
    return np.linalg.norm(b - A @ x) / np.linalg.norm(b)


def test_pcg_unpreconditioned_matches_direct_on_laplace():
    p = laplace_box((6, 6, 6))
    x, info = pcg(p.A, p.b, tol=TOL)
    xd = sla.spsolve(p.A.tocsc(), p.b)
    assert info.converged and info.reason == "converged"
    assert rel(p.A, x, p.b) <= TOL
    assert np.linalg.norm(x - xd) / np.linalg.norm(xd) <= 1e-8
    assert info.true_residuals[-1][1] == pytest.approx(info.residual)
    assert len(info.history) == info.iterations + 1


def test_pcg_exact_preconditioner_converges_in_one_iteration(block):
    exact = SuperLUSolver().factorize(block.A)
    x, info = pcg(block.A, block.b, preconditioner=exact, tol=TOL)
    assert info.converged
    assert info.iterations == 1
    assert rel(block.A, x, block.b) <= TOL


def test_pcg_accepts_operators_and_callables(block):
    exact = SuperLUSolver().factorize(block.A)
    op = sla.LinearOperator(block.A.shape, matvec=lambda v: block.A @ v)
    x1, i1 = pcg(op, block.b, preconditioner=exact.solve, tol=TOL)
    x2, i2 = pcg(lambda v: block.A @ v, block.b, preconditioner=exact, tol=TOL)
    assert i1.converged and i2.converged
    np.testing.assert_allclose(x1, x2, rtol=0, atol=1e-12 * np.abs(x1).max())


def test_pcg_float32_factor_thick_block_reaches_relative_residual(block):
    f32 = SuperLUSolver(dtype="float32").factorize(block.A)
    assert not f32.exact
    x, info = pcg(block.A, block.b, preconditioner=f32, tol=TOL)
    assert info.converged and info.reason == "converged"
    assert info.iterations <= 5  # measured 3
    assert rel(block.A, x, block.b) <= TOL


def test_pcg_float32_factor_thin_wall(plate):
    """FP32 SuperLU factor inside FP64 PCG on a 2 mm plate (cond about 1e8): a handful of iterations."""
    f32 = SuperLUSolver(dtype="float32").factorize(plate.A)
    assert f32.stats["nonpositive_pivots"] == 0
    x, info = pcg(plate.A, plate.b, preconditioner=f32, tol=TOL, backward_tol=BACKWARD_TOL, maxiter=100)
    xd = SuperLUSolver().factorize(plate.A).solve(plate.b)
    print(f"thin plate n={plate.n}: fp32-factor PCG {info.iterations} iterations, reason {info.reason}, "
          f"relative residual {info.residual:.2e}, backward error {info.componentwise_backward_error:.2e}")
    assert info.converged
    assert info.iterations <= FP32_PCG_MAX_ITERATIONS  # measured 14
    assert componentwise_backward_error(plate.A, x, plate.b) <= BACKWARD_TOL
    assert np.linalg.norm(x - xd) / np.linalg.norm(xd) <= 1e-6  # measured 2.5e-9


def test_relative_residual_floor_on_thin_wall(plate):
    """Bending load: float64 cannot evaluate ||b - Ax||/||b|| down to 1e-10, even for the direct solution."""
    xd = SuperLUSolver().factorize(plate.A).solve(plate.b)
    assert rel(plate.A, xd, plate.b) > TOL  # measured 6e-8
    assert componentwise_backward_error(plate.A, xd, plate.b) <= BACKWARD_TOL  # measured 5e-16
    exact = SuperLUSolver().factorize(plate.A)
    x, info = pcg(plate.A, plate.b, preconditioner=exact, tol=TOL, maxiter=200)
    assert not info.converged
    assert info.reason == "stagnated"
    assert info.iterations < 200


def test_classical_refinement_versus_pcg():
    """Classical refinement with an FP32 factor converges on the thick block but stalls on a thin wall."""
    q = elasticity((8, 3, 3))
    f32 = SuperLUSolver(dtype="float32").factorize(q.A)
    x, info = iterative_refinement(q.A, q.b, f32, tol=TOL)
    assert info.converged and rel(q.A, x, q.b) <= TOL
    p = elasticity((20, 10, 1), (0.1, 0.05, 0.001))  # 1 mm wall, cond about 4e9
    f32 = SuperLUSolver(dtype="float32").factorize(p.A)
    x, info = iterative_refinement(p.A, p.b, f32, tol=TOL, backward_tol=BACKWARD_TOL)
    assert not info.converged
    assert info.reason in ("stagnated", "diverged")
    assert rel(p.A, x, p.b) <= 1.0  # the best iterate is returned, never a diverged one


def test_gmres_indefinite_shifted_system():
    q = elasticity((8, 3, 3), with_mass=True)
    lam = np.sort(sla.eigsh(q.A, k=4, M=q.M, sigma=0, which="LM", return_eigenvectors=False))
    S = sp.csr_array(q.A - 0.5 * (lam[2] + lam[3]) * q.M)  # two eigenvalues below the shift: indefinite
    xs = sla.spsolve(S.tocsc(), q.b)
    K = SuperLUSolver().factorize(q.A)
    x, info = gmres(S, q.b, preconditioner=K, tol=TOL)
    assert info.converged
    assert info.iterations <= 30  # measured 14
    assert rel(S, x, q.b) <= TOL
    assert np.linalg.norm(x - xs) / np.linalg.norm(xs) <= 1e-8
    _, cg_info = pcg(S, q.b, preconditioner=K, tol=TOL)
    assert not cg_info.converged and cg_info.reason == "indefinite"


def test_gmres_unpreconditioned_nonsymmetric_matches_direct():
    rng = np.random.default_rng(0)
    n = 200
    A = sp.csr_array(sp.diags_array([np.full(n - 1, -1.3), np.full(n, 2.0), np.full(n - 1, -0.7)], offsets=[-1, 0, 1])
                     + 0.05 * sp.random_array((n, n), density=0.02, rng=rng))
    b = rng.standard_normal(n)
    x, info = gmres(A, b, tol=TOL, restart=30, maxiter=2000)
    assert info.converged
    assert np.linalg.norm(x - sla.spsolve(A.tocsc(), b)) / np.linalg.norm(x) <= 1e-8


def test_gmres_float32_factor_handles_negative_pivots():
    """A 1 mm wall: the FP32 factor may have a negative pivot; PCG cannot use it, flexible GMRES can."""
    p = elasticity((20, 10, 1), (0.1, 0.05, 0.001))
    f32 = SuperLUSolver(dtype="float32").factorize(p.A)
    x, info = gmres(p.A, p.b, preconditioner=f32, tol=TOL, backward_tol=BACKWARD_TOL, maxiter=100)
    assert info.converged
    assert info.iterations <= FP32_PCG_MAX_ITERATIONS  # measured 21-23
    assert componentwise_backward_error(p.A, x, p.b) <= BACKWARD_TOL


def test_multiple_right_hand_sides_one_by_one(block):
    f32 = SuperLUSolver(dtype="float32").factorize(block.A)
    B = np.column_stack([block.b, 2.0 * block.b + 1.0, np.zeros(block.n)])
    for method in (pcg, gmres):
        X, info = method(block.A, B, preconditioner=f32, tol=TOL)
        assert X.shape == B.shape
        assert info.converged and len(info.per_rhs) == 3
        assert info.per_rhs[2].iterations == 0  # zero right-hand side
        for k in range(2):
            assert rel(block.A, X[:, k], B[:, k]) <= TOL
            xk, _ = method(block.A, B[:, k], preconditioner=f32, tol=TOL)
            np.testing.assert_array_equal(X[:, k], xk)  # deterministic, column by column
        assert info.iterations == max(i.iterations for i in info.per_rhs)


def test_initial_guess_and_zero_rhs(block):
    xd = SuperLUSolver().factorize(block.A).solve(block.b)
    x, info = pcg(block.A, block.b, tol=1e-8, x0=xd)
    assert info.converged and info.iterations == 0
    x, info = gmres(block.A, np.zeros(block.n), tol=TOL)
    assert info.converged and not np.any(x)


def test_input_errors(block):
    with pytest.raises(InputError):
        pcg(block.A, block.b, tol=0.0)
    with pytest.raises(InputError):
        pcg(block.A, np.full(block.n, np.nan))
    with pytest.raises(InputError):
        gmres(block.A, block.b, x0=np.zeros(3))
    with pytest.raises(InputError):
        pcg(lambda v: block.A @ v, block.b, backward_tol=1e-14)  # |A| unknown for a bare callable


def test_backward_error_detects_a_bad_solution(block):
    xd = SuperLUSolver().factorize(block.A).solve(block.b)
    assert componentwise_backward_error(block.A, xd, block.b) <= BACKWARD_TOL
    assert componentwise_backward_error(block.A, 1.01 * xd, block.b) > 1e-8  # measured 1.4e-5: far above the float64 level
    X = np.column_stack([xd, xd])
    assert componentwise_backward_error(block.A, X, np.column_stack([block.b, block.b])) <= BACKWARD_TOL


@pytest.mark.gpu
def test_pcg_with_the_matrix_free_operator_and_block_jacobi():
    """A LinearOperator (no diagonal, no CSR) with a preconditioner passed in; checked against its own matrix."""
    matfree = pytest.importorskip("fea.fem.matfree")
    from fea.core.gpu import cuda_available
    from fea.core.materials import Material
    from fea.core.testing import box_mesh

    if not cuda_available():
        pytest.skip("no CUDA device")
    mesh = box_mesh((0.3, 0.1, 0.1), (6, 2, 2))
    op = matfree.StiffnessOperator(mesh, {1: Material(name="m", youngs_modulus=70e9, poisson_ratio=0.33, density=2700.0)})
    fixed = np.repeat(np.isclose(mesh.nodes[:, 0], 0.0), 3)
    op.set_fixed_dofs(fixed)
    b = np.where(fixed, 0.0, np.random.default_rng(0).standard_normal(op.n_dof))
    A = op.as_linear_operator("scipy")
    x, info = pcg(A, b, preconditioner=op.block_jacobi("scipy"), tol=1e-9, maxiter=3000)
    _, plain = pcg(A, b, tol=1e-9, maxiter=3000)
    assert info.converged and np.linalg.norm(b - A.matvec(x)) <= 1e-9 * np.linalg.norm(b)
    assert info.iterations < plain.iterations
    ref = SuperLUSolver().factorize(sp.csr_array(op.to_csr().get())).solve(b)
    assert np.linalg.norm(x - ref) <= 1e-6 * np.linalg.norm(ref)
