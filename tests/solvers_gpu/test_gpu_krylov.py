"""The float64 Krylov loops on their own, on small synthetic systems with known answers."""

import numpy as np
import pytest
import scipy.sparse as sp

from fea.core.config import settings

cp = pytest.importorskip("cupy")
csp = pytest.importorskip("cupyx.scipy.sparse")

from fea.solvers.gpu import KrylovResult, gmres_gpu, pcg_gpu  # noqa: E402

pytestmark = pytest.mark.gpu

N = 400


@pytest.fixture(autouse=True)
def _device():
    with cp.cuda.Device(settings().gpu_device):
        yield


def laplacian(n: int = N, shift: float = 0.0) -> sp.csr_matrix:
    """1D Laplacian (SPD, condition about 6e4 for n = 400) minus ``shift`` times the identity."""
    return (sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n)) - shift * sp.eye(n)).tocsr()


def exact_inverse(A: sp.csr_matrix):
    inv = cp.asarray(np.linalg.inv(A.toarray()))
    return lambda r: inv @ r


def noisy_inverse(A: sp.csr_matrix, noise: float, seed: int = 0):
    """A symmetric inverse with relative error ``noise``, standing in for a low-precision factor."""
    rng = np.random.default_rng(seed)
    inv = np.linalg.inv(A.toarray())
    E = rng.standard_normal(inv.shape) * noise * np.abs(inv).max()
    inv = cp.asarray(inv + 0.5 * (E + E.T))
    return lambda r: inv @ r


def rhs(n: int = N) -> np.ndarray:
    return np.sin(np.arange(n) * 0.37) + 0.1


def true_residual(A, x, b) -> float:
    return float(np.linalg.norm(b - A @ cp.asnumpy(x)) / np.linalg.norm(b))


def test_pcg_with_an_exact_preconditioner_takes_one_step():
    A, b = laplacian(), rhs()
    res = pcg_gpu(csp.csr_matrix(A), cp.asarray(b), exact_inverse(A), tol=1e-10)
    assert isinstance(res, KrylovResult) and res.converged and res.reason == "tolerance"
    assert res.iterations <= 2 and res.method == "pcg"
    assert true_residual(A, res.x, b) <= 1e-10 and res.residual == pytest.approx(true_residual(A, res.x, b), rel=1e-6)
    assert len(res.history) == res.iterations and res.true_checks[-1][0] == res.iterations


def test_pcg_with_a_noisy_preconditioner_converges_and_reports_history():
    A, b = laplacian(), rhs()
    res = pcg_gpu(csp.csr_matrix(A), cp.asarray(b), noisy_inverse(A, 1e-4), tol=1e-10, maxiter=50)
    assert res.converged and 2 <= res.iterations <= 25
    assert true_residual(A, res.x, b) <= 1e-10
    assert res.history[-1] < 1e-3 * res.history[0]
    assert 0 < res.backward_error < 1e-12 and res.componentwise_backward_error is not None


def test_pcg_without_preconditioner_runs_out_of_iterations():
    A, b = laplacian(), rhs()
    res = pcg_gpu(csp.csr_matrix(A), cp.asarray(b), lambda r: r.copy(), tol=1e-10, maxiter=15)
    assert not res.converged and res.reason == "maxiter" and res.iterations == 15
    assert len(res.history) == 15 and res.residual > 1e-10
    d = res.details()
    assert d["reason"] == "maxiter" and len(d["history"]) == 15 and isinstance(d["history"][0], float)


def test_pcg_detects_stagnation():
    A, b = laplacian(), rhs()
    # a "preconditioner" that kills most of the residual: no progress, well above the float64 floor
    mask = cp.zeros(N)
    mask[:3] = 1.0
    res = pcg_gpu(csp.csr_matrix(A), cp.asarray(b), lambda r: r * mask + 1e-9 * r, tol=1e-10, maxiter=200)
    assert not res.converged and res.reason in ("stagnation", "breakdown") and res.iterations < 200


def test_pcg_reports_breakdown_on_an_indefinite_matrix():
    A, b = laplacian(shift=1.0), rhs()  # eigenvalues on both sides of zero
    res = pcg_gpu(csp.csr_matrix(A), cp.asarray(b), lambda r: r.copy(), tol=1e-10, maxiter=100)
    assert not res.converged and res.reason == "breakdown"


def test_gmres_solves_the_indefinite_system_pcg_cannot():
    A, b = laplacian(shift=1.0), rhs()
    res = gmres_gpu(csp.csr_matrix(A), cp.asarray(b), noisy_inverse(A, 1e-5), tol=1e-10, maxiter=50)
    assert res.converged and res.method == "gmres" and res.iterations <= 25
    assert true_residual(A, res.x, b) <= 1e-10


def test_gmres_solves_an_unsymmetric_system_and_restarts():
    sym = laplacian(shift=-2.0)  # Laplacian + 2 I: well conditioned
    A = (sym + sp.diags([0.5], [1], shape=(N, N))).tocsr()
    b = rhs()
    # the inverse of the symmetric part leaves a contraction of about 0.25 per step: several short cycles
    res = gmres_gpu(csp.csr_matrix(A), cp.asarray(b), exact_inverse(sym), tol=1e-10, maxiter=80, restart=5)
    assert res.converged and res.reason == "tolerance" and 5 < res.iterations <= 40  # needed more than one cycle
    assert true_residual(A, res.x, b) <= 1e-10


def test_gmres_runs_out_of_iterations():
    A, b = laplacian(), rhs()
    res = gmres_gpu(csp.csr_matrix(A), cp.asarray(b), lambda r: r.copy(), tol=1e-10, maxiter=12, restart=6)
    assert not res.converged and res.reason == "maxiter" and res.iterations == 12


@pytest.mark.parametrize("solver", [pcg_gpu, gmres_gpu])
def test_zero_right_hand_side_and_good_start_vector(solver):
    A, b = laplacian(), rhs()
    Ag = csp.csr_matrix(A)
    res = solver(Ag, cp.zeros(N), exact_inverse(A))
    assert res.converged and res.iterations == 0 and float(cp.abs(res.x).max()) == 0.0
    x = np.linalg.solve(A.toarray(), b)
    res = solver(Ag, cp.asarray(b), exact_inverse(A), x0=cp.asarray(x))
    assert res.converged and res.iterations == 0  # the start vector already meets the tolerance


@pytest.mark.parametrize("solver", [pcg_gpu, gmres_gpu])
def test_matrix_free_operator(solver):
    """``matvec`` is any callable on CuPy arrays; here a stencil that never forms the matrix."""
    A, b = laplacian(), rhs()

    def stencil(v):
        y = 2.0 * v
        y[1:] -= v[:-1]
        y[:-1] -= v[1:]
        return y

    res = solver(None, cp.asarray(b), noisy_inverse(A, 1e-5), matvec=stencil, tol=1e-10)
    assert res.converged and true_residual(A, res.x, b) <= 1e-10
    assert res.componentwise_backward_error is None  # |A| is not available for a matrix-free operator
    with pytest.raises(ValueError):
        solver(None, cp.asarray(b), exact_inverse(A))


def test_float64_floor_is_recognised_and_reported():
    """Ask for more than float64 can give: the loop must stop at the floor and say so, not spin to maxiter."""
    rng = np.random.default_rng(3)
    d = np.logspace(0, 10, N)  # condition 1e10
    Q = np.linalg.qr(rng.standard_normal((N, N)))[0]
    dense = (Q * d) @ Q.T
    dense = 0.5 * (dense + dense.T)
    b = rng.standard_normal(N)  # the answer is dominated by the soft directions: floor about eps * cond
    x_ref = np.linalg.solve(dense, b)
    floor = np.linalg.norm(b - dense @ x_ref) / np.linalg.norm(b)
    assert floor > 1e-10  # LAPACK cannot reach 1e-10 on this system either
    Ag = cp.asarray(dense)
    # a low-precision Cholesky factor: perturbed, but its inverse stays symmetric positive definite
    L = np.linalg.cholesky(dense) * (1 + 1e-6 * np.tril(rng.standard_normal((N, N))))
    Linv = np.linalg.inv(L)
    inv = cp.asarray(Linv.T @ Linv)
    res = pcg_gpu(None, cp.asarray(b), lambda r: inv @ r, matvec=lambda v: Ag @ v, abs_matvec=lambda v: cp.abs(Ag) @ v,
                  tol=1e-10, maxiter=50)
    assert res.converged and res.reason == "float64_floor", (res.reason, res.residual, res.backward_error)
    assert res.residual > 1e-10 and res.residual <= 20 * floor
    assert res.backward_error <= 2e-15 and res.componentwise_backward_error <= 1e-13
    assert res.iterations < 50
    assert np.linalg.norm(cp.asnumpy(res.x) - x_ref) <= 1e-5 * np.linalg.norm(x_ref)
