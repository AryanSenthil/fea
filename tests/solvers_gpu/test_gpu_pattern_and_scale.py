"""Two things cuDSS or the loops around it do not take by themselves: a one-sided pattern, and extreme magnitudes.

cuDSS's symmetric type fails in the analysis (INTERNAL_ERROR 6) when the lower triangle stores an entry whose
mirror in the upper triangle is not stored. An assembly that drops exact zeros makes such matrices: a sum that
cancels to 0 on one side leaves 1e-17 on the other. The references here are dense solves on the host.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from fea.core.config import settings
from fea.core.errors import InputError
from fea.solvers import api
from fea.solvers.base import backward_error, get_solver, relative_residual

cp = pytest.importorskip("cupy")
csp = pytest.importorskip("cupyx.scipy.sparse")

from fea.solvers.gpu import GpuFactorization, gmres_gpu, pcg_gpu  # noqa: E402
from fea.solvers.gpu.factorization import _missing_mirrors, _with_mirrors  # noqa: E402

pytestmark = pytest.mark.gpu

TOL = 1e-10
PRECISIONS = ["mixed", "emulated", "double"]


def one_sided(n: int = 300, dropped: int = 40, seed: int = 5) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """A symmetric indefinite matrix, and the same matrix with ``dropped`` rounding-level entries stored only
    in the lower triangle (what remains of a pair whose upper entry cancelled to exactly zero)."""
    rng = np.random.default_rng(seed)
    S = sp.random_array((n, n), density=0.02, rng=rng, format="coo")
    full = sp.csr_matrix(S + S.T + sp.diags_array(np.where(np.arange(n) % 3 == 0, -6.0, 5.0)))
    full.sort_indices()
    free = np.argwhere(np.tril(full.toarray() == 0.0, -1))
    rows, cols = free[rng.choice(len(free), size=dropped, replace=False)].T
    noise = sp.csr_matrix((np.full(dropped, 1e-17), (rows, cols)), shape=(n, n))
    out = sp.csr_matrix(full + noise)
    out.sort_indices()
    assert out.nnz == full.nnz + dropped
    return full, out


def missing_upper(A: sp.csr_matrix) -> int:
    """Independent count: stored lower entries whose mirror is not stored."""
    stored = {(int(i), int(j)) for i, j in zip(*sp.coo_matrix(A).coords, strict=True)}
    return sum((j, i) not in stored for i, j in stored if i > j)


def on_card():
    return cp.cuda.Device(settings().gpu_device)


def test_missing_mirrors_are_found_and_stored_as_zeros():
    full, lower_only = one_sided()
    with on_card():
        for A, expected in ((full, 0), (lower_only, 40), (sp.csr_matrix(lower_only.T), 0)):
            A.sort_indices()
            Ag = csp.csr_matrix(A)
            assert _missing_mirrors(Ag) == missing_upper(A) == expected
        Ag = csp.csr_matrix(lower_only)
        padded, positions = _with_mirrors(Ag)
        assert _missing_mirrors(padded) == 0 and padded.nnz == lower_only.nnz + 40
        host = padded.get()
        assert host.has_sorted_indices and abs(host - lower_only).max() == 0.0  # the same matrix
        assert np.array_equal(cp.asnumpy(padded.data[positions]), lower_only.data)


@pytest.mark.parametrize("precision", PRECISIONS)
def test_a_one_sided_pattern_is_factored_and_solved(precision):
    full, A = one_sided()
    b = np.random.default_rng(1).standard_normal(A.shape[0])
    x_ref = np.linalg.solve(full.toarray(), b)
    with get_solver("cudss", precision=precision, threads=4).factorize(A, positive_definite=False) as fac:
        assert fac.stats["mirrored_entries"] == 40
        x = fac.solve_refined(b).x
    assert relative_residual(A, x, b) <= TOL and np.linalg.norm(x - x_ref) <= 1e-9 * np.linalg.norm(x_ref)
    result = api.solve_linear(A, b, backend="cudss", precision=precision, positive_definite=False, fallback=False)
    assert result.converged and result.backend == "cudss" and result.stats["factor"]["mirrored_entries"] == 40
    assert np.linalg.norm(result.x - x_ref) <= 1e-9 * np.linalg.norm(x_ref)


def test_a_one_sided_pattern_that_is_shifted_gives_the_right_inertia():
    full, A = one_sided()
    eigenvalues = np.linalg.eigvalsh(full.toarray())
    with get_solver("cudss", precision="emulated", threads=4).factorize(A, positive_definite=False) as fac:
        if fac.stats["perturbed_pivots"] == 0:
            assert fac.stats["inertia"] == (int((eigenvalues > 0).sum()), int((eigenvalues < 0).sum()), 0)
        else:
            assert fac.stats["inertia"] is None


@pytest.mark.parametrize("where", ["host", "device"])
def test_refactorize_takes_the_callers_pattern(where):
    """The caller goes on giving matrices with the pattern it has; the added zeros are not its business."""
    full, A = one_sided()
    b = np.random.default_rng(2).standard_normal(A.shape[0])
    A_new, full_new = A.copy(), full.copy()
    A_new.data = A.data * 1.5
    full_new.data = full.data * 1.5
    x_ref = np.linalg.solve(full_new.toarray(), b)
    with on_card():
        given = csp.csr_matrix(A) if where == "device" else A
        with api.factorize(given, backend="cudss", positive_definite=False, fallback=False) as system:
            if where == "device":
                given.data *= 1.5  # in place, as an assembly on the card does it
                system.refactorize(given)
            else:
                system.refactorize(A_new)
            result = system.solve(b)
            assert result.converged and result.stats["refactorize"]["mode"] == "analysis_reused"
            assert np.linalg.norm(result.x - x_ref) <= 1e-9 * np.linalg.norm(x_ref)
            with pytest.raises(InputError):
                system.refactorize(full)  # another pattern than the one given first
        with GpuFactorization(A, matrix_type="symmetric", threads=4) as fac, pytest.raises(InputError):
            fac.refactorize(_with_mirrors(csp.csr_matrix(A))[0])  # the padded pattern is not the caller's either


def test_a_complete_pattern_is_left_alone_and_not_copied(block):
    with on_card():
        Kg = csp.csr_matrix(block.K)
        for flags, expected in (({"positive_definite": False}, 0), ({}, 0)):
            with get_solver("cudss", threads=8).factorize(Kg, **flags) as fac:
                assert fac.stats["mirrored_entries"] == expected
                assert fac.matrix.data.data.ptr == Kg.data.data.ptr and fac.matrix.indices.data.ptr == Kg.indices.data.ptr


# ------------------------------------------------------------------------------------------ magnitudes


@pytest.mark.parametrize("spd", [True, False])
@pytest.mark.parametrize(("matrix_scale", "rhs_scale"), [(1.0, 1e-200), (1.0, 1e200), (1e300, 1e300), (1e-300, 1e-300)])
def test_extreme_right_hand_sides_are_solved_not_taken_for_zero(block, matrix_scale, rhs_scale, spd):
    """Before: 1e-200 came back as x = 0, "converged", residual 0; 1e200 broke down."""
    top = abs(block.K).max()
    A = sp.csr_matrix(block.K / top) * matrix_scale
    b = block.b / np.abs(block.b).max()
    with get_solver("cudss", precision="mixed", threads=8).factorize(sp.csr_matrix(block.K / top), positive_definite=spd) as fac:
        x_ref = fac.solve_refined(b, tol=1e-12).x
    with get_solver("cudss", precision="mixed", threads=8).factorize(A, positive_definite=spd) as fac:
        result = fac.solve_refined(b * rhs_scale)
        block_result = fac.solve_refined(np.column_stack([b * rhs_scale, 2.0 * b]))
    want = x_ref * (rhs_scale / matrix_scale)
    assert result.converged and np.abs(result.x - want).max() <= 1e-8 * np.abs(want).max()
    assert relative_residual(A, result.x, b * rhs_scale) <= TOL and backward_error(A, result.x, b * rhs_scale) <= TOL
    assert result.residual == pytest.approx(relative_residual(A, result.x, b * rhs_scale), rel=5.0, abs=1e-13)
    assert np.abs(block_result.x[:, 0] - want).max() <= 1e-8 * np.abs(want).max()  # each column by its own scale
    assert np.abs(block_result.x[:, 1] * matrix_scale - 2.0 * x_ref).max() <= 1e-8 * np.abs(x_ref).max()


@pytest.mark.parametrize("loop", [pcg_gpu, gmres_gpu])
def test_the_loops_scale_the_start_vector_with_the_right_hand_side(loop):
    n = 200
    A = sp.csr_matrix(sp.diags_array([-np.ones(n - 1), np.full(n, 4.0), -np.ones(n - 1)], offsets=[-1, 0, 1]))
    x_ref = np.random.default_rng(3).standard_normal(n)
    b = A @ x_ref
    with on_card():
        Ag = csp.csr_matrix(A)
        for scale in (1e-250, 1.0, 1e250):
            res = loop(Ag, cp.asarray(b * scale), lambda r: r / 4.0, x0=cp.asarray(0.9 * x_ref * scale), tol=1e-12, maxiter=100)
            assert res.converged and np.abs(cp.asnumpy(res.x) / scale - x_ref).max() <= 1e-10
        zero = loop(Ag, cp.zeros(n), lambda r: r / 4.0)
        assert zero.converged and zero.residual == 0.0 and not zero.x.any()
        # A x = b with |A| = 1e-200, |b| = 1e200: the answer is outside the float64 range, and that is said
        tiny = csp.csr_matrix(A * 1e-200)
        beyond = loop(tiny, cp.asarray(b * 1e200), lambda r: r / 4.0 * 1e200, tol=1e-10, maxiter=100)
        assert not beyond.converged and beyond.reason == "breakdown"
