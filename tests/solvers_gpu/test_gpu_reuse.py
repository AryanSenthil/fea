"""Reusing work: refactorisation on a fixed pattern, the fill ordering, device-level calls, stats and free()."""

import numpy as np
import pytest
import scipy.sparse as sp

from fea.core.config import settings
from fea.core.errors import InputError, SolverError
from fea.solvers.base import get_solver, relative_residual

cp = pytest.importorskip("cupy")
csp = pytest.importorskip("cupyx.scipy.sparse")

from fea.solvers.gpu import CudssSolver, GpuFactorization, KrylovResult, warm_up  # noqa: E402

pytestmark = pytest.mark.gpu

RESIDUAL_TOL = 1e-10


def variant(block) -> sp.csr_matrix:
    """New values on the same sparsity pattern: an implicit-dynamics matrix K + alpha M."""
    K2 = (block.K + 3.0e8 * block.M).tocsr()
    assert np.array_equal(K2.indices, block.K.indices) and np.array_equal(K2.indptr, block.K.indptr)
    return K2


@pytest.mark.parametrize("precision", ["double", "mixed", "emulated"])
def test_refactorize_reuses_the_analysis(block, precision):
    K2 = variant(block)
    with get_solver("cudss", precision=precision, threads=8).factorize(block.K) as fac:
        before = dict(fac.stats["timings"])
        nnz_factor = fac.stats["nnz_factor"]
        assert fac.refactorize(K2) is fac
        after = fac.stats["timings"]
        assert after["analysis"] == before["analysis"]  # no second analysis ...
        assert after["factor"] > 0  # ... only a second numerical factorisation (the time of the latest one)
        assert fac.stats["refactorizations"] == 1 and fac.stats["nnz_factor"] == nnz_factor
        result = fac.solve_refined(block.b)
        assert relative_residual(K2, result.x, block.b) <= RESIDUAL_TOL
        if fac.exact:
            assert relative_residual(K2, fac.solve(block.b), block.b) <= RESIDUAL_TOL
    with get_solver("cudss", precision=precision, threads=8).factorize(K2) as fresh:
        x_fresh = fresh.solve_refined(block.b).x
    assert np.linalg.norm(result.x - x_fresh) <= 1e-9 * np.linalg.norm(x_fresh)


def test_refactorize_rejects_another_pattern(block):
    with get_solver("cudss", precision="mixed", threads=8).factorize(block.K) as fac:
        other = block.K.copy()
        other.data[5] = 0.0
        other.eliminate_zeros()  # one entry fewer
        with pytest.raises(InputError):
            fac.refactorize(other)
        shifted = sp.csr_matrix((block.K.data, np.roll(block.K.indices, 1), block.K.indptr), shape=block.K.shape)
        with pytest.raises(InputError):
            fac.refactorize(shifted)  # same counts, different columns
        with pytest.raises(InputError):
            fac.refactorize(block.K[:-3, :-3])
        assert fac.solve_refined(block.b).converged  # the factor survived the rejected calls


def test_refactorize_after_an_in_place_update_on_the_gpu(block):
    """The assembly keeps the matrix on the GPU and rewrites its values in place; no host copy is involved."""
    with cp.cuda.Device(settings().gpu_device):
        Kg = csp.csr_matrix(block.K)
        with CudssSolver(precision="mixed", threads=8).factorize(Kg) as fac:
            x1 = fac.solve_refined(block.b).x
            Kg.data *= 2.0
            fac.refactorize(Kg)
            x2 = fac.solve_refined(block.b).x
    assert np.linalg.norm(2.0 * x2 - x1) <= 1e-9 * np.linalg.norm(x1)


def test_fill_ordering_can_be_reused_by_a_second_factorisation(block):
    with get_solver("cudss", precision="mixed", threads=8).factorize(block.K) as first:
        perm = first.permutation()
        nnz_factor = first.stats["nnz_factor"]
    assert sorted(perm.tolist()) == list(range(block.n))
    with GpuFactorization(block.K, precision="emulated", threads=8, user_permutation=perm) as second:
        assert second.stats["nnz_factor"] == nnz_factor
        assert relative_residual(block.K, second.solve(block.b), block.b) <= RESIDUAL_TOL


def test_device_level_calls_stay_on_the_gpu(block):
    with cp.cuda.Device(settings().gpu_device):
        bg = cp.asarray(block.b)
        with get_solver("cudss", precision="mixed", threads=8).factorize(block.K) as fac:
            assert not hasattr(fac, "matvec")  # host code treats an object with matvec as the matrix itself
            y = fac.matvec_gpu(bg)
            assert isinstance(y, cp.ndarray)
            assert np.linalg.norm(cp.asnumpy(y) - block.K @ block.b) <= 1e-13 * np.linalg.norm(block.K @ block.b)
            ay = fac.abs_matvec_gpu(cp.abs(bg))
            assert np.linalg.norm(cp.asnumpy(ay) - abs(block.K) @ np.abs(block.b)) <= 1e-13 * float(cp.linalg.norm(ay))
            z = fac.apply_gpu(bg)  # one float32 factor solve: preconditioner quality only
            assert isinstance(z, cp.ndarray) and z.dtype == cp.float64
            assert 1e-8 < relative_residual(block.K, cp.asnumpy(z), block.b) < 1e-2
            Z = fac.apply_gpu(cp.stack([bg, 2.0 * bg], axis=1))
            assert Z.shape == (block.n, 2) and float(cp.linalg.norm(Z[:, 1] - 2.0 * Z[:, 0])) <= 1e-5 * float(cp.linalg.norm(Z))
            res = fac.refine_gpu(bg)
            assert isinstance(res, KrylovResult) and isinstance(res.x, cp.ndarray) and res.converged
            assert relative_residual(block.K, cp.asnumpy(res.x), block.b) <= RESIDUAL_TOL


def test_stats_describe_the_factor(block):
    with get_solver("cudss", precision="mixed", threads=8).factorize(block.K) as mixed:
        m = dict(mixed.stats)
    with get_solver("cudss", precision="double", threads=8).factorize(block.K) as double:
        d = dict(double.stats)
    for s in (m, d):
        assert s["n"] == block.n and s["nnz"] == block.K.nnz and s["nnz_factor"] > block.K.nnz
        assert s["fill_ratio"] == pytest.approx(s["nnz_factor"] / s["nnz"])
        assert s["peak_memory_bytes"] >= s["memory_bytes"] > 8 * s["nnz"]
        assert s["device_memory_used_bytes"] >= 0 and s["device"] == settings().gpu_device
        assert all(s["timings"][k] > 0 for k in ("analysis", "factor", "upload"))
        assert s["equilibrated"] is True and s["deterministic"] is False and s["perturbed_pivots"] == 0
    assert m["nnz_factor"] == d["nnz_factor"]
    assert m["cudss_estimates"]["permanent_device_bytes"] < d["cudss_estimates"]["permanent_device_bytes"]  # float32 factor
    assert (m["precision"], m["factor_dtype"], d["precision"], d["factor_dtype"]) == ("fp32", "float32", "fp64", "float64")


def test_free_releases_the_memory_pool_and_blocks_further_use(block):
    with cp.cuda.Device(settings().gpu_device):
        pool = cp.get_default_memory_pool()
        pool.free_all_blocks()
        baseline = pool.used_bytes()
        fac = get_solver("cudss", precision="mixed", threads=8).factorize(block.K)
        fac.solve_refined(block.b)
        assert pool.used_bytes() > baseline
        fac.free()
        assert pool.used_bytes() == baseline and pool.total_bytes() <= baseline + 2**20  # nothing kept, nothing cached
        fac.free()
        for call in (lambda: fac.solve(block.b), lambda: fac.solve_refined(block.b), lambda: fac.refactorize(block.K)):
            with pytest.raises(SolverError):
                call()


def test_warm_up_takes_every_path_once_and_leaves_nothing_behind():
    """Measured in a fresh process: 1.5 s, after which the first 104k-dof solve takes 1.1 s instead of 2.3 s."""
    pool = cp.get_default_memory_pool()
    used_before = pool.used_bytes()
    timings = warm_up()
    assert set(timings) == {"device", "double", "mixed", "emulated", "total"}
    assert all(seconds >= 0.0 for seconds in timings.values()) and timings["total"] >= timings["double"]
    assert pool.used_bytes() <= used_before  # every factor and array of the warm-up was freed
    assert warm_up("cuda")["total"] > 0.0  # callable again, and "cuda" is the configured card

