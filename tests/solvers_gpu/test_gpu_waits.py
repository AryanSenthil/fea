"""How often a solve waits for the card, and that waiting less changed neither the answers nor what is accepted.

Every number read from the card is a wait of about 4 ms while another program uses it. The limit-load case of the
nonlinear engine (8,415 unknowns, 235 solves) spent 99 s that way against 9 s with cuDSS called directly."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

cp = pytest.importorskip("cupy")
csp = pytest.importorskip("cupyx.scipy.sparse")

from fea.core.gpu import resolve_device  # noqa: E402
from fea.solvers import api  # noqa: E402
from fea.solvers import base as solver_base  # noqa: E402
from fea.solvers.base import backward_error, relative_residual  # noqa: E402
from fea.solvers.gpu import factorization as gf  # noqa: E402
from fea.solvers.gpu import krylov as gk  # noqa: E402

pytestmark = pytest.mark.gpu
TOL = 1e-10


def laplacian(m: int = 12, shift: float = 0.0) -> sp.csr_array:
    one = sp.diags_array([-np.ones(m - 1), 2.0 * np.ones(m), -np.ones(m - 1)], offsets=[-1, 0, 1])
    eye = sp.eye_array(m)
    A = sp.kron(sp.kron(one, eye), eye) + sp.kron(sp.kron(eye, one), eye) + sp.kron(sp.kron(eye, eye), one)
    return sp.csr_array(A - shift * sp.eye_array(m**3))


@pytest.fixture(scope="module", autouse=True)
def cudss_here():
    if api.available_backends().get("cudss") != "ok":
        pytest.skip("cuDSS is not available on this machine")


@pytest.fixture
def reads(monkeypatch):
    """Counts the reads of the loops and measures (all go through ``read_numbers``)."""
    count = []
    original = solver_base.read_numbers

    def counted(*results):
        if any(isinstance(v, cp.ndarray) for v in results):
            count.append(len(results))
        return original(*results)

    from fea.solvers import krylov

    for module in (solver_base, api, krylov, gk):
        monkeypatch.setattr(module, "read_numbers", counted)
    return count


def test_a_direct_solve_reads_the_card_four_times(reads):
    """The size of b, one look at the answer, and two reads for the dispatcher's own measure."""
    A = laplacian()
    b = np.random.default_rng(0).standard_normal(A.shape[0])
    with api.factorize(A, backend="cudss", precision="double", fallback=False) as system:
        del reads[:]
        result = system.solve(b)
    assert result.converged and result.iterations == 0 and result.residual <= TOL
    assert len(reads) <= 4


def test_an_iterate_is_measured_once(monkeypatch):
    A = laplacian()
    products = []
    original = gf.row_products
    monkeypatch.setattr(gf, "row_products", lambda *a: products.append(1) or original(*a))
    with gf.GpuFactorization(A, precision="double", matrix_type="spd") as fact:
        fact.solve_refined(np.ones(A.shape[0]))
    assert len(products) == 1  # the check of the start vector is also the verdict


def test_the_loop_reports_the_errors_of_the_contract():
    A = laplacian(shift=0.7)
    b = np.random.default_rng(1).standard_normal(A.shape[0])
    with gf.GpuFactorization(A, precision="mixed", matrix_type="symmetric") as fact:
        result = fact.solve_refined(b, tol=1e-12)
    assert result.converged and result.iterations > 0
    assert result.residual == pytest.approx(relative_residual(A, result.x, b), rel=0.2)
    assert result.backward_error == pytest.approx(backward_error(A, result.x, b), rel=0.2)
    assert result.componentwise_backward_error == pytest.approx(api._Matrix(A).measure(result.x, b)[2], rel=0.2)


def test_the_norm_estimate_is_made_only_when_asked_for():
    A = laplacian()
    Ag, b = csp.csr_matrix(A), cp.ones(A.shape[0])
    inverse = cp.linalg.inv(cp.asarray(A.toarray()))
    direct = gk.pcg_gpu(Ag, b, lambda r: inverse @ r, x0=inverse @ b, tol=TOL)
    assert direct.converged and direct.iterations == 0 and direct.norm_A == 0.0
    top = float(np.linalg.eigvalsh(A.toarray())[-1])
    assert gk.estimate_norm(lambda v: Ag @ v, A.shape[0], 200) == pytest.approx(top, rel=0.05)
    assert gk.estimate_norm(cp.zeros_like, 50) == 0.0 and gk.estimate_norm(lambda v: v * cp.nan, 50) != 0.0


def nearly_singular() -> tuple[sp.csr_array, np.ndarray]:
    """A Laplacian shifted to within 1e-13 of an eigenvalue: residuals near 1 with backward errors at rounding level."""
    A = laplacian(8)
    lowest = float(np.linalg.eigvalsh(A.toarray())[0])
    return laplacian(8, lowest * (1.0 - 1e-13)), np.random.default_rng(2).standard_normal(A.shape[0])


def test_polishing_never_ends_with_a_worse_answer_than_the_direct_one(monkeypatch):
    """Next to a singular tangent 50 steps took a componentwise error of 1.8e-14 to 2.7e-14."""
    monkeypatch.setattr(gk, "COMPONENTWISE_TOL", 0.0)  # the direct answer is at the floor, but never good enough
    A, b = nearly_singular()
    with cp.cuda.Device(resolve_device(None)), gf.GpuFactorization(A, precision="double", matrix_type="symmetric") as fact:
        rhs = cp.asarray(b)
        direct = fact.apply_gpu(rhs)
        monitor = gk._Monitor(fact.matvec_gpu, rhs, 1e-15, None, gk.BACKWARD_ERROR_TOL, fact.abs_matvec_gpu)
        _, rel, stop = monitor.start(direct)
        assert stop is None and rel > 1e-8  # so the loop goes on
        monitor.iterations = 3
        noise = cp.asarray(np.random.default_rng(3).standard_normal(b.size))
        worse, better = direct * (1.0 + 1e-13 * noise), direct.copy()
        ended = monitor.finish(worse, "maxiter", "gmres")
        assert ended.converged and bool((ended.x == direct).all())
        assert ended.componentwise_backward_error == monitor.best[0] < monitor.look(worse).omega
        monitor.best = (2.0 * monitor.best[0], worse)  # and the last iterate counts when it is the best
        assert monitor.finish(better, "maxiter", "gmres").x is better


def steps_asked(monkeypatch, A, b, *, omega=None, perturbed=0):
    """The step limits the dispatcher gives the GPU loop, with its reported componentwise error replaced if given."""
    asked = []
    original = gf.GpuFactorization.solve_refined

    def spy(self, rhs, **kw):
        asked.append(kw["maxiter"])
        out = original(self, rhs, **kw)
        if omega is not None and len(asked) == 1:
            out.componentwise_backward_error = omega
        return out

    monkeypatch.setattr(gf.GpuFactorization, "solve_refined", spy)
    monkeypatch.setattr(api.FactoredSystem, "_perturbed_pivots", lambda self: perturbed)
    with api.factorize(A, backend="cudss", precision="double", positive_definite=False, fallback=False) as system:
        return asked, system.solve(b)


def test_an_exact_factor_is_polished_as_briefly_as_on_the_cpu(monkeypatch):
    asked, result = steps_asked(monkeypatch, *nearly_singular())
    assert asked == [api.POLISH_MAX_ITERATIONS] and result.converged and result.stats["accepted_by"] == "backward_error"


@pytest.mark.parametrize("omega,limits", [(1e-13, [10]), (1e-11, [10, 50]), (float("nan"), [10, 50])])
def test_a_perturbed_factor_gets_the_full_limit_when_the_short_one_is_not_enough(monkeypatch, omega, limits):
    A = laplacian(shift=0.7)
    asked, result = steps_asked(monkeypatch, A, np.ones(A.shape[0]), omega=omega, perturbed=3)
    assert asked == limits and result.converged and result.stats["perturbed_pivots"] == 3
    assert result.componentwise_backward_error <= api.DIRECT_BACKWARD_TOL  # measured by the dispatcher, whatever the loop said


def test_same_arrays():
    a = cp.arange(10)
    assert gf.same_arrays((a, a)) and gf.same_arrays((a, a.copy()), (a, a))
    changed = a.copy()
    changed[9] = 0
    assert not gf.same_arrays((a, a), (a, changed)) and not gf.same_arrays((a, a[:9]))
    assert gf.same_arrays((a[:0], a[:0].copy()))
