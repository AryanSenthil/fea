"""A host matrix that goes to the GPU solver is uploaded once by the dispatcher and its answers are measured on the
card: the same four numbers by the same rule as on the host, against the caller's values and not the backend's."""

from __future__ import annotations

import logging

import numpy as np
import pytest
import scipy.sparse as sp
from test_cpu_problems import elasticity

from fea.core.errors import InputError
from fea.solvers import api
from fea.solvers.base import SOLVER_FACTORIES
from fea.solvers.cpu import SuperLUSolver

TOL = 1e-10


@pytest.fixture(scope="module")
def block():
    p = elasticity((6, 3, 3))
    A = sp.csr_array(0.5 * (p.A + p.A.T))
    A.sort_indices()
    return A, p.b


@pytest.fixture(scope="module")
def cp():
    cupy = pytest.importorskip("cupy")
    if api.available_backends().get("cudss") != "ok":
        pytest.skip("cuDSS is not available on this machine")
    return cupy


@pytest.fixture
def card(cp):
    from fea.core.gpu import resolve_device

    return resolve_device(None)


def both(A, card):
    """The same matrix, measured on the host and on the card."""
    host, device = api._Matrix(A), api._Matrix(A)
    assert device.upload(card) is not None
    return host, device


def test_a_cpu_backend_is_measured_on_the_host(block):
    A, b = block
    result = api.solve_linear(A, b, backend="superlu", fallback=False)
    assert result.converged and result.stats["measured_on"] == "cpu"


def test_the_checksum_sees_a_changed_and_a_moved_value():
    values = np.random.default_rng(0).standard_normal(1_200_000)  # three parts
    mark = api._checksum(values)
    assert len(mark) == 3 and api._checksum(values.copy()) == mark
    for at in (0, 524_288, values.size - 1):
        changed = values.copy()
        changed[at] = np.nextafter(changed[at], np.inf)  # the last bit
        assert api._checksum(changed) != mark
    swapped = values.copy()
    swapped[[3, 900_000]] = swapped[[900_000, 3]]
    assert api._checksum(swapped) != mark
    assert api._checksum(values[:0]) == ()


@pytest.mark.gpu
@pytest.mark.parametrize("scale_A,scale_b", [(1.0, 1.0), (1.0, 1e-200), (1e300, 1e300), (1e-300, 1e-300), (1e-150, 1e150)])
def test_the_card_gives_the_hosts_numbers(block, card, scale_A, scale_b):
    A, b = block
    A = sp.csr_array(A / abs(A).max())
    b = b / np.abs(b).max()
    x = SuperLUSolver().factorize(A).solve(b)
    rng = np.random.default_rng(4)
    host, device = both(sp.csr_array(A * scale_A), card)
    for wrong in (0.0, 1e-15, 1e-13, 1e-11, 1e-8, 1e-3, 1.0):  # a good answer, then worse and worse ones
        spoiled = x * (1.0 + wrong * rng.standard_normal(x.size))
        X = np.column_stack([spoiled, x]) * (scale_b / scale_A)
        B = np.column_stack([b, b]) * scale_b
        on_host, on_card = host.measure(X, B), device.measure(X, B)
        assert host.measured_on == "cpu" and device.measured_on == f"cuda:{card}"
        residual, normwise, omega, floor = on_host
        assert abs(on_card[0] - residual) <= 10.0 * floor  # one evaluation of the residual against another
        assert abs(on_card[1] - normwise) <= 1e-15 and abs(on_card[2] - omega) <= 2e-14
        assert on_card[3] == pytest.approx(floor, rel=1e-12)
        assert device.measure(X, B) == on_card  # bit for bit from call to call
    assert float(device._card.norm) == pytest.approx(float(host._on_host().norm), rel=1e-14)
    assert np.array_equal(device._card.row_norm.get(), host._on_host().row_norm)


@pytest.mark.gpu
def test_the_same_answers_are_accepted_and_refused(block, card, monkeypatch):
    """The decision itself, for wrong answers from rounding level to 10 percent, on the host and on the card."""
    A, b = block
    decisions = {}
    for where in ("host", "card"):
        with api.factorize(A, backend="cudss", precision="double", fallback=False) as system:
            if where == "host":
                system._matrix.drop_upload()
            x = SuperLUSolver().factorize(A).solve(b)
            rng = np.random.default_rng(8)
            out = []
            for exponent in range(-17, 0):
                for direct in (True, False):
                    for final in (True, False):
                        c = api._Candidate(x * (1.0 + 10.0**exponent * rng.standard_normal(x.size)), "fp64", direct=direct)
                        c = system._judge(c, b, final=final)
                        assert c.measured_on == ("cpu" if where == "host" else f"cuda:{card}")
                        out.append(c.accepted_by)
            decisions[where] = out
    assert decisions["card"] == decisions["host"]
    assert None in decisions["card"] and "relative_residual" in decisions["card"]


@pytest.mark.gpu
def test_the_matrix_is_uploaded_once_and_given_back(block, cp, card):
    A, b = block
    with cp.cuda.Device(card):
        pool = cp.get_default_memory_pool()
        pool.free_all_blocks()
        before = pool.used_bytes()
        with api.factorize(A, backend="cudss", fallback=False) as system:
            mine, its = system._matrix._card.matrix, system._fact.matrix
            assert mine.data.data.ptr == its.data.data.ptr  # one copy on the card, shared
            columns = mine.indices.data.ptr
            assert system.solve(b).stats["measured_on"] == f"cuda:{card}"
            used = pool.used_bytes()
            system.refactorize(sp.csr_array((A.data * 1.5, A.indices.copy(), A.indptr.copy()), shape=A.shape))
            mine, its = system._matrix._card.matrix, system._fact.matrix
            assert mine.data.data.ptr == its.data.data.ptr and mine.indices.data.ptr == columns  # only values travelled
            assert system.solve(b).converged and pool.used_bytes() <= used + 4096
            del mine, its
        assert pool.used_bytes() == before and pool.total_bytes() <= before + 2**20


@pytest.mark.gpu
@pytest.mark.parametrize("fallback", [False, True])
def test_values_changed_without_refactorize_are_noticed(block, cp, caplog, fallback):
    """The caller's mistake that measuring on the host caught: the factor and the upload hold the old values."""
    A, b = sp.csr_array(block[0].copy()), block[1]
    with api.factorize(A, backend="cudss", fallback=fallback) as system:
        assert system.solve(b).converged
        A.data *= 1.25
        with caplog.at_level(logging.WARNING, logger="fea.solvers.api"):
            result = system.solve(b)
    assert result.stats["measured_on"] == "cpu" and "without refactorize" in caplog.text
    if fallback:  # refused, and the next backend solved the matrix as it is now
        assert result.converged and result.fallback_from == "cudss"
        expected = SuperLUSolver().factorize(A).solve(b)
        assert np.linalg.norm(result.x - expected) <= 1e-8 * np.linalg.norm(expected)
    else:
        assert not result.converged and result.residual == pytest.approx(0.25, rel=1e-6)


def moved_entry():
    """A diagonal matrix with one entry (0, 5), and the edit that moves it to (0, 7) in the same index array."""
    A = sp.lil_array(sp.diags_array([4.0] * 2000))
    A[0, 5] = 1.0
    A = sp.csr_array(A)

    def edit():
        A.indices[1] = 7

    assert A.indices[1] == 5
    return A, np.arange(1.0, 2001.0), edit


@pytest.mark.gpu
def test_an_index_array_edited_in_place_is_noticed(cp):
    """The values stay as they were: the answer for the old pattern has a residual of 9e-6 in the new one."""
    A, b, edit = moved_entry()
    with api.factorize(A, backend="cudss", symmetric=False, positive_definite=False, fallback=False) as system:
        assert system.solve(b).converged
        edit()
        result = system.solve(b)
    assert not result.converged and result.stats["measured_on"] == "cpu"
    assert result.residual == pytest.approx(np.linalg.norm(b - A @ result.x) / np.linalg.norm(b)) and result.residual > 1e-6


@pytest.mark.gpu
@pytest.mark.parametrize("same_arrays", [True, False])
def test_refactorize_after_an_index_array_was_edited_in_place(cp, same_arrays):
    """The factorized pattern was another one, also when the new matrix equals what the old arrays hold now."""
    A, b, edit = moved_entry()
    with api.factorize(A, backend="cudss", symmetric=False, positive_definite=False, fallback=False) as system:
        assert system.solve(b).converged
        edit()
        new = A if same_arrays else sp.csr_array((A.data.copy(), A.indices.copy(), A.indptr.copy()), shape=A.shape)
        with pytest.raises(InputError) as err:
            system.refactorize(new)
        assert err.value.code == "pattern_mismatch"


class _KeepsOldValues:
    """A GPU backend whose ``refactorize`` forgets to factor: it goes on answering for the first matrix."""

    exact = True

    def __init__(self, A):
        self.stats = {"precision": "fp64"}
        self.n = A.shape[0]
        self._f = SuperLUSolver().factorize(sp.csr_array(A.get()))

    def solve(self, b):
        return self._f.solve(b)

    def refactorize(self, A_new):
        return self

    def free(self):
        pass


class ForgetfulGpuSolver:
    name = "forgetful_gpu"
    takes_device_matrix = True

    def __init__(self, device: int = 0):
        self.device = device

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        return _KeepsOldValues(A)


@pytest.mark.gpu
def test_a_gpu_backend_that_kept_old_values_is_still_found_out(block, card, monkeypatch):
    monkeypatch.setitem(SOLVER_FACTORIES, "forgetful_gpu", f"{__name__}:ForgetfulGpuSolver")
    monkeypatch.setattr(api, "_GPU_BACKENDS", frozenset({"cudss", "forgetful_gpu"}))
    monkeypatch.setattr(api, "POLISH_MAX_ITERATIONS", 1)
    A, b = block
    varied = sp.csr_array(A + sp.diags_array(np.linspace(0.0, 2.0, A.shape[0]) * A.diagonal()))
    with api.factorize(A, backend="forgetful_gpu", fallback=False) as system:
        assert system.solve(b).converged
        system.refactorize(varied)
        result = system.solve(b)
    assert not result.converged and result.residual > 1e-3 and result.stats["measured_on"] == f"cuda:{card}"


@pytest.mark.gpu
def test_a_full_card_moves_the_measuring_to_the_host(block, cp, monkeypatch):
    from fea.solvers.gpu import measure

    A, b = block

    def full(self, X):
        raise cp.cuda.memory.OutOfMemoryError(1, 1, 1)

    with api.factorize(A, backend="cudss", fallback=False) as system:
        monkeypatch.setattr(measure.DeviceMatrix, "products", full)
        result = system.solve(b)
    assert result.converged and result.backend == "cudss" and result.stats["measured_on"] == "cpu"

    def no_room(*args):
        raise cp.cuda.memory.OutOfMemoryError(1, 1, 1)

    monkeypatch.setattr(measure.DeviceMatrix, "__init__", no_room)  # already at the upload
    result = api.solve_linear(A, b, backend="cudss", fallback=False)  # the solver uploads the host matrix itself
    assert result.converged and result.backend == "cudss" and result.stats["measured_on"] == "cpu"
