"""Regression tests for the independent review of the oracle solvers (scratch/codex/review-solvers-oracle.md).

Each test names the finding it covers. The worker-side tests that need a fault inside MUMPS (a warning, a
workspace failure, a failing option) drive ``oracle_worker`` in this process with a scripted stand-in for
the MUMPS library: the worker module needs only the standard library until its ``main`` runs.
"""

from __future__ import annotations

import ctypes
import io
import queue
import struct
import threading
import time
import types
from multiprocessing import shared_memory

import numpy as np
import pytest
import scipy.sparse as sp

from fea.core.config import settings
from fea.core.errors import InputError, SolverError
from fea.solvers import oracle
from fea.solvers import oracle_worker as ow
from fea.solvers.oracle import CholmodSolver, MumpsSolver

needs_oracle = pytest.mark.skipif(not settings().oracle_python.is_file(), reason="oracle environment not installed")

#: ``kill()`` must return within this many seconds even while a request is in flight.
KILL_LIMIT_S = 2.0


@pytest.fixture(scope="module")
def mumps():
    with MumpsSolver(threads=2) as solver:
        yield solver


@pytest.fixture(scope="module")
def cholmod():
    with CholmodSolver(threads=2) as solver:
        yield solver


@pytest.fixture(autouse=True)
def no_shared_memory_leaks():
    """Every block created during a test must be gone (looked up by name) when it ends."""
    before = len(oracle._created_shm_names)
    yield
    leaked = []
    for name in list(oracle._created_shm_names)[before:]:
        try:
            block = shared_memory.SharedMemory(name=name, create=False, track=False)
        except FileNotFoundError:
            continue
        block.close()
        leaked.append(name)
    assert not leaked, f"shared-memory blocks still exist: {leaked}"


def tridiagonal(n: int = 6) -> sp.csr_array:
    return sp.csr_array(sp.diags_array([-np.ones(n - 1), 2.5 * np.ones(n), -np.ones(n - 1)], offsets=[-1, 0, 1]))


# --------------------------------------------------------------------------------------------------
# Finding 1: a restart between the worker's reply and the wrapper must not swap matrices


@needs_oracle
def test_f01_factor_is_tied_to_the_generation_that_made_it(monkeypatch):
    two, three = sp.eye_array(4, format="csr") * 2.0, sp.eye_array(4, format="csr") * 3.0
    original = oracle.OracleFactorization
    state: dict = {"armed": True}
    with CholmodSolver(threads=1) as solver:

        class Interleaved(original):
            """Stands in for another thread that restarts the worker and factorizes 3I at the worst moment."""

            def __init__(self, worker, *args, **kwargs):
                if state["armed"]:
                    state["armed"] = False
                    worker.kill()
                    state["other"] = solver.factorize(three)
                super().__init__(worker, *args, **kwargs)

        monkeypatch.setattr(oracle, "OracleFactorization", Interleaved)
        f = solver.factorize(two)
        with pytest.raises(SolverError) as err:
            f.solve(np.ones(4))  # the worker that held 2I is gone; answering with 3I's factor is the bug
        assert err.value.code == "oracle_worker_lost"
        f.free()  # must not free the other thread's factor, which has the same id in the new worker
        np.testing.assert_allclose(state["other"].solve(np.ones(4)), 1.0 / 3.0, rtol=1e-15)
        state["other"].free()


# --------------------------------------------------------------------------------------------------
# Finding 2: the right-hand side descriptor must match the factor


@needs_oracle
@pytest.mark.parametrize("backend", ["mumps", "cholmod"])
@pytest.mark.parametrize(("shape", "dtype"), [((10, 1), "<f8"), ((100,), "<f8"), ((100, 1), "<f4"), ((100, 0), "<f8")])
def test_f02_wrong_rhs_descriptor_is_refused(backend, shape, dtype, mumps, cholmod):
    solver = mumps if backend == "mumps" else cholmod
    f = solver.factorize(sp.eye_array(100, format="csr") * 2.0)
    blocks: list = []
    try:
        spec = oracle._put_array(np.ones(shape, dtype=np.dtype(dtype)), blocks)
        with pytest.raises(InputError):
            solver._worker.request("solve", generation=f._generation, factor_id=f._id, rhs=spec)
    finally:
        for block in blocks:
            block.release()
    np.testing.assert_allclose(f.solve(np.ones(100)), 0.5, rtol=1e-15)  # the worker is unharmed
    f.free()


# --------------------------------------------------------------------------------------------------
# Finding 3: spare capacity in the index and data arrays is not part of the matrix


def padded(A: sp.csr_array) -> sp.csr_array:
    """The same matrix with two unused slots at the end of ``indices`` and ``data``."""
    P = sp.csr_array(A).copy()
    # Assigned after construction: the constructor prunes spare capacity, in-place edits leave it.
    P.data = np.concatenate([P.data, [99.0, -7.0]])
    P.indices = np.concatenate([P.indices, [0, 0]]).astype(P.indices.dtype)
    assert P.nnz == A.nnz and len(P.data) == A.nnz + 2 and len(P.indices) == A.nnz + 2
    return P


@needs_oracle
@pytest.mark.parametrize(("backend", "symmetric"), [("mumps", True), ("cholmod", True), ("mumps", False)])
def test_f03_padded_arrays_solve_the_same_matrix(backend, symmetric, mumps, cholmod):
    A = tridiagonal()
    if not symmetric:
        A = sp.csr_array(A + sp.diags_array([0.3 * np.ones(5)], offsets=[1]))
    b = np.arange(1.0, 7.0)
    solver = mumps if backend == "mumps" else cholmod
    f = solver.factorize(padded(A), symmetric=symmetric)
    np.testing.assert_allclose(f.solve(b), np.linalg.solve(A.toarray(), b), rtol=1e-13)
    assert f.stats["nnz_matrix"] == A.nnz
    f.free()


# --------------------------------------------------------------------------------------------------
# Finding 4: indices and sizes outside the native 32-bit range are refused, never wrapped


def with_index(A: sp.csr_array, position: int, value: int) -> sp.csr_array:
    """``A`` with 64-bit indices and one column index replaced (SciPy does not check index ranges)."""
    indices = A.indices.astype(np.int64)
    indices[position] = value
    B = sp.csr_array(A.shape, dtype=np.float64)
    B.data, B.indices, B.indptr = A.data.copy(), indices, A.indptr.astype(np.int64)
    return B


@needs_oracle
@pytest.mark.parametrize("backend", ["mumps", "cholmod"])
@pytest.mark.parametrize("bad", [2**32 + 1, 7, -1])
def test_f04_out_of_range_index_is_refused(backend, bad, mumps, cholmod):
    """2**32 + 1 wraps to column 1 in 32 bits; 7 is what MUMPS only warns about (finding 12) and then ignores."""
    A = tridiagonal()
    last = int(A.indptr[1]) - 1  # the last entry of row 0, an entry of the triangle that is read
    solver = mumps if backend == "mumps" else cholmod
    with pytest.raises(InputError):
        solver.factorize(with_index(A, last, bad))
    f = solver.factorize(A)  # the worker is still usable
    f.free()


@needs_oracle
def test_f04_order_above_the_native_integer_range_is_refused(cholmod):
    A = tridiagonal()
    blocks: list = []
    try:
        arrays = {key: oracle._put_array(getattr(A, key), blocks) for key in ("indptr", "indices", "data")}
        with pytest.raises(InputError):
            cholmod._worker.request("factorize", 30.0, backend="cholmod", kind="spd", format="csr", n=2**31,
                                    nnz=int(A.nnz), arrays=arrays, options={})
    finally:
        for block in blocks:
            block.release()


def test_f04_dimension_check():
    ow.check_dimensions(2**31 - 1, 10)
    for n, nrhs in ((2**31, 1), (0, 1), (5, 2**31)):
        with pytest.raises(ow.WorkerFailure) as err:
            ow.check_dimensions(n, nrhs)
        assert err.value.code == "invalid_input"


# --------------------------------------------------------------------------------------------------
# Finding 5: a symmetric matrix given by one triangle, in either format


@needs_oracle
@pytest.mark.parametrize("backend", ["mumps", "cholmod"])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("triangle", ["lower", "upper"])
def test_f05_half_stored_symmetric_matrix(backend, fmt, triangle, mumps, cholmod):
    full = np.array([[2.0, 1.0], [1.0, 2.0]])
    half = np.tril(full) if triangle == "lower" else np.triu(full)
    A = sp.csr_array(half) if fmt == "csr" else sp.csc_array(half)
    solver = mumps if backend == "mumps" else cholmod
    f = solver.factorize(A)
    np.testing.assert_allclose(f.solve(np.array([1.0, 0.0])), [2.0 / 3.0, -1.0 / 3.0], rtol=1e-14)
    f.free()


@needs_oracle
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_f05_half_stored_larger_matrix_and_inertia(fmt, mumps, cholmod):
    A = tridiagonal(40) - 1.2 * sp.eye_array(40)  # indefinite
    lam = np.linalg.eigvalsh(A.toarray())
    b = np.linspace(1.0, 2.0, 40)
    x_ref = np.linalg.solve(A.toarray(), b)
    for tri in (sp.tril, sp.triu):
        half = tri(A, format=fmt)
        for solver in (mumps, cholmod):
            f = solver.factorize(half, positive_definite=False)
            np.testing.assert_allclose(f.solve(b), x_ref, rtol=1e-10)
            assert f.stats["negative_pivots"] == int(np.sum(lam < 0))
            f.free()


# --------------------------------------------------------------------------------------------------
# Finding 6: the reply reader always says that it stopped, and why


def _drain(replies: queue.Queue) -> list:
    items = []
    while not replies.empty():
        items.append(replies.get_nowait())
    return items


def _fake_proc(raw: bytes) -> types.SimpleNamespace:
    return types.SimpleNamespace(stdout=io.BytesIO(raw), pid=0)


def test_f06_reader_signals_its_end_after_an_undecodable_reply():
    payload = b"[" * 200_000 + b"]" * 200_000  # json.loads raises RecursionError, which is not an OSError or ValueError
    replies: queue.Queue = queue.Queue()
    oracle.OracleWorker._read_replies(_fake_proc(struct.pack("<I", len(payload)) + payload), replies)
    items = _drain(replies)
    assert items and items[-1] is oracle._EOF

    worker = oracle.OracleWorker(1)
    oracle.OracleWorker._read_replies(_fake_proc(struct.pack("<I", len(payload)) + payload), worker._replies)
    with pytest.raises(SolverError) as err:
        worker._wait(1, 5.0, "factorize")  # before the fix this polled an empty queue until the timeout
    assert err.value.code == "oracle_worker_lost"
    assert "RecursionError" in err.value.message


def test_f06_reader_refuses_an_unreasonable_frame_length():
    replies: queue.Queue = queue.Queue()
    oracle.OracleWorker._read_replies(_fake_proc(struct.pack("<I", 0xFFFFFFF0) + b"xx"), replies)
    items = _drain(replies)
    assert items[-1] is oracle._EOF
    assert any(isinstance(item, oracle._ReaderFailure) and "4294967280" in item.message for item in items)


# --------------------------------------------------------------------------------------------------
# Finding 7: kill() does not wait for the request it is meant to interrupt


@needs_oracle
def test_f07_kill_interrupts_a_request_in_flight():
    with CholmodSolver(threads=1) as solver:
        solver.info()
        errors: list = []

        def sleeper():
            try:
                solver._worker.request("sleep", seconds=8)
            except SolverError as exc:
                errors.append(exc)

        thread = threading.Thread(target=sleeper)
        thread.start()
        time.sleep(0.5)
        t0 = time.perf_counter()
        solver._worker.kill()
        elapsed = time.perf_counter() - t0
        thread.join(timeout=10)
        assert elapsed < KILL_LIMIT_S
        assert errors and errors[0].code == "oracle_worker_lost"
        f = solver.factorize(tridiagonal())  # a new worker starts
        f.free()


# --------------------------------------------------------------------------------------------------
# Finding 8: an interruption while sending discards the worker, like one while waiting


@needs_oracle
def test_f08_interrupt_during_send_leaves_no_orphan_factor(monkeypatch):
    with CholmodSolver(threads=1) as solver:
        solver.info()
        pid = solver.worker_pid
        worker = solver._worker
        real_send = worker._send

        def send_then_interrupt(message: dict) -> None:
            real_send(message)
            if message.get("cmd") == "factorize":
                raise KeyboardInterrupt

        monkeypatch.setattr(worker, "_send", send_then_interrupt)
        with pytest.raises(KeyboardInterrupt):
            solver.factorize(tridiagonal())
        monkeypatch.setattr(worker, "_send", real_send)
        info = solver.info()
        assert info["live_factors"] == []  # before the fix: [1], a factor that no wrapper owns
        assert solver.worker_pid != pid


# --------------------------------------------------------------------------------------------------
# Finding 9: a start that fails half way leaves no process behind


@needs_oracle
def test_f09_failed_start_is_cleaned_up(monkeypatch):
    import psutil

    solver = CholmodSolver(threads=1)
    real_start = threading.Thread.start
    started: list = []

    def failing_start(self):
        if self.name.startswith("oracle-out-"):
            started.append(int(self.name.rsplit("-", 1)[1]))
            raise RuntimeError("can't start new thread")
        return real_start(self)

    try:
        monkeypatch.setattr(threading.Thread, "start", failing_start)
        with pytest.raises(RuntimeError):
            solver.info()
        monkeypatch.setattr(threading.Thread, "start", real_start)
        assert solver.worker_pid is None  # before the fix: a live process that nobody listens to
        deadline = time.monotonic() + 2.0
        while psutil.pid_exists(started[0]) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not psutil.pid_exists(started[0])
        assert solver._worker.request("info", 30.0)["threads"] == 1  # before the fix: no answer, ever
    finally:
        solver.close()


# --------------------------------------------------------------------------------------------------
# Finding 10: a factor whose statistics cannot be collected is freed, not kept


def test_f10_worker_frees_a_factor_whose_statistics_fail(monkeypatch):
    class Factor:
        n, timings, freed = 3, {}, False

        def stats(self):
            raise MemoryError("no memory for the statistics")

        def free(self):
            self.freed = True

    factor = Factor()
    monkeypatch.setattr(ow, "_cholmod_factorize", lambda msg: factor)
    worker = ow.Worker(1)
    with pytest.raises(MemoryError):
        worker.factorize({"backend": "cholmod"})
    assert worker.factors == {} and factor.freed


# --------------------------------------------------------------------------------------------------
# A scripted stand-in for the MUMPS library (findings 11, 12, 13)


class FakeMumps:
    """Records the JOB of every call and sets INFOG as the script says: ``{(job, occurrence): {index: value}}``."""

    dtype = np.float64

    def __init__(self, script: dict | None = None):
        self.struc = ow._mumps_struct(ctypes.c_double)
        self.script = script or {}
        self.jobs: list[int] = []

    def call(self, ref) -> None:
        s = ref._obj
        job = int(s.job)
        occurrence = self.jobs.count(job)
        self.jobs.append(job)
        s.infog[0] = s.infog[1] = 0
        if job == -1:
            s.icntl[13] = 20  # ICNTL(14)
        for index, value in self.script.get((job, occurrence), {}).items():
            s.infog[index] = value


@pytest.fixture
def fake_mumps(monkeypatch):
    def install(script: dict | None = None) -> FakeMumps:
        api = FakeMumps(script)
        monkeypatch.setattr(ow, "np", np)
        monkeypatch.setattr(ow._MumpsApi, "get", classmethod(lambda cls, arith: api))
        return api

    return install


def _coo():
    return np.array([1, 2], dtype=np.int32), np.array([1, 2], dtype=np.int32), np.array([2.0, 2.0])


def test_f11_bad_option_does_not_leak_a_mumps_instance(fake_mumps):
    api = fake_mumps()
    with pytest.raises(ow.WorkerFailure) as err:
        ow.MumpsFactor(2, "sym", *_coo(), {"pivot_threshold": "bad"})
    assert err.value.code == "invalid_input"
    assert api.jobs in ([], [-1, -2])  # before the fix: [-1], an instance that is never ended


def test_f11_pivot_threshold_is_checked_before_the_worker_sees_it():
    for bad in ("bad", -0.1, 1.5, float("nan")):
        with pytest.raises(InputError):
            MumpsSolver(threads=1, pivot_threshold=bad)


def test_f12_index_warning_from_mumps_is_an_error(fake_mumps):
    api = fake_mumps({(1, 0): {0: 1, 1: 2}})  # analysis: INFOG(1)=+1 (indices out of range, ignored), INFOG(2)=2
    factor = ow.MumpsFactor(2, "sym", *_coo(), {})
    with pytest.raises(ow.WorkerFailure) as err:
        factor.analyse("amd", None, None)
    assert err.value.code == "invalid_input" and "2" in str(err.value)
    factor.free()
    assert api.jobs == [-1, 1, -2]


def test_f12_other_warnings_are_kept_with_their_phase(fake_mumps):
    fake_mumps({(1, 0): {16: 1}, (2, 0): {0: 8, 1: 3}})
    factor = ow.MumpsFactor(2, "sym", *_coo(), {})
    factor.analyse("amd", None, None)
    factor.factorize()
    assert factor.stats()["warnings"] == [{"phase": "factorization", "infog1": 8, "infog2": 3}]
    factor.free()


def test_f13_workspace_retry_respects_the_memory_limit(fake_mumps):
    # analysis estimates 95 MB with ICNTL(14)=20; the first factorization fails with -9 (workspace too small)
    api = fake_mumps({(1, 0): {16: 95}, (2, 0): {0: -9, 1: 1}})
    factor = ow.MumpsFactor(2, "sym", *_coo(), {})
    factor.analyse("amd", None, 100e6)  # 95 MB fits the 100 MB limit
    with pytest.raises(ow.WorkerFailure) as err:
        factor.factorize(100e6)  # doubling ICNTL(14) to 40 needs about 95 * 140 / 120 = 111 MB
    assert err.value.code == "out_of_memory"
    assert api.jobs.count(2) == 1  # before the fix: a second factorization ran above the limit
    factor.free()

    api = fake_mumps({(1, 0): {16: 95}, (2, 0): {0: -9, 1: 1}})
    factor = ow.MumpsFactor(2, "sym", *_coo(), {})
    factor.analyse("amd", None, 200e6)
    factor.factorize(200e6)  # the retry fits: it runs
    assert api.jobs.count(2) == 2 and factor.stats()["icntl14_memory_relaxation"] == 40
    factor.free()


# --------------------------------------------------------------------------------------------------
# Finding 14: a zero pivot without pivoting is a breakdown, not proof of a singular matrix


@needs_oracle
def test_f14_unpivoted_zero_pivot_is_not_reported_as_singular(mumps):
    A = sp.csr_array(np.array([[0.0, 1.0], [1.0, 0.0]]))  # determinant -1
    with CholmodSolver(threads=1, ordering="natural") as natural:
        with pytest.raises(SolverError) as err:
            natural.factorize(A, positive_definite=False)
    assert err.value.code == "factorization_breakdown"
    assert "MUMPS" in (err.value.hint or "")
    f = mumps.factorize(A, positive_definite=False)  # pivoting solves it
    np.testing.assert_allclose(f.solve(np.array([3.0, 5.0])), [5.0, 3.0], rtol=1e-15)
    assert f.stats["inertia"] == (1, 1, 0)
    f.free()


# --------------------------------------------------------------------------------------------------
# Finding 17: the factorization that was used is reported, whatever the mode chose


@needs_oracle
def test_f17_cholmod_reports_the_factorization_it_chose(cholmod):
    small = cholmod.factorize(sp.diags_array([np.arange(1.0, 9.0)], offsets=[0], format="csr"))
    assert small.stats["factorization"] == "LL^T simplicial"  # CHOLMOD's automatic choice for a tiny, sparse factor
    small.free()
    n = 12
    t = sp.diags_array([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], offsets=[-1, 0, 1])
    i = sp.eye_array(n)
    lap = (sp.kron(sp.kron(t, i), i) + sp.kron(sp.kron(i, t), i) + sp.kron(sp.kron(i, i), t)).tocsr()
    large = cholmod.factorize(lap)
    assert large.stats["factorization"] == "LL^T supernodal"
    large.free()


# --------------------------------------------------------------------------------------------------
# Finding 18: the thread count that was asked for is not presented as the one in effect


@needs_oracle
def test_f18_requested_and_effective_threads_are_reported_apart(monkeypatch):
    monkeypatch.setenv("OMP_THREAD_LIMIT", "1")
    with CholmodSolver(threads=4) as solver:
        info = solver.info()
        assert info["threads_requested"] == 4
        assert info["thread_env"]["OMP_THREAD_LIMIT"] == "1"
        f = solver.factorize(tridiagonal())
        assert f.stats["threads_requested"] == 4
        assert f.stats["threads"] == info["threads_effective"]
        f.free()


# --------------------------------------------------------------------------------------------------
# Finding 19: live blocks are tracked exactly, however many were created before


def test_f19_outstanding_blocks_are_tracked_beyond_the_rolling_history():
    held = oracle._SharedBlock(8)
    try:
        for _ in range(oracle._created_shm_names.maxlen + 5):
            oracle._SharedBlock(8).release()
        assert held.name not in oracle._created_shm_names  # the rolling history has moved on
        assert oracle.outstanding_shm_names() == [held.name]
    finally:
        held.release()
    assert oracle.outstanding_shm_names() == []
