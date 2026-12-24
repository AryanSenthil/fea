"""The dispatcher's standing arrangements: idle MUMPS/CHOLMOD workers kept for reuse, SuperLU refused as a
fallback for large systems, and GPU backends left out when GPU use is switched off for the process."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from multiprocessing import shared_memory

import numpy as np
import pytest
from test_cpu_problems import elasticity

from fea.core.config import settings
from fea.core.errors import SolverError, ToolMissingError
from fea.solvers import api, oracle
from fea.solvers.base import SOLVER_FACTORIES, close_solver
from fea.solvers.cpu import SuperLUSolver
from fea.solvers.oracle import MumpsSolver

needs_oracle = pytest.mark.skipif(not settings().oracle_python.is_file(), reason="oracle environment not installed")

#: A worker must be gone this many seconds after it was closed, dropped, or orphaned.
GONE_LIMIT_S = 5.0


def _pid_alive(pid: int) -> bool:
    import psutil

    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _gone(pid: int, limit: float = GONE_LIMIT_S) -> bool:
    deadline = time.monotonic() + limit
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    return not _pid_alive(pid)


def _exists(name: str) -> bool:
    try:
        block = shared_memory.SharedMemory(name=name, create=False, track=False)
    except FileNotFoundError:
        return False
    block.close()
    return True


@pytest.fixture(scope="module")
def block():
    return elasticity((4, 2, 2))


@pytest.fixture(autouse=True)
def empty_pool():
    """Each test starts and ends without idle workers, and leaves no shared memory behind."""
    api.close_pooled_solvers()
    yield
    api.close_pooled_solvers()
    assert oracle.outstanding_shm_names() == []


def worker_pid(result) -> int:
    return int(result.stats["factor"]["worker_pid"])


# ---------------------------------------------------------------------------------------- worker reuse


@needs_oracle
@pytest.mark.parametrize("backend", ["mumps", "cholmod"])
def test_two_solves_in_a_row_use_the_same_worker(backend, block):
    first = api.solve_linear(block.A, block.b, backend=backend, fallback=False)
    idle = api.WORKER_POOL.idle()
    assert list(idle) == [backend] and idle[backend].worker_pid == worker_pid(first) and _pid_alive(worker_pid(first))
    second = api.solve_linear(block.A, 2.0 * block.b, backend=backend, fallback=False)
    assert first.converged and second.converged
    assert worker_pid(second) == worker_pid(first)
    assert idle[backend]._worker.generation == 1  # one process, started once
    assert idle[backend].info()["live_factors"] == []  # each call freed its factor
    np.testing.assert_allclose(second.x, 2.0 * first.x, rtol=1e-9)


@needs_oracle
def test_factorize_borrows_the_worker_and_gives_it_back_on_free(block):
    with api.factorize(block.A, backend="mumps", fallback=False) as system:
        pid = int(system.stats["worker_pid"])
        assert api.WORKER_POOL.idle() == {}  # lent out, not idle
        assert system.solve(block.b).converged
    assert api.WORKER_POOL.idle()["mumps"].worker_pid == pid
    with api.factorize(block.A, backend="mumps", fallback=False) as again:  # the study loop: factorize, solve, free
        assert int(again.stats["worker_pid"]) == pid
        assert again.solve(block.b).converged


@needs_oracle
def test_an_abandoned_system_takes_its_worker_and_its_memory_with_it(block):
    system = api.factorize(block.A, backend="mumps", fallback=False)
    pid = int(system.stats["worker_pid"])
    assert _pid_alive(pid)
    del system  # never freed
    gc.collect()
    assert _gone(pid), "the worker of a dropped system is still running"
    assert api.WORKER_POOL.idle() == {} and oracle.outstanding_shm_names() == []
    after = api.solve_linear(block.A, block.b, backend="mumps", fallback=False)  # the next caller is not affected
    assert after.converged and worker_pid(after) != pid


@needs_oracle
def test_two_systems_alive_together_have_two_workers_and_one_is_kept(block):
    one = api.factorize(block.A, backend="mumps", fallback=False)
    two = api.factorize(block.A, backend="mumps", fallback=False)
    pid_one, pid_two = int(one.stats["worker_pid"]), int(two.stats["worker_pid"])
    assert pid_one != pid_two
    assert one.solve(block.b).converged and two.solve(block.b).converged
    one.free()
    assert api.WORKER_POOL.idle()["mumps"].worker_pid == pid_one
    two.free()  # the place is taken: this one is closed
    assert _gone(pid_two) and _pid_alive(pid_one)
    assert api.WORKER_POOL.idle()["mumps"].worker_pid == pid_one


@needs_oracle
def test_solves_from_two_threads_each_get_an_answer(block):
    results, errors = [], []

    def run(scale: float) -> None:
        try:
            results.append((scale, api.solve_linear(block.A, scale * block.b, backend="cholmod", fallback=False)))
        except Exception as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(s,)) for s in (1.0, 2.0, 3.0, 4.0)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not errors and len(results) == 4
    reference = SuperLUSolver().factorize(block.A).solve(block.b)
    for scale, res in results:
        assert res.converged
        np.testing.assert_allclose(res.x, scale * reference, rtol=1e-8)
    assert len(api.WORKER_POOL.idle()) == 1  # however many ran at once, one stays


@needs_oracle
def test_another_thread_count_replaces_the_idle_worker(block):
    one = api.solve_linear(block.A, block.b, backend="mumps", fallback=False, threads=1)
    two = api.solve_linear(block.A, block.b, backend="mumps", fallback=False, threads=2)
    assert worker_pid(one) != worker_pid(two) and _gone(worker_pid(one))
    assert one.stats["factor"]["threads_requested"] == 1 and two.stats["factor"]["threads_requested"] == 2
    assert api.WORKER_POOL.idle()["mumps"].threads == 2


@needs_oracle
def test_close_pooled_solvers_ends_the_workers_and_the_next_call_starts_one(block):
    pid = worker_pid(api.solve_linear(block.A, block.b, backend="mumps", fallback=False))
    api.close_pooled_solvers()
    assert _gone(pid) and api.WORKER_POOL.idle() == {}
    pid = worker_pid(api.solve_linear(block.A, block.b, backend="mumps", fallback=False))
    close_solver(api.WORKER_POOL)  # the contract's way to release what a solver owns
    assert _gone(pid) and api.WORKER_POOL.idle() == {}
    api.close_pooled_solvers()  # safe to call twice


@needs_oracle
def test_keep_workers_false_closes_the_worker_with_the_call(block):
    res = api.solve_linear(block.A, block.b, backend="mumps", fallback=False, keep_workers=False)
    assert res.converged and _gone(worker_pid(res)) and api.WORKER_POOL.idle() == {}


@needs_oracle
def test_a_solver_instance_stays_with_its_caller(block):
    with MumpsSolver(threads=2) as mine:
        pids = {worker_pid(api.solve_linear(block.A, block.b, backend=mine)) for _ in range(3)}
        assert pids == {mine.worker_pid} and _pid_alive(mine.worker_pid)
        assert api.WORKER_POOL.idle() == {}
        pid = mine.worker_pid
    assert _gone(pid)


@needs_oracle
def test_availability_probe_leaves_no_worker_behind():
    assert api._probe("mumps") == "ok" and api._probe("cholmod") == "ok"
    assert api.WORKER_POOL.idle() == {}


class _Closable:
    opened = closed = 0

    def __init__(self, threads: int | None = None):
        type(self).opened += 1
        self.threads = threads

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        return SuperLUSolver().factorize(A)

    def close(self):
        type(self).closed += 1


class FirstFake(_Closable):
    name = "mumps"


class SecondFake(_Closable):
    name = "mumps"


def test_the_pool_keeps_one_solver_per_backend_and_never_one_of_a_replaced_class(monkeypatch, block):
    """Runs without the oracle environment: the pool's bookkeeping with solvers that only count."""
    for cls in (FirstFake, SecondFake):
        monkeypatch.setattr(cls, "opened", 0)
        monkeypatch.setattr(cls, "closed", 0)
    monkeypatch.setitem(SOLVER_FACTORIES, "mumps", f"{__name__}:FirstFake")
    for _ in range(3):
        assert api.solve_linear(block.A, block.b, backend="mumps", fallback=False, threads=2).converged
    assert (FirstFake.opened, FirstFake.closed) == (1, 0)  # made once, kept
    assert api.solve_linear(block.A, block.b, backend="mumps", fallback=False, threads=3).converged
    assert (FirstFake.opened, FirstFake.closed) == (2, 1)  # other options: replaced
    monkeypatch.setitem(SOLVER_FACTORIES, "mumps", f"{__name__}:SecondFake")
    assert api.solve_linear(block.A, block.b, backend="mumps", fallback=False, threads=3).converged
    assert (FirstFake.opened, FirstFake.closed) == (2, 2) and (SecondFake.opened, SecondFake.closed) == (1, 0)
    assert api.solve_linear(block.A, block.b, backend="mumps", fallback=False, threads=3, keep_workers=False).converged
    assert (SecondFake.opened, SecondFake.closed) == (2, 1)  # its own solver, closed; the idle one untouched
    api.close_pooled_solvers()
    assert (SecondFake.opened, SecondFake.closed) == (2, 2) and api.WORKER_POOL.idle() == {}


def test_a_failed_factorization_gives_the_pooled_solver_back(monkeypatch, block):
    monkeypatch.setattr(FirstFake, "opened", 0)
    monkeypatch.setattr(FirstFake, "closed", 0)
    monkeypatch.setitem(SOLVER_FACTORIES, "mumps", f"{__name__}:FirstFake")

    def boom(self, A, *, symmetric=True, positive_definite=True):
        raise SolverError("boom")

    monkeypatch.setattr(FirstFake, "factorize", boom)
    with pytest.raises(SolverError):
        api.solve_linear(block.A, block.b, backend="mumps", fallback=False)
    assert list(api.WORKER_POOL.idle()) == ["mumps"] and (FirstFake.opened, FirstFake.closed) == (1, 0)


# ------------------------------------------------ close_pooled_solvers() from another thread, mid-solve


class _Watched:
    """A pooled solver that records whether it was closed while lent out, or closed twice."""

    lock = threading.Lock()
    opened = 0
    closed = 0
    violations: list[str] = []
    entered: threading.Event | None = None  # set when a factorization has started
    proceed: threading.Event | None = None  # the factorization waits for this

    def __init__(self, threads: int | None = None):
        self.threads, self.is_closed, self.busy = threads, False, 0
        with _Watched.lock:
            type(self).opened += 1

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        self.busy += 1
        try:
            if self.is_closed:
                _Watched.violations.append("factorize on a closed solver")
            if type(self).entered is not None:
                type(self).entered.set()
                assert type(self).proceed.wait(timeout=60)
            else:
                time.sleep(0.002)  # long enough for a close in another thread to land in between
            if self.is_closed:
                _Watched.violations.append("closed during a factorization")
            return SuperLUSolver().factorize(A)
        finally:
            self.busy -= 1

    def close(self):
        with _Watched.lock:
            if self.is_closed:
                _Watched.violations.append("closed twice")
            if self.busy:
                _Watched.violations.append("closed while busy")
            self.is_closed = True
            type(self).closed += 1


class WatchedMumps(_Watched):
    name = "mumps"
    opened = closed = 0


class WatchedCholmod(_Watched):
    name = "cholmod"
    opened = closed = 0


@pytest.fixture
def watched(monkeypatch):
    monkeypatch.setattr(_Watched, "violations", [])
    for cls in (WatchedMumps, WatchedCholmod):
        monkeypatch.setattr(cls, "opened", 0)
        monkeypatch.setattr(cls, "closed", 0)
        monkeypatch.setattr(cls, "entered", None)
        monkeypatch.setattr(cls, "proceed", None)
    monkeypatch.setitem(SOLVER_FACTORIES, "mumps", f"{__name__}:WatchedMumps")
    monkeypatch.setitem(SOLVER_FACTORIES, "cholmod", f"{__name__}:WatchedCholmod")
    return monkeypatch


def test_close_from_another_thread_leaves_the_solver_in_use_alone(watched, block):
    assert api.solve_linear(block.A, block.b, backend="cholmod", fallback=False).converged  # one idle solver
    assert list(api.WORKER_POOL.idle()) == ["cholmod"]
    watched.setattr(WatchedMumps, "entered", threading.Event())
    watched.setattr(WatchedMumps, "proceed", threading.Event())
    results: list = []
    solving = threading.Thread(target=lambda: results.append(api.solve_linear(block.A, block.b, backend="mumps", fallback=False)))
    solving.start()
    assert WatchedMumps.entered.wait(timeout=60)  # the factorization is running in the other thread

    t0 = time.perf_counter()
    api.close_pooled_solvers()
    assert time.perf_counter() - t0 < 1.0  # it does not wait for the solve
    assert (WatchedCholmod.opened, WatchedCholmod.closed) == (1, 1)  # the idle one is closed
    assert (WatchedMumps.opened, WatchedMumps.closed) == (1, 0)  # the one in use is not
    assert api.WORKER_POOL.idle() == {} and solving.is_alive()

    WatchedMumps.proceed.set()
    solving.join(timeout=60)
    assert not solving.is_alive() and results[0].converged
    np.testing.assert_allclose(results[0].x, SuperLUSolver().factorize(block.A).solve(block.b), rtol=1e-9)
    idle = api.WORKER_POOL.idle()
    assert list(idle) == ["mumps"] and idle["mumps"].is_closed is False  # back in the pool, usable
    assert api.solve_linear(block.A, block.b, backend="mumps", fallback=False).converged
    assert (WatchedMumps.opened, WatchedMumps.closed) == (1, 0)  # and reused, not rebuilt
    api.close_pooled_solvers()  # the next call ends it
    assert (WatchedMumps.opened, WatchedMumps.closed) == (1, 1) and _Watched.violations == []


def test_closes_racing_with_solves_never_close_a_solver_in_use_and_lose_none(watched, block):
    reference = SuperLUSolver().factorize(block.A).solve(block.b)
    errors: list = []
    done = threading.Event()

    def solve_many(backend: str, scale: float) -> None:
        try:
            for _ in range(25):
                res = api.solve_linear(block.A, scale * block.b, backend=backend, fallback=False)
                assert res.converged and res.backend == backend
                np.testing.assert_allclose(res.x, scale * reference, rtol=1e-9)
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    def close_many() -> None:
        while not done.is_set():
            api.close_pooled_solvers()
            time.sleep(0.001)

    solvers = [threading.Thread(target=solve_many, args=(backend, scale))
               for backend, scale in (("mumps", 1.0), ("mumps", 2.0), ("cholmod", 3.0), ("cholmod", 4.0))]
    closers = [threading.Thread(target=close_many) for _ in range(2)]
    for t in solvers + closers:
        t.start()
    for t in solvers:
        t.join(timeout=120)
    done.set()
    for t in closers:
        t.join(timeout=30)
    assert not errors and not any(t.is_alive() for t in solvers + closers)
    assert _Watched.violations == []
    api.close_pooled_solvers()
    for cls in (WatchedMumps, WatchedCholmod):
        assert cls.opened == cls.closed >= 1  # every solver that was made was closed, once
    assert api.WORKER_POOL.idle() == {}


# --------------------------------------------------------------- one run closes only the workers it used


def test_only_the_named_workers_are_closed(watched, block):
    watched.setattr(WatchedMumps, "worker_pid", 101, raising=False)
    watched.setattr(WatchedCholmod, "worker_pid", 202, raising=False)
    mine = api.solve_linear(block.A, block.b, backend="mumps", fallback=False)
    other = api.solve_linear(block.A, block.b, backend="cholmod", fallback=False)
    assert mine.stats["worker_pids"] == [101] and other.stats["worker_pids"] == [202]
    assert api.close_pooled_solvers([]) == 0 and api.close_pooled_solvers({999, None}) == 0
    assert sorted(api.WORKER_POOL.idle()) == ["cholmod", "mumps"]  # an empty or a foreign set ends none
    assert api.close_pooled_solvers(mine.stats["worker_pids"]) == 1
    assert list(api.WORKER_POOL.idle()) == ["cholmod"]
    assert (WatchedMumps.closed, WatchedCholmod.closed) == (1, 0)
    assert api.close_pooled_solvers(mine.stats["worker_pids"]) == 0  # safe to call twice
    assert api.close_pooled_solvers() == 1 and WatchedCholmod.closed == 1 and _Watched.violations == []


def test_the_worker_of_a_backend_that_failed_is_listed_too(watched, block):
    def fail(self, A, *, symmetric=True, positive_definite=True):
        raise SolverError("made to fail")

    watched.setattr(WatchedMumps, "worker_pid", 101, raising=False)
    watched.setattr(WatchedCholmod, "worker_pid", 202, raising=False)
    watched.setattr(WatchedMumps, "factorize", fail)
    with api.factorize(block.A, backend="mumps") as system:  # MUMPS fails, CHOLMOD takes over
        assert system.backend == "cholmod" and system.worker_pids == {101, 202}
        assert system.solve(block.b).stats["worker_pids"] == [101, 202]
        assert api.close_pooled_solvers(system.worker_pids) == 1  # CHOLMOD is still lent to this system
        assert WatchedMumps.closed == 1 and WatchedCholmod.closed == 0
    assert api.close_pooled_solvers(system.worker_pids) == 1 and WatchedCholmod.closed == 1


def test_closing_named_workers_races_with_solves_without_touching_one_in_use(watched, block):
    """Another thread keeps solving with the very worker that is being closed by its id."""
    watched.setattr(WatchedMumps, "worker_pid", 101, raising=False)
    errors: list = []
    done = threading.Event()

    def solve_many() -> None:
        try:
            for _ in range(40):
                assert api.solve_linear(block.A, block.b, backend="mumps", fallback=False).converged
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)
        finally:
            done.set()

    solving = threading.Thread(target=solve_many)
    solving.start()
    closed = 0
    while not done.is_set():
        closed += api.close_pooled_solvers({101})
        time.sleep(0.0005)
    solving.join(timeout=60)
    closed += api.close_pooled_solvers({101})
    assert not errors and _Watched.violations == []
    assert WatchedMumps.opened == WatchedMumps.closed == closed >= 1


@needs_oracle
def test_a_run_ends_its_own_real_worker_and_no_other(block):
    mine = api.solve_linear(block.A, block.b, backend="mumps", fallback=False)
    other = worker_pid(api.solve_linear(block.A, block.b, backend="cholmod", fallback=False))
    assert mine.stats["worker_pids"] == [worker_pid(mine)]
    assert api.close_pooled_solvers(mine.stats["worker_pids"]) == 1
    assert _gone(worker_pid(mine)) and _pid_alive(other)
    assert worker_pid(api.solve_linear(block.A, block.b, backend="cholmod", fallback=False)) == other  # still in use


@needs_oracle
def test_a_real_worker_survives_a_close_from_another_thread_while_it_is_lent(block):
    reference = SuperLUSolver().factorize(block.A).solve(block.b)
    idle_pid = worker_pid(api.solve_linear(block.A, block.b, backend="cholmod", fallback=False))
    with api.factorize(block.A, backend="mumps", fallback=False) as system:
        pid = int(system.stats["worker_pid"])
        closer = threading.Thread(target=api.close_pooled_solvers)
        closer.start()
        closer.join(timeout=30)
        assert not closer.is_alive() and _gone(idle_pid)  # the idle CHOLMOD worker went
        assert _pid_alive(pid)  # the MUMPS worker of the live system did not
        for scale in (1.0, -2.0):
            res = system.solve(scale * block.b)
            assert res.converged and worker_pid(res) == pid
            np.testing.assert_allclose(res.x, scale * reference, rtol=1e-8)
        system.refactorize(block.A)  # and the worker still takes new work
        assert int(system.stats["worker_pid"]) == pid
    assert api.WORKER_POOL.idle()["mumps"].worker_pid == pid and _pid_alive(pid)  # idle again after free()
    api.close_pooled_solvers()
    assert _gone(pid)


@needs_oracle
def test_real_solves_with_closes_from_another_thread_all_answer_and_leave_nothing(block):
    reference = SuperLUSolver().factorize(block.A).solve(block.b)
    pids: set[int] = set()
    errors: list = []
    done = threading.Event()

    def solve_many() -> None:
        try:
            for k in range(8):
                res = api.solve_linear(block.A, (k + 1.0) * block.b, backend="mumps", fallback=False)
                assert res.converged and res.backend == "mumps"
                np.testing.assert_allclose(res.x, (k + 1.0) * reference, rtol=1e-8)
                pids.add(worker_pid(res))
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)
        finally:
            done.set()

    solving = threading.Thread(target=solve_many)
    solving.start()
    closes = 0
    while not done.is_set():
        api.close_pooled_solvers()
        closes += 1
        time.sleep(0.01)
    solving.join(timeout=300)
    assert not errors and not solving.is_alive() and closes >= 1
    api.close_pooled_solvers()
    assert api.WORKER_POOL.idle() == {} and all(_gone(pid) for pid in pids)
    assert oracle.outstanding_shm_names() == []


@needs_oracle
def test_no_worker_and_no_shared_memory_survive_a_caller_that_dies(block, tmp_path):
    """The calling process is killed with an idle pooled worker and a shared-memory block it still holds."""
    code = textwrap.dedent(
        """
        import json, sys, time
        sys.path.insert(0, sys.argv[1])
        from fea.core.config import apply_runtime_env
        apply_runtime_env()
        import numpy as np
        import scipy.sparse as sp
        from fea.solvers import api, oracle
        n = 200
        A = sp.csr_array(sp.diags_array([-np.ones(n - 1), 2.5 * np.ones(n), -np.ones(n - 1)], offsets=[-1, 0, 1]))
        pids = [int(api.solve_linear(A, np.ones(n), backend=b, fallback=False, threads=1).stats["factor"]["worker_pid"])
                for b in ("mumps", "cholmod")]
        held = oracle._SharedBlock(1 << 20)  # as if the caller died in the middle of a transfer
        print(json.dumps({"pids": pids, "names": list(oracle._created_shm_names), "held": held.name}), flush=True)
        time.sleep(120)
        """
    )
    src = str(settings().root / "src")
    caller = subprocess.Popen([sys.executable, "-c", code, src], stdout=subprocess.PIPE, text=True)
    try:
        report = json.loads(caller.stdout.readline())
        assert all(_pid_alive(pid) for pid in report["pids"]) and _exists(report["held"])
        caller.kill()
        caller.wait(timeout=10)
        for pid in report["pids"]:
            assert _gone(pid), f"worker {pid} outlived its caller"
        assert [name for name in report["names"] if _exists(name)] == []
    finally:
        if caller.poll() is None:
            caller.kill()
        caller.stdout.close()


# --------------------------------------------------------------------------------- SuperLU as last resort


class _Failing:
    name = "fake_fail"

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        raise SolverError("boom: fake factorization failure")


class _Missing:
    name = "fake_missing"

    def __init__(self):
        raise ToolMissingError("fake tool is not installed", hint="install the fake tool")


class _Weak:
    """Factors, but as a preconditioner far too weak to converge in a few iterations."""

    name = "fake_weak"

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        d = 1.0 / A.diagonal()

        class Jacobi:
            exact, n, stats = False, A.shape[0], {"precision": "fp64-diagonal"}

            def solve(self, b):
                return d * b if b.ndim == 1 else d[:, None] * b

            def free(self):
                pass

        return Jacobi()


@pytest.fixture
def small_limit(monkeypatch, block):
    """SuperLU's fallback limit below the size of the test block, and a CPU chain of SuperLU alone."""
    for name, cls in (("fake_fail", "_Failing"), ("fake_missing", "_Missing"), ("fake_weak", "_Weak")):
        monkeypatch.setitem(SOLVER_FACTORIES, name, f"{__name__}:{cls}")
    monkeypatch.setattr(api, "CPU_FALLBACK_ORDER", ("superlu",))
    monkeypatch.setattr(api, "SUPERLU_FALLBACK_MAX_DOFS", block.n - 1)
    return monkeypatch


def test_the_limit_is_the_documented_one():
    assert api.SUPERLU_FALLBACK_MAX_DOFS == 100_000


def test_superlu_is_refused_as_a_fallback_above_the_limit(small_limit, block):
    with pytest.raises(SolverError) as err:
        api.solve_linear(block.A, block.b, backend="fake_fail")
    e = err.value
    assert e.code == "superlu_refused"
    assert f"{block.n - 1:,} unknowns" in e.message and f"{block.n:,}" in e.message
    assert "fake_fail" in e.hint and "boom: fake factorization failure" in e.hint  # what was missing, and why
    assert "backend='superlu'" in e.hint
    outcomes = [(a["backend"], a["outcome"]) for a in e.details["attempts"]]
    assert outcomes == [("fake_fail", "factor_failed"), ("superlu", "refused")]
    assert e.details["superlu_fallback_max_dofs"] == block.n - 1


def test_superlu_is_refused_at_the_end_of_the_automatic_chain(small_limit, block):
    small_limit.setattr(api, "AUTO_ORDER", ("fake_missing", "superlu"))
    with pytest.raises(SolverError) as err:
        api.solve_linear(block.A, block.b, device="cpu")
    assert err.value.code == "superlu_refused"
    assert "fake_missing" in err.value.hint and "fake tool is not installed" in err.value.hint


def test_superlu_runs_when_the_caller_names_it(small_limit, block):
    named = api.solve_linear(block.A, block.b, backend="superlu")
    assert named.converged and named.backend == "superlu" and named.fallback_from is None
    given = api.solve_linear(block.A, block.b, backend=SuperLUSolver())
    assert given.converged and given.backend == "superlu"
    with api.factorize(block.A, backend="superlu", fallback=False) as system:
        assert system.solve(block.b).converged


def test_superlu_still_is_the_fallback_up_to_the_limit(small_limit, block):
    small_limit.setattr(api, "SUPERLU_FALLBACK_MAX_DOFS", block.n)  # at the limit: allowed
    res = api.solve_linear(block.A, block.b, backend="fake_fail")
    assert res.converged and res.backend == "superlu" and res.fallback_from == "fake_fail"


def test_a_refusal_after_a_missed_tolerance_returns_the_best_answer_and_says_so(small_limit, block):
    res = api.solve_linear(block.A, block.b, backend="fake_weak", max_refinement_iterations=3)
    assert not res.converged and res.backend == "fake_weak"
    assert any(note.startswith("superlu: refused: not run as a fallback above") for note in res.notes)
    assert [a["outcome"] for a in res.stats["attempts"]] == ["factored", "not_converged", "refused"]


# ----------------------------------------------------------------------------------------- GPU off switch


@pytest.fixture
def gpu_off(monkeypatch):
    """GPU use switched off for the process, on a machine whose driver does report a card."""
    monkeypatch.setattr(api, "_gpu_allowed", lambda: False)
    monkeypatch.setattr(api, "_driver_reports_gpu", lambda: True)
    return monkeypatch


def test_gpu_backends_are_left_out_when_gpu_use_is_switched_off(gpu_off):
    assert api.gpu_present() is False
    assert api.backend_chain() == ["cholmod", "mumps", "superlu"]
    assert api.backend_chain(device="gpu") == ["cholmod", "mumps", "superlu"]
    assert api.backend_chain(device=0, positive_definite=False) == ["mumps", "superlu"]
    assert api.backend_chain("cudss") == ["cholmod", "mumps", "superlu"]
    assert api.backend_chain("cudss", symmetric=False) == ["mumps", "superlu"]
    with pytest.raises(ToolMissingError, match=api.GPU_OFF_REASON):
        api.backend_chain("cudss", fallback=False)
    assert api._probe("cudss") == "unavailable: GPU use is switched off for this process"


def test_with_gpu_use_allowed_the_chain_is_unchanged(monkeypatch):
    monkeypatch.setattr(api, "_gpu_allowed", lambda: True)
    monkeypatch.setattr(api, "_driver_reports_gpu", lambda: True)
    assert api.gpu_present() is True
    assert api.backend_chain() == ["cudss", "cholmod", "mumps", "superlu"]
    assert api.backend_chain("cudss", fallback=False) == ["cudss"]
    monkeypatch.setattr(api, "_driver_reports_gpu", lambda: False)
    assert api.gpu_present() is False and api.backend_chain() == ["cholmod", "mumps", "superlu"]


def test_the_switch_is_read_from_the_start_up_code_and_missing_means_allowed(monkeypatch):
    from fea.core import gpu as core_gpu

    monkeypatch.setattr(core_gpu, "gpu_allowed", lambda: False, raising=False)
    assert api._gpu_allowed() is False
    monkeypatch.setattr(core_gpu, "gpu_allowed", lambda: True, raising=False)
    assert api._gpu_allowed() is True
    monkeypatch.delattr(core_gpu, "gpu_allowed", raising=False)  # start-up code from before the switch
    assert api._gpu_allowed() is True


def test_a_gpu_request_with_the_switch_off_falls_back_and_says_why(gpu_off, block):
    gpu_off.setattr(api, "CPU_FALLBACK_ORDER", ("superlu",))
    gpu_off.setattr(api, "AUTO_ORDER", ("cudss", "superlu"))
    for kwargs in ({"backend": "cudss"}, {"device": "gpu"}, {"device": 0}):
        res = api.solve_linear(block.A, block.b, **kwargs)
        assert res.converged and res.backend == "superlu" and res.fallback_from == "cudss"
        assert f"cudss: unavailable: {api.GPU_OFF_REASON}" in res.notes
        assert res.stats["attempts"][0] == {"backend": "cudss", "outcome": "unavailable", "reason": api.GPU_OFF_REASON, "seconds": 0.0}
    quiet = api.solve_linear(block.A, block.b)  # nothing asked of the GPU: nothing to report
    assert quiet.converged and quiet.fallback_from is None and quiet.notes == []


def test_the_environment_variable_switches_the_gpu_off_in_a_fresh_process():
    """``FEA_GPU_DEVICE=none`` in a child process: no cuDSS in the chain, the reason in ``available_backends``,
    a cuDSS request answered on the CPU, and no GPU library loaded along the way."""
    from fea.core import gpu as core_gpu

    if not hasattr(core_gpu, "gpu_allowed"):
        pytest.skip("fea.core.gpu has no gpu_allowed(): the off switch has not landed")
    code = textwrap.dedent(
        """
        import json, sys
        sys.path.insert(0, sys.argv[1])
        from fea.core.config import apply_runtime_env, settings
        apply_runtime_env()
        import numpy as np
        import scipy.sparse as sp
        from fea.solvers import api
        n = 50
        A = sp.csr_array(sp.diags_array([-np.ones(n - 1), 2.5 * np.ones(n), -np.ones(n - 1)], offsets=[-1, 0, 1]))
        res = api.solve_linear(A, np.ones(n), backend="cudss")
        try:
            api.backend_chain("cudss", fallback=False)
            only_gpu = "no error"
        except Exception as exc:
            only_gpu = f"{type(exc).__name__}: {exc}"
        print(json.dumps({
            "gpu_device": settings().gpu_device,
            "gpu_present": api.gpu_present(),
            "chain": api.backend_chain(),
            "chain_gpu": api.backend_chain(device="gpu"),
            "available": api.available_backends(),
            "backend": res.backend, "fallback_from": res.fallback_from, "converged": res.converged, "notes": res.notes,
            "only_gpu": only_gpu,
            "gpu_modules": sorted(m for m in ("cupy", "warp", "nvmath", "pynvml") if m in sys.modules),
        }), flush=True)
        """
    )
    env = {**os.environ, "FEA_GPU_DEVICE": "none"}
    src = str(settings().root / "src")
    done = subprocess.run([sys.executable, "-c", code, src], capture_output=True, text=True, env=env, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["gpu_device"] is None and out["gpu_present"] is False
    assert "cudss" not in out["chain"] and "cudss" not in out["chain_gpu"]
    assert out["available"]["cudss"] == "unavailable: GPU use is switched off for this process"
    assert out["converged"] and out["backend"] != "cudss" and out["fallback_from"] == "cudss"
    assert "cudss: unavailable: GPU use is switched off for this process" in out["notes"]
    assert out["only_gpu"].startswith("ToolMissingError: GPU use is switched off for this process")
    assert out["gpu_modules"] == []  # the switch is honoured without loading a GPU library, the driver query included
