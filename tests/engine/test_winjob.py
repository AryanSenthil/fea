"""Job objects with real processes: tree kill, kill-on-close, the orphan test, memory cap, nesting, overhead."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects")

if sys.platform == "win32":
    import psutil

    from fea.core.errors import FeaError, InputError, NotSupportedError
    from fea.engine import affinity, winjob
    from fea.engine.winjob import JobObject, ProcessExitedError, spawn_in_job

PY = sys.executable
SRC = str(Path(__file__).resolve().parents[2] / "src")
#: The plan's orphan-test criterion: every descendant gone within this many seconds.
KILL_WITHIN_S = 1.0
#: spawn_in_job may cost at most this much more than a plain Popen (median, seconds).
SPAWN_OVERHEAD_LIMIT_S = 0.05

# A child that starts a sleeping grandchild, prints the grandchild's pid, then sleeps.
TREE = (
    "import subprocess, sys, time\n"
    "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
    "print(g.pid, flush=True)\n"
    "time.sleep(120)\n"
)
# Allocates 8 MiB chunks until the job's memory cap refuses; prints MiB reached, exits 3.
GREEDY = (
    "import sys\n"
    "chunks = []\n"
    "try:\n"
    "    while len(chunks) < 4096:\n"
    "        chunks.append(bytearray(8 << 20))\n"
    "except MemoryError:\n"
    "    print(len(chunks) * 8, flush=True)\n"
    "    sys.exit(3)\n"
    "print(-1, flush=True)\n"
)


def _tree(job: JobObject, **kw) -> tuple[subprocess.Popen, list[psutil.Process]]:
    """Start TREE in the job; return the Popen and every process of the tree (launcher, child, grandchild)."""
    proc = spawn_in_job([PY, "-c", TREE], job, stdout=subprocess.PIPE, text=True, **kw)
    grand = int(proc.stdout.readline())
    procs = [psutil.Process(pid) for pid in job.pids()]
    assert grand in {p.pid for p in procs}
    assert proc.pid in {p.pid for p in procs}
    return proc, procs


def _gone_within(procs: list[psutil.Process], seconds: float) -> tuple[list[psutil.Process], float]:
    t0 = time.perf_counter()
    _gone, alive = psutil.wait_procs(procs, timeout=seconds)
    return alive, time.perf_counter() - t0


def test_terminate_kills_child_and_grandchild():
    with JobObject() as job:
        proc, procs = _tree(job)
        assert len(procs) >= 2
        t0 = time.perf_counter()
        assert job.terminate(exit_code=7, timeout=KILL_WITHIN_S)
        alive, _ = _gone_within(procs, KILL_WITHIN_S)
        elapsed = time.perf_counter() - t0
        assert not alive, f"still alive after terminate: {alive}"
        assert elapsed < KILL_WITHIN_S
        assert proc.wait(timeout=5) == 7
        assert job.stats()["active_processes"] == 0
        proc.stdout.close()


def test_closing_the_handle_kills_the_tree():
    job = JobObject(kill_on_close=True)
    proc, procs = _tree(job)
    job.close()
    assert job.closed
    alive, elapsed = _gone_within(procs, KILL_WITHIN_S)
    assert not alive and elapsed < KILL_WITHIN_S
    proc.wait(timeout=5)
    proc.stdout.close()
    job.close()  # idempotent


def test_without_kill_on_close_the_tree_survives_close():
    job = JobObject(kill_on_close=False)
    proc, procs = _tree(job)
    job.close()
    time.sleep(0.3)
    try:
        assert all(p.is_running() for p in procs)
    finally:
        for p in procs:
            p.kill()
        psutil.wait_procs(procs, timeout=5)
        proc.stdout.close()


def test_orphan_engine_killed_leaves_no_descendant():
    """The plan's orphan test: kill the process that owns the job; its whole tree dies with it."""
    parent_code = (
        "import json, subprocess, sys, time\n"
        "from fea.engine.winjob import JobObject, spawn_in_job\n"
        "job = JobObject()\n"
        f"p = spawn_in_job([sys.executable, '-c', {TREE!r}], job, stdout=subprocess.PIPE, text=True)\n"
        "p.stdout.readline()\n"
        "time.sleep(0.5)  # let the grandchild's interpreter start too\n"
        "print(json.dumps(job.pids()), flush=True)\n"
        "time.sleep(120)\n"
    )
    env = {**os.environ, "PYTHONPATH": SRC}
    parent = subprocess.Popen([PY, "-c", parent_code], stdout=subprocess.PIPE, text=True, env=env)
    try:
        pids = json.loads(parent.stdout.readline())
        procs = [psutil.Process(pid) for pid in pids]
        assert len(procs) >= 2  # child and grandchild (plus the venv launcher's interpreters)
        # The venv launcher's real interpreter is the job owner; kill the whole parent side abruptly.
        owners = [psutil.Process(parent.pid), *psutil.Process(parent.pid).children(recursive=False)]
        owners = [p for p in owners if p.pid not in pids]
        t0 = time.perf_counter()
        for p in owners:
            p.kill()
        alive, _ = _gone_within(procs, KILL_WITHIN_S)
        elapsed = time.perf_counter() - t0
        assert not alive, f"orphans survived: {[p.pid for p in alive]}"
        assert elapsed < KILL_WITHIN_S
    finally:
        parent.kill()
        parent.wait(timeout=5)
        parent.stdout.close()


@pytest.mark.parametrize("with_lane", [False, True], ids=["no-lane", "lane"])
def test_memory_limit_stops_a_greedy_child(with_lane):
    limit = 256 << 20
    lane = affinity.plan_lanes(1, 4)[0] if with_lane else None
    with JobObject(memory_limit_bytes=limit) as job:
        proc = spawn_in_job([PY, "-c", GREEDY], job, lane=lane, stdout=subprocess.PIPE, text=True)
        out, _ = proc.communicate(timeout=120)
        stats = job.stats()
    reached_mib = int(out.strip())
    assert proc.returncode == 3, out
    assert 0 < reached_mib * 2**20 < limit
    assert stats["memory_limit_hit"]
    # Windows lets the peak run a few MiB over the cap (measured +3 MiB at 300 MiB); allow 5 %.
    assert limit - (32 << 20) < stats["peak_job_memory_bytes"] < limit * 1.05
    assert stats["memory_limit_bytes"] == limit


def test_stats_pids_and_events():
    burn = "import time\nt = time.perf_counter() + 0.4\nwhile time.perf_counter() < t: pass\n"
    with JobObject() as job:
        proc = spawn_in_job([PY, "-c", burn], job)
        assert proc.pid in job.pids()
        assert job.contains(proc.pid)
        proc.wait(timeout=30)
        assert job.wait(timeout=5)
        s = job.stats()
        events = job.events()
    assert s["total_processes"] >= 2 and s["active_processes"] == 0
    assert s["user_time_s"] > 0.2
    assert s["peak_process_memory_bytes"] > 1 << 20
    assert not s["memory_limit_hit"]
    kinds = [e["kind"] for e in events]
    assert "new_process" in kinds and "active_process_zero" in kinds
    assert proc.pid in {e.get("pid") for e in events}


def test_assign_exited_and_missing_process():
    done = subprocess.Popen([PY, "-c", "pass"])
    done.wait(timeout=30)
    with JobObject() as job:
        with pytest.raises(ProcessExitedError):
            job.assign(done.pid)  # Popen still holds the handle, so the pid is not reused yet
        with pytest.raises(ProcessExitedError):
            job.assign(0xFFFFFFF0)  # no such process


def test_nested_jobs_and_foreign_job():
    """A process already in a job can join an empty job (nested); a non-empty foreign job refuses it.

    The test runner itself already runs inside a job, so every spawn here is a nested job too.
    """
    outer, inner, foreign = JobObject(), JobObject(), JobObject()
    sleep = [PY, "-c", "import time; time.sleep(60)"]
    try:
        proc = spawn_in_job(sleep, outer)
        inner.assign(proc.pid)  # empty job: nests under ``outer``
        assert inner.contains(proc.pid) and outer.contains(proc.pid)
        other = spawn_in_job(sleep, foreign)
        with pytest.raises(FeaError) as err:
            foreign.assign(proc.pid)
        assert err.value.code == "job_assign_failed"
        assert inner.terminate(timeout=KILL_WITHIN_S)
        assert proc.wait(timeout=5) == 1
        assert outer.terminate(timeout=KILL_WITHIN_S)
        assert foreign.terminate(timeout=KILL_WITHIN_S)
        other.wait(timeout=5)
    finally:
        for j in (outer, inner, foreign):
            j.close()


def test_children_started_later_are_in_the_job():
    """Nothing escapes: a grandchild started after spawn is in the job (breakaway is not allowed)."""
    code = (
        "import subprocess, sys\n"
        "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], creationflags=0x01000000,\n"
        "                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        "print(g.pid, flush=True)\n"
    )  # 0x01000000 = CREATE_BREAKAWAY_FROM_JOB: must fail or stay in the job
    with JobObject() as job:
        proc = spawn_in_job([PY, "-c", code], job, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, err = proc.communicate(timeout=60)
        if out.strip():
            assert job.contains(int(out))
        else:
            assert "Access is denied" in err or "WinError 5" in err
        job.terminate(timeout=KILL_WITHIN_S)


def test_named_job_must_be_unique():
    name = f"fea-test-{os.getpid()}-{time.time_ns()}"
    with JobObject(name) as job:
        assert job.name == name
        with pytest.raises(InputError):
            JobObject(name)


def test_spawn_into_a_closed_job_leaves_nothing_behind():
    job = JobObject()
    job.close()
    marker = f"fea-orphan-marker-{time.time_ns()}"
    with pytest.raises(FeaError):
        spawn_in_job([PY, "-c", f"import time; time.sleep(30)  # {marker}"], job)
    time.sleep(0.2)
    left = [p for p in psutil.Process().children(recursive=True) if marker in " ".join(_cmdline(p))]
    assert not left


def _cmdline(p: psutil.Process) -> list[str]:
    try:
        return p.cmdline()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return []


def test_lane_env_sets_thread_pools_unless_given():
    lane = affinity.plan_lanes(1, 4)[0]
    show = "import os, json; print(json.dumps({k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}))"
    with JobObject() as job:
        p = spawn_in_job([PY, "-c", show], job, lane=lane, stdout=subprocess.PIPE, text=True)
        inherited = json.loads(p.communicate(timeout=30)[0])
        env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")} | {"OMP_NUM_THREADS": "2"}
        p = spawn_in_job([PY, "-c", show], job, lane=lane, env=env, stdout=subprocess.PIPE, text=True)
        explicit = json.loads(p.communicate(timeout=30)[0])
    assert inherited == {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}
    assert explicit["OMP_NUM_THREADS"] == "2" and explicit["MKL_NUM_THREADS"] == "4"


def test_spawn_overhead_against_plain_popen():
    """Median time for the call to return, spawn_in_job vs subprocess.Popen (cmd.exe /c exit)."""
    args = [os.environ.get("COMSPEC", r"C:\Windows\System32\cmd.exe"), "/c", "exit 0"]
    plain, injob = [], []
    with JobObject() as job:
        for _ in range(10):
            t0 = time.perf_counter()
            p = subprocess.Popen(args)
            plain.append(time.perf_counter() - t0)
            p.wait(timeout=30)
            t0 = time.perf_counter()
            p = spawn_in_job(args, job)
            injob.append(time.perf_counter() - t0)
            p.wait(timeout=30)
    overhead = statistics.median(injob) - statistics.median(plain)
    print(f"Popen {statistics.median(plain) * 1e3:.2f} ms, spawn_in_job {statistics.median(injob) * 1e3:.2f} ms")
    assert overhead < SPAWN_OVERHEAD_LIMIT_S


def test_prototypes_declare_64_bit_types():
    """Every kernel32 call has argtypes and restype (no 32-bit int truncation of handles or masks)."""
    k32 = affinity._kernel32()
    for name, (restype, argtypes) in affinity._PROTOTYPES.items():
        fn = getattr(k32, name)
        assert fn.restype is restype and fn.argtypes == argtypes, name
    import ctypes

    for name in ("OpenProcess", "OpenThread", "CreateJobObjectW", "CreateIoCompletionPort"):
        assert affinity._PROTOTYPES[name][0] is ctypes.c_void_p, name
    assert ctypes.sizeof(affinity.GROUP_AFFINITY) == 16
    assert ctypes.sizeof(winjob._EXTENDED_LIMIT_INFO) == 144
    assert ctypes.sizeof(winjob._BASIC_AND_IO_ACCOUNTING) == 96


def test_non_windows_raises_not_supported(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(NotSupportedError):
        JobObject()
    with pytest.raises(NotSupportedError):
        spawn_in_job([PY, "-c", "pass"], None)  # type: ignore[arg-type]
