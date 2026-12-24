"""One test per finding of the independent review of ``winjob.py`` and ``affinity.py``
(``scratch/codex/review-engine-win.md``). Each failed before its fix; the number in a test's name is the
finding's number. Finding 2 is real and not fixed at its root: its test is marked as an expected failure.
"""

from __future__ import annotations

import ctypes
import math
import subprocess
import sys
import textwrap
import threading
import time
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects and processor groups")

if sys.platform == "win32":
    import psutil

    from fea.core.errors import FeaError, InputError
    from fea.engine import affinity, winjob
    from fea.engine.affinity import GroupInfo, Lane, _Core, _Topology
    from fea.engine.winjob import JobObject, spawn_in_job

PY = sys.executable
SRC = str(Path(__file__).resolve().parents[2] / "src")
SLEEP = [PY, "-c", "import time; time.sleep(120)"]
GB = 2**30
HANDLE_FLAG_PROTECT_FROM_CLOSE = 2


def _fake_topology(groups: list[list[int]], *, numa_of_group: dict[int, int] | None = None) -> _Topology:
    """A machine made of processor groups, each a list of core masks (group-relative bits)."""
    infos, cores, numa, first = [], [], [], 0
    for g, masks in enumerate(groups):
        node = (numa_of_group or {}).get(g, g)
        active = 0
        for mask in masks:
            cores.append(_Core(len(cores), g, mask, node, -1, 0))
            active |= mask
        n = active.bit_length()
        infos.append(GroupInfo(g, n, n, active, first, len(masks), (node,)))
        numa.append((node, ((g, active),)))
        first += n
    return _Topology(tuple(infos), tuple(cores), tuple(numa), (), 1)


def _alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).is_running() and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


# ----------------------------------------------------------------------------- winjob.py
def test_review_1_a_close_in_another_thread_cannot_send_a_call_to_another_job(monkeypatch):
    """Thread A is about to terminate job 1; thread B closes job 1 and Windows hands its handle value to a new job."""
    k32 = affinity._kernel32()
    job = JobObject()
    own = spawn_in_job(SLEEP, job)
    stale = job.handle
    made: dict = {"spare": []}

    def thread_b():
        job.close()
        for _ in range(8):  # freed handle values are handed out again, the last freed first
            handle = k32.CreateJobObjectW(None, None)
            if handle == stale:
                made["handle"] = handle
                break
            made["spare"].append(handle)
        if "handle" in made:
            made["victim"] = subprocess.Popen(SLEEP)
            assert k32.AssignProcessToJobObject(handle, int(made["victim"]._handle))

    real = k32.TerminateJobObject

    def terminate_after_a_pause(handle, code):  # the moment between reading the handle and the native call
        b = threading.Thread(target=thread_b, daemon=True)
        b.start()
        b.join(1.5)
        made["thread"] = b
        return real(handle, code)

    monkeypatch.setattr(k32, "TerminateJobObject", terminate_after_a_pause)
    try:
        try:
            job.terminate(timeout=5)
        except FeaError as exc:  # "the job object is closed" once thread B got its turn: that is a fair answer
            assert exc.code == "job_closed"
        made["thread"].join(10)
        own.wait(timeout=10)  # the job's own process is gone either way
        if "victim" not in made:
            pytest.skip("Windows did not hand the handle value out again, so the race cannot be shown")
        time.sleep(0.2)
        assert made["victim"].poll() is None, "terminate() killed a process of another job"
    finally:
        monkeypatch.undo()
        if "victim" in made:
            made["victim"].kill()
        for handle in [*made["spare"], made.get("handle")]:
            if handle:
                k32.CloseHandle(handle)
        job.close()


ORPHAN = textwrap.dedent("""
    import os, sys
    sys.path.insert(0, sys.argv[1])
    from fea.engine.winjob import JobObject, spawn_in_job

    def engine_dies(self, proc, pid):  # after the child exists, before it is in the job
        print(pid, flush=True)
        os._exit(9)

    JobObject._assign_handle = engine_dies
    spawn_in_job([sys.executable, "-c", "import time; time.sleep(120)"], JobObject())
""")


@pytest.mark.xfail(strict=True, reason="review finding 2: real, not fixed. Joining the job at creation needs CreateProcessW "
                   "with PROC_THREAD_ATTRIBUTE_JOB_LIST, which subprocess.Popen cannot pass")
def test_review_2_an_engine_that_dies_while_spawning_leaves_no_suspended_child(tmp_path):
    out = tmp_path / "engine.out"  # a file, not a pipe: the child would inherit a pipe and hold it open
    with open(out, "w") as f:
        engine = subprocess.Popen([PY, "-c", ORPHAN, SRC], stdout=f, stderr=subprocess.STDOUT)
        assert engine.wait(timeout=60) == 9
    child = int(out.read_text().split()[0])
    time.sleep(0.5)
    left = _alive(child)
    if left:
        psutil.Process(child).kill()
    assert not left, "a suspended child outlived the engine"


def test_review_3_an_exit_code_of_259_is_not_a_running_process():
    p = subprocess.Popen([PY, "-c", "import os; os._exit(259)"])
    p.wait(timeout=30)
    assert p.returncode == affinity.STILL_ACTIVE
    assert affinity._process_alive(int(p._handle)) is False
    running = subprocess.Popen(SLEEP)
    try:
        assert affinity._process_alive(int(running._handle)) is True
    finally:
        running.kill()
        running.wait(timeout=30)
    assert affinity._process_alive(int(running._handle)) is False
    with pytest.raises(FeaError) as failed:  # a failed query is an error, not "it has exited"
        affinity._process_alive(0x7FFFFFF0)
    assert failed.value.details["winerror"] == 6  # ERROR_INVALID_HANDLE


def test_review_4_a_failed_spawn_is_cleaned_up_in_bounded_time(monkeypatch):
    k32 = affinity._kernel32()
    lane = affinity.plan_lanes(1, 1)[0]

    def no_lane(pid, lane):
        raise FeaError("no lane today", code="affinity_failed")

    monkeypatch.setattr(winjob, "apply_lane", no_lane)
    monkeypatch.setattr(k32, "TerminateProcess", lambda handle, code: 0)  # the kill itself fails
    monkeypatch.setattr(subprocess.Popen, "kill", lambda self: None)  # and so does the second attempt
    monkeypatch.setattr(winjob, "SPAWN_CLEANUP_WAIT_S", 0.5, raising=False)
    out: dict = {}

    def spawn():
        try:
            spawn_in_job(SLEEP, job, lane=lane)
        except BaseException as exc:  # noqa: BLE001
            out["exc"] = exc

    with JobObject() as job:
        t = threading.Thread(target=spawn, daemon=True)
        start = time.perf_counter()
        t.start()
        t.join(10)
        hung, took = t.is_alive(), time.perf_counter() - start
        left = job.pids()
        monkeypatch.undo()
        job.terminate()  # the suspended child had joined the job: this removes it (and ends a hung clean-up)
        t.join(10)
    assert not hung, "the clean-up waited without limit for a child that nothing can stop"
    assert took < 5.0
    assert isinstance(out["exc"], FeaError) and out["exc"].message == "no lane today"  # the first failure is the one reported
    assert len(left) == 1 and any("could not be stopped" in note for note in getattr(out["exc"], "__notes__", []))


def test_review_4_a_failed_spawn_leaves_no_process(monkeypatch):
    def no_lane(pid, lane):
        raise FeaError("no lane today", code="affinity_failed")

    monkeypatch.setattr(winjob, "apply_lane", no_lane)
    with JobObject() as job:
        with pytest.raises(FeaError, match="no lane today"):
            spawn_in_job(SLEEP, job, lane=affinity.plan_lanes(1, 1)[0])
        assert job.wait(5) and job.pids() == []


def test_review_11_a_failed_read_of_the_message_port_is_an_error():
    k32 = affinity._kernel32()
    job = JobObject()
    try:
        assert job.events() == []
        assert k32.CloseHandle(job._port)  # the port goes away behind the job's back
        with pytest.raises(FeaError) as failed:
            job.events()
        assert failed.value.details["winerror"] == 6  # ERROR_INVALID_HANDLE
    finally:
        job._port = None
        job.close()


def test_review_12_no_notification_is_not_proof_that_the_cap_held():
    with JobObject() as free, JobObject(memory_limit_bytes=GB) as capped:
        assert free.stats()["memory_limit_hit"] is False  # no cap, so nothing to hit
        assert capped.stats()["memory_limit_hit"] is None  # a cap and no message: not known
        greedy = "chunks = []\ntry:\n    while True: chunks.append(bytearray(64 << 20))\nexcept MemoryError:\n    pass\n"
        p = spawn_in_job([PY, "-c", greedy], capped)
        p.wait(timeout=120)
        stats = capped.stats()
    assert stats["memory_limit_hit"] is True and stats["peak_job_memory_bytes"] > 0.9 * GB
    assert stats["abnormal_exits"] == 0


def test_review_15_a_handle_that_does_not_close_is_still_owned():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.SetHandleInformation.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    job = JobObject()
    p = spawn_in_job(SLEEP, job)
    try:
        assert k32.SetHandleInformation(job.handle, HANDLE_FLAG_PROTECT_FROM_CLOSE, HANDLE_FLAG_PROTECT_FROM_CLOSE)
        with pytest.raises(FeaError):
            job.close()
        assert not job.closed and job.pids() == [p.pid] and p.poll() is None  # still open, still usable, said so
        assert k32.SetHandleInformation(job.handle, HANDLE_FLAG_PROTECT_FROM_CLOSE, 0)
        job.close()
        assert job.closed
        p.wait(timeout=10)  # kill on close
    finally:
        p.kill()
    assert affinity._close(0) is True and affinity._close(0x7FFFFFF0) is False


def test_review_17_messages_posted_before_close_are_kept():
    job = JobObject()
    p = spawn_in_job([PY, "-c", "pass"], job)
    p.wait(timeout=30)
    assert job.wait(10)
    job.close()
    kinds = [event["kind"] for event in job.events()]  # first read, after the close
    assert "new_process" in kinds and "active_process_zero" in kinds
    assert job.events() == job.events()


# ----------------------------------------------------------------------------- affinity.py
def test_review_5_the_default_lane_count_respects_the_processor_groups(monkeypatch):
    two_groups = _fake_topology([[1 << i for i in range(32)]] * 2)
    monkeypatch.setattr(affinity, "_topology", lambda: two_groups)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(total=64 * GB))
    lanes = affinity.default_lane_plan(threads_per_lane=20)  # 64 // 20 = 3, but only one such lane fits in a group
    assert [(lane.group, lane.threads) for lane in lanes] == [(0, 20), (1, 20)]
    wide = affinity.default_lane_plan(threads_per_lane=40)  # wider than a group: one lane of a whole group
    assert [(lane.threads, len(lane.cores)) for lane in wide] == [(32, 32), (32, 32)]
    with pytest.raises(InputError):
        affinity.default_lane_plan(threads_per_lane=20, n_lanes=3)  # asked for by number: said, not trimmed


def test_review_6_smt_lanes_are_never_undersized(monkeypatch):
    monkeypatch.setattr(affinity, "_topology", lambda: _fake_topology([[0x3, 0x4, 0x8]]))
    lanes = affinity.plan_lanes(2, 2, smt=True)
    assert [(lane.threads, lane.mask, lane.cores) for lane in lanes] == [(2, 0x3, (0,)), (2, 0xC, (1, 2))]
    with pytest.raises(InputError):
        affinity.plan_lanes(3, 2, smt=True)  # four processors cannot make three lanes of two
    monkeypatch.setattr(affinity, "_topology", lambda: _fake_topology([[0x3, 0xC, 0x10]]))
    lanes = affinity.plan_lanes(1, 3, smt=True)  # a lane owns whole cores and runs on exactly what was asked
    assert lanes[0].threads == 3 and lanes[0].mask.bit_count() == 3 and lanes[0].cores == (0, 1)
    assert [lane.threads for lane in affinity.plan_lanes(3, 1)] == [1, 1, 1]  # without SMT: one processor per core


def test_review_7_a_process_id_outside_32_bits_is_refused():
    p = subprocess.Popen(SLEEP)
    try:
        for pid in (2**32 + p.pid, -1, 0, 2**32, "12", 1.5, True):
            with pytest.raises(InputError):
                handle = affinity._open_process(pid, affinity.PROCESS_QUERY_LIMITED_INFORMATION)
                affinity._close(handle)  # before the fix: a handle to process p.pid
        with JobObject(kill_on_close=False) as job, pytest.raises(InputError):
            job.assign(2**32 + p.pid)
        handle = affinity._open_process(p.pid, affinity.PROCESS_QUERY_LIMITED_INFORMATION)
        assert handle and affinity._close(handle)
    finally:
        p.kill()


def test_review_8_a_lane_that_windows_would_read_differently_is_refused():
    for group, mask in ((0, -1), (0, 0), (0, 1 << 64), (-1, 1), (1 << 16, 1)):
        with pytest.raises(InputError):
            Lane(0, group, mask, (0,), 0, 1)
    with pytest.raises(InputError):
        Lane(0, 0, 1, (0,), 0, 0)  # no threads
    groups = affinity.processor_groups()
    p = subprocess.Popen(SLEEP)
    try:
        with pytest.raises(InputError, match="processor group"):
            affinity.apply_lane(p.pid, Lane(0, len(groups), 1, (0,), 0, 1))  # a group this machine does not have
        g = groups[0]
        if g.active_mask != (1 << 64) - 1:
            with pytest.raises(InputError, match="not active"):
                affinity.apply_lane(p.pid, Lane(0, 0, 1 << g.active_mask.bit_length(), (0,), 0, 1))
        assert p.pid not in affinity._lane_jobs
    finally:
        p.kill()


def test_review_9_an_affinity_report_is_one_consistent_snapshot():
    if len(affinity.processor_groups()) < 2:
        pytest.skip("needs two processor groups to move a process between")
    lanes = affinity.plan_lanes(2, 2)
    assert lanes[0].group != lanes[1].group
    by_name = {lane.name: lane for lane in lanes}
    stop = threading.Event()
    wrong: list[dict] = []
    with JobObject() as job:
        p = spawn_in_job(SLEEP, job, lane=lanes[0])

        def move():
            i = 0
            while not stop.is_set():
                i += 1
                affinity.apply_lane(p.pid, lanes[i % 2])

        mover = threading.Thread(target=move, daemon=True)
        mover.start()
        end = time.perf_counter() + 3.0
        reads = 0
        while time.perf_counter() < end:
            out = affinity.current_affinity(p.pid)
            reads += 1
            lane = by_name[out["lane"]]
            if out["group"] != lane.group or int(out["mask"], 16) != lane.mask:
                wrong.append(out)
        stop.set()
        mover.join(10)
        job.terminate()
    print(f"\n{reads} reports while the process was moved between two groups; {len(wrong)} inconsistent")
    assert reads > 100 and wrong == []


def test_review_10_thread_affinities_say_when_they_are_incomplete(monkeypatch):
    with JobObject() as job:
        p = spawn_in_job(SLEEP, job)
        time.sleep(0.3)
        full = affinity.current_affinity(p.pid, threads=True)
        assert full["threads"] and full["threads_unread"] == 0

        def denied(self):
            raise psutil.AccessDenied(self.pid)

        with monkeypatch.context() as m:
            m.setattr(psutil.Process, "threads", denied)
            with pytest.raises(FeaError) as refused:
                affinity.current_affinity(p.pid, threads=True)  # before the fix: "threads": []
            assert refused.value.code == "process_access"

        k32 = affinity._kernel32()

        def no_thread(access, inherit, tid):
            ctypes.set_last_error(affinity.ERROR_ACCESS_DENIED)
            return None

        with monkeypatch.context() as m:
            m.setattr(k32, "OpenThread", no_thread)
            partial = affinity.current_affinity(p.pid, threads=True)
        assert partial["threads"] == [] and partial["threads_unread"] == sum(t["count"] for t in full["threads"])
        job.terminate()


def test_review_13_no_elapsed_cpu_time_is_not_full_load(monkeypatch):
    sample = [(1000, 2000)] * 4
    monkeypatch.setattr(affinity, "_cpu_times", lambda: sample)
    util = affinity.per_cpu_percent(0.0)
    assert len(util) == 4 and all(math.isnan(u) for u in util)  # before the fix: 100.0
    samples = iter([[(1000, 2000), (0, 0)], [(1500, 3000), (0, 1000)]])
    monkeypatch.setattr(affinity, "_cpu_times", lambda: next(samples))
    assert affinity.per_cpu_percent(0.0) == [50.0, 100.0]
    with pytest.raises(InputError):
        affinity.per_cpu_percent(-1.0)


def test_review_14_numa_discovery_hides_no_error_and_invents_no_node(monkeypatch):
    real = affinity._glpi

    def numa_ex_fails(code):
        def glpi(relation):
            if relation == affinity._RELATION_NUMA_EX:
                raise affinity._win_error("GetLogicalProcessorInformationEx(6)", code)
            return real(relation)
        return glpi

    monkeypatch.setattr(affinity, "_glpi", numa_ex_fails(affinity.ERROR_INSUFFICIENT_BUFFER))
    with pytest.raises(FeaError):  # before the fix: a silent fall-back to the older query
        affinity._topology.__wrapped__()
    monkeypatch.setattr(affinity, "_glpi", numa_ex_fails(affinity.ERROR_INVALID_PARAMETER))  # "not known on this Windows"
    assert len(affinity._topology.__wrapped__().cores) == len(affinity._topology().cores)

    def no_numa_records(relation):
        return b"" if relation in (affinity._RELATION_NUMA_EX, affinity._RELATION_NUMA) else real(relation)

    monkeypatch.setattr(affinity, "_glpi", no_numa_records)
    unknown = affinity._topology.__wrapped__()
    assert {c.numa_node for c in unknown.cores} == {affinity.UNKNOWN_NUMA_NODE}  # before the fix: node 0, made up
    assert all(g.numa_nodes == () for g in unknown.groups)
    monkeypatch.setattr(affinity, "_topology", lambda: unknown)
    assert all(core["numa_node"] is None for core in affinity.topology()["cores"])
    assert all(lane.numa_node is None for lane in affinity.plan_lanes(2, 2))


def test_review_14_a_buffer_that_became_too_small_is_asked_for_again(monkeypatch):
    k32 = affinity._kernel32()
    real = k32.GetLogicalProcessorInformationEx
    calls = {"n": 0}

    def grew_meanwhile(relation, buf, length):
        ok = real(relation, buf, length)
        calls["n"] += 1
        if calls["n"] == 1:
            length._obj.value -= 8  # the first size answer is already too small when the data is read
        return ok

    monkeypatch.setattr(k32, "GetLogicalProcessorInformationEx", grew_meanwhile)
    raw = affinity._glpi(affinity._RELATION_GROUP)  # before the fix: FeaError, [WinError 122]
    assert calls["n"] >= 3 and len(raw) > 0


def test_review_16_a_lane_registration_can_be_released_when_the_process_exits():
    lane = affinity.plan_lanes(1, 2)[0]
    with JobObject() as job:
        p = spawn_in_job([PY, "-c", "pass"], job, lane=lane)
        p.wait(timeout=30)
        assert p.pid in affinity._lane_jobs
        assert affinity.release_lane(p.pid) is True  # before the fix: kept until some later apply_lane
        assert p.pid not in affinity._lane_jobs and affinity.release_lane(p.pid) is False
        q = spawn_in_job([PY, "-c", "pass"], job, lane=lane)
        q.wait(timeout=30)
        assert affinity.release_exited_lanes() >= 1 and q.pid not in affinity._lane_jobs


def test_review_18_the_memory_rule_is_the_documented_one(monkeypatch):
    """Lanes share what is left after the reserve, and never less than half the machine's memory."""
    monkeypatch.setattr(affinity, "_topology", lambda: _fake_topology([[1 << i for i in range(16)]]))
    for total_gb, share_gb in ((24, 12), (128, 112), (8, 4)):
        monkeypatch.setattr(psutil, "virtual_memory", lambda total=total_gb: types.SimpleNamespace(total=total * GB))
        lanes = affinity.default_lane_plan(threads_per_lane=4, n_lanes=1)
        assert lanes[0].memory_bytes == share_gb * GB
    assert "half" in affinity.default_lane_plan.__doc__ and "half" in affinity.usable_memory_bytes.__doc__
