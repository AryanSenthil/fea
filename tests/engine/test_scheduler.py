"""The scheduler: lane layout, lanes limiting concurrency, GPU routing, crashes, cancel, process-tree clean-up."""

import sys
import time
import types

import psutil
import pytest
from test_worker_commands import alive, pids_in, wait_for_progress, wait_until

from fea.core.errors import InputError
from fea.engine import scheduler as sched
from fea.engine.scheduler import LaneSpec, Scheduler, default_lanes, make_lanes
from fea.engine.store import Catalog

GRACE = 1.0  # cancel grace used in these tests (seconds); the default is scheduler.CANCEL_GRACE_SECONDS
GB = 2**30


class Rig:
    """A catalog and a scheduler on one workspace, with the few calls the tests need."""

    def __init__(self, workspace, lanes, grace=GRACE, gpu_warm_up=False):
        self.workspace = workspace
        self.catalog = Catalog(workspace)
        # no GPU solver warm-up: these GPU lanes are slots, the test commands never touch a card
        self.scheduler = Scheduler(self.catalog, lanes, cancel_grace_seconds=grace, gpu_warm_up=gpu_warm_up)
        self.scheduler.start()

    def submit(self, command, args=None, kind="cpu", exclusive=False):
        job = self.catalog.create_job(command, args or {}, lane_kind=kind, exclusive=exclusive)[0]
        self.scheduler.notify()
        return job.id

    def wait(self, job_id, timeout=60.0):
        wait_until(lambda: self.catalog.get_job(job_id).done, timeout)
        return self.catalog.get_job(job_id, with_events=True)

    def cancel(self, job_id):
        self.catalog.request_cancel(job_id)
        self.scheduler.notify()

    def launcher_pid(self, job_id):
        """The pid the scheduler started for the job (the event is written just after the job turns running)."""
        assert wait_until(lambda: pids_in(self.catalog.events(job_id), "pid"), 10), "no worker pid event"
        (pid,) = pids_in(self.catalog.events(job_id), "pid")
        return pid

    def close(self):
        self.scheduler.stop(0.2)
        self.catalog.close()


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    from fea.core.workspace import Workspace

    r = Rig(Workspace(tmp_path_factory.mktemp("scheduler") / "ws").ensure(), make_lanes(4, 1, gpus=[1]))
    yield r
    r.close()


@pytest.fixture(params=["job_object", "psutil"])
def mode(request, monkeypatch):
    """Run a test with the Windows helpers and again without them (the psutil fallback)."""
    if request.param == "job_object":
        pytest.importorskip("fea.engine.winjob")
        if sys.platform != "win32":
            pytest.skip("job objects are Windows-only")
    else:
        monkeypatch.setitem(sys.modules, "fea.engine.winjob", None)  # importing it now raises ImportError
        monkeypatch.setitem(sys.modules, "fea.engine.affinity", None)
    return request.param


def _mode_note(events):
    return next(e.message for e in events if e.kind == "log" and e.message.startswith("lane "))


# ----------------------------------------------------------------------------- lane layout
def _settings(monkeypatch, **values):
    """Stand-in for ``fea.core.config.settings()``: the lane layout reads its numbers there, not in the environment."""
    base = {"cpu_threads": 16, "cpu_lanes": None, "lane_threads": None, "gpu_lanes": None, "lane_memory_gb": None, "gpu_device": 0}
    monkeypatch.setattr("fea.core.config.settings", lambda: types.SimpleNamespace(**{**base, **values}))


def _fake_machine(monkeypatch, cores, ram_gb, gpus, **settings):
    """A machine without the Windows helpers: the scheduler's own rule over psutil and NVML decides."""
    monkeypatch.setattr(psutil, "cpu_count", lambda logical=True: cores * 2 if logical else cores)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(total=ram_gb * GB))
    monkeypatch.setattr(sched, "_nvml_cards", lambda: list(gpus))
    monkeypatch.setitem(sys.modules, "fea.engine.affinity", None)  # importing it now raises ImportError
    monkeypatch.setitem(sys.modules, "fea.engine.gpus", None)
    _settings(monkeypatch, **settings)


def _layout(lanes):
    return [(lane.name, lane.kind, lane.threads, lane.gpu) for lane in lanes]


def test_default_lanes_follow_the_hardware(monkeypatch):
    _fake_machine(monkeypatch, cores=64, ram_gb=128, gpus=[(0, True), (1, False)])  # machine A
    lanes = default_lanes()
    assert _layout(lanes) == [(f"cpu-{i}", "cpu", 16, None) for i in range(4)] + [("gpu-1", "gpu", 8, 1)]
    assert {lane.memory_limit_bytes for lane in lanes} == {None}  # no memory cap unless the settings give one
    assert all(lane.affinity is None for lane in lanes)  # no helper, no pinning

    _fake_machine(monkeypatch, cores=32, ram_gb=128, gpus=[(0, True)])  # machine B: one card, with the display
    assert _layout(default_lanes()) == [("cpu-0", "cpu", 16, None), ("cpu-1", "cpu", 16, None), ("gpu-0", "gpu", 8, 0)]

    _fake_machine(monkeypatch, cores=4, ram_gb=8, gpus=[])  # a laptop: one lane of all cores, no GPU lane
    lanes = default_lanes()
    assert _layout(lanes) == [("cpu-0", "cpu", 4, None)] and lanes[0].memory_limit_bytes is None

    _fake_machine(monkeypatch, cores=64, ram_gb=32, gpus=[(0, False), (1, False)])  # memory limits the lane count
    assert [lane.name for lane in default_lanes()] == ["cpu-0", "cpu-1", "gpu-0", "gpu-1"]


def test_default_lanes_follow_the_settings(monkeypatch):
    machine = {"cores": 64, "ram_gb": 128, "gpus": [(0, True), (1, False)]}
    _fake_machine(monkeypatch, **machine, cpu_lanes=3, lane_threads=4, gpu_lanes=(0, 1), lane_memory_gb=2)
    lanes = default_lanes()
    assert _layout(lanes) == [(f"cpu-{i}", "cpu", 4, None) for i in range(3)] + [("gpu-0", "gpu", 4, 0), ("gpu-1", "gpu", 4, 1)]
    assert {lane.memory_limit_bytes for lane in lanes} == {2 * GB}  # the optional cap, for every lane
    _fake_machine(monkeypatch, **machine, gpu_lanes=(), lane_memory_gb=0)  # no GPU lane; 0 is "no cap" as well
    lanes = default_lanes()
    assert len(lanes) == 4 and all(lane.kind == "cpu" and lane.memory_limit_bytes is None for lane in lanes)
    _fake_machine(monkeypatch, **machine, gpu_device=None)  # GPU use switched off: no GPU lane ...
    assert [lane.kind for lane in default_lanes()] == ["cpu"] * 4
    _fake_machine(monkeypatch, **machine, gpu_device=None, gpu_lanes=(1,))  # ... unless a lane is asked for by name
    assert _layout(default_lanes())[-1] == ("gpu-1", "gpu", 8, 1)
    _fake_machine(monkeypatch, **machine, lane_memory_gb=-1)
    with pytest.raises(InputError):
        default_lanes()


def test_the_lane_layout_reads_no_environment_variable(monkeypatch):
    """``FEA_CPU_LANES`` and the others reach the engine through ``settings()`` only (review of the first build)."""
    _fake_machine(monkeypatch, cores=64, ram_gb=128, gpus=[(0, True), (1, False)])
    before = [lane.to_dict() for lane in default_lanes()]
    for name, value in (("FEA_CPU_LANES", "7"), ("FEA_LANE_THREADS", "2"), ("FEA_GPU_LANES", "none"), ("FEA_LANE_MEMORY_GB", "1")):
        monkeypatch.setenv(name, value)
    assert [lane.to_dict() for lane in default_lanes()] == before
    assert not [name for name in vars(sched) if name.startswith("ENV_")]


def test_default_lanes_adopt_the_lane_plan_of_the_affinity_module(monkeypatch):
    """With ``fea.engine.affinity`` present its plan gives the names, threads and cores; the cap comes from the settings."""
    plan = [types.SimpleNamespace(name=f"cpu-{i}", threads=12, memory_bytes=20 * GB) for i in range(3)]
    monkeypatch.setattr(sched, "_default_plan", lambda: plan)
    monkeypatch.setattr(sched, "_compute_gpu_indices", lambda: [1])
    _settings(monkeypatch)
    lanes = default_lanes()
    assert _layout(lanes) == [(f"cpu-{i}", "cpu", 12, None) for i in range(3)] + [("gpu-1", "gpu", 8, 1)]
    assert [lane.affinity for lane in lanes] == [*plan, None]  # CPU lanes carry the plan's core sets
    assert {lane.memory_limit_bytes for lane in lanes} == {None}  # the plan's memory share is information, not a cap
    _settings(monkeypatch, lane_memory_gb=4)
    assert {lane.memory_limit_bytes for lane in default_lanes()} == {4 * GB}


def test_lanes_of_this_machine():
    from fea.core.config import settings

    lanes = default_lanes()
    cpu = [lane for lane in lanes if lane.kind == "cpu"]
    assert cpu and len({lane.name for lane in lanes}) == len(lanes)
    assert all(1 <= lane.threads <= psutil.cpu_count(logical=False) for lane in cpu)
    assert len(cpu) * cpu[0].threads <= psutil.cpu_count(logical=False)
    assert {lane.gpu for lane in lanes if lane.kind == "gpu"} <= {index for index, _ in sched._nvml_cards()}
    assert {lane.memory_limit_bytes for lane in lanes} == {sched.memory_cap_bytes(settings().lane_memory_gb)}
    print(f"\nlanes on this machine: {[lane.to_dict() for lane in lanes]}")
    if sys.platform == "win32":
        affinity = pytest.importorskip("fea.engine.affinity")
        plan = affinity.default_lane_plan()
        assert [(lane.name, lane.threads) for lane in cpu] == [(p.name, p.threads) for p in plan]
        assert all(lane.affinity is not None for lane in cpu)
        if settings().gpu_lanes is None and not settings().gpu_device_set:  # else the owner chose the card (test_gpu_choice)
            gpus = pytest.importorskip("fea.engine.gpus")
            assert [lane.gpu for lane in lanes if lane.kind == "gpu"] == [g.index for g in gpus.compute_gpus()]


def test_make_lanes_and_unique_names(workspace):
    lanes = make_lanes(2, 3, gpus=[0, 1], memory_limit_bytes=GB, pin=False)
    assert _layout(lanes) == [("cpu-0", "cpu", 3, None), ("cpu-1", "cpu", 3, None), ("gpu-0", "gpu", 3, 0), ("gpu-1", "gpu", 3, 1)]
    assert all(lane.memory_limit_bytes == GB and lane.affinity is None for lane in lanes)
    assert lanes[0].to_dict() == {"name": "cpu-0", "kind": "cpu", "threads": 3, "gpu": None, "memory_limit_bytes": GB, "pinned": False}
    catalog = Catalog(workspace)
    with pytest.raises(InputError):
        Scheduler(catalog, [LaneSpec("cpu-0", "cpu", 1), LaneSpec("cpu-0", "cpu", 1)])
    catalog.close()


# ----------------------------------------------------------------------------- running jobs
def test_two_lanes_run_four_jobs_two_at_a_time(workspace):
    r = Rig(workspace, make_lanes(2, 1))
    try:
        ids = [r.submit("etest.sleep", {"seconds": 1.0}) for _ in range(4)]
        most = 0
        while not all(r.catalog.get_job(i).done for i in ids):
            most = max(most, len(r.scheduler.running()))
            time.sleep(0.01)
        jobs = [r.wait(i) for i in ids]
        assert [j.state for j in jobs] == ["succeeded"] * 4
        assert most == 2
        assert {j.lane for j in jobs} == {"cpu-0", "cpu-1"}
        assert [j.started for j in jobs] == sorted(j.started for j in jobs)  # first in, first out
        # At any instant at most two jobs are between "started" and "finished".
        marks = sorted([(j.started, 1) for j in jobs] + [(j.finished, -1) for j in jobs])
        level, peak = 0, 0
        for _, step in marks:
            level += step
            peak = max(peak, level)
        assert peak == 2
        assert min(jobs[2].started, jobs[3].started) >= min(jobs[0].finished, jobs[1].finished)  # the third waited for a lane
        status = r.scheduler.status()
        assert status["running"] and [lane["name"] for lane in status["lanes"]] == ["cpu-0", "cpu-1"]
    finally:
        r.close()


def test_a_gpu_lane_worker_is_told_its_card_and_a_cpu_lane_worker_to_use_none(rig):
    gpu_id, cpu_id = rig.submit("etest.gpu_env", kind="gpu"), rig.submit("etest.env")
    gpu, cpu = rig.wait(gpu_id), rig.wait(cpu_id)
    assert gpu.state == "succeeded" and gpu.lane == "gpu-1"
    assert gpu.result["env"]["FEA_GPU_DEVICE"] == "1" and gpu.result["env"]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert gpu.result["env"]["CUDA_VISIBLE_DEVICES"] is None  # no card is hidden: the worker is told which one is its own
    assert gpu.result["gpu_device"] == 1 and gpu.result["gpu_allowed"] is True and gpu.result["lane"] == "gpu-1"
    assert "GPU 1" in _mode_note(gpu.events)
    assert cpu.state == "succeeded" and cpu.lane.startswith("cpu-")
    assert cpu.result["env"]["FEA_GPU_DEVICE"] == "none" and cpu.result["env"]["CUDA_VISIBLE_DEVICES"] is None
    assert cpu.result["gpu_device"] is None and cpu.result["gpu_allowed"] is False  # fea.core.gpu refuses a card here
    assert "no GPU" in _mode_note(cpu.events)
    assert cpu.result["env"]["OMP_NUM_THREADS"] == "1" and cpu.result["cpu_threads"] == 1


def test_a_crashing_worker_is_reported_failed_and_the_scheduler_keeps_going(rig):
    crash_id, after_id = rig.submit("etest.crash", {"code": 7}), rig.submit("etest.sleep", {"seconds": 0.1})
    crash, after = rig.wait(crash_id), rig.wait(after_id)
    assert crash.state == "failed" and crash.error["code"] == "worker_died"
    assert crash.error["details"]["exit_code"] == 7 and "exited with code 7" in crash.error["message"]
    assert crash.error["details"]["log"].endswith("worker.log") and "worker pid" in crash.error["details"]["log_tail"]
    assert crash.events[-1].kind == "state" and crash.events[-1].message == "failed"
    assert after.state == "succeeded"
    assert wait_until(lambda: not rig.scheduler.running(), 5)  # every lane is free again


def test_engine_errors_and_unknown_commands_fail_with_their_code(rig):
    bad, unknown = rig.wait(rig.submit("etest.bad_input")), rig.wait(rig.submit("etest.not_registered"))
    assert bad.state == "failed" and bad.error["code"] == "invalid_input" and bad.error["hint"]
    assert unknown.state == "failed" and "unknown command" in unknown.error["message"]


def test_cooperative_cancel_is_fast(rig):
    job_id = rig.submit("etest.sleep", {"seconds": 60, "steps": 3000})
    wait_for_progress(rig.catalog, job_id)
    start = time.perf_counter()
    rig.cancel(job_id)
    job = rig.wait(job_id, 10)
    elapsed = time.perf_counter() - start
    assert job.state == "cancelled" and job.error is None and job.result is None
    assert elapsed < 2.0, f"cooperative cancel took {elapsed:.2f} s"
    assert elapsed < GRACE  # it stopped by itself, it was not killed
    assert not any("killed" in e.message for e in job.events)
    print(f"\ncooperative cancel: {elapsed * 1000:.0f} ms from request to final state")


def test_cancel_before_the_command_starts_kills_at_once(rig):
    job_id = rig.submit("etest.ignore_cancel", {"seconds": 60})
    assert wait_until(lambda: rig.catalog.get_job(job_id).state == "running", 10)
    start = time.perf_counter()
    rig.cancel(job_id)  # the worker is still importing: nothing of the command has run
    job = rig.wait(job_id, 10)
    elapsed = time.perf_counter() - start
    assert job.state == "cancelled" and elapsed < GRACE
    assert any("before the command started" in e.message for e in job.events)
    assert not any(e.kind == "progress" for e in job.events)


def test_a_job_that_ignores_cancel_is_killed_after_the_grace_period_with_its_children(rig, mode):
    job_id = rig.submit("etest.spawn_child", {"seconds": 120})
    events = wait_for_progress(rig.catalog, job_id)
    (child,), (interpreter,), launcher = pids_in(events, "child"), pids_in(events, "worker"), rig.launcher_pid(job_id)
    assert alive(child) and alive(interpreter) and alive(launcher)
    start = time.perf_counter()
    rig.cancel(job_id)
    job = rig.wait(job_id, 15)
    elapsed = time.perf_counter() - start
    assert job.state == "cancelled"
    assert GRACE <= elapsed < GRACE + 1.5, f"killed after {elapsed:.2f} s with a grace of {GRACE} s"
    assert any("did not stop within" in e.message and "killed" in e.message for e in job.events)
    # The final state is written after the tree is gone; allow the plan's 1 s anyway.
    gone = time.perf_counter()
    assert wait_until(lambda: not (alive(child) or alive(interpreter) or alive(launcher)), 1.0)
    assert ("; job object (" in _mode_note(job.events)) == (mode == "job_object")
    assert ("no job object" in _mode_note(job.events)) == (mode == "psutil")
    print(f"\n[{mode}] deaf job killed {elapsed:.2f} s after cancel; tree gone {1000 * (time.perf_counter() - gone):.0f} ms after the final state")


def test_children_do_not_outlive_a_finished_or_crashed_job(rig, mode):
    done_id = rig.submit("etest.spawn_child", {"seconds": 0.3})
    crash_id = rig.submit("etest.crash", {"code": 9, "spawn_child": True})
    done, crash = rig.wait(done_id), rig.wait(crash_id)
    assert done.state == "succeeded" and crash.state == "failed" and crash.error["code"] == "worker_died"
    for job in (done, crash):
        (child,) = pids_in(job.events, "child")
        assert wait_until(lambda child=child: not alive(child), 1.0), f"child {child} of a {job.state} job is still running"
    assert wait_until(lambda: not rig.scheduler.running(), 5)  # every lane is free again


def test_memory_cap_stops_only_that_job(workspace, mode):
    r = Rig(workspace, make_lanes(2, 1, memory_limit_bytes=GB))
    try:
        hog_id, other_id = r.submit("etest.hog_memory", {"chunk_mb": 64, "max_mb": 3072, "pause": 0.1}), r.submit("etest.sleep", {"seconds": 3.0})
        hog, other = r.wait(hog_id, 90), r.wait(other_id, 90)
        assert hog.state == "failed" and hog.error["code"] == "out_of_memory", hog.error
        assert other.state == "succeeded"  # the neighbour in the other lane is untouched
        assert "memory cap 1.0 GB" in _mode_note(hog.events)
        reached = max(int(e.message.split()[0]) for e in hog.events if e.kind == "progress")
        assert 256 <= reached < 3072
        print(f"\n[{mode}] memory cap 1 GB: stopped after allocating {reached} MB; error: {hog.error['message']}")
    finally:
        r.close()


def test_job_for_a_missing_lane_kind_fails(workspace):
    r = Rig(workspace, make_lanes(1, 1))
    try:
        job = r.wait(r.submit("etest.gpu_env", kind="gpu"), 10)
        assert job.state == "failed" and job.error["code"] == "tool_missing" and "GPU lane" in job.error["message"]
        assert [e.message for e in job.events] == ["queued", "failed"]  # it never ran
    finally:
        r.close()


# ----------------------------------------------------------------------------- restart and stop
def test_recover_marks_running_jobs_interrupted(workspace):
    catalog = Catalog(workspace)
    was_running = catalog.create_job("etest.sleep", {})[0]
    catalog.claim_job(was_running.id, "cpu-0")
    catalog.add_event(was_running.id, "progress", "half way", 0.5)
    catalog.set_runtime(was_running.id, pid=2**22 + 12345, worker_pid=None)  # a process that does not exist
    was_queued = catalog.create_job("etest.sleep", {})[0]
    before = catalog.events(was_running.id)

    report = Scheduler(catalog, make_lanes(1, 1)).recover(queued="requeue")
    assert report == {"interrupted": [was_running.id], "requeued": [was_queued.id]}
    job = catalog.get_job(was_running.id, with_events=True)
    assert job.state == "interrupted" and job.error["code"] == "interrupted" and job.progress == 0.5
    assert job.events[: len(before)] == before and job.events[-1].message == "interrupted"  # nothing lost
    assert catalog.get_job(was_queued.id).state == "queued"

    report = Scheduler(catalog, make_lanes(1, 1)).recover(queued="interrupt")
    assert report == {"interrupted": [was_queued.id], "requeued": []}
    assert catalog.get_job(was_queued.id).state == "interrupted"
    catalog.close()


def test_stop_interrupts_running_jobs_and_leaves_no_process(workspace):
    r = Rig(workspace, make_lanes(3, 1))
    polite = r.submit("etest.sleep", {"seconds": 60, "steps": 3000})
    deaf = r.submit("etest.spawn_child", {"seconds": 120})
    starting = None
    try:
        wait_for_progress(r.catalog, polite)
        events = wait_for_progress(r.catalog, deaf)
        pids = pids_in(events, "child") + pids_in(events, "worker") + [r.launcher_pid(polite), r.launcher_pid(deaf)]
        starting = r.submit("etest.sleep", {"seconds": 60})  # its worker is still starting when the engine stops
        pids.append(r.launcher_pid(starting))
        waiting = r.submit("etest.sleep", {"seconds": 60})  # no lane left: stays queued
        assert all(alive(p) for p in pids)
        start = time.perf_counter()
        r.scheduler.stop(0.5)
        elapsed = time.perf_counter() - start
        assert not any(alive(p) for p in pids)  # none survives
        assert r.scheduler.running() == {}
        states = {name: r.catalog.get_job(i).state for name, i in
                  (("polite", polite), ("deaf", deaf), ("starting", starting), ("waiting", waiting))}
        assert states == {"polite": "interrupted", "deaf": "interrupted", "starting": "interrupted", "waiting": "queued"}
        assert r.catalog.get_job(polite).error["code"] == "interrupted"
        assert elapsed < 0.5 + 3.0
        print(f"\nstop with three running jobs (one deaf, grace 0.5 s): {elapsed:.2f} s")
    finally:
        r.close()
