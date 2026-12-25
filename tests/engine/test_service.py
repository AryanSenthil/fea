"""The engine service behind the ``Engine`` seam: jobs, calls, cancel, crashes, restarts, the workspace lock."""

import asyncio
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest
import test_worker_commands  # noqa: F401 - registers the etest.* commands
from test_worker_commands import alive, pids_in, wait_for_progress, wait_until, worker_env

from fea.core.config import settings
from fea.core.errors import FeaError, InputError, NotFoundError, ToolMissingError
from fea.engine import scheduler as sched
from fea.engine import service as service_module
from fea.engine.api import Engine
from fea.engine.scheduler import make_lanes
from fea.engine.service import EngineService, heavy_imports, heavy_loaded
from fea.engine.store import Catalog

GRACE = 1.0  # cancel grace used in these tests (seconds); the default is scheduler.CANCEL_GRACE_SECONDS
HOST = str(Path(__file__).with_name("test_service_host.py"))


def _service(workspace, *, cpu_lanes=2, gpus=(), **options):
    options.setdefault("cancel_grace_seconds", GRACE)
    options.setdefault("load_commands", False)  # the etest.* commands are registered already
    options.setdefault("gpu_warm_up", False)  # the GPU lanes here are slots: the test commands never solve on a card
    return EngineService(workspace, lanes=make_lanes(cpu_lanes, 1, gpus=gpus, pin=False), **options)


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    """One running service for the tests that do not stop or restart it: six CPU lanes and a GPU lane."""
    from fea.core.workspace import Workspace

    service = _service(Workspace(tmp_path_factory.mktemp("service") / "ws").ensure(), cpu_lanes=6, gpus=[1]).start()
    yield service
    service.stop(0.2)


# ----------------------------------------------------------------------------- the seam
def test_service_is_an_engine(workspace):
    service = _service(workspace)
    assert isinstance(service, Engine)  # before start, too
    assert not service.started and service.workspace is workspace
    with pytest.raises(FeaError) as refused:
        service.submit("etest.sleep", {})
    assert refused.value.code == "engine_not_running"
    service.stop()  # stopping a service that never started is harmless


def test_an_engine_that_lacks_commands_does_not_start_and_frees_the_workspace(workspace, monkeypatch):
    def broken():
        raise ImportError("no module of that name")

    monkeypatch.setattr("fea.engine.registry.load_commands", broken)
    service = _service(workspace, load_commands=True)
    with pytest.raises(ImportError, match="no module of that name"):
        service.start()
    assert not service.started
    _service(workspace).start().stop(0.2)  # the lock is free


def test_what_the_local_engine_does_holds_for_the_service(engine):
    """The same steps as ``tests/core/test_seams.py::test_local_engine``, with a worker process per job."""
    start = time.perf_counter()
    job = engine.submit("etest.sleep", {"seconds": 0.1}, idempotency_key="k")
    assert job.state == "queued" and job.args == {"seconds": 0.1, "steps": 10}
    assert engine.submit("etest.sleep", {"seconds": 0.1}, idempotency_key="k").id == job.id
    done = engine.wait(job.id, timeout=30)
    round_trip = time.perf_counter() - start
    assert done.state == "succeeded" and done.result == {"slept": 0.1} and len(engine.events(job.id)) >= 12
    slow = engine.submit("etest.sleep", {"seconds": 5})
    time.sleep(0.2)
    engine.cancel(slow.id)
    assert engine.wait(slow.id, timeout=5).state == "cancelled"
    assert engine.call("etest.echo", {"value": 7}).value == 7  # call() refuses etest.sleep here: it is a job
    print(f"\nsubmit to succeeded for a 0.1 s job: {round_trip:.2f} s (worker start included)")


def test_progress_arrives_in_order_and_the_result_round_trips(engine):
    job = engine.submit("etest.sleep", {"seconds": 0.3, "steps": 10})
    done = engine.wait(job.id, timeout=30)
    full = engine.get_job(job.id, with_events=True)
    events = engine.events(job.id)
    assert done.state == "succeeded" and done.progress == 1.0 and done.lane in {lane.name for lane in engine.lanes}
    assert done.created <= done.started <= done.finished and done.events == [] and full.events == events
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    states = [e.message for e in events if e.kind == "state"]
    assert states == ["queued", "running", "succeeded"] and events[0].message == "queued" and events[-1].message == "succeeded"
    fractions = [e.fraction for e in events if e.kind == "progress"]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0 and len(fractions) == 10
    assert [e.message for e in events if e.kind == "progress"] == [f"step {i}" for i in range(1, 11)]
    assert engine.events(job.id, after=events[-2].seq) == events[-1:] and engine.events(job.id, after=events[-1].seq) == []
    assert any(e.kind == "log" and e.message.startswith(f"lane {done.lane}:") for e in events)  # says how it was contained


def test_failures_carry_their_error_code(engine):
    bad = engine.submit("etest.bad_input", {})
    boom = engine.submit("etest.boom", {})
    listed = engine.submit("etest.returns_list", {})  # a short command may be submitted too
    bad, boom, listed = (engine.wait(j.id, timeout=30) for j in (bad, boom, listed))
    assert bad.state == "failed" and bad.error["code"] == "invalid_input"
    assert bad.error["hint"] == "give a thickness above zero" and bad.error["details"] == {"thickness": -1}
    assert boom.state == "failed" and boom.error["code"] == "internal_error"
    incident = boom.error["details"]["incident"]  # the record names an incident; the exception's text is in the log only
    assert boom.error["message"] == f"internal error (incident {incident}); the engine log has the details"
    assert "boom" not in json.dumps(boom.error) and "Traceback" not in json.dumps(boom.error)
    assert not [e for e in engine.events(boom.id) if "boom: this" in e.message]  # the exception's text is in no event
    log = (engine.workspace.run_dir(boom.id) / "worker.log").read_text(encoding="utf-8")
    assert "Traceback" in log and "ValueError: boom" in log and f"internal error {incident}" in log
    assert boom.error["details"]["log"].endswith("worker.log")
    assert listed.state == "succeeded" and listed.result == {"value": [1, 2, 3]}
    assert engine.events(bad.id)[-1].message == "failed"


def test_submit_refuses_what_cannot_run(engine, workspace):
    with pytest.raises(InputError):
        engine.submit("etest.no_such_command", {})
    with pytest.raises(InputError) as wrong:  # the engine's own error, as with LocalEngine; never pydantic's
        engine.submit("etest.sleep", {"seconds": "soon"})
    assert [e["field"] for e in wrong.value.details["errors"]] == ["seconds"] and not isinstance(wrong.value, ValueError)
    assert engine.list_jobs(state="queued") == []  # nothing was queued by the two refusals
    cpu_only = _service(workspace).start()
    try:
        with pytest.raises(ToolMissingError) as refused:
            cpu_only.submit("etest.gpu_env", {})
        assert "GPU lane" in str(refused.value)
        job = cpu_only.wait(cpu_only.submit("etest.gpu_or_not", {}).id, timeout=60)  # this one can do without a card
        assert job.state == "succeeded" and job.result["lane"].startswith("cpu"), job.error
        assert job.result["gpu"] == "none"
    finally:
        cpu_only.stop()
    job = engine.wait(engine.submit("etest.gpu_or_not", {}).id, timeout=60)  # and takes the GPU lane where there is one
    assert job.state == "succeeded" and job.result == {"lane": "gpu-1", "gpu": "1"}, job.error
    with pytest.raises(InputError):
        EngineService(workspace, lanes=make_lanes(1, 1, pin=False), queued_on_restart="sometimes")


def test_call_runs_short_commands_in_a_thread_and_refuses_jobs(engine):
    out = engine.call("etest.echo", {"value": 3})
    assert out.value == 3 and out.thread.startswith("fea-call") and out.job_id is None
    assert out.thread != threading.current_thread().name
    with pytest.raises(InputError) as refused:
        engine.call("etest.sleep", {"seconds": 0.01})
    assert "long-running" in str(refused.value) and "submit" in refused.value.hint
    with pytest.raises(InputError):
        engine.call("etest.no_such_command", {})
    with pytest.raises(InputError) as wrong:
        engine.call("etest.echo", {"value": "three"})
    assert [e["field"] for e in wrong.value.details["errors"]] == ["value"]
    start = time.perf_counter()  # calls do not queue behind each other: eight at once take one delay, not eight
    threads = [threading.Thread(target=engine.call, args=("etest.echo", {"delay": 0.3})) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert time.perf_counter() - start < 1.5


def test_call_async_leaves_the_event_loop_running(engine):
    async def scenario():
        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        task = asyncio.create_task(ticker())
        out = await engine.call_async("etest.echo", {"value": 5, "delay": 0.3})
        task.cancel()
        with pytest.raises(InputError):
            await engine.call_async("etest.sleep", {})
        return out, ticks

    out, ticks = asyncio.run(scenario())
    assert out.value == 5 and out.thread.startswith("fea-call") and ticks >= 10


def test_job_lookups(engine):
    first = engine.submit("etest.sleep", {"seconds": 0.05, "steps": 1})
    second = engine.submit("etest.sleep", {"seconds": 0.05, "steps": 1})
    assert engine.wait(first.id, timeout=0.0).id == first.id  # a wait that times out returns the record as it is
    assert [j.id for j in engine.list_jobs(limit=2)] == [second.id, first.id]  # newest first
    engine.wait(first.id, 30), engine.wait(second.id, 30)
    assert {first.id, second.id} <= {j.id for j in engine.list_jobs(state="succeeded")}
    assert all(j.state == "succeeded" for j in engine.list_jobs(state="succeeded"))
    assert engine.cancel(first.id).state == "succeeded"  # cancelling a finished job changes nothing
    for lookup in (engine.get_job, engine.cancel, engine.wait, engine.events):
        with pytest.raises(NotFoundError):
            lookup("job_does_not_exist")
    status = engine.status()
    assert status["started"] and status["running"] and status["heavy_packages_loaded"] == heavy_loaded()
    assert [lane["name"] for lane in status["lanes"]] == [lane.name for lane in engine.lanes]
    assert status["jobs"]["succeeded"] >= 2


# ----------------------------------------------------------------------------- cancel
def test_cooperative_cancel_takes_well_under_two_seconds(engine):
    job = engine.submit("etest.sleep", {"seconds": 60, "steps": 3000})
    wait_for_progress(engine, job.id)
    start = time.perf_counter()
    assert engine.cancel(job.id).state == "running"  # told; not stopped yet
    done = engine.wait(job.id, timeout=10)
    elapsed = time.perf_counter() - start
    assert done.state == "cancelled" and elapsed < 2.0
    assert done.result is None and engine.events(job.id)[-1].message == "cancelled"
    print(f"\ncooperative cancel through the service: {1000 * elapsed:.0f} ms")


def test_a_deaf_job_is_killed_after_the_grace_period_and_leaves_no_child(engine):
    job = engine.submit("etest.spawn_child", {"seconds": 300})
    events = wait_for_progress(engine, job.id)
    (child,), (worker,) = pids_in(events, "child"), pids_in(events, "worker")
    assert alive(child) and alive(worker)
    start = time.perf_counter()
    engine.cancel(job.id)
    done = engine.wait(job.id, timeout=15)
    elapsed = time.perf_counter() - start
    assert done.state == "cancelled" and GRACE <= elapsed < GRACE + 1.5
    assert wait_until(lambda: not (alive(child) or alive(worker)), 1.0)  # within 1 s of the kill
    assert any("process tree killed" in e.message for e in engine.events(job.id))


def test_a_queued_job_is_cancelled_at_once(workspace):
    service = _service(workspace, cpu_lanes=1).start()
    try:
        running = service.submit("etest.sleep", {"seconds": 60, "steps": 3000})
        waiting = service.submit("etest.sleep", {"seconds": 60})
        wait_for_progress(service, running.id)
        assert service.get_job(waiting.id).state == "queued"
        assert service.cancel(waiting.id).state == "cancelled"
        assert [e.message for e in service.events(waiting.id) if e.kind == "state"] == ["queued", "cancelled"]
        service.cancel(running.id)
        assert service.wait(running.id, 10).state == "cancelled"
    finally:
        service.stop(0.2)


# ----------------------------------------------------------------------------- crashes and lanes
def test_a_crashing_worker_fails_its_job_and_the_engine_keeps_serving(engine):
    crash = engine.submit("etest.crash", {"code": 7, "spawn_child": True})
    done = engine.wait(crash.id, timeout=30)
    assert done.state == "failed" and done.error["code"] == "worker_died" and done.error["details"]["exit_code"] == 7
    (child,) = pids_in(engine.events(crash.id), "child")
    assert wait_until(lambda: not alive(child), 1.0)  # the crashed worker's child did not outlive it
    after = engine.submit("etest.sleep", {"seconds": 0.05, "steps": 1})
    assert engine.wait(after.id, timeout=30).state == "succeeded"
    assert engine.call("etest.echo", {"value": 1}).value == 1


def test_four_jobs_on_two_lanes_run_two_at_a_time(workspace):
    service = _service(workspace, cpu_lanes=2).start()
    try:
        jobs = [service.submit("etest.sleep", {"seconds": 1.0, "steps": 20}) for _ in range(4)]
        most = 0
        while not all(service.get_job(j.id).done for j in jobs):
            most = max(most, len(service.list_jobs(state="running")))
            assert most <= 2
            time.sleep(0.02)
        done = [service.get_job(j.id) for j in jobs]
        assert most == 2 and all(j.state == "succeeded" for j in done)
        assert {j.lane for j in done} == {"cpu-0", "cpu-1"}
        assert [j.id for j in sorted(done, key=lambda j: j.started)] == [j.id for j in jobs]  # first in, first out
    finally:
        service.stop(0.2)


def test_a_gpu_job_goes_to_the_gpu_lane_and_is_told_its_card(engine):
    gpu = engine.submit("etest.gpu_env", {})
    cpu = engine.submit("etest.env", {})
    gpu, cpu = engine.wait(gpu.id, 30), engine.wait(cpu.id, 30)
    assert gpu.state == "succeeded" and gpu.lane == "gpu-1" and cpu.lane.startswith("cpu-")
    env = gpu.result["env"]
    assert env["FEA_GPU_DEVICE"] == "1" and env["CUDA_VISIBLE_DEVICES"] is None and env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert gpu.result["gpu_device"] == 1 and gpu.result["gpu_allowed"] is True  # the lane's card under its own number
    assert env["OMP_NUM_THREADS"] == str(gpu.result["cpu_threads"]) == "1"
    assert cpu.result["env"]["FEA_GPU_DEVICE"] == "none" and cpu.result["gpu_allowed"] is False  # a CPU lane takes no card


def test_the_lane_is_chosen_per_job_from_its_arguments(engine):
    """``gpu_for`` decides with the arguments: the same command runs in a CPU lane or in the GPU lane."""
    on_cpu = engine.submit("etest.route", {})
    on_gpu = engine.submit("etest.route", {"on_gpu": True})
    on_cpu, on_gpu = engine.wait(on_cpu.id, 30), engine.wait(on_gpu.id, 30)
    assert on_cpu.state == on_gpu.state == "succeeded"
    assert on_cpu.lane.startswith("cpu-") and on_cpu.result["env"]["FEA_GPU_DEVICE"] == "none" and not on_cpu.result["gpu_allowed"]
    assert on_gpu.lane == "gpu-1" and on_gpu.result["env"]["FEA_GPU_DEVICE"] == "1" and on_gpu.result["gpu_allowed"]
    assert {row["id"]: row["lane_kind"] for row in engine.catalog._read(
        "SELECT id, lane_kind FROM jobs WHERE id IN (?, ?)", (on_cpu.id, on_gpu.id))} == {on_cpu.id: "cpu", on_gpu.id: "gpu"}


@pytest.mark.gpu
def test_gpu_code_in_a_gpu_lane_uses_the_lane_card_and_a_cpu_lane_gets_none(workspace):
    """The worker of a GPU lane uses the lane's card without being told again; a CPU-lane worker cannot load a GPU library."""
    import pynvml

    pynvml.nvmlInit()
    try:
        buses = sorted(
            pynvml.nvmlDeviceGetPciInfo(pynvml.nvmlDeviceGetHandleByIndex(i)).busId for i in range(pynvml.nvmlDeviceGetCount())
        )
    finally:
        pynvml.nvmlShutdown()
    if not buses:
        pytest.skip("no CUDA device on this machine")
    buses = [(b.decode() if isinstance(b, bytes) else b).lower() for b in buses]
    cards = sorted({settings().gpu_device or 0, len(buses) - 1} & set(range(len(buses))))  # every lane card is tried, two at most
    service = _service(workspace, cpu_lanes=1, gpus=cards).start()
    try:
        probes = [service.submit("etest.gpu_probe", {}) for _ in cards]
        refused = service.submit("etest.card_refused", {})
        probes = [service.wait(job.id, timeout=180) for job in probes]
        refused = service.wait(refused.id, timeout=180)
    finally:
        service.stop(0.2)
    assert [job.state for job in probes] == ["succeeded"] * len(cards), [job.error for job in probes]
    assert sorted(job.lane for job in probes) == [f"gpu-{card}" for card in cards]
    for job in probes:
        card = int(job.lane.split("-")[1])
        assert job.result["card"] == job.result["gpu_device"] == card and job.result["count"] == len(buses)  # no card is hidden
        seen = job.result["bus_id"].lower()
        assert buses[card].endswith(seen.split(":", 1)[1]), f"the worker used {seen}, lane card {card} is {buses[card]}"
    assert refused.state == "succeeded" and refused.lane == "cpu-0"
    assert refused.result["cupy"] == refused.result["warp"] == "tool_missing" and refused.result["loaded_modules"] == []


# ----------------------------------------------------------------------------- stop and restart
def test_stop_and_restart(workspace):
    first = _service(workspace, cpu_lanes=1).start()
    key = first.submit("etest.sleep", {"seconds": 0.05, "steps": 1}, idempotency_key="once")
    assert first.wait(key.id, 30).state == "succeeded"
    running = first.submit("etest.spawn_child", {"seconds": 300, "honour_cancel": True})
    queued = first.submit("etest.sleep", {"seconds": 0.05, "steps": 1})
    events = wait_for_progress(first, running.id)
    pids = pids_in(events, "child") + pids_in(events, "worker")
    before = first.events(running.id)
    start = time.perf_counter()
    first.stop()
    stop_seconds = time.perf_counter() - start
    assert not first.started and not any(alive(p) for p in pids)  # no worker and no child survives the engine
    first.stop()  # twice is harmless

    second = _service(workspace, cpu_lanes=1).start()
    try:
        assert second.recovered == {"interrupted": [], "requeued": [queued.id]}  # stop() already settled the running job
        job = second.get_job(running.id, with_events=True)
        assert job.state == "interrupted" and job.error["code"] == "interrupted" and job.finished
        assert job.events[: len(before)] == before and job.events[-1].message == "interrupted"  # events intact
        assert second.wait(queued.id, 30).state == "succeeded"  # the queued job ran after the restart
        assert any("kept in the queue" in e.message for e in second.events(queued.id))
        again = second.submit("etest.sleep", {"seconds": 0.05, "steps": 1}, idempotency_key="once")
        assert again.id == key.id and again.state == "succeeded"  # idempotency keys are durable
        assert second.submit("etest.sleep", {"seconds": 99}, idempotency_key="once").args["seconds"] == 0.05
    finally:
        second.stop(0.2)
    print(f"\nstop() with one running job that honours cancel: {stop_seconds:.2f} s")


def test_queued_jobs_can_be_interrupted_on_restart_instead(workspace):
    first = _service(workspace, cpu_lanes=1).start()
    running = first.submit("etest.sleep", {"seconds": 60, "steps": 3000})
    queued = first.submit("etest.sleep", {"seconds": 0.05, "steps": 1})
    wait_for_progress(first, running.id)
    first.stop(0.2)
    second = _service(workspace, cpu_lanes=1, queued_on_restart="interrupt").start()
    try:
        assert second.recovered == {"interrupted": [queued.id], "requeued": []}
        job = second.get_job(queued.id)
        assert job.state == "interrupted" and job.error["code"] == "interrupted" and job.started is None
        assert second.status()["queued_on_restart"] == "interrupt"
    finally:
        second.stop(0.2)


@pytest.mark.parametrize("mode", ["job_object", "psutil"])
def test_an_engine_killed_hard_leaves_no_worker_and_its_jobs_are_interrupted(workspace, mode):
    """Kill the engine process itself (no stop()): workers and their children go, the next engine says ``interrupted``."""
    if mode == "job_object":
        if sys.platform != "win32":
            pytest.skip("job objects are Windows-only")
    host = subprocess.Popen(  # stdin is a pipe: if this test process dies (a timed-out run), the host sees it close and leaves
        [sys.executable, HOST, "hold", str(workspace.root), mode], env=worker_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        told = json.loads(host.stdout.readline())
        catalog = Catalog(workspace)
        events = catalog.events(told["job"])
        other_events = catalog.events(told["others"][0])
        pids = pids_in(events, "child") + pids_in(events, "worker") + pids_in(events, "pid") + pids_in(other_events, "pid")
        note = next(e.message for e in events if e.message.startswith("lane "))
        assert ("no job object" in note) == (mode == "psutil")
        assert len(pids) == 4 and all(alive(p) for p in pids)
        assert catalog.get_job(told["job"]).state == "running" and catalog.get_job(told["others"][1]).state == "queued"
        start = time.perf_counter()
        psutil.Process(told["engine_pid"]).kill()  # the engine interpreter only: nothing tells the workers
        assert wait_until(lambda: not any(alive(p) for p in pids), 10.0), [p for p in pids if alive(p)]
        gone = time.perf_counter() - start
        assert gone < 3.0
        catalog.close()
    finally:
        for proc in [host, *[psutil.Process(p) for p in (locals().get("pids") or []) if psutil.pid_exists(p)]]:
            try:
                proc.kill()
            except (psutil.Error, OSError):
                pass
        host.wait(10)
        host.stdout.close()

    engine = _service(workspace).start()  # the lock died with the old engine
    try:
        interrupted = {told["job"], told["others"][0]}
        for job_id in interrupted:
            job = engine.get_job(job_id, with_events=True)
            assert job.state == "interrupted" and job.error["code"] == "interrupted"
            assert [e.seq for e in job.events] == list(range(1, len(job.events) + 1)) and job.events[-1].message == "interrupted"
        assert events == engine.events(told["job"])[: len(events)]  # what was recorded before the kill is still there
        assert set(engine.recovered["interrupted"]) <= interrupted and engine.recovered["requeued"] == [told["others"][1]]
        assert engine.submit("etest.spawn_child", {"seconds": 300}, idempotency_key="held").id == told["job"]
        engine.cancel(told["others"][1])
    finally:
        engine.stop(0.2)
    print(f"\n[{mode}] engine killed hard: two workers and a child gone after {1000 * gone:.0f} ms")


def test_one_engine_per_workspace(workspace):
    first = _service(workspace).start()
    second = _service(workspace)
    try:
        with pytest.raises(FeaError) as refused:
            second.start()
        assert refused.value.code == "engine_already_running" and "pid" in str(refused.value)
        assert not second.started
        assert second.get_job(first.submit("etest.sleep", {"seconds": 0.05, "steps": 1}).id).state in ("queued", "running")
    finally:
        first.stop(0.2)
    second.start()  # free again once the first engine has stopped
    second.stop(0.2)
    with EngineService(workspace, lanes=make_lanes(1, 1, pin=False), load_commands=False) as third:  # context manager
        assert third.started
    assert not third.started


# ----------------------------------------------------------------------------- a light engine process
def test_the_engine_process_stays_light(workspace):
    """A fresh process that starts the default engine (every command module loaded) has none of the heavy packages."""
    out = subprocess.run(
        [sys.executable, HOST, "light", str(workspace.root)], env=worker_env(), capture_output=True, text=True, timeout=120,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert out.returncode == 0, out.stderr[-2000:]
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert report["heavy"] == [], f"the engine process loaded {report['heavy']}"
    assert report["commands"] >= 1 and report["lanes"]
    print(f"\nengine process: {report}")


def test_heavy_imports_reads_module_level_imports_only(tmp_path, monkeypatch):
    package = tmp_path / "lightcheck"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "lazy.py").write_text("import json\n\ndef run():\n    import gmsh\n    return gmsh\n")
    (package / "eager.py").write_text("try:\n    import vtkmodules.all as vtk\nexcept ImportError:\n    vtk = None\n")
    (package / "chain.py").write_text("from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import warp\nfrom . import eager\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert heavy_imports("lightcheck.lazy") == []
    assert heavy_imports("lightcheck.eager") == ["vtkmodules"]
    assert heavy_imports("lightcheck.chain") == []  # only ``fea.*`` imports are followed
    assert heavy_imports("lightcheck.missing") == [] and heavy_imports("") == []
    assert not any(name.startswith("lightcheck.") for name in sys.modules)  # looked at, not imported
    assert service_module.HEAVY_PACKAGES >= {"warp", "cupy", "vtk", "OCP", "gmsh"}


def test_start_cleans_partial_results_only_through_a_light_module(workspace, monkeypatch, caplog):
    """``start`` calls the result store's clean-up when that module is light, and skips it with a warning otherwise."""
    called = []
    fake = type(sys)("fea.results.store")
    fake.clean_partial = lambda ws: called.append(ws) or 2
    monkeypatch.setitem(sys.modules, "fea.results.store", fake)
    _service(workspace).start().stop(0.2)
    assert called == [workspace]
    monkeypatch.setattr(service_module, "heavy_imports", lambda module: ["vtk"])
    with caplog.at_level("WARNING", logger="fea.engine.service"):
        _service(workspace).start().stop(0.2)
    assert called == [workspace] and "would load vtk" in caplog.text
    fake.clean_partial = lambda ws: 1 / 0  # a failing clean-up does not keep the engine down
    monkeypatch.setattr(service_module, "heavy_imports", lambda module: [])
    service = _service(workspace).start()
    assert service.started
    service.stop(0.2)


# ----------------------------------------------------------------------------- real commands
def test_real_system_commands_run_through_the_service(workspace):
    with EngineService(workspace, lanes=make_lanes(2, 1, pin=False), cancel_grace_seconds=GRACE) as service:
        ping = service.call("system.ping", {})
        assert ping.pid == psutil.Process().pid  # a short command runs in the engine process
        job = service.submit("system.sleep", {"seconds": 0.2, "steps": 4})
        slow = service.submit("system.sleep", {"seconds": 60, "steps": 600})
        done = service.wait(job.id, timeout=30)
        assert done.state == "succeeded" and done.result["steps"] == 4 and done.result["slept"] >= 0.2
        assert [e.fraction for e in service.events(job.id) if e.kind == "progress"] == [0.0, 0.25, 0.5, 0.75, 1.0]
        wait_for_progress(service, slow.id)
        start = time.perf_counter()
        service.cancel(slow.id)
        assert service.wait(slow.id, timeout=10).state == "cancelled"
        assert time.perf_counter() - start < 1.0
        with pytest.raises(InputError):
            service.call("system.sleep", {"seconds": 0.01})


def test_default_lanes_are_used_when_none_are_given(workspace, monkeypatch):
    monkeypatch.setattr(service_module, "default_lanes", lambda: make_lanes(3, 2, pin=False))
    service = EngineService(workspace, load_commands=False)
    assert [lane.name for lane in service.lanes] == ["cpu-0", "cpu-1", "cpu-2"]
    assert service.status()["cancel_grace_seconds"] == sched.CANCEL_GRACE_SECONDS
