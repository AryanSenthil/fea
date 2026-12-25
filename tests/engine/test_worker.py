"""The worker process, run directly (no scheduler): outcomes, the log, the lane environment, cancel and the control pipe."""

import os
import re
import subprocess
import sys
import time

import pytest
from test_worker_commands import alive, pids_in, wait_until, worker_env

from fea.engine import worker
from fea.engine.registry import Context
from fea.engine.store import Catalog
from fea.engine.worker import WorkerContext, kill_tree, lane_environment


def _start(workspace, job_id, *extra, control=False, env=None):
    cmd = [sys.executable, "-m", "fea.engine.worker", "--workspace", str(workspace.root), "--job", job_id,
           "--import", "test_worker_commands", *extra]
    if control:
        cmd.append("--control-stdin")
    return subprocess.Popen(
        cmd, env=env or worker_env(), stdin=subprocess.PIPE if control else subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """Run one worker per case, all at once, and collect exit code, job record and log."""
    from fea.core.workspace import Workspace

    workspace = Workspace(tmp_path_factory.mktemp("worker") / "ws").ensure()
    catalog = Catalog(workspace)
    cases = {
        "sleep": ("etest.sleep", {"seconds": 0.2}, ["--lane", "cpu-7", "--threads", "3"]),
        "bad_input": ("etest.bad_input", {}, []),
        "boom": ("etest.boom", {}, []),
        "crash": ("etest.crash", {"code": 3}, []),
        "noisy": ("etest.noisy", {}, []),
        "env": ("etest.env", {}, ["--lane", "cpu-1", "--threads", "3"]),
        "gpu_env": ("etest.gpu_env", {}, ["--lane", "gpu-1", "--lane-kind", "gpu", "--threads", "2", "--gpu", "1"]),
        "unknown": ("etest.no_such_command", {}, []),
        "bad_args": ("etest.sleep", {"seconds": "soon", "steps": 1.5}, []),
        "spam": ("etest.spam", {"count": 5000}, []),
        "list": ("etest.returns_list", {}, []),
    }
    procs = {}
    for name, (command, args, extra) in cases.items():
        job = catalog.create_job(command, args)[0]
        procs[name] = (job.id, _start(workspace, job.id, *extra))
    out = {}
    for name, (job_id, proc) in procs.items():
        code = proc.wait(timeout=120)
        log_path = workspace.run_dir(job_id) / "worker.log"
        out[name] = (code, catalog.get_job(job_id, with_events=True), log_path.read_text(encoding="utf-8"))
    yield out
    catalog.close()


def test_success_round_trip(ran):
    code, job, log = ran["sleep"]
    assert code == worker.EXIT_OK and job.state == "succeeded" and job.result == {"slept": 0.2}
    assert job.progress == 1.0 and job.message == "step 10" and job.lane == "cpu-7" and job.started and job.finished
    progress = [e for e in job.events if e.kind == "progress"]
    assert [e.message for e in progress] == [f"step {i}" for i in range(1, 11)]  # every one, in order
    assert [e.fraction for e in progress] == pytest.approx([i / 10 for i in range(1, 11)])
    assert [e.seq for e in job.events] == list(range(1, len(job.events) + 1))
    assert [e.time for e in job.events] == sorted(e.time for e in job.events)
    assert (job.events[0].message, job.events[1].message, job.events[-1].message) == ("queued", "running", "succeeded")
    assert "finished: succeeded" in log


def test_engine_error_keeps_its_code(ran):
    code, job, _ = ran["bad_input"]
    assert code == worker.EXIT_OK and job.state == "failed" and job.result is None
    assert job.error == {
        "code": "invalid_input", "message": "the thickness must be positive", "hint": "give a thickness above zero",
        "details": {"thickness": -1},
    }


def test_unexpected_error_is_internal_with_the_traceback_in_the_log(ran):
    code, job, log = ran["boom"]
    assert code == worker.EXIT_OK and job.state == "failed"
    incident = job.error["details"]["incident"]  # the record names an incident, not the exception
    assert len(incident) == 8 and int(incident, 16) >= 0
    assert job.error["code"] == "internal_error"
    assert job.error["message"] == f"internal error (incident {incident}); the engine log has the details"
    assert job.error["details"]["log"].endswith("worker.log") and os.path.isfile(job.error["details"]["log"])
    assert "Traceback (most recent call last)" in log and "in _boom" in log and "ValueError: boom" in log
    assert f"internal error {incident}: job {job.id} (etest.boom) failed unexpectedly" in log  # found by its id
    assert "Traceback" not in str(job.error) and "boom: this" not in str(job.error)
    assert not [e for e in job.events if "boom: this" in e.message]  # nor in the events


def test_a_crash_leaves_the_job_for_the_scheduler(ran):
    code, job, _ = ran["crash"]
    assert code == 3 and job.state == "running"  # nobody reported: the scheduler turns this into "failed"


def test_output_is_captured_in_the_log(ran):
    code, job, log = ran["noisy"]
    assert job.state == "succeeded"
    for line in ("hello from print", "hello from stderr", "hello from fd 1", "hello from a child process",
                 "WARNING fea.test: mesh has 3 sliver elements", "INFO fea.test: not important enough"):
        assert line in log
    logs = [e.message for e in job.events if e.kind == "log"]
    assert logs == ["warning: mesh has 3 sliver elements"]  # warnings become events, info does not
    assert job.result["numbers"] == [0, 1, 2] and isinstance(job.result["path"], str)  # numpy and Path made storable


def test_cpu_lane_environment(ran):
    _, job, _ = ran["env"]
    env = job.result["env"]
    assert env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == env["OPENBLAS_NUM_THREADS"] == env["FEA_CPU_THREADS"] == "3"
    assert job.result["cpu_threads"] == 3  # settings() inside the worker follows the lane
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" and env["MKL_THREADING_LAYER"] == "INTEL"  # apply_runtime_env ran
    assert env["CUDA_VISIBLE_DEVICES"] is None  # no card is hidden from any process: one variable says what a lane may use
    assert env["FEA_GPU_DEVICE"] == "none" and job.result["gpu_device"] is None  # a CPU lane leaves the cards alone
    assert job.result["gpu_allowed"] is False  # so fea.core.gpu refuses to load Warp or CuPy in this worker
    assert job.result["lane"] == "cpu-1" and job.result["job_id"] == job.id
    assert not [e for e in job.events if "loaded before" in e.message]  # the environment was set before numpy loaded


def test_gpu_lane_environment(ran):
    _, job, _ = ran["gpu_env"]
    env = job.result["env"]
    assert env["CUDA_VISIBLE_DEVICES"] is None and env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" and env["FEA_GPU_DEVICE"] == "1"
    assert job.result["gpu_device"] == 1 and job.result["gpu_allowed"] is True  # the lane's card, by its own number
    assert env["OMP_NUM_THREADS"] == "2" and job.lane == "gpu-1"


def test_lane_environment():
    # fourth fix round: the lane also says how long a waiting thread spins (worker.WAIT_ENV)
    assert lane_environment("cpu", 16) == {**{name: "16" for name in worker.THREAD_ENV_VARS}, "KMP_BLOCKTIME": "10",
                                           "FEA_GPU_DEVICE": "none"}
    gpu = lane_environment("gpu", 8, 1)
    assert gpu["FEA_GPU_DEVICE"] == "1" and gpu["OMP_NUM_THREADS"] == "8" and "CUDA_VISIBLE_DEVICES" not in gpu
    assert lane_environment("cpu", 4, 1)["FEA_GPU_DEVICE"] == "none"  # a card is only for a GPU lane
    assert lane_environment("gpu", 4)["FEA_GPU_DEVICE"] == "none"  # and a GPU lane without a card has none
    assert lane_environment("cpu", 0)["OMP_NUM_THREADS"] == "1"


def test_unknown_command_and_invalid_arguments(ran):
    _, unknown, _ = ran["unknown"]
    assert unknown.state == "failed" and unknown.error["code"] == "invalid_input" and "unknown command" in unknown.error["message"]
    _, bad, _ = ran["bad_args"]
    assert bad.state == "failed" and bad.error["code"] == "invalid_input"
    assert {tuple(e["loc"]) for e in bad.error["details"]["errors"]} == {("seconds",), ("steps",)}
    assert "seconds" in bad.error["message"] and "steps" in bad.error["message"]


def test_progress_is_rate_limited_but_the_last_word_arrives(ran):
    _, job, _ = ran["spam"]
    assert job.state == "succeeded" and job.result == {"sent": 5001}
    progress = [e for e in job.events if e.kind == "progress"]
    assert 2 <= len(progress) <= 2 * worker.PROGRESS_BURST + 10  # 5001 calls, a few dozen rows
    assert progress[-1].message == "last tick" and job.message == "last tick"
    ticks = [int(e.message.split()[1]) for e in progress[:-1]]
    assert ticks == sorted(ticks)  # still in order
    assert any("progress events were not recorded" in e.message for e in job.events if e.kind == "log")
    assert job.events[-1].kind == "state"


def test_a_plain_value_is_wrapped(ran):
    assert ran["list"][1].result == {"value": [1, 2, 3]}


def test_context_matches_the_contract():
    ctx = WorkerContext(workspace=None, job_id="job_x", reporter=None, cancel=None)
    assert isinstance(ctx, Context)


def _progress_seen(catalog, job_id):
    return wait_until(lambda: [e for e in catalog.events(job_id) if e.kind == "progress"], 60)


def test_cancel_request_in_the_catalog_stops_a_worker_started_by_hand(workspace):
    catalog = Catalog(workspace)
    job = catalog.create_job("etest.sleep", {"seconds": 60, "steps": 3000})[0]
    proc = _start(workspace, job.id)
    try:
        assert _progress_seen(catalog, job.id)
        start = time.perf_counter()
        assert catalog.request_cancel(job.id).state == "running"
        assert proc.wait(timeout=20) == worker.EXIT_OK
        elapsed = time.perf_counter() - start
        assert catalog.get_job(job.id).state == "cancelled"
        assert elapsed < 2.0, f"cancel through the catalog took {elapsed:.2f} s"
    finally:
        proc.kill()
        catalog.close()


@pytest.mark.parametrize(("word", "state"), [("cancel", "cancelled"), ("interrupt", "interrupted")])
def test_control_words_on_stdin(workspace, word, state):
    catalog = Catalog(workspace)
    job = catalog.create_job("etest.sleep", {"seconds": 60, "steps": 3000})[0]
    proc = _start(workspace, job.id, control=True)
    try:
        assert _progress_seen(catalog, job.id)
        start = time.perf_counter()
        proc.stdin.write(word.encode() + b"\n")
        proc.stdin.flush()
        assert proc.wait(timeout=20) == worker.EXIT_OK
        elapsed = time.perf_counter() - start
        done = catalog.get_job(job.id)
        assert done.state == state and elapsed < 2.0
        assert (done.error or {}).get("code") == ("interrupted" if state == "interrupted" else None)
    finally:
        proc.kill()
        catalog.close()


def test_a_process_left_behind_is_cleared_without_a_line_under_the_job(workspace):
    """A solver helper that outlives its command by a moment is normal: 'killed 3 process(es)' read like a fault."""
    catalog = Catalog(workspace)
    job = catalog.create_job("etest.leave_child", {})[0]
    proc = _start(workspace, job.id, env=worker_env(FEA_LOG_LEVEL="DEBUG"))
    try:
        assert proc.wait(timeout=60) == worker.EXIT_OK
        done = catalog.get_job(job.id, with_events=True)
        assert done.state == "succeeded" and wait_until(lambda: not alive(done.result["child"]), 5)
        assert not [e.message for e in done.events if "process" in e.message], done.events
        log = (workspace.run_dir(job.id) / "worker.log").read_text(encoding="utf-8")
        assert re.search(r"DEBUG .*killed \d+ process\(es\) the command left running", log), log
    finally:
        proc.kill()
        catalog.close()


def test_worker_exits_and_takes_its_children_along_when_the_engine_goes_away(workspace):
    """Closing the control pipe is what the worker sees when the engine process dies."""
    catalog = Catalog(workspace)
    job = catalog.create_job("etest.spawn_child", {"seconds": 60})[0]  # this command never checks for cancel
    proc = _start(workspace, job.id, control=True)
    try:
        events = _progress_seen(catalog, job.id)
        (child,) = pids_in(events, "child")
        (interpreter,) = pids_in(events, "worker")
        assert alive(child) and alive(interpreter)
        start = time.perf_counter()
        proc.stdin.close()
        assert proc.wait(timeout=20) == worker.EXIT_ORPHANED
        assert wait_until(lambda: not alive(child) and not alive(interpreter), 5)
        elapsed = time.perf_counter() - start
        assert elapsed < 1.0, f"worker and child took {elapsed:.2f} s to go"
        done = catalog.get_job(job.id)
        assert done.state == "interrupted" and done.error["code"] == "interrupted"
    finally:
        proc.kill()
        catalog.close()


def test_kill_tree_takes_grandchildren():
    script = "import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)']); print(p.pid, flush=True); time.sleep(600)"
    proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    grandchild = int(proc.stdout.readline())
    assert alive(grandchild)
    killed = kill_tree(proc.pid)
    assert proc.pid in killed and grandchild in killed
    assert wait_until(lambda: not alive(grandchild) and proc.poll() is not None, 5)
    assert kill_tree(proc.pid) == []  # nothing left


# ---------------------------------------------------------------------------- the card a job was on
@pytest.mark.parametrize(("used", "said"), [
    ([1], "NVML lists this job on GPU 1, the card of its lane"), ([0], "warning: this job was given GPU 1, and NVML lists it on GPU 0"),
    ([0, 1], "warning: this job was given GPU 1, and NVML lists it on GPU 0, 1"), ([], None), (None, None)])
def test_a_job_says_which_card_it_was_on(monkeypatch, used, said):
    from fea.engine import gpus

    asked = []

    def cards_in_use(pids):
        asked.append(set(pids))
        if used is None:
            raise RuntimeError("NVML has no answer")  # never the fault of the job
        return used

    monkeypatch.setattr(gpus, "cards_in_use", cards_in_use)
    monkeypatch.setattr(worker, "_cuda_loaded", lambda: False)
    assert worker._card_note(1) is None and asked == []  # a job that used no card asks nothing
    monkeypatch.setattr(worker, "_cuda_loaded", lambda: True)
    note = worker._card_note(1)
    assert (note or "").startswith(said or "") and bool(note) is bool(said) and os.getpid() in asked[0]


@pytest.mark.gpu
def test_a_real_job_on_the_card_is_found_on_the_card_of_its_lane(workspace):
    from fea.core.config import settings
    from fea.engine.scheduler import make_lanes
    from fea.engine.service import EngineService

    card = settings().gpu_device
    if card is None:
        pytest.skip("GPU use is switched off on this machine")
    with EngineService(workspace, lanes=make_lanes(1, 1, gpus=[card], pin=False), load_commands=False, gpu_warm_up=False) as service:
        done = service.wait(service.submit("etest.gpu_solve", {"side": 60}).id, timeout=300)
        plain = service.wait(service.submit("etest.gpu_env", {}).id, timeout=60)
        assert done.state == plain.state == "succeeded", done.error or plain.error
        assert f"NVML lists this job on GPU {card}, the card of its lane" in [e.message for e in service.events(done.id)]
        assert not [e for e in service.events(plain.id) if "NVML" in e.message]  # it never opened the card
