"""The time limit and the memory limit of a job: where they come from, what is refused, and how a job ends at one."""

from __future__ import annotations

import subprocess
import sys
import time
import uuid

import pytest
from test_scheduler import GB, GRACE, Rig, _mode_note, mode  # noqa: F401 - mode is a fixture
from test_worker_commands import alive, pids_in, wait_for_progress, wait_until

from fea.core.errors import InputError, NotFoundError
from fea.engine import limits
from fea.engine.scheduler import LaneSpec, Scheduler, make_lanes
from fea.engine.service import EngineService
from fea.engine.store import Catalog


@pytest.fixture
def one_lane(workspace):
    """A scheduler with one CPU lane and no limit of its own; ``start(lane, time_limit)`` gives another one."""
    rigs = []

    def start(lane=None, time_limit=None):
        rig = Rig.__new__(Rig)
        rig.workspace, rig.catalog = workspace, Catalog(workspace)
        rig.scheduler = Scheduler(rig.catalog, [lane or LaneSpec("cpu-0", "cpu", 1)], cancel_grace_seconds=GRACE, gpu_warm_up=False, time_limit_s=time_limit)
        rig.scheduler.start()
        rigs.append(rig)
        return rig

    yield start
    for rig in rigs:
        rig.close()


def _submit(rig, command, args=None, **own):
    job = rig.catalog.create_job(command, args or {}, lane_kind="cpu", **own)[0]
    rig.scheduler.notify()
    return job.id


# ------------------------------------------------------------------------------------- where a limit comes from
@pytest.fixture
def fresh(monkeypatch, tmp_path):
    """The machine's setting, read anew from an empty project folder."""
    monkeypatch.setenv("FEA_ROOT", str(tmp_path))
    monkeypatch.delenv(limits.TIME_LIMIT_ENV, raising=False)
    monkeypatch.setattr("fea.core.config.project_root", lambda: tmp_path)
    limits.machine_time_limit.cache_clear()
    yield tmp_path
    limits.machine_time_limit.cache_clear()


def test_there_is_no_time_limit_unless_somebody_sets_one(fresh, monkeypatch):
    read = limits.machine_time_limit.__wrapped__
    assert read() == (None, "default")
    (fresh / "machine.toml").write_text("job_time_limit_s = 7200\n", encoding="utf-8")
    assert read() == (7200.0, "machine.toml")
    monkeypatch.setenv(limits.TIME_LIMIT_ENV, "90")
    assert read() == (90.0, "environment FEA_JOB_TIME_LIMIT_S")
    monkeypatch.setenv(limits.TIME_LIMIT_ENV, "0")  # a value: no limit, whatever machine.toml says
    assert read() == (None, "environment FEA_JOB_TIME_LIMIT_S")


@pytest.mark.parametrize("bad", ["soon", "-5", "nan"])
def test_a_wrong_time_limit_in_the_settings_is_refused(fresh, monkeypatch, bad):
    monkeypatch.setenv(limits.TIME_LIMIT_ENV, bad)
    with pytest.raises(InputError) as info:
        limits.machine_time_limit()
    assert info.value.code == "bad_setting" and limits.TIME_LIMIT_ENV in info.value.message


def test_the_limit_of_a_job_goes_before_that_of_the_machine():
    assert limits.effective(None, None) is None and limits.effective(None, 60.0) == 60.0
    assert limits.effective(5.0, 60.0) == 5.0 and limits.effective(0, 60.0) is None and limits.effective(100.0, 60.0) == 100.0


def test_more_memory_than_the_machine_has_is_refused(monkeypatch):
    monkeypatch.setattr(limits, "machine_memory_bytes", lambda: 64 * GB)
    assert limits.check_memory_limit(None) is None and limits.check_memory_limit(0) == 0 and limits.check_memory_limit(64) == 64 * GB
    with pytest.raises(InputError) as info:
        limits.check_memory_limit(65)
    assert info.value.code == "memory_limit_too_large" and "65 GB" in info.value.message and "64.0 GB" in info.value.message
    for bad in (-1, float("nan"), float("inf")):
        with pytest.raises(InputError) as info:
            limits.check_memory_limit(bad)
        assert info.value.code == "bad_limit"


@pytest.mark.parametrize(("seconds", "text"), [(2.5, "2.5 s"), (45, "45 s"), (600, "10 min"), (3600, "1 h"), (5400, "1 h 30 min")])
def test_a_time_in_words(seconds, text):
    assert limits.time_text(seconds) == text


# ------------------------------------------------------------------------------------- the time limit at work
def test_a_job_that_listens_stops_itself_at_its_time_limit(one_lane, mode):  # noqa: F811
    rig = one_lane()
    job = rig.wait(_submit(rig, "etest.sleep", {"seconds": 60, "steps": 1000}, time_limit_s=2.0))
    assert job.state == "failed" and job.error["code"] == "job_time_limit"
    assert "its time limit of 2 s" in job.error["message"] and "job.limit" in job.error["hint"] and "job_time_limit_s" in job.error["hint"]
    assert job.error["details"]["time_limit_s"] == 2.0 and 2.0 <= job.error["details"]["time_used_s"] < 10.0
    assert "time limit 2 s" in _mode_note(job.events)
    assert not any("process tree killed" in e.message for e in job.events)  # it was asked, and it answered


def test_a_job_that_does_not_listen_is_killed_with_its_children(one_lane, mode):  # noqa: F811
    rig = one_lane()
    job_id = _submit(rig, "etest.spawn_child", {"seconds": 60}, time_limit_s=4.0)
    wait_for_progress(rig.catalog, job_id)
    pids = pids_in(rig.catalog.events(job_id), "child") + pids_in(rig.catalog.events(job_id), "worker")
    job = rig.wait(job_id)
    assert job.state == "failed" and job.error["code"] == "job_time_limit" and "time limit of 4 s" in job.error["message"]
    assert any("of the time limit: process tree killed" in e.message for e in job.events)
    assert pids and wait_until(lambda: not any(map(alive, pids)), 10)
    after = rig.wait(_submit(rig, "etest.sleep", {"seconds": 0.01, "steps": 1}))
    assert after.state == "succeeded"  # the lane is free again


def test_the_machines_limit_counts_unless_the_job_has_its_own(one_lane):
    rig = one_lane(time_limit=2.0)
    assert rig.scheduler.status()["job_time_limit_s"] == 2.0
    without = _submit(rig, "etest.sleep", {"seconds": 5, "steps": 500}, time_limit_s=0.0)
    stopped = _submit(rig, "etest.sleep", {"seconds": 60, "steps": 1000})
    assert rig.wait(without).state == "succeeded"
    assert rig.wait(stopped).error["code"] == "job_time_limit"
    waited = rig.catalog.get_job(stopped)
    assert waited.error["details"]["time_used_s"] < 5.0  # the wait in the queue behind the first job did not count


def test_without_a_limit_a_job_is_left_alone(one_lane):
    rig = one_lane()
    job = rig.wait(_submit(rig, "etest.sleep", {"seconds": 0.5}))
    assert job.state == "succeeded" and "time limit" not in _mode_note(job.events) and "no memory cap" in _mode_note(job.events)


def test_the_limit_of_a_running_job_can_be_raised_and_lowered(one_lane):
    rig = one_lane()
    job_id = _submit(rig, "etest.sleep", {"seconds": 60, "steps": 1000}, time_limit_s=6.0)
    wait_for_progress(rig.catalog, job_id)
    rig.catalog.set_limits(job_id, time_limit_s=0.0)
    time.sleep(6.5)
    assert rig.catalog.get_job(job_id).state == "running"  # past the old limit
    rig.catalog.set_limits(job_id, time_limit_s=1.0)
    job = rig.wait(job_id, 20)
    assert job.error["code"] == "job_time_limit" and job.error["details"]["time_limit_s"] == 1.0
    with pytest.raises(InputError) as info:
        rig.catalog.set_limits(job_id, time_limit_s=5.0)
    assert info.value.code == "job_finished"


def test_a_cancel_stays_a_cancel(one_lane):
    rig = one_lane()
    job_id = _submit(rig, "etest.sleep", {"seconds": 60, "steps": 1000}, time_limit_s=30.0)
    wait_for_progress(rig.catalog, job_id)
    rig.cancel(job_id)
    assert rig.wait(job_id).state == "cancelled"


# ------------------------------------------------------------------------------------- the memory limit at work
def test_a_job_ends_at_its_own_memory_limit(one_lane, mode):  # noqa: F811
    rig = one_lane()
    job = rig.wait(_submit(rig, "etest.hog_memory", {"chunk_mb": 32, "max_mb": 1500, "pause": 0.05}, memory_limit_bytes=400 * 2**20))
    assert job.state == "failed" and job.error["code"] == "out_of_memory"
    assert "memory limit of 0.39 GB" in job.error["message"] and "it had taken" in job.error["message"] and "job.limit" in job.error["hint"]
    assert job.error["details"]["memory_limit_bytes"] == 400 * 2**20 and job.error["details"]["memory_used_bytes"] > 100 * 2**20
    assert "memory cap 0.4 GB" in _mode_note(job.events)


needs_job_objects = pytest.mark.skipif(sys.platform != "win32", reason="only a Windows job object refuses memory")
CAP = 300 * 2**20


@needs_job_objects
def test_a_program_refused_memory_at_the_limit_gives_the_job_that_reason(one_lane):
    rig = one_lane()
    job = rig.wait(_submit(rig, "etest.hungry_program", memory_limit_bytes=CAP))
    assert job.state == "failed" and job.error["code"] == "out_of_memory"
    assert "memory limit of 0.29 GB" in job.error["message"] and "the solver program ended with code 1" in job.error["message"]
    assert "job.limit" in job.error["hint"] and job.error["details"]["command_error"]["code"] == "solver_failed"
    assert job.error["details"]["memory_limit_bytes"] == CAP and 0 < job.error["details"]["memory_used_bytes"] <= CAP
    assert sum("reached its memory limit" in e.message for e in job.events) == 1


@needs_job_objects
def test_a_job_that_goes_on_without_its_program_says_that_the_limit_was_reached(one_lane):
    rig = one_lane()
    job = rig.wait(_submit(rig, "etest.hungry_program", {"tolerate": True}, memory_limit_bytes=CAP))
    assert job.state == "succeeded" and job.result == {"child_code": 1}
    assert sum("reached its memory limit of 0.29 GB" in e.message for e in job.events) == 1 and job.events[-1].kind == "state"


@needs_job_objects
@pytest.mark.parametrize("args", [{"own_cap_mb": 100}, {"own_cap_mb": 100, "take_mb": 150}], ids=["above both limits", "above its own only"])
def test_a_smaller_limit_inside_the_job_is_not_taken_for_that_of_the_job(one_lane, args):
    rig = one_lane()
    job = rig.wait(_submit(rig, "etest.hungry_program", args, memory_limit_bytes=CAP))
    assert job.error["code"] == "solver_failed" and not any("reached its memory limit" in e.message for e in job.events)


@needs_job_objects
def test_another_failure_under_a_limit_keeps_its_own_error(one_lane):
    rig = one_lane()
    assert rig.wait(_submit(rig, "etest.bad_input", memory_limit_bytes=CAP)).error["code"] == "invalid_input"


@needs_job_objects
@pytest.mark.parametrize(("then", "code"), [("solver", "solver_failed"), ("unexpected", "internal_error")])
def test_a_worker_refused_memory_names_the_limit_however_soon_it_fails(one_lane, monkeypatch, then, code):
    """The command fails in the moment after the refusal, before the scheduler has looked: the worker waits for its word."""
    from fea.engine import scheduler

    monkeypatch.setattr(scheduler, "TICK_SECONDS", 0.5)  # the word comes late for certain
    rig = one_lane()
    job = rig.wait(_submit(rig, "etest.refused_itself", {"then": then}, memory_limit_bytes=CAP))
    assert job.error["code"] == "out_of_memory" and job.error["details"]["command_error"]["code"] == code
    assert sum("reached its memory limit" in e.message for e in job.events) == 1


@needs_job_objects
@pytest.mark.parametrize(("then", "code"), [("input", "unknown_face"), ("unsupported", "element_not_supported"), ("tool", "tool_missing"), ("gate", "geometry_gate_failed")])
def test_a_wrong_request_stays_one_after_a_refusal(one_lane, then, code):
    rig = one_lane()
    job = rig.wait(_submit(rig, "etest.refused_itself", {"then": then}, memory_limit_bytes=CAP))
    assert job.state == "failed" and job.error["code"] == code and "memory" not in job.error["message"] and "hint" not in job.error
    refused = job.error["details"]["memory_refused"]
    assert refused["memory_limit_bytes"] == CAP and 0 < refused["memory_used_bytes"] <= CAP and "was refused" in refused["message"]
    assert then != "input" or job.error["details"]["face"] == 99


@needs_job_objects
@pytest.mark.parametrize(("again", "code"), [(False, "solver_failed"), (True, "out_of_memory")])
def test_a_failure_long_after_a_refusal_keeps_its_own_error_unless_there_was_a_new_one(one_lane, again, code):
    """The command did without the memory for three seconds, so that refusal is not the reason; one right before the failure is."""
    rig = one_lane()
    job = rig.wait(_submit(rig, "etest.refused_itself", {"then": "solver", "after": 3.0, "again": again}, memory_limit_bytes=CAP))
    assert job.state == "failed" and job.error["code"] == code
    details = job.error["details"]
    assert details["command_error"]["code"] == "solver_failed" if again else "was refused" in details["memory_refused"]["message"]
    assert sum("reached its memory limit" in e.message for e in job.events) == 1


@needs_job_objects
def test_a_job_killed_at_its_time_limit_says_so_although_it_was_refused_memory_before(one_lane):
    """It does not listen, so the scheduler records how it ended: the time limit stopped it, not the refusal it had lived with."""
    rig = one_lane()
    job = rig.wait(_submit(rig, "etest.refused_itself", {"after": 60.0}, memory_limit_bytes=CAP, time_limit_s=4.0))
    assert any("of the time limit: process tree killed" in e.message for e in job.events)
    assert job.state == "failed" and job.error["code"] == "job_time_limit" and "time limit of 4 s" in job.error["message"]
    assert "was refused" in job.error["details"]["memory_refused"]["message"] and job.error["details"]["time_limit_s"] == 4.0


@needs_job_objects
def test_the_memory_of_a_job_is_read_by_its_name():
    from fea.engine.winjob import JobObject, named_job_memory, spawn_in_job

    name = f"fea-test-{uuid.uuid4().hex}"
    assert named_job_memory(name) is None
    with JobObject(name, memory_limit_bytes=CAP) as job:
        spawn_in_job([sys.executable, "-c", "b = bytearray(900 << 20)"], job, stderr=subprocess.DEVNULL).wait(60)
        limit, peak = named_job_memory(name)
        assert limit == CAP and peak > CAP
    assert named_job_memory(name) is None  # the look left no handle that would keep the job
    with JobObject(name):
        assert named_job_memory(name) is None  # no cap


def test_a_job_can_do_without_the_cap_of_its_lane(one_lane):
    rig = one_lane(LaneSpec("cpu-0", "cpu", 1, memory_limit_bytes=300 * 2**20))
    job = rig.wait(_submit(rig, "etest.hog_memory", {"chunk_mb": 64, "max_mb": 512, "pause": 0.0}, memory_limit_bytes=0))
    assert job.state == "succeeded" and "no memory cap" in _mode_note(job.events)


def test_the_memory_limit_is_fixed_when_the_job_starts(one_lane):
    rig = one_lane()
    running = _submit(rig, "etest.sleep", {"seconds": 30, "steps": 1000})
    waiting = _submit(rig, "etest.sleep", {"seconds": 0.01})
    wait_for_progress(rig.catalog, running)
    with pytest.raises(InputError) as info:
        rig.catalog.set_limits(running, memory_limit_bytes=GB)
    assert info.value.code == "job_already_running"
    rig.catalog.set_limits(waiting, memory_limit_bytes=GB)
    rig.cancel(running)
    assert "memory cap 1.0 GB" in _mode_note(rig.wait(waiting).events)
    with pytest.raises(NotFoundError):
        rig.catalog.set_limits("job_nowhere", time_limit_s=1.0)


# ------------------------------------------------------------------------------------- through the service
def test_the_service_takes_the_limits_of_a_job_and_refuses_impossible_ones(workspace, monkeypatch):
    monkeypatch.setattr(limits, "machine_memory_bytes", lambda: 8 * GB)
    service = EngineService(workspace, lanes=make_lanes(1, 1, pin=False), load_commands=False, gpu_warm_up=False, cancel_grace_seconds=GRACE,
                            job_time_limit_s=50.0).start()
    try:
        assert service._scheduler.time_limit_s == 50.0
        with pytest.raises(InputError) as info:
            service.submit("etest.sleep", {}, memory_limit_gb=9)
        assert info.value.code == "memory_limit_too_large" and service.list_jobs() == []  # refused before anything was queued
        job = service.submit("etest.sleep", {"seconds": 60, "steps": 1000}, time_limit_s=1.5, memory_limit_gb=2)
        own = service.catalog.runtime(job.id)
        assert own["time_limit_s"] == 1.5 and own["memory_limit_bytes"] == 2 * GB
        assert service.wait(job.id, 30).error["code"] == "job_time_limit"
    finally:
        service.stop(0.2)


def test_the_folder_of_a_removed_job_that_was_left_behind_goes_at_the_next_start(workspace):
    from fea.commands.jobs import _set_aside

    left, kept = workspace.run_dir("job_removed"), workspace.run_dir("job_kept")
    for folder in (left, kept):
        folder.mkdir(parents=True)
        (folder / "worker.log").write_bytes(b"x")
    aside = _set_aside(left)
    EngineService(workspace, lanes=make_lanes(1, 1, pin=False), load_commands=False, gpu_warm_up=False).start().stop(0.2)
    assert not aside.exists() and (kept / "worker.log").is_file()


@pytest.mark.skipif(sys.platform != "win32", reason="the committed size of a process is read on Windows")
def test_a_worker_that_runs_out_of_memory_itself_says_how_much_it_had():
    from fea.engine.worker import _committed_bytes

    assert _committed_bytes() > 10 * 2**20
    error = limits.memory_error(None, 3 * GB)
    assert error["code"] == "out_of_memory" and "3.00 GB" in error["message"] and "no memory limit" in error["hint"]
