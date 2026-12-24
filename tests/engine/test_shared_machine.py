"""Two engines, or an engine and ``fea --local``, on one machine: waiting threads sleep, jobs do not share cores,
and a job that waits says what for (fourth fix round; a 2.4 s solve had taken 427 s beside another engine's job)."""

import os
import subprocess
import sys

import pytest
import test_worker_commands  # noqa: F401 - registers the etest.* commands
from test_worker_commands import pids_in, wait_for_progress, wait_until, worker_env

from fea.core.workspace import Workspace
from fea.engine import worker
from fea.engine.local import LocalEngine
from fea.engine.scheduler import make_lanes
from fea.engine.service import EngineService

windows = pytest.mark.skipif(sys.platform != "win32", reason="lanes are pinned through Windows job objects")


def _service(workspace, *, cpu_lanes=1, pin=False):
    return EngineService(workspace, lanes=make_lanes(cpu_lanes, 1, pin=pin), cancel_grace_seconds=1.0,
                         load_commands=False, gpu_warm_up=False)


# ----------------------------------------------------------------------------- waiting threads sleep
def test_a_lane_tells_waiting_solver_threads_to_sleep_after_ten_milliseconds():
    assert worker.WAIT_ENV == {"KMP_BLOCKTIME": "10"}  # the value the two-engine measurement was made with
    assert worker.lane_environment("cpu", 16)["KMP_BLOCKTIME"] == "10"  # before the fix: not set, Intel OpenMP spins 200 ms
    assert worker.lane_environment("gpu", 8, 1)["KMP_BLOCKTIME"] == "10"


def test_a_job_of_the_engine_runs_with_the_wait_setting_whatever_the_engine_inherited(workspace, monkeypatch):
    monkeypatch.setenv("KMP_BLOCKTIME", "200")
    with _service(workspace) as service:
        job = service.wait(service.submit("etest.env", {}).id, 60)
        assert job.state == "succeeded" and job.result["env"]["KMP_BLOCKTIME"] == "10"
        assert not [e for e in service.events(job.id) if "loaded before" in e.message]  # set before numpy loaded


def test_the_local_engine_sets_the_wait_setting_for_its_process_and_keeps_one_the_owner_set(workspace, monkeypatch):
    monkeypatch.delenv("KMP_BLOCKTIME", raising=False)
    LocalEngine(workspace).close()
    assert os.environ["KMP_BLOCKTIME"] == "10"  # before the fix: unset, so `fea --local` spun on an engine's cores
    monkeypatch.setenv("KMP_BLOCKTIME", "0")
    LocalEngine(workspace).close()
    assert os.environ["KMP_BLOCKTIME"] == "0"


# ----------------------------------------------------------------------------- cores are used by one job
@windows
def test_cores_are_marked_for_one_job_at_a_time_and_free_again_after_release():
    from fea.engine import affinity

    first, second = affinity.plan_lanes(2, 2)
    claim = affinity.claim_cores(first)
    assert claim is not None and affinity.claim_cores(first) is None  # all or nothing: the lane is taken
    other = affinity.claim_cores(second)
    assert other is not None  # another lane's cores are not
    overlapping = affinity.Lane(5, first.group, first.mask & -first.mask, first.cores[:1], first.numa_node, 1)
    assert affinity.claim_cores(overlapping) is None  # one shared processor is enough, whatever the other plan's lanes
    claim.release()
    claim.release()  # twice is harmless
    again = affinity.claim_cores(first)
    assert again is not None
    again.release()
    other.release()


_HOLD = """
import sys
from fea.engine import affinity
affinity.CORE_CLAIM_NAME = sys.argv[1]
lane = affinity.plan_lanes(2, 2)[0]
print("held" if affinity.claim_cores(lane) is not None else "refused", flush=True)
sys.stdin.read()
"""


@windows
def test_the_mark_of_another_process_is_seen_and_goes_when_that_process_ends():
    from fea.engine import affinity

    lane = affinity.plan_lanes(2, 2)[0]
    holder = subprocess.Popen([sys.executable, "-c", _HOLD, affinity.CORE_CLAIM_NAME], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True, env=worker_env())
    try:
        assert holder.stdout.readline().strip() == "held"
        assert affinity.claim_cores(lane) is None  # another engine's job is on these cores
        holder.kill()  # no clean-up runs: the mark still goes with the process
        holder.wait(30)
        claim = wait_until(lambda: affinity.claim_cores(lane), 10)
        assert claim
        claim.release()
    finally:
        holder.kill()


def _pinned(service, job_id):
    """(the job's lane event, the processors its worker may run on)."""
    from fea.engine import affinity

    wait_for_progress(service, job_id)
    events = service.events(job_id)
    (pid,) = pids_in(events, "pid")
    return next(e.message for e in events if e.message.startswith("lane ")), affinity.current_affinity(pid).get("cpus")


@windows
def test_two_engines_do_not_pin_their_jobs_to_the_same_cores(tmp_path):
    from fea.engine import affinity

    one = _service(Workspace(tmp_path / "one").ensure(), cpu_lanes=2, pin=True).start()
    two = _service(Workspace(tmp_path / "two").ensure(), cpu_lanes=2, pin=True).start()
    lanes = affinity.plan_lanes(2, 1)  # what make_lanes(2, 1) pins to
    long = {"seconds": 60, "steps": 600}  # cancelled below, once the three jobs have been looked at
    try:
        a = one.submit("etest.sleep", long)
        line_a, cpus_a = _pinned(one, a.id)
        b = two.submit("etest.sleep", long)
        line_b, cpus_b = _pinned(two, b.id)
        assert one.get_job(a.id).lane == two.get_job(b.id).lane == "cpu-0"  # both engines plan the same first lane
        assert "pinned to the lane's cores" in line_a and cpus_a == lanes[0].cpus
        # before the fix: "pinned to the lane's cores" as well, on the very same processors
        assert "pinned to the cores of lane cpu-1: another job on this machine" in line_b and "those of cpu-0" in line_b
        assert cpus_b == lanes[1].cpus and not set(cpus_a) & set(cpus_b)
        c = two.submit("etest.sleep", long)  # every core set is taken now: this one runs free
        line_c, cpus_c = _pinned(two, c.id)
        assert two.get_job(c.id).lane == "cpu-1" and "not pinned to cores: other jobs on this machine" in line_c
        assert cpus_c != lanes[0].cpus and cpus_c != lanes[1].cpus
        for service, job in ((one, a), (two, b), (two, c)):
            service.cancel(job.id)
        assert all(s.wait(j.id, 60).state == "cancelled" for s, j in ((one, a), (two, b), (two, c)))
        for lane in lanes:  # the marks went with the jobs
            claim = wait_until(lambda lane=lane: affinity.claim_cores(lane), 10)
            assert claim
            claim.release()
    finally:
        one.stop(0.2)
        two.stop(0.2)


# ----------------------------------------------------------------------------- a queued job says what it waits for
def test_a_queued_job_says_which_job_holds_the_lane_it_waits_for(workspace):
    with _service(workspace) as service:
        running = service.submit("etest.sleep", {"seconds": 1.5, "steps": 15})
        wait_for_progress(service, running.id)
        second = service.submit("etest.sleep", {"seconds": 0.1, "steps": 1})
        third = service.submit("etest.sleep", {"seconds": 0.1, "steps": 1})
        want = f"waiting for a free CPU lane: cpu-0 runs job {running.id} (etest.sleep)"
        assert wait_until(lambda: service.get_job(third.id).message, 10)  # before the fix: "" until it ran
        job = service.get_job(second.id, with_events=True)
        assert job.state == "queued" and job.message == want
        assert [(e.kind, e.message) for e in job.events] == [("state", "queued"), ("log", want)]  # said once
        job = service.get_job(third.id)
        assert job.state == "queued" and job.message == "waiting for a free CPU lane: jobs submitted earlier go first"
        done = service.wait(third.id, 60)
        assert done.state == "succeeded" and done.message == "step 1"  # the waiting line went when the job started
        logs = [e.message for e in service.events(third.id) if e.kind == "log" and e.message.startswith("waiting")]
        assert logs == ["waiting for a free CPU lane: jobs submitted earlier go first",
                        f"waiting for a free CPU lane: cpu-0 runs job {second.id} (etest.sleep)"]  # its turn came nearer


def test_a_job_behind_one_that_takes_every_lane_says_so(workspace):
    with _service(workspace, cpu_lanes=2) as service:
        running = service.submit("etest.sleep", {"seconds": 1.5, "steps": 15})
        wait_for_progress(service, running.id)
        whole = service.submit("etest.whole", {})
        behind = service.submit("etest.sleep", {"seconds": 0.1, "steps": 1})
        want = f"waiting for job {whole.id}, which takes every lane and goes first"
        assert wait_until(lambda: service.get_job(behind.id).message == want, 10)  # a lane is free; it still waits
        assert service.wait(behind.id, 60).state == "succeeded"
        logs = [e.message for e in service.events(behind.id) if e.kind == "log" and e.message.startswith("waiting")]
        assert logs == [want, f"waiting for job {whole.id}, which holds every lane until it ends"]
