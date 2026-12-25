"""What the engine service promises the interfaces: job ids, idempotency keys, thread-safety, waiting for events,
one error for wrong arguments, results by alias, jobs that take every lane, lanes without a memory cap, and what a
start and a stop clean up. Worker processes are real; the GPU lanes here are slots (the test commands touch no card).
"""

import asyncio
import os
import re
import subprocess
import sys
import threading
import time
import types

import psutil
import pytest
import test_worker_commands  # noqa: F401 - registers the etest.* commands
from test_worker_commands import SpanOut, alive, pids_in, wait_for_progress, wait_until

from fea.core.errors import FeaError, InputError
from fea.engine import api, worker
from fea.engine import scheduler as sched
from fea.engine import service as service_module
from fea.engine.scheduler import make_lanes
from fea.engine.service import EngineService
from fea.engine.store import Catalog

GRACE = 1.0
GB = 2**30
CORES = psutil.cpu_count(logical=False)


def _service(workspace, *, cpu_lanes=2, gpus=(), cap=None, pin=False, **options):
    options.setdefault("cancel_grace_seconds", GRACE)
    options.setdefault("load_commands", False)  # the etest.* commands are registered already
    options.setdefault("gpu_warm_up", False)
    return EngineService(workspace, lanes=make_lanes(cpu_lanes, 1, gpus=gpus, memory_limit_bytes=cap, pin=pin), **options)


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    """One running service for the tests that do not stop it: four CPU lanes and a GPU lane."""
    from fea.core.workspace import Workspace

    service = _service(Workspace(tmp_path_factory.mktemp("seam") / "ws").ensure(), cpu_lanes=4, gpus=[1]).start()
    yield service
    service.stop(0.2)


def _span(job):
    return job.started, job.finished


# ----------------------------------------------------------------------------- job ids and idempotency keys
def test_job_ids_carry_128_random_bits(engine, workspace):
    job = engine.submit("etest.sleep", {"seconds": 0.01, "steps": 1})
    assert re.fullmatch(r"job_[0-9a-f]{32}", job.id) and len(job.id) <= 128  # an MCP task id may be 128 characters
    assert api.JOB_ID_RANDOM_BYTES == 16
    with Catalog(workspace) as catalog:
        ids = {catalog.create_job("c", {})[0].id for _ in range(500)}
    assert len(ids) == 500 and all(re.fullmatch(r"job_[0-9a-f]{32}", i) for i in ids)
    assert engine.wait(job.id, 30).state == "succeeded"


def test_an_idempotency_key_names_one_job(engine):
    first = engine.submit("etest.sleep", {"seconds": 0.01, "steps": 1}, idempotency_key="order-17")
    again = engine.submit("etest.sleep", {"seconds": 5.0}, idempotency_key="order-17")  # a retry: the first job, as it is
    assert again.id == first.id and again.args == {"seconds": 0.01, "steps": 1}
    with pytest.raises(InputError) as reused:  # the same key for another command is a mistake, not a retry
        engine.submit("etest.env", {}, idempotency_key="order-17")
    assert reused.value.code == "idempotency_key_reused" and reused.value.details["command"] == "etest.sleep"
    for bad in ("", "   ", "k" * (api.IDEMPOTENCY_KEY_MAX_CHARS + 1)):
        with pytest.raises(InputError):
            engine.submit("etest.sleep", {}, idempotency_key=bad)
    assert engine.submit("etest.sleep", {"seconds": 0.01, "steps": 1}, idempotency_key="k" * api.IDEMPOTENCY_KEY_MAX_CHARS).id != first.id
    assert engine.wait(first.id, 30).state == "succeeded"
    assert engine.submit("etest.sleep", {}, idempotency_key="order-17").id == first.id  # also after the job has ended


def test_many_threads_submitting_one_key_get_one_job(engine):
    n_before = len(engine.list_jobs(limit=1000))
    start = threading.Barrier(16)
    got, errors = [], []

    def submit():
        try:
            start.wait(10)
            got.append(engine.submit("etest.sleep", {"seconds": 0.01, "steps": 1}, idempotency_key="one-of-sixteen").id)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=submit) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors and len(got) == 16 and len(set(got)) == 1
    assert len(engine.list_jobs(limit=1000)) == n_before + 1
    assert engine.wait(got[0], 30).state == "succeeded"


# ----------------------------------------------------------------------------- thread-safety
def test_every_engine_method_may_be_called_from_any_thread(engine):
    """Eight threads use every method of the seam at once for a while: no error, every job ends, no event is lost."""
    errors, mine = [], [[] for _ in range(8)]
    stop = time.monotonic() + 3.0

    def use(k):
        try:
            i = 0
            while time.monotonic() < stop:
                i += 1
                job = engine.submit("etest.sleep", {"seconds": 0.05, "steps": 2}, idempotency_key=f"t{k}-{i}")
                mine[k].append(job.id)
                assert engine.get_job(job.id).id == job.id
                assert engine.call("etest.echo", {"value": k}).value == k
                assert any(j.id == job.id for j in engine.list_jobs(limit=1000))
                if i % 3 == 0:
                    engine.cancel(job.id)
                seen = engine.wait_events(job.id, after=0, timeout=5)
                assert seen and seen[0].message == "queued"
                assert engine.submit("etest.sleep", {}, idempotency_key=f"t{k}-{i}").id == job.id
                assert engine.events(job.id)[0].seq == 1
                assert engine.wait(job.id, timeout=60).done
        except BaseException as exc:  # noqa: BLE001
            errors.append(repr(exc))

    threads = [threading.Thread(target=use, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert not errors, errors[:3]
    ids = [i for per_thread in mine for i in per_thread]
    assert len(ids) == len(set(ids)) >= 8
    states = {}
    for job_id in ids:
        job = engine.get_job(job_id, with_events=True)
        states[job.state] = states.get(job.state, 0) + 1
        assert job.done and [e.seq for e in job.events] == list(range(1, len(job.events) + 1))
        assert job.events[-1].kind == "state" and job.events[-1].message == job.state
    print(f"\n8 threads, 3 s: {len(ids)} jobs, final states {states}")
    assert set(states) <= {"succeeded", "cancelled"} and states.get("succeeded", 0) > 0


def test_start_and_stop_from_many_threads(workspace):
    service = _service(workspace)
    out = []
    threads = [threading.Thread(target=lambda: out.append(service.start())) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert out == [service] * 8 and service.started  # one start; the others found it running
    job = service.submit("etest.sleep", {"seconds": 0.01, "steps": 1})
    assert service.wait(job.id, 30).state == "succeeded"
    threads = [threading.Thread(target=service.stop) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not service.started and not any(t.is_alive() for t in threads)
    assert isinstance(service, api.EngineLifecycle)
    assert api.start_engine(service) is service and service.started  # the optional start and close of the seam
    api.close_engine(service)
    assert not service.started


# ----------------------------------------------------------------------------- waiting for events
def test_wait_events_returns_what_is_new_or_waits_for_it(engine):
    blocker = [engine.submit("etest.route", {"seconds": 1.0}) for _ in range(4)]  # every CPU lane is busy for a second
    job = engine.submit("etest.sleep", {"seconds": 0.2, "steps": 4})
    first = engine.wait_events(job.id)
    assert first[0].message == "queued"  # what there is comes at once
    # fourth fix round: a queued job says what it waits for, once, so that line comes before the quiet time
    first += engine.wait_events(job.id, after=first[-1].seq, timeout=10) if len(first) == 1 else []
    assert [e.kind for e in first] == ["state", "log"] and first[1].message.startswith("waiting for a free CPU lane: cpu-0 runs job ")
    start = time.perf_counter()
    assert engine.wait_events(job.id, after=first[-1].seq, timeout=0.3) == []  # nothing new: the timeout passes
    waited = time.perf_counter() - start
    assert 0.25 <= waited < 1.0
    seen, after = list(first), first[-1].seq
    longest = 0.0
    while True:  # follow the job to its end without ever asking twice for the same event
        start = time.perf_counter()
        new = api.wait_events(engine, job.id, after=after, timeout=30)  # the helper of the seam uses the engine's own method
        longest = max(longest, time.perf_counter() - start)
        if not new:
            break
        assert new[0].seq == after + 1
        seen += new
        after = new[-1].seq
    assert [e.seq for e in seen] == list(range(1, len(seen) + 1)) and seen == engine.events(job.id)
    assert api.is_final(seen[-1]) and seen[-1].message == "succeeded"
    start = time.perf_counter()
    assert engine.wait_events(job.id, after=after, timeout=30) == []  # a finished job has nothing more: no waiting
    assert time.perf_counter() - start < 0.5
    print(f"\nwait_events: an empty wait of 0.3 s took {waited:.3f} s; longest wait for the next event {longest:.2f} s")
    for b in blocker:
        assert engine.wait(b.id, 30).state == "succeeded"


def test_wait_events_wakes_soon_after_a_worker_writes(engine):
    job = engine.submit("etest.sleep", {"seconds": 2.0, "steps": 10})
    wait_for_progress(engine, job.id)
    after = engine.events(job.id)[-1].seq
    delays = []
    for _ in range(5):  # the worker writes every 0.2 s from its own process
        new = engine.wait_events(job.id, after=after, timeout=10)
        assert new
        after = new[-1].seq
        delays.append(time.time() - _epoch(new[-1].time))
    print(f"\nwait_events returned {max(delays) * 1000:.0f} ms at most after the worker wrote the event (5 events)")
    assert max(delays) < 0.5  # the catalog is looked at every service.WAIT_POLL_SECONDS
    engine.cancel(job.id)
    assert engine.wait(job.id, 30).done


def _epoch(text):
    from datetime import datetime

    return datetime.fromisoformat(text).timestamp()


# ----------------------------------------------------------------------------- arguments and results
def test_wrong_arguments_are_the_engines_own_error_with_the_field_and_its_description(engine):
    for use in (engine.submit, engine.call):
        command = "etest.span_job" if use is engine.submit else "etest.span"
        with pytest.raises(InputError) as wrong:
            use(command, {"from": "left", "extra": 1})
        errors = {e["field"]: e for e in wrong.value.details["errors"]}
        assert set(errors) == {"from", "to"} and not isinstance(wrong.value, ValueError)  # never pydantic's error
        assert errors["from"]["description"] == "Start of the span, in millimetres" and errors["from"]["type"] == "float_parsing"
        assert errors["to"]["type"] == "missing" and errors["to"]["description"] == "End of the span, in millimetres"
        assert "from: " in wrong.value.message and "to: " in wrong.value.message
        with pytest.raises(InputError) as not_a_number:
            use(command, {"from": float("nan"), "to": 1})
        assert [(e["field"], e["type"]) for e in not_a_number.value.details["errors"]] == [("from", "finite_number")]
        with pytest.raises(InputError):
            use(command, {"from": 0, "to": "1e999"})  # infinity, written as text
    with pytest.raises(InputError):
        asyncio.run(engine.call_async("etest.span", {"to": 1}))
    assert engine.list_jobs(state="queued") == []


def test_a_job_whose_stored_arguments_do_not_fit_fails_with_the_same_error(engine):
    """Arguments are checked again in the worker (the command may have changed since the job was queued)."""
    job = engine.catalog.create_job("etest.span_job", {"from": "left"})[0]
    engine._scheduler.notify()
    done = engine.wait(job.id, 30)
    assert done.state == "failed" and done.error["code"] == "invalid_input"
    errors = {e["field"]: e for e in done.error["details"]["errors"]}
    assert set(errors) == {"from", "to"} and errors["from"]["description"] == "Start of the span, in millimetres"


def test_arguments_and_results_are_stored_by_alias(engine):
    by_alias = engine.submit("etest.span_job", {"from": 1, "to": 4})
    by_name = engine.submit("etest.span_job", {"from_": 2, "to": 4})
    assert by_alias.args == {"from": 1.0, "to": 4.0} and by_name.args == {"from": 2.0, "to": 4.0}  # one spelling is stored
    by_alias, by_name = engine.wait(by_alias.id, 30), engine.wait(by_name.id, 30)
    assert by_alias.result == {"length": 3.0, "from": 1.0} and by_name.result == {"length": 2.0, "from": 2.0}
    out = engine.call("etest.span", {"from": 1, "to": 4})  # the handler returned a dict: it comes back as the output model
    assert isinstance(out, SpanOut) and out.length == 3.0 and out.from_ == 1.0
    assert isinstance(asyncio.run(engine.call_async("etest.span", {"from": 1, "to": 4})), SpanOut)
    with pytest.raises(FeaError) as fault:
        engine.call("etest.wrong_output", {})
    assert fault.value.code == "internal_error" and "incident" in fault.value.details and "long" not in str(fault.value.to_dict())


def test_numbers_in_an_error_record_stay_numbers(engine):
    done = engine.wait(engine.submit("etest.numpy_error", {}).id, 30)
    assert done.state == "failed" and done.error["code"] == "invalid_input" and done.error["message"] == "42 elements are inverted"
    details = done.error["details"]
    assert details == {"count": 42, "worst": -0.25, "elements": [0, 1, 2]}  # before: "42", as text
    assert type(details["count"]) is int and type(details["worst"]) is float


# ----------------------------------------------------------------------------- jobs that take every lane
def test_an_exclusive_job_waits_its_turn_then_holds_every_lane(workspace):
    """Queue: A1 A2 A3 | X | B(cpu) C(gpu) on two CPU lanes and a GPU lane. X runs alone, after the As, before B and C."""
    service = _service(workspace, cpu_lanes=2, gpus=[1]).start()
    try:
        early = [service.submit("etest.route", {"seconds": 0.6}) for _ in range(3)]  # the third waits for a lane
        whole = service.submit("etest.route", {"whole_machine": True, "seconds": 0.6})
        late = [service.submit("etest.route", {"seconds": 0.1}), service.submit("etest.route", {"on_gpu": True, "seconds": 0.1})]
        assert service.catalog.runtime(whole.id)["exclusive"] == 1 and service.catalog.runtime(early[0].id)["exclusive"] == 0
        most_beside = 0
        shown = None
        while not service.get_job(late[0].id).done or not service.get_job(late[1].id).done:
            running = {j.id for j in service.list_jobs(state="running")}
            if whole.id in running:
                most_beside = max(most_beside, len(running) - 1)
                shown = shown or service.status()["exclusive"]
            time.sleep(0.01)
        early = [service.get_job(j.id) for j in early]
        whole = service.get_job(whole.id, with_events=True)
        late = [service.get_job(j.id) for j in late]
    finally:
        service.stop(0.2)
    assert [j.state for j in (*early, whole, *late)] == ["succeeded"] * 6
    assert most_beside == 0  # nothing ran beside it
    assert whole.started >= max(j.finished for j in early)  # the three submitted before it ran first, the third too
    assert min(j.started for j in late) >= whole.finished  # the two submitted after it waited, the GPU job too
    assert whole.lane == "all" and {j.lane for j in early} == {"cpu-0", "cpu-1"} and late[1].lane == "gpu-1"
    env = whole.result["env"]
    assert env["OMP_NUM_THREADS"] == env["FEA_CPU_THREADS"] == str(CORES) and whole.result["cpu_threads"] == CORES  # every core
    assert env["FEA_GPU_DEVICE"] == "none"  # it did not ask for a card
    logs = [e.message for e in whole.events if e.kind == "log"]
    assert any(m.startswith("this job takes every lane: it starts when") for m in logs)
    note = next(m for m in logs if m.startswith("lane all:"))
    assert f"{CORES} threads" in note and "exclusive" in note and "no memory cap" in note and "not pinned" in note
    assert shown and shown["job"] == whole.id and shown["name"] == "all" and shown["memory_limit_bytes"] is None
    if sys.platform == "win32":
        from fea.engine.affinity import processor_groups

        groups = [g.index for g in processor_groups()]
        assert whole.result["processor_groups"] == groups  # unpinned: it may run in every processor group
        print(f"\nexclusive job: {CORES} threads, processor groups {whole.result['processor_groups']} of {groups}; "
              f"started {_seconds(whole.started, early[0].started):.2f} s after the first job, "
              f"the later jobs {_seconds(min(j.started for j in late), whole.finished) * 1000:.0f} ms after it finished")


def _seconds(later, earlier):
    return _epoch(later) - _epoch(earlier)


def test_an_exclusive_job_goes_first_when_the_rule_says_so(workspace, monkeypatch):
    monkeypatch.setattr(sched, "EXCLUSIVE_WAITS_ITS_TURN", False)
    service = _service(workspace, cpu_lanes=1).start()
    try:
        running = service.submit("etest.route", {"seconds": 0.5})
        wait_for_progress(service, running.id)
        queued = service.submit("etest.route", {"seconds": 0.05})
        whole = service.submit("etest.whole", {})  # exclusive by its registration
        jobs = [service.wait(j.id, 60) for j in (running, whole, queued)]
    finally:
        service.stop(0.2)
    running, whole, queued = jobs
    assert [j.state for j in jobs] == ["succeeded"] * 3 and whole.lane == "all"
    assert running.finished <= whole.started and whole.finished <= queued.started  # ahead of the job queued before it


def test_an_exclusive_gpu_job_is_told_the_card_of_the_first_gpu_lane(workspace):
    service = _service(workspace, cpu_lanes=1, gpus=[1, 0]).start()
    try:
        whole = service.wait(service.submit("etest.route", {"on_gpu": True, "whole_machine": True}).id, 60)
        forced = service.wait(service.submit("etest.sleep", {"seconds": 0.01, "steps": 1}, exclusive=True).id, 60)
        not_forced = service.wait(service.submit("etest.whole", {}, exclusive=False).id, 60)
    finally:
        service.stop(0.2)
    assert whole.state == "succeeded" and whole.lane == "all"
    assert whole.result["env"]["FEA_GPU_DEVICE"] == "1" and whole.result["gpu_device"] == 1  # the lanes' order decides
    assert forced.lane == "all" and not_forced.lane == "cpu-0"  # submit(exclusive=) overrides the registration


def test_cancelling_a_waiting_exclusive_job_lets_the_queue_go_on(workspace):
    service = _service(workspace, cpu_lanes=1).start()
    try:
        running = service.submit("etest.route", {"seconds": 1.0})
        wait_for_progress(service, running.id)
        whole = service.submit("etest.whole", {})
        behind = service.submit("etest.route", {"seconds": 0.05})
        assert wait_until(lambda: any("takes every lane" in e.message for e in service.events(whole.id)), 10)
        assert service.get_job(behind.id).state == "queued"  # held back by the exclusive job in front of it
        assert service.cancel(whole.id).state == "cancelled"
        behind, running = service.wait(behind.id, 60), service.wait(running.id, 60)
        assert behind.state == running.state == "succeeded" and service.status()["exclusive"] is None
    finally:
        service.stop(0.2)


def test_a_queued_exclusive_job_survives_a_restart(workspace):
    first = _service(workspace, cpu_lanes=1).start()
    running = first.submit("etest.route", {"seconds": 30})
    wait_for_progress(first, running.id)
    whole = first.submit("etest.whole", {})
    first.stop(0.2)
    second = _service(workspace, cpu_lanes=1).start()
    try:
        assert second.recovered == {"interrupted": [], "requeued": [whole.id]}  # the stop had marked the running job already
        assert second.get_job(running.id).state == "interrupted"  # what a stop and restart does to a job that was running
        done = second.wait(whole.id, 60)
        assert done.state == "succeeded" and done.lane == "all"
    finally:
        second.stop(0.2)


# ----------------------------------------------------------------------------- lane memory
def test_a_lane_has_no_memory_cap_unless_one_is_given_and_an_exclusive_job_never_has_one(workspace):
    cap = sched.memory_cap_bytes(0.25)
    assert cap == GB // 4 and sched.memory_cap_bytes(None) is None and sched.memory_cap_bytes(0) is None
    hog = {"chunk_mb": 64, "max_mb": 448, "pause": 0.0}
    free = _service(workspace, cpu_lanes=1).start()
    try:
        done = free.wait(free.submit("etest.hog_memory", hog).id, 120)
        assert done.state == "succeeded" and done.result == {"allocated_mb": 448}
        assert "no memory cap" in next(e.message for e in free.events(done.id) if e.message.startswith("lane cpu-0:"))
    finally:
        free.stop(0.2)
    capped = _service(workspace, cpu_lanes=1, cap=cap).start()
    try:
        in_lane = capped.submit("etest.hog_memory", hog)
        whole = capped.submit("etest.hog_memory", hog, exclusive=True)
        in_lane, whole = capped.wait(in_lane.id, 120), capped.wait(whole.id, 120)
        assert in_lane.state == "failed" and in_lane.error["code"] == "out_of_memory"  # said by the worker or by the scheduler
        assert f"memory cap {cap / GB:.1f} GB" in next(e.message for e in capped.events(in_lane.id) if e.message.startswith("lane cpu-0:"))
        assert whole.state == "succeeded" and whole.result == {"allocated_mb": 448} and whole.lane == "all"
    finally:
        capped.stop(0.2)


# ----------------------------------------------------------------------------- what a start cleans up, what a stop closes
def test_leftover_mesher_folders_are_removed_at_start(workspace):
    runs = workspace.root / "runs"
    stale = runs / "tetwild-0123456789ab"
    in_use = runs / "tetwild-ba9876543210"
    kept = runs / "job_keep"
    for folder in (stale, in_use, kept):
        (folder / "sub").mkdir(parents=True)
        (folder / "sub" / "mesh.msh").write_bytes(b"x" * 1000)
    os.chmod(stale / "sub" / "mesh.msh", 0o444)  # a read-only file kept such a folder for ever
    (runs / "tetwild-notes.txt").write_text("a file, not a folder")
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], cwd=in_use)  # a process working there
    try:
        service = _service(workspace).start()
        try:
            assert not stale.exists() and kept.is_dir() and (runs / "tetwild-notes.txt").is_file()
            assert not list(runs.glob(".removing-*"))
            if sys.platform == "win32":
                assert (in_use / "sub" / "mesh.msh").is_file()  # in use: left alone
            assert service_module.RUN_LEFTOVER_PATTERNS == ("tetwild-*",)
        finally:
            service.stop(0.2)
    finally:
        holder.kill()
        holder.wait(30)
    with _service(workspace) as again:  # nobody holds it now
        assert again.started and not in_use.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="a junction is a Windows link")
def test_a_leftover_that_is_a_link_goes_and_what_it_points_to_stays(workspace, tmp_path):
    """Such a link stopped the start of the engine, and stayed for good under its new name."""
    runs, outside = workspace.root / "runs", tmp_path / "precious"
    runs.mkdir(parents=True, exist_ok=True)
    outside.mkdir()
    (outside / "keep.txt").write_text("k", encoding="ascii")
    os.chmod(outside / "keep.txt", 0o444)
    (tmp_path / "gone").mkdir()
    for name, target in ((".job_a.0123abcd.deleting", outside), ("tetwild-0123456789ab", outside), (".removing-tetwild-1", outside),
                         ("tetwild-to-nowhere", tmp_path / "gone")):
        subprocess.run(["cmd", "/c", "mklink", "/J", str(runs / name), str(target)], check=True, capture_output=True)
    (tmp_path / "gone").rmdir()
    (runs / ".removing-tetwild-2" / "sub").mkdir(parents=True)  # what an earlier start could not delete
    try:
        with _service(workspace) as service:
            assert service.started and list(runs.iterdir()) == []
        assert (outside / "keep.txt").read_text(encoding="ascii") == "k" and not os.access(outside / "keep.txt", os.W_OK)
    finally:
        os.chmod(outside / "keep.txt", 0o644)


def test_a_leftover_that_cannot_be_removed_does_not_keep_the_engine_down(workspace, monkeypatch, caplog):
    first, second = (workspace.root / "runs" / name for name in ("tetwild-1", "tetwild-2"))
    for folder in (first, second):
        folder.mkdir(parents=True)
    real, seen = service_module.delete_tree, []

    def breaks_once(folder):
        seen.append(folder)
        if len(seen) == 1:
            raise TypeError("something nobody thought of")
        return real(folder)

    monkeypatch.setattr(service_module, "delete_tree", breaks_once)
    with _service(workspace) as service:
        assert service.started and len(seen) == 2 and len(list((workspace.root / "runs").iterdir())) == 1
    assert any("removing" in r.getMessage() and r.exc_info for r in caplog.records)
    with _service(workspace):
        assert list((workspace.root / "runs").iterdir()) == []


def test_stop_closes_the_render_helper_if_one_was_loaded(workspace, monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "fea.viz.helper", types.SimpleNamespace(close_helper=lambda: calls.append("closed")))
    service = _service(workspace).start()
    service.stop()
    assert calls == ["closed"]
    service.stop()  # a second stop does nothing
    assert calls == ["closed"]

    def broken():
        raise RuntimeError("the helper is stuck")

    monkeypatch.setitem(sys.modules, "fea.viz.helper", types.SimpleNamespace(close_helper=broken))
    service = _service(workspace).start()
    service.stop()  # a helper that cannot be closed does not keep the engine up
    assert not service.started
    monkeypatch.delitem(sys.modules, "fea.viz.helper")
    service = _service(workspace).start()
    service.stop()
    assert "fea.viz.helper" not in sys.modules  # the engine never loads the helper just to close it


def test_the_call_thread_prefix_is_public(engine):
    assert service_module.CALL_THREAD_PREFIX == "fea-call" == service_module._CALL_THREAD_PREFIX
    assert engine.call("etest.echo", {}).thread.startswith(service_module.CALL_THREAD_PREFIX)
    from fea.viz import helper
    assert helper.SERVICE_THREAD_PREFIX == service_module.CALL_THREAD_PREFIX  # the render helper looks for this name


def test_short_gpu_commands_take_turns_on_the_card(engine):
    out = []
    threads = [threading.Thread(target=lambda: out.append(engine.call("etest.gpu_call", {"seconds": 0.15}))) for _ in range(4)]
    start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    took = time.perf_counter() - start
    spans = sorted((o["start"], o["end"]) for o in out)
    assert len(spans) == 4 and all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False))  # never two at once
    assert took >= 0.6
    start = time.perf_counter()  # commands that need no card still run side by side
    threads = [threading.Thread(target=engine.call, args=("etest.echo", {"delay": 0.15})) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert time.perf_counter() - start < 0.45


# ----------------------------------------------------------------------------- workers
def test_a_worker_that_cannot_be_started_fails_its_job_and_gives_the_lane_back(workspace, monkeypatch, caplog):
    """Found when two engine files disagreed for a few minutes: the job stayed "running" for ever and the lane was lost."""
    real = worker.lane_environment

    def disagrees(kind, threads, gpu=None):
        raise TypeError("lane_environment() got an unexpected keyword argument 'hide_gpus'")

    service = _service(workspace, cpu_lanes=1).start()
    try:
        monkeypatch.setattr(worker, "lane_environment", disagrees)  # before the worker process exists
        first = service.submit("etest.sleep", {"seconds": 0.01, "steps": 1})
        second = service.submit("etest.sleep", {"seconds": 0.01, "steps": 1})
        start = time.perf_counter()
        first, second = service.wait(first.id, 20), service.wait(second.id, 20)
        took = time.perf_counter() - start
        for job in (first, second):
            assert job.state == "failed" and job.error["code"] == "internal_error", job
            incident = job.error["details"]["incident"]
            assert job.error["message"] == f"internal error (incident {incident}); the engine log has the details"
            assert "hide_gpus" not in str(job.error) and job.error["details"]["lane"] == "cpu-0"
            assert any(incident in r.getMessage() and "hide_gpus" in str(r.exc_info[1]) for r in caplog.records)
        assert took < 5.0 and service.status()["lanes"][0]["job"] is None
        monkeypatch.setattr(worker, "lane_environment", real)

        def no_container(self, pid, lane, notes):  # after the worker process exists
            raise RuntimeError("the job object went away")

        monkeypatch.setattr(sched.Scheduler, "_contain", no_container)
        third = service.wait(service.submit("etest.sleep", {"seconds": 30}).id, 20)
        assert third.state == "failed" and third.error["code"] == "internal_error" and "went away" not in str(third.error)
        (pid,) = [row["pid"] for row in service.catalog._read("SELECT pid FROM jobs WHERE id = ?", (third.id,))]
        assert pid and wait_until(lambda: not alive(pid), 10)  # the half-started worker is gone
        monkeypatch.undo()
        assert wait_until(lambda: service.status()["lanes"][0]["job"] is None, 10)
        assert service.wait(service.submit("etest.sleep", {"seconds": 0.01, "steps": 1}).id, 30).state == "succeeded"  # same lane
    finally:
        service.stop(0.2)


def test_the_worker_pid_is_recorded_before_the_worker_is_contained(workspace, monkeypatch):
    """If the engine dies between starting a worker and containing it, the next start finds the pid on the job."""
    seen = {}
    contain = sched.Scheduler._contain

    def watch(self, pid, lane, notes):
        seen["pid"] = pid
        seen["recorded"] = self.catalog.running_jobs()[0]["pid"]  # read while the worker is still suspended
        return contain(self, pid, lane, notes)

    monkeypatch.setattr(sched.Scheduler, "_contain", watch)
    service = _service(workspace, cpu_lanes=1).start()
    try:
        assert service.wait(service.submit("etest.sleep", {"seconds": 0.01, "steps": 1}).id, 30).state == "succeeded"
    finally:
        service.stop(0.2)
    assert seen["pid"] and seen["recorded"] == seen["pid"]


def test_a_stranded_worker_is_removed_by_the_next_start(workspace):
    with Catalog(workspace) as catalog:
        job = catalog.create_job("etest.sleep", {})[0]
        catalog.claim_job(job.id, "cpu-0")
        stranded = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", job.id])  # as the worker is started
        catalog.set_runtime(job.id, pid=stranded.pid)
    try:
        with _service(workspace) as service:
            assert service.recovered["interrupted"] == [job.id]
            assert wait_until(lambda: stranded.poll() is not None, 10) and not alive(stranded.pid)
            assert service.get_job(job.id).state == "interrupted"
    finally:
        stranded.kill()


@pytest.mark.skipif(sys.platform != "win32", reason="lanes are pinned through Windows job objects")
def test_the_lane_registration_of_a_worker_is_released_when_it_exits(workspace):
    from fea.engine import affinity

    service = _service(workspace, cpu_lanes=1, pin=True).start()
    try:
        job = service.submit("etest.sleep", {"seconds": 0.3, "steps": 3})
        wait_for_progress(service, job.id)
        (pid,) = pids_in(service.events(job.id), "pid")
        assert pid in affinity._lane_jobs and "pinned to the lane's cores" in service.events(job.id)[2].message
        assert service.wait(job.id, 30).state == "succeeded"
        assert wait_until(lambda: pid not in affinity._lane_jobs, 10)  # before the fix: kept until a later apply_lane
    finally:
        service.stop(0.2)


def _needs_helper_solvers():
    from fea.core.config import settings

    if not settings().oracle_python.is_file():
        pytest.skip("the environment of the helper-process solvers (MUMPS, CHOLMOD) is not installed")


def test_a_solver_job_ends_its_idle_solver_processes_before_the_worker_exits(engine):
    _needs_helper_solvers()
    done = engine.wait(engine.submit("etest.cpu_solve", {"side": 16, "repeat": 2}).id, 180)
    assert done.state == "succeeded" and done.result["residual"] < 1e-8, done.error
    helpers = done.result["idle_helpers"]
    assert helpers  # the solver kept a process for the next solve ...
    assert wait_until(lambda: not any(alive(p) for p in helpers), 10)  # ... and it is gone with the job
    events = [e.message for e in engine.events(done.id)]
    assert not [m for m in events if "left running" in m], events  # closed in an orderly way, not found and killed


@pytest.mark.parametrize("how", ["kill the worker", "kill the worker, engine without job objects", "cancel", "stop the engine"])
def test_a_solver_job_that_is_killed_leaves_no_solver_process(workspace, how, monkeypatch):
    """A lane worker in the middle of a solve is killed, cancelled or stopped: its solver helper process goes with it."""
    _needs_helper_solvers()
    if "without job objects" in how:  # the engine's fallback: process trees through psutil
        monkeypatch.setitem(sys.modules, "fea.engine.winjob", None)
        monkeypatch.setitem(sys.modules, "fea.engine.affinity", None)
    service = _service(workspace, cpu_lanes=1).start()
    try:
        job = service.submit("etest.cpu_solve", {"side": 44, "repeat": 400})
        assert wait_until(lambda: pids_in(service.events(job.id), "helper"), 120), service.get_job(job.id)
        worker_pid = service.catalog.runtime(job.id)["worker_pid"]
        (launcher,) = pids_in(service.events(job.id), "pid")
        time.sleep(0.5)  # well inside the next solve
        tree = {p.pid for p in psutil.Process(launcher).children(recursive=True)} | {launcher}
        helpers = tree - {launcher, worker_pid}
        assert helpers and all(alive(p) for p in tree)
        start = time.perf_counter()
        assert ("no job object" in service.events(job.id)[2].message) == ("without job objects" in how)
        if how.startswith("kill the worker"):
            psutil.Process(worker_pid).kill()  # the interpreter of the lane worker, as the task manager would
        elif how == "cancel":
            service.cancel(job.id)  # the solve does not listen: the tree is killed after the grace period
        else:
            service.stop(0.2)
        assert wait_until(lambda: not any(alive(p) for p in tree), 20), [p for p in tree if alive(p)]
        gone = time.perf_counter() - start
        if how == "stop the engine":
            service = _service(workspace, cpu_lanes=1).start()
        done = service.wait(job.id, 30)
        expected = {"kill": ("failed", "worker_died"), "cancel": ("cancelled", None), "stop": ("interrupted", "interrupted")}
        assert (done.state, (done.error or {}).get("code")) == expected[how.split()[0]]
        print(f"\n{how}: {len(helpers)} solver helper process(es) and the worker gone {gone:.2f} s later")
        assert wait_until(lambda: service.status()["lanes"][0]["job"] is None, 10)  # the lane is free again
    finally:
        service.stop(0.2)


def test_an_engine_that_stops_closes_the_idle_solvers_of_its_own_process(workspace, monkeypatch):
    from fea.engine.local import LocalEngine, close_pooled_solvers

    calls = []
    monkeypatch.setitem(sys.modules, "fea.solvers.api", types.SimpleNamespace(close_pooled_solvers=lambda: calls.append("closed")))
    service = _service(workspace).start()
    service.stop()
    assert calls == ["closed"]
    LocalEngine(workspace).close()
    assert calls == ["closed", "closed"]

    def broken():
        raise RuntimeError("the pool is stuck")

    monkeypatch.setitem(sys.modules, "fea.solvers.api", types.SimpleNamespace(close_pooled_solvers=broken))
    close_pooled_solvers()  # logged, never raised: the processes end with this one anyway
    monkeypatch.delitem(sys.modules, "fea.solvers.api")
    close_pooled_solvers()
    assert "fea.solvers.api" not in sys.modules  # nothing is loaded just to be closed


def test_idle_solvers_are_closed_after_a_quiet_time_and_never_under_a_running_command(monkeypatch):
    from fea.engine.local import IDLE_SOLVERS_THREAD, IdleSolvers

    earlier = set(threading.enumerate())  # an engine of a test before this one may still be watching its own solvers

    def watchers():
        return [t for t in threading.enumerate() if t.name == IDLE_SOLVERS_THREAD and t not in earlier]

    idle, closed = IdleSolvers(seconds=0.3), []
    monkeypatch.delitem(sys.modules, "fea.solvers.api", raising=False)
    with idle.command():
        pass
    assert not watchers()  # a process that never loaded the solvers watches nothing
    monkeypatch.setitem(sys.modules, "fea.solvers.api", types.SimpleNamespace(close_pooled_solvers=lambda: closed.append(time.perf_counter())))
    with idle.command():
        with idle.command():
            pass  # one command ended, another still runs
        time.sleep(1.0)  # more than three quiet times
        assert closed == [] and len(watchers()) == 1
    ended = time.perf_counter()
    assert wait_until(lambda: closed, 5)
    assert 0.3 <= closed[0] - ended < 1.0, closed[0] - ended  # 0.3 s after the last command ended
    with idle.command():  # a command that starts within the quiet time stops the clock
        pass
    time.sleep(0.15)
    with idle.command():
        time.sleep(0.4)
    assert len(closed) == 1
    assert wait_until(lambda: len(closed) == 2 and idle.closed == 2 and not watchers(), 5)  # and the watch ends


def test_a_long_lived_engine_gives_the_idle_solver_processes_back(workspace, monkeypatch):
    """The in-process engine after a solver job: the solver process kept for reuse ends after the quiet time."""
    _needs_helper_solvers()
    from fea.engine import local
    from fea.engine.local import LocalEngine

    def children():
        return {p.pid for p in psutil.Process().children(recursive=True)}

    monkeypatch.setattr(local.IDLE_SOLVERS, "seconds", 1.0)
    with LocalEngine(workspace) as engine:
        before = children()
        first = engine.wait(engine.submit("etest.cpu_solve", {"side": 12}).id, 120)
        assert first.state == "succeeded", first.error
        helpers = children() - before
        assert helpers and all(alive(p) for p in helpers)  # kept for the next solve
        assert engine.wait(engine.submit("etest.cpu_solve", {"side": 12}).id, 120).state == "succeeded"
        assert children() - before == helpers  # ... which used the same solver process
        ended = time.perf_counter()
        assert wait_until(lambda: not any(alive(p) for p in helpers), 15)
        print(f"\n{len(helpers)} idle solver process(es) ended {time.perf_counter() - ended:.2f} s after the last job (quiet time 1.0 s)")
        assert engine.wait(engine.submit("etest.cpu_solve", {"side": 12}).id, 120).state == "succeeded"  # a new one starts


def test_the_gpu_warm_up_runs_beside_the_start_up_and_the_command_waits_for_it(monkeypatch):
    calls = []

    def warm_up():
        calls.append(threading.current_thread().name)
        time.sleep(0.3)

    monkeypatch.setitem(sys.modules, "fea.solvers.gpu", types.SimpleNamespace(warm_up=warm_up))
    start = time.perf_counter()
    warm = worker.GpuWarmUp()
    assert time.perf_counter() - start < 0.1 and not warm.done  # started, not waited for
    assert warm.wait() is True and warm.done and calls == ["fea-gpu-warm-up"]
    assert 0.2 < warm.seconds < 1.0 and 0.1 < warm.waited < 1.0 and warm.error is None
    assert warm.wait() is True and warm.waited < 1.0  # asking again costs nothing

    def stop_asked():
        raise FeaError("cancelled", code="cancelled")

    cancelled = worker.GpuWarmUp()
    with pytest.raises(FeaError):
        cancelled.wait(stop_asked)  # a cancel request ends the wait
    cancelled.wait()

    def broken():
        raise RuntimeError("no such card")

    monkeypatch.setitem(sys.modules, "fea.solvers.gpu", types.SimpleNamespace(warm_up=broken))
    failed = worker.GpuWarmUp()
    assert failed.wait() is True and failed.error == "RuntimeError: no such card"  # logged; the job runs
    monkeypatch.setitem(sys.modules, "fea.solvers.gpu", types.SimpleNamespace(warm_up=lambda: time.sleep(0.6)))
    slow = worker.GpuWarmUp()
    assert slow.wait(timeout=0.1) is False and not slow.done  # a warm-up that hangs does not hold the job for ever
    assert slow.wait() is True


def test_only_gpu_lane_workers_are_asked_to_warm_up(workspace, monkeypatch):
    seen = []
    popen = subprocess.Popen

    class Watch(popen):
        def __init__(self, cmd, *args, **kwargs):
            seen.append(list(cmd))
            super().__init__([part for part in cmd if part != "--gpu-warm-up"], *args, **kwargs)  # no card is touched here

    monkeypatch.setattr(sched.subprocess, "Popen", Watch)
    assert worker.GPU_WARM_UP is False  # off unless asked for (see worker.GpuWarmUp for the measurements)
    for asked, expected in ((None, False), (True, True)):
        seen.clear()
        catalog = Catalog(workspace)
        scheduler = sched.Scheduler(catalog, make_lanes(1, 1, gpus=[1], pin=False), gpu_warm_up=asked)
        assert scheduler.gpu_warm_up is expected
        scheduler.start()
        try:
            jobs = [
                catalog.create_job("etest.env", {}, lane_kind="cpu")[0],
                catalog.create_job("etest.gpu_env", {}, lane_kind="gpu")[0],
                catalog.create_job("etest.gpu_env", {}, lane_kind="gpu", exclusive=True)[0],
            ]
            scheduler.notify()
            assert wait_until(lambda jobs=jobs, catalog=catalog: all(catalog.get_job(j.id).done for j in jobs), 60)
            assert [catalog.get_job(j.id).state for j in jobs] == ["succeeded"] * 3
        finally:
            scheduler.stop(0.2)
            catalog.close()
        flags = {cmd[cmd.index("--lane") + 1]: "--gpu-warm-up" in cmd for cmd in seen if "fea.engine.worker" in cmd}
        assert flags == {"cpu-0": False, "gpu-1": expected, "all": expected}


@pytest.mark.gpu
def test_a_gpu_lane_worker_can_warm_the_gpu_solver_up_before_its_command(workspace):
    """Real card, real solver: a job that solves with cuDSS at once, with the warm-up and without it; times printed."""
    from fea.core.config import settings

    card = settings().gpu_device
    if card is None:
        pytest.skip("GPU use is switched off on this machine")
    rows = {}
    for warm in (False, True, False, True):
        service = _service(workspace, cpu_lanes=1, gpus=[card], gpu_warm_up=warm).start()
        try:
            start = time.perf_counter()
            done = service.wait(service.submit("etest.gpu_solve", {}).id, timeout=300)
            took = time.perf_counter() - start
        finally:
            service.stop(0.2)
        assert done.state == "succeeded" and done.result["residual"] < 1e-8, done.error or done.result
        log = (workspace.run_dir(done.id) / "worker.log").read_text(encoding="utf-8")
        found = re.search(r"GPU solver warm-up: ([\d.]+) s in the background, the command waited ([\d.]+) s", log)
        assert bool(found) is warm, log[-2000:]
        rows.setdefault(warm, []).append((took, done.result["first_solve"], done.result["second_solve"],
                                          *(float(x) for x in (found.groups() if found else ()))))
    print(f"\ncuDSS job, {done.result['unknowns']} unknowns, card {card} (job seconds, first solve, second solve[, warm-up, waited]):")
    for warm, runs in rows.items():
        for run in runs:
            print(f"  warm-up {'on ' if warm else 'off'}: " + ", ".join(f"{value:.2f}" for value in run))
    assert all(run[4] <= run[3] + 0.5 for run in rows[True])  # the command waited no longer than the warm-up took
    assert min(run[1] for run in rows[True]) < min(run[1] for run in rows[False])  # the first solve is the faster for it
