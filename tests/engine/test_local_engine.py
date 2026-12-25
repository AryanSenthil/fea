"""The in-process engine with thread jobs: what a caller may rely on when several threads use it at once.

The first block holds one test per finding of the independent review of the contracts
(findings 2 and 6 to 12; the review itself is not in the repository); each failed before the fix. The rest covers the seam additions: events after a
sequence number, a blocking wait for events, idempotency keys, lifecycle, outputs through the output model.
"""

import json
import sys
import threading
import time

import pytest
from pydantic import BaseModel, Field

from fea.core.errors import FeaError, InputError, NotFoundError, UnitError
from fea.core.units import Length
from fea.core.workspace import Workspace
from fea.engine import api, registry
from fea.engine.api import TERMINAL_STATES, Engine
from fea.engine.local import LocalEngine, gpu_turn, to_jsonable
from fea.engine.registry import command

GATES: dict[str, threading.Event] = {}


class BlockIn(BaseModel):
    gate: str = "default"
    load: float = 0.0


@command("ltest.block", summary="Wait for a gate, then return the load", input=BlockIn, long_running=True)
def _block(ctx, args):
    ctx.progress(0.0, "waiting")
    GATES.setdefault(args.gate, threading.Event()).wait(30)
    return {"load": args.load}


class QuickIn(BaseModel):
    value: int = 0
    steps: int = 2


class QuickOut(BaseModel):
    value: int


@command("ltest.quick", summary="Report a little progress and return the value", input=QuickIn, output=QuickOut, long_running=True)
def _quick(ctx, args):
    for i in range(args.steps):
        ctx.check_cancelled()
        ctx.progress((i + 1) / args.steps, f"step {i + 1}")
    return QuickOut(value=args.value)


class Empty(BaseModel):
    pass


@command("ltest.exit", summary="Leave through SystemExit", input=Empty, long_running=True)
def _exit(ctx, args):
    sys.exit(2)


class AliasIn(BaseModel):
    body_id: int = Field(alias="body")


class AliasOut(BaseModel):
    body_id: int = Field(alias="body")
    wall_thickness: float = Field(1.0, alias="wallThickness")


@command("ltest.alias", summary="An input and an output that use aliases", input=AliasIn, output=AliasOut)
def _alias(ctx, args):
    return {"body": args.body_id, "wallThickness": 2.5}  # a plain dict: the engine puts it through the output model


@command("ltest.numpy", summary="Return NumPy values", input=Empty)
def _numpy(ctx, args):
    import numpy as np

    return {"values": np.array([1, 2]), "n": np.int64(42), "where": ctx.workspace.root}


@command("ltest.numpy_error", summary="Fail with NumPy values in the details", input=Empty, long_running=True)
def _numpy_error(ctx, args):
    import numpy as np

    raise InputError("bad element", details={"element": np.int64(42), "at": np.array([0.5, 1.5])})


class DeafIn(BaseModel):
    seconds: float = 0.3


@command("ltest.deaf", summary="Sleep without checking for cancel", input=DeafIn, long_running=True)
def _deaf(ctx, args):
    ctx.progress(None, "not listening")
    time.sleep(args.seconds)
    return {"slept": args.seconds}


class PlateIn(BaseModel):
    thickness: Length
    layers: int = Field(1, ge=1, description="How many layers the plate has.")


@command("ltest.plate", summary="Take a quantity", input=PlateIn)
def _plate(ctx, args):
    return {"thickness": args.thickness}


@command("ltest.wrong_output", summary="Return something that is not the declared output", input=Empty, output=QuickOut)
def _wrong_output(ctx, args):
    return {"valu": 1}


GPU_USERS = {"now": 0, "most": 0, "runs": 0}
GPU_USERS_LOCK = threading.Lock()


class GpuIn(BaseModel):
    seconds: float = 0.02
    on_gpu: bool = True


def _use_the_card(seconds):
    with GPU_USERS_LOCK:
        GPU_USERS["now"] += 1
        GPU_USERS["runs"] += 1
        GPU_USERS["most"] = max(GPU_USERS["most"], GPU_USERS["now"])
    time.sleep(seconds)
    with GPU_USERS_LOCK:
        GPU_USERS["now"] -= 1


@command("ltest.gpu", summary="Count how many commands use the card at once", input=GpuIn, long_running=True,
         gpu_for=lambda args: args.on_gpu)
def _gpu(ctx, args):
    ctx.check_cancelled()
    _use_the_card(args.seconds)
    return {"ok": True}


@command("ltest.gpu_call", summary="A short command on the card that calls another", input=GpuIn, gpu=True)
def _gpu_call(ctx, args):
    _use_the_card(args.seconds)
    return {"ok": True}


@pytest.fixture(scope="module", autouse=True)
def _forget_the_test_commands():
    """Other test folders compare what is registered with what the command modules declare."""
    yield
    for name in [name for name in registry.REGISTRY if name.startswith("ltest.")]:
        del registry.REGISTRY[name]


@pytest.fixture
def engine(tmp_path):
    eng = LocalEngine(Workspace(tmp_path / "ws"), max_workers=1)
    yield eng
    for gate in GATES.values():
        gate.set()
    eng.close()
    GATES.clear()


def _open(gate="default"):
    GATES.setdefault(gate, threading.Event()).set()


def _busy(engine, gate="default"):
    """Occupy the engine's only worker thread until the gate opens."""
    job = engine.submit("ltest.block", {"gate": gate})
    deadline = time.monotonic() + 10
    while engine.get_job(job.id).state != "running" and time.monotonic() < deadline:
        time.sleep(0.005)
    assert engine.get_job(job.id).state == "running"
    return job


# ----------------------------------------------------------------------------- review findings
def test_review_2_a_returned_record_cannot_change_the_job(engine):
    _busy(engine)
    queued = engine.submit("ltest.block", {"gate": "second", "load": 1000})
    queued.args["load"] = 10  # the caller's copy
    engine.get_job(queued.id).args["load"] = 20
    engine.list_jobs()[0].args["load"] = 30
    events = engine.events(queued.id)
    events[0].message = "tampered"
    _open(), _open("second")
    done = engine.wait(queued.id, timeout=10)
    assert done.state == "succeeded" and done.result == {"load": 1000} and done.args["load"] == 1000
    assert engine.events(queued.id)[0].message == "queued"
    done.result["load"] = 1
    assert engine.get_job(queued.id).result == {"load": 1000}


def test_review_6_a_reader_never_sees_a_half_updated_job(tmp_path):
    engine = LocalEngine(Workspace(tmp_path / "ws"), max_workers=4)
    problems: list[str] = []
    stop = threading.Event()
    ids: list[str] = []

    def read():
        while not stop.is_set():
            try:
                for job in engine.list_jobs(limit=1000):
                    full = engine.get_job(job.id, with_events=True)
                    last_state = next(e.message for e in reversed(full.events) if e.kind == "state")
                    if last_state != full.state:
                        problems.append(f"{full.id}: state {full.state} but last state event {last_state}")
                    if full.state == "succeeded" and full.result is None:
                        problems.append(f"{full.id}: succeeded without a result")
                    if [e.seq for e in full.events] != list(range(1, len(full.events) + 1)):
                        problems.append(f"{full.id}: event numbers {[e.seq for e in full.events]}")
            except Exception as exc:  # noqa: BLE001 - the finding: "dictionary changed size during iteration"
                problems.append(f"{type(exc).__name__}: {exc}")

    readers = [threading.Thread(target=read, daemon=True) for _ in range(3)]
    for t in readers:
        t.start()
    try:
        for i in range(300):
            ids.append(engine.submit("ltest.quick", {"value": i}).id)
        for job_id in ids:
            assert engine.wait(job_id, timeout=30).state == "succeeded"
    finally:
        stop.set()
        for t in readers:
            t.join()
        engine.close()
    assert problems == [], problems[:5]


def test_review_7_close_leaves_no_job_queued_and_no_waiter_stuck(engine):
    running = _busy(engine)
    queued = engine.submit("ltest.quick", {"value": 1}, idempotency_key="q")
    got: list[str] = []
    waiter = threading.Thread(target=lambda: got.append(engine.wait(queued.id).state), daemon=True)  # no timeout
    waiter.start()
    engine.close()
    waiter.join(5)
    assert not waiter.is_alive() and got == ["interrupted"]
    job = engine.get_job(queued.id, with_events=True)
    assert job.error["code"] == "interrupted" and job.events[-1].message == "interrupted" and job.started is None
    _open()
    assert engine.wait(running.id, timeout=10).state in ("succeeded", "interrupted")  # it was running: it may finish
    before = len(engine.list_jobs(limit=1000))
    with pytest.raises(FeaError) as refused:
        engine.submit("ltest.quick", {}, idempotency_key="after close")
    assert refused.value.code == "engine_not_running"
    assert len(engine.list_jobs(limit=1000)) == before  # no phantom job, and the key is free
    engine.close()  # twice is harmless


def test_review_8_a_queued_job_is_cancelled_at_once_and_never_starts(engine):
    _busy(engine)
    queued = engine.submit("ltest.block", {"gate": "never"})
    assert engine.cancel(queued.id).state == "cancelled"  # at once, as the engine service does
    _open()
    time.sleep(0.2)
    job = engine.get_job(queued.id, with_events=True)
    assert job.state == "cancelled" and job.started is None
    assert [e.message for e in job.events if e.kind == "state"] == ["queued", "cancelled"]
    assert "never" not in GATES  # the handler did not run


def test_review_8_cancel_of_a_thread_job_is_cooperative(tmp_path):
    """Threads cannot be killed: a command that never checks for cancel finishes, and its result is kept."""
    engine = LocalEngine(Workspace(tmp_path / "ws"))
    try:
        deaf = engine.submit("ltest.deaf", {"seconds": 0.3})
        while not engine.events(deaf.id, after=1):
            time.sleep(0.005)
        assert engine.cancel(deaf.id).state == "running"
        assert engine.wait(deaf.id, timeout=10).state == "succeeded"
        polite = engine.submit("ltest.block", {"gate": "polite"})
        engine.cancel(polite.id)
        _open("polite")
        assert engine.wait(polite.id, timeout=10).state in ("cancelled", "succeeded")
    finally:
        engine.close()


def test_review_9_a_command_that_exits_still_ends_its_job(engine, caplog):
    job = engine.submit("ltest.exit", {})
    done = engine.wait(job.id, timeout=10)
    assert done.state == "failed" and done.error["code"] == "internal_error"
    assert engine.events(job.id)[-1].message == "failed"
    # An unexpected failure is recorded as an incident; what was raised is in the engine log under the incident's id.
    incident = done.error["details"]["incident"]
    assert done.error["message"] == f"internal error (incident {incident}); the engine log has the details"
    assert "SystemExit" not in str(done.error) and "report the incident id" in done.error["hint"]
    (record,) = [r for r in caplog.records if incident in r.getMessage()]
    assert record.exc_info[0] is SystemExit and job.id in record.getMessage() and "ltest.exit" in record.getMessage()
    assert engine.wait(engine.submit("ltest.quick", {"value": 3}).id, timeout=10).result == {"value": 3}  # still serving


def test_review_10_an_empty_idempotency_key_is_refused(engine):
    for key in ("", "   "):
        with pytest.raises(InputError):
            engine.submit("ltest.quick", {}, idempotency_key=key)
    assert engine.list_jobs() == []


def test_review_11_the_validated_arguments_are_the_ones_that_run(engine):
    job = engine.submit("ltest.alias", {"body": 5})
    done = engine.wait(job.id, timeout=10)
    assert done.state == "succeeded", done.error
    assert done.args == {"body": 5}  # stored the way a client writes them
    assert done.result == {"body": 5, "wallThickness": 2.5}  # and results by alias, through the output model


def test_review_12_results_and_errors_are_json(engine):
    done = engine.wait(engine.submit("ltest.numpy", {}).id, timeout=10)
    assert json.loads(json.dumps(done.result)) == {"values": [1, 2], "n": 42, "where": str(engine.workspace.root)}
    failed = engine.wait(engine.submit("ltest.numpy_error", {}).id, timeout=10)
    assert failed.state == "failed"
    assert json.loads(json.dumps(failed.error))["details"] == {"element": 42, "at": [0.5, 1.5]}
    assert to_jsonable({"a": (1, 2)}) == {"a": [1, 2]} and to_jsonable(QuickOut(value=2)) == {"value": 2}


# ----------------------------------------------------------------------------- the seam additions
def test_events_after_a_sequence_number_and_a_blocking_wait(engine):
    job = _busy(engine)
    seen = engine.events(job.id)
    assert [e.message for e in seen] == ["queued", "running", "waiting"]
    last = seen[-1].seq
    assert engine.events(job.id, after=last) == []
    start = time.perf_counter()
    assert engine.wait_events(job.id, after=last, timeout=0.2) == []  # nothing new: it blocks for the timeout
    assert 0.15 < time.perf_counter() - start < 2.0
    threading.Timer(0.2, _open).start()
    start = time.perf_counter()
    new = engine.wait_events(job.id, after=last, timeout=10)  # wakes when the job writes its next event
    assert 0.1 < time.perf_counter() - start < 5.0
    assert new and new[0].seq == last + 1
    engine.wait(job.id, timeout=10)
    rest = engine.events(job.id, after=last)
    assert rest[-1].kind == "state" and rest[-1].message == "succeeded" and api.is_final(rest[-1])
    assert engine.wait_events(job.id, after=rest[-1].seq, timeout=5) == []  # finished: returns at once
    assert api.wait_events(engine, job.id, after=last, timeout=1) == rest  # the helper every interface can use
    with pytest.raises(NotFoundError):
        engine.wait_events("job_nope", timeout=0.1)


def test_the_wait_helper_works_for_an_engine_without_wait_events(engine):
    class Plain:  # an engine (for example a remote client) that has only the required methods
        def __init__(self, inner):
            self.inner, self.workspace = inner, inner.workspace

        def events(self, job_id, after=0):
            return self.inner.events(job_id, after)

        def get_job(self, job_id, *, with_events=False):
            return self.inner.get_job(job_id, with_events=with_events)

    job = _busy(engine)
    plain = Plain(engine)
    assert api.wait_events(plain, job.id, after=3, timeout=0.2) == []
    threading.Timer(0.2, _open).start()
    new = api.wait_events(plain, job.id, after=3, timeout=10)
    assert new and new[0].seq == 4
    engine.wait(job.id, 10)
    assert api.wait_events(plain, job.id, after=99, timeout=5) == []  # finished: no waiting


def test_the_same_idempotency_key_gives_the_same_job_from_any_thread(tmp_path):
    engine = LocalEngine(Workspace(tmp_path / "ws"), max_workers=4)
    try:
        ids: list[str] = []
        start = threading.Barrier(16)

        def go():
            start.wait()
            ids.append(engine.submit("ltest.quick", {"value": 7}, idempotency_key="one").id)

        threads = [threading.Thread(target=go) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(set(ids)) == 1 and len(engine.list_jobs()) == 1
        assert engine.submit("ltest.quick", {"value": 99}, idempotency_key="one").args["value"] == 7  # the first submission stands
        with pytest.raises(InputError) as refused:  # the key belongs to another command: a client mistake
            engine.submit("ltest.block", {}, idempotency_key="one")
        assert refused.value.code == "idempotency_key_reused"
    finally:
        engine.close()


def test_job_ids_cannot_be_guessed(engine):
    ids = [engine.submit("ltest.quick", {}).id for _ in range(50)]
    assert len(set(ids)) == 50
    for job_id in ids:
        prefix, _, token = job_id.partition("_")
        assert prefix == "job" and len(token) == 32 and int(token, 16) >= 0  # 128 random bits
        assert len(job_id) <= 128


def test_engine_methods_are_safe_to_call_from_many_threads(tmp_path):
    """The stated guarantee: every ``Engine`` method may be called from any thread at any time."""
    engine = LocalEngine(Workspace(tmp_path / "ws"), max_workers=4)
    errors: list[str] = []
    made: list[str] = []
    lock = threading.Lock()

    def client(n):
        try:
            for i in range(25):
                job = engine.submit("ltest.quick", {"value": n * 100 + i, "steps": 3}, idempotency_key=f"{n}-{i // 2}")
                with lock:
                    made.append(job.id)
                engine.get_job(job.id, with_events=True)
                engine.list_jobs(limit=5)
                engine.events(job.id, after=1)
                engine.wait_events(job.id, after=0, timeout=0.01)
                if i % 5 == 0:
                    engine.cancel(job.id)
                assert engine.call("ltest.alias", {"body": n}).body_id == n
                assert engine.wait(job.id, timeout=30).done
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=client, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    try:
        assert errors == []
        assert len(set(made)) == 8 * 13  # 25 submissions per client share 13 keys
        for job_id in set(made):
            job = engine.get_job(job_id, with_events=True)
            assert job.state in TERMINAL_STATES
            assert [e.seq for e in job.events] == list(range(1, len(job.events) + 1))
            states = [e.message for e in job.events if e.kind == "state"]
            assert job.events[-1].kind == "state" and states[-1] == job.state and states.count(job.state) == 1
            assert (job.result == {"value": job.args["value"]}) == (job.state == "succeeded")
    finally:
        engine.close()


def test_start_close_and_the_context_manager(tmp_path):
    engine = LocalEngine(Workspace(tmp_path / "ws"))
    assert isinstance(engine, Engine) and isinstance(engine, api.EngineLifecycle)
    assert engine.start() is engine and api.start_engine(engine) is engine
    with LocalEngine(Workspace(tmp_path / "other")) as other:
        assert other.call("ltest.quick", {"value": 4}).value == 4
    with pytest.raises(FeaError):
        other.submit("ltest.quick", {})
    api.close_engine(engine)
    api.close_engine(object())  # an engine without close(): nothing to do
    assert api.start_engine("no start method") == "no start method"


def test_wrong_arguments_become_one_input_error(engine):
    with pytest.raises(InputError) as bad:
        engine.submit("ltest.plate", {"thickness": "2 bananas", "layers": 0})
    err = bad.value
    assert isinstance(err, UnitError) and err.code == "unit_error"
    assert err.message == "thickness: unknown unit in '2 bananas'; layers: Input should be greater than or equal to 1"
    assert err.hint == "'thickness' takes a number in m, or text with units: write it like '2 mm'"
    first, second = err.details["errors"]
    assert first == {
        "field": "thickness", "loc": ["thickness"], "message": "unknown unit in '2 bananas'", "type": "unit_error",
        "description": "A number in m, or text with units such as '2 mm'.", "input": "2 bananas",
    }
    assert second["field"] == "layers" and second["description"] == "How many layers the plate has." and second["input"] == 0
    assert json.loads(json.dumps(err.to_dict()))["details"] == err.details
    with pytest.raises(InputError) as plain:
        engine.call("ltest.plate", {"layers": "many"})
    assert plain.value.code == "invalid_input" and not isinstance(plain.value, UnitError)
    assert [e["field"] for e in plain.value.details["errors"]] == ["thickness", "layers"]
    assert plain.value.hint == "'thickness' takes: A number in m, or text with units such as '2 mm'."
    assert engine.list_jobs() == []  # nothing was queued


def test_outputs_go_through_the_output_model(engine):
    out = engine.call("ltest.alias", {"body": 3})
    assert isinstance(out, AliasOut) and out.body_id == 3 and out.wall_thickness == 2.5
    with pytest.raises(FeaError) as wrong:
        engine.call("ltest.wrong_output", {})
    assert wrong.value.code == "internal_error" and "output" in wrong.value.message
    failed = engine.wait(engine.submit("ltest.wrong_output", {}).id, timeout=10)
    assert failed.state == "failed" and failed.error["code"] == "internal_error"


# ----------------------------------------------------------------------------- one command at a time on a card
def test_one_gpu_command_at_a_time_and_cpu_jobs_do_not_wait_for_it(tmp_path):
    GPU_USERS.update(now=0, most=0, runs=0)
    engine = LocalEngine(Workspace(tmp_path / "ws"), max_workers=8)
    try:
        jobs = [engine.submit("ltest.gpu", {"seconds": 0.03}) for _ in range(8)]
        callers = [threading.Thread(target=engine.call, args=("ltest.gpu_call", {"seconds": 0.02})) for _ in range(4)]
        for t in callers:
            t.start()
        for t in callers:
            t.join()
        assert all(engine.wait(job.id, timeout=30).state == "succeeded" for job in jobs)
        assert GPU_USERS["runs"] == 12 and GPU_USERS["most"] == 1  # without the turn: up to 12 at once

        GPU_USERS.update(now=0, most=0, runs=0)
        cpu = [engine.submit("ltest.gpu", {"seconds": 0.05, "on_gpu": False}) for _ in range(6)]  # routed per job
        assert all(engine.wait(job.id, timeout=30).state == "succeeded" for job in cpu)
        assert GPU_USERS["most"] > 1  # jobs that do not need the card run side by side
    finally:
        engine.close()


def test_a_job_waiting_for_the_card_is_queued_and_can_be_cancelled(tmp_path):
    engine = LocalEngine(Workspace(tmp_path / "ws"), max_workers=4)
    turn = gpu_turn()
    assert gpu_turn() is turn and gpu_turn(7) is not turn and gpu_turn(7) is gpu_turn(7)
    held, release = threading.Event(), threading.Event()

    def hold():  # another user of the card, on a thread of its own
        with turn:
            held.set()
            release.wait(30)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert held.wait(10)
    try:
        waiting = engine.submit("ltest.gpu", {})
        other = engine.submit("ltest.gpu", {})
        time.sleep(0.3)
        assert engine.get_job(waiting.id).state == "queued"  # it has a thread, but not the card
        assert engine.cancel(waiting.id).state == "cancelled"
        release.set()
        assert engine.wait(other.id, timeout=30).state == "succeeded"
        job = engine.get_job(waiting.id, with_events=True)
        assert job.state == "cancelled" and job.started is None
        assert [e.message for e in job.events] == ["queued", "cancelled"]
    finally:
        release.set()
        holder.join(10)
        engine.close()
