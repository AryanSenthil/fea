"""A small in-process engine: jobs run in threads, nothing is persisted.

It implements the ``Engine`` seam so the interfaces can be built and tested without the real
service, and it backs ``fea --local``. The real service (processes, lanes, durable jobs) lives in
``fea.engine.service``.

What it promises:

- Every method may be called from any thread. One lock guards all jobs; a state change, the fields that
  go with it and its state event are written together, so a reader never sees half of one.
- Records and events handed out are copies. The arguments a job runs with are the validated ones, kept
  apart from anything a caller holds.
- A job reaches exactly one terminal state, and that state's event is the last event of the job.
- Cancel is cooperative. A queued job is cancelled at once. A running one is told, and stops at its next
  ``ctx.check_cancelled()``; a thread cannot be killed, so a command that never checks runs to its end
  and its result is kept. Use the engine service when a job must be stoppable.
- ``close()`` leaves no job queued: jobs that had not started become ``interrupted``, running ones are
  asked to stop.
- One command at a time uses a GPU card. A job or call that needs a GPU (``spec.needs_gpu(args)``) takes the
  card's turn first (``gpu_turn``) and stays ``queued`` while it waits: Warp cannot capture a graph on one card
  from several threads at once.

Lanes, pinning, time and memory limits and exclusive jobs belong to the engine service; here every job shares one
thread pool. A graphics card that is lost under a command stays lost for this process: the job ends with ``gpu_lost``
and is not run again.
"""

from __future__ import annotations

import logging
import math
import os
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from fea.core.errors import FeaError, InputError, JobCancelled, NotFoundError, NotSupportedError
from fea.core.workspace import Workspace
from fea.engine.api import JobEvent, JobRecord, JobState, check_idempotency_key, new_job_id
from fea.engine.registry import (
    LocalContext,
    check_output,
    error_json,
    get_command,
    result_json,
    to_json,
    validate_args,
)

log = logging.getLogger(__name__)

#: Events kept per job. A command that reports more keeps its latest progress on the job, without an event each.
MAX_EVENTS_PER_JOB = 10_000
#: Longest event or error message kept (characters).
MESSAGE_MAX_CHARS = 2000
#: A job that waits for its turn on the GPU looks this often whether it was cancelled meanwhile (seconds).
GPU_TURN_POLL_SECONDS = 0.05
#: Seconds without a running command after which this process ends the idle solver processes it kept (a
#: suggestion: long enough that a study's next solve reuses them, short enough that an idle server gives the
#: memory back). A job's own worker process does not wait: it closes them before it exits.
POOLED_SOLVER_IDLE_SECONDS = 300.0
#: Name of the thread that waits for that quiet time.
IDLE_SOLVERS_THREAD = "fea-idle-solvers"

_GPU_TURNS: dict[int | None, threading.RLock] = {}
_GPU_TURNS_GUARD = threading.Lock()


def gpu_turn(card: int | None = None) -> threading.RLock:
    """The lock a thread holds while its command uses a GPU card; one per card for the whole process.

    ``card`` is a CUDA index; None means the configured card (``settings().gpu_device``). The lock is re-entrant,
    so a command that calls another GPU command on the same thread does not wait for itself.
    """
    if card is None:
        from fea.core.config import settings

        card = settings().gpu_device
    with _GPU_TURNS_GUARD:
        return _GPU_TURNS.setdefault(card, threading.RLock())


@contextmanager
def lost_gpu_named() -> Iterator[None]:
    """Turn an error that means the graphics card was lost into ``gpu_lost``, for commands that run in this process."""
    from fea.engine.gpu_loss import lost_gpu_error

    try:
        yield
    except Exception as exc:
        lost = lost_gpu_error(exc, in_process=True)
        if lost is None:
            raise
        raise lost from exc


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def to_jsonable(value: Any) -> Any:
    """Turn a command output into JSON-safe data (models by alias, NumPy values as numbers and lists)."""
    return to_json(value)


def _interrupted(message: str) -> dict[str, Any]:
    return {"code": "interrupted", "message": message, "hint": "submit the job again"}


class _JobContext:
    def __init__(self, engine: LocalEngine, job_id: str, cancel: threading.Event):
        self.workspace = engine.workspace
        self.job_id = job_id
        self._engine = engine
        self._cancel = cancel

    def progress(self, fraction: float | None, message: str = "") -> None:
        self._engine._progress(self.job_id, fraction, message)

    def check_cancelled(self) -> None:
        if self._cancel.is_set():
            raise JobCancelled("the job was cancelled")


def close_pooled_solvers() -> None:
    """End the idle solver worker processes this process keeps for reuse (``fea.solvers.api``), if it has any.

    One idle MUMPS and one idle CHOLMOD worker may stay after a solve (56 to 80 MB each). An engine closes them
    when it stops, a job's worker process before it exits, and ``IDLE_SOLVERS`` after a quiet time in a process
    that runs commands itself. A solver that is in use is not touched.
    """
    solvers = sys.modules.get("fea.solvers.api")  # not imported here: then this process never pooled a solver
    if solvers is None:
        return
    try:
        solvers.close_pooled_solvers()
    except Exception:  # noqa: BLE001 - housekeeping; the processes also end with this one
        log.exception("the pooled solver processes could not be closed")


class IdleSolvers:
    """Ends the idle solver worker processes of this process once no command has run in it for ``seconds``.

    Commands run inside ``with IDLE_SOLVERS.command():``. When the last one ends the clock starts; when it runs
    out with no command running, ``close_pooled_solvers()`` is called. A command that starts meanwhile stops the
    clock. Nothing is watched, and no thread exists, in a process that never loaded ``fea.solvers.api``.
    """

    def __init__(self, seconds: float | None = None) -> None:
        self.seconds = POOLED_SOLVER_IDLE_SECONDS if seconds is None else float(seconds)
        self.closed = 0  # times the quiet time ran out and the solvers were closed
        self._wake = threading.Condition()
        self._running = 0
        self._deadline = 0.0
        self._thread: threading.Thread | None = None

    @contextmanager
    def command(self) -> Iterator[None]:
        with self._wake:
            self._running += 1
        try:
            yield
        finally:
            with self._wake:
                self._running -= 1
                self._deadline = time.monotonic() + self.seconds
                if self._thread is None and "fea.solvers.api" in sys.modules:
                    self._thread = threading.Thread(target=self._watch, name=IDLE_SOLVERS_THREAD, daemon=True)
                    self._thread.start()
                self._wake.notify_all()

    def _watch(self) -> None:
        with self._wake:
            while True:
                left = self._deadline - time.monotonic()
                if self._running:
                    self._wake.wait()  # the end of that command wakes this
                elif left > 0:
                    self._wake.wait(left)
                else:
                    self._thread = None  # the next command that ends starts a new watch
                    break
        close_pooled_solvers()
        with self._wake:
            self.closed += 1
            self._wake.notify_all()


#: The watch over this process's idle solver processes, shared by every engine in the process.
IDLE_SOLVERS = IdleSolvers()


class LocalEngine:
    """The ``Engine`` seam in one process: thread jobs, in-memory records. Safe to use from many threads."""

    def __init__(self, workspace: Workspace, max_workers: int = 2):
        from fea.engine.worker import WAIT_ENV

        for name, value in WAIT_ENV.items():  # waiting solver threads sleep, here and in the solver processes started
            os.environ.setdefault(name, value)  # from here: this process shares the cores with a running engine's jobs
        self.workspace = workspace.ensure()
        self._max_workers = max(1, int(max_workers))
        self._pool = ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="fea-job")
        self._changed = threading.Condition()  # guards everything below; notified on every event
        self._jobs: dict[str, JobRecord] = {}
        self._events: dict[str, list[JobEvent]] = {}
        self._dropped: dict[str, int] = {}
        self._inputs: dict[str, BaseModel] = {}  # the validated arguments of jobs that have not started
        self._cancel: dict[str, threading.Event] = {}
        self._cancel_asked: set[str] = set()  # jobs a caller asked to cancel (close() also sets the events)
        self._keys: dict[str, str] = {}
        self._closed = False

    # ------------------------------------------------------------- lifecycle
    def start(self) -> LocalEngine:
        """Nothing to start on a new engine; a closed one takes jobs again. Returns the engine."""
        with self._changed:
            if self._closed:
                self._pool = ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="fea-job")
                self._closed = False
        return self

    def close(self) -> None:
        """Stop taking jobs. Queued jobs become ``interrupted``; running ones are asked to stop. Safe to call twice."""
        with self._changed:
            if self._closed:
                return
            self._closed = True
            for job in self._jobs.values():
                if job.state == "queued":
                    self._finish(job.id, "interrupted", error=_interrupted("the engine closed before this job started"))
                elif job.state == "running":
                    self._cancel[job.id].set()
            pool = self._pool
        pool.shutdown(wait=False, cancel_futures=True)
        close_pooled_solvers()  # the idle solver worker processes this process kept for reuse

    def __enter__(self) -> LocalEngine:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------- internals (call with the lock held)
    def _get(self, job_id: str) -> JobRecord:
        job = self._jobs.get(job_id)
        if job is None:
            raise NotFoundError(f"no job with id '{job_id}'")
        return job

    def _add_event(self, job_id: str, kind: str, fraction: float | None = None, message: str = "") -> None:
        events = self._events[job_id]
        events.append(JobEvent(seq=len(events) + 1, time=_now(), kind=kind, fraction=fraction, message=message))
        self._changed.notify_all()

    def _finish(self, job_id: str, state: JobState, **fields: Any) -> bool:
        """Move a job to a terminal state, once; False when it already had one."""
        job = self._jobs[job_id]
        if job.done:
            return False
        dropped = self._dropped.pop(job_id, 0)
        if dropped:
            self._add_event(job_id, "log", message=f"{dropped} progress events were not recorded (limit of {MAX_EVENTS_PER_JOB} events per job)")
        job.state, job.finished = state, _now()
        for key, value in fields.items():
            setattr(job, key, value)
        self._inputs.pop(job_id, None)
        self._add_event(job_id, "state", message=state)
        return True

    def _copy(self, job: JobRecord, with_events: bool = False) -> JobRecord:
        out = job.model_copy(deep=True)
        out.events = [event.model_copy() for event in self._events[job.id]] if with_events else []
        return out

    # ------------------------------------------------------------- running a job
    def _progress(self, job_id: str, fraction: float | None, message: str) -> None:
        if fraction is not None:
            fraction = float(fraction)
            fraction = None if math.isnan(fraction) else min(1.0, max(0.0, fraction))
        message = str(message)[:MESSAGE_MAX_CHARS]
        with self._changed:
            job = self._jobs[job_id]
            if job.done:
                return  # the terminal state event stays the last one
            job.progress, job.message = fraction, message
            if len(self._events[job_id]) < MAX_EVENTS_PER_JOB:
                self._add_event(job_id, "progress", fraction, message)
            else:
                self._dropped[job_id] = self._dropped.get(job_id, 0) + 1

    def _run(self, job_id: str) -> None:
        with self._changed:
            job = self._jobs[job_id]
            if job.done:
                return  # cancelled or interrupted while it waited for a thread
            model, cancel, command = self._inputs[job_id], self._cancel[job_id], job.command
        state: JobState = "failed"
        fields: dict[str, Any] = {}
        turn: threading.RLock | None = None
        try:
            spec = get_command(command)
            if spec.needs_gpu(model):
                turn = gpu_turn()
                while not turn.acquire(timeout=GPU_TURN_POLL_SECONDS):
                    with self._changed:
                        if job.done:  # cancelled or interrupted while it waited for the card
                            turn = None
                            return
            with self._changed:
                if job.done:
                    return
                job.state, job.started, job.lane = "running", _now(), "local"
                self._inputs.pop(job_id, None)
                self._add_event(job_id, "state", message="running")
            with lost_gpu_named(), IDLE_SOLVERS.command():
                out = spec.handler(_JobContext(self, job_id, cancel), model)
            state, fields = "succeeded", {"result": result_json(spec, out), "progress": 1.0}
        except JobCancelled:
            state = "cancelled"
        except FeaError as exc:
            fields = {"error": error_json(exc)}
        except BaseException as exc:  # noqa: BLE001 - a job must always end with a recorded state, whatever was raised
            # the record names an incident; the exception's text and traceback go to the log under that id
            fields = {"error": error_json(exc, what=f"job {job_id} ({command}) failed unexpectedly")}
        finally:
            if turn is not None:
                turn.release()
        with self._changed:
            if state == "cancelled" and job_id not in self._cancel_asked:  # the engine closing asked it to stop
                state, fields = "interrupted", {"error": _interrupted("the engine closed while this job was running")}
            self._finish(job_id, state, **fields)

    # ------------------------------------------------------------ Engine API
    def call(self, command: str, args: BaseModel | dict[str, Any]) -> Any:
        """Run a command now, in the caller's thread, and return its output through its output model."""
        spec = get_command(command)
        model = validate_args(spec, args)
        if not spec.needs_gpu(model):
            with IDLE_SOLVERS.command():
                return check_output(spec, spec.handler(LocalContext(self.workspace), model))
        with lost_gpu_named(), gpu_turn(), IDLE_SOLVERS.command():
            return check_output(spec, spec.handler(LocalContext(self.workspace), model))

    def submit(self, command: str, args: BaseModel | dict[str, Any], *, idempotency_key: str | None = None,
               time_limit_s: float | None = None, memory_limit_gb: float | None = None) -> JobRecord:
        """Queue a command as a job. The same ``idempotency_key`` returns the job it was first used for.

        A limit is refused: a thread can neither be stopped at a time nor held to an amount of memory. 0 means none.
        """
        from fea.engine.limits import check_memory_limit, check_time_limit

        if check_time_limit(time_limit_s) or check_memory_limit(memory_limit_gb):
            raise NotSupportedError("a job that runs in this process cannot have a time or memory limit", code="job_limits_need_engine",
                                    hint="start the engine (`fea serve`) and run it there without --local, or leave the limit out")
        spec = get_command(command)
        key = check_idempotency_key(idempotency_key)
        model = validate_args(spec, args)
        with self._changed:
            if self._closed:
                raise FeaError("the engine is closed", code="engine_not_running", hint="call start() first")
            if key is not None and key in self._keys:
                existing = self._jobs[self._keys[key]]
                if existing.command != spec.name:
                    raise InputError(
                        f"the idempotency key was already used for '{existing.command}', not '{spec.name}'",
                        code="idempotency_key_reused", hint="use a new key for a different request",
                        details={"job_id": existing.id, "command": existing.command},
                    )
                return self._copy(existing)
            job = JobRecord(
                id=new_job_id(), command=spec.name, args=model.model_dump(mode="json", by_alias=True), state="queued",
                created=_now(), idempotency_key=key,
            )
            self._jobs[job.id] = job
            self._events[job.id] = []
            self._inputs[job.id] = model.model_copy(deep=True)
            self._cancel[job.id] = threading.Event()
            if key is not None:
                self._keys[key] = job.id
            self._add_event(job.id, "state", message="queued")
            self._pool.submit(self._run, job.id)
            return self._copy(job)

    def get_job(self, job_id: str, *, with_events: bool = False) -> JobRecord:
        with self._changed:
            return self._copy(self._get(job_id), with_events)

    def list_jobs(self, *, state: JobState | None = None, limit: int = 50) -> list[JobRecord]:
        """Jobs, newest first."""
        with self._changed:
            newest_first = reversed(self._jobs.values())
            return [self._copy(job) for job in newest_first if state is None or job.state == state][: max(0, int(limit))]

    def cancel(self, job_id: str) -> JobRecord:
        """Ask a job to stop: a queued job is cancelled at once, a running one stops at its next check."""
        with self._changed:
            job = self._get(job_id)
            if job.state == "queued":
                self._cancel[job_id].set()
                self._finish(job_id, "cancelled")
            elif job.state == "running" and job_id not in self._cancel_asked:
                self._cancel_asked.add(job_id)
                self._cancel[job_id].set()
                self._add_event(job_id, "log", message="cancel requested")
            return self._copy(job)

    def wait(self, job_id: str, timeout: float | None = None) -> JobRecord:
        with self._changed:
            job = self._get(job_id)
            self._changed.wait_for(lambda: job.done, timeout)
            return self._copy(job)

    def events(self, job_id: str, after: int = 0) -> list[JobEvent]:
        with self._changed:
            self._get(job_id)
            return [event.model_copy() for event in self._events[job_id][max(0, int(after)):]]

    def wait_events(self, job_id: str, after: int = 0, timeout: float | None = None) -> list[JobEvent]:
        """Events with ``seq > after``, waiting up to ``timeout`` seconds for the first; empty once the job is finished."""
        after = max(0, int(after))
        with self._changed:
            job = self._get(job_id)
            events = self._events[job_id]
            self._changed.wait_for(lambda: len(events) > after or job.done, timeout)
            return [event.model_copy() for event in events[after:]]
