"""The seam between the engine service (jobs, scheduler, workers) and the interfaces (MCP, HTTP, CLI).

The interfaces only use ``Engine``; the engine service implements it. A job is durable: it lives in
the workspace's SQLite catalog, so it survives an engine restart (a job that was running then is
reported as ``interrupted``).
"""

from __future__ import annotations

import secrets
import time
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from fea.core.errors import InputError
from fea.core.workspace import Workspace

JobState = Literal["queued", "running", "succeeded", "failed", "cancelled", "interrupted"]
TERMINAL_STATES: frozenset[str] = frozenset({"succeeded", "failed", "cancelled", "interrupted"})

#: Random bytes in a job id. An MCP task id is the job id and is the only handle to the task, so it must not be guessable.
JOB_ID_RANDOM_BYTES = 16
#: Longest idempotency key accepted (characters).
IDEMPOTENCY_KEY_MAX_CHARS = 255
#: How often ``wait_events`` asks an engine that has no blocking wait of its own (seconds).
EVENT_POLL_SECONDS = 0.1


def new_job_id() -> str:
    """An unguessable job id: ``job_`` and 128 random bits in hex (36 characters)."""
    return f"job_{secrets.token_hex(JOB_ID_RANDOM_BYTES)}"


def check_idempotency_key(key: str | None) -> str | None:
    """The key as given, or None for no key. An empty or over-long key is a client mistake: ``InputError``."""
    if key is None:
        return None
    if not isinstance(key, str) or not key.strip() or len(key) > IDEMPOTENCY_KEY_MAX_CHARS:
        raise InputError(
            f"the idempotency key must be text of 1 to {IDEMPOTENCY_KEY_MAX_CHARS} characters",
            hint="leave the key out to submit without one", details={"idempotency_key": str(key)[:40]},
        )
    return key


# Job models ignore unknown fields: a client may read records written by a newer engine.
class JobEvent(BaseModel):
    model_config = ConfigDict(extra="ignore")

    seq: int  # increasing per job
    time: str  # ISO 8601
    kind: Literal["state", "progress", "log"]
    fraction: float | None = None
    message: str = ""


class JobRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    command: str  # registry name, e.g. "study.run"
    args: dict[str, Any]
    state: JobState
    progress: float | None = None  # 0..1 when known
    message: str = ""  # latest progress message
    result: dict[str, Any] | None = None  # the command's output (JSON) when succeeded
    error: dict[str, Any] | None = None  # FeaError.to_dict() when failed
    lane: str | None = None  # e.g. "cpu-0", "gpu-1"
    created: str = ""
    started: str | None = None
    finished: str | None = None
    idempotency_key: str | None = None
    events: list[JobEvent] = Field(default_factory=list)  # filled only when asked for

    @property
    def done(self) -> bool:
        return self.state in TERMINAL_STATES


@runtime_checkable
class Engine(Protocol):
    """What MCP, HTTP and the CLI may ask of the engine.

    Every method may be called from any thread at any time; the methods block, so code in an event loop calls them
    from worker threads. Records and events that come back are the caller's own copies.

    Two things are optional, so they are not part of this protocol: ``start()`` and ``close()`` (``EngineLifecycle``;
    use ``start_engine`` and ``close_engine``), and ``wait_events(job_id, after, timeout)``, a blocking read of new
    events (use the function ``wait_events``, which falls back to polling ``events``).
    """

    workspace: Workspace

    def call(self, command: str, args: dict[str, Any]) -> Any:
        """Run a short command now, in the engine process, and return its output (a pydantic model or dict)."""

    def submit(self, command: str, args: dict[str, Any], *, idempotency_key: str | None = None) -> JobRecord:
        """Queue a command as a job. The same ``idempotency_key`` returns the existing job.

        The engines of this package also take ``time_limit_s`` and ``memory_limit_gb``, the job's own limits
        (``fea.engine.limits``). The interfaces pass them on only when they were given.
        """

    def get_job(self, job_id: str, *, with_events: bool = False) -> JobRecord: ...

    def list_jobs(self, *, state: JobState | None = None, limit: int = 50) -> list[JobRecord]: ...

    def cancel(self, job_id: str) -> JobRecord:
        """Ask a job to stop; the worker and all its child processes are killed if it does not stop itself."""

    def wait(self, job_id: str, timeout: float | None = None) -> JobRecord:
        """Block until the job is in a terminal state or the timeout passes; return its record either way."""

    def events(self, job_id: str, after: int = 0) -> list[JobEvent]:
        """Events with ``seq > after``."""


@runtime_checkable
class EngineLifecycle(Protocol):
    """The optional part of an engine: one that has to be started and closed (``LocalEngine``, ``EngineService``)."""

    def start(self) -> Any:
        """Make the engine ready to take jobs; returns the engine. Calling it again changes nothing."""

    def close(self) -> None:
        """Stop the engine and release what it holds. Calling it again changes nothing."""


def start_engine(engine: Any) -> Any:
    """Start an engine that has a ``start`` method; any other engine is ready as it is. Returns the engine."""
    start = getattr(engine, "start", None)
    if callable(start):
        start()
    return engine


def close_engine(engine: Any) -> None:
    """Close an engine that has a ``close`` method; nothing to do for any other."""
    close = getattr(engine, "close", None)
    if callable(close):
        close()


def is_final(event: JobEvent) -> bool:
    """Whether this is the last event of its job: the state event of a terminal state."""
    return event.kind == "state" and event.message in TERMINAL_STATES


def wait_events(engine: Engine, job_id: str, after: int = 0, timeout: float | None = None) -> list[JobEvent]:
    """Events of a job with ``seq > after``, waiting up to ``timeout`` seconds for the first of them.

    Returns as soon as there is such an event. An empty list means the timeout passed, or the job has finished
    and has nothing newer (``is_final`` tells when the last event has been seen). The engine's own ``wait_events``
    is used when it has one; any other engine is polled through ``events``.
    """
    own = getattr(engine, "wait_events", None)
    if callable(own):
        return own(job_id, after, timeout)
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        events = engine.events(job_id, after)
        if events:
            return events
        if engine.get_job(job_id).done:
            return engine.events(job_id, after)  # whatever was written between the two reads
        remaining = EVENT_POLL_SECONDS if deadline is None else deadline - time.monotonic()
        if remaining <= 0:
            return []
        time.sleep(min(EVENT_POLL_SECONDS, remaining))
