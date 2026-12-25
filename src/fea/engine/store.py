"""The workspace catalog: durable jobs, job events and the artifact registry, in one SQLite file.

The file is ``<workspace>/catalog.sqlite`` in WAL mode. Several processes use it at once (the engine
and one worker per running job), each thread through its own connection. Every write is one short
``BEGIN IMMEDIATE`` transaction, so writers queue behind each other instead of failing, and readers
never block writers (WAL). A job row is the system of record for a job; an MCP task, an HTTP job
resource and ``fea job`` in the CLI are all views of it.

Rules the rest of the engine relies on:

- A job leaves ``queued`` or ``running`` exactly once. ``finish_job`` is conditional, so when the
  worker and the scheduler race, the first terminal state wins and the other call is a no-op.
- The terminal ``state`` event is the last event of a job; events offered later are dropped.
- Event ``seq`` starts at 1 and has no gaps per job, whichever process wrote the event.
- An idempotency key names one job for as long as the job is in the catalog: ``create_job`` with a key that is in use
  returns that job. Only ``delete_jobs`` takes a job out, and only one that has finished.
- Job ids cannot be guessed (``fea.engine.api.new_job_id``): an id is the only thing a client needs to read a job.
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import threading
import time
import weakref
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from fea.core.errors import FeaError, InputError, NotFoundError
from fea.core.workspace import Workspace, new_id
from fea.engine.api import TERMINAL_STATES, JobEvent, JobRecord, JobState, check_idempotency_key, new_job_id
from fea.engine.registry import to_json

log = logging.getLogger(__name__)

__all__ = ["ARTIFACT_KINDS", "SCHEMA_VERSION", "Artifact", "ArtifactKind", "Catalog", "PendingEvent"]

# ----------------------------------------------------------------------------- suggested defaults
#: Version of the tables below. Bump it and add a function to ``MIGRATIONS`` when the schema changes.
SCHEMA_VERSION = 3
#: How long a writer waits for another writer before giving up (milliseconds).
BUSY_TIMEOUT_MS = 30_000
#: The WAL file is cut back to this size after a checkpoint (bytes).
WAL_SIZE_LIMIT_BYTES = 64 * 2**20
#: Kinds of artifact the registry accepts; they match the folders of a workspace.
ARTIFACT_KINDS: tuple[str, ...] = ("geometry", "mesh", "study", "result")

ArtifactKind = Literal["geometry", "mesh", "study", "result"]
LaneKind = Literal["cpu", "gpu"]
#: One event waiting to be written: (ISO time, kind, fraction, message).
PendingEvent = tuple[str, str, float | None, str]

T = TypeVar("T")
_NO_BOUND = 2**62  # larger than any queue number

_SCHEMA = (
    """
    CREATE TABLE jobs (
        seq              INTEGER PRIMARY KEY AUTOINCREMENT,  -- submit order; the queue is first-in first-out on it
        id               TEXT NOT NULL UNIQUE,
        command          TEXT NOT NULL,
        args             TEXT NOT NULL,                      -- JSON object
        state            TEXT NOT NULL,
        progress         REAL,
        message          TEXT NOT NULL DEFAULT '',
        result           TEXT,                               -- JSON object, when succeeded
        error            TEXT,                               -- JSON object, when failed or interrupted
        lane             TEXT,                               -- the lane it ran in, e.g. cpu-0
        lane_kind        TEXT NOT NULL DEFAULT 'cpu',        -- the kind of lane it needs
        created          TEXT NOT NULL,
        started          TEXT,
        finished         TEXT,
        idempotency_key  TEXT UNIQUE,
        cancel_requested TEXT,                               -- time of the cancel request
        pid              INTEGER,                            -- the process the scheduler started
        worker_pid       INTEGER,                            -- the Python interpreter that runs the command
        handler_started  TEXT,                               -- time the command itself began
        exclusive        INTEGER NOT NULL DEFAULT 0,         -- 1: the job takes every lane (since schema version 2)
        time_limit_s       REAL,                             -- the job's own limits (since schema version 3):
        memory_limit_bytes INTEGER                           -- NULL: the machine's setting counts; 0: no limit
    )
    """,
    "CREATE INDEX jobs_queue ON jobs (state, lane_kind, seq)",
    """
    CREATE TABLE job_events (
        job_id   TEXT NOT NULL REFERENCES jobs (id) ON DELETE CASCADE,
        seq      INTEGER NOT NULL,
        time     TEXT NOT NULL,
        kind     TEXT NOT NULL,
        fraction REAL,
        message  TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (job_id, seq)
    ) WITHOUT ROWID
    """,
    """
    CREATE TABLE artifacts (
        id      TEXT PRIMARY KEY,
        kind    TEXT NOT NULL,
        name    TEXT NOT NULL DEFAULT '',
        path    TEXT NOT NULL DEFAULT '',
        created TEXT NOT NULL,
        parents TEXT NOT NULL DEFAULT '[]',                  -- JSON array of artifact ids
        meta    TEXT NOT NULL DEFAULT '{}'                   -- JSON object
    )
    """,
    "CREATE INDEX artifacts_kind ON artifacts (kind, created)",
)

def _add_limits(conn: sqlite3.Connection) -> None:
    conn.execute("ALTER TABLE jobs ADD COLUMN time_limit_s REAL")
    conn.execute("ALTER TABLE jobs ADD COLUMN memory_limit_bytes INTEGER")


#: The migration hook: ``MIGRATIONS[n]`` upgrades a catalog from version ``n`` to ``n + 1``. It runs
#: inside the upgrade transaction and must not commit.
MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {
    1: lambda conn: conn.execute("ALTER TABLE jobs ADD COLUMN exclusive INTEGER NOT NULL DEFAULT 0"),
    2: _add_limits,
}

_LIMIT_COLUMNS = ("time_limit_s", "memory_limit_bytes")
_RUNTIME_COLUMNS = ("id, seq, state, lane, lane_kind, exclusive, pid, worker_pid, handler_started, cancel_requested, "
                    + ", ".join(_LIMIT_COLUMNS))
_RUNTIME_FIELDS = frozenset({"pid", "worker_pid", "handler_started"})


class Artifact(BaseModel):
    """Something an engine produced and wants found again: a geometry, a mesh, a study or a result."""

    model_config = ConfigDict(extra="ignore")  # a read model: a client built against an older version still reads it

    id: str
    kind: ArtifactKind
    name: str = ""
    path: str = ""  # relative to the workspace root when inside it (forward slashes), else absolute
    created: str = ""
    parents: list[str] = Field(default_factory=list)  # ids of the artifacts it was made from
    meta: dict[str, Any] = Field(default_factory=dict)


def now_iso() -> str:
    """The current time as ISO 8601 in UTC with milliseconds."""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _is_busy(exc: sqlite3.OperationalError) -> bool:
    text = str(exc).lower()
    return "locked" in text or "busy" in text


def _dumps(value: Any) -> str:
    """Arguments, results, errors and artifact facts as JSON text. NumPy numbers and arrays are written as numbers
    and lists (``to_json``), never as their text: a count of 42 must not come back as "42"."""
    return json.dumps(to_json(value), separators=(",", ":"))


def _loads(text: str | None) -> Any:
    return None if text is None else json.loads(text)


def _fraction(value: float | None) -> float | None:
    """A progress fraction clipped to 0..1; None for unknown or not-a-number."""
    if value is None:
        return None
    value = float(value)
    if math.isnan(value):
        return None
    return min(1.0, max(0.0, value))


def _job(row: sqlite3.Row, events: list[JobEvent] | None = None) -> JobRecord:
    return JobRecord(
        id=row["id"],
        command=row["command"],
        args=json.loads(row["args"]),
        state=row["state"],
        progress=row["progress"],
        message=row["message"],
        result=_loads(row["result"]),
        error=_loads(row["error"]),
        lane=row["lane"],
        created=row["created"],
        started=row["started"],
        finished=row["finished"],
        idempotency_key=row["idempotency_key"],
        events=events or [],
    )


def _event(row: sqlite3.Row) -> JobEvent:
    return JobEvent(seq=row["seq"], time=row["time"], kind=row["kind"], fraction=row["fraction"], message=row["message"])


def _artifact(row: sqlite3.Row) -> Artifact:
    return Artifact(
        id=row["id"], kind=row["kind"], name=row["name"], path=row["path"], created=row["created"],
        parents=json.loads(row["parents"]), meta=json.loads(row["meta"]),
    )


class _Handle:
    """Owns one thread's connection and closes it when the thread (or the catalog) goes away."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn: sqlite3.Connection | None = conn

    def close(self) -> None:
        conn, self.conn = self.conn, None
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:  # pragma: no cover - nothing useful to do at teardown
                pass

    def __del__(self) -> None:
        self.close()


class Catalog:
    """The SQLite catalog of one workspace. Safe to share between threads; open one per process."""

    def __init__(self, workspace: Workspace, *, busy_timeout_ms: int = BUSY_TIMEOUT_MS):
        self.workspace = workspace
        self.path = Path(workspace.catalog_path)
        self.busy_timeout_ms = int(busy_timeout_ms)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._handles: weakref.WeakSet[_Handle] = weakref.WeakSet()
        self._ready = False

    # ------------------------------------------------------------------ connections
    def _conn(self) -> sqlite3.Connection:
        handle: _Handle | None = getattr(self._local, "handle", None)
        if handle is None or handle.conn is None:
            handle = _Handle(self._retry(self._open))
            self._local.handle = handle
            with self._lock:
                self._handles.add(handle)
        return handle.conn  # type: ignore[return-value]

    def _open(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None: no implicit transactions, every write below opens its own.
        # check_same_thread=False only so close() may run from another thread; use stays per thread.
        conn = sqlite3.connect(
            self.path, timeout=self.busy_timeout_ms / 1000.0, isolation_level=None, check_same_thread=False
        )
        try:
            conn.row_factory = sqlite3.Row
            conn.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
            with self._lock:
                if not self._ready:
                    self._initialise(conn)
                    self._ready = True
            conn.execute("PRAGMA synchronous = NORMAL")  # safe with WAL; a power cut can lose the last commits, never corrupt
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA temp_store = MEMORY")
            conn.execute(f"PRAGMA journal_size_limit = {WAL_SIZE_LIMIT_BYTES}")
        except BaseException:
            conn.close()
            raise
        return conn

    def _initialise(self, conn: sqlite3.Connection) -> None:
        """Switch the file to WAL once and create or upgrade the schema."""
        if conn.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
            mode = conn.execute("PRAGMA journal_mode = WAL").fetchone()[0]
            if mode.lower() != "wal":
                raise FeaError(f"the catalog at {self.path} could not be put in WAL mode (got '{mode}')", code="catalog_error")
        if conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION:
            return
        conn.execute("BEGIN IMMEDIATE")
        try:
            version = conn.execute("PRAGMA user_version").fetchone()[0]  # again, now that we hold the write lock
            if version > SCHEMA_VERSION:
                raise FeaError(
                    f"the catalog at {self.path} has schema version {version}; this engine understands up to {SCHEMA_VERSION}",
                    code="catalog_too_new", hint="use the newer engine that wrote this workspace, or a fresh workspace",
                )
            if version == 0:
                for statement in _SCHEMA:
                    conn.execute(statement)
                version = SCHEMA_VERSION
            while version < SCHEMA_VERSION:
                if version not in MIGRATIONS:
                    raise FeaError(f"no migration from catalog schema version {version}", code="catalog_error")
                MIGRATIONS[version](conn)
                version += 1
                log.info("catalog %s migrated to schema version %d", self.path, version)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise

    def close(self) -> None:
        """Close every connection this catalog opened (any thread). It reopens on the next use."""
        with self._lock:
            handles = list(self._handles)
            self._handles.clear()
        for handle in handles:
            handle.close()
        self._local = threading.local()

    def __enter__(self) -> Catalog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ transactions
    def _retry(self, fn: Callable[[], T]) -> T:
        """Run ``fn``; when SQLite reports the file busy, wait and try again until the busy timeout."""
        deadline = time.monotonic() + self.busy_timeout_ms / 1000.0
        delay = 0.002
        while True:
            try:
                return fn()
            except sqlite3.OperationalError as exc:
                if not _is_busy(exc) or time.monotonic() >= deadline:
                    raise
            time.sleep(delay)
            delay = min(delay * 2, 0.1)

    def _write(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        """Run ``fn`` in one write transaction (committed on return, rolled back on error)."""
        conn = self._conn()
        self._retry(lambda: conn.execute("BEGIN IMMEDIATE"))
        try:
            out = fn(conn)
            conn.execute("COMMIT")
            return out
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise

    def _read(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        conn = self._conn()
        return self._retry(lambda: conn.execute(sql, params).fetchall())

    @staticmethod
    def _row(conn: sqlite3.Connection, job_id: str) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"no job with id '{job_id}'")
        return row

    @staticmethod
    def _add_event(conn: sqlite3.Connection, job_id: str, kind: str, fraction: float | None, message: str, time_: str) -> int:
        return conn.execute(
            "INSERT INTO job_events (job_id, seq, time, kind, fraction, message) "
            "VALUES (?, (SELECT COALESCE(MAX(seq), 0) + 1 FROM job_events WHERE job_id = ?), ?, ?, ?, ?) RETURNING seq",
            (job_id, job_id, time_, kind, fraction, message),
        ).fetchone()[0]

    def _add_pending(self, conn: sqlite3.Connection, job_id: str, events: Iterable[PendingEvent]) -> None:
        """Insert events and mirror the newest progress onto the job row."""
        latest: tuple[float | None, str] | None = None
        for time_, kind, fraction, message in events:
            fraction = _fraction(fraction)
            self._add_event(conn, job_id, kind, fraction, message, time_)
            if kind == "progress":
                latest = (fraction, message)
        if latest is not None:
            conn.execute("UPDATE jobs SET progress = ?, message = ? WHERE id = ?", (*latest, job_id))

    # ------------------------------------------------------------------ jobs
    def create_job(
        self,
        command: str,
        args: dict[str, Any],
        *,
        lane_kind: LaneKind = "cpu",
        idempotency_key: str | None = None,
        exclusive: bool = False,
        time_limit_s: float | None = None,
        memory_limit_bytes: int | None = None,
    ) -> tuple[JobRecord, bool]:
        """Queue a job. Returns the job and whether it is new (False: the idempotency key already had one).

        A key must be text of at least one character (``InputError`` otherwise); a key that already names a job
        of another command is refused (``idempotency_key_reused``). ``exclusive`` marks a job that takes every lane.
        The limits are the job's own (``fea.engine.limits``): None leaves the machine's setting in force, 0 means none.
        """
        key = check_idempotency_key(idempotency_key)

        def tx(conn: sqlite3.Connection) -> tuple[JobRecord, bool]:
            if key is not None:
                row = conn.execute("SELECT * FROM jobs WHERE idempotency_key = ?", (key,)).fetchone()
                if row is not None:
                    if row["command"] != command:
                        raise InputError(
                            f"the idempotency key was already used for '{row['command']}', not '{command}'",
                            code="idempotency_key_reused", hint="use a new key for a different request",
                            details={"job_id": row["id"], "command": row["command"]},
                        )
                    return _job(row), False
            job_id, now = new_job_id(), now_iso()
            conn.execute(
                "INSERT INTO jobs (id, command, args, state, lane_kind, created, idempotency_key, exclusive, "
                "time_limit_s, memory_limit_bytes) VALUES (?, ?, ?, 'queued', ?, ?, ?, ?, ?, ?)",
                (job_id, command, _dumps(args), lane_kind, now, key, int(bool(exclusive)), time_limit_s, memory_limit_bytes),
            )
            self._add_event(conn, job_id, "state", None, "queued", now)
            return _job(self._row(conn, job_id)), True

        return self._write(tx)

    def get_job(self, job_id: str, *, with_events: bool = False) -> JobRecord:
        """One job; raises ``NotFoundError`` for an unknown id."""
        rows = self._read("SELECT * FROM jobs WHERE id = ?", (job_id,))
        if not rows:
            raise NotFoundError(f"no job with id '{job_id}'")
        return _job(rows[0], self.events(job_id) if with_events else None)

    def list_jobs(self, *, state: JobState | None = None, limit: int = 50) -> list[JobRecord]:
        """Jobs, newest first."""
        if state is None:
            rows = self._read("SELECT * FROM jobs ORDER BY seq DESC LIMIT ?", (int(limit),))
        else:
            rows = self._read("SELECT * FROM jobs WHERE state = ? ORDER BY seq DESC LIMIT ?", (state, int(limit)))
        return [_job(row) for row in rows]

    def count_jobs(self) -> dict[str, int]:
        """How many jobs are in each state."""
        return {row["state"]: row["n"] for row in self._read("SELECT state, COUNT(*) AS n FROM jobs GROUP BY state")}

    def next_queued(self, lane_kind: LaneKind, *, before: int | None = None) -> str | None:
        """The id of the oldest job waiting for a lane of this kind (a read, so the scheduler can ask often).

        With ``before``, only jobs submitted before the job with that queue number (``seq``) count.
        """
        rows = self._read(
            "SELECT id FROM jobs WHERE state = 'queued' AND lane_kind = ? AND seq < ? ORDER BY seq LIMIT 1",
            (lane_kind, _NO_BOUND if before is None else int(before)),
        )
        return rows[0]["id"] if rows else None

    def claim_next(self, lane_kind: LaneKind, lane: str, *, before: int | None = None) -> JobRecord | None:
        """Take the oldest queued job of a lane kind and mark it running in ``lane``; None when none waits.

        With ``before``, only jobs submitted before the job with that queue number (``seq``) count.
        """

        def tx(conn: sqlite3.Connection) -> JobRecord | None:
            row = conn.execute(
                "SELECT id FROM jobs WHERE state = 'queued' AND lane_kind = ? AND seq < ? ORDER BY seq LIMIT 1",
                (lane_kind, _NO_BOUND if before is None else int(before)),
            ).fetchone()
            return None if row is None else self._claim(conn, row["id"], lane)

        return self._write(tx)

    def oldest_queued(self, *, exclusive: bool = False) -> dict[str, Any] | None:
        """Queue facts (``id``, ``seq``, ``lane_kind``, ``exclusive``) of the oldest queued job; None when none waits.

        With ``exclusive=True``: of the oldest queued job that takes every lane.
        """
        where = "state = 'queued' AND exclusive = 1" if exclusive else "state = 'queued'"
        rows = self._read(f"SELECT id, seq, lane_kind, exclusive FROM jobs WHERE {where} ORDER BY seq LIMIT 1")
        return dict(rows[0]) if rows else None

    def queued_jobs(self, lane_kind: LaneKind) -> list[dict[str, Any]]:
        """Queue facts (``id``, ``seq``, ``exclusive``) of every job waiting for a lane of this kind, oldest first."""
        rows = self._read("SELECT id, seq, exclusive FROM jobs WHERE state = 'queued' AND lane_kind = ? ORDER BY seq", (lane_kind,))
        return [dict(row) for row in rows]

    def say_waiting(self, job_id: str, message: str) -> bool:
        """Tell a queued job what it waits for: a log event, and the job's ``message`` until it starts.

        False, and nothing written, when the job is not queued any more.
        """

        def tx(conn: sqlite3.Connection) -> bool:
            cur = conn.execute("UPDATE jobs SET message = ? WHERE id = ? AND state = 'queued'", (message, job_id))
            if cur.rowcount == 0:
                return False
            self._add_event(conn, job_id, "log", None, message, now_iso())
            return True

        return self._write(tx)

    def claim_job(self, job_id: str, lane: str) -> JobRecord | None:
        """Mark one queued job running in ``lane``; None when it is not queued any more."""
        return self._write(lambda conn: self._claim(conn, job_id, lane))

    def _claim(self, conn: sqlite3.Connection, job_id: str, lane: str) -> JobRecord | None:
        now = now_iso()
        cur = conn.execute(
            # the message of a queued job says what it waited for (``say_waiting``): that is over now
            "UPDATE jobs SET state = 'running', lane = ?, started = ?, message = '' WHERE id = ? AND state = 'queued'",
            (lane, now, job_id),
        )
        if cur.rowcount == 0:
            self._row(conn, job_id)  # raises NotFoundError for an unknown id
            return None
        self._add_event(conn, job_id, "state", None, "running", now)
        return _job(self._row(conn, job_id))

    def set_runtime(self, job_id: str, **fields: Any) -> None:
        """Record process facts of a running job: ``pid``, ``worker_pid``, ``handler_started``."""
        unknown = set(fields) - _RUNTIME_FIELDS
        if unknown or not fields:
            raise InputError(f"unknown runtime fields {sorted(unknown)}", hint=f"allowed: {sorted(_RUNTIME_FIELDS)}")
        assignments = ", ".join(f"{name} = ?" for name in fields)
        self._write(lambda conn: conn.execute(f"UPDATE jobs SET {assignments} WHERE id = ?", (*fields.values(), job_id)))

    def set_limits(self, job_id: str, **limits: float | None) -> JobRecord:
        """Change the job's own ``time_limit_s`` and ``memory_limit_bytes`` (None: the machine's setting; 0: none).

        The time limit can change until the job ends. The memory limit is fixed when the worker starts, so it can
        change only while the job waits. A job that is past that is refused, and nothing is changed.
        """
        unknown = set(limits) - set(_LIMIT_COLUMNS)
        if unknown or not limits:
            raise InputError(f"unknown limits {sorted(unknown)}", hint=f"allowed: {sorted(_LIMIT_COLUMNS)}")
        assignments = ", ".join(f"{name} = ?" for name in limits)

        def tx(conn: sqlite3.Connection) -> JobRecord:
            row = self._row(conn, job_id)
            if row["state"] in TERMINAL_STATES:
                raise InputError(f"job {job_id} has ended ({row['state']}): it has no limit to change", code="job_finished",
                                 hint="submit it again, and set the limit while it waits or runs")
            if "memory_limit_bytes" in limits and row["state"] != "queued":
                raise InputError(f"job {job_id} is {row['state']}: its memory limit was fixed when it started", code="job_already_running",
                                 hint="cancel it and submit it again, and set the memory limit while it waits in the queue; the time limit can change now")
            conn.execute(f"UPDATE jobs SET {assignments} WHERE id = ?", (*limits.values(), job_id))
            return _job(row)

        return self._write(tx)

    def delete_jobs(self, job_ids: Sequence[str]) -> None:
        """Take finished jobs and their events out of the catalog, all or none. Their folders are the caller's to remove.

        ``NotFoundError`` for an unknown id; ``InputError`` (``job_not_finished``) that names every queued or running job.
        """

        def tx(conn: sqlite3.Connection) -> None:
            live = [f"{row['id']} ({row['command']}, {row['state']})" for job_id in job_ids
                    if (row := self._row(conn, job_id))["state"] not in TERMINAL_STATES]
            if live:
                raise InputError(f"nothing was removed: {', '.join(live[:5])}{' and more' if len(live) > 5 else ''} ha{'s' if len(live) == 1 else 've'} not finished",
                                 code="job_not_finished", hint="wait for the job to end, or cancel it, then remove it", details={"jobs": live[:50]})
            conn.executemany("DELETE FROM jobs WHERE id = ?", [(job_id,) for job_id in job_ids])  # the events go with it

        self._write(tx)

    def finished_before(self, time_: str) -> list[str]:
        """The ids of the jobs that ended at or before an ISO time (as ``now_iso`` writes it), oldest first."""
        marks = ", ".join("?" for _ in TERMINAL_STATES)
        rows = self._read(f"SELECT id FROM jobs WHERE state IN ({marks}) AND finished <= ? ORDER BY seq", (*sorted(TERMINAL_STATES), time_))
        return [row["id"] for row in rows]

    def runtime(self, job_id: str) -> dict[str, Any]:
        """Facts of a job that are not part of ``JobRecord``: queue number, lane kind, exclusive, pids, cancel request, limits."""
        rows = self._read(f"SELECT {_RUNTIME_COLUMNS} FROM jobs WHERE id = ?", (job_id,))
        if not rows:
            raise NotFoundError(f"no job with id '{job_id}'")
        return dict(rows[0])

    def running_jobs(self) -> list[dict[str, Any]]:
        """Process facts of every job in state ``running``, oldest first."""
        rows = self._read(f"SELECT {_RUNTIME_COLUMNS} FROM jobs WHERE state = 'running' ORDER BY seq")
        return [dict(row) for row in rows]

    def request_cancel(self, job_id: str) -> JobRecord:
        """Ask a job to stop. A queued job is cancelled at once; a running one gets the request recorded."""

        def tx(conn: sqlite3.Connection) -> JobRecord:
            row = self._row(conn, job_id)
            now = now_iso()
            if row["state"] == "queued":
                conn.execute(
                    "UPDATE jobs SET state = 'cancelled', finished = ?, cancel_requested = ? WHERE id = ?", (now, now, job_id)
                )
                self._add_event(conn, job_id, "state", None, "cancelled", now)
            elif row["state"] == "running" and row["cancel_requested"] is None:
                conn.execute("UPDATE jobs SET cancel_requested = ? WHERE id = ?", (now, job_id))
                self._add_event(conn, job_id, "log", None, "cancel requested", now)
            return _job(self._row(conn, job_id))

        return self._write(tx)

    def cancel_requested(self, job_id: str) -> bool:
        """Whether a cancel was requested for this job (False for an unknown id)."""
        rows = self._read("SELECT cancel_requested FROM jobs WHERE id = ?", (job_id,))
        return bool(rows) and rows[0]["cancel_requested"] is not None

    def finish_job(
        self,
        job_id: str,
        state: JobState,
        *,
        result: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
        events: Iterable[PendingEvent] = (),
    ) -> bool:
        """Move a job to a terminal state, once. True when this call did it, False when it was already finished.

        ``events`` are written first, in the same transaction, so the terminal state event is the last one.
        """
        if state not in TERMINAL_STATES:
            raise InputError(f"'{state}' is not a terminal job state", hint=f"one of {sorted(TERMINAL_STATES)}")
        pending = list(events)

        def tx(conn: sqlite3.Connection) -> bool:
            if self._row(conn, job_id)["state"] in TERMINAL_STATES:
                return False
            self._add_pending(conn, job_id, pending)
            now = now_iso()
            conn.execute(
                "UPDATE jobs SET state = ?, result = ?, error = ?, finished = ?, "
                "progress = CASE WHEN ? = 'succeeded' THEN 1.0 ELSE progress END WHERE id = ?",
                (state, None if result is None else _dumps(result), None if error is None else _dumps(error), now, state, job_id),
            )
            self._add_event(conn, job_id, "state", None, state, now)
            return True

        return self._write(tx)

    # ------------------------------------------------------------------ events
    def add_event(self, job_id: str, kind: str, message: str = "", fraction: float | None = None) -> bool:
        """Append one event to a job that is not finished. False when the job is finished (the event is dropped)."""
        return self.add_events(job_id, [(now_iso(), kind, fraction, message)])

    def add_events(self, job_id: str, events: Iterable[PendingEvent]) -> bool:
        """Append events in one transaction; the newest progress event also updates the job's progress and message."""
        pending = list(events)

        def tx(conn: sqlite3.Connection) -> bool:
            if self._row(conn, job_id)["state"] in TERMINAL_STATES:
                return False
            self._add_pending(conn, job_id, pending)
            return True

        return self._write(tx)

    def events(self, job_id: str, after: int = 0) -> list[JobEvent]:
        """Events of a job with ``seq > after``, in order; raises ``NotFoundError`` for an unknown id."""
        rows = self._read(
            "SELECT seq, time, kind, fraction, message FROM job_events WHERE job_id = ? AND seq > ? ORDER BY seq",
            (job_id, int(after)),
        )
        if not rows and not self._read("SELECT 1 FROM jobs WHERE id = ?", (job_id,)):
            raise NotFoundError(f"no job with id '{job_id}'")
        return [_event(row) for row in rows]

    # ------------------------------------------------------------------ artifacts
    def _stored_path(self, path: str | Path) -> str:
        """Paths inside the workspace are stored relative to it, so a workspace folder can be moved."""
        if not str(path):
            return ""
        p = Path(path)
        if p.is_absolute():
            try:
                return p.resolve().relative_to(Path(self.workspace.root).resolve()).as_posix()
            except ValueError:
                return str(p)
        return p.as_posix()

    def put_artifact(
        self,
        kind: str,
        *,
        id: str | None = None,
        name: str = "",
        path: str | Path = "",
        parents: Sequence[str] = (),
        meta: dict[str, Any] | None = None,
    ) -> Artifact:
        """Record (or update) an artifact. Without ``id`` a new one is made; an existing id keeps its kind and creation time."""
        if kind not in ARTIFACT_KINDS:
            raise InputError(f"unknown artifact kind '{kind}'", hint=f"one of {', '.join(ARTIFACT_KINDS)}")
        if id:
            self.workspace.run_dir(id)  # the workspace's rule for ids (one plain folder name); raises ``bad_id``
        artifact_id = id or new_id(kind)
        stored, parent_ids, meta_json = self._stored_path(path), _dumps(list(parents)), _dumps(meta or {})

        def tx(conn: sqlite3.Connection) -> Artifact:
            row = conn.execute("SELECT kind FROM artifacts WHERE id = ?", (artifact_id,)).fetchone()
            if row is not None and row["kind"] != kind:
                raise InputError(f"artifact '{artifact_id}' is a {row['kind']}, not a {kind}")
            conn.execute(
                "INSERT INTO artifacts (id, kind, name, path, created, parents, meta) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (id) DO UPDATE SET name = excluded.name, path = excluded.path, "
                "parents = excluded.parents, meta = excluded.meta",
                (artifact_id, kind, name, stored, now_iso(), parent_ids, meta_json),
            )
            return _artifact(conn.execute("SELECT * FROM artifacts WHERE id = ?", (artifact_id,)).fetchone())

        return self._write(tx)

    def get_artifact(self, artifact_id: str) -> Artifact:
        """One artifact; raises ``NotFoundError`` for an unknown id."""
        rows = self._read("SELECT * FROM artifacts WHERE id = ?", (artifact_id,))
        if not rows:
            raise NotFoundError(f"no artifact with id '{artifact_id}'")
        return _artifact(rows[0])

    def list_artifacts(self, kind: str | None = None, *, parent: str | None = None, limit: int = 200) -> list[Artifact]:
        """Artifacts, newest first, optionally of one kind or made from one parent."""
        if kind is not None and kind not in ARTIFACT_KINDS:
            raise InputError(f"unknown artifact kind '{kind}'", hint=f"one of {', '.join(ARTIFACT_KINDS)}")
        where, params = [], []
        if kind is not None:
            where.append("kind = ?")
            params.append(kind)
        if parent is not None:
            where.append("EXISTS (SELECT 1 FROM json_each(artifacts.parents) WHERE value = ?)")
            params.append(parent)
        sql = "SELECT * FROM artifacts" + (" WHERE " + " AND ".join(where) if where else "")
        rows = self._read(sql + " ORDER BY created DESC, rowid DESC LIMIT ?", (*params, int(limit)))
        return [_artifact(row) for row in rows]

    def delete_artifact(self, artifact_id: str) -> bool:
        """Forget an artifact: remove its record. True when there was one. Its files are the caller's to remove.

        Artifacts made from it keep its id in ``parents``: that list is their history, not a reference that must resolve.
        """
        return self._write(lambda conn: conn.execute("DELETE FROM artifacts WHERE id = ?", (artifact_id,)).rowcount > 0)

    def artifact_path(self, artifact: Artifact | str) -> Path:
        """The absolute path of an artifact's files."""
        item = artifact if isinstance(artifact, Artifact) else self.get_artifact(artifact)
        p = Path(item.path)
        return p if p.is_absolute() else Path(self.workspace.root) / p
