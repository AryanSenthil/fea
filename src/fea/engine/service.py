"""The engine service: the real implementation of the ``Engine`` seam.

``EngineService`` owns the workspace catalog and the scheduler. Jobs are durable rows; each runs in
its own worker process in a lane. Short commands run through ``call`` in a thread of the engine
process. MCP, HTTP and the CLI use only the ``Engine`` methods; an MCP task is a view of a job here.

    with EngineService(workspace) as engine:
        job = engine.submit("study.run", {...}, idempotency_key="...")
        done = engine.wait(job.id)

One engine process serves a workspace at a time (the lock file ``Workspace.lock_path`` enforces it). What a
previous engine process left behind is dealt with in ``start``: a job found ``running`` becomes
``interrupted`` (its worker died with that engine: every worker sits in a kill-on-close job object); a job
found ``queued`` stays queued and runs (``queued_on_restart="requeue"``, the default) or becomes
``interrupted`` (``"interrupt"``). Folders that crashed work left in the workspace are removed.

Every ``Engine`` method, and ``start``, ``stop`` and ``wait_events``, may be called from any thread at any
time. Jobs, events and idempotency keys live in the catalog, where every change is one transaction.

This module, and everything it imports, stays light: no Warp, CuPy, VTK, OCP or Gmsh in the engine process.
"""

from __future__ import annotations

import atexit
import logging
import os
import sys
import threading
import time
import weakref
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from fea.core.errors import FeaError, InputError, ToolMissingError
from fea.core.workspace import Workspace
from fea.engine.api import JobEvent, JobRecord, JobState, check_idempotency_key
from fea.engine.limits import check_memory_limit, check_time_limit, machine_time_limit
from fea.engine.local import IDLE_SOLVERS, close_pooled_solvers, gpu_turn, lost_gpu_named
from fea.engine.registry import CommandSpec, LocalContext, check_output, get_command, validate_args
from fea.engine.removal import delete_tree
from fea.engine.scheduler import CANCEL_GRACE_SECONDS, STOP_GRACE_SECONDS, LaneSpec, Scheduler, default_lanes
from fea.engine.store import Catalog

log = logging.getLogger(__name__)

__all__ = ["EngineService"]

# ----------------------------------------------------------------------------- suggested defaults
#: Threads that run short commands (``call``) inside the engine process.
CALL_THREADS = 8
#: ``wait`` looks at the catalog this often (seconds); the scheduler also wakes it when a worker exits.
WAIT_POLL_SECONDS = 0.05
#: What happens at start to jobs a previous engine process left queued: "requeue" or "interrupt".
QUEUED_ON_RESTART: Literal["requeue", "interrupt"] = "requeue"
#: Packages the engine process must never import; workers may.
HEAVY_PACKAGES = frozenset({"warp", "cupy", "vtk", "vtkmodules", "pyvista", "OCP", "gmsh", "nvmath"})
#: Folders in ``<workspace>/runs`` that a crashed tool leaves behind; removed when the engine starts.
RUN_LEFTOVER_PATTERNS: tuple[str, ...] = ("tetwild-*",)
#: What ``job.remove`` calls the folder of a removed job until it is deleted; one that could not be deleted then goes at the next start.
REMOVED_JOB_FOLDERS = ".job_*.deleting"
#: What a leftover is called while it is deleted; one that could not be deleted completely is tried again at the next start.
REMOVING_PREFIX = ".removing-"
#: Short commands (``call``) run on threads whose names start with this. Code that must know whether it is
#: inside the engine service asks for it (the render helper does).
CALL_THREAD_PREFIX = "fea-call"
_CALL_THREAD_PREFIX = CALL_THREAD_PREFIX  # the name this had before it was public
_LOCK_OFFSET = 1 << 20  # the locked byte sits past the text, so others can still read who holds it


class _WorkspaceLock:
    """An exclusive OS file lock on the workspace; the operating system drops it when the process dies."""

    def __init__(self, path: Path):
        self.path = path
        self._file: Any = None

    def acquire(self) -> None:
        f = open(self.path, "a+b")  # noqa: SIM115 - held open for the life of the service
        try:
            if sys.platform == "win32":
                import msvcrt

                f.seek(_LOCK_OFFSET)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            f.seek(0)
            holder = f.read(200).decode("utf-8", "replace").strip()
            f.close()
            raise FeaError(
                f"another engine process is already serving the workspace {self.path.parent}" + (f" ({holder})" if holder else ""),
                code="engine_already_running",
                hint="use that engine, or stop it first (`fea stop` with the FEA_STATE_DIR it was started with, or Ctrl+C in its window), "
                     "or pick another workspace",
            ) from exc
        f.seek(0)
        f.truncate()
        f.write(f"pid {os.getpid()}, started {time.strftime('%Y-%m-%d %H:%M:%S')}".encode())
        f.flush()
        self._file = f

    def release(self) -> None:
        f, self._file = self._file, None
        if f is None:
            return
        try:
            f.seek(0)
            f.truncate()
            if sys.platform == "win32":
                import msvcrt

                f.seek(_LOCK_OFFSET)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        finally:
            f.close()


def _module_level_imports(body: list[Any]) -> Iterator[Any]:
    import ast

    for node in body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        elif isinstance(node, ast.Try):
            for part in (node.body, node.orelse, node.finalbody, *(h.body for h in node.handlers)):
                yield from _module_level_imports(part)
        elif isinstance(node, ast.If) and "TYPE_CHECKING" not in ast.dump(node.test):
            yield from _module_level_imports(node.body)
            yield from _module_level_imports(node.orelse)


def heavy_imports(module: str, _seen: set[str] | None = None) -> list[str]:
    """Heavy packages that importing ``module`` would load, found by reading module-level imports (``fea.*`` is followed).

    Nothing new is imported except clean parent packages. Modules already loaded are not looked at.
    """
    import ast
    import importlib.util

    seen = set() if _seen is None else _seen
    if not module or module in seen or module in sys.modules:
        return []
    seen.add(module)
    found = heavy_imports(module.rpartition(".")[0], seen)  # the parent package's __init__ runs first
    if found:
        return found
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError, AttributeError):
        return []
    if spec is None or not spec.origin or not spec.origin.endswith(".py"):
        return []
    package = module if spec.submodule_search_locations is not None else module.rpartition(".")[0]
    tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
    for node in _module_level_imports(tree.body):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            try:
                base = importlib.util.resolve_name("." * node.level + (node.module or ""), package) if node.level else node.module
            except (ImportError, ValueError):
                continue
            names = [base, *(f"{base}.{alias.name}" for alias in node.names)] if base else []
        for name in names:
            root = name.split(".")[0]
            if root in HEAVY_PACKAGES:
                found.append(root)
            elif root == "fea":
                found += heavy_imports(name, seen)
    return sorted(set(found))


def heavy_loaded() -> list[str]:
    """Heavy packages this process has loaded already (should stay empty in the engine process)."""
    return sorted({name.partition(".")[0] for name in list(sys.modules)} & HEAVY_PACKAGES)


class EngineService:
    """Durable jobs, lanes and worker processes behind the ``Engine`` seam."""

    def __init__(
        self,
        workspace: Workspace | str | Path,
        *,
        lanes: Sequence[LaneSpec] | None = None,
        cancel_grace_seconds: float = CANCEL_GRACE_SECONDS,
        queued_on_restart: Literal["requeue", "interrupt"] = QUEUED_ON_RESTART,
        call_threads: int = CALL_THREADS,
        load_commands: bool = True,
        gpu_warm_up: bool | None = None,
        job_time_limit_s: float | None = None,
    ):
        if queued_on_restart not in ("requeue", "interrupt"):
            raise InputError(f"queued_on_restart must be 'requeue' or 'interrupt', not {queued_on_restart!r}")
        self.workspace = (workspace if isinstance(workspace, Workspace) else Workspace(Path(workspace))).ensure()
        self.catalog = Catalog(self.workspace)
        self.lanes: tuple[LaneSpec, ...] = tuple(default_lanes() if lanes is None else lanes)
        self.queued_on_restart = queued_on_restart
        self.recovered: dict[str, list[str]] = {"interrupted": [], "requeued": []}  # what the last start() found
        self._changed = threading.Condition()
        self._scheduler = Scheduler(
            self.catalog, self.lanes, cancel_grace_seconds=cancel_grace_seconds, on_change=self._notify_waiters,
            gpu_warm_up=gpu_warm_up,  # None: the worker module's default
            time_limit_s=machine_time_limit()[0] if job_time_limit_s is None else job_time_limit_s,  # 0: none, whatever the settings say
        )
        self._load_commands = load_commands
        self._call_threads = max(1, int(call_threads))
        self._pool: ThreadPoolExecutor | None = None
        self._pool_lock = threading.Lock()
        self._lock = _WorkspaceLock(self.workspace.lock_path)
        self._lifecycle = threading.RLock()  # start and stop, one at a time
        self._started = False
        self._at_exit: Any = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> EngineService:
        """Take the workspace, settle what a previous engine left behind, and start scheduling. Returns the engine."""
        with self._lifecycle:
            return self._start()

    def _start(self) -> EngineService:
        if self._started:
            return self
        self._lock.acquire()
        try:
            if self._load_commands:
                from fea.engine.registry import load_commands

                load_commands()  # one that does not import ends the start: an engine that lacks commands would look like a whole one
                heavy = heavy_loaded()
                if heavy:
                    log.warning(
                        "the engine process has loaded %s: command modules must import such packages inside their handlers",
                        ", ".join(heavy),
                    )
            self._clean_partial_results()
            self.recovered = self._scheduler.recover(queued=self.queued_on_restart)
            self._clean_run_leftovers()  # after recover(): no worker of the previous engine is alive now
            if self.recovered["interrupted"] or self.recovered["requeued"]:
                log.info(
                    "after restart: %d job(s) marked interrupted, %d kept in the queue",
                    len(self.recovered["interrupted"]), len(self.recovered["requeued"]),
                )
            self._scheduler.start()
        except BaseException:
            self._lock.release()
            raise
        self._started = True
        ref = weakref.ref(self)

        def stop_at_exit() -> None:
            service = ref()
            if service is not None:
                service.stop(grace=0.0)

        self._at_exit = stop_at_exit
        atexit.register(stop_at_exit)
        return self

    def stop(self, grace: float | None = None) -> None:
        """Stop the engine. Running jobs get ``grace`` seconds to stop, then their process trees are killed; none survives.

        Running jobs end as ``interrupted``; queued jobs stay queued in the catalog for the next start.
        """
        with self._lifecycle:
            if not self._started:
                return
            self._started = False
            if self._at_exit is not None:
                atexit.unregister(self._at_exit)
                self._at_exit = None
            self._scheduler.stop(STOP_GRACE_SECONDS if grace is None else grace)
            with self._pool_lock:
                pool, self._pool = self._pool, None
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
            self._close_render_helper()
            close_pooled_solvers()  # idle solver processes a short command left in this process
            self._notify_waiters()
            self.catalog.close()
            self._lock.release()

    def close(self) -> None:
        """Same as ``stop`` (the name every engine has; see ``fea.engine.api.close_engine``)."""
        self.stop()

    @staticmethod
    def _close_render_helper() -> None:
        """Stop the picture helper process of this engine, if one was started (``fea.viz.helper``)."""
        helper = sys.modules.get("fea.viz.helper")  # never imported here: no helper was started
        if helper is None:
            return
        try:
            helper.close_helper()
        except Exception:  # noqa: BLE001 - stopping the engine must not fail on a helper
            log.exception("the render helper could not be closed")

    def __enter__(self) -> EngineService:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @property
    def started(self) -> bool:
        return self._started

    def status(self) -> dict[str, Any]:
        """Lanes, what runs in them, and job counts by state."""
        return {
            "workspace": str(self.workspace.root), "started": self._started, "queued_on_restart": self.queued_on_restart,
            "jobs": self.catalog.count_jobs(), "heavy_packages_loaded": heavy_loaded(), **self._scheduler.status(),
        }

    def _notify_waiters(self) -> None:
        with self._changed:
            self._changed.notify_all()

    def _clean_partial_results(self) -> None:
        """Remove leftovers of result saves that a crash interrupted (the result store knows how)."""
        module = "fea.results.store"
        try:
            heavy = heavy_imports(module)
            if heavy:
                log.warning("partial results were not cleaned: importing %s would load %s into the engine", module, ", ".join(heavy))
                return
            from fea.results.store import clean_partial

            removed = clean_partial(self.workspace)
            if removed:
                log.info("removed %d partial result folder(s)", removed)
        except ImportError:
            log.debug("%s is not available; partial results were not cleaned", module)
        except Exception:  # noqa: BLE001 - housekeeping must not keep the engine down
            log.exception("cleaning partial results failed")

    def _clean_run_leftovers(self) -> int:
        """Remove folders a crashed tool left in ``<workspace>/runs`` (``RUN_LEFTOVER_PATTERNS``) and
        those of removed jobs that could not be deleted (``REMOVED_JOB_FOLDERS``); how many. A link among them is
        removed itself. One that cannot be removed is logged and never keeps the engine down.

        The mesher fTetWild works in ``runs/tetwild-<id>`` and removes it itself; when the engine is killed, the
        worker dies with it and the folder stays. A folder that is in use (a process in this workspace that is
        not a job of this engine) cannot be renamed on Windows: it is left alone.
        """
        removed = 0
        runs = self.workspace.root / "runs"
        try:
            folders = [p for pattern in (f"{REMOVING_PREFIX}*", *RUN_LEFTOVER_PATTERNS, REMOVED_JOB_FOLDERS)
                       for p in runs.glob(pattern) if p.is_dir() or p.is_junction()]  # a junction to nowhere is no folder
        except OSError:
            return 0
        for folder in folders:
            trash = folder
            if not folder.name.startswith(REMOVING_PREFIX):
                trash = folder.with_name(f"{REMOVING_PREFIX}{folder.name}")
                try:
                    folder.rename(trash)  # fails while a process has the folder as its working directory or a file open in it
                except OSError as exc:
                    log.info("left %s alone: it is in use (%s)", folder, exc)
                    continue
            try:
                gone = delete_tree(trash)
            except Exception:  # noqa: BLE001 - housekeeping must not keep the engine down
                log.exception("removing %s failed", trash)
                continue
            if gone:
                removed += 1
            else:
                log.warning("could not remove all of %s", trash)
        if removed:
            log.info("removed %d leftover folder(s) from %s", removed, runs)
        return removed

    # ------------------------------------------------------------------ short commands
    def _prepare_call(self, command: str, args: BaseModel | dict[str, Any]) -> tuple[CommandSpec, Any]:
        spec = get_command(command)
        if spec.long_running:
            raise InputError(
                f"'{spec.name}' is a long-running command and cannot be called directly",
                hint="submit it as a job (Engine.submit), then wait for it or poll the job",
                details={"command": spec.name},
            )
        return spec, validate_args(spec, args)  # wrong arguments: InputError, here and nowhere else

    def _executor(self) -> ThreadPoolExecutor:
        with self._pool_lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=self._call_threads, thread_name_prefix=CALL_THREAD_PREFIX)
            return self._pool

    def _run_call(self, spec: CommandSpec, model: Any) -> Any:
        """Run a short command on this thread; its output comes back through its output model."""
        context = LocalContext(self.workspace, lanes=self.lanes)
        if not spec.needs_gpu(model):
            with IDLE_SOLVERS.command():  # solver processes it leaves idle here are closed after a quiet time
                return check_output(spec, spec.handler(context, model))
        with lost_gpu_named(), gpu_turn(), IDLE_SOLVERS.command():  # one command at a time on a card inside this process
            return check_output(spec, spec.handler(context, model))

    def call(self, command: str, args: BaseModel | dict[str, Any]) -> Any:
        """Run a short command now in a thread of the engine process and return its output.

        The caller's thread only waits. A server with an event loop should use ``call_async`` so the
        loop keeps running. Commands marked ``long_running`` are refused: submit them.
        """
        spec, model = self._prepare_call(command, args)
        if threading.current_thread().name.startswith(CALL_THREAD_PREFIX):
            return self._run_call(spec, model)  # already on a call thread: do not wait on the pool from inside it
        return self._executor().submit(self._run_call, spec, model).result()

    async def call_async(self, command: str, args: BaseModel | dict[str, Any]) -> Any:
        """``call`` for code running in an event loop: the command runs in a thread and the loop is not blocked."""
        import asyncio

        spec, model = self._prepare_call(command, args)
        return await asyncio.get_running_loop().run_in_executor(self._executor(), self._run_call, spec, model)

    # ------------------------------------------------------------------ jobs
    def submit(
        self,
        command: str,
        args: BaseModel | dict[str, Any],
        *,
        idempotency_key: str | None = None,
        exclusive: bool | None = None,
        time_limit_s: float | None = None,
        memory_limit_gb: float | None = None,
    ) -> JobRecord:
        """Queue a command as a durable job. The same ``idempotency_key`` returns the job it was first used for.

        The job is routed by its arguments: to a GPU lane when ``spec.needs_gpu(args)``, else to a CPU lane. A command that
        can also do without a card (``spec.gpu_optional``) takes a CPU lane when this engine has no GPU lane.
        It takes every lane when ``spec.needs_exclusive(args)``; ``exclusive=True`` or ``False`` overrides that
        for this job (see ``fea.engine.scheduler`` for what an exclusive job gets and when it starts).
        ``time_limit_s`` and ``memory_limit_gb`` are this job's own limits (``fea.engine.limits``): None leaves the
        machine's settings in force, 0 means none. More memory than the machine has is refused.
        """
        if not self._started:
            raise FeaError("the engine service is not running", code="engine_not_running", hint="call start() first")
        spec = get_command(command)
        key = check_idempotency_key(idempotency_key)
        model = validate_args(spec, args)
        time_limit, memory_limit = check_time_limit(time_limit_s), check_memory_limit(memory_limit_gb)
        lane_kind = "gpu" if spec.needs_gpu(model) else "cpu"
        kinds = {lane.kind for lane in self.lanes}
        if lane_kind == "gpu" and spec.gpu_optional and "gpu" not in kinds:
            lane_kind = "cpu"
        if lane_kind not in kinds:
            raise ToolMissingError(
                f"this job of '{spec.name}' needs a {lane_kind.upper()} lane and this engine has none",
                hint="start the engine with such a lane (see fea.engine.scheduler.default_lanes)",
            )
        job, created = self.catalog.create_job(
            spec.name, model.model_dump(mode="json", by_alias=True), lane_kind=lane_kind,  # type: ignore[arg-type]
            idempotency_key=key, exclusive=spec.needs_exclusive(model) if exclusive is None else bool(exclusive),
            time_limit_s=time_limit, memory_limit_bytes=memory_limit,
        )
        if created:
            self._scheduler.notify()
        return job

    def get_job(self, job_id: str, *, with_events: bool = False) -> JobRecord:
        """One job, from the catalog."""
        return self.catalog.get_job(job_id, with_events=with_events)

    def list_jobs(self, *, state: JobState | None = None, limit: int = 50) -> list[JobRecord]:
        """Jobs, newest first."""
        return self.catalog.list_jobs(state=state, limit=limit)

    def cancel(self, job_id: str) -> JobRecord:
        """Ask a job to stop. A queued job is cancelled at once; a running one is told, then killed after the grace period."""
        job = self.catalog.request_cancel(job_id)
        self._scheduler.notify()
        self._notify_waiters()
        return job

    def wait(self, job_id: str, timeout: float | None = None) -> JobRecord:
        """Block until the job is in a terminal state or the timeout passes; return its record either way."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            job = self.catalog.get_job(job_id)
            if job.done:
                return job
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return job
            with self._changed:
                self._changed.wait(WAIT_POLL_SECONDS if remaining is None else min(WAIT_POLL_SECONDS, remaining))

    def events(self, job_id: str, after: int = 0) -> list[JobEvent]:
        """Events of a job with ``seq > after``."""
        return self.catalog.events(job_id, after)

    def wait_events(self, job_id: str, after: int = 0, timeout: float | None = None) -> list[JobEvent]:
        """Events with ``seq > after``, waiting up to ``timeout`` seconds for the first of them.

        Returns as soon as there is one. An empty list means the timeout passed, or the job has finished and has
        nothing newer. Workers write events from their own processes, so this looks at the catalog every
        ``WAIT_POLL_SECONDS`` (one indexed read) and at once when the scheduler reports a change.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            events = self.catalog.events(job_id, after)
            if events:
                return events
            if self.catalog.get_job(job_id).done:
                return self.catalog.events(job_id, after)  # whatever was written between the two reads
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return []
            if not self._started:
                return []  # the engine was stopped: nobody will write another event
            with self._changed:
                self._changed.wait(WAIT_POLL_SECONDS if remaining is None else min(WAIT_POLL_SECONDS, remaining))
