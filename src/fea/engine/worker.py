"""Run exactly one job in its own process: ``python -m fea.engine.worker --workspace W --job J``.

The scheduler starts one of these per job, so a crashing solver cannot take the engine down and a
cancel can kill the whole process tree. The worker:

1. sets the thread budget of its lane, and which GPU card it may use (``FEA_GPU_DEVICE``: the lane's card, or
   ``none`` in a CPU lane), before any numerical library loads;
2. sends stdout and stderr (its own and its children's) to ``runs/<job_id>/worker.log``;
3. imports the module that registers the command, validates the arguments and runs the handler with
   a context whose ``progress`` goes to the catalog (rate-limited) and whose ``check_cancelled``
   raises soon after a cancel request;
4. in a GPU lane: asks NVML which card the job was on and says so in the job's events, as a warning when it was not
   the lane's card (``_card_note``);
5. kills any process the command left behind, writes the result (through the command's output model, by
   alias) or the error, and exits.

Two things can stop it early: the word ``cancel``, ``interrupt`` or ``time_limit`` on stdin (sent by the scheduler),
and the cancel request recorded in the catalog (polled, so a worker started by hand also stops).
When stdin closes, the engine is gone: the worker kills its children and exits at once.

Only the standard library is imported at module level, so the scheduler can import this module
cheaply and the lane environment is in place before ``numpy`` loads.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fea.core.workspace import Workspace
    from fea.engine.store import Catalog, PendingEvent

log = logging.getLogger(__name__)

__all__ = ["WorkerContext", "kill_orphans", "kill_tree", "lane_environment", "main", "run_job"]

# ----------------------------------------------------------------------------- suggested defaults
#: Progress and log events are written to the catalog in batches, at most this often (seconds).
PROGRESS_FLUSH_SECONDS = 0.05
#: Events a job may write in a burst before the rate limit applies.
PROGRESS_BURST = 30
#: Sustained events per second once the burst is used up; events in between are dropped, never the newest.
PROGRESS_RATE = 5.0
#: Events held in memory while the catalog is slow; beyond this the oldest are dropped.
PENDING_MAX = 2000
#: Longest event message kept (characters).
EVENT_MESSAGE_MAX = 2000
#: How often the worker reads the cancel request from the catalog (seconds). Stdin is the fast path.
CANCEL_POLL_SECONDS = 0.2
#: Log records at or above this level from ``fea.*`` loggers also become job events of kind "log".
EVENT_LOG_LEVEL = logging.WARNING
#: How long a tree kill waits for the processes to be gone (seconds).
KILL_WAIT_SECONDS = 3.0
#: How many times ``kill_orphans`` looks again for processes started by a dying tree.
ORPHAN_PASSES = 3
#: Tolerance on process start times when deciding whether a process belongs to a dead worker (seconds).
ORPHAN_CLOCK_SLACK_SECONDS = 1.0
#: Thread-pool variables set from the lane's thread budget. ``FEA_CPU_THREADS`` feeds ``settings().cpu_threads``.
THREAD_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "FEA_CPU_THREADS")
#: How long a waiting thread of Intel OpenMP (MKL under CHOLMOD and MUMPS) spins before it sleeps, in milliseconds.
#: The library's own 200 ms makes two processes on the same cores burn each other's time: measured on this machine,
#: a 5 s solve took 326 s beside a CalculiX job of another engine, and 6 to 12 s with 10 ms. A job alone is as fast
#: as before; 0 (what ``OMP_WAIT_POLICY=PASSIVE`` gives) doubled its time. Set for every worker and for ``fea --local``.
WAIT_ENV = {"KMP_BLOCKTIME": "10"}
#: Libraries that size their thread pools or pick a GPU when they load.
NUMERICAL_MODULES = frozenset({"numpy", "scipy", "mkl", "warp", "cupy", "nvmath", "torch"})
#: Which card a process may use: a CUDA index in PCI order, or ``GPU_OFF``. Read by ``fea.core.config.settings()``.
GPU_DEVICE_ENV = "FEA_GPU_DEVICE"
#: The value of ``GPU_DEVICE_ENV`` that switches GPU use off for a process (``fea.core.gpu.gpu_allowed()`` is False).
GPU_OFF = "none"

EXIT_OK = 0  # a terminal state was written (whatever it is)
EXIT_USAGE = 2  # bad arguments, unknown job
EXIT_ORPHANED = 70  # the engine went away
EXIT_NOT_REPORTED = 71  # the final state could not be written
EXIT_GPU_LOST = 72  # the card was lost in the job's first run: no final state, the scheduler runs the job once more


#: Whether a worker in a GPU lane warms the GPU solver up while it starts (``Scheduler(gpu_warm_up=)`` overrides).
#: Off: measured on a 102,400-unknown cuDSS job it moves 2.0 to 2.3 s from the first solve to before the command
#: and saves nothing (job 4.9 to 5.2 s with it, 4.6 to 5.1 s without), and a GPU job that does not use cuDSS
#: starts about 1.5 s later. See ``GpuWarmUp`` for what would make it pay.
GPU_WARM_UP = False
#: The longest a command waits for that warm-up before it starts anyway (seconds). Warm caches: about 3.5 s in all;
#: the first GPU job on a machine, when CuPy compiles its kernels: about 20 s.
GPU_WARM_UP_WAIT_SECONDS = 120.0
#: How often a waiting command looks for a cancel request (seconds).
GPU_WARM_UP_POLL_SECONDS = 0.05
#: How long a worker whose job seems to have met its memory limit waits for the scheduler to say so (seconds). The
#: scheduler looks every 0.02 s; no word means that a smaller limit inside the job refused the memory.
MEMORY_WORD_SECONDS = 2.0
#: A failure is put down to a refusal of memory when the last one came at most this long before it (seconds). A program that is
#: refused memory gives up at once; a command that went on for longer had done without it.
REFUSAL_COUNTS_SECONDS = 2.0
#: How long a worker whose last refusal is older than that waits for word of a newer one (seconds): some rounds of the scheduler.
NEWER_WORD_SECONDS = 0.2


class GpuWarmUp:
    """``fea.solvers.gpu.warm_up()`` on a background thread of a GPU-lane worker.

    The first cuDSS solve of a process pays for library loads, the CUDA context and kernels (2.7 to 3.0 s against
    0.5 s for the second solve of the same system, measured). This thread pays that while the worker opens the
    catalog, imports the command and checks its arguments. The command itself starts when the warm-up has ended
    (``wait``): the two must not use the card at once. A Warp graph capture in the command makes the warm-up's
    calls fail with ``cudaErrorStreamCaptureImplicit`` (measured, 3 runs of 3).

    Because of that wait the warm-up only gains what overlaps with the worker's own start-up, which is short
    (the worker imports one command module). It would pay if it could run beside the command's work on the CPU
    (reading the mesh, assembling) and hold back only the command's first use of the card; that needs a rule in
    ``fea.core.gpu`` (one user of a card at a time in a process), which this module does not own.
    A warm-up that fails, or a machine without the GPU solver, costs the job nothing but the wait: it is
    logged and the job runs.
    """

    def __init__(self) -> None:
        self.seconds: float | None = None  # how long the warm-up took, once it has ended
        self.error: str | None = None
        self.waited = 0.0  # how long the command waited for it
        self._reported = False
        self._thread = threading.Thread(target=self._run, name="fea-gpu-warm-up", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        start = time.perf_counter()
        try:
            from fea.solvers.gpu import warm_up

            warm_up()
        except BaseException as exc:  # noqa: BLE001 - a warm-up never fails a job
            self.error = f"{type(exc).__name__}: {exc}"[:EVENT_MESSAGE_MAX]
        self.seconds = time.perf_counter() - start

    @property
    def done(self) -> bool:
        return not self._thread.is_alive()

    def wait(self, check: Any = None, *, timeout: float = GPU_WARM_UP_WAIT_SECONDS) -> bool:
        """Wait until the warm-up has ended (True) or ``timeout`` seconds have passed (False).

        ``check`` is called while waiting (the worker passes the context's cancel check; it may raise).
        """
        start = time.perf_counter()
        try:
            while self._thread.is_alive() and time.perf_counter() - start < timeout:
                if check is not None:
                    check()
                self._thread.join(GPU_WARM_UP_POLL_SECONDS)
        finally:
            self.waited += time.perf_counter() - start
        if self._thread.is_alive():
            log.warning("the GPU solver warm-up has not ended after %.0f s; going on without it", self.waited)
            return False
        if not self._reported:
            self._reported = True
            if self.error:
                log.info("no GPU solver warm-up (%s); waited %.2f s for it", self.error, self.waited)
            else:
                log.info("GPU solver warm-up: %.2f s in the background, the command waited %.2f s for it", self.seconds, self.waited)
        return True


def lane_environment(kind: str, threads: int, gpu: int | None = None) -> dict[str, str]:
    """Environment variables for a worker in a lane: its thread budget, how waiting threads wait, and its card.

    ``WAIT_ENV`` lets waiting solver threads sleep, so a job that shares cores with another process (a second
    engine, ``fea --local``) does not spin on them.
    A worker in a GPU lane gets ``FEA_GPU_DEVICE=<card>``: the card keeps its number, and ``resolve_device("cuda")``
    means that card. A worker in a CPU lane gets ``FEA_GPU_DEVICE=none``: every GPU start-up in ``fea.core.gpu``
    then raises ``ToolMissingError`` and a command with a CPU path takes it, so a CPU job cannot land on a card
    by accident. ``CUDA_VISIBLE_DEVICES`` is left as the engine has it: masking would renumber the cards.
    """
    env = dict.fromkeys(THREAD_ENV_VARS, str(max(1, int(threads))))
    env.update(WAIT_ENV)
    env[GPU_DEVICE_ENV] = str(int(gpu)) if kind == "gpu" and gpu is not None else GPU_OFF
    return env


# ----------------------------------------------------------------------------- process trees
def kill_tree(pid: int, *, include_root: bool = True, timeout: float = KILL_WAIT_SECONDS) -> list[int]:
    """Kill a process and everything it started (psutil); returns the pids that were killed."""
    import psutil

    try:
        root = psutil.Process(pid)
        procs = root.children(recursive=True)
    except psutil.Error:
        return []
    if include_root:
        procs.insert(0, root)  # the root first, so it cannot start more
    killed = []
    for proc in procs:
        try:
            proc.kill()
            killed.append(proc.pid)
        except psutil.NoSuchProcess:
            pass
        except psutil.Error as exc:
            log.warning("could not kill process %d: %s", proc.pid, exc)
    psutil.wait_procs(procs, timeout=timeout)
    return killed


def _parent_map() -> dict[int, int]:
    """Process id -> parent id for every process, from one system snapshot.

    ``psutil.process_iter(["ppid"])`` takes a whole snapshot per process on Windows, which costs
    seconds on a busy machine; psutil's own ``children()`` uses the map below for the same reason.
    """
    import psutil

    snapshot = getattr(getattr(psutil, "_psplatform", None), "ppid_map", None)
    if snapshot is not None:
        try:
            return dict(snapshot())
        except Exception:  # noqa: BLE001 - private psutil function; fall back to the public, slower way
            log.debug("psutil ppid_map failed; using process_iter", exc_info=True)
    return {p.info["pid"]: p.info["ppid"] for p in psutil.process_iter(["pid", "ppid"]) if p.info["ppid"] is not None}


def kill_orphans(parent_pids: Iterable[int], since: float, until: float | None = None) -> list[int]:
    """Kill processes whose parent was one of ``parent_pids`` and that started between ``since`` and ``until``.

    For parents that are already dead. The time window (epoch seconds) guards against a process id
    that Windows has handed to an unrelated new process.
    """
    import psutil

    parents = set(parent_pids)
    until = time.time() if until is None else until
    killed: list[int] = []
    for _ in range(ORPHAN_PASSES):  # a dying tree can still start something; look again until nothing is found
        found = []
        for pid, ppid in _parent_map().items():
            if ppid not in parents or pid in parents:
                continue
            try:
                started = psutil.Process(pid).create_time()
            except psutil.Error:
                continue
            if since - ORPHAN_CLOCK_SLACK_SECONDS <= started <= until + ORPHAN_CLOCK_SLACK_SECONDS:
                found.append(pid)
        if not found:
            break
        for child in found:
            killed += kill_tree(child)
            parents.add(child)
    return killed


# ----------------------------------------------------------------------------- control channel
class _Control:
    """Reads the scheduler's words from stdin: ``cancel``, ``interrupt``, ``time_limit <limit> <used>``,
    ``memory_limit <used>``; end of file means the engine died."""

    def __init__(self) -> None:
        self.cancel = threading.Event()
        self.interrupted = False
        self.time_limit: tuple[float, float] | None = None  # the limit the job was stopped at and the time it had taken (seconds)
        self.memory_refused = threading.Event()  # a process of this job was refused memory at the job's cap ...
        self.memory_used = 0  # ... when the job had taken this much (bytes)
        self.memory_refused_at = 0.0  # when the word of the last refusal came (time.monotonic)
        self.on_engine_gone: Any = None  # set by run_job once it can clean up
        fd = os.dup(0)  # private copy; children must not inherit the control pipe
        nul = os.open(os.devnull, os.O_RDONLY)
        os.dup2(nul, 0)
        os.close(nul)
        threading.Thread(target=self._read, args=(fd,), name="fea-worker-control", daemon=True).start()

    def _read(self, fd: int) -> None:
        try:
            with open(fd, "rb", buffering=0) as pipe:
                for raw in iter(pipe.readline, b""):
                    word = raw.strip().decode("ascii", "replace")
                    if word == "interrupt":
                        self.interrupted = True
                        self.cancel.set()
                    elif word == "cancel":
                        self.cancel.set()
                    elif word.startswith("time_limit "):
                        limit, used = word.split()[1:3]
                        self.time_limit = (float(limit), float(used))
                        self.cancel.set()
                    elif word.startswith("memory_limit "):
                        self.memory_used, self.memory_refused_at = int(word.split()[1]), time.monotonic()
                        self.memory_refused.set()
        except OSError:
            pass
        # End of file: the engine process is gone and nobody will collect this worker.
        self.interrupted = True
        self.cancel.set()
        handler = self.on_engine_gone
        if handler is not None:
            handler()
        os._exit(EXIT_ORPHANED)


# ----------------------------------------------------------------------------- reporting
class _Reporter:
    """Buffers events and writes them from one background thread at a bounded rate; also polls the cancel request."""

    def __init__(self, catalog: Catalog, job_id: str, cancel: threading.Event):
        self._catalog = catalog
        self._job_id = job_id
        self._cancel = cancel
        self._lock = threading.Lock()
        self._pending: list[PendingEvent] = []
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._tokens = float(PROGRESS_BURST)
        self._refilled = time.monotonic()
        self.dropped = 0
        self._thread = threading.Thread(target=self._run, name="fea-worker-report", daemon=True)
        self._thread.start()

    def add(self, kind: str, fraction: float | None, message: str) -> None:
        """Queue one event; never blocks on the catalog."""
        from fea.engine.store import now_iso

        with self._lock:
            self._pending.append((now_iso(), kind, fraction, str(message)[:EVENT_MESSAGE_MAX]))
            if len(self._pending) > PENDING_MAX:
                cut = len(self._pending) - PENDING_MAX // 2
                del self._pending[:cut]
                self.dropped += cut
        self._wake.set()

    def _run(self) -> None:
        last_flush = 0.0
        next_poll = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            if now >= next_poll:
                self._poll_cancel()
                next_poll = now + CANCEL_POLL_SECONDS
            if self._pending:
                due = last_flush + PROGRESS_FLUSH_SECONDS
                if now >= due:
                    self._flush()
                    last_flush = time.monotonic()
                else:  # more events arriving meanwhile join the same batch
                    self._stop.wait(max(min(due, next_poll) - now, 0.0))
            else:
                self._wake.clear()
                if not self._pending:
                    self._wake.wait(max(next_poll - now, 0.0))

    def _poll_cancel(self) -> None:
        try:
            if not self._cancel.is_set() and self._catalog.cancel_requested(self._job_id):
                self._cancel.set()
        except Exception:  # noqa: BLE001 - reporting must never kill the job
            log.exception("could not read the cancel request")

    def _flush(self) -> None:
        with self._lock:
            batch, self._pending = self._pending, []
        now = time.monotonic()
        self._tokens = min(float(PROGRESS_BURST), self._tokens + (now - self._refilled) * PROGRESS_RATE)
        self._refilled = now
        allowed = int(self._tokens)
        if len(batch) <= allowed:
            keep = batch
        elif allowed >= 1:  # over the rate: keep the oldest that fit and always the newest
            keep = batch[: allowed - 1] + batch[-1:]
            self.dropped += len(batch) - len(keep)
        else:  # no budget right now: hold on to the newest and try again shortly
            keep = []
            self.dropped += len(batch) - 1
            with self._lock:
                self._pending.insert(0, batch[-1])
        self._tokens -= len(keep)
        if keep:
            try:
                self._catalog.add_events(self._job_id, keep)
            except Exception:  # noqa: BLE001 - reporting must never kill the job
                log.exception("could not write %d job events", len(keep))

    def close(self) -> list[PendingEvent]:
        """Stop the thread and return the events still unwritten (for the job's final transaction)."""
        from fea.engine.store import now_iso

        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=10.0)
        with self._lock:
            rest, self._pending = self._pending, []
        keep = rest[-PROGRESS_BURST:]
        self.dropped += len(rest) - len(keep)
        if self.dropped:
            keep.append(
                (now_iso(), "log", None, f"{self.dropped} progress events were not recorded (rate limit of {PROGRESS_RATE:g} per second)")
            )
        return keep


class _EventLogHandler(logging.Handler):
    """Copies warnings and errors from ``fea.*`` loggers into the job's events."""

    def __init__(self, reporter: _Reporter):
        super().__init__(level=EVENT_LOG_LEVEL)
        self._reporter = reporter

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._reporter.add("log", None, f"{record.levelname.lower()}: {record.getMessage()}")
        except Exception:  # noqa: BLE001
            self.handleError(record)


class WorkerContext:
    """The ``Context`` a command handler gets inside a worker process."""

    def __init__(self, workspace: Workspace, job_id: str, reporter: _Reporter, cancel: threading.Event, lane: str | None = None,
                 memory_limit_bytes: int | None = None):
        self.workspace = workspace
        self.job_id: str | None = job_id
        self.lane = lane
        #: The memory cap this whole job runs under; None for none. A command that starts a program with a cap of its own stays below it.
        self.memory_limit_bytes = memory_limit_bytes
        self.own_reason = False  # the command ended with an error that no lack of memory brings about
        self.failed_at = 0.0  # when the command raised its error (time.monotonic)
        self._reporter = reporter
        self._cancel = cancel

    def progress(self, fraction: float | None, message: str = "") -> None:
        """Report progress (0..1, or None when unknown); cheap enough to call inside loops."""
        self._reporter.add("progress", fraction, message)

    def check_cancelled(self) -> None:
        """Raise ``JobCancelled`` once a cancel (or an engine stop) was requested."""
        if self._cancel.is_set():
            from fea.core.errors import JobCancelled

            raise JobCancelled("the job was cancelled")


# ----------------------------------------------------------------------------- one job
def _capture_output(path: Path) -> None:
    """Point file descriptors 1 and 2 at the log, so C libraries and child processes are captured too."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001 - a closed or missing stream is fine
            pass
    with open(path, "ab", buffering=0) as log_file:
        os.dup2(log_file.fileno(), 1)
        os.dup2(log_file.fileno(), 2)
    sys.stdout = open(1, "w", encoding="utf-8", errors="backslashreplace", buffering=1, closefd=False)  # noqa: SIM115
    sys.stderr = open(2, "w", encoding="utf-8", errors="backslashreplace", buffering=1, closefd=False)  # noqa: SIM115


def _load_command(name: str, modules: Sequence[str]) -> Any:
    """Import what registers the command (the hinted modules first, then every ``fea.commands`` module)."""
    import importlib

    from fea.engine import registry

    problems = []
    for module in modules:
        try:
            importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001 - reported below if the command is still missing
            problems.append(f"{module}: {type(exc).__name__}: {exc}")
            log.exception("could not import %s", module)
    if name not in registry.REGISTRY and all(spec.tool_name != name for spec in registry.REGISTRY.values()):
        try:
            registry.load_commands()
        except Exception as exc:  # noqa: BLE001 - one broken command module must not hide the others
            problems.append(f"fea.commands: {type(exc).__name__}: {exc}")
            log.exception("could not import every command module")
    try:
        return registry.get_command(name)
    except Exception as exc:
        if problems and hasattr(exc, "details"):
            exc.details = {**exc.details, "import_errors": problems}
        raise


def _execute(
    ctx: WorkerContext, catalog: Catalog, job: Any, modules: Sequence[str], control: _Control | None, log_path: Path,
    warm_up: GpuWarmUp | None = None,
):
    """Run the command; returns (state, result, error). Never raises."""
    import traceback

    from fea.core.errors import (
        FeaError,
        GateFailure,
        InputError,
        JobCancelled,
        NotSupportedError,
        ToolMissingError,
    )
    from fea.engine import limits
    from fea.engine.gpu_loss import lost_gpu_error
    from fea.engine.registry import error_json, result_json, validate_args
    from fea.engine.store import now_iso

    try:
        spec = _load_command(job.command, modules)
        model = validate_args(spec, job.args)  # stored by alias when the job was submitted; InputError if they do not fit
        ctx.check_cancelled()  # a cancel that arrived while this process was starting
        if warm_up is not None:
            warm_up.wait(ctx.check_cancelled)  # the command and the warm-up never use the card at once
        catalog.set_runtime(job.id, handler_started=now_iso())
        return "succeeded", result_json(spec, spec.handler(ctx, model)), None
    except JobCancelled:
        if control is not None and control.interrupted:
            return "interrupted", None, _interrupted_error("the engine stopped while this job was running")
        if control is not None and control.time_limit is not None:
            return "failed", None, limits.time_error(*control.time_limit, lane=ctx.lane, log=str(log_path))
        return "cancelled", None, None
    except FeaError as exc:
        ctx.failed_at = time.monotonic()
        if (lost := lost_gpu_error(exc)) is not None:
            return "failed", None, error_json(lost)
        log.error("the command failed: %s: %s", exc.code, exc.message)
        ctx.own_reason = isinstance(exc, (InputError, NotSupportedError, ToolMissingError, GateFailure))
        return "failed", None, error_json(exc)
    except MemoryError:
        traceback.print_exc()
        return "failed", None, limits.memory_error(ctx.memory_limit_bytes, _committed_bytes(), lane=ctx.lane, log=str(log_path))
    except BaseException as exc:  # noqa: BLE001 - a job must always end with a recorded state
        ctx.failed_at = time.monotonic()
        if (lost := lost_gpu_error(exc)) is not None:
            return "failed", None, error_json(lost)
        # the record names an incident; the exception's text and traceback go to this job's log under that id
        return "failed", None, error_json(
            exc, what=f"job {job.id} ({job.command}) failed unexpectedly", details={"log": str(log_path)},
        )


def _committed_bytes() -> int | None:
    """The most memory this process had committed at one time (the resident size where Windows does not tell)."""
    import psutil

    try:
        info = psutil.Process().memory_info()
    except psutil.Error:
        return None
    return int(getattr(info, "peak_pagefile", 0) or info.rss)


def _memory_refused(control: _Control, limit: int, job_object: str | None) -> int | None:
    """What the job had taken when a process of it was refused memory at the job's cap; None when none was.

    The refused process is often a program the command started, so nothing in this process shows it. The scheduler holds
    the job object and says so; it is waited for only when the job's peak shows that a request went past the cap.
    ``job_object``: its name, by which this process can ask for that peak.
    """
    if not control.memory_refused.is_set():
        if sys.platform != "win32" or job_object is None:
            return None
        try:
            from fea.engine.winjob import named_job_memory

            seen = named_job_memory(job_object)
        except Exception:  # noqa: BLE001 - only an addition to what the command reported
            log.debug("the memory of this job could not be read", exc_info=True)
            return None
        if seen is None or seen[1] <= limit or not control.memory_refused.wait(MEMORY_WORD_SECONDS):
            return None
    return control.memory_used


def _refused_before(control: _Control, failed_at: float) -> bool:
    """Whether the last refusal of memory came so shortly before the command failed that it can be the reason."""
    since = failed_at - REFUSAL_COUNTS_SECONDS
    if control.memory_refused_at < since:  # the word of a second refusal may still be on its way
        time.sleep(NEWER_WORD_SECONDS)
    return control.memory_refused_at >= since


def _cuda_loaded() -> bool:
    """Whether the CUDA driver is loaded in this process: without it the process has used no card."""
    if sys.platform != "win32":
        return False
    import ctypes

    probe = ctypes.WinDLL("kernel32").GetModuleHandleW
    probe.argtypes, probe.restype = [ctypes.c_wchar_p], ctypes.c_void_p
    return bool(probe("nvcuda.dll"))


def _card_note(card: int) -> str | None:
    """What NVML says about the card this job was on; None when the job used none, or NVML does not list it.

    The lane's card is told and not enforced (``lane_environment``), so a command that opens a card by itself can land on
    another one, and take the memory of the job that runs there. Asked while this process still holds its CUDA state.
    """
    if not _cuda_loaded():
        return None
    try:
        import psutil

        from fea.engine.gpus import cards_in_use

        used = cards_in_use([os.getpid(), *(p.pid for p in psutil.Process().children(recursive=True))])
    except Exception:  # noqa: BLE001 - a remark about a job never fails it
        log.debug("NVML could not say which card this job used", exc_info=True)
        return None
    if not used:
        log.info("NVML lists no process of this job on a card")
        return None
    if used == [card]:
        return f"NVML lists this job on GPU {card}, the card of its lane"
    return (f"warning: this job was given GPU {card}, and NVML lists it on GPU {', '.join(map(str, used))}: "
            "a card that is opened other than through fea.core.gpu is not held to the lane")


def _interrupted_error(message: str) -> dict[str, Any]:
    return {"code": "interrupted", "message": message, "hint": "submit the job again"}


def run_job(
    workspace_root: str | Path,
    job_id: str,
    *,
    lane: str | None = None,
    modules: Sequence[str] = (),
    control: _Control | None = None,
    capture: bool = True,
    notes: Sequence[str] = (),
    warm_up: GpuWarmUp | None = None,
    memory_limit_bytes: int | None = None,
    memory_job: str | None = None,
    gpu_run: int | None = None,
    card: int | None = None,
) -> int:
    """Run one job from the catalog of a workspace and record its outcome; returns the process exit code.

    ``warm_up``: a GPU solver warm-up that is already running; the command waits for it (see ``GpuWarmUp``).
    ``memory_limit_bytes``: the cap the scheduler put on the job, for messages and for programs the command starts.
    ``memory_job``: the name of the Windows job object that holds this cap (``_memory_refused``).
    ``gpu_run``: 1 when the scheduler will run the job again should its card be lost (``EXIT_GPU_LOST`` asks for that,
    and the job stays ``running``), 2 in that second run; None when a loss ends the job.
    ``card``: the card of the GPU lane, held against what NVML lists when the command has ended.
    """
    import faulthandler

    from fea.core.errors import NotFoundError
    from fea.core.workspace import Workspace
    from fea.engine import limits
    from fea.engine.gpu_loss import GPU_LOST
    from fea.engine.store import Catalog

    workspace = Workspace(Path(workspace_root))
    run_dir = workspace.run_dir(job_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "worker.log"
    if capture:
        _capture_output(log_path)
    faulthandler.enable()  # a hard crash leaves a Python traceback in the log
    logging.basicConfig(
        level=os.environ.get("FEA_LOG_LEVEL", "INFO"), stream=sys.stderr, force=True,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    log.info("worker pid %d: job %s, lane %s", os.getpid(), job_id, lane)

    catalog = Catalog(workspace)
    try:
        job = catalog.get_job(job_id)
    except NotFoundError:
        log.error("no job with id '%s' in %s", job_id, catalog.path)
        return EXIT_USAGE
    if job.state == "queued":  # started by hand, not by the scheduler
        job = catalog.claim_job(job_id, lane or "manual") or catalog.get_job(job_id)
    if job.state != "running":
        log.warning("job %s is %s; nothing to do", job_id, job.state)
        return EXIT_OK
    catalog.set_runtime(job_id, worker_pid=os.getpid())

    cancel = control.cancel if control is not None else threading.Event()
    reporter = _Reporter(catalog, job_id, cancel)
    forward = _EventLogHandler(reporter)
    logging.getLogger("fea").addHandler(forward)
    for note in notes:
        reporter.add("log", None, note)

    def engine_gone() -> None:  # runs on the control thread, then the process exits
        kill_tree(os.getpid(), include_root=False, timeout=0.5)
        try:
            catalog.finish_job(job_id, "interrupted", error=_interrupted_error("the engine process went away while this job was running"))
        except Exception:  # noqa: BLE001 - the next engine start marks the job
            log.exception("could not record the interruption")

    if control is not None:
        control.on_engine_gone = engine_gone

    ctx = WorkerContext(workspace, job_id, reporter, cancel, lane, memory_limit_bytes)
    state, result, error = _execute(ctx, catalog, job, modules, control, log_path, warm_up)
    logging.getLogger("fea").removeHandler(forward)
    if warm_up is not None and not warm_up.done:  # the command never started: do not leave while a thread is in the driver
        warm_up.wait()
    if card is not None and (error or {}).get("code") != GPU_LOST and (note := _card_note(card)):
        reporter.add("log", None, note)
    from fea.engine.local import close_pooled_solvers

    close_pooled_solvers()  # the idle MUMPS and CHOLMOD processes of this job end in an orderly way, not by the kill below
    try:
        left = kill_tree(os.getpid(), include_root=False)  # the tree is gone before the final state is written
        if left:
            # MPI, OpenMP and solver helpers often outlive their command by a moment: worth a line in the log of someone
            # who looks for one, but it reads like a fault under a job that went well
            log.debug("killed %d process(es) the command left running", len(left))
    except Exception:  # noqa: BLE001
        log.exception("could not clean up child processes")
    if control is not None and memory_limit_bytes and state in ("succeeded", "failed"):
        used = _memory_refused(control, memory_limit_bytes, memory_job)  # for a job that succeeds the scheduler's event says it
        if used is not None and error is not None and error["code"] not in ("out_of_memory", "job_time_limit", GPU_LOST):
            if ctx.own_reason or not _refused_before(control, ctx.failed_at):
                error = limits.with_refused_memory(memory_limit_bytes, used, error)
            else:
                error = limits.refused_memory_error(memory_limit_bytes, used, error, lane=lane, log=str(log_path))
    if error is not None and error["code"] == GPU_LOST:
        if gpu_run == 1 and not cancel.is_set() and _ask_for_another_run(catalog, job_id, error, reporter):
            catalog.close()
            return EXIT_GPU_LOST
        if gpu_run == 2:
            error["message"] += "; this was the second run, after the card was lost in the first one too"
            error.setdefault("details", {})["runs"] = 2
    try:
        catalog.finish_job(job_id, state, result=result, error=error, events=reporter.close())
    except Exception:  # noqa: BLE001 - the scheduler reports a worker that died without a state
        log.exception("could not record the final state '%s'", state)
        return EXIT_NOT_REPORTED
    finally:
        catalog.close()
    log.info("job %s finished: %s", job_id, state)
    return EXIT_OK


def _ask_for_another_run(catalog: Catalog, job_id: str, error: dict[str, Any], reporter: _Reporter) -> bool:
    """Say in the job's events why it starts again; False when that could not be written (the loss then ends the job)."""
    from fea.engine.store import now_iso

    told = (now_iso(), "log", None, f"{error['message']}. The job is run once more, in a new worker process: this one cannot use the card any more")
    log.warning("%s", told[3])
    try:
        return catalog.add_events(job_id, [*reporter.close(), told])
    except Exception:  # noqa: BLE001
        log.exception("could not record that the job starts again")
        return False


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m fea.engine.worker", description="Run one job from a workspace catalog.")
    parser.add_argument("--workspace", required=True, help="workspace folder (holds catalog.sqlite)")
    parser.add_argument("--job", required=True, help="job id")
    parser.add_argument("--lane", default=None, help="lane name, e.g. cpu-0")
    parser.add_argument("--lane-kind", default="cpu", choices=("cpu", "gpu"))
    parser.add_argument("--threads", type=int, default=None, help="thread budget of the lane")
    parser.add_argument("--gpu", type=int, default=None, help="CUDA device (PCI order) of a GPU lane")
    parser.add_argument("--gpu-warm-up", action="store_true", help="in a GPU lane: warm the GPU solver up while the worker starts")
    parser.add_argument("--gpu-run", type=int, choices=(1, 2), default=None,
                        help="1: leave with exit code 72 when the card is lost, to be run once more; 2: that second run")
    parser.add_argument("--memory-limit", type=int, default=None, metavar="BYTES", help="the memory cap the job runs under (told, not set here)")
    parser.add_argument("--memory-job", default=None, metavar="NAME", help="name of the Windows job object that holds this cap")
    parser.add_argument("--import", dest="imports", action="append", default=[], metavar="MODULE",
                        help="module that registers the command (repeatable)")
    parser.add_argument("--control-stdin", action="store_true", help="read 'cancel' and 'interrupt' from stdin; exit when it closes")
    parser.add_argument("--no-capture", action="store_true", help="leave stdout and stderr alone (for running by hand)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``python -m fea.engine.worker``."""
    args = _parser().parse_args(argv)
    notes: list[str] = []
    if args.threads is not None:
        env = lane_environment(args.lane_kind, args.threads, args.gpu)
        late = sorted(key for key, value in env.items() if os.environ.get(key) != value)
        loaded = sorted(NUMERICAL_MODULES & sys.modules.keys())
        if late and loaded:  # the scheduler normally passes the same values in the process environment
            notes.append(f"warning: {', '.join(loaded)} loaded before {', '.join(late)} were set; they may not apply")
        os.environ.update(env)
    control = _Control() if args.control_stdin else None

    from fea.core.config import apply_runtime_env

    apply_runtime_env()
    warm_up = GpuWarmUp() if args.gpu_warm_up and args.lane_kind == "gpu" and args.gpu is not None else None
    return run_job(
        args.workspace, args.job, lane=args.lane, modules=args.imports, control=control,
        capture=not args.no_capture, notes=notes, warm_up=warm_up,
        memory_limit_bytes=args.memory_limit, memory_job=args.memory_job, gpu_run=args.gpu_run, card=args.gpu if args.lane_kind == "gpu" else None,
    )


if __name__ == "__main__":
    sys.exit(main())
