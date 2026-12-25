"""Draw pictures in a helper process, so VTK never loads in the engine and a crash while drawing cannot take it down.

``run_picture(name, ...)`` calls a public picture function by name. **Where it runs:** on a thread that runs short
commands for the engine service, in the helper; anywhere else (a job's own worker process, ``LocalEngine``, a script, a
test) in the calling process, as if it was called directly.

The helper is one process per engine process. It starts with the first picture, loads VTK once and answers one request
at a time. A request is a line of JSON; arrays travel in shared memory, and a mesh is sent once and then kept (the last
``KEPT_MESHES``). It sits in a Windows job object that closes with the engine, however the engine ends.

What can go wrong, and what the caller gets (all ``ToolMissingError``, so a client can simply try again):

- ``render_helper_lost``: it stopped while drawing. The next picture starts a new one. A helper that died between two
  pictures is replaced without a word.
- ``render_timeout``: no answer within the time limit. It is stopped, since VTK cannot be interrupted.
- ``render_busy``: pictures asked for at the same time wait in line, first come first served, up to ``QUEUE_WAIT_S``.
- ``render_out_of_memory``: the card has too little memory left for a picture of this size; nothing was drawn.
- ``render_helper_start``: it could not start. ``render_failed``: drawing itself failed, e.g. without an OpenGL driver.

A cancel (``check_cancelled`` raises) also stops the helper, at once. Drawing uses OpenGL on the card that drives the
display; the helper may not use CUDA at all (``FEA_GPU_DEVICE=none``). On a machine with one card that card also computes:
``fea.viz.card`` then lowers the edge smoothing of a picture that would take too much of the memory left on it, and
refuses one that would take too much without any.

This module imports neither VTK nor NumPy.
"""

from __future__ import annotations

import atexit
import builtins
import collections
import contextlib
import itertools
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from importlib import import_module
from typing import Any

from fea.core import errors
from fea.core.errors import FeaError, InputError, ToolMissingError

__all__ = ["PICTURE_FUNCTIONS", "RenderHelper", "close_helper", "drawing", "run_picture", "uses_helper"]

log = logging.getLogger(__name__)

#: The functions a request may name, and where they are. ``export_vtu`` draws nothing, but it loads VTK, too.
PICTURE_FUNCTIONS = {
    "render_field": "fea.viz.render", "render_views": "fea.viz.render", "render_vectors": "fea.viz.render", "render_mode_frames": "fea.viz.render",
    "render_step_frames": "fea.viz.render",
    "render_faces": "fea.viz.faces", "render_face_sheet": "fea.viz.faces", "highlight_faces": "fea.viz.faces", "choose_views": "fea.viz.faces",
    "render_setup": "fea.viz.setup", "render_mesh": "fea.viz.setup",
    "export_vtu": "fea.results.store",
}
_NO_WINDOW = frozenset({"export_vtu"})
#: The engine service runs short commands on threads with this name (``fea.engine.service``).
SERVICE_THREAD_PREFIX = "fea-call"

# ------------------------------------------------------------ defaults the owner may change
#: Longest time one picture may take once the helper has it (s). Half a million nodes take about 1 s.
REQUEST_TIMEOUT_S = 120.0
#: Longest wait for other pictures to finish (s).
QUEUE_WAIT_S = 60.0
#: Longest wait for the helper to load VTK (s); about 1.5 s on a quiet machine.
START_TIMEOUT_S = 60.0
#: How often a waiting caller looks whether it was cancelled (s).
POLL_S = 0.05
#: Meshes the helper keeps between pictures.
KEPT_MESHES = 2
#: CPU threads of the helper; drawing hardly uses them and solves need them.
HELPER_THREADS = 4
STDERR_TAIL_LINES = 40

_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VTK_SMP_MAX_THREADS", "FEA_CPU_THREADS")
_KEPT_CLASSES = ("fea.core.mesh.Mesh", "fea.mesh.surface.Tessellation")
_EOF = object()
#: One picture at a time in a process: VTK windows are not known to be safe on several threads.
_WINDOW_LOCK = threading.RLock()

CheckCancelled = Callable[[], None]


# ================================================================================ the entry point
def uses_helper() -> bool:
    """True on a thread that runs a short command for the engine service: pictures then go to the helper process."""
    return threading.current_thread().name.startswith(SERVICE_THREAD_PREFIX)


def run_picture(name: str, /, *args: Any, timeout: float = REQUEST_TIMEOUT_S, check_cancelled: CheckCancelled | None = None, **kwargs: Any) -> Any:
    """Call the picture function ``name`` where this process should draw, and return what it returns.

    ``timeout`` (s) and ``check_cancelled`` (raises to stop) hold for the helper; a picture drawn in this process
    cannot be stopped from outside.
    """
    if name not in PICTURE_FUNCTIONS:
        raise InputError(f"'{name}' is not a picture function", hint=f"one of: {', '.join(PICTURE_FUNCTIONS)}")
    if uses_helper():
        with _platform_errors():
            return _HELPER.call(name, args, kwargs, timeout=timeout, check_cancelled=check_cancelled)
    function = getattr(import_module(PICTURE_FUNCTIONS[name]), name)
    with _platform_errors() if name in _NO_WINDOW else drawing():
        return function(*args, **kwargs)


def close_helper() -> None:
    """Stop the helper process of this engine, if there is one. The next picture starts another."""
    _HELPER.close()


@contextlib.contextmanager
def drawing() -> Iterator[None]:
    """For code that calls picture functions directly: one VTK window at a time, and platform errors for a broken VTK."""
    with _WINDOW_LOCK, _platform_errors():
        yield


@contextlib.contextmanager
def _platform_errors() -> Iterator[None]:
    """A missing or broken VTK or OpenGL is a fault of the installation, not of the request."""
    try:
        yield
    except FeaError:
        raise
    except (ImportError, RuntimeError) as exc:
        log.exception("rendering failed")
        raise ToolMissingError(f"the picture could not be drawn: {exc}", code="render_failed",
                               hint="rendering needs VTK and an OpenGL driver in a logged-in Windows session; run system.doctor") from exc


# ================================================================================ the process
class _Process:
    """One running helper: the process, its job object, the threads that read its output, and the meshes it holds."""

    def __init__(self) -> None:
        from fea.engine.winjob import JobObject, spawn_in_job

        self.job = JobObject()
        self.replies: queue.Queue[Any] = queue.Queue()
        self.stderr: collections.deque[str] = collections.deque(maxlen=STDERR_TAIL_LINES)
        self.sent: list[tuple[str, weakref.ref[Any]]] = []  # token and mesh, latest use last
        try:
            self.popen = spawn_in_job(
                [sys.executable, "-P", "-m", "fea.viz.helper_main"], self.job, env=_environment(),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except BaseException:
            self.job.close()
            raise
        for target, sink in ((_read_replies, self.replies), (_read_stderr, self.stderr)):  # plain functions: no reference back to this object
            threading.Thread(target=target, args=(self.popen, sink), daemon=True, name=f"render-helper-{self.popen.pid}").start()
        # registered after the job object exists, so it runs before the job's own finalizer: that one closes the handle
        atexit.register(self.stop)

    def alive(self) -> bool:
        return self.popen.poll() is None

    def send(self, message: dict[str, Any]) -> bool:
        """False when the process is gone and did not get the message."""
        try:
            self.popen.stdin.write(json.dumps(message).encode("utf-8") + b"\n")  # type: ignore[union-attr]
            self.popen.stdin.flush()  # type: ignore[union-attr]
        except (OSError, ValueError):
            return False
        return True

    def stop(self) -> int | None:
        """Kill the process (and its launcher) and return the exit code it had by itself, if any. Safe to call twice."""
        atexit.unregister(self.stop)
        code = self.popen.poll()
        if not self.job.closed:
            self.job.terminate()
            self.job.close()
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            self.popen.wait(timeout=5.0)
        with contextlib.suppress(OSError, ValueError):
            self.popen.stdin.close()  # type: ignore[union-attr]
        return code


def _environment() -> dict[str, str]:
    env = dict(os.environ)
    own = tuple(os.path.normcase(os.path.abspath(p)) for p in {sys.prefix, sys.base_prefix})
    paths = [p for p in sys.path if p and os.path.isdir(p) and not os.path.normcase(os.path.abspath(p)).startswith(own)]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([*paths, *filter(None, [env.get("PYTHONPATH")])]))
    env["PYTHONIOENCODING"] = "utf-8"
    env["FEA_GPU_DEVICE"] = "none"
    env.update(dict.fromkeys(_THREAD_VARS, str(HELPER_THREADS)))
    return env


def _read_replies(proc: subprocess.Popen, replies: queue.Queue) -> None:
    with contextlib.suppress(OSError, ValueError):
        for line in proc.stdout:  # type: ignore[union-attr]
            replies.put(json.loads(line))
    replies.put(_EOF)


def _read_stderr(proc: subprocess.Popen, tail: collections.deque[str]) -> None:
    with contextlib.suppress(OSError, ValueError):
        for raw in proc.stderr:  # type: ignore[union-attr]
            line = raw.decode("utf-8", errors="replace").rstrip()
            if line:
                tail.append(line)
                log.debug("[render helper %d] %s", proc.pid, line)


# ================================================================================ the client
class RenderHelper:
    """The engine's side of the helper process: starts it, queues requests, notices when it stops."""

    def __init__(self, *, queue_wait: float = QUEUE_WAIT_S, start_timeout: float = START_TIMEOUT_S):
        self.queue_wait = queue_wait
        self.start_timeout = start_timeout
        self.starts = 0  # how many processes were started so far
        self._process: _Process | None = None
        self._line = threading.Condition()
        self._waiting: collections.deque[object] = collections.deque()  # the first one is being served
        self._ids = itertools.count(1)

    @property
    def pids(self) -> list[int]:
        """Process ids of the running helper: Python's launcher and the interpreter."""
        process = self._process
        return process.job.pids() if process is not None and not process.job.closed else []

    def peak_memory_bytes(self) -> int:
        """Most memory the running helper has committed so far; 0 when there is none."""
        process = self._process
        return process.job.stats()["peak_job_memory_bytes"] if process is not None and not process.job.closed else 0

    def close(self) -> None:
        """Stop the process. A picture in work fails with ``render_helper_lost``."""
        process, self._process = self._process, None
        if process is not None:
            process.stop()

    # ---------------------------------------------------------------- one request
    def call(self, name: str, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None, *, timeout: float = REQUEST_TIMEOUT_S,
             check_cancelled: CheckCancelled | None = None) -> Any:
        """Run one picture function in the helper and return its result; errors it raises are raised here again."""
        with self._turn(name, check_cancelled):
            for last_try in (False, True):
                process = self._running(check_cancelled)
                rid = next(self._ids)
                message, block, meshes = _request(process, rid, name, args, kwargs or {})
                try:
                    reply = self._answer(process, rid, name, timeout, check_cancelled) if process.send(message) else None
                finally:
                    if block is not None:
                        block.close()
                if reply is not None:
                    break
                if last_try:
                    raise self._lost(process, name)
                self._drop(process)  # it had died since the last picture and never saw this request: ask a new one
            process.sent = [(token, ref) for token, ref in meshes if token in reply["kept"]]
            if "error" in reply:
                raise _rebuilt(reply["error"])
            from fea.viz.wire import unpack

            return unpack(reply["result"], [])

    @contextlib.contextmanager
    def _turn(self, name: str, check_cancelled: CheckCancelled | None) -> Iterator[None]:
        """Wait in line; first come, first served."""
        ticket = object()
        deadline = time.monotonic() + self.queue_wait
        with self._line:
            self._waiting.append(ticket)
        try:
            while True:
                with self._line:
                    if self._waiting[0] is ticket:
                        break
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise ToolMissingError(
                            f"the picture was not started: other pictures kept the render helper busy for {self.queue_wait:.0f} s",
                            code="render_busy", hint="ask again; pictures are drawn one at a time", details={"request": name, "in_line": len(self._waiting) - 1})
                    self._line.wait(min(left, POLL_S))
                if check_cancelled is not None:
                    check_cancelled()
            yield
        finally:
            with self._line:
                self._waiting.remove(ticket)
                self._line.notify_all()

    def _running(self, check_cancelled: CheckCancelled | None) -> _Process:
        process = self._process
        if process is not None and process.alive():
            return process
        if process is not None:
            log.info("the render helper had stopped; starting another")
            self._drop(process)
        began = time.perf_counter()
        try:
            process = self._process = _Process()
        except (OSError, FeaError) as exc:
            raise ToolMissingError(f"the render helper could not be started: {exc}", code="render_helper_start", hint="run system.doctor") from exc
        self.starts += 1
        ready = self._answer(process, 0, "start", self.start_timeout, check_cancelled)
        assert ready is not None
        if "error" in ready:
            self._drop(process)
            raise _rebuilt(ready["error"])
        log.info("render helper started in %.2f s (process %s)", time.perf_counter() - began, ready["pid"])
        return process

    def _answer(self, process: _Process, rid: int, name: str, timeout: float, check_cancelled: CheckCancelled | None) -> dict[str, Any] | None:
        """The reply to one message; None when the helper was gone before it took the message.

        Anything that ends the wait early leaves a helper in an unknown state, so it is stopped.
        """
        deadline = time.monotonic() + timeout
        taken = name == "start"
        try:
            while True:
                try:
                    reply = process.replies.get(timeout=POLL_S)
                except queue.Empty:
                    if check_cancelled is not None:
                        check_cancelled()
                    if time.monotonic() > deadline:
                        starting = name == "start"
                        raise ToolMissingError(
                            f"the render helper did not {'start' if starting else f'finish {name!r}'} within {timeout:.0f} s and was stopped",
                            code="render_helper_start" if starting else "render_timeout",
                            hint="try again; for a very large model ask for fewer views or a smaller part",
                            details={"request": name, "last_output": list(process.stderr)}) from None
                    continue
                if reply is _EOF:
                    if not taken:
                        return None
                    raise self._lost(process, name)
                if reply["id"] == rid:
                    if "taken" not in reply:
                        return reply
                    taken = True
        except BaseException:
            self._drop(process)
            raise

    def _lost(self, process: _Process, name: str) -> ToolMissingError:
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.popen.wait(timeout=2.0)
        time.sleep(0.05)  # the last lines of its error output
        code = process.stop()
        tail = list(process.stderr)
        exit_text = "unknown" if code is None else str(code) if 0 <= code < 256 else f"{code & 0xFFFFFFFF:#010x}"
        log.warning("the render helper stopped during '%s' (exit code %s); last output:\n%s", name, exit_text, "\n".join(tail))
        starting = name == "start"
        return ToolMissingError(
            f"the render helper stopped while {'starting' if starting else f'working on {name!r}'} (exit code {exit_text})",
            code="render_helper_start" if starting else "render_helper_lost",
            hint="run system.doctor" if starting else "ask again; a new helper starts by itself",
            details={"request": name, "exit_code": code, "last_output": tail})

    def _drop(self, process: _Process) -> None:
        process.stop()
        if self._process is process:
            self._process = None


def _request(process: _Process, rid: int, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[dict[str, Any], Any, list[Any]]:
    """The message, the block of shared memory with its arrays, and the meshes the helper will hold after it."""
    from fea.viz.wire import pack, place

    meshes = [(token, ref) for token, ref in process.sent if ref() is not None]
    new: dict[str, Any] = {}

    def token_of(obj: Any) -> str | None:
        if f"{type(obj).__module__}.{type(obj).__qualname__}" not in _KEPT_CLASSES:
            return None
        found = next((entry for entry in meshes if entry[1]() is obj), None)
        if found is None:
            found = (f"mesh{rid}.{len(new)}", weakref.ref(obj))
            new[found[0]] = obj
        else:
            meshes.remove(found)
        meshes.append(found)
        return found[0]

    arrays: list[Any] = []
    call = pack({"args": list(args), "kwargs": kwargs}, arrays, token_of)
    meshes = meshes[-max(KEPT_MESHES, len(new)):]
    keep = {token: pack(obj, arrays) for token, obj in new.items()}
    block, where = place(arrays)
    message = {"id": rid, "function": name, **call, "keep": keep, "known": [token for token, _ in meshes],
               "block": block.name if block is not None else None, "arrays": where}
    return message, block, meshes


def _rebuilt(error: dict[str, Any]) -> Exception:
    """An error of the helper as the same kind of exception, so a caller cannot tell where the picture was drawn."""
    kind, message = error["type"], error["message"]
    cls = getattr(errors, kind, None)
    if isinstance(cls, type) and issubclass(cls, FeaError):
        return cls(message, code=error.get("code"), hint=error.get("hint"), details=error.get("details"))
    log.warning("the render helper failed:\n%s", error.get("trace", message))
    cls = getattr(builtins, kind, None)
    if isinstance(cls, type) and issubclass(cls, Exception):
        with contextlib.suppress(TypeError):
            return cls(message)
    return RuntimeError(f"{kind}: {message}")


_HELPER = RenderHelper()
