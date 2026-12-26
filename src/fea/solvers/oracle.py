"""MUMPS and CHOLMOD through a worker process in the oracle environment.

Neither library imports in the main environment (no Windows wheels), so each solver owns one long-lived
worker (``oracle_worker.py``) running under the oracle environment's Python. Requests travel over the
worker's stdin/stdout as small JSON frames; matrices and right-hand sides travel through named shared
memory blocks that this side creates and always closes, on success and on error.

The worker starts on first use, is reused for every factorization of the solver, and is restarted when
it dies. On Windows it is placed in a job object that kills it when this process ends, and the worker
also exits when its stdin closes or when this process disappears, so no orphan survives.
"""

from __future__ import annotations

import collections
import ctypes
import itertools
import json
import logging
import os
import queue
import secrets
import struct
import subprocess
import threading
import time
import weakref
from multiprocessing import shared_memory
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp

from fea.core.config import settings
from fea.core.errors import FeaError, InputError, NotSupportedError, SolverError, ToolMissingError
from fea.solvers.options import OPTIONS

if TYPE_CHECKING:
    from fea.engine.affinity import Lane
    from fea.engine.winjob import JobObject

log = logging.getLogger(__name__)
worker_log = logging.getLogger(__name__ + ".worker")

WORKER_SCRIPT = Path(__file__).with_name("oracle_worker.py")
#: Seconds to wait for a new worker to import NumPy, SciPy and the solver DLLs.
WORKER_START_TIMEOUT_S = 120.0
#: Seconds ``close`` waits for a graceful exit before it kills the worker.
SHUTDOWN_GRACE_S = 1.0
#: Seconds to wait for short requests (free, stats, info).
SHORT_REQUEST_TIMEOUT_S = 60.0
#: Worker stderr lines kept for error messages.
STDERR_TAIL_LINES = 60
#: MUMPS orderings: "metis"/"nesdis" are computed by CHOLMOD and passed as PERM_IN; the rest run inside MUMPS.
MUMPS_ORDERINGS = ("metis", "nesdis", "auto", "amd", "amf", "qamd", "scotch", "pord")
#: Default MUMPS ordering. The conda-forge win-64 MUMPS has no METIS inside, and AMD-type orderings give
#: about 1.6x more factor entries and 2.7x more flops on 3D P2 elasticity (106k dofs, measured).
DEFAULT_MUMPS_ORDERING = "metis"
CHOLMOD_ORDERINGS = ("default", "best", "metis", "nesdis", "amd", "colamd", "natural")
#: CHOLMOD factorizes an indefinite matrix only as a simplicial LDL^T: one thread, no BLAS, no pivoting.
#: It is not run above this operation count (the sum of the squared column counts of the factor) unless
#: the solver was created with ``ldl_max_flops=None``. Measured rate: about 1.7e9 per second (24 s at
#: 45,000 unknowns of 3D elasticity, 86 s at 86,490), so the default allows about five minutes.
DEFAULT_CHOLMOD_LDL_MAX_FLOPS = 5.0e11
#: Largest matrix order the worker's 32-bit MUMPS and CHOLMOD index arrays can address.
MAX_ORDER = 2**31 - 1
#: Largest reply frame accepted from the worker (replies are small JSON; arrays travel through shared memory).
MAX_FRAME_BYTES = 64 * 1024 * 1024
SHM_PREFIX = "fea_oracle_"

_HEADER = struct.Struct("<I")
_EOF = object()
_shm_counter = itertools.count()
#: Names of the last 4096 shared-memory blocks this process created: a rolling history that tests walk to
#: look each block up by name. It says nothing about blocks older than that; ``outstanding_shm_names``
#: is the exact record of what is still open.
_created_shm_names: collections.deque[str] = collections.deque(maxlen=4096)
#: Names of the blocks that were created and not yet released, however long ago.
_outstanding_shm: set[str] = set()
_shm_lock = threading.Lock()


def outstanding_shm_names() -> list[str]:
    """Names of the shared-memory blocks this process created and has not released (none between calls)."""
    with _shm_lock:
        return sorted(_outstanding_shm)


class _ReaderFailure:
    """Put on the reply queue by the reader thread when it cannot go on; ``message`` says why."""

    def __init__(self, message: str):
        self.message = message


# --------------------------------------------------------------------------------------------------
# Shared memory


class _SharedBlock:
    """A named shared-memory block that this process creates, fills, and always closes and unlinks."""

    def __init__(self, nbytes: int):
        name = f"{SHM_PREFIX}{os.getpid()}_{next(_shm_counter)}_{secrets.token_hex(4)}"
        self.shm = shared_memory.SharedMemory(name=name, create=True, size=max(int(nbytes), 1), track=False)
        self.name = name
        with _shm_lock:
            _created_shm_names.append(name)
            _outstanding_shm.add(name)

    def view(self, shape: tuple, dtype: np.dtype, order: str = "C") -> np.ndarray:
        return np.ndarray(shape, dtype=dtype, buffer=self.shm.buf, order=order)

    def release(self) -> None:
        if self.shm is None:
            return
        shm, self.shm = self.shm, None
        try:
            shm.close()
        finally:
            try:
                shm.unlink()  # no-op on Windows, where the mapping ends with its last handle
            except FileNotFoundError:
                pass
            with _shm_lock:
                _outstanding_shm.discard(self.name)


def _put_array(arr: np.ndarray, blocks: list[_SharedBlock]) -> dict:
    """Copy ``arr`` into a new block (appended to ``blocks``) and describe it for the worker."""
    arr = np.ascontiguousarray(arr)
    block = _SharedBlock(arr.nbytes)
    blocks.append(block)
    view = block.view(arr.shape, arr.dtype)
    view[...] = arr
    del view
    return {"name": block.name, "shape": list(arr.shape), "dtype": arr.dtype.str}


# --------------------------------------------------------------------------------------------------
# Windows job object: the OS kills the worker when this process ends, however it ends


def _kill_on_close_job(pid: int) -> int | None:
    """Put process ``pid`` in a new job object that kills it when the returned handle closes."""
    if os.name != "nt":
        return None

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(f, ctypes.c_uint64) for f in ("r", "w", "o", "rb", "wb", "ob")]

    class BASIC(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class EXTENDED(ctypes.Structure):
        _fields_ = [
            ("Basic", BASIC),
            ("Io", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = ctypes.c_void_p
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    job = k32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = EXTENDED()
    info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    proc = k32.OpenProcess(0x0100 | 0x0001, False, pid)  # PROCESS_SET_QUOTA | PROCESS_TERMINATE
    ok = bool(proc) and k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
    ok = ok and k32.AssignProcessToJobObject(job, proc)
    if proc:
        k32.CloseHandle(proc)
    if not ok:
        log.warning(
            "could not put the oracle worker in a kill-on-close job (error %s)", ctypes.get_last_error()
        )
        k32.CloseHandle(job)
        return None
    return int(job)


def _close_handle(handle: int | None) -> None:
    if handle and os.name == "nt":
        k32 = ctypes.WinDLL("kernel32")
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle(ctypes.c_void_p(handle))


def _terminate(proc: subprocess.Popen | None, job: int | None) -> None:
    """Kill the worker now and release its job handle (used by close and by the finalizer)."""
    if proc is not None and proc.poll() is None:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except OSError, subprocess.TimeoutExpired:
            pass
    _close_handle(job)  # kill-on-close: ends the worker even if kill failed
    if proc is not None:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass


# --------------------------------------------------------------------------------------------------
# The worker process


class OracleWorker:
    """One worker process in the oracle environment, started lazily and restarted after a crash.

    With ``job`` and/or ``lane`` the process starts through ``fea.engine.winjob.spawn_in_job``: inside the
    caller's job object and pinned to the CPU lane. The worker's own kill-on-close job then nests below it.
    """

    def __init__(self, threads: int, *, job: JobObject | None = None, lane: Lane | None = None):
        self.threads = int(threads)
        self._outer_job = job
        self._lane = lane
        self.generation = 0
        self.hello: dict[str, Any] = {}
        self._proc: subprocess.Popen | None = None
        self._job: int | None = None
        self._replies: queue.Queue = queue.Queue()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=STDERR_TAIL_LINES)
        self._lock = threading.RLock()
        self._ids = itertools.count(1)
        self._deferred_frees: list[tuple[int, int]] = []
        self._finalizer: weakref.finalize | None = None
        self._closed = False

    # -- lifecycle ---------------------------------------------------------------------------------

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def ensure_started(self) -> None:
        """Start the worker if it is not running (a dead one is replaced by a new generation)."""
        with self._lock:
            if self._closed:
                raise SolverError("this solver was closed", hint="create a new solver")
            if self.alive():
                return
            if self._proc is not None:
                self._discard()
            self._start()

    def _start(self) -> None:
        s = settings()
        python = s.require_oracle()
        env = s.oracle_process_env()
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[var] = str(self.threads)
        env.setdefault("MKL_THREADING_LAYER", "INTEL")
        cmd = [
            str(python),
            "-I",
            str(WORKER_SCRIPT),
            "--threads",
            str(self.threads),
            "--parent-pid",
            str(os.getpid()),
        ]
        pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            if self._outer_job is None and self._lane is None:
                proc = subprocess.Popen(cmd, env=env, creationflags=flags, **pipes)
            else:
                from fea.engine.winjob import JobObject, spawn_in_job

                if self._outer_job is None:
                    self._outer_job = JobObject()  # a lane needs a job; kept for later restarts
                proc = spawn_in_job(
                    cmd, self._outer_job, env=env, lane=self._lane, creationflags=flags, **pipes
                )
        except OSError as exc:
            raise ToolMissingError(
                f"could not start the oracle worker: {exc}",
                hint="check the oracle environment (pixi install in oracle/)",
            ) from exc
        # From here on the process exists. Whatever fails before its greeting arrives (no thread to be had,
        # an interrupt, a worker that cannot import its libraries), it is ended and forgotten: a live
        # process that nobody listens to would make the next request wait for ever.
        self._proc, self._job = proc, None
        try:
            self._job = _kill_on_close_job(proc.pid)
            self._replies = queue.Queue()
            self._stderr_tail.clear()
            self.generation += 1
            self._deferred_frees = []
            threading.Thread(
                target=self._read_replies,
                args=(proc, self._replies),
                daemon=True,
                name=f"oracle-out-{proc.pid}",
            ).start()
            threading.Thread(  # a static target: the threads must not keep this object alive
                target=self._read_stderr,
                args=(proc, self._stderr_tail),
                daemon=True,
                name=f"oracle-err-{proc.pid}",
            ).start()
            if self._finalizer is not None:
                self._finalizer.detach()
            self._finalizer = weakref.finalize(self, _terminate, proc, self._job)
            hello = self._wait(0, WORKER_START_TIMEOUT_S, "start")
        except SolverError as exc:
            self._abandon(proc)
            raise ToolMissingError(
                f"the oracle worker did not start: {exc.message}",
                hint="check that the oracle environment imports numpy, scipy and sksparse",
                details=exc.details,
            ) from exc
        except BaseException:
            self._abandon(proc)
            raise
        self.hello = hello
        log.info(
            "oracle worker pid %s started (generation %s, %s threads)",
            proc.pid,
            self.generation,
            self.threads,
        )

    def _discard(self) -> None:
        """Forget a dead or abandoned process."""
        proc, job = self._proc, self._job
        self._proc, self._job = None, None
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None
        _terminate(proc, job)

    def _abandon(self, proc: subprocess.Popen) -> None:
        """End ``proc`` if it is still the current process (a failed wait has already discarded it)."""
        if self._proc is proc:
            self._discard()
        else:
            _terminate(proc, None)

    def kill(self) -> None:
        """Kill the worker immediately (its factorizations are lost), also while a request is in flight.

        The process is ended first, without the request lock: a request that is waiting for its reply
        holds that lock, and it is the one to interrupt. It then fails with ``oracle_worker_lost``.
        """
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        with self._lock:
            if self._proc is proc:  # unless the interrupted request has cleaned up, or a new worker started
                self._discard()

    def close(self) -> None:
        """Stop the worker: graceful shutdown if it is idle, a kill otherwise. Safe to call twice."""
        self._closed = True
        if not self._lock.acquire(timeout=0.05):
            _terminate(self._proc, None)  # busy in another thread: that request then fails cleanly
            self._lock.acquire()
        try:
            proc = self._proc
            if proc is not None and proc.poll() is None:
                try:
                    self._send({"id": next(self._ids), "cmd": "shutdown"})
                    proc.wait(timeout=SHUTDOWN_GRACE_S)
                except OSError, ValueError, subprocess.TimeoutExpired, SolverError:
                    pass
            self._discard()
        finally:
            self._lock.release()

    # -- I/O threads -------------------------------------------------------------------------------

    @staticmethod
    def _read_replies(proc: subprocess.Popen, replies: queue.Queue) -> None:
        """Reader thread: decode reply frames into ``replies``. However it ends, ``_EOF`` is the last item,
        preceded by a ``_ReaderFailure`` when the channel itself failed (a reply that cannot be decoded, a
        frame length that is not of this protocol), so that no request waits for a reader that is gone."""
        stream = proc.stdout
        try:
            while True:
                try:
                    header = stream.read(_HEADER.size)
                    if len(header) < _HEADER.size:
                        break
                    (length,) = _HEADER.unpack(header)
                    if length > MAX_FRAME_BYTES:
                        replies.put(_ReaderFailure(
                            f"a reply frame of {length} bytes (limit {MAX_FRAME_BYTES}): the channel is out of step"
                        ))  # fmt: skip
                        break
                    payload = stream.read(length)
                except OSError, ValueError:  # the pipe was closed under the reader
                    break
                if len(payload) < length:
                    break
                reply = json.loads(payload.decode("utf-8"))
                if not isinstance(reply, dict):
                    replies.put(_ReaderFailure(f"a reply that is not a JSON object ({type(reply).__name__})"))
                    break
                replies.put(reply)
        except Exception as exc:  # noqa: BLE001 - RecursionError, MemoryError, bad JSON: reported, never silent
            replies.put(_ReaderFailure(f"{type(exc).__name__}: {exc}"))
        finally:
            replies.put(_EOF)

    @staticmethod
    def _read_stderr(proc: subprocess.Popen, tail: collections.deque) -> None:
        try:
            for raw in proc.stderr:
                line = raw.decode("utf-8", errors="replace").rstrip()
                if line:
                    tail.append(line)
                    worker_log.debug("[pid %s] %s", proc.pid, line)
        except OSError, ValueError:
            pass

    # -- requests ----------------------------------------------------------------------------------

    def _send(self, message: dict) -> None:
        payload = json.dumps(message).encode("utf-8")
        stream = self._proc.stdin
        stream.write(_HEADER.pack(len(payload)) + payload)
        stream.flush()

    def _lost(self, what: str) -> SolverError:
        proc = self._proc
        code = proc.poll() if proc is not None else None
        if proc is not None and code is None:
            try:
                code = proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                code = None
        time.sleep(0.05)  # let the stderr reader catch the last lines
        tail = "\n".join(self._stderr_tail)
        self._discard()
        return SolverError(
            f"the oracle worker stopped during '{what}' (exit code {code})"
            + (f"; last output:\n{tail}" if tail else ""),
            code="oracle_worker_lost",
            hint="its factorizations are gone; factorize again (a new worker starts automatically)",
            details={"exit_code": code, "stderr_tail": tail},
        )

    def _wait(self, rid: int, timeout: float | None, what: str) -> dict:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            try:
                reply = self._replies.get(timeout=0.25)
            except queue.Empty:
                if deadline is not None and time.monotonic() > deadline:
                    self._discard()
                    raise SolverError(
                        f"the oracle worker did not answer '{what}' within {timeout:.0f} s",
                        code="oracle_worker_timeout",
                    ) from None
                continue
            if reply is _EOF:
                raise self._lost(what)
            if isinstance(reply, _ReaderFailure):
                self._discard()
                raise SolverError(
                    f"the reply channel of the oracle worker failed during '{what}': {reply.message}",
                    code="oracle_worker_lost",
                    hint="its factorizations are gone; factorize again (a new worker starts automatically)",
                    details={"reader_error": reply.message},
                )
            if reply.get("id") != rid:
                log.warning("dropping a stale oracle reply %s (waiting for %s)", reply.get("id"), rid)
                continue
            if reply.get("ok"):
                return reply.get("result", {})
            raise _map_error(reply.get("error", {}), what)

    def request(
        self, cmd: str, timeout: float | None = None, *, generation: int | None = None, **fields: Any
    ) -> dict:
        """Send one command and wait for its reply (serialized; any interruption kills the worker).

        With ``generation`` the request targets factors of that worker generation and never starts a
        new worker: if that worker is gone, it fails with ``oracle_worker_lost``.
        """
        return self.request_tagged(cmd, timeout, generation=generation, **fields)[0]

    def request_tagged(
        self, cmd: str, timeout: float | None = None, *, generation: int | None = None, **fields: Any
    ) -> tuple[dict, int]:
        """As ``request``, plus the generation of the worker that answered, read under the same lock.

        Factor ids restart at 1 in every worker, so an id means something only together with its
        generation; reading ``self.generation`` after the lock is released could name a later worker.
        """
        with self._lock:
            if generation is None:
                self.ensure_started()
            elif generation != self.generation or not self.alive():
                raise SolverError(
                    "the oracle worker that held this factorization has stopped",
                    code="oracle_worker_lost",
                    hint="factorize again (a new worker starts automatically)",
                )
            self._flush_deferred_frees()
            return self._roundtrip(cmd, timeout, fields), self.generation

    def _roundtrip(self, cmd: str, timeout: float | None, fields: dict) -> dict:
        rid = next(self._ids)
        try:
            try:
                self._send({"id": rid, "cmd": cmd, **fields})
            except OSError, ValueError, AttributeError:
                raise self._lost(cmd) from None
            return self._wait(rid, timeout, cmd)
        except FeaError:
            raise
        except BaseException:
            # Interrupted while sending or waiting: the worker may be working on a request whose reply
            # nobody will read (a factor that no wrapper owns), so it is discarded and a new one starts.
            self._discard()
            raise

    def defer_free(self, generation: int, factor_id: int) -> None:
        """Queue a free from a finalizer (no locking, no I/O); sent before the next request."""
        self._deferred_frees.append((generation, factor_id))

    def _flush_deferred_frees(self) -> None:
        queued, self._deferred_frees = self._deferred_frees, []
        pending = [fid for gen, fid in queued if gen == self.generation]
        if pending:
            self._roundtrip("free", SHORT_REQUEST_TIMEOUT_S, {"factor_ids": pending})


def _map_error(error: dict, what: str) -> FeaError:
    """Turn a worker error reply into an engine error with the worker's message."""
    message = error.get("message", "unknown worker error")
    code = error.get("code", "solver_error")
    details = dict(error.get("details") or {})
    details["worker_error_kind"] = error.get("kind")
    hints = {
        "not_positive_definite": "factorize with positive_definite=False (MUMPS LDL^T with pivoting), or check the supports",
        "matrix_singular": "the model is probably under-constrained: check supports and rigid-body modes",
        "factorization_breakdown": "CHOLMOD's LDL^T does not pivot, so a zero pivot does not prove the matrix "
        "singular: use MUMPS (LDL^T with pivoting) to decide",
        "out_of_memory": "use a coarser mesh",
        "factor_lost": "factorize again",
    }
    if details.get("limited_by") == "limit":  # the caller's own limit, not the machine, is what stopped it
        hints["out_of_memory"] = f"use a coarser mesh, or raise the memory limit ({OPTIONS} cpu_solver_memory_limit_gib)"
    hint = details.pop("hint", None) or hints.get(code)
    if code == "invalid_input":
        return InputError(message, hint=hint, details=details)
    if code == "pattern_mismatch":
        return InputError(message, code=code, hint=hint or "factorize the new matrix instead", details=details)
    if code == "not_supported":
        return NotSupportedError(message, hint=hint, details=details)
    return SolverError(f"{what}: {message}", code=code, hint=hint, details=details)


# --------------------------------------------------------------------------------------------------
# Factorization and solvers


class OracleFactorization:
    """A factor that lives in the worker. ``solve`` and ``free`` follow the ``Factorization`` protocol."""

    def __init__(
        self,
        worker: OracleWorker,
        factor_id: int,
        n: int,
        exact: bool,
        stats: dict[str, Any],
        *,
        generation: int | None = None,
        options: dict[str, Any] | None = None,
    ):
        """``generation`` is the worker generation that made the factor (``request_tagged`` returns it with
        the reply). None reads the worker's current one, which is right only while no other thread can
        have restarted the worker since the factorization. ``options`` are the solver options the factor
        was made with; ``refactorize`` sends them again (the memory limit)."""
        self.n = n
        self.exact = exact
        self.stats = stats
        self._options = dict(options or {})
        self._worker = worker
        self._generation = worker.generation if generation is None else int(generation)
        self._id = factor_id
        self._freed = False
        self._finalizer = weakref.finalize(self, worker.defer_free, self._generation, factor_id)

    def solve(self, b: np.ndarray) -> np.ndarray:
        """Solve A x = b for b of shape (n,) or (n, k); returns float64 x of the same shape."""
        if self._freed:
            raise SolverError("this factorization was freed", code="factor_lost", hint="factorize again")
        b = np.asarray(b)
        if b.ndim not in (1, 2) or b.shape[0] != self.n:
            raise InputError(f"right-hand side has shape {b.shape}; expected ({self.n},) or ({self.n}, k)")
        if np.iscomplexobj(b):
            raise NotSupportedError("complex right-hand sides are not supported by the oracle solvers")
        k = 1 if b.ndim == 1 else b.shape[1]
        if k == 0:
            return np.zeros(b.shape, dtype=np.float64)
        t0 = time.perf_counter()
        block = _SharedBlock(self.n * k * 8)
        try:
            view = block.view((self.n, k), np.float64, order="F")
            view[...] = b.reshape(self.n, k)
            t1 = time.perf_counter()
            spec = {"name": block.name, "shape": [self.n, k], "dtype": "<f8"}
            reply = self._worker.request("solve", generation=self._generation, factor_id=self._id, rhs=spec)
            t2 = time.perf_counter()
            x = np.array(view, dtype=np.float64, order="C")
            del view
        finally:
            block.release()
        t3 = time.perf_counter()
        timings = self.stats.setdefault("timings", {})
        timings["solve"] = float(reply.get("solve_s", t2 - t1))
        timings["solve_roundtrip"] = t3 - t0
        self.stats["last_nrhs"] = k
        return x.reshape(b.shape)

    def refactorize(self, A_new: sp.spmatrix) -> OracleFactorization:
        """Factorize new values on the same sparsity pattern, keeping the worker's analysis; returns self.

        MUMPS repeats only its numerical factorization (ordering and symbolic analysis are kept), CHOLMOD
        its numerical Cholesky. Refused, with this factor still usable, for another sparsity pattern
        (``InputError``, code ``pattern_mismatch``) and for a CHOLMOD LDL^T factor (``NotSupportedError``:
        factorize anew, which tries the fast Cholesky first). After any other failure (a breakdown, a matrix
        that is no longer positive definite, a lost worker) this factor is gone, as after ``free``.
        """
        if self._freed:
            raise SolverError("this factorization was freed", code="factor_lost", hint="factorize again")
        fmt, A, n, nnz = _checked_matrix(A_new)
        if n != self.n:
            raise InputError(f"the new matrix has order {n}, the factorized one {self.n}", code="pattern_mismatch",
                             hint="factorize the new matrix instead")  # fmt: skip
        t0 = time.perf_counter()
        blocks: list[_SharedBlock] = []
        try:
            arrays = _put_matrix(A, nnz, blocks)
            t1 = time.perf_counter()
            reply = self._worker.request("refactorize", generation=self._generation, factor_id=self._id,
                                         format=fmt, n=n, nnz=nnz, arrays=arrays, options=self._options)  # fmt: skip
        except FeaError as exc:
            if not exc.details.get("factor_kept"):  # the worker freed it, or the worker itself is gone
                self._freed = True
                self._finalizer.detach()
            raise
        finally:
            for block in blocks:
                block.release()
        t2 = time.perf_counter()
        stats = _standard_shapes(reply["stats"])
        stats["nnz_matrix"] = nnz
        timings = stats.setdefault("timings", {})
        timings["transfer"] = t1 - t0
        timings["total"] = t2 - t0
        self.stats = stats
        return self

    def free(self) -> None:
        """Release the factor in the worker. Safe to call twice and after the worker died."""
        if self._freed:
            return
        self._freed = True
        self._finalizer.detach()
        try:
            self._worker.request(
                "free", SHORT_REQUEST_TIMEOUT_S, generation=self._generation, factor_ids=[self._id]
            )
        except SolverError as exc:
            if exc.code != "oracle_worker_lost":  # a lost worker took the factor with it
                log.warning("freeing oracle factor %s failed: %s", self._id, exc)

    def __enter__(self) -> OracleFactorization:
        return self

    def __exit__(self, *exc: object) -> None:
        self.free()


def _as_square_compressed(A: Any) -> tuple[str, sp.sparray | sp.spmatrix]:
    if not sp.issparse(A):
        raise InputError("the oracle solvers take a SciPy sparse matrix", hint="pass a CSR or CSC matrix")
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise InputError(f"matrix must be square and non-empty, got shape {A.shape}")
    if np.iscomplexobj(A.data):
        raise NotSupportedError("complex matrices are not supported by the oracle solvers")
    if A.shape[0] > MAX_ORDER:
        raise InputError(
            f"matrix order {A.shape[0]} is above {MAX_ORDER}, the largest the oracle solvers can index",
            hint="MUMPS and CHOLMOD are built with 32-bit integers here",
        )
    fmt = A.format if A.format in ("csr", "csc") else "csr"
    if A.format != fmt:
        A = A.tocsr()
    return fmt, A


def _checked_matrix(A: Any) -> tuple[str, Any, int, int]:
    """Format, matrix, order and number of stored entries of a matrix that may go to the worker."""
    fmt, A = _as_square_compressed(A)
    n = A.shape[0]
    # SciPy allows index and value arrays longer than the stored entries (spare capacity after an
    # in-place edit); only the first ``indptr[-1]`` are the matrix, and only those are sent.
    nnz = int(A.indptr[-1])
    if len(A.indptr) != n + 1 or nnz < 0 or len(A.indices) < nnz or len(A.data) < nnz:
        raise InputError(
            f"the sparse matrix is inconsistent: {len(A.indptr)} pointers for order {n}, {nnz} entries "
            f"declared, {len(A.indices)} indices and {len(A.data)} values stored"
        )
    return fmt, A, n, nnz


def _put_matrix(A: Any, nnz: int, blocks: list[_SharedBlock]) -> dict[str, dict]:
    """The three compressed arrays in shared memory (the blocks are the caller's to release)."""
    return {
        "indptr": _put_array(A.indptr, blocks),
        "indices": _put_array(A.indices[:nnz], blocks),
        "data": _put_array(np.asarray(A.data[:nnz], dtype=np.float64), blocks),
    }


def _standard_shapes(stats: dict[str, Any]) -> dict[str, Any]:
    """JSON has no tuples: give the inertia entries the shape the ``Factorization`` contract names."""
    for key in ("inertia", "inertia_unverified"):
        if isinstance(stats.get(key), list):
            stats[key] = tuple(int(v) for v in stats[key])
    return stats


class _OracleSolver:
    """Shared plumbing for the MUMPS and CHOLMOD front ends."""

    name = "oracle"
    _backend = ""

    def __init__(self, threads: int | None, job: JobObject | None = None, lane: Lane | None = None):
        if threads is None:
            threads = lane.threads if lane is not None else settings().cpu_threads
        self.threads = int(threads)
        if self.threads < 1:
            raise InputError("threads must be at least 1")
        self._worker = OracleWorker(self.threads, job=job, lane=lane)
        self._closed = False

    def _options(self) -> dict[str, Any]:
        return {}

    def _exact(self) -> bool:
        return True

    def factorize(
        self, A: sp.spmatrix, *, symmetric: bool = True, positive_definite: bool = True
    ) -> OracleFactorization:
        """Analyse and factorize A in the worker (symmetric: one triangle is read, symmetry is not checked)."""
        kind = "general" if not symmetric else ("spd" if positive_definite else "sym")
        fmt, A, n, nnz = _checked_matrix(A)
        self._check_kind(kind)
        options = self._options()
        t0 = time.perf_counter()
        blocks: list[_SharedBlock] = []
        try:
            arrays = _put_matrix(A, nnz, blocks)
            t1 = time.perf_counter()
            reply, generation = self._worker.request_tagged(
                "factorize",
                backend=self._backend,
                kind=kind,
                format=fmt,
                n=n,
                nnz=nnz,
                arrays=arrays,
                options=options,
            )
        finally:
            for block in blocks:
                block.release()
        t2 = time.perf_counter()
        stats = _standard_shapes(reply["stats"])
        stats["nnz_matrix"] = nnz
        timings = stats.setdefault("timings", {})
        timings["transfer"] = t1 - t0
        timings["total"] = t2 - t0
        return OracleFactorization(
            self._worker, int(reply["factor_id"]), n, self._exact(), stats, generation=generation, options=options
        )

    def _check_kind(self, kind: str) -> None:
        pass

    def info(self) -> dict[str, Any]:
        """Versions, thread settings and memory of the worker (starts it if needed)."""
        return self._worker.request("info", SHORT_REQUEST_TIMEOUT_S)

    @property
    def worker_pid(self) -> int | None:
        return self._worker.pid

    @property
    def closed(self) -> bool:
        """True once ``close`` was called. (A closed solver still works: its next request starts a worker.)"""
        return self._closed

    def close(self) -> None:
        """Stop the worker process (within about a second). Safe to call twice."""
        self._closed = True
        self._worker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class MumpsSolver(_OracleSolver):
    """MUMPS 5.8.2 (sequential, MKL BLAS) in the oracle environment: LL^T/LDL^T with inertia, or LU.

    ``precision="single"`` factorizes in float32 and returns ``exact=False`` (a preconditioner).
    ``ordering`` is one of ``MUMPS_ORDERINGS``; None uses ``DEFAULT_MUMPS_ORDERING``.
    ``stats["inertia"]`` is ``(positive, negative, zero)`` for a symmetric double-precision factorization
    without perturbed pivots, else None (the counts MUMPS reported are then in ``inertia_unverified``).
    ``static_pivoting`` (MUMPS CNTL(4)) is off by default, so MUMPS delays a tiny pivot and never changes
    it and ``stats["perturbed_pivots"]`` is 0. With 0.0 (automatic threshold) or a positive threshold a
    tiny pivot is replaced instead and counted there: the factor is then one of a nearby matrix, good as
    a preconditioner, and its inertia is not reported.
    ``stats["threads"]`` is the thread count in effect, ``stats["threads_requested"]`` the one asked for.
    """

    name = "mumps"
    _backend = "mumps"

    def __init__(
        self,
        threads: int | None = None,
        precision: str = "double",
        ordering: str | None = None,
        *,
        pivot_threshold: float | None = None,
        static_pivoting: float | None = None,
        memory_limit_bytes: float | None = None,
        job: JobObject | None = None,
        lane: Lane | None = None,
    ):
        if precision not in ("double", "single"):
            raise InputError(f"precision must be 'double' or 'single', got '{precision}'")
        ordering = ordering or DEFAULT_MUMPS_ORDERING
        if ordering not in MUMPS_ORDERINGS:
            raise InputError(
                f"unknown MUMPS ordering '{ordering}'", hint=f"choices: {', '.join(MUMPS_ORDERINGS)}"
            )
        if pivot_threshold is not None:
            try:
                pivot_threshold = float(pivot_threshold)
            except (TypeError, ValueError):
                raise InputError(f"pivot_threshold must be a number in [0, 1], got {pivot_threshold!r}") from None
            if not 0.0 <= pivot_threshold <= 1.0:  # false for NaN as well
                raise InputError(f"pivot_threshold must be in [0, 1], got {pivot_threshold}")
        if static_pivoting is not None:
            try:
                static_pivoting = float(static_pivoting)
            except (TypeError, ValueError):
                raise InputError(f"static_pivoting must be a number or None, got {static_pivoting!r}") from None
            if not 0.0 <= static_pivoting < float("inf"):  # false for NaN as well
                raise InputError(f"static_pivoting must be 0 (automatic) or a positive threshold, got {static_pivoting}")
        super().__init__(threads, job, lane)
        self.precision = precision
        self.ordering = ordering
        self.pivot_threshold = pivot_threshold
        self.static_pivoting = static_pivoting
        self.memory_limit_bytes = memory_limit_bytes

    def _options(self) -> dict[str, Any]:
        return {
            "precision": self.precision,
            "ordering": self.ordering,
            "threads": self.threads,
            "pivot_threshold": self.pivot_threshold,
            "static_pivoting": self.static_pivoting,
            "memory_limit_bytes": self.memory_limit_bytes,
        }

    def _exact(self) -> bool:
        return self.precision == "double"


class CholmodSolver(_OracleSolver):
    """CHOLMOD (SuiteSparse 7.10, MKL BLAS) in the oracle environment.

    ``positive_definite=True``: LL^T. CHOLMOD picks the supernodal (BLAS, threaded) or the simplicial
    method from the predicted work, so a small or very sparse matrix is factorized simplicially;
    ``stats["factorization"]`` says which one ran.

    ``positive_definite=False``: LL^T is tried first, because a matrix that was only *not promised* to be
    positive definite usually is, and the supernodal method is tens of times faster (2.4 s against 86 s
    at 86,490 unknowns of 3D elasticity). If it breaks down, the matrix is factorized as a simplicial
    LDL^T without pivoting: one thread, no BLAS, stable only when no pivot is tiny, and refused with
    ``not_supported`` when its predicted operation count is above ``ldl_max_flops`` (None: no limit).
    MUMPS is the robust and the fast choice for indefinite matrices. ``stats["notes"]`` records the
    switch. Unsymmetric matrices are not supported.
    """

    name = "cholmod"
    _backend = "cholmod"

    def __init__(
        self,
        threads: int | None = None,
        ordering: str | None = None,
        *,
        memory_limit_bytes: float | None = None,
        ldl_max_flops: float | None = DEFAULT_CHOLMOD_LDL_MAX_FLOPS,
        job: JobObject | None = None,
        lane: Lane | None = None,
    ):
        ordering = ordering or "default"
        if ordering not in CHOLMOD_ORDERINGS:
            raise InputError(
                f"unknown CHOLMOD ordering '{ordering}'", hint=f"choices: {', '.join(CHOLMOD_ORDERINGS)}"
            )
        if ldl_max_flops is not None:
            try:
                ldl_max_flops = float(ldl_max_flops)
            except (TypeError, ValueError):
                raise InputError(f"ldl_max_flops must be a number or None, got {ldl_max_flops!r}") from None
            if not ldl_max_flops >= 0.0:
                raise InputError(f"ldl_max_flops must not be negative, got {ldl_max_flops}")
        super().__init__(threads, job, lane)
        self.ordering = ordering
        self.memory_limit_bytes = memory_limit_bytes
        self.ldl_max_flops = ldl_max_flops

    def _options(self) -> dict[str, Any]:
        return {
            "ordering": self.ordering,
            "memory_limit_bytes": self.memory_limit_bytes,
            "ldl_max_flops": self.ldl_max_flops,
        }

    def _check_kind(self, kind: str) -> None:
        if kind == "general":
            raise NotSupportedError(
                "CHOLMOD factorizes symmetric matrices only", hint="use MumpsSolver for unsymmetric matrices"
            )
