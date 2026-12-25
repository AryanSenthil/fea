"""Windows job objects: one per worker, so cancelling a job or losing the engine kills the whole process tree.

A job object holds a set of processes. Children started by a process in the job join it automatically
(breakaway is not allowed), so CalculiX, the mesher and side-environment solvers started by a worker are
covered. ``kill_on_close`` makes Windows kill every process in the job when the last handle closes,
which happens when the engine process dies for any reason. ``memory_limit_bytes`` caps the committed
memory of all processes in the job together; an allocation past it fails inside the process.

Nested jobs: a process may be in several jobs at once (Windows 8 and later). Assigning a process that is
already in a job to an *empty* job nests the new job under the old one; limits combine (the strictest
wins) and accounting adds up the chain. ``spawn_in_job`` relies on this for lanes.

A ``JobObject`` may be used from several threads: every call into Windows holds the object's lock, so a
``close`` in one thread cannot hand the handle's number to another job while a call is on its way.

``spawn_in_job`` names the job in the call that creates the process, so the child is in the job from the moment it
exists: if the calling process dies at any point of the start, the job closes and Windows kills the child, suspended
or not. ``subprocess.Popen`` cannot pass a job, so ``_JobPopen`` makes that one call itself and leaves the pipes, the
waiting and the reading to ``Popen``.
"""

from __future__ import annotations

import ctypes
import logging
import os
import struct
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import IO, Any

from fea.core.errors import FeaError, InputError, NotSupportedError
from fea.engine.affinity import (
    ERROR_ACCESS_DENIED,
    ERROR_INSUFFICIENT_BUFFER,
    PROCESS_QUERY_LIMITED_INFORMATION,
    PROCESS_SET_QUOTA,
    PROCESS_TERMINATE,
    SYNCHRONIZE,
    WAIT_TIMEOUT,
    Lane,
    ProcessExitedError,
    _close,
    _kernel32,
    _ntdll,
    _open_process,
    _process_alive,
    _require_windows,
    _win_error,
    apply_lane,
)

log = logging.getLogger(__name__)

__all__ = ["JobObject", "ProcessExitedError", "named_job_memory", "spawn_in_job"]

#: How long ``terminate`` waits for the processes to be gone (suggested default).
TERMINATE_WAIT_S = 5.0
#: Poll interval while waiting for a job to empty.
POLL_S = 0.01
#: How long ``spawn_in_job`` waits for a child it had to stop after a failed start (suggested default).
SPAWN_CLEANUP_WAIT_S = 5.0

CREATE_SUSPENDED = 0x00000004
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_UNICODE_ENVIRONMENT = 0x00000400
EXTENDED_STARTUPINFO_PRESENT = 0x00080000
STARTF_USESTDHANDLES = 0x00000100
PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
PROC_THREAD_ATTRIBUTE_JOB_LIST = 0x0002000D
ERROR_ALREADY_EXISTS = 183
ERROR_MORE_DATA = 234
#: What ``spawn_in_job`` hands on to ``subprocess.Popen`` beside its own arguments; anything else is refused by name.
SPAWN_OPTIONS = frozenset({"bufsize", "encoding", "errors", "executable", "pipesize", "text", "universal_newlines"})

_INFO_PROCESS_ID_LIST = 3
_INFO_COMPLETION_PORT = 7
_INFO_ACCOUNTING = 8
_INFO_EXTENDED_LIMIT = 9

JOB_OBJECT_QUERY = 0x0004
JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

# Completion-port messages a job posts (JOB_OBJECT_MSG_*). Windows does not guarantee delivery.
_MESSAGES = {
    1: "end_of_job_time",
    2: "end_of_process_time",
    3: "active_process_limit",
    4: "active_process_zero",
    6: "new_process",
    7: "exit_process",
    8: "abnormal_exit_process",
    9: "process_memory_limit",
    10: "job_memory_limit",
    11: "notification_limit",
    12: "job_cycle_time_limit",
    13: "silo_terminated",
}


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOps", "WriteOps", "OtherOps", "ReadBytes", "WriteBytes", "OtherBytes")]


class _BASIC_LIMIT(ctypes.Structure):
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


class _EXTENDED_LIMIT_INFO(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BASIC_LIMIT),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _BASIC_ACCOUNTING_INFO(ctypes.Structure):
    _fields_ = [
        ("TotalUserTime", ctypes.c_int64),  # 100 ns units
        ("TotalKernelTime", ctypes.c_int64),
        ("ThisPeriodTotalUserTime", ctypes.c_int64),
        ("ThisPeriodTotalKernelTime", ctypes.c_int64),
        ("TotalPageFaultCount", ctypes.c_uint32),
        ("TotalProcesses", ctypes.c_uint32),
        ("ActiveProcesses", ctypes.c_uint32),
        ("TotalTerminatedProcesses", ctypes.c_uint32),
    ]


class _BASIC_AND_IO_ACCOUNTING(ctypes.Structure):
    _fields_ = [("BasicInfo", _BASIC_ACCOUNTING_INFO), ("IoInfo", _IO_COUNTERS)]


class _ASSOCIATE_PORT(ctypes.Structure):
    _fields_ = [("CompletionKey", ctypes.c_void_p), ("CompletionPort", ctypes.c_void_p)]


class _STARTUPINFO(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("lpReserved", ctypes.c_void_p),
        ("lpDesktop", ctypes.c_void_p),
        ("lpTitle", ctypes.c_void_p),
        *((n, ctypes.c_uint32) for n in ("dwX", "dwY", "dwXSize", "dwYSize", "dwXCountChars", "dwYCountChars", "dwFillAttribute", "dwFlags")),
        ("wShowWindow", ctypes.c_uint16),
        ("cbReserved2", ctypes.c_uint16),
        ("lpReserved2", ctypes.c_void_p),
        ("hStdInput", ctypes.c_void_p),
        ("hStdOutput", ctypes.c_void_p),
        ("hStdError", ctypes.c_void_p),
    ]


class _STARTUPINFOEX(ctypes.Structure):
    _fields_ = [("StartupInfo", _STARTUPINFO), ("lpAttributeList", ctypes.c_void_p)]


class _PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [("hProcess", ctypes.c_void_p), ("hThread", ctypes.c_void_p), ("dwProcessId", ctypes.c_uint32), ("dwThreadId", ctypes.c_uint32)]


def _close_handles(*handles: int | None) -> None:
    for h in handles:
        _close(h)  # logs a handle Windows would not close


#: Messages whose "overlapped" value is a process id.
_PROCESS_MESSAGES = frozenset({6, 7, 8, 9})
#: Message kinds that say a memory limit refused an allocation.
_MEMORY_LIMIT_KINDS = frozenset({"job_memory_limit", "process_memory_limit"})


class JobObject:
    """A Windows job object: kill-on-close, an optional memory cap for the whole tree, accounting."""

    def __init__(self, name: str | None = None, *, memory_limit_bytes: int | None = None, kill_on_close: bool = True):
        _require_windows()
        k32 = _kernel32()
        if memory_limit_bytes is not None and memory_limit_bytes <= 0:
            raise InputError("memory_limit_bytes must be positive", details={"memory_limit_bytes": memory_limit_bytes})
        handle = k32.CreateJobObjectW(None, name)
        if not handle:
            raise _win_error(f"CreateJobObject({name!r})")
        if name is not None and ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
            _close(handle)
            raise InputError(f"a job object named {name!r} already exists", hint="use a unique name or none")
        self._handle: int | None = handle
        self._port: int | None = None
        self._finalizer = weakref.finalize(self, _close_handles, handle)
        self.name = name
        self.kill_on_close = kill_on_close
        self.memory_limit_bytes = memory_limit_bytes
        self._lock = threading.Lock()
        self._events: list[dict[str, Any]] = []
        try:
            self._set_limits()
            self._attach_port()
        except BaseException:
            self.close()
            raise

    # ----------------------------------------------------------------- the handle
    def _native(self, call: Any) -> Any:
        """Run ``call(job handle)`` with the lock held, so ``close`` cannot free the handle's number meanwhile."""
        with self._lock:
            return call(self.handle)

    def _set_limits(self) -> None:
        info = _EXTENDED_LIMIT_INFO()
        flags = 0
        if self.kill_on_close:
            flags |= JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if self.memory_limit_bytes is not None:
            flags |= JOB_OBJECT_LIMIT_JOB_MEMORY
            info.JobMemoryLimit = int(self.memory_limit_bytes)
        info.BasicLimitInformation.LimitFlags = flags
        k32 = _kernel32()
        if not self._native(lambda h: k32.SetInformationJobObject(h, _INFO_EXTENDED_LIMIT, ctypes.byref(info), ctypes.sizeof(info))):
            raise _win_error("SetInformationJobObject(extended limits)")

    def _attach_port(self) -> None:
        k32 = _kernel32()
        port = k32.CreateIoCompletionPort(ctypes.c_void_p(-1), None, 0, 1)
        if not port:
            raise _win_error("CreateIoCompletionPort")
        self._port = port
        self._finalizer.detach()
        self._finalizer = weakref.finalize(self, _close_handles, self._handle, port)
        assoc = _ASSOCIATE_PORT(None, port)
        if not self._native(lambda h: k32.SetInformationJobObject(h, _INFO_COMPLETION_PORT, ctypes.byref(assoc), ctypes.sizeof(assoc))):
            raise _win_error("SetInformationJobObject(completion port)")

    # ----------------------------------------------------------------- basics
    @property
    def handle(self) -> int:
        """The raw job handle (for ctypes callers); raises if the job was closed.

        The number is only good while the job is open: do not keep it across a ``close`` in another thread.
        """
        if self._handle is None:
            raise FeaError("the job object is closed", code="job_closed")
        return self._handle

    @property
    def closed(self) -> bool:
        return self._handle is None

    def __enter__(self) -> JobObject:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self.closed else f"handle={self._handle:#x}"
        return f"JobObject(name={self.name!r}, {state}, kill_on_close={self.kill_on_close})"

    # ----------------------------------------------------------------- processes
    def assign(self, pid: int) -> None:
        """Put a running process (and the children it starts from now on) into the job."""
        proc = _open_process(pid, PROCESS_SET_QUOTA | PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE)
        try:
            self._assign_handle(proc, pid)
        finally:
            _close(proc)

    def _assign_handle(self, proc: int, pid: int) -> None:
        if not _process_alive(proc):
            raise ProcessExitedError(f"process {pid} has already exited", details={"pid": pid})
        k32 = _kernel32()
        if not self._native(lambda h: k32.AssignProcessToJobObject(h, proc)):
            code = ctypes.get_last_error()
            if not _process_alive(proc):
                raise ProcessExitedError(f"process {pid} exited before it joined the job", details={"pid": pid})
            if code == ERROR_ACCESS_DENIED:
                raise FeaError(
                    f"process {pid} cannot join this job (access denied)",
                    code="job_assign_failed",
                    hint="a process already in a job can only join an empty job or one in its own job chain",
                    details={"pid": pid, "winerror": code},
                )
            raise _win_error(f"AssignProcessToJobObject(pid {pid})", code, err_code="job_assign_failed")

    def contains(self, pid: int) -> bool:
        """Whether the process is in this job (directly or through a nested job)."""
        proc = _open_process(pid, PROCESS_QUERY_LIMITED_INFORMATION)
        try:
            result = ctypes.c_int(0)
            k32 = _kernel32()
            if not self._native(lambda h: k32.IsProcessInJob(proc, h, ctypes.byref(result))):
                raise _win_error(f"IsProcessInJob({pid})")
            return bool(result.value)
        finally:
            _close(proc)

    def pids(self) -> list[int]:
        """Process ids currently in the job (including nested jobs)."""
        k32 = _kernel32()
        n = 64
        while True:  # JOBOBJECT_BASIC_PROCESS_ID_LIST: two DWORD counts, then ULONG_PTR ids from offset 8
            buf = ctypes.create_string_buffer(8 + 8 * n)
            ok = self._native(lambda h, buf=buf: k32.QueryInformationJobObject(h, _INFO_PROCESS_ID_LIST, buf, len(buf), None))
            code = ctypes.get_last_error()
            assigned, in_list = struct.unpack_from("<II", buf.raw)
            if ok and in_list >= assigned:
                return sorted(struct.unpack_from(f"<{in_list}Q", buf.raw, 8))
            if not ok and code not in (ERROR_MORE_DATA, ERROR_INSUFFICIENT_BUFFER):
                raise _win_error("QueryInformationJobObject(process list)", code)
            n = max(2 * n, assigned + 16)

    def terminate(self, exit_code: int = 1, *, timeout: float | None = TERMINATE_WAIT_S) -> bool:
        """Kill every process in the job; wait up to ``timeout`` seconds for them to be gone (True if gone)."""
        k32 = _kernel32()
        if not self._native(lambda h: k32.TerminateJobObject(h, exit_code)):
            raise _win_error("TerminateJobObject")
        return self.wait(timeout)

    def wait(self, timeout: float | None = None) -> bool:
        """Wait until no process is left in the job; True if empty, False on timeout."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while self._accounting().BasicInfo.ActiveProcesses:
            if deadline is not None and time.monotonic() >= deadline:
                return False
            time.sleep(POLL_S)
        return True

    def close(self) -> None:
        """Close the handle. With ``kill_on_close`` (and no other handle open) Windows kills every process in the job.

        Messages the job has posted are read first, so ``events()`` still gives them afterwards. If Windows
        refuses to close the job handle, the job stays open and owned (``closed`` stays False) and the call raises.
        """
        with self._lock:
            if self._handle is None:
                return
            self._finalizer.detach()
            try:
                self._drain()
            except FeaError as exc:
                log.warning("the last messages of job %r could not be read: %s", self.name, exc.message)
            if _close(self._port):
                self._port = None
            if _close(self._handle):
                self._handle = None
            else:
                code = ctypes.get_last_error()
                self._finalizer = weakref.finalize(self, _close_handles, self._handle, self._port)
                raise _win_error("CloseHandle(job object)", code, err_code="job_close_failed")
            if self._port is not None:  # only the port is left; it holds no process
                self._finalizer = weakref.finalize(self, _close_handles, self._port)

    # ----------------------------------------------------------------- accounting
    def _accounting(self) -> _BASIC_AND_IO_ACCOUNTING:
        info = _BASIC_AND_IO_ACCOUNTING()
        k32 = _kernel32()
        if not self._native(lambda h: k32.QueryInformationJobObject(h, _INFO_ACCOUNTING, ctypes.byref(info), ctypes.sizeof(info), None)):
            raise _win_error("QueryInformationJobObject(accounting)")
        return info

    def _limits(self) -> _EXTENDED_LIMIT_INFO:
        info = _EXTENDED_LIMIT_INFO()
        k32 = _kernel32()
        if not self._native(lambda h: k32.QueryInformationJobObject(h, _INFO_EXTENDED_LIMIT, ctypes.byref(info), ctypes.sizeof(info), None)):
            raise _win_error("QueryInformationJobObject(limits)")
        return info

    def _drain(self) -> None:
        """Move every message waiting on the port into ``_events`` (call with the lock held)."""
        if self._port is None:
            return
        k32 = _kernel32()
        msg, key, ov = ctypes.c_uint32(), ctypes.c_size_t(), ctypes.c_void_p()
        while k32.GetQueuedCompletionStatus(self._port, ctypes.byref(msg), ctypes.byref(key), ctypes.byref(ov), 0):
            kind = _MESSAGES.get(msg.value, f"message_{msg.value}")
            event: dict[str, Any] = {"kind": kind}
            if msg.value in _PROCESS_MESSAGES:  # the "overlapped" value is the process id
                event["pid"] = int(ov.value or 0)
            self._events.append(event)
        code = ctypes.get_last_error()
        if code != WAIT_TIMEOUT:  # an empty queue ends the loop with WAIT_TIMEOUT; anything else is a failed read
            raise _win_error("GetQueuedCompletionStatus(job messages)", code)

    def events(self) -> list[dict[str, Any]]:
        """Every message the job has posted so far (new process, exit, memory limit, ...), oldest first.

        Windows does not promise to deliver these messages, so a missing one proves nothing. After ``close``
        the list holds what had been posted until then.
        """
        with self._lock:
            self._drain()
            return list(self._events)

    def stats(self) -> dict[str, Any]:
        """Processes, CPU time, peak memory, and what the job's messages said about memory limits and crashes.

        ``memory_limit_hit`` is True when a memory-limit message arrived, False when the job has no memory cap,
        and None (not known) when it has a cap and no message arrived: Windows may drop the message, so its
        absence does not show that the cap held; and it posts that message once in the life of a job, however
        often memory is refused. ``abnormal_exits`` counts the messages that arrived, so it is a lower bound.
        """
        acc = self._accounting()
        lim = self._limits()
        events = self.events()
        b = acc.BasicInfo
        limit_seen = any(e["kind"] in _MEMORY_LIMIT_KINDS for e in events)
        return {
            "active_processes": int(b.ActiveProcesses),
            "total_processes": int(b.TotalProcesses),
            "terminated_processes": int(b.TotalTerminatedProcesses),
            "user_time_s": b.TotalUserTime * 1e-7,
            "kernel_time_s": b.TotalKernelTime * 1e-7,
            "page_faults": int(b.TotalPageFaultCount),
            "io_read_bytes": int(acc.IoInfo.ReadBytes),
            "io_write_bytes": int(acc.IoInfo.WriteBytes),
            "peak_job_memory_bytes": int(lim.PeakJobMemoryUsed),
            "peak_process_memory_bytes": int(lim.PeakProcessMemoryUsed),
            "memory_limit_bytes": self.memory_limit_bytes,
            "memory_limit_hit": True if limit_seen else (False if self.memory_limit_bytes is None else None),
            "abnormal_exits": sum(1 for e in events if e["kind"] == "abnormal_exit_process"),
        }


def named_job_memory(name: str) -> tuple[int, int] | None:
    """The memory cap of the job with this name and the job's peak (bytes); None without such a job or without a cap.

    Asked by name because a process cannot ask for the job it means: Windows answers for the innermost one, and the
    ``python.exe`` of a virtual environment puts the interpreter into a job of its own.
    Windows counts a request into the peak before it refuses it, so a peak above the cap says that a request was refused:
    by this job, or by a smaller job inside it. Only the messages of this job (``stats``) tell the two apart.
    """
    _require_windows()
    k32 = _kernel32()
    handle = k32.OpenJobObjectW(JOB_OBJECT_QUERY, False, name)
    if not handle:
        return None
    try:  # held for a moment only: a job that kills on close lives as long as any handle to it is open
        info = _EXTENDED_LIMIT_INFO()
        if not k32.QueryInformationJobObject(handle, _INFO_EXTENDED_LIMIT, ctypes.byref(info), ctypes.sizeof(info), None):
            return None
    finally:
        _close(handle)
    if not info.BasicLimitInformation.LimitFlags & JOB_OBJECT_LIMIT_JOB_MEMORY:
        return None
    return int(info.JobMemoryLimit), int(info.PeakJobMemoryUsed)


def _lane_env(env: Mapping[str, str] | None, lane: Lane | None) -> dict[str, str] | None:
    if lane is None:
        return dict(env) if env is not None else None
    merged = dict(os.environ if env is None else env)
    for key, value in lane.env().items():
        if env is None or key not in env:  # the lane wins over inherited values, not over explicit ones
            merged[key] = value
    return merged


def _wide(text: str) -> Any:
    """A buffer with the text as Windows takes it: UTF-16, ended by a zero. The text may hold zeros of its own."""
    return ctypes.create_string_buffer(text.encode("utf-16-le", "surrogatepass") + b"\0")  # and the buffer's own zero


def _no_zero(text: str) -> str:
    """The text; one with a zero in it is refused, as ``subprocess`` does: Windows would stop reading there."""
    if "\0" in text:
        raise ValueError("embedded null character")
    return text


def _environment_block(env: Mapping[str, str]) -> Any:
    """The environment as ``CreateProcessW`` takes it, by the rules of ``subprocess``: sorted without regard to case, and
    of names that differ only in case the last one counts."""
    rows: dict[str, tuple[str, str]] = {}
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("environment can only contain strings")
        if "=" in key[1:]:  # Windows itself has names such as "=C:"
            raise ValueError("illegal environment variable name")
        rows[key.upper()] = (_no_zero(key), _no_zero(value))
    return _wide("".join(f"{key}={value}\0" for _, (key, value) in sorted(rows.items())) or "\0")


@contextmanager
def _attribute_list(attributes: Sequence[tuple[int, Sequence[int]]]) -> Iterator[Any]:
    """A process attribute list that carries arrays of handles: ``(attribute, handles)`` each."""
    k32 = _kernel32()
    size = ctypes.c_size_t(0)
    k32.InitializeProcThreadAttributeList(None, len(attributes), 0, ctypes.byref(size))  # refuses, and says how much it needs
    room = ctypes.create_string_buffer(size.value)
    if not k32.InitializeProcThreadAttributeList(room, len(attributes), 0, ctypes.byref(size)):
        raise _win_error("InitializeProcThreadAttributeList", err_code="spawn_failed")
    try:
        arrays = [(what, (ctypes.c_void_p * len(handles))(*handles)) for what, handles in attributes]  # Windows keeps pointers to these
        for what, array in arrays:
            if not k32.UpdateProcThreadAttribute(room, 0, what, array, ctypes.sizeof(array), None, None):
                raise _win_error(f"UpdateProcThreadAttribute({what:#x})", err_code="spawn_failed")
        yield room
    finally:
        k32.DeleteProcThreadAttributeList(room)


def _create_process(job: int, program: str | None, line: str, flags: int, block: Any, folder: str | None,
                    standard: Sequence[int], inherited: Sequence[int]) -> tuple[_PROCESS_INFORMATION, int]:
    """Create a process in a job: what Windows says about it, and 0 or the error it gave.

    ``standard``: its stdin, stdout and stderr, or nothing. ``inherited``: the only handles it gets from this process."""
    info, made = _STARTUPINFOEX(), _PROCESS_INFORMATION()
    info.StartupInfo.cb = ctypes.sizeof(info)
    if standard:
        info.StartupInfo.dwFlags = STARTF_USESTDHANDLES
        info.StartupInfo.hStdInput, info.StartupInfo.hStdOutput, info.StartupInfo.hStdError = standard
    attributes = [(PROC_THREAD_ATTRIBUTE_JOB_LIST, [job])]
    if inherited:
        attributes.append((PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited))
    with _attribute_list(attributes) as room:
        info.lpAttributeList = ctypes.addressof(room)
        ok = _kernel32().CreateProcessW(program, _wide(line), None, None, bool(inherited),
                                        flags | EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT, block, folder,
                                        ctypes.byref(info), ctypes.byref(made))
        return made, 0 if ok else ctypes.get_last_error()


def _refuses_processes(job: int) -> bool:
    """Whether a job takes no process from here. "Access denied" can also be about the program, so one that surely may be
    started is tried: Windows' own cmd.exe, in the job, suspended, and ended before it runs an instruction."""
    shell = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "cmd.exe")
    made, code = _create_process(job, shell, "cmd.exe", CREATE_SUSPENDED | subprocess.CREATE_NO_WINDOW, None, None, (), ())
    if not code:
        _kernel32().TerminateProcess(made.hProcess, 1)
        _kernel32().WaitForSingleObject(made.hProcess, 5000)  # so that the job does not list it any more
        _close(made.hThread)
        _close(made.hProcess)
    return code == ERROR_ACCESS_DENIED


class _JobPopen(subprocess.Popen):
    """A ``Popen`` whose process is in a job from the moment it exists.

    Only the step that creates the process is replaced (``_execute_child``, the method ``Popen`` has for it on each
    platform). What it does follows the original: the same command line, environment, folder, flags and standard handles.
    """

    def __init__(self, args: Sequence[str] | str, job: JobObject, **options: Any):
        self._job = job
        super().__init__(args, **options)

    def _execute_child(self, args: Any, executable: Any, preexec_fn: Any, close_fds: bool, pass_fds: Any, cwd: Any, env: Any,
                       startupinfo: Any, creationflags: int, shell: bool, p2cread: Any, p2cwrite: Any, c2pread: Any, c2pwrite: Any,
                       errread: Any, errwrite: Any, *_posix_only: Any) -> None:
        try:
            line = _no_zero(args if isinstance(args, str) else subprocess.list2cmdline([args] if isinstance(args, (bytes, os.PathLike)) else args))
            program = None if executable is None else _no_zero(os.fsdecode(executable))
            folder = None if cwd is None else _no_zero(os.fsdecode(cwd))
            block = None if env is None else _environment_block(env)
            sys.audit("subprocess.Popen", program, line, folder, env)
            standard: tuple[int, ...] = ()
            if -1 not in (p2cread, c2pwrite, errwrite):
                standard = (int(p2cread), int(c2pwrite), int(errwrite))
            # each handle once, without old console handles, which Windows refuses in such a list
            made, code = self._job._native(lambda job: _create_process(
                job, program, line, creationflags, block, folder, standard, self._filter_handle_list(standard)))
        finally:  # the child has its own copies; while this process kept these, a pipe would not end with the child
            self._close_pipe_fds(p2cread, p2cwrite, c2pread, c2pwrite, errread, errwrite)
        if code == ERROR_ACCESS_DENIED and self._job._native(_refuses_processes):
            raise FeaError("a new process cannot join this job (access denied)", code="job_assign_failed", details={"winerror": code},
                           hint="a job that holds processes from outside the jobs of this process takes none from here; use a new job")
        if code:
            # the OSError Popen would raise, in its words: FileNotFoundError, PermissionError, ...
            raise OSError(None, ctypes.FormatError(code).rstrip(" .\r\n"), None, code)
        self._child_created = True
        self._handle = subprocess.Handle(made.hProcess)
        self.pid = made.dwProcessId
        _close(made.hThread)


def spawn_in_job(
    args: Sequence[str] | str,
    job: JobObject,
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
    lane: Lane | None = None,
    stdout: int | IO[Any] | None = None,
    stderr: int | IO[Any] | None = None,
    stdin: int | IO[Any] | None = None,
    creationflags: int = 0,
    **popen_kwargs: Any,
) -> subprocess.Popen:
    """Start a process inside the job (and on the lane) before it runs a single instruction.

    The child is created in the job and suspended, pinned to the lane, then resumed, so nothing it starts can escape and
    a caller that dies on the way leaves no process (with a job that kills on close). It inherits its three standard
    handles and no other. ``popen_kwargs`` are the options of ``Popen`` in ``SPAWN_OPTIONS``; another one is refused.
    With a lane, ``OMP_NUM_THREADS``, ``MKL_NUM_THREADS`` and ``OPENBLAS_NUM_THREADS`` are set to the lane's thread
    count unless ``env`` sets them.
    The child gets its own process group (Ctrl+C in the engine's console does not reach it).
    """
    _require_windows()
    unknown = sorted(popen_kwargs.keys() - SPAWN_OPTIONS)
    if unknown:
        raise NotSupportedError(f"spawn_in_job does not take {', '.join(unknown)}", code="spawn_option_not_supported",
                                hint=f"options it hands on to Popen: {', '.join(sorted(SPAWN_OPTIONS))}")
    flags = CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP | creationflags
    proc = _JobPopen(
        args,
        job,
        env=_lane_env(env, lane),
        cwd=cwd,
        stdin=stdin,
        stdout=stdout,
        stderr=stderr,
        creationflags=flags,
        **popen_kwargs,
    )
    handle = int(proc._handle)  # type: ignore[attr-defined]  # Popen keeps the full-access process handle
    try:
        job._assign_handle(handle, proc.pid)  # it is in the job already: nothing may run before Windows confirms that
        if lane is not None:
            apply_lane(proc.pid, lane)
        status = _ntdll().NtResumeProcess(handle)
        if status != 0:
            raise FeaError(f"NtResumeProcess(pid {proc.pid}) failed with status {status & 0xFFFFFFFF:#x}", code="spawn_failed")
    except BaseException as exc:
        _stop_failed_spawn(proc, handle, exc)
        raise
    log.debug("spawned pid %d in job %r lane %s", proc.pid, job.name, lane.name if lane else None)
    return proc


def _stop_failed_spawn(proc: subprocess.Popen, handle: int, exc: BaseException) -> None:
    """Stop a child whose start failed half-way, in bounded time; a child that will not stop is added to ``exc`` as a note."""
    problem = ""
    if not _kernel32().TerminateProcess(handle, 1):
        code = ctypes.get_last_error()
        problem = f"TerminateProcess failed: [WinError {code}] {ctypes.FormatError(code).strip()}"
        try:
            proc.kill()  # once more, through the standard library
        except OSError as again:
            problem += f"; {again}"
    try:
        proc.wait(timeout=SPAWN_CLEANUP_WAIT_S)
    except subprocess.TimeoutExpired:
        note = f"the half-started process {proc.pid} could not be stopped within {SPAWN_CLEANUP_WAIT_S:g} s"
        log.error("%s%s", note, f" ({problem})" if problem else "")
        exc.add_note(note + (f" ({problem})" if problem else "") + "; it ends when its job object is closed")
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            stream.close()
