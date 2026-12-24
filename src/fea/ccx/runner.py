"""Run CalculiX: pick the build and its environment, stream the log, report progress, stop it cleanly.

``run_ccx`` starts ``ccx -i <jobname>`` in the job folder with the thread variables set, writes the program's
output to ``<jobname>.log``, follows the log and the ``.sta`` / ``.cvg`` files to report increments and
iterations, and kills the whole process tree on cancel or timeout. On Windows the program is started suspended
inside a job object, so a kill takes every child with it, nothing outlives the engine, and the peak memory is
exact.

A run counts as successful only when the log has the line "Job finished", nothing printed ``*ERROR``, and the
return code is zero.
"""

from __future__ import annotations

import logging
import mmap
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import psutil

from fea.core.config import settings
from fea.core.errors import FeaError, InputError, JobCancelled, SolverError, ToolMissingError

log = logging.getLogger(__name__)

BUILDS = ("multisolver", "conda")
#: Environment variables that set CalculiX's thread counts (manual section 2).
THREAD_VARIABLES = ("OMP_NUM_THREADS", "CCX_NPROC_EQUATION_SOLVER", "CCX_NPROC_STIFFNESS", "CCX_NPROC_RESULTS")
#: BLAS thread variables set to the same count, so a BLAS inside the solver does not oversubscribe.
BLAS_THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
#: Ask the MultiSolver build for its ``<jobname>.json`` (printed results with 11 significant digits).
MULTISOLVER_JSON = True
#: Seconds between checks of the process, the cancel flag and the progress files.
POLL_SECONDS = 0.1
#: Seconds to wait for the process tree to die after a kill.
KILL_WAIT_SECONDS = 5.0
#: Tries, and seconds between them, to read the finished log (a virus scanner can hold it for a moment).
LOG_READ_TRIES, LOG_READ_WAIT_SECONDS = 10, 0.1
#: Log lines kept in ``SolverError.details`` when a run fails.
LOG_TAIL_LINES = 40
#: Seconds allowed for ``ccx -v``.
VERSION_TIMEOUT_SECONDS = 30.0
#: Output files reported when the run wrote them: suffix -> key.
OUTPUT_SUFFIXES = {".frd": "frd", ".dat": "dat", ".sta": "sta", ".cvg": "cvg", ".json": "json", ".eig": "eig",
                   ".12d": "12d", ".rout": "rout"}

ProgressFn = Callable[[float | None, str], None]
CancelFn = Callable[[], Any] | threading.Event

#: What the log says while it iterates, in the order it is printed: groups 1, 2 or group 3.
_EVENT_RE = re.compile(r"increment\s+(\d+)\s+attempt\s+(\d+)|^\s*iteration\s+(\d+)\s*$", re.M | re.I)
_SOLVER_RE = re.compile(r"using the (?:(?:symmetric|unsymmetric|asymmetric|nonsymmetric)\s+)?(\S+) solver", re.I)
_CPU_RE = re.compile(r"Using up to (\d+) cpu\(s\) for (?:the )?(.+?)\.?\s*$", re.M)
_TOTAL_RE = re.compile(r"Total CalculiX Time:[ \t]*(\d+\.?\d*(?:[eE][+-]?\d+)?)[ \t]*\r?$", re.M)
_FINISHED_RE = re.compile(r"^[ \t]*Job finished[ \t]*\r?$", re.M)
#: Printed once by every explicit dynamic step.
_EXPLICIT_RE = re.compile(r"^\s*SELECTED time increment", re.M)
#: Printed by an explicit step with penalty contact before each of its increments: the time increment it takes.
_EXPLICIT_STEP_RE = re.compile(r"^\s*SELECTED time increment \(based on contact\):\s*(\S+)\s*$", re.M)
#: The record of the ``.frd`` file before each result that holds its time: (1X,' 100','C',6A1,E12.5,...).
_RESULT_TIME = b"\n  100C"
#: The record of the ``.frd`` file (text or binary) before each result: record number, increment, step.
_PSTEP = b"    1PSTEP"


@dataclass
class CcxRun:
    """The outcome of one CalculiX run."""

    jobname: str
    job_dir: str
    build: str
    executable: str
    command: list[str]
    threads: int
    pid: int | None = None  # process id of the solver while it ran
    returncode: int | None = None
    wall_time: float = 0.0  # seconds
    finished: bool = False  # the log says "Job finished"
    ok: bool = False  # finished, no *ERROR, return code 0, not cancelled or timed out
    cancelled: bool = False
    timed_out: bool = False
    errors: list[str] = field(default_factory=list)  # each *ERROR message with its continuation lines
    warnings: list[str] = field(default_factory=list)
    solver: str | None = None  # equation solver named in the log, e.g. "MUMPS", "spooles"
    cpus: dict[str, int] = field(default_factory=dict)  # "Using up to N cpu(s) for X" -> {X: N}
    #: Peak committed memory of the solver and everything it started, together: exact from the Windows job object,
    #: otherwise the largest of the samples taken every ``POLL_SECONDS`` (resident memory outside Windows).
    peak_memory_bytes: int | None = None
    #: Completed increments, from the .sta file. Explicit dynamic steps write nothing there; theirs come from the
    #: last result in the .frd file, and the count is None (see ``increments_note``) when that has none.
    increments: int | None = 0
    iterations: int = 0  # equilibrium iterations (.cvg)
    ccx_time: float | None = None  # "Total CalculiX Time" from the log
    log_path: str = ""
    outputs: dict[str, str] = field(default_factory=dict)  # "frd", "dat", ... -> path written by this run
    increments_note: str | None = None  # how ``increments`` was found when not from the .sta file
    log_error: str | None = None  # why the finished log could not be read; the outcome is then unknown

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def log_tail(self, lines: int = LOG_TAIL_LINES) -> str:
        try:
            text = Path(self.log_path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return "\n".join(text.rstrip().splitlines()[-lines:])


# ------------------------------------------------------------------------------------------- the log
def _messages(lines: list[str], marker: str) -> list[str]:
    """Each line containing ``marker`` joined with its indented continuation lines."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        if marker in lines[i]:
            parts = [lines[i].strip()]
            j = i + 1
            while j < len(lines) and lines[j].strip() and lines[j][:1].isspace() and "*" not in lines[j].lstrip()[:1]:
                parts.append(lines[j].strip())
                j += 1
            out.append(" ".join(parts))
            i = j
        else:
            i += 1
    return out


def parse_log(text: str) -> dict[str, Any]:
    """Errors, warnings, solver, thread counts, "Job finished" and total time from a CalculiX log."""
    lines = text.splitlines()
    cpus: dict[str, int] = {}
    for n, what in _CPU_RE.findall(text):
        cpus[what.strip()] = max(int(n), cpus.get(what.strip(), 0))
    solvers = _SOLVER_RE.findall(text)
    total = _TOTAL_RE.search(text)
    return {
        "errors": _messages(lines, "*ERROR"),
        "warnings": _messages(lines, "*WARNING"),
        "solver": solvers[-1] if solvers else None,
        "cpus": cpus,
        "finished": _FINISHED_RE.search(text) is not None,
        "ccx_time": float(total.group(1)) if total else None,
    }


def _sta_rows(text: str) -> list[tuple[int, int, int, int, float, float, float]]:
    """Completed increments in a ``.sta`` file: step, increment, attempts, iterations, total/step/increment time."""
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 7 and parts[0].isdigit():
            try:
                rows.append((int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]),
                             float(parts[4]), float(parts[5]), float(parts[6])))
            except ValueError:
                continue
    return rows


def _cvg_rows(text: str) -> int:
    """Number of iteration lines in a ``.cvg`` file."""
    count = 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 9 and parts[0].isdigit():
            count += 1
    return count


def _signature(path: Path) -> tuple[int, int, int] | None:
    """What tells a rewritten file from the old one: time in ns, size and file id (CalculiX recreates its files)."""
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size, st.st_ino


def _explicit_increments(frd: Path | None, sta_steps: set[int], count: int) -> int | None:
    """Increments of the ``count`` explicit steps, from the last result of each in the ``.frd`` file.

    CalculiX always writes a result at the end of a step, so for a finished run this is the exact number. None
    if the file does not hold exactly that many steps without rows in the ``.sta`` file.
    """
    last: dict[int, int] = {}
    if frd is None or not frd.stat().st_size:
        return None
    with _open_shared(frd) as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
        at = data.rfind(_PSTEP)
        while at >= 0:
            parts = data[at + len(_PSTEP) : at + 80].split(b"\n")[0].split()
            if len(parts) >= 3 and all(x.isdigit() for x in parts[:3]) and int(parts[2]) not in sta_steps:
                last.setdefault(int(parts[2]), int(parts[1]))
            at = data.rfind(_PSTEP, 0, at)
    return sum(last.values()) if len(last) == count else None


def _last_result_time(frd: Path) -> float | None:
    """The time of the last result in a ``.frd`` file that is still being written; None when it holds none."""
    try:
        if not frd.stat().st_size:
            return None
        with _open_shared(frd) as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
            at = data.rfind(_RESULT_TIME)
            return float(data[at + 13 : at + 25]) if at >= 0 else None
    except (OSError, ValueError):
        return None


def _open_shared(path: Path):
    """Open a file for reading without blocking the solver from deleting or replacing it.

    On Windows a plain ``open`` lacks FILE_SHARE_DELETE, and CalculiX stops with "could not delete file
    <job>.sta" if it tries to recreate a file the watcher is reading at that moment.
    """
    if sys.platform != "win32":
        return path.open("rb")
    import ctypes
    import msvcrt
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                wintypes.DWORD, wintypes.HANDLE]
    generic_read, share_all, open_existing = 0x80000000, 0x1 | 0x2 | 0x4, 3
    handle = k32.CreateFileW(str(path), generic_read, share_all, None, open_existing, 0x80, None)
    if handle in (None, wintypes.HANDLE(-1).value):
        raise OSError(ctypes.get_last_error(), f"cannot open {path}")
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)  # from here the descriptor owns the handle
    except BaseException:
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle(handle)
        raise
    try:
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _read(path: Path, stale: tuple[int, int, int] | None = None) -> str:
    """Text of a file, or empty if it is missing or still has the signature ``stale`` (left by an earlier run)."""
    try:
        if stale is not None and _signature(path) == stale:
            return ""
        with _open_shared(path) as fh:
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _read_log(path: Path) -> str:
    """Text of the finished log, which decides the outcome: tries again for a while, then raises ``OSError``."""
    for left in range(LOG_READ_TRIES - 1, -1, -1):
        try:
            with _open_shared(path) as fh:
                return fh.read().decode("utf-8", errors="replace")
        except OSError:
            if not left:
                raise
            time.sleep(LOG_READ_WAIT_SECONDS)
    raise AssertionError("unreachable")


class _Watcher:
    """Follows the log and the .sta / .cvg files and reports progress when something changes."""

    def __init__(self, job_dir: Path, jobname: str, log_path: Path, stale: Mapping[str, tuple[int, int, int] | None],
                 progress: ProgressFn | None, total_time: float | None):
        self.sta, self.cvg, self.log_path = job_dir / f"{jobname}.sta", job_dir / f"{jobname}.cvg", log_path
        self.stale, self.progress, self.total_time = stale, progress, total_time
        self.frd = job_dir / f"{jobname}.frd"
        self.offset = 0
        #: An explicit step writes no .sta rows: its increments and the time they add up to are read from the log (with
        #: penalty contact it prints each time increment), else the time of the last result in the .frd file.
        self.explicit = False
        self.explicit_increments, self.explicit_time, self.result_time = 0, 0.0, None
        self.frd_seen: tuple[int, int, int] | None = None
        self.increment = self.attempt = self.iteration = 0
        self.rows_before = 0  # rows known when the current increment started
        self.rows: list[tuple] = []
        self.iterations = 0
        self.last_message = ""

    def poll(self) -> None:
        """Read what is new and report it."""
        self.refresh()
        self._report()

    def refresh(self) -> None:
        """Read what is new in the log and the .sta / .cvg files."""
        try:
            with _open_shared(self.log_path) as fh:
                fh.seek(self.offset)
                chunk = fh.read()
        except OSError:
            chunk = b""
        if chunk:
            cut = chunk.rfind(b"\n") + 1  # only whole lines
            self.offset += cut
            text = chunk[:cut].decode("utf-8", errors="replace")
            self.explicit = self.explicit or _EXPLICIT_RE.search(text) is not None
            for m in _EXPLICIT_STEP_RE.finditer(text):
                try:
                    self.explicit_time += float(m.group(1))
                except ValueError:
                    continue
                self.explicit_increments += 1
            for m in _EVENT_RE.finditer(text):
                if m.group(1):
                    self.increment, self.attempt, self.iteration = int(m.group(1)), int(m.group(2)), 0
                    self.rows_before = len(self.rows)
                else:
                    self.iteration = int(m.group(3))
        self.rows = _sta_rows(_read(self.sta, self.stale.get("sta"))) or self.rows
        self.iterations = _cvg_rows(_read(self.cvg, self.stale.get("cvg"))) or self.iterations
        if self.explicit and not self.explicit_increments:  # no contact: the log is silent, the results are not
            seen = _signature(self.frd)
            if seen is not None and seen != self.frd_seen and seen != self.stale.get("frd"):
                self.frd_seen, self.result_time = seen, _last_result_time(self.frd)

    def _explicit_report(self) -> tuple[float | None, str] | None:
        """Where an explicit step is, when the log or the result file tells: the share done and the words for it."""
        of = f" of {self.total_time:.4g}" if self.total_time else ""
        if self.explicit_increments:
            reached = self.explicit_time
            said = f"explicit step: increment {self.explicit_increments}, time {reached:.4g}{of} reached"
        elif self.result_time is not None:
            reached = self.result_time
            said = f"explicit step: last result written at time {reached:.4g}{of}"
        else:
            return None
        return (min(1.0, max(0.0, reached / self.total_time)) if self.total_time else None), said

    def _working(self) -> bool:
        """Whether the increment the log named last is still open (the log can lag behind the .sta file)."""
        if not self.increment:
            return False
        rows = self.rows[self.rows_before :] if self.increment == 1 else self.rows[-1:]
        return not any(row[1] >= self.increment for row in rows)

    def _report(self) -> None:
        if self.progress is None:
            return
        fraction = None
        done = "started"
        if self.rows:
            step, inc, _att, _its, tot, st, _dt = self.rows[-1]
            done = f"step {step} increment {inc} converged at step time {st:.4g}"
            if self.total_time:
                fraction = min(1.0, max(0.0, tot / self.total_time))
                done += f" (time {tot:.4g} of {self.total_time:.4g} reached)"
        elif self.explicit:
            told = self._explicit_report()
            if told is not None:
                fraction, done = told
        now = ""
        if self._working():
            now = f"; working on increment {self.increment} attempt {self.attempt}"
            if self.iteration:
                now += f", iteration {self.iteration}"
        message = f"CalculiX {done}{now}"
        if message != self.last_message:
            self.last_message = message
            try:
                self.progress(fraction, message)
            except JobCancelled:
                raise
            except Exception:  # a broken progress callback must not kill the run
                log.exception("progress callback failed")


# ------------------------------------------------------------------------------------ the process
def _start(command: list[str], job_dir: Path, env: dict[str, str], log_fh) -> tuple[subprocess.Popen, Any]:
    """Start the solver; on Windows suspended, inside a new job object, then resumed. Returns (process, job)."""
    io: dict[str, Any] = {"cwd": job_dir, "env": env, "stdin": subprocess.DEVNULL, "stdout": log_fh,
                          "stderr": subprocess.STDOUT}
    if sys.platform != "win32":
        return subprocess.Popen(command, **io), None
    from fea.engine.winjob import JobObject, spawn_in_job

    flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    job = None
    try:
        job = JobObject()
        return spawn_in_job(command, job, creationflags=flags, **io), job
    except FeaError as exc:  # job objects not allowed here: fall back to killing by process tree
        log.warning("no job object for CalculiX: %s", exc)
        if job is not None:
            job.close()
        return subprocess.Popen(command, creationflags=flags, **io), None
    except BaseException:
        if job is not None:
            job.close()
        raise


def _sample(root: psutil.Process, known: set[psutil.Process]) -> int:
    """Remember the processes the solver has started; the memory they and the solver hold now, in bytes."""
    total = 0
    try:
        known.update(root.children(recursive=True))
    except psutil.Error:
        pass
    for p in (root, *known):
        try:
            mem = p.memory_info()
            total += int(getattr(mem, "pagefile", 0) or mem.rss)
        except psutil.Error:
            continue
    return total


def _kill_tree(proc: subprocess.Popen, job: Any, known: set[psutil.Process]) -> None:
    """Kill the solver and every process it started, and wait for them to go; raise if the solver stays.

    ``known`` holds process objects, not ids: they carry the start time, so a process that got the id of a
    finished one is never touched.
    """
    victims = set(known)
    if proc.poll() is None:
        try:
            root = psutil.Process(proc.pid)
            victims |= {root} if job is not None else {root, *root.children(recursive=True)}
        except psutil.Error:
            pass
    if job is not None:
        try:
            job.terminate(timeout=KILL_WAIT_SECONDS)
        except FeaError as exc:
            log.warning("the job object did not stop CalculiX: %s", exc)
    for p in victims:
        try:
            p.kill()
        except psutil.Error:
            continue
    _gone, alive = psutil.wait_procs(list(victims), timeout=KILL_WAIT_SECONDS)  # until they leave the process list
    if alive:
        log.warning("processes of CalculiX still running after kill: %s", [p.pid for p in alive])
    try:
        if proc.poll() is None:
            proc.kill()
    except OSError as exc:
        log.warning("CalculiX process %d could not be killed: %s", proc.pid, exc)
    try:
        proc.wait(timeout=KILL_WAIT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        raise SolverError(f"CalculiX process {proc.pid} is still running after it was killed", code="ccx_kill_failed",
                          hint="end the process by hand before starting another run in this folder",
                          details={"pid": proc.pid}) from exc


# ------------------------------------------------------------------------------------ public API
def _executable(build: str) -> tuple[Path, dict[str, str]]:
    if build not in BUILDS:
        raise InputError(f"unknown CalculiX build '{build}'", hint=f"one of {', '.join(BUILDS)}")
    s = settings()
    exe = s.require_ccx(build)
    if build == "conda":
        s.require_oracle()
        env = s.oracle_process_env()
    else:
        env = dict(os.environ)
    return exe, env


def _cancel_requested(cancel: CancelFn | None) -> bool:
    if cancel is None:
        return False
    if isinstance(cancel, threading.Event):
        return cancel.is_set()
    try:
        return bool(cancel())
    except JobCancelled:
        return True


def run_ccx(
    job_dir: str | Path,
    jobname: str,
    *,
    build: str = "multisolver",
    threads: int | None = None,
    timeout: float | None = None,
    cancel: CancelFn | None = None,
    progress: ProgressFn | None = None,
    env_extra: Mapping[str, str] | None = None,
    total_time: float | None = None,
    check: bool = True,
) -> CcxRun:
    """Run ``ccx -i jobname`` in ``job_dir`` and return the outcome; raise ``SolverError`` on failure if ``check``.

    ``cancel`` is an ``Event`` or a callable that returns true or raises ``JobCancelled`` (``ctx.check_cancelled``
    works). ``progress(fraction, message)`` matches ``ctx.progress``; the fraction is known only when
    ``total_time`` (the summed step times) is given. A run that ends after ``timeout`` seconds counts as timed
    out, and one whose cancel was asked for before the end was noticed counts as cancelled.
    """
    job_dir = Path(job_dir).resolve()
    if not jobname or any(c.isspace() for c in jobname) or Path(jobname).name != jobname:
        raise InputError(f"bad CalculiX job name '{jobname}'", hint="a file stem without spaces or folders")
    inp = job_dir / f"{jobname}.inp"
    if not inp.is_file():
        raise InputError(f"no input deck at {inp}", code="deck_missing")
    exe, env = _executable(build)
    n = int(settings().cpu_threads if threads is None else threads)
    if n < 1:
        raise InputError("threads must be at least 1")
    for var in (*THREAD_VARIABLES, *BLAS_THREAD_VARIABLES):
        env[var] = str(n)
    if build == "multisolver" and MULTISOLVER_JSON:
        env["CCX_JSON"] = "1"
    env.update({k: str(v) for k, v in (env_extra or {}).items()})

    log_path = job_dir / f"{jobname}.log"
    command = [str(exe), "-i", jobname]
    run = CcxRun(jobname=jobname, job_dir=str(job_dir), build=build, executable=str(exe), command=command,
                 threads=n, log_path=str(log_path))
    if _cancel_requested(cancel):  # before the log of an earlier run is emptied
        run.cancelled, run.log_path = True, ""
        if check:
            raise _failure(run)
        return run
    # outputs left by an earlier run keep their signature; only files this run writes are reported
    stale = {key: _signature(job_dir / f"{jobname}{suffix}") for suffix, key in OUTPUT_SUFFIXES.items()}
    watcher = _Watcher(job_dir, jobname, log_path, stale, progress, total_time)
    known: set[psutil.Process] = set()
    peak_sampled = 0
    t0 = time.perf_counter()

    def left() -> float:
        return float("inf") if timeout is None else timeout - (time.perf_counter() - t0)

    with log_path.open("wb") as log_fh:
        try:
            proc, job = _start(command, job_dir, env, log_fh)
        except OSError as exc:
            raise ToolMissingError(f"CalculiX ({build}) could not start: {exc}", hint="check the install") from exc
        run.pid = proc.pid
        try:
            root = psutil.Process(proc.pid) if job is None and proc.poll() is None else None
        except psutil.Error:
            root = None
        try:
            exited = False
            try:
                while not exited:
                    exited = proc.poll() is not None
                    run.cancelled = _cancel_requested(cancel)
                    run.timed_out = not run.cancelled and left() < 0
                    if exited or run.cancelled or run.timed_out:
                        break
                    if root is not None:  # the job object does both of these on Windows
                        peak_sampled = max(peak_sampled, _sample(root, known))
                    try:
                        watcher.poll()
                    except JobCancelled:
                        run.cancelled = True
                        break
                    try:
                        proc.wait(timeout=max(0.0, min(POLL_SECONDS, left())))
                    except subprocess.TimeoutExpired:
                        pass
            finally:  # also when the cancel or progress callback raised something else
                if not exited:
                    _kill_tree(proc, job, known)
            run.returncode = proc.poll()
        finally:
            run.wall_time = time.perf_counter() - t0
            if job is not None:
                try:
                    run.peak_memory_bytes = job.stats()["peak_job_memory_bytes"]
                except FeaError as exc:
                    log.debug("no peak memory for CalculiX: %s", exc)
                job.close()
    if run.peak_memory_bytes is None and peak_sampled:
        run.peak_memory_bytes = peak_sampled
    watcher.refresh()  # what was written since the last look, however the run ended
    if not (run.cancelled or run.timed_out):
        try:
            watcher.poll()
        except JobCancelled:
            run.cancelled = True

    try:
        text = _read_log(log_path)
    except OSError as exc:
        text, run.log_error = "", str(exc)
    parsed = parse_log(text)
    run.errors, run.warnings = parsed["errors"], parsed["warnings"]
    run.solver, run.cpus, run.finished, run.ccx_time = (parsed["solver"], parsed["cpus"], parsed["finished"],
                                                        parsed["ccx_time"])
    for suffix, key in OUTPUT_SUFFIXES.items():
        path = job_dir / f"{jobname}{suffix}"
        now = _signature(path)
        if now is not None and now != stale[key]:
            run.outputs[key] = str(path)
    run.increments, run.iterations = len(watcher.rows), watcher.iterations
    explicit = len(_EXPLICIT_RE.findall(text))
    if explicit:
        frd = Path(run.outputs["frd"]) if "frd" in run.outputs else None
        try:
            more = _explicit_increments(frd, {row[0] for row in watcher.rows}, explicit)
        except OSError as exc:
            log.warning("increments of the explicit steps not counted: %s", exc)
            more = None
        run.increments = None if more is None else run.increments + more
        run.increments_note = (
            "the explicit steps write no .sta rows and the .frd file does not tell their increments" if more is None
            else f"{more} increment(s) of the explicit steps counted up to their last result in the .frd file")
    run.ok = run_succeeded(run)
    log.debug("CalculiX %s %s: rc=%s ok=%s %.2f s", build, jobname, run.returncode, run.ok, run.wall_time)
    if check and not run.ok:
        raise _failure(run)
    return run


def run_succeeded(run: CcxRun) -> bool:
    """A run succeeded only if the log says "Job finished", nothing printed *ERROR and the return code is 0."""
    return bool(run.finished and not run.errors and run.returncode == 0 and not run.cancelled and not run.timed_out)


def _failure(run: CcxRun) -> Exception:
    details = {"run": run.to_dict(), "log_tail": run.log_tail() if run.log_path else ""}
    if run.cancelled:
        return JobCancelled("the CalculiX run was cancelled", details=details)
    if run.timed_out:
        return SolverError(f"CalculiX did not finish within the time limit ({run.wall_time:.1f} s)",
                           code="ccx_timeout", hint="raise the timeout or reduce the model", details=details)
    if run.log_error:
        return SolverError(f"the log of the CalculiX run cannot be read, so its outcome is unknown: {run.log_error}",
                           code="ccx_log_unreadable", hint=f"return code {run.returncode}; see {run.log_path}",
                           details=details)
    if run.errors:
        message = f"CalculiX stopped with an error: {run.errors[0]}"
    elif not run.finished:
        message = f"CalculiX stopped without finishing (return code {run.returncode})"
    else:
        message = f"CalculiX finished with return code {run.returncode}"
    return SolverError(message, code="ccx_failed", hint=f"see the log at {run.log_path}", details=details)


@lru_cache(maxsize=4)
def ccx_version(build: str = "multisolver") -> str:
    """The version line of a CalculiX build, e.g. ``2.24 (MultiSolver edition v2.24-multisolver-0.2)``."""
    exe, env = _executable(build)
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        out = subprocess.run([str(exe), "-v"], env=env, capture_output=True, text=True, errors="replace",
                             timeout=VERSION_TIMEOUT_SECONDS, creationflags=flags, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ToolMissingError(f"CalculiX ({build}) did not report its version: {exc}") from exc
    text = out.stdout + out.stderr
    m = re.search(r"Version\s+(\S+)", text)
    if not m:
        raise ToolMissingError(f"CalculiX ({build}) did not report its version", details={"output": text[-500:]})
    edition = re.search(r"MultiSolver edition\s+(\S+)", text)
    return f"{m.group(1)} (MultiSolver edition {edition.group(1)})" if edition else m.group(1)
