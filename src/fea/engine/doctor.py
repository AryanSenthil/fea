"""``fea doctor``: is this machine set up the way the plan says? It reads; it changes nothing.

``run_doctor()`` returns a ``DoctorReport``: checks grouped by area (machine, GPU, Python environment,
tools, runtime environment and, with ``deep=True``, short end-to-end runs), each with a status, the
measured value, what was expected and a plain-language hint. ``compare()`` lists the differences
between two machines' reports, split into those that matter and those that are expected.

Anything that loads a large or crash-prone library (Gmsh, OCP, Warp, CuPy, cuDSS, MUMPS, CalculiX) runs
in its own subprocess with a timeout, so a hang or crash is reported, not suffered. Gmsh and OCP never
share a process. The only files written are temporary: probe scripts and decks in a temporary folder,
and one empty file that tests whether the Warp cache folder is writable; all are removed.

Every command-line call except help imports this module, so nothing at module level may load NumPy, Warp or CuPy.

Every threshold below is a suggestion for the owner to review.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from fea.core.config import RUNTIME_ENV, Settings, read_toml, settings

if TYPE_CHECKING:
    from fea.core.results import Check

#: The values of ``fea.core.results.Status``, repeated because that module loads NumPy (a test keeps them equal).
Status = Literal["pass", "warn", "fail", "info"]

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------
# Thresholds and limits (suggestions the owner reviews)
# ----------------------------------------------------------------------------------------------

#: Seconds a version or import probe may take before it is stopped.
TOOL_TIMEOUT_S = 60.0
#: Seconds one deep check may take before it is stopped.
DEEP_TIMEOUT_S = 45.0
#: Seconds to wait for a stopped process to release its pipes.
KILL_GRACE_S = 5.0
#: Subprocess probes that run at the same time.
PARALLEL_PROBES = 4
#: Threads a probe subprocess may use (OpenMP, OpenBLAS, MKL).
PROBE_THREADS = 4
#: Oldest GPU architecture Warp supports (sm_75).
MIN_COMPUTE_CAPABILITY = (7, 5)
#: Oldest driver branch with CUDA minor-version compatibility, per CUDA major version.
MIN_DRIVER_FOR_CUDA_MAJOR = {13: 580.0, 12: 525.0}
#: Shortest GPU timeout (registry TdrDelay, seconds) accepted while timeout detection is on.
MIN_TDR_DELAY_S = 10
#: Windows' TdrDelay when the value is absent.
DEFAULT_TDR_DELAY_S = 2
#: Installed memory below which the machine is reported as small for FEA work.
MIN_MEMORY_GIB = 32.0
#: Available memory below which other work is probably crowding the machine.
MIN_FREE_MEMORY_GIB = 8.0
#: Free space on the project drive: warn below the first, fail below the second.
WARN_FREE_DISK_GIB = 100.0
FAIL_FREE_DISK_GIB = 10.0
#: First Windows 11 build number.
WINDOWS_11_FIRST_BUILD = 22000
#: Volume labels of the virtual drives cloud services mount.
CLOUD_DRIVE_LABELS = ("Google Drive", "OneDrive", "Dropbox", "iCloud Drive", "Box")
#: Deep checks solve a 2D Laplacian on a DEEP_GRID x DEEP_GRID grid (1600 unknowns).
DEEP_GRID = 40
#: Largest relative residual ||Ax - b|| / ||b|| accepted from each solver on that system.
CUDSS_FP64_MAX_RESIDUAL = 1e-12
CUDSS_FP32_MAX_RESIDUAL = 1e-5
CPU_DIRECT_MAX_RESIDUAL = 1e-12  # MUMPS and CHOLMOD
#: Largest error of the one-element CalculiX run, relative to the applied strain.
CCX_ONE_ELEMENT_RTOL = 1e-6
#: CalculiX version both builds must report.
CCX_VERSION = "2.24"
#: Array sizes of the Warp and CuPy checks.
WARP_TEST_SIZE = 4096
CUPY_TEST_SIZE = 1_000_000

Area = Literal["machine", "gpu", "python", "tools", "runtime", "deep"]
AREAS: tuple[str, ...] = ("machine", "gpu", "python", "tools", "runtime", "deep")
AREA_TITLES = {
    "machine": "Machine",
    "gpu": "GPU",
    "python": "Python environment",
    "tools": "Tools",
    "runtime": "Runtime environment",
    "deep": "Deep checks",
}
_STATUS_RANK = {"fail": 3, "warn": 2, "pass": 1, "info": 0}
RESULT_MARKER = "FEA_DOCTOR_RESULT "

# ----------------------------------------------------------------------------------------------
# Report models
# ----------------------------------------------------------------------------------------------


class DoctorCheck(BaseModel):
    """One finding: what was measured, what was expected, and how to fix it."""

    model_config = ConfigDict(extra="forbid")

    area: Area
    name: str  # stable dotted id, e.g. "gpu.driver"
    status: Status
    message: str
    value: str | int | float | bool | None = None
    expected: str = ""
    hint: str = ""
    seconds: float | None = None

    def to_check(self) -> Check:
        """The same finding as a ``fea.core.results.Check``."""
        from fea.core.results import Check

        number = self.value if isinstance(self.value, int | float) and not isinstance(self.value, bool) else None
        return Check(name=self.name, status=self.status, message=self.message, value=number)


class DoctorReport(BaseModel):
    """What ``fea doctor`` found on one machine. JSON-safe; ``compare`` diffs two of them."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    engine_version: str
    host: str
    created: str  # ISO 8601
    deep: bool
    status: Status  # the worst status among the checks (info does not count)
    summary: str
    seconds: float
    checks: list[DoctorCheck]
    facts: dict[str, Any] = Field(default_factory=dict)  # the machine fingerprint ``compare`` uses

    def by_area(self) -> dict[str, list[DoctorCheck]]:
        """Checks grouped by area, in the fixed area order."""
        out: dict[str, list[DoctorCheck]] = {}
        for area in AREAS:
            rows = [c for c in self.checks if c.area == area]
            if rows:
                out[area] = rows
        return out

    def check(self, name: str) -> DoctorCheck | None:
        """The check with this name, or None."""
        return next((c for c in self.checks if c.name == name), None)

    def counts(self) -> dict[str, int]:
        """How many checks have each status."""
        return {s: sum(c.status == s for c in self.checks) for s in ("pass", "warn", "fail", "info")}

    def text(self) -> str:
        """The report as plain text for a terminal."""
        lines = [f"fea doctor: {self.status.upper()}. {self.summary}"]
        for area, rows in self.by_area().items():
            lines += ["", AREA_TITLES[area]]
            for c in rows:
                took = f" [{c.seconds:.1f} s]" if c.seconds is not None else ""
                lines.append(f"  {c.status:<4}  {c.name:<30} {c.message}{took}")
                if c.status in ("warn", "fail") and c.hint:
                    lines.append(f"        hint: {c.hint}")
        return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
# Collecting checks
# ----------------------------------------------------------------------------------------------


class _Sink:
    """Collects checks and facts while the doctor runs."""

    def __init__(self) -> None:
        self.checks: list[DoctorCheck] = []
        self.facts: dict[str, Any] = {}

    def add(self, area: str, name: str, status: str, message: str, **kw: Any) -> DoctorCheck:
        chk = DoctorCheck(area=area, name=name, status=status, message=message, **kw)
        self.checks.append(chk)
        return chk

    def merge(self, outcome: ProbeOutcome) -> None:
        self.checks.extend(outcome.checks)
        self.facts.update(outcome.facts)


@dataclass
class _Ctx:
    """What every check may read: settings, lock files and per-machine expectations."""

    settings: Settings
    tools_lock: dict[str, Any]
    machine: dict[str, Any]  # machine.toml, or {}
    cards: list[dict[str, Any]] = field(default_factory=list)  # GPUs in PCI bus order, filled by the GPU area
    env: dict[str, str] = field(default_factory=lambda: dict(os.environ))  # as found: ``list_gpus`` changes it later
    cpu_lane: bool = False  # this process is the worker of a CPU lane: its settings say "no card" whatever the machine has

    @property
    def root(self) -> Path:
        return self.settings.root

    @property
    def expect(self) -> dict[str, Any]:
        """Optional per-machine expectations: the ``[doctor]`` table of machine.toml."""
        table = self.machine.get("doctor", {})
        return table if isinstance(table, dict) else {}


def _guarded(sink: _Sink, area: str, fn: Callable[[_Sink, _Ctx], None], ctx: _Ctx) -> None:
    """Run one check function; turn an unexpected exception into a failed check."""
    try:
        fn(sink, ctx)
    except Exception as exc:  # noqa: BLE001 - the doctor reports problems, it never raises them
        logger.exception("doctor check %s failed", fn.__name__)
        name = fn.__name__.removeprefix("_check_")
        sink.add(area, f"{area}.{name}", "fail", f"the check stopped early: {type(exc).__name__}: {exc}",
                 hint="this is a bug in fea doctor; the other checks are unaffected")


# ----------------------------------------------------------------------------------------------
# Subprocesses with a timeout
# ----------------------------------------------------------------------------------------------


@dataclass
class ProcResult:
    """What a subprocess did."""

    argv: list[str]
    returncode: int | None = None
    stdout: str = ""
    stderr: str = ""
    seconds: float = 0.0
    timed_out: bool = False
    error: str = ""  # set when the process could not start
    files: dict[str, str] = field(default_factory=dict)  # output files a probe asked to keep, by name

    def payload(self) -> dict[str, Any]:
        """The JSON a probe script printed after ``RESULT_MARKER``; raises ValueError if there is none."""
        for line in reversed(self.stdout.splitlines()):
            if line.startswith(RESULT_MARKER):
                return json.loads(line[len(RESULT_MARKER):])
        raise ValueError(f"no result printed (exit code {self.returncode}): {self.tail()}")

    def tail(self, chars: int = 300) -> str:
        """The end of the error output (or of the output), on one line."""
        text = (self.stderr.strip() or self.stdout.strip()).replace("\r", "")
        return " | ".join(text[-chars:].splitlines()) or "(no output)"


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill a process and everything it started."""
    with suppress(Exception):
        import psutil

        for child in psutil.Process(proc.pid).children(recursive=True):
            with suppress(psutil.Error):
                child.kill()
    with suppress(OSError):
        proc.kill()


def run_process(argv: list[str | Path], *, timeout: float, env: dict[str, str] | None = None,
                cwd: str | Path | None = None) -> ProcResult:
    """Run a program, stop it (and its children) after ``timeout`` seconds, never raise."""
    args = [str(a) for a in argv]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    t0 = time.perf_counter()
    try:
        proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env=env, cwd=cwd, creationflags=flags)
    except OSError as exc:
        return ProcResult(args, seconds=time.perf_counter() - t0, error=f"{type(exc).__name__}: {exc}")
    timed_out = False
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_tree(proc)
        try:
            out, err = proc.communicate(timeout=KILL_GRACE_S)
        except subprocess.TimeoutExpired:
            out, err = b"", b""
    decode = lambda b: (b or b"").decode("utf-8", errors="replace")  # noqa: E731
    return ProcResult(args, proc.returncode, decode(out), decode(err), time.perf_counter() - t0, timed_out)


@dataclass
class ProbeOutcome:
    """Checks and facts one probe produced."""

    checks: list[DoctorCheck]
    facts: dict[str, Any] = field(default_factory=dict)


@dataclass
class Probe:
    """A check that runs in its own process. ``argv`` gets the probe's temporary folder."""

    name: str  # the check name used when the probe itself fails, e.g. "deep.warp"
    area: Area
    what: str  # plain-language name, e.g. "the Warp kernel check"
    argv: Callable[[Path], list[str | Path]]
    evaluate: Callable[[ProcResult], ProbeOutcome]
    timeout: float
    env: dict[str, str] | None = None
    files: dict[str, str] = field(default_factory=dict)  # written into the temporary folder first
    hint: str = ""  # shown when the probe crashes or hangs
    keep: tuple[str, ...] = ()  # output files read back (into ``ProcResult.files``) before the folder goes


def run_probe(probe: Probe) -> ProbeOutcome:
    """Run a probe in a temporary folder; a crash, hang or unreadable result becomes a failed check."""
    with tempfile.TemporaryDirectory(prefix="fea-doctor-", ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        for rel, text in probe.files.items():
            (folder / rel).write_text(text, encoding="utf-8")
        result = run_process(probe.argv(folder), timeout=probe.timeout, env=probe.env, cwd=folder)
        for rel in probe.keep:
            with suppress(OSError):
                result.files[rel] = (folder / rel).read_text(encoding="utf-8", errors="replace")

    def failed(message: str) -> ProbeOutcome:
        return ProbeOutcome([DoctorCheck(area=probe.area, name=probe.name, status="fail", message=message,
                                         hint=probe.hint, seconds=round(result.seconds, 3))])

    if result.error:
        return failed(f"{probe.what} could not start: {result.error}")
    if result.timed_out:
        return failed(f"{probe.what} did not finish within {probe.timeout:g} s and was stopped")
    try:
        outcome = probe.evaluate(result)
    except Exception as exc:  # noqa: BLE001 - a crashed probe is a finding
        detail = str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"
        return failed(f"{probe.what} failed: {detail}")
    for chk in outcome.checks:
        if chk.seconds is None:
            chk.seconds = round(result.seconds, 3)
    return outcome


def _child_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for a probe: the runtime variables the engine sets, and a modest thread count."""
    env = dict(os.environ if base is None else base)
    for key, value in RUNTIME_ENV.items():
        env.setdefault(key, value)
    env.setdefault("WARP_CACHE_PATH", str(settings().root / ".cache" / "warp"))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[var] = str(PROBE_THREADS)
    return env


def _python_probe(name: str, area: Area, what: str, python: Path | str, script: str, args: Iterable[Any] = (),
                  *, evaluate: Callable[[ProcResult], ProbeOutcome], timeout: float,
                  env: dict[str, str] | None = None, hint: str = "") -> Probe:
    """A probe that runs ``script`` with ``python -I`` (isolated: no user site, no current folder)."""
    extra = [str(a) for a in args]
    return Probe(name=name, area=area, what=what, argv=lambda d: [python, "-I", d / "probe.py", *extra],
                 evaluate=evaluate, timeout=timeout, env=env if env is not None else _child_env(),
                 files={"probe.py": script}, hint=hint)


# ----------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------


def _reg(root: str, path: str, name: str) -> Any:
    """A registry value (read-only), or None."""
    try:
        import winreg

        with winreg.OpenKey(getattr(winreg, root), path) as key:
            return winreg.QueryValueEx(key, name)[0]
    except (ImportError, OSError):
        return None


def _reg_subkeys(root: str, path: str) -> list[str]:
    try:
        import winreg

        with winreg.OpenKey(getattr(winreg, root), path) as key:
            out, i = [], 0
            while True:
                try:
                    out.append(winreg.EnumKey(key, i))
                except OSError:
                    return out
                i += 1
    except (ImportError, OSError):
        return []


def _reg_values(root: str, path: str) -> dict[str, Any]:
    try:
        import winreg

        with winreg.OpenKey(getattr(winreg, root), path) as key:
            out, i = {}, 0
            while True:
                try:
                    name, value, _ = winreg.EnumValue(key, i)
                except OSError:
                    return out
                out[name] = value
                i += 1
    except (ImportError, OSError):
        return {}


def _gib(n: float) -> float:
    return round(n / 2**30, 1)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_sha256(path: Path) -> str | None:
    try:
        return _sha256(path) if path.is_file() else None
    except OSError:
        return None


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _read_toml(path: Path) -> dict[str, Any]:
    from fea.core.errors import InputError

    try:
        return read_toml(path)
    except (InputError, OSError):
        return {}


def _canon(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _installed() -> dict[str, str]:
    """Installed distributions of this interpreter: canonical name -> version."""
    out: dict[str, str] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            out.setdefault(_canon(name), dist.version)
    return out


def _dist_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _is_under(path: Path, parent: Path) -> bool:
    try:
        return os.path.normcase(str(path.resolve())).startswith(os.path.normcase(str(parent.resolve())).rstrip("\\/") + os.sep) \
            or os.path.normcase(str(path.resolve())) == os.path.normcase(str(parent.resolve()))
    except OSError:
        return False


def _find_exe(name: str, *candidates: Path | str | None) -> Path | None:
    """A program on PATH, else the first candidate path that exists."""
    import shutil

    found = shutil.which(name)
    if found:
        return Path(found)
    for cand in candidates:
        if cand and Path(cand).is_file():
            return Path(cand)
    return None


def _cloud_roots() -> list[tuple[str, Path]]:
    """Folders that a cloud service syncs (OneDrive, Windows sync roots, cloud virtual drives)."""
    roots: list[tuple[str, Path]] = []
    for var in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        if os.environ.get(var):
            roots.append(("OneDrive", Path(os.environ[var])))
    accounts = r"Software\Microsoft\OneDrive\Accounts"
    for acct in _reg_subkeys("HKEY_CURRENT_USER", accounts):
        folder = _reg("HKEY_CURRENT_USER", rf"{accounts}\{acct}", "UserFolder")
        if folder:
            roots.append(("OneDrive", Path(folder)))
    manager = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Explorer\SyncRootManager"
    for sub in _reg_subkeys("HKEY_LOCAL_MACHINE", manager):
        for value in _reg_values("HKEY_LOCAL_MACHINE", rf"{manager}\{sub}\UserSyncRoots").values():
            if isinstance(value, str) and value:
                roots.append((sub.split("!")[0] or "cloud sync", Path(value)))
    for vol in _volumes():
        if vol["cloud"]:
            roots.append((vol["label"], Path(vol["mount"])))
    seen, out = set(), []
    for provider, path in roots:
        key = os.path.normcase(str(path))
        if key not in seen:
            seen.add(key)
            out.append((provider, path))
    return out


#: File attributes that mark a cloud-files placeholder tree (OneDrive Files On-Demand and similar).
_CLOUD_ATTRIBUTES = 0x1000 | 0x40000 | 0x80000 | 0x100000 | 0x400000


def _cloud_provider(path: Path, roots: list[tuple[str, Path]]) -> str | None:
    """The cloud service that syncs ``path``, or None."""
    for provider, root in roots:
        if _is_under(path, root):
            return provider
    if sys.platform == "win32" and path.exists():
        attrs = ctypes.windll.kernel32.GetFileAttributesW(str(path))
        if attrs != 0xFFFFFFFF and attrs & _CLOUD_ATTRIBUTES:
            return "cloud files"
    return None


def _volumes() -> list[dict[str, Any]]:
    """Mounted volumes with file system, label, size and free space."""
    import psutil

    out = []
    for part in psutil.disk_partitions(all=False):
        label, fs = part.fstype, part.fstype
        if sys.platform == "win32":
            name_buf, fs_buf = ctypes.create_unicode_buffer(261), ctypes.create_unicode_buffer(261)
            if ctypes.windll.kernel32.GetVolumeInformationW(ctypes.c_wchar_p(part.mountpoint), name_buf, 261,
                                                             None, None, None, fs_buf, 261):
                label, fs = name_buf.value, fs_buf.value or fs
        try:
            usage = psutil.disk_usage(part.mountpoint)
            total, free = _gib(usage.total), _gib(usage.free)
        except OSError:
            total = free = None
        out.append({"mount": part.mountpoint, "fs": fs, "label": label if label != part.fstype else "",
                    "total_gib": total, "free_gib": free,
                    "cloud": any(c.lower() in (label or "").lower() for c in CLOUD_DRIVE_LABELS)})
    return out


def _writable(folder: Path) -> tuple[bool, str]:
    """Whether a file can be created in ``folder`` (probe file removed again)."""
    try:
        with tempfile.NamedTemporaryFile(dir=folder, prefix=".fea-doctor-", delete=True):
            pass
        return True, ""
    except OSError as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _version_tuple(text: str, parts: int = 2) -> tuple[int, ...] | None:
    m = re.match(r"(\d+)(?:\.(\d+))?(?:\.(\d+))?", text or "")
    if not m:
        return None
    return tuple(int(g or 0) for g in m.groups()[:parts])


# ----------------------------------------------------------------------------------------------
# Machine
# ----------------------------------------------------------------------------------------------


def _check_windows(sink: _Sink, ctx: _Ctx) -> None:
    if sys.platform != "win32":
        sink.add("machine", "machine.windows", "info", f"{platform.platform()}: not Windows; the platform targets Windows 11")
        return
    cv = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion"
    product = _reg("HKEY_LOCAL_MACHINE", cv, "ProductName") or "Windows"
    display = _reg("HKEY_LOCAL_MACHINE", cv, "DisplayVersion") or ""
    build = str(_reg("HKEY_LOCAL_MACHINE", cv, "CurrentBuildNumber") or platform.version().split(".")[-1])
    ubr = _reg("HKEY_LOCAL_MACHINE", cv, "UBR")
    number = int(build) if build.isdigit() else 0
    if number >= WINDOWS_11_FIRST_BUILD:
        product = product.replace("Windows 10", "Windows 11")  # the registry keeps saying "Windows 10"
    full = f"{build}.{ubr}" if ubr is not None else build
    text = f"{product} {display}, build {full}".replace("  ", " ")
    sink.facts["machine.windows"] = text
    ok = number >= WINDOWS_11_FIRST_BUILD
    sink.add("machine", "machine.windows", "pass" if ok else "warn", text, value=full, expected="Windows 11",
             hint="" if ok else "the platform is built and tested on Windows 11")


def _check_cpu(sink: _Sink, ctx: _Ctx) -> None:
    import psutil

    name = (_reg("HKEY_LOCAL_MACHINE", r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString")
            or platform.processor() or "unknown processor").strip()
    physical, logical = psutil.cpu_count(logical=False) or 0, psutil.cpu_count() or 0
    sink.facts.update({"machine.cpu": name, "machine.physical_cores": physical, "machine.logical_cores": logical})
    sink.add("machine", "machine.cpu", "pass" if physical else "warn",
             f"{name}: {physical} cores, {logical} logical processors", value=physical,
             expected="the core count differs from machine to machine")
    threads = ctx.settings.cpu_threads
    sink.facts["settings.cpu_threads"] = threads
    ok = 0 < threads <= max(physical, 1)
    sink.add("machine", "machine.cpu_threads", "pass" if ok else "warn",
             f"one solve uses {threads} threads by default ({physical} physical cores)", value=threads,
             expected=f"1 to {physical}",
             hint="" if ok else "set cpu_threads in machine.toml (or FEA_CPU_THREADS) to at most the physical core count")


def _check_processor_groups(sink: _Sink, ctx: _Ctx) -> None:
    if sys.platform != "win32":
        return
    k32 = ctypes.windll.kernel32
    k32.GetActiveProcessorGroupCount.restype = ctypes.c_ushort
    k32.GetActiveProcessorCount.restype = ctypes.c_ulong
    k32.GetActiveProcessorCount.argtypes = [ctypes.c_ushort]
    groups = [int(k32.GetActiveProcessorCount(g)) for g in range(k32.GetActiveProcessorGroupCount())]
    sink.facts["machine.processor_groups"] = groups
    if len(groups) > 1:
        msg = (f"{len(groups)} processor groups ({' + '.join(map(str, groups))} logical processors): "
               "on Windows 11 a process may run on all of them; a job pinned to a CPU lane stays inside one")
    else:
        msg = f"1 processor group ({groups[0] if groups else 0} logical processors)"
    sink.add("machine", "machine.processor_groups", "info", msg, value=len(groups))


def _check_memory(sink: _Sink, ctx: _Ctx) -> None:
    import psutil

    vm = psutil.virtual_memory()
    total, free = _gib(vm.total), _gib(vm.available)
    sink.facts["machine.memory_gib"] = total
    status = "pass"
    hint = ""
    if total < MIN_MEMORY_GIB:
        status, hint = "warn", f"under {MIN_MEMORY_GIB:g} GiB limits the model size a CPU solve can take"
    elif free < MIN_FREE_MEMORY_GIB:
        status, hint = "warn", "little memory is free; close other work before large solves"
    sink.add("machine", "machine.memory", status, f"{total:g} GiB installed, {free:g} GiB available", value=total,
             expected=f">= {MIN_MEMORY_GIB:g} GiB installed, >= {MIN_FREE_MEMORY_GIB:g} GiB available", hint=hint)


def _check_volumes(sink: _Sink, ctx: _Ctx) -> None:
    import psutil

    vols = _volumes()
    local = [v for v in vols if not v["cloud"]]
    sink.facts["machine.volumes"] = [v["mount"] for v in local]
    parts = []
    for v in vols:
        size = f"{v['free_gib']:g} of {v['total_gib']:g} GiB free" if v["total_gib"] is not None else "size unknown"
        kind = f"virtual drive of {v['label']}, not a disk" if v["cloud"] else f"{v['fs']}, {size}"
        parts.append(f"{v['mount'].rstrip(chr(92))} ({kind})")
    sink.add("machine", "machine.volumes", "info", "; ".join(parts) or "no volumes found", value=len(local))

    usage = psutil.disk_usage(str(ctx.root))
    free = _gib(usage.free)
    drive = os.path.splitdrive(str(ctx.root))[0] or str(ctx.root)
    sink.facts["machine.project_drive"] = drive
    status, hint = "pass", ""
    if free < FAIL_FREE_DISK_GIB:
        status, hint = "fail", "the project drive is almost full; solver scratch and results will not fit"
    elif free < WARN_FREE_DISK_GIB:
        status, hint = "warn", "large runs write tens of GB of scratch and results; free some space"
    sink.add("machine", "machine.disk_space", status, f"{free:g} GiB free on {drive} (the project drive)", value=free,
             expected=f">= {WARN_FREE_DISK_GIB:g} GiB free", hint=hint)


class _GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_ulong), ("Data2", ctypes.c_ushort), ("Data3", ctypes.c_ushort),
                ("Data4", ctypes.c_ubyte * 8)]


def _power_plan() -> tuple[str, str]:
    """The active power plan's name and GUID (read-only Windows power API)."""
    import uuid

    powrprof = ctypes.windll.powrprof
    guid = ctypes.POINTER(_GUID)()
    if powrprof.PowerGetActiveScheme(None, ctypes.byref(guid)) != 0:
        return "", ""
    try:
        gid = str(uuid.UUID(bytes_le=ctypes.string_at(guid, 16)))
        size = ctypes.c_ulong(0)
        powrprof.PowerReadFriendlyName(None, guid, None, None, None, ctypes.byref(size))
        buf = ctypes.create_string_buffer(size.value)
        powrprof.PowerReadFriendlyName(None, guid, None, None, buf, ctypes.byref(size))
        name = buf.raw.decode("utf-16-le", errors="replace").rstrip("\x00")
        return name, gid
    finally:
        ctypes.windll.kernel32.LocalFree(guid)


def _check_power_plan(sink: _Sink, ctx: _Ctx) -> None:
    if sys.platform != "win32":
        return
    name, gid = _power_plan()
    sink.facts["machine.power_plan"] = name
    sink.add("machine", "machine.power_plan", "info", f"power plan: {name or 'unknown'} ({gid or 'no GUID'})",
             value=name, expected="optional: High performance (the owner decides; plan phase 8)")


def _check_cloud_folder(sink: _Sink, ctx: _Ctx) -> None:
    roots = _cloud_roots()
    places = {"project": ctx.root, "Python environment": Path(sys.prefix), "workspace": ctx.settings.workspace}
    synced = {}
    for label, path in places.items():
        provider = _cloud_provider(path, roots)
        if provider:
            synced[label] = f"{path} ({provider})"
    sink.facts["machine.cloud_synced"] = sorted(synced)
    note = ""
    documents = _reg("HKEY_CURRENT_USER", r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders", "Personal")
    if documents and not synced:
        docs = Path(os.path.expandvars(documents))
        if _cloud_provider(docs, roots) and not _is_under(ctx.root, docs):
            note = f"; the Documents folder is redirected to {docs}, but the project is outside it"
    if synced:
        sink.add("machine", "machine.cloud_folder", "fail", "in a cloud-synced folder: " + "; ".join(synced.values()),
                 value=True, expected="project, .venv and workspace outside OneDrive and other synced folders",
                 hint="sync churn and on-demand files corrupt SQLite catalogs and slow runs; move the project to a "
                      "local folder such as C:\\Users\\<you>\\Documents (not the OneDrive one)")
    else:
        sink.add("machine", "machine.cloud_folder", "pass",
                 f"project {ctx.root} is not in a cloud-synced folder ({len(roots)} sync roots checked){note}",
                 value=False, expected="not in a cloud-synced folder")


def _check_long_paths(sink: _Sink, ctx: _Ctx) -> None:
    if sys.platform != "win32":
        return
    enabled = _reg("HKEY_LOCAL_MACHINE", r"SYSTEM\CurrentControlSet\Control\FileSystem", "LongPathsEnabled") == 1
    process = bool(ctypes.windll.ntdll.RtlAreLongPathsEnabled()) if hasattr(ctypes.windll.ntdll, "RtlAreLongPathsEnabled") else enabled
    sink.facts["machine.long_paths"] = enabled
    root_len = len(str(ctx.root))
    msg = (f"long paths {'enabled' if enabled else 'disabled'} (LongPathsEnabled), "
           f"{'on' if process else 'off'} for this process; project path is {root_len} characters")
    sink.add("machine", "machine.long_paths", "pass" if enabled and process else "warn", msg, value=enabled,
             expected="LongPathsEnabled = 1",
             hint="" if enabled and process else "deep run folders can pass 260 characters; the owner can enable "
                  "long paths (admin: Group Policy 'Enable Win32 long paths' or the LongPathsEnabled registry value)")


MACHINE_CHECKS = (_check_windows, _check_cpu, _check_processor_groups, _check_memory, _check_volumes,
                  _check_power_plan, _check_cloud_folder, _check_long_paths)

# ----------------------------------------------------------------------------------------------
# GPU
# ----------------------------------------------------------------------------------------------

_DRIVER_MODELS = {0: "WDDM", 1: "TCC", 2: "MCDM"}


def _nvml_cards() -> tuple[str, int, list[dict[str, Any]], str]:
    """Driver version, driver CUDA version (e.g. 13020), the cards in PCI bus order, and where the list came from.

    The cards come from ``fea.engine.gpus.list_gpus`` (which applies the runtime environment to this process
    before it starts the CUDA driver); from NVML directly if that fails.
    """
    import pynvml

    def text(v: Any) -> str:
        return v.decode() if isinstance(v, bytes) else str(v)

    def safe(fn: Callable[[], Any], default: Any = None) -> Any:
        try:
            return fn()
        except pynvml.NVMLError:
            return default

    pynvml.nvmlInit()
    try:
        driver = text(pynvml.nvmlSystemGetDriverVersion())
        cuda = int(pynvml.nvmlSystemGetCudaDriverVersion_v2())
        cards = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem = safe(lambda h=h: pynvml.nvmlDeviceGetMemoryInfo(h))
            model = safe(lambda h=h: pynvml.nvmlDeviceGetDriverModel(h))
            cc = safe(lambda h=h: pynvml.nvmlDeviceGetCudaComputeCapability(h), (0, 0))
            active = bool(safe(lambda h=h: pynvml.nvmlDeviceGetDisplayActive(h), 0))
            cards.append({
                "nvml_index": i,
                "name": text(pynvml.nvmlDeviceGetName(h)),
                "bus_id": text(pynvml.nvmlDeviceGetPciInfo(h).busId),
                "memory_gib": _gib(mem.total) if mem else None,
                "used_gib": _gib(mem.used) if mem else None,
                "display_active": active,
                "drives_display": active or bool(safe(lambda h=h: pynvml.nvmlDeviceGetDisplayMode(h), 0)),
                "compute_capability": [int(cc[0]), int(cc[1])],
                "driver_model": _DRIVER_MODELS.get(model[0], str(model[0])) if model else None,
                "kernel_timeout": None,
            })
    finally:
        with suppress(Exception):
            pynvml.nvmlShutdown()
    cards.sort(key=lambda c: c["bus_id"].lower())
    for pci_index, card in enumerate(cards):
        card["index"] = pci_index  # the CUDA index under CUDA_DEVICE_ORDER=PCI_BUS_ID
    source = "NVML"
    try:
        from fea.engine.gpus import list_gpus

        cards = [{
            "index": g.index, "nvml_index": g.nvml_index, "name": g.name, "bus_id": g.pci_bus_id,
            "memory_gib": _gib(g.memory_total_bytes), "used_gib": _gib(g.memory_used_bytes),
            "display_active": g.display_active, "drives_display": g.drives_display,
            "compute_capability": [int(v) for v in g.compute_capability], "driver_model": g.driver_model,
            "kernel_timeout": g.kernel_timeout,
        } for g in list_gpus()]
        source = "fea.engine.gpus"
    except Exception:  # noqa: BLE001 - fall back to the NVML list read above
        logger.exception("fea.engine.gpus.list_gpus failed; using NVML directly")
    return driver, cuda, cards, source


def _short_bus(bus_id: str) -> str:
    """``00000000:23:00.0`` -> ``23:00.0``."""
    return bus_id.split(":", 1)[1].lower() if bus_id.count(":") >= 2 else bus_id.lower()


def _cuda_runtime() -> tuple[str, str]:
    """The bundled CUDA runtime version (major.minor) and where it came from."""
    for dist in ("nvidia-cuda-runtime", "cuda-toolkit"):
        version = _dist_version(dist)
        if version:
            major_minor = _version_tuple(version)
            return (f"{major_minor[0]}.{major_minor[1]}" if major_minor else version), f"{dist} {version}"
    return "", "no CUDA runtime wheel installed"


def _no_card_needed(ctx: _Ctx) -> bool:
    """GPU use is switched off (gpu_device "none", no card in gpu_lanes) and machine.toml does not expect a card or a driver."""
    if ctx.cpu_lane and str(ctx.machine.get("gpu_device", "")).strip().lower() != "none":
        return False  # the lane set gpu_device to "none", not the owner
    return ctx.settings.gpu_device is None and not ctx.settings.gpu_lanes and not ctx.expect.get("gpu_count") and not ctx.expect.get("driver")


def _cannot_judge(ctx: _Ctx) -> bool:
    """In a CPU lane, with nothing in machine.toml about cards: this process cannot tell whether one is missing."""
    return ctx.cpu_lane and not _no_card_needed(ctx) and not ctx.expect.get("gpu_count") and not ctx.expect.get("driver")


#: In a CPU lane the doctor cannot judge what is missing: the engine's own process knows the settings.
_CPU_LANE_HINT = "this check ran as a job in a CPU lane, which uses no card; system.doctor says whether this machine is meant to have one"


def _check_gpus(sink: _Sink, ctx: _Ctx) -> None:
    try:
        driver, cuda, cards, source = _nvml_cards()
    except Exception as exc:  # noqa: BLE001 - no NVML means no NVIDIA driver; that is a finding
        sink.facts["gpu.count"] = 0
        if _no_card_needed(ctx):
            sink.add("gpu", "gpu.nvml", "info", f"no NVIDIA driver was found ({type(exc).__name__}: {exc}); GPU use is switched off, so none is needed")
            return
        if _cannot_judge(ctx):
            sink.add("gpu", "gpu.nvml", "warn", f"no NVIDIA driver was found ({type(exc).__name__}: {exc})",
                     expected="an NVIDIA driver with NVML, unless GPU use is switched off", hint=_CPU_LANE_HINT)
            return
        sink.add("gpu", "gpu.nvml", "fail", f"NVML could not be loaded: {type(exc).__name__}: {exc}",
                 expected="an NVIDIA driver with NVML",
                 hint="install the NVIDIA RTX Enterprise driver (the same build on both machines); "
                      "GPU solves fall back to the CPU until then")
        return
    ctx.cards = cards
    cuda_text = f"{cuda // 1000}.{(cuda % 1000) // 10}"
    runtime, runtime_src = _cuda_runtime()
    sink.facts.update({
        "gpu.count": len(cards),
        "gpu.source": source,
        "gpu.names": [c["name"] for c in cards],
        "gpu.display": [c["index"] for c in cards if c["display_active"]],
        "gpu.driver": driver,
        "gpu.cuda_driver": cuda_text,
        "gpu.cuda_runtime": runtime,
    })
    if not cards and _cannot_judge(ctx):
        sink.add("gpu", "gpu.cards", "warn", "no NVIDIA GPU was found", value=0,
                 expected="at least 1 NVIDIA GPU, unless GPU use is switched off", hint=_CPU_LANE_HINT)
    elif not cards and _no_card_needed(ctx):
        sink.add("gpu", "gpu.cards", "info", "no NVIDIA GPU was found; GPU use is switched off, so none is needed", value=0)
    else:
        sink.add("gpu", "gpu.cards", "pass" if cards else "fail",
                 f"{len(cards)} NVIDIA GPU(s) in PCI bus order ({source}): " + ", ".join(c["name"] for c in cards),
                 value=len(cards), expected="at least 1 NVIDIA GPU",
                 hint="" if cards else "NVML sees no GPU; check the card and the driver")
    for c in cards:
        cc = tuple(c["compute_capability"])
        role = "drives a display" if c["display_active"] else ("display attached" if c["drives_display"] else "no display")
        limit = {True: ", CUDA kernel time limit on", False: ", no CUDA kernel time limit"}.get(c.get("kernel_timeout"), "")
        msg = (f"GPU {c['index']}, bus {_short_bus(c['bus_id'])}: {c['name']}, {c['memory_gib']:g} GiB "
               f"({c['used_gib']:g} GiB in use), sm_{cc[0]}{cc[1]}, {c['driver_model']}, {role}{limit}")
        ok = cc >= MIN_COMPUTE_CAPABILITY
        sink.add("gpu", f"gpu.card{c['index']}", "pass" if ok else "fail", msg, value=f"sm_{cc[0]}{cc[1]}",
                 expected=f"compute capability >= {MIN_COMPUTE_CAPABILITY[0]}.{MIN_COMPUTE_CAPABILITY[1]}",
                 hint="" if ok else "Warp needs sm_75 or newer; this card cannot run the GPU kernels")
    display = [c for c in cards if c["display_active"]]
    where = ", ".join(f"GPU {c['index']} (bus {_short_bus(c['bus_id'])})" for c in display) or "no NVIDIA GPU"
    sink.add("gpu", "gpu.display", "info", f"the display is on {where}", value=",".join(str(c["index"]) for c in display))

    # Driver branch and the per-machine expectation.
    branch = float(_version_tuple(driver, 2)[0]) if _version_tuple(driver) else 0.0
    rt = _version_tuple(runtime) if runtime else None
    floor = MIN_DRIVER_FOR_CUDA_MAJOR.get(rt[0] if rt else 13, 0.0)
    want = str(ctx.expect.get("driver", "")).strip()
    status, hint = "pass", ""
    expected = f"branch >= R{floor:g} (CUDA minor-version compatibility); the same build on both machines"
    if branch < floor:
        status, hint = "fail", f"driver {driver} is older than R{floor:g}; the CUDA {runtime} wheels need R{floor:g} or newer"
    if want:
        expected = f"{want} (machine.toml [doctor] driver)"
        if want != driver:
            status, hint = "fail", f"machine.toml expects driver {want}; install that build or update machine.toml"
    sink.add("gpu", "gpu.driver", status, f"NVIDIA driver {driver}", value=driver, expected=expected, hint=hint)

    # The driver's CUDA version against the bundled runtime.
    drv = (cuda // 1000, (cuda % 1000) // 10)
    if not rt:
        sink.add("gpu", "gpu.cuda", "fail", f"driver supports CUDA {cuda_text}; {runtime_src}", value=cuda_text,
                 hint="the CUDA runtime wheels are missing; run 'uv sync --locked'")
    elif drv[0] < rt[0]:
        sink.add("gpu", "gpu.cuda", "fail", f"driver supports CUDA {cuda_text}, the bundled runtime is {runtime} ({runtime_src})",
                 value=cuda_text, expected=f"driver CUDA major >= {rt[0]}",
                 hint=f"the driver is a CUDA {drv[0]} driver; install a driver of branch R{floor:g} or newer")
    elif drv < rt:
        sink.add("gpu", "gpu.cuda", "pass",
                 f"driver supports CUDA {cuda_text}, the bundled runtime is {runtime} ({runtime_src}): newer runtime, "
                 f"same major, covered by minor-version compatibility (driver >= R{floor:g})",
                 value=cuda_text, expected=f"CUDA {rt[0]}.x driver, R{floor:g} or newer")
    else:
        sink.add("gpu", "gpu.cuda", "pass", f"driver supports CUDA {cuda_text}, the bundled runtime is {runtime} ({runtime_src})",
                 value=cuda_text, expected=f"driver CUDA >= {runtime}")

    want_count = ctx.expect.get("gpu_count")
    if want_count is not None and int(want_count) != len(cards):
        sink.add("gpu", "gpu.count", "fail", f"{len(cards)} GPU(s) found, machine.toml expects {want_count}",
                 value=len(cards), expected=str(want_count), hint="check that every card is seated and powered")


def _check_job_cards(sink: _Sink, ctx: _Ctx) -> None:
    """The cards the engine's jobs use when ``gpu_lanes`` names them (they need not be ``gpu_device``)."""
    lanes, cards = ctx.settings.gpu_lanes, ctx.cards
    if lanes is None or not cards:
        return
    missing = [g for g in lanes if not 0 <= g < len(cards)]
    named = ", ".join(f"GPU {g}" for g in lanes) or "no GPU"
    if missing:
        sink.add("gpu", "gpu.job_cards", "fail", f"gpu_lanes asks for GPU {', '.join(map(str, missing))}, but there are only {len(cards)} GPU(s) "
                 f"(0..{len(cards) - 1}): the engine does not start with it", value=list(lanes), expected=f"0..{len(cards) - 1}",
                 hint="correct gpu_lanes in machine.toml (or FEA_GPU_LANES), or remove it")
    else:
        sink.add("gpu", "gpu.job_cards", "info", f"jobs use {named} (gpu_lanes); gpu_device does not choose their card", value=list(lanes))


def _check_compute_device(sink: _Sink, ctx: _Ctx) -> None:
    cards = ctx.cards
    if not cards:
        return
    _check_job_cards(sink, ctx)
    idx = ctx.settings.gpu_device
    sink.facts["settings.gpu_device"] = idx
    raw = ctx.machine.get("gpu_device")
    from_env = bool(os.environ.get("FEA_GPU_DEVICE"))
    if raw not in (None, "") and not from_env and str(raw).strip().lower() != ("none" if idx is None else str(idx)):
        sink.add("gpu", "gpu.compute_device", "fail",
                 f"machine.toml sets gpu_device = {raw}, but the settings resolve to {idx}", value=idx,
                 expected=str(raw),
                 hint="the settings did not take gpu_device from machine.toml; check the file parses and that "
                      "FEA_GPU_DEVICE is not set to something else")
        return
    if idx is None and ctx.cpu_lane:
        sink.add("gpu", "gpu.compute_device", "info", "this job runs in a CPU lane, because the engine has no GPU lane: it uses no card", value="none")
        return
    if idx is None:
        sink.add("gpu", "gpu.compute_device", "info",
                 f"GPU use is switched off by {'FEA_GPU_DEVICE' if from_env else 'gpu_device in machine.toml'} "
                 "(\"none\"): this process computes on the CPU", value="none")
        return
    if idx < 0 or idx >= len(cards):
        fallback = f"GPU 0{' (it drives a display)' if cards[0]['drives_display'] else ''}"  # as fea.core.gpu.resolve_device
        sink.add("gpu", "gpu.compute_device", "fail",
                 f"the compute device is {idx}, but there are only {len(cards)} GPU(s) (0..{len(cards) - 1}): "
                 f"GPU work in this process falls back to {fallback}"
                 + (", and the engine does not start with it" if ctx.settings.gpu_lanes is None and ctx.settings.gpu_device_set else ""),
                 value=idx, expected=f"0..{len(cards) - 1}",
                 hint="set gpu_device in machine.toml (or FEA_GPU_DEVICE) to a card that exists, or remove it and the engine chooses one")
        return
    card = cards[idx]
    sink.facts.update({
        "gpu.compute.name": card["name"],
        "gpu.compute.memory_gib": card["memory_gib"],
        "gpu.compute.capability": card["compute_capability"],
        "gpu.compute.drives_display": card["drives_display"],
        "gpu.compute.kernel_timeout": card.get("kernel_timeout"),
        "gpu.compute.driver_model": card["driver_model"],
    })
    msg = f"compute device {idx} is {card['name']} on bus {_short_bus(card['bus_id'])}"
    if not ctx.settings.gpu_device_set:
        msg += " (chosen by the engine: gpu_device is not set)"
    if card["drives_display"]:
        sink.add("gpu", "gpu.compute_device", "warn", msg + ", which also drives a display", value=idx,
                 expected="a card that drives no display",
                 hint="long kernels on a display card stall the desktop and can hit the GPU timeout (TDR): Windows then "
                      "resets the card, and the engine runs that job once more in a new process and ends it with 'gpu_lost' "
                      "when it happens again. Keep kernels short or add a display card")
    else:
        sink.add("gpu", "gpu.compute_device", "pass", msg + ", which drives no display", value=idx,
                 expected="a card that drives no display")


def _check_tdr(sink: _Sink, ctx: _Ctx) -> None:
    if sys.platform != "win32":
        return
    key = r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers"
    delay = _reg("HKEY_LOCAL_MACHINE", key, "TdrDelay")
    level = _reg("HKEY_LOCAL_MACHINE", key, "TdrLevel")
    seconds = int(delay) if delay is not None else DEFAULT_TDR_DELAY_S
    sink.facts.update({"gpu.tdr_delay": seconds, "gpu.tdr_level": level})
    shown = f"TdrDelay {seconds} s{'' if delay is not None else ' (Windows default)'}"
    if level == 0:
        sink.add("gpu", "gpu.tdr", "pass", f"{shown}, TdrLevel 0: GPU timeout detection is off, so long kernels "
                 "are never reset (a hung kernel on the display card freezes the screen instead)",
                 value=seconds, expected=f"detection off, or TdrDelay >= {MIN_TDR_DELAY_S} s")
        return
    ok = seconds >= MIN_TDR_DELAY_S
    sink.add("gpu", "gpu.tdr", "pass" if ok else "warn", f"{shown}: Windows resets a GPU whose kernel runs longer",
             value=seconds, expected=f"TdrDelay >= {MIN_TDR_DELAY_S} s",
             hint="" if ok else f"kernels longer than {seconds} s are killed on WDDM cards, and a job that meets this twice ends with "
                  "'gpu_lost'; the owner can raise TdrDelay (admin, registry, reboot) or keep kernels short")


GPU_CHECKS = (_check_gpus, _check_compute_device, _check_tdr)

# ----------------------------------------------------------------------------------------------
# Python environment
# ----------------------------------------------------------------------------------------------


def _check_interpreter(sink: _Sink, ctx: _Ctx) -> None:
    version = platform.python_version()
    base = Path(getattr(sys, "_base_executable", sys.executable))
    want = str(ctx.tools_lock.get("python", {}).get("version") or "").strip()
    pinned_file = ctx.root / ".python-version"
    if not want and pinned_file.is_file():
        want = pinned_file.read_text(encoding="utf-8").strip()
    uv_dir = os.environ.get("UV_PYTHON_INSTALL_DIR") or str(Path.home() / ".local" / "uv" / "python")  # as scripts/env.ps1 sets it
    sink.facts["python.version"] = version
    sink.facts["python.executable"] = str(sys.executable)
    problems, hints = [], []
    if "windowsapps" in str(base).lower():
        problems.append("it is the Windows Store stub")
        hints.append("run the project's .venv\\Scripts\\python.exe (uv's CPython), never the Store 'python'")
    if want and version != want:
        problems.append(f"the plan pins {want}")
        hints.append(f"'uv python install {want}' and 'uv sync --locked'")
    from_uv = _is_under(base, Path(uv_dir))
    where = f"from uv's directory {uv_dir}" if from_uv else f"base interpreter {base}"
    msg = f"Python {version} at {sys.executable} ({where})"
    if problems:
        sink.add("python", "python.interpreter", "fail", msg + ": " + "; ".join(problems), value=version,
                 expected=f"CPython {want} from uv", hint="; ".join(hints))
    elif not from_uv:
        sink.add("python", "python.interpreter", "warn", msg, value=version, expected=f"CPython {want} under {uv_dir}",
                 hint="the interpreter is not uv's managed CPython; recreate .venv with 'uv sync --locked'")
    else:
        sink.add("python", "python.interpreter", "pass", msg, value=version, expected=f"CPython {want} from uv")
    in_venv = _is_under(Path(sys.prefix), ctx.root / ".venv")
    sink.add("python", "python.venv", "pass" if in_venv else "warn",
             f"environment {sys.prefix}" + (" (the project's .venv)" if in_venv else " (not the project's .venv)"),
             value=in_venv, expected=str(ctx.root / ".venv"),
             hint="" if in_venv else "run fea from the project's .venv; package checks below describe this interpreter")


def _requirements(pyproject: dict[str, Any]) -> tuple[list[str], list[str], dict[str, list[str]]]:
    """Required dependency strings, their groups' names, and the optional groups."""
    deps = list(pyproject.get("project", {}).get("dependencies", []))
    groups = pyproject.get("dependency-groups", {})
    default = pyproject.get("tool", {}).get("uv", {}).get("default-groups", ["dev"])
    if default == "all":
        default = list(groups)
    required = deps + [r for g in default for r in groups.get(g, []) if isinstance(r, str)]
    optional = {g: [r for r in rs if isinstance(r, str)] for g, rs in groups.items() if g not in default}
    return required, list(default), optional


def _check_pins(sink: _Sink, ctx: _Ctx) -> None:
    from packaging.requirements import Requirement

    pyproject = _read_toml(ctx.root / "pyproject.toml")
    if not pyproject:
        sink.add("python", "python.pins", "fail", f"pyproject.toml not found or unreadable in {ctx.root}",
                 hint="run fea from the project folder or set FEA_ROOT")
        return
    installed = _installed()
    sink.facts["python.packages"] = dict(sorted(installed.items()))
    required, groups, optional = _requirements(pyproject)
    bad, pinned = [], 0
    for text in required:
        req = Requirement(text)
        if req.marker and not req.marker.evaluate():
            continue
        have = installed.get(_canon(req.name))
        pinned += any(s.operator == "==" for s in req.specifier)
        if have is None:
            bad.append(f"{req.name} missing (wants {req.specifier or 'any'})")
        elif req.specifier and not req.specifier.contains(have, prereleases=True):
            bad.append(f"{req.name} {have} (wants {req.specifier})")
    groups_text = ", ".join(["project"] + groups)
    if bad:
        sink.add("python", "python.pins", "fail", f"{len(bad)} of {len(required)} requirements differ: " + "; ".join(bad),
                 value=len(bad), expected=f"every requirement of pyproject.toml ({groups_text}) installed as pinned",
                 hint="run 'uv sync --locked' (never pip install into .venv)")
    else:
        sink.add("python", "python.pins", "pass",
                 f"all {len(required)} requirements of pyproject.toml ({groups_text}) installed; {pinned} exact pins match",
                 value=0, expected="every pinned version installed")
    for group, reqs in optional.items():
        names = [Requirement(r).name for r in reqs]
        present = [n for n in names if _canon(n) in installed]
        sink.add("python", f"python.group.{group}", "info",
                 f"optional group '{group}' ({', '.join(names)}): {len(present)} of {len(names)} installed",
                 value=len(present))


def _marker_ok(marker: str | None) -> bool:
    if not marker:
        return True
    try:
        from packaging.markers import Marker

        return Marker(marker).evaluate({"extra": ""})
    except Exception:  # noqa: BLE001 - an unreadable marker counts as applicable
        return True


def _lock_closure(lock: dict[str, Any], project: str, groups: Iterable[str]) -> dict[str, str]:
    """Packages (canonical name -> locked version) the project and the given groups need, per uv.lock."""
    by_name: dict[str, dict[str, Any]] = {}
    for pkg in lock.get("package", []):
        by_name.setdefault(_canon(pkg["name"]), pkg)
    root = by_name.get(_canon(project))
    if root is None:
        return {}
    need = {_canon(project): root.get("version", "")}
    todo = list(root.get("dependencies", []))
    for group in groups:
        todo += root.get("dev-dependencies", {}).get(group, [])
    done: set[tuple[str, str]] = set()
    while todo:
        dep = todo.pop()
        if not _marker_ok(dep.get("marker")):
            continue
        name = _canon(dep["name"])
        pkg = by_name.get(name)
        if pkg is None:
            continue
        for extra in ["", *dep.get("extra", [])]:
            if (name, extra) in done:
                continue
            done.add((name, extra))
            need[name] = pkg.get("version", "")
            todo += pkg.get("dependencies", []) if not extra else pkg.get("optional-dependencies", {}).get(extra, [])
    return need


def _check_lock(sink: _Sink, ctx: _Ctx) -> None:
    root = ctx.root
    for key, rel in (("lock.pyproject", "pyproject.toml"), ("lock.uv_lock", "uv.lock"), ("lock.pixi_lock", "oracle/pixi.lock"),
                     ("lock.tools_lock", "tools.lock.json"), ("lock.python_version", ".python-version")):
        sink.facts[key] = _file_sha256(root / rel)
    lock_path = root / "uv.lock"
    if not lock_path.is_file():
        sink.add("python", "python.lock", "fail", f"uv.lock is missing from {root}", expected="uv.lock present",
                 hint="restore uv.lock from git; both machines must install from the same lock")
        return
    lock = _read_toml(lock_path)
    pyproject = _read_toml(root / "pyproject.toml")
    project = pyproject.get("project", {}).get("name", "fea-engine")
    _, groups, _ = _requirements(pyproject)
    need = _lock_closure(lock, project, groups)
    installed = _installed()
    missing = sorted(n for n in need if n not in installed)
    wrong = sorted(f"{n} {installed[n]} (lock {v})" for n, v in need.items() if n in installed and v and installed[n] != v)
    locked = {_canon(p["name"]) for p in lock.get("package", [])}
    optional_missing = sorted(n for n in locked - set(need) if n not in installed)
    tail = f"; {len(optional_missing)} packages of optional groups not installed" if optional_missing else ""
    short = sink.facts["lock.uv_lock"][:12] if sink.facts.get("lock.uv_lock") else "?"
    if missing or wrong:
        sink.add("python", "python.lock", "fail",
                 f"{len(missing)} locked packages missing, {len(wrong)} at another version: "
                 + "; ".join(missing[:10] + wrong[:10]), value=len(missing) + len(wrong),
                 expected="every package uv.lock needs, at the locked version", hint="run 'uv sync --locked'")
    else:
        sink.add("python", "python.lock", "pass",
                 f"uv.lock (sha256 {short}) present; all {len(need)} packages it needs are installed at the locked "
                 f"version{tail}", value=0, expected="installed set equals the lock")


PYTHON_CHECKS = (_check_interpreter, _check_pins, _check_lock)

# ----------------------------------------------------------------------------------------------
# Runtime environment
# ----------------------------------------------------------------------------------------------


def _persistent_env(name: str) -> tuple[str | None, str]:
    """A variable saved in the Windows environment (for example by setx or an installer), and its scope."""
    user = _reg("HKEY_CURRENT_USER", "Environment", name)
    if user is not None:
        return str(user), "user"
    system = _reg("HKEY_LOCAL_MACHINE", r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment", name)
    return (str(system), "machine") if system is not None else (None, "")


def _check_cuda_cache_size(sink: _Sink, have: str | None, saved: str | None, scope: str) -> None:
    """``CUDA_CACHE_MAXSIZE``: the one variable where apply_runtime_env() replaces a value it finds, if it is smaller."""
    name = "CUDA_CACHE_MAXSIZE"
    want = RUNTIME_ENV[name]
    inherited = saved if have is None else have
    where = f" (saved in the Windows {scope} environment)" if saved is not None and saved == inherited else ""
    try:
        kept = inherited is not None and int(inherited) >= int(want)
    except ValueError:
        kept = False
    if inherited is None:
        status, message = "info", f"{name} is not set in this process; apply_runtime_env() sets it to '{want}' when the engine starts"
    elif kept:
        status, message = "pass", f"{name}={inherited}{where}"
    else:
        status, message = "info", f"{name}={inherited}{where}; the engine raises it to {want} in its own processes"
    sink.add("runtime", f"runtime.env.{name}", status, message, value=inherited, expected=f">= {want} in engine processes")


def _check_runtime_env(sink: _Sink, ctx: _Ctx) -> None:
    wanted = dict(RUNTIME_ENV)
    wanted["WARP_CACHE_PATH"] = str(ctx.root / ".cache" / "warp")
    for name, want in wanted.items():
        have = ctx.env.get(name)
        saved, scope = _persistent_env(name)
        origin = f" (saved in the Windows {scope} environment)" if saved is not None and saved == have else ""
        fix = (f"the {scope} environment sets {name}={saved} and apply_runtime_env() never overrides it; "
               f"the owner can remove it (System Properties > Environment Variables{', admin' if scope == 'machine' else ''})"
               if saved is not None else f"apply_runtime_env() never overrides a value that is already set; unset {name}")
        sink.facts[f"runtime.{name}"] = have
        if name == "CUDA_CACHE_MAXSIZE":
            _check_cuda_cache_size(sink, have, saved, scope)
            continue
        check = f"runtime.env.{name}"
        if have is None:
            if saved is not None and saved != want:
                status = "fail" if name == "CUDA_DEVICE_ORDER" else "warn"
                sink.add("runtime", check, status, f"{name} is not set here, but the Windows {scope} environment sets "
                         f"it to '{saved}', which apply_runtime_env() will not override", value=saved, expected=want, hint=fix)
            else:
                sink.add("runtime", check, "info", f"{name} is not set in this process; apply_runtime_env() sets it "
                         f"to '{want}' when the engine starts", value=None, expected=want)
        elif have == want:
            sink.add("runtime", check, "pass", f"{name}={have}{origin}", value=have, expected=want)
        elif name == "CUDA_DEVICE_ORDER":
            sink.add("runtime", check, "fail", f"{name}={have}{origin}: CUDA device numbers will not follow the PCI bus "
                     "order", value=have, expected=want,
                     hint=fix + "; otherwise 'gpu_device' may pick the display card")
        elif name == "WARP_CACHE_PATH":
            sink.add("runtime", check, "info", f"{name}={have}{origin} (custom; the default is {want})", value=have,
                     expected=want)
        else:
            sink.add("runtime", check, "warn", f"{name}={have}{origin}, not the engine's {want}", value=have,
                     expected=want, hint=fix)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    sink.facts["runtime.CUDA_VISIBLE_DEVICES"] = visible
    if visible is not None:
        sink.add("runtime", "runtime.env.CUDA_VISIBLE_DEVICES", "warn",
                 f"CUDA_VISIBLE_DEVICES={visible} hides or renumbers GPUs for every CUDA library", value=visible,
                 expected="unset", hint="unset CUDA_VISIBLE_DEVICES; pick the compute card with gpu_device instead")


def _check_warp_cache(sink: _Sink, ctx: _Ctx) -> None:
    folder = Path(os.environ.get("WARP_CACHE_PATH") or ctx.root / ".cache" / "warp")
    sink.facts["runtime.warp_cache"] = str(folder)
    provider = _cloud_provider(folder, _cloud_roots())
    if provider:
        sink.add("runtime", "runtime.warp_cache", "fail", f"the Warp kernel cache {folder} is in a {provider} folder",
                 value=str(folder), expected="a local folder", hint="point WARP_CACHE_PATH at a local folder")
        return
    if folder.is_dir():
        ok, why = _writable(folder)
        versions = sorted(p.name for p in folder.iterdir() if p.is_dir())
        modules = sum(1 for v in versions for p in (folder / v).iterdir() if p.is_dir())
        msg = f"Warp kernel cache {folder}: {'writable' if ok else 'not writable'}; versions {', '.join(versions) or 'none'}, {modules} cached modules"
        sink.add("runtime", "runtime.warp_cache", "pass" if ok else "fail", msg + ("" if ok else f" ({why})"),
                 value=str(folder), expected="a writable local folder",
                 hint="" if ok else "Warp recompiles every kernel on every run without a writable cache; fix the folder's permissions")
        return
    parent = next((p for p in folder.parents if p.is_dir()), None)
    ok, why = _writable(parent) if parent else (False, "no existing parent folder")
    sink.add("runtime", "runtime.warp_cache", "pass" if ok else "fail",
             f"Warp kernel cache {folder} does not exist yet; Warp creates it on first use"
             + ("" if ok else f", but {parent} is not writable ({why})"), value=str(folder),
             expected="a writable local folder", hint="" if ok else "choose a writable WARP_CACHE_PATH")


def _check_workspace(sink: _Sink, ctx: _Ctx) -> None:
    ws = ctx.settings.workspace
    sink.facts["settings.workspace"] = str(ws)
    if ws.is_dir():
        ok, why = _writable(ws)
        sink.add("runtime", "runtime.workspace", "pass" if ok else "fail",
                 f"default workspace {ws} exists and is {'writable' if ok else 'not writable: ' + why}", value=str(ws),
                 expected="a writable local folder", hint="" if ok else "set FEA_WORKSPACE or workspace in machine.toml to a writable folder")
    else:
        sink.add("runtime", "runtime.workspace", "info", f"default workspace {ws} does not exist yet; the engine creates it",
                 value=str(ws))


RUNTIME_CHECKS = (_check_runtime_env, _check_warp_cache, _check_workspace)

# ----------------------------------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------------------------------

_GMSH_SCRIPT = """
import json
import gmsh
gmsh.initialize(readConfigFiles=False, interruptible=False)
try:
    out = {"version": gmsh.__version__, "option_version": gmsh.option.getString("General.Version"),
           "build_info": gmsh.option.getString("General.BuildInfo")}
finally:
    gmsh.finalize()
print("FEA_DOCTOR_RESULT " + json.dumps(out))
"""

_OCP_SCRIPT = """
import json, os
import OCP
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
props = GProp_GProps()
BRepGProp.VolumeProperties_s(BRepPrimAPI_MakeBox(1.0, 2.0, 3.0).Shape(), props)
out = {"ocp": getattr(OCP, "__version__", None), "box_volume": props.Mass(), "occt": None, "tkernel": None}
try:
    import psutil
    dll = next((m.path for m in psutil.Process().memory_maps()
                if os.path.basename(m.path).lower().startswith("tkernel") and m.path.lower().endswith(".dll")), None)
    out["tkernel"] = dll
    if dll:
        import win32api
        info = win32api.GetFileVersionInfo(dll, "\\\\")
        ms, ls = info["FileVersionMS"], info["FileVersionLS"]
        out["occt"] = f"{ms >> 16}.{ms & 0xFFFF}.{ls >> 16}"
except Exception as exc:
    out["occt_error"] = f"{type(exc).__name__}: {exc}"
print("FEA_DOCTOR_RESULT " + json.dumps(out))
"""

_ORACLE_SCRIPT = """
import importlib, json, sys
from importlib import metadata
out = {"python": sys.version.split()[0], "executable": sys.executable, "modules": {}}
for mod, dist in (("mumps", "python-mumps"), ("sksparse.cholmod", "scikit-sparse"), ("numpy", "numpy"), ("scipy", "scipy")):
    try:
        importlib.import_module(mod)
        out["modules"][mod] = {"ok": True, "version": metadata.version(dist)}
    except Exception as exc:
        out["modules"][mod] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
print("FEA_DOCTOR_RESULT " + json.dumps(out))
"""

_CCX_HINT = ("unpack ccx-windows-x86_64.zip (tools.lock.json: v2.24-multisolver-0.2, SHA256 1BE03CF6...1750) to "
             "tools/ccx-2.24-ms0.2, or point FEA_CCX_EXE (or ccx_multisolver in machine.toml) at ccx.exe")
_ORACLE_HINT = ("run 'pixi install --locked' in oracle/ (pixi 0.87.0), or point FEA_ORACLE_ENV (or oracle_env in "
                "machine.toml) at the environment")


def _ccx_build_check(name: str, label: str, exe: Path, *, want: str, edition_want: str | None,
                     env: dict[str, str] | None, hint: str) -> Probe:
    """``ccx -v``: the version, and for the MultiSolver build its edition and solver list."""

    def evaluate(r: ProcResult) -> ProbeOutcome:
        text = r.stdout + r.stderr
        m = re.search(r"This is Version\s+(\S+)", text)
        if not m:
            raise ValueError(f"no version in the output of '{exe.name} -v' (exit code {r.returncode}): {r.tail()}")
        version = m.group(1)
        edition = re.search(r"MultiSolver edition\s+(\S+)", text)
        solvers = re.search(r"Direct solvers:\s*(.+)", text)
        shown = edition.group(1) if edition else version
        problems = []
        if not version.startswith(want):
            problems.append(f"the plan pins {want}")
        if edition_want is not None:
            if not edition:
                problems.append("this is not the MultiSolver build")
            elif edition.group(1) != edition_want:
                problems.append(f"tools.lock.json pins {edition_want}")
            if solvers and "MUMPS" not in solvers.group(1):
                problems.append("MUMPS is not listed")
        details = f"CalculiX {version}" + (f", {edition.group(1)}" if edition else "") + \
            (f", solvers: {solvers.group(1).strip()}" if solvers else "")
        chk = DoctorCheck(area="tools", name=f"tools.{name}", status="fail" if problems else "pass",
                          message=f"{label}: {details} at {exe}" + (": " + "; ".join(problems) if problems else ""),
                          value=shown, expected=edition_want or want, hint=hint if problems else "")
        return ProbeOutcome([chk], {f"tools.{name}.version": shown})

    return Probe(name=f"tools.{name}", area="tools", what=f"'{exe.name} -v' ({label})", argv=lambda d: [exe, "-v"],
                 evaluate=evaluate, timeout=TOOL_TIMEOUT_S, env=env, hint=hint)


def _missing(name: str, message: str, hint: str, area: Area = "tools", status: Status = "fail") -> Callable[[], ProbeOutcome]:
    return lambda: ProbeOutcome([DoctorCheck(area=area, name=name, status=status, message=message, hint=hint)])


def _gmsh_probe() -> Probe:
    def evaluate(r: ProcResult) -> ProbeOutcome:
        p = r.payload()
        occ = re.search(r"OCC version:\s*([^;]+)", p.get("build_info", ""))
        petsc = re.search(r"PETSc version:\s*([^;(]+)", p.get("build_info", ""))
        facts = {"tools.gmsh.version": p["version"], "tools.gmsh.occ": occ.group(1).strip() if occ else None}
        want = _dist_version("gmsh") or p["version"]
        ok = p["version"] == want
        msg = (f"Gmsh {p['version']} (OCC {facts['tools.gmsh.occ'] or 'unknown'}"
               + (f", PETSc {petsc.group(1).strip()}" if petsc else "") + "), in its own process")
        return ProbeOutcome([DoctorCheck(area="tools", name="tools.gmsh", status="pass" if ok else "fail", message=msg,
                                         value=p["version"], expected=f"gmsh {want}",
                                         hint="" if ok else "the gmsh module and its library disagree; run 'uv sync --locked'"),
                             DoctorCheck(area="tools", name="tools.gmsh_build", status="info",
                                         message=p.get("build_info", ""), value=facts["tools.gmsh.occ"])], facts)

    return _python_probe("tools.gmsh", "tools", "the Gmsh import check", sys.executable, _GMSH_SCRIPT,
                         evaluate=evaluate, timeout=TOOL_TIMEOUT_S,
                         hint="Gmsh failed to load in a clean process; run 'uv sync --locked'")


def _ocp_probe() -> Probe:
    def evaluate(r: ProcResult) -> ProbeOutcome:
        p = r.payload()
        occt = p.get("occt")
        ok = abs(float(p["box_volume"]) - 6.0) < 1e-9 and occt is not None
        facts = {"tools.ocp.version": p.get("ocp"), "tools.occt": occt}
        msg = (f"OCP {p.get('ocp')} (OpenCascade {occt or 'unknown: ' + p.get('occt_error', 'TKernel not found')}); "
               f"a 1 x 2 x 3 box has volume {p['box_volume']:.12g}, in its own process")
        return ProbeOutcome([DoctorCheck(area="tools", name="tools.ocp", status="pass" if ok else "fail", message=msg,
                                         value=occt, expected="OpenCascade 8.0.x, box volume 6",
                                         hint="" if ok else "OCP loaded but misbehaved; run 'uv sync --locked'")], facts)

    return _python_probe("tools.ocp", "tools", "the OCP import check", sys.executable, _OCP_SCRIPT, evaluate=evaluate,
                         timeout=TOOL_TIMEOUT_S, hint="OCP failed to load in a clean process; run 'uv sync --locked'")


def _oracle_probe(s: Settings, python_want: str) -> Probe:
    def evaluate(r: ProcResult) -> ProbeOutcome:
        p = r.payload()
        mods = p["modules"]
        facts = {"oracle.python": p["python"]}
        facts.update({f"oracle.{m.split('.')[0]}": v.get("version") for m, v in mods.items()})
        bad = [f"{m}: {v['error']}" for m, v in mods.items() if not v["ok"]]
        want = python_want
        checks = [DoctorCheck(area="tools", name="tools.oracle_python", status="pass" if p["python"].startswith(want[:4]) else "warn",
                              message=f"oracle Python {p['python']} at {p['executable']}", value=p["python"],
                              expected=f"Python {want[:4]}x", hint="the oracle environment should use the same Python minor version")]
        found = ", ".join(f"{m} {v['version']}" for m, v in mods.items() if v["ok"])
        checks.append(DoctorCheck(area="tools", name="tools.oracle_imports", status="fail" if bad else "pass",
                                  message=("imports fail: " + "; ".join(bad)) if bad else f"importable in the oracle environment: {found}",
                                  value=len(bad), expected="mumps, sksparse.cholmod, numpy, scipy importable",
                                  hint=_ORACLE_HINT if bad else ""))
        return ProbeOutcome(checks, facts)

    return _python_probe("tools.oracle_imports", "tools", "the oracle import check", s.oracle_python, _ORACLE_SCRIPT,
                         evaluate=evaluate, timeout=TOOL_TIMEOUT_S, env=_child_env(s.oracle_process_env()), hint=_ORACLE_HINT)


def _version_probe(name: str, label: str, exe: Path, want: str) -> Probe:
    def evaluate(r: ProcResult) -> ProbeOutcome:
        m = re.search(r"(\d+\.\d+\.\d+)", r.stdout)
        if not m:
            raise ValueError(f"no version in the output (exit code {r.returncode}): {r.tail()}")
        have = m.group(1)
        ok = not want or have == want
        return ProbeOutcome([DoctorCheck(area="tools", name=f"tools.{name}", status="pass" if ok else "warn",
                                         message=f"{label} {have} at {exe}", value=have, expected=want or "any",
                                         hint="" if ok else f"tools.lock.json pins {label} {want}; install that version")],
                            {f"tools.{name}.version": have})

    return Probe(name=f"tools.{name}", area="tools", what=f"'{exe.name} --version'", argv=lambda d: [exe, "--version"],
                 evaluate=evaluate, timeout=TOOL_TIMEOUT_S, env=_child_env())


_ARCHIVE_SUFFIXES = (".zip", ".7z", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".zst", ".conda", ".whl")


def _archive_checks(root: Path, lock: dict[str, Any], programs: dict[str, Path]) -> ProbeOutcome:
    """Hashes of the downloaded tool archives still on disk against tools.lock.json.

    ``programs``: where the installed copy of an entry is that is not unpacked into the project folder (no ``unpacked_to``)."""
    tools = root / "tools"
    archives = [p for p in tools.rglob("*") if p.is_file() and p.suffix.lower() in _ARCHIVE_SUFFIXES] if tools.is_dir() else []
    hashes: dict[Path, str] = {}
    checks, facts = [], {}
    for key, entry in lock.items():
        if not isinstance(entry, dict) or not entry.get("sha256"):
            continue
        want = entry["sha256"].lower()
        url_name = str(entry.get("url", "")).rsplit("/", 1)[-1]
        named = [p for p in archives if p.name == url_name
                 or (p.parent.parent.name == "_dl" and key.lower().startswith(p.parent.name.lower()))]
        matched = None
        for p in named + [a for a in archives if a not in named]:
            if p not in hashes:
                hashes[p] = _sha256(p)
            if hashes[p] == want:
                matched = p
                break
        installed = root / entry["unpacked_to"] if entry.get("unpacked_to") else programs.get(key)
        version = entry.get("version", "")
        if matched:
            size_ok = not entry.get("bytes") or matched.stat().st_size == int(entry["bytes"])
            facts[f"tools.archive.{key}"] = want
            checks.append(DoctorCheck(area="tools", name=f"tools.archive.{key}", status="pass" if size_ok else "fail",
                                      message=f"{key} {version}: {matched.relative_to(root)} matches tools.lock.json "
                                              f"(SHA256 {want[:12]}...)" + ("" if size_ok else ", but its size differs"),
                                      value=want[:12], expected=f"SHA256 {want[:12]}..."))
        elif named:
            got = hashes.get(named[0]) or _sha256(named[0])
            facts[f"tools.archive.{key}"] = got
            checks.append(DoctorCheck(area="tools", name=f"tools.archive.{key}", status="fail",
                                      message=f"{key} {version}: {named[0].relative_to(root)} has SHA256 {got[:12]}..., "
                                              f"tools.lock.json says {want[:12]}...", value=got[:12],
                                      expected=f"SHA256 {want[:12]}...",
                                      hint="the archive is not the locked download; fetch it again from the URL in "
                                           "tools.lock.json and compare the hash before unpacking"))
        else:
            present = installed is not None and installed.exists()
            checks.append(DoctorCheck(area="tools", name=f"tools.archive.{key}", status="info",
                                      message=f"{key} {version}: archive not kept, so its hash cannot be re-checked; "
                                              f"installed copy {'present' if present else 'missing'} at {installed or '?'}",
                                      value=None, expected=f"SHA256 {want[:12]}..."))
    return ProbeOutcome(checks, facts)


def _exe_hashes(s: Settings) -> ProbeOutcome:
    """Hashes of the two CalculiX executables, for comparing machines."""
    return ProbeOutcome([], {"tools.ccx_multisolver.sha256": _file_sha256(s.ccx_multisolver),
                             "tools.ccx_conda.sha256": _file_sha256(s.ccx_conda)})


def _oracle_lock_check(s: Settings, root: Path) -> ProbeOutcome:
    """The oracle environment's installed conda packages against oracle/pixi.lock."""
    lock_path = root / "oracle" / "pixi.lock"
    meta = s.oracle_env / "conda-meta"
    if not lock_path.is_file() or not meta.is_dir():
        what = "oracle/pixi.lock" if not lock_path.is_file() else f"{meta}"
        return ProbeOutcome([DoctorCheck(area="tools", name="tools.oracle_lock", status="fail",
                                         message=f"cannot compare the oracle environment with its lock: {what} is missing",
                                         hint=_ORACLE_HINT)])
    urls = re.findall(r"^\s*- conda: (\S+)\s*$", lock_path.read_text(encoding="utf-8"), re.MULTILINE)
    locked = {re.sub(r"\.(conda|tar\.bz2)$", "", u.rsplit("/", 1)[-1]) for u in urls}
    have = {p.stem for p in meta.glob("*.json")}
    packages = {}
    for p in meta.glob("*.json"):
        d = _read_json(p)
        if d.get("name"):
            packages[d["name"]] = f"{d.get('version', '')}={d.get('build', '')}"
    missing, extra = sorted(locked - have), sorted(have - locked)
    ok = not missing and not extra
    msg = (f"oracle environment matches oracle/pixi.lock ({len(have)} conda packages; calculix "
           f"{packages.get('calculix', '?')}, mumps-seq {packages.get('mumps-seq', '?')}, libcholmod {packages.get('libcholmod', '?')})"
           if ok else f"oracle environment differs from oracle/pixi.lock: missing {missing[:5]}, extra {extra[:5]}")
    return ProbeOutcome([DoctorCheck(area="tools", name="tools.oracle_lock", status="pass" if ok else "fail", message=msg,
                                     value=len(missing) + len(extra), expected="installed set equals pixi.lock",
                                     hint="" if ok else "run 'pixi install --locked' in oracle/")],
                        {"oracle.packages": dict(sorted(packages.items()))})


def _tool_tasks(ctx: _Ctx) -> list[Callable[[], ProbeOutcome]]:
    """Every tool check, as a callable that returns its outcome (run in a thread pool)."""
    s, root, lock = ctx.settings, ctx.root, ctx.tools_lock
    tasks: list[Callable[[], ProbeOutcome]] = []
    if s.ccx_multisolver.is_file():
        edition = str(lock.get("ccx_multisolver", {}).get("version", "v2.24-multisolver-0.2"))
        tasks.append(lambda: run_probe(_ccx_build_check("ccx_multisolver", "CalculiX MultiSolver", s.ccx_multisolver,
                                                        want=CCX_VERSION, edition_want=edition, env=_child_env(),
                                                        hint=_CCX_HINT)))
    else:
        tasks.append(_missing("tools.ccx_multisolver", f"CalculiX MultiSolver was not found at {s.ccx_multisolver}", _CCX_HINT))
    if s.oracle_python.is_file():
        tasks.append(lambda: run_probe(_oracle_probe(s, str(lock.get("python", {}).get("version", "")))))
        tasks.append(lambda: _oracle_lock_check(s, root))
        if s.ccx_conda.is_file():
            tasks.append(lambda: run_probe(_ccx_build_check("ccx_conda", "CalculiX conda-forge (SPOOLES)", s.ccx_conda,
                                                            want=CCX_VERSION, edition_want=None,
                                                            env=_child_env(s.oracle_process_env()), hint=_ORACLE_HINT)))
        else:
            tasks.append(_missing("tools.ccx_conda", f"conda-forge CalculiX was not found at {s.ccx_conda}", _ORACLE_HINT))
    else:
        tasks.append(_missing("tools.oracle_imports", f"the oracle environment was not found at {s.oracle_env}", _ORACLE_HINT))
        tasks.append(_missing("tools.ccx_conda", f"conda-forge CalculiX was not found at {s.ccx_conda}", _ORACLE_HINT))
    tasks.append(lambda: run_probe(_gmsh_probe()))
    tasks.append(lambda: run_probe(_ocp_probe()))
    pixi_home = Path.home() / ".local" / "bin" / "pixi.exe"  # where scripts/setup.ps1 puts it
    pixi = _find_exe("pixi", pixi_home)
    tasks.append(lambda: _archive_checks(root, lock, {"pixi": pixi or pixi_home}))
    tasks.append(lambda: _exe_hashes(s))
    pixi_entry = lock.get("pixi", {})
    if pixi:
        tasks.append(lambda: run_probe(_version_probe("pixi", "pixi", pixi, str(pixi_entry.get("version", "")))))
    else:
        tasks.append(lambda: ProbeOutcome([DoctorCheck(area="tools", name="tools.pixi", status="warn",
                                                       message="pixi was not found (needed only to install the oracle environment)",
                                                       expected=str(pixi_entry.get("version", "")),
                                                       hint="install pixi as tools.lock.json records")]))
    uv_entry = lock.get("uv", {})
    links = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / "uv.exe"
    uv = _find_exe("uv", links, Path.home() / ".local" / "bin" / "uv.exe")
    if uv:
        tasks.append(lambda: run_probe(_version_probe("uv", "uv", uv, str(uv_entry.get("version", "")))))
    else:
        tasks.append(lambda: ProbeOutcome([DoctorCheck(area="tools", name="tools.uv", status="warn",
                                                       message="uv was not found (needed only to install or update .venv)",
                                                       expected=str(uv_entry.get("version", "")),
                                                       hint="install uv as tools.lock.json records")]))
    return tasks


# ----------------------------------------------------------------------------------------------
# Deep checks: short end-to-end runs, each in its own process
# ----------------------------------------------------------------------------------------------

_LAPLACIAN = """
import numpy as np, scipy.sparse as sp
def laplacian(m):
    t = sp.diags([-1.0, 2.5, -1.0], [-1, 0, 1], shape=(m, m), format="csr")
    a = (sp.kron(t, sp.eye(m)) + sp.kron(sp.eye(m), t)).tocsr()
    x = np.random.default_rng(0).standard_normal(a.shape[0])
    return a, x, a @ x
"""

#: Probes start Warp and CuPy as the engines do (``fea.core.gpu``); the last argument is the folder that holds ``fea``.
_GPU_PRELUDE = """
import sys
sys.path.insert(0, sys.argv.pop())
from fea.core import gpu
"""
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]

_WARP_SCRIPT = _GPU_PRELUDE + """
import glob, json, os, time
t0 = time.perf_counter()
import numpy as np
os.environ["WARP_CACHE_PATH"] = sys.argv[2]  # an empty kernel cache, so the check really compiles
wp = gpu.warp()
dev = wp.get_device(gpu.device_name(int(sys.argv[1])))
n = int(sys.argv[3])

@wp.kernel
def axpy64(a: wp.float64, x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64)):
    i = wp.tid()
    y[i] = a * x[i] + y[i]

@wp.kernel
def axpy32(a: wp.float32, x: wp.array(dtype=wp.float32), y: wp.array(dtype=wp.float32)):
    i = wp.tid()
    y[i] = a * x[i] + y[i]

out = {"warp": wp.__version__, "device": dev.name, "arch": dev.arch, "pci_bus_id": getattr(dev, "pci_bus_id", None),
       "toolkit": list(wp.get_cuda_toolkit_version()), "driver": list(wp.get_cuda_driver_version()),
       "init_s": time.perf_counter() - t0, "results": {}}
for key, kernel, wdt, ndt in (("fp64", axpy64, wp.float64, np.float64), ("fp32", axpy32, wp.float32, np.float32)):
    t = time.perf_counter()
    x = wp.array(np.arange(n, dtype=ndt), dtype=wdt, device=dev)
    y = wp.ones(n, dtype=wdt, device=dev)
    wp.launch(kernel, dim=n, inputs=[ndt(2.0), x, y], device=dev)
    r = y.numpy()
    want = ndt(2.0) * np.arange(n, dtype=ndt) + ndt(1.0)
    out["results"][key] = {"exact": bool(np.array_equal(r, want)), "max_error": float(np.max(np.abs(r - want))),
                           "seconds": time.perf_counter() - t}
    del x, y
out["cubin"] = len(glob.glob(os.path.join(sys.argv[2], "**", "*.cubin"), recursive=True))
out["ptx"] = len(glob.glob(os.path.join(sys.argv[2], "**", "*.ptx"), recursive=True))
print("FEA_DOCTOR_RESULT " + json.dumps(out))
"""

# The CuPy and cuDSS probes use the device number as given: ``resolve_device`` would load Warp into their check.
_CUPY_SCRIPT = _GPU_PRELUDE + """
import json, time
t0 = time.perf_counter()
cp = gpu.cupy()
dev, n = int(sys.argv[1]), int(sys.argv[2])
with cp.cuda.Device(dev) as d:
    t = time.perf_counter()
    a = cp.arange(n, dtype=cp.float64)
    total = float(a.sum())
    cp.cuda.runtime.deviceSynchronize()
    props = cp.cuda.runtime.getDeviceProperties(dev)
    out = {"cupy": cp.__version__, "sum": total, "expected": n * (n - 1) / 2, "sum_s": time.perf_counter() - t,
           "runtime": cp.cuda.runtime.runtimeGetVersion(), "driver": cp.cuda.runtime.driverGetVersion(),
           "compute_capability": d.compute_capability, "name": props["name"].decode(errors="replace"),
           "pci": [props["pciDomainID"], props["pciBusID"], props["pciDeviceID"]], "import_s": t - t0}
    del a
    cp.get_default_memory_pool().free_all_blocks()
print("FEA_DOCTOR_RESULT " + json.dumps(out))
"""

_CUDSS_SCRIPT = _LAPLACIAN + _GPU_PRELUDE + """
import json, time
cp = gpu.cupy()
import cupyx.scipy.sparse as csp
import nvmath
from nvmath.sparse.advanced import direct_solver
dev, m = int(sys.argv[1]), int(sys.argv[2])
a, x_true, b = laplacian(m)
out = {"nvmath": nvmath.__version__, "n": a.shape[0], "nnz": int(a.nnz), "results": {}}
with cp.cuda.Device(dev):
    for key, dt in (("fp64", np.float64), ("fp32", np.float32)):
        t = time.perf_counter()
        x = direct_solver(csp.csr_matrix(a.astype(dt)), cp.asarray(b.astype(dt)))
        cp.cuda.runtime.deviceSynchronize()
        xr = cp.asnumpy(x).astype(np.float64)
        out["results"][key] = {"residual": float(np.linalg.norm(a @ xr - b) / np.linalg.norm(b)),
                               "error": float(np.linalg.norm(xr - x_true) / np.linalg.norm(x_true)),
                               "seconds": time.perf_counter() - t}
        del x
    cp.get_default_memory_pool().free_all_blocks()
print("FEA_DOCTOR_RESULT " + json.dumps(out))
"""

_CPU_DIRECT_SCRIPT = _LAPLACIAN + """
import json, sys, time
m = int(sys.argv[1])
a, x_true, b = laplacian(m)
out = {"n": a.shape[0], "results": {}}
def record(key, solve):
    t = time.perf_counter()
    try:
        x = solve()
        out["results"][key] = {"residual": float(np.linalg.norm(a @ x - b) / np.linalg.norm(b)),
                               "error": float(np.linalg.norm(x - x_true) / np.linalg.norm(x_true)),
                               "seconds": time.perf_counter() - t}
    except Exception as exc:
        out["results"][key] = {"error_text": f"{type(exc).__name__}: {exc}", "seconds": time.perf_counter() - t}
def mumps_solve():
    import mumps
    out["mumps_version"] = mumps.__version__
    ctx = mumps.Context()
    ctx.factor(a.tocoo())
    return np.real(np.asarray(ctx.solve(b))).ravel()
def cholmod_solve():
    from sksparse import cholmod
    return np.asarray(cholmod.cho_factor(a.tocsc()).solve(b)).ravel()
record("mumps", mumps_solve)
record("cholmod", cholmod_solve)
print("FEA_DOCTOR_RESULT " + json.dumps(out))
"""

#: One C3D8 cube (1 m), E = 1000 Pa, nu = 0.3, 1 N pulled on the +x face: exact strain 1e-3 everywhere.
_ONE_ELEMENT_DECK = """*NODE, NSET=NALL
1, 0., 0., 0.
2, 1., 0., 0.
3, 1., 1., 0.
4, 0., 1., 0.
5, 0., 0., 1.
6, 1., 0., 1.
7, 1., 1., 1.
8, 0., 1., 1.
*ELEMENT, TYPE=C3D8, ELSET=EALL
1, 1, 2, 3, 4, 5, 6, 7, 8
*NSET, NSET=XMIN
1, 4, 5, 8
*NSET, NSET=XMAX
2, 3, 6, 7
*BOUNDARY
XMIN, 1, 1
1, 2, 3
4, 3, 3
5, 2, 2
*MATERIAL, NAME=M
*ELASTIC
1000., 0.3
*SOLID SECTION, ELSET=EALL, MATERIAL=M
*STEP
*STATIC
*CLOAD
XMAX, 1, 0.25
*NODE PRINT, NSET=NALL
U
*END STEP
"""
_ONE_ELEMENT_NODES = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (0, 1, 0), 5: (0, 0, 1), 6: (1, 0, 1), 7: (1, 1, 1), 8: (0, 1, 1)}
_ONE_ELEMENT_STRAIN, _ONE_ELEMENT_NU = 1e-3, 0.3


def _deep_gpu_index(ctx: _Ctx) -> tuple[int | None, str]:
    """The compute device for deep checks, or None and the reason it cannot be used."""
    idx = ctx.settings.gpu_device
    if idx is None and ctx.cpu_lane:
        return None, "this job runs in a CPU lane, because the engine has no GPU lane"
    if idx is None:
        return None, "GPU use is switched off for this process (gpu_device is \"none\")"
    if not ctx.cards:
        return None, "no NVIDIA GPU was found (see the GPU checks)"
    if idx < 0 or idx >= len(ctx.cards):
        return None, f"the compute device {idx} does not exist (see gpu.compute_device)"
    return idx, ""


def _warp_probe(dev: int) -> Probe:
    def evaluate(r: ProcResult) -> ProbeOutcome:
        p = r.payload()
        kind = f"{p['cubin']} sm_{p['arch']} CUBIN" if p["cubin"] else f"{p['ptx']} PTX"
        checks = []
        for key in ("fp64", "fp32"):
            res = p["results"][key]
            ok = res["exact"]
            checks.append(DoctorCheck(
                area="deep", name=f"deep.warp.{key}", status="pass" if ok else "fail",
                message=(f"Warp {p['warp']} {'compiled (' + kind + ') and ran' if key == 'fp64' else 'ran'} an {key} kernel on cuda:{dev} ({p['device']}) in "
                         f"{res['seconds']:.2f} s; result {'exact' if ok else f"wrong, max error {res['max_error']:.3g}"} "
                         f"(Warp's CUDA {'.'.join(map(str, p['toolkit']))}, driver CUDA {'.'.join(map(str, p['driver']))})"),
                value=res["max_error"], expected="exact (max error 0)",
                hint="" if ok else "the GPU produced wrong numbers; rerun, then check the driver and the card"))
        return ProbeOutcome(checks, {"deep.warp.version": p["warp"]})

    return Probe(name="deep.warp", area="deep", what="the Warp kernel check",
                 argv=lambda d: [sys.executable, "-I", d / "probe.py", dev, d / "warp-cache", WARP_TEST_SIZE, _PACKAGE_ROOT],
                 evaluate=evaluate, timeout=DEEP_TIMEOUT_S, env=_child_env(), files={"probe.py": _WARP_SCRIPT},
                 hint="Warp could not compile or run a kernel; if it cannot JIT on this driver, that is evidence "
                      "for the driver update (plan D8)")


def _cupy_probe(dev: int, bus_id: str) -> Probe:
    def evaluate(r: ProcResult) -> ProbeOutcome:
        p = r.payload()
        ok = p["sum"] == p["expected"]
        cc = str(p["compute_capability"])
        domain, bus, device = p["pci"]
        cuda_bus = f"{domain:08x}:{bus:02x}:{device:02x}"
        same = bus_id.lower().startswith(cuda_bus)
        short = f"{bus:02x}:{device:02x}.0"
        rt = f"{p['runtime'] // 1000}.{(p['runtime'] % 1000) // 10}"
        checks = [
            DoctorCheck(area="deep", name="deep.cupy", status="pass" if ok else "fail",
                        message=(f"CuPy {p['cupy']} summed {CUPY_TEST_SIZE:,} float64 values on cuda:{dev} (sm_{cc}): "
                                 f"{p['sum']:.0f}, {'exact' if ok else f"expected {p['expected']:.0f}"} "
                                 f"(CuPy reports runtime {rt}, driver {p['driver'] // 1000}.{(p['driver'] % 1000) // 10})"),
                        value=p["sum"] - p["expected"], expected="exact sum n(n-1)/2",
                        hint="" if ok else "the GPU produced a wrong sum; rerun, then check the driver"),
            DoctorCheck(area="deep", name="deep.device_order", status="pass" if same else "fail",
                        message=(f"CUDA device {dev} is the card on bus {short}"
                                 + (f", the same card NVML lists as GPU {dev}" if same else f"; NVML lists {_short_bus(bus_id)} as GPU {dev}")),
                        value=cuda_bus, expected=bus_id.lower(),
                        hint="" if same else "CUDA and NVML number the cards differently; set CUDA_DEVICE_ORDER=PCI_BUS_ID "
                                             "before any CUDA library loads (apply_runtime_env)"),
        ]
        return ProbeOutcome(checks, {"deep.cupy.runtime": rt})

    return _python_probe("deep.cupy", "deep", "the CuPy check", sys.executable, _CUPY_SCRIPT, (dev, CUPY_TEST_SIZE, _PACKAGE_ROOT),
                         evaluate=evaluate, timeout=DEEP_TIMEOUT_S,
                         hint="CuPy could not run on the compute card; run 'uv sync --locked', then check the driver")


def _solve_checks(prefix: str, results: dict[str, Any], limits: dict[str, float], what: dict[str, str]) -> list[DoctorCheck]:
    checks = []
    for key, limit in limits.items():
        res = results.get(key, {})
        if "residual" not in res:
            checks.append(DoctorCheck(area="deep", name=f"{prefix}.{key}", status="fail",
                                      message=f"{what[key]} failed: {res.get('error_text', 'no result')}",
                                      expected=f"residual <= {limit:g}", hint="see the tools checks for this solver"))
            continue
        ok = res["residual"] <= limit
        checks.append(DoctorCheck(area="deep", name=f"{prefix}.{key}", status="pass" if ok else "fail",
                                  message=(f"{what[key]}: relative residual {res['residual']:.2e}, solution error "
                                           f"{res['error']:.2e}, {res['seconds']:.2f} s"),
                                  value=res["residual"], expected=f"residual <= {limit:g}",
                                  hint="" if ok else "the solve is less accurate than expected; rerun and compare with the other solvers"))
    return checks


def _cudss_probe(dev: int) -> Probe:
    def evaluate(r: ProcResult) -> ProbeOutcome:
        p = r.payload()
        n = p["n"]
        what = {k: f"cuDSS {k} (nvmath {p['nvmath']} direct_solver, cuda:{dev}, n = {n}, 2D Laplacian)" for k in ("fp64", "fp32")}
        checks = _solve_checks("deep.cudss", p["results"], {"fp64": CUDSS_FP64_MAX_RESIDUAL, "fp32": CUDSS_FP32_MAX_RESIDUAL}, what)
        return ProbeOutcome(checks)

    return _python_probe("deep.cudss", "deep", "the cuDSS check", sys.executable, _CUDSS_SCRIPT, (dev, DEEP_GRID, _PACKAGE_ROOT),
                         evaluate=evaluate, timeout=DEEP_TIMEOUT_S,
                         hint="cuDSS could not solve on the compute card; check nvidia-cudss-cu13 and nvmath-python")


def _cpu_direct_probe(s: Settings) -> Probe:
    def evaluate(r: ProcResult) -> ProbeOutcome:
        p = r.payload()
        n = p["n"]
        what = {"mumps": f"MUMPS (python-mumps {p.get('mumps_version', '?')}, oracle environment, n = {n})",
                "cholmod": f"CHOLMOD (scikit-sparse, oracle environment, n = {n})"}
        return ProbeOutcome(_solve_checks("deep", p["results"], {"mumps": CPU_DIRECT_MAX_RESIDUAL, "cholmod": CPU_DIRECT_MAX_RESIDUAL}, what))

    return _python_probe("deep.mumps", "deep", "the MUMPS and CHOLMOD check", s.oracle_python, _CPU_DIRECT_SCRIPT, (DEEP_GRID,),
                         evaluate=evaluate, timeout=DEEP_TIMEOUT_S, env=_child_env(s.oracle_process_env()), hint=_ORACLE_HINT)


def _parse_dat_displacements(text: str) -> dict[int, tuple[float, float, float]]:
    """Node displacements from a CalculiX .dat file (the last block printed)."""
    out: dict[int, tuple[float, float, float]] = {}
    in_block = False
    for line in text.splitlines():
        if "displacements" in line:
            in_block, out = True, {}
            continue
        parts = line.split()
        if in_block and len(parts) == 4:
            try:
                out[int(parts[0])] = (float(parts[1]), float(parts[2]), float(parts[3]))
            except ValueError:
                in_block = False
    return out


def _ccx_deck_probe(name: str, label: str, exe: Path, env: dict[str, str], hint: str) -> Probe:
    """One C3D8 element in uniaxial tension; every node's displacement is known in closed form."""

    def evaluate(r: ProcResult) -> ProbeOutcome:
        if "Job finished" not in r.stdout:
            raise ValueError(f"CalculiX did not print 'Job finished' (exit code {r.returncode}): {r.tail()}")
        u = _parse_dat_displacements(r.files.get("one.dat", ""))
        if set(u) != set(_ONE_ELEMENT_NODES):
            raise ValueError(f"one.dat holds displacements for nodes {sorted(u)}, expected 1..8")
        eps, nu = _ONE_ELEMENT_STRAIN, _ONE_ELEMENT_NU
        err = max(abs(u[n][i] - exact) for n, (x, y, z) in _ONE_ELEMENT_NODES.items()
                  for i, exact in enumerate((eps * x, -nu * eps * y, -nu * eps * z))) / eps
        solver = re.search(r"using the (\S+ \S+) solver", r.stdout)
        ok = err <= CCX_ONE_ELEMENT_RTOL
        msg = (f"{label} solved a one-element tension deck"
               + (f" ({solver.group(1)} solver)" if solver else "")
               + f": u_x(x = 1 m) = {u[2][0]:.6e} m against 1e-3 m exactly; largest nodal error {err:.1e} of the strain")
        return ProbeOutcome([DoctorCheck(area="deep", name=f"deep.{name}", status="pass" if ok else "fail", message=msg,
                                         value=err, expected=f"error <= {CCX_ONE_ELEMENT_RTOL:g} of the strain",
                                         hint="" if ok else "CalculiX returned a wrong answer on a trivial deck; check the build")])

    return Probe(name=f"deep.{name}", area="deep", what=f"the one-element {label} run",
                 argv=lambda d: [exe, "-i", "one"], evaluate=evaluate, timeout=DEEP_TIMEOUT_S, env=env,
                 files={"one.inp": _ONE_ELEMENT_DECK}, keep=("one.dat",), hint=hint)


def _deep_tasks(ctx: _Ctx) -> list[Callable[[], ProbeOutcome]]:
    """Every deep check, as a callable that returns its outcome. Each probe is its own process."""
    s = ctx.settings
    tasks: list[Callable[[], ProbeOutcome]] = []
    dev, why = _deep_gpu_index(ctx)
    if dev is None:
        off = s.gpu_device is None  # the owner's choice, not a fault
        for name in ("deep.warp", "deep.cupy", "deep.cudss"):
            tasks.append(_missing(name, f"skipped: {why}", "" if off else "fix the GPU checks first", area="deep",
                                  status="info" if off else "fail"))
    else:
        bus = ctx.cards[dev]["bus_id"]
        tasks += [lambda: run_probe(_warp_probe(dev)), lambda: run_probe(_cupy_probe(dev, bus)),
                  lambda: run_probe(_cudss_probe(dev))]
    if s.oracle_python.is_file():
        tasks.append(lambda: run_probe(_cpu_direct_probe(s)))
    else:
        tasks.append(_missing("deep.mumps", f"skipped: the oracle environment was not found at {s.oracle_env}",
                              _ORACLE_HINT, area="deep"))
    if s.ccx_multisolver.is_file():
        tasks.append(lambda: run_probe(_ccx_deck_probe("ccx_multisolver", "CalculiX MultiSolver", s.ccx_multisolver,
                                                       _child_env(), _CCX_HINT)))
    else:
        tasks.append(_missing("deep.ccx_multisolver", f"skipped: CalculiX MultiSolver was not found at {s.ccx_multisolver}",
                              _CCX_HINT, area="deep"))
    if s.ccx_conda.is_file():
        tasks.append(lambda: run_probe(_ccx_deck_probe("ccx_conda", "CalculiX conda-forge", s.ccx_conda,
                                                       _child_env(s.oracle_process_env()), _ORACLE_HINT)))
    else:
        tasks.append(_missing("deep.ccx_conda", f"skipped: conda-forge CalculiX was not found at {s.ccx_conda}",
                              _ORACLE_HINT, area="deep"))
    return tasks


# ----------------------------------------------------------------------------------------------
# The doctor
# ----------------------------------------------------------------------------------------------

_AREA_CHECKS: dict[str, tuple[Callable[[_Sink, _Ctx], None], ...]] = {
    "machine": MACHINE_CHECKS, "gpu": GPU_CHECKS, "python": PYTHON_CHECKS, "runtime": RUNTIME_CHECKS,
}


def _collect(sink: _Sink, area: str, futures: list[Future], *, start: float, span: float,
             progress: Callable[[float | None, str], None], cancel: Callable[[], None]) -> None:
    """Merge the outcomes of submitted tasks in submission order, reporting progress as each one lands."""
    for done, fut in enumerate(futures, start=1):
        cancel()
        try:
            sink.merge(fut.result())
        except Exception as exc:  # noqa: BLE001 - one broken task must not hide the others
            logger.exception("doctor task failed")
            sink.add(area, f"{area}.internal", "fail", f"a check stopped early: {type(exc).__name__}: {exc}",
                     hint="this is a bug in fea doctor; the other checks are unaffected")
        progress(start + span * done / len(futures), f"{AREA_TITLES[area].lower()}: {done} of {len(futures)} done")


def _summary(sink: _Sink, seconds: float, deep: bool) -> str:
    counts = {s: sum(c.status == s for c in sink.checks) for s in ("pass", "warn", "fail", "info")}
    f = sink.facts
    parts = [f"{len(sink.checks)} checks: {counts['pass']} pass, {counts['warn']} warn, {counts['fail']} fail, "
             f"{counts['info']} info", f"host {socket.gethostname()}"]
    if f.get("gpu.names"):
        names = f["gpu.names"]
        parts.append(f"{len(names)}x {names[0]}" if len(set(names)) == 1 else ", ".join(names))
    if f.get("gpu.driver"):
        parts.append(f"driver {f['gpu.driver']}")
    if f.get("python.version"):
        parts.append(f"Python {f['python.version']}")
    parts.append(f"{'deep, ' if deep else ''}{seconds:.1f} s")
    return "; ".join(parts)


def run_doctor(*, deep: bool = False, areas: Iterable[str] | None = None, cpu_lane: bool = False,
               progress: Callable[[float | None, str], None] | None = None,
               check_cancelled: Callable[[], None] | None = None) -> DoctorReport:
    """Check this machine against the plan and return the report. Reads only; never raises for a finding.

    ``deep`` adds short end-to-end runs (Warp, CuPy, cuDSS, MUMPS, CHOLMOD, both CalculiX builds), each in
    its own process with a timeout. ``areas`` limits the run to some of ``AREAS`` (all by default).
    ``cpu_lane``: this process is the worker of a CPU lane, whose settings say "no card" whatever the machine has; the
    GPU checks then say that in place of "switched off".
    """
    t0 = time.perf_counter()
    say = progress or (lambda fraction, message: None)
    cancel = check_cancelled or (lambda: None)
    wanted = set(AREAS if areas is None else areas)
    unknown = wanted - set(AREAS)
    if unknown:
        from fea.core.errors import InputError

        raise InputError(f"unknown doctor areas: {sorted(unknown)}", hint=f"areas: {', '.join(AREAS)}")
    if deep:
        wanted.add("deep")
    else:
        wanted.discard("deep")
    s = settings()
    ctx = _Ctx(settings=s, tools_lock=_read_json(s.root / "tools.lock.json"), machine=_read_toml(s.root / "machine.toml"),
               cpu_lane=cpu_lane)
    sink = _Sink()
    pool = ThreadPoolExecutor(max_workers=PARALLEL_PROBES, thread_name_prefix="fea-doctor")
    try:
        tool_futures = [pool.submit(task) for task in _tool_tasks(ctx)] if "tools" in wanted else []
        steps = [a for a in ("machine", "gpu", "python", "runtime") if a in wanted or (a == "gpu" and "deep" in wanted)]
        for i, area in enumerate(steps):
            cancel()
            say(0.4 * i / max(len(steps), 1), f"checking the {AREA_TITLES[area].lower()}")
            for fn in _AREA_CHECKS[area]:
                _guarded(sink, area, fn, ctx)
        if "gpu" not in wanted:  # the GPU area ran only to find the compute card for the deep checks
            sink.checks = [c for c in sink.checks if c.area != "gpu"]
        say(0.4, "waiting for the tool checks")
        _collect(sink, "tools", tool_futures, start=0.4, span=0.2 if deep else 0.6, progress=say, cancel=cancel)
        if deep:
            say(0.6, "running the deep checks")
            deep_futures = [pool.submit(task) for task in _deep_tasks(ctx)]
            _collect(sink, "deep", deep_futures, start=0.6, span=0.4, progress=say, cancel=cancel)
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    order = {a: i for i, a in enumerate(AREAS)}
    sink.checks.sort(key=lambda c: order[c.area])  # stable: keeps the order within an area
    seconds = time.perf_counter() - t0
    worst = max((c.status for c in sink.checks), key=lambda st: _STATUS_RANK[st], default="pass")
    import fea

    sink.facts["machine.host"] = socket.gethostname()
    report = DoctorReport(engine_version=getattr(fea, "__version__", "0"), host=socket.gethostname(),
                          created=datetime.now(UTC).isoformat(timespec="seconds"), deep=deep,
                          status="pass" if worst == "info" else worst, summary=_summary(sink, seconds, deep),
                          seconds=round(seconds, 3), checks=sink.checks, facts=dict(sorted(sink.facts.items())))
    say(1.0, f"done: {report.status}")
    return report


# ----------------------------------------------------------------------------------------------
# Comparing two machines
# ----------------------------------------------------------------------------------------------

#: Fact prefixes whose differences between machines are expected (hardware size, per-machine choices).
COMPARE_EXPECTED = {
    "machine.host": "different computers",
    "machine.windows": "Windows builds may differ; recheck if a GPU result differs",
    "machine.cpu": "different processors",
    "machine.physical_cores": "core counts differ; lanes follow the hardware",
    "machine.logical_cores": "core counts differ; lanes follow the hardware",
    "machine.processor_groups": "processor groups follow the core count",
    "machine.memory_gib": "installed memory differs",
    "machine.volumes": "disk layout differs",
    "machine.project_drive": "disk layout differs",
    "machine.power_plan": "the power plan is a per-machine choice",
    "gpu.count": "GPU counts differ; which cards compute follows from it",
    "gpu.names": "GPU counts differ",
    "gpu.display": "which card drives the display follows the GPU count",
    "settings.": "per-machine settings (machine.toml)",
    "python.executable": "install paths differ",
    "runtime.warp_cache": "cache paths differ",
}
#: Notes for differences that matter.
COMPARE_MATTERS = {
    "gpu.driver": "the plan keeps the same driver build on both machines (D8)",
    "gpu.cuda": "the driver's CUDA version follows the driver build",
    "gpu.compute": "the compute card decides GPU lane speed and memory",
    "gpu.tdr": "the GPU timeout decides how long one kernel may run",
    "python.packages": "both machines must install from the same uv.lock",
    "python.version": "both machines use the same CPython",
    "lock.": "the lock files must be identical (same git commit)",
    "tools.": "tool builds and hashes must match tools.lock.json on both machines",
    "oracle.": "the oracle environment must match oracle/pixi.lock on both machines",
    "runtime.": "the engine's process environment must be the same",
    "machine.long_paths": "deep run folders need long paths on both machines",
    "machine.cloud_synced": "neither machine may keep the project in a synced folder",
    "status:": "a check has a different outcome on the two machines",
}


def _classify(key: str) -> tuple[str, str]:
    for prefix, note in COMPARE_EXPECTED.items():
        if key.startswith(prefix):
            return "expected", note
    for prefix, note in COMPARE_MATTERS.items():
        if key.startswith(prefix):
            return "matters", note
    return "matters", "differs between the machines"


def compare(report_a: DoctorReport | dict[str, Any], report_b: DoctorReport | dict[str, Any]) -> list[dict[str, Any]]:
    """Differences between two machines' reports: ``{key, a, b, kind: "matters" | "expected", note}``."""
    a = report_a if isinstance(report_a, DoctorReport) else DoctorReport.model_validate(report_a)
    b = report_b if isinstance(report_b, DoctorReport) else DoctorReport.model_validate(report_b)
    rows: list[dict[str, Any]] = []

    def add(key: str, va: Any, vb: Any) -> None:
        kind, note = _classify(key)
        rows.append({"key": key, "a": va, "b": vb, "kind": kind, "note": note})

    for key in sorted(set(a.facts) | set(b.facts)):
        va, vb = a.facts.get(key), b.facts.get(key)
        if isinstance(va, dict) or isinstance(vb, dict):  # package tables: one row per package
            da, db = va if isinstance(va, dict) else {}, vb if isinstance(vb, dict) else {}
            for sub in sorted(set(da) | set(db)):
                if da.get(sub) != db.get(sub):
                    add(f"{key}.{sub}", da.get(sub), db.get(sub))
        elif va != vb:
            add(key, va, vb)
    sa, sb = {c.name: c.status for c in a.checks}, {c.name: c.status for c in b.checks}
    for name in sorted(set(sa) & set(sb)):
        if sa[name] != sb[name]:
            add(f"status:{name}", sa[name], sb[name])
    rows.sort(key=lambda r: (r["kind"] != "matters", r["key"]))
    return rows
