"""Processor groups, NUMA nodes and CPU lanes on Windows: read the topology, plan lanes, pin processes.

What Windows lets you do (Windows 11, measured on a machine with 128 threads, see
``tests/engine/test_affinity.py``):

- More than 64 logical processors are split into processor groups of at most 64. Since Windows 11 a
  process is *not* confined to one group: by default its threads may run on every processor of every
  group, and each process has a "primary group" that the legacy, group-unaware calls
  (``GetProcessAffinityMask``, ``SetProcessAffinityMask``, ``psutil.Process.cpu_affinity``) silently
  refer to. One thread is in one group at a time. So yes, a process can span two groups, and an
  unpinned worker does.
- ``SetProcessAffinityMask`` only works inside the primary group. Setting the first thread's group
  affinity on a suspended child, or process-default CPU sets (soft), did not keep later threads in the
  lane in our test.
- What works: a job object with a group affinity (``JobObjectGroupInformationEx``). It moves the
  process's primary group to the lane's group, applies to threads created later and to every child
  process, and the legacy calls then report the lane mask in group-relative bits. ``apply_lane`` puts
  the process in its own small job (nested under any job it is already in) that carries this affinity.
- A thread pool inside the child (OpenMP, MKL, OpenBLAS) only sees the inherited lane: it may size
  itself from the lane or from the whole machine, depending on the library, but it can never run
  outside the lane. ``Lane.env()`` sets the pool sizes explicitly so nobody oversubscribes a lane.
- Every engine on a machine plans the same lanes. Two engines that each pin a job to their first lane put both
  jobs on the same processors while the rest of the machine idles (measured: a 5 s solve took 326 s). So a
  pinned job marks its processors machine-wide (``claim_cores``), and a job whose processors are marked takes
  others.
"""

from __future__ import annotations

import ctypes
import logging
import math
import struct
import sys
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from fea.core.errors import FeaError, InputError, NotSupportedError

log = logging.getLogger(__name__)

# ----------------------------------------------------------------------------- suggested defaults
#: A lane gets this many threads unless told otherwise; ``None`` means ``settings().cpu_threads``.
DEFAULT_LANE_THREADS: int | None = None
#: At most this many CPU lanes, whatever the core count.
MAX_CPU_LANES = 8
#: Every lane should have at least this much RAM; fewer lanes are planned on a small machine.
MIN_LANE_MEMORY_BYTES = 8 * 2**30
#: RAM kept back for the engine, the desktop and the display before dividing the rest among lanes.
RESERVED_MEMORY_BYTES = 16 * 2**30
#: ... but the lanes always get at least this fraction of the machine's RAM (a machine with little memory).
MIN_USABLE_MEMORY_FRACTION = 0.5
#: The NUMA node of a core Windows reported no node for.
UNKNOWN_NUMA_NODE = -1
#: How often a topology query is repeated when the answer grew between asking its size and reading it.
TOPOLOGY_QUERY_ATTEMPTS = 4
#: Thread-pool variables set from the lane so OpenMP, MKL and OpenBLAS do not oversubscribe it.
THREAD_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
#: Name of the mark a pinned job holds on each of its processors, for every engine on the machine: a Windows mutex
#: that nobody locks. It exists while a handle to it is open, so it goes with the process that made it.
CORE_CLAIM_NAME = "Global\\fea-engine-group{group}-cpu{cpu}"

# ----------------------------------------------------------------------------- Windows constants
_RELATION_CORE = 0
_RELATION_NUMA = 1
_RELATION_CACHE = 2
_RELATION_PACKAGE = 3
_RELATION_GROUP = 4
_RELATION_NUMA_EX = 6
_LTP_PC_SMT = 0x1
_CACHE_UNIFIED = 0

ERROR_ACCESS_DENIED = 5
ERROR_INVALID_PARAMETER = 87
ERROR_INSUFFICIENT_BUFFER = 122
ERROR_ALREADY_EXISTS = 183
STILL_ACTIVE = 259  # what GetExitCodeProcess gives for a running process, and a legal exit code: never test it
WAIT_OBJECT_0 = 0
WAIT_TIMEOUT = 258
MAX_PID = 0xFFFFFFFF
MAX_GROUP = 0xFFFF

PROCESS_TERMINATE = 0x0001
PROCESS_SET_INFORMATION = 0x0200
PROCESS_SET_QUOTA = 0x0100
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
SYNCHRONIZE = 0x00100000
THREAD_QUERY_LIMITED_INFORMATION = 0x0800

JOB_OBJECT_GROUP_INFORMATION_EX = 14

_HANDLE = ctypes.c_void_p
_DWORD = ctypes.c_uint32
_BOOL = ctypes.c_int
_WORD = ctypes.c_uint16


class GROUP_AFFINITY(ctypes.Structure):
    """Win32 GROUP_AFFINITY: a 64-bit mask (KAFFINITY, unsigned) inside one processor group."""

    _fields_ = [("Mask", ctypes.c_size_t), ("Group", _WORD), ("Reserved", _WORD * 3)]


# Every kernel32 function this package calls, with full prototypes. Without them ctypes passes and
# returns 32-bit ints, which truncates 64-bit HANDLE values and affinity masks above bit 31.
_PROTOTYPES: dict[str, tuple[Any, list[Any]]] = {
    "GetLogicalProcessorInformationEx": (_BOOL, [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_DWORD)]),
    "OpenProcess": (_HANDLE, [_DWORD, _BOOL, _DWORD]),
    "OpenThread": (_HANDLE, [_DWORD, _BOOL, _DWORD]),
    "CloseHandle": (_BOOL, [_HANDLE]),
    "GetExitCodeProcess": (_BOOL, [_HANDLE, ctypes.POINTER(_DWORD)]),
    "WaitForSingleObject": (_DWORD, [_HANDLE, _DWORD]),
    "TerminateProcess": (_BOOL, [_HANDLE, ctypes.c_uint]),
    "GetProcessGroupAffinity": (_BOOL, [_HANDLE, ctypes.POINTER(_WORD), ctypes.POINTER(_WORD)]),
    "GetProcessAffinityMask": (_BOOL, [_HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]),
    "GetThreadGroupAffinity": (_BOOL, [_HANDLE, ctypes.POINTER(GROUP_AFFINITY)]),
    "CreateJobObjectW": (_HANDLE, [ctypes.c_void_p, ctypes.c_wchar_p]),
    "OpenJobObjectW": (_HANDLE, [_DWORD, _BOOL, ctypes.c_wchar_p]),
    "CreateMutexW": (_HANDLE, [ctypes.c_void_p, _BOOL, ctypes.c_wchar_p]),
    "SetInformationJobObject": (_BOOL, [_HANDLE, ctypes.c_int, ctypes.c_void_p, _DWORD]),
    "QueryInformationJobObject": (_BOOL, [_HANDLE, ctypes.c_int, ctypes.c_void_p, _DWORD, ctypes.POINTER(_DWORD)]),
    "AssignProcessToJobObject": (_BOOL, [_HANDLE, _HANDLE]),
    "TerminateJobObject": (_BOOL, [_HANDLE, ctypes.c_uint]),
    "IsProcessInJob": (_BOOL, [_HANDLE, _HANDLE, ctypes.POINTER(_BOOL)]),
    "CreateProcessW": (
        _BOOL,
        [ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, _BOOL, _DWORD, ctypes.c_void_p, ctypes.c_wchar_p,
         ctypes.c_void_p, ctypes.c_void_p],
    ),
    "InitializeProcThreadAttributeList": (_BOOL, [ctypes.c_void_p, _DWORD, _DWORD, ctypes.POINTER(ctypes.c_size_t)]),
    "UpdateProcThreadAttribute": (
        _BOOL,
        [ctypes.c_void_p, _DWORD, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p],
    ),
    "DeleteProcThreadAttributeList": (None, [ctypes.c_void_p]),
    "CreateFileW": (_HANDLE, [ctypes.c_wchar_p, _DWORD, _DWORD, ctypes.c_void_p, _DWORD, _DWORD, _HANDLE]),
    "SetFileInformationByHandle": (_BOOL, [_HANDLE, ctypes.c_int, ctypes.c_void_p, _DWORD]),
    "CreateIoCompletionPort": (_HANDLE, [_HANDLE, _HANDLE, ctypes.c_size_t, _DWORD]),
    "GetQueuedCompletionStatus": (
        _BOOL,
        [_HANDLE, ctypes.POINTER(_DWORD), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_void_p), _DWORD],
    ),
}


def _require_windows() -> None:
    if sys.platform != "win32":
        raise NotSupportedError(
            f"process control (job objects, processor groups) is Windows-only; this is {sys.platform}",
            hint="run the engine on Windows, or use the in-process LocalEngine",
        )


@lru_cache(maxsize=1)
def _kernel32() -> Any:
    """A private kernel32 handle with every prototype declared (other modules cannot change them)."""
    _require_windows()
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    for name, (restype, argtypes) in _PROTOTYPES.items():
        fn = getattr(k32, name)
        fn.restype = restype
        fn.argtypes = argtypes
    return k32


@lru_cache(maxsize=1)
def _ntdll() -> Any:
    _require_windows()
    nt = ctypes.WinDLL("ntdll")
    nt.NtResumeProcess.restype = ctypes.c_long
    nt.NtResumeProcess.argtypes = [_HANDLE]
    nt.NtQuerySystemInformationEx.restype = ctypes.c_long
    nt.NtQuerySystemInformationEx.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    return nt


def _win_error(what: str, code: int | None = None, *, cls: type[FeaError] = FeaError, err_code: str = "windows_error") -> FeaError:
    """A FeaError carrying the Windows error number and text of the last failed call."""
    if code is None:
        code = ctypes.get_last_error()
    text = ctypes.FormatError(code).strip() if sys.platform == "win32" else ""
    return cls(f"{what} failed: [WinError {code}] {text}", code=err_code, details={"winerror": code})


class ProcessExitedError(FeaError):
    """The target process does not exist any more (or never did)."""

    code = "process_exited"
    http_status = 409


def _check_pid(pid: Any) -> int:
    """A process id as Windows takes it. Anything else is refused: ctypes would cut it to 32 bits without a word."""
    if isinstance(pid, bool) or not isinstance(pid, int) or not 1 <= pid <= MAX_PID:
        raise InputError(f"{pid!r} is not a process id", hint=f"a process id is a whole number from 1 to {MAX_PID}")
    return pid


def _open_process(pid: int, access: int) -> int:
    """Open a process handle; raise ``ProcessExitedError`` if the process is gone."""
    k32 = _kernel32()
    handle = k32.OpenProcess(access, False, _check_pid(pid))
    if not handle:
        code = ctypes.get_last_error()
        if code == ERROR_INVALID_PARAMETER:
            raise ProcessExitedError(f"process {pid} does not exist", details={"pid": pid})
        raise _win_error(f"OpenProcess({pid})", code, err_code="process_access")
    return handle


def _close(handle: int | None) -> bool:
    """Close a handle. True when it is closed (or there was none); False, with a warning logged, when Windows refused."""
    if not handle:
        return True
    if _kernel32().CloseHandle(handle):
        return True
    code = ctypes.get_last_error()
    log.warning("CloseHandle(%#x) failed: [WinError %d] %s", handle, code, ctypes.FormatError(code).strip())
    return False


def _process_alive(handle: int) -> bool:
    """Whether the process behind a handle (opened with SYNCHRONIZE) is still running. A failed query raises."""
    result = _kernel32().WaitForSingleObject(handle, 0)
    if result == WAIT_TIMEOUT:
        return True
    if result == WAIT_OBJECT_0:
        return False
    raise _win_error("WaitForSingleObject(process)", err_code="process_access")


# ----------------------------------------------------------------------------- topology
@dataclass(frozen=True)
class GroupInfo:
    """One processor group: its active logical processors and the NUMA nodes and cores inside it."""

    index: int
    active_processors: int
    maximum_processors: int
    active_mask: int
    first_cpu: int  # global index of this group's processor 0
    physical_cores: int
    numa_nodes: tuple[int, ...]


@dataclass(frozen=True)
class _Core:
    index: int
    group: int
    mask: int  # group-relative bits of this core's logical processors
    numa_node: int
    l3: int  # index into the L3 list, -1 when unknown
    efficiency_class: int


@dataclass(frozen=True)
class _Topology:
    groups: tuple[GroupInfo, ...]
    cores: tuple[_Core, ...]
    numa: tuple[tuple[int, tuple[tuple[int, int], ...]], ...]  # (node, ((group, mask), ...))
    l3: tuple[tuple[int, int, int], ...]  # (group, mask, size bytes)
    packages: int

    def cpu(self, group: int, number: int) -> int:
        return self.groups[group].first_cpu + number


def _bits(mask: int) -> list[int]:
    return [i for i in range(mask.bit_length()) if mask >> i & 1]


def _glpi(relation: int) -> bytes:
    k32 = _kernel32()
    length = _DWORD(0)
    k32.GetLogicalProcessorInformationEx(relation, None, ctypes.byref(length))
    code = ctypes.get_last_error()
    for _ in range(TOPOLOGY_QUERY_ATTEMPTS):
        if code != ERROR_INSUFFICIENT_BUFFER:
            break
        buf = ctypes.create_string_buffer(length.value)
        if k32.GetLogicalProcessorInformationEx(relation, buf, ctypes.byref(length)):
            return buf.raw[: length.value]
        code = ctypes.get_last_error()  # too small again: the answer grew meanwhile, and length now holds its new size
    raise _win_error(f"GetLogicalProcessorInformationEx({relation})", code)


def _records(raw: bytes):
    off = 0
    while off < len(raw):
        rel, size = struct.unpack_from("<II", raw, off)
        yield rel, off + 8
        off += size


def _group_masks(raw: bytes, at: int, count: int) -> list[tuple[int, int]]:
    out = []
    for i in range(max(count, 1)):
        mask, group = struct.unpack_from("<QH", raw, at + 16 * i)
        out.append((group, mask))
    return out


@lru_cache(maxsize=1)
def _topology() -> _Topology:
    raw = _glpi(_RELATION_GROUP)
    groups_raw = []
    for _rel, body in _records(raw):
        _max_groups, active_groups = struct.unpack_from("<HH", raw, body)
        for g in range(active_groups):
            at = body + 24 + 48 * g
            maximum, active = raw[at], raw[at + 1]
            (mask,) = struct.unpack_from("<Q", raw, at + 40)
            groups_raw.append((g, active, maximum, mask))

    try:
        raw = _glpi(_RELATION_NUMA_EX)
    except FeaError as exc:
        if exc.details.get("winerror") != ERROR_INVALID_PARAMETER:
            raise  # a real failure, not "this Windows does not know the relation"
        raw = _glpi(_RELATION_NUMA)  # before Windows 11: only the primary group of each node is reported
    numa = []
    for _rel, body in _records(raw):
        (node,) = struct.unpack_from("<I", raw, body)
        (count,) = struct.unpack_from("<H", raw, body + 22)
        numa.append((node, tuple(_group_masks(raw, body + 24, count))))
    numa.sort()

    raw = _glpi(_RELATION_CACHE)
    l3 = []
    for _rel, body in _records(raw):
        level = raw[body]
        (size,) = struct.unpack_from("<I", raw, body + 4)
        (ctype,) = struct.unpack_from("<I", raw, body + 8)
        (count,) = struct.unpack_from("<H", raw, body + 30)
        if level == 3 and ctype == _CACHE_UNIFIED:
            for group, mask in _group_masks(raw, body + 32, count):
                l3.append((group, mask, size))

    packages = sum(1 for _ in _records(_glpi(_RELATION_PACKAGE)))

    raw = _glpi(_RELATION_CORE)
    cores = []
    for _rel, body in _records(raw):
        eff = raw[body + 1]
        (count,) = struct.unpack_from("<H", raw, body + 22)
        group, mask = _group_masks(raw, body + 24, count)[0]  # a core never spans groups
        node = next((n for n, gm in numa if any(g == group and m & mask for g, m in gm)), UNKNOWN_NUMA_NODE)
        cache = next((i for i, (g, m, _s) in enumerate(l3) if g == group and m & mask), -1)
        cores.append(_Core(len(cores), group, mask, node, cache, eff))

    first = 0
    groups = []
    for g, active, maximum, mask in groups_raw:
        in_group = [c for c in cores if c.group == g]
        nodes = tuple(sorted({c.numa_node for c in in_group} - {UNKNOWN_NUMA_NODE}))
        groups.append(GroupInfo(g, active, maximum, mask, first, len(in_group), nodes))
        first += active
    return _Topology(tuple(groups), tuple(cores), tuple(numa), tuple(l3), packages)


def processor_groups() -> list[GroupInfo]:
    """The processor groups of this machine, in order."""
    _require_windows()
    return list(_topology().groups)


def topology() -> dict[str, Any]:
    """Cores, logical processors, groups, NUMA nodes, L3 domains and hyper-thread siblings (global indices)."""
    _require_windows()
    t = _topology()

    def cpus(group: int, mask: int) -> list[int]:
        return [t.cpu(group, b) for b in _bits(mask)]

    cores = [
        {
            "index": c.index,
            "group": c.group,
            "cpus": cpus(c.group, c.mask),
            "numa_node": None if c.numa_node == UNKNOWN_NUMA_NODE else c.numa_node,
            "l3": c.l3,
            "efficiency_class": c.efficiency_class,
        }
        for c in t.cores
    ]
    return {
        "logical_processors": sum(g.active_processors for g in t.groups),
        "physical_cores": len(t.cores),
        "packages": t.packages,
        "smt": any(len(c["cpus"]) > 1 for c in cores),
        "groups": [
            {
                "index": g.index,
                "active_processors": g.active_processors,
                "maximum_processors": g.maximum_processors,
                "active_mask": hex(g.active_mask),
                "first_cpu": g.first_cpu,
                "physical_cores": g.physical_cores,
                "numa_nodes": list(g.numa_nodes),
            }
            for g in t.groups
        ],
        "numa_nodes": [
            {"node": n, "cpus": sorted(x for g, m in gm for x in cpus(g, m)), "groups": [g for g, _ in gm]} for n, gm in t.numa
        ],
        "l3_caches": [{"index": i, "group": g, "cpus": cpus(g, m), "size_bytes": s} for i, (g, m, s) in enumerate(t.l3)],
        "cores": cores,
        "smt_siblings": [c["cpus"] for c in cores if len(c["cpus"]) > 1],
    }


_SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION = 8
_SPPI_SIZE = 48  # IdleTime, KernelTime (includes idle), UserTime, DpcTime, InterruptTime, InterruptCount + pad


def _cpu_times() -> list[tuple[int, int]]:
    """(idle, kernel + user) in 100 ns units for every logical processor, global order."""
    nt = _ntdll()
    out: list[tuple[int, int]] = []
    for g in _topology().groups:
        group = ctypes.c_uint16(g.index)
        buf = ctypes.create_string_buffer(_SPPI_SIZE * g.active_processors)
        got = ctypes.c_uint32()
        status = nt.NtQuerySystemInformationEx(
            _SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION, ctypes.byref(group), 2, buf, len(buf), ctypes.byref(got)
        )
        if status != 0:
            raise FeaError(f"NtQuerySystemInformationEx(group {g.index}) failed with status {status & 0xFFFFFFFF:#x}")
        for n in range(got.value // _SPPI_SIZE):
            idle, kernel, user = struct.unpack_from("<qqq", buf.raw, _SPPI_SIZE * n)
            out.append((idle, kernel + user))
    return out


def per_cpu_percent(interval: float = 0.5) -> list[float]:
    """Busy percent of every logical processor over ``interval`` seconds, in global index order.

    Group-aware, unlike ``psutil.cpu_percent(percpu=True)``, which on this machine reports the calling
    thread's group in slots 0-63 and nothing useful in 64-127. A processor whose clocks did not move
    between the two samples (an interval near zero) is reported as NaN: nothing was measured.
    """
    _require_windows()
    import time

    if not interval >= 0:
        raise InputError(f"the interval must be zero or more seconds, not {interval!r}")
    before = _cpu_times()
    time.sleep(interval)
    after = _cpu_times()
    out = []
    for a, b in zip(after, before, strict=True):
        total = a[1] - b[1]
        out.append(100.0 * (1.0 - (a[0] - b[0]) / total) if total > 0 else math.nan)
    return out


# ----------------------------------------------------------------------------- lanes
@dataclass(frozen=True)
class Lane:
    """A CPU lane: whole physical cores inside one processor group, and the processors a worker may use."""

    index: int
    group: int
    mask: int  # group-relative affinity mask the worker runs on
    cores: tuple[int, ...]  # physical cores owned by the lane (no other lane uses any of their processors)
    numa_node: int | None  # None when the lane had to span NUMA nodes
    threads: int  # thread-pool size for the worker
    first_cpu: int = field(default=0, repr=False)  # global index of the group's processor 0
    memory_bytes: int | None = None  # the lane's share of memory (set by default_lane_plan); information, not a cap

    def __post_init__(self) -> None:
        # Windows stores the mask as an unsigned 64-bit number and the group in 16 bits; ctypes would wrap anything else.
        if isinstance(self.mask, bool) or not isinstance(self.mask, int) or not 0 < self.mask < 1 << 64:
            raise InputError(f"a lane's mask must be a positive 64-bit number, not {self.mask!r}")
        if isinstance(self.group, bool) or not isinstance(self.group, int) or not 0 <= self.group <= MAX_GROUP:
            raise InputError(f"a lane's processor group must be a number from 0 to {MAX_GROUP}, not {self.group!r}")
        if self.threads < 1:
            raise InputError(f"a lane needs at least one thread, not {self.threads!r}")

    @property
    def name(self) -> str:
        return f"cpu-{self.index}"

    @property
    def group_cpus(self) -> list[int]:
        """Group-relative processor numbers (what psutil.cpu_affinity shows inside the worker)."""
        return _bits(self.mask)

    @property
    def cpus(self) -> list[int]:
        """Global logical-processor indices (group offset + number; the order psutil.cpu_percent uses)."""
        return [self.first_cpu + b for b in _bits(self.mask)]

    def env(self) -> dict[str, str]:
        """Thread-pool sizes for OpenMP, MKL and OpenBLAS inside the worker."""
        return {name: str(self.threads) for name in THREAD_ENV_VARS}

    def group_affinity(self) -> GROUP_AFFINITY:
        ga = GROUP_AFFINITY()
        ga.Mask = self.mask
        ga.Group = self.group
        return ga

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "index": self.index,
            "group": self.group,
            "mask": hex(self.mask),
            "cpus": self.cpus,
            "cores": list(self.cores),
            "numa_node": self.numa_node,
            "threads": self.threads,
            "memory_bytes": self.memory_bytes,
        }


def plan_lanes(n_cpu_lanes: int, threads_per_lane: int, *, smt: bool = False) -> list[Lane]:
    """Split the machine into lanes of whole physical cores, one group (and NUMA node) per lane where possible.

    With ``smt=False`` a lane runs one thread per core and leaves the hyper-thread siblings free (for
    the engine, the mesher's helpers and the desktop). With ``smt=True`` it uses every processor of its
    cores and needs fewer cores. Lanes are spread round-robin over the groups; inside a group cores are taken in
    L3-cache order, so a 16-core lane on a processor with 8-core CCDs sits on whole CCDs. Every lane runs on exactly
    ``threads_per_lane`` processors, or the plan is refused.
    """
    _require_windows()
    if n_cpu_lanes < 1 or threads_per_lane < 1:
        raise InputError("n_cpu_lanes and threads_per_lane must be at least 1", details={"n": n_cpu_lanes, "threads": threads_per_lane})
    t = _topology()

    def width(core: _Core) -> int:  # processors of a core that a lane may use
        return core.mask.bit_count() if smt else 1

    def room(cores: list[_Core]) -> int:
        return sum(width(c) for c in cores)

    def take(pool: list[_Core], want: int) -> list[_Core]:
        """Remove cores from the front of a pool until they offer ``want`` processors (or the pool is empty)."""
        got: list[_Core] = []
        while pool and room(got) < want:
            got.append(pool.pop(0))
        return got

    if n_cpu_lanes * threads_per_lane > room(list(t.cores)):
        what = "logical processors" if smt else "physical cores"
        raise InputError(
            f"{n_cpu_lanes} lanes x {threads_per_lane} threads need {n_cpu_lanes * threads_per_lane} {what}; this machine has {room(list(t.cores))}",
            hint="use fewer lanes or fewer threads per lane",
        )

    order = sorted(t.cores, key=lambda c: (-c.efficiency_class, c.group, c.numa_node, c.l3, c.index))
    free: dict[int, dict[int, list[_Core]]] = {}  # group -> numa node -> free cores in order
    for c in order:
        free.setdefault(c.group, {}).setdefault(c.numa_node, []).append(c)
    lanes_in_group = {g: 0 for g in free}
    lanes_in_node: dict[tuple[int, int], int] = {}

    def group_room(g: int) -> int:
        return sum(room(pool) for pool in free[g].values())

    lanes = []
    for i in range(n_cpu_lanes):
        fits = [g for g in free if group_room(g) >= threads_per_lane]
        if not fits:
            raise InputError(
                f"lane {i} does not fit inside one processor group ({threads_per_lane} threads needed)",
                hint="a lane must stay inside one group; use fewer lanes or fewer threads per lane",
            )
        g = min(fits, key=lambda g: (lanes_in_group[g], -group_room(g), g))
        nodes = free[g]
        whole = [n for n in nodes if room(nodes[n]) >= threads_per_lane]
        if whole:
            node = min(whole, key=lambda n: (lanes_in_node.get((g, n), 0), -room(nodes[n]), n))
            taken = take(nodes[node], threads_per_lane)
            lanes_in_node[(g, node)] = lanes_in_node.get((g, node), 0) + 1
            lane_node: int | None = None if node == UNKNOWN_NUMA_NODE else node
        else:  # span NUMA nodes inside the group, largest pools first
            taken = []
            for n in sorted(nodes, key=lambda n: -room(nodes[n])):
                taken += take(nodes[n], threads_per_lane - room(taken))
                if room(taken) >= threads_per_lane:
                    break
            lane_node = None
        lanes_in_group[g] += 1
        mask = 0
        threads = 0
        for c in taken:
            for b in _bits(c.mask)[: width(c)]:
                if threads < threads_per_lane:
                    mask |= 1 << b
                    threads += 1
        if threads != threads_per_lane:  # cannot happen: the group had the room
            raise FeaError(f"lane {i} got {threads} processors instead of {threads_per_lane}", code="affinity_failed")
        lanes.append(
            Lane(i, g, mask, tuple(c.index for c in taken), lane_node, threads, first_cpu=t.groups[g].first_cpu)
        )
    return lanes


def usable_memory_bytes(total: int) -> int:
    """The memory lanes may share on a machine with ``total`` bytes of RAM.

    ``RESERVED_MEMORY_BYTES`` are kept back for the engine and the desktop, but the lanes never get less than
    half the machine (``MIN_USABLE_MEMORY_FRACTION``): 112 GiB of 128, 12 GiB of 24, 4 GiB of 8.
    """
    return max(total - RESERVED_MEMORY_BYTES, int(total * MIN_USABLE_MEMORY_FRACTION))


def default_lane_plan(*, threads_per_lane: int | None = None, n_lanes: int | None = None) -> list[Lane]:
    """Lanes for this machine, from its cores, processor groups and memory, and the settings.

    Threads per lane: the argument, else ``settings().lane_threads``, else ``settings().cpu_threads`` (16), and
    never more than the cores of the largest processor group (a lane cannot span groups). Lanes: the argument,
    else ``settings().cpu_lanes``, else as many as fit: the lanes that fit in each group, added up, limited by
    memory (``usable_memory_bytes`` // ``MIN_LANE_MEMORY_BYTES``) and ``MAX_CPU_LANES``, at least 1. A machine
    with fewer cores than threads gets one lane of all the cores of a group. For example, with 16 threads
    64 cores give 4 lanes and 32 cores give 2. ``memory_bytes`` of each lane is an equal share of the usable
    memory: what is left after ``RESERVED_MEMORY_BYTES``, and at least half the machine's memory. It is
    information; a cap on a lane comes only from ``settings().lane_memory_gb``.
    """
    _require_windows()
    import psutil

    from fea.core.config import settings

    config = settings()
    groups = _topology().groups
    threads = threads_per_lane or config.lane_threads or DEFAULT_LANE_THREADS or config.cpu_threads
    threads = max(1, min(int(threads), max(g.physical_cores for g in groups)))
    usable = usable_memory_bytes(psutil.virtual_memory().total)
    n = n_lanes or config.cpu_lanes
    if not n:
        fit = sum(g.physical_cores // threads for g in groups)
        n = max(1, min(fit, usable // MIN_LANE_MEMORY_BYTES, MAX_CPU_LANES))
    lanes = plan_lanes(int(n), threads)
    per_lane = usable // len(lanes)
    return [Lane(**{**_lane_fields(lane), "memory_bytes": per_lane}) for lane in lanes]


def _lane_fields(lane: Lane) -> dict[str, Any]:
    return {f: getattr(lane, f) for f in Lane.__dataclass_fields__}


# ----------------------------------------------------------------------------- pinning
_lane_jobs_lock = threading.Lock()
_lane_jobs: dict[int, tuple[int, int, str]] = {}  # pid -> (job handle, process handle, lane name)


def _forget_lane_job(pid: int) -> None:
    """Close the handles kept for a pinned process (call with the lock held)."""
    job, proc, _name = _lane_jobs.pop(pid)
    _close(job)
    _close(proc)


def _prune_lane_jobs() -> int:
    """Release the registrations of processes that have exited (call with the lock held); how many."""
    gone = 0
    for pid, (_job, proc, _name) in list(_lane_jobs.items()):
        try:
            alive = _process_alive(proc)
        except FeaError:  # the handle cannot be asked any more: nothing to keep it for
            alive = False
        if not alive:
            _forget_lane_job(pid)
            gone += 1
    return gone


def release_lane(pid: int) -> bool:
    """Forget a process that ``apply_lane`` pinned and close the two handles kept for it; True when there were any.

    Call it when the process has exited (the scheduler does, for every worker). A process that still runs stays
    on its lane: the lane lives in the job the process is in, not in these handles.
    """
    _require_windows()
    with _lane_jobs_lock:
        if pid not in _lane_jobs:
            return False
        _forget_lane_job(pid)
        return True


def release_exited_lanes() -> int:
    """``release_lane`` for every pinned process that has exited; returns how many were released."""
    _require_windows()
    with _lane_jobs_lock:
        return _prune_lane_jobs()


class CoreClaim:
    """The marks one job holds on its processors (``claim_cores``). ``release()`` frees them; so does the end of
    the process that holds them, however it ends."""

    def __init__(self, handles: list[int]):
        self._handles = list(handles)

    def release(self) -> None:
        handles, self._handles = self._handles, []
        for handle in handles:
            _close(handle)


def claim_cores(lane: Lane) -> CoreClaim | None:
    """Mark the processors of a lane as in use by one job, for every engine on this machine; all of them or none.

    None when any of them is marked already: by a job of another engine (every engine plans the same lanes), or
    by a job of this engine that took these processors because its own were marked. The caller pins its job to
    the lane only when it holds the claim, and releases the claim when the job's process has ended.
    """
    _require_windows()
    k32 = _kernel32()
    handles: list[int] = []
    free = True
    try:
        for cpu in _bits(lane.mask):
            ctypes.set_last_error(0)
            handle = k32.CreateMutexW(None, False, CORE_CLAIM_NAME.format(group=lane.group, cpu=cpu))
            code = ctypes.get_last_error()
            if handle and code != ERROR_ALREADY_EXISTS:
                handles.append(handle)
                continue
            _close(handle)
            if code not in (ERROR_ALREADY_EXISTS, ERROR_ACCESS_DENIED):  # denied: the mark of another user's engine
                raise _win_error(f"marking processor {cpu} of group {lane.group} as in use", code)
            free = False
            break
    except BaseException:
        CoreClaim(handles).release()
        raise
    if not free:
        CoreClaim(handles).release()
        return None
    return CoreClaim(handles)


def _check_lane(lane: Lane) -> None:
    """Refuse a lane this machine cannot run: a group it does not have, or processors that are not active."""
    groups = _topology().groups
    if lane.group >= len(groups):
        raise InputError(
            f"lane {lane.name} names processor group {lane.group}; this machine has {len(groups)}",
            hint="plan lanes with plan_lanes() on the machine that runs them",
        )
    extra = lane.mask & ~groups[lane.group].active_mask
    if extra:
        raise InputError(
            f"lane {lane.name} names processors that are not active in group {lane.group} (mask {extra:#x})",
            hint="plan lanes with plan_lanes() on the machine that runs them",
        )


def _set_job_lane(job: int, lane: Lane) -> None:
    ga = lane.group_affinity()
    if not _kernel32().SetInformationJobObject(job, JOB_OBJECT_GROUP_INFORMATION_EX, ctypes.byref(ga), ctypes.sizeof(ga)):
        raise _win_error(f"setting the group affinity of lane {lane.name}", err_code="affinity_failed")


def apply_lane(pid: int, lane: Lane) -> None:
    """Confine a process, its future threads and its future children to the lane (hard affinity).

    The process goes into a small job of its own that carries the lane's group affinity, nested under
    any job it is already in. Calling it again for the same process moves it to the new lane.
    """
    _require_windows()
    k32 = _kernel32()
    _check_pid(pid)
    _check_lane(lane)
    with _lane_jobs_lock:
        _prune_lane_jobs()
        if pid in _lane_jobs:
            job, proc, _name = _lane_jobs[pid]
            _set_job_lane(job, lane)
            _lane_jobs[pid] = (job, proc, lane.name)
            return
        proc = _open_process(pid, PROCESS_SET_QUOTA | PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE)
        job = 0
        try:
            if not _process_alive(proc):
                raise ProcessExitedError(f"process {pid} has already exited", details={"pid": pid})
            job = k32.CreateJobObjectW(None, None)
            if not job:
                raise _win_error("CreateJobObject (lane)")
            _set_job_lane(job, lane)
            if not k32.AssignProcessToJobObject(job, proc):
                code = ctypes.get_last_error()
                if not _process_alive(proc):
                    raise ProcessExitedError(f"process {pid} exited before it could be pinned", details={"pid": pid})
                raise _win_error(f"putting process {pid} on lane {lane.name}", code, err_code="affinity_failed")
        except BaseException:
            _close(job)
            _close(proc)
            raise
        _lane_jobs[pid] = (job, proc, lane.name)
    log.debug("pid %d pinned to %s (group %d, mask %#x)", pid, lane.name, lane.group, lane.mask)


def current_affinity(pid: int, *, threads: bool = False) -> dict[str, Any]:
    """Where a process may run: its groups, and for a one-group process its mask and global processors.

    The groups, the mask and the lane name are read as one snapshot: ``apply_lane`` cannot move the process
    in between. ``threads=True`` also reads every thread's group and mask (costs about 0.3 s here: Windows
    can only list threads through a snapshot of all threads on the machine); ``threads_unread`` then counts
    the threads whose affinity Windows would not give, so an incomplete list is never taken for a whole one.
    """
    _require_windows()
    k32 = _kernel32()
    t = _topology()
    proc = _open_process(pid, PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE)
    try:
        if not _process_alive(proc):
            raise ProcessExitedError(f"process {pid} has exited", details={"pid": pid})
        count = _WORD(len(t.groups))
        arr = (_WORD * max(len(t.groups), 1))()
        pmask, smask = ctypes.c_size_t(), ctypes.c_size_t()
        with _lane_jobs_lock:
            if not k32.GetProcessGroupAffinity(proc, ctypes.byref(count), arr):
                raise _win_error(f"GetProcessGroupAffinity({pid})")
            if not k32.GetProcessAffinityMask(proc, ctypes.byref(pmask), ctypes.byref(smask)):
                raise _win_error(f"GetProcessAffinityMask({pid})")
            lane = _lane_jobs.get(pid, (0, 0, None))[2]
        groups = sorted(arr[: count.value])
    finally:
        _close(proc)
    group = groups[0] if len(groups) == 1 else None  # then the primary-group mask is the whole story
    mask = pmask.value
    out: dict[str, Any] = {
        "pid": pid,
        "groups": groups,
        "group": group,
        "mask": hex(mask) if group is not None else None,
        "cpus": [t.cpu(group, b) for b in _bits(mask)] if group is not None else None,
        "primary_group_mask": hex(mask),
        "lane": lane,
    }
    if threads:
        out["threads"], out["threads_unread"] = _thread_affinities(pid)
    return out


def _thread_affinities(pid: int) -> tuple[list[dict[str, Any]], int]:
    """(group, mask, count) of a process's threads, and how many threads could not be read."""
    import psutil

    k32 = _kernel32()
    per_thread: dict[tuple[int, int], int] = {}
    try:
        tids = [th.id for th in psutil.Process(pid).threads()]
    except psutil.NoSuchProcess as exc:
        raise ProcessExitedError(f"process {pid} has exited", details={"pid": pid}) from exc
    except psutil.AccessDenied as exc:
        raise FeaError(f"the threads of process {pid} cannot be listed: access denied", code="process_access", details={"pid": pid}) from exc
    unread = 0
    for tid in tids:
        th = k32.OpenThread(THREAD_QUERY_LIMITED_INFORMATION, False, tid)
        if not th:
            if ctypes.get_last_error() != ERROR_INVALID_PARAMETER:  # that one means the thread has ended meanwhile
                unread += 1
            continue
        ga = GROUP_AFFINITY()
        if k32.GetThreadGroupAffinity(th, ctypes.byref(ga)):
            per_thread[(ga.Group, ga.Mask)] = per_thread.get((ga.Group, ga.Mask), 0) + 1
        else:
            unread += 1
        _close(th)
    return [{"group": g, "mask": hex(m), "count": c} for (g, m), c in sorted(per_thread.items())], unread
