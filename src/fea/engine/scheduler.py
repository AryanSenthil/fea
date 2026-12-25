"""The scheduler: lanes, one worker process per job, cancel, and clean-up of process trees.

A lane is a slot in which one job runs at a time. CPU lanes carry a thread budget and (when
``fea.engine.affinity`` is present) a set of cores; a GPU lane carries one card. Queued jobs are taken
first-in first-out per lane kind. The kind is decided per job when it is submitted
(``CommandSpec.needs_gpu(args)``): a job that needs a card waits for a GPU lane, every other job for a
CPU lane. A worker in a GPU lane is told its card (``FEA_GPU_DEVICE=<card>``); a worker in a CPU lane is
told to leave the cards alone (``FEA_GPU_DEVICE=none``).

Memory: a lane has no memory cap unless ``settings().lane_memory_gb`` gives one, and a job may have a memory limit of
its own, which goes before the lane's (``fea.engine.limits``). Without either a job may take what the machine has;
several large jobs at once can exhaust it, which is what the exclusive mode is for.

Time: a job has no time limit unless the machine's settings or the job itself give one. At its limit a job is stopped
like a cancelled one (told first, killed after the grace period) and ends ``failed`` with ``job_time_limit``.

At its memory limit Windows refuses the job more memory. The process that asked may be a program the command started, and
the worker then lives on. So the scheduler tells the worker, and the job's events, what the job object reported
(``_tell_refused``); a command that fails right after that ends ``out_of_memory`` with its own error in the details. An error
that no lack of memory brings about (a wrong request, something not supported, a missing program, a part that failed its gate)
stays, and so does one that comes later than ``worker.REFUSAL_COUNTS_SECONDS`` after the last refusal: the refusal is then in its details.

A lost card: when Windows resets the graphics card under a job (``fea.engine.gpu_loss``), the CUDA state of that worker
is dead for good. The worker leaves with ``EXIT_GPU_LOST`` and the job is run once more, in the same lane, by a new
worker with a new CUDA state. A second loss ends the job with ``gpu_lost``. The time limit counts both runs.

Exclusive jobs (``CommandSpec.needs_exclusive(args)``): one job takes every lane. It runs unpinned with
all physical cores as its thread budget and no memory cap, in the lane ``all``. The rule
(``EXCLUSIVE_WAITS_ITS_TURN``, a suggestion): the queue stays first-in first-out. Jobs submitted before
the exclusive job still start in their lanes; jobs submitted after it wait until it has finished; it
starts when every job before it has finished. Short commands (``Engine.call``) are not held back.

Each worker is started suspended, put in a Windows Job Object (kill on close, plus the lane's memory cap
when there is one; ``fea.engine.winjob``), pinned to the lane, then resumed. Without those helpers the
scheduler falls back to psutil: process-tree kills, a memory cap enforced by polling, no pinning; the
job's events say which mode it ran in.

Two engines on one machine plan the same lanes, so a worker is pinned only to cores it could mark as in use
machine-wide (``fea.engine.affinity.claim_cores``): its lane's own, else those of another lane, else it runs
unpinned; the job's lane event says which. A job that has to wait says what for, in an event and in its
``message`` (``_tell_queued``).

Cancel is cooperative first: the worker is told, the command stops at its next ``check_cancelled``.
After ``cancel_grace_seconds`` the whole process tree is killed. A worker whose command has not started
yet is killed at once. The job's final state is written after the process tree is gone.

The scheduler runs in one thread of the engine process and imports nothing heavier than psutil.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import IO, Any, Literal

from fea.engine import limits
from fea.engine import worker as _worker
from fea.engine.gpu_loss import GPU_LOST
from fea.engine.store import Catalog

log = logging.getLogger(__name__)

__all__ = ["LaneSpec", "Scheduler", "card_rule", "default_lanes", "make_lanes"]

# ----------------------------------------------------------------------------- suggested defaults
#: Seconds a running command gets to stop by itself after a cancel request, before its tree is killed.
CANCEL_GRACE_SECONDS = 5.0
#: Seconds running commands get to stop by themselves when the engine stops.
STOP_GRACE_SECONDS = 2.0
#: Seconds a worker may stay alive after it recorded its final state, before its tree is killed.
LINGER_SECONDS = 10.0
#: The scheduler looks at its workers this often while any is running (seconds).
TICK_SECONDS = 0.02
#: ... and this often when nothing runs (new jobs and cancels wake it at once).
IDLE_TICK_SECONDS = 0.5
#: Without a Job Object the memory cap is checked this often (seconds).
MEMORY_POLL_SECONDS = 1.0
#: Thread budget of a GPU lane (reordering, assembly and I/O still run on the CPU).
GPU_LANE_THREADS = 8
#: Lines of ``worker.log`` copied into the error of a worker that died without reporting.
LOG_TAIL_LINES = 20
#: The lane name of a job that takes every lane.
EXCLUSIVE_LANE_NAME = "all"
#: True: an exclusive job keeps its place in the queue (jobs submitted before it start first, and it starts when
#: they have finished). False: it goes first (nothing else starts once it is queued; it starts when the running
#: jobs have finished).
EXCLUSIVE_WAITS_ITS_TURN = True

# The lane rule below mirrors ``fea.engine.affinity`` so the layout is the same with or without it.
#: At most this many CPU lanes, whatever the core count.
MAX_CPU_LANES = 8
#: Every lane should have at least this much memory; fewer lanes are planned on a small machine.
MIN_LANE_MEMORY_BYTES = 8 * 2**30
#: Memory kept back for the engine, the desktop and the display when counting how many lanes fit
#: (and never more than half the machine's memory).
RESERVED_MEMORY_BYTES = 16 * 2**30

LaneKind = Literal["cpu", "gpu"]
_GB = 2**30
_WINDOWS = sys.platform == "win32"
_CREATE_SUSPENDED = 0x00000004


@dataclass(frozen=True)
class LaneSpec:
    """One slot for a job: a thread budget, optionally a GPU, a memory cap and a set of cores."""

    name: str  # "cpu-0", "gpu-1"; "all" for a job that takes every lane
    kind: LaneKind
    threads: int
    gpu: int | None = None  # CUDA device index in PCI order (GPU lanes)
    memory_limit_bytes: int | None = None  # cap for the job's whole process tree; None for no cap
    affinity: Any = field(default=None, compare=False, repr=False)  # a fea.engine.affinity.Lane when pinning is planned
    exclusive: bool = field(default=False, compare=False)  # the lane of one exclusive job, not a slot of the layout

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "kind": self.kind, "threads": self.threads, "gpu": self.gpu,
            "memory_limit_bytes": self.memory_limit_bytes, "pinned": self.affinity is not None,
        }


def _plan_affinity(n_lanes: int, threads: int) -> list[Any] | None:
    """Core sets for the CPU lanes from ``fea.engine.affinity``; None when it is missing or the lanes do not fit."""
    try:
        from fea.engine.affinity import plan_lanes
    except ImportError:
        return None
    try:
        plans = plan_lanes(n_lanes, threads)
    except Exception as exc:  # noqa: BLE001 - pinning is an optimisation, never a reason not to start
        log.warning("CPU lanes will not be pinned: %s", exc)
        return None
    return plans if len(plans) == n_lanes else None


def make_lanes(
    cpu_lanes: int,
    threads_per_lane: int,
    gpus: Sequence[int] = (),
    *,
    gpu_threads: int | None = None,
    memory_limit_bytes: int | None = None,
    pin: bool = True,
) -> list[LaneSpec]:
    """An explicit lane layout: ``cpu_lanes`` CPU lanes of ``threads_per_lane`` threads and one GPU lane per card."""
    plans = _plan_affinity(cpu_lanes, threads_per_lane) if pin and cpu_lanes > 0 else None
    lanes = [
        LaneSpec(f"cpu-{i}", "cpu", threads_per_lane, memory_limit_bytes=memory_limit_bytes, affinity=plans[i] if plans else None)
        for i in range(cpu_lanes)
    ]
    lanes += [
        LaneSpec(f"gpu-{g}", "gpu", gpu_threads or min(GPU_LANE_THREADS, max(threads_per_lane, 1)), gpu=int(g),
                 memory_limit_bytes=memory_limit_bytes)
        for g in gpus
    ]
    return lanes


def memory_cap_bytes(lane_memory_gb: float | None) -> int | None:
    """The memory cap of a lane from ``settings().lane_memory_gb``: None (no cap) when it is unset or 0."""
    if lane_memory_gb is None:
        return None
    gb = float(lane_memory_gb)
    if not gb >= 0:
        from fea.core.errors import InputError

        raise InputError(f"lane_memory_gb must be zero (no cap) or more, not {lane_memory_gb!r}",
                         hint="correct FEA_LANE_MEMORY_GB or lane_memory_gb in machine.toml: gigabytes for each job lane, or remove it for no cap")
    return int(gb * _GB) or None


def _nvml_cards() -> list[tuple[int, bool]]:
    """(index, drives a display) for every NVIDIA card, straight from NVML; empty without one.

    As ``fea.engine.gpus.list_gpus`` has it: the index is the place in PCI bus order, which is CUDA's number for the card
    and need not be NVML's, and a card with a monitor connected counts as one that drives a display.
    """
    try:
        import pynvml

        def yes(ask: Any, handle: Any) -> bool:
            try:
                return bool(ask(handle))
            except pynvml.NVMLError:
                return False

        pynvml.nvmlInit()
        try:
            cards = []
            for i in range(pynvml.nvmlDeviceGetCount()):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                pci = pynvml.nvmlDeviceGetPciInfo(handle)
                display = yes(pynvml.nvmlDeviceGetDisplayActive, handle) or yes(pynvml.nvmlDeviceGetDisplayMode, handle)
                cards.append(((pci.domain, pci.bus, pci.device), display))
            return [(index, display) for index, (_, display) in enumerate(sorted(cards))]
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001 - no NVIDIA driver, no card
        return []


def _compute_gpu_indices() -> list[int]:
    """Cards for solver work: ``fea.engine.gpus.compute_gpus()`` when present, else the same rule over NVML.

    The rule: every card that drives no display; the display cards only when there is nothing else.
    """
    try:
        from fea.engine.gpus import compute_gpus
    except ImportError:
        compute_gpus = None
    if compute_gpus is not None:
        try:
            return [int(g.index) for g in compute_gpus()]
        except Exception as exc:  # noqa: BLE001 - fall through to NVML
            log.warning("fea.engine.gpus.compute_gpus failed (%s); asking NVML directly", exc)
    cards = _nvml_cards()
    return [index for index, display in cards if not display] or [index for index, _ in cards]


def card_rule(config: Any) -> Literal["gpu_lanes", "gpu_device", "compute cards"]:
    """Which setting chooses the cards for jobs: ``gpu_lanes`` when set, else ``gpu_device`` when it was given or is
    "none", else the compute cards of the machine."""
    if config.gpu_lanes is not None:
        return "gpu_lanes"
    if getattr(config, "gpu_device", 0) is None or getattr(config, "gpu_device_set", False):
        return "gpu_device"
    return "compute cards"


def _gpu_lane_indices(config: Any) -> list[int]:
    """Cards that get a lane, by ``card_rule``. A card that a setting names and the machine lacks is an ``InputError``.

    An empty ``gpu_lanes`` gives no GPU lane; ``gpu_device`` "none" gives none unless ``gpu_lanes`` names a card.
    """
    rule = card_rule(config)
    if rule == "compute cards":
        return _compute_gpu_indices()
    if rule == "gpu_lanes":
        wanted = [int(g) for g in config.gpu_lanes]
    else:
        wanted = [] if config.gpu_device is None else [int(config.gpu_device)]
    _require_cards(wanted, rule)
    return wanted


def _require_cards(wanted: Sequence[int], setting: str) -> None:
    """Refuse a lane for a card that does not exist: its jobs would run on another card, or fail one by one."""
    from fea.core.errors import InputError

    if len(set(wanted)) != len(wanted):
        raise InputError(f"{setting} names a card twice: {', '.join(map(str, wanted))}", hint="a card has one lane; name each card once")
    cards = _nvml_cards() if wanted else []
    missing = [g for g in wanted if g not in {index for index, _ in cards}]
    if not missing:
        return
    have = ("it has " + ", ".join(f"card {index}{' (drives a display)' if display else ''}" for index, display in cards) if cards
            else "its driver reports no NVIDIA card")
    raise InputError(
        f"{setting} asks for GPU {', '.join(str(g) for g in missing)}, which this machine does not have: {have}",
        hint=f"correct FEA_{setting.upper()} or {setting} in machine.toml: name a card that exists or \"none\", or remove it to use the "
             "cards that drive no display",
        details={"setting": setting, "wanted": list(wanted), "cards": [index for index, _ in cards]},
    )


def _default_plan() -> list[Any] | None:
    """The CPU lane plan of ``fea.engine.affinity.default_lane_plan()``; None when it cannot be had."""
    from fea.core.errors import FeaError

    try:
        from fea.engine.affinity import default_lane_plan
    except ImportError:
        return None
    try:
        return list(default_lane_plan()) or None
    except FeaError:
        raise  # lanes that do not fit the machine (cpu_lanes, lane_threads) are the owner's mistake, not a missing helper
    except Exception as exc:  # noqa: BLE001 - the plan is an optimisation; the rule below needs only psutil
        log.warning("fea.engine.affinity.default_lane_plan failed (%s); CPU lanes will not be pinned", exc)
        return None


def default_lanes() -> list[LaneSpec]:
    """Lanes for this machine, from its cores, memory and GPUs and from ``fea.core.config.settings()``.

    The settings (machine.toml, or the ``FEA_*`` variables ``settings()`` reads) that matter: ``cpu_lanes``,
    ``lane_threads``, ``gpu_lanes``, ``lane_memory_gb``, ``cpu_threads``, ``gpu_device``. Nothing here reads the
    environment itself.

    CPU lanes are ``fea.engine.affinity.default_lane_plan()`` when that module is present: its lane names,
    thread counts and core sets. Without it the same rule is applied here, unpinned: threads per lane =
    ``lane_threads``, else ``cpu_threads``, at most the physical cores; lanes = ``cpu_lanes``, else physical
    cores // threads, limited by memory (``MIN_LANE_MEMORY_BYTES`` each) and ``MAX_CPU_LANES``.
    GPU lanes: ``gpu_lanes``, else ``gpu_device`` when it was given, else one per compute card (see ``card_rule``);
    a named card that does not exist is refused. A GPU lane gets ``GPU_LANE_THREADS`` threads at most.
    Memory cap: none, unless ``lane_memory_gb`` is above zero; then every lane gets that cap.
    For example, 64 cores and two cards of which one drives the display, with nothing set: four CPU lanes of 16
    threads and one GPU lane, on the card without a display.
    """
    from fea.core.config import settings

    config = settings()
    cap = memory_cap_bytes(config.lane_memory_gb)
    gpus = _gpu_lane_indices(config)
    plan = _default_plan()
    if plan:
        threads = int(plan[0].threads)
        lanes = [LaneSpec(str(p.name), "cpu", int(p.threads), memory_limit_bytes=cap, affinity=p) for p in plan]
        return lanes + make_lanes(0, threads, gpus, memory_limit_bytes=cap)

    import psutil

    cores = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    threads = max(1, min(int(config.lane_threads or config.cpu_threads), cores))
    total = psutil.virtual_memory().total
    usable = max(total - RESERVED_MEMORY_BYTES, total // 2)
    n = int(config.cpu_lanes or 0)
    if n < 1:
        n = max(1, min(cores // threads, usable // MIN_LANE_MEMORY_BYTES, MAX_CPU_LANES))
    return make_lanes(n, threads, gpus, memory_limit_bytes=cap, pin=False)


@dataclass
class _Worker:
    job_id: str
    lane: LaneSpec
    proc: subprocess.Popen
    log_path: Path
    log_file: IO[bytes]
    created: float  # epoch seconds
    job_object: Any = None
    began: float = 0.0  # monotonic time the job's first worker was started; the time limit counts from here
    run: int = 1  # 2: the job is run again after its card was lost
    memory_limit_bytes: int | None = None  # the cap this worker runs under
    memory_job: str | None = None  # the name of the job object that holds the cap
    time_limit: float | None = None  # the limit it was stopped at (seconds), with the time it had taken
    time_used: float = 0.0
    stop_reason: str | None = None  # "cancel", "interrupt", "memory" or "time"
    stop_sent: float = 0.0  # monotonic
    killed: bool = False
    finished_seen: float | None = None  # monotonic time the catalog first showed a final state
    next_memory_check: float = 0.0
    memory_seen: int = 0
    memory_told: int = 0  # the job's peak (bytes, refused requests included) when the worker was last told of a refusal
    command: str = ""  # the job's command, for the line a job that waits for this lane gets


def _interrupted(message: str) -> dict[str, Any]:
    return {"code": "interrupted", "message": message, "hint": "submit the job again"}


def _tree_rss(pid: int) -> int:
    """Resident memory of a process and everything it started (bytes)."""
    import psutil

    total = 0
    try:
        root = psutil.Process(pid)
        procs = [root, *root.children(recursive=True)]
    except psutil.Error:
        return 0
    for proc in procs:
        try:
            total += proc.memory_info().rss
        except psutil.Error:
            pass
    return total


def _log_tail(path: Path, lines: int = LOG_TAIL_LINES) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 8192))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


class Scheduler:
    """Starts a worker process for each queued job when a lane is free, and watches it to the end."""

    def __init__(
        self,
        catalog: Catalog,
        lanes: Sequence[LaneSpec],
        *,
        cancel_grace_seconds: float = CANCEL_GRACE_SECONDS,
        python: str | None = None,
        on_change: Callable[[], None] | None = None,
        gpu_warm_up: bool | None = None,
        time_limit_s: float | None = None,
    ):
        names = [lane.name for lane in lanes]
        if len(set(names)) != len(names) or EXCLUSIVE_LANE_NAME in names:
            from fea.core.errors import InputError

            raise InputError(f"lane names must be unique, and '{EXCLUSIVE_LANE_NAME}' is taken: {names}")
        self.catalog = catalog
        self.lanes: tuple[LaneSpec, ...] = tuple(lanes)
        self.cancel_grace_seconds = float(cancel_grace_seconds)
        #: The time limit of a job that has none of its own (seconds); None for no limit.
        self.time_limit_s = limits.check_time_limit(time_limit_s) or None
        self.python = python or sys.executable
        #: Whether workers in GPU lanes warm the GPU solver up while they start (``fea.engine.worker.GpuWarmUp``).
        self.gpu_warm_up = _worker.GPU_WARM_UP if gpu_warm_up is None else bool(gpu_warm_up)
        self._on_change = on_change
        self._free: list[LaneSpec] = list(self.lanes)
        self._workers: dict[str, _Worker] = {}
        self._exclusive: str | None = None  # the job that holds every lane right now
        self._told_to_wait: set[str] = set()  # exclusive jobs whose events already say what they wait for
        self._waiting: dict[str, str] = {}  # queued job -> what its events and message say it waits for
        self._claims: dict[int, Any] = {}  # worker pid -> the mark on its cores (fea.engine.affinity.CoreClaim)
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._stop_grace = STOP_GRACE_SECONDS
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ public
    def start(self) -> None:
        """Start the scheduling thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stopping.clear()
        self._thread = threading.Thread(target=self._loop, name="fea-scheduler", daemon=True)
        self._thread.start()

    def stop(self, grace: float = STOP_GRACE_SECONDS) -> None:
        """Stop scheduling. Running jobs are asked to stop, killed after ``grace`` seconds, and marked interrupted."""
        thread, self._thread = self._thread, None
        if thread is None:
            return
        self._stop_grace = max(0.0, float(grace))
        self._stopping.set()
        self._wake.set()
        thread.join()

    def notify(self) -> None:
        """Wake the scheduler: a job was queued or a cancel was requested."""
        self._wake.set()

    def running(self) -> dict[str, str]:
        """Job id -> lane name of the jobs that have a worker process right now."""
        return {job_id: w.lane.name for job_id, w in list(self._workers.items())}

    def status(self) -> dict[str, Any]:
        """Lanes and what runs in them."""
        workers = list(self._workers.items())
        busy = {w.lane.name: (job_id, w.proc.pid) for job_id, w in workers}
        exclusive = next(({**w.lane.to_dict(), "job": job_id, "pid": w.proc.pid} for job_id, w in workers if w.lane.exclusive), None)
        return {
            "running": self._thread is not None and self._thread.is_alive(),
            "cancel_grace_seconds": self.cancel_grace_seconds,
            "job_time_limit_s": self.time_limit_s,
            "lanes": [
                {**lane.to_dict(), "job": busy.get(lane.name, (None, None))[0], "pid": busy.get(lane.name, (None, None))[1]}
                for lane in self.lanes
            ],
            "exclusive": exclusive,  # the job that holds every lane right now, if any
        }

    def recover(self, *, queued: Literal["requeue", "interrupt"] = "requeue") -> dict[str, list[str]]:
        """Deal with jobs a previous engine process left behind; call before ``start``.

        A job found ``running`` becomes ``interrupted`` (its worker, if it somehow survived, is killed
        first). A job found ``queued`` stays in the queue (``requeue``) or becomes ``interrupted``.
        """
        report: dict[str, list[str]] = {"interrupted": [], "requeued": []}
        for row in self.catalog.running_jobs():
            for pid in (row["pid"], row["worker_pid"]):
                if pid and self._is_our_worker(pid, row["id"]):
                    log.warning("killing worker %d left behind by a previous engine (job %s)", pid, row["id"])
                    _worker.kill_tree(pid)
            self.catalog.add_event(row["id"], "log", "a new engine process found this job running: its worker is gone")
            if self.catalog.finish_job(row["id"], "interrupted", error=_interrupted("the engine stopped while this job was running")):
                report["interrupted"].append(row["id"])
        for job in reversed(self.catalog.list_jobs(state="queued", limit=1_000_000)):
            if queued == "interrupt":
                if self.catalog.finish_job(job.id, "interrupted", error=_interrupted("the engine stopped before this job started")):
                    report["interrupted"].append(job.id)
            else:
                self.catalog.add_event(job.id, "log", "kept in the queue across an engine restart")
                report["requeued"].append(job.id)
        return report

    # ------------------------------------------------------------------ the loop
    def _loop(self) -> None:
        while not self._stopping.is_set():
            try:
                self._reap()
                if self._workers:
                    self._supervise()
                self._dispatch()
            except Exception:  # noqa: BLE001 - the scheduler must outlive any single failure
                log.exception("scheduler tick failed")
                time.sleep(0.2)
            self._wake.wait(TICK_SECONDS if self._workers else IDLE_TICK_SECONDS)
            self._wake.clear()
        try:
            self._shutdown()
        except Exception:  # noqa: BLE001
            log.exception("scheduler shutdown failed")

    def _changed(self) -> None:
        if self._on_change is not None:
            try:
                self._on_change()
            except Exception:  # noqa: BLE001
                log.exception("on_change callback failed")

    def _dispatch(self) -> None:
        kinds = {lane.kind for lane in self.lanes}
        for kind in ("cpu", "gpu"):
            if kind not in kinds:
                self._fail_unroutable(kind)
        if self._exclusive is not None:
            self._tell_queued()
            return  # one job holds every lane
        before = None
        barrier = self.catalog.oldest_queued(exclusive=True)
        self._told_to_wait &= {barrier["id"]} if barrier is not None else set()
        if barrier is not None:
            first = self.catalog.oldest_queued()
            if not EXCLUSIVE_WAITS_ITS_TURN or (first is not None and first["id"] == barrier["id"]):
                self._start_exclusive(barrier)
                self._tell_queued(barrier)
                return  # nothing else starts until it has run
            self._tell_waiting(barrier["id"], "the jobs submitted before it")
            before = barrier["seq"]  # jobs submitted before it keep their turn
        for kind in ("cpu", "gpu"):
            for lane in [lane for lane in self._free if lane.kind == kind]:
                if self.catalog.next_queued(kind, before=before) is None:  # type: ignore[arg-type]
                    break
                job = self.catalog.claim_next(kind, lane.name, before=before)  # type: ignore[arg-type]
                if job is None:
                    break
                self._free.remove(lane)
                self._launch(job, lane)
        self._tell_queued(barrier)

    def _tell_queued(self, barrier: dict[str, Any] | None = None) -> None:
        """Say in the events and the ``message`` of every job left in the queue what it waits for; again only when
        that changes. ``barrier``: the queued job that takes every lane, if there is one."""
        waiting: dict[str, str] = {}
        workers = list(self._workers.items())
        for kind in ("cpu", "gpu"):
            first = True
            for row in self.catalog.queued_jobs(kind):  # type: ignore[arg-type]
                if row["exclusive"]:
                    continue  # ``_tell_waiting`` speaks for a job that takes every lane
                if self._exclusive is not None:
                    text = f"waiting for job {self._exclusive}, which holds every lane until it ends"
                elif barrier is not None and (row["seq"] > barrier["seq"] or not EXCLUSIVE_WAITS_ITS_TURN):
                    text = f"waiting for job {barrier['id']}, which takes every lane and goes first"
                elif first:
                    busy = [f"{w.lane.name} runs job {job_id} ({w.command})" for job_id, w in workers if w.lane.kind == kind]
                    text = f"waiting for a free {kind.upper()} lane" + (": " + ", ".join(busy) if busy else "")
                    first = False
                else:
                    text = f"waiting for a free {kind.upper()} lane: jobs submitted earlier go first"
                waiting[row["id"]] = text
        for job_id, text in waiting.items():
            if self._waiting.get(job_id) != text and self.catalog.say_waiting(job_id, text):
                self._changed()
        self._waiting = waiting

    def _exclusive_lane(self, kind: str) -> LaneSpec:
        """The lane of a job that takes the whole machine: every physical core, no cap, no pinning."""
        import psutil

        threads = psutil.cpu_count(logical=False) or os.cpu_count() or 1
        gpu = next((lane.gpu for lane in self.lanes if lane.kind == "gpu"), None) if kind == "gpu" else None
        return LaneSpec(EXCLUSIVE_LANE_NAME, kind, threads, gpu=gpu, exclusive=True)  # type: ignore[arg-type]

    def _tell_waiting(self, job_id: str, what: str) -> None:
        """Say once, in the job's events, what an exclusive job is waiting for."""
        if job_id not in self._told_to_wait:
            self._told_to_wait.add(job_id)
            self.catalog.add_event(job_id, "log", f"this job takes every lane: it starts when {what} have finished")
            self._changed()

    def _start_exclusive(self, barrier: dict[str, Any]) -> None:
        """Start the exclusive job whose turn it is once nothing else runs; until then, say what it waits for."""
        job_id = barrier["id"]
        if self._workers:
            self._tell_waiting(job_id, f"the {len(self._workers)} running job(s)")
            return
        job = self.catalog.claim_job(job_id, EXCLUSIVE_LANE_NAME)
        if job is None:
            return  # cancelled meanwhile
        self._exclusive = job.id
        self._launch(job, self._exclusive_lane(barrier["lane_kind"]))

    def _release(self, lane: LaneSpec) -> None:
        """A lane is free again."""
        if lane.exclusive:
            self._exclusive = None
        else:
            self._free.append(lane)
            self._free.sort(key=self.lanes.index)

    def _fail_unroutable(self, kind: str) -> None:
        """Fail queued jobs that need a kind of lane this engine does not have."""
        while (job_id := self.catalog.next_queued(kind)) is not None:  # type: ignore[arg-type]
            self.catalog.finish_job(job_id, "failed", error={
                "code": "tool_missing",
                "message": f"this engine has no {kind.upper()} lane, and the job needs one",
                "hint": f"start the engine with a {kind.upper()} lane (see fea.engine.scheduler.default_lanes)",
            })
            self._changed()

    # ------------------------------------------------------------------ starting a worker
    def _worker_env(self, lane: LaneSpec) -> dict[str, str]:
        env = dict(os.environ)
        env.update(_worker.lane_environment(lane.kind, lane.threads, lane.gpu))  # threads, and the card or "none"
        # The worker must be able to import what this process can (the src folder, a test's command module).
        own = tuple(os.path.normcase(os.path.abspath(p)) for p in {sys.prefix, sys.base_prefix})
        extra = [p for p in sys.path if p and os.path.isdir(p) and not os.path.normcase(os.path.abspath(p)).startswith(own)]
        if env.get("PYTHONPATH"):
            extra.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(extra))
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        return env

    @staticmethod
    def _handler_module(command: str) -> str | None:
        """The module that registers a command, so the worker imports just that one."""
        from fea.engine.registry import REGISTRY

        spec = REGISTRY.get(command)
        module = getattr(spec.handler, "__module__", None) if spec is not None else None
        return module if module and module != "__main__" else None

    def _launch(self, job: Any, lane: LaneSpec, *, run: int = 1, began: float | None = None) -> None:
        """Start the worker of a job that was just claimed. Whatever goes wrong, the job ends and its lane comes back.

        Without this a failure between claiming a job and starting its worker left the job ``running`` for ever
        with nobody to run it, and the lane was never free again.
        """
        try:
            self._spawn(job, lane, run, time.monotonic() if began is None else began)
        except Exception as exc:  # noqa: BLE001 - recorded on the job as an incident, with the traceback in the log
            from fea.engine.registry import error_json

            error = error_json(
                exc, what=f"the worker of job {job.id} ({job.command}) could not be started", details={"lane": lane.name},
            )
            try:
                self.catalog.finish_job(job.id, "failed", error=error)
            except Exception:  # noqa: BLE001
                log.exception("could not record that job %s did not start", job.id)
            w = self._workers.get(job.id)
            if w is None:
                self._release(lane)  # no process was started
            else:
                self._kill(w)  # a half-started worker: reaped on the next tick, which frees the lane
            self._changed()

    def _spawn(self, job: Any, lane: LaneSpec, run: int, began: float) -> None:
        workspace = self.catalog.workspace
        run_dir = workspace.run_dir(job.id)
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "worker.log"
        own = self.catalog.runtime(job.id)
        cap = limits.effective(own["memory_limit_bytes"], lane.memory_limit_bytes)
        time_limit = limits.effective(own["time_limit_s"], self.time_limit_s)
        cmd = [
            self.python, "-m", "fea.engine.worker", "--workspace", str(workspace.root), "--job", job.id,
            "--lane", lane.name, "--lane-kind", lane.kind, "--threads", str(lane.threads), "--control-stdin",
        ]
        if lane.gpu is not None:
            cmd += ["--gpu", str(lane.gpu)]
            if lane.kind == "gpu" and self.gpu_warm_up:
                cmd.append("--gpu-warm-up")
            cmd += ["--gpu-run", str(run)]
        memory_job = f"fea-job-{uuid.uuid4().hex}" if cap else None  # the worker asks the job object of this name what it saw
        if cap:
            cmd += ["--memory-limit", str(cap), "--memory-job", memory_job]
        module = self._handler_module(job.command)
        if module:
            cmd += ["--import", module]
        flags = 0
        if _WINDOWS:  # own process group and hidden console: Ctrl+C in the engine's console never reaches a worker
            flags = _CREATE_SUSPENDED | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        log_file = open(log_path, "ab")  # noqa: SIM115 - closed when the worker is reaped
        try:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=log_file, stderr=subprocess.STDOUT, env=self._worker_env(lane),
                creationflags=flags, start_new_session=not _WINDOWS,
            )
        except OSError as exc:
            log_file.close()
            self.catalog.finish_job(job.id, "failed", error={
                "code": "worker_spawn_failed", "message": f"the worker process could not be started: {exc}",
                "details": {"command": cmd[:3]},
            })
            self._release(lane)
            self._changed()
            return
        except BaseException:
            log_file.close()
            raise
        w = _Worker(job.id, lane, proc, log_path, log_file, created=time.time(), command=job.command, began=began, run=run,
                    memory_limit_bytes=cap, memory_job=memory_job)
        self._workers[job.id] = w
        notes: list[str] = []
        try:
            # The pid is recorded while the worker is still suspended and outside any job object: if the engine dies
            # in this moment, the next engine start finds the pid on the job and removes the stranded process.
            self.catalog.set_runtime(job.id, pid=proc.pid)
            w.job_object = self._contain(proc.pid, replace(lane, memory_limit_bytes=cap), notes)
        finally:
            if _WINDOWS:
                self._resume(w)
        w.next_memory_check = time.monotonic() + MEMORY_POLL_SECONDS
        gpu = f", GPU {lane.gpu}" if lane.gpu is not None else ", no GPU"
        if time_limit:
            notes.append(f"time limit {limits.time_text(time_limit)}")
        whole = "; exclusive: every lane is held until this job ends" if lane.exclusive else ""
        self.catalog.add_event(
            job.id, "log", f"lane {lane.name}: {lane.threads} threads{gpu}{whole}; worker pid {proc.pid}; " + "; ".join(notes),
        )
        self._changed()

    def _contain(self, pid: int, lane: LaneSpec, notes: list[str]) -> Any:
        """Put the suspended worker in a Job Object and on its cores; say what was possible."""
        job_object = None
        cap = lane.memory_limit_bytes  # the cap of the job already took the place of the lane's
        cap_text = f"memory cap {cap / _GB:.1f} GB" if cap else "no memory cap"
        reason = ""
        try:
            from fea.engine.winjob import JobObject
        except ImportError:
            JobObject = None  # noqa: N806
            reason = "fea.engine.winjob is not available"
        if JobObject is not None:
            try:
                name = next((w.memory_job for w in self._workers.values() if w.proc.pid == pid), None)
                job_object = JobObject(name, memory_limit_bytes=cap)
                job_object.assign(pid)
                notes.append(f"job object (kill on close, {cap_text})")
            except Exception as exc:  # noqa: BLE001 - run the job anyway, in fallback mode
                reason = f"{type(exc).__name__}: {exc}"
                if job_object is not None:
                    job_object.close()
                    job_object = None
        if job_object is None:
            polled = f"{cap_text} checked every {MEMORY_POLL_SECONDS:g} s" if cap else cap_text
            notes.append(f"no job object ({reason}): process-tree kill through psutil, {polled}")
        if lane.affinity is None:
            notes.append("not pinned to cores")
        else:
            try:
                self._pin(pid, lane, notes)
            except Exception as exc:  # noqa: BLE001 - pinning is an optimisation
                notes.append(f"not pinned to cores ({type(exc).__name__}: {exc})")
        return job_object

    def _pin(self, pid: int, lane: LaneSpec, notes: list[str]) -> None:
        """Pin the worker to cores that no other job on this machine is pinned to: the lane's own, else those of
        another lane of this engine, else none.

        Every engine plans the same lanes, so without the machine-wide mark two engines put their first jobs on
        the same cores while the others idle. The mark is held until the worker is reaped.
        """
        from fea.engine.affinity import apply_lane, claim_cores

        own = lane.affinity
        spare = [o.affinity for o in self.lanes if o.affinity is not None and o is not lane and o.threads >= lane.threads]
        for cores in [own, *spare]:
            claim = claim_cores(cores)
            if claim is None:
                continue
            try:
                apply_lane(pid, cores)
            except BaseException:
                claim.release()
                raise
            self._claims[pid] = claim
            notes.append(
                "pinned to the lane's cores" if cores is own else
                f"pinned to the cores of lane {cores.name}: another job on this machine (a second engine plans the same "
                f"lanes) is pinned to those of {lane.name}"
            )
            return
        notes.append("not pinned to cores: other jobs on this machine (a second engine plans the same lanes) are pinned "
                     "to the cores of every lane")

    @staticmethod
    def _resume(w: _Worker) -> None:
        import psutil

        try:
            psutil.Process(w.proc.pid).resume()
        except psutil.Error as exc:
            log.error("could not resume worker %d: %s", w.proc.pid, exc)
            w.proc.kill()

    # ------------------------------------------------------------------ watching workers
    def _send(self, w: _Worker, word: str) -> None:
        try:
            assert w.proc.stdin is not None
            w.proc.stdin.write(word.encode("ascii") + b"\n")
            w.proc.stdin.flush()
        except (OSError, ValueError):
            pass  # the worker is already gone

    def _worker_pids(self, w: _Worker) -> set[int]:
        """The process Popen started (a launcher in a venv) and the interpreter that runs the command."""
        try:
            worker_pid = self.catalog.runtime(w.job_id)["worker_pid"]
        except Exception:  # noqa: BLE001
            worker_pid = None
        return {p for p in (w.proc.pid, worker_pid) if p}

    def _kill(self, w: _Worker) -> None:
        """Kill the worker's whole process tree."""
        w.killed = True
        if w.job_object is not None:
            try:
                w.job_object.terminate(1, timeout=_worker.KILL_WAIT_SECONDS)
                return
            except Exception:  # noqa: BLE001 - fall back to psutil
                log.exception("could not terminate the job object of job %s", w.job_id)
        _worker.kill_tree(w.proc.pid)
        # The launcher may be gone before the children of its interpreter were listed: look for them by parent.
        _worker.kill_orphans(self._worker_pids(w), w.created)

    def _supervise(self) -> None:
        now = time.monotonic()
        facts = {row["id"]: row for row in self.catalog.running_jobs()}
        for w in list(self._workers.values()):
            fact = facts.get(w.job_id)
            if fact is None:  # the catalog has a final state; the process should exit on its own now
                if w.finished_seen is None:
                    w.finished_seen = now
                elif now - w.finished_seen > LINGER_SECONDS and not w.killed:
                    log.warning("worker %d of job %s did not exit after reporting; killing it", w.proc.pid, w.job_id)
                    self._kill(w)
                continue
            if fact["cancel_requested"] and w.stop_reason is None:
                w.stop_reason, w.stop_sent = "cancel", now
                if fact["handler_started"] is None:
                    self.catalog.add_event(w.job_id, "log", "cancelled before the command started: worker killed")
                    self._kill(w)
                else:
                    self._send(w, "cancel")
            self._check_time(w, fact, now)
            if w.stop_reason in ("cancel", "time") and not w.killed and now - w.stop_sent >= self.cancel_grace_seconds:
                self.catalog.add_event(
                    w.job_id, "log",
                    f"the command did not stop within {self.cancel_grace_seconds:g} s of the {'cancel request' if w.stop_reason == 'cancel' else 'time limit'}: "
                    "process tree killed",
                )
                self._kill(w)
            self._check_memory(w, now)
            self._tell_refused(w)

    def _check_time(self, w: _Worker, fact: dict[str, Any], now: float) -> None:
        """Stop a job that has reached its time limit. The limit is read each time, so ``job.limit`` can still move it."""
        limit = limits.effective(fact["time_limit_s"], self.time_limit_s)
        used = now - w.began
        if limit is None or w.stop_reason is not None or w.killed or used < limit:
            return
        w.stop_reason, w.stop_sent, w.time_limit, w.time_used = "time", now, limit, used
        self.catalog.add_event(w.job_id, "log", f"the job reached its time limit of {limits.time_text(limit)}: asked to stop")
        if fact["handler_started"] is None:
            self._kill(w)  # nothing of the command has run yet
        else:
            self._send(w, f"time_limit {limit} {used}")

    def _check_memory(self, w: _Worker, now: float) -> None:
        """The fallback memory cap: without a Job Object, measure the tree and kill it when it is over."""
        cap = w.memory_limit_bytes
        if cap is None or w.job_object is not None or w.killed or now < w.next_memory_check:
            return
        w.next_memory_check = now + MEMORY_POLL_SECONDS
        used = _tree_rss(w.proc.pid)
        if used > cap:
            w.stop_reason, w.memory_seen = "memory", used
            self.catalog.add_event(
                w.job_id, "log", f"memory use {used / _GB:.2f} GB is over the job's cap of {cap / _GB:.2f} GB: process tree killed"
            )
            self._kill(w)

    def _tell_refused(self, w: _Worker) -> None:
        """Say that a process of the job was refused memory at the job's cap: once in the events, and to the worker each time.

        The worker goes by the time of the last one: a refusal just before the command failed is taken for its reason. Windows posts
        its message for the first refusal only; a later one shows when it takes the job's peak further past the cap, and not otherwise."""
        if w.job_object is None or w.memory_limit_bytes is None or w.killed:
            return
        stats = w.job_object.stats()
        peak = stats["peak_job_memory_bytes"]  # it counts a refused request too
        if stats["memory_limit_hit"] and (not w.memory_told or peak > max(w.memory_told, w.memory_limit_bytes)):
            used = min(peak, w.memory_limit_bytes)
            if not w.memory_told:
                self.catalog.add_event(w.job_id, "log", limits.refused_memory_text(w.memory_limit_bytes, used))
            w.memory_told = max(peak, 1)
            self._send(w, f"memory_limit {used}")

    def _reap(self) -> None:
        """Collect workers that exited: clean up their tree, record a final state if they left none, free the lane."""
        changed = False
        for w in list(self._workers.values()):
            code = w.proc.poll()
            if code is None:
                continue
            died = time.time()
            stats = None
            try:
                if w.job_object is not None:
                    stats = w.job_object.stats()
                    if stats.get("active_processes"):
                        w.job_object.terminate(1, timeout=_worker.KILL_WAIT_SECONDS)
                    w.job_object.close()
                else:
                    _worker.kill_orphans(self._worker_pids(w), w.created, died)
            except Exception:  # noqa: BLE001
                log.exception("clean-up after worker %d failed", w.proc.pid)
            for stream in (w.proc.stdin, w.log_file):
                try:
                    if stream is not None:
                        stream.close()
                except OSError:
                    pass
            self._release_pinning(w)
            if self._run_again(w, code):
                changed = True
                continue
            try:
                self._record_exit(w, code, stats)
            except Exception:  # noqa: BLE001
                log.exception("could not record the exit of job %s", w.job_id)
            del self._workers[w.job_id]
            self._release(w.lane)
            changed = True
        if changed:
            self._changed()

    def _run_again(self, w: _Worker, code: int) -> bool:
        """Give a job whose card was lost its second and last run, in the same lane; False when there is none to give."""
        if code != _worker.EXIT_GPU_LOST or w.run != 1 or w.stop_reason is not None or self._stopping.is_set():
            return False
        try:
            job = self.catalog.get_job(w.job_id)
            if job.done:
                return False
            # as before the first run: a cancel or a time limit that arrives while the new worker starts kills it at once
            self.catalog.set_runtime(w.job_id, handler_started=None, worker_pid=None, pid=None)
        except Exception:  # noqa: BLE001 - the job then ends with what is known
            log.exception("job %s could not be run again", w.job_id)
            return False
        del self._workers[w.job_id]
        self._launch(job, w.lane, run=2, began=w.began)
        return True

    def _release_pinning(self, w: _Worker) -> None:
        """Close the handles ``apply_lane`` kept for a worker that has exited, and free the cores it had marked."""
        claim = self._claims.pop(w.proc.pid, None)
        if claim is not None:
            claim.release()
        if w.lane.affinity is None:
            return
        try:
            from fea.engine.affinity import release_lane

            release_lane(w.proc.pid)
        except Exception:  # noqa: BLE001 - housekeeping
            log.debug("could not release the lane registration of worker %d", w.proc.pid, exc_info=True)

    def _record_exit(self, w: _Worker, code: int, stats: dict[str, Any] | None) -> None:
        """Give a job whose worker left no final state the state that matches how it ended."""
        if self.catalog.get_job(w.job_id).done:
            return
        where = {"lane": w.lane.name, "log": str(w.log_path)}
        refused = bool((stats or {}).get("memory_limit_hit"))
        used = w.memory_seen or min((stats or {}).get("peak_job_memory_bytes") or 0, w.memory_limit_bytes or 0)
        if w.stop_reason == "cancel":
            self.catalog.finish_job(w.job_id, "cancelled")
        elif w.stop_reason == "interrupt":
            self.catalog.finish_job(w.job_id, "interrupted", error=_interrupted("the engine stopped while this job was running"))
        elif w.stop_reason == "time":  # also when a process of it was refused memory before: that did not stop the job
            error = limits.time_error(w.time_limit or 0.0, w.time_used, **where)
            self.catalog.finish_job(w.job_id, "failed", error=limits.with_refused_memory(w.memory_limit_bytes or 0, used, error) if refused else error)
        elif w.stop_reason == "memory" or refused:
            self.catalog.finish_job(w.job_id, "failed", error=limits.memory_error(w.memory_limit_bytes, used, **where))
        elif code == _worker.EXIT_GPU_LOST:  # it could not be run again
            self.catalog.finish_job(w.job_id, "failed", error={
                "code": GPU_LOST, "message": "the GPU stopped answering while the job ran, and the job could not be run again",
                "hint": "submit it again; system.doctor shows the state of the card", "details": where,
            })
        else:
            shown = f"{code} ({code & 0xFFFFFFFF:#010x})" if code < 0 or code > 0xFFFF else str(code)
            details: dict[str, Any] = {"exit_code": code, "lane": w.lane.name, "log": str(w.log_path), "log_tail": _log_tail(w.log_path)}
            if stats is not None:
                details["job_object"] = {k: v for k, v in stats.items() if isinstance(v, (int, float, bool, str, type(None)))}
            self.catalog.finish_job(w.job_id, "failed", error={
                "code": "worker_died",
                "message": f"the worker process exited with code {shown} before it reported a result",
                "hint": f"a crash inside a solver or mesher is the usual cause; see {w.log_path}",
                "details": details,
            })

    @staticmethod
    def _is_our_worker(pid: int, job_id: str) -> bool:
        import psutil

        try:
            return job_id in psutil.Process(pid).cmdline()
        except psutil.Error:
            return False

    # ------------------------------------------------------------------ stopping
    def _shutdown(self) -> None:
        """Engine stop: ask every running job to stop, kill what is left after the grace period, mark them interrupted."""
        if self._workers:
            facts = {row["id"]: row for row in self.catalog.running_jobs()}
            for w in list(self._workers.values()):
                if w.stop_reason is None:
                    w.stop_reason = "interrupt"
                if w.job_id in facts and facts[w.job_id]["handler_started"] is None and not w.killed:
                    self._kill(w)  # nothing of the command has run yet
                else:
                    self._send(w, "interrupt")
        deadline = time.monotonic() + self._stop_grace
        while self._workers and time.monotonic() < deadline:
            self._reap()
            time.sleep(0.01)
        for w in list(self._workers.values()):
            if not w.killed:
                self._kill(w)
        deadline = time.monotonic() + 2 * _worker.KILL_WAIT_SECONDS
        while self._workers and time.monotonic() < deadline:
            self._reap()
            time.sleep(0.01)
        for w in list(self._workers.values()):  # should be unreachable: a process that survived two kills
            log.error("worker %d of job %s could not be killed", w.proc.pid, w.job_id)
