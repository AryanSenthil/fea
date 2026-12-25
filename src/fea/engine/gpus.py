"""NVIDIA GPUs on this machine through NVML: which cards exist, which drive a display, what runs on them.

``GpuInfo.index`` is the card's position in PCI bus order, which is the CUDA device index once
``CUDA_DEVICE_ORDER=PCI_BUS_ID`` is set and ``CUDA_VISIBLE_DEVICES`` is not. The engine sets the first and
leaves the second alone, because masking would renumber the cards. A worker is told its card by
``FEA_GPU_DEVICE=<index>`` (``none`` in a CPU lane), which ``fea.core.gpu`` obeys; the driver does not enforce
it, so code that opens a card without ``fea.core.gpu`` is not held to it.

A card that drives the display runs under the Windows display driver's timeout detection (TDR): a
kernel that keeps the GPU busy longer than ``tdr_delay()`` seconds gets the driver reset. On a machine
whose only GPU drives the display, long solver kernels must be split or the solve moved to the CPU.
"""

from __future__ import annotations

import ctypes
import logging
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any

from fea.core.config import apply_runtime_env
from fea.core.errors import InputError, NotSupportedError, ToolMissingError

log = logging.getLogger(__name__)

#: Windows uses this TDR timeout (seconds) when the registry does not set ``TdrDelay``.
TDR_DEFAULT_DELAY_S = 2
#: ``TdrLevel`` value that turns timeout detection off.
TDR_LEVEL_OFF = 0
_TDR_KEY = r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers"
_CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT = 17
_DRIVER_MODELS = {0: "WDDM", 1: "TCC", 2: "MCDM"}


@dataclass(frozen=True)
class GpuInfo:
    """One NVIDIA GPU as NVML (and, for the kernel timeout, the CUDA driver) sees it."""

    index: int  # position in PCI bus order = CUDA index with CUDA_DEVICE_ORDER=PCI_BUS_ID
    nvml_index: int
    name: str
    pci_bus_id: str  # as nvidia-smi prints it, e.g. "00000000:23:00.0"
    uuid: str
    memory_total_bytes: int
    memory_used_bytes: int  # excludes memory the driver reserves (nvidia-smi's "used")
    memory_reserved_bytes: int
    driver_version: str
    drives_display: bool  # a display is active on it, or a monitor is connected
    display_active: bool
    driver_model: str | None  # "WDDM", "TCC" or "MCDM"
    compute_capability: tuple[int, int]
    temperature_c: int | None
    utilization_gpu_percent: int | None
    utilization_memory_percent: int | None
    kernel_timeout: bool | None  # CUDA reports a run-time limit on kernels (TDR applies); None if unknown

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["compute_capability"] = f"{self.compute_capability[0]}.{self.compute_capability[1]}"
        return out


def _require_windows() -> None:
    if sys.platform != "win32":
        raise NotSupportedError(
            f"GPU discovery is implemented for Windows only; this is {sys.platform}",
            hint="the engine targets Windows workstations",
        )


@contextmanager
def _nvml() -> Iterator[Any]:
    """Initialise NVML for the duration of a call (NVML counts init/shutdown pairs)."""
    import pynvml

    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError as exc:
        raise ToolMissingError(f"NVML could not start: {exc}", hint="install or repair the NVIDIA driver") from exc
    try:
        yield pynvml
    finally:
        pynvml.nvmlShutdown()


def _bus_key(bus_id: str) -> tuple[int, int, int, int]:
    """(domain, bus, device, function) from "00000000:23:00.0" or "0000:23:00.0"."""
    domain, bus, rest = bus_id.strip().lower().split(":")
    device, function = rest.split(".")
    return int(domain, 16), int(bus, 16), int(device, 16), int(function, 16)


def _text(value: bytes | str) -> str:
    return value.decode() if isinstance(value, bytes) else value


def _try(fn, *args):
    import pynvml

    try:
        return fn(*args)
    except pynvml.NVMLError:
        return None


def _cuda_kernel_timeouts() -> dict[tuple[int, int, int, int], bool]:
    """Kernel run-time limit per PCI bus id from the CUDA driver (no context is created)."""
    try:
        cuda = ctypes.WinDLL("nvcuda")
    except OSError:
        return {}
    cuda.cuInit.argtypes = [ctypes.c_uint]
    cuda.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    cuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cuda.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    cuda.cuDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    for fn in (cuda.cuInit, cuda.cuDeviceGetCount, cuda.cuDeviceGet, cuda.cuDeviceGetAttribute, cuda.cuDeviceGetPCIBusId):
        fn.restype = ctypes.c_int
    if cuda.cuInit(0) != 0:
        return {}
    count = ctypes.c_int()
    if cuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
        return {}
    out = {}
    for i in range(count.value):
        dev, flag = ctypes.c_int(), ctypes.c_int()
        bus = ctypes.create_string_buffer(32)
        if cuda.cuDeviceGet(ctypes.byref(dev), i) or cuda.cuDeviceGetPCIBusId(bus, 32, dev):
            continue
        if cuda.cuDeviceGetAttribute(ctypes.byref(flag), _CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT, dev) == 0:
            out[_bus_key(bus.value.decode())] = bool(flag.value)
    return out


def list_gpus() -> list[GpuInfo]:
    """Every NVIDIA GPU, in PCI bus order; an empty list when there is no NVIDIA driver.

    Applies the engine's runtime environment first: the kernel-timeout query starts the CUDA driver, which fixes
    the device order for the rest of the process.
    """
    _require_windows()
    apply_runtime_env()
    import pynvml

    try:
        pynvml.nvmlInit()
    except (pynvml.NVMLError_LibraryNotFound, pynvml.NVMLError_DriverNotLoaded) as exc:
        log.info("no NVIDIA driver: %s", exc)
        return []
    except pynvml.NVMLError as exc:
        raise ToolMissingError(f"NVML could not start: {exc}", hint="install or repair the NVIDIA driver") from exc
    nv = pynvml
    try:
        driver = _text(nv.nvmlSystemGetDriverVersion())
        rows = []
        for i in range(nv.nvmlDeviceGetCount()):
            h = nv.nvmlDeviceGetHandleByIndex(i)
            bus = _text(nv.nvmlDeviceGetPciInfo(h).busId)
            mem = nv.nvmlDeviceGetMemoryInfo(h, nv.nvmlMemory_v2)
            active = bool(_try(nv.nvmlDeviceGetDisplayActive, h))
            connected = bool(_try(nv.nvmlDeviceGetDisplayMode, h))
            model = _try(nv.nvmlDeviceGetDriverModel, h)
            util = _try(nv.nvmlDeviceGetUtilizationRates, h)
            rows.append(
                dict(
                    nvml_index=i,
                    name=_text(nv.nvmlDeviceGetName(h)),
                    pci_bus_id=bus,
                    uuid=_text(nv.nvmlDeviceGetUUID(h)),
                    memory_total_bytes=int(mem.total),
                    memory_used_bytes=int(mem.used),
                    memory_reserved_bytes=int(mem.reserved),
                    driver_version=driver,
                    drives_display=active or connected,
                    display_active=active,
                    driver_model=_DRIVER_MODELS.get(model[0]) if model else None,
                    compute_capability=tuple(nv.nvmlDeviceGetCudaComputeCapability(h)),
                    temperature_c=_try(nv.nvmlDeviceGetTemperatureV, h, nv.NVML_TEMPERATURE_GPU),
                    utilization_gpu_percent=util.gpu if util else None,
                    utilization_memory_percent=util.memory if util else None,
                )
            )
    finally:
        pynvml.nvmlShutdown()
    timeouts = _cuda_kernel_timeouts()
    rows.sort(key=lambda r: _bus_key(r["pci_bus_id"]))
    return [GpuInfo(index=k, kernel_timeout=timeouts.get(_bus_key(r["pci_bus_id"])), **r) for k, r in enumerate(rows)]


def compute_gpus(*, include_display: bool = False) -> list[GpuInfo]:
    """GPUs for solver work: cards without a display; the display cards only if there is nothing else.

    With ``include_display=True`` every card is returned, display-free ones first.
    """
    gpus = list_gpus()
    free = [g for g in gpus if not g.drives_display]
    shared = [g for g in gpus if g.drives_display]
    if include_display:
        return free + shared
    if not free and shared:
        log.info("every GPU drives a display; compute shares the display card (TDR applies)")
    return free or shared


def gpu_processes(index: int) -> list[dict[str, Any]]:
    """Processes that hold a context on the GPU at ``index`` (PCI order): pid, name, kinds, memory if known.

    Under WDDM the driver does not report per-process memory, so ``used_memory_bytes`` is usually None.
    """
    _require_windows()
    gpus = list_gpus()
    if not 0 <= index < len(gpus):
        raise InputError(f"no GPU with index {index}; this machine has {len(gpus)}", details={"index": index})
    import psutil

    with _nvml() as nv:
        h = nv.nvmlDeviceGetHandleByIndex(gpus[index].nvml_index)
        procs: dict[int, dict[str, Any]] = {}
        for kind, fn in (("compute", nv.nvmlDeviceGetComputeRunningProcesses), ("graphics", nv.nvmlDeviceGetGraphicsRunningProcesses)):
            for p in _try(fn, h) or []:
                row = procs.setdefault(int(p.pid), {"pid": int(p.pid), "kinds": [], "used_memory_bytes": None})
                row["kinds"].append(kind)
                if p.usedGpuMemory is not None:
                    row["used_memory_bytes"] = int(p.usedGpuMemory)
    for row in procs.values():
        try:
            row["name"] = psutil.Process(row["pid"]).name()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            row["name"] = None
    return sorted(procs.values(), key=lambda r: r["pid"])


def cards_in_use(pids: Iterable[int]) -> list[int]:
    """The cards (PCI order) on which any of these processes computes, as NVML lists them; empty when it lists none.

    Asks NVML alone and only about computing: a process that draws a picture on the display card is not meant. NVML can be
    slow to list a new process, so an empty answer proves nothing.
    """
    _require_windows()
    wanted = set(pids)
    cards = []
    with _nvml() as nv:
        for i in range(nv.nvmlDeviceGetCount()):
            h = nv.nvmlDeviceGetHandleByIndex(i)
            running = {int(p.pid) for p in _try(nv.nvmlDeviceGetComputeRunningProcesses, h) or []}
            cards.append((_bus_key(_text(nv.nvmlDeviceGetPciInfo(h).busId)), bool(running & wanted)))
    return [index for index, (_, used) in enumerate(sorted(cards)) if used]


def tdr_settings() -> dict[str, int | None]:
    """The raw TDR values under HKLM\\...\\GraphicsDrivers (None when a value is not set); read-only."""
    _require_windows()
    import winreg

    out: dict[str, int | None] = {}
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _TDR_KEY, 0, winreg.KEY_READ) as key:
        for name in ("TdrLevel", "TdrDelay", "TdrDdiDelay", "TdrLimitTime", "TdrLimitCount"):
            try:
                value, _kind = winreg.QueryValueEx(key, name)
                out[name] = int(value)
            except FileNotFoundError:
                out[name] = None
    return out


def tdr_delay() -> int | None:
    """Seconds a GPU may stay busy before Windows resets the display driver; None when detection is off.

    ``TdrDelay`` from the registry, or Windows' default of 2 s when it is not set; None when
    ``TdrLevel`` is 0 (no timeout: a runaway kernel then hangs the display instead of being reset).
    """
    values = tdr_settings()
    if values["TdrLevel"] == TDR_LEVEL_OFF:
        return None
    return values["TdrDelay"] if values["TdrDelay"] is not None else TDR_DEFAULT_DELAY_S
