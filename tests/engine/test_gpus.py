"""GPU discovery against nvidia-smi and the CUDA driver; TDR registry read; GPU process listing."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows GPU discovery")

if sys.platform == "win32":
    from fea.core.errors import InputError, NotSupportedError
    from fea.engine import gpus

PY = sys.executable


def _smi() -> list[dict[str, str]]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        pytest.skip("nvidia-smi not found")
    fields = "index,name,pci.bus_id,display_active,memory.total,driver_version,compute_cap"
    out = subprocess.run([exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60)
    rows = [[c.strip() for c in line.split(",")] for line in out.stdout.strip().splitlines() if line.strip()]
    return [dict(zip(fields.split(","), r, strict=True)) for r in rows]


@pytest.mark.gpu
def test_list_gpus_matches_nvidia_smi():
    smi = _smi()
    found = gpus.list_gpus()
    assert len(found) == len(smi)
    by_bus = {r["pci.bus_id"].lower(): r for r in smi}
    for g in found:
        r = by_bus[g.pci_bus_id.lower()]
        assert g.name == r["name"]
        assert g.driver_version == r["driver_version"]
        assert f"{g.compute_capability[0]}.{g.compute_capability[1]}" == r["compute_cap"]
        assert g.display_active == (r["display_active"] == "Enabled")
        assert g.memory_total_bytes == int(r["memory.total"]) * 2**20
        assert 0 <= g.memory_used_bytes <= g.memory_total_bytes
        assert g.temperature_c is None or 0 < g.temperature_c < 110
    assert [g.index for g in found] == list(range(len(found)))
    keys = [gpus._bus_key(g.pci_bus_id) for g in found]
    assert keys == sorted(keys)  # index is PCI bus order


@pytest.mark.gpu
def test_machine_a_has_two_a6000_and_display_on_bus_01():
    found = gpus.list_gpus()
    if not (len(found) == 2 and all("A6000" in g.name for g in found)):
        pytest.skip("not machine A")
    assert [g.drives_display for g in found] == [True, False]
    assert found[0].pci_bus_id == "00000000:01:00.0" and found[1].pci_bus_id == "00000000:23:00.0"
    assert all(g.compute_capability == (8, 6) and g.memory_total_bytes > 47 * 2**30 for g in found)
    assert [g.index for g in gpus.compute_gpus()] == [1]


@pytest.mark.gpu
def test_a_machine_with_one_card_that_drives_the_display_computes_on_it():
    """The other kind of machine this engine runs on; the test above skips there."""
    found = gpus.list_gpus()
    if len(found) != 1 or not found[0].drives_display:
        pytest.skip("not a machine with one card that also drives the display")
    assert [g.index for g in gpus.compute_gpus()] == [0] == [g.index for g in gpus.compute_gpus(include_display=True)]
    if gpus.tdr_delay() is not None and found[0].driver_model == "WDDM":
        assert found[0].kernel_timeout is not False  # long kernels can be stopped by Windows, and the engine says so


@pytest.mark.gpu
def test_index_is_the_cuda_device_index_in_pci_order():
    """With CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA device i is the card list_gpus calls index i."""
    code = (
        "import ctypes\n"
        "cu = ctypes.WinDLL('nvcuda')\n"
        "assert cu.cuInit(0) == 0\n"
        "n = ctypes.c_int(); cu.cuDeviceGetCount(ctypes.byref(n))\n"
        "for i in range(n.value):\n"
        "    d = ctypes.c_int(); cu.cuDeviceGet(ctypes.byref(d), i)\n"
        "    b = ctypes.create_string_buffer(32); cu.cuDeviceGetPCIBusId(b, 32, d)\n"
        "    print(b.value.decode())\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    out = subprocess.run([PY, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stderr
    cuda_order = [gpus._bus_key(line) for line in out.stdout.split()]
    assert cuda_order == [gpus._bus_key(g.pci_bus_id) for g in gpus.list_gpus()]


@pytest.mark.gpu
def test_compute_gpus_prefers_cards_without_a_display(monkeypatch):
    found = gpus.list_gpus()
    # One reading for every call: the memory in use, the load and the temperature move between two of them.
    monkeypatch.setattr(gpus, "list_gpus", lambda: list(found))
    chosen = gpus.compute_gpus()
    if any(not g.drives_display for g in found):
        assert chosen and all(not g.drives_display for g in chosen)
    else:
        assert chosen == found  # only display cards: they are shared
    every = gpus.compute_gpus(include_display=True)
    assert sorted(g.index for g in every) == [g.index for g in found]
    assert [g.drives_display for g in every] == sorted(g.drives_display for g in every)


CARD = gpus.GpuInfo(
    index=0, nvml_index=0, name="Card", pci_bus_id="00000000:01:00.0", uuid="GPU-0", memory_total_bytes=48 * 2**30,
    memory_used_bytes=0, memory_reserved_bytes=0, driver_version="597.06", drives_display=False, display_active=False,
    driver_model="WDDM", compute_capability=(8, 6), temperature_c=40, utilization_gpu_percent=0,
    utilization_memory_percent=0, kernel_timeout=False,
) if sys.platform == "win32" else None


@pytest.mark.parametrize(("displays", "chosen", "every"), [
    ([], [], []), ([True], [0], [0]), ([False], [0], [0]), ([True, False], [1], [1, 0]), ([False, True], [0], [0, 1]),
    ([True, True], [0, 1], [0, 1]), ([True, False, False], [1, 2], [1, 2, 0])])
def test_compute_gpus_on_other_machines(monkeypatch, displays, chosen, every):
    """The same rule on cards this machine does not have; no card is asked."""
    cards = [replace(CARD, index=i, drives_display=d) for i, d in enumerate(displays)]
    monkeypatch.setattr(gpus, "list_gpus", lambda: list(cards))
    assert [g.index for g in gpus.compute_gpus()] == chosen
    assert [g.index for g in gpus.compute_gpus(include_display=True)] == every


def _stand_in_nvml(monkeypatch, cards):
    """NVML with other cards: ``cards`` in NVML's order, each ``(PCI bus, display active, monitor connected, pids that compute)``."""
    import pynvml

    def ask(value):
        if value is None:
            raise pynvml.NVMLError(pynvml.NVML_ERROR_NOT_SUPPORTED)
        return value

    monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlShutdown", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetCount", lambda: len(cards))
    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByIndex", lambda i: cards[i])
    monkeypatch.setattr(pynvml, "nvmlDeviceGetPciInfo",
                        lambda card: SimpleNamespace(domain=0, bus=card[0], device=0, busId=f"00000000:{card[0]:02X}:00.0"))
    monkeypatch.setattr(pynvml, "nvmlDeviceGetDisplayActive", lambda card: ask(card[1]))
    monkeypatch.setattr(pynvml, "nvmlDeviceGetDisplayMode", lambda card: ask(card[2]))
    monkeypatch.setattr(pynvml, "nvmlDeviceGetComputeRunningProcesses",
                        lambda card: [SimpleNamespace(pid=pid, usedGpuMemory=None) for pid in ask(card[3])])


def test_the_cards_of_some_processes_come_in_pci_order(monkeypatch):
    _stand_in_nvml(monkeypatch, [(0x41, 0, 0, [7]), (0x01, 1, 1, [8, 9]), (0x23, 0, 0, None)])
    assert gpus.cards_in_use([7]) == [2] and gpus.cards_in_use([9, 1]) == [0] and gpus.cards_in_use([7, 8]) == [0, 2]
    assert gpus.cards_in_use([5]) == [] == gpus.cards_in_use([])


def test_the_lanes_fall_back_to_the_same_numbers_and_the_same_display_rule(monkeypatch):
    """The scheduler's own reading of NVML, used when this module fails, gave NVML's numbers and missed a connected monitor."""
    from fea.engine import scheduler

    _stand_in_nvml(monkeypatch, [(0x41, 0, 0, []), (0x01, 0, 1, []), (0x23, None, None, [])])
    assert scheduler._nvml_cards() == [(0, True), (1, False), (2, False)]
    monkeypatch.setattr(gpus, "compute_gpus", lambda: 1 / 0)
    assert scheduler._compute_gpu_indices() == [1, 2]


@pytest.mark.gpu
def test_gpu_processes_sees_a_worker_on_its_card():
    target = gpus.compute_gpus()[0].index
    code = (
        "from fea.core.config import apply_runtime_env\n"
        "apply_runtime_env()\n"
        "import cupy, sys\n"
        "x = cupy.zeros(8 << 20, dtype=cupy.uint8)\n"  # 8 MiB
        "cupy.cuda.Device().synchronize()\n"
        "print('ready', flush=True)\n"
        "sys.stdin.readline()\n"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(target), "PYTHONPATH": os.path.join(os.path.dirname(__file__), "..", "..", "src")}
    proc = subprocess.Popen([PY, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    try:
        assert proc.stdout.readline().strip() == "ready"
        import psutil

        family = {proc.pid} | {c.pid for c in psutil.Process(proc.pid).children(recursive=True)}
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            listed = {r["pid"] for r in gpus.gpu_processes(target)}
            if listed & family:
                break
            time.sleep(0.2)
        assert listed & family, f"worker {family} not listed on GPU {target}: {sorted(listed)}"
        others = [g.index for g in gpus.list_gpus() if g.index != target]
        for i in others:
            assert not {r["pid"] for r in gpus.gpu_processes(i)} & family
    finally:
        proc.stdin.write("\n")
        proc.stdin.close()
        proc.wait(timeout=60)
        proc.stdout.close()


def test_gpu_processes_rejects_a_bad_index():
    if not gpus.list_gpus():
        pytest.skip("no NVIDIA GPU")
    with pytest.raises(InputError):
        gpus.gpu_processes(99)


def test_tdr_values_are_read_and_interpreted():
    raw = gpus.tdr_settings()
    assert set(raw) == {"TdrLevel", "TdrDelay", "TdrDdiDelay", "TdrLimitTime", "TdrLimitCount"}
    delay = gpus.tdr_delay()
    if raw["TdrLevel"] == gpus.TDR_LEVEL_OFF:
        assert delay is None
    else:
        assert delay == (raw["TdrDelay"] if raw["TdrDelay"] is not None else gpus.TDR_DEFAULT_DELAY_S)


@pytest.mark.gpu
def test_kernel_timeout_agrees_with_tdr():
    """CUDA's kernel run-time limit is off on every card when TDR detection is off."""
    found = gpus.list_gpus()
    if gpus.tdr_delay() is None:
        assert all(g.kernel_timeout is False for g in found)
    else:
        assert any(g.kernel_timeout for g in found if g.drives_display)


def test_non_windows_raises_not_supported(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    for call in (gpus.list_gpus, gpus.compute_gpus, lambda: gpus.gpu_processes(0), gpus.tdr_delay, gpus.tdr_settings):
        with pytest.raises(NotSupportedError):
            call()
