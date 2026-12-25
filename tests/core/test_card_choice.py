"""The card for GPU work when no setting names one, and a machine.toml that starts with a byte-order mark."""

import logging
import sys
import types

import pytest

from fea.core import config
from fea.core.config import project_root, settings


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """``machine(cards, toml, **env)``: the settings of a machine with these cards (True: drives a display)."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    monkeypatch.setenv("FEA_ROOT", str(tmp_path))

    def read(cards=(), toml="", encoding="utf-8", **env):
        def listed():
            if isinstance(cards, Exception):
                raise cards
            return tuple(cards)

        monkeypatch.setattr(config, "_nvml_cards", listed)
        (tmp_path / "machine.toml").write_text(toml, encoding=encoding)
        monkeypatch.delenv("FEA_GPU_DEVICE", raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        project_root.cache_clear()
        settings.cache_clear()
        return settings()

    yield read
    monkeypatch.undo()
    project_root.cache_clear()
    settings.cache_clear()


@pytest.mark.parametrize(("cards", "card"), [
    ([True], 0), ([False], 0),  # one card, with or without a display: it was card 1, which does not exist
    ([True, False], 1),  # two cards, the display on the first: card 1 as always
    ([False, True], 0), ([True, True, False], 2), ([True, False, False], 1),
    ([False, False], 1), ([True, True], 1),  # the displays do not decide: card 1 as always
    ([], 0),
])
def test_with_nothing_configured_the_machine_decides(machine, caplog, cards, card):
    with caplog.at_level(logging.WARNING, logger="fea.core.config"):
        s = machine(cards)
    assert s.gpu_device == card and type(s.gpu_device) is int and not s.gpu_device_set
    assert not caplog.records


def test_a_configured_card_wins_and_no_card_is_asked(machine):
    never = AssertionError("the cards were listed although a setting names the card")
    assert machine(never, "gpu_device = 0").gpu_device == 0
    assert machine(never, "gpu_device = 0", FEA_GPU_DEVICE="3").gpu_device == 3
    assert machine(never, "gpu_device = 'none'").gpu_device is None
    s = machine(never, FEA_GPU_DEVICE="none")
    assert s.gpu_device is None and s.gpu_device_set


def test_cards_that_cannot_be_listed_are_a_warning_that_names_the_card(machine, caplog):
    with caplog.at_level(logging.WARNING, logger="fea.core.config"):
        s = machine(RuntimeError("driver mismatch"))
    assert s.gpu_device == 0 and not s.gpu_device_set
    (said,) = [r.getMessage() for r in caplog.records]
    assert "driver mismatch" in said and "using card 0" in said and "gpu_device" in said and "FEA_GPU_DEVICE" in said


def _fake_nvml(cards, start=None):
    """A pynvml with these cards, in NVML order: (bus, display active, monitor connected or None: not supported)."""

    class NVMLError(Exception):
        pass

    class NVMLError_LibraryNotFound(NVMLError):
        pass

    class NVMLError_DriverNotLoaded(NVMLError):
        pass

    nv = types.SimpleNamespace(
        NVMLError=NVMLError, NVMLError_LibraryNotFound=NVMLError_LibraryNotFound,
        NVMLError_DriverNotLoaded=NVMLError_DriverNotLoaded, open=0)

    def init():
        if start is not None:
            raise getattr(nv, start)(start)
        nv.open += 1

    def shutdown():
        nv.open -= 1

    def mode(i):
        if cards[i][2] is None:
            raise NVMLError("not supported")
        return int(cards[i][2])

    nv.nvmlInit, nv.nvmlShutdown = init, shutdown
    nv.nvmlDeviceGetCount = lambda: len(cards)
    nv.nvmlDeviceGetHandleByIndex = lambda i: i
    nv.nvmlDeviceGetPciInfo = lambda i: types.SimpleNamespace(domain=0, bus=cards[i][0], device=0)
    nv.nvmlDeviceGetDisplayActive = lambda i: int(cards[i][1])
    nv.nvmlDeviceGetDisplayMode = mode
    return nv


@pytest.mark.parametrize(("cards", "displays"), [
    ([(0x23, False, False), (0x01, True, True)], (True, False)),  # NVML order is not bus order here
    ([(0x01, False, True), (0x23, False, None)], (True, False)),  # a monitor that is asleep; a query not supported
    ([], ()),
])
def test_the_cards_are_listed_in_pci_order_with_their_displays(monkeypatch, cards, displays):
    nv = _fake_nvml(cards)
    monkeypatch.setitem(sys.modules, "pynvml", nv)
    assert config._nvml_cards.__wrapped__() == displays and nv.open == 0


def test_no_driver_is_no_card_and_a_broken_driver_is_an_error(monkeypatch):
    for start in ("NVMLError_LibraryNotFound", "NVMLError_DriverNotLoaded"):
        monkeypatch.setitem(sys.modules, "pynvml", _fake_nvml([], start))
        assert config._nvml_cards.__wrapped__() == ()
    nv = _fake_nvml([], "NVMLError")
    monkeypatch.setitem(sys.modules, "pynvml", nv)
    with pytest.raises(nv.NVMLError):
        config._nvml_cards.__wrapped__()


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "win32", reason="Windows GPU discovery")
def test_the_settings_and_the_engine_see_the_same_cards():
    from fea.engine.gpus import list_gpus

    assert config._nvml_cards.__wrapped__() == tuple(g.drives_display for g in list_gpus())


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_machine_toml_may_start_with_a_byte_order_mark(machine, encoding):
    """PowerShell 5.1 saves one, as UTF-8 or UTF-16; the engine stopped with "Invalid statement"."""
    s = machine([True, False], "gpu_device = 0\ncpu_threads = 8\n", encoding=encoding)
    assert (s.gpu_device, s.gpu_device_set, s.cpu_threads) == (0, True, 8)
