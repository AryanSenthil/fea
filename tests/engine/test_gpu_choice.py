"""Which card the engine's jobs use: what the settings ask for, what is refused, and what ``system.settings`` says about it."""

from __future__ import annotations

import types

import pytest

import fea.commands.system  # noqa: F401  (registers system.settings)
from fea.core.config import project_root, settings
from fea.core.errors import InputError
from fea.engine import doctor
from fea.engine import scheduler as sched
from fea.engine.registry import LocalContext, call
from fea.engine.scheduler import default_lanes, make_lanes
from fea.engine.service import EngineService

GPU_VARIABLES = ("FEA_GPU_DEVICE", "FEA_GPU_LANES", "FEA_CPU_LANES", "FEA_LANE_THREADS", "FEA_LANE_MEMORY_GB")
DISPLAY_AND_COMPUTE = [(0, True), (1, False)]


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """A machine of the test's own: its cards, its machine.toml and its FEA_ variables."""

    def setup(cards=DISPLAY_AND_COMPUTE, toml="", **env):
        (tmp_path / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
        (tmp_path / "machine.toml").write_text(toml, encoding="utf-8")
        for name in GPU_VARIABLES:
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setenv("FEA_ROOT", str(tmp_path))
        monkeypatch.setattr(sched, "_nvml_cards", lambda: list(cards))
        monkeypatch.setattr(sched, "_compute_gpu_indices", lambda: [i for i, display in cards if not display] or [i for i, _ in cards])
        monkeypatch.setattr("fea.core.config._nvml_cards", lambda: tuple(display for _, display in cards))
        project_root.cache_clear()
        settings.cache_clear()

    yield setup
    monkeypatch.undo()
    project_root.cache_clear()
    settings.cache_clear()


def job_cards() -> list[int]:
    return [lane.gpu for lane in default_lanes() if lane.kind == "gpu"]


@pytest.mark.parametrize(("toml", "env", "cards"), [
    ("", {}, [1]),  # nothing set: the card without a display
    ("", {"FEA_GPU_DEVICE": "0"}, [0]),  # once ignored: the jobs went to card 1
    ("gpu_device = 0", {}, [0]),
    ("gpu_device = 0", {"FEA_GPU_DEVICE": "1"}, [1]),
    ("gpu_device = 0", {"FEA_GPU_LANES": "1"}, [1]),  # gpu_lanes says more, so it decides
    ("gpu_lanes = [0, 1]", {"FEA_GPU_DEVICE": "1"}, [0, 1]),
    ("gpu_device = 'none'", {}, []),
    ("gpu_device = 'none'", {"FEA_GPU_LANES": "1"}, [1]),
    ("gpu_device = ''", {}, [1]),  # empty is not set
    ("gpu_lanes = []", {"FEA_GPU_DEVICE": "0"}, []),
])
def test_the_settings_choose_the_card_of_the_jobs(machine, toml, env, cards):
    machine(toml=toml, **env)
    assert job_cards() == cards


def test_settings_know_whether_the_card_was_asked_for(machine):
    machine()
    assert settings().gpu_device == 1 and not settings().gpu_device_set  # the default is no request
    for toml, env in (("gpu_device = 1", {}), ("", {"FEA_GPU_DEVICE": "1"}), ("gpu_device = 0", {}), ("", {"FEA_GPU_DEVICE": "none"})):
        machine(toml=toml, **env)
        assert settings().gpu_device_set, (toml, env)


@pytest.mark.parametrize(("env", "setting", "cards", "words"), [
    ({"FEA_GPU_DEVICE": "7"}, "gpu_device", DISPLAY_AND_COMPUTE, ("GPU 7", "card 0 (drives a display), card 1")),
    ({"FEA_GPU_LANES": "0,3"}, "gpu_lanes", DISPLAY_AND_COMPUTE, ("GPU 3", "card 0 (drives a display), card 1")),
    ({"FEA_GPU_DEVICE": "-1"}, "gpu_device", DISPLAY_AND_COMPUTE, ("GPU -1",)),
    ({"FEA_GPU_LANES": "0"}, "gpu_lanes", [], ("GPU 0", "no NVIDIA card")),
])
def test_an_engine_does_not_start_with_a_card_that_does_not_exist(machine, workspace, env, setting, cards, words):
    machine(cards, **env)
    with pytest.raises(InputError) as e:
        EngineService(workspace)
    assert e.value.message.startswith(setting) and all(w in e.value.message for w in words), e.value.message
    assert f"FEA_{setting.upper()}" in e.value.hint and "machine.toml" in e.value.hint and "none" in e.value.hint


def test_a_card_named_twice_is_refused(machine):
    machine(FEA_GPU_LANES="1,1")
    with pytest.raises(InputError, match="twice"):
        default_lanes()


def test_the_default_card_number_stops_no_engine(machine):
    """Nobody set gpu_device: it is the card the machine has, and a machine without a card still starts."""
    machine([(0, True)])
    assert job_cards() == [0] and settings().gpu_device == 0 and not settings().gpu_device_set
    machine([])
    assert job_cards() == [] and settings().gpu_device == 0  # a number: "none" would be the owner's switch


# ------------------------------------------------------------------------------- system.settings
def _told(workspace, *, lanes="settings"):
    if lanes == "settings":
        lanes = tuple(default_lanes())
    out = call("system.settings", {}, LocalContext(workspace, lanes=lanes))
    assert type(out).model_validate_json(out.model_dump_json()) == out
    return out


def test_settings_say_which_cards_the_jobs_use(machine, workspace):
    machine()
    out = _told(workspace)
    assert (out.gpu_device, out.gpu_lanes, out.job_gpus) == (1, None, [1]) and "drive no display" in out.job_gpus_from and not out.notes
    assert [lane.gpu for lane in out.lanes if lane.kind == "gpu"] == [1] and out.sources["gpu_lanes"] == "default"

    machine(FEA_GPU_DEVICE="0")
    out = _told(workspace)
    assert out.job_gpus == [0] and out.job_gpus_from == "gpu_device (environment FEA_GPU_DEVICE)" and not out.notes

    machine(toml="gpu_device = 0", FEA_GPU_LANES="1")
    out = _told(workspace)
    assert (out.gpu_device, out.gpu_lanes, out.job_gpus) == (0, [1], [1]) and out.job_gpus_from == "gpu_lanes (environment FEA_GPU_LANES)"
    assert any("gpu_device (machine.toml) does not choose the card of the jobs" in n and "card 1" in n for n in out.notes)

    machine(FEA_GPU_DEVICE="none")
    out = _told(workspace)
    assert out.job_gpus == [] and out.gpu_device is None and not [lane for lane in out.lanes if lane.kind == "gpu"]


def test_settings_claim_no_card_that_is_not_used(machine, workspace):
    machine([(0, True)])  # one card and nothing set: gpu_device was 1 here, a card the machine does not have
    out = _told(workspace)
    assert out.gpu_device == 0 and out.sources["gpu_device"] == "chosen by the engine" and out.job_gpus == [0] and not out.notes
    machine([(0, True)], FEA_GPU_DEVICE="1")  # asked for, and not there
    out = _told(workspace, lanes=None)
    assert out.job_gpus == [0] and any("gpu_device is 1" in n and "does not have" in n for n in out.notes)
    machine()
    out = _told(workspace, lanes=tuple(make_lanes(1, 2, [0], pin=False)))  # an engine given its lanes by a script
    assert out.job_gpus == [0] and "started with" in out.job_gpus_from


def test_settings_of_a_run_without_an_engine(machine, workspace):
    """``--local``: a job runs in this process on gpu_device; lanes have no meaning, and that is said."""
    machine(toml="cpu_lanes = 2", FEA_GPU_DEVICE="0", FEA_GPU_LANES="1")
    out = _told(workspace, lanes=None)
    assert out.lanes is None and out.job_gpus == [0] and "gpu_device" in out.job_gpus_from
    assert any(n.startswith("gpu_lanes (environment FEA_GPU_LANES) has no effect here") for n in out.notes)
    assert any(n.startswith("cpu_lanes (machine.toml) has no effect here") for n in out.notes)
    machine(FEA_GPU_DEVICE="7")
    out = _told(workspace, lanes=None)
    assert out.job_gpus == [0] and any("gpu_device is 7" in n for n in out.notes)


def test_zero_in_machine_toml_is_a_value(machine, workspace):
    machine(toml="gpu_device = 0\nlane_memory_gb = 0\nworkspace = ''")
    out = _told(workspace)
    assert out.gpu_device == 0 and out.sources["gpu_device"] == "machine.toml" and out.sources["lane_memory_gb"] == "machine.toml"
    assert [n for n in out.notes if "ignored" in n] == ["machine.toml sets workspace = '', which is ignored because it is empty"]


def test_settings_say_what_a_running_engine_does_not_use(machine, workspace, tmp_path):
    machine(toml="gpu_device = 1")
    lanes = tuple(default_lanes())
    (tmp_path / "machine.toml").write_text("gpu_device = 0\ngpu_lane = 1\n[doctor]\ngpu_count = 2\n", encoding="utf-8")
    out = _told(workspace, lanes=lanes)
    assert out.gpu_device == 1 and out.job_gpus == [1]
    assert any("gpu_device = 0" in n and "started with 1" in n and "restart" in n for n in out.notes)
    assert any("gpu_lane," in n and "no effect" in n for n in out.notes) and not any("doctor" in n for n in out.notes)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_settings_name_the_source_of_a_file_with_a_byte_order_mark(machine, workspace, tmp_path, encoding):
    """The values were right, and the command said that the file could not be read and called each of them a default."""
    machine()
    (tmp_path / "machine.toml").write_text("gpu_device = 0\ncpu_threads = 8\n", encoding=encoding)
    settings.cache_clear()
    out = _told(workspace)
    assert (out.gpu_device, out.cpu_threads) == (0, 8) and out.sources["gpu_device"] == out.sources["cpu_threads"] == "machine.toml"
    assert out.job_gpus_from == "gpu_device (machine.toml)" and not out.notes


def test_settings_without_a_file(machine, workspace, tmp_path):
    machine()
    (tmp_path / "machine.toml").unlink()
    settings.cache_clear()
    out = _told(workspace)
    assert out.machine_toml is None and out.sources["cpu_threads"] == "default" and out.sources["gpu_device"] == "chosen by the engine" and not out.notes


def test_settings_answer_when_the_file_was_broken_after_the_start(machine, workspace, tmp_path):
    machine(toml="gpu_device = 1")
    lanes = tuple(default_lanes())
    (tmp_path / "machine.toml").write_text("gpu_device = \n", encoding="utf-8")
    out = _told(workspace, lanes=lanes)
    assert out.gpu_device == 1 and out.sources["gpu_device"] == "given when the engine was started"
    assert any(n.startswith("machine.toml could not be read") for n in out.notes) and any("the next start will fail" in n for n in out.notes)
    (tmp_path / "machine.toml").write_text("cpu_threads = 'many'\n", encoding="utf-8")  # a value that cannot be used: the command ended with an error
    assert any("the next start will fail" in n and "'many'" in n for n in _told(workspace, lanes=lanes).notes)


def test_settings_say_that_the_engine_chose_the_card(machine, workspace):
    machine([(0, False), (1, False)])  # two cards for the jobs, and card 1 for the engine's own process
    out = _told(workspace)
    assert out.job_gpus == [0, 1] and out.gpu_device == 1 and out.sources["gpu_device"] == "chosen by the engine"
    note, = out.notes
    assert note.startswith("gpu_device 1 was chosen by the engine") and "jobs use card 0, card 1" in note and "default" not in note
    machine([(0, False), (1, False)])
    assert _told(workspace, lanes=None).job_gpus_from == "gpu_device (chosen by the engine)"


def test_the_engine_tells_its_commands_its_lanes(machine, workspace):
    machine(FEA_GPU_DEVICE="0")
    with EngineService(workspace) as engine:
        out = engine.call("system.settings", {})
    assert out.job_gpus == [0] and [lane.name for lane in out.lanes if lane.kind == "gpu"] == ["gpu-0"]


# ------------------------------------------------------------------------------------------ doctor
def _checked(**setting):
    seen = []
    sink = types.SimpleNamespace(facts={}, add=lambda area, name, status, message, **more: seen.append((name, status, message, more.get("hint", ""))))
    card = {"name": "Card", "memory_gib": 24.0, "compute_capability": "8.9", "drives_display": False, "driver_model": "TCC",
            "bus_id": "00000000:23:00.0"}
    base = {"gpu_device": 1, "gpu_device_set": False, "gpu_lanes": None}
    doctor._check_compute_device(sink, types.SimpleNamespace(cards=[card, card], settings=types.SimpleNamespace(**{**base, **setting}), machine={}))
    return {name: rest for name, *rest in seen}


def test_the_doctor_names_the_cards_of_the_jobs(monkeypatch):
    monkeypatch.delenv("FEA_GPU_DEVICE", raising=False)
    assert "gpu.job_cards" not in _checked()
    status, message, _ = _checked(gpu_lanes=(0,))["gpu.job_cards"]
    assert status == "info" and "GPU 0" in message and "gpu_device does not choose" in message
    status, message, hint = _checked(gpu_lanes=(0, 5))["gpu.job_cards"]
    assert status == "fail" and "GPU 5" in message and "does not start" in message and "gpu_lanes" in hint
    status, message, _ = _checked(gpu_device=9, gpu_device_set=True)["gpu.compute_device"]
    assert status == "fail" and "does not start" in message


def test_the_doctor_says_who_chose_the_card(monkeypatch):
    monkeypatch.delenv("FEA_GPU_DEVICE", raising=False)
    status, message, _ = _checked()["gpu.compute_device"]
    assert status == "pass" and "chosen by the engine" in message
    status, message, _ = _checked(gpu_device_set=True)["gpu.compute_device"]
    assert status == "pass" and "chosen by the engine" not in message


def test_a_one_card_machine_without_settings_has_no_failed_card_check(machine):
    """It was a failed check, and every deep GPU check failed with it: the default was card 1."""
    machine([(0, True)])
    card = {"index": 0, "name": "Card", "memory_gib": 24.0, "compute_capability": [8, 6], "drives_display": True,
            "driver_model": "WDDM", "bus_id": "00000000:01:00.0"}
    ctx = doctor._Ctx(settings=settings(), tools_lock={}, machine={}, cards=[card])
    sink = doctor._Sink()
    doctor._check_compute_device(sink, ctx)
    (check,) = sink.checks
    assert check.status == "warn" and check.value == 0 and "also drives a display" in check.message
    assert doctor._deep_gpu_index(ctx) == (0, "")
