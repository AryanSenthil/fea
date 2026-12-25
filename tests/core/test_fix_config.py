"""Machine settings: a relative path names one folder, whatever folder the process was started in."""

import os
from pathlib import Path

import pytest

from fea.core.config import project_root, read_toml, settings
from fea.core.errors import InputError

PATH_VARS = ("FEA_WORKSPACE", "FEA_CCX_EXE", "FEA_ORACLE_ENV")


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """A project root of its own with a machine.toml; the real settings come back afterwards."""
    root = tmp_path / "project"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    monkeypatch.setenv("FEA_ROOT", str(root))
    for name in PATH_VARS:
        monkeypatch.delenv(name, raising=False)

    def read(toml: str = "", cwd: Path | None = None, **env):
        (root / "machine.toml").write_text(toml, encoding="utf-8")
        for name in PATH_VARS:
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        if cwd is not None:
            monkeypatch.chdir(cwd)
        project_root.cache_clear()
        settings.cache_clear()
        return settings()

    read.root = root.resolve()
    try:
        yield read
    finally:
        monkeypatch.undo()
        project_root.cache_clear()
        settings.cache_clear()


def test_a_relative_path_in_machine_toml_is_under_the_project_root_from_any_folder(machine, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    toml = "workspace = 'runs/ws'\nccx_multisolver = 'tools/ccx/ccx.exe'\noracle_env = 'oracle/env'\n"
    for cwd in (machine.root, elsewhere):
        s = machine(toml, cwd=cwd)
        # the worker of a job started from another folder used to read and write <that folder>/runs/ws
        assert s.workspace == machine.root / "runs" / "ws"
        assert s.ccx_multisolver == machine.root / "tools" / "ccx" / "ccx.exe"
        assert s.oracle_env == machine.root / "oracle" / "env"
        assert s.oracle_python == machine.root / "oracle" / "env" / "python.exe"


def test_a_relative_path_in_the_environment_is_fixed_when_it_is_read(machine, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    s = machine(cwd=first, FEA_WORKSPACE="ws", FEA_CCX_EXE=os.path.join("bin", "ccx.exe"))
    assert s.workspace.is_absolute() and s.ccx_multisolver.is_absolute()
    assert s.workspace == Path.cwd() / "ws" and s.ccx_multisolver == Path.cwd() / "bin" / "ccx.exe"
    os.chdir(second)  # the process moves on (a solver run in its own folder): the setting must not move with it
    assert settings().workspace.resolve() == (first / "ws").resolve()


def test_absolute_paths_defaults_and_precedence_are_as_before(machine, tmp_path):
    s = machine()
    assert s.workspace == machine.root / "runs" / "workspace"
    assert s.ccx_multisolver == machine.root / "tools" / "ccx-2.24-ms0.2" / "ccx.exe"
    assert s.oracle_env == machine.root / "oracle" / ".pixi" / "envs" / "default"
    absolute = tmp_path / "abs ws"
    s = machine(f"workspace = '{absolute.as_posix()}'\n")
    assert s.workspace == absolute
    s = machine("workspace = 'runs/ws'\n", FEA_WORKSPACE=str(absolute))  # the environment wins over machine.toml
    assert s.workspace == absolute
    s = machine("workspace = ''\n", FEA_WORKSPACE="")  # empty means unset
    assert s.workspace == machine.root / "runs" / "workspace"


@pytest.mark.parametrize(("name", "key", "word"), [
    ("FEA_GPU_DEVICE", "gpu_device", "abc"), ("FEA_CPU_THREADS", "cpu_threads", "many"), ("FEA_CPU_LANES", "cpu_lanes", "two"),
    ("FEA_LANE_THREADS", "lane_threads", "x"), ("FEA_GPU_LANES", "gpu_lanes", "0,x"), ("FEA_LANE_MEMORY_GB", "lane_memory_gb", "big")])
def test_a_word_where_a_number_belongs_is_an_error_that_names_the_setting(machine, monkeypatch, name, key, word):
    """``fea serve`` ended with "invalid literal for int() with base 10: 'abc'" and no word on where that came from."""
    monkeypatch.delenv(name, raising=False)
    with pytest.raises(InputError) as seen:
        machine(**{name: word})
    assert seen.value.code == "bad_setting" and name in seen.value.message and word in seen.value.message and seen.value.hint
    monkeypatch.delenv(name)
    with pytest.raises(InputError) as seen:
        machine(f"{key} = '{word}'\n")
    assert f"{key} in machine.toml" in seen.value.message and name not in seen.value.message


def test_the_values_that_are_numbers_or_none_are_read_as_before(machine, monkeypatch):
    for name in ("FEA_GPU_DEVICE", "FEA_CPU_THREADS", "FEA_CPU_LANES", "FEA_LANE_THREADS", "FEA_GPU_LANES", "FEA_LANE_MEMORY_GB"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("fea.core.config._nvml_cards", lambda: (True, False))  # card 1 drives no display
    s = machine()
    assert (s.gpu_device, s.gpu_device_set, s.cpu_threads, s.cpu_lanes, s.lane_threads, s.gpu_lanes, s.lane_memory_gb) == (1, False, 16, None, None, None, None)
    s = machine("gpu_device = 0\ncpu_threads = 8\ngpu_lanes = [0, 1]\nlane_memory_gb = 1.5\n")
    assert (s.gpu_device, s.gpu_device_set, s.cpu_threads, s.gpu_lanes, s.lane_memory_gb) == (0, True, 8, (0, 1), 1.5)
    s = machine("gpu_device = 'none'\ngpu_lanes = 'none'\n")
    assert (s.gpu_device, s.gpu_lanes) == (None, ())
    monkeypatch.setenv("FEA_GPU_DEVICE", " None ")
    assert machine("gpu_device = 0\n").gpu_device is None


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-32-le", "utf-32-be"])
def test_a_toml_file_is_read_in_every_encoding_an_editor_writes(tmp_path, encoding):
    """With a byte-order mark (utf-8-sig, utf-16, utf-32) and without one."""
    path = tmp_path / "machine.toml"
    path.write_bytes("# Pr\u00fcfstand\ncpu_threads = 8\n".encode(encoding))
    assert read_toml(path) == {"cpu_threads": 8}
    path.write_bytes(b"")
    assert read_toml(path) == {}


@pytest.mark.parametrize("raw", [b"cpu_threads = \n", "# Pr\u00fcfstand\n".encode("cp1252")])
def test_a_machine_toml_that_cannot_be_read_is_an_error_that_names_it(machine, raw):
    """The command ended with a bare TOMLDecodeError or UnicodeDecodeError."""
    machine()
    (machine.root / "machine.toml").write_bytes(raw)
    settings.cache_clear()
    with pytest.raises(InputError) as seen:
        settings()
    assert seen.value.code == "bad_toml" and "machine.toml could not be read" in seen.value.message and "UTF-8" in seen.value.hint
