"""Where things are on this machine, and the process environment every engine process needs.

Values come from, in order: environment variables (``FEA_*``), ``machine.toml`` in the project root
(untracked, per machine), then defaults found relative to the project root.
"""

from __future__ import annotations

import os
import threading
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from fea.core.errors import InputError, ToolMissingError

#: OpenCascade's reader and writer settings (``Interface_Static``) are global to the process: every block that
#: sets or depends on them (STEP read, STEP write) holds this lock.
OCCT_STATIC_LOCK = threading.RLock()

#: Set before any CUDA library loads. PCI order makes device 1 the non-display card on machine A.
RUNTIME_ENV = {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "MKL_THREADING_LAYER": "INTEL",
    "CUDA_CACHE_MAXSIZE": "4294967296",
}


def apply_runtime_env() -> None:
    """Set the process environment the engine relies on (idempotent).

    A value the user set is kept, with one exception: ``CUDA_CACHE_MAXSIZE`` is raised to the engine's size when
    the inherited one is smaller (a machine-wide 256 MiB makes the kernel cache thrash; this affects this
    process only).
    """
    for key, value in RUNTIME_ENV.items():
        os.environ.setdefault(key, value)
    try:
        if int(os.environ["CUDA_CACHE_MAXSIZE"]) < int(RUNTIME_ENV["CUDA_CACHE_MAXSIZE"]):
            os.environ["CUDA_CACHE_MAXSIZE"] = RUNTIME_ENV["CUDA_CACHE_MAXSIZE"]
    except ValueError:
        os.environ["CUDA_CACHE_MAXSIZE"] = RUNTIME_ENV["CUDA_CACHE_MAXSIZE"]
    os.environ.setdefault("WARP_CACHE_PATH", str(project_root() / ".cache" / "warp"))


@lru_cache(maxsize=1)
def project_root() -> Path:
    """The folder that holds ``pyproject.toml`` (``FEA_ROOT`` overrides)."""
    if os.environ.get("FEA_ROOT"):
        return Path(os.environ["FEA_ROOT"]).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd()


@dataclass(frozen=True)
class Settings:
    root: Path
    workspace: Path  # default workspace for geometry, meshes, studies and runs
    ccx_multisolver: Path  # CalculiX MultiSolver build (MUMPS inside)
    oracle_env: Path  # pixi environment with conda-forge ccx, MUMPS and CHOLMOD
    gpu_device: int | None  # CUDA device index in PCI order used for compute by default; None = no GPU ("none")
    cpu_threads: int  # threads one solve may use by default
    cpu_lanes: int | None = None  # CPU jobs that may run at once; None = the engine works it out
    lane_threads: int | None = None  # threads per CPU lane; None = cpu_threads
    gpu_lanes: tuple[int, ...] | None = None  # cards that get a job lane; None = gpu_device if given, else the compute cards; () = none
    lane_memory_gb: float | None = None  # memory cap per lane; None or 0 = no cap
    gpu_device_set: bool = False  # gpu_device was given (FEA_GPU_DEVICE, machine.toml); False = it is the default

    @property
    def oracle_python(self) -> Path:
        return self.oracle_env / "python.exe"

    @property
    def ccx_conda(self) -> Path:
        return self.oracle_env / "Library" / "bin" / "ccx.exe"

    def oracle_process_env(self) -> dict[str, str]:
        """Environment for a subprocess that runs inside the oracle environment (DLL search path)."""
        env = dict(os.environ)
        e = self.oracle_env
        paths = [e, e / "Library" / "mingw-w64" / "bin", e / "Library" / "usr" / "bin", e / "Library" / "bin", e / "Scripts", e / "bin"]
        env["PATH"] = os.pathsep.join(str(p) for p in paths) + os.pathsep + env.get("PATH", "")
        env.pop("PYTHONHOME", None)
        env.pop("VIRTUAL_ENV", None)
        return env

    def require_ccx(self, build: str = "multisolver") -> Path:
        exe = self.ccx_multisolver if build == "multisolver" else self.ccx_conda
        if not exe.is_file():
            raise ToolMissingError(f"CalculiX ({build}) was not found at {exe}", hint="see tools.lock.json and oracle/pixi.toml")
        return exe

    def require_oracle(self) -> Path:
        if not self.oracle_python.is_file():
            raise ToolMissingError(f"the oracle environment was not found at {self.oracle_env}", hint="run 'pixi install' in oracle/")
        return self.oracle_python


@lru_cache(maxsize=1)
def settings() -> Settings:
    root = project_root()
    machine: dict = {}
    toml_path = root / "machine.toml"
    if toml_path.is_file():
        machine = tomllib.loads(toml_path.read_text(encoding="utf-8"))

    def pick(env_name: str, key: str, default):
        # an explicit 0 (for example gpu_device = 0 on a one-GPU machine) is a value, not "unset"
        value = os.environ.get(env_name)
        if value not in (None, ""):
            return value
        value = machine.get(key)
        return default if value in (None, "") else value

    def path(env_name: str, key: str, default: Path) -> Path:
        # A relative path would otherwise name a different folder in every process, depending on where it was
        # started: one from machine.toml is under the project root, one from the environment is under the folder
        # the process is in when the settings are first read. An absolute path is used as it is.
        value = os.environ.get(env_name)
        if value not in (None, ""):
            return Path.cwd() / value
        value = machine.get(key)
        return default if value in (None, "") else root / value

    def number(env_name: str, key: str, default, read=int, wanted: str = "a whole number"):
        # a word where a number belongs is named with its setting: int() alone says neither which one nor where it is
        value = pick(env_name, key, default)
        try:
            return None if value is None else read(value)
        except (TypeError, ValueError):
            where = f"the environment variable {env_name}" if os.environ.get(env_name) else f"{key} in machine.toml"
            raise InputError(f"{where} is {value!r}, which is not {wanted}", code="bad_setting",
                             hint=f"set it to {wanted}, or take it out to use the default") from None

    def device_or_none(value) -> int | None:
        # a card number, or "none": this process may not use a GPU
        return None if str(value).strip().lower() == "none" else int(value)

    def device_list(value) -> tuple[int, ...]:
        # "1", "0,1", [0, 1] or "none"
        if isinstance(value, str):
            value = [] if value.strip().lower() == "none" else [v for v in value.split(",") if v.strip()]
        elif isinstance(value, int):
            value = [value]
        return tuple(int(v) for v in value)

    return Settings(
        root=root,
        workspace=path("FEA_WORKSPACE", "workspace", root / "runs" / "workspace"),
        ccx_multisolver=path("FEA_CCX_EXE", "ccx_multisolver", root / "tools" / "ccx-2.24-ms0.2" / "ccx.exe"),
        oracle_env=path("FEA_ORACLE_ENV", "oracle_env", root / "oracle" / ".pixi" / "envs" / "default"),
        gpu_device=number("FEA_GPU_DEVICE", "gpu_device", 1, device_or_none, "a card number (0, 1, ...) or none"),
        cpu_threads=number("FEA_CPU_THREADS", "cpu_threads", 16),
        cpu_lanes=number("FEA_CPU_LANES", "cpu_lanes", None),
        lane_threads=number("FEA_LANE_THREADS", "lane_threads", None),
        gpu_lanes=number("FEA_GPU_LANES", "gpu_lanes", None, device_list, "a list of card numbers (0,1) or none"),
        lane_memory_gb=number("FEA_LANE_MEMORY_GB", "lane_memory_gb", None, float, "a number of GB"),
        gpu_device_set=pick("FEA_GPU_DEVICE", "gpu_device", None) is not None,
    )
