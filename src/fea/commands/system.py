"""System commands: liveness, versions, the machine check, the command list, settings, and a fake job.

Module import stays light: the doctor's heavy checks run in subprocesses, and nothing here imports a GPU
or CAD library.
"""

from __future__ import annotations

import importlib
import os
import pkgutil
import platform
import socket
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

import fea
from fea.core.config import RUNTIME_ENV, Settings, project_root, read_toml, settings
from fea.core.errors import FeaError, InputError
from fea.engine import limits
from fea.engine.doctor import AREAS, DoctorReport, run_doctor
from fea.engine.registry import REGISTRY, Context, command

if TYPE_CHECKING:
    from fea.engine.scheduler import LaneSpec

#: Distributions ``system.version`` reports, in display order.
MAIN_COMPONENTS = (
    "numpy", "scipy", "scikit-fem", "pyamg",
    "warp-lang", "cupy-cuda13x", "nvmath-python", "nvidia-cudss-cu13", "cuda-toolkit", "nvidia-ml-py",
    "cadquery-ocp-novtk", "gmsh", "pytetwild",
    "h5py", "duckdb", "pyarrow", "vtk", "pyvista",
    "fastmcp", "fastapi", "uvicorn", "pydantic", "cyclopts", "pint", "psutil", "pywin32",
)
#: Longest slice ``system.sleep`` sleeps before it checks for cancellation again (seconds).
SLEEP_SLICE_S = 0.05
#: Environment variable and machine.toml key behind each setting (mirrors ``fea.core.config.settings``).
SETTING_SOURCES = {
    "workspace": "FEA_WORKSPACE",
    "ccx_multisolver": "FEA_CCX_EXE",
    "oracle_env": "FEA_ORACLE_ENV",
    "gpu_device": "FEA_GPU_DEVICE",
    "gpu_lanes": "FEA_GPU_LANES",
    "cpu_threads": "FEA_CPU_THREADS",
    "cpu_lanes": "FEA_CPU_LANES",
    "lane_threads": "FEA_LANE_THREADS",
    "lane_memory_gb": "FEA_LANE_MEMORY_GB",
}
#: Settings that only shape the lanes of the engine service.
_LANE_SETTINGS = ("gpu_lanes", "cpu_lanes", "lane_threads", "lane_memory_gb")
#: What else machine.toml may hold: the doctor's expectations of this machine and the time limit of a job (``fea.engine.limits``).
_OTHER_TOML_KEYS = ("doctor", limits.TIME_LIMIT_KEY)


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoArgs(_Input):
    """No arguments."""


# ---------------------------------------------------------------------------------------------- ping


class PingOutput(BaseModel):
    engine_version: str
    time: str = Field(description="ISO 8601, UTC")
    host: str
    pid: int


@command("system.ping", summary="Check that the engine answers; returns its version and the time.",
         input=NoArgs, output=PingOutput, tags=("system",))
def ping(ctx: Context, args: NoArgs) -> PingOutput:
    """Use it to see whether the engine is up. Returns the engine version, the current UTC time, host and process id."""
    return PingOutput(engine_version=fea.__version__, time=datetime.now(UTC).isoformat(timespec="milliseconds"),
                      host=socket.gethostname(), pid=os.getpid())


# ------------------------------------------------------------------------------------------- version


class VersionOutput(BaseModel):
    engine_version: str
    python: str
    platform: str
    packages: dict[str, str | None] = Field(description="distribution -> installed version, None when missing")


@command("system.version", summary="Versions of the engine, Python and the main libraries (numerics, GPU, CAD, meshing).",
         input=NoArgs, output=VersionOutput, tags=("system",))
def version(ctx: Context, args: NoArgs) -> VersionOutput:
    """Reads installed package metadata only; imports none of the libraries. For a full machine check use system.doctor."""
    packages: dict[str, str | None] = {}
    for name in MAIN_COMPONENTS:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return VersionOutput(engine_version=fea.__version__, python=platform.python_version(),
                         platform=platform.platform(), packages=packages)


# -------------------------------------------------------------------------------------------- doctor


class DoctorArgs(_Input):
    deep: bool = Field(False, description="also run short end-to-end checks: Warp, CuPy, cuDSS, MUMPS, CHOLMOD, CalculiX")
    areas: list[str] | None = Field(None, description=f"limit the check to these areas: {', '.join(AREAS)}. Default, and an empty list: all of them.")


def _doctor(ctx: Context, args: DoctorArgs, deep: bool) -> DoctorReport:
    """An empty list of areas limits nothing, in both commands: system.doctor ran no check with it and said 'pass', while
    system.doctor_deep ran its deep checks. A run that made no check at all is refused: nothing was found to be in order."""
    in_cpu_lane = {"cpu_lane": True} if str(getattr(ctx, "lane", None) or "").startswith("cpu") else {}
    report = run_doctor(deep=deep, areas=args.areas or None, progress=ctx.progress, check_cancelled=ctx.check_cancelled, **in_cpu_lane)
    if not report.checks:
        raise InputError(f"no check was run: the areas given ({', '.join(args.areas or [])}) hold no check of this run", code="no_checks",
                         hint=f"areas: {', '.join(a for a in AREAS if a != 'deep')}; the checks of 'deep' run with deep=true or as system.doctor_deep")
    return report


@command("system.doctor",
         summary="Check this machine's setup: hardware, GPUs and driver, Python packages, tools, environment.",
         input=DoctorArgs, output=DoctorReport, tags=("system",))
def doctor(ctx: Context, args: DoctorArgs) -> DoctorReport:
    """Reads only; changes nothing and needs no admin rights. Each check has a status (pass, warn, fail, info),
    the measured value, what was expected and a hint. A plain run takes a few seconds; deep=true adds
    seconds of end-to-end runs (use system.doctor_deep to run those as a job)."""
    return _doctor(ctx, args, args.deep)


@command("system.doctor_deep",
         summary="The machine check plus short GPU, solver and CalculiX runs, as a job with progress.",
         input=DoctorArgs, output=DoctorReport, long_running=True, gpu=True, gpu_optional=True, tags=("system",))
def doctor_deep(ctx: Context, args: DoctorArgs) -> DoctorReport:
    """Same report as system.doctor with deep=true, run as a job: each end-to-end check runs in its own process
    with a timeout, so a hang or crash in one library is reported as a failed check. In an engine without a GPU lane
    it runs in a CPU lane: the checks of the CPU solvers run and those on the card are left out."""
    return _doctor(ctx, args, True)


# ------------------------------------------------------------------------------------------ commands


class CommandsArgs(_Input):
    prefix: str = Field("", description="only commands whose name starts with this, e.g. 'study.'")
    include_schemas: bool = Field(False, description="add the JSON schemas of each command's input and output")
    load: bool = Field(True, description="import every command module first, so the list is complete")


class CommandInfo(BaseModel):
    name: str
    tool_name: str
    summary: str
    description: str
    long_running: bool
    read_only: bool
    gpu: bool
    tags: list[str]
    input_schema: dict[str, Any] | None = None
    output_schema: dict[str, Any] | None = None


class CommandsOutput(BaseModel):
    commands: list[CommandInfo]
    load_errors: dict[str, str] = Field(default_factory=dict, description="command module -> import error")


def load_command_modules() -> dict[str, str]:
    """Import every module in ``fea.commands``; return the ones that failed with their errors."""
    import fea.commands as pkg

    errors: dict[str, str] = {}
    for mod in pkgutil.iter_modules(pkg.__path__):
        try:
            importlib.import_module(f"{pkg.__name__}.{mod.name}")
        except Exception as exc:  # noqa: BLE001 - one broken module must not hide the others
            errors[mod.name] = f"{type(exc).__name__}: {exc}"
    return errors


@command("system.commands", summary="List every engine command with its summary and flags (job, read-only, GPU).",
         input=CommandsArgs, output=CommandsOutput, tags=("system",))
def commands(ctx: Context, args: CommandsArgs) -> CommandsOutput:
    """Lets a client discover the command surface. long_running commands run as jobs; read_only false means
    the command changes the workspace; gpu true means it needs a GPU lane."""
    errors = load_command_modules() if args.load else {}
    rows = []
    for name in sorted(REGISTRY):
        if not name.startswith(args.prefix):
            continue
        spec = REGISTRY[name]
        rows.append(CommandInfo(
            name=spec.name, tool_name=spec.tool_name, summary=spec.summary, description=spec.description,
            long_running=spec.long_running, read_only=spec.read_only, gpu=spec.gpu, tags=list(spec.tags),
            input_schema=spec.input_model.model_json_schema() if args.include_schemas else None,
            output_schema=(spec.output_model.model_json_schema() if args.include_schemas and spec.output_model else None),
        ))
    return CommandsOutput(commands=rows, load_errors=errors)


# ------------------------------------------------------------------------------------------ settings


class LaneInfo(BaseModel):
    """One slot in which one job runs at a time."""

    name: str
    kind: str = Field(description="gpu for jobs that need a card, cpu for the others")
    threads: int
    gpu: int | None = Field(description="the card of a GPU lane")
    memory_limit_gb: float | None = Field(description="null: no cap")


class SettingsOutput(BaseModel):
    root: str
    workspace: str = Field(description="The workspace this engine serves: the one it was started with, which need not be the one of the settings.")
    ccx_multisolver: str
    ccx_conda: str
    oracle_env: str
    oracle_python: str
    gpu_device: int | None = Field(description=(
        "The card for GPU work in the engine's own process. It chooses the card of the jobs, too, when it was given and gpu_lanes was not. null: none."))
    gpu_lanes: list[int] | None = Field(description="The cards that get a job lane, when set; [] for none. null: not set.")
    job_gpus: list[int] = Field(description="The cards that jobs of this engine really use. Empty: jobs compute on the CPU.")
    job_gpus_from: str = Field(description="What chose job_gpus.")
    lanes: list[LaneInfo] | None = Field(description="The job lanes of this engine. null with --local: a job then runs in the process of the command.")
    cpu_threads: int
    cpu_lanes: int | None = Field(description="CPU jobs that may run at once. null: worked out from cores and memory.")
    lane_threads: int | None = Field(description="Threads of a CPU lane. null: cpu_threads.")
    lane_memory_gb: float | None = Field(description="Memory cap of a job. null or 0: no cap.")
    job_time_limit_s: float | None = Field(description="Time limit of a job that has none of its own, s. null: no limit.")
    sources: dict[str, str] = Field(description=(
        "setting -> 'environment FEA_...', 'machine.toml' or 'default'; for gpu_device 'chosen by the engine' in place of 'default'; "
        "for the workspace also 'given when the engine was started', "
        "when it serves another folder than the settings name"))
    machine_toml: str | None = Field(description="path of machine.toml, None when there is none")
    runtime_env: dict[str, str | None] = Field(description="the variables apply_runtime_env sets, as this process has them")
    notes: list[str] = Field(default_factory=list)


def _cards_for_jobs(s: Settings, lanes: tuple[LaneSpec, ...] | None, sources: dict[str, str]) -> tuple[list[int], str, list[str]]:
    """The cards the jobs of this engine use, what chose them, and what the reader has to know about it."""
    from fea.engine import scheduler

    rule, notes = scheduler.card_rule(s), []
    cards = [index for index, _ in scheduler._nvml_cards()]
    exists = s.gpu_device is None or not cards or s.gpu_device in cards
    if not exists:
        notes.append(f"gpu_device is {s.gpu_device} ({sources['gpu_device']}), which this machine does not have: "
                     "GPU work in the engine's own process runs on card 0")
    if lanes is None:  # a job runs in this process, on the card fea.core.gpu.resolve_device picks
        for key in _LANE_SETTINGS:
            if sources[key] != "default":
                notes.append(f"{key} ({sources[key]}) has no effect here: a job of --local runs in this process, without lanes")
        if s.gpu_device is None or not cards:
            return [], "gpu_device is none" if s.gpu_device is None else "no NVIDIA card was found", notes
        if exists:
            return [s.gpu_device], f"gpu_device ({sources['gpu_device']})", notes
        return [0], "card 0, because the card of gpu_device does not exist", notes

    used = sorted({lane.gpu for lane in lanes if lane.gpu is not None})
    try:
        planned = sorted(set(scheduler._gpu_lane_indices(s)))
    except FeaError:  # a card that does not exist: this engine cannot have started from the settings
        planned = None
    if used != planned:
        return used, "the lanes this engine was started with, not the settings", notes
    chosen = {"gpu_lanes": f"gpu_lanes ({sources['gpu_lanes']})", "gpu_device": f"gpu_device ({sources['gpu_device']})",
              "compute cards": "the cards that drive no display, or all when each drives one (neither gpu_lanes nor gpu_device is set)"}[rule]
    if used != ([s.gpu_device] if s.gpu_device is not None else []):
        jobs = f"jobs use {', '.join(f'card {g}' for g in used)}" if used else "jobs get no card"
        if not s.gpu_device_set:
            notes.append(f"gpu_device {s.gpu_device} was chosen by the engine, for GPU work in its own process; {jobs}")
        else:
            notes.append(f"gpu_device ({sources['gpu_device']}) does not choose the card of the jobs, because gpu_lanes is set too; {jobs}")
    return used, chosen, notes


def _changed_since_start(s: Settings, sources: dict[str, str]) -> list[str]:
    """What machine.toml says now and this process does not use, because it read the file when it started."""
    try:
        now = settings.__wrapped__()
    except (FeaError, OSError, ValueError, TypeError) as exc:
        return [f"machine.toml or an FEA_ variable cannot be read as it is now, and the next start will fail: {exc}"]
    return [f"machine.toml now gives {key} = {getattr(now, key)}, but this engine started with {getattr(s, key)}: restart it to use the new value"
            for key in sources if getattr(now, key, None) != getattr(s, key, None)]


def _other_folder(a: Path, b: Path) -> bool:
    """Whether two paths name different folders, however each is written."""
    try:
        return a.resolve() != b.resolve()
    except OSError:
        return os.path.normcase(os.path.abspath(a)) != os.path.normcase(os.path.abspath(b))


@command("system.settings", summary="Show the engine's resolved machine settings (paths, GPUs of the jobs, lanes, threads) and their sources.",
         input=NoArgs, output=SettingsOutput, tags=("system",))
def show_settings(ctx: Context, args: NoArgs) -> SettingsOutput:
    """Read-only. Values come from FEA_* environment variables, then machine.toml in the project root, then defaults.

    job_gpus says which cards jobs really use: those of gpu_lanes, else gpu_device when it was given, else the cards
    that drive no display. The engine reads its settings once, when it starts; notes say what has changed since.
    'workspace' is the folder this engine serves, also when it was started with another one than the settings name."""
    s = settings()
    toml_path = s.root / "machine.toml"
    machine: dict[str, Any] = {}
    notes: list[str] = []
    if toml_path.is_file():
        try:
            machine = read_toml(toml_path)
        except FeaError as exc:
            notes.append(exc.message)
        except OSError as exc:
            notes.append(f"machine.toml could not be read: {exc}")
    sources = {}
    for key, env in SETTING_SOURCES.items():
        if os.environ.get(env):
            sources[key] = f"environment {env}"
        elif machine.get(key) not in (None, ""):  # as fea.core.config: 0 is a value
            sources[key] = "machine.toml"
        else:
            sources[key] = "default"
            if key in machine:
                notes.append(f"machine.toml sets {key} = {machine[key]!r}, which is ignored because it is empty")
    if not s.gpu_device_set:  # there is no fixed default: the settings chose it from the cards of the machine
        sources["gpu_device"] = "chosen by the engine"
    elif sources["gpu_device"] == "default":  # machine.toml named it when the engine started and does not any more
        sources["gpu_device"] = "given when the engine was started"
    notes += [f"machine.toml sets {key}, which is not a setting this engine knows: it has no effect"
              for key in machine if key not in SETTING_SOURCES and key not in _OTHER_TOML_KEYS]
    notes += _changed_since_start(s, sources)
    lanes = getattr(ctx, "lanes", None)
    time_limit, sources[limits.TIME_LIMIT_KEY] = limits.machine_time_limit()
    try:
        now = limits.machine_time_limit.__wrapped__()[0]
    except FeaError as exc:
        notes.append(f"{exc.message}: the next start will fail")
    else:
        if now != time_limit:
            notes.append(f"{limits.TIME_LIMIT_KEY} is now {now}, but this engine started with {time_limit}: restart it to use the new value")
    if lanes is None and time_limit:
        notes.append(f"{limits.TIME_LIMIT_KEY} has no effect here: a job of --local runs in this process, which cannot stop it by force")
    job_gpus, job_gpus_from, about_cards = _cards_for_jobs(s, lanes, sources)
    notes += about_cards
    if os.environ.get("FEA_ROOT"):
        sources["root"] = "environment FEA_ROOT"
    else:
        sources["root"] = "the folder holding pyproject.toml" if (project_root() / "pyproject.toml").is_file() else "current folder"
    # The workspace is the one this engine serves. 'fea serve --workspace' and a client that opens another folder give it
    # to the engine and leave the settings as they are, so the settings alone would name a folder that is not in use.
    served = getattr(getattr(ctx, "workspace", None), "root", None)
    workspace = Path(served) if served is not None else s.workspace
    if _other_folder(workspace, s.workspace):  # said with the source and not as a note: it is how this engine was started, nothing to act on
        sources["workspace"] = f"given when the engine was started (--workspace); the settings ({sources['workspace']}) name {s.workspace}"
    keys = list(RUNTIME_ENV) + ["WARP_CACHE_PATH"]
    return SettingsOutput(
        root=str(s.root), workspace=str(workspace), ccx_multisolver=str(s.ccx_multisolver), ccx_conda=str(s.ccx_conda),
        oracle_env=str(s.oracle_env), oracle_python=str(s.oracle_python), gpu_device=s.gpu_device,
        gpu_lanes=None if s.gpu_lanes is None else list(s.gpu_lanes), job_gpus=job_gpus, job_gpus_from=job_gpus_from,
        lanes=None if lanes is None else [LaneInfo(
            name=lane.name, kind=lane.kind, threads=lane.threads, gpu=lane.gpu,
            memory_limit_gb=None if lane.memory_limit_bytes is None else lane.memory_limit_bytes / 2**30) for lane in lanes],
        cpu_threads=s.cpu_threads, cpu_lanes=s.cpu_lanes, lane_threads=s.lane_threads, lane_memory_gb=s.lane_memory_gb,
        job_time_limit_s=time_limit, sources=sources, machine_toml=str(toml_path) if toml_path.is_file() else None,
        runtime_env={k: os.environ.get(k) for k in keys}, notes=notes,
    )


# ---------------------------------------------------------------------------------------------- sleep


class SleepArgs(_Input):
    seconds: float = Field(5.0, ge=0.0, le=3600.0, description="total time to sleep")
    steps: int = Field(10, ge=1, le=10_000, description="progress reports, evenly spaced")


class SleepOutput(BaseModel):
    seconds: float = Field(description="requested")
    steps: int
    slept: float = Field(description="measured wall time, seconds")


@command("system.sleep", summary="A fake job for testing: sleeps, reports progress each step, stops when cancelled.",
         input=SleepArgs, output=SleepOutput, long_running=True, tags=("system", "test"))
def sleep(ctx: Context, args: SleepArgs) -> SleepOutput:
    """Exercises job handling end to end (queue, progress, cancel, result) without touching any solver."""
    t0 = time.perf_counter()
    step = args.seconds / args.steps
    ctx.progress(0.0, f"sleeping {args.seconds:g} s in {args.steps} steps")
    for i in range(1, args.steps + 1):
        end = t0 + i * step
        while True:
            ctx.check_cancelled()
            left = end - time.perf_counter()
            if left <= 0:
                break
            time.sleep(min(left, SLEEP_SLICE_S))
        ctx.progress(i / args.steps, f"step {i} of {args.steps}")
    return SleepOutput(seconds=args.seconds, steps=args.steps, slept=round(time.perf_counter() - t0, 4))
