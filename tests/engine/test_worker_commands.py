"""Test-only commands for the engine service tests (no tests in this file).

The worker process imports this module by name to find the commands, so it must not need pytest.
"""

import logging
import os
import subprocess
import sys
import threading
import time

from pydantic import BaseModel, Field

from fea.core.errors import (
    GateFailure,
    InputError,
    NotSupportedError,
    SolverError,
    ToolMissingError,
)
from fea.engine.registry import command


class SleepIn(BaseModel):
    seconds: float = 0.2
    steps: int = 10


class SleepOut(BaseModel):
    slept: float


@command("etest.sleep", summary="Sleep in steps, reporting progress and honouring cancel", input=SleepIn, output=SleepOut,
         long_running=True)
def _sleep(ctx, args):
    for i in range(args.steps):
        ctx.check_cancelled()
        ctx.progress((i + 1) / args.steps, f"step {i + 1}")
        time.sleep(args.seconds / args.steps)
    return SleepOut(slept=args.seconds)


class DeafIn(BaseModel):
    seconds: float = 30.0


@command("etest.ignore_cancel", summary="Sleep without ever checking for cancel", input=DeafIn, long_running=True)
def _ignore_cancel(ctx, args):
    ctx.progress(None, "not listening")
    time.sleep(args.seconds)
    return {"slept": args.seconds}


class Empty(BaseModel):
    pass


@command("etest.bad_input", summary="Raise InputError", input=Empty, long_running=True)
def _bad_input(ctx, args):
    raise InputError("the thickness must be positive", hint="give a thickness above zero", details={"thickness": -1})


@command("etest.numpy_error", summary="Fail with NumPy values in the details", input=Empty, long_running=True)
def _numpy_error(ctx, args):
    import numpy as np

    raise InputError("42 elements are inverted", details={"count": np.int64(42), "worst": np.float64(-0.25), "elements": np.arange(3)})


@command("etest.boom", summary="Raise an unexpected error", input=Empty, long_running=True)
def _boom(ctx, args):
    raise ValueError("boom: this is not an engine error")


class CrashIn(BaseModel):
    code: int = 3
    spawn_child: bool = False


@command("etest.crash", summary="Leave the interpreter without reporting", input=CrashIn, long_running=True)
def _crash(ctx, args):
    if args.spawn_child:
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        ctx.progress(None, f"child {child.pid}")
        time.sleep(0.5)  # let the progress event reach the catalog
    os._exit(args.code)


class ChildIn(BaseModel):
    seconds: float = 30.0
    honour_cancel: bool = False


@command("etest.spawn_child", summary="Start a child process that sleeps, then wait", input=ChildIn, long_running=True)
def _spawn_child(ctx, args):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    ctx.progress(None, f"child {child.pid} worker {os.getpid()}")
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        if args.honour_cancel:
            ctx.check_cancelled()
        time.sleep(0.02)
    return {"child": child.pid}  # the child is still running: the worker must clean it up


@command("etest.leave_child", summary="Finish well and leave a child process running", input=Empty, long_running=True)
def _leave_child(ctx, args):
    return {"child": subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"]).pid}


class HogIn(BaseModel):
    chunk_mb: int = 64
    max_mb: int = 2048
    pause: float = 0.02


@command("etest.hog_memory", summary="Allocate memory until stopped", input=HogIn, long_running=True)
def _hog_memory(ctx, args):
    blocks = []
    while len(blocks) * args.chunk_mb < args.max_mb:
        ctx.check_cancelled()
        blocks.append(bytearray(b"\x01") * (args.chunk_mb << 20))  # written, so the pages are really there
        ctx.progress(None, f"{len(blocks) * args.chunk_mb} MB")
        time.sleep(args.pause)
    return {"allocated_mb": len(blocks) * args.chunk_mb}


class ProgramIn(BaseModel):
    take_mb: int = 900
    own_cap_mb: int = 0  # a smaller limit that the command itself puts on the program
    tolerate: bool = False


@command("etest.hungry_program", summary="Start a program that asks for a lot of memory at once", input=ProgramIn, long_running=True)
def _hungry_program(ctx, args):
    program = [sys.executable, "-c", f"b = bytearray({args.take_mb} << 20)"]
    if args.own_cap_mb:
        from fea.engine.winjob import JobObject, spawn_in_job

        with JobObject(memory_limit_bytes=args.own_cap_mb << 20) as own:
            code = spawn_in_job(program, own).wait()
    else:
        code = subprocess.run(program, check=False).returncode
    if code and not args.tolerate:
        raise SolverError(f"the solver program ended with code {code}", code="solver_failed", hint="see its log")
    return {"child_code": code}


class RefusedIn(BaseModel):
    then: str = "solver"  # how the command fails afterwards
    after: float = 0.0  # seconds it goes on for before that, without looking at a cancel
    again: bool = False  # ask for still more after them, and be refused a second time


@command("etest.refused_itself", summary="Be refused memory in the worker itself, then fail with another error", input=RefusedIn,
         long_running=True)
def _refused_itself(ctx, args):
    try:
        bytearray(900 << 20)
    except MemoryError:
        time.sleep(args.after)
        if args.again:
            try:
                bytearray(1200 << 20)
            except MemoryError:
                pass
        if args.then == "tool":
            raise ToolMissingError("ccx is not installed") from None
        if args.then == "gate":
            raise GateFailure("the part is open") from None
        if args.then == "input":
            raise InputError("there is no face 99", code="unknown_face", details={"face": 99}) from None
        if args.then == "unsupported":
            raise NotSupportedError("this element is not built", code="element_not_supported") from None
        if args.then == "unexpected":
            raise ValueError("a bug") from None
        raise SolverError("the solver could not go on", code="solver_failed") from None
    return {}


class CUDARuntimeError(RuntimeError):
    """A stand-in with the name and the ``status`` of CuPy's error; no card is touched."""

    def __init__(self, status):
        super().__init__(f"cudaError{status}")
        self.status = status


class LoseIn(BaseModel):
    losses: int = 1  # how many runs of this job lose the card
    layer: str = "warp"
    before: float = 0.0  # seconds of work before that


@command("etest.lose_gpu", summary="Fail as a CUDA layer does when the card was reset", input=LoseIn, gpu=True, long_running=True)
def _lose_gpu(ctx, args):
    runs = ctx.workspace.run_dir(ctx.job_id) / "runs.txt"
    runs.parent.mkdir(parents=True, exist_ok=True)  # the in-process engine makes no folder for a job
    with open(runs, "a", encoding="ascii") as f:
        f.write(f"{os.getpid()}\n")
    pids = [int(line) for line in runs.read_text(encoding="ascii").split()]
    ctx.progress(None, f"run {len(pids)}")
    end = time.monotonic() + args.before
    while time.monotonic() < end:
        ctx.check_cancelled()
        time.sleep(0.02)
    if len(pids) <= args.losses:
        if args.layer == "warp":
            raise RuntimeError("Warp copy error: Warp CUDA error 702: the launch timed out and was terminated (in function wp_memcpy_d2h, warp.cu:1)")
        raise InputError("wrapped by a solver") from CUDARuntimeError(702) if args.layer == "wrong_input" else CUDARuntimeError(709)
    return {"pids": pids}


_ENV_NAMES = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "FEA_CPU_THREADS", "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER", "FEA_GPU_DEVICE", "MKL_THREADING_LAYER", "KMP_BLOCKTIME",
)


def _environment(ctx):
    from fea.core.config import settings
    from fea.core.gpu import gpu_allowed

    groups = None
    if sys.platform == "win32":
        from fea.engine.affinity import current_affinity

        groups = current_affinity(os.getpid())["groups"]
    return {
        "env": {name: os.environ.get(name) for name in _ENV_NAMES},
        "cpu_threads": settings().cpu_threads,
        "gpu_device": settings().gpu_device,
        "gpu_allowed": gpu_allowed(),
        "processor_groups": groups,  # the processor groups this worker may run in
        "lane": getattr(ctx, "lane", None),
        "pid": os.getpid(),
        "job_id": ctx.job_id,
        "thread": threading.current_thread().name,
    }


@command("etest.env", summary="Report the worker's lane environment", input=Empty)
def _env(ctx, args):
    return _environment(ctx)


@command("etest.gpu_env", summary="Report the environment of a GPU lane", input=Empty, gpu=True, long_running=True)
def _gpu_env(ctx, args):
    return _environment(ctx)


class LaneOut(BaseModel):
    lane: str
    gpu: str


@command("etest.gpu_or_not", summary="Say which lane it got", input=Empty, output=LaneOut, gpu=True, gpu_optional=True, long_running=True)
def _gpu_or_not(ctx, args):
    return LaneOut(lane=ctx.lane, gpu=os.environ.get("FEA_GPU_DEVICE", ""))


@command("etest.gpu_probe", summary="Ask which card GPU code in this worker uses", input=Empty, gpu=True, long_running=True)
def _gpu_probe(ctx, args):
    from fea.core.gpu import cupy, resolve_device

    cp = cupy()
    card = resolve_device(None)  # what every GPU path of the engine uses when no card is named
    count = cp.cuda.runtime.getDeviceCount()
    return {"count": count, "card": card, "bus_id": cp.cuda.Device(card).pci_bus_id, **_environment(ctx)}


class SolveIn(BaseModel):
    side: int = 320  # a Laplacian on side x side points
    prepare_seconds: float = 0.0  # work on the CPU before the first solve (reading a mesh, assembling)


@command("etest.gpu_solve", summary="Two cuDSS solves, timed, as a solver job would do them", input=SolveIn, gpu=True,
         long_running=True)
def _gpu_solve(ctx, args):
    import numpy as np
    import scipy.sparse as sp

    started = time.perf_counter()
    n = args.side
    one = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n))
    A = (sp.kron(sp.identity(n), one) + sp.kron(one, sp.identity(n))).tocsr()
    b = np.ones(n * n)
    end = time.perf_counter() + args.prepare_seconds
    while time.perf_counter() < end:  # busy, as real preparation is
        np.dot(b, b)
    times = []
    for _ in range(2):
        t = time.perf_counter()
        from fea.solvers.gpu import CudssSolver

        x = CudssSolver().solve(A, b).x
        times.append(time.perf_counter() - t)
    residual = float(np.linalg.norm(A @ x - b) / np.linalg.norm(b))
    return {"unknowns": n * n, "first_solve": times[0], "second_solve": times[1], "residual": residual,
            "handler_seconds": time.perf_counter() - started}


class CpuSolveIn(BaseModel):
    backend: str = "mumps"  # a solver that runs in a helper process of its own
    side: int = 36  # a Laplacian on side^3 points
    repeat: int = 1


@command("etest.cpu_solve", summary="Solve with a helper-process solver, as a solver job does", input=CpuSolveIn, long_running=True)
def _cpu_solve(ctx, args):
    import numpy as np
    import psutil
    import scipy.sparse as sp

    from fea.solvers.api import solve_linear

    n = args.side
    one, eye = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n)), sp.identity(n)
    A = (sp.kron(sp.kron(one, eye), eye) + sp.kron(sp.kron(eye, one), eye) + sp.kron(sp.kron(eye, eye), one)).tocsr()
    b = np.ones(A.shape[0])
    residual = None
    for i in range(args.repeat):
        ctx.check_cancelled()
        helpers = [p.pid for p in psutil.Process().children(recursive=True)]
        ctx.progress(i / args.repeat, f"solve {i + 1}; helpers {' '.join(f'helper {pid}' for pid in helpers)}")
        x = solve_linear(A, b, backend=args.backend, fallback=False).x
        residual = float(np.linalg.norm(A @ x - b) / np.linalg.norm(b))
    idle = [p.pid for p in psutil.Process().children(recursive=True)]  # the solver process kept for the next solve
    return {"unknowns": int(A.shape[0]), "residual": residual, "idle_helpers": idle}


@command("etest.card_refused", summary="Try to load the GPU libraries where no card is allowed", input=Empty, long_running=True)
def _card_refused(ctx, args):
    from fea.core.errors import FeaError
    from fea.core.gpu import cupy, warp

    out = {}
    for name, load in (("cupy", cupy), ("warp", warp)):
        try:
            load()
            out[name] = "loaded"
        except FeaError as exc:
            out[name] = exc.code
    return {**out, "loaded_modules": sorted({"cupy", "warp"} & sys.modules.keys()), **_environment(ctx)}


class EchoIn(BaseModel):
    value: int = 0
    delay: float = 0.0


class EchoOut(BaseModel):
    value: int
    thread: str
    job_id: str | None


@command("etest.echo", summary="Return the value (a short command)", input=EchoIn, output=EchoOut)
def _echo(ctx, args):
    time.sleep(args.delay)
    return EchoOut(value=args.value, thread=threading.current_thread().name, job_id=ctx.job_id)


class SpamIn(BaseModel):
    count: int = 5000
    seconds: float = 0.0


@command("etest.spam", summary="Report progress far too often", input=SpamIn, long_running=True)
def _spam(ctx, args):
    for i in range(args.count):
        ctx.progress(i / args.count, f"tick {i}")
        if args.seconds:
            time.sleep(args.seconds / args.count)
    ctx.progress(1.0, "last tick")
    return {"sent": args.count + 1}


class WriterIn(BaseModel):
    job_id: str
    count: int = 500


@command("etest.catalog_writer", summary="Write events straight to the catalog from the worker", input=WriterIn,
         long_running=True)
def _catalog_writer(ctx, args):
    from fea.engine.store import Catalog

    catalog = Catalog(ctx.workspace)
    start = time.perf_counter()
    for i in range(args.count):
        catalog.add_event(args.job_id, "log", f"worker {i}")
    elapsed = time.perf_counter() - start
    catalog.close()
    return {"written": args.count, "seconds": elapsed}


@command("etest.noisy", summary="Print, write to the C-level stream, log a warning", input=Empty, long_running=True)
def _noisy(ctx, args):
    print("hello from print")
    print("hello from stderr", file=sys.stderr)
    os.write(1, b"hello from fd 1\n")
    subprocess.run([sys.executable, "-c", "print('hello from a child process')"], check=True)
    logging.getLogger("fea.test").warning("mesh has %d sliver elements", 3)
    logging.getLogger("fea.test").info("not important enough for an event")
    return {"numbers": __import__("numpy").arange(3), "path": ctx.workspace.root}


@command("etest.returns_list", summary="Return something that is not an object", input=Empty)
def _returns_list(ctx, args):
    return [1, 2, 3]


class RouteIn(BaseModel):
    on_gpu: bool = False
    whole_machine: bool = False
    seconds: float = 0.0


@command("etest.route", summary="A job whose lane depends on its arguments", input=RouteIn, long_running=True,
         gpu_for=lambda args: args.on_gpu, exclusive_for=lambda args: args.whole_machine)
def _route(ctx, args):
    ctx.progress(None, "routed")
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        ctx.check_cancelled()
        time.sleep(0.01)
    return _environment(ctx)


@command("etest.whole", summary="A job that always takes every lane", input=Empty, long_running=True, exclusive=True)
def _whole(ctx, args):
    return _environment(ctx)


class SpanIn(BaseModel):
    model_config = {"populate_by_name": True}

    from_: float = Field(alias="from", description="Start of the span, in millimetres")
    to: float = Field(description="End of the span, in millimetres")


class SpanOut(BaseModel):
    model_config = {"populate_by_name": True}

    length: float
    from_: float = Field(alias="from")


@command("etest.span", summary="A command whose models use aliases", input=SpanIn, output=SpanOut)
def _span(ctx, args):
    return {"length": args.to - args.from_, "from": args.from_}


@command("etest.span_job", summary="The same as a job", input=SpanIn, output=SpanOut, long_running=True)
def _span_job(ctx, args):
    return SpanOut(length=args.to - args.from_, from_=args.from_)


@command("etest.wrong_output", summary="Return what the output model does not allow", input=Empty, output=SpanOut)
def _wrong_output(ctx, args):
    return {"length": "long"}


@command("etest.gpu_call", summary="A short command that uses the card", input=DeafIn, gpu=True)
def _gpu_call(ctx, args):
    start = time.monotonic()
    time.sleep(args.seconds)
    return {"start": start, "end": time.monotonic(), "thread": threading.current_thread().name}


# ----------------------------------------------------------------------------- helpers for the test modules
def wait_until(predicate, timeout=30.0, interval=0.01):
    """Poll until ``predicate()`` is truthy; return its value, or the last falsy value after the timeout."""
    end = time.monotonic() + timeout
    while True:
        value = predicate()
        if value or time.monotonic() >= end:
            return value
        time.sleep(interval)


def wait_for_progress(engine, job_id, timeout=30.0):
    """Wait until the command of a job has reported progress at least once (so its handler is running)."""
    found = wait_until(lambda: [e for e in engine.events(job_id) if e.kind == "progress"], timeout)
    assert found, f"job {job_id} never reported progress: {engine.get_job(job_id)}"
    return found


def pids_in(events, word):
    """Process ids announced in progress messages as '<word> <pid>'."""
    out = []
    for event in events:
        parts = [part.strip(";,.:") for part in event.message.split()]
        out += [int(parts[i + 1]) for i, part in enumerate(parts[:-1]) if part == word and parts[i + 1].isdigit()]
    return out


def alive(pid):
    """Whether a process exists and is not a zombie."""
    import psutil

    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True


def worker_env(**extra):
    """An environment in which ``python -m fea.engine.worker`` can import fea and this module."""
    from pathlib import Path

    here = Path(__file__).resolve().parent
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(here.parents[1] / "src"), str(here)])
    for name in ("CUDA_VISIBLE_DEVICES", "FEA_GPU_DEVICE", "FEA_CPU_THREADS"):
        env.pop(name, None)
    env.update(extra)
    return env
