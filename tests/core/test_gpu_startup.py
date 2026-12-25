"""Every GPU engine starts Warp and CuPy through ``fea.core.gpu``: quietly, in PCI order, on the configured card.

Start-up happens once per process, so each engine is checked in a process of its own. The child writes what it saw
to a file, because its stdout must stay empty (an MCP stdio server may own it).
"""

from __future__ import annotations

import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from fea.core import gpu
from fea.core.config import RUNTIME_ENV, project_root, settings
from fea.core.errors import InputError, ToolMissingError

SRC = Path(__file__).resolve().parents[2] / "src"
#: engine -> the module a caller imports
ENGINES = {
    "fem_gpu": "fea.fem.gpu",
    "matfree": "fea.fem.matfree",
    "quality_gpu": "fea.mesh.quality_gpu",
    "thickness": "fea.mesh.thickness",
    "gpus": "fea.engine.gpus",
    "doctor": "fea.engine.doctor",
}
WARP_ENGINES = ("fem_gpu", "matfree", "quality_gpu", "thickness")  # these run kernels in the calling process
#: Files that must hold no start-up code of their own.
ENGINE_FILES = (
    "fem/gpu/runtime.py", "fem/gpu/assembly.py", "fem/gpu/pattern.py", "fem/gpu/kernels.py", "fem/gpu/memory.py",
    "fem/matfree.py", "mesh/quality_gpu.py", "mesh/thickness.py", "engine/doctor.py",
)  # fmt: skip

# The audit hook sees the first load of each CUDA library, whoever triggers it, and notes the device order then.
CHILD = r"""
import importlib, json, os, sys
src, engine, module, out = sys.argv[1:5]
sys.path.insert(0, src)
order = {}

def hook(event, args):
    if event == "import" and args[0] in ("warp", "cupy"):
        order.setdefault(args[0], os.environ.get("CUDA_DEVICE_ORDER"))
    elif event == "ctypes.dlopen" and "nvcuda" in str(args[0]).lower():
        order.setdefault("nvcuda", os.environ.get("CUDA_DEVICE_ORDER"))

sys.addaudithook(hook)
mod = importlib.import_module(module)
seen = {"loaded_by_import": [m for m in ("warp", "cupy") if m in sys.modules]}
from fea.core.config import settings

def error_of(call):
    try:
        call()
    except Exception as exc:
        return type(exc).__name__
    return None

if engine in ("fem_gpu", "matfree", "quality_gpu", "thickness"):
    from fea.core.materials import get_material
    from fea.core.testing import box_mesh

    mesh, mats = box_mesh((1.0, 1.0, 1.0), (1, 1, 1)), {1: get_material("steel")}
    if engine == "fem_gpu":
        run = lambda **k: mod.assemble_stiffness(mesh, mats, **k)
    elif engine == "matfree":
        import numpy as np
        run = lambda **k: mod.StiffnessOperator(mesh, mats, **k).matvec(np.ones(3 * mesh.n_nodes))
    elif engine == "quality_gpu":
        run = lambda **k: mod.raw_measures(mesh.nodes, mesh.tets, **k)
    else:
        mod.AUTO_NUMPY_MAX_PAIRS = 0  # device=None would pick NumPy for so small a surface
        V, T, _ = mod.surface_from_mesh(mesh)
        run = lambda **k: mod.thickness_map(V, T, **k)
    run()  # the first call starts the libraries; the next ones are watched
    import warp as wp

    launched, real = [], wp.launch

    def launch(*args, **kwargs):
        stream = kwargs.get("stream")
        launched.append(str(stream.device if stream is not None else wp.get_device(kwargs.get("device"))))
        return real(*args, **kwargs)

    wp.launch = launch
    seen["log_level"] = [wp.config.log_level, wp.LOG_INFO]
    seen["devices"], seen["devices_for_cuda"] = {}, {}
    for card in (None, "0"):
        if card is not None:
            os.environ["FEA_GPU_DEVICE"] = card
            settings.cache_clear()
        launched.clear()
        kwargs = {"use_graph": False} if engine == "matfree" else {}  # a captured graph would hide the launches
        run(**kwargs)
        seen["devices"][str(settings().gpu_device)] = sorted(set(launched))
        launched.clear()
        run(device="cuda", **kwargs)
        seen["devices_for_cuda"][str(settings().gpu_device)] = sorted(set(launched))
    seen["missing_card"] = [error_of(lambda: run(device=99)), error_of(lambda: run(device="cuda:99"))]
elif engine == "gpus":
    seen["cards"] = [g.index for g in mod.list_gpus()]
else:
    from dataclasses import replace

    ctx = mod._Ctx(settings=settings(), tools_lock={}, machine={})
    ctx.cards = mod._nvml_cards()[2]
    seen["env_as_found"] = ctx.env.get("CUDA_DEVICE_ORDER")
    dev, why = mod._deep_gpu_index(ctx)
    seen["device"] = dev
    seen["probes"] = {}
    for probe in (mod._warp_probe(dev), mod._cupy_probe(dev, ctx.cards[dev]["bus_id"]), mod._cudss_probe(dev)):
        raw = []
        outcome = mod.run_probe(replace(probe, evaluate=lambda r, p=probe: (raw.append(r), p.evaluate(r))[1]))
        seen["probes"][probe.name] = {
            "stdout": raw[0].stdout if raw else "", "stderr": raw[0].stderr if raw else "",
            "checks": {c.name: [c.status, c.message] for c in outcome.checks},
        }
    seen["loaded_at_end"] = [m for m in ("warp", "cupy") if m in sys.modules]
seen["order_at_load"] = order
with open(out, "w", encoding="utf-8") as f:
    json.dump(seen, f)
"""


def _python(code: str, *args: object, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter that inherits none of the engine's runtime environment."""
    clean = {k: v for k, v in os.environ.items() if k not in ("CUDA_DEVICE_ORDER", "FEA_GPU_DEVICE", "CUDA_VISIBLE_DEVICES")}
    run = subprocess.run([sys.executable, "-c", code, *map(str, args)], capture_output=True, text=True, timeout=300,
                         env={**clean, **(env or {})})  # fmt: skip
    assert run.returncode == 0, run.stderr
    return run


@pytest.fixture(scope="module", params=list(ENGINES))
def child(request, tmp_path_factory):
    """One engine's smallest operation in its own process: (engine, what it saw, stdout, stderr)."""
    out = tmp_path_factory.mktemp("startup") / f"{request.param}.json"
    run = _python(CHILD, SRC, request.param, ENGINES[request.param], out)
    return request.param, json.loads(out.read_text(encoding="utf-8")), run.stdout, run.stderr


@pytest.mark.gpu
def test_engine_starts_quietly(child):
    engine, seen, stdout, stderr = child
    assert stdout == ""
    assert "warp" not in stderr.lower()
    for name, probe in seen.get("probes", {}).items():  # the doctor's probes print their result line and nothing else
        lines = probe["stdout"].splitlines()
        assert len(lines) == 1 and lines[0].startswith("FEA_DOCTOR_RESULT "), (name, lines)
        assert "warp" not in probe["stderr"].lower(), name
    if engine in WARP_ENGINES:
        level, default = seen["log_level"]
        assert level == default  # Warp's own level is untouched


@pytest.mark.gpu
def test_device_order_is_set_before_cuda_starts(child):
    engine, seen, _, _ = child
    expected = {"fem_gpu": {"warp", "cupy"}, "matfree": {"warp", "cupy"}, "quality_gpu": {"warp"}, "thickness": {"warp"},
                "gpus": {"nvcuda"}, "doctor": {"nvcuda"}}  # fmt: skip
    assert expected[engine] <= set(seen["order_at_load"])
    assert set(seen["order_at_load"].values()) == {"PCI_BUS_ID"}
    if engine == "doctor":
        assert seen["env_as_found"] is None  # the runtime area reports the environment before list_gpus set it
        assert seen["probes"]["deep.cupy"]["checks"]["deep.device_order"][0] == "pass"


@pytest.mark.gpu
def test_engine_runs_on_the_configured_card(child):
    engine, seen, _, _ = child
    if engine in WARP_ENGINES:
        assert seen["devices"], "no device was recorded"
        for card, used in seen["devices"].items():  # the machine's own setting, then FEA_GPU_DEVICE=0
            assert used == [f"cuda:{card}"], (card, used)
        assert seen["devices_for_cuda"] == seen["devices"]  # "cuda" is the configured card, not card 0
        assert seen["missing_card"] == ["InputError", "InputError"]  # device=99 and "cuda:99"
    elif engine == "doctor":
        assert seen["device"] == settings().gpu_device
        for name, probe in seen["probes"].items():
            for check, (status, message) in probe["checks"].items():
                assert status == "pass", (name, check, message)
        assert f"cuda:{seen['device']}" in seen["probes"]["deep.warp"]["checks"]["deep.warp.fp64"][1]
    else:
        assert seen["cards"] == list(range(len(seen["cards"]))) and seen["cards"]


@pytest.mark.gpu
def test_importing_an_engine_loads_neither_warp_nor_cupy(child):
    engine, seen, _, _ = child
    assert seen["loaded_by_import"] == []
    if engine == "doctor":
        assert seen["loaded_at_end"] == []  # its probes run in processes of their own


@pytest.mark.parametrize("path", ENGINE_FILES)
def test_engines_hold_no_private_start_up(path):
    text = (SRC / "fea" / path).read_text(encoding="utf-8")
    private = re.findall(r"^\s*(?:import|from) (?:warp|cupy)\b.*$|\bwp\.init\(.*$|\blog_level\b.*$|\bapply_runtime_env\(\)\s*$", text, re.M)
    assert private == []
    if path != "engine/doctor.py":  # the doctor reports on the environment; the others take the card from ``Settings``
        assert "environ" not in text


# ------------------------------------------------------------------------------ naming a card
@pytest.fixture
def set_card(monkeypatch):
    """``set_card("0")`` restarts the settings with that ``FEA_GPU_DEVICE``."""

    def use(value: str) -> None:
        monkeypatch.setenv("FEA_GPU_DEVICE", value)
        settings.cache_clear()

    yield use
    monkeypatch.undo()
    settings.cache_clear()


@pytest.mark.parametrize("device", ["cuda1", "cuda 1", "cuda-1", "cuda:", "cuda:x", "cuda:-1", "cuda:1.0", "cudax", "1", "tpu", "cpu", "", [1]])
def test_a_malformed_device_name_is_an_input_error(device):
    for call in (gpu.resolve_device, gpu.device_name):
        with pytest.raises(InputError, match="unknown GPU device") as err:
            call(device)
        for form in ("None", '"cuda"', '"cuda:1"', "a card number"):
            assert form in err.value.hint


@pytest.mark.gpu
@pytest.mark.parametrize("device", [99, -1, "cuda:99"])
def test_a_named_card_must_exist(device):
    with pytest.raises(InputError, match="does not exist"):
        gpu.resolve_device(device)


@pytest.mark.gpu
def test_cuda_means_the_configured_card(set_card):
    default = settings().gpu_device
    for device in (None, "cuda", " CUDA "):
        assert gpu.resolve_device(device) == default and gpu.device_name(device) == f"cuda:{default}"
    assert gpu.resolve_device(0) == gpu.resolve_device("cuda:0") == 0
    for card in range(gpu.warp().get_cuda_device_count()):
        set_card(str(card))
        assert gpu.resolve_device("cuda") == gpu.resolve_device() == card


@pytest.mark.gpu
def test_a_configured_card_that_does_not_exist_warns_and_fails_the_doctor(set_card, caplog):
    from fea.engine.doctor import run_doctor

    set_card("99")
    for device in (None, "cuda"):
        caplog.clear()
        with caplog.at_level("WARNING", logger="fea.core.gpu"):
            assert gpu.device_name(device) == "cuda:0"
        assert "gpu_device 99 does not exist; using cuda:0" in caplog.text
    report = run_doctor(areas=["gpu"])
    check = report.check("gpu.compute_device")
    assert check.status == report.status == "fail"
    assert "99" in check.message and "falls back to GPU 0" in check.message and "gpu_device" in check.hint


# ------------------------------------------------------------------------------ the off switch
def test_gpu_device_is_a_card_or_none(monkeypatch, tmp_path):
    """The environment wins over machine.toml, which wins over the default, for a card number and for "none"."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    monkeypatch.setenv("FEA_ROOT", str(tmp_path))
    monkeypatch.setattr("fea.core.config._nvml_cards", lambda: (True, False))  # nothing set: card 1, without a display
    monkeypatch.delenv("FEA_GPU_DEVICE", raising=False)
    cases = [  # machine.toml, FEA_GPU_DEVICE, the setting
        ("", None, 1), ("", "", 1), ("", "0", 0), ("", "3", 3), ("", "none", None), ("", " None ", None),
        ("gpu_device = 0", None, 0), ("gpu_device = 'none'", None, None), ("gpu_device = 'none'", "2", 2),
        ("gpu_device = 2", "none", None),
    ]  # fmt: skip
    try:
        for toml, env, want in cases:
            (tmp_path / "machine.toml").write_text(toml, encoding="utf-8")
            monkeypatch.delenv("FEA_GPU_DEVICE", raising=False)
            if env is not None:
                monkeypatch.setenv("FEA_GPU_DEVICE", env)
            project_root.cache_clear()
            settings.cache_clear()
            assert settings().gpu_device == want, (toml, env)
            assert gpu.gpu_allowed() is (want is not None), (toml, env)
    finally:
        monkeypatch.undo()
        project_root.cache_clear()
        settings.cache_clear()


def test_switched_off_every_way_to_a_gpu_raises():
    """Nothing is loaded, the card numbers stay as they are, and Warp's CPU device still works."""
    code = """
import sys; sys.path.insert(0, sys.argv[1])
import numpy as np
from fea.core import gpu
from fea.core.config import settings
from fea.core.errors import ToolMissingError
from fea.core.materials import get_material
from fea.core.testing import box_mesh
from fea.fem import gpu as assembly, matfree
from fea.mesh import quality_gpu, thickness

mesh, mats = box_mesh((1.0, 1.0, 1.0), (2, 2, 2)), {1: get_material("steel")}
V, T, _ = thickness.surface_from_mesh(mesh)
assert settings().gpu_device is None and not gpu.gpu_allowed() and not gpu.cuda_available()

def refused():
    for call in (
        gpu.warp, gpu.cupy, gpu.resolve_device, lambda: gpu.resolve_device("cuda"), lambda: gpu.resolve_device("cuda:0"),
        lambda: gpu.resolve_device(1), gpu.device_name,
        lambda: assembly.assemble_stiffness(mesh, mats), lambda: assembly.assemble_stiffness(mesh, mats, device=0),
        lambda: matfree.StiffnessOperator(mesh, mats), lambda: quality_gpu.raw_measures(mesh.nodes, mesh.tets),
        lambda: thickness.thickness_map(V, T, device="cuda"), lambda: thickness.thickness_map(V, T, device=0),
    ):
        try:
            call()
        except ToolMissingError as exc:
            assert exc.message == "GPU use is switched off for this process" and exc.code == "tool_missing", exc
            assert "FEA_GPU_DEVICE" in exc.hint
        else:
            raise AssertionError("no error")

refused()
assert not {"warp", "cupy"} & set(sys.modules)

thickness.AUTO_NUMPY_MAX_PAIRS = 0  # so that None picks Warp's CPU device, as it does for a large surface
tmap = thickness.thickness_map(V, T)
want = thickness.thickness_map(V, T, device="numpy")
assert tmap.device == "cpu" and np.allclose(tmap.thickness, want.thickness, rtol=1e-6, atol=0.0)
wp = gpu.warp(cpu_only=True)
assert wp.get_device().is_cpu and wp.zeros(1).device.is_cpu  # an array made without a device
assert not any(card.has_context for card in wp.get_cuda_devices())
refused()  # Warp is loaded now; the switch still holds
"""
    assert _python(code, SRC, env={"FEA_GPU_DEVICE": "none"}).stdout == ""


@pytest.mark.gpu
def test_the_switch_is_read_on_every_call(set_card):
    wp = gpu.warp()  # started, then switched off and on again
    set_card("none")
    for call in (gpu.warp, gpu.cupy, gpu.resolve_device):
        with pytest.raises(ToolMissingError, match="switched off"):
            call()
    assert gpu.warp(cpu_only=True) is wp
    set_card("0")
    assert gpu.warp() is wp and gpu.device_name("cuda") == "cuda:0"


@pytest.mark.gpu
def test_the_doctor_reports_a_gpu_that_is_switched_off(set_card):
    from fea.engine import doctor

    set_card("none")
    report = doctor.run_doctor(areas=["gpu"])
    check = report.check("gpu.compute_device")
    assert check.status == "info" and "switched off by FEA_GPU_DEVICE" in check.message and check.value == "none"
    assert report.check("gpu.cards").status == "pass" and report.facts["settings.gpu_device"] is None
    ctx = doctor._Ctx(settings=settings(), tools_lock={}, machine={}, cards=doctor._nvml_cards()[2])
    skipped = [task().checks[0] for task in doctor._deep_tasks(ctx)[:3]]
    assert [c.name for c in skipped] == ["deep.warp", "deep.cupy", "deep.cudss"]
    assert all(c.status == "info" and "switched off" in c.message for c in skipped)


# ------------------------------------------------------------------------------ the doctor's import
def test_importing_the_doctor_loads_no_numpy_and_no_gpu_library():
    """Every command-line call imports it (``fea.commands.system`` does)."""
    code = """
import sys; sys.path.insert(0, sys.argv[1])
import fea.engine.doctor, fea.commands.system
loaded = {"numpy", "scipy", "warp", "cupy", "nvmath", "pynvml"} & set(sys.modules)
assert not loaded, loaded
"""
    _python(code, SRC)


def test_the_doctor_uses_the_shared_status_values():
    from fea.core import results
    from fea.engine import doctor

    assert doctor.Status == results.Status
    check = doctor.DoctorCheck(area="gpu", name="gpu.x", status="warn", message="m", value=2).to_check()
    assert isinstance(check, results.Check) and (check.name, check.status, check.value) == ("gpu.x", "warn", 2)


@pytest.mark.parametrize(("inherited", "status", "says"), [
    (None, "info", "sets it to '4294967296'"),
    ("268435456", "info", "raises it to 4294967296"),  # a smaller machine-wide size does not reach the engine
    ("lots", "info", "raises it to 4294967296"),
    ("4294967296", "pass", "CUDA_CACHE_MAXSIZE=4294967296"),
    ("8589934592", "pass", "CUDA_CACHE_MAXSIZE=8589934592"),
])  # fmt: skip
def test_the_doctor_says_what_happens_to_the_kernel_cache_size(monkeypatch, inherited, status, says):
    from fea.core.config import apply_runtime_env
    from fea.engine import doctor

    name = "CUDA_CACHE_MAXSIZE"
    monkeypatch.setattr(doctor, "_persistent_env", lambda name: (None, ""))
    for key in (*RUNTIME_ENV, "WARP_CACHE_PATH"):  # recorded, so that undo restores what apply_runtime_env sets
        monkeypatch.setenv(key, os.environ.get(key, ""))
        monkeypatch.delenv(key)
    if inherited is not None:
        monkeypatch.setenv(name, inherited)
    check = doctor.run_doctor(areas=["runtime"]).check(f"runtime.env.{name}")
    assert check.status == status and says in check.message and "never overrides" not in check.message + check.hint
    apply_runtime_env()
    assert os.environ[name] == ("8589934592" if inherited == "8589934592" else RUNTIME_ENV[name])  # as the message says


# ------------------------------------------------------------------------------ start-up of fea.core.gpu itself
def test_without_a_gpu_the_error_says_so():
    code = """
import sys; sys.path.insert(0, sys.argv[1])
from fea.core import gpu
from fea.core.errors import ToolMissingError
from fea.mesh import thickness
assert not gpu.cuda_available()
for call in (gpu.resolve_device, lambda: gpu.device_name(0), lambda: thickness._resolve_device("cuda", 1)):
    try:
        call()
    except ToolMissingError as exc:
        assert "no CUDA device" in str(exc)
    else:
        raise AssertionError("no error")
assert thickness._resolve_device(None, 10**9) == "cpu"  # the thickness map has a CPU path
"""
    assert _python(code, SRC, env={"CUDA_VISIBLE_DEVICES": "-1"}).stdout == ""


@pytest.mark.gpu
def test_warp_messages_go_to_the_warp_logger():
    code = """
import logging, sys; sys.path.insert(0, sys.argv[1])
messages = []
class Keep(logging.Handler):
    def emit(self, record):
        messages.append((record.levelname, record.getMessage()))
logging.getLogger("warp").addHandler(Keep()); logging.getLogger("warp").setLevel("DEBUG")
from fea.core import gpu
wp = gpu.warp()
assert any(level == "DEBUG" and "initialized" in text for level, text in messages), messages
wp._src.logger.log_warning("a warning")
assert messages[-1] == ("WARNING", "a warning")
assert wp.config.log_level == wp.LOG_INFO
"""
    run = _python(code, SRC)
    assert run.stdout == "" and run.stderr == ""


@pytest.mark.gpu
def test_the_banner_is_not_built_when_no_one_reads_it():
    """Warp queries every card to build its banner (0.2 to 0.3 s with two GPUs); its log level is restored after."""
    code = """
import logging, sys; sys.path.insert(0, sys.argv[1])
import warp
from fea.core import gpu
seen = []
gpu._WarpLog.info = lambda self, message: seen.append(message)
wp = gpu.warp()
assert seen == [] and wp.config.log_level == wp.LOG_INFO
"""
    assert _python(code, SRC, env={"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}).stdout == ""


@pytest.mark.gpu
def test_a_logger_the_application_installed_is_kept():
    code = """
import sys; sys.path.insert(0, sys.argv[1])
import warp
class Mine:
    seen = []
    def debug(self, message): self.seen.append(message)
    info = error = debug
    def warning(self, message, category=None, stacklevel=1): self.seen.append(message)
mine = Mine(); warp.set_logger(mine)
from fea.core import gpu
assert gpu.warp().get_logger() is mine and any("initialized" in m for m in mine.seen)
"""
    assert _python(code, SRC, env={"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}).stdout == ""


@pytest.mark.gpu
def test_a_warp_without_a_pluggable_logger_is_kept_quiet_by_level():
    code = """
import sys; sys.path.insert(0, sys.argv[1])
import warp
del warp.set_logger, warp.get_logger
from fea.core import gpu
assert gpu.warp().config.log_level == warp.LOG_WARNING
"""
    run = _python(code, SRC, env={"CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
    assert run.stdout == "" and "initialized" not in run.stderr


@pytest.mark.gpu
def test_threads_that_start_warp_together_share_one_runtime():
    """Warp's own start-up is not thread-safe: unlocked, eight threads build eight runtimes."""
    code = """
import sys, threading; sys.path.insert(0, sys.argv[1])
from fea.core import gpu
from fea.core.config import apply_runtime_env
apply_runtime_env()
import warp._src.context as context
built, Real = [], context.Runtime
class Counting(Real):
    def __init__(self, *args, **kwargs):
        built.append(1)
        super().__init__(*args, **kwargs)
context.Runtime = Counting
gate, names = threading.Barrier(8), []
def go():
    gate.wait()
    names.append(gpu.device_name())
threads = [threading.Thread(target=go) for _ in range(8)]
for t in threads: t.start()
for t in threads: t.join()
assert len(built) == 1 and len(names) == 8 and len(set(names)) == 1, (built, names)
"""
    _python(code, SRC)


@pytest.mark.gpu
@pytest.mark.parametrize("engine", WARP_ENGINES)
def test_threads_that_use_an_engine_first_together_share_its_kernels(engine):
    """Unlocked, each thread defines its own kernels (one engine then failed until the process ended), and threads
    that touch a card first together can hang in Warp. The runs then give what a run alone gives."""
    code = r"""
import faulthandler, importlib, sys, threading; sys.path.insert(0, sys.argv[1])
faulthandler.dump_traceback_later(120, exit=True)  # a hang fails the test
import numpy as np
from fea.core.materials import get_material
from fea.core.testing import box_mesh

engine, module = sys.argv[2:4]
mod = importlib.import_module(module)
mesh, mats = box_mesh((1.0, 1.0, 1.0), (2, 2, 2)), {1: get_material("steel")}
if engine == "fem_gpu":
    from fea.fem.gpu import kernels
    builders = [lambda: kernels.kernels("float64"), kernels.structure_kernels]
    run = lambda: mod.assemble_stiffness(mesh, mats).data
elif engine == "matfree":  # without a graph: while one thread captures, Warp refuses the others' work on that card
    builders = [mod._setup_kernels, lambda: mod._kernels("float64")]
    x = np.arange(3.0 * mesh.n_nodes)
    run = lambda: mod.StiffnessOperator(mesh, mats, use_graph=False).matvec(x)
elif engine == "quality_gpu":
    builders = [mod._kernel]
    run = lambda: np.concatenate([np.ravel(v) for v in mod.raw_measures(mesh.nodes, mesh.tets).values()])
else:
    builders = [mod._kernels]
    V, T, _ = mod.surface_from_mesh(mesh)
    run = lambda: mod.thickness_map(V, T, device="cuda").thickness

gate, sets, results, errors = threading.Barrier(8), [], [], []
def go():
    gate.wait()
    try:
        sets.append([build() for build in builders])
        results.append(np.asarray(run()))
    except Exception as exc:
        errors.append(repr(exc))
threads = [threading.Thread(target=go) for _ in range(8)]
for t in threads: t.start()
for t in threads: t.join()
assert errors == [] and len(results) == 8, errors
for made in zip(*sets):
    assert len({id(k) for k in made}) == 1, "threads defined kernels of their own"
alone = np.asarray(run())
assert all(np.array_equal(r, alone, equal_nan=True) for r in results)
"""
    _python(code, SRC, engine, ENGINES[engine])


@pytest.mark.gpu
def test_threads_that_read_arrays_back_together_leave_the_card_its_stream():
    """``array.numpy()`` makes the default stream current for the copy and puts back the one it found. Threads that
    overlapped put them back in the wrong order: the card's own stream was destroyed while in use (now and then an
    access violation in a thread inside the switch), and the process ran on the default stream from then on."""
    code = """
import faulthandler, sys, threading; sys.path.insert(0, sys.argv[1])
faulthandler.dump_traceback_later(120, exit=True)  # a hang fails the test
from fea.core import gpu
wp = gpu.warp()
name = gpu.device_name()
device = wp.get_device(name)
own = int(device.stream.cuda_stream)  # the number, not the object: a reference would keep the stream alive
gate = threading.Barrier(8)
def go():
    x = wp.ones(1000, dtype=wp.float64, device=name)
    gate.wait()
    for _ in range(50):
        assert float(x.numpy().sum()) == 1000.0
threads = [threading.Thread(target=go) for _ in range(8)]
for t in threads: t.start()
for t in threads: t.join()
now = device.stream.cuda_stream
assert now and int(now) == own, f"the card's current stream is now {now!r}"
with wp.ScopedStream(device.null_stream), wp.ScopedStream(device.null_stream):  # one thread may nest them
    assert device.stream is device.null_stream
assert int(device.stream.cuda_stream) == own
"""
    _python(code, SRC)


FIRST_LAUNCH = r"""
import collections, faulthandler, importlib, sys, threading; sys.path.insert(0, sys.argv[1])
faulthandler.dump_traceback_later(120, exit=True)  # a hang fails the test
import numpy as np
from fea.core import gpu
from fea.core.materials import get_material
from fea.core.testing import box_mesh

wp = gpu.warp()
from warp._src import context

made, unloaded = collections.Counter(), collections.Counter()
init, drop = context.ModuleExec.__init__, context.ModuleExec.__del__
def counted_init(self, handle, module_hash, *args, **kwargs):
    init(self, handle, module_hash, *args, **kwargs)
    self.counted = module_hash
    made[module_hash] += 1
def counted_drop(self):
    if getattr(self, "counted", None) is not None and self.handle is not None:
        unloaded[self.counted] += 1
    drop(self)
context.ModuleExec.__init__, context.ModuleExec.__del__ = counted_init, counted_drop

engine, module = sys.argv[2:4]
mod = importlib.import_module(module)
mesh, mats = box_mesh((1.0, 1.0, 1.0), (2, 2, 2)), {1: get_material("steel")}
if engine == "fem_gpu":
    run = lambda: mod.assemble_stiffness(mesh, mats).data
elif engine == "matfree":
    x = np.arange(3.0 * mesh.n_nodes)
    run = lambda: mod.StiffnessOperator(mesh, mats, use_graph=False).matvec(x)
elif engine == "quality_gpu":
    run = lambda: np.concatenate([np.ravel(v) for v in mod.raw_measures(mesh.nodes, mesh.tets).values()])
else:
    V, T, _ = mod.surface_from_mesh(mesh)
    run = lambda: mod.thickness_map(V, T, device="cuda").thickness

gate, results = threading.Barrier(8), []
def go():
    gate.wait()
    results.append(np.asarray(run()))
threads = [threading.Thread(target=go) for _ in range(8)]
for t in threads: t.start()
for t in threads: t.join()
assert len(results) == 8 and made, (len(results), made)
assert set(made.values()) == {1} and not unloaded, f"loaded {dict(made)}, unloaded while in use {dict(unloaded)}"
"""


@pytest.mark.gpu
@pytest.mark.parametrize("engine", WARP_ENGINES)
def test_threads_that_launch_a_kernel_first_together_load_its_module_once(engine):
    """Warp loads a module on a card without a lock: each of eight threads loaded a copy of its own, seven were
    unloaded while kernels launched from them could still be queued, and all wrote the kernel into one native table
    that has no lock. Now and then a process died there with a corrupted heap or an access violation."""
    _python(FIRST_LAUNCH, SRC, engine, ENGINES[engine])


def test_the_first_launch_is_shared_without_reaching_into_a_warp_that_differs(monkeypatch, caplog):
    """The two places are Warp's own, not its public names: with another Warp the start goes on and says so."""
    import types

    class Module:
        def load(self, device):
            return ("loaded", device)

    class ModuleExec:
        def get_kernel_hooks(self, kernel):
            return ("hooks", kernel)

    known = types.SimpleNamespace(Module=Module, ModuleExec=ModuleExec)
    monkeypatch.setitem(sys.modules, "warp", types.SimpleNamespace())  # the real one is not loaded for this
    monkeypatch.setitem(sys.modules, "warp._src", types.SimpleNamespace(context=known))
    monkeypatch.setitem(sys.modules, "warp._src.context", known)
    gpu._share_first_launch(None)
    module = Module()
    assert module.load("cuda:1") == ("loaded", "cuda:1") and ModuleExec().get_kernel_hooks("k") == ("hooks", "k")
    assert Module.load.__name__ == "load" and "_fea_load_lock" in vars(module)  # one lock per module, made on first use
    other = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "warp._src", types.SimpleNamespace(context=other))
    monkeypatch.setitem(sys.modules, "warp._src.context", other)
    with caplog.at_level("WARNING", logger="fea.core.gpu"):
        gpu._share_first_launch(None)
    assert "could not be made safe for threads" in caplog.text


@pytest.mark.gpu
def test_threads_that_touch_a_card_first_together_do_not_hang():
    """Warp creates a card's context and streams on first use, unlocked: eight threads at once can hang there."""
    code = """
import faulthandler, sys, threading; sys.path.insert(0, sys.argv[1])
faulthandler.dump_traceback_later(60, exit=True)  # a hang fails the test
from fea.core import gpu
wp = gpu.warp()
gate, sums = threading.Barrier(8), []
def go():
    gate.wait()
    sums.append(float(wp.ones(1000, dtype=wp.float64, device=gpu.device_name()).numpy().sum()))
threads = [threading.Thread(target=go) for _ in range(8)]
for t in threads: t.start()
for t in threads: t.join()
assert sums == [1000.0] * 8, sums
"""
    _python(code, SRC)


# ------------------------------------------------------------------------------ shared rule sizes
def test_gpu_assemblies_use_the_shared_rule_sizes():
    from fea.fem import gpu as assembly
    from fea.fem import matfree, shape

    def default(fn):
        return inspect.signature(fn).parameters["rule_points"].default

    assert default(assembly.assemble_stiffness) == default(matfree.StiffnessOperator) == shape.STIFFNESS_RULE_POINTS
    assert default(assembly.assemble_conductivity) == default(matfree.ConductivityOperator) == shape.CONDUCTIVITY_RULE_POINTS
    assert default(assembly.assemble_geometric_stiffness) == shape.GEOMETRIC_RULE_POINTS
    assert default(assembly.assemble_mass) == shape.MASS_RULE_POINTS
    # the memory estimate assumes the rule the assembly of that kind uses
    sizes = {"stiffness": shape.STIFFNESS_RULE_POINTS, "conductivity": shape.CONDUCTIVITY_RULE_POINTS,
             "mass": shape.MASS_RULE_POINTS, "geometric": shape.GEOMETRIC_RULE_POINTS}  # fmt: skip
    for kind, points in sizes.items():
        assert assembly.estimate_device_memory(10_000, 15_000, kind=kind) == assembly.estimate_device_memory(
            10_000, 15_000, kind=kind, rule_points=points), kind  # fmt: skip
