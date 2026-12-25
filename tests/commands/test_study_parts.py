"""The part, the studies and the helpers shared by the tests of the study, materials and set-up commands, and
tests of the commands as they are registered: flags, schemas, help index, and what loading them costs.

The part is the fixture ``cantilever_bar`` (100 x 10 x 10 mm along x, faces named ``fixed`` at x = 0 and ``load`` at
x = 100 mm), written as a STEP file by OpenCascade, imported and meshed once for the whole session.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from mesh_shop import bring_in, go
from stored_results import checked

import fea.commands.materials
import fea.commands.render
import fea.commands.results
import fea.commands.setup
import fea.commands.study  # noqa: F401 - registers the commands
from fea.core.workspace import Workspace
from fea.engine.local import LocalEngine
from fea.engine.registry import command_schemas, get_command, load_commands

# ---- the bar, SI
LENGTH, SIDE = 0.1, 0.01
AREA, INERTIA = SIDE * SIDE, SIDE**4 / 12
E_STEEL, NU_STEEL, RHO_STEEL, K_STEEL = 210e9, 0.3, 7850.0, 50.0  # the library's 'steel'
TIP_FORCE = 100.0  # N, downwards
FIXED = {"kind": "fixed", "faces": {"by": "name", "names": ["fixed"]}}
TIP_LOAD = {"kind": "force", "faces": {"by": "name", "names": ["load"]}, "vector": [0, 0, "-100 N"]}

SHORT = ("study.create", "study.list", "study.get", "study.update", "study.copy", "study.delete", "study.diff", "study.check",
         "materials.list", "materials.get", "materials.check", "setup.render")
JOBS = ("study.run", "study.mesh_series")
EVERY = (*SHORT, *JOBS)
READ_ONLY = ("study.list", "study.get", "study.diff", "study.check", "materials.list", "materials.get", "materials.check")
#: An MCP client gets no text copy of a longer answer; the study answers aim at half of that.
AIM_CHARS = 10_000

_SHOP: SimpleNamespace | None = None


def study_shop(tmp_path_factory) -> SimpleNamespace:
    """One workspace for the study tests of a session: the bar imported and meshed at the quick dial (about 4 s, once)."""
    global _SHOP
    if _SHOP is None:
        folder = tmp_path_factory.mktemp("study_shop")
        ws = Workspace(folder / "ws").ensure()
        bar = bring_in(ws, folder, ["cantilever_bar"])["cantilever_bar"]
        mesh = go(ws, "mesh.generate", geometry_id=bar, fidelity="quick")
        assert mesh.usable == "yes"
        _SHOP = SimpleNamespace(ws=ws, folder=folder, bar=bar, mesh=mesh.mesh_id)
    return _SHOP


def own_copy(shop: SimpleNamespace, folder: Path) -> SimpleNamespace:
    """A copy of the shared workspace for a test that adds meshes or deletes things."""
    root = folder / "ws"
    shutil.copytree(shop.ws.root, root, ignore=shutil.ignore_patterns("engine.lock", "studies", "results"))
    return SimpleNamespace(ws=Workspace(root).ensure(), folder=folder, bar=shop.bar, mesh=shop.mesh)


def ask(ws: Workspace, name: str, /, **args):
    """A short command through ``LocalEngine``, as every interface calls it: arguments validated, the answer strict JSON."""
    return checked(LocalEngine(ws).call(name, args))


def job(ws: Workspace, name: str, /, timeout: float = 300.0, **args):
    """A command as a job through ``LocalEngine``; returns the finished job record and its progress events."""
    with LocalEngine(ws) as engine:
        done = engine.wait(engine.submit(name, args).id, timeout=timeout)
        events = [e for e in engine.events(done.id) if e.kind == "progress"]
    return done, events


def bar_study(shop: SimpleNamespace, name: str = "Cantilever tip load", kind: str = "static", **more) -> str:
    """A study of the bar: steel, held at x = 0, 100 N downwards at the tip. Returns its id."""
    made = ask(shop.ws, "study.create", name=name, type=kind, geometry_id=shop.bar, material="steel")
    ask(shop.ws, "study.update", study_id=made.study_id, add={"supports": [FIXED], "loads": [TIP_LOAD]}, **more)
    return made.study_id


def chars(out) -> int:
    return len(json.dumps(out.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"), allow_nan=False))


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    return study_shop(tmp_path_factory)


# ------------------------------------------------------------------------------------------ registry
def test_registered_with_honest_flags_and_valid_schemas():
    jsonschema = pytest.importorskip("jsonschema")
    for name in EVERY:
        spec = get_command(name)
        assert spec.summary.endswith(".") and len(spec.summary) < 120 and spec.summary.count(". ") == 0, (name, spec.summary)
        assert spec.description, name
        assert spec.long_running == (name in JOBS), name
        assert spec.read_only == (name in READ_ONLY), name
        assert spec.is_destructive == (name == "study.delete"), name  # everything else that writes only adds
        assert not spec.gpu and not spec.exclusive, name  # a lane is asked for per job, never for the command as a whole
        for model, mode in ((spec.input_model, "validation"), (spec.output_model, "serialization")):
            jsonschema.Draft202012Validator.check_schema(model.model_json_schema(mode=mode))
        for field, prop in spec.input_model.model_json_schema().get("properties", {}).items():
            assert prop.get("description") or field in ("name",), f"{name}.{field} has no description"
    assert get_command("study.run").gpu_for is not None
    assert get_command("setup.render").idempotent and "render" in get_command("setup.render").tags


def test_every_command_module_is_found_without_a_list():
    found = load_commands()
    assert set(EVERY) <= set(found)
    assert {found[name].handler.__module__ for name in EVERY} == {"fea.commands.study", "fea.commands.study_series", "fea.commands.materials",
                                                                 "fea.commands.setup"}


def test_the_help_index_reads_them_from_source():
    """``fea --help`` lists commands without importing anything: names, summaries and the job flag must be literals."""
    from fea.interfaces.cli import static_index

    index = {e.name: e for e in static_index()}
    for name in EVERY:
        assert index[name].summary == get_command(name).summary and index[name].long_running == (name in JOBS), name


def test_the_decision_comes_first_in_the_answers_that_carry_one():
    assert list(get_command("study.check").output_model.model_fields)[:2] == ["can_run", "verdict"]
    assert list(get_command("study.run").output_model.model_fields)[:2] == ["result_id", "verdict"]
    assert next(iter(get_command("materials.check").output_model.model_fields)) == "valid"


def test_schema_sizes_are_known():
    """The typed pieces of the contract make study.update the largest input schema of the platform; the size is printed, and bounded."""
    sizes = {}
    for name in EVERY:
        given, answer = command_schemas(get_command(name), titles=False)
        sizes[name] = (len(json.dumps(given, separators=(",", ":"))), len(json.dumps(answer, separators=(",", ":"))))
    print("\nschema characters (input, output):", sizes)
    # the study contract is about 52,000: every option says what it does and its default (8,000), and the 95 options of the
    # engines are listed one by one in solver.extra (11,000), which is the only place where an agent can read them
    assert sizes["study.update"][0] < 70_000
    assert all(size[0] < 8_000 for name, size in sizes.items() if name != "study.update")


_LIGHT = """
import json, sys
from fea.core.workspace import Workspace
from fea.engine.registry import LocalContext, call, load_commands
from fea.engine.service import heavy_loaded

load_commands()
ws, bar, mesh = Workspace(sys.argv[1]), sys.argv[2], sys.argv[3]
go = lambda _name, **args: call(_name, args, LocalContext(ws))
made = go("study.create", name="light", type="static", geometry_id=bar, material="steel")
go("study.update", study_id=made.study_id, add={"supports": [{"kind": "fixed", "faces": {"by": "name", "names": ["fixed"]}}],
                                               "loads": [{"kind": "pressure", "faces": {"by": "extreme", "direction": [1, 0, 0]}, "magnitude": "2 MPa"}]})
verdict = go("study.check", study_id=made.study_id, mesh_id=mesh).can_run
go("study.get", study_id=made.study_id), go("study.list"), go("study.diff", study_id=made.study_id)
copy = go("study.copy", study_id=made.study_id)
needs_gpu = load_commands()["study.run"].needs_gpu(load_commands()["study.run"].input_model(study_id=made.study_id, mesh_id=mesh))
go("study.delete", study_id=copy.study_id), go("study.delete", study_id=made.study_id)
go("materials.list"), go("materials.get", name="copper"), go("materials.check", material={"name": "x", "youngs_modulus": "1 GPa", "poisson_ratio": 0.3, "density": 1000})
print(json.dumps({"heavy": heavy_loaded(), "verdict": verdict, "needs_gpu": needs_gpu}))
"""


def test_the_short_commands_load_no_heavy_package(shop):
    """What the engine process pays for the short study commands: no OpenCascade, Gmsh, VTK, Warp or CuPy, also after they ran."""
    done = subprocess.run([sys.executable, "-c", _LIGHT, str(shop.ws.root), shop.bar, shop.mesh], capture_output=True, text=True, timeout=180,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert done.returncode == 0, done.stderr[-3000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out == {"heavy": [], "verdict": "yes", "needs_gpu": False}
