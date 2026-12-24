"""Picture commands through the real engine service: VTK stays out of the engine process, and a killed helper is no disaster.

The engine runs in a process of its own, because this test process has VTK loaded already.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
SRC = HERE.parents[2] / "src"

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="the helper sits in a Windows job object")

_ENGINE = """
import json, sys, threading, time
sys.path[:0] = sys.argv[1:3]
import psutil
from stored_results import fill
from fea.core.errors import FeaError
from fea.core.workspace import Workspace
from fea.core.study import StudySpec, resolve_study
from fea.engine.registry import ImageOutput, command
from fea.engine.scheduler import make_lanes
from fea.engine.service import EngineService, heavy_loaded
from fea.viz import helper, run_picture
from pydantic import BaseModel


class SetupArgs(BaseModel):
    path: str


@command("vtest.setup", summary="A short command that draws a setup, as setup.render does.", input=SetupArgs, output=ImageOutput, read_only=False)
def setup(ctx, args):
    info = run_picture("render_setup", mesh, study, args.path, view="auto", size=(320, 240), check_cancelled=ctx.check_cancelled)
    out["setup"] = [info.kind, sorted(info.data["tags_drawn"]), info.data["summary"]["totals"]["applied_force"]]
    return ImageOutput(path=info.path, width=info.width, height=info.height)


ws = fill(Workspace(sys.argv[3]).ensure()).ws
small = {"width": 320, "height": 240}
stress = {"result_id": "res_static", "field": "stress.von_mises", **small}
calls = [("render.field", stress), ("render.field", {**stress, "clip": "x"}), ("render.views", stress),
         ("render.vectors", {"result_id": "res_static", "step": 0, "field": "reaction_force", **small}),
         ("render.field", {"result_id": "res_modal", "field": "displacement.magnitude", **small}),
         ("results.export_vtu", {"result_id": "res_static"})]
out = {"files": [], "errors": []}
from fea.results.store import load_mesh

mesh = load_mesh(ws, "res_static")
study = resolve_study(StudySpec.model_validate({
    "name": "check", "type": "static", "materials": [{"material": "steel"}], "supports": [{"kind": "fixed", "faces": {"by": "id", "ids": [1]}}],
    "loads": [{"kind": "force", "faces": {"by": "id", "ids": [2]}, "vector": [0, 0, -1000]}]}), lambda s: sorted(s.ids), lambda s: [1])
with EngineService(ws, lanes=make_lanes(1, 1, pin=False)) as engine:
    out["files"].append(engine.call("vtest.setup", {"path": str(ws.root / "setup.png")}).path)
    for name, args in calls:
        answer = engine.call(name, args)
        out["files"].append(answer.path if name == "results.export_vtu" else answer.image.path)
    try:
        engine.call("render.field", {**stress, "value_range": [2.0, 1.0]})
    except FeaError as exc:
        out["errors"].append(exc.code)
    out["starts"], out["helper"] = helper._HELPER.starts, helper._HELPER.pids
    for pid in out["helper"]:
        psutil.Process(pid).kill()
    engine.call("render.field", stress)  # a new helper, without a word
    out["restarts"] = helper._HELPER.starts
    job = engine.wait(engine.submit("render.modes", {"result_id": "res_modal", "steps": [0], "n_frames": 4, **small}).id, timeout=120)
    out["job"] = job.state
    out["heavy"] = heavy_loaded()
    out["vtk_modules"] = [name for name in sys.modules if name.partition(".")[0] in ("vtk", "vtkmodules", "pyvista")]
    out["last_helper"] = helper._HELPER.pids
print(json.dumps(out))
"""


def test_picture_commands_never_load_vtk_in_the_engine(tmp_path, can_render):
    done = subprocess.run([sys.executable, "-c", _ENGINE, str(SRC), str(HERE.parent), str(tmp_path / "ws")], capture_output=True, text=True, timeout=180,
                          creationflags=subprocess.CREATE_NO_WINDOW)
    assert done.returncode == 0, done.stderr[-3000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["vtk_modules"] == [] and out["heavy"] == []
    assert out["setup"] == ["setup", ["L1", "S1"], pytest.approx([0.0, 0.0, -1000.0])]
    assert len({*out["files"]}) == 7 and all(Path(p).stat().st_size > 1000 for p in out["files"])
    assert out["starts"] == 1 and out["restarts"] == 2 and out["job"] == "succeeded"
    import psutil

    assert not any(psutil.pid_exists(p) for p in out["last_helper"])  # it went with the engine
