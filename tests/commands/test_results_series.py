"""results.export_series: one .vtu per step and the index that ParaView opens, read back with VTK."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from stored_results import checked, transient_result
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader

import fea.commands.results  # noqa: F401 - registers the commands
from fea.core.errors import JobCancelled, NotFoundError
from fea.engine.registry import LocalContext, call, get_command
from fea.results.store import save_result

TIMES = (0.0, 0.1, 0.25)  # s


@pytest.fixture
def warm(own):
    result = transient_result(own.mesh)
    first = result.steps[0]
    result.steps = [type(first)(index=k, kind="time", value=t, node_fields={"temperature": 300.0 + 100.0 * k + own.mesh.nodes[:, 0]}) for k, t in enumerate(TIMES)]
    save_result(own.ws, result, own.mesh, result_id="res_warm", dtype="float64")
    return own


def export(ws, **args):
    return checked(call("results.export_series", args, LocalContext(ws)))


def index(path) -> list[tuple[float, str]]:
    root = ET.parse(path).getroot()
    assert root.tag == "VTKFile" and root.get("type") == "Collection"
    return [(float(d.get("timestep")), d.get("file")) for d in root.find("Collection")]


def temperature_in(path) -> np.ndarray:
    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    return vtk_to_numpy(reader.GetOutput().GetPointData().GetArray("temperature"))


def test_it_is_a_job_that_adds_files():
    spec = get_command("results.export_series")
    assert spec.long_running and not spec.read_only and spec.destructive is False and spec.summary.endswith(".") and len(spec.summary) < 120


def test_the_index_names_each_step_at_its_time(warm):
    out = export(warm.ws, result_id="res_warm")
    folder = Path(out.path).parent
    assert folder == warm.ws.result_dir("res_warm") / "exports" and sorted(p.name for p in folder.iterdir()) == ["step_000.vtu", "step_001.vtu", "step_002.vtu", "steps.pvd"]
    entries = index(out.path)
    assert [t for t, _ in entries] == list(TIMES) == out.times and out.time_meaning == "time in s"
    for k, (_, name) in enumerate(entries):  # each file holds its own step
        np.testing.assert_allclose(temperature_in(folder / name), 300.0 + 100.0 * k + warm.mesh.nodes[:, 0], rtol=1e-12)
    assert out.total_bytes == sum(p.stat().st_size for p in folder.iterdir())


def test_chosen_steps_and_steps_without_a_time(warm):
    out = export(warm.ws, result_id="res_warm", steps=[2, 0, 2])
    assert out.steps == [0, 2] and index(out.path) == [(0.0, "step_000.vtu"), (0.25, "step_002.vtu")]
    with pytest.raises(NotFoundError, match="no step 9"):
        export(warm.ws, result_id="res_warm", steps=[9])
    load = export(warm.ws, result_id="res_static")  # both at load 1: they would lie on top of each other
    assert load.times == [0.0, 1.0] and load.time_meaning == "step number" and any("step number" in n for n in load.notes)
    modes = export(warm.ws, result_id="res_modal")
    assert modes.time_meaning == "step number" and any("no physical amplitude" in n for n in modes.notes)


def test_a_cancelled_job_leaves_no_new_file(warm):
    call("results.export_vtu", {"result_id": "res_warm", "step": 0}, LocalContext(warm.ws))

    class Stop(LocalContext):
        def check_cancelled(self):
            if any("step 2" in text for _, text in self.events):
                raise JobCancelled("stopped")

    with pytest.raises(JobCancelled):
        call("results.export_series", {"result_id": "res_warm"}, Stop(warm.ws))
    assert [p.name for p in (warm.ws.result_dir("res_warm") / "exports").iterdir()] == ["step_000.vtu"]  # that one was there before
