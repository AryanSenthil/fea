"""The note of an arc-length run says where the load factor of each increment is, and that place exists in what
results.summary answers."""

from __future__ import annotations

import pytest

import fea.commands.results as results
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material
from fea.core.study import Fixed, ForceLoad, MaterialAssignment, NonlinearOptions, SolverOptions, StudySpec
from fea.core.testing import BOX_FACES, box_mesh
from fea.core.workspace import Workspace
from fea.engine.registry import LocalContext, call
from fea.nonlinear.study import run_nonlinear_study
from fea.results.store import save_result

ALU = Material(name="bar", youngs_modulus=70.0e9, poisson_ratio=0.3, density=2700.0)


def test_the_note_of_an_arc_length_run_names_where_the_load_factor_of_each_increment_is(tmp_path):
    mesh = box_mesh((0.2, 0.02, 0.02), (4, 1, 1))
    study = StudySpec(
        name="pull", type="nonlinear_static", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=ALU)],
        supports=[Fixed(faces=FacesById(ids=[BOX_FACES["x0"]]))],
        loads=[ForceLoad(faces=FacesById(ids=[BOX_FACES["x1"]]), vector=(2000.0, 0.0, 0.0))],
        nonlinear=NonlinearOptions(large_deformation=True, plasticity=False, initial_increment=0.25, max_increment=0.25),
        solver=SolverOptions(extra={"nl_arc_length": True}))
    result = run_nonlinear_study(mesh, study, {1: ALU})
    note = next(n for n in result.provenance.notes if n.startswith("arc-length continuation"))
    factors = [p["load_factor"] for p in result.summary["load_factor_history"][1:]]  # the first row is the start, at no load
    assert len(factors) == result.summary["increments"] > 2

    ws = Workspace(tmp_path).ensure()
    save_result(ws, result, mesh, result_id="res_arc")
    out = call("results.summary", {"result_id": "res_arc", "max_step_rows": 1000}, LocalContext(ws))
    # what the note names is there: one step row per increment, its value the load factor
    assert "step rows of results.summary" in note and "max_step_rows" in note and "max_step_rows" in results.SummaryArgs.model_fields
    assert [row["value"] for row in out.summary["steps"]] == pytest.approx(factors, rel=1e-12)
    # and it names nothing that the answer has not
    assert "load_factor_history" not in out.summary and "load_factor_history" not in note
