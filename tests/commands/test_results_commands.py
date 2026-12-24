"""Results commands on small stored results with known answers. Tolerances are stated inline."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from pydantic import ValidationError
from stored_results import (
    DIVISIONS,
    FORCE,
    FREQUENCIES,
    K_AL,
    NU,
    S0,
    SIGMA,
    T0,
    T1,
    E,
    H,
    L,
    W,
    checked,
    linear_stress,
    strained,
    temperature,
    thermal_result,
    transient_result,
)

import fea.commands._resultio as resultio
import fea.commands.results as results
from fea.core.errors import FeaError, InputError, NotFoundError
from fea.core.results import Assumption, Check
from fea.core.testing import BOX_FACES
from fea.engine.local import LocalEngine
from fea.engine.registry import LocalContext, call, get_command
from fea.results import derive, store
from fea.studies.confidence import attach, build_card

PLAIN = ("results.list", "results.info", "results.summary", "results.confidence", "results.fields", "results.extreme", "results.top",
         "results.probe", "results.line", "results.face", "results.volume", "results.sql")
WRITING = ("results.export_vtu", "results.tables", "results.delete")
CORNER = [L, W, H]


# ------------------------------------------------------------------------------------------ registry
def test_registered_with_flags_and_valid_schemas():
    jsonschema = pytest.importorskip("jsonschema")
    for name in PLAIN + WRITING:
        spec = get_command(name)
        assert spec.summary.endswith(".") and len(spec.summary) < 120 and spec.description
        assert spec.read_only == (name in PLAIN) and spec.long_running == (name == "results.tables")
        for model, mode in ((spec.input_model, "validation"), (spec.output_model, "serialization")):
            jsonschema.Draft202012Validator.check_schema(model.model_json_schema(mode=mode))
        for field, prop in spec.input_model.model_json_schema()["properties"].items():
            assert prop.get("description"), f"{name}.{field} has no description"


def test_import_is_light():
    code = ("import sys; import fea.commands.results, fea.commands.render; "
            "print(','.join(sorted({m.split('.')[0] for m in sys.modules} & "
            "{'numpy', 'h5py', 'vtk', 'vtkmodules', 'pyvista', 'duckdb', 'warp', 'cupy', 'pint', 'scipy', 'pyarrow', 'OCP', 'gmsh'})))")
    done = subprocess.run([sys.executable, "-c", f"import sys; sys.path[:0] = {sys.path!r}; {code}"], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == ""


# -------------------------------------------------------------------------------- finding and describing
def test_list(run):
    out = run("results.list")
    assert out.total == 3 and {r.result_id for r in out.results} == {"res_static", "res_modal", "res_thermal"}
    row = next(r for r in out.results if r.result_id == "res_static")
    assert (row.study_name, row.study_type, row.n_steps, row.step_kinds) == ("bar pull", "static", 2, ["static"])
    assert row.confidence_status is None and row.size_bytes > 0 and "stress_error" in row.stored_fields
    one = run("results.list", limit=1)
    assert len(one.results) == 1 and one.total == 3
    assert [r.result_id for r in run("results.list", study_type="modal").results] == ["res_modal"]


def test_list_of_an_empty_workspace(workspace):
    out = checked(call("results.list", {}, LocalContext(workspace)))
    assert out.results == [] and out.total == 0
    with pytest.raises(NotFoundError) as e:
        call("results.info", {"result_id": "res_x"}, LocalContext(workspace))
    assert "no results yet" in e.value.hint


def test_info(run, stored):
    out = run("results.info", result_id="res_static")
    assert out.n_steps == 2 and [(s.step, s.solver_index, s.kind) for s in out.steps] == [(0, 1, "static"), (1, 2, "static")]
    assert out.mesh.n_nodes == stored.mesh.n_nodes and out.mesh.n_elements == 6 * np.prod(DIVISIONS)
    assert out.mesh.face_ids == "1-6" and out.mesh.body_ids == [1] and out.materials == {"1": "steel"}
    assert out.mesh.bbox_max == pytest.approx(CORNER, rel=1e-14)
    by_step = {g.steps: g.fields for g in out.fields}
    assert set(by_step) == {"0", "1"} and "reaction_force" in by_step["0"] and "stress_error" in by_step["1"]
    assert "safety_factor" in by_step["0"] and "safety_factor.max_principal" in by_step["0"]
    assert out.steps[0].meta["converged"] is True and "characters" in out.steps[0].meta["history"]
    assert out.stored_precision == "float64" and out.check_counts == {"pass": 1}
    assert not out.has_confidence_card
    thermal = run("results.info", result_id="res_thermal")
    assert thermal.provenance["residual"] is None and "reaction_heat" in thermal.fields[0].fields  # NaN is null, not a crash


def test_fields(run):
    everything = run("results.fields")
    assert {f.name for f in everything.fields} == set(derive.FIELDS) and everything.step is None
    assert next(f for f in everything.fields if f.name == "stress.von_mises").unit == "Pa"
    shapes = {f.name: f.shape for f in run("results.fields", result_id="res_static").fields}
    assert shapes["stress_error"] == "scalar" and all(shapes[n].startswith("ip_") for n in ("stress_ip", "strain_ip", "plastic_strain_ip"))
    mode = run("results.fields", result_id="res_modal", step=1)
    assert mode.step.kind == "mode" and mode.step.value == FREQUENCIES[1] and mode.step.value_unit == "Hz"
    assert {f.unit for f in mode.fields} == {"kg^-1/2 (mass-normalised)"}
    with pytest.raises(InputError):
        run("results.fields", step=1)


def test_errors_say_what_exists(run):
    with pytest.raises(NotFoundError) as e:
        run("results.summary", result_id="res_nope")
    assert e.value.code == "unknown_result" and all(i in e.value.hint for i in ("res_static", "res_modal", "res_thermal"))
    with pytest.raises(NotFoundError) as e:
        run("results.extreme", result_id="res_static", field="von_mises")
    assert e.value.code == "unknown_field" and "did you mean 'stress.von_mises'" in e.value.hint and "displacement.z" in e.value.hint
    with pytest.raises(NotFoundError) as e:
        run("results.extreme", result_id="res_static", field="temperature")
    assert "needs temperature" in e.value.message
    with pytest.raises(NotFoundError) as e:
        run("results.extreme", result_id="res_modal", field="safety_factor")
    assert "no physical amplitude" in e.value.message
    with pytest.raises(NotFoundError) as e:
        run("results.extreme", result_id="res_static", field="stress.von_mises", step=2)
    assert e.value.code == "unknown_step" and "0 to 1" in e.value.hint and "linear stress" in e.value.hint
    with pytest.raises(NotFoundError) as e:
        run("results.extreme", result_id="res_static", field="stress.von_mises", faces=[9])
    assert e.value.code == "unknown_face" and "1-6" in e.value.hint
    with pytest.raises(NotFoundError) as e:
        run("results.volume", result_id="res_thermal", bodies=[3])
    assert e.value.code == "unknown_body" and "1-2" in e.value.hint
    with pytest.raises(InputError) as e:
        run("results.extreme", result_id="res_static", field="stress")
    assert e.value.code == "not_a_scalar" and "stress.von_mises" in e.value.hint
    for name in ("stress_ip", "strain_ip", "plastic_strain_ip"):
        with pytest.raises(InputError) as e:
            run("results.extreme", result_id="res_static", field=name)
        assert e.value.code == "not_a_scalar" and f"'{name.removesuffix('_ip')}'" in e.value.hint and "include_ip" in e.value.hint
        with pytest.raises(InputError):
            run("results.volume", result_id="res_static", field=name)
    with pytest.raises(InputError):
        run("results.info", result_id="../secrets")
    with pytest.raises(InputError):
        run("results.extreme", result_id="res_static", field="stress.von_mises", stepp=0)


# ------------------------------------------------------------------------------ summary and confidence
def test_summary(run):
    out = run("results.summary", result_id="res_static")
    s = out.summary
    assert s["mass"] == {"value": pytest.approx(7850 * L * W * H, rel=1e-12), "unit": "kg"}
    vm = s["von_mises_max"]
    assert vm["value"] == pytest.approx(2.75 * S0, rel=1e-12) and vm["step"] == 1  # a step number, not the solver's index 2
    assert vm["coordinates"] == pytest.approx(CORNER) and vm["unit"] == "Pa"
    assert s["displacement_max"]["unit"] == "m" and [r["index"] for r in s["steps"]] == [0, 1]
    first = s["steps"][0]
    assert first["load_balance"]["imbalance"] < 1e-12  # reactions balance the applied force
    assert s["safety_factor_min"]["value"] == pytest.approx(250e6 / (2.75 * S0), rel=1e-12)
    assert any("no confidence card" in n for n in out.notes) and any("handbook" in n for n in out.notes)
    fewer = run("results.summary", result_id="res_static", max_step_rows=1)
    assert [r["index"] for r in fewer.summary["steps"]] == [1] and any("max_step_rows" in n for n in fewer.notes)
    assert run("results.summary", result_id="res_static", max_step_rows=0).summary["steps"] == []
    modal = run("results.summary", result_id="res_modal").summary
    assert modal["frequencies"]["value"] == list(FREQUENCIES) and [m["index"] for m in modal["frequencies"]["modes"]] == [0, 1, 2]
    thermal = run("results.summary", result_id="res_thermal").summary
    assert thermal["temperature_max"]["value"] == pytest.approx(T0) and thermal["temperature_min"]["value"] == pytest.approx(T1)


def test_confidence_without_a_card(run):
    out = run("results.confidence", result_id="res_static")
    assert not out.has_card and out.status is None and out.card is None
    assert "not graded" in out.text and "PASS: residual 1e-12" in out.text and "small displacements" in out.text
    assert out.checks[0]["name"] == "residual" and out.assumptions[0]["source"] == "engine"


def test_confidence_card(own):
    result = store.load_result(own.ws, "res_static")
    card = build_card(fidelity="quick", checks=[Check(name="residual", status="pass", message="residual 1e-12")],
                      assumptions=[Assumption(text="small displacements", source="engine")], error_bands={"stress": 0.1})
    attach(result, card)
    store.save_result(own.ws, result, own.mesh, result_id="res_graded")
    ctx = LocalContext(own.ws)
    out = checked(call("results.confidence", {"result_id": "res_graded"}, ctx))
    assert out.has_card and out.status == card.status and out.card["error_band"]["stress"] == 0.1
    assert out.card["fidelity"] == "quick" and out.text.startswith("Status:") and "small displacements" in out.text
    assert next(r for r in call("results.list", {}, ctx).results if r.result_id == "res_graded").confidence_status == card.status
    assert call("results.info", {"result_id": "res_graded"}, ctx).has_confidence_card


# ------------------------------------------------------------------------------------ extreme and top
def test_extreme_is_where_it_should_be(run, stored):
    out = run("results.extreme", result_id="res_static", field="stress.von_mises")
    assert out.step.step == 1 and out.unit == "Pa"  # default: the last step
    assert out.extreme.value == pytest.approx(2.75 * S0, rel=1e-12) and out.extreme.text == "27.5 MPa"
    assert out.extreme.coordinates == pytest.approx(CORNER) and out.extreme.faces == [2, 4, 6] and out.extreme.bodies == [1]
    assert out.singularity.likely is False  # the corner is on the edge of the loaded face: bounded, not singular
    low = run("results.extreme", result_id="res_static", field="stress.von_mises", kind="min")
    assert low.extreme.value == pytest.approx(S0, rel=1e-12) and low.extreme.coordinates == pytest.approx([0, 0, 0])
    on_face = run("results.extreme", result_id="res_static", field="stress.von_mises", faces=[BOX_FACES["x0"]])
    assert on_face.extreme.value == pytest.approx(1.75 * S0, rel=1e-12) and on_face.extreme.coordinates == pytest.approx([0, W, H])
    assert "support" in on_face.singularity.reasons[0]
    u = run("results.extreme", result_id="res_static", field="displacement.magnitude", step=0)
    assert u.extreme.value == pytest.approx(SIGMA / E * np.sqrt(L**2 + (NU * W) ** 2 + (NU * H) ** 2), rel=1e-12)
    assert u.singularity is None
    body = run("results.extreme", result_id="res_thermal", field="temperature", bodies=[2])
    assert body.extreme.value == pytest.approx((T0 + T1) / 2) and body.extreme.text.endswith("°C")
    sf = run("results.extreme", result_id="res_static", field="safety_factor", kind="min")
    assert sf.extreme.value == pytest.approx(250e6 / (2.75 * S0)) and any("250 MPa" in n and "handbook" in n for n in sf.notes)


def test_extreme_of_an_element_field(run, stored):
    out = run("results.extreme", result_id="res_static", field="stress_error")
    assert out.extreme.element == stored.mesh.n_tets - 1 and out.extreme.node is None and out.extreme.value == pytest.approx(0.2)
    face = BOX_FACES["x0"]
    got = run("results.extreme", result_id="res_static", field="stress_error", faces=[face]).extreme
    assert got.element == int(stored.mesh.tri_tet[stored.mesh.face_tris([face])].max()) and face in got.faces


def test_extreme_of_a_mode_is_marked_relative(run):
    out = run("results.extreme", result_id="res_modal", field="displacement.magnitude")
    assert out.step.step == 0  # default: the first mode
    assert out.extreme.value == pytest.approx(3.0) and "mass-normalised" in out.unit and any("amplitude" in n for n in out.notes)


def test_top_gives_distinct_places(run):
    out = run("results.top", result_id="res_static", field="stress.von_mises", n=3, min_separation="15 mm")
    assert out.min_separation == pytest.approx(0.015) and [s.rank for s in out.spots] == [1, 2, 3]
    assert out.spots[0].value == pytest.approx(2.75 * S0) and out.spots[0].value >= out.spots[1].value >= out.spots[2].value
    points = np.array([s.coordinates for s in out.spots])
    gaps = np.linalg.norm(points[:, None] - points[None], axis=2)[np.triu_indices(3, 1)]
    assert gaps.min() > 0.015
    assert out.spots[0].likely_singular is False and out.spots[0].reasons == []
    few = run("results.top", result_id="res_static", field="stress.von_mises", n=50, min_separation=0.1)
    assert len(few.spots) < 50 and any("places at least" in n for n in few.notes)
    near = run("results.top", result_id="res_static", field="stress_error", n=2, min_separation=0)
    assert near.spots[0].element == near.spots[1].element + 1 and near.spots[0].likely_singular is None
    with pytest.raises(InputError):
        run("results.top", result_id="res_static", field="stress.von_mises", min_separation="-1 mm")


# -------------------------------------------------------------------------------------- probe and line
def test_probe_reproduces_the_linear_field(run):
    rng = np.random.default_rng(1)
    points = rng.uniform(0.01, 0.99, (40, 3)) * CORNER
    out = run("results.probe", result_id="res_static", step=0, fields=["displacement", "stress.von_mises"], points=points.tolist())
    got = np.array([p.values["displacement"] for p in out.points])
    want = strained(points)
    assert np.abs(got - want).max() <= 1e-10 * np.abs(want).max()
    assert [p.values["stress.von_mises"] for p in out.points] == pytest.approx([SIGMA] * 40, rel=1e-10)
    assert out.n_outside == 0 and out.fields[0].components == ["x", "y", "z"] and out.fields[0].unit == "m"


def test_probe_outside_is_null_and_units_are_read(run):
    out = run("results.probe", result_id="res_thermal", fields=["temperature"], points=[["50 mm", "2 cm", 0.01], [0.3, 0.02, 0.01]])
    assert out.points[0].inside and out.points[0].values["temperature"] == pytest.approx(temperature(np.array([0.05, 0, 0])), rel=1e-12)
    away = out.points[1]
    assert not away.inside and away.values == {"temperature": None} and out.n_outside == 1
    assert away.nearest.distance == pytest.approx(0.1) and away.nearest.coordinates == pytest.approx([L, 0.02, 0.01])
    for bad in (["1 kg", 0, 0], [float("nan"), 0, 0]):
        with pytest.raises(InputError):
            run("results.probe", result_id="res_thermal", fields=["temperature"], points=[bad])
    with pytest.raises(InputError) as e:
        run("results.probe", result_id="res_static", fields=["stress_error"], points=[[0, 0, 0]])
    assert e.value.code == "not_a_node_field"


def test_line_sample(run):
    out = run("results.line", result_id="res_static", field="stress.xx", start=[0, "20 mm", "10 mm"], end=["200 mm", "20 mm", "10 mm"], n=21)
    x = np.linspace(0, L, 21)
    want = linear_stress(np.column_stack([x, np.full(21, 0.02), np.full(21, 0.01)]))
    np.testing.assert_allclose(out.values, want, rtol=1e-10)
    np.testing.assert_allclose(out.distance, x, rtol=0, atol=1e-15)
    assert out.length == pytest.approx(L) and out.maximum.distance == pytest.approx(L) and out.minimum.distance == 0 and out.n_outside == 0
    through = run("results.line", result_id="res_static", field="stress.xx", start=[0.1, 0.02, -0.01], end=[0.1, 0.02, 0.03], n=5)
    assert through.values[0] is None and through.values[-1] is None and through.values[2] is not None and through.n_outside == 2
    nowhere = run("results.line", result_id="res_static", field="stress.xx", start=[1, 1, 1], end=[2, 2, 2])
    assert nowhere.maximum is None and nowhere.n_outside == 51


# ------------------------------------------------------------------------------------- face and volume
def test_face_integral_is_area_times_value(run):
    x1 = [BOX_FACES["x1"]]
    out = run("results.face", result_id="res_static", step=0, field="stress.xx", faces=x1)
    assert out.area == pytest.approx(W * H, rel=1e-12) and out.average == pytest.approx(SIGMA, rel=1e-12)
    assert out.integral == pytest.approx(SIGMA * W * H, rel=1e-12) == pytest.approx(FORCE) and out.integral_unit == "N"
    varying = run("results.face", result_id="res_static", field="stress.xx", faces=x1)
    assert varying.average == pytest.approx(S0 * (2 + 0.25 + 0.125), rel=1e-12)
    assert varying.minimum == pytest.approx(2 * S0) and varying.maximum == pytest.approx(2.75 * S0)
    vector = run("results.face", result_id="res_static", step=0, field="displacement", faces=x1)
    assert vector.average == pytest.approx([SIGMA / E * L, -NU * SIGMA / E * W / 2, -NU * SIGMA / E * H / 2], rel=1e-12)
    assert vector.components == ["x", "y", "z"]


def test_face_reaction_and_heat(run):
    support = run("results.face", result_id="res_static", step=0, field="reaction_force", faces=[BOX_FACES["x0"]], about=[0, "20 mm", "10 mm"])
    np.testing.assert_allclose(support.force, [-FORCE, 0, 0], rtol=0, atol=1e-9 * FORCE)
    np.testing.assert_allclose(support.moment, [0, 0, 0], rtol=0, atol=1e-9 * FORCE * W)  # uniform, so none about the centre
    assert support.average is None and support.integral is None and "16.0 kN" in support.text
    free = run("results.face", result_id="res_static", step=0, field="reaction_force", faces=[BOX_FACES["z1"]])
    assert free.about == [0, 0, 0]
    power = 167.0 * (T0 - T1) / L * W * H
    out = run("results.face", result_id="res_thermal", field="heat_flux", faces=[BOX_FACES["x1"]])
    assert out.outward_flux == pytest.approx(power, rel=1e-12) and "leaves" in out.text
    hot = run("results.face", result_id="res_thermal", field="reaction_heat", faces=[BOX_FACES["x0"]])
    assert hot.total == pytest.approx(power, rel=1e-12) and hot.unit == "W" and hot.average is None


def test_undefined_values_are_null_and_said(own):
    """``reaction_heat`` is NaN on the held face of the first step: no answer may turn that into a number or fail."""
    store.save_result(own.ws, transient_result(own.mesh), own.mesh, result_id="res_time", dtype="float64")
    ctx, x0, y0 = LocalContext(own.ws), BOX_FACES["x0"], BOX_FACES["y0"]
    n_held = len(own.mesh.face_nodes([x0]))

    def ask(name, **args):
        return checked(call(name, {"result_id": "res_time", **args}, ctx))

    held = ask("results.face", step=0, field="reaction_heat", faces=[x0])
    assert held.total is None and "undefined" in held.text and any(f"{n_held} of the {n_held} nodes" in n for n in held.notes)
    beside = ask("results.face", step=0, field="reaction_heat", faces=[y0])  # shares an edge with the held face
    assert beside.total is None and any("other nodes add up to" in n for n in beside.notes)
    power = K_AL * (T0 - T1) / L * W * H
    assert all(any("first step of a transient" in n for n in o.notes) and not any("defect" in n for n in o.notes) for o in (held, beside))
    later = ask("results.face", step=1, field="reaction_heat", faces=[x0])
    assert later.total == pytest.approx(power, rel=1e-12) and not later.notes
    peak = ask("results.extreme", step=0, field="reaction_heat")
    assert peak.extreme.value is not None and any(f"{n_held} of {own.mesh.n_nodes} nodes" in n for n in peak.notes)
    corner = own.mesh.nodes[own.mesh.face_nodes([x0])[0]]
    assert ask("results.probe", step=0, fields=["reaction_heat", "temperature"], points=[corner.tolist()]).points[0].values["reaction_heat"] is None
    along = ask("results.line", step=0, field="reaction_heat", start=[0, W / 2, H / 2], end=[L, W / 2, H / 2], n=5)
    assert along.values[0] is None and along.n_outside == 0 and any("no defined value" in n for n in along.notes)
    assert "heat" in json.dumps(ask("results.summary").notes)


def test_missing_heat_after_the_first_step_is_a_defect(own):
    """The same NaN on a later step, or in a steady result, is not what a solver leaves: the notes name the nodes."""
    transient, steady = transient_result(own.mesh), thermal_result(own.mesh)
    node = int(own.mesh.face_nodes([BOX_FACES["x0"]])[3])
    for step in (transient.steps[1], steady.steps[0]):
        step.node_fields["reaction_heat"] = step.node_fields["reaction_heat"].copy()
        step.node_fields["reaction_heat"][node] = np.nan
    store.save_result(own.ws, transient, own.mesh, result_id="res_time", dtype="float64")
    store.save_result(own.ws, steady, own.mesh, result_id="res_steady", dtype="float64")
    ctx = LocalContext(own.ws)
    for result_id, step in (("res_time", 1), ("res_steady", 0)):
        args = {"result_id": result_id, "step": step, "field": "reaction_heat"}
        for out in (call("results.face", {**args, "faces": [BOX_FACES["x0"]]}, ctx), call("results.extreme", args, ctx)):
            assert any("defect" in n and f"missing at 1 (node {node})" in n for n in checked(out).notes)
            assert not any("expected" in n for n in out.notes)
    out = checked(call("results.tables", {"result_id": "res_time"}, ctx))
    assert any("NULL where the field is undefined" in n and "reaction_heat" in n for n in out.notes)


def test_long_answers_are_kept_short(own):
    """A result with many steps still gives answers that fit in the text of an MCP reply."""
    few = transient_result(own.mesh)
    many = [dataclasses.replace(few.steps[1], index=k, value=0.1 * k, label=f"t = {0.1 * k:.1f} s", meta={"iterations": 7, "residual": 1.234567e-9, "dt": 0.1, "history": [1e-3, 1e-5, 1e-7, 1e-9] * 3})
            for k in range(200)]
    store.save_result(own.ws, dataclasses.replace(few, steps=many), own.mesh, result_id="res_long")
    ctx = LocalContext(own.ws)
    about = checked(call("results.info", {"result_id": "res_long"}, ctx))
    assert about.n_steps == 200 and len(about.steps) == results.INFO_MAX_STEPS and about.steps[0].step == 0 and about.steps[-1].step == 199
    assert about.steps[0].meta["iterations"] == 7 and about.steps[-1].meta == {} and sum("'meta' is left out" in n for n in about.notes) == 1
    summed = checked(call("results.summary", {"result_id": "res_long"}, ctx))
    assert len(summed.summary["steps"]) == results.SUMMARY_STEP_ROWS
    for out in (about, summed, call("results.fields", {}, ctx)):
        assert len(json.dumps(out.model_dump(mode="json"))) < results.TEXT_ANSWER_CHARS


def test_volume_and_mass(run):
    whole = run("results.volume", result_id="res_static")
    assert whole.volume == pytest.approx(L * W * H, rel=1e-12) and whole.mass == pytest.approx(7850 * L * W * H, rel=1e-12)
    assert whole.centre_of_mass == pytest.approx([L / 2, W / 2, H / 2], rel=1e-12) and whole.step is None and whole.average is None
    both = run("results.volume", result_id="res_thermal", field="temperature")
    assert both.average == pytest.approx((T0 + T1) / 2, rel=1e-12)
    assert both.centre_of_mass[0] == pytest.approx((L / 4 * 2700 + 3 * L / 4 * 5400) / 8100, rel=1e-12)
    one = run("results.volume", result_id="res_thermal", field="temperature", bodies=[1])
    assert one.average == pytest.approx(T0 + (T1 - T0) / 4, rel=1e-12) and one.integral == pytest.approx(one.average * L * W * H / 2)
    assert one.mass == pytest.approx(2700 * L * W * H / 2) and [b.body for b in one.bodies] == [1]
    energy = run("results.volume", result_id="res_static", step=0, field="strain_energy_density")
    assert energy.integral == pytest.approx(0.5 * SIGMA**2 / E * L * W * H, rel=1e-12) and energy.integral_unit == "J"
    error = run("results.volume", result_id="res_static", field="stress_error")
    assert error.average == pytest.approx(np.linspace(0.01, 0.2, 6 * np.prod(DIVISIONS)).mean(), rel=1e-12)  # equal volumes
    for field, step in (("reaction_force", 0), ("stress_ip", 1)):
        with pytest.raises(InputError):
            run("results.volume", result_id="res_static", step=step, field=field)


def test_missing_material_is_said_not_guessed(own):
    result = store.load_result(own.ws, "res_thermal")
    result.study["materials"] = result.study["materials"][:1]
    store.save_result(own.ws, result, own.halves, result_id="res_half")
    out = checked(call("results.volume", {"result_id": "res_half"}, LocalContext(own.ws)))
    assert out.mass is None and out.centre_of_mass is None and out.volume == pytest.approx(L * W * H)
    assert out.bodies[0].mass is not None and out.bodies[1].mass is None and any("body 2" in n for n in out.notes)


# ------------------------------------------------------------------------------------- tables and sql
@pytest.fixture(scope="module")
def tabled(stored):
    """The static result with its tables, written by the job on the shared workspace."""
    engine = LocalEngine(stored.ws)
    try:
        job = engine.wait(engine.submit("results.tables", {"result_id": "res_static"}).id, timeout=60)
        assert job.state == "succeeded", job.error
        return job, engine.events(job.id)
    finally:
        engine.close()


def test_tables_job(tabled, stored):
    job, events = tabled
    out = results.TablesOutput.model_validate(job.result)
    assert out.created and {f"{t}.parquet" for t in out.tables} == set(out.files)
    columns = {c.column: c.unit for c in out.tables["node_results"]}
    assert columns["stress_von_mises"] == "Pa" and columns["displacement_magnitude"] == "m" and columns["step"] == ""
    element = {c.column: c.unit for c in out.tables["element_results"]}
    assert element == {"step": "", "element": "", "stress_error": "1"} and any("stress_ip" in n for n in out.notes)
    assert out.total_bytes == sum(out.files.values()) > 0
    fractions = [e.fraction for e in events if e.fraction is not None]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0 and len(fractions) >= 4
    again = checked(call("results.tables", {"result_id": "res_static"}, LocalContext(stored.ws)))
    assert not again.created and again.files == out.files
    assert not list(stored.ws.result_dir("res_static").glob(".tables*"))
    assert call("results.info", {"result_id": "res_static"}, LocalContext(stored.ws)).has_tables


def test_tables_with_integration_points(own):
    ctx = LocalContext(own.ws)
    call("results.tables", {"result_id": "res_static"}, ctx)
    out = checked(call("results.tables", {"result_id": "res_static", "include_ip": True, "float32": True}, ctx))
    element = {c.column: c.unit for c in out.tables["element_results"]}
    assert out.created and element["stress_ip0_xx"] == "Pa" and element["strain_ip3_zx"] == "1" and element["plastic_strain_ip3"] == "1"
    assert len(element) == 3 + 24 + 24 + 4
    assert not call("results.tables", {"result_id": "res_static"}, ctx).created  # they hold more than was asked for
    rebuilt = call("results.tables", {"result_id": "res_static", "rebuild": True}, ctx)
    assert rebuilt.created and len(rebuilt.tables["element_results"]) == 3


def test_tables_remove_what_a_killed_job_left(own):
    folder = own.ws.result_dir("res_modal")
    old, recent = folder / ".tables.0000.partial", folder / ".tables.1111.partial"
    for p in (old, recent):
        p.mkdir()
        (p / "nodes.parquet").write_bytes(b"half")
    long_ago = time.time() - results.TABLES_ABANDONED_S - 60
    os.utime(old, (long_ago, long_ago))
    assert call("results.tables", {"result_id": "res_modal"}, LocalContext(own.ws)).created
    assert not old.exists() and recent.exists()  # the recent one may belong to a job that is still running


def test_tables_job_can_be_cancelled(own, monkeypatch):
    """Cancelled while it is on its first step: it stops there and leaves no table behind."""
    engine = LocalEngine(own.ws)
    on_first_step, cancelled = threading.Event(), threading.Event()
    seen = []
    original = resultio.OpenResult.lazy_result

    def held(self, on_step=None):
        def hook(pos):
            seen.append(pos)
            on_first_step.set()
            assert cancelled.wait(20)
            on_step(pos)

        return original(self, hook)

    monkeypatch.setattr(resultio.OpenResult, "lazy_result", held)
    try:
        job = engine.submit("results.tables", {"result_id": "res_modal"})
        assert on_first_step.wait(20)
        assert list(own.ws.result_dir("res_modal").glob(".tables*"))  # it was writing
        engine.cancel(job.id)
        cancelled.set()
        done = engine.wait(job.id, timeout=30)
    finally:
        cancelled.set()
        engine.close()
    assert done.state == "cancelled" and seen == [0]
    folder = own.ws.result_dir("res_modal")
    assert not (folder / "tables").exists() and not list(folder.glob(".tables*"))


def test_sql_agrees_with_numpy(run, tabled, stored):
    out = run("results.sql", result_id="res_static", sql=(
        "SELECT n.node, x, y, z, stress_von_mises FROM node_results JOIN nodes n USING (node) "
        "WHERE step = 1 ORDER BY stress_von_mises DESC, node LIMIT 12"))
    vm = derive.von_mises(store.load_result(stored.ws, "res_static").steps[1].node_fields["stress"])
    want = np.lexsort((np.arange(vm.size), -vm))[:12]
    assert [r[0] for r in out.rows] == want.tolist() and [r[4] for r in out.rows] == pytest.approx(vm[want], rel=1e-15)
    assert [c.name for c in out.columns] == ["node", "x", "y", "z", "stress_von_mises"]
    assert [c.unit for c in out.columns] == [None, "m", "m", "m", "Pa"] and not out.truncated and out.notes == []


def test_sql_caps_rows_and_cleans_values(run, tabled, stored):
    out = run("results.sql", result_id="res_static", sql="WITH a AS (SELECT node FROM nodes) SELECT * FROM a ORDER BY node", max_rows=5)
    assert out.rows == [[0], [1], [2], [3], [4]] and out.truncated and out.n_rows == 5 and "max_rows" in out.notes[0]
    odd = run("results.sql", result_id="res_static", sql="SELECT 'nan'::DOUBLE, 1.5, DATE '2026-01-02', [1.0, 'inf'::DOUBLE], NULL, true, -- why\n count(*) FROM nodes;")
    assert odd.rows == [[None, 1.5, "2026-01-02", [1.0, None], None, True, stored.mesh.n_nodes]]
    with pytest.raises(InputError):
        run("results.sql", result_id="res_static", sql="SELECT 1", max_rows=results.SQL_MAX_ROWS + 1)


@pytest.mark.parametrize("sql", [
    "SELECT 1; SELECT 2", "DELETE FROM nodes", "CREATE TABLE t (a INT)", "SET memory_limit='1TB'", "PRAGMA version", "ATTACH 'x.db'",
    "INSTALL httpfs", "FROM nodes", "DESCRIBE nodes", "SHOW TABLES", "EXPLAIN SELECT 1", "COPY nodes TO 'x.csv'", "BEGIN", "VALUES (1)",
    "WITH a AS (DELETE FROM nodes RETURNING *) SELECT * FROM a", "/* SELECT */ DROP VIEW nodes", "", "   ;",
])
def test_sql_refuses_what_is_not_one_query(run, tabled, sql):
    with pytest.raises((InputError, ValidationError)) as e:
        run("results.sql", result_id="res_static", sql=sql)
    if sql:
        assert e.value.code in ("sql_not_allowed", "sql_error")


def test_sql_cannot_touch_files(run, tabled, stored, tmp_path):
    secret = tmp_path / "secret.csv"
    secret.write_text("a\n1\n", encoding="utf-8")
    target = (stored.ws.result_dir("res_static") / "tables" / "x.csv").as_posix()
    own_table = (stored.ws.result_dir("res_static") / "tables" / "nodes.parquet").as_posix()
    for sql in (f"SELECT * FROM read_csv('{secret.as_posix()}')", f"SELECT * FROM '{secret.as_posix()}'", "SELECT * FROM glob('C:/*')",
                f"SELECT * FROM read_text('{secret.as_posix()}')", f"SELECT * FROM read_parquet('{own_table}')",
                "SELECT * FROM 'https://example.com/a.csv'", f"WITH a AS (COPY nodes TO '{target}') SELECT 1"):
        with pytest.raises(InputError) as e:
            run("results.sql", result_id="res_static", sql=sql)
        assert e.value.code == "sql_not_allowed", sql
    # and the lock itself holds without the check on the statement, in case a new kind of statement slips past it
    con = results._locked_connection(stored.ws.result_dir("res_static") / "tables")
    try:
        import duckdb

        for sql in (f"COPY nodes TO '{target}'", f"WITH a AS (COPY nodes TO '{target}') SELECT 1", "SET enable_external_access=true",
                    "SET lock_configuration=false", "CREATE TABLE t (a INT)", "INSTALL httpfs", f"ATTACH '{(tmp_path / 'z.db').as_posix()}'"):
            with pytest.raises(duckdb.Error):
                con.execute(sql).fetchall()
            con.execute("ROLLBACK")
            con.execute("BEGIN TRANSACTION READ ONLY")
    finally:
        con.close()
    assert not (stored.ws.result_dir("res_static") / "tables" / "x.csv").exists() and not (tmp_path / "z.db").exists()


def test_sql_errors_help(run, tabled, monkeypatch):
    with pytest.raises(InputError) as e:
        run("results.sql", result_id="res_static", sql="SELECT von_mises FROM node_results")
    assert e.value.code == "sql_error" and "stress_von_mises" in e.value.hint and "node_faces(node, face)" in e.value.hint
    with pytest.raises(NotFoundError) as e:
        run("results.sql", result_id="res_thermal", sql="SELECT 1")
    assert e.value.code == "no_tables" and "results.tables" in e.value.hint
    monkeypatch.setattr(results, "SQL_TIMEOUT_S", 0.3)
    with pytest.raises(InputError) as e:
        run("results.sql", result_id="res_static", sql="SELECT count(*) FROM range(1000000) a, range(1000000) b WHERE a.range * b.range % 7 = 1")
    assert e.value.code == "sql_timeout"


# ---------------------------------------------------------------------------------- export and delete
def test_export_vtu(run, stored):
    out = run("results.export_vtu", result_id="res_static", step=0)
    path = stored.ws.result_dir("res_static") / "exports" / "step_000.vtu"
    assert out.path == str(path) and path.stat().st_size == out.size_bytes > 1000
    assert out.arrays == {"displacement": "m", "stress": "Pa", "strain": "1", "reaction_force": "N"}
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader

    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    assert reader.GetOutput().GetNumberOfPoints() == stored.mesh.n_nodes and reader.GetOutput().GetPointData().HasArray("displacement")


def test_delete(own):
    ctx = LocalContext(own.ws)
    call("results.probe", {"result_id": "res_static", "fields": ["displacement"], "points": [[0, 0, 0]]}, ctx)  # the mesh is cached now
    out = checked(call("results.delete", {"result_id": "res_static"}, ctx))
    assert out.deleted and out.freed_bytes > 0 and not own.ws.result_dir("res_static").exists()
    assert {r.result_id for r in call("results.list", {}, ctx).results} == {"res_modal", "res_thermal"}
    with pytest.raises(NotFoundError):
        call("results.delete", {"result_id": "res_static"}, ctx)


def test_delete_while_in_use(own):
    with open(own.ws.result_dir("res_static") / "fields.vtkhdf", "rb"):
        if sys.platform != "win32":
            pytest.skip("an open file blocks deletion only on Windows")
        with pytest.raises(FeaError) as e:
            call("results.delete", {"result_id": "res_static"}, LocalContext(own.ws))
    assert e.value.code == "result_busy"


def test_mesh_cache_is_bounded_and_follows_the_file(own):
    ctx = LocalContext(own.ws)
    for rid in ("res_static", "res_modal", "res_thermal"):
        call("results.info", {"result_id": rid}, ctx)
    assert len(resultio._MESHES) == resultio.MESH_CACHE_SIZE
    changed = store.load_result(own.ws, "res_thermal")
    changed.steps[0].node_fields["temperature"] += 10.0
    store.save_result(own.ws, changed, own.halves, result_id="res_thermal", overwrite=True, dtype="float64")
    out = call("results.extreme", {"result_id": "res_thermal", "field": "temperature"}, ctx)
    assert out.extreme.value == pytest.approx(T0 + 10.0)
