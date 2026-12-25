"""Change a load, run again: the answers must tell the runs of one study apart and say what changed between them."""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest
from stored_results import FORCE, checked, static_result

import fea.commands.results  # noqa: F401  (registers the commands)
from fea.core.study import StudySpec
from fea.core.testing import BOX_FACES, box_mesh
from fea.engine.registry import LocalContext, call
from fea.interfaces.cli import plan_parameters
from fea.results import store
from fea.results.store import save_result

TIP = BOX_FACES["x1"]


def buckling_result(mesh, *loads: tuple[float, float, float], factors=(-1.5, 2.5, 7.0)):
    """Three buckling modes of the bar; the lowest positive factor is not the first one."""
    result = static_result(mesh)
    study = {**result.study, "name": "bar column", "type": "buckling",
             "loads": [{**result.study["loads"][0], "vector": list(v)} for v in loads or [(-FORCE, 0.0, 0.0)]]}
    shape = np.zeros((mesh.n_nodes, 3))
    shape[:, 2] = mesh.nodes[:, 0]
    steps = [dataclasses.replace(result.steps[0], index=k, kind="buckling_mode", value=v, label=f"buckling mode {k + 1}: load factor {v:g}",
                                 node_fields={"displacement": shape}, elem_fields={}, meta={}) for k, v in enumerate(factors)]
    return dataclasses.replace(result, study=study, steps=steps)


def save_run(ws, mesh, result_id, *, revision=1, force=FORCE, fidelity="quick", backend="inhouse-cpu", note=None, mesh_id="mesh_a",
             study_id="study_bar", scale=1.0, result=None):
    """Store a result as study.run does: with the study of that revision and the record of the run."""
    result = result if result is not None else static_result(mesh)
    study = json.loads(json.dumps(result.study))
    study["mesh"] = {**study["mesh"], "fidelity": fidelity}
    if len(study["loads"]) == 1 and study["type"] == "static":
        study["loads"][0]["vector"] = [force, 0.0, 0.0]
    StudySpec.model_validate(study)
    steps = [dataclasses.replace(s, node_fields={k: v * scale for k, v in s.node_fields.items()}) for s in result.steps]
    made = dataclasses.replace(result, study=study, steps=steps, provenance=result.provenance.model_copy(update={"backend": backend}),
                               summary={"run": {"study_id": study_id, "study_revision": revision, "mesh_id": mesh_id, "note": note}})
    return save_result(ws, made, mesh, result_id=result_id, mesh_id=mesh_id, dtype="float64")


@pytest.fixture
def tried(workspace):
    """One study run four times: as it was, with twice the load, on a finer mesh, and once more without a change."""
    mesh, fine = box_mesh((0.2, 0.04, 0.02), (4, 2, 1)), box_mesh((0.2, 0.04, 0.02), (8, 2, 1))
    save_run(workspace, mesh, "res_z", revision=2, note="first look")
    save_run(workspace, mesh, "res_a", revision=3, force=2 * FORCE, scale=2.0)
    save_run(workspace, fine, "res_m", revision=4, force=2 * FORCE, scale=2.0, fidelity="accurate", mesh_id="mesh_b", backend="inhouse-gpu")
    save_run(workspace, fine, "res_n", revision=4, force=2 * FORCE, scale=2.0, fidelity="accurate", mesh_id="mesh_b", backend="inhouse-gpu")
    save_run(workspace, mesh, "res_other", study_id="study_other", revision=9)

    def ask(name, /, **args):
        return checked(call(name, args, LocalContext(workspace)))

    return SimpleNamespace(ws=workspace, mesh=mesh, fine=fine, ask=ask)


def test_the_list_tells_the_runs_apart(tried):
    rows = {r.result_id: r for r in tried.ask("results.list", study_id="study_bar").results}
    assert list(rows) == ["res_n", "res_m", "res_a", "res_z"]  # newest first, within one second, too
    first, second, third, fourth = rows["res_z"], rows["res_a"], rows["res_m"], rows["res_n"]
    assert [r.revision for r in (first, second, third, fourth)] == [2, 3, 4, 4] and {r.study_id for r in rows.values()} == {"study_bar"}
    assert first.load == f"force 16 kN in +X on face {TIP}" and second.load == f"force 32 kN in +X on face {TIP}"
    assert first.note == "first look" and second.note is None
    assert (first.mesh_id, first.fidelity, first.backend) == ("mesh_a", "quick", "inhouse-cpu")
    assert (third.mesh_id, third.fidelity, third.backend) == ("mesh_b", "accurate", "inhouse-gpu")
    assert first.n_elements == tried.mesh.n_tets and third.n_elements == tried.fine.n_tets

    assert first.compared_to is None and first.differs == "first stored run of this study"
    assert second.compared_to == "res_z" and second.differs == f"Force: 16 kN -> 32 kN in +X on face {TIP}"
    assert third.compared_to == "res_a" and "Force" not in third.differs
    for words in ("quick to accurate", "mesh_a -> mesh_b", f"({tried.mesh.n_tets:,} -> {tried.fine.n_tets:,} elements)", "inhouse-cpu -> inhouse-gpu"):
        assert words in third.differs, (words, third.differs)
    assert fourth.compared_to == "res_m" and fourth.differs.startswith("nothing: the same study, mesh and solver")


@pytest.mark.parametrize("name", ["results.info", "results.summary"])
def test_one_result_says_the_same_as_its_line_in_the_list(tried, name):
    for row in tried.ask("results.list").results:
        out = tried.ask(name, result_id=row.result_id)
        for field in ("study_id", "revision", "mesh_id", "fidelity", "n_elements", "backend", "note", "load", "differs", "compared_to"):
            assert getattr(out, field) == getattr(row, field), (row.result_id, field)


def test_a_deleted_run_and_a_result_without_a_study_are_no_error(tried):
    tried.ask("results.delete", result_id="res_a")
    row = next(r for r in tried.ask("results.list").results if r.result_id == "res_m")
    assert row.compared_to == "res_z" and "16 kN -> 32 kN" in row.differs  # against the run before it that is left
    save_result(tried.ws, static_result(tried.mesh), tried.mesh, result_id="res_plain")
    plain = tried.ask("results.info", result_id="res_plain")
    assert plain.study_id is None and plain.revision is None and plain.differs is None and plain.n_elements == tried.mesh.n_tets


def test_many_changes_stay_one_short_line(tried):
    mesh = tried.mesh
    result = static_result(mesh)
    load = result.study["loads"][0]
    many = [{**load, "faces": {"by": "id", "ids": [1 + k % 6]}, "vector": [100.0 + k, 7.0 * k, 0.0]} for k in range(40)]
    save_run(tried.ws, mesh, "res_many", revision=5, result=dataclasses.replace(result, study={**result.study, "loads": many}))
    out = tried.ask("results.info", result_id="res_many")
    assert len(out.differs) <= 700 and "more (study.diff lists them)" in out.differs and "\n" not in out.differs
    row = next(r for r in tried.ask("results.list").results if r.result_id == "res_many")
    assert len(row.differs) <= 260 and row.load.endswith("(and 39 more)")


def test_the_list_stays_short_enough_for_a_text_client(workspace, monkeypatch):
    """What the description of 'limit' promises: 25 runs of one study still come with a text copy."""
    from fea.commands.results import TEXT_ANSWER_CHARS

    mesh = box_mesh((0.2, 0.04, 0.02), (2, 1, 1))
    for k in range(25):
        save_run(workspace, mesh, f"res_{k:010d}", revision=k + 1, force=1000.0 * (k + 1), note="a short note of a few words")
    out = call("results.list", {}, LocalContext(workspace))
    assert len(json.dumps(out.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"))) < TEXT_ANSWER_CHARS


def test_the_summary_of_a_buckling_run_gives_the_critical_load(tried):
    save_run(tried.ws, tried.mesh, "res_buckling", result=buckling_result(tried.mesh))
    out = tried.ask("results.summary", result_id="res_buckling").summary
    assert out["load_factors"]["critical"] == 2.5 and out["critical_load"]["value"] == pytest.approx(2.5 * FORCE)
    assert out["critical_load"]["text"] == f"force 40 kN in -X on face {TIP}, which is 2.5 times the applied 16 kN in -X"


@pytest.mark.parametrize("name", ["results.info", "results.summary"])
def test_what_only_the_run_knows_is_shown(tried, name):
    def numbers(result_id):
        out = tried.ask(name, result_id=result_id)
        return out.numbers if name == "results.info" else out.summary

    save_run(tried.ws, tried.mesh, "res_buckling", result=buckling_result(tried.mesh))
    assert numbers("res_buckling")["critical_load"]["text"].startswith("force 40 kN in -X")
    for result_id, stored in (("res_cooled", {"heat_by_convection": 7.5, "heat_by_radiation": 2.5, "heat_by_own_conditions": {"convection": 1.5, "radiation": 0.0}}),
                              ("res_hit", {"max_von_mises_over_time": 3e8, "max_von_mises_time": 2e-5, "max_von_mises_stored_times": 21,
                                           "max_von_mises_all_steps": 3.6e8, "max_von_mises_all_steps_time": 1.7e-5,
                                           "max_von_mises_all_steps_element": 12, "max_von_mises_points_stored": 2.9e8,
                                           "max_von_mises_all_steps_until": 2e-5, "max_von_mises_missed": 8e7, "max_von_mises_missed_element": 40})):
        save_result(tried.ws, dataclasses.replace(static_result(tried.mesh), summary=stored), tried.mesh, result_id=result_id)
    cooled, hit = numbers("res_cooled"), numbers("res_hit")
    assert [cooled[k]["value"] for k in ("heat_by_convection", "heat_by_radiation")] == [7.5, 2.5] and cooled["heat_by_own_conditions"]["value"]["convection"] == 1.5
    assert (hit["max_von_mises_over_time"]["value"], hit["max_von_mises_over_time"]["stored_times"]) == (3e8, 21)
    assert (hit["max_von_mises_all_steps"]["value"], hit["max_von_mises_all_steps"]["at_stored_times"], hit["max_von_mises_all_steps"]["element"]) == (3.6e8, 2.9e8, 12)
    assert [hit["max_von_mises_all_steps"][key] for key in ("until", "missed_most", "missed_most_element")] == [2e-5, 8e7, 40]
    if name == "results.info":
        assert numbers("res_z") == {}  # nothing that its fields do not say


def test_a_mesh_made_with_a_size_is_named_by_it(tried):
    """'custom' says nothing: two runs on meshes of different sizes looked the same."""
    def custom(size):
        result = static_result(tried.mesh)
        return dataclasses.replace(result, study={**result.study, "mesh": {**result.study["mesh"], "size": size}})

    save_run(tried.ws, tried.mesh, "res_s1", revision=5, fidelity="custom", result=custom(0.003), mesh_id="mesh_c")
    save_run(tried.ws, tried.mesh, "res_s2", revision=5, fidelity="custom", result=custom(0.0025), mesh_id="mesh_d")
    rows = {r.result_id: r for r in tried.ask("results.list", study_id="study_bar").results}
    assert (rows["res_s1"].fidelity, rows["res_s2"].fidelity, rows["res_z"].fidelity) == ("3 mm", "2.5 mm", "quick")
    assert "mesh mesh_c -> mesh_d (3 mm -> 2.5 mm)" in rows["res_s2"].differs, rows["res_s2"].differs
    from fea.commands._resultio import open_result, run_line

    assert "2.5 mm mesh" in run_line(open_result(tried.ws, "res_s2").info) and "quick mesh" in run_line(open_result(tried.ws, "res_z").info)


def test_solver_options_are_compared_one_by_one(tried):
    """One changed option printed both whole lists."""
    def with_options(**extra):
        result = static_result(tried.mesh)
        return dataclasses.replace(result, study={**result.study, "solver": {**result.study["solver"], "extra": extra}})

    save_run(tried.ws, tried.mesh, "res_o1", revision=5, result=with_options(nl_growth_factor=1.2, nl_cut_factor=0.4))
    save_run(tried.ws, tried.mesh, "res_o2", revision=6, result=with_options(nl_growth_factor=1.5, nl_cut_factor=0.4))
    differs = tried.ask("results.info", result_id="res_o2").differs
    assert "'nl_growth_factor' changed from 1.2 to 1.5" in differs and "nl_cut_factor" not in differs, differs


def test_a_step_says_its_value_once(tried):
    save_run(tried.ws, tried.mesh, "res_buckling", result=buckling_result(tried.mesh))
    from fea.commands._resultio import open_result, step_text

    res = open_result(tried.ws, "res_buckling")
    assert step_text(res.step_ref(1)) == "1 (buckling mode 2: load factor 2.5)"
    static = open_result(tried.ws, "res_z")
    assert step_text(static.step_ref(1)) == "1 (static, linear stress)"


def test_results_fields_takes_the_result_by_place_like_the_other_commands():
    """``fea results fields res_...``: the command line gives a place to what the input schema asks for."""
    import inspect

    from fea.engine.registry import get_command

    def by_place(name):
        plan = plan_parameters(get_command(name).input_model.model_json_schema())
        return [p.name for p in plan.params if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD]

    assert by_place("results.fields") == by_place("results.info") == ["result_id"]
    assert plan_parameters(get_command("results.fields").input_model.model_json_schema()).params[0].default is None  # may be left out


def test_the_list_reads_a_changed_record_again(tried):
    assert [e["result_id"] for e in store.list_results(tried.ws)][:4] == ["res_z", "res_a", "res_m", "res_n"]
    tried.ask("results.delete", result_id="res_z")
    save_run(tried.ws, tried.mesh, "res_z", revision=8, note="again")  # the same id, another run
    row = next(r for r in tried.ask("results.list").results if r.result_id == "res_z")
    assert row.revision == 8 and row.note == "again" and row.compared_to == "res_n"
