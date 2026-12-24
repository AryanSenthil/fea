"""What study.run refuses, what the owner can accept, and what is written down when the owner does.

A run is refused for a part that failed its geometry check, for a mesh whose verdict is "ask_owner" or "no", for a mesh
of the fallback mesher that shows signs of not being the part, and for a failing check before the run. Each refusal is a
project error with a stable code that says what to do; an acceptance has to be in the call, and it is kept with the
result. Real STEP files, real meshers, jobs of ``LocalEngine``.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
from test_study_parts import FIXED, TIP_LOAD, ask, bar_study, job, own_copy, study_shop

from fea.commands import _studyio as store
from fea.core.errors import FeaError, GateFailure, InputError, MeshError
from fea.engine.local import LocalEngine

TOP_PRESSURE = {"kind": "pressure", "faces": {"by": "name", "names": ["top"]}, "magnitude": "1 MPa"}
EVERY_YES = {"owner_accepts_failed_geometry": True, "owner_accepts_mesh": True, "owner_accepts_mesh_warnings": True}


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """A workspace of this module's own: the bar with its Gmsh mesh, a second mesh of it by the fallback mesher (which
    always asks for the owner), and a part of two bodies imported as one, which fails the geometry check."""
    pytest.importorskip("pytetwild")
    from fea.geometry.fixtures import build

    folder = tmp_path_factory.mktemp("refusals")
    own = own_copy(study_shop(tmp_path_factory), folder)
    wild = ask(own.ws, "mesh.generate", geometry_id=own.bar, fidelity="quick", mesher="tetwild")
    assert wild.usable == "ask_owner"
    broken = ask(own.ws, "geometry.import", path=str(build("two_bodies_unexpected", folder).step_path), expect_bodies=1)
    assert broken.may_simulate is False
    with pytest.raises(GateFailure) as refused:  # the mesh command refuses it in the same way
        ask(own.ws, "mesh.generate", geometry_id=broken.geometry_id, fidelity="quick")
    assert refused.value.code == "geometry_gate_failed"
    broken_mesh = ask(own.ws, "mesh.generate", geometry_id=broken.geometry_id, fidelity="quick", owner_accepts_failed_geometry=True)
    return SimpleNamespace(ws=own.ws, folder=folder, bar=own.bar, mesh=own.mesh, wild=wild.mesh_id, broken=broken.geometry_id, broken_mesh=broken_mesh.mesh_id)


def failed_run(ws, study_id, **args) -> dict:
    """A run that must be refused: the error of the failed job, as a client gets it."""
    before = sorted(p.name for p in (ws.root / "results").iterdir())
    done, _ = job(ws, "study.run", study_id=study_id, **args)
    assert done.state == "failed" and done.result is None, (done.state, done.result)
    assert sorted(p.name for p in (ws.root / "results").iterdir()) == before  # a refused run stores nothing
    assert done.error["message"] and done.error["hint"]
    return done.error


def good_run(ws, study_id, **args) -> dict:
    done, _ = job(ws, "study.run", study_id=study_id, **args)
    assert done.state == "succeeded", done.error
    return done.result


def record_of(ws, result_id) -> dict:
    return json.loads((ws.result_dir(result_id) / "result.json").read_text(encoding="utf-8"))


def owner_lines(ws, result_id) -> list[str]:
    """The owner's assumptions on the confidence card of a stored result."""
    return [a["text"] for a in record_of(ws, result_id)["confidence"]["assumptions"] if a["source"] == "owner"]


# --------------------------------------------------------------------------------- a failed geometry
def test_a_part_that_failed_its_check_runs_only_with_the_owners_yes(site):
    made = ask(site.ws, "study.create", name="Two bodies taken for one", type="static", geometry_id=site.broken, material="steel")
    ask(site.ws, "study.update", study_id=made.study_id, add={"supports": [{"kind": "fixed", "faces": {"by": "name", "names": ["fixed", "load"]}}],
                                                              "loads": [{**TOP_PRESSURE, "faces": {"by": "id", "ids": [3, 10]}}]})
    seen = ask(site.ws, "study.check", study_id=made.study_id)
    assert seen.can_run == "ask_owner" and seen.verdict.startswith("ASK THE OWNER: ") and "do not accept on your own judgement" in seen.verdict
    assert [(a.code, a.accept_with) for a in seen.ask_owner] == [("geometry_failed", "owner_accepts_failed_geometry=true"), ("mesh_needs_owner", "owner_accepts_mesh=true")]
    assert "body_count_mismatch" in seen.ask_owner[0].text and seen.blocked_by == []

    error = failed_run(site.ws, made.study_id)
    assert error["code"] == "geometry_gate_failed" and "body_count_mismatch" in error["message"] and "2 points need the owner's yes" in error["message"]
    assert "owner_accepts_failed_geometry=true, owner_accepts_mesh=true" in error["hint"] and "Only when the owner has read these" in error["hint"]
    assert [p["code"] for p in error["details"]["points"]] == ["geometry_failed", "mesh_needs_owner"]
    error = failed_run(site.ws, made.study_id, owner_accepts_failed_geometry=True)  # one yes is not the other
    assert error["code"] == "mesh_needs_owner" and "owner_accepts_mesh=true" in error["hint"]
    error = failed_run(site.ws, made.study_id, owner_accepts_mesh=True)
    assert error["code"] == "geometry_gate_failed"

    out = good_run(site.ws, made.study_id, owner_accepts_failed_geometry=True, owner_accepts_mesh=True)
    assert len(out["accepted"]) == 2 and "failed its check (body_count_mismatch)" in out["accepted"][0]
    assert "It ran only because 2 points were accepted or overridden: see 'accepted'." in out["verdict"]
    assert out["assumptions_by_source"]["owner"] == 2  # the acceptance is on the card, as the owner's
    run = record_of(site.ws, out["result_id"])["summary"]["run"]
    assert [(a["code"], a["argument"]) for a in run["accepted"]] == [("geometry_failed", "owner_accepts_failed_geometry"), ("mesh_needs_owner", "owner_accepts_mesh")]
    assert owner_lines(site.ws, out["result_id"]) == out["accepted"]


# --------------------------------------------------------------------------- a mesh that asks the owner
def test_a_mesh_whose_verdict_is_ask_owner_runs_only_with_the_owners_yes(site):
    study_id = bar_study(site, "On the fallback mesh")
    assert ask(site.ws, "study.check", study_id=study_id).blocked_by[0].code == "mesh_not_chosen"  # two meshes: the owner's choice
    seen = ask(site.ws, "study.check", study_id=study_id, mesh_id=site.wild)
    assert seen.can_run == "ask_owner" and [(a.code, a.accept_with) for a in seen.ask_owner] == [("mesh_needs_owner", "owner_accepts_mesh=true")]
    assert "fTetWild" in seen.ask_owner[0].text and "ftetwild" in seen.mesh
    error = failed_run(site.ws, study_id, mesh_id=site.wild)
    assert error["code"] == "mesh_needs_owner" and "fTetWild" in error["message"] and "owner_accepts_mesh=true" in error["hint"]
    assert error["details"]["points"] == [{"code": "mesh_needs_owner", "text": error["message"], "accept_with": "owner_accepts_mesh", "fix": error["details"]["points"][0]["fix"]}]
    error = failed_run(site.ws, study_id, mesh_id=site.wild, owner_accepts_failed_geometry=True, owner_accepts_mesh_warnings=True)  # the wrong yes
    assert error["code"] == "mesh_needs_owner"
    assert failed_run(site.ws, study_id)["code"] == "mesh_not_chosen"

    out = good_run(site.ws, study_id, mesh_id=site.wild, owner_accepts_mesh=True)
    assert out["mesh_id"] == site.wild and len(out["accepted"]) == 1 and "fTetWild" in out["accepted"][0]
    assert "It ran only because 1 point was accepted or overridden" in out["verdict"]
    assert owner_lines(site.ws, out["result_id"]) == out["accepted"]
    plain = good_run(site.ws, study_id, mesh_id=site.mesh)  # the Gmsh mesh needs no yes, and none is recorded
    assert plain["accepted"] == [] and owner_lines(site.ws, plain["result_id"]) == []


def test_a_mesh_judged_unusable_is_never_run(site, monkeypatch):
    """Verdict "no" cannot be accepted by anybody. The verdict is set by hand here: making a really unusable mesh takes a minute."""
    real = store.mesh_summary
    monkeypatch.setattr(store, "mesh_summary", lambda ws, mesh: {**real(ws, mesh), "usable": "no", "verdict": "NOT USABLE: 312 elements are inverted."})
    study_id = bar_study(site, "On a bad mesh")
    seen = ask(site.ws, "study.check", study_id=study_id, mesh_id=site.mesh)
    assert seen.can_run == "no" and [(b.code, b.can_override) for b in seen.blocked_by] == [("mesh_not_usable", False)] and "inverted" in seen.blocked_by[0].text
    with pytest.raises(MeshError) as refused:
        ask(site.ws, "study.run", study_id=study_id, mesh_id=site.mesh, **EVERY_YES, override_checks=["mesh_not_usable"])
    assert refused.value.code == "mesh_not_usable" and "mesh.generate" in refused.value.hint


def test_signs_that_a_fallback_mesh_is_not_the_part(site):
    """The settled rule: the surface off the part (1), part of the part missing (2) and a volume out of bound (4) block
    unless the owner accepts; a face without triangles (3) blocks only a study that uses that face, and cannot be accepted."""
    study_id = bar_study(site, "Signs")
    real = store.open_mesh(site.ws, site.wild)
    settled = store.resolve(store.open_study(site.ws, study_id).spec, store.open_geometry(site.ws, site.bar).model).study

    def points(change) -> list[store.Point]:
        mesh = type(real)(real.folder, copy.deepcopy(real.record), real.report)
        change(mesh.meta)
        return [p for p in store.mesh_points(site.ws, mesh, site.bar, settled) if p.code != "mesh_needs_owner"]

    assert store.tetwild_signs(real.meta) == {} and points(lambda meta: None) == []
    tolerance = float(real.meta["envelope_m"]) + float(real.meta["tessellation"]["deflection_m"])
    for sign, change in ((1, lambda meta: meta["hausdorff"].update(mesh_to_cad_m=3 * tolerance)),
                         (2, lambda meta: meta["hausdorff"].update(cad_to_mesh_m=3 * tolerance)),
                         (4, lambda meta: meta["volume"].update(within_bound=False, relative_difference=0.08, tolerance_bound_rel=0.01))):
        found = points(change)
        assert [(p.code, p.accept_with) for p in found] == [("mesh_not_the_part", "owner_accepts_mesh_warnings")], sign
        with pytest.raises(MeshError) as refused:
            store.settle_points(found, {"owner_accepts_mesh": True})
        assert refused.value.code == "mesh_not_the_part" and "owner_accepts_mesh_warnings=true" in refused.value.hint
        assert store.settle_points(found, {"owner_accepts_mesh_warnings": True}) == found
    unused = points(lambda meta: meta["face_tagging"].update(faces_without_triangles=[3]))  # face 3 carries nothing in this study
    assert unused == []
    used = points(lambda meta: meta["face_tagging"].update(faces_without_triangles=[2, 3]))  # face 2 carries the load
    assert [(p.code, p.accept_with) for p in used] == [("mesh_face_missing", None)] and "face 2 (loads[0])" in used[0].text
    with pytest.raises(MeshError) as refused:
        store.settle_points(used, {name: True for name in EVERY_YES})
    assert refused.value.code == "mesh_face_missing"


# ----------------------------------------------------------------------------- failing checks before a run
def test_a_failing_check_blocks_the_run_and_an_override_is_written_down(site):
    made = ask(site.ws, "study.create", name="No load yet", type="static", geometry_id=site.bar, material="steel")
    ask(site.ws, "study.update", study_id=made.study_id, add={"supports": [FIXED]})
    seen = ask(site.ws, "study.check", study_id=made.study_id, mesh_id=site.mesh)
    assert seen.can_run == "no" and [(b.code, b.can_override) for b in seen.blocked_by] == [("loads_present", True)]
    error = failed_run(site.ws, made.study_id, mesh_id=site.mesh)
    assert error["code"] == "preflight_failed" and error["message"].startswith("1 check failed before the run: (1) The static study has no loads")
    assert "Add a force" in error["hint"] and "override_checks=['loads_present']" in error["hint"] and "Only when the owner has read it" in error["hint"]
    assert error["details"]["checks"] == [{"name": "loads_present", "message": seen.blocked_by[0].text, "hint": seen.blocked_by[0].fix, "where": None, "can_override": True}]
    assert failed_run(site.ws, made.study_id, mesh_id=site.mesh, override_checks=["supports_present"])["code"] == "preflight_failed"  # another check's name

    out = good_run(site.ws, made.study_id, mesh_id=site.mesh, override_checks=["loads_present", "supports_present"])
    assert out["accepted"] == ["Run past a failing check by the owner's decision (loads_present): The static study has no loads and no prescribed "
                               "non-zero displacement, so every result would be zero."]
    assert out["warning_texts"][0].startswith("FAIL, run past by the owner's decision: The static study has no loads")
    assert "It ran only because 1 point was accepted or overridden" in out["verdict"]
    assert any("supports_present" in note and "did not fail" in note for note in out["notes"])
    record = record_of(site.ws, out["result_id"])
    assert [c["name"] for c in record["summary"]["run"]["overridden_checks"]] == ["loads_present"]
    assert record["summary"]["preflight"]["counts"]["fail"] == 1 and record["summary"]["preflight"]["not_passed"][0]["name"] == "loads_present"
    assert owner_lines(site.ws, out["result_id"]) == out["accepted"]


def test_what_no_override_can_pass(site):
    made = ask(site.ws, "study.create", name="No material", type="static", geometry_id=site.bar)
    ask(site.ws, "study.update", study_id=made.study_id, add={"supports": [FIXED], "loads": [TIP_LOAD]})
    error = failed_run(site.ws, made.study_id, mesh_id=site.mesh, override_checks=["material_missing"], **EVERY_YES)
    assert error["code"] in ("preflight_failed", "material_missing") and "material" in error["message"] and "override_checks" not in error["hint"]

    study_id = bar_study(site, "A rule that picks nothing")
    ask(site.ws, "study.update", study_id=study_id, add={"loads": [{"kind": "pressure", "faces": {"by": "name", "names": ["flange"]}, "magnitude": "1 MPa"}]})
    error = failed_run(site.ws, study_id, mesh_id=site.mesh, override_checks=["selection_error", "empty_selection"], **EVERY_YES)
    assert error["code"] == "selection_error" and "loads[1]" in error["message"] and "flange" in error["message"]

    error = failed_run(site.ws, bar_study(site, "A mesh of another part"), mesh_id=site.broken_mesh, **EVERY_YES)
    assert error["code"] == "mesh_of_other_geometry"


def test_temperatures_from_another_mesh_are_refused(site):
    heat = ask(site.ws, "study.create", name="Heat on the Gmsh mesh", type="thermal", geometry_id=site.bar, material="steel")
    ask(site.ws, "study.update", study_id=heat.study_id, add={"thermal": [
        {"kind": "fixed_temperature", "faces": {"by": "name", "names": ["fixed"]}, "temperature": "20 degC"},
        {"kind": "heat_flow", "faces": {"by": "name", "names": ["load"]}, "power": "2 W"}]})
    temperatures = good_run(site.ws, heat.study_id, mesh_id=site.mesh)["result_id"]
    grow = ask(site.ws, "study.create", name="Growth on the other mesh", type="thermal_stress", geometry_id=site.bar, material="steel")
    ask(site.ws, "study.update", study_id=grow.study_id, add={"supports": [FIXED]}, temperature_from=temperatures)
    error = failed_run(site.ws, grow.study_id, mesh_id=site.wild, owner_accepts_mesh=True)
    assert error["code"] == "temperature_mesh_mismatch" and "same mesh" in error["hint"]
    ask(site.ws, "study.update", study_id=grow.study_id, temperature_from="res_0123456789")
    assert failed_run(site.ws, grow.study_id, mesh_id=site.mesh)["code"] == "unknown_result"
    # the same for a load of a static study
    for named, mesh, code in ((temperatures, site.wild, "temperature_mesh_mismatch"), ("res_0123456789", site.mesh, "unknown_result")):
        held = ask(site.ws, "study.create", name=f"Load, {code}", type="static", geometry_id=site.bar, material="steel")
        ask(site.ws, "study.update", study_id=held.study_id, add={"supports": [FIXED], "loads": [{"kind": "temperature_result", "result_id": named}]})
        error = failed_run(site.ws, held.study_id, mesh_id=mesh, owner_accepts_mesh=True)
        assert error["code"] == code and named in error["message"]


def test_bad_arguments_of_a_run_are_project_errors(site):
    study_id = bar_study(site, "Bad run calls")
    for args, kind, code in (({"study_id": "study_0000000000"}, FeaError, "unknown_study"),
                             ({"study_id": study_id, "mesh_id": "mesh_000000000000"}, FeaError, "unknown_mesh"),
                             ({"study_id": study_id, "owner_accepts_mesh": "certainly"}, InputError, "invalid_input"),
                             ({"study_id": study_id, "override_checks": "loads_present"}, InputError, "invalid_input"),
                             ({"study_id": study_id, "fidelity": "quick"}, InputError, "invalid_input")):
        with pytest.raises(kind) as caught:
            ask(site.ws, "study.run", **args)
        assert caught.value.code == code and caught.value.hint, (args, caught.value)


# ------------------------------------------------------------------------------------------- cancel
def test_a_cancelled_run_stores_nothing(site):
    study_id = bar_study(site, "Stopped")
    before = sorted(p.name for p in (site.ws.root / "results").iterdir())
    with LocalEngine(site.ws) as engine:
        queued = engine.submit("study.run", {"study_id": study_id, "mesh_id": site.mesh})
        engine.wait_events(queued.id, after=0, timeout=60)  # it has started: the first progress line is out
        engine.cancel(queued.id)
        done = engine.wait(queued.id, timeout=120)
    assert done.state == "cancelled" and done.result is None
    assert sorted(p.name for p in (site.ws.root / "results").iterdir()) == before
    assert ask(site.ws, "study.get", study_id=study_id).results == []
    assert good_run(site.ws, study_id, mesh_id=site.mesh)["result_id"]  # and the study runs afterwards


# ------------------------------------------------------------------- the geometry behind a study
def test_deleting_a_geometry_asks_about_the_studies_made_from_it(tmp_path_factory, tmp_path):
    own = own_copy(study_shop(tmp_path_factory), tmp_path)
    study_id = bar_study(own, "Depends on the bar")
    with pytest.raises(InputError) as refused:
        ask(own.ws, "geometry.delete", geometry_id=own.bar)
    assert refused.value.code == "geometry_in_use" and f"study {study_id}" in refused.value.details["dependents"]
    kept = ask(own.ws, "geometry.delete", geometry_id=own.bar, dependents="keep")
    assert f"study {study_id}" in kept.orphaned
    seen = ask(own.ws, "study.check", study_id=study_id)  # the study is still there and says what it lacks
    assert seen.can_run == "no" and seen.blocked_by[0].code == "unknown_geometry" and seen.blocked_by[0].where == "geometry_id"
    with pytest.raises(FeaError) as gone:
        ask(own.ws, "study.run", study_id=study_id)
    assert gone.value.code in ("unknown_geometry", "geometry_not_found") and gone.value.hint
    assert ask(own.ws, "study.get", study_id=study_id).geometry_id == own.bar


def test_a_part_that_passed_only_against_looser_limits_says_so_in_every_study_answer(tmp_path_factory, tmp_path):
    from fea.geometry.fixtures import build

    own = own_copy(study_shop(tmp_path_factory), tmp_path)
    part = ask(own.ws, "geometry.import", path=str(build("cantilever_bar", tmp_path).step_path), limits={"tiny_edge_rel": 1e-7}, owner_approved_limits=True)
    assert part.may_simulate and part.geometry_id != own.bar
    mesh = ask(own.ws, "mesh.generate", geometry_id=part.geometry_id, fidelity="quick")
    words = "passed the geometry check only against limits looser than the default: tiny_edge_rel"
    made = ask(own.ws, "study.create", name="Looser limits", type="static", geometry_id=part.geometry_id, material="steel")
    assert len(made.warnings) == 1 and words in made.warnings[0]
    changed = ask(own.ws, "study.update", study_id=made.study_id, add={"supports": [FIXED], "loads": [TIP_LOAD]})
    assert words in changed.warnings[-1]
    seen = ask(own.ws, "study.check", study_id=made.study_id)
    assert seen.can_run == "yes" and words in seen.description[2] and seen.description[1].startswith("Geometry:")
    assert seen.assumptions[0].source == "owner" and words in seen.assumptions[0].text and seen.assumption_counts["owner"] == 1
    out = good_run(own.ws, made.study_id)
    assert out["mesh_id"] == mesh.mesh_id and words in out["notes"][0] and out["accepted"] == []
    assert out["assumptions_by_source"]["owner"] == 1 and words in owner_lines(own.ws, out["result_id"])[0]  # the card has it from the mesh record
    plain = ask(own.ws, "study.create", name="Default limits", type="static", geometry_id=own.bar, material="steel")
    assert plain.warnings == []
