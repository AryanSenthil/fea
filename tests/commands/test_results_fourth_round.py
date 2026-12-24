"""The reading commands after the fourth round of checks: what a stored result says about settings without effect, filters that
can match nothing, ids in capitals, a face rule for results.face, and the hint for an unknown field."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from stored_results import DIVISIONS, H, L, W, checked, static_result, thermal_result

import fea.commands.results  # noqa: F401  (registers the commands)
from fea.commands import _geometryio, _studyio
from fea.core.errors import InputError, NotFoundError, SelectionError
from fea.core.geometry import BodyInfo, FaceInfo, GateReport, GeometryModel
from fea.core.results import Check
from fea.core.study import StudyType
from fea.core.testing import BOX_FACES, box_mesh
from fea.core.workspace import Workspace
from fea.engine.registry import LocalContext, call
from fea.results import store
from fea.results.store import save_result

AMPLITUDE = "Amplitude 'ramp' is defined, but no support, load or thermal condition follows it, so it has no effect."
MESH = "The study asks for a mesh that is not the one a run uses: mesh.fidelity = 'accurate' (the mesh: 'quick')."
GEOMETRY_ID = "geo_0123456789ab"


def box_model(geometry_id: str) -> GeometryModel:
    """A stand-in CAD model of the bar, its faces numbered as ``box_mesh`` numbers them."""
    size, faces = (L, W, H), []
    for axis in range(3):
        for side in range(2):
            low, high = [0.0] * 3, list(size)
            low[axis] = high[axis] = side * size[axis]
            normal = [0.0] * 3
            normal[axis] = 2.0 * side - 1.0
            faces.append(FaceInfo(id=2 * axis + side + 1, body=1, surface_type="plane", area=L * W * H / size[axis],
                                  centroid=tuple((a + b) / 2 for a, b in zip(low, high, strict=True)), bbox=(*low, *high),
                                  normal=tuple(normal), n_edges=4))
    bbox = (0.0, 0.0, 0.0, *size)
    body = BodyInfo(id=1, volume=L * W * H, centroid=(L / 2, W / 2, H / 2), bbox=bbox, face_ids=[f.id for f in faces])
    return GeometryModel(id=geometry_id, name="bar", source_path="", source_sha256="", length_unit="m", unit_scale_to_m=1.0,
                         bodies=[body], faces=faces, gate=GateReport(passed=True, checks=[]), brep_path="", bbox=bbox)


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    """Results of two studies (one of them with findings from before its run and a stored geometry), and a study without a run."""
    ws = Workspace(tmp_path_factory.mktemp("fourth") / "ws").ensure()
    mesh = box_mesh((L, W, H), DIVISIONS)
    pull = static_result(mesh)
    pull.study["geometry_id"] = GEOMETRY_ID
    pull.summary = {"run": {"study_id": "study_pull", "study_revision": 2, "geometry_id": GEOMETRY_ID}}
    pull.checks += [Check(name="amplitude_unused", status="warn", kind="note", message=AMPLITUDE),
                    Check(name="mesh_settings_not_used", status="warn", kind="note", message=MESH)]
    save_result(ws, pull, mesh, result_id="res_pull", dtype="float64")
    heat = thermal_result(dataclasses.replace(mesh, tet_body=np.ones(mesh.n_tets, dtype=np.int32)))
    heat.summary = {"run": {"study_id": "study_heat", "study_revision": 1}}
    save_result(ws, heat, mesh, result_id="res_heat", dtype="float64")
    folder = ws.geometry_dir(GEOMETRY_ID)
    folder.mkdir(parents=True)
    (folder / _geometryio.RECORD_NAME).write_text(box_model(GEOMETRY_ID).model_dump_json(), encoding="utf-8")
    (folder / _geometryio.IMPORT_LOG_NAME).write_text("{}", encoding="utf-8")
    empty = ws.study_dir("study_new")
    empty.mkdir(parents=True)
    (empty / _studyio.RECORD_NAME).write_text("{}", encoding="utf-8")
    return ws


@pytest.fixture
def run(ws):
    def go(name: str, /, **args):
        return checked(call(name, args, LocalContext(ws)))

    return go


# ------------------------------------------------------------------- what the stored result says about settings without effect
@pytest.mark.parametrize("command", ["results.summary", "results.info"])
def test_the_notes_carry_what_the_result_stores_about_an_unused_amplitude_and_unused_mesh_settings(run, command):
    notes = run(command, result_id="res_pull").notes
    assert AMPLITUDE in notes and MESH in notes
    assert AMPLITUDE not in run(command, result_id="res_heat").notes  # only where the result stores the finding


# -------------------------------------------------------------------------------------- filters that can match nothing
def test_a_list_filter_with_an_unknown_study_is_refused_with_the_studies_that_have_results(run):
    assert [r.result_id for r in run("results.list", study_id="study_pull").results] == ["res_pull"]
    with pytest.raises(NotFoundError) as e:
        run("results.list", study_id="study_000000000000")
    assert e.value.code == "unknown_study" and "no study 'study_000000000000'" in e.value.message
    assert "study_pull" in e.value.hint and "study_heat" in e.value.hint


def test_a_list_filter_with_the_id_of_a_result_says_that_it_is_not_a_study(run):
    with pytest.raises(NotFoundError) as e:
        run("results.list", study_id="res_pull")
    assert e.value.code == "unknown_study" and e.value.message == "'res_pull' is the id of a result, not of a study"
    assert "study_pull" in e.value.hint
    for other, what in (("geo_0123456789ab", "a geometry"), ("mesh_0123456789ab", "a mesh"), ("job_0123456789", "a job")):
        with pytest.raises(NotFoundError) as e:
            run("results.list", study_id=other)
        assert f"is the id of {what}, not of a study" in e.value.message


def test_a_stored_study_without_a_run_is_an_empty_list_and_not_an_error(run):
    out = run("results.list", study_id="study_new")
    assert out.results == [] and out.total == 0


def test_a_study_id_in_capitals_or_with_a_space_is_refused_with_the_way_to_write_it(run):
    for given in ("STUDY_PULL", " study_pull", "study_pull "):
        with pytest.raises(InputError) as e:
            run("results.list", study_id=given)
        assert e.value.code == "bad_study_id" and "write 'study_pull'" in e.value.hint
    for given in ("", "x" * 3000, "study/../x"):
        with pytest.raises(InputError) as e:
            run("results.list", study_id=given)
        assert e.value.code == "bad_study_id"


def test_an_unknown_study_type_is_refused_with_the_types_there_are(run):
    for given in ("statics", "", "Static"):
        with pytest.raises(InputError) as e:
            run("results.list", study_type=given)
        assert e.value.code == "unknown_study_type"
        assert all(t.value in e.value.hint for t in StudyType)
    assert [r.result_id for r in run("results.list", study_type="thermal").results] == ["res_heat"]
    assert run("results.list", study_type="buckling").total == 0  # a type that exists and has no result here


def test_the_text_of_the_list_filters_names_every_study_type():
    text = fea.commands.results.ListArgs.model_fields["study_type"].description
    assert all(t.value in text for t in StudyType)


# ---------------------------------------------------------------------------------------------------- ids of results
@pytest.mark.parametrize("given", ["RES_PULL", "Res_pull", " res_pull", "res_pull ", "res_pull\n"])
def test_a_result_id_in_capitals_or_with_a_space_is_refused_with_the_way_to_write_it(ws, run, given):
    for read in (lambda: store.result_info(ws, given), lambda: store.load_result(ws, given), lambda: store.delete_result(ws, given),
                 lambda: run("results.summary", result_id=given), lambda: run("results.delete", result_id=given)):
        with pytest.raises(InputError) as e:
            read()
        assert e.value.code == "bad_result_id" and "written in lower case, with nothing around it" in e.value.message
        assert "write 'res_pull'" in e.value.hint
    assert store.result_info(ws, "res_pull")["result_id"] == "res_pull"  # nothing was found, and nothing deleted, through the other spelling


def test_a_result_cannot_be_saved_under_an_id_in_capitals(tmp_path):
    mesh = box_mesh((L, W, H), (2, 1, 1))
    with pytest.raises(InputError) as e:
        save_result(Workspace(tmp_path).ensure(), static_result(mesh), mesh, result_id="res_Pull")
    assert e.value.code == "bad_result_id" and "write 'res_pull'" in e.value.hint
    assert not (tmp_path / "results" / "res_Pull").exists()


def test_an_id_that_is_no_id_at_all_gets_an_example(ws):
    for given in ("", "res/..", "..", 5, None):
        with pytest.raises(InputError) as e:
            store.result_info(ws, given)
        assert e.value.code == "bad_result_id" and "res_3f9a1c2b7d" in e.value.hint


# ------------------------------------------------------------------------------------------ a face rule for results.face
def test_results_face_takes_a_rule_as_loads_and_supports_do(run):
    listed = run("results.face", result_id="res_pull", step=0, field="reaction_force", faces=[BOX_FACES["x0"]])
    by_id = run("results.face", result_id="res_pull", step=0, field="reaction_force", faces={"by": "id", "ids": [BOX_FACES["x0"]]})
    by_rule = run("results.face", result_id="res_pull", step=0, field="reaction_force", faces={"by": "extreme", "direction": [-1, 0, 0]})
    assert by_id.faces == by_rule.faces == listed.faces == [BOX_FACES["x0"]]
    assert by_id.force == by_rule.force == listed.force and by_rule.text == listed.text
    plane = run("results.face", result_id="res_pull", field="stress.xx", faces={"by": "plane", "normal": [1, 0, 0]})
    assert plane.faces == [BOX_FACES["x1"]] and "face 2" in plane.text  # the face that the rule picked is named in the answer


def test_a_rule_that_picks_nothing_or_names_a_face_the_mesh_has_not_is_refused(run):
    with pytest.raises(SelectionError):
        run("results.face", result_id="res_pull", field="stress.xx", faces={"by": "name", "names": ["no such face"]})
    with pytest.raises(NotFoundError) as e:
        run("results.face", result_id="res_pull", field="stress.xx", faces={"by": "id", "ids": [99]})
    assert e.value.code == "unknown_face"
    with pytest.raises(InputError) as e:
        run("results.face", result_id="res_pull", field="stress.xx", faces={"by": "id", "ids": []})
    assert e.value.code == "no_faces"


def test_a_rule_that_is_written_wrong_names_the_field_and_the_kinds_of_rule(run):
    with pytest.raises(InputError) as e:
        run("results.face", result_id="res_pull", field="stress.xx", faces={"ids": [1]})
    assert e.value.message.startswith("faces: 'by' is missing") and "plane" in e.value.message and "{'by': 'id', 'ids': [1]}" in e.value.hint
    with pytest.raises(InputError) as e:
        run("results.face", result_id="res_pull", field="stress.xx", faces={"by": "plane", "normal": [0, 0, 1], "tolerance": float("nan")})
    assert e.value.message.startswith("faces.tolerance: ")


def test_a_rule_on_a_result_without_a_stored_geometry_says_so_and_names_the_faces(run):
    by_id = run("results.face", result_id="res_heat", field="temperature", faces={"by": "id", "ids": [BOX_FACES["x1"]]})
    assert by_id.faces == [BOX_FACES["x1"]]  # a list of ids needs no geometry
    with pytest.raises(InputError) as e:
        run("results.face", result_id="res_heat", field="temperature", faces={"by": "extreme", "direction": [1, 0, 0]})
    assert e.value.code == "no_geometry_for_rule" and "give the face ids as a list" in e.value.hint and "1-6" in e.value.hint


# ---------------------------------------------------------------------------------------- the hint for an unknown field
@pytest.mark.parametrize("command", ["results.extreme", "results.top", "results.line"])
def test_the_hint_of_a_command_that_takes_scalars_lists_scalars_first(run, command):
    args = {"start": (0.0, W / 2, H / 2), "end": (L, W / 2, H / 2)} if command == "results.line" else {}
    with pytest.raises(NotFoundError) as e:
        run(command, result_id="res_pull", field="no_such_field", **args)
    names = e.value.hint.removeprefix("available here: ").split(", ")
    assert names[0] == "displacement.x" and "displacement" in names  # the whole vector is still named, after the scalars
    shape = {f.name: f.shape for f in run("results.fields", result_id="res_pull").fields}
    kinds = [shape[n] == "scalar" for n in names if n in shape]
    assert kinds == sorted(kinds, reverse=True) and kinds[0] and not kinds[-1]
    for name in names[:3]:  # followed, the hint works
        run(command, result_id="res_pull", field=name, **args)


def test_the_closest_names_offered_to_such_a_command_start_with_one_it_can_take(run):
    with pytest.raises(NotFoundError) as e:
        run("results.extreme", result_id="res_pull", field="displacment")
    assert e.value.hint.startswith("did you mean 'displacement.")
    with pytest.raises(NotFoundError) as e:  # a command that takes vectors keeps the closest name first
        run("results.face", result_id="res_pull", field="displacment", faces=[1])
    assert e.value.hint.startswith("did you mean 'displacement' or") and "available here: displacement, displacement.x" in e.value.hint
