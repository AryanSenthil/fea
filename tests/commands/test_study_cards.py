"""results.compare_cards and results.export_card, and the code that a refused rule carries through the study commands."""

import json

import pytest
import stored_results
from test_study_parts import ask

import fea.commands.study_cards  # noqa: F401 - registers the commands
from fea.commands import _studyio
from fea.core.errors import FeaError, SelectionError
from fea.core.results import Check
from fea.core.study import StudySpec
from fea.core.testing import box_geometry
from fea.core.workspace import Workspace
from fea.engine.registry import get_command
from fea.results.store import load_result, save_result
from fea.studies.confidence import build_card, card_from_result, card_json, card_markdown, card_text


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    """Results of one study on one part, at two fidelities, one of another study, and one without a card."""
    ws = Workspace(tmp_path_factory.mktemp("cards") / "ws").ensure()
    stored = stored_results.fill(ws)

    def graded(result_id, fidelity, band, peak, part="geo_1", kind="pass"):
        result = stored_results.static_result(stored.mesh)
        result.study["geometry_id"] = part
        result.summary["max_displacement"] = peak
        result.confidence = build_card(fidelity=fidelity, checks=[Check(name="equilibrium", status=kind, message="Forces balance.")],
                                       error_bands={"displacement": band})
        save_result(ws, result, stored.mesh, result_id=result_id)

    graded("res_quick", "quick", 0.10, 1.05e-3)
    graded("res_fine", "accurate", 0.01, 1.00e-3)
    graded("res_other", "accurate", 0.01, 5.00e-3, part="geo_2", kind="warn")
    return ws


def test_two_runs_of_one_study_hold_the_quick_band_against_the_accurate_number(ws):
    out = ask(ws, "results.compare_cards", result_id="res_quick", other_id="res_fine")
    assert out.same_study and not out.same and out.notes == [] and out.details["fidelity"] == ["quick", "accurate"]
    assert len(out.coverage) == 1 and "covers" in out.coverage[0] and "5" in out.coverage[0]
    assert out.coverage[0] in out.summary and out.details["bands"][0]["quantity"] == "displacement"


def test_runs_of_different_parts_are_compared_without_their_numbers(ws):
    out = ask(ws, "results.compare_cards", result_id="res_fine", other_id="res_other")
    assert not out.same_study and out.coverage == [] and "not of one study" in out.notes[0]
    assert [c["name"] for c in out.details["checks"]] == ["equilibrium"]


def test_a_result_against_itself(ws):
    out = ask(ws, "results.compare_cards", result_id="res_fine", other_id="res_fine")
    assert out.same and "same result" in out.notes[0]


def test_a_card_is_exported_whole_in_each_format(ws):
    card = card_from_result(load_result(ws, "res_quick"))
    by = {f: ask(ws, "results.export_card", result_id="res_quick", format=f) for f in ("markdown", "json", "text")}
    assert by["markdown"].text == card_markdown(card) and by["text"].text == card_text(card)
    assert json.loads(by["json"].text) == json.loads(json.dumps(card_json(card)))
    assert ask(ws, "results.export_card", result_id="res_quick").format == "markdown" and by["json"].status == card.status


@pytest.mark.parametrize(("name", "args"), [("results.export_card", {"result_id": "res_static"}),
                                            ("results.compare_cards", {"result_id": "res_quick", "other_id": "res_static"})])
def test_a_result_without_a_card_is_named(ws, name, args):
    with pytest.raises(FeaError) as err:
        ask(ws, name, **args)
    assert err.value.code == "no_confidence_card" and "res_static" in err.value.message


def test_the_commands_only_read():
    for name in ("results.compare_cards", "results.export_card"):
        spec = get_command(name)
        assert spec.read_only and not spec.long_running and spec.handler.__module__ == "fea.commands.study_cards"


# ------------------------------------------------------------------------------------------ the code of a refused rule
def named_part():
    return box_geometry((0.2, 0.02, 0.02), {1: "held"})


def held_by(part, names, rule=None):
    return StudySpec.model_validate({"name": "s", "type": "static", "geometry_id": part.id, "materials": [{"material": "steel"}],
                                     "supports": [{"kind": "fixed", "faces": {"by": "name", "names": names, "rule": rule}}]})


@pytest.mark.parametrize(("names", "rule", "code"), [(["held"], {"by": "extreme", "direction": [1, 0, 0]}, "face_name_rule"),
                                                     (["nobody"], None, "selection_error")])
def test_a_refused_rule_keeps_its_code_up_to_the_error(names, rule, code):
    part = named_part()
    found = _studyio.resolve(held_by(part, names, rule), part)
    assert [p.code for p in found.problems] == [code]
    with pytest.raises(SelectionError) as err:
        _studyio.require_resolved(found)
    assert err.value.code == "selection_error"  # the error as a whole, as before
    row, = err.value.details["problems"]
    assert row["code"] == code and row["path"].startswith("supports[0]") and set(row) == {"path", "message", "hint", "code"}


def test_the_code_survives_the_process_that_reads_the_cad_shape():
    part = named_part()
    found = _studyio.resolve_apart(held_by(part, ["held"], {"by": "extreme", "direction": [1, 0, 0]}), part)
    assert [p.code for p in found.problems] == ["face_name_rule"]
