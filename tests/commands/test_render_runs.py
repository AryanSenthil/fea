"""A picture says which run it shows, what a buckling factor means as a load, and how its colours compare with the last run's."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from stored_results import FORCE, S0, checked, thermal_result
from test_results_runs import TIP, buckling_result, save_run

import fea.commands.render as render
from fea.core.testing import box_mesh
from fea.engine.local import LocalEngine
from fea.engine.registry import LocalContext, call

SMALL = {"width": 640, "height": 480}
VON_MISES = {"field": "stress.von_mises", **SMALL}


@pytest.fixture
def bench(workspace, can_render):
    """Two runs of one study: the second with twice the load and so with twice the stress."""
    mesh = box_mesh((0.2, 0.04, 0.02), (4, 2, 1))
    save_run(workspace, mesh, "res_one", revision=1)
    save_run(workspace, mesh, "res_two", revision=2, force=2 * FORCE, scale=2.0)

    def ask(name, /, **args):
        return checked(call(name, args, LocalContext(workspace)))

    return SimpleNamespace(ws=workspace, mesh=mesh, ask=ask)


@pytest.fixture
def titles(monkeypatch):
    """The title and subtitle each picture was drawn with."""
    seen = []
    draw = render.run_picture

    def noted(name, *args, **kwargs):
        seen.append((kwargs["title"], kwargs["subtitle"]))
        return draw(name, *args, **kwargs)

    monkeypatch.setattr(render, "run_picture", noted)
    return seen


# ------------------------------------------------------------------------------------ which run
def test_every_picture_names_the_revision_and_the_main_load(bench, titles):
    line = f"Revision 2 \N{MIDDLE DOT} force 32 kN in +X on face {TIP} \N{MIDDLE DOT} quick mesh"
    for name, more in (("render.field", VON_MISES), ("render.views", VON_MISES), ("render.vectors", {"field": "displacement", **SMALL})):
        out = bench.ask(name, result_id="res_two", **more)
        assert out.subtitle == line and line in out.description and line not in out.image.caption, name
        assert titles[-1] == ("bar pull: step 1 (static, linear stress)", line)
    assert bench.ask("render.field", result_id="res_one", **VON_MISES).subtitle.startswith("Revision 1 \N{MIDDLE DOT} force 16 kN in +X")


# ------------------------------------------------------------------------------------- buckling
def test_a_buckling_title_gives_the_factor_once_and_the_critical_load(bench, titles):
    save_run(bench.ws, bench.mesh, "res_b", study_id="study_b", result=buckling_result(bench.mesh))
    shape = {"result_id": "res_b", "field": "displacement.magnitude", **SMALL}
    out = bench.ask("render.field", step=1, **shape)
    title, subtitle = titles[-1]
    assert title == "bar column: step 1 (buckling mode 2: load factor 2.5), critical load 40 kN in -X, no physical amplitude"
    assert title.count("2.5") == 1 and out.image.caption.startswith(title)
    assert "applied force 16 kN in -X" in subtitle  # not to be mistaken for the critical load above it
    assert f"Critical load: force 40 kN in -X on face {TIP}, which is 2.5 times the applied 16 kN in -X." in out.description
    out = bench.ask("render.field", step=2, **shape)  # a higher mode has a load, too, but not the critical one
    assert "load factor 7), load 112 kN in -X" in titles[-1][0] and "ritical load" not in titles[-1][0] + out.description
    bench.ask("render.field", step=0, **shape)  # the reversed load
    assert "load factor -1.5), load 24 kN in +X" in titles[-1][0]


def test_several_loads_get_no_single_number_in_the_title(bench, titles):
    save_run(bench.ws, bench.mesh, "res_b", study_id="study_b", result=buckling_result(bench.mesh, (-FORCE, 0.0, 0.0), (0.0, 10.0, 0.0)))
    out = bench.ask("render.field", step=1, result_id="res_b", field="displacement.magnitude", **SMALL)
    assert "load factor 2.5) on all 2 loads together, no physical" in titles[-1][0]
    assert "40 kN in -X" in out.description and "25 N in +Y" in out.description


def test_an_animated_buckling_mode_says_its_load(bench, titles):
    save_run(bench.ws, bench.mesh, "res_b", study_id="study_b", result=buckling_result(bench.mesh))
    engine = LocalEngine(bench.ws)
    done = engine.wait(engine.submit("render.modes", {"result_id": "res_b", "steps": [1], "n_frames": 4, "width": 320, "height": 240}).id, 120)
    assert done.state == "succeeded", done.error
    assert "critical load 40 kN in -X" in titles[-1][0] and titles[-1][1].startswith("Revision 1")
    assert "Critical load: force 40 kN in -X" in json.dumps(done.result)


# ------------------------------------------------------------------------------- what can be seen
def test_a_marked_value_that_cannot_be_seen_is_said_to_be_hidden(bench):
    seen = bench.ask("render.field", result_id="res_one", view="iso_back", **VON_MISES)
    assert "), visible" in seen.description and "not visible" not in seen.description.split("min ")[0]
    back = bench.ask("render.field", result_id="res_one", view="left", clip="x", **VON_MISES)
    where = {e.kind: e.where for e in back.extremes}
    assert where == {"max": "cut away", "min": "visible"} and "Values on the part before the cut run from" in back.description
    front = bench.ask("render.field", result_id="res_one", view="right", clip="x", **VON_MISES)
    assert {e.kind: e.where for e in front.extremes}["min"] == "behind the cut" and "not visible (behind the cut)" in front.description


# --------------------------------------------------------------------------------- the same colours
def test_the_answer_says_what_the_colours_of_the_last_run_span(bench):
    first = bench.ask("render.field", result_id="res_one", **VON_MISES)
    assert first.other_run is None and not any("colours" in n for n in first.notes)
    second = bench.ask("render.field", result_id="res_two", **VON_MISES)
    other = second.other_run
    assert (other.result_id, other.revision, other.path) == ("res_one", 1, first.image.path)
    assert other.colour_range == first.colour_range == pytest.approx((S0, 2.75 * S0)) and not other.same_colours
    lo, hi = other.range_for_both
    assert lo <= S0 and 5.5 * S0 <= hi < 5.6 * S0  # both runs fit, in round numbers
    (note,) = (n for n in second.notes if "colours" in n)
    assert "do not compare" in note and "res_one (revision 1)" in note and "10.0 MPa to 27.5 MPa" in note and "20.0 MPa to 55.0 MPa" in note
    assert f"draw both with value_range [{lo:.10g}, {hi:.10g}]" in note

    # as the note says: the first one again with that range, then the second
    again = bench.ask("render.field", result_id="res_one", value_range=[lo, hi], **VON_MISES)
    assert again.colour_range == (lo, hi) and any(f"draw that one again with value_range [{lo:.10g}, {hi:.10g}]" in n for n in again.notes)
    both = bench.ask("render.field", result_id="res_two", value_range=[lo, hi], **VON_MISES)
    assert both.other_run.same_colours and any("colours mean the same" in n for n in both.notes)


def test_a_range_that_fits_is_offered_for_this_picture_alone(bench):
    bench.ask("render.field", result_id="res_one", value_range=[0.0, 8 * S0], **VON_MISES)
    out = bench.ask("render.field", result_id="res_two", **VON_MISES)
    assert any("draw this one again with value_range [0, 80000000] (Pa)" in n for n in out.notes)


def test_only_the_same_kind_of_picture_is_compared(bench):
    bench.ask("render.field", result_id="res_one", **VON_MISES)
    assert bench.ask("render.field", result_id="res_two", field="displacement.magnitude", **SMALL).other_run is None
    assert bench.ask("render.field", result_id="res_two", step=0, **VON_MISES).other_run is None  # another step
    assert bench.ask("render.field", result_id="res_two", faces=[TIP], **VON_MISES).other_run is None  # another part of the model
    assert bench.ask("render.views", result_id="res_two", **VON_MISES).other_run is not None  # the same colours from other sides
    save_run(bench.ws, bench.mesh, "res_else", study_id="study_else")
    assert bench.ask("render.field", result_id="res_else", **VON_MISES).other_run is None  # another study


def test_the_run_before_counts_first_and_a_lost_picture_not_at_all(bench):
    save_run(bench.ws, bench.mesh, "res_three", revision=3, scale=3.0)
    one, three = (bench.ask("render.field", result_id=r, **VON_MISES) for r in ("res_one", "res_three"))
    assert three.other_run.result_id == "res_one"  # the run before has no picture yet
    two = bench.ask("render.field", result_id="res_two", **VON_MISES)
    assert two.other_run.result_id == "res_one"  # not the later one, although its picture is newer
    assert bench.ask("render.field", result_id="res_three", **VON_MISES).other_run.result_id == "res_two"
    Path(two.image.path).unlink()
    assert bench.ask("render.field", result_id="res_three", **VON_MISES).other_run.result_id == "res_one"
    Path(one.image.path).with_suffix(".json").write_text("{not json", encoding="utf-8")
    assert bench.ask("render.field", result_id="res_three", **VON_MISES).other_run is None  # an unreadable note is no error


def test_temperatures_are_compared_in_degrees_and_drawn_in_kelvin(bench):
    result = thermal_result(bench.mesh)
    study = {**result.study, "materials": result.study["materials"][:1]}
    for rid, scale in (("res_warm", 1.0), ("res_hot", 1.1)):
        save_run(bench.ws, bench.mesh, rid, study_id="study_heat", scale=scale, result=dataclasses.replace(result, study=study))
    bench.ask("render.field", result_id="res_warm", field="temperature", **SMALL)
    out = bench.ask("render.field", result_id="res_hot", field="temperature", **SMALL)
    (note,) = (n for n in out.notes if "colours" in n)
    assert "26.9 °C to 127 °C" in note and note.endswith("(K)") and out.other_run.range_for_both[0] == pytest.approx(300.0, abs=0.2)


def test_a_picture_is_no_worse_off_when_its_note_cannot_be_written(bench, monkeypatch):
    def refuse(self, *args, **kwargs):
        raise PermissionError("held by a scanner")

    monkeypatch.setattr(render.Path, "write_text", refuse)
    out = bench.ask("render.field", result_id="res_one", **VON_MISES)
    assert Path(out.image.path).is_file() and [p.suffix for p in Path(out.image.path).parent.iterdir()] == [".png"]
