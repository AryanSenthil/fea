"""Pictures: a cut is drawn from the side that shows its face, a modal study shows no load it did not use, and the mode
animations of one answer stay small enough to be received."""

from __future__ import annotations

from pathlib import Path

import pytest
from stored_results import L, checked, modal_result

import fea.commands.render as render
import fea.commands.results  # noqa: F401 - registers results.list
from fea.commands._resultio import run_line
from fea.core.geometry import FacesById
from fea.core.study import ForceLoad
from fea.core.testing import BOX_FACES, box_mesh
from fea.engine.registry import LocalContext, call
from fea.results.loads import main_load
from fea.results.store import result_info, save_result
from fea.viz.render import VIEWS

Image = pytest.importorskip("PIL.Image")
SMALL = {"width": 640, "height": 480}


def _towards(camera) -> list[float]:
    return [p - q for p, q in zip(camera.position, camera.focal_point, strict=True)]


# ------------------------------------------------------------------------------------------- the cut
def test_the_view_of_a_cut_is_the_one_that_shows_the_cut_face():
    """No window needed: which view a cut is drawn from."""
    for clip, normal, expected in (("x", (1, 0, 0), "iso"), ("-y", (0, -1, 0), "iso"), ("z", (0, 0, 1), "iso"),
                                   ("y", (0, 1, 0), "iso_back"), ("-x", (-1, 0, 0), "iso_back"), ("-z", (0, 0, -1), (1.0, -1.0, -1.0))):
        cut = {"origin": [0, 0, 0], "normal": list(normal)}
        view, notes = render._cut_view("iso", VIEWS["iso"][0], cut, chosen=False)
        assert view == expected, clip
        towards = VIEWS[view][0] if isinstance(view, str) else view
        assert render._facing(towards, normal) >= render.CUT_FACING
        assert bool(notes) == (expected != "iso")
    # a slanted cut that both isometric views see edge-on is looked at straight on
    assert render._view_of_cut((1.0, 1.0, 0.0)) == (1.0, 1.0, 0.0)
    # a view the caller chose is kept, and the note names the view that shows the face
    view, notes = render._cut_view("iso", VIEWS["iso"][0], {"origin": [0, 0, 0], "normal": [0, 1, 0]}, chosen=True)
    assert view == "iso" and notes == ["the cut face cannot be seen in this picture: it is turned away from the camera. View 'iso_back' shows it."]
    assert render._cut_view("iso", VIEWS["iso"][0], None, chosen=False) == ("iso", [])  # no cut: nothing to turn to


def test_a_cut_is_drawn_from_the_side_of_its_face_and_a_chosen_view_gets_a_note(run, can_render):
    """Before: clip 'y' with the default view removed the half towards the camera's far side, so the cut face was hidden and no note said so."""
    turned = run("render.field", result_id="res_thermal", field="temperature", clip="y", **SMALL)
    assert turned.views == ["iso_back"] and render._facing(_towards(turned.cameras[0]), (0, 1, 0)) >= render.CUT_FACING
    assert any("drawn from view 'iso_back' and not from the default view 'iso'" in n for n in turned.notes)
    assert "from -x, +y, +z" in turned.description and "the +y side is removed" in turned.description
    kept = run("render.field", result_id="res_thermal", field="temperature", clip="y", view="iso", **SMALL)
    assert kept.views == ["iso"] and any("the cut face cannot be seen in this picture" in n and "View 'iso_back' shows it" in n for n in kept.notes)
    assert kept.image.path != turned.image.path
    below = run("render.field", result_id="res_thermal", field="temperature", clip="-z", **SMALL)
    assert below.views == ["custom"] and render._facing(_towards(below.cameras[0]), (0, 0, -1)) >= render.CUT_FACING
    seen = run("render.field", result_id="res_thermal", field="temperature", clip="x", **SMALL)
    assert seen.views == ["iso"] and not any("cut face" in n for n in seen.notes)  # the default view shows this cut
    plain = run("render.field", result_id="res_thermal", field="temperature", **SMALL)
    assert plain.views == ["iso"] and not any("cut face" in n for n in plain.notes)


def test_a_sheet_says_when_none_of_its_views_shows_the_cut_face(run, can_render):
    hidden = run("render.views", result_id="res_thermal", field="temperature", clip="-z", **SMALL)
    assert any("the cut face cannot be seen in any of these views" in n and "Direction (1, -1, -1) of render.field shows it" in n for n in hidden.notes)
    shown = run("render.views", result_id="res_thermal", field="temperature", clip="y", **SMALL)  # iso_back is on the default sheet
    assert not any("cut face" in n for n in shown.notes)


# ------------------------------------------------------------------------------------ a load not used
def test_a_modal_study_shows_no_load_in_its_pictures_and_in_the_list(workspace):
    """A force left in a modal study does not enter the frequencies: before, the line under a mode picture and the list of
    results named it as the load of the run."""
    mesh = box_mesh((0.2, 0.04, 0.02), (8, 4, 2))
    result = modal_result(mesh)
    force = ForceLoad(faces=FacesById(ids=[BOX_FACES["x1"]]), vector=(0.0, 0.0, -100.0)).model_dump(mode="json")
    result.study["loads"] = [force]
    save_result(workspace, result, mesh, result_id="res_modes", dtype="float64")
    info = result_info(workspace, "res_modes")
    assert main_load(info["study"]) == "" and "force" not in run_line(info).lower()
    listed = call("results.list", {}, LocalContext(workspace)).results
    assert [r.load for r in listed if r.result_id == "res_modes"] == [""]
    # the same force in a static study is the load of the run
    static = {**info["study"], "type": "static"}
    assert main_load(static) == "force 100 N in -Z on face 2"


# ------------------------------------------------------------------------------------- the animations
def _modes(ws, **args):
    return checked(call("render.modes", {"result_id": "res_modal", "steps": [0, 2], "n_frames": 4, "width": 320, "height": 240, **args}, LocalContext(ws)))


def test_small_animations_are_shown_and_large_ones_give_a_still_frame_and_the_paths(own, can_render, monkeypatch):
    out = _modes(own.ws)
    sizes = [Path(m.gif_path).stat().st_size for m in out.modes]
    assert sum(sizes) < render.INLINE_ANIMATION_BYTES == 700_000
    for m in out.modes:
        assert m.still is False and m.animation.path == m.gif_path and m.animation.mime_type == "image/gif"
    assert not any("gif_path" in n for n in out.notes)

    monkeypatch.setattr(render, "INLINE_ANIMATION_BYTES", sum(sizes) - 1)  # as five animations of 800 x 600 are: too much for one answer
    large = _modes(own.ws)
    for m in large.modes:
        assert m.still is True and m.animation.mime_type == "image/png" and Path(m.animation.path) == Path(m.frames_dir) / "frame_000.png"
        assert "the shape at full deflection" in m.animation.caption
        with Image.open(m.animation.path) as still, Image.open(m.gif_path) as gif:
            assert still.size == gif.size == (320, 240) and getattr(still, "n_frames", 1) == 1 and gif.n_frames == 4
    shown = sum(Path(m.animation.path).stat().st_size for m in large.modes)
    assert shown < sum(sizes)  # what the answer carries is smaller than the animations
    assert any("each mode shows its first frame" in n and "gif_path" in n for n in large.notes)
    assert large.modes[0].largest_motion_at[0] == pytest.approx(L)
