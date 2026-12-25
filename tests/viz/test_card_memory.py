"""A picture on the card that also computes: edge smoothing gives way when little memory is left, a picture that does not fit
without any is refused before a window opens, and CUDA is never opened. The free memory is always a stand-in."""

import importlib
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from vtkmodules import vtkRenderingCore

from fea.core.errors import ToolMissingError
from fea.core.study import StudySpec, resolve_study
from fea.core.testing import box_mesh
from fea.viz import card, faces, helper, helper_main, render, setup, style

SRC = Path(card.__file__).resolve().parents[2]


def test_fewer_samples_when_little_is_free():
    # 1000 x 1000 pixels: 20 MB + 40 MB + 8 MB per sample, and a picture may take half of what is free
    assert card.picture_bytes(1000, 1000, 8) == 124e6 and card.picture_bytes(1000, 1000, 0) == 60e6
    for free, samples in ((None, 8), (1e12, 8), (248e6, 8), (247e6, 4), (184e6, 4), (183e6, 2), (152e6, 2), (151e6, 0), (0, 0)):
        assert card.samples_that_fit(1000, 1000, 8, free) == samples, free


def test_a_picture_on_a_nearly_full_card_is_drawn_and_says_so(tmp_path, monkeypatch):
    mesh = box_mesh((1.0, 0.4, 0.1), (4, 2, 1))

    def draw(name, free):
        monkeypatch.setattr(card, "free_bytes", lambda: free)
        info = render.render_field(mesh, mesh.nodes[:, 0], tmp_path / name, title="t", unit="m", size=(640, 480))
        return info, (tmp_path / name).read_bytes()

    (plenty, smooth), (unknown, same), (full, rough) = draw("a.png", 10**12), draw("b.png", None), draw("c.png", 70 * 10**6)  # it needs 32 MB without smoothing
    assert smooth == same and smooth != rough and style.MULTISAMPLES == 8
    assert plenty.notes == unknown.notes and [n for n in full.notes if n not in plenty.notes] == [
        "The graphics card is nearly full, so the edges in this picture are drawn less smoothly."]
    assert np.isclose(full.value_range, plenty.value_range).all()


def test_what_does_not_fit_without_smoothing_is_refused_with_a_size_that_fits():
    card.require_room(1000, 1000, None)  # nothing known: as before
    card.require_room(1000, 1000, 120 * 10**6)  # 60 MB, exactly half
    with pytest.raises(ToolMissingError) as e:
        card.require_room(1000, 1000, 100 * 10**6)
    assert e.value.code == "render_out_of_memory" and "60 MB" in e.value.message and "50% of the 100 MB" in e.value.message
    assert e.value.details == {"needed_bytes": 60_000_000, "free_bytes": 100_000_000, "largest_share": card.FREE_SHARE}
    assert "at most 86 %" in e.value.hint  # 30 MB are left for the pixels, of 40 MB
    card.require_room(860, 860, 100 * 10**6)
    with pytest.raises(ToolMissingError):
        card.require_room(870, 870, 100 * 10**6)
    for free, resizable in ((0, True), (30 * 10**6, True), (40 * 10**6 + 1000, True), (100 * 10**6, False)):
        with pytest.raises(ToolMissingError) as e:
            card.require_room(1000, 1000, free, resizable=resizable)
        assert "%" not in e.value.hint and "ask again" in e.value.hint, free  # no smaller size is of use, or none can be chosen


def test_every_kind_of_picture_is_refused_before_a_window_opens(tmp_path, monkeypatch):
    mesh = box_mesh((1.0, 0.4, 0.1), (4, 2, 1))
    x, size = mesh.nodes[:, 0], {"size": (640, 480)}
    study = resolve_study(StudySpec.model_validate({"name": "check", "type": "static", "materials": [{"material": "steel"}], "supports": [
        {"kind": "fixed", "faces": {"by": "id", "ids": [1]}}]}), lambda s: sorted(s.ids), lambda s: [1])

    def never(*_):
        raise AssertionError("not before the memory was looked at")

    pictures = {
        "render_field": lambda p: render.render_field(mesh, x, p, title="t", unit="m", **size),
        "render_views": lambda p: render.render_views(mesh, x, p, title="t", unit="m", **size),
        "render_vectors": lambda p: render.render_vectors(mesh, mesh.nodes, p, title="t", unit="m", **size),
        "render_mode_frames": lambda p: render.render_mode_frames(mesh, mesh.nodes, p, **size),
        "render_step_frames": lambda p: render.render_step_frames(mesh, never, ["a", "b"], p, title="t", unit="m", **size),
        "render_faces": lambda p: faces.render_faces(mesh, p, **size),
        "render_face_sheet": lambda p: faces.render_face_sheet(mesh, p, **size),
        "highlight_faces": lambda p: faces.highlight_faces(mesh, [1], p, view="iso", **size),
        "choose_views": lambda p: faces.choose_views(mesh, [1]),
        "render_setup": lambda p: setup.render_setup(mesh, study, p, view="iso", **size),
        "render_mesh": lambda p: setup.render_mesh(mesh, p, **size),
    }
    assert set(pictures) == set(helper.PICTURE_FUNCTIONS) - {"export_vtu"}
    monkeypatch.setattr(card, "free_bytes", lambda: 10**6)
    monkeypatch.setattr(vtkRenderingCore, "vtkRenderWindow", never)
    for name, draw in pictures.items():
        with pytest.raises(ToolMissingError) as e:
            draw(tmp_path / name)
        assert e.value.code == "render_out_of_memory", name
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(("module", "smallest"), [("render", card.SMALLEST_SIDE), ("geometry", card.SMALLEST_FACES), ("setup", card.SMALLEST_FACES), ("mesh", card.SMALLEST_MESH)])
def test_the_smallest_size_offered_is_the_smallest_the_command_takes(module, smallest):
    assert importlib.import_module(f"fea.commands.{module}").MIN_PIXELS == smallest


@pytest.mark.parametrize("name", ["render_field", "render_faces", "render_face_sheet", "highlight_faces", "render_setup", "render_mesh"])
def test_a_size_that_is_offered_is_drawn_and_none_is_offered_below_what_the_command_takes(name, tmp_path, monkeypatch):
    """From too little memory for the smallest size upwards. The views of numbered faces are drawn with twice the pixels a side."""
    mesh = box_mesh((1.0, 0.4, 0.1), (4, 2, 1))
    study = resolve_study(StudySpec.model_validate({"name": "check", "type": "static", "materials": [{"material": "steel"}], "supports": [
        {"kind": "fixed", "faces": {"by": "id", "ids": [1]}}]}), lambda s: sorted(s.ids), lambda s: [1])
    draw, smallest = {
        "render_field": (lambda **k: render.render_field(mesh, mesh.nodes[:, 0], tmp_path / "a.png", title="t", unit="m", **k), card.SMALLEST_SIDE),
        "render_faces": (lambda **k: faces.render_faces(mesh, tmp_path / "a.png", **k), card.SMALLEST_FACES),
        "render_face_sheet": (lambda **k: faces.render_face_sheet(mesh, tmp_path / "a.png", extra_views=0, **k), card.SMALLEST_FACES),
        "highlight_faces": (lambda **k: faces.highlight_faces(mesh, [1], tmp_path / "a.png", view="iso", **k), card.SMALLEST_FACES),
        "render_setup": (lambda **k: setup.render_setup(mesh, study, tmp_path / "a.png", view="iso", **k), card.SMALLEST_FACES),
        "render_mesh": (lambda **k: setup.render_mesh(mesh, tmp_path / "a.png", **k), card.SMALLEST_MESH),
    }[name]

    class Opened(Exception):
        pass

    def window(*_):
        raise Opened

    monkeypatch.setattr(vtkRenderingCore, "vtkRenderWindow", window)
    offered = []
    for free in (2 * card.FIXED_BYTES + 1e5 * 1.1**k for k in range(120)):
        monkeypatch.setattr(card, "free_bytes", lambda free=free: free)
        with pytest.raises((ToolMissingError, Opened)) as e:
            draw(size=(1600, 1200))
        if e.type is Opened:
            break
        share = re.search(r"at most (\d+) %", e.value.hint)
        if share:
            size = tuple(int(share[1]) * side // 100 for side in (1600, 1200))
            offered.append(min(size))
            with pytest.raises(Opened):
                draw(size=size)
        else:
            assert not offered and "ask again" in e.value.hint
    assert e.type is Opened and smallest <= min(offered) < 1.25 * smallest + 24


def test_the_refusal_is_the_same_from_the_render_helper():
    with pytest.raises(ToolMissingError) as e:
        card.require_room(1000, 1000, 100 * 10**6)
    again = helper._rebuilt(helper_main._error(e.value))
    assert type(again) is ToolMissingError and again.to_dict() == e.value.to_dict()


def test_it_asks_without_opening_the_card_for_computing():
    code = (f"import sys; sys.path.insert(0, r'{SRC}'); from fea.viz import card; f = card.free_bytes(); assert f is None or f > 0; "
            "print([m for m in ('cupy', 'warp', 'numpy', 'vtkmodules') if m in sys.modules])")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"
