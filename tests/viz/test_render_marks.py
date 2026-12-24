"""What a picture says about itself: the axis letters, whether the marked maximum can be seen, the line under the title."""

import numpy as np
import pytest

from fea.core.testing import box_mesh
from fea.viz import render, style

pytest.importorskip("vtkmodules")
Image = pytest.importorskip("PIL.Image")

SIZE = (640, 480)
ALL_VIEWS = ("iso", "iso_back", "front", "back", "left", "right", "top", "bottom")


@pytest.fixture(scope="module")
def plate():
    return box_mesh((1.0, 0.4, 0.1), (10, 4, 2))


def pixels(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).astype(int)


@pytest.mark.parametrize("size", [SIZE, (320, 240), (1280, 960)])
@pytest.mark.parametrize("view", ["back", "bottom", "left", "iso_back"])
def test_the_letters_of_the_axis_cross_are_whole(plate, tmp_path, view, size):
    """In a back or bottom view the X axis points left: its letter once lay half outside the picture."""
    path = tmp_path / "p.png"
    render.render_field(plate, plate.nodes[:, 0], path, title="t", unit="m", view=view, size=size)
    corner = pixels(path)[size[1] // 2:]
    assert (corner[:, :2] == 255).all(), "something touches the left edge"
    assert (corner[-2:] == 255).all(), "something touches the bottom edge"
    assert (corner[:, 2:size[0] // 6] < 100).all(axis=2).any()  # the letters are there


def _axis_letters_and_labels(monkeypatch):
    """Record the box of each axis cross and of the labels drawn after it, one entry per view."""
    seen = []
    triad, label = render._corner_triad, render._draw_label

    def keep_triad(*args, **kwargs):
        seen.append((triad(*args, **kwargs), []))
        return seen[-1][0]

    def keep_label(canvas, text, box, *args, **kwargs):
        seen[-1][1].append((text, box))
        return label(canvas, text, box, *args, **kwargs)

    monkeypatch.setattr(render, "_corner_triad", keep_triad)
    monkeypatch.setattr(render, "_draw_label", keep_label)
    return seen


def test_no_label_covers_the_axis_cross(plate, tmp_path, monkeypatch):
    seen = _axis_letters_and_labels(monkeypatch)
    x, y, z = plate.nodes.T
    for k, (sx, sy, sz) in enumerate(np.ndindex(2, 2, 2)):  # the maximum in each corner of the part in turn
        values = (2 * sx - 1) * x + (2 * sy - 1) * y + (2 * sz - 1) * z
        render.render_views(plate, values, tmp_path / f"{k}.png", views=ALL_VIEWS[4 * (k % 2):][:4], title="t", unit="m", size=SIZE)
    labels = 0
    for triad, drawn in seen:
        for text, box in drawn:
            labels += 1
            assert not render._overlap(box, triad, -0.5), (text, box, triad)
    assert len(seen) == 32 and labels == 64


def _peak_on_the_lower_edge(mesh):
    """Largest at the middle of the top edge at y = 0: right behind the upper edge of a cut across y, seen from +y."""
    x, y, z = mesh.nodes.T
    return z - y - (x - 0.5) ** 2


def test_a_maximum_behind_the_cut_is_not_called_visible(plate, tmp_path):
    values = _peak_on_the_lower_edge(plate)
    cut = {"clip": ((0.5, 0.2, 0.05), (0.0, 1.0, 0.0)), "title": "t", "unit": "m", "size": SIZE}

    def top(view, **more):
        info = render.render_field(plate, values, tmp_path / "p.png", view=view, **{**cut, **more})
        found = next(e for e in info.extremes if e.kind == "max")
        assert found.position == pytest.approx((0.5, 0.0, 0.1))
        return found.where

    assert top("back") == "behind the cut"
    assert top("front") == "visible" and top("top") == "visible" and top("iso") == "visible"
    assert top("bottom") == "far side"
    bend = np.zeros_like(plate.nodes)
    bend[:, 2] = -1e-3 * plate.nodes[:, 1]  # the far edge now stands a hair above the edge of the cut, less than a pixel
    assert top("back", displacement=bend, deformation_scale=1.0) == "behind the cut"
    whole = render.render_field(plate, values, tmp_path / "p.png", view="back", title="t", unit="m", size=SIZE)
    assert next(e for e in whole.extremes if e.kind == "max").where == "far side"  # without a cut the part itself hides it


def test_the_label_in_the_picture_says_behind_the_cut(plate, tmp_path, monkeypatch):
    seen = _axis_letters_and_labels(monkeypatch)
    render.render_field(plate, _peak_on_the_lower_edge(plate), tmp_path / "p.png", view="back", title="t", unit="m", size=SIZE,
                        clip=((0.5, 0.2, 0.05), (0.0, 1.0, 0.0)))
    assert any(text.startswith("max") and text.endswith("(behind the cut)") for text, _ in seen[0][1])


def test_the_subtitle_is_drawn_and_recorded_by_every_kind_of_picture(plate, tmp_path):
    u = np.zeros_like(plate.nodes)
    u[:, 2] = 1e-3 * plate.nodes[:, 0]
    line = "Revision 3 · force 1 kN in -X on face 4 · quick mesh"

    def both(name, **kwargs):
        out = []
        for k, more in enumerate(({}, {"subtitle": line})):
            path = tmp_path / f"{name}{k}.png"
            info = getattr(render, name)(plate, kwargs["values"], path, title="t", size=SIZE,
                                         **{a: b for a, b in kwargs.items() if a != "values"}, **more)
            assert info.subtitle == more.get("subtitle", "")
            out.append(pixels(path))
        assert (out[0] != out[1]).any(), name

    both("render_field", values=u[:, 2], unit="m")
    both("render_views", values=u[:, 2], unit="m")
    both("render_vectors", values=u, unit="m")
    frames = render.render_mode_frames(plate, u, tmp_path / "with", n_frames=2, title="t", subtitle=line, size=SIZE)
    plain = render.render_mode_frames(plate, u, tmp_path / "without", n_frames=2, title="t", size=SIZE)
    assert (pixels(frames.frames[0]) != pixels(plain.frames[0])).any()


def test_a_number_keeps_its_unit_on_the_same_line():
    text = "Bracket buckling: step 0 (buckling mode 1: load factor 90.0896), critical load 45.04 kN in -Z, no physical amplitude"
    for width in range(200, 1200, 20):
        lines = render._wrap(text, 20, True, width, max_lines=50)
        assert " ".join(lines) == text and not any(line.endswith("45.04") for line in lines), width
    assert style.TRIAD_PX  # the axis cross is sized by the style, not by this test


@pytest.mark.parametrize("size", [(400, 300), (1280, 960)])
@pytest.mark.parametrize("view", ["back", "bottom"])
def test_the_axis_letters_of_a_geometry_picture_are_whole(plate, tmp_path, view, size):
    from fea.viz.faces import render_faces

    path = tmp_path / "f.png"
    render_faces(plate, path, view=view, size=size)
    r, g, b = np.moveaxis(pixels(path)[size[1] - 150:, :40], 2, 0)
    red = np.flatnonzero(((r - g > 60) & (r - b > 60)).any(axis=0))  # the X axis and its letter
    assert red.size and red[0] >= 4, red[:3]
