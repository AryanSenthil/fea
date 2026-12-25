"""Colour map and bands of the picture commands: they reach the picture, and pictures in other colours are not called alike."""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

import numpy as np
import pytest
from stored_results import FORCE, checked
from test_results_runs import save_run

import fea.commands.render as render
from fea.core.errors import InputError
from fea.core.testing import box_mesh
from fea.engine.registry import LocalContext, call
from fea.viz import style

Image = pytest.importorskip("PIL.Image")
SMALL = {"width": 640, "height": 480}
STRESS = {"result_id": "res_static", "field": "stress.von_mises", **SMALL}


def legend_colours(path) -> set[tuple[int, ...]]:
    """The colours of the bar at the right edge; it is not lit, so they are exact."""
    right = np.asarray(Image.open(path).convert("RGB"))[:, -130:].reshape(-1, 3)
    colours, count = np.unique(right, axis=0, return_counts=True)
    return {tuple(int(v) for v in c) for c, n in zip(colours, count, strict=True) if n >= 20}


def of_map(name: str, bands: int) -> set[tuple[int, ...]]:
    return {tuple(int(v) for v in c) for c in np.round(style.band_colors(name, 0.0, 1.0, bands) * 255)}


def test_the_names_and_limits_are_those_of_the_renderer():
    assert get_args(render.ColorMap) == tuple(style.COLORMAP_KIND) and get_args(render.FieldColorMap) == style.COLORMAPS
    assert (render.DEFAULT_BANDS, render.MAX_BANDS, render.SAFETY_MAP) == (style.DEFAULT_BANDS, style.MAX_BANDS, style.SAFETY)


@pytest.mark.parametrize(("name", "bands"), [("cividis", 5), ("turbo", 8), ("viridis", 4)])
def test_the_map_and_the_bands_are_in_the_picture(run, can_render, name, bands):
    for command in ("render.field", "render.views"):
        out = run(command, **STRESS, colormap=name, bands=bands)
        assert (out.colormap, out.bands) == (name, bands) and of_map(name, bands) <= legend_colours(out.image.path), command
    arrows = run("render.vectors", result_id="res_static", field="displacement", colormap=name, bands=bands, **SMALL)
    assert (arrows.colormap, arrows.bands) == (name, bands) and of_map(name, bands) <= legend_colours(arrows.image.path)


def test_the_defaults_are_as_before(run, can_render):
    plain = run("render.field", **STRESS)
    assert (plain.colormap, plain.bands) == ("viridis", 10) and of_map("viridis", 10) <= legend_colours(plain.image.path)
    smooth = run("render.field", **STRESS, bands="continuous")
    assert smooth.bands is None and smooth.image.path != plain.image.path


def test_the_animation_of_a_mode_takes_them(run, can_render):
    out = run("render.modes", result_id="res_modal", steps=[0], n_frames=4, colormap="cividis", bands=4, **SMALL)
    assert of_map("cividis", 4) <= legend_colours(Path(out.modes[0].frames_dir) / "frame_000.png")


def test_an_unknown_map_is_refused_with_the_known_ones(run):
    for command, known in (("render.field", style.COLORMAPS), ("render.views", style.COLORMAPS), ("render.vectors", style.COLORMAP_KIND),
                           ("render.modes", style.COLORMAP_KIND), ("render.animation", style.COLORMAPS)):
        with pytest.raises(InputError) as e:
            run(command, result_id="res_static", colormap="jet", **({} if command == "render.modes" else {"field": "stress.xx"}))
        assert "colormap" in e.value.message and all(name in e.value.message for name in known), command
        assert e.value.details["errors"][0]["input"] == "jet"
    for bands in (1, 65, "smooth"):
        with pytest.raises(InputError, match="bands"):
            run("render.field", **STRESS, bands=bands)


# ------------------------------------------------------------------------------------------------ safety factors
def test_a_safety_factor_gets_the_map_with_its_limits(run, can_render):
    ask = {"result_id": "res_static", "field": "safety_factor", **SMALL}
    out = run("render.field", **ask)
    assert (out.colormap, out.bands, out.colour_range) == ("safety_factor", 6, (0.0, 3.0)) and any("red below 1" in n for n in out.notes)
    own = {tuple(int(v) for v in c) for c in np.round(np.array(style.SAFETY_COLORS) * 255)}
    assert own <= legend_colours(out.image.path)
    for chosen in ({"bands": 10}, {"value_range": [1, 30]}, {"colormap": "viridis"}):  # any choice of the caller's own is kept
        assert run("render.field", **ask, **chosen).colormap == "viridis"
    for wrong, word in (({"bands": 5}, "bands"), ({"value_range": [0, 2]}, "value_range")):
        with pytest.raises(InputError, match=word):
            run("render.field", **ask, colormap="safety_factor", **wrong)
    with pytest.raises(InputError, match="safety factors only"):
        run("render.field", **STRESS, colormap="safety_factor")


# ------------------------------------------------------------------------------------------------ two runs
@pytest.fixture
def bench(workspace, can_render):
    mesh = box_mesh((0.2, 0.04, 0.02), (4, 2, 1))
    save_run(workspace, mesh, "res_one", revision=1)
    save_run(workspace, mesh, "res_two", revision=2, force=2 * FORCE, scale=2.0)
    return lambda run, **args: checked(call("render.field", {"result_id": run, **{"field": "stress.von_mises"}, **SMALL, **args}, LocalContext(workspace)))


def test_the_same_range_in_other_colours_is_not_the_same(bench):
    wide = {"value_range": [0.0, 6e7]}
    first = bench("res_one", colormap="turbo", bands=6, **wide)
    out = bench("res_two", **wide)
    assert not out.other_run.same_colours and (out.other_run.colormap, out.other_run.bands) == ("turbo", 6)
    (note,) = (n for n in out.notes if "compare the colours" in n)
    assert "colour map turbo in 6 bands" in note and "draw this one again with value_range [0, 60000000], colormap 'turbo' and bands 6 (Pa)" in note
    again = bench("res_two", colormap="turbo", bands=6, **wide)
    assert again.other_run.same_colours
    # a record from before the colours were written down: it was drawn with the map and bands of that time
    beside = Path(first.image.path).with_suffix(".json")
    old = json.loads(beside.read_text(encoding="utf-8"))
    del old["colormap"], old["bands"]
    beside.write_text(json.dumps(old), encoding="utf-8")
    assert bench("res_two", **wide).other_run.same_colours


def test_safety_factors_of_two_runs_are_alike_by_themselves(bench):
    ask = {"field": "safety_factor"}
    bench("res_one", **ask)
    assert bench("res_two", **ask).other_run.same_colours
    other = bench("res_two", colormap="viridis", **ask)
    assert any("draw this one again with colormap 'safety_factor', without bands and value_range" in n for n in other.notes)
