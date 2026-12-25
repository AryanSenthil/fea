"""render.animation: a field over the time or load steps of a stored result, and what it refuses."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from stored_results import L, checked, thermal_result, transient_result

import fea.commands.render as render
from fea.core.errors import InputError, NotFoundError
from fea.core.results import ResultStep
from fea.engine.local import LocalEngine
from fea.engine.registry import LocalContext, call, get_command
from fea.results.store import save_result

Image = pytest.importorskip("PIL.Image")
SMALL = {"width": 320, "height": 240}
TIMES = (0.0, 1.0, 2.0, 3.0, 6.0, 7.0)  # s, with a gap


def warming(mesh, kind: str = "time", values=TIMES):
    """Temperature 300 K + 10 K per step at x = 0 and constant at the far end; the bar grows by 1 mm per step."""
    result = transient_result(mesh)
    x = mesh.nodes[:, 0] / L
    result.steps = [ResultStep(index=k, kind=kind, value=v, node_fields={
        "temperature": 300.0 + 10.0 * k * (1.0 - x), "displacement": np.column_stack([1e-3 * k * x, 0 * x, 0 * x])}) for k, v in enumerate(values)]
    return result


@pytest.fixture
def ask(own):
    save_result(own.ws, warming(own.mesh), own.mesh, result_id="res_warm", dtype="float64")

    def go(**args):
        return checked(call("render.animation", {"result_id": "res_warm", "field": "temperature", **SMALL, **args}, LocalContext(own.ws)))

    return go


def test_it_is_a_job_that_adds_files():
    spec = get_command("render.animation")
    assert spec.long_running and not spec.read_only and spec.destructive is False and spec.summary.endswith(".") and len(spec.summary) < 120
    assert all(p.get("description") for p in spec.input_model.model_json_schema()["properties"].values())


def test_every_step_is_played_from_the_first_to_the_last(own, ask, can_render):
    out = ask()
    assert [f.step for f in out.frames] == list(range(6)) and [f.value for f in out.frames] == list(TIMES)
    for k, f in enumerate(out.frames):
        assert f.field_range == pytest.approx((300.0, 300.0 + 10.0 * k))
    assert out.field_range == out.colour_range == pytest.approx((300.0, 350.0)) and out.display_unit == "\N{DEGREE SIGN}C" and out.deformation_scale == 2.0
    assert "from step 0 (time, 0 s) to step 5 (time, 7 s)" in out.description and "The largest value is 76.9 \N{DEGREE SIGN}C, on step 5" in out.description
    assert any("not evenly spaced in time" in n for n in out.notes) and not out.still
    folder = Path(out.frames_dir)
    assert folder.parent == own.ws.result_dir("res_warm") / "renders" and out.animation.path == out.gif_path and out.animation.mime_type == "image/gif"
    assert sorted(p.name for p in folder.iterdir()) == [*(f"frame_{k:03d}.png" for k in range(6)), "steps.gif", "steps.png"]
    pictures = [np.asarray(Image.open(folder / f"frame_{k:03d}.png").convert("RGB")).astype(int) for k in range(6)]
    for path in (out.gif_path, out.apng_path):
        with Image.open(path) as im:
            assert im.n_frames == 6 and im.size == (320, 240)
            for k in (0, 5):
                im.seek(k)
                apart = [np.abs(np.asarray(im.convert("RGB")).astype(int) - p).mean() for p in pictures]
                assert int(np.argmin(apart)) == k
    assert ask().gif_path == out.gif_path  # the same request replaces its files


def test_steps_are_chosen_or_thinned(ask, can_render):
    few = ask(max_frames=3)
    assert [f.step for f in few.frames][0] == 0 and [f.step for f in few.frames][-1] == 5 and len(few.frames) == 3
    assert any("3 of 6 steps are played" in n for n in few.notes)
    named = ask(steps=[3, 1, 2], colormap="turbo", bands="continuous", deformation_scale=0)
    assert [f.step for f in named.frames] == [1, 2, 3] and (named.colormap, named.bands) == ("turbo", None) and named.deformation_scale is None
    assert not any("evenly spaced" in n for n in named.notes)  # these three are


def test_load_steps_are_played_too(own, ask, can_render):
    save_result(own.ws, warming(own.mesh, "increment", (0.5, 1.0)), own.mesh, result_id="res_load", dtype="float64")
    out = ask(result_id="res_load")
    assert "load factor 0.5" in out.description and "over the load steps" in out.animation.caption


def test_a_step_without_the_field_is_left_out_and_said(own, ask, can_render):
    result = warming(own.mesh)
    del result.steps[2].node_fields["temperature"]
    save_result(own.ws, result, own.mesh, result_id="res_gap", dtype="float64")
    out = ask(result_id="res_gap")
    assert [f.step for f in out.frames] == [0, 1, 3, 4, 5] and any("1 of 6 steps do not hold temperature" in n for n in out.notes)
    with pytest.raises(NotFoundError):  # named by the caller, it is not dropped
        ask(result_id="res_gap", steps=[1, 2])


def test_a_large_animation_gives_its_last_frame_and_the_path(ask, can_render, monkeypatch):
    monkeypatch.setattr(render, "INLINE_ANIMATION_BYTES", 1000)
    out = ask(max_frames=2)
    assert out.still and Path(out.animation.path) == Path(out.frames_dir) / "frame_001.png" and out.animation.mime_type == "image/png"
    assert any("gif_path" in n for n in out.notes) and Path(out.gif_path).is_file()


def test_what_it_refuses_by_name(own, ask):
    """No window needed."""
    for result_id, hint in (("res_static", "render.field"), ("res_modal", "render.modes"), ("res_thermal", "render.field")):
        with pytest.raises(InputError) as e:
            ask(result_id=result_id)
        assert e.value.code == "no_sequence" and hint in e.value.hint
    for word, bad in (("max_frames", {"max_frames": render.MAX_STEP_FRAMES + 1}), ("width", {"width": render.MAX_STEP_FRAME_PIXELS + 1}),
                      ("height", {"height": 4096}), ("steps", {"steps": list(range(render.MAX_STEP_FRAMES + 1))})):
        with pytest.raises(InputError) as e:
            ask(**bad)
        assert word in e.value.message and str(render.MAX_STEP_FRAMES if word in ("max_frames", "steps") else render.MAX_STEP_FRAME_PIXELS) in e.value.message
    with pytest.raises(InputError) as e:
        ask(steps=[1, 1])
    assert e.value.code == "too_few_frames"
    with pytest.raises(NotFoundError):
        ask(steps=[0, 6])
    with pytest.raises(NotFoundError) as e:
        ask(field="temperatur")
    assert e.value.code == "unknown_field" and "temperature" in e.value.hint
    with pytest.raises(InputError):
        ask(field="displacement")
    mixed = warming(own.mesh)
    mixed.steps[0].kind = "increment"
    mixed.steps.append(thermal_result(own.halves).steps[0])
    save_result(own.ws, mixed, own.mesh, result_id="res_mixed", dtype="float64")
    for steps in ([0, 1], [5, 6]):
        with pytest.raises(InputError) as e:
            ask(result_id="res_mixed", steps=steps)
        assert e.value.code == "not_in_sequence"


def test_the_limits_are_those_of_the_renderer():
    from fea.viz import render as viz

    assert (render.MAX_STEP_FRAMES, render.MAX_STEP_FRAME_PIXELS) == (viz.MAX_STEP_FRAMES, viz.MAX_STEP_FRAME_PIXELS)


def test_a_cancelled_job_leaves_nothing(own, ask, can_render):
    engine = LocalEngine(own.ws)
    try:
        job = engine.submit("render.animation", {"result_id": "res_warm", "field": "temperature", "width": 1600, "height": 1200})
        deadline = time.monotonic() + 60
        while not any((e.fraction or 0) > 0 for e in engine.events(job.id)):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        engine.cancel(job.id)
        done = engine.wait(job.id, timeout=60)
    finally:
        engine.close()
    assert done.state == "cancelled" and list((own.ws.result_dir("res_warm") / "renders").iterdir()) == []
