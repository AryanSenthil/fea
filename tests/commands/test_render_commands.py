"""Render commands: the files exist with the right size, and the facts returned with a picture match the stored field."""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from stored_results import FORCE, FREQUENCIES, S0, SIGMA, T0, T1, E, H, L, W, checked, transient_result

import fea.commands.render as render
import fea.commands.results  # noqa: F401  (registers results.export_vtu)
from fea.core.errors import InputError, NotFoundError
from fea.core.testing import BOX_FACES
from fea.engine.local import LocalEngine
from fea.engine.registry import LocalContext, call, get_command
from fea.interfaces.mcp import IMAGE_EMBED_MAX_BYTES
from fea.results import derive, store

Image = pytest.importorskip("PIL.Image")
SMALL = {"width": 640, "height": 480}
NAMES = ("render.field", "render.views", "render.vectors", "render.modes")


def test_registered_with_flags_and_valid_schemas():
    jsonschema = pytest.importorskip("jsonschema")
    for name in NAMES:
        spec = get_command(name)
        assert spec.summary.endswith(".") and len(spec.summary) < 120 and spec.description
        assert not spec.read_only and spec.long_running == (name == "render.modes")
        for model, mode in ((spec.input_model, "validation"), (spec.output_model, "serialization")):
            jsonschema.Draft202012Validator.check_schema(model.model_json_schema(mode=mode))
        for field, prop in spec.input_model.model_json_schema()["properties"].items():
            assert prop.get("description"), f"{name}.{field} has no description"


def test_bad_requests_need_no_window(run):
    with pytest.raises(NotFoundError) as e:
        run("render.field", result_id="res_nope", field="temperature")
    assert "res_static" in e.value.hint
    with pytest.raises(InputError) as e:
        run("render.field", result_id="res_static", field="displacement")
    assert "displacement.magnitude" in e.value.hint
    with pytest.raises(InputError) as e:
        run("render.vectors", result_id="res_static", field="stress.von_mises")
    assert e.value.code == "not_a_vector" and "displacement" in e.value.hint
    with pytest.raises(InputError) as e:
        run("render.modes", result_id="res_static")
    assert e.value.code == "no_modes"
    for bad in ({"clip": "x", "clip_normal": [1, 0, 0]}, {"clip_origin": [0, 0, 0]}, {"clip_normal": [0, 0, 0]}, {"width": 10}, {"view": "north"}):
        with pytest.raises(InputError):
            run("render.field", result_id="res_static", field="stress.von_mises", **bad)


def is_picture(out, stored, result_id: str, size=(640, 480)) -> np.ndarray:
    path = Path(out.image.path)
    assert path.parent == stored.ws.result_dir(result_id) / "renders" and out.image.mime_type == "image/png"
    with Image.open(path) as im:
        assert im.size == size == (out.image.width, out.image.height)
        pixels = np.asarray(im.convert("RGB"))
    assert np.unique(pixels.reshape(-1, 3), axis=0).shape[0] > 20  # something is drawn
    return pixels


def test_field_picture(run, stored, can_render):
    out = run("render.field", result_id="res_static", field="stress.von_mises", **SMALL)
    is_picture(out, stored, "res_static")
    vm = derive.von_mises(store.load_result(stored.ws, "res_static").steps[1].node_fields["stress"])
    assert out.field_range == (vm.min(), vm.max()) and out.colour_range == out.field_range  # exactly the stored range
    assert out.field_range_text == "10.0 MPa to 27.5 MPa" and out.unit == "Pa" and out.display_unit == "MPa"
    top = next(e for e in out.extremes if e.kind == "max")
    assert top.value == pytest.approx(2.75 * S0) and top.position == pytest.approx([L, W, H]) and top.where in ("visible", "far side")
    assert out.step.step == 1 and out.views == ["iso"] and out.deformation_scale >= 1 and "auto" in out.deformation_rule
    assert "27.5 MPa" in out.description and "from +x, -y, +z" in out.description and "Cut" not in out.description
    assert out.image.caption == "bar pull: step 1 (static, linear stress). Von Mises stress: 10.0 MPa to 27.5 MPa."
    assert not any("singularity" in n for n in out.notes)  # the peak is on the edge of the loaded face: bounded
    again = run("render.field", result_id="res_static", field="stress.von_mises", **SMALL)
    assert again.image.path == out.image.path  # the same request replaces its file


def test_field_picture_options(run, stored, can_render):
    plain = run("render.field", result_id="res_thermal", field="temperature", view="front", **SMALL)
    assert plain.field_range == pytest.approx((T1, T0)) and plain.display_unit == "°C" and plain.deformation_scale is None
    assert "undeformed" in plain.description
    cut = run("render.field", result_id="res_thermal", field="temperature", clip="x", clip_origin=["50 mm", 0, 0], value_range=[300, 500], **SMALL)
    assert cut.colour_range == (300, 500) and any(e.where == "cut away" for e in cut.extremes)
    assert cut.image.path != plain.image.path and "Cut by a plane across x through (50.0 mm, 0 mm, 0 mm); the +x side is removed" in cut.description
    slanted = run("render.field", result_id="res_thermal", field="temperature", clip_normal=[1, 1, 0], direction=[1, -2, 0.5], **SMALL)
    assert slanted.views == ["custom"] and "the side towards (1.0, 1.0, 0.0)" in slanted.description
    same = run("render.field", result_id="res_thermal", field="temperature", camera=plain.cameras[0].model_dump(), **SMALL)
    assert same.cameras[0].parallel_scale == plain.cameras[0].parallel_scale
    a, b = is_picture(plain, stored, "res_thermal"), is_picture(same, stored, "res_thermal")
    assert np.array_equal(a, b)
    one = run("render.field", result_id="res_thermal", field="temperature", bodies=[2], show_edges=True, title="hot end", **SMALL)
    assert one.field_range == pytest.approx((T1, (T0 + T1) / 2)) and one.image.caption.startswith("hot end.")
    true = run("render.field", result_id="res_static", step=0, field="displacement.x", deformation_scale=1, **SMALL)
    assert true.deformation_scale == 1 and true.field_range == pytest.approx((0, SIGMA / E * L), abs=1e-18)
    flat = run("render.field", result_id="res_static", step=0, field="safety_factor", deformation_scale=0, **SMALL)
    assert flat.deformation_scale is None and any("250 MPa" in n for n in flat.notes)


def test_element_field_is_averaged_and_says_so(run, stored, can_render):
    out = run("render.field", result_id="res_static", field="stress_error", **SMALL)
    is_picture(out, stored, "res_static")
    assert 0.01 < out.field_range[0] < out.field_range[1] < 0.2 and any("average" in n for n in out.notes)


def test_mode_picture_has_no_physical_size(run, can_render):
    out = run("render.field", result_id="res_modal", step=1, field="displacement.magnitude", **SMALL)
    assert "mass-normalised" in out.unit and "no physical" in out.deformation_rule and " mm" not in out.deformation_rule
    assert "340 Hz" in out.description and "no physical amplitude" in out.image.caption
    # the shape's largest value is 3, fifteen times the bar's length: it is scaled down, to 5-10 % of the length
    assert 0.05 * L <= out.deformation_scale * 3.0 <= 0.1 * L * (1 + 1e-12)
    assert run("render.field", result_id="res_modal", step=1, field="displacement.y", deformation_scale=0.01, **SMALL).deformation_scale == 0.01


def test_sheet(run, stored, can_render):
    out = run("render.views", result_id="res_static", field="stress.von_mises", **SMALL)
    is_picture(out, stored, "res_static")
    assert out.views == ["iso", "iso_back", "front", "top"] and len(out.cameras) == 4 and out.field_range == pytest.approx((S0, 2.75 * S0))
    two = run("render.views", result_id="res_static", field="stress.von_mises", views=["left", "right"], **SMALL)
    assert two.views == ["left", "right"]
    with pytest.raises(InputError):
        run("render.views", result_id="res_static", field="stress.von_mises", views=[])


def test_vectors(run, stored, can_render):
    out = run("render.vectors", result_id="res_static", step=0, field="reaction_force", **SMALL)
    is_picture(out, stored, "res_static")
    r = np.linalg.norm(store.load_result(stored.ws, "res_static").steps[0].node_fields["reaction_force"], axis=1)
    assert out.field_range[1] == pytest.approx(r.max(), rel=1e-12) and out.unit == "N" and out.extremes[0].value == pytest.approx(r.max())
    assert FORCE == 16e3 and any("-16.0 kN" in n for n in out.notes)
    flux = run("render.vectors", result_id="res_thermal", field="heat_flux", max_arrows=40, **SMALL)
    assert flux.unit == "W/m^2" and flux.deformation_scale is None


def test_renders_from_many_threads(stored, can_render):
    """The engine calls plain commands from a pool of threads; pictures must come out as they do one by one."""
    engine = LocalEngine(stored.ws)
    asks = [{"result_id": "res_static", "step": i % 2, "field": f, "view": v, **SMALL}
            for i, (f, v) in enumerate([("stress.xx", "iso"), ("displacement.x", "top"), ("stress.von_mises", "front"), ("displacement.y", "iso_back")])]
    try:
        alone = [np.asarray(Image.open(engine.call("render.field", a).image.path)) for a in asks]
        with ThreadPoolExecutor(4) as pool:
            outs = list(pool.map(lambda a: engine.call("render.field", a), asks * 2))
        for a, out in zip(alone * 2, outs, strict=True):
            assert np.array_equal(a, np.asarray(Image.open(out.image.path)))
    finally:
        engine.close()


def test_undefined_nodes_are_drawn_grey_and_said(own, can_render):
    store.save_result(own.ws, transient_result(own.mesh), own.mesh, result_id="res_time", dtype="float64")
    ctx = LocalContext(own.ws)
    n_held = len(own.mesh.face_nodes([BOX_FACES["x0"]]))
    out = checked(call("render.field", {"result_id": "res_time", "step": 0, "field": "reaction_heat", **SMALL}, ctx))
    assert any(f"at {n_held} of {own.mesh.n_nodes} nodes" in n for n in out.notes) and all(np.isfinite(out.field_range))
    with pytest.raises(InputError) as e:  # nothing to draw where every node is undefined
        call("render.field", {"result_id": "res_time", "step": 0, "field": "reaction_heat", "faces": [BOX_FACES["x0"]], **SMALL}, ctx)
    assert e.value.code == "empty_field"


def test_modes_job(stored, can_render):
    engine = LocalEngine(stored.ws)
    try:
        job = engine.wait(engine.submit("render.modes", {"result_id": "res_modal", "steps": [0, 2], "n_frames": 4, "width": 320, "height": 240}).id, timeout=120)
        assert job.state == "succeeded", job.error
        fractions = [e.fraction for e in engine.events(job.id) if e.fraction is not None]
    finally:
        engine.close()
    out = checked(render.RenderModesOutput.model_validate(job.result))
    assert fractions == sorted(fractions) and fractions[-1] == 1.0
    assert [m.step.step for m in out.modes] == [0, 2] and out.modes[1].step.value == FREQUENCIES[2]
    for m in out.modes:
        assert m.n_frames == 4 and len(list(Path(m.frames_dir).glob("frame_*.png"))) == 4 and m.animation.mime_type == "image/gif"
        assert Path(m.animation.path).stat().st_size < IMAGE_EMBED_MAX_BYTES
        for path in (m.animation.path, m.apng_path):
            with Image.open(path) as im:
                assert im.size == (320, 240) and im.n_frames == 4
        assert Path(m.animation.path).is_relative_to(stored.ws.result_dir("res_modal") / "renders")
    assert out.modes[0].largest_motion_at[0] == pytest.approx(L) and "largest motion" in out.modes[0].description
    assert out.modes[0].animation.path != out.modes[1].animation.path


def test_modes_job_can_be_cancelled(own, can_render, monkeypatch):
    from fea.viz import render as viz

    engine = LocalEngine(own.ws)
    drawing, cancelled = threading.Event(), threading.Event()
    drawn = []
    original = viz.render_mode_frames

    def held(*args, **kwargs):
        drawn.append(kwargs["title"])
        drawing.set()
        assert cancelled.wait(20)
        return original(*args, **kwargs)

    monkeypatch.setattr(viz, "render_mode_frames", held)
    try:
        job = engine.submit("render.modes", {"result_id": "res_modal", "n_frames": 4, "width": 160, "height": 120})
        assert drawing.wait(20)
        engine.cancel(job.id)
        cancelled.set()
        done = engine.wait(job.id, timeout=60)
    finally:
        cancelled.set()
        engine.close()
    assert done.state == "cancelled" and len(drawn) == 1  # it stopped before the second of three modes


def test_modes_checks_the_steps(run):
    with pytest.raises(NotFoundError):
        run("render.modes", result_id="res_modal", steps=[7])
    with pytest.raises(InputError):
        run("render.modes", result_id="res_modal", steps=list(range(render.MAX_ANIMATED_MODES + 1)))


def test_a_failed_window_is_a_platform_error(own, monkeypatch):
    from fea.core.errors import ToolMissingError
    from fea.viz import render as viz

    def broken(*args, **kwargs):
        raise RuntimeError("no OpenGL")

    monkeypatch.setattr(viz, "render_field", broken)
    with pytest.raises(ToolMissingError) as e:
        call("render.field", {"result_id": "res_static", "field": "stress.xx"}, LocalContext(own.ws))
    assert e.value.code == "render_failed" and "system.doctor" in e.value.hint


def test_vectors_names_every_stored_vector_field():
    from fea.core.results import FIELD_UNITS

    assert set(render.VECTOR_FIELDS) <= set(FIELD_UNITS) and {"velocity", "acceleration"} <= set(render.VECTOR_FIELDS)
    text = get_command("render.vectors").input_model.model_json_schema()["properties"]["field"]["description"]
    assert all(name in text for name in render.VECTOR_FIELDS)


def test_marked_as_adding_only():
    for name in (*NAMES, "results.export_vtu"):
        spec = get_command(name)
        assert spec.destructive is False and not spec.is_destructive and not spec.read_only


def test_a_cancel_acts_within_a_frame_and_leaves_nothing(own, can_render):
    engine = LocalEngine(own.ws)
    renders = own.ws.result_dir("res_modal") / "renders"
    try:
        job = engine.submit("render.modes", {"result_id": "res_modal", "steps": [0], "n_frames": 60, "width": 1600, "height": 1200})
        deadline = time.monotonic() + 60
        while not any((e.fraction or 0) > 0 for e in engine.events(job.id)):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        asked = time.perf_counter()
        engine.cancel(job.id)
        done = engine.wait(job.id, timeout=60)
    finally:
        engine.close()
    assert done.state == "cancelled" and time.perf_counter() - asked < 1.0  # all frames take several seconds
    assert list(renders.iterdir()) == []


def test_frames_of_a_killed_job_are_removed_by_the_next(own, can_render):
    renders = own.ws.result_dir("res_modal") / "renders"
    renders.mkdir(exist_ok=True)
    dead, alive, old = (renders / f".mode_step0_iso_{k}.{pid}.abcd1234.partial" for k, pid in (("a", 2**31 - 5), ("b", os.getppid()), ("c", os.getppid())))
    for folder in (dead, alive, old):
        folder.mkdir()
        (folder / "frame_000.png").write_bytes(b"x")
    os.utime(old, (0, 0))
    call("render.modes", {"result_id": "res_modal", "steps": [0], "n_frames": 4, "width": 160, "height": 120}, LocalContext(own.ws))
    assert not dead.exists() and alive.exists() and not old.exists()
