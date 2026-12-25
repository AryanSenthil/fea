"""render.field, render.views and render.animation with one colour per element: the option reaches the picture, and a field per node refuses it."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from stored_results import checked, transient_result

import fea.commands.render as commands
from fea.core.errors import InputError, ToolMissingError
from fea.core.testing import BOX_FACES
from fea.engine.registry import LocalContext, call
from fea.results.store import save_result
from fea.viz import card
from fea.viz import render as viz

ASK = {"result_id": "res_static", "step": 1, "width": 640, "height": 480}


def test_flat_colours_show_the_stored_values(run, stored, can_render):
    smooth, flat = (run("render.field", field="stress_error", **ASK, **more) for more in ({}, {"element_colours": "flat"}))
    assert flat.field_range == pytest.approx((0.01, 0.2)) and smooth.field_range[1] < 0.2  # averaging flattens the peak
    top = next(e for e in flat.extremes if e.kind == "max")
    assert (top.node, top.element) == (None, stored.mesh.n_tets - 1) and all(e.element is None and e.node is not None for e in smooth.extremes)
    assert any("smoothed" in n and "element_colours 'flat'" in n for n in smooth.notes)
    assert any("One colour per element" in n for n in flat.notes) and not any("smoothed" in n for n in flat.notes)
    assert flat.image.path != smooth.image.path
    assert [json.loads(Path(o.image.path).with_suffix(".json").read_text(encoding="utf-8"))["flat"] for o in (smooth, flat)] == [False, True]
    sheet = run("render.views", field="stress_error", element_colours="flat", **ASK)
    assert sheet.field_range == flat.field_range


def test_what_it_refuses_by_name(run):
    with pytest.raises(InputError) as e:
        run("render.field", field="stress.von_mises", element_colours="flat", **ASK)
    assert e.value.code == "not_an_element_field" and "stress.von_mises" in e.value.message
    with pytest.raises(InputError) as e:
        run("render.views", field="stress_error", element_colours="nodal", **ASK)
    assert "'smoothed'" in e.value.message and "'flat'" in e.value.message


def test_an_animation_keeps_the_edge_between_two_elements(own, can_render, monkeypatch):
    """Every second element on top is high, and the pattern swaps from the first step to the second."""
    mesh, size = own.mesh, (640, 480)
    top = np.flatnonzero(mesh.tri_face == BOX_FACES["z1"])
    result = transient_result(mesh)
    high = np.zeros(mesh.n_tets, dtype=bool)
    high[mesh.tri_tet[top[::2]]] = True
    for step, on in zip(result.steps, (high, ~high), strict=True):
        step.elem_fields = {"stress_error": np.where(on, 0.3, 0.1)}
    save_result(own.ws, result, mesh, result_id="res_flat", dtype="float64")
    infos = []
    monkeypatch.setattr(commands, "run_picture", lambda *a, **k: infos.append(viz.render_step_frames(*a[1:], **k)) or infos[-1])

    def play(**more):
        out = checked(call("render.animation", {"result_id": "res_flat", "field": "stress_error", "view": "top", "width": size[0], "height": size[1], **more},
                           LocalContext(own.ws)))
        return out, [np.asarray(Image.open(Path(out.frames_dir) / f"frame_{k:03d}.png").convert("RGB")).astype(int) for k in range(2)]

    corners = mesh.nodes[mesh.tris[top, :3]]
    pairs = [(a, b) for a in range(len(top)) for b in range(a) if len(np.intersect1d(mesh.tris[top[a], :3], mesh.tris[top[b], :3])) == 2
             and high[mesh.tri_tet[top[a]]] != high[mesh.tri_tet[top[b]]]]
    assert len(pairs) > 10

    def step_over_edges(image) -> np.ndarray:
        """How much the green of the picture changes over each shared edge, close to it: from the low element to the high one."""
        out = []
        for a, b in pairs:
            edge = mesh.nodes[np.intersect1d(mesh.tris[top[a], :3], mesh.tris[top[b], :3])].mean(axis=0)
            px = viz._project(infos[-1].camera, (0, 0, *size), np.array([0.7 * edge + 0.3 * corners[k].mean(axis=0) for k in (a, b)]))
            green = image[size[1] - 1 - np.floor(px[:, 1]).astype(int), np.floor(px[:, 0]).astype(int), 1]
            out.append((green[0] - green[1]) * (1 if high[mesh.tri_tet[top[a]]] else -1))
        return np.array(out)

    flat, frames = play(element_colours="flat")
    assert flat.field_range == pytest.approx((0.1, 0.3)) and any("One colour per element" in n for n in flat.notes) and not any("smoothed" in n for n in flat.notes)
    assert (step_over_edges(frames[0]) > 120).all() and (step_over_edges(frames[1]) < -120).all()
    smooth, blended = play()
    assert np.abs(step_over_edges(blended[0])).mean() < 60 and any("smoothed" in n and "render.animation" in n for n in smooth.notes)
    assert smooth.frames_dir != flat.frames_dir
    with pytest.raises(InputError) as e:
        play(field="temperature", element_colours="flat")
    assert e.value.code == "not_an_element_field"


def test_a_command_refuses_a_picture_that_does_not_fit_on_the_card(own, monkeypatch):
    """A stand-in for the free memory; no window is needed."""
    monkeypatch.setattr(card, "free_bytes", lambda: 60 * 10**6)
    save_result(own.ws, transient_result(own.mesh), own.mesh, result_id="res_two", dtype="float64")
    for name, more in (("render.field", ASK | {"field": "stress.von_mises"}), ("render.modes", {"result_id": "res_modal", "width": 640, "height": 480}),
                       ("render.animation", {"result_id": "res_two", "field": "temperature", "width": 640, "height": 480})):
        with pytest.raises(ToolMissingError) as e:
            call(name, more, LocalContext(own.ws))
        assert e.value.code == "render_out_of_memory" and "at most 90 %" in e.value.hint, name
        assert not list((own.ws.result_dir(more["result_id"]) / "renders").iterdir())
