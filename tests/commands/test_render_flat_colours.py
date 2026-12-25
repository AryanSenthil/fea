"""render.field and render.views with one colour per element: the option reaches the picture, and a field per node refuses it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import fea.commands.render  # noqa: F401 - registers the commands
from fea.core.errors import InputError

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
