"""A safety factor at its cap is a limit, not a value: a picture writes "above 1000" there, and the true number below it."""

import numpy as np
import pytest

from fea.core.testing import box_mesh
from fea.results.derive import SAFETY_FACTOR_CAP
from fea.viz import render

pytest.importorskip("vtkmodules")
pytest.importorskip("PIL.Image")

SIZE = (640, 480)


@pytest.fixture(scope="module")
def plate():
    return box_mesh((1.0, 0.4, 0.1), (10, 4, 2))


def test_a_capped_safety_factor_is_written_as_above_the_cap(plate, tmp_path):
    """Before: 'max 1000' stood in the picture and in its record as if 1000 had been computed."""
    capped = np.minimum(2.0 + 5000.0 * plate.nodes[:, 0], SAFETY_FACTOR_CAP)  # 2 at one end, at the cap over most of the part
    one = render.render_field(plate, capped, tmp_path / "one.png", title="t", field="safety_factor", size=SIZE)
    assert {e.kind: e.text for e in one.extremes} == {"max": "max above 1000", "min": "min 2.00"}
    assert one.data_range == (2.0, SAFETY_FACTOR_CAP)  # the numbers themselves are unchanged
    sheet = render.render_views(plate, capped, tmp_path / "sheet.png", title="t", field="safety_factor.tresca", size=SIZE)
    assert [e.text for e in sheet.extremes if e.kind == "max"] == ["max above 1000"]
    # below the cap the value is written, and another field that happens to reach 1000 is a value
    below = render.render_field(plate, np.minimum(capped, 999.0), tmp_path / "below.png", title="t", field="safety_factor", size=SIZE)
    assert [e.text for e in below.extremes if e.kind == "max"] == ["max 999"]
    other = render.render_field(plate, capped, tmp_path / "other.png", title="t", unit="1", label="ratio", size=SIZE)
    assert [e.text for e in other.extremes if e.kind == "max"] == ["max 1000"]


def test_the_cap_is_read_from_the_field_name():
    assert render._ceiling("safety_factor") == render._ceiling("safety_factor.tresca") == SAFETY_FACTOR_CAP == 1000.0
    assert render._ceiling("stress.von_mises") is None and render._ceiling(None) is None
