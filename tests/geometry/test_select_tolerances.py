"""A face rule picks what it says: a negative tolerance and an angle tolerance of 90 degrees or more are refused.

Before this, ``{'by': 'extreme', 'direction': [0, 0, 1], 'tolerance': -1}`` picked the top of every body (no face was
"within -1 m of the farthest", so the rule fell back to every face that looks up), and a plane rule with an angle
tolerance of 180 degrees picked all faces of the part. Both went into a study without a word.
"""

from __future__ import annotations

import pytest

pytest.importorskip("OCP")

import test_inspect_parts as parts  # noqa: E402
from pydantic import TypeAdapter, ValidationError  # noqa: E402

from fea.core.errors import SelectionError  # noqa: E402
from fea.core.geometry import FacesByCylinder, FacesByExtreme, FacesByPlane, FaceSelector  # noqa: E402
from fea.core.study import Load  # noqa: E402
from fea.geometry import select as gs  # noqa: E402

MM = parts.MM
UP = (0, 0, 1)


@pytest.fixture(scope="module")
def two():
    """Two blocks side by side: the top of the one is at z = 10 mm, of the other at z = 4 mm."""
    return parts.make_model(parts.two_boxes())


def tops(model):
    return sorted(f.id for f in model.faces if f.normal is not None and f.normal[2] > 0.999)


def test_the_extreme_rule_picks_the_higher_top_only(two):
    high = [i for i in tops(two) if two.face(i).centroid[2] == pytest.approx(10.0 * MM)]
    assert len(tops(two)) == 2 and len(high) == 1
    assert gs.resolve_faces(two, FacesByExtreme(direction=UP)) == high
    assert gs.resolve_faces(two, FacesByExtreme(direction=UP, tolerance=0)) == high
    assert gs.resolve_faces(two, FacesByExtreme(direction=UP, tolerance="5 mm")) == high  # the other top is 6 mm lower
    assert gs.resolve_faces(two, FacesByExtreme(direction=UP, tolerance="7 mm")) == tops(two)  # asked for, so both


@pytest.mark.parametrize("tolerance", [-1, "-5 mm", -1e-12, "-1 um"])
@pytest.mark.parametrize("rule", [
    {"by": "extreme", "direction": UP}, {"by": "plane", "normal": UP}, {"by": "plane", "normal": UP, "offset": "10 mm"},
    {"by": "cylinder", "radius": "5 mm"},
])
def test_a_negative_tolerance_is_refused_when_the_rule_is_written(rule, tolerance):
    with pytest.raises(ValidationError) as err:
        TypeAdapter(FaceSelector).validate_python({**rule, "tolerance": tolerance})
    assert [e["loc"][-1] for e in err.value.errors()] == ["tolerance"]
    assert "greater than or equal to 0" in err.value.errors()[0]["msg"]


def test_a_negative_tolerance_in_a_load_of_a_study_is_refused_with_its_place():
    with pytest.raises(ValidationError) as err:
        TypeAdapter(Load).validate_python({"kind": "force", "vector": [0, 0, -100],
                                           "faces": {"by": "extreme", "direction": UP, "tolerance": "-5 mm"}})
    assert err.value.errors()[0]["loc"] == ("force", "faces", "extreme", "tolerance")


@pytest.mark.parametrize("tolerance", [-1.0, -1e-12, float("nan")])
def test_the_resolver_refuses_a_negative_tolerance_that_got_past_the_contract(two, tolerance):
    cylinder = parts.make_model(parts.cut(parts.box(60.0, 40.0, 10.0), parts.cylinder(5.0, 20.0, (30.0, 20.0, -5.0))))
    for model, rule in ((two, FacesByExtreme(direction=UP)), (two, FacesByPlane(normal=UP, offset="10 mm")),
                        (cylinder, FacesByCylinder(radius="5 mm"))):
        unchecked = rule.model_copy(update={"tolerance": tolerance})
        with pytest.raises(SelectionError, match="the tolerance must not be negative") as err:  # extreme picked both tops here
            gs.resolve_faces(model, unchecked)
        assert "1e-6 m" in err.value.hint


@pytest.mark.parametrize("angle", [90.0, 90.5, 120.0, 180.0])
def test_an_angle_tolerance_of_90_degrees_or_more_is_refused(two, angle):
    with pytest.raises(ValidationError) as err:
        FacesByPlane(normal=UP, angle_tolerance_deg=angle)
    assert err.value.errors()[0]["loc"] == ("angle_tolerance_deg",) and "less than 90" in err.value.errors()[0]["msg"]
    unchecked = FacesByPlane(normal=UP).model_copy(update={"angle_tolerance_deg": angle})
    with pytest.raises(SelectionError, match="every planar face would count as facing the normal"):  # 180 picked all 12 faces
        gs.resolve_faces(two, unchecked)


def test_an_angle_tolerance_just_below_90_degrees_still_leaves_the_sides_out(two):
    assert gs.resolve_faces(two, FacesByPlane(normal=UP, angle_tolerance_deg=89.9)) == tops(two)
    assert gs.resolve_faces(two, FacesByPlane(normal=UP)) == tops(two)
    assert FacesByPlane(normal=UP).angle_tolerance_deg == 0.5 and FacesByExtreme(direction=UP).tolerance == 1e-6  # defaults as they were


def test_a_rule_dumps_as_before():
    # ids are made from dumps: the default tolerance is still written, and nothing new is
    assert FacesByExtreme(direction=UP).model_dump() == {"by": "extreme", "direction": (0.0, 0.0, 1.0), "tolerance": 1e-6}
    assert FacesByPlane(normal=UP).model_dump() == {"by": "plane", "normal": (0.0, 0.0, 1.0), "offset": None, "tolerance": 1e-6,
                                                    "angle_tolerance_deg": 0.5}
    assert FacesByCylinder().model_dump() == {"by": "cylinder", "radius": None, "axis": None, "holes_only": False, "tolerance": 1e-6}
