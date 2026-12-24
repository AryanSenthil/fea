"""Hole detection, face orientation and signatures on the awkward inputs of the geometry review.

Every expected value follows from how the part is built: which angles the tool sweeps, which side the material is on.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("OCP")

import test_inspect_parts as parts  # noqa: E402
from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert, BRepBuilderAPI_Transform  # noqa: E402
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec  # noqa: E402

from fea.core.errors import InputError  # noqa: E402
from fea.geometry import inspect as gi  # noqa: E402

MM = parts.MM


def cylinders(shape, **kwargs):
    return [f for f in gi.describe_shape(shape, MM, **kwargs)[1] if f.surface_type == "cylinder"]


def slot_plate(*heights):
    """A 60 x 40 x 10 plate with a 10 mm wide slot from x = 20 to its edge, cut in slices that meet at ``heights``.

    The slot's round end is half a circle: it covers 180 degrees at every height.
    """
    shape = parts.box(60.0, 40.0, 10.0)
    levels = [-1.0, *heights, 11.0]
    for z0, z1 in zip(levels, levels[1:], strict=False):
        shape = parts.cut(shape, parts.cylinder(5.0, z1 - z0, (20.0, 20.0, z0)), parts.box(50.0, 10.0, z1 - z0, origin=(20.0, 15.0, z0)))
    return shape


def oblique_bore(r=10.0):
    """A flat-bottomed bore whose mouth is an oblique plane: its wall is 10 + 5 cos(angle) mm high all the way round."""
    turn, lift = gp_Trsf(), gp_Trsf()
    turn.SetRotation(gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 1.0, 0.0)), -math.atan(0.5))
    lift.SetTranslation(gp_Vec(0.0, 0.0, 10.0))
    above = BRepBuilderAPI_Transform(parts.box(200.0, 200.0, 100.0, origin=(-100.0, -100.0, 0.0)), lift.Multiplied(turn), True).Shape()
    return parts.cut(parts.box(40.0, 40.0, 35.0, origin=(-20.0, -20.0, -5.0)), parts.cylinder(r, 40.0, (0.0, 0.0, 0.0)), above)


# ----------------------------------------------------------------- finding 1: overlapping angles are not added up
@pytest.mark.parametrize("heights", [(), (5.0,), (3.0, 6.0)], ids=["one piece", "two pieces", "three pieces"])
def test_a_slot_end_cut_across_its_height_is_not_a_hole(heights):
    found = cylinders(slot_plate(*heights))
    assert len(found) == len(heights) + 1  # each slice gives its own face over the same 180 degrees
    assert [f.is_hole for f in found] == [False] * len(found)


def test_a_hole_cut_across_and_along_is_still_a_hole():
    quarters = [
        parts.cylinder(5.0, 6.0, (20.0, 20.0, z), angle=math.pi, xdir=(sign, 0.0, 0.0)) for z in (-1.0, 5.0) for sign in (1.0, -1.0)
    ]
    found = cylinders(parts.cut(parts.box(40.0, 40.0, 10.0), *quarters))
    assert len(found) == 4 and all(f.is_hole for f in found)


def test_half_bores_that_only_touch_at_points_are_not_a_hole():
    """180 degrees below z = 5 and the other 180 degrees above it: no height is enclosed all round."""
    lower = parts.cylinder(5.0, 6.0, (20.0, 20.0, -1.0), angle=math.pi, xdir=(1.0, 0.0, 0.0))
    upper = parts.cylinder(5.0, 6.0, (20.0, 20.0, 5.0), angle=math.pi, xdir=(-1.0, 0.0, 0.0))
    found = cylinders(parts.cut(parts.box(40.0, 40.0, 10.0), lower, upper))
    assert len(found) == 2 and not any(f.is_hole for f in found)


# ----------------------------------------------------------------- finding 4: a slanted mouth does not open the wall
@pytest.mark.parametrize("nurbs", [False, True], ids=["cylinder", "freeform copy"])
def test_a_bore_with_an_oblique_mouth_is_a_hole(nurbs):
    shape = oblique_bore()
    if nurbs:
        shape = BRepBuilderAPI_NurbsConvert(shape, True).Shape()
    (wall,) = cylinders(shape)
    assert wall.is_hole
    # the mean height is 10 mm; OpenCascade's freeform copy of the oblique edge is only good to 0.4 % in area
    assert wall.area == pytest.approx(2.0 * math.pi * 10.0 * 10.0 * MM**2, rel=5e-3 if nurbs else 1e-6)
    assert wall.bbox[5] - wall.bbox[2] == pytest.approx(15.0 * MM, rel=1e-6)


@pytest.mark.parametrize("angle_deg", [90.0, 180.0, 270.0, 358.0])
@pytest.mark.parametrize("nurbs", [False, True], ids=["cylinder", "freeform copy"])
def test_the_measured_angle_is_the_angle_swept(angle_deg, nurbs):
    """A pie-shaped cut covers exactly the angle its tool sweeps; the hole rule flips just there."""
    tool = parts.cylinder(5.0, 12.0, (20.0, 20.0, -1.0), angle=math.radians(angle_deg), xdir=(0.6, 0.8, 0.0))
    shape = parts.cut(parts.box(40.0, 40.0, 10.0), tool)
    if nurbs:
        shape = BRepBuilderAPI_NurbsConvert(shape, True).Shape()
    assert all(f.is_hole for f in cylinders(shape, hole_min_wrap_deg=angle_deg - 1e-3))
    assert not any(f.is_hole for f in cylinders(shape, hole_min_wrap_deg=angle_deg + 1e-3))


# ----------------------------------------------------------------- finding 8: the verdict does not depend on the order
def half_wall(origin, axis, side):
    length = 0.1
    return {
        "id": side, "body": 1, "surface_type": "cylinder", "radius": 0.01, "_concave": True, "_tol": 1e-10, "_edge_tol": 1e-10,
        "axis_origin": origin, "axis_direction": axis, "_wrap_deg": 180.0, "_edges": {1, 2},
        "_span": ((0.0, 1.0 if side == 1 else -1.0, 0.0), math.pi),
        "_ends": [tuple(o + t * a for o, a in zip(origin, axis, strict=True)) for t in (-length / 2, length / 2)],
    }  # fmt: skip


def test_same_axis_does_not_depend_on_the_order_of_the_faces():
    tilt = 1e-5
    f = half_wall((0.0, 0.0, 0.1), (0.0, 0.0, 1.0), 1)
    g = half_wall((0.0, 0.0, 0.0), (math.sin(tilt), 0.0, math.cos(tilt)), 2)
    assert gi._same_circle(f, g) == gi._same_circle(g, f)
    for facts in ([f, g], [g, f]):
        gi._mark_holes(facts, gi.HOLE_MIN_WRAP_DEG)
        assert f["is_hole"] == g["is_hole"]
    straight = [half_wall((0.0, 0.0, 0.1), (0.0, 0.0, 1.0), 1), half_wall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 2)]
    gi._mark_holes(straight, gi.HOLE_MIN_WRAP_DEG)
    assert all(h["is_hole"] for h in straight)


# ----------------------------------------------------------------- finding 9: which side is out comes from the owner
def test_a_loose_copy_of_a_face_does_not_turn_the_normal_of_the_solid():
    solid = parts.box(10.0, 20.0, 30.0)
    alone = gi.describe_shape(solid, MM)[1]
    for k, face in enumerate(gi.faces_in_order(solid)):
        bodies, faces = gi.describe_shape(parts.compound(face.Reversed(), solid), MM)
        shared = next(f for f in faces if f.centroid == pytest.approx(alone[k].centroid))
        assert shared.id == 1 and shared.body == 1 and len(faces) == 6 and len(bodies) == 1
        assert shared.normal == alone[k].normal
    bore = parts.cut(parts.box(40.0, 40.0, 10.0), parts.cylinder(5.0, 12.0, (20.0, 20.0, -1.0)))
    wall = next(f for f in gi.faces_in_order(bore) if gi._primitive(f, _adaptor(f), False)[0] == "cylinder")
    assert [f.is_hole for f in cylinders(parts.compound(wall.Reversed(), bore))] == [True]


def _adaptor(face):
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    return BRepAdaptor_Surface(face, True)


# ----------------------------------------------------------------- findings 14 and 18
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("where", [0, 1, 9])
def test_a_signature_that_is_not_finite_is_refused(bad, where):
    good = (1.0, *[0.0] * 9)
    broken = tuple(bad if i == where else v for i, v in enumerate(good))
    for a, b in ((good, broken), (broken, good), (broken, broken)):
        with pytest.raises(InputError, match="not a finite number"):
            gi.signature_mismatch(a, b, 1.0)
    with pytest.raises(InputError, match="length_scale"):
        gi.signature_mismatch(good, (2.0, *[0.0] * 9), bad)


def test_name_keys_of_mixed_types_get_the_input_error():
    with pytest.raises(InputError, match="are not ids") as err:
        gi.describe_shape(parts.box(1.0, 1.0, 1.0), MM, face_names={0: "A", "2": "B", None: "C"})
    assert sorted(err.value.details["bad_keys"]) == ["0", "2", "None"]
