"""Selectors on the awkward inputs of the geometry review: each either picks the right face or says why it cannot."""

from __future__ import annotations

import math
import threading

import pytest

pytest.importorskip("OCP")

import test_inspect_parts as parts  # noqa: E402
import test_inspect_review as review  # noqa: E402
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform  # noqa: E402
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf  # noqa: E402

from fea.core.errors import SelectionError  # noqa: E402
from fea.core.geometry import (  # noqa: E402
    FacesByCylinder,
    FacesByExtreme,
    FacesById,
    FacesByName,
    FacesByPlane,
    FacesNearest,
)
from fea.geometry import select as gs  # noqa: E402

MM = parts.MM


def one(ids):
    ids = list(ids)
    assert len(ids) == 1, ids
    return ids[0]


def rotated(shape, axis, angle):
    turn = gp_Trsf()
    turn.SetRotation(gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(*axis)), angle)
    return BRepBuilderAPI_Transform(shape, turn, True).Shape()


# ----------------------------------------------------------------- finding 2: nearest without the shape
def recess():
    """A plate with a blind recess of radius 5 mm, 2 mm deep, in the middle of its top at z = 10 mm."""
    return parts.cut(parts.box(60.0, 40.0, 10.0), parts.cylinder(5.0, 5.0, (30.0, 20.0, 8.0)))


def test_over_a_recess_the_floor_is_nearest_and_no_estimate_replaces_it(tmp_path):
    point = FacesNearest(point=("30 mm", "20 mm", "10 mm"))
    close = FacesNearest(point=("30 mm", "20 mm", "10 mm"), max_distance="1 mm")
    exact = parts.make_model(recess(), brep_dir=tmp_path)
    assert exact.face(one(gs.resolve_faces(exact, point))).centroid[2] == pytest.approx(8.0 * MM)  # 2 mm below; the rim is 5 mm away
    with pytest.raises(SelectionError, match="no face lies within 1 mm"):
        gs.resolve_faces(exact, close)
    blind = parts.make_model(recess())
    for sel in (point, close):
        with pytest.raises(SelectionError, match="cannot be told without the part's exact shape"):
            gs.resolve_faces(blind, sel)


def test_without_the_shape_what_the_boxes_prove_still_holds():
    model = parts.make_model(parts.compound(parts.box(1.0, 1.0, 1.0), parts.sphere(1.0, (50.0, 0.0, 0.0))))
    ball = one(i for i in range(1, 8) if model.face(i).surface_type == "sphere")
    at_the_ball = ("50 mm", "0 mm", "0 mm")
    assert gs.resolve_faces(model, FacesNearest(point=at_the_ball)) == [ball]
    assert gs.resolve_faces(model, FacesNearest(point=at_the_ball, max_distance="2 mm")) == [ball]
    with pytest.raises(SelectionError, match="no face lies within 10 mm"):  # even the lower bounds are larger
        gs.resolve_faces(model, FacesNearest(point=("25 mm", "0 mm", "30 mm"), max_distance="10 mm"))


# ----------------------------------------------------------------- finding 3: the shape must be the model's, face by face
def test_a_shape_with_its_faces_in_another_order_is_not_used():
    cube = parts.box(1.0, 1.0, 1.0)
    turned = rotated(cube, (0.0, 0.0, 1.0), math.pi / 2)  # x = 0 becomes y = 0 ...
    back = gp_Trsf()
    back.SetTranslation(gp_Pnt(-1.0, 0.0, 0.0), gp_Pnt(0.0, 0.0, 0.0))
    same_box = BRepBuilderAPI_Transform(turned, back, True).Shape()  # ... and the cube fills the same box again
    model = parts.make_model(cube)
    near_x0 = FacesNearest(point=("0 mm", "0.2 mm", "0.5 mm"))
    x0 = one(parts.faces_where(model, normal=(-1.0, 0.0, 0.0)))
    assert gs.resolve_faces(model, near_x0, shape=cube) == [x0]
    with pytest.raises(SelectionError, match="does not match this model"):
        gs.resolve_faces(model, near_x0, shape=same_box)


# ----------------------------------------------------------------- finding 6: farthest means the face's farthest point
def wedge_and_block(tilt_deg=0.4):
    """A 1000 mm wide body whose top tilts by 0.4 degrees about its middle at z = 0, and a block whose flat top is at z = 2 mm."""
    rise = 500.0 * math.tan(math.radians(tilt_deg))  # 3.49 mm
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec

    poly = BRepBuilderAPI_MakePolygon()
    for x, z in ((-500.0, -50.0), (500.0, -50.0), (500.0, rise), (-500.0, -rise)):
        poly.Add(gp_Pnt(x, 0.0, z))
    poly.Close()
    wedge = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(poly.Wire()).Face(), gp_Vec(0.0, 100.0, 0.0)).Shape()
    return parts.compound(wedge, parts.box(50.0, 50.0, 52.0, origin=(700.0, 0.0, -50.0)))


def test_the_extreme_face_is_the_one_that_reaches_farthest():
    model = parts.make_model(wedge_and_block())
    picked = model.face(one(gs.resolve_faces(model, FacesByExtreme(direction=(0, 0, 1)))))
    assert picked.body == 1 and picked.bbox[5] == pytest.approx(500.0 * math.tan(math.radians(0.4)) * MM)


def test_the_extreme_face_along_a_slanted_direction_is_measured_on_the_shape(tmp_path):
    axis, angle = (0.0, 1.0, 0.0), 0.5
    up = (math.sin(angle), 0.0, math.cos(angle))  # where +Z ends up
    shape = rotated(wedge_and_block(), axis, angle)
    model = parts.make_model(shape, brep_dir=tmp_path)
    assert model.face(one(gs.resolve_faces(model, FacesByExtreme(direction=up)))).body == 1
    without = parts.make_model(shape)
    with pytest.raises(SelectionError, match="cannot be told without the part's exact shape"):
        gs.resolve_faces(without, FacesByExtreme(direction=up))
    assert without.face(one(gs.resolve_faces(without, FacesByExtreme(direction=up), shape=shape))).body == 1
    flat = parts.make_model(rotated(parts.box(10.0, 20.0, 30.0), axis, angle))  # no tilted rival: the record is enough
    assert flat.face(one(gs.resolve_faces(flat, FacesByExtreme(direction=up)))).area == pytest.approx(200.0 * MM**2)


# ----------------------------------------------------------------- findings 7 and 11: planes
def test_a_plane_offset_is_measured_along_the_requested_normal():
    tilt = math.radians(0.4)
    n = (math.sin(tilt), 0.0, math.cos(tilt))
    slab = rotated(parts.box(400.0, 400.0, 10.0, origin=(-200.0, -200.0, 1000.0 * math.cos(tilt) - 10.0)), (0.0, 1.0, 0.0), tilt)
    model = parts.make_model(slab)
    top = one(i for i in range(1, 7) if model.face(i).normal == pytest.approx(n))
    assert gs.resolve_faces(model, FacesByPlane(normal=(0, 0, 1), offset="1000 mm")) == [top]  # crosses the z axis at exactly 1 m
    assert gs.resolve_faces(model, FacesByPlane(normal=n, offset=math.cos(tilt))) == [top]
    with pytest.raises(SelectionError, match="off by"):
        gs.resolve_faces(model, FacesByPlane(normal=(0, 0, 1), offset=math.cos(tilt)))
    cube = parts.make_model(parts.box(10.0, 10.0, 10.0))
    side_on = FacesByPlane(normal=(0, 0, 1), offset="10 mm", angle_tolerance_deg=89.9)  # 90 and above is refused now
    assert one(gs.resolve_faces(cube, side_on)) == one(parts.faces_where(cube, normal=(0.0, 0.0, 1.0)))  # the sides have no such offset


@pytest.mark.parametrize("angle", [-180.0, -0.1, 90.0, 120.0, 180.0, 180.1, 360.0, float("nan"), float("inf")])
def test_an_angle_tolerance_outside_0_to_below_90_is_refused(angle):
    # was "outside 0 to 180": from 90 degrees on the rule picked every planar face (tests/geometry/test_select_tolerances.py)
    from pydantic import ValidationError

    model = parts.make_model(parts.box(10.0, 10.0, 10.0))
    with pytest.raises(ValidationError):  # the contract refuses it when the rule is written
        FacesByPlane(normal=(0, 0, 1), angle_tolerance_deg=angle)
    unchecked = FacesByPlane(normal=(0, 0, 1)).model_copy(update={"angle_tolerance_deg": angle})
    with pytest.raises(SelectionError, match="at least 0 and below 90 degrees"):  # and the resolver refuses one that got past the contract
        gs.resolve_faces(model, unchecked)


# ----------------------------------------------------------------- finding 10: a name that reads two ways
def test_a_literal_name_with_an_at_sign_does_not_hide_the_qualified_one():
    names = {6: "Seat", 12: "Seat", 7: "Seat@1"}  # faces 1 to 6 are body 1, 7 to 12 body 2
    model = parts.make_model(parts.two_boxes(), face_names=names, body_names={1: "Base", 2: "Lid"})
    with pytest.raises(SelectionError, match="in bodies") as err:
        gs.resolve_faces(model, FacesByName(names=["Seat"]))
    assert "Seat@Base" in err.value.hint and "Seat@1" not in err.value.hint
    assert gs.resolve_faces(model, FacesByName(names=["Seat@Base"])) == [6]
    assert gs.resolve_faces(model, FacesByName(names=["Seat@2"])) == [12]
    with pytest.raises(SelectionError, match="can be read as") as err:
        gs.resolve_faces(model, FacesByName(names=["Seat@1"]))
    assert err.value.details["faces"] == [6, 7]


def test_a_body_named_like_another_bodys_number_is_ambiguous():
    model = parts.make_model(parts.two_boxes(), face_names={6: "top", 12: "top"}, body_names={1: "2", 2: "1"})
    with pytest.raises(SelectionError, match="can be read as"):
        gs.resolve_faces(model, FacesByName(names=["top@1"]))


def test_a_body_name_with_an_at_sign_can_be_used():
    model = parts.make_model(parts.two_boxes(), face_names={6: "top", 12: "top"}, body_names={1: "rev@a", 2: "rev@b"})
    assert gs.resolve_faces(model, FacesByName(names=["top@rev@b"])) == [12]


# ----------------------------------------------------------------- finding 12: the cross-check needs a name and a geometric rule
def test_the_cross_check_does_not_pass_without_comparing_a_name_with_geometry():
    shape = parts.box(10.0, 10.0, 10.0)
    model = parts.make_model(shape, face_names={1: "a", 6: "lid"})
    ids, name, rule = FacesById(ids=[6]), FacesByName(names=["lid"]), FacesByExtreme(direction=(0, 0, 1))
    assert gs.cross_check(model, name, rule).status == "pass"
    for first, second in ((ids, ids), (rule, rule), (rule, name), (name, name), (name, ids), ({"by": "id", "ids": [6]}, rule)):
        check = gs.cross_check(model, first, second)
        assert check.status == "fail" and "nothing was compared" in check.message, (first, second)
    assert gs.cross_check(model, {"by": "nonsense"}, rule).status == "fail"


# ----------------------------------------------------------------- finding 13: the shape cache under many threads
def test_the_shape_cache_survives_many_threads(tmp_path, monkeypatch):
    models = [parts.make_model(parts.box(10.0 + k, 10.0, 10.0), brep_dir=tmp_path) for k in range(4)]

    class SlowDict(dict):
        """Gives the other threads their turn between looking up the oldest entry and removing it."""

        def __iter__(self):
            keys = list(super().__iter__())
            barrier_wait()
            return iter(keys)

    barrier = threading.Barrier(2)

    def barrier_wait():
        try:
            barrier.wait(timeout=0.2)
        except threading.BrokenBarrierError:
            barrier.reset()

    monkeypatch.setattr(gs, "_SHAPES", SlowDict())
    monkeypatch.setattr(gs, "_SHAPES_MAX", 1)
    gs.resolve_faces(models[0], FacesNearest(point=("5 mm", "5 mm", "11 mm")))
    failures = []

    def pick(model):
        try:
            top = one(gs.resolve_faces(model, FacesNearest(point=("5 mm", "5 mm", "11 mm"))))
            assert model.face(top).normal == (0.0, 0.0, 1.0)
        except Exception as exc:  # noqa: BLE001 - handed to the main thread
            failures.append(exc)

    threads = [threading.Thread(target=pick, args=(m,)) for m in models[1:3]]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not failures and len(gs._SHAPES) == 1


# ----------------------------------------------------------------- findings 15, 16, 17: messages, suggestions, descriptions
def test_a_cylinder_without_an_axis_is_reported_not_a_crash():
    model = parts.make_model(parts.cylinder(5.0, 20.0, (0.0, 0.0, 0.0)))
    model.faces = [f.model_copy(update={"axis_direction": None}) if f.surface_type == "cylinder" else f for f in model.faces]
    with pytest.raises(SelectionError, match="has axis unknown, not Z"):
        gs.resolve_faces(model, FacesByCylinder(axis=(0, 0, 1)))


def test_a_name_with_its_body_is_suggested_where_nothing_else_isolates_the_face():
    """Two flush tops of the same name, one around the other: only the name with its body tells them apart by data alone."""
    outer = parts.cut(parts.box(40.0, 40.0, 10.0), parts.box(10.0, 10.0, 20.0, origin=(15.0, 15.0, -5.0)))
    shape = parts.compound(outer, parts.box(10.0, 10.0, 10.0, origin=(15.0, 15.0, 0.0)))
    probe = parts.make_model(shape)
    tops = parts.faces_where(probe, normal=(0.0, 0.0, 1.0))
    around = max(tops, key=lambda i: probe.face(i).area)
    model = parts.make_model(shape, face_names=dict.fromkeys(tops, "Top"), body_names={1: "Ring", 2: "Core"})
    names = [s.names for s in gs.suggest_selectors(model, around) if s.by == "name"]
    assert names == [["Top@Ring"], ["Top@1"]]
    assert gs.resolve_faces(model, FacesByName(names=["Top@Ring"])) == [around]


def test_a_rotated_square_is_not_called_anything_but_a_square():
    model = parts.make_model(rotated(parts.box(10.0, 10.0, 10.0), (0.0, 0.0, 1.0), math.pi / 4))
    top = one(gs.resolve_faces(model, FacesByExtreme(direction=(0, 0, 1))))
    text = gs.describe_faces(model, [top])[0]["description"]
    assert "not a full rectangle" not in text and "50 % of that bounding rectangle" in text


def test_the_arc_of_a_wall_is_only_stated_when_its_ends_are_square():
    def wall(shape):
        model = parts.make_model(shape)
        return next(d["description"] for d in gs.describe_faces(model) if d["type"] == "cylinder")

    assert "deg of arc" not in wall(review.oblique_bore()) and "67 % of a full cylinder of that length" in wall(review.oblique_bore())
    assert "about 180 deg of arc" in wall(review.slot_plate())
    assert "about 90 deg of arc" in wall(parts.filleted_plate())
