"""describe_shape against closed-form areas, centroids, normals, radii, axes and volumes (1e-9 relative)."""

from __future__ import annotations

import ast
import logging
import math
from pathlib import Path

import pytest

pytest.importorskip("OCP")

import test_inspect_parts as parts  # noqa: E402
from OCP.BRep import BRep_Builder  # noqa: E402
from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert  # noqa: E402
from OCP.BRepTools import BRepTools  # noqa: E402
from OCP.TopoDS import TopoDS_Shape  # noqa: E402

from fea.core.errors import GeometryError, InputError  # noqa: E402
from fea.geometry import inspect as gi  # noqa: E402

MM = parts.MM
REL = 1e-9  # relative tolerance against closed form
ABS = 1e-12  # m, floor for coordinates that are exactly zero


def close(got, want, rel=REL, abs_=ABS):
    if isinstance(want, (tuple, list)):
        assert got is not None and len(got) == len(want), (got, want)
        for g, w in zip(got, want, strict=True):
            close(g, w, rel, abs_)
        return
    assert got is not None and math.isclose(got, want, rel_tol=rel, abs_tol=abs_), (got, want)


def mm(*v):
    return tuple(x * MM for x in v)


def mm2(a):
    return a * MM * MM


def mm3(v):
    return v * MM**3


def one(ids):
    assert len(ids) == 1, ids
    return ids[0]


def test_box_closed_form():
    o = (5.0, -3.0, 2.0)
    bodies, faces = gi.describe_shape(parts.box(40.0, 20.0, 10.0, origin=o), MM)
    assert len(bodies) == 1 and len(faces) == 6
    b = bodies[0]
    close(b.volume, mm3(8000.0))
    close(b.centroid, mm(25.0, 7.0, 7.0))
    close(b.bbox, mm(5.0, -3.0, 2.0, 45.0, 17.0, 12.0))
    assert b.face_ids == [1, 2, 3, 4, 5, 6]
    want = {  # normal -> (area mm^2, centroid mm)
        (-1.0, 0.0, 0.0): (200.0, (5.0, 7.0, 7.0)), (1.0, 0.0, 0.0): (200.0, (45.0, 7.0, 7.0)),
        (0.0, -1.0, 0.0): (400.0, (25.0, -3.0, 7.0)), (0.0, 1.0, 0.0): (400.0, (25.0, 17.0, 7.0)),
        (0.0, 0.0, -1.0): (800.0, (25.0, 7.0, 2.0)), (0.0, 0.0, 1.0): (800.0, (25.0, 7.0, 12.0)),
    }
    for f in faces:
        assert f.surface_type == "plane" and f.body == 1 and f.n_edges == 4
        assert f.normal in want, f.normal
        area, c = want[f.normal]
        close(f.area, mm2(area))
        close(f.centroid, mm(*c))
        assert f.radius is None and f.is_hole is None


def test_plate_with_holes_closed_form():
    p = parts.PLATE
    T, (bx, by, br, depth) = p["T"], p["blind"]
    exp = parts.plate_expected()
    model = parts.make_model(parts.plate_with_holes())
    assert len(model.faces) == 10 and len(model.bodies) == 1
    b = model.bodies[0]
    close(b.volume, mm3(exp["volume"]))
    close(b.centroid, mm(*exp["centroid"]))
    close(b.bbox, mm(0.0, 0.0, 0.0, 60.0, 40.0, T))

    top = model.face(one(parts.faces_where(model, normal=(0.0, 0.0, 1.0), centroid=mm(*exp["top"][1:], T))))
    close(top.area, mm2(exp["top"][0]))
    assert top.n_edges == 4 + 3  # outer rectangle and three circles
    close(top.perimeter, mm(2 * (60.0 + 40.0) + 2 * math.pi * (sum(r for _, _, r in p["holes"]) + br))[0])  # the holes count
    bottom = model.face(one(parts.faces_where(model, normal=(0.0, 0.0, -1.0))))
    close(bottom.area, mm2(exp["bottom"][0]))
    close(bottom.centroid, mm(*exp["bottom"][1:], 0.0))

    for x, y, r in p["holes"]:
        f = model.face(one(parts.faces_where(model, surface_type="cylinder", radius=r * MM)))
        close(f.area, mm2(2 * math.pi * r * T))
        close(f.centroid, mm(x, y, T / 2))
        close(f.axis_origin, mm(x, y, T / 2))
        assert f.axis_direction == (0.0, 0.0, 1.0)
        close(f.bbox, mm(x - r, y - r, 0.0, x + r, y + r, T))
        assert f.is_hole is True

    blind = model.face(one(parts.faces_where(model, surface_type="cylinder", radius=br * MM)))
    close(blind.area, mm2(2 * math.pi * br * depth))
    close(blind.centroid, mm(bx, by, T - depth / 2))
    assert blind.is_hole is True
    floor = model.face(one(parts.faces_where(model, surface_type="plane", centroid=mm(bx, by, T - depth))))
    assert floor.normal == (0.0, 0.0, 1.0)  # material is below the floor of the blind hole
    close(floor.area, mm2(math.pi * br * br))

    sides = {(-1.0, 0.0, 0.0): (400.0, (0.0, 20.0, 5.0)), (1.0, 0.0, 0.0): (400.0, (60.0, 20.0, 5.0)),
             (0.0, -1.0, 0.0): (600.0, (30.0, 0.0, 5.0)), (0.0, 1.0, 0.0): (600.0, (30.0, 40.0, 5.0))}
    for n, (area, c) in sides.items():
        f = model.face(one(parts.faces_where(model, normal=n)))
        close(f.area, mm2(area))
        close(f.centroid, mm(*c))


def test_filleted_plate_closed_form():
    L, W, T, r = 50.0, 30.0, 8.0, 3.0
    model = parts.make_model(parts.filleted_plate(L, W, T, r))
    fillet = model.face(one(parts.faces_where(model, surface_type="cylinder")))
    close(fillet.radius, r * MM)
    assert fillet.axis_direction == (1.0, 0.0, 0.0)
    close(fillet.axis_origin, mm(L / 2, W - r, T - r))
    close(fillet.area, mm2(math.pi / 2 * r * L))
    k = 2 * r / math.pi  # quarter-arc centroid offset along y and z
    close(fillet.centroid, mm(L / 2, W - r + k, T - r + k))
    assert fillet.is_hole is False

    a_rem = r * r - math.pi * r * r / 4  # the corner material the fillet removed (y-z section)
    q = 4 * r / (3 * math.pi)
    c_rem = ((r * r * (W - r / 2) - math.pi * r * r / 4 * (W - r + q)) / a_rem,
             (r * r * (T - r / 2) - math.pi * r * r / 4 * (T - r + q)) / a_rem)
    a_side = W * T - a_rem
    c_side = ((W * T * W / 2 - a_rem * c_rem[0]) / a_side, (W * T * T / 2 - a_rem * c_rem[1]) / a_side)
    for x, n in ((0.0, (-1.0, 0.0, 0.0)), (L, (1.0, 0.0, 0.0))):
        f = model.face(one(parts.faces_where(model, normal=n)))
        close(f.area, mm2(a_side))
        close(f.centroid, mm(x, *c_side))
    top = model.face(one(parts.faces_where(model, normal=(0.0, 0.0, 1.0))))
    close(top.area, mm2(L * (W - r)))
    close(top.centroid, mm(L / 2, (W - r) / 2, T))
    close(model.bodies[0].volume, mm3(a_side * L))


def test_cylinders_axis_and_outer_surface():
    model = parts.make_model(parts.cylinder(5.0, 20.0, (10.0, -5.0, 3.0)))
    side = model.face(one(parts.faces_where(model, surface_type="cylinder")))
    close(side.area, mm2(2 * math.pi * 5.0 * 20.0))
    close(side.centroid, mm(10.0, -5.0, 13.0))
    close(side.axis_origin, mm(10.0, -5.0, 13.0))
    close(side.radius, 5.0 * MM)
    close(side.perimeter, 2 * 2 * math.pi * 5.0 * MM)  # its two circles; the seam is no border
    close(side.bbox, mm(5.0, -10.0, 3.0, 15.0, 0.0, 23.0))
    assert side.is_hole is False
    for z, n in ((23.0, (0.0, 0.0, 1.0)), (3.0, (0.0, 0.0, -1.0))):
        disk = model.face(one(parts.faces_where(model, normal=n)))
        close(disk.area, mm2(25 * math.pi))
        close(disk.centroid, mm(10.0, -5.0, z))
    close(model.bodies[0].volume, mm3(500 * math.pi))

    a = 1 / math.sqrt(3.0)
    oblique = parts.make_model(parts.cylinder(2.0, 9.0, (1.0, 2.0, 3.0), axis=(1.0, 1.0, 1.0)))
    side = oblique.face(one(parts.faces_where(oblique, surface_type="cylinder")))
    close(side.axis_direction, (a, a, a))
    close(side.radius, 2.0 * MM)
    close(side.area, mm2(2 * math.pi * 2.0 * 9.0))
    close(side.axis_origin, mm(1.0 + 4.5 * a, 2.0 + 4.5 * a, 3.0 + 4.5 * a))
    planes = [f for f in oblique.faces if f.surface_type == "plane"]
    top = max(planes, key=lambda f: sum(f.centroid))
    bottom = min(planes, key=lambda f: sum(f.centroid))
    close(top.normal, (a, a, a))
    close(bottom.normal, (-a, -a, -a))


def test_sphere_cone_torus_closed_form():
    s = parts.make_model(parts.sphere(7.0, (1.0, 2.0, 3.0)))
    f = s.faces[0]
    assert f.surface_type == "sphere" and f.perimeter == 0.0  # closed: a seam and two poles
    close(f.area, mm2(4 * math.pi * 49.0))
    close(f.centroid, mm(1.0, 2.0, 3.0))
    close(f.axis_origin, mm(1.0, 2.0, 3.0))
    close(f.radius, 7.0 * MM)
    close(s.bodies[0].volume, mm3(4 / 3 * math.pi * 343.0))

    r1, r2, h = 4.0, 2.0, 6.0
    c = parts.make_model(parts.cone(r1, r2, h))
    f = c.face(one(parts.faces_where(c, surface_type="cone")))
    slant = math.hypot(h, r1 - r2)
    close(f.area, mm2(math.pi * (r1 + r2) * slant))
    close(f.centroid, mm(0.0, 0.0, h * (r1 + 2 * r2) / (3 * (r1 + r2))))
    close(f.axis_origin, mm(0.0, 0.0, h * r1 / (r1 - r2)))  # the apex
    close(f.axis_direction, (0.0, 0.0, -1.0))  # from the apex toward the face
    close(c.bodies[0].volume, mm3(math.pi * h / 3 * (r1 * r1 + r1 * r2 + r2 * r2)))

    R, r = 10.0, 2.0
    t = parts.make_model(parts.torus(R, r))
    f = t.faces[0]
    assert f.surface_type == "torus"
    close(f.area, mm2(4 * math.pi**2 * R * r))
    close(f.centroid, mm(0.0, 0.0, 0.0))
    close(f.radius, R * MM)
    close(f.axis_direction, (0.0, 0.0, 1.0))
    close(t.bodies[0].volume, mm3(2 * math.pi**2 * R * r * r))


def test_two_bodies_ids_names_and_owners():
    shape = parts.two_boxes()
    bodies, faces = gi.describe_shape(shape, MM, face_names={1: "a_first", 12: "b_last"}, body_names={1: "A", 2: "B"})
    assert [b.id for b in bodies] == [1, 2] and [b.name for b in bodies] == ["A", "B"]
    assert bodies[0].face_ids == list(range(1, 7)) and bodies[1].face_ids == list(range(7, 13))
    assert [f.body for f in faces] == [1] * 6 + [2] * 6
    assert faces[0].name == "a_first" and faces[11].name == "b_last" and faces[5].name is None
    close(bodies[0].volume, mm3(1000.0))
    close(bodies[1].volume, mm3(200.0))
    close(bodies[1].centroid, mm(25.0, 2.5, 2.0))
    close(gi.shape_bbox(shape, MM), mm(0.0, 0.0, 0.0, 30.0, 10.0, 10.0))


@pytest.mark.parametrize(
    "build",
    [lambda: parts.box(40.0, 20.0, 10.0), parts.plate_with_holes, parts.filleted_plate, parts.l_bracket,
     lambda: parts.cylinder(5.0, 20.0, (10.0, -5.0, 3.0)), lambda: parts.cylinder(2.0, 9.0, (1.0, 2.0, 3.0), axis=(1.0, 1.0, 1.0)),
     parts.split_hole_plate, parts.two_boxes],
    ids=["box", "plate", "fillet", "l_bracket", "cylinder", "oblique_cylinder", "split_hole", "two_boxes"],
)
def test_every_plane_normal_points_out_of_the_material(build):
    shape = build()
    faces = gi.faces_in_order(shape)
    solids = gi.solids_in_order(shape)
    _, infos = gi.describe_shape(shape, MM)
    checked = 0
    for occ_face, info in zip(faces, infos, strict=True):
        if info.surface_type != "plane":
            continue
        point, clearance = parts.interior_point(occ_face)
        eps = min(0.05, 0.25 * clearance)  # mm, well inside the face and the solid
        outside, inside = parts.side_states(solids[info.body - 1], point, info.normal, eps)
        assert outside == parts.STATE_OUT and inside == parts.STATE_IN, (info.id, info.normal)
        assert math.isclose(math.hypot(*info.normal), 1.0, rel_tol=1e-15)
        checked += 1
    assert checked >= 2


def test_holes_flagged_and_other_cylinders_not():
    model = parts.make_model(parts.plate_with_holes())
    holes = [f for f in model.faces if f.surface_type == "cylinder"]
    assert len(holes) == 3 and all(f.is_hole for f in holes)
    convex = parts.make_model(parts.filleted_plate())
    assert [f.is_hole for f in convex.faces if f.surface_type == "cylinder"] == [False]
    outer = parts.make_model(parts.cylinder(5.0, 20.0, (0.0, 0.0, 0.0)))
    assert [f.is_hole for f in outer.faces if f.surface_type == "cylinder"] == [False]


def test_concave_fillet_is_not_a_hole_unless_the_wrap_rule_is_off():
    shape = parts.l_bracket(r=2.0)
    _, faces = gi.describe_shape(shape, MM)
    fillet = [f for f in faces if f.surface_type == "cylinder"]
    assert len(fillet) == 1 and fillet[0].is_hole is False
    close(fillet[0].area, mm2(math.pi / 2 * 2.0 * 20.0))
    _, loose = gi.describe_shape(shape, MM, hole_min_wrap_deg=0.0)
    assert [f.is_hole for f in loose if f.surface_type == "cylinder"] == [True]  # material is outside it


def test_hole_split_into_two_half_faces_is_a_hole():
    model = parts.make_model(parts.split_hole_plate())
    halves = [f for f in model.faces if f.surface_type == "cylinder"]
    assert len(halves) == 2
    for f in halves:
        assert f.is_hole is True
        close(f.area, mm2(math.pi * 5.0 * 10.0))
        close(f.radius, 5.0 * MM)
    close(model.bodies[0].volume, mm3(40 * 40 * 10 - 25 * math.pi * 10))


def test_inside_out_solid_keeps_outward_normals(caplog):
    shape = parts.box(40.0, 20.0, 10.0).Reversed()
    with caplog.at_level(logging.WARNING, logger="fea.geometry.inspect"):
        bodies, faces = gi.describe_shape(shape, MM)
    assert "inside out" in caplog.text
    close(bodies[0].volume, mm3(8000.0))
    top = [f for f in faces if f.centroid[2] > 9.9 * MM]
    assert len(top) == 1 and top[0].normal == (0.0, 0.0, 1.0)


def test_freeform_faces_are_recognised_as_planes_and_cylinders():
    nurbs = BRepBuilderAPI_NurbsConvert(parts.plate_with_holes(), True).Shape()
    exp = parts.plate_expected()
    model = parts.make_model(nurbs)
    types = sorted(f.surface_type for f in model.faces)
    assert types == ["cylinder"] * 3 + ["plane"] * 7
    assert all(f.is_hole for f in model.faces if f.surface_type == "cylinder")
    radii = sorted(round(f.radius / MM, 9) for f in model.faces if f.surface_type == "cylinder")
    assert radii == [2.5, 3.0, 4.0]
    top = [f for f in model.faces if f.normal == (0.0, 0.0, 1.0) and f.centroid[2] > 9.9 * MM]
    assert len(top) == 1
    # NurbsConvert approximates the hole edges in parameter space: areas agree to about 1e-3 only.
    assert math.isclose(top[0].area, mm2(exp["top"][0]), rel_tol=5e-3)
    _, raw = gi.describe_shape(nurbs, MM, recognize_canonical=False)
    assert {f.surface_type for f in raw} == {"bspline"} and all(f.is_hole is None for f in raw)


def test_ids_survive_a_brep_round_trip(tmp_path: Path):
    shape = parts.plate_with_holes()
    path = tmp_path / "plate.brep"
    assert BRepTools.Write_s(shape, str(path))
    back = TopoDS_Shape()
    assert BRepTools.Read_s(back, str(path), BRep_Builder())
    _, a = gi.describe_shape(shape, MM)
    _, b = gi.describe_shape(back, MM)
    for fa, fb in zip(a, b, strict=True):
        assert gi.signature_mismatch(gi.face_signature(fa), gi.face_signature(fb), 0.1) < 1e-12
        assert fa.surface_type == fb.surface_type


def test_faces_in_order_matches_describe_ids():
    shape = parts.plate_with_holes()
    occ = gi.faces_in_order(shape)
    _, infos = gi.describe_shape(shape, MM)
    assert len(occ) == len(infos)
    for i, f in enumerate(occ, 1):
        _, sub = gi.describe_shape(f, MM)
        close(sub[0].area, infos[i - 1].area)
        close(sub[0].centroid, infos[i - 1].centroid)


def test_signature_and_mismatch():
    model = parts.make_model(parts.box(40.0, 20.0, 10.0))
    a = gi.face_signature(model.faces[0])
    assert len(a) == 10 and a[0] == model.faces[0].area
    assert gi.signature_mismatch(a, a, 0.04) == 0.0
    moved = (a[0], a[1] + 1e-6, *a[2:])
    close(gi.signature_mismatch(a, moved, 1e-3), 1e-3)
    with pytest.raises(InputError):
        gi.signature_mismatch(a, a[:5], 1.0)


def test_bad_input_raises():
    shape = parts.box(1.0, 1.0, 1.0)
    with pytest.raises(InputError, match="face names"):
        gi.describe_shape(shape, MM, face_names={7: "x"})
    with pytest.raises(InputError, match="unit_scale_to_m"):
        gi.describe_shape(shape, 0.0)
    with pytest.raises(GeometryError):
        gi.describe_shape(TopoDS_Shape(), MM)


@pytest.mark.parametrize("module", ["inspect.py", "select.py"])
def test_modules_do_not_import_ocp_at_import_time(module):
    """A Gmsh worker may import these modules; OCP and Gmsh must never share a process."""
    src = Path(gi.__file__).with_name(module)
    tree = ast.parse(src.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith(("OCP", "gmsh")), node.module
        if isinstance(node, ast.Import):
            assert not any(a.name.startswith(("OCP", "gmsh")) for a in node.names)


def test_face_shared_by_two_glued_bodies():
    """A general-fuse assembly shares the interface face: it belongs to the lower body id, in both face lists."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_BuilderAlgo
    from OCP.collections import List_TopoDS_Shape

    args = List_TopoDS_Shape()
    args.Append(parts.box(10.0, 10.0, 10.0))
    args.Append(parts.box(10.0, 10.0, 10.0, origin=(10.0, 0.0, 0.0)))
    alg = BRepAlgoAPI_BuilderAlgo()
    alg.SetArguments(args)
    alg.Build()
    assert alg.IsDone()
    bodies, faces = gi.describe_shape(alg.Shape(), MM)
    assert len(faces) == 11
    shared = [f for f in faces if f.surface_type == "plane" and math.isclose(f.centroid[0], 10 * MM)]
    assert len(shared) == 1 and shared[0].body == 1 and shared[0].normal == (1.0, 0.0, 0.0)
    assert all(shared[0].id in b.face_ids for b in bodies)
    close(bodies[1].volume, mm3(1000.0))
