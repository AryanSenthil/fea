"""Test parts built directly with OCP, in millimetres, with their closed-form facts. No tests live here.

``test_inspect.py`` and ``test_select.py`` import these helpers (pytest puts this folder on ``sys.path``).
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import pytest

pytest.importorskip("OCP")

from OCP.BRep import BRep_Builder  # noqa: E402
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface  # noqa: E402
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut  # noqa: E402
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeVertex  # noqa: E402
from OCP.BRepClass import BRepClass_FaceClassifier  # noqa: E402
from OCP.BRepClass3d import BRepClass3d_SolidClassifier  # noqa: E402
from OCP.BRepExtrema import BRepExtrema_DistShapeShape  # noqa: E402
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet  # noqa: E402
from OCP.BRepPrimAPI import (  # noqa: E402
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCP.BRepTools import BRepTools  # noqa: E402
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Pnt2d, gp_Vec  # noqa: E402
from OCP.TopAbs import TopAbs_EDGE, TopAbs_IN, TopAbs_OUT  # noqa: E402
from OCP.TopExp import TopExp_Explorer  # noqa: E402
from OCP.TopoDS import TopoDS, TopoDS_Compound  # noqa: E402

from fea.core.geometry import GateReport, GeometryModel  # noqa: E402
from fea.geometry.inspect import describe_shape, shape_bbox  # noqa: E402

MM = 1e-3
_ids = itertools.count(1)


# ----------------------------------------------------------------- builders
def box(dx: float, dy: float, dz: float, origin=(0.0, 0.0, 0.0)):
    return BRepPrimAPI_MakeBox(gp_Pnt(*origin), dx, dy, dz).Shape()


def cylinder(r: float, h: float, base, axis=(0.0, 0.0, 1.0), angle: float | None = None, xdir=None):
    ax = gp_Ax2(gp_Pnt(*base), gp_Dir(*axis), gp_Dir(*xdir)) if xdir else gp_Ax2(gp_Pnt(*base), gp_Dir(*axis))
    mk = BRepPrimAPI_MakeCylinder(ax, r, h) if angle is None else BRepPrimAPI_MakeCylinder(ax, r, h, angle)
    return mk.Shape()


def cut(shape, *tools):
    for tool in tools:
        op = BRepAlgoAPI_Cut(shape, tool)
        op.Build()
        assert op.IsDone()
        shape = op.Shape()
    return shape


def compound(*shapes):
    builder, comp = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(comp)
    for s in shapes:
        builder.Add(comp, s)
    return comp


#: The default plate: 60 x 40 x T, through holes (x, y, r) and a flat-bottomed blind hole (x, y, r, depth).
PLATE = {"L": 60.0, "W": 40.0, "T": 10.0, "holes": ((15.0, 20.0, 3.0), (45.0, 20.0, 4.0)), "blind": (30.0, 30.0, 2.5, 6.0)}


def plate_with_holes(L=60.0, W=40.0, T=10.0, holes=PLATE["holes"], blind=PLATE["blind"], order=None):
    """A box with through holes and a blind hole, cut in ``order`` (indices into holes + [blind])."""
    tools = [cylinder(r, T + 2.0, (x, y, -1.0)) for x, y, r in holes]
    if blind is not None:
        bx, by, br, depth = blind
        tools.append(cylinder(br, depth + 1.0, (bx, by, T - depth)))
    order = range(len(tools)) if order is None else order
    return cut(box(L, W, T), *(tools[i] for i in order))


def plate_expected(L=60.0, W=40.0, T=10.0, holes=PLATE["holes"], blind=PLATE["blind"]) -> dict:
    """Closed-form areas, centroids and volume of ``plate_with_holes`` (mm)."""
    disks = [(math.pi * r * r, x, y) for x, y, r in holes]
    bdisk = [(math.pi * blind[2] ** 2, blind[0], blind[1])] if blind else []

    def face(cut_disks):
        a = L * W - sum(d[0] for d in cut_disks)
        cx = (L * W * L / 2 - sum(d[0] * d[1] for d in cut_disks)) / a
        cy = (L * W * W / 2 - sum(d[0] * d[2] for d in cut_disks)) / a
        return a, cx, cy

    parts = [(L * W * T, (L / 2, W / 2, T / 2))]
    parts += [(-math.pi * r * r * T, (x, y, T / 2)) for x, y, r in holes]
    if blind:
        bx, by, br, depth = blind
        parts.append((-math.pi * br * br * depth, (bx, by, T - depth / 2)))
    volume = sum(v for v, _ in parts)
    centroid = tuple(sum(v * c[k] for v, c in parts) / volume for k in range(3))
    return {"top": face(disks + bdisk), "bottom": face(disks), "volume": volume, "centroid": centroid}


def filleted_plate(L=50.0, W=30.0, T=8.0, r=3.0):
    """A box with its top edge along x at y = W rounded with radius r (a convex fillet)."""
    b = box(L, W, T)
    mk = BRepFilletAPI_MakeFillet(b)
    mk.Add(r, edge_with_midpoint(b, (L / 2, W, T)))
    mk.Build()
    assert mk.IsDone()
    return mk.Shape()


def l_bracket(r=2.0):
    """An L profile (x-z plane) extruded 20 mm along y, its inside corner rounded with radius r (concave)."""
    pts = [(0, 0, 0), (40, 0, 0), (40, 0, 6), (6, 0, 6), (6, 0, 30), (0, 0, 30)]
    poly = BRepBuilderAPI_MakePolygon()
    for p in pts:
        poly.Add(gp_Pnt(*map(float, p)))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    solid = BRepPrimAPI_MakePrism(face, gp_Vec(0.0, 20.0, 0.0)).Shape()
    mk = BRepFilletAPI_MakeFillet(solid)
    mk.Add(r, edge_with_midpoint(solid, (6.0, 10.0, 6.0)))
    mk.Build()
    assert mk.IsDone()
    return mk.Shape()


def split_hole_plate():
    """A 40 x 40 x 10 plate whose r = 5 hole at (20, 20) is made of two half-cylinder faces."""
    half_a = cylinder(5.0, 12.0, (20.0, 20.0, -1.0), angle=math.pi, xdir=(1.0, 0.0, 0.0))
    half_b = cylinder(5.0, 12.0, (20.0, 20.0, -1.0), angle=math.pi, xdir=(-1.0, 0.0, 0.0))
    return cut(box(40.0, 40.0, 10.0), half_a, half_b)


def two_boxes():
    return compound(box(10.0, 10.0, 10.0), box(10.0, 5.0, 4.0, origin=(20.0, 0.0, 0.0)))


def sphere(r=7.0, centre=(1.0, 2.0, 3.0)):
    return BRepPrimAPI_MakeSphere(gp_Pnt(*centre), r).Shape()


def cone(r1=4.0, r2=2.0, h=6.0):
    return BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), r1, r2, h).Shape()


def torus(R=10.0, r=2.0):
    return BRepPrimAPI_MakeTorus(gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), R, r).Shape()


def edge_with_midpoint(shape, point, tol=1e-6):
    exp = TopExp_Explorer(shape, TopAbs_EDGE)
    while exp.More():
        edge = TopoDS.Edge(exp.Current())
        c = BRepAdaptor_Curve(edge)
        p = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
        if p.Distance(gp_Pnt(*point)) < tol:
            return edge
        exp.Next()
    raise AssertionError(f"no edge has its midpoint at {point}")


# ----------------------------------------------------------------- models
def make_model(shape, *, scale=MM, face_names=None, body_names=None, brep_dir: Path | None = None,
               name="part", length_unit="mm") -> GeometryModel:
    """A GeometryModel for a shape; with ``brep_dir`` the shape is written there as the cached .brep."""
    n = next(_ids)
    bodies, faces = describe_shape(shape, scale, face_names, body_names)
    if brep_dir is not None:
        path = Path(brep_dir) / f"{name}-{n}.brep"
        assert BRepTools.Write_s(shape, str(path))
    else:
        path = Path("does-not-exist") / f"{name}-{n}.brep"
    return GeometryModel(
        id=f"test-{name}-{n}", name=name, source_path=f"{name}.step", source_sha256=f"{n:064d}",
        length_unit=length_unit, unit_scale_to_m=scale, bodies=bodies, faces=faces,
        gate=GateReport(passed=True, checks=[]), brep_path=str(path), bbox=shape_bbox(shape, scale),
    )


def faces_where(model: GeometryModel, **conds) -> list[int]:
    """Ids of faces whose attributes equal the given values (floats compared to 1e-9 relative)."""
    out = []
    for f in model.faces:
        ok = True
        for key, want in conds.items():
            got = getattr(f, key)
            if isinstance(want, tuple):
                ok &= got is not None and all(math.isclose(g, w, rel_tol=1e-9, abs_tol=1e-12) for g, w in zip(got, want, strict=True))
            elif isinstance(want, float):
                ok &= got is not None and math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-12)
            else:
                ok &= got == want
        if ok:
            out.append(f.id)
    return out


# ----------------------------------------------------------------- independent checks
def interior_point(face):
    """A point inside a face, as far from its edges as a 9 x 9 parameter sample finds (shape units)."""
    umin, umax, vmin, vmax = BRepTools.UVBounds_s(face)
    surf = BRepAdaptor_Surface(face, True)
    edges = compound(*_edges(face))
    best = None
    for i in range(9):
        for j in range(9):
            u, v = umin + (umax - umin) * (i + 0.5) / 9, vmin + (vmax - vmin) * (j + 0.5) / 9
            if BRepClass_FaceClassifier(face, gp_Pnt2d(u, v), 1e-9).State() != TopAbs_IN:
                continue
            p = surf.Value(u, v)
            d = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(p).Vertex(), edges).Value()
            if best is None or d > best[0]:
                best = (d, p)
    assert best is not None, "no interior sample found"
    return best[1], best[0]


def _edges(face):
    out, exp = [], TopExp_Explorer(face, TopAbs_EDGE)
    while exp.More():
        out.append(exp.Current())
        exp.Next()
    return out


def side_states(solid, point, normal, eps):
    """Classifier states just outside and just inside a face point along its claimed outward normal."""
    out_p = gp_Pnt(point.X() + eps * normal[0], point.Y() + eps * normal[1], point.Z() + eps * normal[2])
    in_p = gp_Pnt(point.X() - eps * normal[0], point.Y() - eps * normal[1], point.Z() - eps * normal[2])
    return BRepClass3d_SolidClassifier(solid, out_p, 1e-9).State(), BRepClass3d_SolidClassifier(solid, in_p, 1e-9).State()


STATE_IN, STATE_OUT = TopAbs_IN, TopAbs_OUT
