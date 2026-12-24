"""Small OpenCascade helpers for building and measuring the test parts (OCP only, lengths in model units)."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence

from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_BuilderAlgo, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Transform,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as _ShapeMap
from OCP.collections import List_TopoDS_Shape
from OCP.GC import GC_MakeArcOfCircle
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.GeomAbs import GeomAbs_CurveType, GeomAbs_SurfaceType
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopAbs import (
    TopAbs_COMPOUND,
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_REVERSED,
    TopAbs_ShapeEnum,
    TopAbs_SHELL,
    TopAbs_SOLID,
)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Edge, TopoDS_Face, TopoDS_Iterator, TopoDS_Shape

from fea.core.errors import GeometryError

Vec3 = tuple[float, float, float]
PROPS_EPS = 1e-12  # relative accuracy asked of OCCT's adaptive integration for areas and volumes

_SURFACE_TYPES = {
    GeomAbs_SurfaceType.GeomAbs_Plane: "plane",
    GeomAbs_SurfaceType.GeomAbs_Cylinder: "cylinder",
    GeomAbs_SurfaceType.GeomAbs_Cone: "cone",
    GeomAbs_SurfaceType.GeomAbs_Sphere: "sphere",
    GeomAbs_SurfaceType.GeomAbs_Torus: "torus",
    GeomAbs_SurfaceType.GeomAbs_BSplineSurface: "bspline",
}


# ------------------------------------------------------------------ topology access
def sub_shapes(shape: TopoDS_Shape, kind: TopAbs_ShapeEnum) -> list[TopoDS_Shape]:
    """Unique sub-shapes of one type, in OCCT's deterministic map order."""
    m = _ShapeMap()

    TopExp.MapShapes_s(shape, kind, m)
    return [m.FindKey(i) for i in range(1, m.Extent() + 1)]


def faces(shape: TopoDS_Shape) -> list[TopoDS_Face]:
    """Unique faces of a shape."""
    return [TopoDS.Face(s) for s in sub_shapes(shape, TopAbs_FACE)]


def edges(shape: TopoDS_Shape) -> list[TopoDS_Edge]:
    """Unique edges of a shape."""
    return [TopoDS.Edge(s) for s in sub_shapes(shape, TopAbs_EDGE)]


def solids(shape: TopoDS_Shape) -> list[TopoDS_Shape]:
    """Unique solids of a shape."""
    return [TopoDS.Solid(s) for s in sub_shapes(shape, TopAbs_SOLID)]


def shells(shape: TopoDS_Shape) -> list[TopoDS_Shape]:
    """Unique shells of a shape."""
    return [TopoDS.Shell(s) for s in sub_shapes(shape, TopAbs_SHELL)]


def compound(shapes: Iterable[TopoDS_Shape]) -> TopoDS_Compound:
    """A flat compound of the given shapes."""
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    for s in shapes:
        builder.Add(comp, s)
    return comp


# ------------------------------------------------------------------ measurements
def volume(shape: TopoDS_Shape) -> float:
    """Volume of all solids in the shape (model units cubed)."""
    total = 0.0
    for solid in solids(shape):
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(solid, props, PROPS_EPS)
        total += props.Mass()
    return total


def volume_centroid(shape: TopoDS_Shape) -> Vec3:
    """Volume centroid of a solid."""
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props, PROPS_EPS)
    c = props.CentreOfMass()
    return (c.X(), c.Y(), c.Z())


def area_and_centroid(face: TopoDS_Shape) -> tuple[float, Vec3]:
    """Area and area centroid of a face (or the sum over a shape's faces)."""
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props, PROPS_EPS)
    c = props.CentreOfMass()
    return props.Mass(), (c.X(), c.Y(), c.Z())


def edge_length(edge: TopoDS_Edge) -> float:
    """Arc length of an edge."""
    return GCPnts_AbscissaPoint.Length_s(BRepAdaptor_Curve(edge))


def perimeter(face: TopoDS_Face) -> float:
    """Total length of a face's boundary edges."""
    props = GProp_GProps()
    BRepGProp.LinearProperties_s(face, props)
    return props.Mass()


def bbox(shape: TopoDS_Shape) -> tuple[float, float, float, float, float, float]:
    """Tight bounding box from the exact geometry (no tolerance enlargement)."""
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    lo, hi = box.CornerMin(), box.CornerMax()
    return (lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z())


def surface_type(face: TopoDS_Face) -> str:
    """Surface kind of a face: plane, cylinder, cone, sphere, torus, bspline or other."""
    return _SURFACE_TYPES.get(BRepAdaptor_Surface(face).GetType(), "other")


def plane_normal(face: TopoDS_Face) -> Vec3 | None:
    """Outward unit normal of a planar face (orientation applied), else None."""
    surf = BRepAdaptor_Surface(face)
    if surf.GetType() != GeomAbs_SurfaceType.GeomAbs_Plane:
        return None
    d = surf.Plane().Axis().Direction()
    n = (d.X(), d.Y(), d.Z())
    if face.Orientation() == TopAbs_REVERSED:
        n = (-n[0], -n[1], -n[2])
    return n


def cylinder_axis_radius(face: TopoDS_Face) -> tuple[Vec3, Vec3, float] | None:
    """(axis point, axis direction, radius) of a cylindrical face, else None."""
    surf = BRepAdaptor_Surface(face)
    if surf.GetType() != GeomAbs_SurfaceType.GeomAbs_Cylinder:
        return None
    cyl = surf.Cylinder()
    loc, d = cyl.Location(), cyl.Axis().Direction()
    return (loc.X(), loc.Y(), loc.Z()), (d.X(), d.Y(), d.Z()), cyl.Radius()


def is_valid(shape: TopoDS_Shape) -> bool:
    """OCCT's BRepCheck_Analyzer verdict."""
    return bool(BRepCheck_Analyzer(shape).IsValid())


def edge_face_counts(shape: TopoDS_Shape) -> list[tuple[TopoDS_Edge, int]]:
    """For each edge, how many times face boundaries use it (a seam counts twice for its one face)."""
    index = _ShapeMap()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, index)
    uses = [0] * (index.Extent() + 1)
    for face in faces(shape):
        exp = TopExp_Explorer(face, TopAbs_EDGE)  # visits every occurrence in the face's wires
        while exp.More():
            uses[index.FindIndex(exp.Current())] += 1
            exp.Next()
    out = []
    for i in range(1, index.Extent() + 1):
        edge = TopoDS.Edge(index.FindKey(i))
        if not BRep_Tool.Degenerated_s(edge):
            out.append((edge, uses[i]))
    return out


def free_edges(shape: TopoDS_Shape) -> list[TopoDS_Edge]:
    """Edges bounded by a single face side: holes in the skin."""
    return [e for e, n in edge_face_counts(shape) if n == 1]


def non_manifold_edges(shape: TopoDS_Shape) -> list[TopoDS_Edge]:
    """Edges shared by more than two face sides."""
    return [e for e, n in edge_face_counts(shape) if n > 2]


def faces_outside_solids(shape: TopoDS_Shape) -> list[TopoDS_Face]:
    """Faces that do not belong to any solid of the shape."""
    inside = _ShapeMap()

    for solid in solids(shape):
        TopExp.MapShapes_s(solid, TopAbs_FACE, inside)
    return [f for f in faces(shape) if not inside.Contains(f)]


# ------------------------------------------------------------------ construction
def box(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float) -> TopoDS_Shape:
    """Axis-aligned box between two corners."""
    return BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), gp_Pnt(x1, y1, z1)).Shape()


def cylinder(
    base: Vec3, axis: Vec3, radius: float, height: float, angle: float = 2 * math.pi, xdir: Vec3 | None = None
) -> TopoDS_Shape:
    """Solid cylinder (or sector of ``angle`` radians starting at ``xdir``) on an axis."""
    if xdir is None:
        ax = gp_Ax2(gp_Pnt(*base), gp_Dir(*axis))
    else:
        ax = gp_Ax2(gp_Pnt(*base), gp_Dir(*axis), gp_Dir(*xdir))
    return BRepPrimAPI_MakeCylinder(ax, radius, height, angle).Shape()


Segment = tuple  # ("line", p0, p1) or ("arc", p0, pmid, p1), points as Vec3


def face_from_segments(segments: Sequence[Segment]) -> TopoDS_Face:
    """A planar face bounded by a closed chain of line and three-point arc segments."""
    wire = BRepBuilderAPI_MakeWire()
    for seg in segments:
        if seg[0] == "line":
            edge = BRepBuilderAPI_MakeEdge(gp_Pnt(*seg[1]), gp_Pnt(*seg[2])).Edge()
        elif seg[0] == "arc":
            arc = GC_MakeArcOfCircle(gp_Pnt(*seg[1]), gp_Pnt(*seg[2]), gp_Pnt(*seg[3])).Value()
            edge = BRepBuilderAPI_MakeEdge(arc).Edge()
        else:
            raise ValueError(f"unknown segment kind {seg[0]!r}")
        wire.Add(edge)
    if not wire.IsDone():
        raise GeometryError("profile segments do not form a connected wire", code="fixture_build_failed")
    maker = BRepBuilderAPI_MakeFace(wire.Wire(), True)
    if not maker.IsDone():
        raise GeometryError("profile wire is not planar", code="fixture_build_failed")
    return maker.Face()


def polygon_face(points: Sequence[Vec3]) -> TopoDS_Face:
    """A planar face bounded by a closed polygon (no validity check: broken parts use this too)."""
    poly = BRepBuilderAPI_MakePolygon()
    for p in points:
        poly.Add(gp_Pnt(*p))
    poly.Close()
    return BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()


def prism(face: TopoDS_Shape, vector: Vec3) -> TopoDS_Shape:
    """Linear extrusion of a face (or other shape) along a vector."""
    return BRepPrimAPI_MakePrism(face, gp_Vec(*vector)).Shape()


def _shape_list(shapes: Iterable[TopoDS_Shape]) -> List_TopoDS_Shape:
    lst = List_TopoDS_Shape()
    for s in shapes:
        lst.Append(s)
    return lst


def _boolean(op, base: TopoDS_Shape, tools: Sequence[TopoDS_Shape], what: str) -> TopoDS_Shape:
    algo = op()
    algo.SetArguments(_shape_list([base]))
    algo.SetTools(_shape_list(tools))
    algo.SetRunParallel(False)
    algo.Build()
    if not algo.IsDone() or algo.Shape().IsNull():
        raise GeometryError(f"boolean {what} failed while building a fixture", code="fixture_build_failed")
    return unwrap(algo.Shape())


def unwrap(shape: TopoDS_Shape) -> TopoDS_Shape:
    """The single child of a compound that holds exactly one shape; otherwise the shape itself."""
    if shape.ShapeType() != TopAbs_COMPOUND:
        return shape
    it = TopoDS_Iterator(shape)
    children = []
    while it.More():
        children.append(it.Value())
        it.Next()
    return children[0] if len(children) == 1 else shape


def unify(shape: TopoDS_Shape) -> TopoDS_Shape:
    """Merge coplanar neighbour faces and collinear edges, as a CAD system would after a boolean."""
    algo = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
    algo.Build()
    return unwrap(algo.Shape())


def cut(base: TopoDS_Shape, *tools: TopoDS_Shape, clean: bool = True) -> TopoDS_Shape:
    """Boolean difference, then face/edge unification."""
    out = _boolean(BRepAlgoAPI_Cut, base, tools, "cut")
    return unify(out) if clean else out


def fuse(base: TopoDS_Shape, *tools: TopoDS_Shape, clean: bool = True) -> TopoDS_Shape:
    """Boolean union, then face/edge unification."""
    out = _boolean(BRepAlgoAPI_Fuse, base, tools, "fuse")
    return unify(out) if clean else out


def general_fuse(shapes: Sequence[TopoDS_Shape]) -> TopoDS_Shape:
    """OCCT's general fuse: splits all arguments against each other and shares common parts."""
    algo = BRepAlgoAPI_BuilderAlgo()
    algo.SetArguments(_shape_list(shapes))
    algo.SetRunParallel(False)
    algo.Build()
    if not algo.IsDone() or algo.Shape().IsNull():
        raise GeometryError("general fuse failed while building a fixture", code="fixture_build_failed")
    return algo.Shape()


def fillet(shape: TopoDS_Shape, radius: float, edge_list: Sequence[TopoDS_Edge]) -> TopoDS_Shape:
    """Constant-radius fillet on the given edges."""
    maker = BRepFilletAPI_MakeFillet(shape)
    for e in edge_list:
        maker.Add(radius, e)
    maker.Build()
    if not maker.IsDone():
        raise GeometryError("fillet failed while building a fixture", code="fixture_build_failed")
    return maker.Shape()


def scaled(shape: TopoDS_Shape, factor: float) -> TopoDS_Shape:
    """Uniform scale about the origin, baked into the geometry."""
    trsf = gp_Trsf()
    trsf.SetScale(gp_Pnt(0, 0, 0), factor)
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


# ------------------------------------------------------------------ selection by geometry
def _close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def select(shape: TopoDS_Shape, pred: Callable[[TopoDS_Face], bool]) -> list[TopoDS_Face]:
    """Faces of ``shape`` that satisfy ``pred``."""
    return [f for f in faces(shape) if pred(f)]


def planes(
    shape: TopoDS_Shape,
    normal: Vec3,
    offset: float | None = None,
    tol: float = 1e-6,
    where: Callable[[Vec3], bool] | None = None,
) -> list[TopoDS_Face]:
    """Planar faces with this outward normal, optionally at ``offset`` along it and whose centroid passes ``where``."""

    def pred(f: TopoDS_Face) -> bool:
        n = plane_normal(f)
        if n is None or _dot(n, normal) < 1 - 1e-9:
            return False
        _, c = area_and_centroid(f)
        if offset is not None and not _close(_dot(c, normal), offset, tol):
            return False
        return where is None or where(c)

    return select(shape, pred)


def cylinders(
    shape: TopoDS_Shape, radius: float, tol: float = 1e-6, where: Callable[[Vec3, Vec3], bool] | None = None
) -> list[TopoDS_Face]:
    """Cylindrical faces of this radius; ``where(axis_point, axis_dir)`` filters further."""

    def pred(f: TopoDS_Face) -> bool:
        info = cylinder_axis_radius(f)
        if info is None or not _close(info[2], radius, tol):
            return False
        return where is None or where(info[0], info[1])

    return select(shape, pred)


def of_type(shape: TopoDS_Shape, kind: str) -> list[TopoDS_Face]:
    """Faces of one surface type."""
    return select(shape, lambda f: surface_type(f) == kind)


def one(found: list[TopoDS_Face], what: str) -> TopoDS_Face:
    """The single face of a selection; a fixture bug if there are zero or several."""
    if len(found) != 1:
        raise GeometryError(
            f"fixture face '{what}' matched {len(found)} faces, expected 1", code="fixture_build_failed"
        )
    return found[0]


def at_least_one(found: list[TopoDS_Face], what: str) -> list[TopoDS_Face]:
    """A non-empty selection; a fixture bug otherwise."""
    if not found:
        raise GeometryError(f"fixture face group '{what}' matched no faces", code="fixture_build_failed")
    return found


def circle_edges(
    shape: TopoDS_Shape, radius: float, tol: float = 1e-6, where: Callable[[Vec3], bool] | None = None
) -> list[TopoDS_Edge]:
    """Circular edges of this radius; ``where(centre)`` filters further."""
    out = []
    for e in edges(shape):
        curve = BRepAdaptor_Curve(e)
        if curve.GetType() != GeomAbs_CurveType.GeomAbs_Circle:
            continue
        circ = curve.Circle()
        c = circ.Location()
        if _close(circ.Radius(), radius, tol) and (where is None or where((c.X(), c.Y(), c.Z()))):
            out.append(e)
    return out
