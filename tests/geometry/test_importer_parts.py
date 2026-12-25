"""Test shapes for the STEP import, gate and healing tests, built with OCP directly.

This file holds helpers only (no tests). Good parts and deliberately broken ones live here so the
importer, gate, heal and store tests share them without needing anybody else's engine.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from OCP.BRep import BRep_Builder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_Copy,
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Sewing,
    BRepBuilderAPI_Transform,
)
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeSphere,
)
from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.Interface import Interface_Static
from OCP.ShapeFix import ShapeFix_ShapeTolerance
from OCP.STEPCAFControl import STEPCAFControl_Controller, STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID, TopAbs_VERTEX
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape, TopoDS_Shell, TopoDS_Solid
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool

from fea.core.config import OCCT_STATIC_LOCK

BOX_FACE_NAMES = {1: "x_min", 2: "x_max", 3: "y_min", 4: "y_max", 5: "z_min", 6: "top face"}


# --------------------------------------------------------------------------- small helpers
def shape_map(shape: TopoDS_Shape, kind=TopAbs_FACE) -> ShapeMap:
    """Sub-shapes of one kind in ``TopExp.MapShapes_s`` order (the id order)."""
    m = ShapeMap()
    TopExp.MapShapes_s(shape, kind, m)
    return m


def faces_of(shape: TopoDS_Shape) -> list[TopoDS_Shape]:
    m = shape_map(shape)
    return [m.FindKey(i) for i in range(1, m.Extent() + 1)]


def compound(*shapes: TopoDS_Shape) -> TopoDS_Compound:
    builder, comp = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(comp)
    for s in shapes:
        builder.Add(comp, s)
    return comp


def translated(shape: TopoDS_Shape, dx: float, dy: float, dz: float) -> TopoDS_Shape:
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(dx, dy, dz))
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def _polygon_face(points: list[tuple[float, float, float]]) -> TopoDS_Shape:
    poly = BRepBuilderAPI_MakePolygon()
    for p in points:
        poly.Add(gp_Pnt(*p))
    poly.Close()
    return BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()


def _sew(faces: list[TopoDS_Shape], tolerance: float = 1e-6) -> TopoDS_Shape:
    sewing = BRepBuilderAPI_Sewing(tolerance)
    for f in faces:
        sewing.Add(f)
    sewing.Perform()
    return sewing.SewedShape()


def _first(shape: TopoDS_Shape, kind) -> TopoDS_Shape:
    return TopExp_Explorer(shape, kind).Current()


def solid_from_shell(shell: TopoDS_Shape) -> TopoDS_Solid:
    """Wrap a shell in a solid without checking that it is closed (CAD systems do write such solids)."""
    builder, solid = BRep_Builder(), TopoDS_Solid()
    builder.MakeSolid(solid)
    builder.Add(solid, shell)
    return solid


# --------------------------------------------------------------------------- good parts
def box(dx: float = 100.0, dy: float = 50.0, dz: float = 20.0) -> TopoDS_Shape:
    """A block with one corner at the origin; faces come out as x_min, x_max, y_min, y_max, z_min, z_max."""
    return BRepPrimAPI_MakeBox(dx, dy, dz).Shape()


def cylinder(radius: float = 10.0, height: float = 30.0) -> TopoDS_Shape:
    return BRepPrimAPI_MakeCylinder(radius, height).Shape()


def plate_with_hole(dx: float = 100.0, dy: float = 50.0, dz: float = 10.0, radius: float = 8.0) -> TopoDS_Shape:
    """A plate with one through hole at its centre (7 faces)."""
    tool = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(dx / 2, dy / 2, -1.0), gp_Dir(0, 0, 1)), radius, dz + 2.0).Shape()
    return BRepAlgoAPI_Cut(box(dx, dy, dz), tool).Shape()


def filleted_bracket(leg: float = 60.0, width: float = 40.0, thickness: float = 8.0, fillet: float = 6.0) -> TopoDS_Shape:
    """An L bracket with a filleted inside corner and one bolt hole in each leg."""
    profile = [(0, 0, 0), (leg, 0, 0), (leg, 0, thickness), (thickness, 0, thickness), (thickness, 0, leg), (0, 0, leg)]
    solid = BRepPrimAPI_MakePrism(_polygon_face(profile), gp_Vec(0, width, 0)).Shape()
    fil = BRepFilletAPI_MakeFillet(solid)
    edges = shape_map(solid, TopAbs_EDGE)
    for i in range(1, edges.Extent() + 1):  # the inside corner: the edge along y at x = z = thickness
        e = TopoDS.Edge(edges.FindKey(i))
        verts = [TopExp.FirstVertex_s(e), TopExp.LastVertex_s(e)]
        pts = [_vertex_xyz(v) for v in verts]
        if all(abs(p[0] - thickness) < 1e-9 and abs(p[2] - thickness) < 1e-9 for p in pts):
            fil.Add(fillet, e)
    solid = fil.Shape()
    hole1 = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(leg * 0.7, width / 2, -1.0), gp_Dir(0, 0, 1)), 4.0, thickness + 2.0).Shape()
    hole2 = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-1.0, width / 2, leg * 0.7), gp_Dir(1, 0, 0)), 4.0, thickness + 2.0).Shape()
    solid = BRepAlgoAPI_Cut(solid, hole1).Shape()
    return BRepAlgoAPI_Cut(solid, hole2).Shape()


def _vertex_xyz(vertex) -> tuple[float, float, float]:
    from OCP.BRep import BRep_Tool

    p = BRep_Tool.Pnt_s(vertex)
    return (p.X(), p.Y(), p.Z())


def perforated_plate(nx: int = 24, ny: int = 20, pitch: float = 10.0, radius: float = 3.0, thickness: float = 5.0) -> TopoDS_Shape:
    """A plate with nx x ny through holes: nx * ny + 6 faces (486 by default), built as one prism."""
    dx, dy = nx * pitch, ny * pitch
    outer = BRepBuilderAPI_MakePolygon()
    for p in ((0, 0, 0), (dx, 0, 0), (dx, dy, 0), (0, dy, 0)):
        outer.Add(gp_Pnt(*p))
    outer.Close()
    make_face = BRepBuilderAPI_MakeFace(outer.Wire(), True)
    for i in range(nx):
        for j in range(ny):
            circle = gp_Circ(gp_Ax2(gp_Pnt((i + 0.5) * pitch, (j + 0.5) * pitch, 0.0), gp_Dir(0, 0, 1)), radius)
            wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(circle).Edge()).Wire()
            make_face.Add(TopoDS.Wire(wire.Reversed()))
    return BRepPrimAPI_MakePrism(make_face.Face(), gp_Vec(0, 0, thickness)).Shape()


def stepped_shaft(big: float = 20.0, small: float = 10.0, length: float = 60.0, fillet: float = 3.0) -> TopoDS_Shape:
    """Two coaxial cylinders with a fillet at the shoulder: its small cylinder and fillet close on themselves."""
    lower = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), big, length).Shape()
    upper = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, length), gp_Dir(0, 0, 1)), small, length).Shape()
    solid = BRepAlgoAPI_Fuse(lower, upper).Shape()
    fil = BRepFilletAPI_MakeFillet(solid)
    edges = shape_map(solid, TopAbs_EDGE)
    for i in range(1, edges.Extent() + 1):  # the circle of the small radius at the shoulder
        e = TopoDS.Edge(edges.FindKey(i))
        props = GProp_GProps()
        BRepGProp.LinearProperties_s(e, props)
        c = props.CentreOfMass()
        if abs(props.Mass() - 2 * math.pi * small) < 1e-6 and abs(c.Z() - length) < 1e-6:
            fil.Add(fillet, e)
    return fil.Shape()


def stepped_shaft_volume(big: float = 20.0, small: float = 10.0, length: float = 60.0, fillet: float = 3.0) -> float:
    """Closed form: two cylinders plus the fillet ring (a square minus a quarter disc, revolved, by Pappus)."""
    ring_area = fillet**2 * (1.0 - math.pi / 4.0)
    centroid_offset = fillet * (10.0 - 3.0 * math.pi) / (12.0 - 3.0 * math.pi)
    ring = 2.0 * math.pi * (small + centroid_offset) * ring_area
    return math.pi * big**2 * length + math.pi * small**2 * length + ring


def quarter_plate_with_hole(size: float = 50.0, thickness: float = 5.0, radius: float = 10.0) -> TopoDS_Shape:
    """A quarter of a plate with a centre hole: the cut cylinder's seam can land on a boundary edge."""
    tool = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -1.0), gp_Dir(0, 0, 1)), radius, thickness + 2.0).Shape()
    return BRepAlgoAPI_Cut(box(size, size, thickness), tool).Shape()


def box_with_loose_face() -> TopoDS_Shape:
    """A block and, beside it, a face that belongs to no solid."""
    sheet = _polygon_face([(150, 0, 0), (200, 0, 0), (200, 50, 0), (150, 50, 0)])
    return compound(box(), sheet)


def non_manifold_solid() -> TopoDS_Shape:
    """Two blocks joined along one edge and declared one solid body."""
    return solid_from_shell(_first(non_manifold_shape(), TopAbs_SHELL))


def two_boxes(gap: float = 20.0) -> TopoDS_Shape:
    """Two separate blocks in one compound."""
    return compound(box(40, 40, 40), translated(box(40, 40, 40), 40 + gap, 0, 0))


# --------------------------------------------------------------------------- broken parts
def open_box(as_solid: bool = True) -> TopoDS_Shape:
    """A block with its top face removed, as a shell or as a 'solid' that is not closed."""
    faces = faces_of(box())[:5]
    shell = TopoDS_Shell()
    builder = BRep_Builder()
    builder.MakeShell(shell)
    for f in faces:
        builder.Add(shell, f)
    return solid_from_shell(shell) if as_solid else shell


def overlapping_boxes() -> TopoDS_Shape:
    """Two blocks that interpenetrate, in one compound."""
    return compound(box(40, 40, 40), translated(box(40, 40, 40), 20, 10, 5))


def touching_boxes() -> TopoDS_Shape:
    """Two blocks that share a face plane but no volume."""
    return compound(box(40, 40, 40), translated(box(40, 40, 40), 40, 0, 0))


def tiny_edge_part(step: float = 1e-6) -> TopoDS_Shape:
    """A block whose profile has one edge of length ``step`` (and so one face of that width)."""
    profile = [(0, 0, 0), (100, 0, 0), (100, 50, 0), (50, 50, 0), (50, 50 + step, 0), (0, 50 + step, 0)]
    return BRepPrimAPI_MakePrism(_polygon_face(profile), gp_Vec(0, 0, 20)).Shape()


def sliver_face_part(step: float = 2e-4) -> TopoDS_Shape:
    """Two stacked coaxial cylinders whose radii differ by ``step``: a ring face of that width, no short edge."""
    lower = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 10.0 + step, 5.0).Shape()
    upper = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 5.0), gp_Dir(0, 0, 1)), 10.0, 5.0).Shape()
    return BRepAlgoAPI_Fuse(lower, upper).Shape()


def self_intersecting_solid() -> TopoDS_Shape:
    """A closed block whose top is dented so deep that the dent pokes out through the bottom face."""
    a, apex = 10.0, (5.0, 5.0, -5.0)
    b = [(0, 0, 0), (a, 0, 0), (a, a, 0), (0, a, 0)]
    t = [(0, 0, a), (a, 0, a), (a, a, a), (0, a, a)]
    faces = [_polygon_face([b[0], b[3], b[2], b[1]])]
    for i in range(4):
        j = (i + 1) % 4
        faces.append(_polygon_face([b[i], b[j], t[j], t[i]]))
        faces.append(_polygon_face([t[i], t[j], apex]))
    shell = _first(_sew(faces), TopAbs_SHELL)
    return solid_from_shell(shell)


def non_manifold_shape() -> TopoDS_Shape:
    """Two blocks joined along one edge only, sewn into one shape: that edge has four faces."""
    faces = faces_of(box(10, 10, 10)) + faces_of(translated(box(10, 10, 10), 10, 10, 0))
    sewing = BRepBuilderAPI_Sewing(1e-6)
    sewing.SetNonManifoldMode(True)
    for f in faces:
        sewing.Add(f)
    sewing.Perform()
    return sewing.SewedShape()


def inverted_box() -> TopoDS_Shape:
    """A block turned inside out (its shell is reversed), so its volume is negative."""
    shell = _first(box(), TopAbs_SHELL)
    return solid_from_shell(shell.Reversed())


def gapped_box(gap: float = 1e-3) -> TopoDS_Shape:
    """The six faces of a block as separate faces, the top one lifted by ``gap``: nothing is sewn."""
    faces = [BRepBuilderAPI_MakeFace(TopoDS.Face(f)).Face() for f in faces_of(box())]
    separate = []
    for i, f in enumerate(faces):
        t = gp_Trsf()
        if i == 5:
            t.SetTranslation(gp_Vec(0, 0, gap))
        separate.append(BRepBuilderAPI_Transform(f, t, True).Shape())
    return compound(*separate)


# --------------------------------------------------------------------------- STEP writing
def write_step(
    shape: TopoDS_Shape,
    path: str | Path,
    *,
    unit: str = "MM",
    product_name: str = "part",
    face_names: dict[int, str] | None = None,
    body_names: dict[int, str] | None = None,
) -> Path:
    """Write ``shape`` to STEP through XCAF, with names on faces and solids (ids in MapShapes order).

    ``unit`` is an OpenCascade unit name ("MM", "INCH", "M", ...). The shape's numbers are taken as
    millimetres and converted, so a 100 mm block written with "INCH" holds 3.937 in the file.
    """
    path = Path(path)
    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("XmlXCAF"))
    app.InitDocument(doc)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    label = tool.AddShape(shape, False)
    TDataStd_Name.Set_s(label, TCollection_ExtendedString(product_name))
    for names, kind in ((face_names, TopAbs_FACE), (body_names, TopAbs_SOLID)):
        if not names:
            continue
        subs = shape_map(shape, kind)
        for index, name in names.items():
            sub = subs.FindKey(index)
            if sub.IsSame(shape):
                continue  # the shape itself carries the product name
            TDataStd_Name.Set_s(tool.AddSubShape(label, sub), TCollection_ExtendedString(name))

    with OCCT_STATIC_LOCK:  # the writer's settings are global to the process
        STEPCAFControl_Controller.Init_s()
        old_unit = Interface_Static.CVal_s("write.step.unit")
        old_names = Interface_Static.IVal_s("write.stepcaf.subshapes.name")
        try:
            assert Interface_Static.SetCVal_s("write.step.unit", unit)
            assert Interface_Static.SetIVal_s("write.stepcaf.subshapes.name", 1)
            writer = STEPCAFControl_Writer()
            writer.SetNameMode(True)
            assert writer.Transfer(doc, STEPControl_AsIs)
            writer.Write(str(path))
        finally:
            Interface_Static.SetCVal_s("write.step.unit", old_unit)
            Interface_Static.SetIVal_s("write.stepcaf.subshapes.name", old_names)
    assert path.is_file() and path.stat().st_size > 0
    return path


def edit_step(path: str | Path, out: str | Path, pattern: str, replacement: str, count: int = 1) -> Path:
    """Copy a STEP file with one regular-expression edit; fails if nothing changed."""
    text = Path(path).read_text()
    new_text, n = re.subn(pattern, replacement, text, count=count)
    assert n >= 1, f"pattern not found: {pattern}"
    Path(out).write_text(new_text)
    return Path(out)


def flip_face_in_step(path: str | Path, out: str | Path, face_name: str) -> Path:
    """Flip the same-sense flag of one named ADVANCED_FACE, which turns that face inside out."""
    text = Path(path).read_text()
    m = re.search(rf"ADVANCED_FACE\('{re.escape(face_name)}',\(#\d+(?:,#\d+)*\),#\d+,\.([TF])\.\)", text)
    assert m, f"face {face_name} not found"
    flipped = "F" if m.group(1) == "T" else "T"
    start, end = m.span(1)
    Path(out).write_text(text[:start] + flipped + text[end:])
    return Path(out)


def flip_bound_in_step(path: str | Path, out: str | Path, face_name: str) -> Path:
    """Flip the direction flag of the first boundary loop of one named face (the loop then runs the wrong way)."""
    text = Path(path).read_text()
    face = re.search(rf"ADVANCED_FACE\('{re.escape(face_name)}',\(#(\d+)", text)
    assert face, f"face {face_name} not found"
    bound = re.search(rf"#{face.group(1)} = FACE_(?:OUTER_)?BOUND\('[^']*',#\d+,\.([TF])\.\)", text)
    assert bound, f"boundary of face {face_name} not found"
    start, end = bound.span(1)
    Path(out).write_text(text[:start] + ("F" if bound.group(1) == "T" else "T") + text[end:])
    return Path(out)


def flip_edge_in_step(path: str | Path, out: str | Path, index: int) -> Path:
    """Flip the direction flag of one EDGE_CURVE, counted from 0 in the order of the file."""
    text = Path(path).read_text()
    flag = list(re.finditer(r"= EDGE_CURVE\([^;]*?\.([TF])\.\);", text, re.S))[index]
    start, end = flag.span(1)
    Path(out).write_text(text[:start] + ("F" if flag.group(1) == "T" else "T") + text[end:])
    return Path(out)


def set_step_uncertainty(path: str | Path, out: str | Path, value: float) -> Path:
    """Rewrite the length uncertainty the file declares (OpenCascade 8 does not copy it onto the shape)."""
    return edit_step(
        path, out, r"UNCERTAINTY_MEASURE_WITH_UNIT\(\s*LENGTH_MEASURE\([^)]*\)", f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE({value:.6E})"
    )


def with_tolerance(shape: TopoDS_Shape, tolerance: float) -> TopoDS_Shape:
    """A copy of a shape whose vertices carry the given tolerance (in shape units)."""
    copy = BRepBuilderAPI_Copy(shape).Shape()
    ShapeFix_ShapeTolerance().SetTolerance(copy, tolerance, TopAbs_VERTEX)
    return copy


def eighth_ball(radius: float = 50.0) -> TopoDS_Shape:
    """One octant of a ball. With its third edge flag flipped in the STEP file, healing gives five eighths of the ball."""
    axis = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    return BRepPrimAPI_MakeSphere(axis, radius, 0.0, math.pi / 2, math.pi / 2).Shape()


def sphere_volume(radius: float) -> float:
    return 4.0 / 3.0 * math.pi * radius**3
