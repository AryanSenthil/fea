"""Test shapes built with OpenCascade, in millimetres, with their exact volumes (no tests here)."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("OCP")

from OCP.BRep import BRep_Builder  # noqa: E402
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut  # noqa: E402
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon  # noqa: E402
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism  # noqa: E402
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec  # noqa: E402
from OCP.TopoDS import TopoDS_Compound  # noqa: E402

MM = 1e-3  # unit_scale_to_m of every shape here


def box(dx=40.0, dy=30.0, dz=20.0, origin=(0.0, 0.0, 0.0)):
    return BRepPrimAPI_MakeBox(gp_Pnt(*origin), dx, dy, dz).Shape()


def plate_with_hole(lx=100.0, ly=60.0, t=10.0, r=10.0):
    plate = BRepPrimAPI_MakeBox(lx, ly, t).Shape()
    tool = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(lx / 2, ly / 2, -1.0), gp_Dir(0, 0, 1)), r, t + 2.0).Shape()
    return BRepAlgoAPI_Cut(plate, tool).Shape()


def tube(ro=30.0, ri=20.0, h=40.0):
    outer = BRepPrimAPI_MakeCylinder(ro, h).Shape()
    inner = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -1.0), gp_Dir(0, 0, 1)), ri, h + 2.0).Shape()
    return BRepAlgoAPI_Cut(outer, inner).Shape()


L_PROFILE = [(0.0, 0.0), (60.0, 0.0), (60.0, 15.0), (15.0, 15.0), (15.0, 50.0), (0.0, 50.0)]


def l_shape(depth=20.0):
    poly = BRepBuilderAPI_MakePolygon()
    for x, y in L_PROFILE:
        poly.Add(gp_Pnt(x, y, 0.0))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, depth)).Shape()


def two_boxes(size=20.0, gap=20.0):
    builder = BRep_Builder()
    comp = TopoDS_Compound()
    builder.MakeCompound(comp)
    builder.Add(comp, box(size, size, size))
    builder.Add(comp, box(size, size, size, origin=(size + gap, 0.0, 0.0)))
    return comp


#: name -> (builder, exact volume in mm^3)
SHAPES = {
    "box": (box, 40.0 * 30.0 * 20.0),
    "plate_with_hole": (plate_with_hole, 100.0 * 60.0 * 10.0 - math.pi * 10.0**2 * 10.0),
    "tube": (tube, math.pi * (30.0**2 - 20.0**2) * 40.0),
    "l_shape": (l_shape, (60.0 * 15.0 + 15.0 * 35.0) * 20.0),
    "two_boxes": (two_boxes, 2 * 20.0**3),
}


def model_from_shape(shape, folder, name="part"):
    """A ``GeometryModel`` for a shape, written to ``folder/name.brep`` (what the geometry engine would record)."""
    from pathlib import Path

    from OCP.Bnd import Bnd_Box
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepTools import BRepTools
    from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap
    from OCP.GeomAbs import GeomAbs_SurfaceType
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS

    from fea.core.geometry import BodyInfo, FaceInfo, GateReport, GeometryModel

    path = Path(folder) / f"{name}.brep"
    assert BRepTools.Write_s(shape, str(path))

    def bbox(s):
        box = Bnd_Box()
        BRepBndLib.Add_s(s, box)
        return tuple(v * MM for v in (*box.CornerMin().Coord(), *box.CornerMax().Coord()))

    fmap, smap = ShapeMap(), ShapeMap()
    TopExp.MapShapes_s(shape, TopAbs_FACE, fmap)
    TopExp.MapShapes_s(shape, TopAbs_SOLID, smap)
    owner = {}
    bodies = []
    for sid in range(1, smap.Size() + 1):
        solid = smap.FindKey(sid)
        fm = ShapeMap()
        TopExp.MapShapes_s(solid, TopAbs_FACE, fm)
        ids = sorted(fmap.FindIndex(fm.FindKey(i)) for i in range(1, fm.Size() + 1))
        for i in ids:
            owner.setdefault(i, sid)
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(solid, props)
        c = props.CentreOfMass().Coord()
        bodies.append(BodyInfo(id=sid, volume=props.Mass() * MM**3, centroid=tuple(v * MM for v in c),
                               bbox=bbox(solid), face_ids=ids))
    faces = []
    for fid in range(1, fmap.Size() + 1):
        face = TopoDS.Face(fmap.FindKey(fid))
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        adaptor = BRepAdaptor_Surface(face)
        kind = adaptor.GetType()
        surface_type, radius = "other", None
        if kind == GeomAbs_SurfaceType.GeomAbs_Plane:
            surface_type = "plane"
        elif kind == GeomAbs_SurfaceType.GeomAbs_Cylinder:
            surface_type, radius = "cylinder", adaptor.Cylinder().Radius() * MM
        faces.append(FaceInfo(id=fid, body=owner.get(fid, 1), surface_type=surface_type, area=props.Mass() * MM**2,
                              centroid=tuple(v * MM for v in props.CentreOfMass().Coord()), bbox=bbox(face),
                              radius=radius))
    return GeometryModel(id=f"test-{name}", name=name, source_path=str(path), source_sha256="0" * 64,
                         length_unit="mm", unit_scale_to_m=MM, bodies=bodies, faces=faces,
                         gate=GateReport(passed=True, checks=[]), brep_path=str(path), bbox=bbox(shape))
