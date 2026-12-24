"""Test parts for the Gmsh mesher, built with OCP in the test process (millimetres). No tests live here.

The Gmsh tests import these helpers and fixtures. Gmsh itself only ever runs in the worker process.
"""

from __future__ import annotations

import atexit
import functools
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("OCP")

from OCP.Bnd import Bnd_Box  # noqa: E402
from OCP.BOPAlgo import BOPAlgo_Builder  # noqa: E402
from OCP.BRep import BRep_Builder, BRep_Tool  # noqa: E402
from OCP.BRepAdaptor import BRepAdaptor_Surface  # noqa: E402
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse  # noqa: E402
from OCP.BRepBndLib import BRepBndLib  # noqa: E402
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet  # noqa: E402
from OCP.BRepGProp import BRepGProp  # noqa: E402
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder  # noqa: E402
from OCP.BRepTools import BRepTools  # noqa: E402
from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher  # noqa: E402
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_Torus  # noqa: E402
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt  # noqa: E402
from OCP.GProp import GProp_GProps  # noqa: E402
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain  # noqa: E402
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID, TopAbs_VERTEX  # noqa: E402
from OCP.TopExp import TopExp, TopExp_Explorer  # noqa: E402
from OCP.TopoDS import TopoDS, TopoDS_Compound  # noqa: E402

from fea.core.geometry import BodyInfo, FaceInfo, GateReport, GeometryModel  # noqa: E402
from fea.core.mesh import TET_FACES, Mesh  # noqa: E402
from fea.fem.elemgeom import tet_geometry, tri_geometry  # noqa: E402
from fea.fem.shape import tet_rule_degree, tri_rule_degree  # noqa: E402

MM = 1e-3
TET_FACE_CORNERS = TET_FACES[:, :3]  # corner nodes of the four faces of a tetrahedron

# ------------------------------------------------------------------ dimensions (mm)
BOX = (100.0, 60.0, 10.0)
HOLE_CENTRE = (50.0, 30.0)
HOLE_RADIUS = 12.0
TUBE_INNER, TUBE_OUTER, TUBE_HEIGHT = 20.0, 30.0, 40.0
L_LEG, L_THICK, L_DEPTH, L_FILLET = 60.0, 15.0, 20.0, 8.0
CUBE = 20.0


# ----------------------------------------------------------------------- shapes
def box_shape(dx: float = BOX[0], dy: float = BOX[1], dz: float = BOX[2], origin=(0.0, 0.0, 0.0)):
    return BRepPrimAPI_MakeBox(gp_Pnt(*origin), dx, dy, dz).Shape()


def _cut(base, tool):
    op = BRepAlgoAPI_Cut(base, tool)
    op.Build()
    assert op.IsDone()
    return op.Shape()


def plate_with_hole():
    """The box with a through hole of radius 12 at its centre."""
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*HOLE_CENTRE, -1.0), gp_Dir(0, 0, 1)), HOLE_RADIUS, BOX[2] + 2.0).Shape()
    return _cut(box_shape(), hole)


def tube_shape(inner: float, outer: float = TUBE_OUTER, height: float = TUBE_HEIGHT):
    """A tube along z with the given inner and outer radius."""
    axis = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    solid = BRepPrimAPI_MakeCylinder(axis, outer, height).Shape()
    bore = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -1), gp_Dir(0, 0, 1)), inner, height + 2.0).Shape()
    return _cut(solid, bore)


def thick_cylinder():
    """A tube along z: inner radius 20, outer radius 30, height 40."""
    return tube_shape(TUBE_INNER)


def l_shape_fillet():
    """An L profile (legs 60 long, 15 thick) extruded 20 along z, with a radius-8 fillet in the inner corner."""
    a = box_shape(L_LEG, L_THICK, L_DEPTH)
    b = box_shape(L_THICK, L_LEG, L_DEPTH)
    op = BRepAlgoAPI_Fuse(a, b)
    op.Build()
    assert op.IsDone()
    unify = ShapeUpgrade_UnifySameDomain(op.Shape(), True, True, False)
    unify.Build()
    solid = unify.Shape()
    fillet = BRepFilletAPI_MakeFillet(solid)
    n = 0
    ex = TopExp_Explorer(solid, TopAbs_EDGE)
    seen = IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    while ex.More():
        edge = TopoDS.Edge(ex.Current())
        ex.Next()
        if seen.Contains(edge):
            continue
        seen.Add(edge)
        pts = []
        vx = TopExp_Explorer(edge, TopAbs_VERTEX)
        while vx.More():
            p = BRep_Tool.Pnt_s(TopoDS.Vertex(vx.Current()))
            pts.append((p.X(), p.Y(), p.Z()))
            vx.Next()
        if all(abs(p[0] - L_THICK) < 1e-9 and abs(p[1] - L_THICK) < 1e-9 for p in pts):
            fillet.Add(L_FILLET, edge)
            n += 1
    assert n == 1, f"expected one inner-corner edge, found {n}"
    fillet.Build()
    assert fillet.IsDone()
    return fillet.Shape()


def compound(*shapes):
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    for s in shapes:
        builder.Add(comp, s)
    return comp


def two_boxes():
    """Two 20 mm cubes that touch on the whole face x = 20."""
    return compound(box_shape(CUBE, CUBE, CUBE), box_shape(CUBE, CUBE, CUBE, origin=(CUBE, 0.0, 0.0)))


def glued_boxes():
    """The two touching cubes after a general fuse: one compound whose solids share the face x = 20 (11 faces)."""
    op = BOPAlgo_Builder()
    op.AddArgument(box_shape(CUBE, CUBE, CUBE))
    op.AddArgument(box_shape(CUBE, CUBE, CUBE, origin=(CUBE, 0.0, 0.0)))
    op.Perform()
    assert not op.HasErrors()
    return op.Shape()


def box_on_box():
    """A 15 mm cube standing on a 40 x 40 x 10 slab: the interface covers only part of the slab's top face."""
    return compound(box_shape(40.0, 40.0, 10.0), box_shape(15.0, 15.0, 15.0, origin=(10.0, 10.0, 10.0)))


# ------------------------------------------------------------- GeometryModel
def _index_map(shape, kind):
    m = IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    TopExp.MapShapes_s(shape, kind, m)
    return m


def _bbox(shape, s: float):
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    lo, hi = box.CornerMin(), box.CornerMax()
    return tuple(v * s for v in (lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z()))


_TYPES = {GeomAbs_Plane: "plane", GeomAbs_Cylinder: "cylinder", GeomAbs_Cone: "cone", GeomAbs_Sphere: "sphere",
          GeomAbs_Torus: "torus"}


def describe_fallback(shape, s: float) -> tuple[list[BodyInfo], list[FaceInfo]]:
    """Area, centroid and bounding box per face and body with BRepGProp, in MapShapes order (metres)."""
    fmap, smap = _index_map(shape, TopAbs_FACE), _index_map(shape, TopAbs_SOLID)
    owner = [0] * fmap.Size()
    bodies = []
    for b in range(1, smap.Size() + 1):
        solid = smap.FindKey(b)
        sub = _index_map(solid, TopAbs_FACE)
        ids = sorted({fmap.FindIndex(sub.FindKey(k)) for k in range(1, sub.Size() + 1)})
        for i in ids:
            owner[i - 1] = owner[i - 1] or b
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(solid, props)
        c = props.CentreOfMass()
        bodies.append(BodyInfo(id=b, volume=abs(props.Mass()) * s**3, centroid=(c.X() * s, c.Y() * s, c.Z() * s),
                               bbox=_bbox(solid, s), face_ids=ids))
    faces = []
    for i in range(1, fmap.Size() + 1):
        face = TopoDS.Face(fmap.FindKey(i))
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        c = props.CentreOfMass()
        kind = _TYPES.get(BRepAdaptor_Surface(face).GetType(), "other")
        faces.append(FaceInfo(id=i, body=owner[i - 1], surface_type=kind, area=props.Mass() * s**2,
                              centroid=(c.X() * s, c.Y() * s, c.Z() * s), bbox=_bbox(face, s)))
    return bodies, faces


def describe(shape, s: float) -> tuple[list[BodyInfo], list[FaceInfo]]:
    """Use the geometry engine's ``describe_shape`` when it is there, else the small fallback above."""
    try:
        from fea.geometry.inspect import describe_shape
    except ImportError:
        return describe_fallback(shape, s)
    return describe_shape(shape, s)


def make_model(shape, folder: Path, name: str, unit_scale_to_m: float = MM) -> GeometryModel:
    """Write ``<folder>/<name>.brep`` and return the ``GeometryModel`` that describes it."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.brep"
    assert BRepTools.Write_s(shape, str(path))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    bodies, faces = describe(shape, unit_scale_to_m)
    return GeometryModel(
        id=f"geo_{sha[:12]}", name=name, source_path=str(path), source_sha256=sha,
        length_unit="mm" if unit_scale_to_m == MM else "m", unit_scale_to_m=unit_scale_to_m,
        bodies=bodies, faces=faces, gate=GateReport(passed=True, checks=[]), brep_path=str(path),
        bbox=_bbox(shape, unit_scale_to_m),
    )


# ------------------------------------------------------------------ measures
def mesh_volume(mesh: Mesh, body: int | None = None) -> float:
    """Volume by degree-4 quadrature over the (curved) tetrahedra."""
    points, weights = tet_rule_degree(4)
    tets = mesh.tets if body is None else mesh.tets[mesh.tet_body == body]
    _, wdet, _ = tet_geometry(mesh.nodes, tets, points, weights)
    return float(wdet.sum())


def face_area(mesh: Mesh, face_id: int) -> float:
    """Area of one CAD face by degree-6 quadrature over its (curved) triangles."""
    points, weights = tri_rule_degree(6)
    _, wda, _, _ = tri_geometry(mesh.nodes, mesh.tris[mesh.face_tris(face_id)], points, weights)
    return float(wda.sum())


def faces_of_type(model: GeometryModel, kind: str) -> list[FaceInfo]:
    return [f for f in model.faces if f.surface_type == kind]


def plane_face(model: GeometryModel, axis: int, value_mm: float) -> FaceInfo:
    """The planar face whose bounding box is flat at ``value_mm`` along ``axis``."""
    found = [f for f in model.faces if f.surface_type == "plane" and abs(f.bbox[axis] - value_mm * MM) < 1e-9
             and abs(f.bbox[axis + 3] - value_mm * MM) < 1e-9]
    assert len(found) == 1, found
    return found[0]


def mean_edge_on_face(mesh: Mesh, face_id: int) -> float:
    """Mean corner-to-corner edge length of the triangles on one face."""
    x = mesh.nodes[mesh.tris[mesh.face_tris(face_id)][:, :3]]
    edges = np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 1], x[:, 0] - x[:, 2]], axis=1)
    return float(np.linalg.norm(edges, axis=2).mean())


TUBE_VOLUME = math.pi * (TUBE_OUTER**2 - TUBE_INNER**2) * TUBE_HEIGHT * MM**3
PLATE_VOLUME = (BOX[0] * BOX[1] * BOX[2] - math.pi * HOLE_RADIUS**2 * BOX[2]) * MM**3


# ------------------------------------------------- shared models and meshes
PARTS = {
    "box": box_shape,
    "plate": plate_with_hole,
    "tube": thick_cylinder,
    "l": l_shape_fillet,
    "two_boxes": two_boxes,
    "glued_boxes": glued_boxes,
    "box_on_box": box_on_box,
    # thin curved walls (outer radius 30): 2 mm, 1 mm and 0.5 mm thick
    "shell_2mm": lambda: tube_shape(28.0),
    "shell_1mm": lambda: tube_shape(29.0),
    "shell_half_mm": lambda: tube_shape(29.5),
}
_MESHES: dict[tuple[str, str], Mesh] = {}


@functools.cache
def parts_dir() -> Path:
    """One temporary folder for the session's ``.brep`` files, removed when the interpreter exits."""
    folder = Path(tempfile.mkdtemp(prefix="fea-gmsh-parts-"))
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    return folder


@functools.cache
def model(name: str) -> GeometryModel:
    """The ``GeometryModel`` of a named part (built once per session)."""
    return make_model(PARTS[name](), parts_dir(), name)


def mesh(name: str, **recipe) -> Mesh:
    """The Gmsh mesh of a named part for these ``MeshRecipe`` fields (meshed once per session, then shared)."""
    from fea.core.study import MeshRecipe
    from fea.mesh.generate import generate_mesh

    key = (name, json.dumps(recipe, sort_keys=True, default=str))
    if key not in _MESHES:
        _MESHES[key] = generate_mesh(model(name), MeshRecipe(**recipe))
    return _MESHES[key]


def worker_processes() -> list[int]:
    """Pids of the Gmsh workers this process has running right now."""
    import psutil

    found = []
    for child in psutil.Process().children(recursive=True):
        try:
            if any("gmsh_worker" in part for part in child.cmdline()):
                found.append(child.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found
