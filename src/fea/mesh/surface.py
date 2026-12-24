"""Triangle surfaces of CAD shapes: tessellation, surface checks, nearest-point and inside queries.

The tessellation is the one surface every consumer shares: the CAD view, wall-thickness estimates, and
the fTetWild fallback mesher. Conventions:

* Vertices are metres (the B-rep's own length unit times ``unit_scale_to_m``).
* Triangles are counter-clockwise seen from outside: the normal ``(x1-x0) x (x2-x0)`` points out of
  the body the face belongs to (the first body, for a face shared by two bodies).
* ``tri_face`` is the CAD face id: the 1-based index of the face in
  ``TopExp.MapShapes_s(shape, TopAbs_FACE, map)`` order, as in ``GeometryModel.faces``.
* Body ids are the 1-based index in ``TopExp.MapShapes_s(shape, TopAbs_SOLID, map)`` order.
* Welding is topological: nodes on a shared CAD edge are merged through the edge's polygon on each
  face's triangulation, so the surface is closed across face seams without a distance tolerance.
"""

from __future__ import annotations

import itertools
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from fea.core.errors import GeometryError, InputError
from fea.core.geometry import GeometryModel

log = logging.getLogger(__name__)

#: Chord deviation as a fraction of each edge's size when ``relative=True`` and no deflection is given.
DEFAULT_RELATIVE_DEFLECTION = 0.01
#: Chord deviation as a fraction of the bounding-box diagonal when ``relative=False`` and none is given.
DEFAULT_ABSOLUTE_DEFLECTION_FRACTION = 1e-3
#: Largest angle (radians) between neighbouring facet normals on curved faces.
DEFAULT_ANGULAR_DEFLECTION = 0.3
#: Sample spacing for nearest-point queries is chosen so a surface of well-shaped triangles gets about this
#: many KD-tree samples (sliver triangles add more). Only speed depends on it; the answers are exact.
LOCATOR_TARGET_SAMPLES = 20_000
#: Splitting stops at about this many samples more than two per triangle, even if some pieces are still larger
#: than the spacing (bounds memory for a tiny spacing). Queries stay exact: they use the cover radius reached.
LOCATOR_MAX_SAMPLES = 5_000_000
#: Query points handled per batch by ``SurfaceLocator`` (bounds memory).
LOCATOR_CHUNK = 20_000
#: Point-triangle pairs per batch in ``winding_numbers`` (bounds memory, about 100 MB of temporaries).
WINDING_CHUNK_ENTRIES = 1_000_000
#: A point this close to a triangle's plane, relative to its distances from the corners, is on the triangle as
#: far as rounding can tell (16 units of float64 rounding).
ON_SURFACE_REL_TOL = 16 * float(np.finfo(np.float64).eps)
#: Triangles thinner than this (twice the area over the longest edge squared) get the slower closest-point
#: method that does not lose the interior of a thin triangle to rounding.
THIN_TRIANGLE_RATIO = 1e-2
#: Threads for KD-tree queries.
DEFAULT_WORKERS = 8


# ----------------------------------------------------------------------------- data
@dataclass(eq=False)
class Tessellation:
    """A triangle surface in metres, outward-oriented, each triangle tagged with its CAD face id."""

    vertices: np.ndarray  # (n, 3) float64, m
    triangles: np.ndarray  # (m, 3) int64
    tri_face: np.ndarray  # (m,) int32, CAD face id, 1-based
    n_faces: int = 0  # number of CAD faces (some may have no triangles); 0 = max(tri_face)
    #: Face ids of each body (entry b is body b+1). Empty = one body made of every face.
    body_faces: list[np.ndarray] = field(default_factory=list)
    #: +1 where the face's triangles point out of that body, -1 where they point into it.
    body_face_signs: list[np.ndarray] = field(default_factory=list)
    face_area_cad: np.ndarray | None = None  # (n_faces,) m^2 from the B-rep, None for a raw soup
    body_volume_cad: np.ndarray | None = None  # (n_bodies,) m^3 from the B-rep
    deflection: float | None = None  # m, largest chord deviation reported by the mesher
    welded: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.triangles = np.ascontiguousarray(self.triangles, dtype=np.int64).reshape(-1, 3)
        self.tri_face = np.ascontiguousarray(self.tri_face, dtype=np.int32).reshape(-1)
        if len(self.tri_face) != len(self.triangles):
            raise InputError("tri_face must have one entry per triangle")
        if len(self.triangles) and (self.triangles.min() < 0 or self.triangles.max() >= len(self.vertices)):
            raise InputError("triangles reference vertices that do not exist")
        if len(self.tri_face) and self.tri_face.min() < 1:
            raise InputError("face ids are 1-based")
        top = int(self.tri_face.max()) if len(self.tri_face) else 0
        self.n_faces = max(int(self.n_faces), top)
        if not self.body_faces:
            self.body_faces = [np.arange(1, self.n_faces + 1, dtype=np.int32)]
            self.body_face_signs = [np.ones(self.n_faces, dtype=np.int8)]
        self.body_faces = [np.asarray(f, dtype=np.int32) for f in self.body_faces]
        if not self.body_face_signs:
            self.body_face_signs = [np.ones(len(f), dtype=np.int8) for f in self.body_faces]
        self.body_face_signs = [np.asarray(s, dtype=np.int8) for s in self.body_face_signs]
        if [len(f) for f in self.body_faces] != [len(s) for s in self.body_face_signs]:
            raise InputError("body_faces and body_face_signs must have the same shapes")

    # ------------------------------------------------------------------ sizes
    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_triangles(self) -> int:
        return int(self.triangles.shape[0])

    @property
    def n_bodies(self) -> int:
        return len(self.body_faces)

    # ---------------------------------------------------------------- queries
    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper corners of the vertices' bounding box, m."""
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def diagonal(self) -> float:
        """Length of the bounding-box diagonal, m."""
        lo, hi = self.bbox()
        return float(np.linalg.norm(hi - lo))

    def areas_normals(self) -> tuple[np.ndarray, np.ndarray]:
        """Area and unit normal of every triangle (zero normal for a degenerate triangle)."""
        x = self.vertices[self.triangles]
        n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        twice = np.linalg.norm(n, axis=1)
        return 0.5 * twice, n / np.where(twice > 0, twice, 1.0)[:, None]

    def face_triangles(self, face_ids) -> np.ndarray:
        """Indices of the triangles on the given CAD faces."""
        return np.flatnonzero(np.isin(self.tri_face, np.atleast_1d(np.asarray(face_ids, dtype=np.int32))))

    def body_triangles(self, body_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Triangles of one body (1-based id) and their sign (+1 points out of that body, -1 into it)."""
        if not 1 <= body_id <= self.n_bodies:
            raise InputError(f"body {body_id} does not exist; body ids run from 1 to {self.n_bodies}",
                             code="unknown_body")
        faces = self.body_faces[body_id - 1]
        signs = self.body_face_signs[body_id - 1]
        sign_of_face = np.zeros(self.n_faces + 1, dtype=np.int8)
        sign_of_face[faces] = signs
        idx = np.flatnonzero(sign_of_face[self.tri_face] != 0)
        return idx, sign_of_face[self.tri_face[idx]].astype(np.int64)

    def body_surface(self, body_id: int) -> np.ndarray:
        """Triangles of one body, re-oriented so every normal points out of that body."""
        idx, sign = self.body_triangles(body_id)
        tris = self.triangles[idx].copy()
        flip = sign < 0
        tris[flip] = tris[flip][:, [0, 2, 1]]
        return tris


# ------------------------------------------------------------------------ tessellate
def tessellate(
    shape,
    unit_scale_to_m: float,
    *,
    linear_deflection: float | None = None,
    angular_deflection: float = DEFAULT_ANGULAR_DEFLECTION,
    relative: bool = True,
    weld: bool = True,
    weld_tolerance: float | None = None,
    parallel: bool = True,
    cad_properties: bool = True,
) -> Tessellation:
    """Triangulate an OCCT shape with ``BRepMesh_IncrementalMesh`` and return it in metres.

    ``linear_deflection`` is the chord deviation: a fraction of each edge's size when ``relative`` is
    true, otherwise a length in metres. ``weld`` merges the nodes of shared CAD edges topologically;
    ``weld_tolerance`` (m) additionally merges any vertices closer than that (for unsewn faces).
    The input shape is not modified: a copy without its old triangulation is meshed.
    """
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.BRepMesh import BRepMesh_IncrementalMesh

    if shape is None or shape.IsNull():
        raise GeometryError("the shape is empty", code="empty_shape", hint="import or build a solid first")
    if not unit_scale_to_m > 0:
        raise InputError(f"unit_scale_to_m must be positive, got {unit_scale_to_m}")
    if not angular_deflection > 0:
        raise InputError(f"angular_deflection must be positive, got {angular_deflection}")
    t0 = time.perf_counter()
    work = BRepBuilderAPI_Copy(shape, True, False).Shape()
    box = Bnd_Box()
    BRepBndLib.Add_s(work, box)
    if box.IsVoid():
        raise GeometryError("the shape has no extent", code="empty_shape")
    diag_shape = float(np.linalg.norm(np.subtract(box.CornerMax().Coord(), box.CornerMin().Coord())))
    if relative:
        lin = DEFAULT_RELATIVE_DEFLECTION if linear_deflection is None else float(linear_deflection)
    else:
        lin = (DEFAULT_ABSOLUTE_DEFLECTION_FRACTION * diag_shape if linear_deflection is None
               else float(linear_deflection) / unit_scale_to_m)
    if not lin > 0:
        raise InputError(f"linear_deflection must be positive, got {linear_deflection}")
    mesher = BRepMesh_IncrementalMesh(work, lin, bool(relative), float(angular_deflection), bool(parallel))
    if not mesher.IsDone():
        raise GeometryError("OpenCascade could not triangulate the shape", code="tessellation_failed")
    t_mesh = time.perf_counter() - t0

    raw = _extract(work)
    vertices, triangles = raw["vertices"], raw["triangles"]
    pairs = raw["pairs"] if weld else np.zeros((0, 2), dtype=np.int64)
    if weld_tolerance is not None:
        tree = cKDTree(vertices)
        extra = tree.query_pairs(float(weld_tolerance) / unit_scale_to_m, output_type="ndarray")
        pairs = np.vstack([pairs, extra.astype(np.int64)])
    weld_gap = float(np.linalg.norm(vertices[pairs[:, 0]] - vertices[pairs[:, 1]], axis=1).max()) if len(pairs) else 0.0
    vertices, triangles, tri_face, n_dropped = _merge(vertices, triangles, raw["tri_face"], pairs)

    face_area = body_volume = None
    if cad_properties:
        face_area, body_volume = _cad_properties(raw["faces"], raw["solids"])
        face_area = face_area * unit_scale_to_m**2
        body_volume = None if body_volume is None else body_volume * unit_scale_to_m**3
    deflections = [d for d in raw["face_deflection"] if d is not None]
    meta = {
        "linear_deflection": lin * (1.0 if relative else unit_scale_to_m),
        "relative": bool(relative),
        "angular_deflection": float(angular_deflection),
        "unit_scale_to_m": float(unit_scale_to_m),
        "faces_without_triangulation": raw["missing_faces"],
        "edges_without_polygon": raw["missing_polygons"],
        "dropped_degenerate_triangles": int(n_dropped),
        "weld_max_gap_m": weld_gap * unit_scale_to_m,
        "weld_tolerance_m": weld_tolerance,
        "n_solids": len(raw["solids"]),
        "time_mesh_s": t_mesh,
        "time_total_s": time.perf_counter() - t0,
    }
    if raw["missing_faces"]:
        log.warning("OpenCascade left %d face(s) without a triangulation: %s",
                    len(raw["missing_faces"]), raw["missing_faces"][:20])
    return Tessellation(
        vertices=vertices * unit_scale_to_m,
        triangles=triangles,
        tri_face=tri_face,
        n_faces=len(raw["faces"]),
        body_faces=raw["body_faces"],
        body_face_signs=raw["body_signs"],
        face_area_cad=face_area,
        body_volume_cad=body_volume,
        deflection=(max(deflections) * unit_scale_to_m) if deflections else None,
        welded=bool(weld),
        meta=meta,
    )


def load_brep(path: str):
    """Read an OCCT ``.brep`` file into a ``TopoDS_Shape``."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape

    shape = TopoDS_Shape()
    if not BRepTools.Read_s(shape, str(path), BRep_Builder()) or shape.IsNull():
        raise GeometryError(f"could not read the B-rep file {path}", code="brep_unreadable",
                            hint="re-import the STEP file to rebuild the cache")
    return shape


def tessellate_model(model: GeometryModel, **options: Any) -> Tessellation:
    """Tessellate a ``GeometryModel`` from its cached ``.brep`` (options as for ``tessellate``)."""
    shape = load_brep(model.brep_path)
    tess = tessellate(shape, model.unit_scale_to_m, **options)
    if tess.n_faces != len(model.faces):
        raise GeometryError(
            f"the B-rep has {tess.n_faces} faces but the model lists {len(model.faces)}",
            code="face_count_mismatch", hint="the .brep cache and the model record disagree; re-import",
        )
    if model.bodies:
        # the model's body order decides; faces, signs and volume move together
        cad = tess.body_volume_cad
        if cad is None or len(cad) != tess.n_bodies:
            cad = [None] * tess.n_bodies
        mine = {tuple(sorted(f.tolist())): (f, s, v)
                for f, s, v in zip(tess.body_faces, tess.body_face_signs, cad, strict=True)}
        faces, signs, volumes = [], [], []
        for body in model.bodies:
            ids = np.asarray(sorted(body.face_ids), dtype=np.int32)
            f, s, v = mine.get(tuple(ids.tolist()), (ids, np.ones(len(ids), dtype=np.int8), None))
            faces.append(f)
            signs.append(s)
            volumes.append(body.volume if v is None else v)
        tess.body_faces, tess.body_face_signs = faces, signs
        tess.body_volume_cad = np.array(volumes, dtype=np.float64)
    tess.meta["model_id"] = model.id
    return tess


def _extract(shape) -> dict[str, Any]:
    """Pull every face triangulation, the merge pairs from shared edges, and the body structure."""
    from OCP.BRep import BRep_Tool
    from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    fmap, emap, smap = ShapeMap(), ShapeMap(), ShapeMap()
    TopExp.MapShapes_s(shape, TopAbs_FACE, fmap)
    TopExp.MapShapes_s(shape, TopAbs_EDGE, emap)
    TopExp.MapShapes_s(shape, TopAbs_SOLID, smap)

    verts, tris, tags, faces, deflection = [], [], [], [], []
    edge_nodes: dict[int, list[np.ndarray]] = {}
    degenerate: list[np.ndarray] = []
    missing_faces: list[int] = []
    missing_polygons = 0
    offset = 0
    for fid in range(1, fmap.Size() + 1):
        face = TopoDS.Face(fmap.FindKey(fid))
        faces.append(face)
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None or tri.NbTriangles() == 0:
            missing_faces.append(fid)
            deflection.append(None)
            continue
        deflection.append(float(tri.Deflection()))
        n = tri.NbNodes()
        if loc.IsIdentity():
            pts = np.array([tri.Node(k).Coord() for k in range(1, n + 1)], dtype=np.float64)
        else:
            trsf = loc.Transformation()
            pts = np.array([tri.Node(k).Transformed(trsf).Coord() for k in range(1, n + 1)], dtype=np.float64)
        t = np.array([tri.Triangle(k).Get() for k in range(1, tri.NbTriangles() + 1)], dtype=np.int64) - 1
        if face.Orientation() == TopAbs_REVERSED:
            t = t[:, [0, 2, 1]]
        explorer = TopExp_Explorer(face, TopAbs_EDGE)
        while explorer.More():
            edge = TopoDS.Edge(explorer.Current())
            explorer.Next()
            poly = BRep_Tool.PolygonOnTriangulation_s(edge, tri, loc)
            if poly is None:
                missing_polygons += 1
                continue
            arr = poly.Nodes()
            idx = np.array([arr.Value(k) for k in range(arr.Lower(), arr.Upper() + 1)], dtype=np.int64) - 1 + offset
            if BRep_Tool.Degenerated_s(edge):
                degenerate.append(idx)
            else:
                edge_nodes.setdefault(emap.FindIndex(edge), []).append(idx)
        verts.append(pts)
        tris.append(t + offset)
        tags.append(np.full(len(t), fid, dtype=np.int32))
        offset += n

    vertices = np.vstack(verts) if verts else np.zeros((0, 3))
    pair_list = []
    for chains in edge_nodes.values():
        first = chains[0]
        for other in chains[1:]:
            if len(other) != len(first):  # should not happen with BRepMesh; skip rather than mis-weld
                missing_polygons += 1
                continue
            if np.abs(vertices[first] - vertices[other]).max() > np.abs(vertices[first] - vertices[other[::-1]]).max():
                other = other[::-1]
            pair_list.append(np.column_stack([first, other]))
    for chain in degenerate:
        pair_list.append(np.column_stack([chain[:-1], chain[1:]]))

    body_faces, body_signs = [], []
    for sid in range(1, smap.Size() + 1):
        seen: dict[int, int] = {}
        explorer = TopExp_Explorer(smap.FindKey(sid), TopAbs_FACE)
        while explorer.More():
            f = explorer.Current()
            explorer.Next()
            fid = fmap.FindIndex(f)
            if fid in seen:
                continue
            seen[fid] = 1 if f.Orientation() == fmap.FindKey(fid).Orientation() else -1
        body_faces.append(np.array(list(seen.keys()), dtype=np.int32))
        body_signs.append(np.array(list(seen.values()), dtype=np.int8))

    return {
        "vertices": vertices,
        "triangles": np.vstack(tris) if tris else np.zeros((0, 3), dtype=np.int64),
        "tri_face": np.concatenate(tags) if tags else np.zeros(0, dtype=np.int32),
        "pairs": np.vstack(pair_list) if pair_list else np.zeros((0, 2), dtype=np.int64),
        "faces": faces,
        "solids": [smap.FindKey(i) for i in range(1, smap.Size() + 1)],
        "body_faces": body_faces,
        "body_signs": body_signs,
        "face_deflection": deflection,
        "missing_faces": missing_faces,
        "missing_polygons": missing_polygons,
    }


def _merge(vertices, triangles, tri_face, pairs) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Merge vertex pairs (keeping the lowest index's coordinates), drop collapsed triangles, compact."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(vertices)
    if len(pairs):
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
        _, label = connected_components(graph, directed=False)
        rep = np.full(label.max() + 1, n, dtype=np.int64)
        np.minimum.at(rep, label, np.arange(n))
        triangles = rep[label[triangles]]
    keep = (triangles[:, 0] != triangles[:, 1]) & (triangles[:, 1] != triangles[:, 2]) & (triangles[:, 0] != triangles[:, 2])
    triangles, tri_face = triangles[keep], tri_face[keep]
    used = np.unique(triangles)
    new = np.full(n, -1, dtype=np.int64)
    new[used] = np.arange(len(used))
    return vertices[used], new[triangles], tri_face, int((~keep).sum())


def _cad_properties(faces, solids) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact face areas and solid volumes from the B-rep, in the shape's own units."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    areas = np.zeros(len(faces))
    for i, face in enumerate(faces):
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        areas[i] = props.Mass()
    if not solids:
        return areas, None
    volumes = np.zeros(len(solids))
    for i, solid in enumerate(solids):
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(solid, props)
        volumes[i] = props.Mass()
    return areas, volumes


# ---------------------------------------------------------------------------- checks
def edge_report(triangles: np.ndarray) -> dict[str, int]:
    """Count boundary, non-manifold and inconsistently oriented edges of a triangle set."""
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if len(triangles) == 0:
        return {"n_edges": 0, "n_boundary_edges": 0, "n_nonmanifold_edges": 0, "n_inconsistent_edges": 0}
    directed = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    sign = np.where(directed[:, 0] < directed[:, 1], 1, -1)
    _, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    balance = np.bincount(inverse.reshape(-1), weights=sign)
    return {
        "n_edges": int(len(counts)),
        "n_boundary_edges": int((counts == 1).sum()),
        "n_nonmanifold_edges": int((counts > 2).sum()),
        "n_inconsistent_edges": int(((counts == 2) & (balance != 0)).sum()),
    }


def enclosed_volume(vertices: np.ndarray, triangles: np.ndarray) -> float:
    """Volume enclosed by an outward-oriented closed triangle surface (divergence theorem).

    Coordinates are taken relative to the middle of the surface, so a small part far from the origin
    keeps its digits. For an open surface the value depends on that reference point and means nothing.
    """
    x = np.asarray(vertices, dtype=np.float64)[np.asarray(triangles, dtype=np.int64).reshape(-1, 3)]
    if len(x) == 0:
        return 0.0
    x = x - 0.5 * (x.min(axis=(0, 1)) + x.max(axis=(0, 1)))
    return float(np.einsum("ij,ij->i", x[:, 0], np.cross(x[:, 1], x[:, 2])).sum() / 6.0)


def _shells_face_outward(vertices: np.ndarray, triangles: np.ndarray) -> bool:
    """Whether every connected shell of a closed, consistently oriented body surface faces away from the material.

    A shell inside an even number of others (the outer skin, an island in a cavity) must enclose positive
    volume; one inside an odd number (the wall of a cavity) negative volume.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(triangles)
    edges = np.sort(np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    pairs = np.lexsort((edges[:, 1], edges[:, 0])).reshape(-1, 2) % n  # closed and manifold: two triangles per edge
    n_shells, label = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)),
                                           directed=False)
    shells = [triangles[label == k] for k in range(n_shells)]
    volume = np.array([enclosed_volume(vertices, t) for t in shells])
    if n_shells == 1:
        return bool(volume[0] > 0.0)
    probe = np.array([vertices[t[0]].mean(axis=0) for t in shells])  # a point on each shell
    depth = np.zeros(n_shells, dtype=np.int64)
    for k, t in enumerate(shells):
        corners = vertices[np.unique(t)]
        rows = np.flatnonzero(((probe >= corners.min(axis=0)) & (probe <= corners.max(axis=0))).all(axis=1))
        rows = rows[rows != k]
        if len(rows):
            depth[rows] += np.abs(winding_numbers(probe[rows], vertices, t)) > 0.5
    return bool((np.where(depth % 2 == 0, volume, -volume) > 0.0).all())


def surface_checks(tess: Tessellation) -> dict[str, Any]:
    """Closedness, edge-manifoldness, orientation, enclosed volume and areas of a tessellation (JSON-safe).

    The counts at the top level take the triangle set as one surface, so a face shared by two bodies makes
    its rim edges non-manifold there; the entries of ``bodies`` look at each body's own closed surface.
    ``volume_m3`` is the sum over the bodies. ``outward`` is true only for bodies whose surface is closed and
    consistently oriented with every shell facing away from the material (cavity walls into the cavity).
    """
    areas, _ = tess.areas_normals()
    edges = edge_report(tess.triangles)
    used = np.unique(tess.triangles)
    face_area = np.bincount(tess.tri_face, weights=areas, minlength=tess.n_faces + 1)[1:]
    out: dict[str, Any] = {
        "n_vertices": tess.n_vertices,
        "n_triangles": tess.n_triangles,
        "n_degenerate_triangles": int((areas <= 0.0).sum()),
        **edges,
        "closed": tess.n_triangles > 0 and edges["n_boundary_edges"] == 0 and edges["n_nonmanifold_edges"] == 0,
        "edge_manifold": edges["n_nonmanifold_edges"] == 0,
        "consistently_oriented": edges["n_inconsistent_edges"] == 0,
        "euler_characteristic": int(len(used) - edges["n_edges"] + tess.n_triangles),
        "volume_m3": 0.0,  # the sum over the bodies, below
        "area_m2": float(areas.sum()),
        "face_area_m2": face_area.tolist(),
        "faces_without_triangles": (np.flatnonzero(np.bincount(tess.tri_face, minlength=tess.n_faces + 1)[1:] == 0)
                                    + 1).tolist(),
    }
    if tess.face_area_cad is not None:
        cad = np.asarray(tess.face_area_cad)
        rel = np.abs(face_area - cad) / np.where(cad > 0, cad, 1.0)
        out["face_area_cad_m2"] = cad.tolist()
        out["face_area_max_rel_error"] = float(rel.max()) if len(rel) else 0.0
    bodies = []
    for b in range(1, tess.n_bodies + 1):
        tris = tess.body_surface(b)
        be = edge_report(tris)
        body = {
            "id": b,
            "n_triangles": int(len(tris)),
            "closed": len(tris) > 0 and be["n_boundary_edges"] == 0 and be["n_nonmanifold_edges"] == 0,
            "edge_manifold": be["n_nonmanifold_edges"] == 0,
            "consistently_oriented": be["n_inconsistent_edges"] == 0,
            "volume_m3": enclosed_volume(tess.vertices, tris),
        }
        body["outward"] = bool(body["closed"] and body["consistently_oriented"]
                               and _shells_face_outward(tess.vertices, tris))
        if tess.body_volume_cad is not None and len(tess.body_volume_cad) >= b:
            cad_v = float(tess.body_volume_cad[b - 1])
            body["volume_cad_m3"] = cad_v
            body["volume_rel_error"] = abs(body["volume_m3"] - cad_v) / abs(cad_v) if cad_v else None
        bodies.append(body)
    out["bodies"] = bodies
    out["volume_m3"] = float(sum(b["volume_m3"] for b in bodies))
    out["outward"] = all(b["outward"] for b in bodies)
    return out


# ------------------------------------------------------------------- point queries
def closest_point_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Closest point to each ``p[i]`` on triangle ``(a[i], b[i], c[i])``.

    Ericson's Voronoi-region method; thin and degenerate triangles, where its products cancel, go through
    ``_closest_on_thin_triangles`` instead.
    """
    p, a, b, c = (np.asarray(x, dtype=np.float64) for x in (p, a, b, c))
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v = np.where(denom != 0, vb / denom, 0.0)
        w = np.where(denom != 0, vc / denom, 0.0)
        out = a + ab * v[:, None] + ac * w[:, None]
        # Regions in reverse priority: later assignments win, as in Ericson's early returns.
        m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        out = np.where(m[:, None], b + (c - b) * np.nan_to_num(t)[:, None], out)
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        t = d2 / (d2 - d6)
        out = np.where(m[:, None], a + ac * np.nan_to_num(t)[:, None], out)
        m = (d6 >= 0) & (d5 <= d6)
        out = np.where(m[:, None], c, out)
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        t = d1 / (d1 - d3)
        out = np.where(m[:, None], a + ab * np.nan_to_num(t)[:, None], out)
        m = (d3 >= 0) & (d4 <= d3)
        out = np.where(m[:, None], b, out)
        m = (d1 <= 0) & (d2 <= 0)
        out = np.where(m[:, None], a, out)
    ab2, ac2, ab_ac = np.einsum("ij,ij->i", ab, ab), np.einsum("ij,ij->i", ac, ac), np.einsum("ij,ij->i", ab, ac)
    longest2 = np.maximum(np.maximum(ab2, ac2), ab2 + ac2 - 2.0 * ab_ac)
    thin = ab2 * ac2 - ab_ac * ab_ac <= (THIN_TRIANGLE_RATIO * longest2) ** 2  # (twice the area)^2
    bad = thin | ~(denom > 0) | ~np.isfinite(out).all(axis=1)
    if bad.any():
        out[bad] = _closest_on_thin_triangles(p[bad], a[bad], b[bad], c[bad])
    return out


def _closest_on_thin_triangles(p, a, b, c) -> np.ndarray:
    """Closest points on thin or zero-area triangles: the best of the three edges and the interior.

    The interior point uses cross products from the corner between the two shorter edges, which keeps the
    digits the dot-product form loses. A zero-area triangle has no interior and falls back to its edges.
    """
    out = _closest_on_segments(p, a, b, c)
    length2 = np.stack([np.einsum("ij,ij->i", d, d) for d in (c - b, a - c, b - a)])  # opposite a, b, c
    which = np.argmax(length2, axis=0)
    corners = np.stack([a, b, c])
    rows = np.arange(len(p))
    o = corners[which, rows]
    e1, e2, r = corners[(which + 1) % 3, rows] - o, corners[(which + 2) % 3, rows] - o, p - o
    n = np.cross(e1, e2)
    nn = np.einsum("ij,ij->i", n, n)
    ok = nn > 0
    scale = np.where(ok, nn, 1.0)
    v = np.einsum("ij,ij->i", np.cross(r, e2), n) / scale
    w = np.einsum("ij,ij->i", np.cross(e1, r), n) / scale
    ok &= (v >= 0) & (w >= 0) & (v + w <= 1)
    q = o + e1 * v[:, None] + e2 * w[:, None]
    better = ok & (np.einsum("ij,ij->i", p - q, p - q) < np.einsum("ij,ij->i", p - out, p - out))
    return np.where(better[:, None], q, out)


def _closest_on_segments(p, a, b, c) -> np.ndarray:
    best = None
    best_d = None
    for s, e in ((a, b), (b, c), (c, a)):
        d = e - s
        dd = np.einsum("ij,ij->i", d, d)
        t = np.clip(np.einsum("ij,ij->i", p - s, d) / np.where(dd > 0, dd, 1.0), 0.0, 1.0)
        q = s + d * t[:, None]
        dist = np.einsum("ij,ij->i", p - q, p - q)
        if best is None:
            best, best_d = q, dist
        else:
            take = dist < best_d
            best = np.where(take[:, None], q, best)
            best_d = np.where(take, dist, best_d)
    return best


def _subdivision_samples(a, b, c, spacing: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Centroids of a longest-edge bisection of every triangle until no edge exceeds ``spacing``.

    Returns the sample points, the parent triangle of each, and the cover radius: every point of
    every triangle lies within that distance of one of its own triangle's samples. A piece whose longest
    edge can no longer be halved in float64, and every piece once the sample limit is reached
    (``LOCATOR_MAX_SAMPLES``), is kept as it is; the cover radius accounts for it.
    """
    parent = np.arange(len(a))
    samples, owners = [], []
    cover = 0.0
    n_samples, limit = 0, LOCATOR_MAX_SAMPLES + 2 * len(a)
    h2 = spacing * spacing
    while len(a):
        lab = np.einsum("ij,ij->i", b - a, b - a)
        lbc = np.einsum("ij,ij->i", c - b, c - b)
        lca = np.einsum("ij,ij->i", a - c, a - c)
        longest = np.maximum(np.maximum(lab, lbc), lca)
        which = np.argmax(np.stack([lab, lbc, lca], axis=1), axis=1)
        p = np.where((which == 0)[:, None], a, np.where((which == 1)[:, None], b, c))
        q = np.where((which == 0)[:, None], b, np.where((which == 1)[:, None], c, a))
        r_ = np.where((which == 0)[:, None], c, np.where((which == 1)[:, None], a, b))
        m = p + 0.5 * (q - p)
        done = (longest <= h2) | (m == p).all(axis=1) | (m == q).all(axis=1)
        n_done = int(done.sum())
        if n_samples + n_done + 2 * (len(done) - n_done) > limit:
            done[:] = True
        if done.any():
            cen = (a[done] + b[done] + c[done]) / 3.0
            r = np.sqrt(np.max(np.stack([
                np.einsum("ij,ij->i", x - cen, x - cen) for x in (a[done], b[done], c[done])]), axis=0))
            cover = max(cover, float(r.max()))
            samples.append(cen)
            owners.append(parent[done])
            n_samples += len(cen)
        if done.all():
            break
        p, q, r_, m, parent = p[~done], q[~done], r_[~done], m[~done], parent[~done]
        a = np.vstack([p, m])
        b = np.vstack([m, q])
        c = np.vstack([r_, r_])
        parent = np.concatenate([parent, parent])
    return np.vstack(samples), np.concatenate(owners), cover


@dataclass
class NearPairs:
    """Every (query, triangle) pair within ``slack`` of the query's nearest distance."""

    query: np.ndarray  # (k,) query index, sorted
    tri: np.ndarray  # (k,) triangle index
    dist: np.ndarray  # (k,) distance, m
    closest: np.ndarray  # (k, 3) closest point on that triangle
    dmin: np.ndarray  # (n_queries,) nearest distance of each query
    nearest_tri: np.ndarray  # (n_queries,) the nearest triangle (lowest index on ties)
    nearest_point: np.ndarray  # (n_queries, 3) closest point on the surface


class SurfaceLocator:
    """Exact nearest-triangle queries on a triangle surface, accelerated by a KD-tree of surface samples.

    Each triangle is bisected until its pieces are smaller than ``spacing``; the piece centroids go
    into a KD-tree. A query's nearest sample bounds its true distance from above, and every triangle
    at least as close has a sample within that bound plus the cover radius, so one ball query gives a
    complete candidate set; the exact point-triangle distance then decides.

    The locator keeps its own read-only copy of the surface, because its samples are computed once.
    """

    def __init__(self, vertices: np.ndarray, triangles: np.ndarray, *, spacing: float | None = None,
                 workers: int = DEFAULT_WORKERS):
        self.vertices = np.array(vertices, dtype=np.float64, order="C").reshape(-1, 3)
        self.triangles = np.array(triangles, dtype=np.int64, order="C").reshape(-1, 3)
        self.vertices.flags.writeable = self.triangles.flags.writeable = False
        if len(self.triangles) == 0:
            raise InputError("a surface locator needs at least one triangle")
        if not np.isfinite(self.vertices).all():
            raise InputError("the surface has vertices that are NaN or infinite")
        if spacing is not None and not (np.isfinite(spacing) and spacing > 0):
            raise InputError(f"the sample spacing must be a positive length, got {spacing}")
        self.workers = int(workers)
        a, b, c = (self.vertices[self.triangles[:, k]] for k in range(3))
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
        lo, hi = self.vertices.min(axis=0), self.vertices.max(axis=0)
        self.diag = float(np.linalg.norm(hi - lo)) or 1.0
        if spacing is None:
            spacing = float(np.sqrt(4.0 * area / LOCATOR_TARGET_SAMPLES)) if area > 0 else 1e-3 * self.diag
            spacing = max(spacing, 1e-9 * self.diag)
        self.spacing = float(spacing)
        self.samples, self.sample_tri, self.cover = _subdivision_samples(a, b, c, self.spacing)
        self._tree = cKDTree(self.samples)

    def near(self, points: np.ndarray, slack: float = 0.0) -> NearPairs:
        """All triangles within ``slack`` of each point's nearest distance, with exact distances."""
        pts = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
        n_tri = len(self.triangles)
        tiny = 1e-12 * self.diag
        out_q, out_t, out_d, out_c = [], [], [], []
        dmin_all = np.empty(len(pts))
        nearest_all = np.empty(len(pts), dtype=np.int64)
        point_all = np.empty((len(pts), 3))
        for start in range(0, len(pts), LOCATOR_CHUNK):
            chunk = pts[start:start + LOCATOR_CHUNK]
            d_hat, _ = self._tree.query(chunk, workers=self.workers)
            radius = d_hat + self.cover + slack + tiny
            lists = self._tree.query_ball_point(chunk, radius, workers=self.workers, return_sorted=False)
            lens = np.fromiter((len(x) for x in lists), dtype=np.int64, count=len(lists))
            flat = np.fromiter(itertools.chain.from_iterable(lists), dtype=np.int64, count=int(lens.sum()))
            q = np.repeat(np.arange(len(chunk), dtype=np.int64), lens)
            key = np.unique(q * n_tri + self.sample_tri[flat])
            q, t = key // n_tri, key % n_tri
            tri = self.triangles[t]
            cp = closest_point_on_triangles(chunk[q], self.vertices[tri[:, 0]], self.vertices[tri[:, 1]],
                                            self.vertices[tri[:, 2]])
            d = np.linalg.norm(chunk[q] - cp, axis=1)
            starts = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
            assert len(starts) == len(chunk), "every query has its nearest sample's triangle"
            dmin = np.minimum.reduceat(d, starts)
            per = np.repeat(dmin, np.diff(np.r_[starts, len(q)]))
            is_min = d <= per
            first_min = np.flatnonzero(is_min)
            first_min = first_min[np.r_[True, q[first_min][1:] != q[first_min][:-1]]]
            dmin_all[start:start + len(chunk)] = dmin
            nearest_all[start:start + len(chunk)] = t[first_min]
            point_all[start:start + len(chunk)] = cp[first_min]
            keep = d <= per + slack + tiny
            out_q.append(q[keep] + start)
            out_t.append(t[keep])
            out_d.append(d[keep])
            out_c.append(cp[keep])
        return NearPairs(
            query=np.concatenate(out_q) if out_q else np.zeros(0, dtype=np.int64),
            tri=np.concatenate(out_t) if out_t else np.zeros(0, dtype=np.int64),
            dist=np.concatenate(out_d) if out_d else np.zeros(0),
            closest=np.vstack(out_c) if out_c else np.zeros((0, 3)),
            dmin=dmin_all,
            nearest_tri=nearest_all,
            nearest_point=point_all,
        )

    def nearest(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Distance, nearest triangle index and closest point for each query point."""
        res = self.near(points, 0.0)
        return res.dmin, res.nearest_tri, res.nearest_point


def winding_numbers(points: np.ndarray, vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Generalized winding number of an outward-oriented triangle surface at each point (1 inside, 0 outside).

    A point on a face, or closer to it than rounding can tell (``ON_SURFACE_REL_TOL``), gets the mean of
    the two sides: 0.5 on a closed surface. Do not classify such a point as inside or outside.
    """
    pts = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
    x = np.asarray(vertices, dtype=np.float64)[np.asarray(triangles, dtype=np.int64)]
    out = np.zeros(len(pts))
    if len(x) == 0 or len(pts) == 0:
        return out
    step = max(1, WINDING_CHUNK_ENTRIES // len(x))
    for start in range(0, len(pts), step):
        p = pts[start:start + step, None, :]
        a, b, c = x[None, :, 0] - p, x[None, :, 1] - p, x[None, :, 2] - p
        la, lb, lc = (np.linalg.norm(v, axis=2) for v in (a, b, c))
        det = np.einsum("pti,pti->pt", a, np.cross(b, c))
        size = la * lb * lc
        det = np.where(np.abs(det) <= ON_SURFACE_REL_TOL * size, 0.0, det)
        den = (size + np.einsum("pti,pti->pt", a, b) * lc + np.einsum("pti,pti->pt", b, c) * la
               + np.einsum("pti,pti->pt", c, a) * lb)
        angle = np.where(det == 0.0, 0.0, np.arctan2(det, den))  # in the plane: neither side
        out[start:start + step] = angle.sum(axis=1) / (2.0 * np.pi)
    return out
