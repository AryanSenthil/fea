"""From the shared ``Mesh`` to VTK data: the TET10 volume grid and the tagged TRI6 surface.

The surface is built straight from the mesh's TRI6 boundary triangles, not by extracting the
surface of the volume grid. Each TRI6 is split once into four flat triangles through its mid-edge
nodes, so curved faces stay curved. Points are duplicated per CAD face, so normals are smoothed
inside a face and stay sharp along CAD edges.

The array functions (``surface_arrays``, ``cad_edge_segments``, ...) need only NumPy; ``to_grid`` and
``surface`` import PyVista when called.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from fea.core.errors import InputError
from fea.core.mesh import TET_EDGES, VTK_QUADRATIC_TETRA, Mesh

if TYPE_CHECKING:
    import pyvista

__all__ = [
    "SurfaceArrays", "cad_edge_segments", "element_edge_segments", "linear_tets", "point_normals", "select_tris",
    "selected_nodes", "surface", "surface_area", "surface_arrays", "to_grid",
]

#: TRI6 (corners 0-2, mid-edge 3:(0,1) 4:(1,2) 5:(2,0)) split into four triangles, same orientation.
TRI6_SPLIT = np.array([(0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)], dtype=np.int64)
#: The three edges of a TRI6 as (corner, corner, mid-edge node).
TRI6_EDGES = np.array([(0, 1, 3), (1, 2, 4), (2, 0, 5)], dtype=np.int64)


def _tet10_split() -> np.ndarray:
    """Eight right-handed linear tetrahedra through the corner and mid-edge nodes of a TET10."""
    split = np.array(
        [(0, 4, 6, 7), (4, 1, 5, 8), (6, 5, 2, 9), (7, 8, 9, 3),  # corner tetrahedra
         (4, 9, 5, 6), (4, 9, 6, 7), (4, 9, 7, 8), (4, 9, 8, 5)],  # inner octahedron around edge 4-9
        dtype=np.int64,
    )
    ref = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], dtype=np.float64)
    pts = np.vstack([ref, 0.5 * (ref[TET_EDGES[:, 0]] + ref[TET_EDGES[:, 1]])])
    x = pts[split]
    vol = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0])
    split[vol < 0] = split[vol < 0][:, [0, 2, 1, 3]]
    return split


#: A TET10 as eight linear tetrahedra (for clipping and slicing the volume).
TET10_SPLIT = _tet10_split()


@dataclass(frozen=True)
class SurfaceArrays:
    """The renderable surface as plain arrays. Points are undeformed positions."""

    points: np.ndarray  # (p, 3) float64, m
    node_id: np.ndarray  # (p,) int64, the mesh node behind each point
    triangles: np.ndarray  # (t, 3) int64, into points, outward
    face_id: np.ndarray  # (t,) int32, CAD face id
    body_id: np.ndarray  # (t,) int32
    tri_index: np.ndarray  # (m,) int64, the mesh TRI6 rows used

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])


def select_tris(mesh: Mesh, *, faces=None, bodies=None) -> np.ndarray:
    """Indices into ``mesh.tris`` on the given CAD faces and bodies (all when both are None)."""
    keep = np.ones(mesh.n_tris, dtype=bool)
    if faces is not None:
        keep[:] = False
        keep[mesh.face_tris(faces)] = True
    if bodies is not None:
        ids = np.atleast_1d(np.asarray(bodies, dtype=np.int32))
        missing = np.setdiff1d(ids, mesh.tet_body)
        if missing.size:
            raise InputError(f"the mesh has no body {missing.tolist()}", code="unknown_body", hint=f"bodies: {mesh.body_ids().tolist()}")
        keep &= np.isin(mesh.tet_body[mesh.tri_tet], ids)
    idx = np.flatnonzero(keep)
    if idx.size == 0:
        raise InputError("no surface triangles match the face and body selection", code="empty_selection")
    return idx


def selected_nodes(mesh: Mesh, *, faces=None, bodies=None) -> np.ndarray:
    """Sorted node ids a field is judged on: the given faces, else the given bodies, else all nodes."""
    if faces is not None:
        return np.unique(mesh.tris[select_tris(mesh, faces=faces, bodies=bodies)])
    if bodies is not None:
        select_tris(mesh, bodies=bodies)  # validates the ids
        return np.unique(mesh.tets[mesh.body_tets(bodies)])
    return np.arange(mesh.n_nodes)


def surface_arrays(mesh: Mesh, *, faces=None, bodies=None, subdivide: int = 1, split_faces: bool = True) -> SurfaceArrays:
    """The outer surface from the TRI6 triangles: four flat triangles per TRI6 (``subdivide=1``) or one."""
    if subdivide not in (0, 1):
        raise InputError("subdivide must be 0 (corners only) or 1 (four triangles per TRI6)")
    idx = select_tris(mesh, faces=faces, bodies=bodies)
    tri6 = mesh.tris[idx].astype(np.int64)
    face = mesh.tri_face[idx]
    body = mesh.tet_body[mesh.tri_tet[idx]]
    if subdivide == 1:
        flat = tri6[:, TRI6_SPLIT].reshape(-1, 3)
        reps = 4
    else:
        flat = tri6[:, :3]
        reps = 1
    face_t = np.repeat(face, reps)
    body_t = np.repeat(body, reps)
    width = np.int64(int(face.max()) + 1) if split_faces else np.int64(1)
    key = flat * width + (face_t[:, None].astype(np.int64) if split_faces else 0)
    uniq, inverse = np.unique(key.ravel(), return_inverse=True)
    node_id = uniq // width
    return SurfaceArrays(
        points=mesh.nodes[node_id], node_id=node_id, triangles=inverse.reshape(-1, 3).astype(np.int64),
        face_id=face_t.astype(np.int32), body_id=body_t.astype(np.int32), tri_index=idx,
    )


def point_normals(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Unit point normals, the area-weighted mean of the adjacent triangle normals."""
    x = points[triangles]
    n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])  # length = twice the area
    out = np.zeros((points.shape[0], 3))
    flat = triangles.ravel()
    for k in range(3):
        out[:, k] = np.bincount(flat, weights=np.repeat(n[:, k], 3), minlength=points.shape[0])
    length = np.linalg.norm(out, axis=1)
    return out / np.where(length > 0, length, 1.0)[:, None]


def surface_area(points: np.ndarray, triangles: np.ndarray) -> float:
    """Total area of flat triangles."""
    x = points[triangles]
    return float(0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1).sum())


def _edges(tri6: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All TRI6 edges as sorted corner pairs (3m, 2) and their mid-edge nodes (3m,)."""
    e = tri6[:, TRI6_EDGES]  # (m, 3, 3)
    pair = np.sort(e[:, :, :2], axis=2).reshape(-1, 2)
    return pair, e[:, :, 2].reshape(-1)


def cad_edge_segments(mesh: Mesh, tri_index: np.ndarray) -> np.ndarray:
    """Node pairs (k, 2) along CAD face boundaries and open boundaries, two segments per TRI6 edge."""
    tri6 = mesh.tris[tri_index].astype(np.int64)
    pair, mid = _edges(tri6)
    face = np.repeat(mesh.tri_face[tri_index], 3)
    order = np.lexsort((face, pair[:, 1], pair[:, 0]))
    ps, fs, ms = pair[order], face[order], mid[order]
    start = np.flatnonzero(np.r_[True, np.any(ps[1:] != ps[:-1], axis=1)])
    end = np.r_[start[1:], len(ps)] - 1
    feature = ((end - start) != 1) | (fs[start] != fs[end])
    a, b, m = ps[start[feature], 0], ps[start[feature], 1], ms[start[feature]]
    return np.vstack([np.column_stack([a, m]), np.column_stack([m, b])])


def element_edge_segments(mesh: Mesh, tri_index: np.ndarray) -> np.ndarray:
    """Node pairs (k, 2) along every TRI6 edge, each edge once, two segments per edge."""
    pair, mid = _edges(mesh.tris[tri_index].astype(np.int64))
    _, first = np.unique(pair, axis=0, return_index=True)
    a, b, m = pair[first, 0], pair[first, 1], mid[first]
    return np.vstack([np.column_stack([a, m]), np.column_stack([m, b])])


def linear_tets(mesh: Mesh, tet_index: np.ndarray | None = None) -> np.ndarray:
    """Every TET10 (or those in ``tet_index``) as eight linear tetrahedra, (8n, 4) node ids."""
    tets = mesh.tets if tet_index is None else mesh.tets[tet_index]
    return tets.astype(np.int64)[:, TET10_SPLIT].reshape(-1, 4)


def _check_field(name: str, array, n: int, what: str) -> np.ndarray:
    a = np.asarray(array)
    if a.ndim == 0 or a.shape[0] != n:
        raise InputError(f"field '{name}' has {a.shape[0] if a.ndim else 0} rows; expected one per {what} ({n})", code="bad_field_shape")
    return a.reshape(n, -1) if a.ndim > 2 else a


def to_grid(mesh: Mesh, node_fields: dict | None = None, cell_fields: dict | None = None) -> pyvista.UnstructuredGrid:
    """The volume as a PyVista grid of quadratic tetrahedra, with fields and a ``body_id`` cell array."""
    import pyvista as pv

    grid = pv.UnstructuredGrid({pv.CellType.QUADRATIC_TETRA: mesh.tets.astype(np.int64)}, mesh.nodes.copy())
    assert int(pv.CellType.QUADRATIC_TETRA) == VTK_QUADRATIC_TETRA
    grid.cell_data["body_id"] = mesh.tet_body
    for name, values in (node_fields or {}).items():
        grid.point_data[name] = _check_field(name, values, mesh.n_nodes, "node")
    for name, values in (cell_fields or {}).items():
        grid.cell_data[name] = _check_field(name, values, mesh.n_tets, "tetrahedron")
    return grid


def surface(mesh: Mesh, *, faces=None, bodies=None, subdivide: int = 1, split_faces: bool = True) -> pyvista.PolyData:
    """The outer surface as PyVista triangles with ``node_id`` and normals per point, ``face_id`` and ``body_id`` per cell."""
    import pyvista as pv

    s = surface_arrays(mesh, faces=faces, bodies=bodies, subdivide=subdivide, split_faces=split_faces)
    poly = pv.PolyData.from_regular_faces(s.points.copy(), s.triangles)
    poly.point_data["node_id"] = s.node_id
    poly.point_data.active_normals = point_normals(s.points, s.triangles)
    poly.cell_data["face_id"] = s.face_id
    poly.cell_data["body_id"] = s.body_id
    return poly
