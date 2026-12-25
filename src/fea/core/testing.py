"""Small meshes for tests that need no CAD kernel or mesher."""

from __future__ import annotations

import numpy as np

from fea.core.geometry import BodyInfo, FaceInfo, GateReport, GeometryModel
from fea.core.mesh import TET_EDGES, Mesh, boundary_tris

#: Face ids of ``box_mesh``: the six planes of the box.
BOX_FACES = {"x0": 1, "x1": 2, "y0": 3, "y1": 4, "z0": 5, "z1": 6}

# Kuhn split of the unit cube into six tetrahedra that all share the diagonal 0-6.
# Cube corners: 0:(0,0,0) 1:(1,0,0) 2:(1,1,0) 3:(0,1,0) 4:(0,0,1) 5:(1,0,1) 6:(1,1,1) 7:(0,1,1)
_KUHN = np.array(
    [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)],
    dtype=np.int64,
)


def tet4_to_tet10(points: np.ndarray, tet4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Add straight mid-edge nodes to a 4-node tetrahedral mesh."""
    tet4 = np.asarray(tet4, dtype=np.int64)
    pairs = np.sort(tet4[:, TET_EDGES], axis=2).reshape(-1, 2)  # (6n, 2)
    edges, inverse = np.unique(pairs, axis=0, return_inverse=True)
    mid = 0.5 * (points[edges[:, 0]] + points[edges[:, 1]])
    nodes = np.vstack([points, mid])
    tets = np.hstack([tet4, len(points) + inverse.reshape(-1, 6)])
    return nodes, tets


def box_mesh(
    size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    divisions: tuple[int, int, int] = (2, 2, 2),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    body: int = 1,
) -> Mesh:
    """A structured TET10 mesh of a box. Faces are tagged 1..6 as in ``BOX_FACES``."""
    nx, ny, nz = divisions
    lx, ly, lz = size
    xs, ys, zs = (np.linspace(0.0, l, n + 1) for l, n in ((lx, nx), (ly, ny), (lz, nz)))
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    points = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    def nid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    i, j, k = i.ravel(), j.ravel(), k.ravel()
    cube = np.column_stack(
        [nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
         nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]
    )
    tet4 = cube[:, _KUHN].reshape(-1, 4)
    # make every tetrahedron right-handed
    x = points[tet4]
    vol = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0])
    flip = vol < 0
    tet4[flip] = tet4[flip][:, [0, 2, 1, 3]]

    nodes, tets = tet4_to_tet10(points, tet4)
    tris, tri_tet, tri_local = boundary_tris(tets)
    centroid = nodes[tris[:, :3]].mean(axis=1)
    tol = 1e-9 * max(lx, ly, lz)
    tri_face = np.zeros(len(tris), dtype=np.int32)
    for axis, length in enumerate((lx, ly, lz)):
        tri_face[np.abs(centroid[:, axis]) < tol] = 2 * axis + 1
        tri_face[np.abs(centroid[:, axis] - length) < tol] = 2 * axis + 2
    assert tri_face.min() >= 1
    nodes = nodes + np.asarray(origin, dtype=np.float64)
    mesh = Mesh(
        nodes=nodes, tets=tets, tet_body=np.full(len(tets), body, dtype=np.int32),
        tris=tris, tri_face=tri_face, tri_tet=tri_tet, tri_local=tri_local,
        meta={"mesher": "box_mesh", "size": list(size), "divisions": list(divisions), "curved": False},
    )
    mesh.validate()
    return mesh


def box_geometry(size: tuple[float, float, float], names: dict[int, str] | None = None) -> GeometryModel:
    """A stand-in geometry of the box that ``box_mesh`` meshes: the same face ids, no CAD file. ``names`` gives faces a name."""
    rows, volume = [], float(np.prod(size))
    for axis in range(3):
        for side in range(2):
            low, high, normal = [0.0] * 3, list(size), [0.0] * 3
            low[axis] = high[axis] = side * size[axis]
            normal[axis] = 2.0 * side - 1.0
            face = 2 * axis + side + 1
            rows.append(FaceInfo(id=face, body=1, name=(names or {}).get(face), surface_type="plane", area=volume / size[axis],
                                 centroid=tuple((a + b) / 2 for a, b in zip(low, high, strict=True)), bbox=(*low, *high),
                                 normal=tuple(normal), n_edges=4))
    bbox = (0.0, 0.0, 0.0, *size)
    body = BodyInfo(id=1, volume=volume, centroid=tuple(s / 2 for s in size), bbox=bbox, face_ids=[f.id for f in rows])
    return GeometryModel(id="box", name="box", source_path="", source_sha256="", length_unit="m", unit_scale_to_m=1.0, bodies=[body], faces=rows,
                         gate=GateReport(passed=True, checks=[]), brep_path="", bbox=bbox)
