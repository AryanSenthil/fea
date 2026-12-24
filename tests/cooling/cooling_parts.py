"""Parts built from blocks for the cooling tests: a mesh and the CAD model that belongs to it."""

import numpy as np
from cooling_models import model_of
from scipy import ndimage

from fea.core.geometry import BodyInfo, FaceInfo, GeometryModel
from fea.core.mesh import Mesh, boundary_tris
from fea.core.testing import _KUHN, tet4_to_tet10


def block_part(xs, ys, zs, body) -> tuple[Mesh, GeometryModel]:
    """Mesh and CAD model of a part made of grid cells. ``body[i, j, k]`` is the body id of a cell, 0 for none.

    A face is a connected flat patch of one body's surface; touching bodies share nodes and each has its own face
    there, as in the platform's Gmsh meshes. For one full box the faces are 1..6 as in ``box_mesh``.
    """
    grid = [np.asarray(v, dtype=float) for v in (xs, ys, zs)]
    body = np.asarray(body, dtype=int)
    shape = np.array(body.shape)
    around = np.pad(body, 1)
    face_of = np.zeros((*body.shape, 3, 2), dtype=int)
    faces = []
    for b in range(1, body.max() + 1):
        for axis in range(3):
            for side in range(2):
                neighbour = np.roll(around, 1 - 2 * side, axis=axis)[1:-1, 1:-1, 1:-1]
                skin = (body == b) & (neighbour != b)
                for layer in range(shape[axis]):
                    patch, n = ndimage.label(np.take(skin, layer, axis=axis))
                    for m in range(1, n + 1):
                        cells = np.argwhere(patch == m)
                        cells = np.insert(cells, axis, layer, axis=1)
                        low = np.column_stack([grid[d][cells[:, d]] for d in range(3)])
                        high = np.column_stack([grid[d][cells[:, d] + 1] for d in range(3)])
                        low[:, axis] = high[:, axis] = grid[axis][layer + side]
                        area = np.prod(np.delete(high - low, axis, axis=1), axis=1)
                        normal = [0.0] * 3
                        normal[axis] = 2.0 * side - 1.0
                        faces.append(FaceInfo(
                            id=len(faces) + 1, body=b, surface_type="plane", area=float(area.sum()), n_edges=4, normal=tuple(normal),
                            centroid=tuple((area @ (low + high) / 2 / area.sum()).tolist()),
                            bbox=(*low.min(axis=0).tolist(), *high.max(axis=0).tolist())))
                        face_of[(*cells.T, axis, side)] = len(faces)
    cells = np.argwhere(body > 0)
    corners = cells[:, None, :] + np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
    number = np.ravel_multi_index(np.moveaxis(corners, 2, 0), tuple(shape + 1))
    used, tet4 = np.unique(number[:, _KUHN].reshape(-1, 4), return_inverse=True)
    points = np.column_stack([grid[d][i] for d, i in enumerate(np.unravel_index(used, tuple(shape + 1)))])
    tet4 = tet4.reshape(-1, 4)
    x = points[tet4]
    flip = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0]) < 0
    tet4[flip] = tet4[flip][:, [0, 2, 1, 3]]
    nodes, tets = tet4_to_tet10(points, tet4)
    owner = body[tuple(cells.T)].repeat(6)
    parts = []
    for b in range(1, body.max() + 1):
        mine = np.flatnonzero(owner == b)
        tris, tet, local = boundary_tris(tets[mine])
        parts.append((tris, mine[tet], local))
    tris, tri_tet, tri_local = (np.concatenate(p) for p in zip(*parts, strict=True))
    t = nodes[tris[:, :3]]
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    axis = np.abs(normal).argmax(axis=1)
    side = (normal[np.arange(len(axis)), axis] > 0).astype(int)
    mesh = Mesh(nodes=nodes, tets=tets, tet_body=owner, tris=tris, tri_face=face_of[(*cells[tri_tet // 6].T, axis, side)],
                tri_tet=tri_tet, tri_local=tri_local, meta={"mesher": "block_part", "curved": False})
    mesh.validate()
    model = model_of(faces)
    volume = np.prod([np.diff(grid[d])[cells[:, d]] for d in range(3)], axis=0)
    bodies = []
    for b in range(1, body.max() + 1):
        own = [f for f in faces if f.body == b]
        box = np.array([f.bbox for f in own])
        bodies.append(BodyInfo(id=b, volume=float(volume[body[tuple(cells.T)] == b].sum()), centroid=(0, 0, 0),
                               bbox=(*box[:, :3].min(axis=0).tolist(), *box[:, 3:].max(axis=0).tolist()), face_ids=[f.id for f in own]))
    return mesh, model.model_copy(update={"bodies": bodies})


def plate_fin_part(*, width, length, height, thickness, count, base, across=1, along=4, up=4) -> tuple[Mesh, GeometryModel]:
    """A plate-fin heat sink: fins across x, air along y, fin tips up (+z), outer fins at the edges of the base."""
    gap = (width - count * thickness) / (count - 1)
    steps = np.array([thickness, gap] * count)[:-1]
    xs = np.concatenate([[0.0], np.cumsum(np.repeat(steps / across, across))])
    zs = np.concatenate([[0.0, base], base + height * np.arange(1, up + 1) / up])
    body = np.ones((xs.size - 1, along, zs.size - 1), dtype=int)
    is_gap = np.repeat(np.arange(steps.size) % 2 == 1, across)
    body[is_gap, :, 1:] = 0
    return block_part(xs, np.linspace(0.0, length, along + 1), zs, body)


def faces_with(model: GeometryModel, normal, *, at: float | None = None) -> list[int]:
    """Ids of the faces with this normal, and this position along it."""
    axis = int(np.argmax(np.abs(normal)))
    return [f.id for f in model.faces if np.dot(f.normal, normal) > 0.99 and (at is None or abs(f.centroid[axis] - at) < 1e-9)]
