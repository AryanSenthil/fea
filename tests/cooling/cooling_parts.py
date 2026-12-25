"""Parts built from blocks for the cooling tests: a mesh and the CAD model that belongs to it."""

import numpy as np
from cooling_models import model_of
from scipy import ndimage

from fea.core.geometry import BodyInfo, FaceInfo, GeometryModel
from fea.core.mesh import TET_EDGES, Mesh, boundary_tris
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


def rotation(axis, degrees: float) -> np.ndarray:
    """The matrix that turns points about an axis through the origin by an angle (Rodrigues' formula)."""
    k = np.asarray(axis, dtype=float)
    k = k / np.linalg.norm(k)
    cross = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    angle = np.radians(degrees)
    return np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * cross @ cross


def reshaped(mesh: Mesh, model: GeometryModel, move) -> tuple[Mesh, GeometryModel]:
    """A part with its corner nodes moved by ``move`` (points (n, 3) -> points (n, 3)), and the CAD model that belongs to it.

    Mid-edge nodes go to the middle of their edges. Area, normal, middle and bounding box of every face are measured
    anew on its triangles, as a CAD kernel would report them for the moved part; ``move`` must keep flat faces flat.
    """
    nodes = np.array(mesh.nodes)
    corners = np.unique(mesh.tets[:, :4])
    nodes[corners] = move(mesh.nodes[corners])
    ends = mesh.tets[:, TET_EDGES]
    nodes[mesh.tets[:, 4:]] = 0.5 * (nodes[ends[..., 0]] + nodes[ends[..., 1]])
    moved = Mesh(nodes=nodes, tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face, tri_tet=mesh.tri_tet,
                 tri_local=mesh.tri_local, meta=dict(mesh.meta))
    moved.validate()
    area, normal = moved.tri_areas_normals()
    middle = nodes[mesh.tris[:, :3]].mean(axis=1)
    faces = []
    for f in model.faces:
        own = np.flatnonzero(mesh.tri_face == f.id)
        x = nodes[mesh.tris[own, :3]].reshape(-1, 3)
        n = area[own] @ normal[own]
        faces.append(f.model_copy(update={
            "area": float(area[own].sum()), "normal": tuple((n / np.linalg.norm(n)).tolist()),
            "centroid": tuple((area[own] @ middle[own] / area[own].sum()).tolist()), "bbox": (*x.min(axis=0).tolist(), *x.max(axis=0).tolist())}))
    bodies = []
    for b in model.bodies:
        x = nodes[np.unique(mesh.tets[mesh.tet_body == b.id])]
        bodies.append(b.model_copy(update={"bbox": (*x.min(axis=0).tolist(), *x.max(axis=0).tolist())}))
    return moved, model.model_copy(update={"faces": faces, "bodies": bodies, "bbox": (*nodes.min(axis=0).tolist(), *nodes.max(axis=0).tolist())})


def turned(mesh: Mesh, model: GeometryModel, matrix: np.ndarray) -> tuple[Mesh, GeometryModel]:
    """A part turned about the origin by a rotation matrix."""
    return reshaped(mesh, model, lambda x: x @ np.asarray(matrix).T)


def turned_air(kind, matrix, **given):
    """An environment (of the model or of the contract) whose gravity and air stream are turned with a part."""
    given = dict(given)
    given["gravity"] = tuple((matrix @ np.array(given.get("gravity", (0.0, 0.0, -9.80665)))).tolist())
    if "velocity" in given:
        given["velocity"] = tuple((matrix @ np.array(given["velocity"])).tolist())
    return kind(**given)


def pin_in_a_pocket() -> tuple[Mesh, GeometryModel]:
    """A square pocket as wide as it is long, 30 mm, with a square pin in the middle."""
    body = np.ones((5, 5, 3), dtype=int)
    body[1:4, 1:4, 1:] = 0
    body[2, 2, 1:] = 1
    return block_part(np.linspace(0, 0.05, 6), np.linspace(0, 0.05, 6), np.linspace(0, 0.03, 4), body)
