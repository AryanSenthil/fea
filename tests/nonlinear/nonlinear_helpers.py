"""Shared helpers for the nonlinear tests: loads, supports and a mapped cylinder mesh, all from ``box_mesh``."""

from __future__ import annotations

import numpy as np

from fea.core.mesh import Mesh
from fea.core.testing import box_mesh
from fea.fem.elemgeom import tri_geometry
from fea.fem.shape import tri_rule_degree


def face_dofs(mesh: Mesh, face: int, component: int) -> np.ndarray:
    """Degrees of freedom ``component`` (0, 1, 2) of every node on a tagged face."""
    return 3 * mesh.face_nodes(face).astype(np.int64) + component


def traction_vector(mesh: Mesh, face: int, traction) -> np.ndarray:
    """Consistent nodal forces (n_dof,) of a uniform traction vector [Pa] on a face."""
    tris = mesh.tris[mesh.face_tris(face)]
    pts, wts = tri_rule_degree(4)
    shape, wda, _, _ = tri_geometry(mesh.nodes, tris, pts, wts)
    share = np.einsum("tq,qa->ta", wda, shape)  # integral of each shape function
    f = np.zeros((mesh.n_nodes, 3))
    for k in range(3):
        np.add.at(f[:, k], tris.reshape(-1), (share * traction[k]).reshape(-1))
    return f.reshape(-1)


def pressure_vector(mesh: Mesh, face: int, pressure: float) -> np.ndarray:
    """Consistent nodal forces (n_dof,) of a pressure [Pa] pushing into the body on a (possibly curved) face."""
    tris = mesh.tris[mesh.face_tris(face)]
    pts, wts = tri_rule_degree(6)
    shape, wda, normal, _ = tri_geometry(mesh.nodes, tris, pts, wts)
    contrib = -pressure * np.einsum("tq,tqi,qa->tai", wda, normal, shape)  # (nt, 6, 3)
    f = np.zeros((mesh.n_nodes, 3))
    for k in range(3):
        np.add.at(f[:, k], tris.reshape(-1), contrib[:, :, k].reshape(-1))
    return f.reshape(-1)


def face_area(mesh: Mesh, face: int) -> float:
    tris = mesh.tris[mesh.face_tris(face)]
    pts, wts = tri_rule_degree(4)
    return float(tri_geometry(mesh.nodes, tris, pts, wts)[1].sum())


def uniaxial_supports(mesh: Mesh) -> np.ndarray:
    """Sliding supports on the three faces through the origin: a statically determinate uniaxial setup."""
    return np.concatenate([face_dofs(mesh, 1, 0), face_dofs(mesh, 3, 1), face_dofs(mesh, 5, 2)])


def quarter_cylinder(inner: float, outer: float, height: float, divisions: tuple[int, int, int]) -> Mesh:
    """A quarter of a thick-walled cylinder, mapped from ``box_mesh`` (all nodes on true arcs).

    Faces: 1 inner radius, 2 outer radius, 3 the plane y = 0, 4 the plane x = 0, 5 and 6 the ends z = 0, height.
    """
    box = box_mesh((1.0, 1.0, 1.0), divisions)
    r = inner + (outer - inner) * box.nodes[:, 0]
    theta = 0.5 * np.pi * box.nodes[:, 1]
    nodes = np.column_stack([r * np.cos(theta), r * np.sin(theta), height * box.nodes[:, 2]])
    on_y1 = np.unique(box.tris[box.tri_face == 4])
    nodes[on_y1, 0] = 0.0  # cos(pi/2) is not exactly zero
    on_y0 = np.unique(box.tris[box.tri_face == 3])
    nodes[on_y0, 1] = 0.0
    mesh = Mesh(nodes=nodes, tets=box.tets, tet_body=box.tet_body, tris=box.tris, tri_face=box.tri_face,
                tri_tet=box.tri_tet, tri_local=box.tri_local, meta={"mesher": "quarter_cylinder"})
    mesh.validate()
    return mesh


def rotation_matrix(axis, angle: float) -> np.ndarray:
    """Rotation by ``angle`` (rad) about ``axis`` (Rodrigues)."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def rotated_mesh(mesh: Mesh, r: np.ndarray) -> Mesh:
    """The same mesh with every node turned by the rotation ``r`` about the origin (face tags kept)."""
    out = Mesh(nodes=mesh.nodes @ r.T, tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face,
               tri_tet=mesh.tri_tet, tri_local=mesh.tri_local, meta=dict(mesh.meta))
    out.validate()
    return out


def faces(*ids: int):
    """A resolved face selector."""
    from fea.core.geometry import FacesById

    return FacesById(ids=sorted(ids))


def assigned(material, body: int = 1):
    """A resolved material assignment for one body."""
    from fea.core.geometry import BodiesById
    from fea.core.study import MaterialAssignment

    return MaterialAssignment(bodies=BodiesById(ids=[body]), material=material)


def resolved_case_study(study, face_ids: dict[str, int], body: int = 1):
    """A benchmark case's study with its named faces replaced by the face ids of a test mesh, one body."""
    from fea.core.geometry import BodiesById, FacesById

    def by_id(selector) -> FacesById:
        return FacesById(ids=[face_ids[name] for name in selector.names])

    return study.model_copy(update={
        "materials": [m.model_copy(update={"bodies": BodiesById(ids=[body])}) for m in study.materials],
        "supports": [s.model_copy(update={"faces": by_id(s.faces)}) for s in study.supports],
        "loads": [load.model_copy(update={"faces": by_id(load.faces)}) for load in study.loads],
    })


def _tagged_box(points: np.ndarray, tet4: np.ndarray, size: tuple[float, float, float], meta: dict) -> Mesh:
    """A TET10 mesh of the box ``0..size`` from corner points and 4-node tetrahedra, faces tagged as ``box_mesh`` does."""
    from fea.core.mesh import boundary_tris
    from fea.core.testing import tet4_to_tet10

    nodes, tets = tet4_to_tet10(points, tet4)
    tris, tri_tet, tri_local = boundary_tris(tets)
    centroid = nodes[tris[:, :3]].mean(axis=1)
    tol = 1e-9 * max(size)
    tri_face = np.zeros(len(tris), dtype=np.int32)
    for axis, length in enumerate(size):
        tri_face[np.abs(centroid[:, axis]) < tol] = 2 * axis + 1
        tri_face[np.abs(centroid[:, axis] - length) < tol] = 2 * axis + 2
    mesh = Mesh(nodes=nodes, tets=tets, tet_body=np.ones(len(tets), dtype=np.int32), tris=tris, tri_face=tri_face,
                tri_tet=tri_tet, tri_local=tri_local, meta=meta)
    mesh.validate()
    return mesh


def mirrored_box(size: tuple[float, float, float], divisions: tuple[int, int, int]) -> Mesh:
    """A box mesh that is its own mirror image in the plane ``y = size[1] / 2`` (``divisions[1]`` cells on each side).

    ``box_mesh`` splits every cell the same way, so its mesh has no mirror plane and bends a little under a
    centred load. This one is a half box and its reflection, joined on the mid-plane: a perfect column stays straight.
    """
    half = box_mesh((size[0], 0.5 * size[1], size[2]), divisions)
    corners = np.unique(half.tets[:, :4])
    renumber = np.full(half.n_nodes, -1, dtype=np.int64)
    renumber[corners] = np.arange(corners.size)
    points = half.nodes[corners] + np.array([0.0, 0.5 * size[1], 0.0])  # the half above the mid-plane
    tet4 = renumber[half.tets[:, :4]]
    mirror = points * np.array([1.0, -1.0, 1.0]) + np.array([0.0, size[1], 0.0])
    both = np.vstack([points, mirror])
    key = np.round(both / (1e-9 * max(size))).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    joined = np.vstack([inverse[tet4], inverse[tet4[:, [0, 2, 1, 3]] + len(points)]])  # the reflection turns a tetrahedron over
    return _tagged_box(both[first], joined, size, {"mesher": "mirrored_box", "size": list(size), "curved": False})


def sheared_mesh(mesh: Mesh, slope: float) -> Mesh:
    """The same mesh with ``y`` raised by ``slope * x``: a box becomes an inclined bar whose end faces stay vertical."""
    nodes = mesh.nodes.copy()
    nodes[:, 1] += slope * nodes[:, 0]
    out = Mesh(nodes=nodes, tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face,
               tri_tet=mesh.tri_tet, tri_local=mesh.tri_local, meta=dict(mesh.meta))
    out.validate()
    return out
