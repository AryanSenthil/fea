"""Contact surfaces of a TET10 mesh for the explicit engine: flat facets, their sizes and node lists (host side).

Each six-node boundary triangle is split into four flat three-node facets, so the mid-edge nodes are contact
nodes like the corners. That is the usual treatment of quadratic tetrahedra in explicit codes. The facets
of a curved face are chords of it: the gap is wrong by up to the sag of a facet, ``(h / 2)^2 / (8 R)`` for an
element edge ``h`` on a surface of radius ``R`` (the tests check this for a pin in a hole).

Contact at integration points (``scheme = "points"``) uses the flat facets to find the nearest triangle only and measures
the gap to the curved six-node triangle itself; ``point_faces`` has what it needs of each triangle.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from fea.core.errors import InputError
from fea.core.mesh import TET_FACES, Mesh

#: The four flat facets of a TRI6 (corners 0-2, mid-edge nodes 3:(0,1) 4:(1,2) 5:(2,0)), same orientation as the triangle.
SUB_TRIANGLES = np.array([(0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)], dtype=np.int64)


#: The distance of a curved triangle from its flat facets, as a multiple of the sag of its worst half edge: 4/3 at the
#: middle of an equilateral facet on a sphere, with some room.
SAG_FACTOR = 1.5

#: Contact points of a six-node triangle: three on each of its four flat facets, all with the same share of its area. They
#: integrate a uniform pressure exactly on their own side, and closely enough where the borders of the elements of the other
#: side cut through (a flat contact between meshes that do not match: stress right to 1 %; REPORT.md, section 12).
POINTS_PER_FACET = 3
POINTS = 4 * POINTS_PER_FACET

#: Highest frequency squared of a flat surface under a uniform stiffness per area, times its nodal mass per area, over that
#: stiffness: 1.67 for six-node triangles with the lumped masses of ten-node tetrahedra behind them. A surface whose
#: triangles have a higher rate is treated as one with less mass.
FLAT_RATE = 1.66


@dataclass(eq=False)
class Facets:
    """Flat three-node facets of a set of mesh triangles."""

    nodes: np.ndarray  # (nf, 3) int32 mesh node numbers, normal (b - a) x (c - a) pointing out of the body
    tri: np.ndarray  # (nf,) int32 the mesh triangle each facet is part of
    height: np.ndarray  # (nf,) float64 height of the parent tetrahedron over that triangle [m]
    size: np.ndarray  # (nf,) float64 smallest height of the facet itself [m]
    sag: np.ndarray  # (nf,) float64 how far the curved triangle can lie off this flat facet [m], 0 on plane faces


def exterior_faces(mesh: Mesh, bodies: Sequence[int] | None = None) -> list[int]:
    """CAD face ids of the outer skin (of the given bodies): every tagged face that is not an interface between bodies."""
    inner: set[int] = set()
    for pair in mesh.meta.get("interfaces", []) or []:
        inner.update(int(f) for f in pair)
    inner.update(int(f) for f in mesh.meta.get("shared_faces", []) or [])
    keep = np.ones(mesh.n_tris, dtype=bool)
    if bodies is not None:
        keep = np.isin(mesh.tet_body[mesh.tri_tet], np.asarray(list(bodies), dtype=np.int64))
    return [int(f) for f in np.unique(mesh.tri_face[keep]) if int(f) not in inner]


def part_labels(mesh: Mesh) -> tuple[int, np.ndarray]:
    """Number of groups of elements that share no node with the others (the parts), and the group of every node (-1: a node
    that no element uses)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    first = np.repeat(mesh.tets[:, 0], 9)
    graph = coo_matrix((np.ones(first.size, dtype=np.int8), (first, mesh.tets[:, 1:].ravel())), shape=(mesh.n_nodes, mesh.n_nodes))
    count, label = connected_components(graph, directed=False)
    used = np.unique(label[mesh.tets[:, 0]])  # a node no element uses is a group of its own: not a part
    renumber = np.full(count, -1, dtype=np.int64)
    renumber[used] = np.arange(used.size)
    return int(used.size), renumber[label]


def face_triangles(mesh: Mesh, face_ids: Sequence[int], what: str) -> np.ndarray:
    """Indices into ``mesh.tris`` of the triangles on the given CAD faces; ``InputError`` for an id the mesh does not have."""
    ids = np.unique(np.asarray(list(face_ids), dtype=np.int64))
    if ids.size == 0:
        raise InputError(f"{what} names no faces")
    missing = np.setdiff1d(ids, mesh.tri_face)
    if missing.size:
        raise InputError(f"{what} names CAD faces the mesh does not have: {missing.tolist()}", hint="face ids are the values of mesh.tri_face")
    return np.flatnonzero(np.isin(mesh.tri_face, ids))


def tet_heights(mesh: Mesh, tri_idx: np.ndarray) -> np.ndarray:
    """Height [m] of each triangle's parent tetrahedron over that triangle, from the corner nodes."""
    tets = mesh.tets[mesh.tri_tet[tri_idx]]
    x = mesh.nodes[tets[:, :4]]
    volume = np.abs(np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0])) / 6.0
    corners = mesh.nodes[tets[np.arange(len(tets))[:, None], TET_FACES[mesh.tri_local[tri_idx]][:, :3]]]
    area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    return 3.0 * volume / np.where(area > 0.0, area, 1.0)


def facets_of(mesh: Mesh, tri_idx: np.ndarray) -> Facets:
    """The four flat facets of each of the given mesh triangles."""
    tri_idx = np.asarray(tri_idx, dtype=np.int64)
    nodes = mesh.tris[tri_idx][:, SUB_TRIANGLES].reshape(-1, 3)
    x = mesh.nodes[nodes]
    edges = np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 1], x[:, 0] - x[:, 2]], axis=1)
    longest = np.linalg.norm(edges, axis=2).max(axis=1)
    twice_area = np.linalg.norm(np.cross(edges[:, 0], -edges[:, 2]), axis=1)
    if nodes.size and not twice_area.min() > 0.0:
        raise InputError(f"{int((twice_area <= 0).sum())} contact facets have no area", hint="a surface triangle is degenerate")
    # a mid-edge node lies off the straight edge by the sag of the whole edge; each half edge has a quarter of that
    corner, middle = mesh.nodes[mesh.tris[tri_idx][:, :3]], mesh.nodes[mesh.tris[tri_idx][:, 3:6]]
    bow = np.linalg.norm(middle - 0.5 * (corner + np.roll(corner, -1, axis=1)), axis=2).max(axis=1)
    return Facets(
        nodes=nodes.astype(np.int32),
        sag=np.repeat(0.25 * SAG_FACTOR * bow, 4),
        tri=np.repeat(tri_idx, 4).astype(np.int32),
        height=np.repeat(tet_heights(mesh, tri_idx), 4),
        size=twice_area / longest,
    )


def tri6_shape(xy: np.ndarray) -> np.ndarray:
    """Quadratic shape functions (n, 6) of a six-node triangle at the coordinates ``xy`` (n, 2)."""
    x, y = np.asarray(xy, dtype=np.float64).T
    z = 1.0 - x - y
    return np.column_stack([z * (2 * z - 1), x * (2 * x - 1), y * (2 * y - 1), 4 * z * x, 4 * x * y, 4 * y * z])


def contact_points() -> np.ndarray:
    """Coordinates (POINTS, 2) of the contact points in a six-node triangle, facet by facet."""
    inner = np.full((3, 3), 1.0 / 6.0) + np.eye(3) / 2.0  # the three-point rule of degree 2
    corners = np.array([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)])
    return np.vstack([inner @ corners[facet] for facet in SUB_TRIANGLES])


@dataclass(eq=False)
class PointFaces:
    """What contact at integration points needs of the six-node triangles of one side of a pair, or of a wall."""

    tri: np.ndarray  # (nt,) the mesh triangles
    nodes: np.ndarray  # (nt, 6) mesh node numbers
    weight: np.ndarray  # (nt, POINTS) float64 area each point stands for [m^2]
    inv_area: np.ndarray  # (nt, 6) float64 one over the integral of |N| of each node over the whole side [1/m^2]
    rate: np.ndarray  # (nt,) float64 highest frequency squared of the triangle at unit stiffness per area [m^2/kg]


def point_faces(mesh: Mesh, tri_idx: np.ndarray, mass: np.ndarray) -> PointFaces:
    """The triangles ``tri_idx`` as one contact surface.

    ``rate`` bounds the contact frequency: with the nodal masses shared out among the triangles, the frequency of the surface
    under a stiffness per area ``kappa`` that nowhere is exceeded is at most ``sqrt(kappa * rate.max())``.
    """
    tri_idx = np.asarray(tri_idx, dtype=np.int64)
    nodes = mesh.tris[tri_idx].astype(np.int64)
    xy = contact_points()
    shape = tri6_shape(xy)
    x, y = xy.T
    z = 1.0 - x - y
    dx = np.column_stack([1 - 4 * z, 4 * x - 1, 0 * x, 4 * (z - x), 4 * y, -4 * y])
    dy = np.column_stack([1 - 4 * z, 0 * x, 4 * y - 1, -4 * x, 4 * x, 4 * (z - y)])
    at = mesh.nodes[nodes]
    weight = 0.5 * np.linalg.norm(np.cross(np.einsum("qi,tic->tqc", dx, at), np.einsum("qi,tic->tqc", dy, at)), axis=2) / POINTS
    part = weight @ np.abs(shape)
    total = np.zeros(mesh.n_nodes)
    np.add.at(total, nodes.reshape(-1), part.reshape(-1))
    share = np.asarray(mass, dtype=np.float64)[nodes] * part / total[nodes]  # each node's mass, among the triangles round it
    root = 1.0 / np.sqrt(share)
    matrix = np.einsum("tq,qi,qj->tij", weight, shape, shape) * root[:, :, None] * root[:, None, :]
    rate = np.linalg.eigvalsh(matrix)[:, -1] if len(tri_idx) else np.zeros(0)
    return PointFaces(tri=tri_idx, nodes=nodes, weight=weight, inv_area=1.0 / total[nodes], rate=rate)


def corner_areas(mesh: Mesh) -> np.ndarray:
    """Mean area [m^2] of the surface triangles round each corner node (n_nodes,), 0 elsewhere: a measure of the local mesh size."""
    corners = mesh.tris[:, :3].astype(np.int64)
    x = mesh.nodes[corners]
    area = 0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
    total = np.bincount(corners.reshape(-1), np.repeat(area, 3), mesh.n_nodes)
    return total / np.maximum(np.bincount(corners.reshape(-1), minlength=mesh.n_nodes), 1)


def neighbour_depth(facet_nodes: np.ndarray, depth: np.ndarray, n_nodes: int) -> np.ndarray:
    """For each facet: the largest ``depth`` among the facets that share a node with it (itself included).

    The search uses it as the distance up to which a facet is listed. A node beside a convex edge is behind one of
    the two faces and in front of the other; if only the first one were listed (its cut-off depth can be the
    larger one) the node would be taken for one that is inside the body.
    """
    at_node = np.zeros(n_nodes)
    np.maximum.at(at_node, facet_nodes.reshape(-1), np.repeat(depth, 3))
    return at_node[facet_nodes].max(axis=1) if len(facet_nodes) else np.zeros(0)


def rim_flags(facet_nodes: np.ndarray) -> np.ndarray:
    """Bit flags (nf,) of the parts of each facet that lie on the rim of the surface the facets form.

    Bits 0 to 2: corner a, b, c is on the rim. Bits 3 to 5: edge a-b, a-c, b-c belongs to no other facet. The
    order matches the region codes of the closest-point routine in the kernels (region ``r`` is bit ``r - 1``).
    """
    nf = len(facet_nodes)
    if nf == 0:
        return np.zeros(0, np.int32)
    local = np.array([(0, 1), (0, 2), (1, 2)])  # edges in the order a-b, a-c, b-c
    edges = np.sort(facet_nodes[:, local].reshape(-1, 2).astype(np.int64), axis=1)
    _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    open_edge = (counts[inverse.reshape(-1)] == 1).reshape(nf, 3)
    rim_nodes = np.unique(facet_nodes[:, local][open_edge])
    on_rim = np.isin(facet_nodes, rim_nodes)
    weights = np.array([1, 2, 4, 8, 16, 32])
    return (np.hstack([on_rim, open_edge]) * weights).sum(axis=1).astype(np.int32)


def node_sizes(mesh: Mesh, nodes: np.ndarray) -> np.ndarray:
    """A length [m] for each of the given surface nodes: the smallest facet height among the facets that touch it."""
    facets = facets_of(mesh, np.arange(mesh.n_tris))
    best = np.full(mesh.n_nodes, np.inf)
    np.minimum.at(best, facets.nodes.reshape(-1), np.repeat(facets.size, 3))
    out = best[np.asarray(nodes, dtype=np.int64)]
    if out.size and not np.isfinite(out).all():
        raise InputError("a wall was given nodes that are not on the surface of the mesh")
    return out


def ring_neighbours(facet_nodes: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each node in ``nodes``: itself and every node that shares a facet with it, as a CSR list (offsets, items).

    Used by self-contact: a node is never tested against a facet that holds it or one of these neighbours.
    """
    pairs = np.concatenate([facet_nodes[:, [0, 1]], facet_nodes[:, [1, 2]], facet_nodes[:, [2, 0]]]).astype(np.int64)
    both = np.concatenate([pairs, pairs[:, ::-1], np.column_stack([nodes, nodes]).astype(np.int64)])
    both = np.unique(both, axis=0)
    wanted = np.asarray(nodes, dtype=np.int64)
    start = np.searchsorted(both[:, 0], wanted, side="left")
    counts = np.searchsorted(both[:, 0], wanted, side="right") - start
    offsets = np.zeros(len(wanted) + 1, dtype=np.int32)
    np.cumsum(counts, out=offsets[1:])
    within = np.arange(int(offsets[-1])) - np.repeat(offsets[:-1], counts)  # position inside each node's run
    return offsets, both[np.repeat(start, counts) + within, 1].astype(np.int32)
