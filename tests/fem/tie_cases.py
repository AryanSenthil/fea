"""Meshes and studies shared by the tie tests. This file holds no tests.

``two_blocks`` is the pair the tie design was measured on: body 1 (faces 1 to 6) under body 2 (faces 7 to 12),
with separate nodes and, by default, meshes that do not match across the joint (face 6 against face 11).
``cone`` makes a body whose base is any flat triangulation, for joints a box cannot give: single facets, cut
corners, slivers, random meshes.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from scipy.spatial import Delaunay

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material
from fea.core.mesh import TET_EDGES, Mesh, boundary_tris
from fea.core.study import Contact, MaterialAssignment, StudySpec
from fea.core.testing import box_mesh, tet4_to_tet10
from fea.fem import ties

STEEL = Material(name="steel", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0)
#: The joint of ``two_blocks``: top of the lower block, bottom of the upper block.
LOWER_TOP, UPPER_BOTTOM = 6, 11
#: The joint of two ``cone`` bodies made with ``base_face`` 1 and 3.
CONE_A, CONE_B = 1, 3


# ------------------------------------------------------------------------------------------------ meshes
def merge_meshes(parts: list[Mesh]) -> Mesh:
    """Join meshes that share no nodes into one ``Mesh``; face ids must already be distinct."""
    nodes, tets, tet_body, tris, tri_face, tri_tet, tri_local = [], [], [], [], [], [], []
    node_offset = tet_offset = 0
    for part in parts:
        nodes.append(part.nodes)
        tets.append(part.tets + node_offset)
        tet_body.append(part.tet_body)
        tris.append(part.tris + node_offset)
        tri_face.append(part.tri_face)
        tri_tet.append(part.tri_tet + tet_offset)
        tri_local.append(part.tri_local)
        node_offset += part.n_nodes
        tet_offset += part.n_tets
    mesh = Mesh(
        nodes=np.vstack(nodes), tets=np.vstack(tets), tet_body=np.concatenate(tet_body),
        tris=np.vstack(tris), tri_face=np.concatenate(tri_face), tri_tet=np.concatenate(tri_tet),
        tri_local=np.concatenate(tri_local), meta={"mesher": "merge_meshes"},
    )
    mesh.validate()
    return mesh


def shift_faces(mesh: Mesh, offset: int) -> Mesh:
    """The same mesh with every CAD face id raised by ``offset``."""
    return dataclasses.replace(mesh, tri_face=mesh.tri_face + offset, meta=dict(mesh.meta))


def two_blocks(side: float = 0.02, height: float = 0.01, lower=(2, 2, 1), upper=(3, 3, 1), gap: float = 0.0,
               shift=(0.0, 0.0)) -> Mesh:
    """Two stacked blocks with separate nodes: body 1 (faces 1-6) below body 2 (faces 7-12).

    The joint is face 6 (top of the lower block) against face 11 (bottom of the upper block). ``gap`` lifts the
    upper block, ``shift`` moves it sideways in x and y.
    """
    low = box_mesh((side, side, height), lower, body=1)
    up = shift_faces(box_mesh((side, side, height), upper, origin=(shift[0], shift[1], height + gap), body=2), 6)
    return merge_meshes([low, up])


def three_blocks(side: float = 0.02, height: float = 0.01) -> Mesh:
    """Three blocks that meet at an edge: body 1 (faces 1-6) below body 2 (faces 7-12, the finer mesh), and body 3
    (faces 13-18) beside body 2. Body 2 touches body 1 with its face 11 and body 3 with its face 8; these two
    faces share the nodes of one edge."""
    low = box_mesh((side, side, height), (2, 2, 1), body=1)
    mid = shift_faces(box_mesh((side, side, height), (3, 3, 1), origin=(0.0, 0.0, height), body=2), 6)
    beside = shift_faces(box_mesh((side, side, height), (2, 2, 1), origin=(side, 0.0, height), body=3), 12)
    return merge_meshes([low, mid, beside])


def wedge(far: float, side: float = 0.02, height: float = 0.01) -> Mesh:
    """``two_blocks`` with the upper block turned about the edge x = 0 of the joint, so that the gap grows from zero there
    to ``far`` at the other end."""
    base = two_blocks(side, height)
    turn = rotation((0.0, 1.0, 0.0), -np.arctan(far / side))
    hinge = np.array([0.0, 0.0, height])
    return moved(base, turn, hinge - turn @ hinge, nodes=np.unique(base.tets[base.tet_body == 2]))


def corner_joint(side: float = 0.02) -> Mesh:
    """``three_blocks`` with bodies 1 and 3 sharing the nodes of the edge where they meet: together they are a step, and
    body 2 stands in its corner. Faces 11 and 8 of body 2 lie on faces 6 and 13 of the step."""
    mesh = three_blocks(side)
    step = np.zeros(mesh.n_nodes, dtype=bool)
    step[mesh.tets[mesh.tet_body != 2]] = True
    return welded(mesh, where=lambda x: step)


def bent_strips(radius: float, lower: int = 40, upper: int = 60, *, curved: bool = False) -> Mesh:
    """Two strips 0.2 m long bent onto a cylinder: their joint (face 6 under face 11) lies on ``radius``, with ``lower``
    and ``upper`` facets along the arc. The elements have straight edges unless ``curved``."""
    length, height = 0.2, 0.01
    low = box_mesh((length, 0.02, height), (lower, 2, 1), body=1)
    up = shift_faces(box_mesh((length, 0.02, height), (upper, 3, 1), origin=(0.0, 0.0, height), body=2), 6)
    mesh = merge_meshes([low, up])
    angle, r = mesh.nodes[:, 0] / radius, radius + mesh.nodes[:, 2] - height
    nodes = np.column_stack([r * np.sin(angle), mesh.nodes[:, 1], r * np.cos(angle)])
    if not curved:
        nodes[mesh.tets[:, 4:]] = nodes[mesh.tets[:, TET_EDGES]].mean(axis=2)
    return dataclasses.replace(mesh, nodes=nodes, meta=dict(mesh.meta))


def small_on_big(side: float = 0.02, height: float = 0.01) -> Mesh:
    """A small block (body 2, faces 7-12) in the middle of the top of a big one (body 1, faces 1-6) whose mesh is the
    finer one: face 11 lies fully on face 6, face 6 only partly on face 11."""
    low = box_mesh((side, side, height), (6, 6, 1), body=1)
    up = box_mesh((side / 2, side / 2, height), (2, 2, 1), origin=(side / 4, side / 4, height), body=2)
    return merge_meshes([low, shift_faces(up, 6)])


def welded(mesh: Mesh, where=None) -> Mesh:
    """The same mesh with coincident nodes merged: a joint of matching meshes becomes one mesh.

    ``where(nodes) -> mask`` limits the merge to the nodes it marks; the others stay separate.
    """
    key = np.round(mesh.nodes / 1e-9).astype(np.int64)
    if where is not None:  # a node that is not marked gets a key of its own
        own = np.where(np.asarray(where(mesh.nodes), dtype=bool), 0, np.arange(1, mesh.n_nodes + 1))
        key = np.column_stack([key, own])
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    return dataclasses.replace(mesh, nodes=mesh.nodes[first], tets=inverse[mesh.tets], tris=inverse[mesh.tris])


def rotation(axis, angle: float) -> np.ndarray:
    """Rotation matrix about ``axis`` by ``angle`` in radians (Rodrigues)."""
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    cross = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * cross @ cross


def moved(mesh: Mesh, turn: np.ndarray | None = None, offset=(0.0, 0.0, 0.0), nodes: np.ndarray | None = None) -> Mesh:
    """The same mesh after a rigid motion ``x -> turn @ x + offset``, of all nodes or only of ``nodes``."""
    turn = np.eye(3) if turn is None else np.asarray(turn, dtype=np.float64)
    new = mesh.nodes.copy()
    which = slice(None) if nodes is None else nodes
    new[which] = mesh.nodes[which] @ turn.T + np.asarray(offset, dtype=np.float64)
    return dataclasses.replace(mesh, nodes=new, meta=dict(mesh.meta))


def cone(points, triangles, apex, body: int = 1, base_face: int = CONE_A) -> Mesh:
    """A body over a flat triangulation: every triangle of the base makes one tetrahedron with the apex.

    ``points`` (n, 2) lie in the plane z = 0 and ``triangles`` (m, 3) index them; ``apex`` (x, y, z) must not
    lie in that plane. The base gets the CAD face id ``base_face`` and all other faces ``base_face + 1``.
    """
    points = np.asarray(points, dtype=np.float64)
    corners = np.vstack([np.column_stack([points, np.zeros(len(points))]), np.asarray(apex, dtype=np.float64)[None, :]])
    triangles = np.asarray(triangles, dtype=np.int64)
    tet4 = np.column_stack([triangles, np.full(len(triangles), len(points), dtype=np.int64)])
    x = corners[tet4]
    volume = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0])
    tet4[volume < 0] = tet4[volume < 0][:, [0, 2, 1, 3]]
    nodes, tets = tet4_to_tet10(corners, tet4)
    tris, tri_tet, tri_local = boundary_tris(tets)
    on_base = (tris[:, :3] < len(points)).all(axis=1)
    mesh = Mesh(
        nodes=nodes, tets=tets, tet_body=np.full(len(tets), body, dtype=np.int32), tris=tris,
        tri_face=np.where(on_base, base_face, base_face + 1).astype(np.int32), tri_tet=tri_tet, tri_local=tri_local,
        meta={"mesher": "cone"},
    )
    mesh.validate()
    return mesh


def cone_pair(points_a, triangles_a, points_b, triangles_b, gap: float = 0.0, height: float = 1.0) -> Mesh:
    """Two ``cone`` bodies base to base: body 1 (base face ``CONE_A``) hangs below z = 0, body 2 (base face
    ``CONE_B``) stands on it, lifted by ``gap``."""
    a = cone(points_a, triangles_a, _apex(points_a, -height), body=1, base_face=CONE_A)
    b = cone(points_b, triangles_b, _apex(points_b, height), body=2, base_face=CONE_B)
    return merge_meshes([a, moved(b, offset=(0.0, 0.0, gap))])


def _apex(points, height: float) -> tuple[float, float, float]:
    centre = np.asarray(points, dtype=np.float64).mean(axis=0)
    return float(centre[0]), float(centre[1]), height


# ----------------------------------------------------------------------------------------------- studies
def faces(*ids: int) -> FacesById:
    """A resolved face selector."""
    return FacesById(ids=list(ids))


def bonded(a=(LOWER_TOP,), b=(UPPER_BOTTOM,)) -> Contact:
    """A bonded contact between two face sets (by default the joint of ``two_blocks``)."""
    return Contact(kind="bonded", faces_a=faces(*a), faces_b=faces(*b))


def tie_study(contacts=None, *, bodies=(1, 2), extra=None, study_type: str = "static", **fields) -> StudySpec:
    """A resolved study with one material per body, the given contacts (default: the joint of ``two_blocks``)
    and ``extra`` in ``solver.extra``."""
    materials = [MaterialAssignment(bodies=BodiesById(ids=[body]), material=STEEL) for body in bodies]
    study = StudySpec(name=fields.pop("name", "tie"), type=study_type, materials=materials,
                      contacts=[bonded()] if contacts is None else list(contacts), **fields)
    study.solver.extra.update(extra or {})
    return study


def build_tie(mesh: Mesh, contacts=None, *, index: int = 0, **extra):
    """Plan and build one tie of ``tie_study(contacts, extra=extra)``: ``(plan, relation, report)``."""
    plan = ties.plan_ties(mesh, tie_study(contacts, extra=extra))[index]
    relation = ties.tie_relation(mesh, plan)
    return plan, relation, ties.tie_report(mesh, plan, relation)


def side_tris(mesh: Mesh, face_ids) -> np.ndarray:
    """The six-node facets (n, 6) of some CAD faces."""
    return mesh.tris[mesh.face_tris(list(face_ids))]


def moved_node(mesh: Mesh, node: int, by) -> Mesh:
    """The same mesh with one node moved by ``by`` (3,) m."""
    nodes = mesh.nodes.copy()
    nodes[node] += np.asarray(by, dtype=np.float64)
    return dataclasses.replace(mesh, nodes=nodes, meta=dict(mesh.meta))


# ------------------------------------------------------- a tie with curved edges against a reference
def true_hand_over_error(relation, reference) -> float:
    """A unit pressure on the part where the two sides lie on each other, as ``reference`` (from
    ``tie_oracle.curved_mortar_reference``) spreads it over the nodes of either side, handed over by the weights of
    ``relation``: the largest error of a nodal force on the other side as a share of the largest force there. This is
    what ``TieReport.transfer_defect`` stands for."""
    handed = relation.weights.T @ reference.load_dep[relation.dependent]
    return float(np.abs(handed - reference.load_ind).max() / np.abs(reference.load_ind).max())


def assert_as_the_reference(relation, report, reference, gate: float) -> float:
    """The weights and the areas of a tie with curved edges against ``reference`` within ``gate`` (the sum of the areas
    within a third of it, the true error of the hand-over within half of it), and the error of the hand-over that the
    report gives against the true one: never below it, and never more than 30 times above (measured: 2.4 to 17
    times). Gives back the true error."""
    assert np.array_equal(reference.dependent, relation.dependent)
    assert np.abs(relation.weights.toarray() - reference.weights).max() <= gate
    assert np.abs(relation.area - reference.dual_area).max() <= gate * reference.dual_area.max()
    assert abs(relation.area.sum() - reference.covered.sum()) <= gate / 3.0 * reference.covered.sum()
    true = true_hand_over_error(relation, reference)
    assert 0.0 < true <= gate / 2.0
    assert true <= report.transfer_defect <= 30.0 * true
    return true


# ----------------------------------------------------------------------------------- flat triangulations
def jittered_square(rng: np.random.Generator, cells: int, jitter: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """A triangulation of the unit square: a grid of ``cells`` by ``cells`` whose inner points are moved at random by
    up to ``jitter`` of a cell (and the points on the sides along their side), joined by Delaunay."""
    line = np.linspace(0.0, 1.0, cells + 1)
    x, y = np.meshgrid(line, line, indexing="ij")
    points = np.column_stack([x.ravel(), y.ravel()])
    move = rng.uniform(-jitter, jitter, points.shape) / cells
    on_side = (points == 0.0) | (points == 1.0)
    points = points + np.where(on_side, 0.0, move)
    triangles = Delaunay(points).simplices
    p = points[triangles]
    twice = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
    return points, triangles[np.abs(twice) > 1e-9]


def disc(rim: int, rings: int, radius: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """A triangulation of a round face: ``rim`` straight edges on the circle, ``rings`` rings of points inside it."""
    points = [np.zeros((1, 2))]
    for ring in range(1, rings + 1):
        n = max(6, round(rim * ring / rings))
        angle = 2.0 * np.pi * (np.arange(n) + 0.37 * ring) / n
        points.append(radius * ring / rings * np.column_stack([np.cos(angle), np.sin(angle)]))
    points = np.vstack(points)
    return points, Delaunay(points).simplices


def grid(cells: int, side: float) -> tuple[np.ndarray, np.ndarray]:
    """A square of the given side around the origin, cut in ``cells`` by ``cells`` squares of two triangles each."""
    line = np.linspace(-0.5 * side, 0.5 * side, cells + 1)
    x, y = np.meshgrid(line, line, indexing="ij")
    k = np.arange((cells + 1) ** 2).reshape(cells + 1, cells + 1)
    a, b, c, d = k[:-1, :-1].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel(), k[:-1, 1:].ravel()
    return np.column_stack([x.ravel(), y.ravel()]), np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])


def grid_with_hole(cells: int, side: float, radius: float, rim: int) -> tuple[np.ndarray, np.ndarray]:
    """``grid`` with a round hole of ``rim`` straight edges around the origin."""
    points = grid(cells, side)[0]
    points = points[np.linalg.norm(points, axis=1) > 1.3 * radius]
    angle = 2.0 * np.pi * np.arange(rim) / rim
    points = np.vstack([radius * np.column_stack([np.cos(angle), np.sin(angle)]), points])
    triangles = Delaunay(points).simplices
    p = points[triangles]
    twice = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
    return points, triangles[(np.abs(twice) > 1e-9 * side**2) & (triangles >= rim).any(axis=1)]


def rounded(mesh: Mesh, face: int, radius: float) -> Mesh:
    """The same mesh with the mid-side nodes of one circle on a flat face put onto that circle, inside the plane of the
    face: what the mesher makes of a round edge when its elements are curved. The circle has its centre on the z axis."""
    nodes = mesh.nodes.copy()
    tris = side_tris(mesh, [face])
    ends = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    mid = tris[:, 3:].T.ravel()
    on_rim = (np.abs(np.linalg.norm(nodes[ends][:, :, :2], axis=2) - radius) < 1e-9 * radius).all(axis=1)
    rim = np.unique(mid[on_rim])
    assert rim.size
    nodes[rim, :2] *= (radius / np.linalg.norm(nodes[rim, :2], axis=1))[:, None]
    return dataclasses.replace(mesh, nodes=nodes, meta=dict(mesh.meta))


def round_pads(rim_a: int, rim_b: int, *, curved: bool) -> Mesh:
    """Two round faces of radius 1 on each other (``CONE_A`` under ``CONE_B``) whose rims are divided differently."""
    mesh = cone_pair(*disc(rim_a, 3), *disc(rim_b, 4))
    return rounded(rounded(mesh, CONE_A, 1.0), CONE_B, 1.0) if curved else mesh


def shifted_pads(rim_a: int, rim_b: int, shift: float, angle: float, *, curved: bool = True) -> Mesh:
    """``round_pads`` with the second face moved sideways by ``shift`` in the direction ``angle``: its outline then crosses
    the facets of the first one and the other way round."""
    mesh = round_pads(rim_a, rim_b, curved=curved)
    return moved(mesh, offset=(shift * math.cos(angle), shift * math.sin(angle), 0.0), nodes=np.unique(mesh.tets[mesh.tet_body == 2]))


def bent_under_a_rim(share: float) -> Mesh:
    """Two round faces with straight rims of 8 and 12 edges. On every rim facet of the first one a mid-side node inside the
    face is moved off the middle of its edge by ``share`` of it, in the plane: straight edges of the second outline cross
    facets whose only curved edges are inside the face."""
    mesh = round_pads(8, 12, curved=False)
    nodes, tris = mesh.nodes.copy(), side_tris(mesh, [CONE_A])
    mids, count = np.unique(tris[:, 3:], return_counts=True)
    on_rim, done = np.isin(tris[:, 3:], mids[count == 1]), set()
    for tri, rim in zip(tris, on_rim, strict=True):
        if rim.any():
            k = (int(np.argmax(rim)) + 1) % 3
            if int(tri[3 + k]) not in done and not rim[k]:
                done.add(int(tri[3 + k]))
                edge = nodes[tri[(k + 1) % 3]] - nodes[tri[k]]
                nodes[tri[3 + k]] += share * np.array([edge[1], -edge[0], 0.0])
    assert done
    return dataclasses.replace(mesh, nodes=nodes, meta=dict(mesh.meta))


def round_boss(rim: int, *, curved: bool) -> Mesh:
    """A round face of radius 1 (``CONE_B``) in the middle of a square plate of side 4 (``CONE_A``)."""
    mesh = cone_pair(*grid(6, 4.0), *disc(rim, 3))
    return rounded(mesh, CONE_B, 1.0) if curved else mesh


def plate_with_hole(rim: int, *, curved: bool) -> Mesh:
    """A square plate of side 4 with a hole of radius 0.6 (``CONE_A``) on one without (``CONE_B``)."""
    mesh = cone_pair(*grid_with_hole(4, 4.0, 0.6, rim), *grid(5, 4.0))
    return rounded(mesh, CONE_A, 0.6) if curved else mesh


def sector(rim: int, rings: int, angle: float, radius: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """A triangulation of the slice of a round face between the directions 0 and ``angle`` (below pi): ``rim`` straight
    edges on the circle, ``rings`` rings of points inside it."""
    points = [np.zeros((1, 2))]
    for ring in range(1, rings + 1):
        n = max(1, round(rim * ring / rings))
        at = angle * np.arange(n + 1) / n
        points.append(radius * ring / rings * np.column_stack([np.cos(at), np.sin(at)]))
    points = np.vstack(points)
    triangles = Delaunay(points).simplices
    p = points[triangles]
    twice = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
    return points, triangles[np.abs(twice) > 1e-9 * radius**2]


def round_sectors(rim_a: int, rim_b: int, angle: float, *, curved: bool = True) -> Mesh:
    """Two slices of a round face of radius 1 on each other (``CONE_A`` under ``CONE_B``), their arcs divided
    differently. The more edges an arc of a given angle has, the less each of them is curved."""
    mesh = cone_pair(*sector(rim_a, 3, angle), *sector(rim_b, 4, angle))
    return rounded(rounded(mesh, CONE_A, 1.0), CONE_B, 1.0) if curved else mesh


def ring(rim: int, inner: float, outer: float) -> tuple[np.ndarray, np.ndarray]:
    """A triangulation of a round face with a round hole, one row of triangles wide: ``rim`` straight edges on each of
    the two circles, so every triangle has an edge on a rim."""
    angle = 2.0 * np.pi * np.arange(rim) / rim
    points = np.vstack([inner * np.column_stack([np.cos(angle), np.sin(angle)]),
                        outer * np.column_stack([np.cos(angle + np.pi / rim), np.sin(angle + np.pi / rim)])])
    k = np.arange(rim)
    following = (k + 1) % rim
    return points, np.vstack([np.column_stack([k, rim + k, following]), np.column_stack([following, rim + k, rim + following])])


def round_rings(rim_a: int, rim_b: int, inner: float = 0.9, outer: float = 1.0, *, curved: bool = True) -> Mesh:
    """Two rings on each other (``CONE_A`` under ``CONE_B``) whose rims are divided differently: a joint of rims only."""
    mesh = cone_pair(*ring(rim_a, inner, outer), *ring(rim_b, inner, outer))
    if curved:
        for face in (CONE_A, CONE_B):
            mesh = rounded(rounded(mesh, face, inner), face, outer)
    return mesh


def circle_area(edges: int, radius: float, *, curved: bool) -> float:
    """Area inside a circle of ``edges`` straight edges, or of quadratic edges through the middle of each arc (a parabola
    encloses two thirds of chord times height)."""
    half = math.pi / edges
    chord, height = 2.0 * radius * math.sin(half), radius * (1.0 - math.cos(half))
    return edges * (0.5 * chord * radius * math.cos(half) + (2.0 / 3.0 * chord * height if curved else 0.0))


UNIT_SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


def sliver_pair(delta: float) -> Mesh:
    """Two ``cone`` bodies on the unit square: one cut along the diagonal, the other into four triangles around a
    point ``delta`` beside the middle of that diagonal. Two of the overlaps are slivers with the share ``delta`` of
    a facet."""
    around = np.vstack([UNIT_SQUARE, [[0.5 + delta, 0.5 - delta]]])
    return cone_pair(UNIT_SQUARE, [[0, 1, 2], [0, 2, 3]], around, [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
