"""What contact between parts does not see, found from outside: edges that lie flush, and edges that cross between their nodes.

Contact compares nodes with faces. Two cases slip through without a trace in the contact record:

* **flush edges**: in general contact the nodes on an edge that lies on the rim of the other part's face (two boxes of
  the same outline, stacked) are taken as beside that part and carry nothing. ``flush_edges`` finds such edges in the
  start position from the mesh alone;
* **crossed edges**: two edges can go through each other between their nodes, by up to about a quarter of an element
  edge, before a node reaches a face. ``crossed_edges`` looks for them at the stored output times: a straight piece of
  surface edge that enters another part and leaves it again, with both its ends outside.

Both are measured for contact at nodes (``ContactOptions.scheme = "nodes"``, the default). With "points" no contact point lies on
an edge, so flush edges carry, and crossed edges overlap by up to about 0.15 of an element edge.

Neither adds a force: they tell the reader where the contact model was blind. The parts are groups of elements that share
no node with the others (``contact_surface.part_labels``).
"""

# No "from __future__ import annotations" here: Warp reads the kernel argument annotations as objects.
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from fea.core.gpu import build_once, warp
from fea.core.mesh import Mesh
from fea.explicit.contact_surface import exterior_faces, face_triangles, facets_of

__all__ = ["CrossedEdges", "FlushEdges", "crossed_edges", "flush_edges"]

#: Two surface triangles that meet at more than this angle (degrees) form an edge of the part.
SHARP_ANGLE = 30.0
#: Faces oppose each other when the cosine between their normals is below this.
OPPOSED = -0.95
#: An edge is flush when it lies within this share of the element edge of the other part's edge, measured along the faces...
FLUSH_OFFSET = 0.02
#: ...and the faces are at most this share of the element edge apart in the start position.
FLUSH_GAP = 1.0
#: Fewer flush nodes than this between two parts are a crossing of two edges, not a shared one (an element edge has 3 nodes).
FLUSH_NODES = 3
#: A crossed edge is reported from this share of the element edge on. Below it lie the penetration every penalty contact has and rounding.
CROSSED_SHARE = 0.02


@dataclass(frozen=True)
class FlushEdges:
    """Edges of two bodies that lie on each other."""

    bodies: tuple[int, int]
    nodes: int  # nodes on them, both bodies together
    place: tuple[float, float, float]  # one of these nodes [m]


@dataclass(frozen=True)
class CrossedEdges:
    """What the search for crossed edges found; the fields after ``times_found`` describe the deepest one (None: there was none)."""

    times_checked: int
    times_found: int = 0
    body: int | None = None  # the body whose edge it is
    inside: int | None = None  # the body it is in
    depth: float | None = None  # distance from the middle of the hidden piece to the surface of ``inside`` [m]
    share: float | None = None  # the same over the element edge
    time: float | None = None  # when it was deepest [s]
    first_time: float | None = None  # the first of the times with a crossed edge [s]
    place: tuple[float, float, float] | None = None  # where, in the deformed position [m]


def _skin(mesh: Mesh, left_out: Iterable[int] = ()) -> np.ndarray:
    """Indices of the mesh triangles on the outer skin, without those of the CAD faces ``left_out``."""
    gone = {int(face) for face in left_out}
    faces = [face for face in exterior_faces(mesh) if face not in gone]
    return face_triangles(mesh, faces, "the outer skin") if faces else np.zeros(0, dtype=np.int64)


def _sharp_edges(mesh: Mesh, tri: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Edges of the skin where two triangles meet at an angle: nodes (n, 3) as corner, corner, middle; normals (n, 2, 3); body (n,)."""
    nodes = mesh.tris[tri]
    x = mesh.nodes[nodes[:, :3]]
    normal = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-300)[:, None]
    edges = np.concatenate([nodes[:, [0, 1, 3]], nodes[:, [1, 2, 4]], nodes[:, [2, 0, 5]]])
    owner = np.tile(np.arange(len(tri)), 3)
    order = np.argsort(edges[:, 2], kind="stable")  # the middle node belongs to one edge only
    edges, owner = edges[order], owner[order]
    pair = np.flatnonzero(edges[1:, 2] == edges[:-1, 2])
    n1, n2 = normal[owner[pair]], normal[owner[pair + 1]]
    sharp = np.einsum("ij,ij->i", n1, n2) < np.cos(np.radians(SHARP_ANGLE))
    keep = pair[sharp]
    return edges[keep], np.stack([n1[sharp], n2[sharp]], axis=1), mesh.tet_body[mesh.tri_tet[tri[owner[keep]]]]


def flush_edges(mesh: Mesh, node_part: np.ndarray, pairs: Iterable[tuple[int, int]], left_out: Iterable[int] = ()) -> list[FlushEdges]:
    """Pairs of bodies with edges that lie on each other in the start position, for the given pairs of parts.

    ``left_out``: CAD faces that general contact does not hold, because a contact pair does. An edge of the skin is where two
    of its triangles meet at an angle, so the rim of a face that was left out is no edge here, and its nodes are not counted:
    the pair holds them."""
    from scipy.spatial import cKDTree

    pairs = list(pairs)
    edges, normals, body = _sharp_edges(mesh, _skin(mesh, left_out))
    part = node_part[edges[:, 0]]
    length = np.linalg.norm(mesh.nodes[edges[:, 1]] - mesh.nodes[edges[:, 0]], axis=1)
    sides = {}
    for p in {int(i) for pair in pairs for i in pair}:
        mine = np.flatnonzero(part == p)
        if mine.size:
            points = mesh.nodes[edges[mine]].reshape(-1, 3)
            sides[p] = (mine, points, cKDTree(points), points.min(axis=0), points.max(axis=0), float(length[mine].max()))
    found: dict[tuple[int, int], set[int]] = {}
    for a, b in pairs:
        for p, q in ((a, b), (b, a)):  # nodes of p on edges of q
            if p not in sides or q not in sides:
                continue
            mine, points, *_ = sides[p]
            other, _, tree, low, high, longest = sides[q]
            near = np.flatnonzero(np.all((points >= low - longest) & (points <= high + longest), axis=1))
            if not near.size:
                continue
            _, hit = tree.query(points[near], k=min(6, 3 * other.size))  # the edges that own the closest edge nodes
            hit = hit.reshape(near.size, -1)
            row = np.repeat(near, hit.shape[1])
            i, node = mine[row // 3], edges[mine].reshape(-1)[row]
            j = other[hit.ravel() // 3]
            start = mesh.nodes[edges[j, 0]]
            along = (mesh.nodes[edges[j, 1]] - start) / length[j][:, None]
            d = mesh.nodes[node] - start
            off = d - np.clip(np.einsum("ij,ij->i", d, along), 0.0, length[j])[:, None] * along
            opposed = np.einsum("nak,nbk->nab", normals[i], normals[j]) < OPPOSED
            for which in range(2):  # the face of q that looks at p
                n = normals[j, which]
                gap = np.einsum("ij,ij->i", off, n)
                aside = np.linalg.norm(off - gap[:, None] * n, axis=1)
                flush = opposed[:, :, which].any(axis=1) & (np.abs(gap) <= FLUSH_GAP * length[j]) & (aside <= FLUSH_OFFSET * length[j])
                for bi, bj, k in zip(body[i[flush]], body[j[flush]], node[flush], strict=True):
                    found.setdefault((min(int(bi), int(bj)), max(int(bi), int(bj))), set()).add(int(k))
    return [FlushEdges(bodies=key, nodes=len(k), place=tuple(float(c) for c in mesh.nodes[min(k)]))
            for key, k in sorted(found.items()) if len(k) >= FLUSH_NODES]


@build_once
def _kernels() -> SimpleNamespace:
    wp = warp(cpu_only=True)  # defining kernels touches no card

    @wp.kernel(enable_backward=False, module="fea_contact_gaps")
    def hidden_piece(
        other: wp.uint64,
        x: wp.array(dtype=wp.vec3),
        ends: wp.array(dtype=wp.vec2i),
        edge_sag: wp.array(dtype=wp.float32),
        facet_sag: wp.array(dtype=wp.float32),
        floor: wp.float32,
        share: wp.float32,
        depth: wp.array(dtype=wp.float32),
        middle: wp.array(dtype=wp.vec3),
    ):
        """An edge that enters the other part and leaves it again: how deep the middle of the piece inside lies, else 0."""
        i = wp.tid()
        depth[i] = 0.0
        a = x[ends[i][0]]
        b = x[ends[i][1]]
        length = wp.length(b - a)
        if length <= 0.0:
            return
        along = (b - a) / length
        go = wp.mesh_query_ray(other, a, along, length)
        if not go.result or go.sign <= 0.0:  # no face in the way, or the first one is met from inside: that end is in the part
            return
        back = wp.mesh_query_ray(other, b, -along, length)
        if not back.result or back.sign <= 0.0 or go.t + back.t >= length:
            return
        m = a + along * (0.5 * (go.t + length - back.t))
        near = wp.mesh_query_point_no_sign(other, m, length)
        if not near.result:
            return
        d = wp.length(m - wp.mesh_eval_position(other, near.face, near.u, near.v))
        # flat facets of a round face lie off it by their sag: closely fitting round parts overlap by that much without touching
        if d - edge_sag[i] - facet_sag[near.face] > wp.max(floor, share * 2.0 * length):
            depth[i] = d
            middle[i] = m

    return SimpleNamespace(hidden_piece=hidden_piece)


def crossed_edges(mesh: Mesh, node_part: np.ndarray, pairs: Iterable[tuple[int, int]], positions: Iterable[tuple[float, Callable[[], np.ndarray]]],
                  *, penetration: float, device: str) -> CrossedEdges:
    """Look for crossed edges between the given pairs of parts at the given times.

    ``positions``: (time, function that returns the displacement (n_nodes, 3)). ``penetration``: the deepest contact
    penetration of the run; an overlap below twice that is what contact itself leaves. ``device``: a Warp device name.
    """
    pairs = list(pairs)
    wp = warp(cpu_only=device == "cpu")
    kernel = _kernels().hidden_piece
    facets = facets_of(mesh, _skin(mesh))
    part = node_part[facets.nodes[:, 0]]
    x = wp.zeros(mesh.n_nodes, dtype=wp.vec3, device=device)
    x.assign((mesh.nodes - mesh.nodes.mean(axis=0)).astype(np.float32))
    sides = {}
    for p in sorted({int(i) for pair in pairs for i in pair}):
        mine = np.flatnonzero(part == p)
        if not mine.size:
            continue
        nodes = facets.nodes[mine]
        ends = np.sort(np.concatenate([nodes[:, [0, 1]], nodes[:, [1, 2]], nodes[:, [2, 0]]]), axis=1)
        ends, back = np.unique(ends, axis=0, return_inverse=True)
        sag = np.zeros(len(ends))
        np.maximum.at(sag, back.reshape(-1), np.tile(facets.sag[mine], 3))
        sides[p] = SimpleNamespace(
            nodes=np.unique(nodes), ends_host=ends, body=int(mesh.tet_body[mesh.tri_tet[facets.tri[mine[0]]]]),
            tree=wp.Mesh(points=x, indices=wp.array(nodes.reshape(-1).astype(np.int32), dtype=wp.int32, device=device)),
            ends=wp.array(ends.astype(np.int32), dtype=wp.vec2i, device=device), edge_sag=wp.array(sag.astype(np.float32), device=device),
            facet_sag=wp.array(facets.sag[mine].astype(np.float32), device=device),
            depth=wp.zeros(len(ends), dtype=wp.float32, device=device), middle=wp.zeros(len(ends), dtype=wp.vec3, device=device))
    pairs = [(p, q) for p, q in pairs if p in sides and q in sides]
    owner = np.zeros(mesh.n_nodes, dtype=np.int64)
    owner[mesh.tets.ravel()] = np.repeat(mesh.tet_body, mesh.tets.shape[1])
    worst: dict = {}
    first, checked, found = None, 0, 0
    for time, displacement in positions:
        now = mesh.nodes + displacement()
        checked += 1
        box = {p: (now[side.nodes].min(axis=0), now[side.nodes].max(axis=0)) for p, side in sides.items()}
        look = [(p, q) for p, q in pairs if np.all(box[p][0] <= box[q][1]) and np.all(box[q][0] <= box[p][1])]
        if not look:
            continue
        centre = now.mean(axis=0)  # float32 positions about the middle of the parts keep their digits wherever these have got to
        x.assign((now - centre).astype(np.float32))
        for p in {i for pair in look for i in pair}:
            sides[p].tree.refit()
        here = False
        for p, q in [*look, *((q, p) for p, q in look)]:
            edge, other = sides[p], sides[q]
            wp.launch(kernel, dim=len(edge.ends_host), device=device,
                      inputs=[other.tree.id, x, edge.ends, edge.edge_sag, other.facet_sag, float(2.0 * penetration), CROSSED_SHARE, edge.depth, edge.middle])
            depth = edge.depth.numpy()
            i = int(depth.argmax())
            if depth[i] <= 0.0:
                continue
            here = True
            if not worst or depth[i] > worst["depth"]:
                a, b = edge.ends_host[i]
                worst = {"body": int(owner[a]), "inside": other.body, "depth": float(depth[i]), "time": float(time),
                         "share": float(depth[i] / (2.0 * np.linalg.norm(now[b] - now[a]))),
                         "place": tuple(float(c) for c in edge.middle.numpy()[i] + centre)}
        if here:
            first = float(time) if first is None else first
            found += 1
    return CrossedEdges(times_checked=checked, times_found=found, first_time=first, **worst)
