"""Where a bond between separate meshes holds: the nearest point of a curved face, and which nodes a ``*TIE`` of CalculiX tied.

CalculiX moves the nodes of the dependent side of a ``*TIE`` onto the other side before it solves and then makes the displacements equal there. A
node farther off than its position tolerance is left alone with a warning in its log, and the run goes on: a bond that tied nothing looks like any other one.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from fea.core.mesh import Mesh
from fea.core.results import Check
from fea.core.study import StudySpec

__all__ = ["BOND_HELD", "Nearest", "TieState", "bond_checks", "nearest_on", "tie_reach", "tie_states"]

#: Name of the check that says that a bond of the study tied nothing, or not all of what lies opposite; made only then.
BOND_HELD = "bond_held"
#: A tied node has the displacement of the other side to within this share of the largest one. A result file has 6 digits, so node and point differ by
#: 1.4e-5 of it at most.
SAME_MOVE = 5e-5
#: Times that a curved triangle is cut into four, at most, to show that it is farther off than ``reach``.
CUTS = 10
#: Points, and pairs of a point and a triangle, that are worked on at once.
POINTS, PAIRS = 16_384, 65_536


@dataclass(frozen=True)
class Nearest:
    """The nearest point on some triangles, for each of n points."""

    point: np.ndarray  # (n, 3) in m; the point itself where there is none within reach
    off: np.ndarray  # (n,) distance to it, m; infinite where there is none within reach
    tri: np.ndarray  # (n,) row of its triangle, -1 for none
    weight: np.ndarray  # (n, 3) its corner weights in that triangle
    none: np.ndarray  # (n,) True where it is shown that no triangle is within reach. Neither found nor shown: not known


def _shape(w: np.ndarray) -> np.ndarray:
    """(..., 6) values of the shape functions of a curved triangle at the corner weights ``w`` (..., 3)."""
    return np.concatenate([w * (2.0 * w - 1.0), 4.0 * w * w[..., [1, 2, 0]]], axis=-1)


def _on(p: np.ndarray, w: np.ndarray) -> np.ndarray:
    """(n, 3) the points of the curved triangles ``p`` (n, 6, 3) at ``w`` (n, 3)."""
    return np.einsum("na,nai->ni", _shape(w), p)


def _on_flat(x: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """(n, 3) corner weights of the point nearest to ``x`` (n, 3) on the flat triangles ``corners`` (n, 3, 3)."""
    u, v, r = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], x - corners[:, 0]
    normal = np.cross(u, v)
    size = np.maximum(np.einsum("ni,ni->n", normal, normal), np.finfo(np.float64).tiny)
    second = np.einsum("ni,ni->n", np.cross(r, v), normal) / size
    third = np.einsum("ni,ni->n", np.cross(u, r), normal) / size
    out = np.column_stack([1.0 - second - third, second, third])
    outside = np.flatnonzero(out.min(axis=1) < 0.0)
    best = np.full(len(outside), np.inf)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, way = corners[outside, i], corners[outside, j] - corners[outside, i]
        share = np.einsum("ni,ni->n", x[outside] - a, way) / np.maximum(np.einsum("ni,ni->n", way, way), np.finfo(np.float64).tiny)
        share = np.clip(share, 0.0, 1.0)
        off = np.linalg.norm(a + share[:, None] * way - x[outside], axis=1)
        w = np.zeros((len(outside), 3))
        w[:, i], w[:, j] = 1.0 - share, share
        out[outside] = np.where((off < best)[:, None], w, out[outside])
        best = np.minimum(off, best)
    return out


def _bulge(p: np.ndarray) -> np.ndarray:
    """(n,) how far at most, in m, the curved triangles ``p`` leave the flat ones between their corners: the sum of 4 w_i w_j is 4/3 at most."""
    return 4.0 / 3.0 * np.linalg.norm(p[:, 3:] - 0.5 * (p[:, :3] + p[:, [1, 2, 0]]), axis=2).max(axis=1)


#: Inside the triangle, and along each of its sides: where the search starts (None: at the point nearest to the flat triangle), and its directions.
_WAYS = ((None, np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])), ((0.5, 0.5, 0.0), np.array([[-1.0, 1.0, 0.0]])),
         ((0.0, 0.5, 0.5), np.array([[0.0, -1.0, 1.0]])), ((0.5, 0.0, 0.5), np.array([[1.0, 0.0, -1.0]])))


def _on_curved(x: np.ndarray, p: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """(n, 3) corner weights of the point nearest to ``x`` on the curved triangles ``p``, by Gauss and Newton from the flat answer, kept inside."""
    best, out = np.full(len(x), np.inf), flat.copy()
    for start, way in _WAYS:
        w = flat.copy() if start is None else np.tile(start, (len(x), 1))
        for _ in range(12):
            slope = np.stack([4.0 * w[:, [i]] * p[:, i] - p[:, i] + 4.0 * (w[:, [j]] * p[:, 3 + i] + w[:, [k]] * p[:, 3 + k])
                              for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1))], axis=1)
            along = np.einsum("ka,nai->nki", way, slope)
            square = np.einsum("nki,nli->nkl", along, along)
            square += np.maximum(1e-14 * np.trace(square, axis1=1, axis2=2), np.finfo(np.float64).tiny)[:, None, None] * np.eye(len(way))
            step = np.linalg.solve(square, np.einsum("nki,ni->nk", along, x - _on(p, w))[..., None])[..., 0]
            new = np.maximum(w + step @ way, 0.0)
            new /= new.sum(axis=1, keepdims=True)
            still = float(np.abs(new - w).max(initial=0.0))
            w = new
            if still < 1e-15:
                break
        off = np.linalg.norm(_on(p, w) - x, axis=1)
        out, best = np.where((off < best)[:, None], w, out), np.minimum(off, best)
    return out


def _corner_cuts() -> np.ndarray:
    """(4, 6, 6): the six nodes of each quarter of a curved triangle from its own six."""
    corner = np.eye(3)
    middle = 0.5 * (corner + corner[[1, 2, 0]])
    quarters = [np.stack(c) for c in ((corner[0], middle[0], middle[2]), (corner[1], middle[1], middle[0]), (corner[2], middle[2], middle[1]), middle)]
    return np.stack([_shape(np.vstack([q, 0.5 * (q + q[[1, 2, 0]])])) for q in quarters])


_QUARTERS = _corner_cuts()


def _beyond(x: np.ndarray, p: np.ndarray, reach: float) -> np.ndarray:
    """(n,) whether every point of the curved triangle ``p`` is shown to be farther than ``reach`` from ``x``. No search: the triangle is cut into
    quarters until each is farther off as a flat one than it can bulge, which falls by four each time."""
    row, out = np.arange(len(x)), np.ones(len(x), dtype=bool)
    for _ in range(CUTS + 1):
        off = np.linalg.norm(np.einsum("na,nai->ni", _on_flat(x[row], p[:, :3]), p[:, :3]) - x[row], axis=1)
        near = off - _bulge(p) <= reach
        row, p = row[near], p[near]
        if not len(row):
            return out
        row, p = np.repeat(row, 4), np.einsum("saj,nji->nsai", _QUARTERS, p).reshape(-1, 6, 3)
        if len(row) > 64 * len(x) + 4096:
            break
    out[row] = False
    return out


def _keep_nearest(out: Nearest, x: np.ndarray, tris: np.ndarray, bulge: np.ndarray, least: np.ndarray, rounding: float, reach: float, i: np.ndarray,
                  t: np.ndarray) -> None:
    """Look at the pairs of point ``i`` and triangle ``t`` and put what is nearer than before into ``out``."""
    w = _on_flat(x[i], tris[t, :3])
    may = np.linalg.norm(np.einsum("na,nai->ni", w, tris[t, :3]) - x[i], axis=1) - bulge[t] <= least[i]
    i, t, w = i[may], t[may], w[may]
    if not len(i):
        return
    curved = bulge[t] > rounding
    if curved.any():
        w[curved] = _on_curved(x[i[curved]], tris[t[curved]], w[curved])
    point = _on(tris[t], w)
    off = np.linalg.norm(point - x[i], axis=1)
    missed = np.flatnonzero(curved & (off > reach))  # the search found nothing near: is there nothing?
    out.none[i[missed[~_beyond(x[i[missed]], tris[t[missed]], reach)]]] = False
    order = np.lexsort((off, i))
    first = order[np.r_[True, np.diff(i[order]) > 0]]
    better = first[(off[first] <= reach) & (off[first] < out.off[i[first]])]
    out.point[i[better]], out.off[i[better]], out.tri[i[better]], out.weight[i[better]] = point[better], off[better], t[better], w[better]


def nearest_on(x: np.ndarray, tris: np.ndarray, reach: float = np.inf) -> Nearest:
    """The point nearest to each ``x`` (n, 3) on the curved triangles ``tris`` (m, 6, 3), where one is within ``reach`` (m).

    Every triangle that can be within reach is looked at, by its distance and its size and not by its rank: beside a refined patch the nearest dozens of
    centres are all those of small triangles, and the point lies on a large one.
    """
    from scipy.spatial import cKDTree

    n = len(x)
    out = Nearest(x.copy(), np.full(n, np.inf), np.full(n, -1), np.zeros((n, 3)), np.ones(n, dtype=bool))
    if not n or not len(tris):
        return out
    corners, middles = tris[:, :3], tris[:, 3:]
    centre = corners.mean(axis=1)
    hull = np.concatenate([corners, 2.0 * middles - 0.5 * (corners + corners[:, [1, 2, 0]])], axis=1)  # a curved triangle lies within these six
    rounding = 16.0 * np.finfo(np.float64).eps * float(max(np.abs(x).max(), np.abs(tris).max()))
    radius = np.linalg.norm(hull - centre[:, None], axis=2).max(axis=1)
    bulge = _bulge(tris)
    # nothing farther off than the nearest corner can be the nearest; and large and small triangles are looked up apart, so that one large one does not
    # make every small one a candidate
    least = np.minimum(cKDTree(corners.reshape(-1, 3)).query(x)[0], reach) * (1.0 + 1e-12) + rounding
    sizes = np.floor(np.log2(np.maximum(radius, np.finfo(np.float64).tiny)))
    groups = [(rows, cKDTree(centre[rows]), float(radius[rows].max()) * (1.0 + 1e-12)) for rows in (np.flatnonzero(sizes == size) for size in np.unique(sizes))]
    for start in range(0, n, POINTS):
        some = np.arange(start, min(start + POINTS, n))
        for rows, tree, largest in groups:
            at = tree.query_ball_point(x[some], least[some] + largest)
            i = np.repeat(some, [len(found) for found in at])
            t = rows[np.concatenate([np.asarray(found, dtype=np.int64) for found in at])]
            for first in range(0, len(i), PAIRS):
                _keep_nearest(out, x, tris, bulge, least, rounding, reach, i[first:first + PAIRS], t[first:first + PAIRS])
    out.none[np.isfinite(out.off)] = False
    return out


def tie_reach(mesh: Mesh) -> float:
    """How far (m) a ``*TIE`` can have moved a node of a result that was read: farther, and the nodes of the result file would not fit the mesh
    (``fea.ccx.frd``), and the run is made again with tied contact. Four times the allowance of a component."""
    from fea.ccx.frd import COORD_ATOL_REL, COORD_RTOL

    return 4.0 * (COORD_RTOL * float(np.abs(mesh.nodes).max()) + COORD_ATOL_REL * float(np.linalg.norm(np.ptp(mesh.nodes, axis=0))))


@dataclass(frozen=True)
class TieState:
    """What one bond that was written as a ``*TIE`` did."""

    index: int  # position in study.contacts
    side: str  # the dependent one, "a" or "b"
    nodes: int  # on that side
    tied: int  # of them, those that may be tied
    loose: int  # of them, those that lie opposite the other side and are not tied
    gap: float  # m, the largest distance of those to the other side


def _node_normals(mesh: Mesh, rows: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """(n, 3) unit normals out of the part at ``nodes``, the mean over the triangles ``rows`` by area."""
    p = mesh.nodes[mesh.tris[rows, :3]]
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    total = np.zeros((mesh.n_nodes, 3))
    for k in range(6):
        np.add.at(total, mesh.tris[rows, k], normal)
    out = total[nodes]
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), np.finfo(np.float64).tiny)


def tie_states(mesh: Mesh, study: StudySpec, methods: Iterable[Mapping[str, Any]], displacement: np.ndarray | None) -> list[TieState]:
    """The state of every bond of a CalculiX result that ``methods`` (``provenance.contact_methods``) calls a tie.

    Two things show that a node is not tied. It is farther from the other side than ``tie_reach``: tied, it would have been moved there, and the result
    would not have been read. Or its ``displacement`` (n_nodes, 3) is not that of the point it lies on. A node with a support is not asked for the
    second, because the support wins there. A node beside the other side, and not opposite it, is no fault of the bond and is not counted as loose.
    """
    from fea.ccx.contact import supported_nodes

    out, reach = [], tie_reach(mesh)
    for row in methods:
        if row.get("method") != "tie":
            continue
        contact, side = study.contacts[int(row["index"])], str(row["dependent"])
        own, other = (contact.faces_a, contact.faces_b) if side == "a" else (contact.faces_b, contact.faces_a)
        nodes, there = mesh.face_nodes(list(own.ids)), mesh.face_tris(list(other.ids))
        x, tris = mesh.nodes[nodes], mesh.nodes[mesh.tris[there]]
        near = nearest_on(x, tris, reach)
        tied = ~near.none
        loose, gap = np.zeros(len(nodes), dtype=bool), np.where(np.isfinite(near.off), near.off, 0.0)
        far = np.flatnonzero(near.none)
        if len(far):  # opposite the other side, or beside it?
            edge = float(np.linalg.norm(tris[:, :3] - tris[:, [1, 2, 0]], axis=2).max())
            across = nearest_on(x[far], tris, edge)
            hit = np.flatnonzero(across.tri >= 0)
            far = far[hit]
            p = tris[across.tri[hit]]
            normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
            way = (across.point[hit] - x[far]) / across.off[hit, None]
            facing = np.einsum("ni,ni->n", _node_normals(mesh, mesh.face_tris(list(own.ids)), nodes[far]), normal) <= -0.5
            opposite = facing & (np.abs(np.einsum("ni,ni->n", way, normal)) >= 0.8)
            loose[far[opposite]] = True
            gap[far] = across.off[hit]
        if displacement is not None:
            u = np.asarray(displacement, dtype=np.float64)
            ask = np.flatnonzero((near.tri >= 0) & ~np.isin(nodes, supported_nodes(study, mesh)))
            same = np.einsum("na,nai->ni", _shape(near.weight[ask]), u[mesh.tris[there[near.tri[ask]]]])
            apart = ask[np.abs(u[nodes[ask]] - same).max(axis=1, initial=0.0) > SAME_MOVE * float(np.abs(u).max())]
            tied[apart], loose[apart] = False, True
        out.append(TieState(int(row["index"]), side, len(nodes), int(tied.sum()), int(loose.sum()), float(gap[loose].max(initial=0.0))))
    return out


def bond_checks(states: Iterable[TieState]) -> list[Check]:
    """One check for the bonds that did not hold as the study asks: a failure where one tied nothing, a warning where one left out nodes that lie
    opposite the other side; none where every bond held."""
    wrong = [s for s in states if s.tied == 0 or s.loose]
    if not wrong:
        return []
    said, advice = [], []
    for s in wrong:
        away = f", up to {s.gap * 1e3:.3g} mm from the other side" if s.gap > 0.0 else ""
        if s.tied:
            said.append(f"contacts[{s.index}] is bonded, and CalculiX tied at most {s.tied} of the {s.nodes} nodes of side {s.side}: {s.loose} that lie opposite the "
                        f"other side{away} are free, so the bond is weaker there.")
        elif s.loose:
            said.append(f"contacts[{s.index}] is bonded, and CalculiX tied none of the {s.nodes} nodes of side {s.side}{away}: the parts moved as if they were not joined.")
        else:
            said.append(f"contacts[{s.index}] is bonded, and CalculiX tied nothing, because none of the {s.nodes} nodes of side {s.side} lies opposite the other side: "
                        "the parts moved as if they were not joined.")
        advice.append("CalculiX leaves out every node that is farther off than its position tolerance (2.5 percent of the size of an element, unless the study sets "
                      "one). Close the gap in the geometry, or mesh the parts as one." if s.loose else
                      f"Tie the nodes of the other side: set solver.extra['ccx_contact_dependent'] to '{'b' if s.side == 'a' else 'a'}', or refine the mesh of side {s.side}.")
    return [Check(name=BOND_HELD, status="fail" if any(s.tied == 0 for s in wrong) else "warn", value=float(sum(s.loose for s in wrong)),
                  message=" ".join([*said, *dict.fromkeys(advice)]),
                  details={"bonds": [{"contact": s.index, "side": s.side, "nodes": s.nodes, "tied_at_most": s.tied, "loose": s.loose, "gap": s.gap} for s in wrong]})]
