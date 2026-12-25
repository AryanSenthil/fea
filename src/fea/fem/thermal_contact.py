"""Heat across the faces where two bodies touch without sharing nodes.

Two bodies that are meshed apart have their own nodes on the faces where they touch, and conduction alone passes no
heat from one to the other. A conductance ``h_c`` [W/(m^2 K)] between face set A and face set B adds the energy term

    integral over the interface of  h_c (T_a - T_b) (v_a - v_b) dA

to the conduction equations: the heat flux from A to B is ``h_c (T_a - T_b)`` at every point where the two lie against
each other. Its matrix is symmetric and positive semi-definite, and each of its rows sums to zero, so it moves heat
between the two sides and adds none.

How the interface is integrated. The meshes of the two sides do not match, so the triangles of one side are cut along
the triangles of the other: every piece lies in one triangle of A and in one of B, and both temperatures are polynomials
on it. A rule of degree 4 on the pieces integrates the term exactly where the faces are flat (and the elements
straight-sided), which is why a uniform heat flux crosses two non-matching meshes without any error (the patch test).
A rule on whole triangles with the points projected onto the other side does not: the temperature of the other side has
kinks inside a triangle, and the heat is then shared out wrongly among its nodes.

Which side is cut. Both: once the triangles of A are cut along those of B and once the other way round, and the two
results are averaged. On flat faces the two are the same. On curved faces they differ a little (each measures the area
on its own side), and the average does not depend on which side is called A.

What does not conduct. A piece conducts only where the two sides face each other (their normals opposed within
``OPPOSED_ANGLE_COSINE``) and lie closer than ``GAP_TOLERANCE`` times the size of the larger of the two triangles. The
rest of a face adds nothing, and the share of each side that found a partner is reported (``Interface.share_a``,
``share_b``).

A bonded contact with no conductance is perfect thermal contact. It is enforced by a large conductance,
``PERFECT_CONTACT_FACTOR`` times the conductance of one element of the less conducting side (``perfect_conductance``),
not by a constraint; that constant says what it costs.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

from fea.core.errors import InputError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.results import Assumption, Check
from fea.core.study import StudySpec
from fea.fem.shape import tri6_grad, tri6_shape, tri_rule_degree

log = logging.getLogger(__name__)

#: Two triangles are taken to touch when they lie closer than this share of the size of the larger one (the square
#: root of twice its area, the leg of a right triangle of that area). Faces that touch in the CAD model are meshed to
#: within the mesher's own accuracy of each other, which is far below this; a real air gap of this width has no
#: flow in it worth a film coefficient. A suggestion for the owner to review.
GAP_TOLERANCE = 0.1
#: Two triangles face each other when the cosine of the angle between their outward normals is below minus this
#: (within 60 degrees of opposed). Neighbouring triangles of a curved face differ by far less.
OPPOSED_ANGLE_COSINE = 0.5
#: A bonded contact with no conductance gets this many times the conductance of one element of the less conducting
#: side, ``k / size`` (``perfect_conductance``). What it costs, measured in tests/fem/test_thermal_contact.py:
#: * the temperature jump it leaves is the heat flux over that conductance: a 1/``PERFECT_CONTACT_FACTOR`` of the
#:   temperature difference across one element at the interface;
#: * the condition number of the conduction matrix grows in proportion to the factor: 51 times that of the same block
#:   as one mesh at this value (8254 against 163 on the block of the test);
#: * the error of a curved temperature field is that of one mesh to within 14 % on a coarse mesh (0.521 K against
#:   0.458 K) and 0.5 % on one twice as fine.
#: A smaller factor leaves a jump that shows (the error doubles at 30 on the finer mesh). A much larger one makes the
#: two sides agree point by point, which two different meshes cannot do: at 1e8 the error is 6 to 7 times that of one
#: mesh, and it stops falling as the meshes are made finer. 500 is the value with the least error over the meshes and
#: the pairs of conductivities that were tried (30 to 1e8; 50/50, 50/5, 5/50 and 200/0.5 W/(m K)).
PERFECT_CONTACT_FACTOR = 500.0
#: A cut piece smaller than this share of its triangle is rounding, and is left out.
MIN_PIECE_SHARE = 1e-12
#: Degree of the rule on a cut piece: exact for the product of two TRI6 shape functions on a flat piece.
PIECE_RULE_DEGREE = 4
#: Corners kept for a cut piece. Two triangles cut each other into at most six; the rest is room for rounding.
MAX_CORNERS = 8
#: Pairs of triangles cut at a time, to bound memory.
PAIR_CHUNK = 100_000
#: A contact of which less than this share of both sides found a partner is reported with a warning.
MATCHED_SHARE_WARN = 0.5
#: Name of the check that reports the contacts of a run.
CHECK_CONTACT = "thermal_contact"
#: Name of the check on parts of the mesh that share no nodes.
CHECK_PARTS = "separate_parts"
#: At most this many pairs of faces are named in a message.
MAX_PAIRS_IN_TEXT = 12

_TINY = 1e-300


# ------------------------------------------------------------------ cutting triangles along triangles
def _clip(subject: np.ndarray, cutter: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What m triangles have in common with m others, in a plane: ``subject`` and ``cutter`` are (m, 3, 2).

    Returns the corners (m, MAX_CORNERS, 2) of each common piece, a convex polygon, and how many it has (m,); fewer
    than three means the two do not overlap. Each side of the cutter cuts in turn (Sutherland and Hodgman).
    """
    m = len(subject)
    rows = np.arange(m)
    turn = ((cutter[:, 1, 0] - cutter[:, 0, 0]) * (cutter[:, 2, 1] - cutter[:, 0, 1])
            - (cutter[:, 1, 1] - cutter[:, 0, 1]) * (cutter[:, 2, 0] - cutter[:, 0, 0]))
    cutter = np.where((turn < 0.0)[:, None, None], cutter[:, ::-1], cutter)  # counter-clockwise: inside is to the left
    corners = np.zeros((m, MAX_CORNERS, 2))
    corners[:, :3] = subject
    count = np.full(m, 3, dtype=np.int64)
    for side in range(3):
        start, edge = cutter[:, side], cutter[:, (side + 1) % 3] - cutter[:, side]
        inside = (edge[:, None, 0] * (corners[..., 1] - start[:, None, 1])
                  - edge[:, None, 1] * (corners[..., 0] - start[:, None, 0]))  # (m, MAX_CORNERS), positive inside
        kept = np.zeros_like(corners)
        n_kept = np.zeros(m, dtype=np.int64)

        def put(which: np.ndarray, points: np.ndarray, kept=kept, n_kept=n_kept) -> None:
            kept[rows[which], np.minimum(n_kept[which], MAX_CORNERS - 1)] = points
            n_kept[which] += 1

        for i in range(MAX_CORNERS):
            live = i < count
            if not live.any():
                break
            j = np.where(i + 1 < count, i + 1, 0)
            here, there = inside[:, i], inside[rows, j]
            stays = live & (here >= 0.0)
            put(stays, corners[stays, i])
            crosses = live & ((here >= 0.0) != (there >= 0.0))
            t = here[crosses] / (here[crosses] - there[crosses])
            put(crosses, corners[crosses, i] + t[:, None] * (corners[rows[crosses], j[crosses]] - corners[crosses, i]))
        corners, count = kept, np.minimum(n_kept, MAX_CORNERS)
    return corners, count


def _reference(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Reference coordinates (r, s) of plane points (m, nq, 2) in triangles with corners (m, 3, 2)."""
    e1, e2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    det = np.where(det == 0.0, _TINY, det)[:, None]
    d = points - corners[:, None, 0]
    r = (d[..., 0] * e2[:, None, 1] - d[..., 1] * e2[:, None, 0]) / det
    s = (d[..., 1] * e1[:, None, 0] - d[..., 0] * e1[:, None, 1]) / det
    return np.stack([r, s], axis=-1)


@dataclass(eq=False)
class _Triangles:
    """Surface triangles as the search needs them."""

    tris: np.ndarray  # (nt, 6) node numbers
    x: np.ndarray  # (nt, 6, 3) their coordinates
    normal: np.ndarray  # (nt, 3) unit normal of the flat corner triangle
    area: np.ndarray  # (nt,) of the flat corner triangle
    middle: np.ndarray  # (nt, 3)
    reach: np.ndarray  # (nt,) largest distance of a node from the middle

    @classmethod
    def of(cls, nodes: np.ndarray, tris: np.ndarray) -> _Triangles:
        x = nodes[tris]
        cross = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        twice = np.linalg.norm(cross, axis=1)
        middle = x[:, :3].mean(axis=1)
        reach = np.linalg.norm(x - middle[:, None], axis=2).max(axis=1) if len(x) else np.zeros(0)
        return cls(tris, x, cross / np.where(twice > 0.0, twice, 1.0)[:, None], 0.5 * twice, middle, reach)


@dataclass(eq=False)
class _Pieces:
    """Integration points on the pieces that triangles of one set (s) have in common with triangles of another (o)."""

    s: np.ndarray  # (np,) triangle of the first set each piece lies in
    o: np.ndarray  # (np,) triangle of the other set
    weight: np.ndarray  # (np, nq) m^2, measured on the first set; zero where the two are too far apart
    shape_s: np.ndarray  # (np, nq, 6) shape functions of the first set's triangle at the points
    shape_o: np.ndarray  # (np, nq, 6) of the other's


def _near(a: _Triangles, b: _Triangles, apart: tuple[np.ndarray, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray]:
    """Pairs (i of a, j of b) of triangles that may touch: close enough and facing each other. ``apart`` holds a
    label per triangle of ``a`` and of ``b``; with it, pairs that carry the same label are left out."""
    if not len(a.tris) or not len(b.tris):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    size = np.sqrt(2.0 * np.maximum(a.area.max(), b.area.max()))
    found = cKDTree(b.middle).query_ball_point(a.middle, a.reach + float(b.reach.max()) + GAP_TOLERANCE * size)
    counts = np.fromiter((len(f) for f in found), dtype=np.int64, count=len(found))
    i = np.repeat(np.arange(len(found)), counts)
    j = np.fromiter((k for f in found for k in f), dtype=np.int64, count=int(counts.sum()))
    keep = np.einsum("ij,ij->i", a.normal[i], b.normal[j]) < -OPPOSED_ANGLE_COSINE
    if apart is not None:
        keep &= apart[0][i] != apart[1][j]
    reach = a.reach[i] + b.reach[j] + GAP_TOLERANCE * np.sqrt(2.0 * np.maximum(a.area[i], b.area[j]))
    keep &= np.linalg.norm(a.middle[i] - b.middle[j], axis=1) <= reach
    return i[keep], j[keep]


def _pieces(a: _Triangles, b: _Triangles, apart: tuple[np.ndarray, np.ndarray] | None = None) -> Iterator[_Pieces]:
    """Cut the triangles of ``a`` along those of ``b`` and put integration points on the pieces, some pairs at a time."""
    i_all, j_all = _near(a, b, apart)
    points, weights = tri_rule_degree(PIECE_RULE_DEGREE)
    corner_share = np.column_stack([1.0 - points.sum(axis=1), points])  # (nq, 3)
    for begin in range(0, len(i_all), PAIR_CHUNK):
        i, j = i_all[begin:begin + PAIR_CHUNK], j_all[begin:begin + PAIR_CHUNK]
        # a frame in the plane of each triangle of a: its first edge, and the normal turned onto it
        origin = a.x[i, 0]
        e1 = a.x[i, 1] - origin
        e1 /= np.linalg.norm(e1, axis=1)[:, None]
        e2 = np.cross(a.normal[i], e1)

        def flat(x: np.ndarray, origin=origin, e1=e1, e2=e2) -> np.ndarray:
            d = x - origin[:, None]
            return np.stack([np.einsum("mki,mi->mk", d, e1), np.einsum("mki,mi->mk", d, e2)], axis=-1)

        in_a, in_b = flat(a.x[i, :3]), flat(b.x[j, :3])
        corners, count = _clip(in_a, in_b)
        # a fan of triangles from the first corner of every piece
        pair, first, second, third = [], [], [], []
        for k in range(1, MAX_CORNERS - 1):
            has = np.flatnonzero(count > k + 1)
            if not has.size:
                break
            pair.append(has)
            first.append(corners[has, 0])
            second.append(corners[has, k])
            third.append(corners[has, k + 1])
        if not pair:
            continue
        pair = np.concatenate(pair)
        fan = np.stack([np.concatenate(first), np.concatenate(second), np.concatenate(third)], axis=1)  # (np, 3, 2)
        e, f = fan[:, 1] - fan[:, 0], fan[:, 2] - fan[:, 0]
        area = 0.5 * np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0])
        real = area > MIN_PIECE_SHARE * a.area[i[pair]]
        pair, fan, area = pair[real], fan[real], area[real]
        if not pair.size:
            continue
        s, o = i[pair], j[pair]
        at = np.einsum("qc,pci->pqi", corner_share, fan)  # (np, nq, 2) in the plane
        ref_s, ref_o = _reference(at, in_a[pair]), _reference(at, in_b[pair])
        n_pieces, nq = at.shape[:2]
        shape_s = tri6_shape(ref_s.reshape(-1, 2)).reshape(n_pieces, nq, 6)
        shape_o = tri6_shape(ref_o.reshape(-1, 2)).reshape(n_pieces, nq, 6)
        # the area is measured on the surface of a, curved or not: its Jacobian over that of the flat triangle
        slope = tri6_grad(ref_s.reshape(-1, 2)).reshape(n_pieces, nq, 6, 2)
        t1 = np.einsum("pqn,pni->pqi", slope[..., 0], a.x[s])
        t2 = np.einsum("pqn,pni->pqi", slope[..., 1], a.x[s])
        stretch = np.linalg.norm(np.cross(t1, t2), axis=2) / (2.0 * a.area[s])[:, None]
        weight = (2.0 * area)[:, None] * weights[None, :] * stretch
        # a point counts only where the two surfaces are close there
        gap = np.linalg.norm(np.einsum("pqn,pni->pqi", shape_s, a.x[s]) - np.einsum("pqn,pni->pqi", shape_o, b.x[o]), axis=2)
        limit = GAP_TOLERANCE * np.sqrt(2.0 * np.maximum(a.area[s], b.area[o]))
        weight = np.where(gap <= limit[:, None], weight, 0.0)
        used = weight.sum(axis=1) > 0.0
        yield _Pieces(s[used], o[used], weight[used], shape_s[used], shape_o[used])


# ------------------------------------------------------------------ the interface of two face sets
@dataclass(eq=False)
class Interface:
    """Where two face sets lie against each other, integrated: all a conductance needs but its value."""

    n: int  # nodes of the mesh
    faces_a: tuple[int, ...]
    faces_b: tuple[int, ...]
    G: sp.csr_matrix  # (n, n) m^2: int (N_a - N_b)(N_a - N_b) dA; times a conductance it is the matrix of the term
    side_a: np.ndarray  # (n,) m^2: int N_a dA over the area that found a partner
    side_b: np.ndarray  # (n,) m^2: int N_b dA over the same area
    area_a: float  # m^2 of all of faces_a
    area_b: float
    matched_a: float  # m^2 of faces_a that lie against faces_b, measured on a
    matched_b: float  # m^2 of faces_b that lie against faces_a, measured on b
    links: np.ndarray  # (m, 2) a node of a and a node of b for every pair of triangles that touch
    #: Triangles of the mesh (rows of ``mesh.tris``) on faces_a, and on faces_b, that found a partner.
    tri_a: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    tri_b: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    @property
    def area(self) -> float:
        """Area that conducts, m^2: the mean of what the two sides measure (the same on flat faces)."""
        return 0.5 * (self.matched_a + self.matched_b)

    @property
    def share_a(self) -> float:
        """Share of the area of faces_a that lies against faces_b. Never above 1: on a curved face the pieces and the
        whole triangles are two integration rules for the same area, and they differ in the last digits."""
        return min(1.0, self.matched_a / self.area_a) if self.area_a > 0.0 else 0.0

    @property
    def share_b(self) -> float:
        return min(1.0, self.matched_b / self.area_b) if self.area_b > 0.0 else 0.0


def _scatter(n: int, conn: np.ndarray, blocks: np.ndarray) -> sp.csr_matrix:
    m = conn.shape[1]
    rows = np.broadcast_to(conn[:, :, None], (len(conn), m, m)).ravel()
    cols = np.broadcast_to(conn[:, None, :], (len(conn), m, m)).ravel()
    return sp.coo_matrix((blocks.ravel(), (rows, cols)), shape=(n, n)).tocsr()


def find_interface(mesh: Mesh, faces_a: Sequence[int], faces_b: Sequence[int]) -> Interface:
    """Integrate the interface of two face sets of a mesh that share no nodes there (see the module text).

    Nothing is refused here: face sets that do not touch give an interface of no area.
    """
    from fea.fem import thermal

    n = mesh.n_nodes
    ids_a, ids_b = tuple(int(i) for i in faces_a), tuple(int(i) for i in faces_b)
    tri_a, tri_b = mesh.face_tris(list(ids_a)), mesh.face_tris(list(ids_b))
    a, b = _Triangles.of(mesh.nodes, mesh.tris[tri_a]), _Triangles.of(mesh.nodes, mesh.tris[tri_b])
    G = sp.csr_matrix((n, n))
    sides = [np.zeros(n), np.zeros(n)]
    matched = [0.0, 0.0]
    links = []
    met = [np.zeros(len(tri_a), dtype=bool), np.zeros(len(tri_b), dtype=bool)]
    for turn, (s, o) in enumerate(((a, b), (b, a))):
        for p in _pieces(s, o):
            met[turn][p.s] = True
            met[1 - turn][p.o] = True
            jump = np.concatenate([p.shape_s, -p.shape_o], axis=2)  # (np, nq, 12): T_s - T_o at the points
            conn = np.hstack([s.tris[p.s], o.tris[p.o]])
            G = G + _scatter(n, conn, np.einsum("pq,pqi,pqj->pij", p.weight, jump, jump))
            sides[turn] += np.bincount(s.tris[p.s].ravel(), weights=np.einsum("pq,pqi->pi", p.weight, p.shape_s).ravel(), minlength=n)
            sides[1 - turn] += np.bincount(o.tris[p.o].ravel(), weights=np.einsum("pq,pqi->pi", p.weight, p.shape_o).ravel(), minlength=n)
            matched[turn] += float(p.weight.sum())
            if turn == 0:
                links.append(np.column_stack([s.tris[p.s, 0], o.tris[p.o, 0]]))
    G = thermal._symmetric_global(0.5 * G)
    links = np.unique(np.vstack(links), axis=0) if links else np.zeros((0, 2), dtype=np.int64)
    return Interface(n, ids_a, ids_b, G, 0.5 * sides[0], 0.5 * sides[1], thermal.surface_area(mesh, list(ids_a)),
                     thermal.surface_area(mesh, list(ids_b)), matched[0], matched[1], links.astype(np.int64), tri_a[met[0]], tri_b[met[1]])


def touching_shares(mesh: Mesh, part: np.ndarray, candidates: np.ndarray | None = None) -> tuple[np.ndarray, dict[tuple[int, int], float]]:
    """Where parts of a mesh that share no nodes lie against each other.

    ``part`` (n_tris,) labels the part every surface triangle belongs to; only triangles of different parts are
    compared. ``candidates`` marks the triangles to look at (default: all). Returns the share (n_tris,) of each
    triangle's area that lies against a triangle of another part, and the area (m^2) per pair of CAD faces
    ``(face, other face)`` with the lower id first.
    """
    share = np.zeros(mesh.n_tris)
    which = np.arange(mesh.n_tris) if candidates is None else np.flatnonzero(candidates)
    if which.size == 0 or np.unique(part[which]).size < 2:
        return share, {}
    t = _Triangles.of(mesh.nodes, mesh.tris[which])
    label = part[which]
    covered = np.zeros(which.size)
    pairs: dict[tuple[int, int], float] = {}
    for p in _pieces(t, t, (label, label)):
        area = p.weight.sum(axis=1)
        covered += np.bincount(p.s, weights=area, minlength=which.size)
        face_s, face_o = mesh.tri_face[which[p.s]], mesh.tri_face[which[p.o]]
        for (fs, fo), value in zip(*_sum_by_pair(face_s, face_o, area), strict=True):
            if fs < fo:  # every pair of triangles is met twice, once from each side
                pairs[(int(fs), int(fo))] = pairs.get((int(fs), int(fo)), 0.0) + float(value)
    points, weights = tri_rule_degree(PIECE_RULE_DEGREE)
    slope = tri6_grad(points)
    t1, t2 = np.einsum("qn,tni->tqi", slope[..., 0], t.x), np.einsum("qn,tni->tqi", slope[..., 1], t.x)
    whole = np.linalg.norm(np.cross(t1, t2), axis=2) @ weights
    share[which] = np.clip(covered / np.where(whole > 0.0, whole, 1.0), 0.0, 1.0)
    return share, pairs


def _sum_by_pair(first: np.ndarray, second: np.ndarray, values: np.ndarray) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Sums of ``values`` per pair ``(first, second)``: the pairs and their sums."""
    both, inverse = np.unique(np.column_stack([first, second]), axis=0, return_inverse=True)
    return [tuple(row) for row in both.tolist()], np.bincount(inverse.reshape(-1), weights=values, minlength=len(both))


# ------------------------------------------------------------------ the contacts of a study
@dataclass(eq=False)
class ThermalContact:
    """One contact of a study as the conduction equations hold it."""

    index: int  # position in ``StudySpec.contacts``
    kind: str  # bonded, frictionless or frictional
    interface: Interface
    conductance: float  # W/(m^2 K), the value in the equations
    perfect: bool  # True: a bonded contact with no conductance given, held by ``perfect_conductance``

    @property
    def K(self) -> sp.csr_matrix:
        """The matrix this contact adds to the conduction matrix, W/K."""
        return self.conductance * self.interface.G

    def heat(self, temperature: np.ndarray) -> float:
        """Heat (W) that crosses from faces_a to faces_b at these temperatures; negative when it goes the other way."""
        return self.conductance * float((self.interface.side_a - self.interface.side_b) @ temperature)

    def record(self, temperature: np.ndarray | None = None) -> dict[str, Any]:
        """The contact as a result holds it (plain numbers), with the heat that crosses when temperatures are given."""
        face = self.interface
        row: dict[str, Any] = {
            "contact": self.index, "kind": self.kind, "faces_a": list(face.faces_a), "faces_b": list(face.faces_b),
            "conductance": float(self.conductance), "basis": "perfect contact" if self.perfect else "given",
            "area": float(face.area), "matched_share_a": float(face.share_a), "matched_share_b": float(face.share_b),
        }
        if temperature is not None and face.area > 0.0:
            mean_a, mean_b = float(face.side_a @ temperature) / face.area, float(face.side_b @ temperature) / face.area
            row.update(heat=self.heat(temperature), temperature_a=mean_a, temperature_b=mean_b)
        return row


def _names(ids: Sequence[int]) -> str:
    ids = sorted(ids)
    return f"{'face' if len(ids) == 1 else 'faces'} {', '.join(map(str, ids))}"


def _shared(mesh: Mesh, faces_a: Sequence[int], faces_b: Sequence[int]) -> tuple[int, int]:
    """How many nodes two face sets share, and how many the smaller of the two has."""
    a, b = mesh.face_nodes(list(faces_a)), mesh.face_nodes(list(faces_b))
    return int(np.intersect1d(a, b, assume_unique=True).size), int(min(a.size, b.size))


def contact_refusal(contact: Any, mesh: Mesh | None = None, faces_a: Sequence[int] | None = None, faces_b: Sequence[int] | None = None, *,
                    touching: bool = False) -> tuple[str, str, str] | None:
    """Why the heat across one contact cannot be worked out, as (code, what is wrong with it, hint), or None.

    The second entry goes on after the name of the contact ("contact 0 ..."). Without the mesh only the contact itself
    is judged; ``faces_a`` and ``faces_b`` are its face ids when the caller has settled them (default: those of the
    contact, if they are ids). With ``touching`` the faces are also looked at: they must lie against each other somewhere.

    * A contact that can part (frictionless or frictional) has no perfect thermal contact: it must give a conductance.
    * Faces that share nodes are one mesh there, and the temperature cannot jump: a conductance, or a contact that
      can part, has no meaning on them and is refused, not left out without a word.
    """
    if contact.kind != "bonded" and contact.conductance is None:
        return ("contact_conductance_missing",
                f"is {contact.kind} and gives no conductance: faces that can part are not in perfect thermal contact, so nothing says how "
                "much heat crosses them",
                "give the contact a conductance, the heat flow per area and per kelvin across the joint (1 over its contact resistance), or "
                "make it bonded for perfect thermal contact")
    if faces_a is None or faces_b is None:
        if getattr(contact.faces_a, "by", None) != "id" or getattr(contact.faces_b, "by", None) != "id":
            return None
        faces_a, faces_b = contact.faces_a.ids, contact.faces_b.ids
    if mesh is None or not len(faces_a) or not len(faces_b):
        return None
    common, smaller = _shared(mesh, faces_a, faces_b)
    if common and (contact.conductance is not None or contact.kind != "bonded"):
        what = f"gives a conductance of {contact.conductance:g} W/(m^2 K)" if contact.conductance is not None else f"is {contact.kind}"
        return ("contact_on_shared_nodes",
                f"{what}, and its two sides share {common} of {smaller} nodes: they are one mesh there, so the temperature cannot differ "
                "across it",
                "mesh the bodies with mesh.conformal_interfaces false, so that each side has its own nodes, or leave the conductance out "
                "and make the contact bonded: bodies that share their nodes conduct as one piece")
    if touching and common < smaller and not find_interface(mesh, faces_a, faces_b).area > 0.0:
        return _apart(faces_a, faces_b)
    return None


def _apart(faces_a: Sequence[int], faces_b: Sequence[int]) -> tuple[str, str, str]:
    """The refusal of a contact whose faces do not touch."""
    return ("contact_faces_apart",
            f"joins {_names(faces_a)} and {_names(faces_b)}, which do not lie against each other anywhere, so no heat can cross",
            f"name the faces that touch: faces count as touching where they face each other and lie closer than {GAP_TOLERANCE:g} of an "
            "element size")


def refusal(study: StudySpec, mesh: Mesh | None = None) -> tuple[str, str, str] | None:
    """Why the heat across a contact of this study cannot be worked out, as (code, reason, hint), or None.

    The first contact that ``contact_refusal`` refuses, named. Whether the faces touch is not looked at here: that
    takes the interface itself, which ``assemble_contacts`` works out and refuses by name.
    """
    for k, c in enumerate(study.contacts):
        problem = contact_refusal(c, mesh)
        if problem is not None:
            code, what, hint = problem
            return code, f"contact {k} {what}", f"contacts[{k}]: {hint}"
    return None


def perfect_conductance(mesh: Mesh, materials: dict[int, Material], interface: Interface) -> float:
    """The conductance (W/(m^2 K)) that stands for perfect contact across an interface.

    ``PERFECT_CONTACT_FACTOR`` times ``k / size`` of the side where that is smaller: ``k`` the lowest conductivity of
    the bodies on that side and ``size`` the square root of twice the mean area of its triangles that found a partner.
    One value for the whole contact, so a uniform flux crosses it with a uniform jump.
    """
    from fea.fem import thermal

    per_side = []
    for tri in (interface.tri_a, interface.tri_b):
        bodies = np.unique(mesh.tet_body[mesh.tri_tet[tri]])
        k = min(thermal._conductivity(thermal._material_of(materials, int(body))) for body in bodies)
        area, _ = mesh.tri_areas_normals(tri)
        per_side.append(k / float(np.sqrt(2.0 * area.mean())))
    return PERFECT_CONTACT_FACTOR * min(per_side)


def assemble_contacts(mesh: Mesh, study: StudySpec, materials: dict[int, Material]) -> tuple[list[ThermalContact], list[str]]:
    """The contacts of a resolved study that need an interface term, and notes on those that need none.

    A bonded contact whose smaller side shares all its nodes with the other is one mesh already and adds nothing. Any
    other contact is integrated over the area where its faces lie against each other; a bonded one with no
    conductance gets ``perfect_conductance``. Raises ``InputError`` by name for a contact that cannot be honoured
    (``refusal``), and for one whose faces do not touch anywhere.
    """
    problem = refusal(study, mesh)
    if problem is not None:
        code, reason, hint = problem
        raise InputError(f"the heat across a contact cannot be worked out: {reason}", code=code, hint=hint)
    contacts: list[ThermalContact] = []
    notes: list[str] = []
    for k, c in enumerate(study.contacts):
        for side in (c.faces_a, c.faces_b):
            if getattr(side, "by", None) != "id":
                raise InputError(f"contact {k} uses a '{getattr(side, 'by', '?')}' face selector", code="unresolved_selector",
                                 hint="resolve the study (fea.core.study.resolve_study) before assembling")
        common, smaller = _shared(mesh, c.faces_a.ids, c.faces_b.ids)
        if common == smaller:
            notes.append(f"contact {k} (bonded) joins faces that share their nodes: the bodies are one mesh there and conduct as one piece, "
                         "so nothing was added")
            continue
        interface = find_interface(mesh, c.faces_a.ids, c.faces_b.ids)
        if not interface.area > 0.0:
            code, what, hint = _apart(interface.faces_a, interface.faces_b)
            raise InputError(f"the heat across a contact cannot be worked out: contact {k} {what}", code=code, hint=f"contacts[{k}]: {hint}",
                             details={"contact": k, "faces_a": list(interface.faces_a), "faces_b": list(interface.faces_b)})
        perfect = c.conductance is None
        value = perfect_conductance(mesh, materials, interface) if perfect else float(c.conductance)
        contacts.append(ThermalContact(k, c.kind, interface, value, perfect))
        if common:
            notes.append(f"contact {k} joins faces that share {common} of {smaller} nodes: where the nodes are shared the bodies conduct "
                         "as one piece, and the rest is joined across the two meshes")
    return contacts, notes


# ------------------------------------------------------------------ what a result says
def _area_text(area: float) -> str:
    return f"{area * 1e4:.4g} cm^2" if area < 1.0 else f"{area:.4g} m^2"


def statement(contact: ThermalContact) -> str:
    """What was assumed about the heat across one contact, in one paragraph for the list of assumptions."""
    face = contact.interface
    where = (f"{_names(face.faces_a)} and {_names(face.faces_b)} lie against each other over {_area_text(face.area)}: "
             f"{100.0 * face.share_a:.3g} % of the first and {100.0 * face.share_b:.3g} % of the second. Heat crosses only there")
    if contact.perfect:
        return (f"contacts[{contact.index}] (bonded, no conductance given) is perfect thermal contact between two meshes that share no "
                f"nodes. It is held by a conductance of {contact.conductance:.4g} W/(m^2 K), {PERFECT_CONTACT_FACTOR:g} times that of one "
                f"element of the less conducting side, so a temperature jump of a {PERFECT_CONTACT_FACTOR:g}th of the difference across "
                f"one element is left. {where}.")
    closed = "" if contact.kind == "bonded" else (f" The contact is {contact.kind}: it is taken as closed wherever the faces touch in "
                                                   "the mesh, whatever the load does to it.")
    return (f"contacts[{contact.index}] ({contact.kind}) passes heat with the conductance given, {contact.conductance:.4g} W/(m^2 K), the "
            f"same over the whole area: it does not change with pressure or temperature.{closed} {where}.")


def statements(contacts: Sequence[ThermalContact]) -> list[Assumption]:
    """The rows for a result's list of assumptions, one per contact."""
    return [Assumption(text=statement(c), source="engine" if c.perfect else "owner", topic="contact") for c in contacts]


def contact_records(contacts: Sequence[ThermalContact], temperature: np.ndarray | None = None) -> list[dict[str, Any]]:
    """One plain row per contact for a result step (``ThermalContact.record``)."""
    return [c.record(temperature) for c in contacts]


def step_meta(contacts: Sequence[ThermalContact], temperature: np.ndarray) -> dict[str, Any]:
    """What a result step's ``meta`` holds about the contacts, under ``contacts``; nothing when there are none."""
    return {"contacts": contact_records(contacts, temperature)} if contacts else {}


def contact_check(contacts: Sequence[ThermalContact], temperature: np.ndarray, when: str = "") -> Check:
    """What crossed each contact at these temperatures, and whether enough of its faces found a partner.

    A warning when less than ``MATCHED_SHARE_WARN`` of both sides of a contact lie against the other side: the faces
    named are then likely not the ones that touch. A small face on a large one is no warning: all of it has a partner.
    ``when`` says which state the temperatures are, for a run in time (" at the end of the run").
    """
    parts, doubts = [], []
    least = 1.0
    for c in contacts:
        face, row = c.interface, c.record(temperature)
        best = max(face.share_a, face.share_b)
        least = min(least, best)
        parts.append(f"contacts[{c.index}]: {row['heat']:.4g} W{when} from {_names(face.faces_a)} to {_names(face.faces_b)} over "
                     f"{_area_text(face.area)} ({100.0 * face.share_a:.3g} % of the first, {100.0 * face.share_b:.3g} % of the second), at "
                     f"{c.conductance:.4g} W/(m^2 K){' for perfect contact' if c.perfect else ''}.")
        if best < MATCHED_SHARE_WARN:
            doubts.append(f"contacts[{c.index}]")
    doubt = (f" Less than {100.0 * MATCHED_SHARE_WARN:g} % of both sides of {' and '.join(doubts)} lie against the other side: check that "
             "the faces named are the ones that touch.") if doubts else ""
    return Check(name=CHECK_CONTACT, kind="note", status="warn" if doubts else "pass", value=float(least), limit=MATCHED_SHARE_WARN, unit="1",
                 message="Heat crosses between meshes that share no nodes, where the faces of a contact lie against each other. "
                         + " ".join(parts) + doubt,
                 details={"contacts": contact_records(contacts, temperature)})


# ------------------------------------------------------------------ parts that share no nodes
def separate_groups(mesh: Mesh) -> tuple[list[list[int]], np.ndarray]:
    """The parts of a mesh that share no node with each other: the body ids of each, and the part of every tetrahedron."""
    corners = mesh.tets[:, :4].astype(np.int64)
    rows, cols = np.repeat(corners[:, 0], 3), corners[:, 1:].ravel()
    graph = sp.coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(mesh.n_nodes, mesh.n_nodes))
    _, part = np.unique(csgraph.connected_components(graph, directed=False)[1][corners[:, 0]], return_inverse=True)
    part = part.reshape(-1)
    return [sorted({int(b) for b in mesh.tet_body[part == k]}) for k in range(int(part.max()) + 1 if part.size else 0)], part


def parts_check(mesh: Mesh, contacts: Sequence[ThermalContact], *, groups: list[list[int]] | None = None,
                touching: dict[tuple[int, int], float] | None = None, cooled: bool = False) -> Check | None:
    """What a run did with parts of the mesh that share no nodes; None when the mesh is one part.

    Heat passes between such parts through the contacts alone. A warning where two of them lie against each other
    with no contact (no heat crosses there), and when parts are left that exchange no heat with the others.

    ``groups`` (the body ids of each part) and ``touching`` (the area over which two faces of different parts lie
    against each other, as ``touching_shares`` gives it) are worked out here unless the caller has them already.
    ``cooled``: a fluid cools the parts, and the message says what the finding means for that.
    """
    part = None
    if groups is None:
        groups, part = separate_groups(mesh)
    if len(groups) <= 1:
        return None
    if touching is None:
        if part is None:
            part = separate_groups(mesh)[1]
        touching = touching_shares(mesh, part[mesh.tri_tet])[1]
    of_body = {body: k for k, group in enumerate(groups) for body in group}
    island = list(range(len(groups)))  # parts that a contact joins get the same number

    def root(k: int) -> int:
        while island[k] != k:
            k = island[k]
        return k

    joined: set[frozenset[int]] = set()
    for c in contacts:
        face = c.interface
        joined |= {frozenset((a, b)) for a in face.faces_a for b in face.faces_b}
        sides = [of_body[int(b)] for tri in (face.tri_a, face.tri_b) for b in np.unique(mesh.tet_body[mesh.tri_tet[tri]])]
        for k in sides[1:]:
            island[root(k)] = root(sides[0])
    islands = len({root(k) for k in range(len(groups))})
    loose = sorted((pair, area) for pair, area in touching.items() if frozenset(pair) not in joined)
    text = f"The mesh is in {len(groups)} parts that share no nodes."
    if contacts:
        text += f" Heat passes between them through {len(contacts)} contact{'s' if len(contacts) > 1 else ''} of the study."
    if islands > 1:
        text += (f" {'They form' if contacts else 'They are'} {islands} {'groups' if contacts else 'parts'} that exchange no heat with "
                 f"each other: each {'is cooled on its own' if cooled else 'has its temperatures from its own conditions alone'}.")
    if loose:
        shown = "; ".join(f"face {a} and face {b} ({area * 1e4:.3g} cm^2)" for (a, b), area in loose[:MAX_PAIRS_IN_TEXT])
        more = f" and {len(loose) - MAX_PAIRS_IN_TEXT} more pairs" if len(loose) > MAX_PAIRS_IN_TEXT else ""
        text += (f" These faces lie against each other with no contact between them: {shown}{more}. No heat crosses there"
                 f"{', and they are not cooled there' if cooled else ''}. Give the study a contact between them if heat passes.")
    return Check(name=CHECK_PARTS, kind="note", status="warn" if loose or islands > 1 else "pass", message=text,
                 details={"bodies": groups, "groups_without_heat_exchange": islands,
                          "touching_without_contact": [{"faces": [a, b], "area": float(area)} for (a, b), area in loose]})


__all__ = [
    "GAP_TOLERANCE",
    "CHECK_CONTACT",
    "CHECK_PARTS",
    "MATCHED_SHARE_WARN",
    "OPPOSED_ANGLE_COSINE",
    "PERFECT_CONTACT_FACTOR",
    "Interface",
    "ThermalContact",
    "assemble_contacts",
    "contact_check",
    "contact_refusal",
    "contact_records",
    "find_interface",
    "parts_check",
    "perfect_conductance",
    "refusal",
    "separate_groups",
    "statement",
    "statements",
    "step_meta",
    "touching_shares",
]
