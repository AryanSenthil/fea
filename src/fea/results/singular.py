"""Where an elastic stress is singular: one rule, read by the result store and by the confidence card.

A linear elastic stress has no finite value along some edges of a model, whatever the mesh (Williams 1952,
J. Appl. Mech. 19, 526-528). The edges named here, each with a code:

* ``reentrant_edge``: a sharp re-entrant edge of the part, inside one body or where the outer faces of two bodies
  that share their nodes meet (a block on a plate): the stress does not ask which body a face belongs to;
* ``support_edge``: the rim of a sticking support (fixed, or a prescribed displacement that holds a
  tangential direction) where it meets a free or loaded face, at any angle met in practice, and where it
  meets a sliding support at more than a right angle inside; and every edge that an edge support holds in a
  direction in which no support holds a face beside it: a line has no width, so the stress at it has no limit;
* ``sliding_support_edge``: the rim of a sliding support only where the part meets the support plane at
  more than a right angle inside. A sliding support acts as a mirror, and the mirrored part then has a
  re-entrant edge;
* ``contact_edge``: the rim of a contact face, whatever the angle, because the other body's shape is not
  looked at;
* ``load_edge``: the edge of a load that pulls along the surface (a force or a moment with a tangential part)
  where the surface runs on smoothly, as at the border of a patch on a flat side. The stress grows there with
  the logarithm of the element size: by 0.38 of the tangential load per unit area at each halving of the
  elements (measured on a flat side, plane strain; theory gives 0.39), about a tenth of the peak.

Not singular, and not named: the inside of a supported face, the edge of a pressure or of any load along the
normal (the stress jumps there and stays bounded), and the edge of a tangential load at a corner of the part
(where the surface turns away by 30 degrees the peak settles: 0.004 of the load per halving).

The codes fall in three kinds that call for different action. ``geometry``: a re-entrant edge belongs to the
part; the real stress there depends on the real radius, so the peak is unknown until a fillet is modelled.
``support``: a rim is an artefact of an ideal support or contact; the stress a short distance away is not
affected by it, so it is read there. ``load``: the same for a load that stops at a line, and weaker. A fourth
kind, ``point``, has advice here and no rule: a load or a support on a single node is found from the stress
field (``fea.fem.error.singularity_suspects``), not from the edges of the model.

Angles are measured on the curved TRI6 surface at the middle of each edge, as
``fea.fem.error.reentrant_edge_nodes`` does, so a coarse mesh of a round bore is neither a row of sharp
edges nor wider than a right angle where it meets a symmetry plane. This is a screen on the mesh and the
study: it cannot tell a fillet the elements do not resolve from a sharp edge, an edge support whose edge cannot be
found in the mesh is not seen (``edge_support_nodes`` says why), and a peak that it does not name can still
depend on the mesh. A study has no load or support on a single node, so there is no rule for one.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fea.core.errors import FeaError, InputError
from fea.core.mesh import Mesh
from fea.fem.elemgeom import tri_geometry
from fea.fem.error import SHARP_EDGE_ANGLE_DEG, outer_triangles
from fea.fem.shape import TRI6_NODES, tri6_grad, tri_rule_degree

__all__ = [
    "ADVICE", "CONTACT_EDGE", "GEOMETRY", "KIND", "LOAD", "LOAD_EDGE", "NORMAL_ALIGNMENT_DEG", "POINT", "REENTRANT_EDGE",
    "SHARP_EDGE_ANGLE_DEG", "SHEAR_JUMP_SHARE", "SMOOTH_SURFACE_ANGLE_DEG",
    "SLIDING_SUPPORT_EDGE", "SLIDING_SUPPORT_SAFE_ANGLE_DEG", "SUPPORT", "SUPPORT_EDGE", "BoundaryEdges",
    "SingularEdges", "boundary_edges", "edge_support_nodes", "singular_edges", "singular_reasons", "support_faces",
]

# ``SHARP_EDGE_ANGLE_DEG``: a concave edge whose two surface normals differ by at least this angle is a sharp
# re-entrant edge. There is one number, ``fea.fem.error.SHARP_EDGE_ANGLE_DEG``: the error estimator screens with it too.
#: Up to this interior angle the rim of a sliding support is not singular (theory: a right angle; the
#: margin allows for the mesh).
SLIDING_SUPPORT_SAFE_ANGLE_DEG = 95.0
#: Where a tangential load stops, the surface counts as smooth from this interior angle up. Theory: on a flat side the
#: von Mises stress in plane strain grows by (2/pi) ln 2 sqrt(1 - nu + nu^2) = 0.39 of the load per unit area at each
#: halving of the element size h (nu 0.3). Where the surface turns away, to an interior angle a, the growth fades as
#: (h/s)^m, with s the size of the part and m > 0 the first root of sin((1 + m) a) = -(1 + m) sin(a) (Williams 1952).
#: At h/s = 0.001 that leaves 0.17 for a turn of 10 degrees, 0.10 at 15, 0.05 at 20 and 0.01 at 30, so from about 20 degrees
#: on the peak settles. Runs of the time the limit was set gave 0.18, 0.11, 0.06 and 0.004; their report was not kept, and
#: ``tests/results/test_singular_smooth_limit.py`` works the numbers out again.
SMOOTH_SURFACE_ANGLE_DEG = 160.0
#: The tangential part of the step in the load across an edge, over the whole step, from which it is named: at
#: a tenth the peak grows by less than 0.04 of the load per halving.
SHEAR_JUMP_SHARE = 0.1
#: A prescribed displacement counts as acting along a face normal when they agree to this angle.
NORMAL_ALIGNMENT_DEG = 1.0

REENTRANT_EDGE = "reentrant_edge"
SUPPORT_EDGE = "support_edge"
SLIDING_SUPPORT_EDGE = "sliding_support_edge"
CONTACT_EDGE = "contact_edge"
LOAD_EDGE = "load_edge"
GEOMETRY, SUPPORT, LOAD, POINT = "geometry", "support", "load", "point"
#: Code -> kind: what to do about it.
KIND = {REENTRANT_EDGE: GEOMETRY, SUPPORT_EDGE: SUPPORT, SLIDING_SUPPORT_EDGE: SUPPORT, CONTACT_EDGE: SUPPORT,
        LOAD_EDGE: LOAD}
#: Kind -> what to do, in plain words.
ADVICE = {
    GEOMETRY: "Read the stress a short distance away, or add a fillet.",
    SUPPORT: "Read the stress away from the support: an ideal support is stiffer than any real one.",
    LOAD: "Read the stress a few elements away from the edge of the load: a real load fades out, it does not stop at a line.",
    POINT: "Read the stress a short distance away, or spread the load or the support over an area.",
}
#: Codes from the weakest reason to the strongest; the strongest names an edge that several rules flag.
_STRENGTH = (LOAD_EDGE, CONTACT_EDGE, SLIDING_SUPPORT_EDGE, SUPPORT_EDGE, REENTRANT_EDGE)
_FREE, _SLIDING, _STICKING = 0, 1, 2

_EDGE_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


@dataclass(frozen=True)
class BoundaryEdges:
    """Every edge of the outside of the part shared by exactly two of its triangles, measured on the curved surface."""

    tri_a: np.ndarray  # (n,) one triangle of the edge, as a row of ``Mesh.tris``
    tri_b: np.ndarray  # (n,) the other
    nodes: np.ndarray  # (n, 3) the edge's two corner nodes and its mid-edge node
    cos_turn: np.ndarray  # (n,) cosine of the angle between the two surface normals at the middle of the edge
    concave: np.ndarray  # (n,) bool: the part is re-entrant along the edge
    normal: np.ndarray  # (n, 3) unit normal of the surface at the middle of the edge, the mean of the two sides

    @property
    def turn(self) -> np.ndarray:
        """Angle between the two surface normals at the middle of each edge, in degrees."""
        return np.degrees(np.arccos(np.clip(self.cos_turn, -1.0, 1.0)))

    @property
    def interior_angle(self) -> np.ndarray:
        """Angle inside the part at each edge, in degrees: 180 on a smooth face, 90 at a box edge, 270 at a notch."""
        return np.where(self.concave, 180.0 + self.turn, 180.0 - self.turn)


@dataclass(frozen=True)
class SingularEdges:
    """Boundary edges where theory gives a singular stress, each with its strongest reason."""

    nodes: np.ndarray  # (n, 3) the edge's two corner nodes and its mid-edge node
    faces: np.ndarray  # (n, 2) CAD face ids of the two triangles, smaller first
    interior_angle: np.ndarray  # (n,) degrees
    code: np.ndarray  # (n,) str: one of the codes of this module
    #: (n,) bool: a ``support_edge`` that an edge support holds and that is not the rim of a held face.
    held_line: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))

    def node_codes(self, *, corners_only: bool = False) -> dict[int, str]:
        """Node -> the strongest code of the singular edges through it."""
        out: dict[int, str] = {}
        cols = slice(0, 2) if corners_only else slice(0, 3)
        for code in _STRENGTH:  # later (stronger) codes overwrite
            out.update(dict.fromkeys(np.unique(self.nodes[self.code == code][:, cols]).tolist(), code))
        return out

    def at(self, node: int) -> np.ndarray:
        """Rows of the singular edges through a node, strongest reason first."""
        rows = np.flatnonzero((self.nodes == int(node)).any(axis=1))
        rank = np.array([-_STRENGTH.index(c) for c in self.code[rows]], dtype=np.int64)
        return rows[np.argsort(rank, kind="stable")]


def boundary_edges(mesh: Mesh) -> BoundaryEdges:
    """The boundary edges of a mesh with the surface turn across each (cached per mesh; arrays are read-only).

    The normals, and the directions that lead from the edge into its two triangles, are taken from the curved
    TRI6 surface at the middle of the shared edge, exactly as ``fea.fem.error.reentrant_edge_nodes`` takes them.
    The side that two bodies with shared nodes have in common is not part of the boundary
    (``fea.fem.error.outer_triangles``), so the edge where their outer faces meet is an edge like any other.
    """
    hit = _EDGE_CACHE.get(mesh)
    if hit is not None and hit[0]() is mesh.nodes and hit[1]() is mesh.tris:
        return hit[2]
    rows = np.flatnonzero(outer_triangles(mesh))
    tris = mesh.tris[rows].astype(np.int64)
    empty = np.zeros(0, dtype=np.int64)
    if len(tris) == 0:
        return BoundaryEdges(empty, empty, np.zeros((0, 3), dtype=np.int64), np.zeros(0), np.zeros(0, dtype=bool), np.zeros((0, 3)))
    _, _, normal, _ = tri_geometry(mesh.nodes, tris, TRI6_NODES[3:], np.ones(3))  # (nt, 3, 3) at local nodes 3, 4, 5
    ends = np.stack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=1)  # (nt, 3, 2)
    key = np.sort(ends, axis=2).reshape(-1, 2)
    key = key[:, 0] * mesh.n_nodes + key[:, 1]
    order = np.argsort(key, kind="stable")
    same = key[order][1:] == key[order][:-1]
    pair = np.flatnonzero(same)
    pair = pair[~np.r_[False, same][pair] & ~np.r_[same, False][pair + 1]]  # shared by exactly two triangles
    a, b = order[pair], order[pair + 1]
    tri_a, loc_a, tri_b, loc_b = a // 3, a % 3, b // 3, b % 3
    n_a, n_b = normal[tri_a, loc_a], normal[tri_b, loc_b]
    # tangent of the surface at the middle of each edge that points towards the far corner of the triangle
    towards = TRI6_NODES[[2, 0, 1]] - TRI6_NODES[3:]
    into = np.einsum("lak,lk,tai->tli", tri6_grad(TRI6_NODES[3:]), towards, mesh.nodes[tris], optimize=True)
    concave = ((np.einsum("ij,ij->i", n_b, into[tri_a, loc_a]) > 0.0)
               & (np.einsum("ij,ij->i", n_a, into[tri_b, loc_b]) > 0.0))
    nodes = np.column_stack([ends[tri_a, loc_a], tris[tri_a, 3 + loc_a]])
    mean = n_a + n_b
    mean /= np.maximum(np.linalg.norm(mean, axis=1), np.finfo(float).tiny)[:, None]
    out = BoundaryEdges(rows[tri_a], rows[tri_b], nodes, np.einsum("ij,ij->i", n_a, n_b), concave, mean)
    for array in (out.tri_a, out.tri_b, out.nodes, out.cos_turn, out.concave, out.normal):
        array.flags.writeable = False
    _EDGE_CACHE[mesh] = (weakref.ref(mesh.nodes), weakref.ref(mesh.tris), out)
    return out


def _get(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, Mapping) else getattr(item, name, None)


def _ids(selector: Any) -> list[int]:
    """Face ids of a resolved selector (model or JSON form); a selector that is not resolved names no face."""
    if selector is None or _get(selector, "by") != "id":
        return []
    return [int(i) for i in _get(selector, "ids") or []]


def _normal_only(mesh: Mesh, face_ids: list[int], support: Any) -> bool:
    """True when the support prescribes one component and it is along the normal of flat faces (a sliding support)."""
    given = [i for i, name in enumerate(("ux", "uy", "uz")) if _get(support, name) is not None]
    if len(given) != 1 or not face_ids:
        return False
    _, normal = mesh.tri_areas_normals(mesh.face_tris(face_ids))
    return bool(np.all(np.abs(normal[:, given[0]]) >= math.cos(math.radians(NORMAL_ALIGNMENT_DEG))))


def support_faces(mesh: Mesh, study: Any) -> tuple[dict[int, str], set[int]]:
    """Face id -> "sticking" or "sliding" for every supported face of a study, and the set of contact faces.

    ``study`` is a ``StudySpec`` or its JSON form (``ResultSet.study``). A frictionless support, and a
    prescribed displacement along the normal of flat faces only, slide; every other support sticks. A face
    under several supports takes the strongest.
    """
    rank: dict[int, int] = {}
    for support in _get(study, "supports") or []:
        ids = _ids(_get(support, "faces"))
        kind = _get(support, "kind")
        sliding = kind == "frictionless" or (kind == "displacement" and _normal_only(mesh, ids, support))
        for face in ids:
            rank[face] = max(rank.get(face, _FREE), _SLIDING if sliding else _STICKING)
    contact = {face for c in _get(study, "contacts") or [] for key in ("faces_a", "faces_b")
               for face in _ids(_get(c, key))}
    return {face: "sliding" if r == _SLIDING else "sticking" for face, r in rank.items()}, contact


def edge_support_nodes(mesh: Mesh, support: Any) -> np.ndarray:
    """The nodes that an edge support holds, corner and mid-edge nodes, sorted: those the solvers hold.

    ``support`` is an ``EdgeDisplacement`` or its JSON form. Raises a ``FeaError`` when its faces are not resolved to
    ids or the edge cannot be found in this mesh.
    """
    from fea.fem.constraints import edge_nodes

    edges = _get(support, "edges")
    sides = [_ids(_get(edges, key)) if edges is not None else [] for key in ("faces_a", "faces_b")]
    if not all(sides):
        raise InputError("the faces of its edge are not resolved to ids", code="unresolved_selector",
                         hint="run fea.core.study.resolve_study on the study first")
    return edge_nodes(mesh, *sides, near=_get(edges, "near"))


def _given(support: Any) -> np.ndarray:
    """(3,) bool: the directions x, y, z in which a prescribed displacement holds."""
    return np.array([_get(support, name) is not None for name in ("ux", "uy", "uz")])


def _held_lines(mesh: Mesh, study: Any, edges: BoundaryEdges) -> np.ndarray:
    """(n,) bool: an edge support holds the edge in a direction in which neither face beside it is held.

    A line that only repeats what a support of a face does there (the border of a fixed face, or uy = 0 on the border
    of a symmetry plane y = 0) adds nothing.
    """
    out = np.zeros(len(edges.nodes), dtype=bool)
    lines = [s for s in _get(study, "supports") or [] if _get(s, "kind") == "edge_displacement"]
    if not lines:
        return out
    holds = np.zeros((int(mesh.tri_face.max(initial=0)) + 1, 3), dtype=bool)
    for support in _get(study, "supports") or []:
        kind = _get(support, "kind")
        for face in _ids(_get(support, "faces")):
            if not 0 <= face < len(holds):
                continue
            if kind == "frictionless":
                _, normal = mesh.tri_areas_normals(mesh.face_tris([face]))
                holds[face] |= np.all(np.abs(normal) >= math.cos(math.radians(NORMAL_ALIGNMENT_DEG)), axis=0)
            else:
                holds[face] |= True if kind == "fixed" else _given(support)
    beside = holds[mesh.tri_face[edges.tri_a]] | holds[mesh.tri_face[edges.tri_b]]
    for support in lines:
        try:
            nodes = edge_support_nodes(mesh, support)
        except FeaError:  # the note at a node says so (fea.results.query.stress_at_singularity_note)
            continue
        # a mid-edge node belongs to one edge, so it tells the held edges from those that only end on them
        out |= np.isin(edges.nodes[:, 2], nodes) & (_given(support) & ~beside).any(axis=1)
    return out


def _shear_steps(mesh: Mesh, study: Any, edges: BoundaryEdges) -> np.ndarray:
    """(n,) bool: the study's loads change across the edge by a traction with a tangential part.

    A force is an even traction over its faces and a moment the traction ``w x (x - c)`` that
    ``fea.core.study.MomentLoad`` defines; a pressure has no tangential part. Loads on both sides of an edge are
    added up first, so an edge between two faces of the same load is no step.
    """
    middle = mesh.nodes[edges.nodes[:, 2]]
    step = np.zeros_like(middle)
    for load in _get(study, "loads") or []:
        kind, ids = _get(load, "kind"), _ids(_get(load, "faces"))
        tris = mesh.face_tris(ids) if ids and kind in ("force", "moment") else ()
        if len(tris) == 0:
            continue
        side = np.isin(mesh.tri_face, ids)
        change = side[edges.tri_a].astype(np.float64) - side[edges.tri_b]
        vector = np.asarray(_get(load, "vector"), dtype=np.float64)
        points, weights = tri_rule_degree(4)
        _, area, _, x = tri_geometry(mesh.nodes, mesh.tris[tris], points, weights)
        x, area = x.reshape(-1, 3), area.reshape(-1)
        if kind == "force":
            traction = np.broadcast_to(vector / area.sum(), middle.shape)
        else:
            centre = area @ x / area.sum()
            arm = x - centre
            second = np.einsum("p,pi,pj->ij", area, arm, arm)
            turn = np.linalg.pinv(np.trace(second) * np.eye(3) - second) @ vector
            traction = np.cross(turn, middle - centre)
        step += change[:, None] * traction
    normal = edges.normal
    along = step - np.einsum("ij,ij->i", step, normal)[:, None] * normal
    size = np.linalg.norm(step, axis=1)
    largest = size.max(initial=0.0)
    return (size > 1e-9 * largest) & (np.linalg.norm(along, axis=1) > SHEAR_JUMP_SHARE * size) if largest > 0.0 else size > 0.0


def singular_edges(mesh: Mesh, study: Any = None, *, sharp_edge_angle_deg: float = SHARP_EDGE_ANGLE_DEG,
                   sliding_safe_angle_deg: float = SLIDING_SUPPORT_SAFE_ANGLE_DEG) -> SingularEdges:
    """Every boundary edge where theory gives a singular stress (the rules are in the module docstring).

    Without a ``study`` only sharp re-entrant edges are found. An edge that several rules flag is given its
    strongest reason: a re-entrant edge, then a sticking rim, a sliding rim, a contact rim, the edge of a load.
    """
    edges = boundary_edges(mesh)
    face_a, face_b = mesh.tri_face[edges.tri_a], mesh.tri_face[edges.tri_b]
    masks = {REENTRANT_EDGE: edges.concave & (edges.cos_turn <= math.cos(math.radians(sharp_edge_angle_deg)))}
    line = np.zeros(len(edges.nodes), dtype=bool)
    if study is not None:
        kinds, contact = support_faces(mesh, study)
        rank = {"sliding": _SLIDING, "sticking": _STICKING}
        lookup = np.zeros(int(mesh.tri_face.max(initial=0)) + 1, dtype=np.int8)
        for face, kind in kinds.items():
            if 0 <= face < len(lookup):
                lookup[face] = rank[kind]
        kind_a, kind_b = lookup[face_a], lookup[face_b]
        high, low = np.maximum(kind_a, kind_b), np.minimum(kind_a, kind_b)
        differ = face_a != face_b
        wide = edges.interior_angle > sliding_safe_angle_deg
        in_contact = np.isin(mesh.tri_face, sorted(contact))
        masks[CONTACT_EDGE] = in_contact[edges.tri_a] != in_contact[edges.tri_b]
        masks[SLIDING_SUPPORT_EDGE] = differ & (high == _SLIDING) & wide
        rim = differ & (high == _STICKING) & ((low == _FREE) | ((low == _SLIDING) & wide))
        line = _held_lines(mesh, study, edges) & ~rim
        masks[SUPPORT_EDGE] = rim | line
        smooth = differ & (low != _STICKING) & (edges.interior_angle >= SMOOTH_SURFACE_ANGLE_DEG)
        masks[LOAD_EDGE] = smooth & _shear_steps(mesh, study, edges) if smooth.any() else smooth
    code = np.full(len(edges.nodes), "", dtype=object)
    for name in _STRENGTH:  # later (stronger) codes overwrite
        if name in masks:
            code[masks[name]] = name
    keep = np.flatnonzero(code != "")
    faces = np.sort(np.column_stack([face_a[keep], face_b[keep]]), axis=1).astype(np.int64)
    return SingularEdges(nodes=edges.nodes[keep], faces=faces, interior_angle=edges.interior_angle[keep],
                         code=code[keep].astype(str), held_line=line[keep] & (code[keep] == SUPPORT_EDGE))


def _text(code: str, faces: Iterable[int], interior: float, held_line: bool = False) -> tuple[str, str]:
    """(short name of the edge, sentence saying why the stress there is singular)."""
    a, b = (int(f) for f in faces)
    between = f"faces {a} and {b}" if a != b else f"two parts of face {a}"
    if code == REENTRANT_EDGE:
        return (f"sharp re-entrant edge between {between}",
                f"on a sharp re-entrant edge between {between} (about {interior:.0f} deg inside); elastic stress there "
                "grows without limit as the mesh is refined")
    if code == SUPPORT_EDGE and held_line:
        return ("edge held by an edge support",
                f"on an edge that an edge support holds (between {between}); a line has no width, so the stress at it grows "
                "without limit as the mesh is refined")
    if code == SUPPORT_EDGE:
        return ("edge of a fixed support",
                f"on the edge of a fixed support (between {between}); an ideal support is infinitely stiff, so the "
                "stress at its edge has no converged value")
    if code == SLIDING_SUPPORT_EDGE:
        return ("edge of a sliding support that meets the part at more than a right angle",
                f"on the edge of a sliding support that the part meets at about {interior:.0f} deg inside, more than a "
                f"right angle (between {between}); mirrored in the support that is a re-entrant edge")
    if code == LOAD_EDGE:
        return ("edge of a load along a smooth surface",
                f"on the edge of a load that pulls along the surface and stops where the surface runs on (between {between}); "
                "the stress there grows slowly without limit, by about 0.4 of the load per unit area each time the elements "
                "are halved")
    return ("edge of a contact face",
            f"on the edge of a contact face (between {between}); the stress where a contact ends has no converged value")


def singular_reasons(mesh: Mesh, node: int, study: Any = None, *, edges: SingularEdges | None = None,
                     sharp_edge_angle_deg: float = SHARP_EDGE_ANGLE_DEG,
                     sliding_safe_angle_deg: float = SLIDING_SUPPORT_SAFE_ANGLE_DEG) -> list[dict[str, Any]]:
    """Why the stress at a node is singular, strongest reason first; empty when no rule names the node.

    Each reason is JSON-safe: ``code``, ``kind`` ("geometry", "support" or "load"), ``faces`` (the two CAD faces of
    the edge), ``angle_deg`` (the turn of the surface normal across the edge), ``interior_angle_deg``,
    ``name`` (the edge in a few words), ``text`` (a sentence) and ``advice``. One reason per code and pair of
    faces: of several edges alike, the one that turns most. The peak at the edge of a tangential load can sit
    beside the edge (a mid-edge node, under a moment or an oblique force), so a node of an element at such an edge
    is named too; the other codes name only the nodes of the edge itself. Pass ``edges`` to reuse ``singular_edges``.
    """
    if edges is None:
        edges = singular_edges(mesh, study, sharp_edge_angle_deg=sharp_edge_angle_deg,
                               sliding_safe_angle_deg=sliding_safe_angle_deg)
    rows, beside = edges.at(node), False
    if len(rows) == 0 and (edges.code == LOAD_EDGE).any():
        around = np.unique(mesh.tets[(mesh.tets == int(node)).any(axis=1)])
        rows = np.flatnonzero((edges.code == LOAD_EDGE) & np.isin(edges.nodes, around).any(axis=1))
        beside = len(rows) > 0
    best: dict[tuple[str, int, int], int] = {}
    for row in rows.tolist():
        key = (str(edges.code[row]), int(edges.faces[row, 0]), int(edges.faces[row, 1]))
        turn = abs(180.0 - float(edges.interior_angle[row]))
        if key not in best or turn > abs(180.0 - float(edges.interior_angle[best[key]])):
            best[key] = row
    out = []
    for (code, a, b), row in best.items():
        interior = float(edges.interior_angle[row])
        name, text = _text(code, (a, b), interior, bool(edges.held_line[row]) if len(edges.held_line) else False)
        if beside:
            text = text.replace("on the edge of", "in an element at the edge of", 1)
        out.append({"code": code, "kind": KIND[code], "faces": [a, b], "angle_deg": abs(180.0 - interior),
                    "interior_angle_deg": interior, "name": name, "text": text, "advice": ADVICE[KIND[code]]})
    return out
