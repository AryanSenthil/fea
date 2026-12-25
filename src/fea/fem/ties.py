"""Ties between separate meshes: which side follows, where it lies on the other side, and the weights.

A bonded contact whose two sides do not share their nodes becomes a relation between nodes
(``fea.fem.mpc.NodeRelation``): every node of the dependent side moves as a weighted mean of nodes of the
other side. Nodes are never moved and a gap between the sides is not corrected: it is measured and reported.

Two ways to make the weights (key ``tie_method`` of the study's solver extras):

* ``mortar``, the default. The two displacement fields are made equal in a weighted mean over the joint,
  with dual weight functions, so that every dependent node still has its own row. A uniform stress passes
  the joint exactly on meshes that do not match.
* ``collocation``. Every dependent node takes the shape-function values of the point where it sits on the
  other side. This is what CalculiX ``*TIE`` does; on meshes that do not match, a uniform stress comes out
  wrong by ten to twenty percent at the joint. It is kept to compare with CalculiX.

The dual functions. The corner functions of a six-node triangle have a zero integral, so no dual function
can be built on them. The basis is changed first (Popp, Wohlmuth, Gee and Wall, SIAM J. Sci. Comput. 34,
2012): a corner function takes the share ``DUAL_ALPHA`` of its two neighbouring mid-side functions and a
mid-side function keeps ``1 - 2 DUAL_ALPHA`` of itself, ``Nm = TRI6_MODIFY @ N``. The modified functions
still add up to 1; their integrals over a triangle of area A are 2A/15 (corner) and A/5 (mid side). The dual
functions are ``psi = TRI6_DUAL @ Nm`` with ``TRI6_DUAL = D Mm^-1``, where ``Mm`` is the mass matrix of the
modified functions and ``D`` the diagonal matrix of their integrals. Then the integral of ``psi_i Nm_j`` is
zero for ``i != j`` and the integral of ``Nm_i`` for ``i = j``. On a flat triangle with straight sides both
matrices are the area times a constant, so ``TRI6_DUAL`` is one constant matrix.

The mortar weights. ``M[i, k]`` is the integral over the dependent side of ``psi_i`` times shape function
``k`` of the other side, taken at the point straight across (along the normal of the dependent facet), and
``D[i]`` is the sum of row ``i``. The modified values of the dependent side are ``D^-1 M u_other`` and its
nodal values ``G D^-1 M u_other``: ``G`` turns modified values into nodal ones (a corner keeps its value, a
mid-side node takes ``1 - 2 DUAL_ALPHA`` of its own and ``DUAL_ALPHA`` of each end of its edge). The
integrals are exact: every facet of the other side is cut to the dependent facet (Sutherland-Hodgman), the
piece is split into triangles, and a rule of degree 4 is used on each.

A dependent facet that the other side does not cover fully (two round faces of one size whose rims are divided
differently) gets a ``TRI6_DUAL`` of its own, made from ``D`` and ``Mm`` over its covered part. Then ``D^-1 M`` still
reproduces every linear field, and what is handed over exactly is a uniform pressure on the part where the two sides
lie on each other. The areas of the tie add up to that part.

Only flat faces are tied in this version, but a facet may have curved edges inside the plane of the face, as at the
rim of a round face or of a hole meshed with curved elements. Such a facet is cut in ``CURVED_DIVISIONS**2`` small
triangles to find what lies on what; the integrals use the true curved facets on both sides: the points of the rule are
mapped with the quadratic map and found on the other facet by Newton's method, and the facet has a dual matrix of its
own. The refusals carry the codes ``tie_*``.

``build_tied_constraints`` takes the place of ``fea.fem.constraints.build_constraints`` for a study that may hold
ties, and ``unsupported`` says beforehand whether it will refuse them. Both ask the same function (``_judge``), so
they cannot disagree. What was worked out for a joint is kept with the mesh (``_ties``) and used again while the
mesh, the contacts, the supports and the options stay the same.
"""

from __future__ import annotations

import hashlib
import itertools
import logging
import math
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp

from fea.core.errors import FeaError, InputError, NotSupportedError
from fea.core.mesh import Mesh
from fea.core.study import THERMAL_TYPES, EdgeDisplacement, StudySpec, StudyType
from fea.fem.constraints import NEEDS_FULL_RESTRAINT, Constraints, build_constraints, support_edge_nodes
from fea.fem.mpc import DofRelation, NodeRelation, compose
from fea.fem.shape import tri6_grad, tri6_shape, tri_rule_degree

log = logging.getLogger(__name__)

#: Mean triangle areas of the two sides closer than this (relative) count as equally fine.
MESH_TIE_TOL = 0.10
#: Total areas of the two sides closer than this (relative) count as equal.
AREA_TIE_TOL = 0.01

#: Prefix of the option keys in ``study.solver.extra``.
EXTRA_PREFIX = "tie_"
#: The same for the in-house nonlinear solver, whose keys all begin with ``nl_``.
NONLINEAR_PREFIX = "nl_tie_"
#: Values of ``solver.extra["nl_model"]`` that keep the kinematics small although ``large_deformation`` is on.
SMALL_STRAIN_MODELS = ("linear_elastic", "j2_small")
METHODS = ("mortar", "collocation")
DEPENDENT_CHOICES = ("auto", "a", "b")
#: key -> (default, what it does). ``None``: the text says what happens when it is not given.
EXTRA_OPTIONS: dict[str, tuple[Any, str]] = {
    "tie_method": ("mortar", "How a bonded contact between separate meshes is tied: mortar (weights from integrals over the joint; a uniform "
                             "stress passes exactly) or collocation (every node at its point on the other side, as CalculiX *TIE does; the "
                             "stress at the joint can be wrong by tens of percent on meshes that do not match)."),
    "tie_dependent": ("auto", "Which side of a bonded contact follows the other: a, b, or auto (the side without supports, else the finer "
                              "mesh, else the smaller area)."),
    "tie_position_tolerance": (None, "Largest distance in m between the two sides of a bonded contact that still counts as touching. "
                                     "Not given: 2.5 % of the element edge length of the dependent side."),
}

#: Default position tolerance as a share of the edge length of the dependent side (the CalculiX default for ``*TIE``).
POSITION_TOLERANCE_FACTOR = 0.025
#: Round-off allowed on the position tolerance, so that a gap of exactly the tolerance is inside it.
TOLERANCE_SLACK = 1e-9
#: Mortar: a side counts as covered when at least this share of every one of its facets lies on the other side. A side
#: that is covered is taken before one that is not. This limit may only ever be raised.
COVER_MIN = 0.999
#: Mortar: least share of every dependent facet that must lie on the other side for the tie to be built at all. No
#: modified function is larger than 1 and the integral of a corner function over a whole facet is 2/15 of its area, so
#: whatever the shape of the part that is missing, at least 2/15 - 1/10 of the area (a quarter of the integral) is left
#: at this limit, and no integral can vanish above a cover of 13/15. Measured on two round faces of one size with rims
#: divided differently: with curved edges every facet is covered to 0.988 from 8 edges on; with straight edges the least
#: cover is 0.84 for a coarser rim of 16 edges, 0.90 for 20 and 0.93 for 24. This limit may only ever be raised.
COVER_FLOOR = 0.9
#: Mortar: a weight larger than this means a dual integral has almost vanished; the tie is refused, not built.
#: The largest weight measured on joints that are fully covered is 1.06 on regular meshes and 1.4 on 800 pairs of
#: random triangulations; on 400 joints covered to between ``COVER_FLOOR`` and 1 it is 1.33.
WEIGHT_MAX = 3.0
#: Share of a corner function's two neighbouring mid-side functions that is added to it (see the module text).
DUAL_ALPHA = 0.2
#: A facet has straight sides when no mid-side node is farther from the middle of its edge than this share of the edge.
#: Other facets are handled with their true curved shape.
MID_NODE_TOL = 1e-6
#: A facet is flat when no mid-side node is farther out of the plane of its corners than this share of its edge.
OUT_OF_PLANE_TOL = 1e-6
#: The facets of one CAD face lie in one plane when the sine of the angle between each and their mean normal is below
#: this. Measured on flat faces from the mesher, turned and moved to 1 m from the origin: 5e-13 at most. A joint that
#: turns by this angle leaves its plane by less than 1e-5 of its length.
FACE_NORMAL_TOL = 1e-5
#: A facet with curved edges is cut in this many parts along each edge to find what it lies on.
CURVED_DIVISIONS = 8
#: Steps of Newton's method to find a point on a facet with curved edges.
NEWTON_STEPS = 25
#: Two facets that lie on each other count as parallel when the sine of the angle between them is below this.
#: A wedge-shaped gap that stays inside the default position tolerance over a joint one element wide has 0.027.
FACET_ANGLE_TOL = 0.05
#: Collocation: a node this far (in reference coordinates) outside a facet still counts as on it.
INSIDE_TOL = 1e-9
#: One round-off unit of a joint is the machine precision times its largest coordinate over its smallest facet size.
#: An overlap of two facets (as a share of the facet) or a weight below this many units is an exact zero spoiled by
#: round-off: two edges that coincide, a node that sits on a node or on an edge of the other side. It is left out.
#: Measured on 800 turned and moved joints: such overlaps reach 1 unit and such weights 8 units. A true weight below
#: the limit is left out as well, so the weights are exact to this many units (about 1e-12 for a joint whose
#: coordinates are a hundred times its facet size).
ROUND_OFF_FACTOR = 64.0
#: A gap or offset that varies over the joint by more than this share of the dependent edge is named in the report.
SHIFT_SPREAD_TOL = 1e-6
#: Facet pairs handled at a time when the overlaps are cut, and pieces at a time when they are integrated.
PAIR_CHUNK = 200_000
#: Sets of ties kept per mesh (one per combination of contacts, supports and options).
KEPT_PER_MESH = 4

_RESOLVE_HINT = "run fea.core.study.resolve_study on the study before building a tie"

__all__ = [
    "AREA_TIE_TOL", "COVER_FLOOR", "COVER_MIN", "DUAL_ALPHA", "EXTRA_OPTIONS", "MESH_TIE_TOL", "TRI6_DUAL", "TRI6_MODIFY", "WEIGHT_MAX",
    "TieOptions", "TiePlan", "TieProblem", "TieReport", "build_tied_constraints", "choose_dependent", "collocation_weights",
    "mortar_weights", "option_prefix", "plan_ties", "supported_nodes", "tie_options", "tie_relation", "tie_report", "tri6_dual",
    "tri6_modified", "unsupported",
]


# -------------------------------------------------------------------------------------------- options
def _bad_option(message: str, hint: str) -> InputError:
    return InputError(message, code="tie_option_invalid", hint=hint)


@dataclass(frozen=True)
class TieOptions:
    """How bonded contacts between separate meshes are tied (``tie_options`` reads it from the study)."""

    method: str = "mortar"
    dependent: str = "auto"
    #: m; ``None`` = ``POSITION_TOLERANCE_FACTOR`` times the edge length of the dependent side.
    position_tolerance: float | None = None
    #: Prefix of the keys these values were read from; the hints name the keys with it.
    prefix: str = EXTRA_PREFIX

    def __post_init__(self) -> None:
        if not isinstance(self.method, str) or self.method not in METHODS:
            raise _bad_option(f"unknown tie method {self.method!r}", f"set solver.extra['{self.prefix}method'] to one of: {', '.join(METHODS)}")
        if not isinstance(self.dependent, str) or self.dependent not in DEPENDENT_CHOICES:
            raise _bad_option(f"the dependent side of a tie must be 'auto', 'a' or 'b', got {self.dependent!r}",
                              f"set solver.extra['{self.prefix}dependent'] to one of: {', '.join(DEPENDENT_CHOICES)}")
        value = self.position_tolerance
        if value is not None:
            number = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))
            if not number or not (math.isfinite(value) and value > 0.0):
                raise _bad_option(f"the position tolerance of a tie must be a length above zero in m, got {value!r}",
                                  f"set solver.extra['{self.prefix}position_tolerance'] to a number of metres, or leave it out for "
                                  f"{100.0 * POSITION_TOLERANCE_FACTOR:g} % of the element edge length")
            object.__setattr__(self, "position_tolerance", float(value))


def option_prefix(study: StudySpec) -> str:
    """Prefix of the tie keys that a study's solver reads: ``nl_tie_`` in a nonlinear_static study, else ``tie_``."""
    return NONLINEAR_PREFIX if StudyType(study.type) is StudyType.NONLINEAR_STATIC else EXTRA_PREFIX


def tie_options(study: StudySpec, prefix: str = EXTRA_PREFIX) -> TieOptions:
    """The tie options of a study: the keys ``<prefix>method``, ``<prefix>dependent`` and ``<prefix>position_tolerance``
    of ``study.solver.extra``. A value that cannot be used, or another key with that prefix, is an ``InputError``
    (``tie_option_invalid``)."""
    known = {prefix + key[len(EXTRA_PREFIX):]: key[len(EXTRA_PREFIX):] for key in EXTRA_OPTIONS}
    given: dict[str, Any] = {}
    for key, value in study.solver.extra.items():
        if not str(key).startswith(prefix):
            continue
        if key not in known:
            raise _bad_option(f"unknown tie option '{key}'", f"the tie options are: {', '.join(known)}")
        given[known[key]] = value
    return TieOptions(prefix=prefix, **given)


# ------------------------------------------------------------------------------- the sides of a contact
@dataclass(frozen=True)
class _Side:
    faces: tuple[int, ...]
    tris: np.ndarray
    nodes: np.ndarray
    bodies: tuple[int, ...]
    area: float
    mean_tri_area: float

    @property
    def edge(self) -> float:
        """Edge length of an equilateral triangle with the mean triangle area."""
        return math.sqrt(4.0 * self.mean_tri_area / math.sqrt(3.0))


def _side(mesh: Mesh, faces: tuple[int, ...]) -> _Side:
    tris = mesh.face_tris(list(faces))
    area, _ = mesh.tri_areas_normals(tris)
    bodies = tuple(int(b) for b in np.unique(mesh.tet_body[mesh.tri_tet[tris]]))
    return _Side(faces, tris, np.unique(mesh.tris[tris]), bodies, float(area.sum()), float(area.mean()))


def _resolved_faces(selector: Any, what: str, hint: str = _RESOLVE_HINT) -> tuple[int, ...]:
    if getattr(selector, "by", None) != "id":
        raise InputError(f"{what} is an unresolved selector ('{getattr(selector, 'by', '?')}')", code="unresolved_selector", hint=hint)
    ids = tuple(sorted({int(i) for i in selector.ids}))
    if not ids:
        raise InputError(f"{what} selects no faces", code="no_faces")
    return ids


def supported_nodes(study: StudySpec, mesh: Mesh, *, hint: str = _RESOLVE_HINT) -> np.ndarray:
    """Sorted nodes on faces and edges that carry a support (they get single-point constraints).

    ``hint`` is what an unresolved face selector is answered with.
    """
    faces: set[int] = set()
    nodes = [np.empty(0, dtype=np.int64)]
    for support in study.supports:
        if isinstance(support, EdgeDisplacement):
            nodes.append(support_edge_nodes(mesh, support, "an edge support"))
        else:
            faces.update(_resolved_faces(support.faces, "a support", hint))
    if faces:
        nodes.append(mesh.face_nodes(sorted(faces)))
    return np.unique(np.concatenate(nodes))


def choose_dependent(a: _Side, b: _Side, constrained: np.ndarray, *, tie: bool) -> tuple[str, str]:
    """Which side is the dependent (slave) surface, and why.

    The rule, first match wins:

    1. For a ``*TIE``: a side with nodes on supported faces should not be dependent, so the other side is.
       Measured on 2.24: a degree of freedom that already carries a support is left out of the tie with the
       warning "no tied constraint is generated"; the support wins and the bond is weaker there.
    2. The side with the finer surface mesh is dependent (manual 6.7.6: the dependent mesh should be at
       least as fine as the independent one).
    3. Equally fine: the side with the smaller area is dependent, so each of its points faces the other side.
    4. Otherwise side ``a``.
    """
    if tie and constrained.size:
        a_hit = bool(np.isin(a.nodes, constrained, assume_unique=True).any())
        b_hit = bool(np.isin(b.nodes, constrained, assume_unique=True).any())
        if a_hit != b_hit:
            return ("b", "side a has supported nodes") if a_hit else ("a", "side b has supported nodes")
    if abs(a.mean_tri_area - b.mean_tri_area) > MESH_TIE_TOL * max(a.mean_tri_area, b.mean_tri_area):
        return ("a", "finer mesh") if a.mean_tri_area < b.mean_tri_area else ("b", "finer mesh")
    if abs(a.area - b.area) > AREA_TIE_TOL * max(a.area, b.area):
        return ("a", "smaller area") if a.area < b.area else ("b", "smaller area")
    return "a", "sides are alike; side a by convention"


# ------------------------------------------------------------------------------------- the dual basis
#: Corners at the two ends of the mid-side nodes 3, 4 and 5 of a six-node triangle.
_TRI6_EDGES = ((0, 1), (1, 2), (2, 0))
#: Mass matrix of the six shape functions on a flat triangle with straight sides, divided by its area.
_TRI6_MASS = np.array(
    [
        (6.0, -1.0, -1.0, 0.0, -4.0, 0.0),
        (-1.0, 6.0, -1.0, 0.0, 0.0, -4.0),
        (-1.0, -1.0, 6.0, -4.0, 0.0, 0.0),
        (0.0, 0.0, -4.0, 32.0, 16.0, 16.0),
        (-4.0, 0.0, 0.0, 16.0, 32.0, 16.0),
        (0.0, -4.0, 0.0, 16.0, 16.0, 32.0),
    ]
) / 180.0
#: Integrals of the six shape functions over the triangle, divided by its area.
_TRI6_INTEGRALS = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]) / 3.0


def _modify_matrix(alpha: float) -> np.ndarray:
    out = np.eye(6)
    for mid, (first, second) in enumerate(_TRI6_EDGES, start=3):
        out[first, mid] = out[second, mid] = alpha
        out[mid, mid] = 1.0 - 2.0 * alpha
    return out


def _dual_matrix(modify: np.ndarray) -> np.ndarray:
    mass = modify @ _TRI6_MASS @ modify.T
    integrals = modify @ _TRI6_INTEGRALS
    return np.linalg.solve(mass, np.diag(integrals)).T  # D Mm^-1: the mass matrix is symmetric, D is diagonal


#: Modified functions from the shape functions of a six-node triangle: ``Nm = TRI6_MODIFY @ N``.
TRI6_MODIFY = _modify_matrix(DUAL_ALPHA)
#: Dual functions from the modified functions on a flat triangle with straight sides: ``psi = TRI6_DUAL @ Nm``.
TRI6_DUAL = _dual_matrix(TRI6_MODIFY)
_DUAL_FROM_SHAPE = TRI6_DUAL @ TRI6_MODIFY
for _constant in (TRI6_MODIFY, TRI6_DUAL, _DUAL_FROM_SHAPE):
    _constant.flags.writeable = False  # shared by every caller


def tri6_modified(rs: np.ndarray) -> np.ndarray:
    """Modified functions of a six-node triangle at reference points ``rs`` (nq, 2). Returns (nq, 6).

    They add up to 1 like the shape functions, but the corner functions have the integral 2A/15 instead of
    zero and the mid-side functions A/5. They are not 1 at their own node: nodal values ``u`` belong to the
    modified values ``solve(TRI6_MODIFY.T, u)``.
    """
    return tri6_shape(rs) @ TRI6_MODIFY.T


def tri6_dual(rs: np.ndarray) -> np.ndarray:
    """Dual functions of the modified basis on a flat six-node triangle with straight sides. Returns (nq, 6).

    The integral of ``tri6_dual[i] * tri6_modified[j]`` over the triangle is zero for ``i != j`` and the
    integral of ``tri6_modified[i]`` for ``i = j``. The dual functions add up to 1.
    """
    return tri6_shape(rs) @ _DUAL_FROM_SHAPE.T


# ------------------------------------------------------------------------------------------- geometry
def _frames(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flat triangles (n, 3, 3) as frames: first corner, the two vectors ``g1`` and ``g2`` that give the reference
    coordinates of a point ``x`` as ``(x - corner) . g1`` and ``(x - corner) . g2`` (the part of ``x`` along the
    normal drops out), unit normal, area."""
    origin = corners[:, 0]
    v1, v2 = corners[:, 1] - origin, corners[:, 2] - origin
    cross = np.cross(v1, v2)
    twice_squared = np.einsum("ij,ij->i", cross, cross)
    g1 = np.cross(v2, cross) / twice_squared[:, None]
    g2 = np.cross(cross, v1) / twice_squared[:, None]
    twice = np.sqrt(twice_squared)
    return origin, g1, g2, cross / twice[:, None], 0.5 * twice


def _candidate_pairs(centre_dep: np.ndarray, radius_dep: np.ndarray, centre_ind: np.ndarray, radius_ind: np.ndarray,
                     reach: float) -> tuple[np.ndarray, np.ndarray]:
    """Pairs (dependent facet, other facet) whose bounding spheres are closer than ``reach``.

    The facets of the other side are searched in classes of like size (a factor of two each), so that one large
    facet does not make every small one a candidate.
    """
    from scipy.spatial import cKDTree

    smallest = max(float(radius_ind.min()), np.finfo(np.float64).tiny)
    size_class = np.floor(np.log2(np.maximum(radius_ind, smallest) / smallest)).astype(np.int64)
    dep_parts, ind_parts = [], []
    for value in np.unique(size_class):
        members = np.flatnonzero(size_class == value)
        found = cKDTree(centre_ind[members]).query_ball_point(centre_dep, radius_dep + float(radius_ind[members].max()) + reach)
        sizes = np.fromiter((len(hits) for hits in found), dtype=np.int64, count=len(found))
        total = int(sizes.sum())
        if total:
            dep_parts.append(np.repeat(np.arange(len(found), dtype=np.int64), sizes))
            ind_parts.append(members[np.fromiter(itertools.chain.from_iterable(found), dtype=np.int64, count=total)])
    if not dep_parts:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    dep, ind = np.concatenate(dep_parts), np.concatenate(ind_parts)
    apart = np.linalg.norm(centre_dep[dep] - centre_ind[ind], axis=1)
    keep = apart <= radius_dep[dep] + radius_ind[ind] + reach
    return dep[keep], ind[keep]


def _clip(polygon: np.ndarray, count: np.ndarray, value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cut convex polygons by one half-plane (Sutherland-Hodgman), all polygons at once.

    ``polygon`` (p, k, 2) holds ``count`` corners each, in order. ``value`` (p, k) is positive at a corner
    inside the half-plane, zero on its border and negative outside. A corner on the border is kept. Returns the
    cut polygons, padded to the largest count, and their counts (below 3: nothing is left).
    """
    n, width = polygon.shape[0], polygon.shape[1]
    slot = np.arange(width)[None, :]
    used = slot < count[:, None]
    following = np.where(slot + 1 < count[:, None], slot + 1, 0)
    value_next = np.take_along_axis(value, following, axis=1)
    corner_next = np.take_along_axis(polygon, following[:, :, None], axis=1)
    inside = value >= 0.0
    keep = used & inside
    crossing = used & (inside != (value_next >= 0.0))
    step = value - value_next
    where = np.where(crossing, value / np.where(crossing, step, 1.0), 0.0)  # in [0, 1]: the two values differ in sign
    cut = polygon + where[:, :, None] * (corner_next - polygon)
    emit = np.stack([keep, crossing], axis=2).reshape(n, 2 * width)
    points = np.stack([polygon, cut], axis=2).reshape(n, 2 * width, 2)
    new_count = emit.sum(axis=1)
    out = np.zeros((n, max(int(new_count.max(initial=0)), 1), 2))
    row, column = np.nonzero(emit)
    out[row, (np.cumsum(emit, axis=1) - 1)[row, column]] = points[row, column]
    return out, new_count


def _fans(polygon: np.ndarray, count: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split polygons into triangles that share the polygon's first corner: (polygon index (f,), corners (f, 3, 2))."""
    owner, corners = [np.zeros(0, dtype=np.int64)], [np.zeros((0, 3, 2))]
    for k in range(1, polygon.shape[1] - 1):
        rows = np.flatnonzero(count > k + 1)
        if rows.size:
            owner.append(rows)
            corners.append(polygon[rows][:, [0, k, k + 1]])
    return np.concatenate(owner), np.concatenate(corners)


def _signed_twice_area(corners: np.ndarray) -> np.ndarray:
    """Twice the signed area of triangles (f, 3, 2); positive when the corners run counter-clockwise."""
    e1, e2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    return e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]


def _mid_node_offsets(nodes: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far the mid-side nodes of six-node triangles (n, 6) are from the middle of their edges, as a share of the edge:
    the largest distance of each triangle, and the largest part of it that points out of the plane of the corners."""
    x = nodes[tris]
    first, second = x[:, [0, 1, 2]], x[:, [1, 2, 0]]
    off = x[:, 3:] - 0.5 * (first + second)
    length = np.linalg.norm(second - first, axis=2)
    normal = _frames(x[:, :3])[3]
    return (np.linalg.norm(off, axis=2) / length).max(axis=1), (np.abs(np.einsum("nki,ni->nk", off, normal)) / length).max(axis=1)


@dataclass(eq=False)
class _Tiles:
    """Flat triangles that stand for the facets of a side when it is cut: a facet with straight edges is one tile, a
    facet with curved edges ``CURVED_DIVISIONS**2`` tiles whose corners lie on it."""

    curved: np.ndarray  # (n_facets,) the facet has curved edges
    facet: np.ndarray  # (t,) position of the facet of each tile
    ref: np.ndarray  # (t, 3, 2) corners of the tile in the reference coordinates of its facet
    corners: np.ndarray  # (t, 3, 3) m


def _tiles(mesh: Mesh, tris: np.ndarray) -> _Tiles:
    off, out = _mid_node_offsets(mesh.nodes, tris)
    curved = (off > MID_NODE_TOL) & (out <= OUT_OF_PLANE_TOL)  # one that bulges is refused later, so it is not worth cutting up
    straight, bent = np.flatnonzero(~curved), np.flatnonzero(curved)
    whole = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    n = CURVED_DIVISIONS
    parts = [[(i, j), (i + 1, j), (i, j + 1)] for i in range(n) for j in range(n - i)]
    parts += [[(i + 1, j), (i + 1, j + 1), (i, j + 1)] for i in range(n - 1) for j in range(n - 1 - i)]
    small = np.array(parts, dtype=np.float64) / n  # (n^2, 3, 2)
    on_bent = np.einsum("tk,fki->fti", tri6_shape(small.reshape(-1, 2)), mesh.nodes[tris[bent]]).reshape(-1, 3, 3)
    return _Tiles(
        curved=curved, facet=np.concatenate([straight, np.repeat(bent, len(small))]),
        ref=np.concatenate([np.broadcast_to(whole, (straight.size, 3, 2)), np.tile(small, (bent.size, 1, 1))]),
        corners=np.concatenate([mesh.nodes[tris[straight, :3]], on_bent]),
    )


def _on_curved(x: np.ndarray, target: np.ndarray, g1: np.ndarray, g2: np.ndarray, round_off: float) -> tuple[np.ndarray, np.ndarray]:
    """Reference coordinates (n, q, 2) of points ``target`` (n, q, 3) on six-node triangles with nodes ``x`` (n, 6, 3), seen
    along the direction at right angles to ``g1`` and ``g2`` (n, 3); and which of them were found (n, q). Newton's method."""
    n, nq = target.shape[:2]
    axes = np.stack([g1, g2], axis=1)
    p = np.einsum("nki,nci->nkc", x - x[:, :1], axes)
    goal = np.einsum("nqi,nci->nqc", target - x[:, :1], axes).reshape(-1, 2)
    p = np.repeat(p, nq, axis=0)

    def solve(first: np.ndarray, second: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        det = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
        return np.column_stack([rhs[:, 0] * second[:, 1] - rhs[:, 1] * second[:, 0], first[:, 0] * rhs[:, 1] - first[:, 1] * rhs[:, 0]]) / det[:, None]

    enough = max(1e-12, ROUND_OFF_FACTOR * round_off)  # the error after such a step is its square
    with np.errstate(all="ignore"):  # a point that is not found becomes nan or runs away
        at = solve(p[:, 1], p[:, 2], goal)  # p[:, 0] is zero
        for _ in range(NEWTON_STEPS):
            slope = np.einsum("nkj,nkc->njc", tri6_grad(at), p)
            step = solve(slope[:, 0], slope[:, 1], goal - np.einsum("nk,nkc->nc", tri6_shape(at), p))
            at = at + step
            found = np.abs(step).max(axis=1) <= enough
            if found.all():
                break
    return at.reshape(n, nq, 2), found.reshape(n, nq)


@dataclass(eq=False)
class _Interface:
    """Where the facets of the dependent side lie on facets of the other side.

    A pair is one dependent facet and one facet of the other side that face each other and overlap when the
    second is moved along the normal of the first. Points of the overlap are kept in the reference coordinates
    of the dependent facet. A facet with curved edges is cut as several tiles (``_Tiles``), and each pair of tiles
    is a pair here, so that two facets can make more than one.
    """

    dep: _Side
    ind: _Side
    tolerance: float  # m
    round_off: float  # one round-off unit of this joint (see ROUND_OFF_FACTOR)
    round_off_length: float  # m: machine precision times the largest coordinate
    area_dep: np.ndarray  # (n_dep_tris,) m^2 (of the tiles of a facet with curved edges)
    curved_dep: np.ndarray  # (n_dep_tris,) the facet has curved edges
    curved_ind: np.ndarray  # (n_ind_tris,)
    pair_dep: np.ndarray  # (p,) position in dep.tris
    pair_ind: np.ndarray  # (p,) position in ind.tris
    share: np.ndarray  # (p,) area of the overlap as a share of the dependent facet
    distance: np.ndarray  # (p,) m: largest distance between the two facets over the overlap
    sine: np.ndarray  # (p,) sine of the angle between the two facets
    #: (p, 2) first corner of the other facet, in reference coordinates of the dependent facet. This and ``to_ind`` are for
    #: pairs without curved edges.
    origin: np.ndarray
    to_ind: np.ndarray  # (p, 2, 2): to_ind @ (point - origin) = reference coordinates on the other facet
    fan_pair: np.ndarray  # (f,) pair of each triangle of the overlaps
    fan_corners: np.ndarray  # (f, 3, 2) its corners
    near: np.ndarray = field(init=False)  # (p,) the pair is within the tolerance
    curved: np.ndarray = field(init=False)  # (p,) one of the two facets has curved edges
    cover: np.ndarray = field(init=False)  # (n_dep_tris,) share of each dependent facet that lies on near facets

    def __post_init__(self) -> None:
        self.near = self.distance <= self.reach
        self.curved = self.curved_dep[self.pair_dep] | self.curved_ind[self.pair_ind]
        self.cover = np.bincount(self.pair_dep[self.near], weights=self.share[self.near], minlength=self.area_dep.size)

    @property
    def reach(self) -> float:
        """The tolerance with its round-off: a gap of exactly the tolerance is inside it."""
        return self.tolerance * (1.0 + TOLERANCE_SLACK) + ROUND_OFF_FACTOR * self.round_off_length

    @property
    def least_cover(self) -> float:
        return float(self.cover.min()) if self.cover.size else 0.0


def _interface(mesh: Mesh, dep: _Side, ind: _Side, tolerance: float) -> _Interface:
    """Find the facets of ``ind`` under every facet of ``dep`` and cut them to it."""
    tiles_dep, tiles_ind = _tiles(mesh, mesh.tris[dep.tris]), _tiles(mesh, mesh.tris[ind.tris])
    corner_dep, corner_ind = tiles_dep.corners, tiles_ind.corners
    origin_dep, g1, g2, normal_dep, area_dep = _frames(corner_dep)
    _, _, _, normal_ind, area_ind = _frames(corner_ind)
    facet_area = np.bincount(tiles_dep.facet, weights=area_dep, minlength=dep.tris.size)
    facet_area_ind = np.bincount(tiles_ind.facet, weights=area_ind, minlength=ind.tris.size)
    part = area_dep / facet_area[tiles_dep.facet]  # of a tile in its facet
    centre_dep, centre_ind = corner_dep.mean(axis=1), corner_ind.mean(axis=1)
    radius_dep = np.linalg.norm(corner_dep - centre_dep[:, None], axis=2).max(axis=1)
    radius_ind = np.linalg.norm(corner_ind - centre_ind[:, None], axis=2).max(axis=1)
    round_off_length = np.finfo(np.float64).eps * max(float(np.abs(corner_dep).max(initial=0.0)), float(np.abs(corner_ind).max(initial=0.0)))
    smallest = min(float(facet_area.min(initial=np.inf)), float(facet_area_ind.min(initial=np.inf)))
    round_off = round_off_length / math.sqrt(2.0 * smallest) if math.isfinite(smallest) and smallest > 0.0 else 0.0
    cand_dep, cand_ind = _candidate_pairs(centre_dep, radius_dep, centre_ind, radius_ind,
                                          2.0 * tolerance + ROUND_OFF_FACTOR * round_off_length)
    facing = np.einsum("ij,ij->i", normal_dep[cand_dep], normal_ind[cand_ind]) < 0.0
    cand_dep, cand_ind = cand_dep[facing], cand_ind[facing]
    # an overlap smaller than the round-off of the coordinates is two edges that coincide, not an overlap
    sliver = ROUND_OFF_FACTOR * round_off_length / np.sqrt(2.0 * area_dep)

    parts: list[tuple] = []
    for start in range(0, cand_dep.size, PAIR_CHUNK):
        d, i = cand_dep[start : start + PAIR_CHUNK], cand_ind[start : start + PAIR_CHUNK]
        rel = corner_ind[i] - origin_dep[d][:, None, :]
        ref = np.stack([np.einsum("pci,pi->pc", rel, g1[d]), np.einsum("pci,pi->pc", rel, g2[d])], axis=2)  # (p, 3, 2)
        low, high = ref.min(axis=1), ref.max(axis=1)
        twice = _signed_twice_area(ref)  # negative: a facet that faces the dependent one is seen from behind
        maybe = (high[:, 0] >= 0.0) & (high[:, 1] >= 0.0) & (low[:, 0] <= 1.0) & (low[:, 1] <= 1.0) \
            & (ref.sum(axis=2).min(axis=1) <= 1.0) & (twice < 0.0)
        d, i, rel, ref, twice = d[maybe], i[maybe], rel[maybe], ref[maybe], twice[maybe]
        polygon, count = ref[:, ::-1], np.full(d.size, 3, dtype=np.int64)  # counter-clockwise
        for border in range(3):  # the three sides of the dependent facet: r >= 0, s >= 0, r + s <= 1
            value = polygon[:, :, border] if border < 2 else 1.0 - polygon[:, :, 0] - polygon[:, :, 1]
            polygon, count = _clip(polygon, count, value)
        owner, corners = _fans(polygon, count)
        fan_twice = _signed_twice_area(corners)
        share = np.bincount(owner, weights=fan_twice, minlength=d.size)  # the reference triangle has the area 1/2
        keep = share > sliver[d]
        # reference coordinates on the other facet, and its height above the dependent facet, at the corners of the overlap
        e1, e2 = ref[:, 1] - ref[:, 0], ref[:, 2] - ref[:, 0]
        to_ind = np.stack([np.stack([e2[:, 1], -e2[:, 0]], axis=1), np.stack([-e1[:, 1], e1[:, 0]], axis=1)], axis=1) / twice[:, None, None]
        height = np.einsum("pci,pi->pc", rel, normal_dep[d])  # (p, 3) m, of the three corners of the other facet
        fan_keep = keep[owner] & (fan_twice != 0.0)
        owner, corners = owner[fan_keep], corners[fan_keep]
        local = np.einsum("fij,fcj->fci", to_ind[owner], corners - ref[owner, 0][:, None, :])  # (f, 3, 2)
        fan_height = height[owner, 0][:, None] + local[:, :, 0] * (height[owner, 1] - height[owner, 0])[:, None] \
            + local[:, :, 1] * (height[owner, 2] - height[owner, 0])[:, None]
        distance = np.zeros(d.size)
        np.maximum.at(distance, owner, np.abs(fan_height).max(axis=1))
        sine = np.linalg.norm(np.cross(normal_dep[d], normal_ind[i]), axis=1)
        kept = np.flatnonzero(keep)
        position = np.cumsum(keep) - 1  # of a kept pair among the kept pairs of this chunk
        tile = tiles_dep.ref[d[owner]]  # from the reference coordinates of the tile to those of its facet
        corners = tile[:, None, 0] + corners[:, :, :1] * (tile[:, 1] - tile[:, 0])[:, None] + corners[:, :, 1:] * (tile[:, 2] - tile[:, 0])[:, None]
        parts.append((tiles_dep.facet[d[kept]], tiles_ind.facet[i[kept]], share[kept] * part[d[kept]], distance[kept], sine[kept],
                      ref[kept, 0], to_ind[kept], position[owner], corners))

    def joined(k: int, empty: np.ndarray) -> np.ndarray:
        return np.concatenate([part[k] for part in parts]) if parts else empty

    integer, real = np.zeros(0, dtype=np.int64), np.zeros(0)
    offsets = np.cumsum([0] + [part[0].size for part in parts])
    fan_pair = np.concatenate([part[7] + offsets[k] for k, part in enumerate(parts)]) if parts else integer
    return _Interface(
        dep=dep, ind=ind, tolerance=float(tolerance), round_off=round_off, round_off_length=round_off_length, area_dep=facet_area,
        curved_dep=tiles_dep.curved, curved_ind=tiles_ind.curved,
        pair_dep=joined(0, integer), pair_ind=joined(1, integer), share=joined(2, real), distance=joined(3, real),
        sine=joined(4, real), origin=joined(5, np.zeros((0, 2))), to_ind=joined(6, np.zeros((0, 2, 2))),
        fan_pair=fan_pair, fan_corners=joined(8, np.zeros((0, 3, 2))),
    )


@dataclass(eq=False)
class _Points:
    """Where the tied nodes of the dependent side sit on the other side (collocation)."""

    nodes: np.ndarray  # (n,) node ids, sorted
    facet: np.ndarray  # (n,) position in ind.tris of the facet each node sits on
    at: np.ndarray  # (n, 2) reference coordinates of the point on that facet
    distance: np.ndarray  # (n,) m: distance of the node from the facet, along its normal


def _node_points(mesh: Mesh, geo: _Interface) -> _Points:
    """Drop every node of the dependent side at right angles onto the facets under its own facets and keep the
    nearest facet it lands on, if that is within the tolerance."""
    near = np.flatnonzero(geo.near)
    tri_dep, tri_ind = mesh.tris[geo.dep.tris].astype(np.int64), mesh.tris[geo.ind.tris]
    n_ind = max(int(tri_ind.shape[0]), 1)
    key = np.unique(tri_dep[geo.pair_dep[near]] * n_ind + geo.pair_ind[near][:, None])
    node, facet = key // n_ind, key % n_ind
    used, where = np.unique(facet, return_inverse=True)
    origin, g1, g2, normal, _ = _frames(mesh.nodes[tri_ind[used][:, :3]])
    x = mesh.nodes[node] - origin[where]
    at = np.column_stack([np.einsum("ij,ij->i", x, g1[where]), np.einsum("ij,ij->i", x, g2[where])])
    bent = np.flatnonzero(geo.curved_ind[facet])
    if bent.size:
        found, sure = _on_curved(mesh.nodes[tri_ind[facet[bent]]], mesh.nodes[node[bent]][:, None], g1[where[bent]], g2[where[bent]], geo.round_off)
        at[bent] = np.where(sure[:, 0, None], found[:, 0], -1.0)  # a point that Newton's method does not find is far outside
    r, s = at.T
    distance = np.einsum("ij,ij->i", x, normal[where])
    hit = (np.minimum(np.minimum(r, s), 1.0 - r - s) >= -INSIDE_TOL) & (np.abs(distance) <= geo.reach)
    node, facet, at, distance = node[hit], facet[hit], at[hit], distance[hit]
    order = np.lexsort((facet, np.abs(distance), node))
    first = order[np.flatnonzero(np.r_[True, node[order][1:] != node[order][:-1]])] if node.size else order
    return _Points(node[first], facet[first], at[first], distance[first])


# ----------------------------------------------------------------------------------------------- plan
@dataclass(eq=False)
class TiePlan:
    """What is built for one bonded contact of the study, and why."""

    index: int  # position in study.contacts
    method: str  # "mortar" | "collocation" | "shared_nodes" (the two sides are one mesh already: nothing is built)
    dependent: str = ""  # "a" or "b": the side whose nodes follow the other side
    reason: str = ""  # why that side
    swapped: bool = False  # the side chosen first was not covered by the other, so the other one follows
    faces_dependent: tuple[int, ...] = ()
    faces_independent: tuple[int, ...] = ()
    edge: float = 0.0  # m: element edge length of the dependent side
    tolerance: float = 0.0  # m: the position tolerance that was applied
    nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))  # the nodes that follow (sorted)
    n_total: int = 0  # nodes on the dependent side
    least_cover: float = 0.0  # smallest share of a dependent facet that lies on the other side
    notes: tuple[str, ...] = ()
    prefix: str = EXTRA_PREFIX  # of the option keys the plan was made with; the hints name the keys with it
    geometry: _Interface | None = field(default=None, repr=False)
    points: _Points | None = field(default=None, repr=False)  # collocation only


def _refuse(code: str, message: str, hint: str, **details: Any) -> NotSupportedError:
    return NotSupportedError(message, code=code, hint=hint, details=details)


def _tolerance(side: _Side, opts: TieOptions) -> float:
    return opts.position_tolerance if opts.position_tolerance is not None else POSITION_TOLERANCE_FACTOR * side.edge


def _apart(mesh: Mesh, label: str, geo: _Interface, name: str, other: str, opts: TieOptions) -> NotSupportedError:
    if geo.distance.size:
        found = f"the nearest facets that face each other are {float(geo.distance.min()):.3g} m apart"
    else:
        from scipy.spatial import cKDTree

        nearest = float(cKDTree(mesh.nodes[geo.ind.nodes]).query(mesh.nodes[geo.dep.nodes])[0].min())
        found = f"no facets of the two sides lie on each other; their nearest nodes are {nearest:.3g} m apart"
    return _refuse(
        "tie_faces_apart", f"{label}: no part of side {name} lies within {geo.tolerance:.3g} m of side {other}: {found}",
        f"bonded faces must lie on each other: check the face selection, or set solver.extra['{opts.prefix}position_tolerance'] "
        "(in m) above the gap if the gap is meant",
        tolerance=geo.tolerance,
    )


def _check_flat(mesh: Mesh, label: str, geo: _Interface) -> None:
    """Refuse a joint that is not flat (``tie_curved_interface``): facets that bulge out of their plane, a CAD face whose
    facets do not lie in one plane, or facets of the two sides that are not parallel. Edges that are curved inside the
    plane are fine. A contact may name several flat faces that are not parallel to each other."""
    near = geo.near
    bulging, bent_faces, bend = 0, [], 0.0
    for side, pair in ((geo.dep, geo.pair_dep), (geo.ind, geo.pair_ind)):
        used = side.tris[np.unique(pair[near])]
        bulging += int((_mid_node_offsets(mesh.nodes, mesh.tris[used])[1] > OUT_OF_PLANE_TOL).sum())
        area, normal = mesh.tri_areas_normals(used)
        faces, which = np.unique(mesh.tri_face[used], return_inverse=True)
        mean = np.zeros((faces.size, 3))
        np.add.at(mean, which, area[:, None] * normal)
        mean /= np.maximum(np.linalg.norm(mean, axis=1), np.finfo(np.float64).tiny)[:, None]
        # the distance of two unit vectors is their angle when it is small, and tells a facet that faces backwards as well
        angle = np.zeros(faces.size)
        np.maximum.at(angle, which, np.linalg.norm(normal - mean[which], axis=1))
        limit = FACE_NORMAL_TOL + ROUND_OFF_FACTOR * geo.round_off
        bent_faces += faces[angle > limit].tolist()
        bend = max(bend, float(angle.max(initial=0.0)))
    tilted = int((geo.sine[near] > FACET_ANGLE_TOL).sum())
    bent_faces.sort()
    found = []
    if bulging:
        found.append(f"{bulging} facets have a mid-side node out of the plane of their corners")
    if bent_faces:
        found.append(f"the facets of face(s) {bent_faces} do not lie in one plane (they turn by up to {bend:.3g} rad from their mean)")
    if tilted:
        found.append(f"{tilted} pairs of facets that lie on each other are not parallel (sine of the angle up to "
                     f"{float(geo.sine[near].max()):.3g}, limit {FACET_ANGLE_TOL:g})")
    if found:
        raise _refuse(
            "tie_curved_interface", f"{label}: the joint is not flat: {' and '.join(found)}",
            "this version ties flat faces only. Mesh the two bodies as one mesh at the joint (mesh.conformal_interfaces true), "
            "which needs no tie",
            curved_facets=bulging, curved_faces=bent_faces, tilted_pairs=tilted,
        )


def _partial(label: str, name: str, other: str, cover: float, opts: TieOptions, *, forced: bool, other_cover: float | None = None) -> NotSupportedError:
    tried = "" if other_cover is None else f", and side {other} is not covered by side {name} either (least {other_cover:.4f})"
    return _refuse(
        "tie_partial_overlap",
        f"{label}: side {name} does not lie fully on side {other}: the least covered facet is covered to {cover:.4f}, and a mortar tie "
        f"needs {COVER_FLOOR:g}{tried}",
        f"set solver.extra['{opts.prefix}method'] to 'collocation', which ties the nodes that do lie on the other side, or imprint one "
        "face on the other in the CAD model so that both sides have the same outline. If they do and the outline is round, use "
        "curved elements (mesh.curved true) or a finer mesh, so that the two rims follow the same line"
        + (f"; or leave solver.extra['{opts.prefix}dependent'] at 'auto', which takes the covered side when there is one" if forced else ""),
        least_cover=cover, cover_floor=COVER_FLOOR, cover_min=COVER_MIN,
    )


def _sides(mesh: Mesh, index: int, contact: Any) -> tuple[_Side, _Side] | TiePlan:
    """The two sides of a bonded contact that needs a tie, or the plan that says it needs none. Sides that no tie can
    join, whatever the geometry, are refused."""
    label = f"bonded contact {index}"
    faces_a = _resolved_faces(contact.faces_a, f"{label}: faces_a")
    faces_b = _resolved_faces(contact.faces_b, f"{label}: faces_b")
    a, b = _side(mesh, faces_a), _side(mesh, faces_b)
    shared = np.intersect1d(a.nodes, b.nodes, assume_unique=True)
    smaller = min(a.nodes.size, b.nodes.size)
    if shared.size == smaller:  # also one face named on both sides
        note = (f"faces {list(faces_a)} and {list(faces_b)} share their {shared.size} nodes: the two sides are one mesh already, "
                "nothing is tied")
        return TiePlan(index, "shared_nodes", notes=(note,))
    both = sorted(set(faces_a) & set(faces_b))
    if both:
        raise _refuse("tie_same_face", f"{label}: face(s) {both} are on both sides",
                      "name every face on one side only: a bonded contact joins faces of two different bodies", faces=both)
    same = sorted(set(a.bodies) & set(b.bodies))
    if same:
        raise _refuse("tie_same_body", f"{label}: both sides belong to body(ies) {same}, and they do not share their nodes",
                      "a bonded contact joins faces of two different bodies; a body is not tied to itself", bodies=same)
    if shared.size:
        raise _refuse(
            "tie_partly_shared_nodes", f"{label}: the two sides share {shared.size} of {smaller} nodes",
            "mesh the joint either as one mesh (mesh.conformal_interfaces true) or with separate nodes on the whole of it "
            "(mesh.conformal_interfaces false)", shared_nodes=int(shared.size), nodes_of_smaller_side=int(smaller),
        )
    return a, b


def _plan_one(mesh: Mesh, index: int, contact: Any, constrained: Any, opts: TieOptions) -> TiePlan:
    label = f"bonded contact {index}"
    found = _sides(mesh, index, contact)
    if isinstance(found, TiePlan):
        return found
    a, b = found
    forced = opts.dependent != "auto"
    name, reason = (opts.dependent, f"set by {opts.prefix}dependent") if forced else choose_dependent(a, b, constrained(), tie=True)
    other = "b" if name == "a" else "a"
    sides = {"a": a, "b": b}
    geo = _interface(mesh, sides[name], sides[other], _tolerance(sides[name], opts))
    if not geo.near.any():
        raise _apart(mesh, label, geo, name, other, opts)
    _check_flat(mesh, label, geo)

    notes: list[str] = []
    swapped = False
    if opts.method == "mortar" and geo.least_cover < COVER_MIN:
        if forced and geo.least_cover < COVER_FLOOR:
            raise _partial(label, name, other, geo.least_cover, opts, forced=True)
        if not forced:
            trial = _interface(mesh, sides[other], sides[name], _tolerance(sides[other], opts))
            if max(geo.least_cover, trial.least_cover) < COVER_FLOOR:
                raise _partial(label, name, other, geo.least_cover, opts, forced=False, other_cover=trial.least_cover)
            if trial.least_cover >= (COVER_MIN if geo.least_cover >= COVER_FLOOR else COVER_FLOOR):
                _check_flat(mesh, label, trial)
                reason = f"side {name} ({reason}) does not lie fully on side {other} (least cover of a facet {geo.least_cover:.4f})"
                how = "fully " if trial.least_cover >= COVER_MIN else ""
                notes.append(f"{reason}; side {other} lies {how}on side {name} and follows instead")
                name, other, geo, swapped = other, name, trial, True
        if geo.least_cover < COVER_MIN:
            notes.append(f"the least covered facet of side {name} lies on side {other} to {geo.least_cover:.4f}: the two sides do not have "
                         "quite the same outline, and only the part where they lie on each other is tied")

    points = None
    tied = geo.dep.nodes
    if opts.method == "collocation":
        points = _node_points(mesh, geo)
        tied = points.nodes
        if not tied.size:
            raise _refuse(
                "tie_partial_overlap", f"{label}: no node of side {name} lies on side {other}, so there is nothing to tie",
                f"set solver.extra['{opts.prefix}dependent'] to '{other}'" + (", or to 'auto'" if forced else ""),
                least_cover=geo.least_cover,
            )
        if tied.size < geo.dep.nodes.size:
            notes.append(f"{tied.size} of {geo.dep.nodes.size} nodes of side {name} are tied; the others do not lie on side {other}")
    return TiePlan(
        index, opts.method, dependent=name, reason=reason, swapped=swapped, faces_dependent=sides[name].faces,
        faces_independent=sides[other].faces, edge=sides[name].edge, tolerance=geo.tolerance, nodes=tied.astype(np.int64),
        n_total=int(geo.dep.nodes.size), least_cover=geo.least_cover, notes=tuple(notes), prefix=opts.prefix, geometry=geo,
        points=points,
    )


def plan_ties(mesh: Mesh, study: StudySpec, options: TieOptions | None = None) -> list[TiePlan]:
    """Judge every bonded contact of a resolved study: one ``TiePlan`` each, in the order of ``study.contacts``.

    For each contact, first match wins:

    1. The two sides share every node of the smaller side (also one face named on both sides): the plan has the
       method ``shared_nodes`` and nothing is built.
    2. A face on both sides: ``tie_same_face``. Both sides on one body: ``tie_same_body``. Some nodes shared but
       not all: ``tie_partly_shared_nodes``.
    3. The dependent side is the one ``tie_dependent`` names, else the one ``choose_dependent`` picks (the rule
       the CalculiX cards use).
    4. The facets of the other side under every dependent facet are found and cut to it. No overlap within the
       position tolerance: ``tie_faces_apart``. Facets that bulge out of their plane, a face that is not flat, or
       facets that lie on each other but are not parallel: ``tie_curved_interface``.
    5. Mortar: every dependent facet should lie on the other side to ``COVER_MIN``. If not, the sides are swapped
       when the other one does and the side was not set by hand (``swapped``). When neither does, a side whose
       facets all lie on the other to ``COVER_FLOOR`` is tied over the part that does, with a note; else
       ``tie_partial_overlap``.
       Collocation ties the nodes that lie on the other side and says how many they are.

    After that, a node that follows in two contacts is ``tie_node_tied_twice``. Contacts that are not bonded
    are left out: they are not ties. All refusals are ``NotSupportedError`` with a hint. ``options`` not given:
    those of the study, under the prefix its solver reads (``option_prefix``).
    """
    opts = options if options is not None else tie_options(study, option_prefix(study))
    held: list[np.ndarray] = []

    def constrained() -> np.ndarray:
        if not held:
            held.append(supported_nodes(study, mesh))
        return held[0]

    plans = [_plan_one(mesh, index, contact, constrained, opts) for index, contact in enumerate(study.contacts)
             if contact.kind == "bonded"]
    owner = np.full(mesh.n_nodes, -1, dtype=np.int64)
    for plan in plans:
        twice = plan.nodes[owner[plan.nodes] >= 0]
        if twice.size:
            first = int(owner[twice[0]])
            raise _refuse(
                "tie_node_tied_twice",
                f"bonded contacts {first} and {plan.index} both make {twice.size} node(s) follow another side (node {int(twice[0])} is one)",
                f"a node can follow one side only. Where three bodies meet, set solver.extra['{opts.prefix}dependent'] so that the face "
                "they share is not the dependent side of both contacts, or join two of the bodies in one mesh",
                contacts=[first, plan.index], nodes=twice[:20].tolist(),
            )
        owner[plan.nodes] = plan.index
    return plans


# -------------------------------------------------------------------------------------------- weights
def _geometry(plan: TiePlan, method: str | None = None) -> _Interface:
    """The geometry of a plan that builds a tie (by ``method``, when given); another plan is the caller's mistake."""
    if plan.geometry is None:
        raise InputError(f"bonded contact {plan.index} needs no tie: its two sides are one mesh already", code="bad_tie_plan",
                         hint="build weights only for plans whose method is 'mortar' or 'collocation'")
    if method is not None and plan.method != method:
        raise InputError(f"the plan of bonded contact {plan.index} was made for {plan.method} weights, not for {method} weights",
                         code="bad_tie_plan", hint=f"make the plan with solver.extra['{plan.prefix}method'] set to '{method}'")
    return plan.geometry


def _corner_axes(nodes: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The two vectors ``g1`` and ``g2`` of ``_frames`` for six-node triangles (n, 6)."""
    return _frames(nodes[tris[:, :3]])[1:3]


def _stretch(x: np.ndarray, rs: np.ndarray) -> np.ndarray:
    """Area per unit of reference area at points ``rs`` (n, q, 2) of six-node triangles with nodes ``x`` (n, 6, 3): (n, q)."""
    n, nq = rs.shape[:2]
    slope = np.einsum("nqkj,nki->nqji", tri6_grad(rs.reshape(-1, 2)).reshape(n, nq, 6, 2), x)
    return np.linalg.norm(np.cross(slope[:, :, 0], slope[:, :, 1]), axis=2)


def _pieces(mesh: Mesh, geo: _Interface, degree: int, only: np.ndarray | None = None):
    """Integration points on the overlaps within the tolerance, some triangles of them at a time: their pair (f,),
    reference coordinates on the dependent facet (f, q, 2) and on the other facet (f, q, 2), and weight times area in m^2
    (f, q). The rule is exact to ``degree``. Where an edge is curved it is always the rule of degree 4, so that every
    integral of a joint sees the same points; the pieces are small there, and a rule of degree 8 was measured to change
    no weight. ``only`` limits it to some dependent facets (a mask)."""
    wanted = geo.near if only is None else geo.near & only[geo.pair_dep]
    for curved in (False, True):
        fans = np.flatnonzero((wanted & (geo.curved == curved))[geo.fan_pair])
        points, weights = tri_rule_degree(4 if curved else degree)
        for start in range(0, fans.size, PAIR_CHUNK):
            chunk = fans[start : start + PAIR_CHUNK]
            pair, corners = geo.fan_pair[chunk], geo.fan_corners[chunk]
            e1, e2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
            on_dep = corners[:, None, 0] + points[None, :, :1] * e1[:, None, :] + points[None, :, 1:] * e2[:, None, :]
            if not curved:
                on_ind = np.einsum("fij,fqj->fqi", geo.to_ind[pair], on_dep - geo.origin[pair][:, None, :])
                measure = weights[None, :] * (_signed_twice_area(corners) * 2.0 * geo.area_dep[geo.pair_dep[pair]])[:, None]
                yield pair, on_dep, on_ind, measure
                continue
            tri_dep, tri_ind = mesh.tris[geo.dep.tris[geo.pair_dep[pair]]], mesh.tris[geo.ind.tris[geo.pair_ind[pair]]]
            x = mesh.nodes[tri_dep]
            where = np.einsum("fqk,fki->fqi", tri6_shape(on_dep.reshape(-1, 2)).reshape(*on_dep.shape[:2], 6), x)
            on_ind, found = _on_curved(mesh.nodes[tri_ind], where, *_corner_axes(mesh.nodes, tri_dep), geo.round_off)
            if not found.all():
                raise _refuse(
                    "tie_curved_interface", "a bonded contact has facets whose edges are curved so strongly that points of the joint cannot be "
                    "found on them", "mesh the bodies finer at the joint, or with straight edges (mesh.curved false)",
                    faces=list(geo.ind.faces),
                )
            yield pair, on_dep, on_ind, weights[None, :] * _signed_twice_area(corners)[:, None] * _stretch(x, on_dep)


def _lumped_areas(mesh: Mesh, geo: _Interface) -> np.ndarray:
    """Integral of the modified function of every node of the dependent side over that side (m^2); adds up to its area."""
    tris = mesh.tris[geo.dep.tris]
    integrals = geo.area_dep[:, None] * (TRI6_MODIFY @ _TRI6_INTEGRALS)[None, :]
    bent = np.flatnonzero(geo.curved_dep)
    if bent.size:
        points, weights = tri_rule_degree(4)
        measure = weights[None, :] * _stretch(mesh.nodes[tris[bent]], np.broadcast_to(points, (bent.size, *points.shape)))
        integrals[bent] = measure @ tri6_modified(points)
    return np.bincount(np.searchsorted(geo.dep.nodes, tris).ravel(), weights=integrals.ravel(), minlength=geo.dep.nodes.size)


def _own_duals(mesh: Mesh, geo: _Interface) -> tuple[np.ndarray, np.ndarray]:
    """The dependent facets for which ``TRI6_DUAL`` does not hold, because they are covered in part only or an edge on
    either side is curved, and what takes the place of ``_DUAL_FROM_SHAPE`` there: (position of each facet in the second
    array or -1, matrices (k, 6, 6)). They are made with the points the mortar integrals use, so that a linear field is
    reproduced to round-off whatever the rule misses."""
    own = np.abs(geo.cover - 1.0) > max(1e-12, ROUND_OFF_FACTOR * geo.round_off)
    own[geo.pair_dep[geo.near & geo.curved]] = True
    position = np.where(own, np.cumsum(own) - 1, -1)
    mass = np.zeros((int(own.sum()), 6, 6))
    if len(mass):
        for pair, on_dep, _, measure in _pieces(mesh, geo, 4, own):
            modified = tri6_modified(on_dep.reshape(-1, 2)).reshape(*measure.shape, 6)
            np.add.at(mass, position[geo.pair_dep[pair]], np.einsum("fq,fqi,fqj->fij", measure, modified, modified))
        mass[geo.cover[own] <= 0.0] = np.eye(6)  # no part of the facet is integrated, so its matrix is never used
    integrals = mass.sum(axis=2)  # the modified functions add up to 1
    return position, np.swapaxes(np.linalg.solve(mass, integrals[:, :, None] * np.eye(6)), 1, 2) @ TRI6_MODIFY


def _nodal_from_modified(local: np.ndarray, n: int) -> sp.csr_array:
    """The matrix that turns modified values of the dependent side into nodal values (``local``: its triangles, (nt, 6))."""
    corners = np.unique(local[:, :3])
    mid, first = np.unique(local[:, 3:], return_index=True)
    ends = local[:, np.array(_TRI6_EDGES)].reshape(-1, 2)[first]
    share, own = float(TRI6_MODIFY[0, 3]), float(TRI6_MODIFY[3, 3])
    rows = np.concatenate([corners, mid, mid, mid])
    columns = np.concatenate([corners, mid, ends[:, 0], ends[:, 1]])
    values = np.concatenate([np.ones(corners.size), np.full(mid.size, own), np.full(2 * mid.size, share)])
    return sp.csr_array((values, (rows, columns)), shape=(n, n))


def _without_round_off(weights: Any, geo: _Interface) -> sp.csr_array:
    """Leave out the weights that are the round-off of an exact zero (a node that sits on a node or on an edge of the
    other side) and make every row add up to 1 again."""
    weights = sp.csr_array(weights)
    weights.data[np.abs(weights.data) < ROUND_OFF_FACTOR * max(geo.round_off, np.finfo(np.float64).eps)] = 0.0
    weights.eliminate_zeros()
    total = np.asarray(weights.sum(axis=1)).ravel()
    return sp.csr_array(sp.diags_array(1.0 / np.where(total != 0.0, total, 1.0)) @ weights)


def mortar_weights(mesh: Mesh, plan: TiePlan) -> NodeRelation:
    """The relation of one tie with dual mortar weights (see the module text): every node of the dependent side follows.

    The rows add up to 1 and reproduce every linear field over a joint without a gap, and every field of degree 2
    where the facets have straight edges; ``area`` is the integral of each node's dual function (it adds up to the
    tied area, and equals the integral of the node's modified function, for which ``nodal_from_area_basis`` is given)
    and ``shift`` the position of the node minus the weighted position of the nodes it follows. ``NotSupportedError``:
    ``tie_partial_overlap`` when a dependent facet is not covered to ``COVER_FLOOR``; ``tie_bad_weights`` when an
    integral of a dual function is not positive or a weight is above ``WEIGHT_MAX``.
    """
    geo = _geometry(plan, "mortar")
    label = f"bonded contact {plan.index}"
    if geo.least_cover < COVER_FLOOR:  # the limit was raised after the plan was made
        other = "b" if plan.dependent == "a" else "a"
        raise _partial(label, plan.dependent, other, geo.least_cover, TieOptions(prefix=plan.prefix), forced=False)
    tri_dep, tri_ind = mesh.tris[geo.dep.tris], mesh.tris[geo.ind.tris]
    local = np.searchsorted(geo.dep.nodes, tri_dep)
    n_dep = int(geo.dep.nodes.size)
    position, own_duals = _own_duals(mesh, geo)
    mortar = sp.csr_array((n_dep, mesh.n_nodes))
    for pair, on_dep, on_ind, measure in _pieces(mesh, geo, 4):  # dual function times shape function: degree 4 on every piece
        n, nq = measure.shape
        dual = tri6_dual(on_dep.reshape(-1, 2)).reshape(n, nq, 6)
        which = position[geo.pair_dep[pair]]
        own = np.flatnonzero(which >= 0)
        if own.size:
            dual[own] = np.einsum("fqk,fik->fqi", tri6_shape(on_dep[own].reshape(-1, 2)).reshape(own.size, nq, 6), own_duals[which[own]])
        shape = tri6_shape(on_ind.reshape(-1, 2)).reshape(n, nq, 6)
        block = np.einsum("fq,fqi,fqk->fik", measure, dual, shape)
        rows = np.broadcast_to(local[geo.pair_dep[pair]][:, :, None], block.shape)
        columns = np.broadcast_to(tri_ind[geo.pair_ind[pair]][:, None, :], block.shape)
        mortar = mortar + sp.csr_array((block.ravel(), (rows.ravel(), columns.ravel())), shape=mortar.shape)
    dual_area = np.asarray(mortar.sum(axis=1)).ravel()  # D: the dual functions against 1, over the covered part

    def bad(what: str, **details: Any) -> NotSupportedError:
        return _refuse(
            "tie_bad_weights", f"{label}: {what}",
            f"the dependent side is not covered well enough by the other side (least cover of a facet {geo.least_cover:.4f}): set "
            f"solver.extra['{plan.prefix}method'] to 'collocation', or imprint one face on the other in the CAD model so that both "
            "sides have the same outline", least_cover=geo.least_cover, **details)

    if n_dep and dual_area.min() <= 0.0:
        worst = int(np.argmin(dual_area))
        raise bad(f"the integral of the dual function of node {int(geo.dep.nodes[worst])} over the joint is not positive "
                  f"({dual_area[worst]:.3g} m^2), so the node has no usable weights",
                  node=int(geo.dep.nodes[worst]), dual_area=float(dual_area[worst]))
    nodal = _nodal_from_modified(local, n_dep)
    weights = _without_round_off(nodal @ (sp.diags_array(1.0 / dual_area) @ mortar), geo)
    largest = float(np.abs(weights.data).max(initial=0.0))
    if largest > WEIGHT_MAX:
        raise bad(f"a weight of {largest:.3g} came out, above the limit {WEIGHT_MAX:g}: an integral of a dual function has almost "
                  "vanished", largest_weight=largest)
    shift = mesh.nodes[geo.dep.nodes] - weights @ mesh.nodes
    return NodeRelation(mesh.n_nodes, geo.dep.nodes, weights, dual_area, shift, nodal_from_area_basis=nodal)


def collocation_weights(mesh: Mesh, plan: TiePlan) -> NodeRelation:
    """The relation of one tie by collocation, the way of CalculiX ``*TIE``: every tied node takes the six shape-function
    values of the point where it sits on the other side.

    Only the nodes that lie on the other side within the position tolerance follow (``plan.nodes``). ``area`` is
    each node's own share of the dependent side, ``shift`` the position of the node minus that of its point. On
    meshes that do not match, a uniform pressure is not handed over exactly: see ``TieReport.transfer_defect``.
    ``nodal_from_area_basis`` is given when every node of the side is tied. Otherwise it is None: the areas are then
    those of a part of the functions, and ``fea.fem.mpc.joint_conductance`` refuses the relation by name.
    """
    geo = _geometry(plan, "collocation")
    points = plan.points if plan.points is not None else _node_points(mesh, geo)
    n = int(points.nodes.size)
    columns = mesh.tris[geo.ind.tris[points.facet]]
    rows = np.repeat(np.arange(n), 6)
    weights = _without_round_off(sp.csr_array((tri6_shape(points.at).ravel(), (rows, columns.ravel())), shape=(n, mesh.n_nodes)), geo)
    area = _lumped_areas(mesh, geo)[np.searchsorted(geo.dep.nodes, points.nodes)]
    shift = mesh.nodes[points.nodes] - weights @ mesh.nodes
    nodal = _nodal_from_modified(np.searchsorted(geo.dep.nodes, mesh.tris[geo.dep.tris]), n) if n == geo.dep.nodes.size else None
    return NodeRelation(mesh.n_nodes, points.nodes, weights, area, shift, nodal_from_area_basis=nodal)


def tie_relation(mesh: Mesh, plan: TiePlan) -> NodeRelation:
    """The relation of one tie, by the method of its plan (``mortar_weights`` or ``collocation_weights``)."""
    _geometry(plan)  # a plan that builds nothing is refused by name
    return mortar_weights(mesh, plan) if plan.method == "mortar" else collocation_weights(mesh, plan)


# --------------------------------------------------------------------------------------------- report
@dataclass(frozen=True)
class TieReport:
    """What one tie is, measured on its weights. ``to_dict`` gives it as plain JSON data."""

    index: int  # position of the contact in study.contacts
    method: str  # "mortar" | "collocation"
    dependent: str  # "a" | "b"
    reason: str  # why that side follows
    swapped: bool  # the side chosen first was not covered, so the other one follows
    n_tied: int  # nodes that follow
    n_total: int  # nodes on the dependent side
    least_cover: float  # smallest share of a dependent facet that lies on the other side
    edge: float  # m: element edge length of the dependent side
    tolerance: float  # m: position tolerance applied
    max_shift: float  # m: largest distance of a tied node from the weighted position of the nodes it follows
    shift_spread: float  # m: how much that shift (a vector) varies over the joint; zero for a uniform gap
    #: How far a uniform pressure on the part where the two sides lie on each other is from being handed over exactly: the
    #: largest error of a nodal force on the other side, as a share of the largest nodal force there. Round-off for mortar.
    transfer_defect: float
    weights_per_row: tuple[int, int]  # fewest and most nodes one tied node follows
    largest_weight: float  # by magnitude
    warnings: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def shift_varies(self) -> bool:
        """The gap or offset is not the same everywhere, so a rigid rotation of the tied bodies is not passed exactly."""
        return _shift_varies(self.shift_spread, self.edge)

    def to_dict(self) -> dict[str, Any]:
        out = {name: getattr(self, name) for name in self.__dataclass_fields__}
        for name in ("weights_per_row", "warnings", "notes"):
            out[name] = list(out[name])
        return out


def _shift_varies(spread: float, edge: float) -> bool:
    return edge > 0.0 and spread > SHIFT_SPREAD_TOL * edge


def tie_report(mesh: Mesh, plan: TiePlan, relation: NodeRelation) -> TieReport:
    """Measure one tie: the gap its nodes bridge, its weights, and how well it hands a uniform pressure over."""
    geo = _geometry(plan)
    weights = relation.weights
    per_row = np.diff(weights.indptr)
    shift = relation.shift
    max_shift = float(np.linalg.norm(shift, axis=1).max(initial=0.0))
    spread = float(np.linalg.norm(shift.max(axis=0) - shift.min(axis=0))) if shift.size else 0.0

    # a unit pressure on the part where the two sides lie on each other, as nodal forces of each side: those of the
    # dependent side are handed over by the weights
    load, direct = np.zeros(mesh.n_nodes), np.zeros(mesh.n_nodes)
    tri_dep, tri_ind = mesh.tris[geo.dep.tris], mesh.tris[geo.ind.tris]
    for pair, on_dep, on_ind, measure in _pieces(mesh, geo, 2):
        for total, tris, at in ((load, tri_dep[geo.pair_dep[pair]], on_dep), (direct, tri_ind[geo.pair_ind[pair]], on_ind)):
            np.add.at(total, tris, np.einsum("fq,fqk->fk", measure, tri6_shape(at.reshape(-1, 2)).reshape(*measure.shape, 6)))
    handed = weights.T @ load[relation.dependent]
    largest_force = float(np.abs(direct).max(initial=0.0))
    defect = float(np.abs(handed - direct).max(initial=0.0)) / largest_force if largest_force > 0.0 else 0.0

    warnings: list[str] = []
    notes = list(plan.notes)
    if plan.method == "collocation":
        warnings.append(
            f"bonded contact {plan.index} is tied by collocation, as CalculiX *TIE does: a uniform pressure is handed over with an "
            f"error of {100.0 * defect:.3g} % of the largest nodal force, and the stress at the joint can be wrong by tens of percent "
            f"on meshes that do not match. {plan.prefix}method 'mortar' hands it over exactly")
        log.warning("%s", warnings[-1])
    if _shift_varies(spread, plan.edge):
        notes.append(f"the gap between the two sides varies by {spread:.3g} m over the joint ({spread / plan.edge:.3g} of the element "
                     "edge): a rigid rotation of the tied bodies is not passed exactly")
    return TieReport(
        index=plan.index, method=plan.method, dependent=plan.dependent, reason=plan.reason, swapped=plan.swapped,
        n_tied=int(relation.dependent.size), n_total=plan.n_total, least_cover=plan.least_cover, edge=plan.edge,
        tolerance=plan.tolerance, max_shift=max_shift, shift_spread=spread, transfer_defect=defect,
        weights_per_row=(int(per_row.min()), int(per_row.max())) if per_row.size else (0, 0),
        largest_weight=float(np.abs(weights.data).max(initial=0.0)), warnings=tuple(warnings), notes=tuple(notes),
    )


# ------------------------------------------------------------------------------ one judgement, two askers
@dataclass(frozen=True)
class TieProblem:
    """Why the contacts of a study cannot be tied. ``error()`` is the exception ``build_tied_constraints`` raises for it."""

    code: str
    reason: str
    hint: str
    details: dict[str, Any] = field(default_factory=dict)
    kind: type[FeaError] = NotSupportedError  # an InputError: the study is wrong; a NotSupportedError: this version cannot do it

    @classmethod
    def of(cls, error: FeaError) -> TieProblem:
        return cls(error.code, error.message, error.hint or "check the faces of the contact and the tie options", dict(error.details),
                   type(error))

    def error(self) -> FeaError:
        """A new exception each time: one that is kept would hold on to the mesh through its traceback."""
        return self.kind(self.reason, code=self.code, hint=self.hint, details=dict(self.details))


@dataclass(frozen=True, eq=False)
class _Ties:
    """Every tie of a study, built and measured. Kept and handed out again: its arrays are read-only."""

    relations: tuple[NodeRelation, ...] = ()
    reports: tuple[TieReport, ...] = ()


_kept: weakref.WeakKeyDictionary[Mesh, OrderedDict[tuple, _Ties | TieProblem]] = weakref.WeakKeyDictionary()
_kept_lock = threading.Lock()


def _limits() -> tuple[float, ...]:
    """Every limit of this module that decides whether and how a tie is built."""
    return (COVER_MIN, COVER_FLOOR, WEIGHT_MAX, MID_NODE_TOL, OUT_OF_PLANE_TOL, FACE_NORMAL_TOL, FACET_ANGLE_TOL, INSIDE_TOL,
            POSITION_TOLERANCE_FACTOR, TOLERANCE_SLACK, ROUND_OFF_FACTOR, SHIFT_SPREAD_TOL, CURVED_DIVISIONS, NEWTON_STEPS,
            MESH_TIE_TOL, AREA_TIE_TOL)


def _key(mesh: Mesh, study: StudySpec, opts: TieOptions) -> tuple:
    """Everything the ties of a study depend on: what the mesh holds now (its arrays can be changed in place), the
    contacts, the supports (they take part in the choice of the dependent side), the options and the limits (as they are now)."""
    return (
        mesh.content_hash(), hashlib.sha256(mesh.tri_tet.tobytes()).hexdigest(), mesh.meta.get("mesher"),
        tuple(contact.model_dump_json() for contact in study.contacts), tuple(support.model_dump_json() for support in study.supports),
        opts, _limits(),
    )


def _freeze(relation: NodeRelation) -> NodeRelation:
    for array in (relation.dependent, relation.area, relation.shift):
        array.flags.writeable = False
    for matrix in (relation.weights, relation.nodal_from_area_basis):
        if matrix is not None:
            for array in (matrix.data, matrix.indices, matrix.indptr):
                array.flags.writeable = False
    return relation


def _make_ties(mesh: Mesh, study: StudySpec, opts: TieOptions) -> _Ties:
    plans = [plan for plan in plan_ties(mesh, study, opts) if plan.method != "shared_nodes"]
    if not plans:
        return _Ties()
    relations = tuple(_freeze(tie_relation(mesh, plan)) for plan in plans)
    try:
        DofRelation.from_nodes(relations, 1).square()  # follows the relations from node to node, across all ties
    except NotSupportedError as error:
        if error.code != "mpc_cycle":
            raise
        raise _refuse(
            "mpc_cycle", f"bonded contacts {[plan.index for plan in plans]} make {error.details['n_dofs']} node(s) follow each other in a circle",
            "where two bodies meet at a corner, name all their touching faces in one contact; or make the joint one mesh "
            "(mesh.conformal_interfaces true), which needs no tie",
            contacts=[plan.index for plan in plans], nodes=error.details["dofs"],
        ) from None
    return _Ties(relations, tuple(tie_report(mesh, plan, relation) for plan, relation in zip(plans, relations, strict=True)))


def _ties(mesh: Mesh, study: StudySpec, opts: TieOptions) -> _Ties:
    """The ties of a study, from what is kept with the mesh when nothing they depend on has changed. A refusal is kept too."""
    key = _key(mesh, study, opts)
    with _kept_lock:
        mine = _kept.setdefault(mesh, OrderedDict())
        found = mine.get(key)
        if found is not None:
            mine.move_to_end(key)
    if found is None:
        try:
            found = _make_ties(mesh, study, opts)
        except FeaError as error:
            found = TieProblem.of(error)
        with _kept_lock:
            mine[key] = found
            while len(mine) > KEPT_PER_MESH:
                mine.popitem(last=False)
    if isinstance(found, TieProblem):
        raise found.error()
    return found


def _refuse_sliding(study: StudySpec) -> None:
    for index, contact in enumerate(study.contacts):
        if contact.kind != "bonded":
            raise _refuse("contact_not_supported", f"contact {index} is {contact.kind}: a tie joins the faces of bonded contacts only",
                          "use a nonlinear_static study, whose sliding contact runs on CalculiX; or, if the bodies are joined there, "
                          "make the contact bonded", contact=index)


def _refuse_thermal(mesh: Mesh, study: StudySpec) -> None:
    for index, contact in enumerate(study.contacts):
        if not isinstance(_sides(mesh, index, contact), TiePlan):
            raise _refuse("thermal_tie_not_supported",
                          f"bonded contact {index} joins separate meshes, and the heat solver has no tie: no heat would cross the joint",
                          "mesh the bodies as one mesh at the joint (mesh.conformal_interfaces true). A thermal_stress study whose "
                          "temperatures are given can have the tie", contact=index)


def _large_rotations(study: StudySpec) -> bool:
    """The study is solved with large rotations (the rule of ``fea.nonlinear.study``)."""
    return (StudyType(study.type) is StudyType.NONLINEAR_STATIC and bool(study.nonlinear.large_deformation)
            and study.solver.extra.get("nl_model", "auto") not in SMALL_STRAIN_MODELS)


def _refuse_uneven_gaps(mesh: Mesh, study: StudySpec, ties: _Ties) -> None:
    """Refuse a gap that varies over a joint where the tied bodies turn as a whole: the tie would resist that rotation."""
    uneven = [report for report in ties.reports if report.shift_varies]
    if not uneven:
        return
    worst = max(uneven, key=lambda report: report.shift_spread / report.edge)
    what = (f"bonded contact {worst.index}: the gap between the two sides varies by {worst.shift_spread:.3g} m over the joint "
            f"({worst.shift_spread / worst.edge:.3g} of the element edge, limit {SHIFT_SPREAD_TOL:g})")
    even = "make the two faces parallel in the CAD model"
    details = {"contacts": [report.index for report in uneven], "shift_spread": worst.shift_spread, "edge": worst.edge}
    if _large_rotations(study):
        raise _refuse("tie_shift_large_rotation", f"{what}, and a large rotation of the tied bodies would strain the joint",
                      f"{even}, or set nonlinear.large_deformation to false if the rotations are small", **details)
    try:
        supports = build_constraints(mesh, study, require_restraint=False)
    except FeaError:
        return  # the supports are wrong by themselves; whoever builds them says so
    # The supports alone are counted with the two sides of a contact as one rigid piece, so a rotation that only the
    # uneven gap resists counts as free. The composed map adds the motions that a joint tied along a line leaves.
    motions = supports.free_motions or compose(supports, ties.relations, mesh=mesh).free_motions
    if motions:
        raise _refuse("tie_shift_free_body",
                      f"{what}, and the model is free to move as a rigid body ({'; '.join(motions)}): the tie would resist a rotation "
                      "that costs no energy", f"{even}, or add supports that hold the model in all six rigid-body motions",
                      free_motions=list(motions), **details)


def _judge(study: StudySpec, mesh: Mesh | None, given_temperature: bool) -> _Ties | TieProblem:
    """The ties of a study, or why it cannot have them: the one rule behind ``unsupported`` and ``build_tied_constraints``."""
    try:
        opts = tie_options(study, option_prefix(study))
        _refuse_sliding(study)
        if mesh is None or not study.contacts:
            return _Ties()
        study_type = StudyType(study.type)
        if study_type in THERMAL_TYPES and not (study_type is StudyType.THERMAL_STRESS and given_temperature):
            _refuse_thermal(mesh, study)
        ties = _ties(mesh, study, opts)
        _refuse_uneven_gaps(mesh, study, ties)
        return ties
    except FeaError as error:
        return TieProblem.of(error)


def unsupported(study: StudySpec, mesh: Mesh | None, *, given_temperature: bool = False) -> TieProblem | None:
    """Why the contacts of a resolved study cannot be solved as ties, or None when nothing stands in the way.

    The answer has the ``code``, the ``reason`` and the ``hint`` of the error that ``build_tied_constraints`` raises
    for the same study and mesh. One case is judged here only: a thermal_stress study that solves its own
    temperatures needs the heat solver to cross the joint, which it cannot (``thermal_tie_not_supported``), while the
    mechanical map alone can be built. ``given_temperature`` says that the temperatures are passed in; a study with
    ``temperature_from`` counts as such. Supports that are wrong by themselves, or that leave a rigid-body motion
    free, are not judged here. Without a mesh only the options and the kinds of contact are.
    """
    found = _judge(study, mesh, given_temperature or study.temperature_from is not None)
    return found if isinstance(found, TieProblem) else None


def build_tied_constraints(
    mesh: Mesh, study: StudySpec, *, time: float | None = None, require_restraint: bool | None = None
) -> Constraints:
    """The constraints of a resolved study: its supports and its ties as one map.

    The arguments are those of ``build_constraints``. When no contact needs a tie, its result is returned as it is
    (a plain ``Constraints``). Otherwise the result is a ``fea.fem.mpc.TiedConstraints``: a support on a node that
    follows wins in the directions it holds, and the rigid-body motions left free are counted with the ties in place,
    so a body that only a tie holds is held. A free motion raises ``InputError`` (``unconstrained``) under the same
    conditions as in ``build_constraints``. A contact that cannot be tied raises what ``unsupported`` answers.
    """
    ties = _judge(study, mesh, True)
    if isinstance(ties, TieProblem):
        raise ties.error()
    if not ties.relations:
        return build_constraints(mesh, study, time=time, require_restraint=require_restraint)
    supports = build_constraints(mesh, study, time=time, require_restraint=False)
    tied = compose(supports, ties.relations, mesh=mesh, reports=ties.reports)
    needs = study.type in NEEDS_FULL_RESTRAINT if require_restraint is None else require_restraint
    if needs and tied.rigid_body_modes:
        details: dict[str, Any] = {"rigid_body_modes": tied.rigid_body_modes, "free_motions": list(tied.free_motions)}
        hint = ("add supports until every body is held in all six rigid-body motions, by its own supports or through a tie: a "
                "fixed face does it alone")
        if tied.near_parallel_nodes.size:
            details["n_near_parallel_nodes"] = int(tied.near_parallel_nodes.size)
            hint += (f"; at {tied.near_parallel_nodes.size} node(s) two support directions are nearly parallel and act as one, so "
                     "nothing is held between them")
        raise InputError(
            f"the model is not held: {tied.rigid_body_modes} rigid-body motion(s) are still free with the ties in place "
            f"({'; '.join(tied.free_motions)})", code="unconstrained", hint=hint, details=details,
        )
    return tied
